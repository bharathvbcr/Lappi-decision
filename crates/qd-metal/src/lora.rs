//! Runtime LoRA adapter loading, validation, and GPU storage.
//!
//! Serves adapter-only safetensors (`<module>.lora_A.weight` `[r, in]` and
//! `<module>.lora_B.weight` `[out, r]`, F32) across the ten
//! [`qd_export::lora_merge::LORA_TARGET_SUFFIXES`] without mutating base weights:
//!
//! ```text
//! y = x W^T + (alpha / r) * (x A^T) B^T
//! ```
//!
//! Optionally carries `d17.delta` (`[17, hidden]` F32), which is returned alongside the adapter
//! so the model can apply it through [`crate::model::Model::set_answer_delta`] without touching
//! the base embedding table.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use qd_export::bf16::f32_to_bf16_rne;
use qd_export::lora_merge::{D17_KEY, LORA_TARGET_SUFFIXES};
use tessl::{GpuRuntime, Tensor};

use crate::config::{LayerKind, ModelConfig};
use crate::error::{GpuContext, MetalError, Result};
use crate::safetensors::{Dtype, SafeTensors};
use crate::weights::{AnswerDelta, D17_ROWS};

/// Upper bound on runtime LoRA rank to prevent runaway scratch allocation.
pub const MAX_LORA_RANK: usize = 256;

const LORA_A_SUFFIX: &str = ".lora_A.weight";
const LORA_B_SUFFIX: &str = ".lora_B.weight";

/// Pinned parameters validated before an adapter is served.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraPins {
    /// Expected base model weight hash (`Model::weight_hash()`).
    pub base_hash: String,
    /// Optional expected SHA-256 hex digest of the adapter safetensors file.
    pub adapter_sha256: Option<String>,
    /// Pinned LoRA rank `r` (must be in `1..=MAX_LORA_RANK`).
    pub rank: usize,
    /// Pinned LoRA scaling `alpha` (must be finite and `> 0.0`).
    pub alpha: f32,
}

impl LoraPins {
    /// Validate pin invariants before opening any file.
    pub fn validate(&self) -> Result<()> {
        if self.base_hash.trim().is_empty() {
            return Err(MetalError::Config("LoRA base_hash pin is empty".into()));
        }
        if self.rank == 0 || self.rank > MAX_LORA_RANK {
            return Err(MetalError::Config(format!(
                "LoRA rank {} is outside 1..={MAX_LORA_RANK}",
                self.rank
            )));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(MetalError::Config(format!(
                "LoRA alpha {} must be finite and > 0",
                self.alpha
            )));
        }
        if let Some(sha) = &self.adapter_sha256
            && sha.trim().is_empty()
        {
            return Err(MetalError::Config(
                "LoRA adapter_sha256 pin is empty".into(),
            ));
        }
        Ok(())
    }

    /// Scaling factor `alpha / r`.
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }
}

/// Configuration for serving a runtime LoRA adapter alongside a base model.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraConfig {
    pub adapter_path: PathBuf,
    pub pins: LoraPins,
}

/// Which linear projection inside a transformer layer a LoRA pair adapts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoraTarget {
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    GdnInQkv,
    GdnInZ,
    GdnOut,
    MlpGate,
    MlpUp,
    MlpDown,
}

impl LoraTarget {
    pub fn from_suffix(suffix: &str) -> Option<Self> {
        match suffix {
            "self_attn.q_proj" => Some(Self::AttnQ),
            "self_attn.k_proj" => Some(Self::AttnK),
            "self_attn.v_proj" => Some(Self::AttnV),
            "self_attn.o_proj" => Some(Self::AttnO),
            "linear_attn.in_proj_qkv" => Some(Self::GdnInQkv),
            "linear_attn.in_proj_z" => Some(Self::GdnInZ),
            "linear_attn.out_proj" => Some(Self::GdnOut),
            "mlp.gate_proj" => Some(Self::MlpGate),
            "mlp.up_proj" => Some(Self::MlpUp),
            "mlp.down_proj" => Some(Self::MlpDown),
            _ => None,
        }
    }

    pub fn suffix(self) -> &'static str {
        match self {
            Self::AttnQ => "self_attn.q_proj",
            Self::AttnK => "self_attn.k_proj",
            Self::AttnV => "self_attn.v_proj",
            Self::AttnO => "self_attn.o_proj",
            Self::GdnInQkv => "linear_attn.in_proj_qkv",
            Self::GdnInZ => "linear_attn.in_proj_z",
            Self::GdnOut => "linear_attn.out_proj",
            Self::MlpGate => "mlp.gate_proj",
            Self::MlpUp => "mlp.up_proj",
            Self::MlpDown => "mlp.down_proj",
        }
    }
}

/// Host-side packed LoRA pair ready to upload to Metal buffers.
///
/// `a_t_bf16` has shape `[in_dim, rank]` and `b_t_bf16` has shape `[rank, dst_width]`.
/// For fused projections (`g_proj`, `a_proj`), `dst_width` is the full fused projection width
/// and columns outside this target's slice are zero-padded so one `gemm_epilogue(..., beta=1.0)`
/// accumulates directly into the fused output buffer without mutating base weights.
#[derive(Debug, Clone)]
pub struct HostLoraPair {
    pub in_dim: usize,
    pub dst_width: usize,
    pub a_t_bf16: Vec<u16>,
    pub b_t_bf16: Vec<u16>,
}

/// Validated host-side runtime LoRA adapter.
#[derive(Debug, Clone)]
pub struct HostLoraAdapter {
    pub rank: usize,
    pub alpha: f32,
    pub scale: f32,
    pub adapter_sha256: [u8; 32],
    pub base_hash: String,
    pub layers: Vec<BTreeMap<LoraTarget, HostLoraPair>>,
    pub d17: Option<AnswerDelta>,
}

/// GPU-resident LoRA pair (`A^T: [in_dim, r]`, `B^T: [r, dst_width]`, both bf16).
pub struct GpuLoraPair {
    pub a_t: Tensor,
    pub b_t: Tensor,
}

/// GPU-resident runtime LoRA adapter attached to a [`crate::model::Model`].
pub struct RuntimeLora {
    pub rank: usize,
    pub alpha: f32,
    pub scale: f32,
    pub adapter_sha256: [u8; 32],
    pub layers: Vec<BTreeMap<LoraTarget, GpuLoraPair>>,
}

/// Parse `<module>` into `(layer_index, LoraTarget)`.
fn parse_module_name(module: &str, cfg: &ModelConfig) -> Result<(usize, LoraTarget)> {
    let rest = module.strip_prefix("layers.").ok_or_else(|| {
        MetalError::Weights(format!(
            "LoRA module {module:?} does not start with `layers.`"
        ))
    })?;
    let (idx_str, suffix) = rest.split_once('.').ok_or_else(|| {
        MetalError::Weights(format!("LoRA module {module:?} is missing a target suffix"))
    })?;
    let layer_idx: usize = idx_str.parse().map_err(|_| {
        MetalError::Weights(format!(
            "LoRA module {module:?} has non-numeric layer index {idx_str:?}"
        ))
    })?;
    if layer_idx >= cfg.n_layers() {
        return Err(MetalError::Weights(format!(
            "LoRA module {module:?} references layer {layer_idx}, but model has {} layers",
            cfg.n_layers()
        )));
    }
    if !LORA_TARGET_SUFFIXES.contains(&suffix) {
        return Err(MetalError::Weights(format!(
            "LoRA module {module:?} uses unsupported target suffix {suffix:?}"
        )));
    }
    let target = LoraTarget::from_suffix(suffix).ok_or_else(|| {
        MetalError::Weights(format!(
            "LoRA module {module:?} target suffix {suffix:?} is not mapped"
        ))
    })?;
    let kind = cfg.layer_kinds[layer_idx];
    let valid_for_kind = match (kind, target) {
        (
            LayerKind::Attention,
            LoraTarget::AttnQ | LoraTarget::AttnK | LoraTarget::AttnV | LoraTarget::AttnO,
        ) => true,
        (LayerKind::Gdn, LoraTarget::GdnInQkv | LoraTarget::GdnInZ | LoraTarget::GdnOut) => true,
        (_, LoraTarget::MlpGate | LoraTarget::MlpUp | LoraTarget::MlpDown) => true,
        _ => false,
    };
    if !valid_for_kind {
        return Err(MetalError::Weights(format!(
            "LoRA module {module:?} target {:?} does not match layer {layer_idx} kind {kind:?}",
            target.suffix()
        )));
    }
    Ok((layer_idx, target))
}

/// Expected `(in_dim, out_dim, dst_width, col_offset)` for a target on `cfg`.
fn target_geometry(cfg: &ModelConfig, target: LoraTarget) -> Result<(usize, usize, usize, usize)> {
    let h = cfg.hidden;
    let inter = cfg.intermediate;
    let [qg, kd, vd_attn] = cfg.attn_proj_widths();
    let attn_width = cfg.attn_proj_width() as usize;
    let qd = (cfg.q_heads * cfg.head_dim) as usize;
    Ok(match target {
        LoraTarget::AttnQ => (h, qg, attn_width, 0),
        LoraTarget::AttnK => (h, kd, attn_width, qg),
        LoraTarget::AttnV => (h, vd_attn, attn_width, qg + kd),
        LoraTarget::AttnO => (qd, h, h, 0),
        LoraTarget::GdnInQkv => {
            let gdn = cfg.gdn_layout()?;
            (h, gdn.conv_dim() as usize, gdn.width() as usize, 0)
        }
        LoraTarget::GdnInZ => {
            let gdn = cfg.gdn_layout()?;
            (
                h,
                gdn.value_dim() as usize,
                gdn.width() as usize,
                gdn.z_off() as usize,
            )
        }
        LoraTarget::GdnOut => {
            let gdn = cfg.gdn_layout()?;
            (gdn.value_dim() as usize, h, h, 0)
        }
        LoraTarget::MlpGate => (h, inter, inter, 0),
        LoraTarget::MlpUp => (h, inter, inter, 0),
        LoraTarget::MlpDown => (inter, h, h, 0),
    })
}

/// Transpose `A` `[r, in_dim]` F32 to `[in_dim, r]` BF16 (RNE) and reject non-finite values.
fn pack_a_transpose(a: &[f32], rank: usize, in_dim: usize, name: &str) -> Result<Vec<u16>> {
    if a.len() != rank * in_dim {
        return Err(MetalError::Weights(format!(
            "{name}: expected {} elements, got {}",
            rank * in_dim,
            a.len()
        )));
    }
    let mut out = vec![0u16; in_dim * rank];
    for r in 0..rank {
        for i in 0..in_dim {
            let v = a[r * in_dim + i];
            if !v.is_finite() {
                return Err(MetalError::Weights(format!(
                    "{name}[{r}, {i}] is non-finite ({v})"
                )));
            }
            out[i * rank + r] = f32_to_bf16_rne(v);
        }
    }
    Ok(out)
}

/// Transpose `B` `[out_dim, r]` F32 into `[r, dst_width]` BF16 (RNE) at column `col_offset`,
/// zero-padding any columns outside `col_offset..col_offset + out_dim`.
fn pack_b_transpose(
    b: &[f32],
    out_dim: usize,
    rank: usize,
    dst_width: usize,
    col_offset: usize,
    name: &str,
) -> Result<Vec<u16>> {
    if b.len() != out_dim * rank {
        return Err(MetalError::Weights(format!(
            "{name}: expected {} elements, got {}",
            out_dim * rank,
            b.len()
        )));
    }
    if col_offset + out_dim > dst_width {
        return Err(MetalError::Weights(format!(
            "{name}: slice {col_offset}..{} exceeds destination width {dst_width}",
            col_offset + out_dim
        )));
    }
    let mut out = vec![0u16; rank * dst_width];
    for o in 0..out_dim {
        for r in 0..rank {
            let v = b[o * rank + r];
            if !v.is_finite() {
                return Err(MetalError::Weights(format!(
                    "{name}[{o}, {r}] is non-finite ({v})"
                )));
            }
            out[r * dst_width + col_offset + o] = f32_to_bf16_rne(v);
        }
    }
    Ok(out)
}

/// Load and strictly validate an adapter-only safetensors file on the host.
pub fn load_host_adapter(
    path: &Path,
    cfg: &ModelConfig,
    base_weight_hash: &str,
    pins: &LoraPins,
) -> Result<HostLoraAdapter> {
    pins.validate()?;
    if pins.base_hash != base_weight_hash {
        return Err(MetalError::Weights(format!(
            "LoRA base_hash pin {:?} does not match loaded model weight_hash {:?}",
            pins.base_hash, base_weight_hash
        )));
    }
    let file_bytes = std::fs::read(path)
        .map_err(|e| MetalError::Weights(format!("read LoRA adapter {}: {e}", path.display())))?;
    let adapter_sha256 = qd_runtime::sha256(&file_bytes);
    let adapter_hex = qd_runtime::hex(&adapter_sha256);
    if let Some(expected) = &pins.adapter_sha256
        && expected != &adapter_hex
    {
        return Err(MetalError::Weights(format!(
            "LoRA adapter {} sha256 {adapter_hex} does not match pinned {expected}",
            path.display()
        )));
    }

    let st = SafeTensors::open(path)?;
    let mut a_modules: BTreeSet<String> = BTreeSet::new();
    let mut b_modules: BTreeSet<String> = BTreeSet::new();
    let mut has_d17 = false;

    for name in st.names() {
        if name == D17_KEY {
            has_d17 = true;
        } else if let Some(module) = name.strip_suffix(LORA_A_SUFFIX) {
            a_modules.insert(module.to_string());
        } else if let Some(module) = name.strip_suffix(LORA_B_SUFFIX) {
            b_modules.insert(module.to_string());
        } else {
            return Err(MetalError::Weights(format!(
                "LoRA adapter {} contains unexpected tensor {name:?}",
                path.display()
            )));
        }
    }

    if a_modules != b_modules {
        let missing_b: Vec<&String> = a_modules.difference(&b_modules).collect();
        let missing_a: Vec<&String> = b_modules.difference(&a_modules).collect();
        return Err(MetalError::Weights(format!(
            "LoRA adapter {} has unpaired factors (missing B: {missing_b:?}, missing A: {missing_a:?})",
            path.display()
        )));
    }
    if a_modules.is_empty() {
        return Err(MetalError::Weights(format!(
            "LoRA adapter {} contains no LoRA factor pairs",
            path.display()
        )));
    }

    let mut layers: Vec<BTreeMap<LoraTarget, HostLoraPair>> =
        (0..cfg.n_layers()).map(|_| BTreeMap::new()).collect();

    for module in &a_modules {
        let (layer_idx, target) = parse_module_name(module, cfg)?;
        let (in_dim, out_dim, dst_width, col_offset) = target_geometry(cfg, target)?;
        let a_name = format!("{module}{LORA_A_SUFFIX}");
        let b_name = format!("{module}{LORA_B_SUFFIX}");

        st.expect(&a_name, &[pins.rank, in_dim], &[Dtype::F32])?;
        st.expect(&b_name, &[out_dim, pins.rank], &[Dtype::F32])?;

        let a_vals = st.f32(&a_name, &[pins.rank, in_dim])?;
        let b_vals = st.f32(&b_name, &[out_dim, pins.rank])?;

        let a_t_bf16 = pack_a_transpose(&a_vals, pins.rank, in_dim, &a_name)?;
        let b_t_bf16 =
            pack_b_transpose(&b_vals, out_dim, pins.rank, dst_width, col_offset, &b_name)?;

        layers[layer_idx].insert(
            target,
            HostLoraPair {
                in_dim,
                dst_width,
                a_t_bf16,
                b_t_bf16,
            },
        );
    }

    let d17 = if has_d17 {
        st.expect(D17_KEY, &[D17_ROWS, cfg.hidden], &[Dtype::F32])?;
        let vals = st.f32(D17_KEY, &[D17_ROWS, cfg.hidden])?;
        Some(AnswerDelta::from_values(cfg.hidden, vals)?)
    } else {
        None
    };

    Ok(HostLoraAdapter {
        rank: pins.rank,
        alpha: pins.alpha,
        scale: pins.scale(),
        adapter_sha256,
        base_hash: pins.base_hash.clone(),
        layers,
        d17,
    })
}

/// Upload a validated [`HostLoraAdapter`] to Metal device tensors without mutating base weights.
pub fn upload_adapter(rt: &Arc<GpuRuntime>, host: &HostLoraAdapter) -> Result<RuntimeLora> {
    let mut layers = Vec::with_capacity(host.layers.len());
    for (li, map) in host.layers.iter().enumerate() {
        let mut gpu_map = BTreeMap::new();
        for (&target, pair) in map {
            let a_t = upload_bf16_hot(
                rt,
                pair.in_dim,
                host.rank,
                &pair.a_t_bf16,
                &format!("lora layer {li} {} A^T", target.suffix()),
            )?;
            let b_t = upload_bf16_hot(
                rt,
                host.rank,
                pair.dst_width,
                &pair.b_t_bf16,
                &format!("lora layer {li} {} B^T", target.suffix()),
            )?;
            gpu_map.insert(target, GpuLoraPair { a_t, b_t });
        }
        layers.push(gpu_map);
    }
    rt.synchronize().gpu("lora adapter upload")?;
    Ok(RuntimeLora {
        rank: host.rank,
        alpha: host.alpha,
        scale: host.scale,
        adapter_sha256: host.adapter_sha256,
        layers,
    })
}

fn upload_bf16_hot(
    rt: &Arc<GpuRuntime>,
    rows: usize,
    cols: usize,
    words: &[u16],
    what: &str,
) -> Result<Tensor> {
    if words.len() != rows * cols {
        return Err(MetalError::Weights(format!(
            "{what}: expected {} bf16 words, got {}",
            rows * cols,
            words.len()
        )));
    }
    let t = rt.alloc_tensor_bf16_hot(&[rows, cols]).gpu(what)?;
    let mut dst = t.buffer.try_contents_u16().gpu(what)?;
    dst[..words.len()].copy_from_slice(words);
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests_support::QWEN35_2B;

    #[test]
    fn lora_target_round_trips_all_ten_suffixes() {
        assert_eq!(LORA_TARGET_SUFFIXES.len(), 10);
        for suffix in LORA_TARGET_SUFFIXES {
            let target = LoraTarget::from_suffix(suffix)
                .unwrap_or_else(|| panic!("missing mapping for {suffix}"));
            assert_eq!(target.suffix(), suffix);
        }
        assert!(LoraTarget::from_suffix("linear_attn.in_proj_a").is_none());
        assert!(LoraTarget::from_suffix("lm_head").is_none());
    }

    #[test]
    fn pins_validation_refuses_bad_rank_alpha_or_hash() {
        let good = LoraPins {
            base_hash: "abc123".into(),
            adapter_sha256: None,
            rank: 8,
            alpha: 16.0,
        };
        good.validate().unwrap();
        assert!((good.scale() - 2.0).abs() < 1e-6);

        let mut bad_rank = good.clone();
        bad_rank.rank = 0;
        assert!(bad_rank.validate().is_err());

        let mut huge_rank = good.clone();
        huge_rank.rank = MAX_LORA_RANK + 1;
        assert!(huge_rank.validate().is_err());

        let mut bad_alpha = good.clone();
        bad_alpha.alpha = 0.0;
        assert!(bad_alpha.validate().is_err());

        let mut nan_alpha = good.clone();
        nan_alpha.alpha = f32::NAN;
        assert!(nan_alpha.validate().is_err());

        let mut empty_hash = good.clone();
        empty_hash.base_hash = "   ".into();
        assert!(empty_hash.validate().is_err());
    }

    #[test]
    fn target_geometry_matches_qwen35_2b_fused_layouts() {
        let cfg = ModelConfig::from_json(QWEN35_2B).unwrap();
        let gdn = cfg.gdn_layout().unwrap();
        let attn = cfg.attn_layout().unwrap();

        let (in_qkv, out_qkv, dst_qkv, off_qkv) =
            target_geometry(&cfg, LoraTarget::GdnInQkv).unwrap();
        assert_eq!(
            (in_qkv, out_qkv, dst_qkv, off_qkv),
            (cfg.hidden, gdn.conv_dim() as usize, gdn.width() as usize, 0)
        );

        let (in_z, out_z, dst_z, off_z) = target_geometry(&cfg, LoraTarget::GdnInZ).unwrap();
        assert_eq!(
            (in_z, out_z, dst_z, off_z),
            (
                cfg.hidden,
                gdn.value_dim() as usize,
                gdn.width() as usize,
                gdn.z_off() as usize
            )
        );

        let (_, out_k, dst_k, off_k) = target_geometry(&cfg, LoraTarget::AttnK).unwrap();
        assert_eq!(
            (out_k, dst_k, off_k),
            (
                attn.part_widths()[1],
                attn.width() as usize,
                attn.k_off() as usize
            )
        );

        let (_, out_v, dst_v, off_v) = target_geometry(&cfg, LoraTarget::AttnV).unwrap();
        assert_eq!(
            (out_v, dst_v, off_v),
            (
                attn.part_widths()[2],
                attn.width() as usize,
                attn.v_off() as usize
            )
        );
    }

    #[test]
    fn pack_b_transpose_places_slice_at_offset_and_zero_pads_rest() {
        // out_dim = 2, rank = 2, dst_width = 5, col_offset = 2
        let b = vec![1.0f32, 2.0, 3.0, 4.0];
        let packed = pack_b_transpose(&b, 2, 2, 5, 2, "test.lora_B.weight").unwrap();
        assert_eq!(packed.len(), 2 * 5);
        // Row r=0: [0, 0, 1.0, 3.0, 0]
        assert_eq!(packed[0], 0);
        assert_eq!(packed[1], 0);
        assert_eq!(packed[2], f32_to_bf16_rne(1.0));
        assert_eq!(packed[3], f32_to_bf16_rne(3.0));
        assert_eq!(packed[4], 0);
        // Row r=1: [0, 0, 2.0, 4.0, 0]
        assert_eq!(packed[5], 0);
        assert_eq!(packed[6], 0);
        assert_eq!(packed[7], f32_to_bf16_rne(2.0));
        assert_eq!(packed[8], f32_to_bf16_rne(4.0));
        assert_eq!(packed[9], 0);
    }
}
