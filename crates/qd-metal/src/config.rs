//! `config.json` → the shapes this crate runs, validated against what tessl's kernels implement.
//!
//! Every number the forward pass uses comes from here, never from a constant: the model is
//! described by its checkpoint, and a checkpoint describing something the kernels cannot run is
//! refused at load with the field named, not discovered as wrong logits.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::error::{MetalError, Result};

/// Which mixer a decoder layer uses (`text_config.layer_types`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// `linear_attention`: the gated delta net.
    Gdn,
    /// `full_attention`: softmax attention (gated + partial RoPE for Qwen 3.5; ungated + full RoPE
    /// for Qwen 3 dense).
    Attention,
}

/// The text tower's shapes and capability flags. Built only by [`ModelConfig::from_json`],
/// which validates them under the shared fail-closed Qwen 3 / 3.5 allowlist.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub model_type: String,
    pub tower_prefix: String,
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub layer_kinds: Vec<LayerKind>,
    pub rms_eps: f32,
    pub attn_output_gate: bool,
    pub tie_word_embeddings: bool,
    pub zero_centered_rmsnorm: bool,
    // GDN (0 when pure dense)
    pub gdn_k_heads: u32,
    pub gdn_v_heads: u32,
    pub gdn_k_dim: u32,
    pub gdn_v_dim: u32,
    pub conv_kernel: u32,
    // attention
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub rope_theta: f32,
}

fn field<'a>(obj: &'a Value, key: &str) -> Result<&'a Value> {
    obj.get(key)
        .ok_or_else(|| MetalError::Config(format!("text_config.{key} is missing")))
}

fn f64_field(obj: &Value, key: &str) -> Result<f64> {
    let v = field(obj, key)?
        .as_f64()
        .ok_or_else(|| MetalError::Config(format!("text_config.{key} is not a number")))?;
    if !v.is_finite() {
        return Err(MetalError::Config(format!(
            "text_config.{key} is not finite"
        )));
    }
    Ok(v)
}

fn require_eq<T: PartialEq + std::fmt::Debug>(key: &str, got: T, want: T, why: &str) -> Result<()> {
    if got != want {
        return Err(MetalError::Config(format!(
            "text_config.{key} is {got:?}; this backend implements only {want:?} ({why})"
        )));
    }
    Ok(())
}

impl ModelConfig {
    /// Read `<snapshot>/config.json`.
    pub fn load(snapshot: &Path) -> Result<Self> {
        let path = snapshot.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| MetalError::Config(format!("{}: {e}", path.display())))?;
        Self::from_json(&text)
    }

    /// Parse and validate under the shared fail-closed Qwen 3 / 3.5 allowlist.
    pub fn from_json(text: &str) -> Result<Self> {
        // First enforce the shared fail-closed allowlist and capability IR in qd-export.
        let layout = qd_export::layout::Layout::from_config_json(text)
            .map_err(|e| MetalError::Config(e.detail))?;
        let root: Value = serde_json::from_str(text)
            .map_err(|e| MetalError::Config(format!("config.json is not JSON: {e}")))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let layer_kinds: Vec<LayerKind> = layout
            .layer_kinds
            .iter()
            .map(|k| match k {
                qd_export::layout::LayerKind::Gdn => LayerKind::Gdn,
                qd_export::layout::LayerKind::Attention => LayerKind::Attention,
            })
            .collect();

        let eps = f64_field(tc, "rms_norm_eps")?;
        if eps <= 0.0 {
            return Err(MetalError::Config(
                "text_config.rms_norm_eps must be positive".into(),
            ));
        }

        if let Some(act) = tc.get("hidden_act") {
            require_eq(
                "hidden_act",
                act.as_str(),
                Some("silu"),
                "the MLP is nn::mlp_silu",
            )?;
        }

        let is_qwen3_dense = layout.model_type == "qwen3";
        let has_gdn = layout.has_gdn();

        let (gdn_k_heads, gdn_v_heads, gdn_k_dim, gdn_v_dim, conv_kernel) = if has_gdn {
            let gdn_k_dim = u32::try_from(layout.gdn_k_dim)
                .map_err(|_| MetalError::Config("linear_key_head_dim exceeds u32".into()))?;
            require_eq(
                "linear_key_head_dim",
                gdn_k_dim,
                tessl::qwen35::GDN_KEY_DIM,
                "the GDN kernels are compiled for this key dim",
            )?;
            let gdn_k_heads = u32::try_from(layout.gdn_k_heads)
                .map_err(|_| MetalError::Config("linear_num_key_heads exceeds u32".into()))?;
            let gdn_v_heads = u32::try_from(layout.gdn_v_heads)
                .map_err(|_| MetalError::Config("linear_num_value_heads exceeds u32".into()))?;
            let gdn_v_dim = u32::try_from(layout.gdn_v_dim)
                .map_err(|_| MetalError::Config("linear_value_head_dim exceeds u32".into()))?;
            let conv_kernel = u32::try_from(layout.conv_kernel)
                .map_err(|_| MetalError::Config("linear_conv_kernel_dim exceeds u32".into()))?;
            tessl::qwen35::GdnProjLayout::new(gdn_k_heads, gdn_v_heads, gdn_v_dim)
                .map_err(|e| MetalError::Config(format!("GDN shape: {e}")))?;
            if !(2..=8).contains(&conv_kernel) {
                return Err(MetalError::Config(format!(
                    "text_config.linear_conv_kernel_dim = {conv_kernel}; conv1d_silu supports 2..=8"
                )));
            }
            (gdn_k_heads, gdn_v_heads, gdn_k_dim, gdn_v_dim, conv_kernel)
        } else {
            (0, 0, 0, 0, 0)
        };

        let q_heads = u32::try_from(layout.q_heads)
            .map_err(|_| MetalError::Config("num_attention_heads exceeds u32".into()))?;
        let kv_heads = u32::try_from(layout.kv_heads)
            .map_err(|_| MetalError::Config("num_key_value_heads exceeds u32".into()))?;
        let head_dim = u32::try_from(layout.head_dim)
            .map_err(|_| MetalError::Config("head_dim exceeds u32".into()))?;
        if q_heads % kv_heads != 0 {
            return Err(MetalError::Config(format!(
                "num_attention_heads {q_heads} is not a multiple of num_key_value_heads {kv_heads}"
            )));
        }
        if !is_qwen3_dense {
            tessl::qwen35::AttnProjLayout::new(q_heads, kv_heads, head_dim)
                .map_err(|e| MetalError::Config(format!("attention shape: {e}")))?;
            require_eq(
                "head_dim",
                head_dim,
                256,
                "the prefill and decode attention kernels used here are the h256 variants",
            )?;
        } else if !matches!(head_dim, 128 | 256) {
            return Err(MetalError::Config(format!(
                "text_config.head_dim is {head_dim}; qd-metal Qwen3 dense supports head_dim 128 or 256"
            )));
        }

        // The fused attention projection's columns are indexed in u32 by the kernels.
        let q_mult: u64 = if layout.attn_output_gate { 2 } else { 1 };
        let proj_width = (q_mult * u64::from(q_heads) + 2 * u64::from(kv_heads))
            .checked_mul(u64::from(head_dim))
            .filter(|w| *w <= u64::from(u32::MAX));
        if proj_width.is_none() {
            return Err(MetalError::Config(format!(
                "attention projection width ({q_mult} x {q_heads} + 2 x {kv_heads}) x {head_dim} \
                 does not fit u32"
            )));
        }

        let rope = tc.get("rope_parameters");
        if let Some(rope) = rope
            && let Some(rt) = rope.get("rope_type")
        {
            require_eq(
                "rope_parameters.rope_type",
                rt.as_str(),
                Some("default"),
                "plain (text-only mRoPE) rotary",
            )?;
        }
        if let Some(rt) = tc.get("rope_type") {
            require_eq("rope_type", rt.as_str(), Some("default"), "plain rotary")?;
        }

        let theta = if let Some(rope) = rope.filter(|r| r.get("rope_theta").is_some()) {
            f64_field(rope, "rope_theta")?
        } else {
            f64_field(tc, "rope_theta")?
        };
        let factor = if let Some(rope) = rope.filter(|r| r.get("partial_rotary_factor").is_some()) {
            f64_field(rope, "partial_rotary_factor")?
        } else if tc.get("partial_rotary_factor").is_some() {
            f64_field(tc, "partial_rotary_factor")?
        } else if is_qwen3_dense {
            1.0
        } else {
            return Err(MetalError::Config(
                "text_config.partial_rotary_factor is missing".into(),
            ));
        };
        let rotary = f64::from(head_dim) * factor;
        if theta <= 0.0 || rotary.fract() != 0.0 || rotary <= 0.0 || rotary > f64::from(head_dim) {
            return Err(MetalError::Config(format!(
                "rope: theta {theta}, head_dim {head_dim} x partial_rotary_factor {factor} = \
                 {rotary} is not a positive whole number of dims"
            )));
        }
        let rotary_dim = rotary as u32;
        if !rotary_dim.is_multiple_of(2) {
            return Err(MetalError::Config(format!(
                "rotary dim {rotary_dim} is odd"
            )));
        }

        Ok(Self {
            model_type: layout.model_type,
            tower_prefix: layout.tower_prefix,
            hidden: layout.hidden,
            intermediate: layout.intermediate,
            vocab: layout.vocab,
            layer_kinds,
            rms_eps: eps as f32,
            attn_output_gate: layout.attn_output_gate,
            tie_word_embeddings: layout.tie_word_embeddings,
            zero_centered_rmsnorm: layout.zero_centered_rmsnorm,
            gdn_k_heads,
            gdn_v_heads,
            gdn_k_dim,
            gdn_v_dim,
            conv_kernel,
            q_heads,
            kv_heads,
            head_dim,
            rotary_dim,
            rope_theta: theta as f32,
        })
    }

    pub fn n_layers(&self) -> usize {
        self.layer_kinds.len()
    }

    pub fn n_gdn(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|k| **k == LayerKind::Gdn)
            .count()
    }

    pub fn n_attention(&self) -> usize {
        self.n_layers() - self.n_gdn()
    }

    pub fn gdn_layout(&self) -> Result<tessl::qwen35::GdnProjLayout> {
        if self.n_gdn() == 0 {
            return Err(MetalError::Config("this model has no GDN layers".into()));
        }
        tessl::qwen35::GdnProjLayout::new(self.gdn_k_heads, self.gdn_v_heads, self.gdn_v_dim)
            .map_err(MetalError::Config)
    }

    pub fn attn_layout(&self) -> Result<tessl::qwen35::AttnProjLayout> {
        tessl::qwen35::AttnProjLayout::new(self.q_heads, self.kv_heads, self.head_dim)
            .map_err(MetalError::Config)
    }

    /// Output widths `[q_width, k_width, v_width]` of the fused attention input projection.
    /// When `attn_output_gate` is true (Qwen3.5), `q_proj` is `[2 * q_heads * head_dim]`;
    /// otherwise (Qwen3 dense), it is `[q_heads * head_dim]`.
    pub fn attn_proj_widths(&self) -> [usize; 3] {
        let q_mult = if self.attn_output_gate { 2 } else { 1 };
        let q = q_mult * self.q_heads as usize * self.head_dim as usize;
        let kv = self.kv_heads as usize * self.head_dim as usize;
        [q, kv, kv]
    }

    /// Total column width of the fused attention input projection.
    pub fn attn_proj_width(&self) -> u32 {
        let [q, k, v] = self.attn_proj_widths();
        // `from_json` refuses a config whose width does not fit u32, the kernels' column index.
        (q + k + v) as u32
    }

    /// RMSNorm weight offset (`1.0` for zero-centered Qwen3.5 norms, `0.0` for standard Qwen3 norms).
    pub fn rms_norm_w_offset(&self) -> f32 {
        if self.zero_centered_rmsnorm { 1.0 } else { 0.0 }
    }
}

/// Where the Qwen3.5-2B-Base snapshot lives: `explicit` if given, else the one directory under
/// the Hugging Face cache. More than one snapshot is refused rather than picked.
pub fn resolve_snapshot(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if !p.join("config.json").is_file() {
            return Err(MetalError::Config(format!(
                "{}: no config.json",
                p.display()
            )));
        }
        return Ok(p.to_path_buf());
    }
    let home = std::env::var_os("HOME")
        .ok_or_else(|| MetalError::Config("HOME is unset; pass the snapshot directory".into()))?;
    let root =
        PathBuf::from(home).join(".cache/huggingface/hub/models--Qwen--Qwen3.5-2B-Base/snapshots");
    let entries = std::fs::read_dir(&root)
        .map_err(|e| MetalError::Config(format!("{}: {e}", root.display())))?;
    let mut dirs = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| MetalError::Config(format!("{}: {e}", root.display())))?;
        if entry.path().join("config.json").is_file() {
            dirs.push(entry.path());
        }
    }
    match dirs.len() {
        1 => Ok(dirs.remove(0)),
        0 => Err(MetalError::Config(format!(
            "{}: no snapshot with a config.json",
            root.display()
        ))),
        n => Err(MetalError::Config(format!(
            "{}: {n} snapshots; pass the one to load explicitly",
            root.display()
        ))),
    }
}

#[cfg(test)]
pub(crate) mod tests_support {
    /// The real 2B text_config, verbatim in the fields this module reads.
    pub(crate) const QWEN35_2B: &str = r#"{
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "tie_word_embeddings": true,
      "text_config": {
        "attention_bias": false, "attn_output_gate": true, "head_dim": 256,
        "hidden_act": "silu", "hidden_size": 2048, "intermediate_size": 6144,
        "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
        "linear_num_value_heads": 16, "linear_value_head_dim": 128, "mlp_only_layers": [],
        "num_attention_heads": 8, "num_hidden_layers": 24, "num_key_value_heads": 2,
        "rms_norm_eps": 1e-06, "tie_word_embeddings": true, "vocab_size": 248320,
        "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11,11,10],
          "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25}
      }
    }"#;
    /// Real Qwen3-8B dense config, verbatim in the fields this module reads.
    pub(crate) const QWEN3_8B: &str = r#"{
      "architectures": ["Qwen3ForCausalLM"],
      "attention_bias": false,
      "attention_dropout": 0.0,
      "head_dim": 128,
      "hidden_act": "silu",
      "hidden_size": 4096,
      "intermediate_size": 12288,
      "max_position_embeddings": 40960,
      "model_type": "qwen3",
      "num_attention_heads": 32,
      "num_hidden_layers": 36,
      "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06,
      "rope_scaling": null,
      "rope_theta": 1000000,
      "sliding_window": null,
      "tie_word_embeddings": false,
      "use_sliding_window": false,
      "vocab_size": 151936
    }"#;
}

#[cfg(test)]
mod tests {
    use super::tests_support::{QWEN3_8B, QWEN35_2B};
    use super::*;

    fn with(edit: impl FnOnce(&mut Value)) -> String {
        let mut v: Value = serde_json::from_str(QWEN35_2B).unwrap();
        edit(&mut v);
        v.to_string()
    }

    #[test]
    fn parses_the_2b_config() {
        let c = ModelConfig::from_json(QWEN35_2B).unwrap();
        assert_eq!((c.hidden, c.intermediate, c.vocab), (2048, 6144, 248_320));
        assert_eq!((c.n_gdn(), c.n_attention()), (18, 6));
        assert_eq!(c.layer_kinds[3], LayerKind::Attention);
        assert_eq!(c.rotary_dim, 64);
        assert_eq!((c.q_heads, c.kv_heads, c.head_dim), (8, 2, 256));
        assert_eq!((c.gdn_k_heads, c.gdn_v_heads, c.gdn_v_dim), (16, 16, 128));
        assert_eq!(c.rope_theta, 1e7);
        assert_eq!(c.rms_eps, 1e-6);
    }

    #[test]
    fn refuses_what_the_kernels_do_not_implement() {
        let cases: Vec<(String, &str)> = vec![
            (
                with(|v| v["text_config"]["hidden_act"] = "gelu".into()),
                "hidden_act",
            ),
            (
                with(|v| v["text_config"]["linear_key_head_dim"] = 64.into()),
                "linear_key_head_dim",
            ),
            (
                with(|v| v["text_config"]["linear_value_head_dim"] = 48.into()),
                "GDN shape",
            ),
            (
                with(|v| v["text_config"]["head_dim"] = 128.into()),
                "head_dim",
            ),
            (
                with(|v| v["text_config"]["num_hidden_layers"] = 23.into()),
                "layer_types has 24",
            ),
            (
                with(|v| v["text_config"]["layer_types"][0] = "sliding".into()),
                "layer_types[0]",
            ),
            (
                with(|v| v["text_config"]["attn_output_gate"] = false.into()),
                "attn_output_gate",
            ),
            (
                with(|v| v["tie_word_embeddings"] = false.into()),
                "tie_word_embeddings",
            ),
            (
                with(|v| v["text_config"]["rope_parameters"]["partial_rotary_factor"] = 0.3.into()),
                "partial_rotary_factor",
            ),
            (
                with(|v| v["text_config"]["rope_parameters"]["rope_type"] = "yarn".into()),
                "rope_type",
            ),
            (
                with(|v| v["text_config"]["mlp_only_layers"] = serde_json::json!([3])),
                "mlp_only",
            ),
            (
                with(|v| v["text_config"]["rms_norm_eps"] = 0.0.into()),
                "rms_norm_eps",
            ),
            (
                with(|v| {
                    v["text_config"]
                        .as_object_mut()
                        .unwrap()
                        .remove("vocab_size");
                }),
                "vocab_size is missing",
            ),
        ];
        for (json, needle) in cases {
            let err = ModelConfig::from_json(&json).unwrap_err().to_string();
            assert!(err.contains(needle), "expected {needle:?} in {err:?}");
        }
    }

    #[test]
    fn parses_qwen3_8b_dense_config_and_refuses_moe_and_unsupported() {
        let c = ModelConfig::from_json(QWEN3_8B).unwrap();
        assert_eq!(c.model_type, "qwen3");
        assert_eq!(c.tower_prefix, "model.");
        assert_eq!((c.hidden, c.intermediate, c.vocab), (4096, 12_288, 151_936));
        assert!(!c.attn_output_gate);
        assert!(!c.tie_word_embeddings);
        assert!(!c.zero_centered_rmsnorm);
        assert_eq!((c.n_gdn(), c.n_attention()), (0, 36));
        assert_eq!(
            (c.q_heads, c.kv_heads, c.head_dim, c.rotary_dim),
            (32, 8, 128, 128)
        );
        assert_eq!(c.attn_proj_widths(), [4096, 1024, 1024]);
        assert_eq!(c.attn_proj_width(), 6144);
        assert_eq!(c.rms_norm_w_offset(), 0.0);

        for key in [
            "num_experts",
            "moe_intermediate_size",
            "decoder_sparse_step",
            "num_experts_per_tok",
            "unexpected_key",
        ] {
            let mut v: Value = serde_json::from_str(QWEN3_8B).unwrap();
            v[key] = serde_json::json!(4);
            let err = ModelConfig::from_json(&v.to_string())
                .unwrap_err()
                .to_string();
            assert!(err.contains(key), "expected {key:?} in {err:?}");

            // Qwen 3.5 hybrid text_config
            let json_text = with(|v| v["text_config"][key] = serde_json::json!(4));
            let err = ModelConfig::from_json(&json_text).unwrap_err().to_string();
            assert!(
                err.contains(key),
                "hybrid text_config refusal should name {key}: {err:?}"
            );

            // Qwen 3.5 hybrid top-level
            let json_top = with(|v| v[key] = serde_json::json!(4));
            let err = ModelConfig::from_json(&json_top).unwrap_err().to_string();
            assert!(
                err.contains(key),
                "hybrid root refusal should name {key}: {err:?}"
            );
        }

        // Fail-closed on unknown model_type, quantized checkpoints, and unsupported head_dim.
        let bad_type = QWEN3_8B.replace(r#""qwen3""#, r#""llama""#);
        assert!(ModelConfig::from_json(&bad_type).is_err());

        let quant = QWEN3_8B.replace(
            r#""vocab_size": 151936"#,
            r#""vocab_size": 151936, "quantization_config": {"bits": 4}"#,
        );
        assert!(
            ModelConfig::from_json(&quant)
                .unwrap_err()
                .to_string()
                .contains("quantization_config")
        );

        let bad_hd = QWEN3_8B.replace(r#""head_dim": 128"#, r#""head_dim": 64"#);
        assert!(
            ModelConfig::from_json(&bad_hd)
                .unwrap_err()
                .to_string()
                .contains("head_dim")
        );
    }

    #[test]
    fn refuses_an_attention_projection_wider_than_the_kernels_column_index() {
        let wide = |heads: u32| {
            QWEN3_8B.replace(
                r#""num_attention_heads": 32"#,
                &format!(r#""num_attention_heads": {heads}"#),
            )
        };
        // (2^25 + 2 x 8) x 128 is just past u32::MAX; 2^24 heads fit.
        let err = ModelConfig::from_json(&wide(1 << 25))
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not fit u32"), "{err}");
        let c = ModelConfig::from_json(&wide(1 << 24)).unwrap();
        assert_eq!(c.attn_proj_width(), ((1 << 24) + 16) * 128);
    }
}
