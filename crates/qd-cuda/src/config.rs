//! Checkpoint `config.json` and safetensors validation for `qd-cuda`.
//!
//! Enforces the shared fail-closed Qwen 3 / 3.5 allowlist (`qd-export::layout::Layout`),
//! rejects quantized checkpoints (`quantization_config`, `.scales`, `.biases`, non-float dtypes),
//! and resolves single-file or sharded (`model.safetensors.index.json`) checkpoints.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use qd_export::layout::Layout;
use qd_export::safetensors::SafeTensorsFile;
use serde_json::Value;

use crate::error::{CudaError, Result};

/// Allowed dense float dtypes for serving weights.
const ALLOWED_DTYPES: [&str; 3] = ["BF16", "F16", "F32"];

/// Validated checkpoint metadata for `qd-cuda`.
#[derive(Debug, Clone)]
pub struct CudaModelConfig {
    pub model_type: String,
    pub tower_prefix: String,
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub n_layers: usize,
    pub has_gdn: bool,
    pub attn_output_gate: bool,
    pub tie_word_embeddings: bool,
    pub zero_centered_rmsnorm: bool,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
}

impl CudaModelConfig {
    /// Load and validate `<snapshot>/config.json` under the fail-closed Qwen 3 / 3.5 allowlist.
    pub fn load(snapshot: &Path) -> Result<Self> {
        let path = snapshot.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| CudaError::Config(format!("{}: {e}", path.display())))?;
        Self::from_json(&text)
    }

    /// Parse and validate `config.json` text.
    pub fn from_json(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text)
            .map_err(|e| CudaError::Config(format!("config.json is not valid JSON: {e}")))?;
        let obj = root
            .as_object()
            .ok_or_else(|| CudaError::Config("config.json root is not a JSON object".into()))?;

        // Explicitly reject quantization_config before allowlist parsing for a clear error.
        if obj.contains_key("quantization_config")
            || obj
                .get("text_config")
                .and_then(Value::as_object)
                .is_some_and(|tc| tc.contains_key("quantization_config"))
        {
            return Err(CudaError::Config(
                "quantization_config is refused; qd-cuda serves only unquantized BF16/F16/F32 checkpoints".into(),
            ));
        }

        let layout = Layout::from_config_json(text).map_err(|e| CudaError::Config(e.detail))?;
        let tc = obj
            .get("text_config")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let max_position_embeddings = tc
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(32_768);

        Ok(Self {
            model_type: layout.model_type.clone(),
            tower_prefix: layout.tower_prefix.clone(),
            hidden: layout.hidden,
            intermediate: layout.intermediate,
            vocab: layout.vocab,
            n_layers: layout.layer_kinds.len(),
            has_gdn: layout.has_gdn(),
            attn_output_gate: layout.attn_output_gate,
            tie_word_embeddings: layout.tie_word_embeddings,
            zero_centered_rmsnorm: layout.zero_centered_rmsnorm,
            q_heads: layout.q_heads,
            kv_heads: layout.kv_heads,
            head_dim: layout.head_dim,
            max_position_embeddings,
        })
    }

    /// True when this checkpoint is pure dense Qwen 3 (no GDN layers, ungated attention).
    pub fn is_qwen3_dense(&self) -> bool {
        self.model_type == "qwen3" && !self.has_gdn && !self.attn_output_gate
    }
}

/// Resolve all safetensors shard files belonging to `snapshot`, validate that none contain packed
/// quantization tensors (`.scales`/`.biases`) or non-float dtypes, and compute a deterministic
/// SHA-256 weight-manifest hash.
pub fn validate_and_hash_weights(snapshot: &Path, cfg: &CudaModelConfig) -> Result<String> {
    let files = resolve_weight_files(snapshot, &cfg.tower_prefix, !cfg.tie_word_embeddings)?;
    let mut seen_names = BTreeSet::new();
    let mut manifest_bytes = Vec::new();

    for path in &files {
        let st = SafeTensorsFile::open(path).map_err(|r| CudaError::Weights(r.detail))?;
        for (name, tensor) in st.tensors() {
            if name.ends_with(".scales") || name.ends_with(".biases") {
                return Err(CudaError::Weights(format!(
                    "{}: packed/quantized tensor `{name}` is refused; qd-cuda serves only dense BF16/F16/F32 checkpoints",
                    path.display()
                )));
            }
            if !ALLOWED_DTYPES.contains(&tensor.dtype.as_str()) {
                return Err(CudaError::Weights(format!(
                    "{}: tensor `{name}` has dtype `{}` (allowed: {ALLOWED_DTYPES:?})",
                    path.display(),
                    tensor.dtype.as_str()
                )));
            }
            if !seen_names.insert(name.clone()) {
                return Err(CudaError::Weights(format!(
                    "{}: duplicate tensor `{name}` across shards",
                    path.display()
                )));
            }
            manifest_bytes.extend_from_slice(name.as_bytes());
            manifest_bytes.push(0);
            manifest_bytes.extend_from_slice(tensor.dtype.as_str().as_bytes());
            manifest_bytes.push(0);
            for &dim in &tensor.shape {
                manifest_bytes.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            manifest_bytes.push(0xff);
        }
    }

    Ok(qd_runtime::hex(&qd_runtime::sha256(&manifest_bytes)))
}

/// Resolve single-file `model.safetensors` or sharded `model.safetensors.index.json` files.
pub fn resolve_weight_files(
    snapshot: &Path,
    tower_prefix: &str,
    include_lm_head: bool,
) -> Result<Vec<PathBuf>> {
    let index = snapshot.join("model.safetensors.index.json");
    if index.is_file() {
        let text = std::fs::read_to_string(&index)
            .map_err(|e| CudaError::Weights(format!("{}: {e}", index.display())))?;
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| CudaError::Weights(format!("{}: {e}", index.display())))?;
        let map = v
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                CudaError::Weights(format!("{}: missing weight_map", index.display()))
            })?;
        let mut files: Vec<&str> = map
            .iter()
            .filter(|(k, _)| {
                k.starts_with(tower_prefix) || (include_lm_head && k.as_str() == "lm_head.weight")
            })
            .filter_map(|(_, f)| f.as_str())
            .collect();
        files.sort_unstable();
        files.dedup();
        if files.is_empty() {
            return Err(CudaError::Weights(format!(
                "{}: weight_map contains no tensors under prefix `{tower_prefix}`",
                index.display()
            )));
        }
        return Ok(files.into_iter().map(|f| snapshot.join(f)).collect());
    }
    let single = snapshot.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    Err(CudaError::Weights(format!(
        "{}: neither model.safetensors.index.json nor model.safetensors exists",
        snapshot.display()
    )))
}
