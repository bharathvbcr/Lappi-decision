//! Fail-closed Hugging Face `config.json` parsing for `qd-cuda`.
//!
//! Unifies Qwen 3 dense (`model_type = "qwen3"`, untied or tied `lm_head`, QK-Norm before RoPE)
//! and Qwen 3.5 hybrid (`"qwen3_5"` / `"qwen3_5_text"`, GatedDeltaNet + gated full-attention)
//! through [`ojas_model::qwen35::parse_hf_qwen_config`].
//!
//! Refuses quantized checkpoints (`quantization` / `quantization_config`), unsupported model types,
//! unsupported GDN head grouping, and malformed configs fail-closed.

use std::path::Path;

use ojas_model::qwen35::{ParsedQwenConfig, Qwen35Spec, parse_hf_qwen_config};
use serde_json::Value;

use crate::error::{CudaServeError, Result};

/// Validated Qwen 3 dense or Qwen 3.5 hybrid checkpoint configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    parsed: ParsedQwenConfig,
}

impl ModelConfig {
    /// Read and validate `<snapshot>/config.json`.
    pub fn load(snapshot: &Path) -> Result<Self> {
        let path = snapshot.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| CudaServeError::Config(format!("{}: {e}", path.display())))?;
        Self::from_json(&text)
    }

    /// Parse and validate `config.json` text fail-closed.
    pub fn from_json(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text)
            .map_err(|e| CudaServeError::Config(format!("config.json is not JSON: {e}")))?;
        let tc = root.get("text_config").unwrap_or(&root);
        if !tc.is_object() {
            return Err(CudaServeError::Config(
                "text_config is not a JSON object".into(),
            ));
        }

        // Reject quantized checkpoints across all architectures with an explicit diagnostic.
        for key in ["quantization", "quantization_config"] {
            if root.get(key).is_some_and(|v| !v.is_null())
                || tc.get(key).is_some_and(|v| !v.is_null())
            {
                return Err(CudaServeError::Config(format!(
                    "config.json declares {key}; quantized checkpoints are refused"
                )));
            }
        }

        let parsed = parse_hf_qwen_config(text, false).map_err(CudaServeError::Config)?;
        if parsed.spec.has_gdn() && parsed.gdn_value_heads != parsed.spec.gdn_heads {
            return Err(CudaServeError::Config(format!(
                "linear_num_value_heads ({}) != linear_num_key_heads ({}); grouped GDN heads are unsupported",
                parsed.gdn_value_heads, parsed.spec.gdn_heads
            )));
        }
        Ok(Self { parsed })
    }

    pub fn parsed(&self) -> &ParsedQwenConfig {
        &self.parsed
    }

    pub fn spec(&self) -> &Qwen35Spec {
        &self.parsed.spec
    }

    pub fn tower_prefix(&self) -> &str {
        &self.parsed.tower_prefix
    }

    pub fn model_type(&self) -> &str {
        &self.parsed.model_type
    }

    pub fn vocab_size(&self) -> usize {
        self.parsed.spec.vocab
    }

    pub fn hidden_size(&self) -> usize {
        self.parsed.spec.hidden
    }

    pub fn is_qwen35(&self) -> bool {
        self.parsed.model_type != "qwen3"
    }

    pub fn model_family(&self) -> &'static str {
        if self.is_qwen35() { "qwen3.5" } else { "qwen3" }
    }

    pub fn identity_model_family(&self) -> &'static str {
        if self.is_qwen35() {
            "qwen3.5-2b-base"
        } else {
            "qwen3"
        }
    }

    pub fn tie_word_embeddings(&self) -> bool {
        self.parsed.spec.tie_word_embeddings
    }
}
