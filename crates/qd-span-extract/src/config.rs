//! Cross-platform dual-family configuration validation for `qd-span-extract`.
//!
//! Enforces the shared fail-closed dense-only gate (`qd_export::layout::Layout::from_config_json`)
//! before any Metal backend or weight loading runs, supporting both Qwen3.5 hybrid towers and
//! pure dense Qwen 3 layouts while rejecting sparse, MoE, or mismatched family configs.

use std::fs;
use std::path::Path;

pub use qd_export::layout::{Layout, ModelFamily};

/// Validated tower configuration parsed from a snapshot's `config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TowerConfig {
    pub layout: Layout,
}

impl TowerConfig {
    /// Parse and validate `config.json` text under the dual-family dense-only contract.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let layout = Layout::from_config_json(text).map_err(|r| format!("{r}"))?;
        Ok(Self { layout })
    }

    /// Read and validate a `config.json` file on disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn family(&self) -> ModelFamily {
        self.layout.family
    }

    pub fn hidden(&self) -> usize {
        self.layout.hidden
    }

    pub fn vocab(&self) -> usize {
        self.layout.vocab
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN3_8B_DENSE: &str = r#"{
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "head_dim": 128,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "tie_word_embeddings": false,
        "vocab_size": 151936
    }"#;

    #[test]
    fn accepts_dense_qwen3_8b_layout() {
        let cfg = TowerConfig::from_json_str(QWEN3_8B_DENSE).unwrap();
        assert_eq!(cfg.family(), ModelFamily::Qwen3Dense);
        assert_eq!(cfg.hidden(), 4096);
        assert_eq!(cfg.vocab(), 151936);
        assert_eq!(cfg.layout.tensor_prefix(), "model.");
        assert_eq!(cfg.layout.lm_head_shape(), Some(vec![151936, 4096]));
        let tensors = cfg.layout.text_tensors().unwrap();
        // 2 (embed + norm) + 36 * (5 mlp/norm + 6 self_attn) = 398 text tensors.
        assert_eq!(tensors.len(), 398);
        assert_eq!(
            tensors["layers.0.self_attn.q_proj.weight"],
            vec![4096, 4096]
        );
    }

    #[test]
    fn rejects_sparse_moe_and_mismatched_family_configs() {
        let cases = [
            (
                r#"{"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"], "num_experts": 128, "num_experts_per_tok": 8}"#,
                "model_type",
            ),
            (
                r#"{"model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936, "num_hidden_layers": 2, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "tie_word_embeddings": false, "num_experts": 64}"#,
                "num_experts",
            ),
            (
                r#"{"model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936, "num_hidden_layers": 2, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "tie_word_embeddings": false, "decoder_sparse_step": 1}"#,
                "decoder_sparse_step",
            ),
            (
                r#"{"model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936, "num_hidden_layers": 2, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "tie_word_embeddings": false, "layer_types": ["linear_attention", "full_attention"]}"#,
                "full_attention",
            ),
            (
                r#"{"model_type": "llama", "hidden_size": 4096}"#,
                "unsupported model_type",
            ),
        ];
        for (body, needle) in cases {
            let err = TowerConfig::from_json_str(body).unwrap_err();
            assert!(
                err.contains(needle),
                "expected {needle:?} in refusal: {err:?}"
            );
        }
    }
}
