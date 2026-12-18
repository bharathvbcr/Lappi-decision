//! Fail-closed dense-only model architecture gate for `qd-preflight` and `qd-prereg-bind`.
//!
//! Delegates to `qd_export::layout::validate_dense_config_value` so the preflight binaries,
//! exporter, and span extractor share one canonical dual-family contract (`qwen3_5_hybrid` and
//! `qwen3_dense`) and reject any sparse or MoE checkpoint before GPU allocation starts.
//!
//! Tri-state discipline:
//! - No config path supplied -> `TriState::NotRun` (never `PASS`).
//! - Supplied config passes the dense-only gate -> `TriState::Ran { passed: true, .. }`.
//! - Supplied config is unreadable, malformed JSON, sparse, MoE, or unsupported ->
//!   `TriState::Ran { passed: false, .. }` (fail-closed).

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::tristate::TriState;

pub use qd_export::layout::{ModelFamily, validate_dense_config_value};

/// Validate a `config.json` path against the fail-closed dense-only architecture gate.
pub fn check_model_config(config_path: Option<&Path>) -> TriState {
    let Some(path) = config_path else {
        return TriState::not_run(
            "no --model-config was supplied, so the model architecture was not checked against \
             the dense-only gate",
        );
    };
    let raw = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => {
            return TriState::fail(format!(
                "model config {} could not be read: {e}",
                path.display()
            ));
        }
    };
    let root: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            return TriState::fail(format!(
                "model config {} is not valid JSON: {e}",
                path.display()
            ));
        }
    };
    match validate_dense_config_value(&root) {
        Ok(family) => TriState::pass(format!(
            "dense-only gate passed: {} ({})",
            family.as_str(),
            path.display()
        )),
        Err(why) => TriState::fail(format!("{}: {why}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct TmpConfig(std::path::PathBuf);
    impl TmpConfig {
        fn write(body: &str) -> Self {
            static N: AtomicU32 = AtomicU32::new(0);
            let path = std::env::temp_dir().join(format!(
                "qd-arch-gate-{}-{}.json",
                std::process::id(),
                N.fetch_add(1, Ordering::SeqCst)
            ));
            fs::write(&path, body).unwrap();
            Self(path)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TmpConfig {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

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

    const QWEN35_2B_HYBRID: &str = r#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2048
        }
    }"#;

    #[test]
    fn absent_model_config_is_not_run() {
        let state = check_model_config(None);
        assert!(!state.did_run());
        assert!(!state.is_pass());
    }

    #[test]
    fn dense_qwen3_8b_and_qwen35_2b_pass() {
        let c3 = TmpConfig::write(QWEN3_8B_DENSE);
        let s3 = check_model_config(Some(c3.path()));
        assert!(s3.is_pass(), "{s3:?}");

        let c35 = TmpConfig::write(QWEN35_2B_HYBRID);
        let s35 = check_model_config(Some(c35.path()));
        assert!(s35.is_pass(), "{s35:?}");
    }

    #[test]
    fn moe_and_sparse_fields_are_rejected_fail_closed() {
        let cases: &[(&str, &str)] = &[
            (
                r#"{"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"]}"#,
                "model_type",
            ),
            (
                r#"{"model_type": "qwen3", "architectures": ["Qwen3MoeForCausalLM"]}"#,
                "architectures",
            ),
            (
                r#"{"model_type": "qwen3", "num_experts": 128}"#,
                "num_experts",
            ),
            (
                r#"{"model_type": "qwen3", "num_experts_per_tok": 8}"#,
                "num_experts_per_tok",
            ),
            (
                r#"{"model_type": "qwen3", "moe_intermediate_size": 768}"#,
                "moe_intermediate_size",
            ),
            (
                r#"{"model_type": "qwen3", "decoder_sparse_step": 1}"#,
                "decoder_sparse_step",
            ),
            (
                r#"{"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "num_experts": 64}}"#,
                "text_config.num_experts",
            ),
            (r#"{"hidden_size": 4096}"#, "missing model_type"),
        ];
        for (body, needle) in cases {
            let cfg = TmpConfig::write(body);
            let s = check_model_config(Some(cfg.path()));
            assert!(
                s.did_run() && !s.is_pass(),
                "expected FAIL for {body}: {s:?}"
            );
            match s {
                TriState::Ran { detail, .. } => {
                    assert!(
                        detail.contains(needle),
                        "expected {needle:?} in failure detail: {detail:?}"
                    );
                }
                TriState::NotRun { .. } => panic!("expected Ran/FAIL"),
            }
        }
    }
}
