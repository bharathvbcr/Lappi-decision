//! `qd-span-extract`: span features of a Lappi tower on ojas's Metal Qwen3.5 forward.
//!
//! The ojas replacement for the PyTorch MPS forward in
//! `AUDIT/wsp-span-head-2026-11-08/extract.py`. Per span row it caches the final-norm hidden
//! row at the query and at every distinct line start, and decodes two span heads on them,
//! in the same on-disk layout ([`cache`]), so `score.py` and [`compare`] read an ojas cache
//! and a torch cache alike.
//!
//! * [`plan`]: batches that share one padded width (the port of span_refit_extract's planner).
//! * [`cache`]: the layout, the resumable writer and the reader.
//! * [`heads`]: the shipped head (A0) and seed 1's head (A1), and the decode rule.
//! * [`compare`]: an ojas cache against a torch cache, under a pre-registration's thresholds.
//! * [`posting`]: one feature vector per job posting, read by all four choice slots.
//! * [`posting_arm`]: the rendered posting, the probe tops, and the cache writer both sides use.
//! * [`ready`]: that vector against a torch cache, under the span pre-registration's relative-L2 bound.
//! * `tower`, `extract` and `posting_forward` (macOS only, where tessl builds): the forwards.
//!
//! Rows come through qd-train's shard door, so rule 3 (no held-out data) is enforced here
//! exactly as in the trainer.

pub mod cache;
pub mod compare;
pub mod heads;
pub mod plan;
pub mod posting;
pub mod posting_arm;
pub mod precision;
pub mod ready;

#[cfg(target_os = "macos")]
pub mod extract;
#[cfg(target_os = "macos")]
pub mod posting_features;
#[cfg(target_os = "macos")]
pub mod posting_forward;
#[cfg(target_os = "macos")]
pub mod ready_rows;
#[cfg(target_os = "macos")]
pub mod tower;

/// Refuse any checkpoint config outside the dense Qwen3 / Qwen3.5 family (including MoE and
/// non-Qwen3 families) before touching `ojas-qwen35` or Metal.
pub fn require_dense_qwen_config_file(config: &std::path::Path) -> Result<(), String> {
    let text = std::fs::read_to_string(config).map_err(|e| format!("{}: {e}", config.display()))?;
    qd_export::layout::require_dense_qwen_config_json(&text)
        .map_err(|e| format!("{}: {}", config.display(), e.detail))
}

#[cfg(test)]
mod arch_guard_tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    fn write_cfg(body: &str) -> std::path::PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qd-span-extract-arch-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn accepts_qwen35_2b_base_config() {
        let p = write_cfg(include_str!(
            "../../qd-export/tests/fixtures/qwen35_2b_base_config.json"
        ));
        assert!(require_dense_qwen_config_file(&p).is_ok());
        // Also verify Layout::from_config_json accepts the real Qwen3.5-2B-Base fixture.
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(qd_export::layout::Layout::from_config_json(&text).is_ok());
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
    }

    #[test]
    fn accepts_dense_qwen3_and_refuses_moe_and_non_qwen3_configs() {
        let qwen3 = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151_936,
            "tie_word_embeddings": false
        })
        .to_string();
        let p = write_cfg(&qwen3);
        assert!(
            require_dense_qwen_config_file(&p).is_ok(),
            "dense qwen3 config must be accepted"
        );
        let layout = qd_export::layout::Layout::from_config_json(&qwen3)
            .expect("qd-export reads a Qwen 3 dense config");
        assert_eq!(layout.model_type, "qwen3");
        assert!(!layout.has_gdn(), "a dense Qwen 3 layout has no GDN layer");
        let _ = std::fs::remove_dir_all(p.parent().unwrap());

        let moe = serde_json::json!({
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "num_experts": 128,
            "num_experts_per_tok": 8
        })
        .to_string();
        let p_moe = write_cfg(&moe);
        let err_moe = require_dense_qwen_config_file(&p_moe).unwrap_err();
        assert!(err_moe.contains("MoE"), "unexpected MoE refusal: {err_moe}");
        let _ = std::fs::remove_dir_all(p_moe.parent().unwrap());

        let qwen3_with_experts = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "num_experts": 64
        })
        .to_string();
        let p_exp = write_cfg(&qwen3_with_experts);
        let err_exp = require_dense_qwen_config_file(&p_exp).unwrap_err();
        assert!(
            err_exp.contains("MoE"),
            "unexpected num_experts refusal: {err_exp}"
        );
        let _ = std::fs::remove_dir_all(p_exp.parent().unwrap());

        let llama = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 4096
        })
        .to_string();
        let p_llama = write_cfg(&llama);
        let err_llama = require_dense_qwen_config_file(&p_llama).unwrap_err();
        assert!(
            err_llama.contains("llama"),
            "unexpected non-Qwen3 refusal: {err_llama}"
        );
        let _ = std::fs::remove_dir_all(p_llama.parent().unwrap());
    }
}
