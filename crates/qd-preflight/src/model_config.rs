//! Dense-only model config validation: reject sparse and MoE checkpoints before a run starts.
//!
//! Both `qd-preflight` and `qd-prereg-bind` call [`check_dense_model_config`] so there is one
//! implementation of the dense-only gate rather than two that can drift.
//!
//! Tri-state discipline:
//! * `None` (no config path supplied) or an unreadable/absent file -> [`TriState::NotRun`],
//!   never `Pass`.
//! * Malformed JSON, missing `model_type`, or any MoE / sparse expert indicator ->
//!   [`TriState::Ran`] with `passed: false` (fail closed).
//! * A valid dense config (e.g. `Qwen/Qwen3-8B` or `Qwen/Qwen3.5-2B-Base`) with no sparse or
//!   MoE markers -> [`TriState::Ran`] with `passed: true`.

use std::path::Path;

use serde_json::Value;

use crate::tristate::TriState;

/// Numeric config keys whose non-zero presence indicates a sparse or MoE architecture.
const MOE_NUMERIC_KEYS: [&str; 5] = [
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "decoder_sparse_step",
    "num_local_experts",
];

fn has_moe_marker(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("moe") || lower.contains("sparse")
}

fn inspect_object(obj: &serde_json::Map<String, Value>, scope: &str, reasons: &mut Vec<String>) {
    if let Some(mt) = obj.get("model_type") {
        match mt.as_str() {
            Some(s) if !s.trim().is_empty() => {
                if has_moe_marker(s) {
                    reasons.push(format!(
                        "{scope}model_type={s:?} declares a sparse/MoE model"
                    ));
                }
            }
            other => {
                reasons.push(format!(
                    "{scope}model_type is {other:?}, not a non-empty string"
                ));
            }
        }
    }

    if let Some(archs) = obj.get("architectures") {
        match archs.as_array() {
            Some(items) => {
                for (i, item) in items.iter().enumerate() {
                    match item.as_str() {
                        Some(s) if !s.trim().is_empty() => {
                            if has_moe_marker(s) {
                                reasons.push(format!(
                                    "{scope}architectures[{i}]={s:?} declares a sparse/MoE model"
                                ));
                            }
                        }
                        other => {
                            reasons.push(format!(
                                "{scope}architectures[{i}] is {other:?}, not a non-empty string"
                            ));
                        }
                    }
                }
            }
            None => {
                reasons.push(format!("{scope}architectures is {archs}, not an array"));
            }
        }
    }

    for key in MOE_NUMERIC_KEYS {
        if let Some(val) = obj.get(key) {
            match val {
                Value::Null => {}
                Value::Number(n) if n.as_u64() == Some(0) => {}
                other => {
                    reasons.push(format!(
                        "{scope}{key}={other} declares sparse/MoE routing (dense-only gate)"
                    ));
                }
            }
        }
    }
}

/// Validate a parsed `config.json` value against the dense-only contract.
pub fn validate_dense_config_value(root: &Value) -> Result<String, String> {
    let Some(obj) = root.as_object() else {
        return Err("config.json root is not a JSON object".to_owned());
    };

    let mut reasons = Vec::new();
    inspect_object(obj, "", &mut reasons);

    let text_obj = match obj.get("text_config") {
        None | Some(Value::Null) => None,
        Some(Value::Object(tc)) => {
            inspect_object(tc, "text_config.", &mut reasons);
            Some(tc)
        }
        Some(other) => {
            reasons.push(format!("text_config is {other}, not a JSON object"));
            None
        }
    };

    let root_mt = obj.get("model_type").and_then(Value::as_str);
    let text_mt = text_obj
        .and_then(|tc| tc.get("model_type"))
        .and_then(Value::as_str);
    let primary_mt = root_mt.or(text_mt);
    if primary_mt.is_none() {
        reasons.push(
            "config.json states no model_type at top level or text_config; failing closed"
                .to_owned(),
        );
    }

    if !reasons.is_empty() {
        return Err(format!(
            "model config rejected by dense-only gate: {}",
            reasons.join("; ")
        ));
    }

    Ok(format!(
        "dense model_type={:?} with no sparse/MoE fields",
        primary_mt.unwrap_or("unknown")
    ))
}

/// Inspect `config_path` (either a `config.json` file or a snapshot directory containing one)
/// and verify that it describes a dense, non-MoE model.
pub fn check_dense_model_config(config_path: Option<&Path>) -> TriState {
    let Some(path) = config_path else {
        return TriState::not_run(
            "no --model-config was given, so no checkpoint config.json was inspected for \
             sparse/MoE architecture",
        );
    };
    let resolved = if path.is_dir() {
        path.join("config.json")
    } else {
        path.to_path_buf()
    };
    if !resolved.exists() {
        return TriState::not_run(format!(
            "model config {} does not exist; nothing was verified",
            resolved.display()
        ));
    }
    let raw = match std::fs::read_to_string(&resolved) {
        Ok(s) => s,
        Err(e) => {
            return TriState::not_run(format!(
                "could not read model config {}: {e}",
                resolved.display()
            ));
        }
    };
    let value: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            return TriState::fail(format!(
                "model config {} is not valid JSON: {e}",
                resolved.display()
            ));
        }
    };
    match validate_dense_config_value(&value) {
        Ok(detail) => TriState::pass(format!("{}: {detail}", resolved.display())),
        Err(detail) => TriState::fail(format!("{}: {detail}", resolved.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU32, Ordering};

    fn scratch_file(body: &str) -> std::path::PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qd-model-config-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("config.json");
        std::fs::write(&file, body).unwrap();
        file
    }

    fn qwen3_8b_config() -> Value {
        json!({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936,
            "tie_word_embeddings": false
        })
    }

    #[test]
    fn absent_model_config_reports_not_run_never_pass() {
        let s = check_dense_model_config(None);
        assert!(!s.did_run(), "absent config must not run");
        assert!(!s.is_pass(), "absent config must never pass");
    }

    #[test]
    fn dense_qwen3_8b_config_passes() {
        let path = scratch_file(&qwen3_8b_config().to_string());
        let s = check_dense_model_config(Some(&path));
        assert!(s.is_pass(), "expected dense Qwen3-8B to pass, got {s:?}");
        // Also passes when given the snapshot directory containing config.json.
        let s_dir = check_dense_model_config(Some(path.parent().unwrap()));
        assert!(
            s_dir.is_pass(),
            "expected snapshot dir to pass, got {s_dir:?}"
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn rejects_every_moe_and_sparse_indicator() {
        let cases: Vec<(&str, Value)> = vec![
            (
                "model_type qwen3_moe",
                json!({"model_type": "qwen3_moe", "architectures": ["Qwen3ForCausalLM"]}),
            ),
            (
                "nested text_config.model_type qwen3_5_moe_text",
                json!({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_moe_text"}}),
            ),
            (
                "architectures Qwen3MoeForCausalLM",
                json!({"model_type": "qwen3", "architectures": ["Qwen3MoeForCausalLM"]}),
            ),
            (
                "num_experts",
                json!({"model_type": "qwen3", "num_experts": 128}),
            ),
            (
                "num_experts_per_tok",
                json!({"model_type": "qwen3", "num_experts_per_tok": 8}),
            ),
            (
                "moe_intermediate_size",
                json!({"model_type": "qwen3", "moe_intermediate_size": 768}),
            ),
            (
                "decoder_sparse_step",
                json!({"model_type": "qwen3", "decoder_sparse_step": 1}),
            ),
            (
                "nested text_config.num_experts",
                json!({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "num_experts": 64}}),
            ),
            ("missing model_type", json!({"hidden_size": 4096})),
        ];

        for (label, cfg) in cases {
            let path = scratch_file(&cfg.to_string());
            let s = check_dense_model_config(Some(&path));
            assert!(
                s.did_run() && !s.is_pass(),
                "{label}: expected Ran(passed=false), got {s:?}"
            );
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        }
    }
}
