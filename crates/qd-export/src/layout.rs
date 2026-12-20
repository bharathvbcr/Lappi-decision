//! `config.json` -> the exact tensor set, and shapes, the serving loader reads.
//!
//! The loader is qd-metal. It opens `<dir>/config.json` (`config.rs:87-92`), then
//! `<dir>/model.safetensors` (`model.rs:870-901`), and requires the `model.language_model.*`
//! tensors to be exactly the set the forward pass reads (`weights.rs:199-260`), each at the shape
//! `prepare_layer` and `Model::load` expect (`weights.rs:132-197`, `model.rs:328-345`). This
//! module derives that set and those shapes from the config, by the same arithmetic. It checks
//! only what decides the **layout**:
//!
//! * the sizes and `layer_types` (which mixer, hence which tensors, each layer has);
//! * `tie_word_embeddings` true (no `lm_head` tensor; the loader reads the top-level flag first,
//!   then `text_config`'s, `config.rs:154-161`, and so does this);
//! * `attention_bias` false (no bias tensors), `attn_output_gate` true (`q_proj` is `2 x` wide),
//!   and no `mlp_only_layers` (every layer has a mixer).
//!
//! It does **not** re-check qd-metal's kernel-only constraints (`head_dim == 256`,
//! `linear_key_head_dim == 128`, the GDN and rope rules, `config.rs:169-226`). Those are tessl's,
//! not the layout's. A release's `config.json` is the base snapshot's, copied byte for byte, and
//! the real Qwen3.5-2B-Base config passes them (`config.rs:339-349`); the round-trip test runs
//! qd-metal's own `ModelConfig` over the export to keep it so. Re-implementing them here would be
//! a second copy of tessl's limits that could drift from the first.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::refusal::{Refusal, RefusalKind, Result};

/// The loader's prefix for a wrapped Qwen 3.5 text tower (`qd-metal/src/weights.rs`;
/// `python/qd_train/backbone.py`).
pub const TEXT_PREFIX: &str = "model.language_model.";
/// The loader's prefix for a flat text-only checkpoint (`"qwen3"` dense or flat `"qwen3_5_text"`).
pub const FLAT_TEXT_PREFIX: &str = "model.";
/// Root untied language-modeling head tensor name (`tie_word_embeddings = false`).
pub const LM_HEAD_TENSOR: &str = "lm_head.weight";
/// Upper bound on `num_hidden_layers` to prevent unbounded allocation on untrusted configs.
pub const QWEN_MAX_HIDDEN_LAYERS: usize = 1024;
/// The averaged checkpoint's prefix for the tower (`tools/ckpt_average.py:56`, `:168`).
pub const TOWER_PREFIX: &str = "tower.";
/// The averaged checkpoint's prefix for the span pointer head.
pub const SPAN_PREFIX: &str = "span_head.";
/// The averaged checkpoint's prefix for the 17-row readout delta (`qd_train.lora.AnswerRowDelta`,
/// `tools/ckpt_average.py`'s `d17` tree).
pub const D17_PREFIX: &str = "d17.";
/// The one tensor in the D17 tree, and in the release's `d17.safetensors`
/// (`AnswerRowDelta.delta`).
pub const D17_TENSOR: &str = "delta";
/// The readout's rows: 16 option letters and the reserved noul row, as
/// `qd_runtime::render::OPTION_LETTERS` plus `NOUL_LETTER` (AUDIT/lora-2b-2026-10-09, D2).
pub const D17_ROWS: usize = 17;

/// Root keys of a wrapped `Qwen3_5ForConditionalGeneration` config (shared across all 6 parsers).
pub const QWEN_ROOT_READ: &[&str] = &[
    "image_token_id",
    "model_type",
    "text_config",
    "tie_word_embeddings",
    "video_token_id",
    "vision_end_token_id",
    "vision_start_token_id",
];

/// Inert root keys of a wrapped `Qwen3_5ForConditionalGeneration` config.
pub const QWEN_ROOT_INERT: &[&str] = &[
    "architectures",
    "dtype",
    "torch_dtype",
    "transformers_version",
    "vision_config",
];

/// Text-config keys read or validated (shared across all 6 parsers; excludes sparse MoE keys).
pub const QWEN_TEXT_READ: &[&str] = &[
    "attention_bias",
    "attention_dropout",
    "attn_output_gate",
    "full_attention_interval",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "intermediate_size",
    "layer_types",
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_value_head_dim",
    "mamba_ssm_dtype",
    "max_position_embeddings",
    "mlp_only_layers",
    "model_type",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "partial_rotary_factor",
    "rms_norm_eps",
    "rope_parameters",
    "rope_scaling",
    "rope_theta",
    "rope_type",
    "sliding_window",
    "tie_word_embeddings",
    "use_sliding_window",
    "vocab_size",
];

/// Inert text-config keys (shared across all 6 parsers).
pub const QWEN_TEXT_INERT: &[&str] = &[
    "architectures",
    "bos_token_id",
    "dtype",
    "eos_token_id",
    "initializer_range",
    "max_window_layers",
    "mtp_num_hidden_layers",
    "mtp_use_dedicated_embeddings",
    "pad_token_id",
    "torch_dtype",
    "transformers_version",
    "use_cache",
];

/// Allowed keys inside `rope_parameters`.
pub const QWEN_ROPE_KEYS: &[&str] = &[
    "mrope_interleaved",
    "mrope_section",
    "partial_rotary_factor",
    "rope_theta",
    "rope_type",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// `linear_attention`: the gated delta net.
    Gdn,
    /// `full_attention`.
    Attention,
}

/// The shapes and capability flags the config implies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub model_type: String,
    pub tower_prefix: String,
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub layer_kinds: Vec<LayerKind>,
    pub attn_output_gate: bool,
    pub tie_word_embeddings: bool,
    pub zero_centered_rmsnorm: bool,
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_k_dim: usize,
    pub gdn_v_dim: usize,
    pub conv_kernel: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

fn config_err(msg: impl Into<String>) -> Refusal {
    Refusal::new(RefusalKind::Config, msg)
}

fn refuse_unknown_keys(
    obj: &serde_json::Map<String, Value>,
    read: &[&str],
    inert: &[&str],
    where_: &str,
) -> Result<()> {
    for key in obj.keys() {
        if !read.contains(&key.as_str()) && !inert.contains(&key.as_str()) {
            return Err(config_err(format!(
                "{where_}.{key} is not a supported key; refusing rather than ignoring it"
            )));
        }
    }
    Ok(())
}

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

fn check_qwen35_scope(obj: &serde_json::Map<String, Value>, scope: &str) -> Result<()> {
    for key in MOE_NUMERIC_KEYS {
        if let Some(val) = obj.get(key) {
            let is_absent_or_zero = matches!(val, Value::Null)
                || matches!(val, Value::Number(n) if n.as_u64() == Some(0));
            if !is_absent_or_zero {
                return Err(config_err(format!(
                    "unsupported model architecture family ({scope}{key}={val}): native Rust \
                     Metal export and serving support only dense Qwen3.5 checkpoints, not MoE \
                     or sparse models"
                )));
            }
        }
    }
    if let Some(mt) = obj.get("model_type") {
        match mt.as_str() {
            Some("qwen3_5" | "qwen3_5_text") => {}
            Some(other) => {
                return Err(config_err(format!(
                    "unsupported model architecture family ({scope}model_type={other:?}): native \
                     Rust Metal export and serving support only Qwen3.5 checkpoints \
                     (qwen3_5 / qwen3_5_text)"
                )));
            }
            None => {
                return Err(config_err(format!(
                    "unsupported model architecture family ({scope}model_type={mt}): expected \
                     qwen3_5 or qwen3_5_text"
                )));
            }
        }
    }
    if let Some(archs) = obj.get("architectures") {
        let items = archs.as_array().ok_or_else(|| {
            config_err(format!(
                "unsupported model architecture family ({scope}architectures={archs} is not an array)"
            ))
        })?;
        for (i, item) in items.iter().enumerate() {
            let name = item.as_str().ok_or_else(|| {
                config_err(format!(
                    "unsupported model architecture family ({scope}architectures[{i}]={item} is not a string)"
                ))
            })?;
            if has_moe_marker(name) || !name.starts_with("Qwen3_5") {
                return Err(config_err(format!(
                    "unsupported model architecture family ({scope}architectures[{i}]={name:?}): \
                     native Rust Metal export and serving support only Qwen3.5 checkpoints"
                )));
            }
        }
    }
    Ok(())
}

/// Verify that `config.json` describes a dense Qwen3.5 checkpoint (refusing dense Qwen 3, MoE,
/// and other unsupported model families with an explicit message).
pub fn require_qwen35_config_json(text: &str) -> Result<()> {
    let root: Value = serde_json::from_str(text)
        .map_err(|e| config_err(format!("config.json is not JSON: {e}")))?;
    let tc = root.get("text_config").unwrap_or(&root);
    let Some(root_obj) = root.as_object() else {
        return Err(config_err("text_config is not an object"));
    };
    let Some(tc_obj) = tc.as_object() else {
        return Err(config_err("text_config is not an object"));
    };
    check_qwen35_scope(root_obj, "")?;
    if !std::ptr::eq(root_obj, tc_obj) {
        check_qwen35_scope(tc_obj, "text_config.")?;
    }
    Ok(())
}

fn check_dense_qwen_scope(obj: &serde_json::Map<String, Value>, scope: &str) -> Result<()> {
    for key in MOE_NUMERIC_KEYS {
        if let Some(val) = obj.get(key) {
            let is_absent_or_zero = matches!(val, Value::Null)
                || matches!(val, Value::Number(n) if n.as_u64() == Some(0));
            if !is_absent_or_zero {
                return Err(config_err(format!(
                    "unsupported model architecture family ({scope}{key}={val}): native Rust \
                     Metal export and serving support only dense Qwen3 / Qwen3.5 checkpoints, \
                     not MoE or sparse models"
                )));
            }
        }
    }
    if let Some(mt) = obj.get("model_type") {
        match mt.as_str() {
            Some("qwen3" | "qwen3_5" | "qwen3_5_text") => {}
            Some(other) => {
                let moe_note = if has_moe_marker(other) {
                    " (MoE or sparse models are refused)"
                } else {
                    ""
                };
                return Err(config_err(format!(
                    "unsupported model architecture family ({scope}model_type={other:?}): native \
                     Rust Metal export and serving support only dense Qwen3 / Qwen3.5 checkpoints \
                     (qwen3 / qwen3_5 / qwen3_5_text){moe_note}"
                )));
            }
            None => {
                return Err(config_err(format!(
                    "unsupported model architecture family ({scope}model_type={mt}): expected \
                     qwen3, qwen3_5, or qwen3_5_text"
                )));
            }
        }
    }
    if let Some(archs) = obj.get("architectures") {
        let items = archs.as_array().ok_or_else(|| {
            config_err(format!(
                "unsupported model architecture family ({scope}architectures={archs} is not an array)"
            ))
        })?;
        for (i, item) in items.iter().enumerate() {
            let name = item.as_str().ok_or_else(|| {
                config_err(format!(
                    "unsupported model architecture family ({scope}architectures[{i}]={item} is not a string)"
                ))
            })?;
            let is_dense_qwen3 = name.starts_with("Qwen3For") || name.starts_with("Qwen3_5");
            if has_moe_marker(name) || !is_dense_qwen3 {
                return Err(config_err(format!(
                    "unsupported model architecture family ({scope}architectures[{i}]={name:?}): \
                     native Rust Metal export and serving support only dense Qwen3 / Qwen3.5 \
                     checkpoints, not MoE or sparse models"
                )));
            }
        }
    }
    Ok(())
}

/// Verify that `config.json` describes a dense Qwen3 or Qwen3.5 checkpoint (refusing MoE,
/// sparse, and other unsupported model families with an explicit message).
pub fn require_dense_qwen_config_json(text: &str) -> Result<()> {
    let root: Value = serde_json::from_str(text)
        .map_err(|e| config_err(format!("config.json is not JSON: {e}")))?;
    let tc = root.get("text_config").unwrap_or(&root);
    let Some(root_obj) = root.as_object() else {
        return Err(config_err("text_config is not an object"));
    };
    let Some(tc_obj) = tc.as_object() else {
        return Err(config_err("text_config is not an object"));
    };
    check_dense_qwen_scope(root_obj, "")?;
    if !std::ptr::eq(root_obj, tc_obj) {
        check_dense_qwen_scope(tc_obj, "text_config.")?;
    }
    Ok(())
}
fn positive(tc: &Value, key: &str) -> Result<usize> {
    let v = tc
        .get(key)
        .ok_or_else(|| config_err(format!("text_config.{key} is missing")))?
        .as_u64()
        .ok_or_else(|| config_err(format!("text_config.{key} is not a non-negative integer")))?;
    let v = usize::try_from(v)
        .map_err(|_| config_err(format!("text_config.{key} = {v} overflows usize")))?;
    if v == 0 {
        return Err(config_err(format!("text_config.{key} is zero")));
    }
    Ok(v)
}

fn mul(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| config_err(format!("{what} overflows usize")))
}

impl Layout {
    /// True if at least one layer uses Gated Delta Net (`linear_attention`).
    pub fn has_gdn(&self) -> bool {
        self.layer_kinds.contains(&LayerKind::Gdn)
    }

    /// True if this is a pure dense attention decoder (`qwen3`: no GDN, no output gate, plain RMSNorm).
    pub fn is_pure_dense(&self) -> bool {
        !self.has_gdn() && !self.attn_output_gate && !self.zero_centered_rmsnorm
    }

    /// Parse and validate under the shared fail-closed Qwen 3 / 3.5 allowlist.
    ///
    /// Supports both wrapped Qwen 3.5 (`model_type: "qwen3_5"` with `text_config`), flat
    /// Qwen 3.5 (`model_type: "qwen3_5_text"`), and flat Qwen 3 dense (`model_type: "qwen3"`).
    /// Any unknown key — including sparse MoE keys (`num_experts`, `moe_intermediate_size`,
    /// `decoder_sparse_step`, `num_experts_per_tok`) — is refused by name.
    pub fn from_config_json(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text)
            .map_err(|e| config_err(format!("config.json is not JSON: {e}")))?;
        let root_obj = root
            .as_object()
            .ok_or_else(|| config_err("config.json root is not an object"))?;

        let has_wrapper = root_obj.contains_key("text_config");
        let (tc, tc_obj, tower_prefix, where_) = if has_wrapper {
            refuse_unknown_keys(root_obj, QWEN_ROOT_READ, QWEN_ROOT_INERT, "config")?;
            if let Some(mt) = root_obj.get("model_type")
                && mt.as_str() != Some("qwen3_5")
            {
                return Err(config_err(format!(
                    "config.model_type is {mt}; expected \"qwen3_5\" with a text_config"
                )));
            }
            let tc = &root_obj["text_config"];
            let tc_obj = tc
                .as_object()
                .ok_or_else(|| config_err("text_config is not an object"))?;
            (tc, tc_obj, TEXT_PREFIX.to_string(), "text_config")
        } else {
            (&root, root_obj, FLAT_TEXT_PREFIX.to_string(), "config")
        };

        refuse_unknown_keys(tc_obj, QWEN_TEXT_READ, QWEN_TEXT_INERT, where_)?;

        if let Some(rope) = tc_obj.get("rope_parameters") {
            let rope_obj = rope
                .as_object()
                .ok_or_else(|| config_err(format!("{where_}.rope_parameters is not an object")))?;
            refuse_unknown_keys(rope_obj, QWEN_ROPE_KEYS, &[], "rope_parameters")?;
        }

        let (model_type, is_qwen3_dense) = match tc_obj.get("model_type").and_then(Value::as_str) {
            Some("qwen3") => {
                if has_wrapper {
                    return Err(config_err(
                        "text_config.model_type \"qwen3\" cannot be wrapped in qwen3_5",
                    ));
                }
                ("qwen3".to_string(), true)
            }
            Some("qwen3_5_text") => ("qwen3_5_text".to_string(), false),
            None if has_wrapper => ("qwen3_5_text".to_string(), false),
            other => {
                return Err(config_err(format!(
                    "{where_}.model_type is {other:?}; expected \"qwen3\" or \"qwen3_5_text\""
                )));
            }
        };

        // Fixed semantic checks
        if let Some(bias) = tc_obj.get("attention_bias")
            && bias.as_bool() != Some(false)
        {
            return Err(config_err(format!(
                "text_config.attention_bias is {bias}; the loader's layout needs false (no bias tensors)"
            )));
        }
        if let Some(sw) = tc_obj.get("use_sliding_window")
            && sw.as_bool() != Some(false)
        {
            return Err(config_err(format!(
                "{where_}.use_sliding_window is {sw}; sliding window attention is not implemented"
            )));
        }
        if let Some(sw) = tc_obj.get("sliding_window") {
            let allowed_inert = is_qwen3_dense
                && tc_obj.get("use_sliding_window").and_then(Value::as_bool) == Some(false);
            if !sw.is_null() && !allowed_inert {
                return Err(config_err(format!(
                    "{where_}.sliding_window is {sw}; sliding window attention is not implemented"
                )));
            }
        }
        if let Some(rs) = tc_obj.get("rope_scaling")
            && !rs.is_null()
        {
            return Err(config_err(format!(
                "{where_}.rope_scaling is {rs}; only plain RoPE is implemented"
            )));
        }
        let mlp_only = tc_obj
            .get("mlp_only_layers")
            .map(|v| v.as_array().map(Vec::len));
        match mlp_only {
            None | Some(Some(0)) => {}
            Some(other) => {
                return Err(config_err(format!(
                    "text_config.mlp_only_layers is {other:?} entries; every layer the loader reads has a mixer"
                )));
            }
        }

        let attn_output_gate = match tc_obj.get("attn_output_gate") {
            Some(v) => match v.as_bool() {
                Some(b) if !is_qwen3_dense && !b => {
                    return Err(config_err(
                        "text_config.attn_output_gate is false; qwen3_5 requires true (q_proj carries the output gate)",
                    ));
                }
                Some(b) if is_qwen3_dense && b => {
                    return Err(config_err(
                        "text_config.attn_output_gate is true; qwen3 dense requires false (no output gate)",
                    ));
                }
                Some(b) => b,
                None => {
                    return Err(config_err(format!(
                        "text_config.attn_output_gate is {v}; expected a bool"
                    )));
                }
            },
            None => !is_qwen3_dense,
        };
        let zero_centered_rmsnorm = !is_qwen3_dense;

        let tie_root = if has_wrapper {
            root_obj.get("tie_word_embeddings")
        } else {
            None
        };
        let tie_tc = tc_obj.get("tie_word_embeddings");
        let tie_word_embeddings = match (tie_root, tie_tc) {
            (Some(a), Some(b)) => match (a.as_bool(), b.as_bool()) {
                (Some(ra), Some(rb)) => {
                    if !is_qwen3_dense && (!ra || !rb) {
                        return Err(config_err(
                            "tie_word_embeddings is false; qwen3_5 requires tied embed_tokens",
                        ));
                    }
                    if ra != rb {
                        return Err(config_err(format!(
                            "config.tie_word_embeddings ({ra}) disagrees with text_config.tie_word_embeddings ({rb})"
                        )));
                    }
                    ra
                }
                _ => {
                    return Err(config_err("tie_word_embeddings must be a bool"));
                }
            },
            (Some(v), None) | (None, Some(v)) => match v.as_bool() {
                Some(b) => {
                    if !is_qwen3_dense && !b {
                        return Err(config_err(
                            "tie_word_embeddings is false; qwen3_5 requires tied embed_tokens",
                        ));
                    }
                    b
                }
                None => {
                    return Err(config_err(format!(
                        "tie_word_embeddings is {v}; expected a bool"
                    )));
                }
            },
            (None, None) => !is_qwen3_dense,
        };

        let hidden = positive(tc, "hidden_size")?;
        let intermediate = positive(tc, "intermediate_size")?;
        let vocab = positive(tc, "vocab_size")?;
        let n_layers = positive(tc, "num_hidden_layers")?;
        if n_layers > QWEN_MAX_HIDDEN_LAYERS {
            return Err(config_err(format!(
                "text_config.num_hidden_layers {n_layers} exceeds maximum {QWEN_MAX_HIDDEN_LAYERS}"
            )));
        }

        let layer_kinds = match tc_obj.get("layer_types") {
            Some(raw) => {
                let types = raw
                    .as_array()
                    .ok_or_else(|| config_err("text_config.layer_types is not an array"))?;
                if types.len() != n_layers {
                    return Err(config_err(format!(
                        "text_config.layer_types has {} entries for {n_layers} layers",
                        types.len()
                    )));
                }
                types
                    .iter()
                    .enumerate()
                    .map(|(i, t)| match t.as_str() {
                        Some("linear_attention") => Ok(LayerKind::Gdn),
                        Some("full_attention") => Ok(LayerKind::Attention),
                        other => Err(config_err(format!(
                            "text_config.layer_types[{i}] is {other:?}, not linear_attention/full_attention"
                        ))),
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            None if is_qwen3_dense => vec![LayerKind::Attention; n_layers],
            None => {
                let interval = positive(tc, "full_attention_interval")?;
                (0..n_layers)
                    .map(|i| {
                        if (i + 1) % interval == 0 {
                            LayerKind::Attention
                        } else {
                            LayerKind::Gdn
                        }
                    })
                    .collect()
            }
        };

        let n_gdn = layer_kinds.iter().filter(|k| **k == LayerKind::Gdn).count();
        if is_qwen3_dense && n_gdn > 0 {
            return Err(config_err(
                "model_type \"qwen3\" cannot declare linear_attention layers",
            ));
        }
        let n_attn = layer_kinds.len() - n_gdn;
        let (gdn_k_heads, gdn_v_heads, gdn_k_dim, gdn_v_dim, conv_kernel) = if n_gdn > 0 {
            (
                positive(tc, "linear_num_key_heads")?,
                positive(tc, "linear_num_value_heads")?,
                positive(tc, "linear_key_head_dim")?,
                positive(tc, "linear_value_head_dim")?,
                positive(tc, "linear_conv_kernel_dim")?,
            )
        } else {
            (0, 0, 0, 0, 0)
        };
        let (q_heads, kv_heads, head_dim) = if n_attn > 0 {
            let qh = positive(tc, "num_attention_heads")?;
            let kvh = positive(tc, "num_key_value_heads")?;
            let hd = if tc_obj.contains_key("head_dim") {
                positive(tc, "head_dim")?
            } else if is_qwen3_dense && hidden % qh == 0 {
                hidden / qh
            } else {
                return Err(config_err("text_config.head_dim is missing"));
            };
            (qh, kvh, hd)
        } else {
            (0, 0, 0)
        };
        let layout = Self {
            model_type,
            tower_prefix,
            hidden,
            intermediate,
            vocab,
            layer_kinds,
            attn_output_gate,
            tie_word_embeddings,
            zero_centered_rmsnorm,
            gdn_k_heads,
            gdn_v_heads,
            gdn_k_dim,
            gdn_v_dim,
            conv_kernel,
            q_heads,
            kv_heads,
            head_dim,
        };
        // Every shape is computed once here so an overflow is a config refusal, not a panic.
        layout.text_tensors()?;
        Ok(layout)
    }

    /// Root `lm_head.weight` shape when `tie_word_embeddings` is false; `None` when tied.
    pub fn lm_head_tensor(&self) -> Option<(String, Vec<usize>)> {
        (!self.tie_word_embeddings)
            .then(|| (LM_HEAD_TENSOR.to_string(), vec![self.vocab, self.hidden]))
    }

    /// Every text tensor the loader reads, **without** `tower_prefix`, with its shape.
    ///
    /// Branches on `self.attn_output_gate`: when true (`qwen3_5`), `q_proj.weight` is
    /// `[2 * q_heads * head_dim, hidden]`; when false (`qwen3` dense), `[q_heads * head_dim, hidden]`.
    pub fn text_tensors(&self) -> Result<BTreeMap<String, Vec<usize>>> {
        let (h, i) = (self.hidden, self.intermediate);
        let mut out = BTreeMap::new();
        out.insert("embed_tokens.weight".to_string(), vec![self.vocab, h]);
        out.insert("norm.weight".to_string(), vec![h]);
        for (n, kind) in self.layer_kinds.iter().enumerate() {
            let p = format!("layers.{n}.");
            out.insert(format!("{p}input_layernorm.weight"), vec![h]);
            out.insert(format!("{p}post_attention_layernorm.weight"), vec![h]);
            out.insert(format!("{p}mlp.gate_proj.weight"), vec![i, h]);
            out.insert(format!("{p}mlp.up_proj.weight"), vec![i, h]);
            out.insert(format!("{p}mlp.down_proj.weight"), vec![h, i]);
            match kind {
                LayerKind::Gdn => {
                    let key = mul(self.gdn_k_heads, self.gdn_k_dim, "GDN key dim")?;
                    let value = mul(self.gdn_v_heads, self.gdn_v_dim, "GDN value dim")?;
                    let conv = mul(2, key, "GDN conv dim")?
                        .checked_add(value)
                        .ok_or_else(|| config_err("GDN conv dim overflows usize"))?;
                    let vh = self.gdn_v_heads;
                    let m = format!("{p}linear_attn.");
                    out.insert(format!("{m}in_proj_qkv.weight"), vec![conv, h]);
                    out.insert(format!("{m}in_proj_z.weight"), vec![value, h]);
                    out.insert(format!("{m}in_proj_b.weight"), vec![vh, h]);
                    out.insert(format!("{m}in_proj_a.weight"), vec![vh, h]);
                    out.insert(format!("{m}out_proj.weight"), vec![h, value]);
                    out.insert(format!("{m}conv1d.weight"), vec![conv, 1, self.conv_kernel]);
                    out.insert(format!("{m}A_log"), vec![vh]);
                    out.insert(format!("{m}dt_bias"), vec![vh]);
                    out.insert(format!("{m}norm.weight"), vec![self.gdn_v_dim]);
                }
                LayerKind::Attention => {
                    let q = mul(self.q_heads, self.head_dim, "attention width")?;
                    let kv = mul(self.kv_heads, self.head_dim, "attention kv width")?;
                    let q_rows = if self.attn_output_gate {
                        mul(2, q, "q_proj rows")?
                    } else {
                        q
                    };
                    let m = format!("{p}self_attn.");
                    out.insert(format!("{m}q_proj.weight"), vec![q_rows, h]);
                    out.insert(format!("{m}k_proj.weight"), vec![kv, h]);
                    out.insert(format!("{m}v_proj.weight"), vec![kv, h]);
                    out.insert(format!("{m}o_proj.weight"), vec![h, q]);
                    out.insert(format!("{m}q_norm.weight"), vec![self.head_dim]);
                    out.insert(format!("{m}k_norm.weight"), vec![self.head_dim]);
                }
            }
        }
        Ok(out)
    }

    /// The span pointer head's tensors, as `SpanPointerHead.state_dict()` names them
    /// (`python/qd_train/heads.py:304-314`): two bias-free `[H, H]` projections and two `[H]`
    /// abstain vectors.
    pub fn span_head_tensors(&self) -> BTreeMap<String, Vec<usize>> {
        let h = self.hidden;
        BTreeMap::from([
            ("abstain_end".to_string(), vec![h]),
            ("abstain_start".to_string(), vec![h]),
            ("end_proj.weight".to_string(), vec![h, h]),
            ("start_proj.weight".to_string(), vec![h, h]),
        ])
    }

    /// The D17 tensor: `[17, H]`, as `AnswerRowDelta.delta` is. Served as
    /// `embed[answer ids] + D17` (`qd-metal`'s `Model::set_answer_delta`).
    pub fn d17_tensors(&self) -> BTreeMap<String, Vec<usize>> {
        BTreeMap::from([(D17_TENSOR.to_string(), vec![D17_ROWS, self.hidden])])
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The real Qwen3.5-2B-Base `config.json`, byte for byte (snapshot `b1485b2f`, sha256
    /// `ed1c1723...`).
    pub(crate) const QWEN35_2B: &str = include_str!("../tests/fixtures/qwen35_2b_base_config.json");

    fn with(edit: impl FnOnce(&mut Value)) -> String {
        let mut v: Value = serde_json::from_str(QWEN35_2B).unwrap();
        edit(&mut v);
        v.to_string()
    }

    #[test]
    fn the_real_2b_config_is_320_tensors_at_the_248320_row_vocab() {
        let l = Layout::from_config_json(QWEN35_2B).unwrap();
        assert_eq!((l.hidden, l.intermediate, l.vocab), (2048, 6144, 248_320));
        let t = l.text_tensors().unwrap();
        // 2 + 24 * 5 + 18 * 9 + 6 * 6, the count qd-metal and qd_train.backbone both measured.
        assert_eq!(t.len(), 320);
        assert_eq!(t["embed_tokens.weight"], [248_320, 2048]);
        // 16 key heads x 128 x 2 + 16 value heads x 128.
        assert_eq!(t["layers.0.linear_attn.in_proj_qkv.weight"], [6144, 2048]);
        assert_eq!(t["layers.0.linear_attn.conv1d.weight"], [6144, 1, 4]);
        assert_eq!(t["layers.3.self_attn.q_proj.weight"], [4096, 2048]);
        assert_eq!(t["layers.3.self_attn.k_proj.weight"], [512, 2048]);
        assert_eq!(t["layers.3.self_attn.o_proj.weight"], [2048, 2048]);
        assert_eq!(l.span_head_tensors()["start_proj.weight"], [2048, 2048]);
        assert_eq!(l.d17_tensors()["delta"], [17, 2048]);
    }

    #[test]
    fn refuses_configs_whose_layout_the_loader_does_not_read() {
        let cases: Vec<(String, &str)> = vec![
            (
                with(|v| v["tie_word_embeddings"] = false.into()),
                "tie_word_embeddings",
            ),
            (
                with(|v| {
                    v.as_object_mut().unwrap().remove("tie_word_embeddings");
                    v["text_config"]["tie_word_embeddings"] = false.into();
                }),
                "tie_word_embeddings",
            ),
            (
                with(|v| v["text_config"]["attention_bias"] = true.into()),
                "attention_bias",
            ),
            (
                with(|v| v["text_config"]["attn_output_gate"] = false.into()),
                "attn_output_gate",
            ),
            (
                with(|v| v["text_config"]["mlp_only_layers"] = serde_json::json!([3])),
                "mlp_only_layers",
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
                with(|v| v["text_config"]["hidden_size"] = 0.into()),
                "hidden_size is zero",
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
            ("[]".to_string(), "not an object"),
            ("{".to_string(), "not JSON"),
        ];
        for (json, needle) in cases {
            let err = Layout::from_config_json(&json).unwrap_err();
            assert_eq!(err.kind, RefusalKind::Config);
            assert!(
                err.detail.contains(needle),
                "expected {needle:?} in {err:?}"
            );
        }
    }

    #[test]
    fn require_qwen35_config_json_refuses_qwen3_and_moe() {
        assert!(require_qwen35_config_json(QWEN35_2B).is_ok());
        let cases: Vec<(String, &str)> = vec![
            (QWEN3_8B.to_string(), "support only Qwen3.5"),
            (
                serde_json::json!({
                    "architectures": ["Qwen3MoeForCausalLM"],
                    "model_type": "qwen3_moe",
                    "num_experts": 128,
                    "num_experts_per_tok": 8
                })
                .to_string(),
                "MoE",
            ),
            (
                with(|v| {
                    v["text_config"]["num_experts"] = 64.into();
                }),
                "MoE",
            ),
        ];
        for (json, needle) in cases {
            let err = require_qwen35_config_json(&json).unwrap_err();
            assert_eq!(err.kind, RefusalKind::Config);
            assert!(
                err.detail.contains(needle),
                "expected {needle:?} in {err:?}"
            );
        }
    }

    #[test]
    fn require_dense_qwen_config_json_allows_dense_qwen3_and_refuses_moe() {
        assert!(require_dense_qwen_config_json(QWEN35_2B).is_ok());
        assert!(require_dense_qwen_config_json(QWEN3_8B).is_ok());
        let layout = Layout::from_config_json(QWEN3_8B).unwrap();
        assert!(layout.is_pure_dense());
        assert!(!layout.attn_output_gate);
        assert!(!layout.zero_centered_rmsnorm);

        let moe_cases: Vec<(String, &str)> = vec![
            (
                serde_json::json!({
                    "architectures": ["Qwen3MoeForCausalLM"],
                    "model_type": "qwen3_moe",
                    "num_experts": 128,
                    "num_experts_per_tok": 8
                })
                .to_string(),
                "MoE",
            ),
            (
                serde_json::json!({
                    "architectures": ["Qwen3ForCausalLM"],
                    "model_type": "qwen3",
                    "num_experts": 64
                })
                .to_string(),
                "MoE",
            ),
            (
                serde_json::json!({
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama"
                })
                .to_string(),
                "dense Qwen3 / Qwen3.5",
            ),
        ];
        for (json, needle) in moe_cases {
            let err = require_dense_qwen_config_json(&json).unwrap_err();
            assert_eq!(err.kind, RefusalKind::Config);
            assert!(
                err.detail.contains(needle),
                "expected {needle:?} in {err:?}"
            );
        }
    }

    const QWEN3_8B: &str = r#"{
      "architectures": ["Qwen3ForCausalLM"],
      "attention_bias": false,
      "attention_dropout": 0.0,
      "bos_token_id": 151643,
      "eos_token_id": 151645,
      "head_dim": 128,
      "hidden_act": "silu",
      "hidden_size": 4096,
      "initializer_range": 0.02,
      "intermediate_size": 12288,
      "max_position_embeddings": 40960,
      "max_window_layers": 36,
      "model_type": "qwen3",
      "num_attention_heads": 32,
      "num_hidden_layers": 36,
      "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06,
      "rope_scaling": null,
      "rope_theta": 1000000,
      "sliding_window": null,
      "tie_word_embeddings": false,
      "torch_dtype": "bfloat16",
      "transformers_version": "4.51.0",
      "use_cache": true,
      "use_sliding_window": false,
      "vocab_size": 151936
    }"#;

    #[test]
    fn parses_qwen3_8b_dense_config_and_layout() {
        let l = Layout::from_config_json(QWEN3_8B).unwrap();
        assert_eq!(l.model_type, "qwen3");
        assert_eq!(l.tower_prefix, FLAT_TEXT_PREFIX);
        assert!(!l.attn_output_gate);
        assert!(!l.tie_word_embeddings);
        assert!(!l.zero_centered_rmsnorm);
        assert!(!l.has_gdn());
        assert!(l.is_pure_dense());
        assert_eq!(l.layer_kinds.len(), 36);
        assert_eq!(
            l.lm_head_tensor(),
            Some((LM_HEAD_TENSOR.to_string(), vec![151_936, 4096]))
        );

        let t = l.text_tensors().unwrap();
        // 2 + 36 * (5 + 6) = 398 tower tensors (no GDN, no doubled q_proj).
        assert_eq!(t.len(), 398);
        assert_eq!(t["embed_tokens.weight"], [151_936, 4096]);
        // Qwen 3 dense: q_proj is [32 * 128, 4096] = [4096, 4096] (not doubled).
        assert_eq!(t["layers.0.self_attn.q_proj.weight"], [4096, 4096]);
        assert_eq!(t["layers.0.self_attn.k_proj.weight"], [1024, 4096]);
        assert_eq!(t["layers.0.self_attn.v_proj.weight"], [1024, 4096]);
        assert_eq!(t["layers.0.self_attn.o_proj.weight"], [4096, 4096]);
        assert_eq!(t["layers.0.self_attn.q_norm.weight"], [128]);
        assert_eq!(t["layers.0.self_attn.k_norm.weight"], [128]);
    }

    #[test]
    fn refuses_sparse_moe_and_unknown_keys_fail_closed() {
        for key in [
            "num_experts",
            "moe_intermediate_size",
            "decoder_sparse_step",
            "num_experts_per_tok",
            "unknown_future_knob",
        ] {
            let mut v: Value = serde_json::from_str(QWEN3_8B).unwrap();
            v[key] = serde_json::json!(8);
            let err = Layout::from_config_json(&v.to_string()).unwrap_err();
            assert_eq!(err.kind, RefusalKind::Config);
            assert!(
                err.detail.contains(key),
                "expected {key:?} in refusal {err:?}"
            );

            let mut v2: Value = serde_json::from_str(QWEN35_2B).unwrap();
            v2["text_config"][key] = serde_json::json!(8);
            let err2 = Layout::from_config_json(&v2.to_string()).unwrap_err();
            assert_eq!(err2.kind, RefusalKind::Config);
            assert!(
                err2.detail.contains(key),
                "expected {key:?} in refusal {err2:?}"
            );

            let mut v3: Value = serde_json::from_str(QWEN35_2B).unwrap();
            v3[key] = serde_json::json!(8);
            let err3 = Layout::from_config_json(&v3.to_string()).unwrap_err();
            assert_eq!(err3.kind, RefusalKind::Config);
            assert!(
                err3.detail.contains(key),
                "expected {key:?} in hybrid root refusal {err3:?}"
            );
        }
    }
}
