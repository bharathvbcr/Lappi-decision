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

/// The loader's prefix for the Qwen 3.5 hybrid text tower (`qd-metal/src/weights.rs:26`; the real
/// checkpoint's name, `python/qd_train/backbone.py:139`).
pub const TEXT_PREFIX: &str = "model.language_model.";
/// The loader's prefix for the Qwen 3 pure dense text tower (`Qwen3ForCausalLM`).
pub const DENSE_TEXT_PREFIX: &str = "model.";
/// The untied output head tensor name on disk (`Qwen3ForCausalLM` with `tie_word_embeddings: false`).
pub const LM_HEAD_TENSOR: &str = "lm_head.weight";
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

/// Model family distinguished by `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    /// Qwen 3.5 hybrid (`model.language_model.*`, GDN + gated full attention, tied head).
    Qwen35Hybrid,
    /// Qwen 3 pure dense (`model.*`, all full attention, ungated `q_proj`, tied or untied head).
    Qwen3Dense,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// `linear_attention`: the gated delta net.
    Gdn,
    /// `full_attention`.
    Attention,
}

/// The shapes the config implies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub family: ModelFamily,
    pub hidden: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub layer_kinds: Vec<LayerKind>,
    pub attn_output_gate: bool,
    pub tie_word_embeddings: bool,
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_k_dim: usize,
    pub gdn_v_dim: usize,
    pub conv_kernel: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

const QWEN35_ROOT_ALLOWED: &[&str] = &[
    "architectures",
    "bos_token_id",
    "dtype",
    "eos_token_id",
    "image_token_id",
    "model_type",
    "pad_token_id",
    "quantization",
    "quantization_config",
    "text_config",
    "tie_word_embeddings",
    "torch_dtype",
    "transformers_version",
    "video_token_id",
    "vision_config",
    "vision_end_token_id",
    "vision_start_token_id",
];

const QWEN35_TEXT_ALLOWED: &[&str] = &[
    "architectures",
    "attention_bias",
    "attention_dropout",
    "attn_output_gate",
    "bos_token_id",
    "dtype",
    "eos_token_id",
    "full_attention_interval",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "initializer_range",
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
    "mtp_num_hidden_layers",
    "mtp_use_dedicated_embeddings",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "pad_token_id",
    "partial_rotary_factor",
    "rms_norm_eps",
    "rope_parameters",
    "rope_scaling",
    "rope_theta",
    "sliding_window",
    "tie_word_embeddings",
    "torch_dtype",
    "transformers_version",
    "use_cache",
    "use_sliding_window",
    "vocab_size",
];

const ROPE_PARAMS_ALLOWED: &[&str] = &[
    "mrope_interleaved",
    "mrope_section",
    "partial_rotary_factor",
    "rope_theta",
    "rope_type",
    "type",
];

const QWEN3_DENSE_ALLOWED: &[&str] = &[
    "architectures",
    "attention_bias",
    "attention_dropout",
    "attn_output_gate",
    "bos_token_id",
    "dtype",
    "eos_token_id",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "initializer_range",
    "intermediate_size",
    "layer_types",
    "max_position_embeddings",
    "max_window_layers",
    "mlp_only_layers",
    "model_type",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "pad_token_id",
    "rms_norm_eps",
    "rope_parameters",
    "rope_scaling",
    "rope_theta",
    "sliding_window",
    "tie_word_embeddings",
    "torch_dtype",
    "transformers_version",
    "use_cache",
    "use_sliding_window",
    "vocab_size",
];

fn config_err(msg: impl Into<String>) -> Refusal {
    Refusal::new(RefusalKind::Config, msg)
}

fn refuse_unknown_keys(
    obj: &serde_json::Map<String, Value>,
    allowed: &[&str],
    scope: &str,
) -> Result<()> {
    let mut unknown: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return Err(config_err(format!(
            "{scope} contains unsupported or unknown key(s): {}",
            unknown.join(", ")
        )));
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

fn require_bool(v: Option<&Value>, key: &str, want: bool, why: &str) -> Result<()> {
    match v.and_then(Value::as_bool) {
        Some(b) if b == want => Ok(()),
        other => Err(config_err(format!(
            "{key} is {other:?}; the loader's layout needs {want} ({why})"
        ))),
    }
}

fn mul(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| config_err(format!("{what} overflows usize")))
}

impl Layout {
    /// Parse and validate. Accepts both Qwen 3.5 hybrid (`text_config` or bare text config) and
    /// Qwen 3 pure dense (`model_type == "qwen3"`) configs, failing closed on any unknown or
    /// sparse-MoE key.
    pub fn from_config_json(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text)
            .map_err(|e| config_err(format!("config.json is not JSON: {e}")))?;
        let root_obj = root
            .as_object()
            .ok_or_else(|| config_err("config.json is not an object"))?;

        let is_qwen3_dense = root_obj.get("text_config").is_none()
            && root_obj.get("model_type").and_then(Value::as_str) == Some("qwen3");

        if is_qwen3_dense {
            return Self::from_qwen3_dense_obj(root_obj);
        }
        require_qwen35_config_json(text)?;
        let tc = if let Some(tc_val) = root_obj.get("text_config") {
            refuse_unknown_keys(root_obj, QWEN35_ROOT_ALLOWED, "config")?;
            let tc_obj = tc_val
                .as_object()
                .ok_or_else(|| config_err("text_config is not an object"))?;
            refuse_unknown_keys(tc_obj, QWEN35_TEXT_ALLOWED, "text_config")?;
            if let Some(rope_obj) = tc_obj.get("rope_parameters").and_then(Value::as_object) {
                refuse_unknown_keys(rope_obj, ROPE_PARAMS_ALLOWED, "text_config.rope_parameters")?;
            }
            tc_val
        } else {
            refuse_unknown_keys(root_obj, QWEN35_TEXT_ALLOWED, "text_config")?;
            if let Some(rope_obj) = root_obj.get("rope_parameters").and_then(Value::as_object) {
                refuse_unknown_keys(rope_obj, ROPE_PARAMS_ALLOWED, "text_config.rope_parameters")?;
            }
            &root
        };
        let hidden = positive(tc, "hidden_size")?;
        let intermediate = positive(tc, "intermediate_size")?;
        let vocab = positive(tc, "vocab_size")?;
        let n_layers = positive(tc, "num_hidden_layers")?;
        let types = tc
            .get("layer_types")
            .ok_or_else(|| config_err("text_config.layer_types is missing"))?
            .as_array()
            .ok_or_else(|| config_err("text_config.layer_types is not an array"))?;
        if types.len() != n_layers {
            return Err(config_err(format!(
                "text_config.layer_types has {} entries for {n_layers} layers",
                types.len()
            )));
        }
        let layer_kinds = types
            .iter()
            .enumerate()
            .map(|(i, t)| match t.as_str() {
                Some("linear_attention") => Ok(LayerKind::Gdn),
                Some("full_attention") => Ok(LayerKind::Attention),
                other => Err(config_err(format!(
                    "text_config.layer_types[{i}] is {other:?}, not linear_attention/full_attention"
                ))),
            })
            .collect::<Result<Vec<_>>>()?;

        require_bool(
            root.get("tie_word_embeddings")
                .or_else(|| tc.get("tie_word_embeddings")),
            "tie_word_embeddings",
            true,
            "the head is embed_tokens; there is no lm_head tensor to write",
        )?;
        require_bool(
            tc.get("attention_bias"),
            "text_config.attention_bias",
            false,
            "no bias tensors",
        )?;
        require_bool(
            tc.get("attn_output_gate"),
            "text_config.attn_output_gate",
            true,
            "q_proj carries the output gate, 2 x num_attention_heads x head_dim rows",
        )?;
        let mlp_only = tc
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

        let n_gdn = layer_kinds.iter().filter(|k| **k == LayerKind::Gdn).count();
        let n_attn = layer_kinds.len() - n_gdn;
        // Mixer fields are required only when some layer uses that mixer: the loader reads them
        // for every config, but a layout field nothing is shaped by cannot be wrong.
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
            (
                positive(tc, "num_attention_heads")?,
                positive(tc, "num_key_value_heads")?,
                positive(tc, "head_dim")?,
            )
        } else {
            (0, 0, 0)
        };
        let layout = Self {
            family: ModelFamily::Qwen35Hybrid,
            hidden,
            intermediate,
            vocab,
            layer_kinds,
            attn_output_gate: true,
            tie_word_embeddings: true,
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

    fn from_qwen3_dense_obj(root_obj: &serde_json::Map<String, Value>) -> Result<Self> {
        refuse_unknown_keys(root_obj, QWEN3_DENSE_ALLOWED, "config")?;
        if let Some(rope_obj) = root_obj.get("rope_parameters").and_then(Value::as_object) {
            refuse_unknown_keys(rope_obj, ROPE_PARAMS_ALLOWED, "config.rope_parameters")?;
        }
        if let Some(archs) = root_obj.get("architectures") {
            let list = archs
                .as_array()
                .ok_or_else(|| config_err("config.architectures is not an array"))?;
            for entry in list {
                match entry.as_str() {
                    Some("Qwen3ForCausalLM" | "Qwen3Model") => {}
                    other => {
                        return Err(config_err(format!(
                            "config.architectures entry {other:?} is not a Qwen 3 dense model"
                        )));
                    }
                }
            }
        }
        let root_val = Value::Object(root_obj.clone());
        let hidden = positive(&root_val, "hidden_size")?;
        let intermediate = positive(&root_val, "intermediate_size")?;
        let vocab = positive(&root_val, "vocab_size")?;
        let n_layers = positive(&root_val, "num_hidden_layers")?;
        let q_heads = positive(&root_val, "num_attention_heads")?;
        let kv_heads = positive(&root_val, "num_key_value_heads")?;
        let head_dim = if root_obj.contains_key("head_dim") {
            positive(&root_val, "head_dim")?
        } else {
            if !hidden.is_multiple_of(q_heads) {
                return Err(config_err(format!(
                    "hidden_size {hidden} is not divisible by num_attention_heads {q_heads}"
                )));
            }
            hidden / q_heads
        };
        if !q_heads.is_multiple_of(kv_heads) {
            return Err(config_err(format!(
                "num_attention_heads {q_heads} is not a multiple of num_key_value_heads {kv_heads}"
            )));
        }

        if let Some(types_val) = root_obj.get("layer_types") {
            let types = types_val
                .as_array()
                .ok_or_else(|| config_err("config.layer_types is not an array"))?;
            if types.len() != n_layers {
                return Err(config_err(format!(
                    "config.layer_types has {} entries for {n_layers} layers",
                    types.len()
                )));
            }
            for (i, t) in types.iter().enumerate() {
                if t.as_str() != Some("full_attention") {
                    return Err(config_err(format!(
                        "config.layer_types[{i}] is {t:?}; Qwen 3 dense supports only full_attention"
                    )));
                }
            }
        }

        if let Some(bias) = root_obj.get("attention_bias") {
            require_bool(
                Some(bias),
                "config.attention_bias",
                false,
                "no bias tensors",
            )?;
        }
        if let Some(gate) = root_obj.get("attn_output_gate") {
            require_bool(
                Some(gate),
                "config.attn_output_gate",
                false,
                "Qwen 3 dense q_proj is ungated",
            )?;
        }
        let tie_word_embeddings = root_obj
            .get("tie_word_embeddings")
            .and_then(Value::as_bool)
            .ok_or_else(|| config_err("config.tie_word_embeddings is missing or not a boolean"))?;
        let mlp_only = root_obj
            .get("mlp_only_layers")
            .map(|v| v.as_array().map(Vec::len));
        match mlp_only {
            None | Some(Some(0)) => {}
            Some(other) => {
                return Err(config_err(format!(
                    "config.mlp_only_layers is {other:?} entries; every layer has full attention"
                )));
            }
        }

        let layout = Self {
            family: ModelFamily::Qwen3Dense,
            hidden,
            intermediate,
            vocab,
            layer_kinds: vec![LayerKind::Attention; n_layers],
            attn_output_gate: false,
            tie_word_embeddings,
            gdn_k_heads: 0,
            gdn_v_heads: 0,
            gdn_k_dim: 0,
            gdn_v_dim: 0,
            conv_kernel: 0,
            q_heads,
            kv_heads,
            head_dim,
        };
        layout.text_tensors()?;
        Ok(layout)
    }

    /// The checkpoint tensor prefix for this model family (`model.language_model.` for Qwen 3.5
    /// hybrid, `model.` for Qwen 3 dense).
    pub fn text_prefix(&self) -> &'static str {
        match self.family {
            ModelFamily::Qwen35Hybrid => TEXT_PREFIX,
            ModelFamily::Qwen3Dense => DENSE_TEXT_PREFIX,
        }
    }

    /// The untied output head tensor name and shape (`("lm_head.weight", [vocab, hidden])`) when
    /// `tie_word_embeddings` is false, or `None` when the output head is tied to `embed_tokens`.
    pub fn lm_head_tensor(&self) -> Option<(&'static str, Vec<usize>)> {
        if self.tie_word_embeddings {
            None
        } else {
            Some((LM_HEAD_TENSOR, vec![self.vocab, self.hidden]))
        }
    }

    /// Every text tensor the loader reads, **without** [`Self::text_prefix`], with its shape.
    ///
    /// The arithmetic is `weights.rs:143-186` and `model.rs:328-341`: a GDN layer's conv runs
    /// over `q | k | v` (`2 * key + value` channels, tessl `GdnProjLayout::conv_dim`), and an
    /// attention layer's `q_proj` holds a query and a gate per head when `attn_output_gate` is
    /// true, or only the query when `attn_output_gate` is false (Qwen 3 pure dense).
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
            let err = Layout::from_config_json(&json).unwrap_err();
            assert_eq!(err.kind, RefusalKind::Config);
            assert!(
                err.detail.contains(needle),
                "expected {needle:?} in {err:?}"
            );
        }
        // require_qwen35_config_json remains Qwen 3.5-only (used by qd-span-extract).
        let qwen3_err = require_qwen35_config_json(QWEN3_8B_DENSE).unwrap_err();
        assert_eq!(qwen3_err.kind, RefusalKind::Config);
        assert!(
            qwen3_err.detail.contains("only Qwen3.5"),
            "expected Qwen3.5-only refusal in {qwen3_err:?}"
        );
    }

    const QWEN3_8B_DENSE: &str = r#"{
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
    fn qwen3_8b_dense_layout_derives_without_gdn_or_output_gate() {
        let l = Layout::from_config_json(QWEN3_8B_DENSE).unwrap();
        assert_eq!(l.family, ModelFamily::Qwen3Dense);
        assert_eq!(l.text_prefix(), DENSE_TEXT_PREFIX);
        assert!(!l.attn_output_gate);
        assert!(!l.tie_word_embeddings);
        assert_eq!((l.hidden, l.intermediate, l.vocab), (4096, 12288, 151_936));
        assert_eq!((l.q_heads, l.kv_heads, l.head_dim), (32, 8, 128));
        assert_eq!(l.layer_kinds.len(), 36);
        assert!(l.layer_kinds.iter().all(|k| *k == LayerKind::Attention));
        assert_eq!(
            (
                l.gdn_k_heads,
                l.gdn_v_heads,
                l.gdn_k_dim,
                l.gdn_v_dim,
                l.conv_kernel
            ),
            (0, 0, 0, 0, 0)
        );
        let t = l.text_tensors().unwrap();
        // 2 (embed_tokens + norm) + 36 * (5 common + 6 self_attn) = 398
        assert_eq!(t.len(), 398);
        assert_eq!(t["embed_tokens.weight"], [151_936, 4096]);
        // Ungated q_proj: [32 * 128, 4096] = [4096, 4096]
        assert_eq!(t["layers.0.self_attn.q_proj.weight"], [4096, 4096]);
        assert_eq!(t["layers.0.self_attn.k_proj.weight"], [1024, 4096]);
        assert_eq!(t["layers.0.self_attn.v_proj.weight"], [1024, 4096]);
        assert_eq!(t["layers.0.self_attn.o_proj.weight"], [4096, 4096]);
        assert_eq!(t["layers.0.self_attn.q_norm.weight"], [128]);
        assert_eq!(t["layers.0.self_attn.k_norm.weight"], [128]);
        assert_eq!(
            l.lm_head_tensor(),
            Some((LM_HEAD_TENSOR, vec![151_936, 4096]))
        );
    }

    #[test]
    fn refuses_moe_and_unknown_keys_fail_closed() {
        for (key, val) in [
            ("num_experts", serde_json::json!(128)),
            ("moe_intermediate_size", serde_json::json!(768)),
            ("decoder_sparse_step", serde_json::json!(1)),
            ("unknown_future_knob", serde_json::json!(true)),
        ] {
            // Qwen 3 dense
            let mut dense: Value = serde_json::from_str(QWEN3_8B_DENSE).unwrap();
            dense[key] = val.clone();
            let err = Layout::from_config_json(&dense.to_string()).unwrap_err();
            assert_eq!(err.kind, RefusalKind::Config);
            assert!(
                err.detail.contains(key),
                "dense refusal should name {key}: {err:?}"
            );

            // Qwen 3.5 hybrid text_config
            let json_text = with(|v| v["text_config"][key] = val.clone());
            let err = Layout::from_config_json(&json_text).unwrap_err();
            assert_eq!(err.kind, RefusalKind::Config);
            assert!(
                err.detail.contains(key),
                "hybrid text_config refusal should name {key}: {err:?}"
            );

            // Qwen 3.5 hybrid top-level
            let json_top = with(|v| v[key] = val.clone());
            let err = Layout::from_config_json(&json_top).unwrap_err();
            assert_eq!(err.kind, RefusalKind::Config);
            assert!(
                err.detail.contains(key),
                "hybrid root refusal should name {key}: {err:?}"
            );
        }
    }
}
