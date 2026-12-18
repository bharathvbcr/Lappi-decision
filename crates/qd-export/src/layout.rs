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

/// The loader's prefix for the Qwen3.5 hybrid text tower (`qd-metal/src/weights.rs:26`; the real
/// checkpoint's name, `python/qd_train/backbone.py:139`).
pub const TEXT_PREFIX: &str = "model.language_model.";
/// The loader's prefix for a pure dense Qwen 3 causal-LM tower (`model.embed_tokens.weight`, etc.).
pub const DENSE_TEXT_PREFIX: &str = "model.";
/// The untied output head tensor name in Hugging Face checkpoints.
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

/// The two supported model families under the dual-family dense-only contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    /// Hybrid Gated DeltaNet + full attention (Qwen3.5).
    Qwen3_5Hybrid,
    /// Pure dense Qwen 3 causal LM (zero linear-attention layers, flat config).
    Qwen3Dense,
}

impl ModelFamily {
    /// Canonical string identifier shared across Python and Rust.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3_5Hybrid => "qwen3_5_hybrid",
            Self::Qwen3Dense => "qwen3_dense",
        }
    }

    /// Tensor prefix used in `model.safetensors` for this family's text tower.
    pub fn tensor_prefix(self) -> &'static str {
        match self {
            Self::Qwen3_5Hybrid => TEXT_PREFIX,
            Self::Qwen3Dense => DENSE_TEXT_PREFIX,
        }
    }
}

fn contains_disallowed_arch_token(s: &str) -> Option<&'static str> {
    let lower = s.to_ascii_lowercase();
    if lower.contains("moe") {
        Some("moe")
    } else if lower.contains("sparse") {
        Some("sparse")
    } else {
        None
    }
}

fn check_dense_fields_in_object(obj: &serde_json::Map<String, Value>, scope: &str) -> std::result::Result<(), String> {
    let prefix = if scope.is_empty() {
        String::new()
    } else {
        format!("{scope}.")
    };

    if let Some(v) = obj.get("model_type") {
        let Some(mt) = v.as_str() else {
            return Err(format!(
                "{prefix}model_type is {v}; expected a string naming a supported dense Qwen family"
            ));
        };
        if let Some(tok) = contains_disallowed_arch_token(mt) {
            return Err(format!(
                "dense-only gate rejected {prefix}model_type={mt:?} (contains disallowed {tok:?} indicator)"
            ));
        }
    }

    if let Some(v) = obj.get("architectures")
        && !v.is_null()
    {
        let Some(arr) = v.as_array() else {
            return Err(format!(
                "{prefix}architectures is {v}; expected a JSON array of architecture names"
            ));
        };
        for item in arr {
            let Some(arch) = item.as_str() else {
                return Err(format!(
                    "{prefix}architectures contains non-string entry {item}"
                ));
            };
            if let Some(tok) = contains_disallowed_arch_token(arch) {
                return Err(format!(
                    "dense-only gate rejected {prefix}architectures entry {arch:?} (contains disallowed {tok:?} indicator)"
                ));
            }
        }
    }

    if let Some(v) = obj.get("num_experts")
        && !v.is_null()
    {
        match v.as_i64() {
            Some(n) if n <= 1 => {}
            Some(n) => {
                return Err(format!(
                    "dense-only gate rejected {prefix}num_experts={n} (MoE checkpoint; only dense models are permitted)"
                ));
            }
            None => {
                return Err(format!(
                    "dense-only gate rejected non-integer {prefix}num_experts={v}"
                ));
            }
        }
    }

    if let Some(v) = obj.get("num_experts_per_tok")
        && !v.is_null()
    {
        match v.as_i64() {
            Some(0) => {}
            Some(n) => {
                return Err(format!(
                    "dense-only gate rejected {prefix}num_experts_per_tok={n} (MoE routing field must be absent or 0)"
                ));
            }
            None => {
                return Err(format!(
                    "dense-only gate rejected non-integer {prefix}num_experts_per_tok={v}"
                ));
            }
        }
    }

    if let Some(v) = obj.get("moe_intermediate_size")
        && !v.is_null()
    {
        match v.as_i64() {
            Some(0) => {}
            Some(n) => {
                return Err(format!(
                    "dense-only gate rejected {prefix}moe_intermediate_size={n} (MoE intermediate size is disallowed)"
                ));
            }
            None => {
                return Err(format!(
                    "dense-only gate rejected non-integer {prefix}moe_intermediate_size={v}"
                ));
            }
        }
    }

    if let Some(v) = obj.get("decoder_sparse_step")
        && !v.is_null()
    {
        match v.as_i64() {
            Some(0) => {}
            Some(n) => {
                return Err(format!(
                    "dense-only gate rejected {prefix}decoder_sparse_step={n} (sparse decoder schedule is disallowed)"
                ));
            }
            None => {
                return Err(format!(
                    "dense-only gate rejected non-integer {prefix}decoder_sparse_step={v}"
                ));
            }
        }
    }

    Ok(())
}

/// Fail-closed dense-only architecture gate over a parsed `config.json`.
///
/// Inspects both the top-level object and nested `text_config` (when present) for `model_type`,
/// `architectures`, `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, and
/// `decoder_sparse_step`, and dispatches to the validated [`ModelFamily`].
pub fn validate_dense_config_value(root: &Value) -> std::result::Result<ModelFamily, String> {
    let Some(obj) = root.as_object() else {
        return Err("config.json root must be a JSON object".to_string());
    };
    check_dense_fields_in_object(obj, "")?;
    if let Some(tc) = obj.get("text_config")
        && !tc.is_null()
    {
        let Some(tc_obj) = tc.as_object() else {
            return Err("text_config is not a JSON object".to_string());
        };
        check_dense_fields_in_object(tc_obj, "text_config")?;
    }

    let top_mt = obj.get("model_type").and_then(Value::as_str);
    let tc_mt = obj
        .get("text_config")
        .and_then(Value::as_object)
        .and_then(|m| m.get("model_type"))
        .and_then(Value::as_str);

    match (top_mt, tc_mt) {
        (Some("qwen3"), None) => Ok(ModelFamily::Qwen3Dense),
        (Some("qwen3"), Some(other)) => Err(format!(
            "qwen3 dense config must not carry nested text_config.model_type={other:?}"
        )),
        (Some("qwen3_5"), Some("qwen3_5_text") | None) | (Some("qwen3_5_text"), None) => {
            Ok(ModelFamily::Qwen3_5Hybrid)
        }
        (None, Some("qwen3_5_text")) => Ok(ModelFamily::Qwen3_5Hybrid),
        (Some(mt), _) => Err(format!(
            "unsupported model_type={mt:?}; supported dense families are \"qwen3\" (pure dense) \
             and \"qwen3_5\" / \"qwen3_5_text\" (hybrid)"
        )),
        (None, Some(mt)) => Err(format!(
            "unsupported text_config.model_type={mt:?}; supported dense families are \"qwen3\" \
             and \"qwen3_5\" / \"qwen3_5_text\""
        )),
        (None, None) => Err(
            "config.json is missing model_type; fail-closed dense gate requires an explicit \
             supported model_type (\"qwen3\", \"qwen3_5\", or \"qwen3_5_text\")"
                .to_string(),
        ),
    }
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
    pub tie_word_embeddings: bool,
    pub attn_output_gate: bool,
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
    /// Parse and validate. Accepts both Qwen3.5 hybrid configs (conditional-generation with
    /// `text_config`, or flat `qwen3_5_text`) and pure dense Qwen 3 flat causal-LM configs
    /// (`model_type == "qwen3"`). Enforces the fail-closed dense-only gate before reading layout
    /// dimensions.
    pub fn from_config_json(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(text)
            .map_err(|e| config_err(format!("config.json is not JSON: {e}")))?;
        let family = validate_dense_config_value(&root).map_err(config_err)?;
        let tc = match family {
            ModelFamily::Qwen3_5Hybrid => root.get("text_config").unwrap_or(&root),
            ModelFamily::Qwen3Dense => {
                if root.get("text_config").is_some_and(|v| !v.is_null()) {
                    return Err(config_err(
                        "qwen3 dense config must be a flat causal-LM config without text_config",
                    ));
                }
                &root
            }
        };
        if !tc.is_object() {
            return Err(config_err("text_config is not an object"));
        }
        let hidden = positive(tc, "hidden_size")?;
        let intermediate = positive(tc, "intermediate_size")?;
        let vocab = positive(tc, "vocab_size")?;
        let n_layers = positive(tc, "num_hidden_layers")?;

        let (layer_kinds, tie_word_embeddings, attn_output_gate) = match family {
            ModelFamily::Qwen3_5Hybrid => {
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
                let kinds = types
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
                (kinds, true, true)
            }
            ModelFamily::Qwen3Dense => {
                let kinds = match tc.get("layer_types") {
                    None | Some(Value::Null) => vec![LayerKind::Attention; n_layers],
                    Some(v) => {
                        let types = v
                            .as_array()
                            .ok_or_else(|| config_err("layer_types is not an array"))?;
                        if types.len() != n_layers {
                            return Err(config_err(format!(
                                "layer_types has {} entries for {n_layers} layers",
                                types.len()
                            )));
                        }
                        types
                            .iter()
                            .enumerate()
                            .map(|(i, t)| match t.as_str() {
                                Some("full_attention") => Ok(LayerKind::Attention),
                                other => Err(config_err(format!(
                                    "qwen3 dense layer_types[{i}] is {other:?}; pure dense Qwen 3 \
                                     only permits full_attention"
                                ))),
                            })
                            .collect::<Result<Vec<_>>>()?
                    }
                };
                let tie = tc
                    .get("tie_word_embeddings")
                    .and_then(Value::as_bool)
                    .ok_or_else(|| {
                        config_err(
                            "tie_word_embeddings is missing or not a boolean in qwen3 dense config",
                        )
                    })?;
                if let Some(bias) = tc.get("attention_bias")
                    && !bias.is_null()
                {
                    require_bool(Some(bias), "attention_bias", false, "no bias tensors")?;
                }
                let gate = match tc.get("attn_output_gate") {
                    None | Some(Value::Null) => false,
                    Some(v) => {
                        require_bool(
                            Some(v),
                            "attn_output_gate",
                            false,
                            "pure dense Qwen 3 has no attention output gate",
                        )?;
                        false
                    }
                };
                (kinds, tie, gate)
            }
        };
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
            let qh = positive(tc, "num_attention_heads")?;
            let kvh = positive(tc, "num_key_value_heads")?;
            let hd = match tc.get("head_dim") {
                Some(_) => positive(tc, "head_dim")?,
                None if family == ModelFamily::Qwen3Dense => {
                    if hidden % qh != 0 {
                        return Err(config_err(format!(
                            "hidden_size ({hidden}) is not divisible by num_attention_heads ({qh})"
                        )));
                    }
                    hidden / qh
                }
                None => return Err(config_err("text_config.head_dim is missing")),
            };
            (qh, kvh, hd)
        } else {
            (0, 0, 0)
        };
        let layout = Self {
            family,
            hidden,
            intermediate,
            vocab,
            layer_kinds,
            tie_word_embeddings,
            attn_output_gate,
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

    /// Tensor prefix used in `model.safetensors` for this layout's text tower.
    pub fn tensor_prefix(&self) -> &'static str {
        self.family.tensor_prefix()
    }

    /// Expected shape of the untied output head (`lm_head.weight`), or `None` when tied.
    pub fn lm_head_shape(&self) -> Option<Vec<usize>> {
        if self.tie_word_embeddings {
            None
        } else {
            Some(vec![self.vocab, self.hidden])
        }
    }

    /// Every text tensor the loader reads, **without** [`Self::tensor_prefix`], with its shape.
    ///
    /// The arithmetic is `weights.rs:143-186` and `model.rs:328-341`: a GDN layer's conv runs
    /// over `q | k | v` (`2 * key + value` channels, tessl `GdnProjLayout::conv_dim`), and an
    /// attention layer's `q_proj` holds a query and (when `attn_output_gate` is true) a gate per head.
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
                    let q_rows = if self.attn_output_gate {
                        mul(2, q, "q_proj rows")?
                    } else {
                        q
                    };
                    let kv = mul(self.kv_heads, self.head_dim, "attention kv width")?;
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
}
