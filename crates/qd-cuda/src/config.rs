//! Fail-closed Hugging Face `config.json` parsing for `qd-cuda`.
//!
//! Accepts:
//! - Qwen 3 dense checkpoints (`model_type = "qwen3"`, untied or tied `lm_head`, QK-Norm before RoPE)
//! - Qwen3.5-2B-Base checkpoints (strict Qwen3.5 hybrid GDN + gated full-attention checks)
//!
//! Refuses quantized checkpoints (`quantization` / `quantization_config`), unsupported model types,
//! and malformed configs fail-closed.

use std::path::Path;

use ojas_nn::{DenseArchitecture, DenseCausalLmConfig};
use serde_json::Value;

use crate::error::{CudaServeError, Result};

/// Supported serving architectures in `qd-cuda`.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelConfig {
    /// Qwen 3 dense causal LM (validated via `ojas_nn::DenseCausalLmConfig`).
    Qwen3(DenseCausalLmConfig),
    /// Qwen3.5 hybrid GDN + full-attention text tower.
    Qwen35(Qwen35Config),
}

/// Validated Qwen3.5 text-tower configuration (preserving strict Qwen3.5-2B-Base invariants).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub rms_norm_eps: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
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

        // Reject quantized checkpoints across all architectures.
        for key in ["quantization", "quantization_config"] {
            if root.get(key).is_some_and(|v| !v.is_null())
                || tc.get(key).is_some_and(|v| !v.is_null())
            {
                return Err(CudaServeError::Config(format!(
                    "config.json declares {key}; quantized checkpoints are refused"
                )));
            }
        }

        if tc.get("model_type").and_then(Value::as_str) == Some("qwen3") {
            let cfg = DenseCausalLmConfig::from_hf_json(&tc.to_string())
                .map_err(|e| CudaServeError::Config(e.to_string()))?;
            if cfg.architecture != DenseArchitecture::Qwen3 {
                return Err(CudaServeError::Config(format!(
                    "expected qwen3 architecture, got {:?}",
                    cfg.architecture
                )));
            }
            return Ok(Self::Qwen3(cfg));
        }

        // Strict Qwen3.5 validation (matches qd-metal's unrelaxed Qwen3.5-2B-Base checks).
        Self::parse_qwen35(&root, tc).map(Self::Qwen35)
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            ModelConfig::Qwen3(c) => c.vocab_size,
            ModelConfig::Qwen35(c) => c.vocab_size,
        }
    }

    pub fn hidden_size(&self) -> usize {
        match self {
            ModelConfig::Qwen3(c) => c.hidden_size,
            ModelConfig::Qwen35(c) => c.hidden_size,
        }
    }

    pub fn model_family(&self) -> &'static str {
        match self {
            ModelConfig::Qwen3(_) => "qwen3",
            ModelConfig::Qwen35(_) => "qwen3.5",
        }
    }

    pub fn text_prefix(&self) -> &'static str {
        match self {
            ModelConfig::Qwen3(_) => "model.",
            ModelConfig::Qwen35(_) => "model.language_model.",
        }
    }

    pub fn tie_word_embeddings(&self) -> bool {
        match self {
            ModelConfig::Qwen3(c) => c.tie_word_embeddings,
            ModelConfig::Qwen35(c) => c.tie_word_embeddings,
        }
    }

    fn parse_qwen35(root: &Value, tc: &Value) -> Result<Qwen35Config> {
        let req_usize = |obj: &Value, key: &str| -> Result<usize> {
            let v = obj
                .get(key)
                .ok_or_else(|| CudaServeError::Config(format!("text_config.{key} is missing")))?
                .as_u64()
                .ok_or_else(|| {
                    CudaServeError::Config(format!("text_config.{key} is not a non-negative int"))
                })?;
            let v = usize::try_from(v).map_err(|_| {
                CudaServeError::Config(format!("text_config.{key} overflows usize"))
            })?;
            if v == 0 {
                return Err(CudaServeError::Config(format!("text_config.{key} is zero")));
            }
            Ok(v)
        };
        let req_f64 = |obj: &Value, key: &str| -> Result<f64> {
            let v = obj
                .get(key)
                .ok_or_else(|| CudaServeError::Config(format!("text_config.{key} is missing")))?
                .as_f64()
                .ok_or_else(|| {
                    CudaServeError::Config(format!("text_config.{key} is not a number"))
                })?;
            if !v.is_finite() {
                return Err(CudaServeError::Config(format!(
                    "text_config.{key} is not finite"
                )));
            }
            Ok(v)
        };

        let hidden_size = req_usize(tc, "hidden_size")?;
        let intermediate_size = req_usize(tc, "intermediate_size")?;
        let vocab_size = req_usize(tc, "vocab_size")?;
        let num_hidden_layers = req_usize(tc, "num_hidden_layers")?;

        let types = tc
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| CudaServeError::Config("text_config.layer_types is missing".into()))?;
        if types.len() != num_hidden_layers {
            return Err(CudaServeError::Config(format!(
                "text_config.layer_types has {} entries for {num_hidden_layers} layers",
                types.len()
            )));
        }
        for (i, t) in types.iter().enumerate() {
            if !matches!(t.as_str(), Some("linear_attention" | "full_attention")) {
                return Err(CudaServeError::Config(format!(
                    "text_config.layer_types[{i}] is {t:?}, not linear_attention/full_attention"
                )));
            }
        }

        if tc.get("hidden_act").and_then(Value::as_str) != Some("silu") {
            return Err(CudaServeError::Config(
                "text_config.hidden_act must be \"silu\"".into(),
            ));
        }
        if tc.get("attn_output_gate").and_then(Value::as_bool) != Some(true) {
            return Err(CudaServeError::Config(
                "text_config.attn_output_gate must be true for Qwen3.5".into(),
            ));
        }
        if tc.get("attention_bias").and_then(Value::as_bool) != Some(false) {
            return Err(CudaServeError::Config(
                "text_config.attention_bias must be false for Qwen3.5".into(),
            ));
        }
        let tie_word_embeddings = root
            .get("tie_word_embeddings")
            .or_else(|| tc.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !tie_word_embeddings {
            return Err(CudaServeError::Config(
                "tie_word_embeddings must be true for Qwen3.5".into(),
            ));
        }

        let rms_norm_eps = req_f64(tc, "rms_norm_eps")? as f32;
        if !(rms_norm_eps.is_finite() && rms_norm_eps > 0.0) {
            return Err(CudaServeError::Config(
                "text_config.rms_norm_eps must be positive".into(),
            ));
        }

        let linear_key_head_dim = req_usize(tc, "linear_key_head_dim")?;
        let linear_num_key_heads = req_usize(tc, "linear_num_key_heads")?;
        let linear_num_value_heads = req_usize(tc, "linear_num_value_heads")?;
        let linear_value_head_dim = req_usize(tc, "linear_value_head_dim")?;
        let linear_conv_kernel_dim = req_usize(tc, "linear_conv_kernel_dim")?;

        let num_attention_heads = req_usize(tc, "num_attention_heads")?;
        let num_key_value_heads = req_usize(tc, "num_key_value_heads")?;
        if !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(CudaServeError::Config(format!(
                "num_attention_heads {num_attention_heads} not divisible by num_key_value_heads {num_key_value_heads}"
            )));
        }
        let head_dim = req_usize(tc, "head_dim")?;
        if head_dim != 256 {
            return Err(CudaServeError::Config(format!(
                "text_config.head_dim is {head_dim}; Qwen3.5 requires 256"
            )));
        }

        let rope = tc.get("rope_parameters").ok_or_else(|| {
            CudaServeError::Config("text_config.rope_parameters is missing".into())
        })?;
        if rope.get("rope_type").and_then(Value::as_str) != Some("default") {
            return Err(CudaServeError::Config(
                "text_config.rope_parameters.rope_type must be \"default\"".into(),
            ));
        }
        let rope_theta = req_f64(rope, "rope_theta")? as f32;
        let factor = req_f64(rope, "partial_rotary_factor")?;
        let rotary = (head_dim as f64) * factor;
        if rope_theta <= 0.0 || rotary.fract() != 0.0 || rotary <= 0.0 || rotary > head_dim as f64 {
            return Err(CudaServeError::Config(format!(
                "invalid Qwen3.5 rope parameters: theta={rope_theta}, factor={factor}"
            )));
        }
        let rotary_dim = rotary as usize;
        if !rotary_dim.is_multiple_of(2) {
            return Err(CudaServeError::Config(format!(
                "rotary_dim {rotary_dim} must be even"
            )));
        }

        Ok(Qwen35Config {
            hidden_size,
            intermediate_size,
            vocab_size,
            num_hidden_layers,
            rms_norm_eps,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            tie_word_embeddings,
            linear_key_head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_value_head_dim,
            linear_conv_kernel_dim,
        })
    }
}
