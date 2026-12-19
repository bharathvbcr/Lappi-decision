//! CUDA [`qd_runtime::backend::DecisionBackend`] over `ojas-cuda`.
//!
//! Supports both Qwen 3 dense checkpoints (single-file and multi-shard
//! `model.safetensors.index.json`, untied `lm_head`, per-head QK-Norm before RoPE) and
//! Qwen3.5-2B-Base checkpoints. Fails closed on quantized checkpoints, packed side tensors
//! (`.scales`/`.biases`), missing CUDA devices, `OjasError::DeviceLost`, and
//! `OjasError::CapacityExceeded` (preserving structured `CapacityDetail`) with zero CPU fallback.

#![forbid(unsafe_code)]

pub mod backend;
pub mod config;
pub mod error;
pub mod tokenizer;

pub use backend::{
    BACKEND_NAME_PREFIX, CudaBackend, CudaConfig, CudaDecisionEngine, LocalDecisionBackend,
    STATE_RECORD_BYTES, StateRecord,
};
pub use config::{ModelConfig, Qwen35Config};
pub use error::{CudaServeError, Result, format_capacity_exceeded, map_ojas_error};
pub use tokenizer::{CudaTokenizer, LETTER_ROWS};
