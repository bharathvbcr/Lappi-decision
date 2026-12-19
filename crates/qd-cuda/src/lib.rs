//! Native CUDA serving backend for Lappi-decision (`Qwen/Qwen3-8B` dense causal LM).
//!
//! Implements [`qd_runtime::backend::DecisionBackend`] over `ojas-cuda` and `ojas-nn`:
//! - Enforces the shared fail-closed Qwen 3 / 3.5 allowlist (`qd-export::layout::Layout`).
//! - Refuses quantized checkpoints (`quantization_config`, `.scales`, `.biases`, non-float dtypes).
//! - Supports single-file and multi-shard (`model.safetensors.index.json`) checkpoints.
//! - Fails closed with [`CudaError::NoDevice`] when no NVIDIA GPU is available (zero CPU fallback).

pub mod backend;
pub mod config;
pub mod error;
pub mod tokenizer;

pub use backend::{CudaBackendOptions, CudaDecisionBackend, LocalDecisionBackend};
pub use config::CudaModelConfig;
pub use error::{CudaError, Result};
pub use tokenizer::QwenTokenizer;
