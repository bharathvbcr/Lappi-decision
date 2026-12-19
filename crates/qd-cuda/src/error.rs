//! Error types for `qd-cuda`, mapping cleanly to [`qd_runtime::refusal::BackendError`].

use qd_runtime::refusal::BackendError;
use thiserror::Error;

/// Every failure the CUDA serving backend can raise before or during serving.
#[derive(Debug, Error)]
pub enum CudaError {
    /// Checkpoint `config.json` is unreadable, malformed, quantized, or outside the allowlist.
    #[error("config: {0}")]
    Config(String),
    /// Checkpoint safetensors weights are missing, packed/quantized, or corrupt.
    #[error("weights: {0}")]
    Weights(String),
    /// Tokenizer load or encoding failure.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    /// No CUDA device is available or the CUDA driver failed to open (never falls back to CPU).
    #[error("no CUDA device available: {0}")]
    NoDevice(String),
    /// Device execution or memory allocation failed.
    #[error("device: {0}")]
    Device(String),
    /// Caller supplied an invalid input, token count, or query shape.
    #[error("input: {0}")]
    Input(String),
    /// Prefix state capacity or token-window limit exceeded.
    #[error("capacity exceeded: {0}")]
    CapacityExceeded(String),
}

pub type Result<T> = std::result::Result<T, CudaError>;

impl CudaError {
    /// Map into the runtime's [`BackendError`] for prefill paths.
    pub fn into_prefill_error(self) -> BackendError {
        match self {
            CudaError::NoDevice(detail) => BackendError::Unavailable { detail },
            other => BackendError::PrefillFailed {
                detail: other.to_string(),
            },
        }
    }

    /// Map into the runtime's [`BackendError`] for decode paths.
    pub fn into_decode_error(self) -> BackendError {
        match self {
            CudaError::NoDevice(detail) => BackendError::Unavailable { detail },
            other => BackendError::DecodeFailed {
                detail: other.to_string(),
            },
        }
    }
}
