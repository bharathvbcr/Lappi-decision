//! Fail-closed error types and structured `OjasError` -> `BackendError` mapping.
//!
//! Device loss (`OjasError::DeviceLost`) and capacity faults (`OjasError::CapacityExceeded` with
//! optional `CapacityDetail`) are surfaced with full structured diagnostics and never trigger a
//! silent CPU fallback.

use ojas_core::{CapacityDetail, OjasError};
use qd_runtime::BackendError;

/// Errors raised while loading or validating a CUDA serving checkpoint.
#[derive(Debug, thiserror::Error)]
pub enum CudaServeError {
    #[error("config error: {0}")]
    Config(String),
    #[error("weights error: {0}")]
    Weights(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("device error: {0}")]
    Device(String),
    #[error("capacity exceeded: {0}")]
    Capacity(String),
}

pub type Result<T> = std::result::Result<T, CudaServeError>;

/// Format an `OjasError::CapacityExceeded` including its structured [`CapacityDetail`] when present.
pub fn format_capacity_exceeded(
    requested: u64,
    cap: u64,
    live: u64,
    detail: Option<&CapacityDetail>,
) -> String {
    match detail {
        Some(d) => {
            let mut msg = format!(
                "capacity exceeded ({:?}, requested={}, cap={}, live={}",
                d.cause, requested, cap, live
            );
            if let Some(op) = &d.op {
                msg.push_str(&format!(", op={op}"));
            }
            if let Some(ord) = d.device_ordinal {
                match &d.device_name {
                    Some(name) => msg.push_str(&format!(", device={ord}:{name}")),
                    None => msg.push_str(&format!(", device={ord}")),
                }
            } else if let Some(name) = &d.device_name {
                msg.push_str(&format!(", device={name}"));
            }
            if let Some(total) = d.total_vram {
                msg.push_str(&format!(", total_vram={total}"));
            }
            if let Some(text) = &d.detail
                && !text.is_empty()
            {
                msg.push_str(&format!(", detail={text}"));
            }
            msg.push(')');
            msg
        }
        None => format!("capacity exceeded (requested={requested}, cap={cap}, live={live})"),
    }
}

/// Map an [`OjasError`] into a [`BackendError`] without silently falling back to CPU.
pub fn map_ojas_error(stage: &str, err: OjasError) -> BackendError {
    match err {
        OjasError::DeviceLost { backend, detail } => BackendError::Poisoned {
            reason: format!("{stage}: device lost on {backend:?}: {detail}"),
        },
        OjasError::Poisoned => BackendError::Poisoned {
            reason: format!("{stage}: backend runtime poisoned"),
        },
        OjasError::CapacityExceeded {
            requested,
            cap,
            live,
            detail,
        } => {
            let formatted = format!(
                "{stage}: {}",
                format_capacity_exceeded(requested, cap, live, detail.as_deref())
            );
            if stage == "prefill" {
                BackendError::PrefillFailed { detail: formatted }
            } else if stage == "decode" {
                BackendError::DecodeFailed { detail: formatted }
            } else {
                BackendError::Unavailable { detail: formatted }
            }
        }
        OjasError::Unsupported { op, detail } => BackendError::Unavailable {
            detail: format!("{stage}: unsupported op {op}: {detail}"),
        },
        other => {
            let detail = format!("{stage}: {other}");
            if stage == "prefill" {
                BackendError::PrefillFailed { detail }
            } else if stage == "decode" {
                BackendError::DecodeFailed { detail }
            } else {
                BackendError::Unavailable { detail }
            }
        }
    }
}
