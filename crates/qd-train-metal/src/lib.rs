//! `qd-train-metal`: Lappi's fine-tune on Apple silicon, without PyTorch.
//!
//! `qd-train` owns the objective, the ledger row and the export; the loop, the schedule and the
//! optimizer recipe are ojas-train's (`qd_train::trainer` and friends re-export
//! `ojas_train::lappi`). This crate adds the one thing that knows a GPU: `provider`, which opens
//! ojas-model's `TapeStepProvider` (a Qwen3.5 text tower on ojas's Tape over canonical tessl's
//! Metal kernels) for a LoRA run or a full fine-tune. The provider implements the loop's
//! `StepProvider` itself, so nothing here adapts a call. ojas never depends on Lappi.
//!
//! `run` wires one run end to end: the train shard set through the held-out door, the
//! identity-remap check ([`remap`]), the span head from its initial-weights file, the D17 readout
//! (LoRA), the loop under the recipe's optimizer table, the scorer's Metal export (full fine-tune
//! only), a per-step loss log, and a `ledger/mac-ojas-*.jsonl` row, always `quick`. [`args`] is
//! the command line, and refuses what this trainer cannot honour before anything is read or
//! opened.
//!
//! **What runs where.** [`args`], [`dtype_map`] and [`remap`] are portable and tested on any host
//! by `cargo test`. `provider` and `run` are macOS-only, because tessl is. `cargo test` never
//! touches the GPU.
//!
//! **History.** Until ojas f678ba7 the provider was ojas-qwen35's whole-step shell
//! (`Qwen35Step`), full fine-tuning only, with its own bf16-operand mode and the rung (a)/(b)
//! GPU parity tests against it. That shell is retired; those tests went with it, and the Tape's
//! own Metal-against-CPU tests (ojas `ojas-qwen35/tests/gpu_tape_provider.rs`) cover the step.

pub mod args;
pub mod attestation;
pub mod base_shards;
/// The base's dtype-map digest, owned by qd-train (moved there so qd-train-cuda shares it).
pub use qd_train::dtype_map;
pub mod pin;
/// The identity-remap check, owned by qd-train (moved there so qd-span-extract shares it).
pub use qd_train::remap;
/// Portable single-file and multi-shard safetensors resolution with per-shard SHA-256 verification.
pub mod shards;

#[cfg(target_os = "macos")]
pub mod provider;
#[cfg(target_os = "macos")]
pub mod run;
