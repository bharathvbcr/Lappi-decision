//! `qd-metal` — Qwen3.5-2B decision inference on Apple silicon through tessl's Metal kernels.
//!
//! Plan: `docs/train-plan-2026-09-28.md`, Lane B Phase 2. This crate implements
//! [`qd_runtime::backend::DecisionBackend`]; every kernel it dispatches lives in canonical tessl
//! (`~/Code/research/tessl`, CLAUDE.md rule 6), which this crate uses and never edits.
//!
//! | Module | Holds |
//! | --- | --- |
//! | [`config`] | `config.json` → shapes, refused where the kernels do not implement them |
//! | [`safetensors`] | the checkpoint reader (hand-parsed header, positioned reads) |
//! | [`tokenizer`] | `tokenizer.json` via `tokenizers`, and the 17 answer-letter ids |
//! | [`weights`] | checkpoint tensors → the packed layouts the kernels read (CPU), and D17, the 17-row readout delta |
//! | [`span`] | the span pointer head: provenance-gated loading, line → token mapping, scores (CPU) |
//! | [`model`] | the GPU model: upload, prefill, snapshot-continuation decode, answer scoring |
//! | [`backend`] | [`backend::MetalBackend`]: the `DecisionBackend`, on one GPU-owning thread |
//! | [`serve`] | `qd-metal-serve`'s wiring: release -> backend -> runtime -> service |
//! | [`decision`] | `qd-metal-bench --decision`: one real decision, timed, A/B over flags |
//! | [`parity_row`] | the parity gate's result as a ledger row |
//! | [`ledger`] | `ledger/mac-qd-metal-*.jsonl` rows and what ran (executable, tessl state) |
//! | [`window`] | a registration's context window: the shard pre-pass and the served ids, one cut |
//! | [`letter_rows`] | `qd-metal-letter-logits`' rows and outputs: the torch scorer's rows, its logits layout (CPU) |
//! | [`quant_gate`] | the D3 quantisation gate: flips and ECE of q8/q4 arms against bf16, read against a 3-seed noise floor (CPU) |
//!
//! Tests that need the model snapshot or the GPU are `#[ignore]`d and named `snapshot_*` /
//! `gpu_*`: `cargo test` never touches the GPU, and an ignored test is reported as ignored, not
//! as passed.

pub mod backend;
pub mod choice;
pub mod config;
pub mod decision;
pub mod error;
pub mod ledger;
pub mod letter_rows;
pub mod model;
pub mod parity_row;
pub mod quant_gate;
pub mod safetensors;
pub mod serve;
pub mod span;
pub mod tokenizer;
pub mod weights;
pub mod window;

pub use error::{MetalError, Result};
