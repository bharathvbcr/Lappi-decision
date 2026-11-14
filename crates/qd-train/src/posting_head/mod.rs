//! J4's posting heads: the maths of the step-6 head trainer
//! (`amendment_2026_11_13_j4_features_and_heads.head_recipe`,
//! `amendment_2026_11_14_j4_head_trainer`, `AUDIT/job-model-2026-11-09/fable-ruling-2026-11-14-j4-head-trainer.md`).
//!
//! * [`data`]: standardisation, the outputs a head has, class weights.
//! * [`lbfgs`]: full-batch L-BFGS and the More-Thuente line search (scipy's `dcsrch` port).
//! * [`linear`]: the linear head's objective and fit.
//! * [`mlp`]: the MLP head, generic over f32 and f64, trained by ojas-train's AdamW.
//! * [`metrics`]: argmax, macro-F1, temperature and thresholds.
//! * [`head_file`]: the head's safetensors file and its sha256.
//!
//! Nothing here reads a cache, a label file or a ledger: the gate that admits those, and every
//! refusal the amendments register, is `qd-heads`. This module computes on what it is handed.

pub mod data;
pub mod head_file;
pub mod lbfgs;
pub mod linear;
pub mod metrics;
pub mod mlp;
