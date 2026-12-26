//! `qd-train`: Lappi's Rust fine-tune path, without PyTorch.
//!
//! Plan: `AUDIT/ojas-training-2026-10-01/fable-advice.md` (Fable, 2026-10-01). Kernels are
//! canonical tessl's (CLAUDE.md rule 6); this crate holds what is Lappi-specific: reading the
//! v4 shards behind the held-out door (CLAUDE.md rule 3), the supervision port, and the span
//! head. Every number it produces is checked against the PyTorch trainer it replaces, on the
//! parity ladder in the plan (rungs a-d); rows it writes are `quick` (rule 8).
//!
//! The trainer half (L-trainer): [`step`] is the model-generic step-provider trait the loop
//! drives, [`trainer`] the loop, [`objective`] Lappi's letter + span objective, [`schedule`] the
//! learning-rate schedule, [`recipe`] the optimizer recipe, [`adamw`] the host-side AdamW,
//! [`run_control`] the cap and the digests, [`ledger`] the `ft` row, [`export`] the trained
//! weights, and [`mock`] a tiny CPU model that exercises the loop with no GPU. [`ft_data`] puts
//! the data half's [`shards::Batch`] and the head lane's [`span_head::SpanHead`] behind the
//! objective's traits. [`pyjson`] (the bytes Python hashes) and [`tristate`] are shared by both
//! halves. None of it depends on tessl, so the crate builds and tests on Linux too.

pub mod answer_ids;
pub mod d17;
pub mod dtype_map;
pub mod export;
pub mod files;
pub mod ft_data;
pub mod held_out;
pub mod ledger;
pub mod letter_logits;
pub mod lora_init;
pub mod np_random;
pub mod npy;
pub mod npz;
pub mod objective;
pub mod pool_rule;
pub mod posting_head;
pub mod pyjson;
pub mod remap;
pub mod run_files;
pub mod score_door;
pub mod shard_writer;
pub mod shards;
pub mod span_head;
pub mod supervision;
pub mod tristate;

// The trainer half's moving set lives in ojas (`ojas-train`, imported from this crate at Lappi
// fecfd5d); re-exported under the paths Lappi code and tests always used, so there is one
// definition of each and no copy here to drift. `pyjson` is a Lappi adapter over ojas's: see
// its module doc.
pub use ojas_train::lappi::{adamw, mock, recipe, run_control, schedule};

/// Re-export of `ojas_train::lappi::step`, keeping the `AdamWHyper` alias after upstream
/// renamed `AdamWHyper` to `AdamWConfig`.
pub mod step {
    pub use ojas_train::lappi::step::*;
    pub type AdamWHyper = ojas_train::lappi::step::AdamWConfig;
}

/// Re-export of `ojas_train::lappi::trainer`, keeping the `TrainConfig` alias after upstream
/// renamed `TrainConfig` to `LappiTrainConfig`.
pub mod trainer {
    pub use ojas_train::lappi::trainer::*;
    pub type TrainConfig = ojas_train::lappi::trainer::LappiTrainConfig;
}
/// The base-identity checks every trainer calls before its device opens, owned by qd-export so
/// the export and the merge share them (lane QB, 2026-12-05).
pub use qd_export::identity;
