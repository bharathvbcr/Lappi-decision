//! `qd-span-extract`: span features of a Lappi tower on ojas's Metal Qwen3.5 forward.
//!
//! The ojas replacement for the PyTorch MPS forward in
//! `AUDIT/wsp-span-head-2026-11-08/extract.py`. Per span row it caches the final-norm hidden
//! row at the query and at every distinct line start, and decodes two span heads on them,
//! in the same on-disk layout ([`cache`]), so `score.py` and [`compare`] read an ojas cache
//! and a torch cache alike.
//!
//! * [`plan`]: batches that share one padded width (the port of span_refit_extract's planner).
//! * [`cache`]: the layout, the resumable writer and the reader.
//! * [`heads`]: the shipped head (A0) and seed 1's head (A1), and the decode rule.
//! * [`compare`]: an ojas cache against a torch cache, under a pre-registration's thresholds.
//! * [`posting`]: one feature vector per job posting, read by all four choice slots.
//! * [`ready`]: that vector against a torch cache, under the span pre-registration's relative-L2 bound.
//! * [`tower`] and [`extract`] (macOS only, where tessl builds): the forward and the pass.
//!
//! Rows come through qd-train's shard door, so rule 3 (no held-out data) is enforced here
//! exactly as in the trainer.

pub mod cache;
pub mod compare;
pub mod heads;
pub mod plan;
pub mod posting;
pub mod ready;

#[cfg(target_os = "macos")]
pub mod extract;
#[cfg(target_os = "macos")]
pub mod tower;
