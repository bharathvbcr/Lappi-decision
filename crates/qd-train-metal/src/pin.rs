//! The ojas pin, at the run's door.
//!
//! This crate builds against the `ojas` checkout beside the repo by path, so what a row's
//! numbers were produced by is whatever commit that checkout was on. `upstream.lock.json` names
//! the commit; [`check_ojas`] compares the checkout's HEAD with it (through `qd-preflight`'s
//! `pin`, the one implementation of "what commit is that sibling on", which the `make pin` gate
//! also runs) and refuses a run that differs.
//!
//! `--unpinned-ojas` lifts the refusal and nothing else: the row is marked with the reason
//! `unpinned ojas` ([`mark_quick_reason`]), and the row is `quick` regardless (rule 8: every row
//! this binary writes is quick, so a pin can only make a row stricter). An unpinned run can
//! never read as a promotable one. The flag also applies when the lock or the checkout's HEAD
//! cannot be read: an unverifiable pin is an unpinned run, never a pinned one.
//!
//! Portable: this file reads two small files and compares two strings, so it is tested on any
//! host. Only the run that calls it is macOS-only.

use std::path::Path;

// The door's state and refusal moved to `qd_preflight::pin` (Lappi v2 lane G, 2026-12-04) so the
// CUDA trainer checks the pin by the same rule; re-exported under the names this crate always used.
pub use qd_preflight::pin::{OJAS_KEY, PinState, UNPINNED_REASON, mark_quick_reason};

/// The ojas workspace ojas-qwen35 is built from (`../../../ojas` from this manifest, the same
/// directory `Cargo.toml`'s path dependencies reach).
pub const OJAS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../ojas");
/// The lock at the repository root.
pub const LOCK_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../upstream.lock.json");

/// Check the checkout at `ojas_dir` against `lock_path`. `Err` is the refusal, naming both
/// commits when both are known (`qd_preflight::pin::check_ojas_at_door`).
pub fn check_ojas(
    lock_path: &Path,
    ojas_dir: &Path,
    allow_unpinned: bool,
) -> Result<PinState, String> {
    qd_preflight::pin::check_ojas_at_door(lock_path, ojas_dir, allow_unpinned)
}
