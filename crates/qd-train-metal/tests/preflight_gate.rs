//! The shared training preflight gate `run()` runs: `qd-preflight --require-all` on the `mac`
//! hardware target, with the run's artifact manifest and its snapshot's `config.json`.

#![cfg(target_os = "macos")]

mod run_v64;

use qd_train_metal::run::{HARDWARE_TARGET, preflight_gate};
use run_v64::{args, scratch};

#[test]
fn run_gates_on_the_mac_target_with_the_artifacts_manifest_and_the_snapshot() {
    let root = scratch("preflight-gate");
    let mut a = args(&root, 1);
    a.preflight_artifacts = Some(root.join("artifacts.json"));
    let gate = preflight_gate(&a);
    assert_eq!(HARDWARE_TARGET, "mac");
    assert_eq!(gate.hardware_target.as_deref(), Some("mac"));
    assert!(gate.require_all_preflight, "--require-all is never dropped");
    assert_eq!(gate.artifacts, a.preflight_artifacts);
    assert_eq!(gate.model_config.as_ref(), Some(&a.snapshot));
    assert_eq!(gate.train_shards, a.shards);
    assert_eq!(gate.repo_root, a.repo);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_run_without_an_artifacts_manifest_still_asks_the_gate_for_one() {
    let root = scratch("preflight-gate-none");
    let a = args(&root, 1);
    let gate = preflight_gate(&a);
    assert_eq!(
        gate.artifacts, None,
        "no manifest is passed through as none, so qd-preflight reports artifacts NOT_RUN"
    );
    assert_eq!(gate.hardware_target.as_deref(), Some("mac"));
    std::fs::remove_dir_all(&root).unwrap();
}
