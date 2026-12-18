//! `qd-release-check check` has a `train_manifest_file` line: it calls
//! `qd_export::verify_release_train_manifest`, so a release whose train manifest FILE no longer
//! matches the sha256 the release (and the ft ledger's rows; the verifier does not check the ledger's row chain) recorded does not pass,
//! and a check with no ft ledger does not pass either (it is NotRun: tri-state). Card ft-c5ea3e71, item 6's caller
//! (GAP-QD-EXPORT-TRAIN-MANIFEST-FILE-SHA-NOT-IN-ANY-TAMPER-EVIDENT-RECORD-2026-10-18).
//!
//! Every case asserts on the `train_manifest_file` line itself, so the other checks' verdicts
//! (the results file here holds only a header) cannot hide or fake it. No input yields `Pass`
//! unless `verify_release_train_manifest` returned `Ok`: a tampered file, an unreadable ledger and a
//! legacy release with no `train_manifest` block are `Fail`; a missing `--ft-ledger` is `NotRun`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const BIN: &str = env!("CARGO_BIN_EXE_qd-release-check");
const MANIFEST: &[u8] = b"{\"split\":\"train\",\"entries\":[]}";

static N: AtomicU64 = AtomicU64::new(0);

fn tmp() -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "qd-rctm-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

struct Case {
    dir: PathBuf,
    manifest: PathBuf,
}

/// A release that records `MANIFEST`'s bytes under `manifest`, bound to ft row `ft-a`; the
/// ledger at `dir/ft-ledger.jsonl` carries that row with the same sha.
fn case() -> Case {
    let dir = tmp();
    let manifest = dir.join("train.json");
    std::fs::write(&manifest, MANIFEST).unwrap();
    let digest = sha(MANIFEST);
    let rel = dir.join("rel");
    std::fs::create_dir_all(&rel).unwrap();
    let doc = json!({
        "format": "qd-release.v2",
        "trained_families": ["fam.b"],
        "excluded_families": [],
        "trained_slot_shapes": {"fam.b": [["choice:4"]]},
        "expected_identity": {"weight_hash": "w", "calibration_hash": "c"},
        "train_manifest": {
            "path": manifest.display().to_string(),
            "sha256": digest,
            "ledger_binding": {"verified": true, "train_manifest_sha256": digest, "ft_row_ids": ["ft-a"]},
        },
    });
    std::fs::write(rel.join("release_manifest.json"), doc.to_string()).unwrap();
    let row = json!({
        "row_id": "ft-a",
        "run_kind": "ft",
        "status": "completed",
        "prev_row_hash": Value::Null,
        "train_manifest_sha256": digest,
    });
    std::fs::write(dir.join("ft-ledger.jsonl"), format!("{row}\n")).unwrap();
    Case { dir, manifest }
}

/// The `train_manifest_file` line of `check`'s output, and the exit code.
fn line(c: &Case, ledger: Option<&Path>) -> (Option<i32>, String) {
    line_with(c, ledger, None)
}

fn line_with(
    c: &Case,
    ledger: Option<&Path>,
    train_manifest: Option<&Path>,
) -> (Option<i32>, String) {
    let results = c.dir.join("results.jsonl");
    std::fs::write(
        &results,
        json!({"kind": "header", "format": "qd-replay.v1", "weight_hash": "w", "calibration_hash": "c"}).to_string() + "\n",
    )
    .unwrap();
    let mut cmd = Command::new(BIN);
    cmd.args(["check", "--release"])
        .arg(c.dir.join("rel"))
        .arg("--results")
        .arg(&results)
        .arg("--min-answered")
        .arg("1")
        .arg("--repo")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    if let Some(l) = ledger {
        cmd.arg("--ft-ledger").arg(l);
    }
    if let Some(t) = train_manifest {
        cmd.arg("--train-manifest").arg(t);
    }
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let found = stdout
        .lines()
        .find(|l| l.contains("train_manifest_file"))
        .unwrap_or("")
        .to_string();
    (out.status.code(), found)
}

#[test]
fn an_untouched_manifest_with_its_ledger_passes_the_line() {
    let c = case();
    let (_, l) = line(&c, Some(&c.dir.join("ft-ledger.jsonl")));
    assert!(l.starts_with("Pass train_manifest_file"), "{l:?}");
    assert!(
        l.contains(&sha(MANIFEST)),
        "the verified sha is named: {l:?}"
    );
}

#[test]
fn a_manifest_edited_after_the_export_fails_the_line() {
    let c = case();
    std::fs::write(&c.manifest, b"{\"split\":\"train\",\"entries\":[1]}").unwrap();
    let (code, l) = line(&c, Some(&c.dir.join("ft-ledger.jsonl")));
    assert!(l.starts_with("Fail train_manifest_file"), "{l:?}");
    assert!(l.contains("edited or replaced after the export"), "{l:?}");
    assert_eq!(code, Some(1));
}

#[test]
fn no_ft_ledger_is_notrun_with_its_own_reason_never_a_pass() {
    let c = case();
    let (code, l) = line(&c, None);
    assert!(l.starts_with("NotRun train_manifest_file"), "{l:?}");
    assert!(l.contains("no --ft-ledger given"), "{l:?}");
    assert_ne!(code, Some(0), "a check that could not run is not a pass");
}

#[test]
fn a_manifest_moved_since_the_export_passes_with_the_override_and_fails_without_it() {
    let c = case();
    let moved = c.dir.join("moved-train.json");
    std::fs::rename(&c.manifest, &moved).unwrap();
    let ledger = c.dir.join("ft-ledger.jsonl");
    let (_, l) = line(&c, Some(&ledger));
    assert!(
        l.starts_with("Fail train_manifest_file"),
        "recorded path is gone: {l:?}"
    );
    let (_, l) = line_with(&c, Some(&ledger), Some(&moved));
    assert!(l.starts_with("Pass train_manifest_file"), "{l:?}");
}

#[test]
fn an_unreadable_ledger_fails_the_line_and_differs_from_a_missing_flag() {
    let c = case();
    let (code, l) = line(&c, Some(&c.dir.join("absent.jsonl")));
    assert!(l.starts_with("Fail train_manifest_file"), "{l:?}");
    assert!(!l.contains("no ft ledger given"), "{l:?}");
    assert_eq!(code, Some(1));
}

#[test]
fn a_ledger_that_does_not_name_the_manifests_sha_fails_the_line() {
    let c = case();
    let row: Value = json!({
        "row_id": "ft-a",
        "run_kind": "ft",
        "status": "completed",
        "prev_row_hash": Value::Null,
        "train_manifest_sha256": sha(b"other"),
    });
    let other = c.dir.join("other-ledger.jsonl");
    std::fs::write(&other, format!("{row}\n")).unwrap();
    let (_, l) = line(&c, Some(&other));
    assert!(l.starts_with("Fail train_manifest_file"), "{l:?}");
}

#[test]
fn a_release_with_no_train_manifest_block_fails_the_line() {
    let c = case();
    let rel = c.dir.join("rel/release_manifest.json");
    let mut doc: Value = serde_json::from_slice(&std::fs::read(&rel).unwrap()).unwrap();
    doc.as_object_mut().unwrap().remove("train_manifest");
    std::fs::write(&rel, doc.to_string()).unwrap();
    let (_, l) = line(&c, Some(&c.dir.join("ft-ledger.jsonl")));
    assert!(l.starts_with("Fail train_manifest_file"), "{l:?}");
}

#[test]
fn a_tampered_manifest_makes_the_whole_check_exit_one_not_zero_or_three() {
    let c = case();
    std::fs::write(&c.manifest, b"tampered").unwrap();
    let (code, _) = line(&c, Some(&c.dir.join("ft-ledger.jsonl")));
    assert_eq!(
        code,
        Some(1),
        "Fail beats everything the results header leaves NotRun"
    );
}

#[test]
fn a_chainless_ledger_without_prev_row_hash_is_refused() {
    let c = case();
    let row = json!({"row_id": "ft-a", "run_kind": "ft", "status": "completed", "train_manifest_sha256": sha(MANIFEST)});
    let chainless = c.dir.join("chainless.jsonl");
    std::fs::write(&chainless, format!("{row}\n")).unwrap();
    let (code, l) = line(&c, Some(&chainless));
    assert!(l.starts_with("Fail train_manifest_file"), "{l:?}");
    assert!(l.contains("prev_row_hash"), "{l:?}");
    assert_eq!(code, Some(1));
}

#[test]
fn a_broken_ledger_hash_chain_is_refused() {
    let c = case();
    let row1 = json!({"row_id": "ft-0", "run_kind": "ft", "status": "completed", "prev_row_hash": Value::Null});
    let row2 = json!({
        "row_id": "ft-a",
        "run_kind": "ft",
        "status": "completed",
        "prev_row_hash": "0".repeat(64),
        "train_manifest_sha256": sha(MANIFEST),
    });
    let broken = c.dir.join("broken-chain.jsonl");
    std::fs::write(&broken, format!("{row1}\n{row2}\n")).unwrap();
    let (code, l) = line(&c, Some(&broken));
    assert!(l.starts_with("Fail train_manifest_file"), "{l:?}");
    assert!(l.contains("broken ledger chain"), "{l:?}");
    assert_eq!(code, Some(1));
}

#[test]
fn non_string_ft_row_ids_are_refused_rather_than_dropped() {
    let c = case();
    let rel = c.dir.join("rel/release_manifest.json");
    let mut doc: Value = serde_json::from_slice(&std::fs::read(&rel).unwrap()).unwrap();
    doc["train_manifest"]["ledger_binding"]["ft_row_ids"] = json!(["ft-a", 42]);
    std::fs::write(&rel, doc.to_string()).unwrap();
    let (code, l) = line(&c, Some(&c.dir.join("ft-ledger.jsonl")));
    assert!(l.starts_with("Fail train_manifest_file"), "{l:?}");
    assert!(l.contains("not a string"), "{l:?}");
    assert_eq!(code, Some(1));
}
