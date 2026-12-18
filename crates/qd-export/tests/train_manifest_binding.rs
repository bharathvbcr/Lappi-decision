//! What ties the train manifest `qd-export` reads to the weights it exports.
//!
//! * `slot_shape_digest`: a versioned digest over every entry's `slot_shape`, re-derived on read.
//!   `slot_shape` decides what a release admits and sits outside `data_snapshot_hash`, so an edit
//!   to one entry that leaves the digest alone is refused (defence in depth).
//! * `--ft-ledger`: when given, the train manifest's file sha256 must equal the
//!   `train_manifest_sha256` row field of every ft row the release is built from. A differing
//!   value is refused, and an ABSENT field is refused too: absent means not recorded, which is
//!   not the same as matching. This depends on the W2-1 lane adding that optional field to the
//!   ft LedgerRow; the fixture rows here carry it under that name.
//! * No `--ft-ledger`: the release says the binding was not verified, in words a reader cannot
//!   mistake for a pass.

mod common;

use std::path::{Path, PathBuf};

use qd_export::export;
use serde_json::{Value, json};

const DIGEST_VECTOR: &str = "ac5cb778fa420b231bf726ea7bf8e99d7d8e8319c29090c075fa4bc2aa6bfa39";

/// The digest, spelled out as `python/qd_data/manifest.py::slot_shape_digest` defines it.
fn digest(entries: &[Value]) -> String {
    let mut rows: Vec<&Value> = entries.iter().collect();
    rows.sort_by_key(|e| e["row_id"].as_str().unwrap().to_string());
    let body: String = rows
        .iter()
        .map(|e| {
            let keys: Vec<&str> = e["slot_shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|k| k.as_str().unwrap())
                .collect();
            format!(
                "{}\t{}\t{}\n",
                e["row_id"].as_str().unwrap(),
                e["content_hash"].as_str().unwrap(),
                keys.join(",")
            )
        })
        .collect();
    qd_runtime::hex(&qd_runtime::sha256(body.as_bytes()))
}

fn entries() -> Vec<Value> {
    ["code.defect_class", "devcouncil.verdict"]
        .iter()
        .enumerate()
        .map(|(i, family)| {
            json!({
                "row_id": format!("train-row-{i}"), "content_hash": format!("{i:064x}"), "split": "train",
                "source_id": "test/source", "host": "test", "family_id": family, "slot_shape": ["choice:5"],
                "repo_key": format!("repo-{i}"), "identity_key": format!("identity-{i}"),
                "licence_id": "MIT", "obligations": [],
            })
        })
        .collect()
}

fn manifest_doc(entries: &[Value], digest_value: Option<&str>) -> Value {
    let mut doc = json!({
        "manifest_format_version": 1, "split": "train", "data_snapshot_hash": "ab".repeat(32),
        "n_rows": entries.len(), "held_out_families": ["code.language_id", "qa.answerability"],
        "entries": entries,
    });
    if let Some(d) = digest_value {
        doc["slot_shape_digest"] = json!({"version": 1, "sha256": d});
    }
    doc
}

fn write_manifest(path: &Path, doc: &Value) -> String {
    let bytes = serde_json::to_vec_pretty(doc).unwrap();
    std::fs::write(path, &bytes).unwrap();
    qd_runtime::hex(&qd_runtime::sha256(&bytes))
}

fn good_manifest(path: &Path) -> String {
    let e = entries();
    write_manifest(path, &manifest_doc(&e, Some(&digest(&e))))
}

fn ledger(dir: &Path, rows: &[Value]) -> PathBuf {
    let path = dir.join("ft-ledger.jsonl");
    let mut prev: Option<String> = None;
    let mut out = String::new();
    for row in rows {
        let mut obj = row.clone();
        if let Some(map) = obj.as_object_mut() {
            map.insert(
                "prev_row_hash".to_string(),
                match &prev {
                    None => Value::Null,
                    Some(h) => Value::String(h.clone()),
                },
            );
        }
        let line = obj.to_string();
        prev = Some(qd_runtime::hex(&qd_runtime::sha256(line.as_bytes())));
        out.push_str(&line);
        out.push('\n');
    }
    std::fs::write(&path, out).unwrap();
    path
}

fn ft_row(id: &str, seed: u64, sha: Option<&str>) -> Value {
    let mut row =
        json!({"row_id": id, "run_kind": "ft", "status": "completed", "protocol": {"seed": seed}});
    if let Some(sha) = sha {
        row["train_manifest_sha256"] = json!(sha);
    }
    row
}

fn rows_with(sha: &str) -> Vec<Value> {
    common::FT_ROW_IDS
        .iter()
        .enumerate()
        .map(|(i, id)| ft_row(id, i as u64, Some(sha)))
        .collect()
}

fn refused(req: &qd_export::ExportRequest, needle: &str) {
    let err = export(req).expect_err("this export must be refused");
    assert!(
        err.detail.contains(needle),
        "{needle:?} not in {}",
        err.detail
    );
    assert!(!req.out.exists(), "a refused export left a release");
}

fn release_manifest(out: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(out.join("release_manifest.json")).unwrap()).unwrap()
}

#[test]
fn the_digest_definition_has_the_pinned_value() {
    let e =
        json!({"row_id": "r1", "content_hash": "0".repeat(64), "slot_shape": ["choice:5", "span"]});
    assert_eq!(digest(&[e]), DIGEST_VECTOR);
}

#[test]
fn a_manifest_whose_digest_matches_its_entries_is_read() {
    let fx = common::standard();
    good_manifest(&fx.train_manifest);
    export(&fx.request()).expect("a digest-bound manifest exports");
}

#[test]
fn one_edited_slot_shape_with_the_old_digest_is_refused() {
    let fx = common::standard();
    let mut e = entries();
    let d = digest(&e);
    e[0]["slot_shape"] = json!(["choice:16"]);
    write_manifest(&fx.train_manifest, &manifest_doc(&e, Some(&d)));
    refused(&fx.request(), "slot_shape_digest");
}

#[test]
fn a_manifest_with_no_digest_or_an_unknown_digest_version_is_refused() {
    let fx = common::standard();
    let e = entries();
    write_manifest(&fx.train_manifest, &manifest_doc(&e, None));
    refused(&fx.request(), "slot_shape_digest");
    let mut doc = manifest_doc(&e, Some(&digest(&e)));
    doc["slot_shape_digest"]["version"] = json!(2);
    write_manifest(&fx.train_manifest, &doc);
    refused(&fx.request(), "slot_shape_digest");
}

#[test]
fn a_ledger_whose_rows_record_this_manifests_sha_binds_it_and_the_release_says_so() {
    let fx = common::standard();
    let sha = good_manifest(&fx.train_manifest);
    let mut req = fx.request();
    req.ft_ledger = Some(ledger(&fx.dir.0, &rows_with(&sha)));
    export(&req).expect("bound");
    let m = release_manifest(&fx.out);
    assert_eq!(
        m["train_manifest"]["ledger_binding"]["verified"],
        json!(true)
    );
    assert_eq!(
        m["train_manifest"]["ledger_binding"]["train_manifest_sha256"],
        json!(sha)
    );
}

#[test]
fn a_train_manifest_edited_after_the_ledger_recorded_it_is_refused_even_with_a_fresh_digest() {
    let fx = common::standard();
    let sha = good_manifest(&fx.train_manifest);
    let mut e = entries();
    e[0]["slot_shape"] = json!(["choice:16"]);
    write_manifest(&fx.train_manifest, &manifest_doc(&e, Some(&digest(&e))));
    let mut req = fx.request();
    req.ft_ledger = Some(ledger(&fx.dir.0, &rows_with(&sha)));
    refused(&req, "train_manifest_sha256");
}

#[test]
fn one_row_recording_another_sha_is_refused_and_named() {
    let fx = common::standard();
    let sha = good_manifest(&fx.train_manifest);
    let mut rows = rows_with(&sha);
    rows[1]["train_manifest_sha256"] = json!("0".repeat(64));
    let mut req = fx.request();
    req.ft_ledger = Some(ledger(&fx.dir.0, &rows));
    refused(&req, common::FT_ROW_IDS[1]);
}

#[test]
fn a_row_with_no_recorded_sha_is_refused_not_skipped() {
    let fx = common::standard();
    let sha = good_manifest(&fx.train_manifest);
    let mut rows = rows_with(&sha);
    rows[2] = ft_row(common::FT_ROW_IDS[2], 2, None);
    let mut req = fx.request();
    req.ft_ledger = Some(ledger(&fx.dir.0, &rows));
    refused(&req, "not recorded");
}

#[test]
fn a_row_the_source_manifest_names_but_the_ledger_lacks_is_refused() {
    let fx = common::standard();
    let sha = good_manifest(&fx.train_manifest);
    let mut rows = rows_with(&sha);
    rows.pop();
    let mut req = fx.request();
    req.ft_ledger = Some(ledger(&fx.dir.0, &rows));
    refused(&req, common::FT_ROW_IDS[2]);
}

#[test]
fn with_no_ledger_the_release_says_the_binding_was_not_verified() {
    let fx = common::standard();
    good_manifest(&fx.train_manifest);
    export(&fx.request()).expect("exports");
    let b = &release_manifest(&fx.out)["train_manifest"]["ledger_binding"];
    assert_eq!(b["verified"], json!(false));
    assert!(b["reason"].as_str().unwrap().contains("--ft-ledger"), "{b}");
}

fn verify_err(out: &Path, ledger: Option<&Path>, over: Option<&Path>, needle: &str) {
    let err = qd_export::verify_release_train_manifest(out, ledger, over)
        .expect_err("this verification must be refused");
    assert!(
        err.detail.contains(needle),
        "{needle:?} not in {}",
        err.detail
    );
}

/// Export bound to a ledger; the ledger's path comes back for the verify calls.
fn bound_release() -> (common::Fixture, String, PathBuf) {
    let fx = common::standard();
    let sha = good_manifest(&fx.train_manifest);
    let mut req = fx.request();
    let l = ledger(&fx.dir.0, &rows_with(&sha));
    req.ft_ledger = Some(l.clone());
    export(&req).expect("bound");
    (fx, sha, l)
}

#[test]
fn an_untouched_train_manifest_verifies_against_the_release_and_the_ledger() {
    let (fx, sha, l) = bound_release();
    assert_eq!(
        qd_export::verify_release_train_manifest(&fx.out, Some(&l), None).unwrap(),
        sha
    );
}

/// A verification with no ft ledger anchors nothing, so it is refused rather than returned as a
/// pass: the release's own hashes can be rewritten together with the manifest.
#[test]
fn a_verification_without_a_ledger_is_refused_not_passed() {
    let (fx, _, _) = bound_release();
    verify_err(&fx.out, None, None, "no ft ledger given");
}

/// Only a completed ft row anchors the binding, at export and at verify time alike.
#[test]
fn an_eval_or_failed_row_carrying_the_right_sha_is_not_an_anchor() {
    for (run_kind, status) in [("eval", "completed"), ("ft", "failed"), ("ft", "started")] {
        let fx = common::standard();
        let sha = good_manifest(&fx.train_manifest);
        let mut rows = rows_with(&sha);
        rows[0]["run_kind"] = json!(run_kind);
        rows[0]["status"] = json!(status);
        let mut req = fx.request();
        req.ft_ledger = Some(ledger(&fx.dir.0, &rows));
        refused(&req, "not a completed ft row");

        // And after an export bound to a good ledger, swapping in the bad ledger is refused.
        let (fx, sha, _) = bound_release();
        let mut rows = rows_with(&sha);
        rows[1]["run_kind"] = json!(run_kind);
        rows[1]["status"] = json!(status);
        let bad = ledger(&fx.dir.0, &rows);
        verify_err(&fx.out, Some(&bad), None, "not a completed ft row");
    }
}

/// With the ledger given (so the refusal cannot come from its absence), a manifest path that is
/// not a regular file is refused from its type: `/dev/zero` reports length 0 and would hash
/// forever, a directory or a FIFO has no bytes the export bound.
#[test]
fn a_manifest_path_that_is_not_a_regular_file_is_refused_with_the_ledger_given() {
    let (fx, _, l) = bound_release();
    verify_err(
        &fx.out,
        Some(&l),
        Some(Path::new("/dev/zero")),
        "not a regular file",
    );
    verify_err(&fx.out, Some(&l), Some(&fx.dir.0), "not a regular file");
    let fifo = fx.dir.0.join("train.fifo");
    let made = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("mkfifo runs");
    assert!(made.success());
    verify_err(&fx.out, Some(&l), Some(&fifo), "not a regular file");
}

#[test]
fn a_train_manifest_edited_after_the_export_is_detected_at_verify_time() {
    let (fx, _, l) = bound_release();
    // A consistent edit: the entries and the digest move together, so the manifest still reads.
    let mut e = entries();
    e[0]["slot_shape"] = json!(["choice:16"]);
    write_manifest(&fx.train_manifest, &manifest_doc(&e, Some(&digest(&e))));
    verify_err(
        &fx.out,
        Some(&l),
        None,
        "edited or replaced after the export",
    );
}

#[test]
fn an_edit_that_also_rewrites_the_release_manifests_hashes_is_caught_by_the_ledger() {
    let (fx, _, l) = bound_release();
    let mut e = entries();
    e[0]["slot_shape"] = json!(["choice:16"]);
    let new_sha = write_manifest(&fx.train_manifest, &manifest_doc(&e, Some(&digest(&e))));
    let path = fx.out.join("release_manifest.json");
    let mut m = release_manifest(&fx.out);
    m["train_manifest"]["sha256"] = json!(new_sha);
    m["train_manifest"]["ledger_binding"]["train_manifest_sha256"] = json!(new_sha);
    std::fs::write(&path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    // The release's own text now agrees with the edited file; only the chained ledger does not.
    verify_err(&fx.out, Some(&l), None, "train_manifest_sha256");
}

#[test]
fn a_release_exported_without_a_ledger_binding_is_refused_not_passed() {
    let fx = common::standard();
    let sha = good_manifest(&fx.train_manifest);
    export(&fx.request()).expect("exports");
    let l = ledger(&fx.dir.0, &rows_with(&sha));
    verify_err(&fx.out, Some(&l), None, "not verified");
}

#[test]
fn a_moved_manifest_is_verified_by_override_and_a_missing_one_is_refused() {
    let (fx, sha, l) = bound_release();
    let moved = fx.dir.0.join("moved-train.json");
    std::fs::rename(&fx.train_manifest, &moved).unwrap();
    verify_err(&fx.out, Some(&l), None, "train.json");
    assert_eq!(
        qd_export::verify_release_train_manifest(&fx.out, Some(&l), Some(&moved)).unwrap(),
        sha
    );
}
