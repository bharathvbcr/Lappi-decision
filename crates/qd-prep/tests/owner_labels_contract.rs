use std::collections::HashSet;
use std::path::PathBuf;

use qd_prep::job_pairs::{OWNER_KEYS_AT_FREEZE, owner_labels};
use serde_json::Value;

const TAKEN_UTC: &str = "2026-11-09T20:53:47Z";

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

#[test]
fn vani_labels_and_owner_labels_golden_fixtures_parse_identically() {
    let raw_labels = fixture("vani_labels_contract.jsonl");
    let folded_export = fixture("vani_owner_labels_contract.jsonl");

    let from_raw = owner_labels(&raw_labels, TAKEN_UTC).expect("raw labels.jsonl must parse");
    let from_export =
        owner_labels(&folded_export, TAKEN_UTC).expect("folded owner_labels.jsonl must parse");

    assert_eq!(from_raw.at_snapshot.len(), OWNER_KEYS_AT_FREEZE);
    assert_eq!(from_export.at_snapshot, from_raw.at_snapshot);
    assert!(from_export.at_snapshot.contains("gh:owner:00"));
    assert!(from_export.at_snapshot.contains("gh:owner:01"));
    assert!(!from_export.at_snapshot.contains("gh:late:00"));

    // 28 pre-freeze keys (with gh:owner:00 having 2 historical text hashes) + 1 post-freeze key = 30 pairs.
    let raw_pairs: HashSet<(String, String)> = from_raw.all.into_iter().collect();
    let export_pairs: HashSet<(String, String)> = from_export.all.into_iter().collect();
    assert_eq!(raw_pairs.len(), 30);
    assert_eq!(export_pairs, raw_pairs);

    // Stripping first_labeled_at from every line simulates a pre-contract legacy labels.jsonl:
    // owner_labels must fall back to min(labeled_at) and produce the exact same result.
    let raw_str = std::str::from_utf8(&raw_labels).unwrap();
    let stripped: Vec<String> = raw_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let mut v: Value = serde_json::from_str(line).unwrap();
            v.as_object_mut().unwrap().remove("first_labeled_at");
            v.to_string()
        })
        .collect();
    let from_legacy = owner_labels(stripped.join("\n").as_bytes(), TAKEN_UTC)
        .expect("legacy labels.jsonl without first_labeled_at must parse");
    assert_eq!(from_legacy.at_snapshot, from_export.at_snapshot);
    let legacy_pairs: HashSet<(String, String)> = from_legacy.all.into_iter().collect();
    assert_eq!(legacy_pairs, export_pairs);
}
