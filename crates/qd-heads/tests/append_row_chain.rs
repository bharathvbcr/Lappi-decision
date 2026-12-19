//! `qd_heads::run::append_row` writes chained rows (the lead's ruling of 2026-12-04, lane X):
//! every line states `prev_row_hash`, the sha256 of the previous line's bytes (null on the first),
//! so a qd-heads ledger verifies as a chain (`python -m qd_train.ledger verify`), and the writer
//! still refuses a ledger that does not exist rather than creating it.

#![cfg(target_os = "macos")]

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use qd_heads::run::append_row;
use qd_prep::sha256::sha256_hex;
use serde_json::{Value, json};

fn scratch(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "qd-heads-chain-{tag}-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn lines(path: &std::path::Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap()
        .split('\n')
        .filter(|l| !l.trim().is_empty())
        .map(str::to_owned)
        .collect()
}

#[test]
fn append_row_chains_every_line_to_the_previous_lines_bytes() {
    let dir = scratch("chain");
    let ledger = dir.join("ledger.jsonl");
    std::fs::write(&ledger, b"").unwrap();
    append_row(
        &ledger,
        &json!({"kind": "job-model-a", "slot": "seniority"}),
    )
    .unwrap();
    append_row(
        &ledger,
        &json!({"kind": "job-model-b", "family": "career.jd_role_fit"}),
    )
    .unwrap();
    append_row(&ledger, &json!({"kind": "job-model-c", "n": 3})).unwrap();
    let got = lines(&ledger);
    assert_eq!(got.len(), 3);
    let mut prev = Value::Null;
    for line in &got {
        let row: Value = serde_json::from_str(line).unwrap();
        assert_eq!(row["prev_row_hash"], prev, "line {line}");
        prev = Value::from(sha256_hex(line.as_bytes()));
    }
    let first: Value = serde_json::from_str(&got[0]).unwrap();
    assert_eq!(first["kind"], "job-model-a");
    assert_eq!(first["slot"], "seniority");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn append_row_still_refuses_a_ledger_that_does_not_exist() {
    let dir = scratch("missing");
    let ledger = dir.join("absent.jsonl");
    assert!(append_row(&ledger, &json!({"kind": "job-model-a"})).is_err());
    assert!(!ledger.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn append_row_refuses_a_row_it_cannot_chain() {
    let dir = scratch("refuse");
    let ledger = dir.join("ledger.jsonl");
    std::fs::write(&ledger, b"").unwrap();
    for bad in [
        json!({"family": "f"}),
        json!({"kind": 3}),
        json!({"kind": "k", "family": 3}),
        json!({"kind": "k", "protocol": {}}),
        json!({"kind": "k", "prev_row_hash": null}),
        json!(["kind"]),
    ] {
        assert!(append_row(&ledger, &bad).is_err(), "{bad}");
    }
    assert!(lines(&ledger).is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}
