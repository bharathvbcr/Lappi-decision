//! `qd-metal-letter-parity --ledger`: its row goes through the chained flat writer
//! ([`qd_train::ledger::append_flat`]), so the file it appends to verifies as a chain. CPU only;
//! synthetic arms, no snapshot, no GPU.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use qd_metal::letter_rows::{LetterRow, write_arm};
use serde_json::{Value, json};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "qd-metal-letter-parity-ledger-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("ledger")).unwrap();
    dir
}

fn sha_hex(bytes: &[u8]) -> String {
    qd_runtime::hex(&qd_runtime::sha256(bytes))
}

fn row(i: usize, slot: &str, k: usize) -> LetterRow {
    LetterRow {
        i,
        slot: slot.into(),
        ids: vec![1, 2, 3],
        k,
        letters: (0..k as u32).map(|x| 30 + x).collect(),
    }
}

/// Two arms over the same two rows, written by the harness's own writer.
fn arms(dir: &Path) {
    let rows = vec![
        row(4, "career.jd_role_fit", 2),
        row(9, "career.jd_work_mode", 3),
    ];
    let a = vec![vec![1.0, 0.5], vec![0.2, 0.1, 0.9]];
    let b = vec![vec![0.9, 0.6], vec![0.1, 0.2, 0.8]];
    write_arm(dir, "A", "val", &rows, &a, &json!({})).unwrap();
    write_arm(dir, "B", "val", &rows, &b, &json!({})).unwrap();
}

fn parity(dir: &Path, ledger: &Path) -> Output {
    let ref_sha = sha_hex(&std::fs::read(dir.join("B.logits.f32")).unwrap());
    Command::new(env!("CARGO_BIN_EXE_qd-metal-letter-parity"))
        .arg("--arm-index")
        .arg(dir.join("A.index.json"))
        .arg("--arm-logits")
        .arg(dir.join("A.logits.f32"))
        .arg("--ref-index")
        .arg(dir.join("B.index.json"))
        .arg("--ref-logits")
        .arg(dir.join("B.logits.f32"))
        .args(["--ref-sha256", &ref_sha, "--label", "synthetic"])
        .arg("--ledger")
        .arg(ledger)
        .output()
        .unwrap()
}

#[test]
fn two_runs_append_two_chained_lines() {
    let dir = scratch("chain");
    arms(&dir);
    let ledger = dir.join("ledger").join("letter-parity-synthetic.jsonl");
    for _ in 0..2 {
        let out = parity(&dir, &ledger);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let bytes = std::fs::read(&ledger).unwrap();
    let lines: Vec<&[u8]> = bytes
        .split(|b| *b == b'\n')
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(lines.len(), 2);
    let first: Value = serde_json::from_slice(lines[0]).unwrap();
    let second: Value = serde_json::from_slice(lines[1]).unwrap();
    assert!(first.as_object().unwrap().contains_key("prev_row_hash"));
    assert_eq!(first["prev_row_hash"], Value::Null);
    assert_eq!(second["prev_row_hash"], Value::from(sha_hex(lines[0])));
    assert_eq!(first["kind"], "qd-metal-letter-parity");
}

#[test]
fn a_legacy_ledger_name_is_refused_and_nothing_is_written() {
    let dir = scratch("legacy");
    arms(&dir);
    let ledger = dir.join("ledger").join("job-model-j4-2026-11-13.jsonl");
    let out = parity(&dir, &ledger);
    assert_eq!(out.status.code(), Some(2));
    assert!(!ledger.exists());
}
