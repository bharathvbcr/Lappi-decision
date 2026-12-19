//! Strict chaining for flat J-track ledgers: `LEGACY_UNCHAINED_LEDGERS` has been removed after
//! deterministic migration of the six historical J-track ledgers, so `append_flat` chains every
//! ledger file uniformly.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use qd_train::ledger::append_flat;
use serde_json::json;

fn scratch(tag: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let p = std::env::temp_dir().join(format!(
        "qd-flat-chain-{tag}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::SeqCst)
    ));
    fs::create_dir_all(p.join("ledger")).expect("scratch");
    p
}

#[test]
fn flat_writer_chains_every_ledger_uniformly() {
    let path = scratch("chain")
        .join("ledger")
        .join("job-model-j4-2026-12-05.jsonl");
    let first = append_flat(&path, &json!({"kind": "job-model-x"})).unwrap();
    assert!(first["prev_row_hash"].is_null());
    let second = append_flat(&path, &json!({"kind": "job-model-y"})).unwrap();
    assert!(second["prev_row_hash"].is_string());
    assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 2);
}

#[test]
fn python_and_rust_ledgers_have_no_legacy_unchained_exemption() {
    let py = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_train/ledger.py");
    let text = fs::read_to_string(&py).expect("python/qd_train/ledger.py");
    assert!(
        !text.contains("LEGACY_UNCHAINED_LEDGERS"),
        "LEGACY_UNCHAINED_LEDGERS must be removed from python/qd_train/ledger.py"
    );
}
