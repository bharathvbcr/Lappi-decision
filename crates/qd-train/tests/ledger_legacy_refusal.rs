//! The six pinned legacy ledgers are refused at write time (INT1 wiring item d): a chained line
//! appended to one would make it BROKEN at the gate later. Both chained writers go through
//! `append_chained`, which refuses a file the closed table names before it opens anything.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use qd_train::ledger::{LEGACY_UNCHAINED_LEDGERS, append_flat, append_line};
use serde_json::json;

fn scratch(tag: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let p = std::env::temp_dir().join(format!(
        "qd-legacy-refusal-{tag}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::SeqCst)
    ));
    fs::create_dir_all(p.join("ledger")).expect("scratch");
    p
}

#[test]
fn both_chained_writers_refuse_every_legacy_name_and_write_nothing() {
    for name in LEGACY_UNCHAINED_LEDGERS {
        let dir = scratch("absent");
        let path = dir.join("ledger").join(name);
        let e = append_flat(&path, &json!({"kind": "job-model-x"})).expect_err(name);
        assert!(
            e.to_string().contains("LEGACY_UNCHAINED_LEDGERS"),
            "{name}: {e}"
        );
        let e = append_line(
            &path,
            "r1".into(),
            "2026-12-05T00:00:00+00:00".into(),
            |_| Ok("{}".into()),
        )
        .expect_err(name);
        assert!(
            e.to_string().contains("LEGACY_UNCHAINED_LEDGERS"),
            "{name}: {e}"
        );
        assert!(!path.exists(), "{name}: a refused write created the file");

        let present = scratch("present").join("ledger").join(name);
        fs::write(
            &present,
            b"{\"kind\":\"job-model-x\",\"prev_row_hash\":null}\n",
        )
        .unwrap();
        let before = fs::read(&present).unwrap();
        append_flat(&present, &json!({"kind": "job-model-y"})).expect_err(name);
        assert_eq!(fs::read(&present).unwrap(), before, "{name}: bytes changed");
    }
}

#[test]
fn another_name_is_an_ordinary_ledger_the_writer_extends() {
    let path = scratch("other")
        .join("ledger")
        .join("job-model-j4-2026-12-05.jsonl");
    append_flat(&path, &json!({"kind": "job-model-x"})).unwrap();
    append_flat(&path, &json!({"kind": "job-model-y"})).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 2);
}

#[test]
fn the_rust_table_names_exactly_the_python_tables_six_files() {
    let py = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_train/ledger.py");
    let text = fs::read_to_string(&py).expect("python/qd_train/ledger.py");
    let start = text
        .find("LEGACY_UNCHAINED_LEDGERS: Mapping")
        .expect("the Python table");
    let body = &text[start..];
    let body = &body[..body.find("\n)\n").expect("the table's end")];
    let mut names: Vec<&str> = body
        .lines()
        .filter_map(|l| l.trim().strip_prefix('"'))
        .filter_map(|l| l.strip_suffix("\": ("))
        .collect();
    names.sort_unstable();
    let mut ours = LEGACY_UNCHAINED_LEDGERS.to_vec();
    ours.sort_unstable();
    assert_eq!(names, ours);
}
