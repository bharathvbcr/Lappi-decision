//! `quick2_score::not_run_row`: the declaration that a held-out set of the quick2 arm is not run
//! (AUDIT/job-model-2026-11-09/owner-ruling-2026-11-22-quick2-heldout.md). Written only for a set
//! with at least one death row and no logits row, once per set, after the frozen row.

use std::path::{Path, PathBuf};

use qd_heads::heldout::{LedgerLine, ledger_lines};
use qd_heads::quick2_score::{
    self as q2, ARM, DEATH_KIND, FROZEN_KIND, HELDOUT_KIND, MAX_DEATHS, NOT_RUN_KIND,
    RegistrationVersion, V2_DEATH_KIND, V2_FROZEN_KIND,
};
use qd_prep::sha256::sha256_hex;
use serde_json::{Value, json};

fn scratch(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("qd-quick2-not-run-{name}-{nanos}"));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn lines(dir: &Path, rows: &[Value]) -> Vec<LedgerLine> {
    let p = dir.join("q2.jsonl");
    let body: String = rows.iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(&p, body).unwrap();
    ledger_lines(&p).unwrap()
}

fn ruling(dir: &Path) -> PathBuf {
    let p = dir.join("owner-ruling-2026-11-22-quick2-heldout.md");
    std::fs::write(&p, b"Departure, 2026-11-22.\n").unwrap();
    p
}

fn frozen() -> Value {
    json!({"kind": FROZEN_KIND, "arm": ARM, "label": "quick: cannot promote", "epoch": 3})
}

fn death(set: &str, n: usize) -> Value {
    json!({"kind": DEATH_KIND, "arm": ARM, "set": set, "death": n, "of": MAX_DEATHS})
}

#[test]
fn a_set_with_a_death_and_no_read_is_declared_once_with_the_ruling_pinned() {
    let d = scratch("ok");
    let r = ruling(&d);
    let q2 = lines(&d, &[frozen(), death("test_time", 1)]);
    let row = q2::not_run_row(&q2, "test_time", &r).unwrap();
    assert_eq!(row["kind"], NOT_RUN_KIND);
    assert_eq!(row["arm"], ARM);
    assert_eq!(row["set"], "test_time");
    assert_eq!(
        (row["deaths"].clone(), row["of"].clone()),
        (json!(1), json!(MAX_DEATHS))
    );
    assert_eq!(row["frozen_line_sha256"], q2[0].sha256.as_str());
    assert_eq!(
        row["ruling"]["path"],
        q2::HELDOUT_RULING,
        "stored as the repo path"
    );
    assert_eq!(
        row["ruling"]["sha256"],
        sha256_hex(&std::fs::read(&r).unwrap()).as_str()
    );
    assert!(
        row["reason"].as_str().unwrap().contains("retry not taken"),
        "{row}"
    );
    assert_eq!(row["label"], "quick: cannot promote");
    // A second declaration for the same set is refused.
    let mut again = vec![frozen(), death("test_time", 1)];
    again.push(row);
    let q2 = lines(&d, &again);
    let e = q2::not_run_row(&q2, "test_time", &r).unwrap_err();
    assert!(e.contains("written once"), "{e}");
}

#[test]
fn a_declaration_is_refused_without_a_death_after_a_read_without_the_frozen_row_or_for_another_set()
{
    let d = scratch("refuse");
    let r = ruling(&d);
    let e = q2::not_run_row(&lines(&d, &[frozen()]), "test_time", &r).unwrap_err();
    assert!(e.contains("no death"), "{e}");
    let read = json!({"kind": HELDOUT_KIND, "arm": ARM, "set": "test_time"});
    let e = q2::not_run_row(
        &lines(&d, &[frozen(), death("test_time", 1), read]),
        "test_time",
        &r,
    )
    .unwrap_err();
    assert!(e.contains("was read"), "{e}");
    let e = q2::not_run_row(&lines(&d, &[death("test_time", 1)]), "test_time", &r).unwrap_err();
    assert!(e.contains("exactly one is required"), "{e}");
    let e = q2::not_run_row(&lines(&d, &[frozen(), death("val", 1)]), "val", &r).unwrap_err();
    assert!(!e.is_empty());
    let e = q2::not_run_row(
        &lines(&d, &[frozen(), death("test_time", 1)]),
        "test_time",
        &d.join("missing.md"),
    )
    .unwrap_err();
    assert!(e.contains("missing.md"), "{e}");
    let other = d.join("some-other-ruling.md");
    std::fs::write(&other, b"x\n").unwrap();
    let e = q2::not_run_row(
        &lines(&d, &[frozen(), death("test_time", 1)]),
        "test_time",
        &other,
    )
    .unwrap_err();
    assert!(e.contains("is not the ruling"), "{e}");
}

#[test]
fn a_death_in_the_other_set_does_not_admit_a_declaration() {
    let d = scratch("other");
    let r = ruling(&d);
    let e = q2::not_run_row(
        &lines(&d, &[frozen(), death("test_employer", 1)]),
        "test_time",
        &r,
    )
    .unwrap_err();
    assert!(e.contains("no death"), "{e}");
}

#[test]
fn quick2s_ruling_does_not_let_v2_leave_a_set_unread() {
    let d = scratch("v2");
    let r = ruling(&d);
    let q2 = lines(
        &d,
        &[
            json!({"kind": V2_FROZEN_KIND, "arm": q2::V2_ARM, "label": "v2"}),
            json!({"kind": V2_DEATH_KIND, "arm": q2::V2_ARM, "set": "test_time", "death": 1}),
        ],
    );
    let e = q2::not_run_row_for(&q2, "test_time", &r, RegistrationVersion::V2).unwrap_err();
    assert!(e.contains("covers quick2 only"), "{e}");
}
