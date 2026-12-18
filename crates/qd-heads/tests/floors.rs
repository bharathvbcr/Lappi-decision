//! Arm a (`amendment_2026_11_15_j4_arm_a`): the agreed pool's majority floor, its tie rule, its
//! outputs, and the val run end to end on a synthetic build root, with its refusals.
#![cfg(target_os = "macos")]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_heads::floors::{self, FROZEN_KIND, Inputs, VAL_KIND};
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career;
use serde_json::{Value, json};

const EXE: &str = "abababababababababababababababababababababababababababababababab";

fn spec(slot: &str) -> synth_career::Spec {
    synth_career::fixture()
        .unwrap()
        .into_iter()
        .find(|s| s.slot == slot)
        .unwrap()
}

fn row(slot: &str, label: &str) -> Value {
    json!({"slot": slot, "label": label, "weight": 1.0})
}

#[test]
fn the_majority_is_the_most_frequent_option_and_a_tie_goes_to_the_lowest_index() {
    let s = spec("work_mode");
    // options: remote, hybrid, onsite, not_stated
    let rows = vec![
        row("work_mode", "onsite"),
        row("work_mode", "hybrid"),
        row("work_mode", "onsite"),
        row("work_mode", "hybrid"),
        row("seniority", "mid"),
    ];
    let m = floors::majority(&rows, &s).unwrap();
    assert_eq!(m.counts, vec![0, 2, 2, 0]);
    assert_eq!(m.index, 1, "a tie goes to the lowest fixture index");
    assert_eq!(m.outputs, vec![1, 2]);
    assert_eq!(m.logits, vec![0.5f64.ln(), 0.5f64.ln()]);
    assert_eq!(m.rows(), 4);
}

#[test]
fn a_bad_row_refuses_without_naming_its_label() {
    let s = spec("work_mode");
    let e = floors::majority(&[row("work_mode", "moon_base")], &s).unwrap_err();
    assert!(!e.contains("moon_base"), "{e}");
    let mut r = row("work_mode", "remote");
    r["weight"] = json!(0.5);
    assert!(floors::majority(&[r], &s).unwrap_err().contains("weight"));
    assert!(
        floors::majority(&[], &s)
            .unwrap_err()
            .contains("no agreed row")
    );
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn sha(path: &Path) -> String {
    sha256_hex(&std::fs::read(path).unwrap())
}

struct World {
    build: PathBuf,
    ledger: PathBuf,
    prereg: PathBuf,
}

fn world(name: &str) -> World {
    let root = std::env::temp_dir().join(format!("qd-heads-floors-{}-{name}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).unwrap();
    }
    let build = root.join("build");
    let specs = synth_career::fixture().unwrap();
    // Agreed pool: for each slot, option 1 twice and option 0 once (so the majority is option 1).
    let mut agreed = String::new();
    for s in &specs {
        for o in [1usize, 0, 1] {
            agreed.push_str(&format!("{}\n", row(&s.slot, &s.options[o])));
        }
    }
    let pool = build.join("pool-v2");
    write(&pool.join("agreed/rows.jsonl"), agreed.as_bytes());
    write(&pool.join("sonnet_single/rows.jsonl"), b"");
    write(&pool.join("d1_single/rows.jsonl"), b"");
    let mut pools = serde_json::Map::new();
    for p in ["agreed", "sonnet_single", "d1_single"] {
        pools.insert(
            p.into(),
            json!({"files": {"rows.jsonl": {"sha256": sha(&pool.join(p).join("rows.jsonl"))}}}),
        );
    }
    write(
        &pool.join("report.json"),
        json!({"format": "qd-job-pool.v2", "pools": pools})
            .to_string()
            .as_bytes(),
    );
    // Val: 12 uniform lines with a Sonnet reading cycling through the options, one non-uniform.
    let mut val = String::new();
    for i in 0..13 {
        let slots: serde_json::Map<String, Value> = specs
            .iter()
            .map(|s| (s.slot.clone(), json!(s.options[i % s.options.len()])))
            .collect();
        val.push_str(&format!(
            "{}\n",
            json!({"task": "career.jd_triage", "split": "val", "title": "T", "location": "L",
                   "description": "D", "uniform_sample": i != 12,
                   "readers": [{"tier": "sonnet", "source": "teacher_store", "slots": slots}]})
        ));
    }
    let pairs = build.join("pairs");
    write(&pairs.join("val.jsonl"), val.as_bytes());
    write(
        &pairs.join("report.json"),
        json!({"format": "qd-job-pairs.v2", "files": {"val.jsonl": {"sha256": sha(&pairs.join("val.jsonl"))}}})
            .to_string()
            .as_bytes(),
    );
    let agreed_sha = sha(&pool.join("agreed/rows.jsonl"));
    let prereg = root.join("campaign").join("job-model-preregistered.json");
    write(
        &prereg,
        json!({"amendment_2026_11_13_j4_answers_and_pins": {"pins": {
                   "pool_report_sha256": sha(&pool.join("report.json")),
                   "agreed_rows_sha256": agreed_sha}},
               "amendment_2026_11_15_j4_arm_a": {"majority": {"source":
                   format!("pool-v2 agreed/rows.jsonl, sha256 {agreed_sha}")}}})
        .to_string()
        .as_bytes(),
    );
    // Not a LEGACY_UNCHAINED_LEDGERS name: the code under test appends here, and the writers refuse
    // every name in that closed table. The pinned J2 file keeps its name; src reads it by that name.
    let ledger = root.join("ledger").join("job-model-j4-fixture.jsonl");
    write(&ledger, b"");
    write(
        &ledger.with_file_name("job-model-j2-2026-11-11.jsonl"),
        format!(
            "{}\n",
            json!({"kind": "job-model-j2-pairs", "report_sha256": sha(&pairs.join("report.json"))})
        )
        .as_bytes(),
    );
    World {
        build,
        ledger,
        prereg,
    }
}

fn inputs(w: &World) -> Inputs<'_> {
    Inputs {
        build_root: &w.build,
        ledger: &w.ledger,
        prereg: &w.prereg,
    }
}

#[test]
fn arm_a_val_runs_once_writes_a_read_only_report_and_rows_without_class_balance() {
    let w = world("e2e");
    let rows = floors::run_val(&inputs(&w), EXE, "c0ffee").unwrap();
    assert_eq!(rows.len(), 4);
    for r in &rows {
        assert_eq!(r["kind"], VAL_KIND);
        assert_eq!(r["train_rows"], 3);
        assert_eq!(r["val_rows"], 12);
        assert!(r["val_macro_f1"].is_f64());
        assert_eq!(r["caveats"]["regex_floor"], "regex floor: not_run");
        // Class balance stays out of the ledger row.
        assert!(r.get("majority_option").is_none() && r.get("agreed_counts").is_none());
    }
    let report = w.build.join("arm-a").join("val").join("report.json");
    assert_eq!(
        std::fs::metadata(&report).unwrap().permissions().mode() & 0o777,
        0o444
    );
    let rep: Value = serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
    assert_eq!(rep["slots"]["work_mode"]["majority_option"], 1);
    assert_eq!(rep["regex_floor"], "not_run");
    assert_eq!(rows[0]["report_sha256"], sha(&report));
    // Val runs once.
    assert!(floors::run_val(&inputs(&w), EXE, "c0ffee").is_err());
    // Freeze needs this binary's rows, and is written once.
    assert!(floors::freeze(&w.ledger, &"cd".repeat(32)).is_err());
    let f = floors::freeze(&w.ledger, EXE).unwrap();
    assert_eq!(f["kind"], FROZEN_KIND);
    assert!(floors::freeze(&w.ledger, EXE).is_err());
}

#[test]
fn agreed_rows_off_their_pin_or_a_missing_amendment_refuse() {
    let w = world("pin");
    write(
        &w.build.join("pool-v2/agreed/rows.jsonl"),
        format!("{}\n", row("role_fit", "strong_fit")).as_bytes(),
    );
    assert!(floors::run_val(&inputs(&w), EXE, "c").is_err());
    let v = world("amend");
    let mut p: Value = serde_json::from_slice(&std::fs::read(&v.prereg).unwrap()).unwrap();
    p.as_object_mut()
        .unwrap()
        .remove("amendment_2026_11_15_j4_arm_a");
    write(&v.prereg, p.to_string().as_bytes());
    assert!(
        floors::run_val(&inputs(&v), EXE, "c")
            .unwrap_err()
            .contains("amendment")
    );
}
