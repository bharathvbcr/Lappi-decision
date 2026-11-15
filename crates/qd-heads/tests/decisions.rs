//! Step 11 metrics, bootstrap and decisions on synthetic records (`amendment_2026_11_15_j4_step_11`,
//! `amendment_2026_11_15_j4_decisions` and its addendum). No real record is read.
#![cfg(target_os = "macos")]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_heads::decisions::{self, DECISIONS_KIND, METRICS_KIND, best_head_arm};
use qd_heads::heldout::{MANIFEST_KIND, head_frozen_kind};
use qd_heads::metrics::{self, Reading, draw, ece, interval, threshold, uniform};
use qd_heads::score::{COMPARATORS_KIND, SCORES_KIND};
use qd_heads::{floors, zero_shot};
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use qd_train::np_random::default_rng;
use serde_json::{Value, json};

#[test]
fn the_bootstrap_uniform_is_numpys_default_rng_random() {
    // numpy 2.5.0: np.random.default_rng([20261111]).random(4), as f64 bit patterns.
    let want: [u64; 4] = [
        0x3fdf7f5eeeff1a58,
        0x3fef95cd9a27024b,
        0x3feaf711a9fbef5e,
        0x3fe617a23a027fa2,
    ];
    let mut rng = default_rng(&[metrics::BOOTSTRAP_SEED]);
    for w in want {
        assert_eq!(uniform(&mut rng).to_bits(), w);
    }
    // The same stream, raw: random_raw(2).
    let mut raw = default_rng(&[20_261_111]);
    assert_eq!(raw.next_u64(), 9_078_548_471_172_654_640);
    assert_eq!(raw.next_u64(), 18_207_609_989_350_185_480);
    // index = floor(u n).
    let mut a = default_rng(&[metrics::BOOTSTRAP_SEED]);
    let d = draw(&mut a, 10);
    let mut b = default_rng(&[metrics::BOOTSTRAP_SEED]);
    let want: Vec<usize> = (0..10).map(|_| (uniform(&mut b) * 10.0) as usize).collect();
    assert_eq!(d, want);
    assert_eq!(d[0], 4);
    // Cells draw in order from one stream: the second cell continues the first.
    let all = metrics::draws(&[3, 5]);
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].len(), metrics::RESAMPLES);
    let mut c = default_rng(&[metrics::BOOTSTRAP_SEED]);
    for _ in 0..metrics::RESAMPLES {
        draw(&mut c, 3);
    }
    assert_eq!(all[1][0], draw(&mut c, 5));
}

#[test]
fn ece_uses_equal_mass_bins_sorted_with_ties_by_row() {
    // 30 rows: bin i holds sorted rows 2i and 2i+1.
    let mut rows: Vec<(f64, usize, bool)> = (0..30)
        .map(|i| (((i * 7) % 30) as f64 / 30.0, i, i % 3 == 0))
        .collect();
    let mut sorted = rows.clone();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut want = 0.0;
    for b in sorted.chunks(2) {
        let conf = (b[0].0 + b[1].0) / 2.0;
        let acc = b.iter().filter(|r| r.2).count() as f64 / 2.0;
        want += (2.0 / 30.0) * (acc - conf).abs();
    }
    assert!((ece(&mut rows).unwrap() - want).abs() < 1e-15);
    // Fewer than 15 rows: empty bins are skipped; each of 3 rows is its own bin.
    let mut three = vec![(0.9, 2, true), (0.6, 0, false), (0.6, 1, true)];
    let e = ece(&mut three).unwrap();
    assert!((e - (0.6 + 0.4 + 0.1) / 3.0).abs() < 1e-15, "{e}");
    assert!(ece(&mut []).is_none());
}

#[test]
fn seed_ece_breaks_ties_by_row_index_not_by_draw_order() {
    // 30 rows, every probability 0.5: rows 0..15 right, 15..30 wrong. Sorted by row index, each
    // 2-row bin but {14, 15} is all right or all wrong, so ECE is 14 bins x (1/15 x 0.5) = 7/15.
    // A resample that lists rows interleaved must not pair a right row with a wrong one in every
    // bin (position order would give ECE 0).
    let rows: Vec<metrics::Row> = (0..30)
        .map(|i| metrics::Row {
            row: i,
            slot: "s".into(),
            cluster: format!("c{i}"),
            stratum: None,
            in_b1: false,
            reference: 0,
        })
        .collect();
    let seeds: Vec<Vec<metrics::SeedRec>> = (0..30)
        .map(|i| {
            vec![metrics::SeedRec {
                seed: 0,
                top1: usize::from(i >= 15),
                p_raw: 0.5,
                p_cal: 0.5,
            }]
        })
        .collect();
    let interleaved: Vec<usize> = (0..15).flat_map(|i| [i, i + 15]).collect();
    let ascending: Vec<usize> = (0..30).collect();
    for idx in [&interleaved, &ascending] {
        let m = metrics::seed_metrics(idx, &seeds, &rows, 0, 2, &[], &[]);
        for e in [m.ece_raw.unwrap(), m.ece_cal.unwrap()] {
            assert!((e - 7.0 / 15.0).abs() < 1e-12, "{e}");
        }
    }
}

#[test]
fn the_interval_takes_the_registered_indices_and_counts_undefined() {
    let a: Vec<Option<f64>> = (0..2_000).map(|i| Some(i as f64)).collect();
    let mut b = vec![Some(0.0); 2_000];
    let iv = interval(&a, &b).unwrap();
    assert_eq!((iv.lo, iv.hi), (50.0, 1_949.0));
    assert_eq!(iv.half_width, (1_949.0 - 50.0) / 2.0);
    b[7] = None;
    let iv = interval(&a, &b).unwrap();
    assert_eq!((iv.defined, iv.undefined), (1_999, 1));
    // m = 1999: floor(49.975) = 49; ceil(1949.025) - 1 = 1949.
    let mut d: Vec<f64> = (0..2_000).filter(|&i| i != 7).map(|i| i as f64).collect();
    d.sort_by(f64::total_cmp);
    assert_eq!((iv.lo, iv.hi), (d[49], d[1_949]));
    assert!(interval(&[None], &[Some(1.0)]).is_none());
}

#[test]
fn thresholds_are_read_or_unattainable_or_refused() {
    let cl = vec![
        json!({"option": 1, "target": 0.9, "at_target": {"threshold": 0.7}, "precision_unattainable_on_val": false}),
        json!({"option": 1, "target": 0.8, "at_target": null, "precision_unattainable_on_val": true}),
        json!({"option": 2, "target": 0.9, "at_target": null, "precision_unattainable_on_val": false}),
    ];
    assert_eq!(threshold(&cl, 1, 0.9).unwrap(), Some(0.7));
    assert_eq!(threshold(&cl, 1, 0.8).unwrap(), None);
    assert!(threshold(&cl, 2, 0.9).is_err());
    assert!(threshold(&cl, 3, 0.9).is_err());
}

// ---------------------------------------------------------------------------------------------
// A synthetic ledger world for `decisions::run`.

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("qd-heads-decisions-{}-{name}", std::process::id()));
    if d.exists() {
        let _ = std::process::Command::new("chmod")
            .args(["-R", "u+w"])
            .arg(&d)
            .status();
        std::fs::remove_dir_all(&d).unwrap();
    }
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn specs() -> Vec<Spec> {
    synth_career::fixture().unwrap()
}

const LINES: usize = 40;

/// A record's shared fields: line i of `set`; clusters of 2 lines; strata alternate.
fn row_fields(set: &str, i: usize, slot: &str, reference: usize) -> serde_json::Map<String, Value> {
    let stratum = if set == "test_time" {
        if i.is_multiple_of(2) {
            "known_employer"
        } else {
            "new_employer"
        }
    } else {
        "test_employer"
    };
    let v = json!({"row": i, "line": i + 1, "slot": slot,
        "cluster_id": sha256_hex(format!("{set}-{}", i / 2).as_bytes()),
        "stratum": stratum, "in_b1": i.is_multiple_of(4), "reference": reference,
        "batch": "b", "seed": 1, "reference_uniform_batch": true});
    v.as_object().unwrap().clone()
}

fn reference(spec: &Spec, i: usize) -> usize {
    (i * 7 + 3) % spec.options.len()
}

/// An arm's quality: a seed is right unless `(i + seed) % q == 0`; `q == 0` is always right.
fn arm_records(set: &str, q: usize, seeds: usize) -> String {
    let mut out = String::new();
    for i in 0..LINES {
        for s in specs() {
            let r = reference(&s, i);
            let mut m = row_fields(set, i, &s.slot, r);
            let sv: Vec<Value> = (0..seeds)
                .map(|k| {
                    let right = q == 0 || !(i + k).is_multiple_of(q);
                    let top1 = if right { r } else { (r + 1) % s.options.len() };
                    let p = 0.5 + 0.4 * (((i * 13) % 10) as f64 / 10.0);
                    json!({"seed": k, "top1": top1, "p_raw": p, "p_cal": p * 0.95, "tie": false})
                })
                .collect();
            m.insert("seeds".into(), json!(sv));
            out.push_str(&Value::Object(m).to_string());
            out.push('\n');
        }
    }
    out
}

fn comparator_records(set: &str) -> String {
    let mut out = String::new();
    for i in 0..LINES {
        for s in specs() {
            let r = reference(&s, i);
            let mut m = row_fields(set, i, &s.slot, r);
            m.insert(
                "d1".into(),
                if i == 5 {
                    json!("ambiguous")
                } else {
                    json!((r + i % 2) % s.options.len())
                },
            );
            m.insert(
                "haiku".into(),
                if i % 7 == 0 {
                    json!("uncovered")
                } else {
                    json!(r)
                },
            );
            out.push_str(&Value::Object(m).to_string());
            out.push('\n');
        }
    }
    out
}

fn unattainable_classes(spec: &Spec) -> Value {
    let mut cl = Vec::new();
    for o in 0..spec.options.len() {
        for t in [0.9, 0.8] {
            cl.push(
                json!({"option": o, "target": t, "at_target": null, "val_positives": 10,
                           "precision_unattainable_on_val": true}),
            );
        }
    }
    json!(cl)
}

struct World {
    build: PathBuf,
    ledger: PathBuf,
}

/// `quality(label)`: the q of [`arm_records`] per arm label; `val(base, arm)` the val mean.
fn world(name: &str, quality: &dyn Fn(&str) -> usize, val: &dyn Fn(&str, &str) -> f64) -> World {
    let root = scratch(name);
    let build = root.join("build");
    let ledger = root.join("ledger").join("j4.jsonl");
    let specs = specs();
    let mut lines: Vec<Value> = Vec::new();
    let mut frozen: Vec<Value> = Vec::new();
    let heads = [
        "c",
        "c_prime",
        "c_double_prime",
        "c_synth",
        "matched_rows_control",
    ];
    // Frozen head rows with their thresholds reports and selection rows.
    for base in ["0.8b", "2b"] {
        for arm in heads {
            let mut slots = Vec::new();
            for s in &specs {
                let rep = build
                    .join("heads")
                    .join(base)
                    .join(arm)
                    .join(&s.slot)
                    .join("report.json");
                let body = json!({"per_seed": (0..3).map(|k| json!({"seed": k, "thresholds": unattainable_classes(s)})).collect::<Vec<_>>()}).to_string();
                write(&rep, body.as_bytes());
                let sel = json!({"kind": format!("job-model-j4-head-selection-{base}"), "arm": arm,
                                 "slot": s.slot, "val_macro_f1_mean": val(base, arm)});
                let sel_sha = sha256_hex(sel.to_string().as_bytes());
                lines.push(sel);
                slots.push(json!({"slot": s.slot, "selection_line_sha256": sel_sha,
                    "thresholds_report_path": rep, "thresholds_report_sha256": sha256_hex(body.as_bytes()),
                    "seeds": [{"seed": 0}, {"seed": 1}, {"seed": 2}]}));
            }
            let f =
                json!({"kind": head_frozen_kind(base), "arm": arm, "base": base, "slots": slots});
            frozen.push(
                json!({"kind": head_frozen_kind(base), "arm": arm, "base": base,
                               "line_sha256": sha256_hex(f.to_string().as_bytes())}),
            );
            lines.push(f);
        }
    }
    let slots_th: serde_json::Map<String, Value> = specs
        .iter()
        .map(|s| {
            (
                s.slot.clone(),
                json!({"thresholds": unattainable_classes(s)}),
            )
        })
        .collect();
    for (kind, dir, field) in [
        (
            floors::FROZEN_KIND,
            build.join("arm-a").join("val"),
            "report_sha256",
        ),
        (
            zero_shot::FROZEN_KIND,
            build.join("arm-d").join("2b").join("val"),
            "thresholds_report_sha256",
        ),
    ] {
        let body = json!({"slots": slots_th}).to_string();
        write(&dir.join("report.json"), body.as_bytes());
        let mut f = json!({"kind": kind, "context_branch": "bare_unverified"});
        f[field] = json!(sha256_hex(body.as_bytes()));
        frozen.push(json!({"kind": kind, "line_sha256": sha256_hex(f.to_string().as_bytes())}));
        lines.push(f);
    }
    lines.push(json!({"kind": MANIFEST_KIND, "frozen": frozen}));
    // Records for both sets.
    let mut labels: Vec<(String, Value, String, usize)> = Vec::new();
    for base in ["0.8b", "2b"] {
        for arm in heads {
            labels.push((format!("{base}/{arm}"), json!(base), arm.to_owned(), 3));
        }
    }
    labels.push(("a".into(), Value::Null, "a".into(), 1));
    labels.push(("2b/d".into(), json!("2b"), "d".into(), 1));
    for set in ["test_time", "test_employer"] {
        let scores = build.join("heldout").join("scores");
        let body = comparator_records(set);
        let p = scores.join("comparators").join(set).join("records.jsonl");
        write(&p, body.as_bytes());
        let idx = "idx";
        lines.push(json!({"kind": COMPARATORS_KIND, "arm": "comparators", "base": null, "set": set,
            "records_path": p, "records_sha256": sha256_hex(body.as_bytes()), "row_index_sha256": idx,
            "binary_sha256": "step3"}));
        for (label, base, arm, seeds) in &labels {
            let body = arm_records(set, quality(label), *seeds);
            let p = scores
                .join(label.replace('/', "-"))
                .join(set)
                .join("records.jsonl");
            write(&p, body.as_bytes());
            lines.push(
                json!({"kind": SCORES_KIND, "arm": arm, "base": base, "set": set,
                "records_path": p, "records_sha256": sha256_hex(body.as_bytes()),
                "row_index_sha256": idx, "binary_sha256": "step3"}),
            );
        }
    }
    let body: String = lines.iter().map(|l| format!("{l}\n")).collect();
    write(&ledger, body.as_bytes());
    World { build, ledger }
}

fn kinds(ledger: &Path) -> Vec<String> {
    std::fs::read_to_string(ledger)
        .unwrap()
        .lines()
        .map(|l| {
            serde_json::from_str::<Value>(l).unwrap()["kind"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect()
}

fn slot_verdict<'v>(row: &'v Value, decision: &str, slot: &str) -> &'v Value {
    row["verdicts"][decision]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["slot"] == slot)
        .unwrap()
}

#[test]
fn equal_bases_pick_0_8b_and_identical_heads_learned_nothing() {
    // Every arm is right on every row with seed-independent probabilities: every difference,
    // range and interval is zero, so every comparison is within its (zero) floor.
    let w = world("equal", &|_| 0, &|_, _| 0.5);
    let row = decisions::run(&w.ledger, &w.build, "metrics-bin", "c0ffee", None).unwrap();
    assert_eq!(row["size_pick_overall"], "0.8b");
    for s in specs() {
        assert_eq!(
            slot_verdict(&row, "size_pick", &s.slot)["test_time"]["verdict"],
            "0.8b"
        );
        let tv = &slot_verdict(&row, "trained_vs_zero_shot", &s.slot)["test_time"];
        for a in tv.as_array().unwrap() {
            let want = if s.slot == "role_fit" {
                "undetermined (role_fit under bare_unverified)"
            } else {
                "learned nothing"
            };
            assert_eq!(a["verdict"], want, "{}", s.slot);
        }
    }
    // The report is 0444 and its rows cite it; one metrics row per slot, then the decisions row.
    let rp = PathBuf::from(row["report_path"].as_str().unwrap());
    assert_eq!(
        std::fs::metadata(&rp).unwrap().permissions().mode() & 0o777,
        0o444
    );
    assert_eq!(
        row["report_sha256"],
        sha256_hex(&std::fs::read(&rp).unwrap())
    );
    let k = kinds(&w.ledger);
    assert_eq!(k.iter().filter(|x| *x == METRICS_KIND).count(), 4);
    assert_eq!(k.last().unwrap(), DECISIONS_KIND);
    // No per-class number in the decisions row: per-class comparisons are pointers.
    let text = row.to_string();
    assert!(text.contains("report_field"));
    let report: Value = serde_json::from_slice(&std::fs::read(&rp).unwrap()).unwrap();
    // Recall comparisons with both sides unattainable are not_evaluable.
    assert!(report.to_string().contains("not_evaluable"));
    // Strata carry intervals.
    let strat = &report["decisions"]["size_pick"][0]["strata_report_only"]["known_employer"];
    assert!(strat["comparisons"][0]["interval"].is_object(), "{strat}");
    assert!(report["cells"][1]["arms"]["2b/c"]["all"]["macro_f1"]["interval"].is_object());
    // A rerun without a defect refuses; with one it supersedes.
    assert!(decisions::run(&w.ledger, &w.build, "metrics-bin", "c0ffee", None).is_err());
    let again = decisions::run(
        &w.ledger,
        &w.build,
        "metrics-bin",
        "c0ffee",
        Some("test defect"),
    )
    .unwrap();
    assert_eq!(again["run"], 2);
    assert_eq!(again["supersedes"]["defect"], "test defect");
    // The same records give the same numbers.
    let r2: Value =
        serde_json::from_slice(&std::fs::read(again["report_path"].as_str().unwrap()).unwrap())
            .unwrap();
    assert_eq!(report["decisions"], r2["decisions"]);
}

#[test]
fn a_better_2b_picks_2b_and_better_heads_learned() {
    // 2B heads always right; 0.8B heads, arm a and arm d always wrong: every resample's difference
    // is the same, so the floor is zero and nothing is underpowered.
    let w = world(
        "better",
        &|l| {
            if l.starts_with("2b/") && l != "2b/d" {
                0
            } else {
                1
            }
        },
        &|_, _| 0.5,
    );
    let row = decisions::run(&w.ledger, &w.build, "metrics-bin", "c0ffee", None).unwrap();
    assert_eq!(row["size_pick_overall"], "2b");
    let tv = &slot_verdict(&row, "trained_vs_zero_shot", "sponsorship")["test_time"];
    assert!(
        tv.as_array()
            .unwrap()
            .iter()
            .all(|a| a["verdict"] == "learned"),
        "{tv}"
    );
}

#[test]
fn the_refuter_is_pursued_only_when_the_head_and_arm_d_are_both_below_the_ceiling() {
    // Haiku (the ceiling) is right on every covered row. Every arm always wrong: the val tie
    // picks 2b/c; it and arm d are both below beyond a zero floor.
    let both = world("refuter-both", &|_| 1, &|_, _| 0.5);
    let row = decisions::run(&both.ledger, &both.build, "metrics-bin", "c0ffee", None).unwrap();
    let r = &slot_verdict(&row, "refuter", "sponsorship")["test_time"];
    assert_eq!(r["verdict"], "pursued", "{r}");
    assert_eq!(r["best_head_arm"], "2b/c");
    assert_eq!(
        slot_verdict(&row, "refuter", "role_fit")["test_time"]["verdict"],
        "not pursued (arm d role_fit under bare_unverified)"
    );
    // Arm d at the ceiling: the head is below, arm d is not.
    let d_up = world("refuter-d-up", &|l| usize::from(l != "2b/d"), &|_, _| 0.5);
    let row = decisions::run(&d_up.ledger, &d_up.build, "metrics-bin", "c0ffee", None).unwrap();
    assert_eq!(
        slot_verdict(&row, "refuter", "sponsorship")["test_time"]["verdict"],
        "not pursued (head below the ceiling, arm d not below)"
    );
    // Every arm at the ceiling: nothing below.
    let up = world("refuter-up", &|_| 0, &|_, _| 0.5);
    let row = decisions::run(&up.ledger, &up.build, "metrics-bin", "c0ffee", None).unwrap();
    assert_eq!(
        slot_verdict(&row, "refuter", "sponsorship")["test_time"]["verdict"],
        "not pursued"
    );
}

#[test]
fn a_0_8b_above_2b_picks_2b_and_is_flagged_for_the_owner() {
    // 0.8B arm c always right, 2B arm c always wrong: 0.8B is better beyond a zero floor. The
    // size pick keeps 2B (0.8B only when every comparison is within its floor) and flags it.
    let w = world("above", &|l| usize::from(l != "0.8b/c"), &|_, _| 0.5);
    let row = decisions::run(&w.ledger, &w.build, "metrics-bin", "c0ffee", None).unwrap();
    assert_eq!(
        slot_verdict(&row, "size_pick", "sponsorship")["test_time"]["verdict"],
        "2b"
    );
    // The committed row carries the verdict only; the flag and its basis are in the report.
    let report = report_of(&row);
    let sp = report_size_pick(&report, "sponsorship");
    assert_eq!(sp["verdict"], "2b", "{sp}");
    assert_eq!(sp["flag_0_8b_above_floor"], true, "{sp}");
    // The macro-F1 comparison is decided: 0.8B better beyond a zero floor, within its cap.
    let f1 = &sp["comparisons"][0];
    assert_eq!(f1["metric"], "macro_f1");
    assert_eq!(f1["a_better_beyond_floor"], true, "{f1}");
    assert_eq!(f1["underpowered"], false, "{f1}");
    assert!(
        report["flags_for_owner"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f == "size_pick sponsorship: 0.8b_above_floor"),
        "{}",
        report["flags_for_owner"]
    );
}

#[test]
fn a_noisy_size_comparison_is_underpowered_and_defaults_to_2b() {
    // 0.8B arm c wrong on a quarter of rows, seed by seed; 2B arm c always right. Its seeds'
    // calibrated probabilities differ in ECE by more than the 0.02 cap, so the ECE comparison's
    // floor is beyond its cap: the slot is underpowered and the pick is 2B whatever else holds.
    let w = world("noisy", &|l| if l == "0.8b/c" { 4 } else { 0 }, &|_, _| 0.5);
    let row = decisions::run(&w.ledger, &w.build, "metrics-bin", "c0ffee", None).unwrap();
    assert_eq!(row["size_pick_overall"], "2b");
    let report = report_of(&row);
    let sp = report_size_pick(&report, "sponsorship");
    assert_eq!(sp["verdict"], "2b", "{sp}");
    assert_eq!(sp["underpowered"], true, "{sp}");
    let ece = &sp["comparisons"][1];
    assert_eq!(ece["metric"], "ece_after_temperature");
    assert!(
        ece["floor"].as_f64().unwrap() > ece["cap"].as_f64().unwrap(),
        "{ece}"
    );
    assert_eq!(ece["underpowered"], true, "{ece}");
    // The macro-F1 comparison alone is decided; one underpowered comparison makes the slot so.
    let f1 = &sp["comparisons"][0];
    assert_eq!(f1["underpowered"], false);
    assert_eq!(f1["a_worse_beyond_floor"], true, "{f1}");
    // 0.8B's lower ECE sits in an underpowered comparison, which says nothing; 0.8B is worse on
    // macro-F1, so neither label is printed (amendment_2026_11_15_j4_size_pick_flag).
    assert_eq!(ece["a_better_beyond_floor"], true, "{ece}");
    assert_eq!(sp["flag_0_8b_above_floor"], false, "{sp}");
    assert_eq!(sp["label_0_8b_mixed"], false, "{sp}");
    assert!(
        !report["flags_for_owner"]
            .to_string()
            .contains("size_pick sponsorship: 0.8b_above_floor")
    );
}

/// One size-pick comparison as `compare` writes it, 0.8B as side a.
fn comp(status: &str, underpowered: bool, better: bool, worse: bool) -> Value {
    json!({"status": status, "underpowered": underpowered,
           "a_better_beyond_floor": better, "a_worse_beyond_floor": worse})
}

#[test]
fn size_pick_labels_read_only_decided_comparisons() {
    let ev = |u, b, w| comp("evaluated", u, b, w);
    // (comparisons, 0.8b_above_floor, 0.8b_mixed)
    let cases: Vec<(Vec<Value>, bool, bool)> = vec![
        (vec![], false, false),
        (vec![ev(false, false, false)], false, false),
        (vec![ev(false, true, false)], true, false),
        (
            vec![ev(false, true, false), ev(false, false, false)],
            true,
            false,
        ),
        // Better on one, worse on another: mixed, not flagged.
        (
            vec![ev(false, true, false), ev(false, false, true)],
            false,
            true,
        ),
        // An underpowered comparison neither raises nor blocks.
        (vec![ev(true, true, false)], false, false),
        (
            vec![ev(false, true, false), ev(true, false, true)],
            true,
            false,
        ),
        (
            vec![ev(false, false, true), ev(true, true, false)],
            false,
            false,
        ),
        // A not_evaluable or undefined comparison is not read.
        (
            vec![
                ev(false, true, false),
                comp("not_evaluable", false, false, true),
            ],
            true,
            false,
        ),
        (vec![comp("undefined", false, true, false)], false, false),
    ];
    for (i, (c, above, mixed)) in cases.iter().enumerate() {
        assert_eq!(decisions::size_pick_labels(c), (*above, *mixed), "case {i}");
    }
}

fn report_of(row: &Value) -> Value {
    let rp = PathBuf::from(row["report_path"].as_str().unwrap());
    serde_json::from_slice(&std::fs::read(&rp).unwrap()).unwrap()
}

/// The size pick's full test_time result for one slot, from the report.
fn report_size_pick<'r>(report: &'r Value, slot: &str) -> &'r Value {
    &report["decisions"]["size_pick"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["slot"] == slot)
        .unwrap()["test_time"]
}

#[test]
fn the_refuters_head_arm_is_chosen_on_val_with_the_registered_ties() {
    let w = world("best", &|_| 4, &|base, arm| match (base, arm) {
        ("0.8b", "c_synth") => 0.7,
        ("2b", "c_prime") => 0.9,
        _ => 0.5,
    });
    let loaded = decisions::load(&w.ledger, &w.build).unwrap();
    // c_prime is never a candidate, however high its val number.
    assert_eq!(
        best_head_arm(&loaded, "role_fit").unwrap().0,
        "0.8b/c_synth"
    );
    // A tie on every candidate goes to 2B, then to arm c.
    let tie = world("tie", &|_| 4, &|_, _| 0.6);
    let loaded = decisions::load(&tie.ledger, &tie.build).unwrap();
    assert_eq!(best_head_arm(&loaded, "role_fit").unwrap().0, "2b/c");
}

#[test]
fn tampered_or_misaligned_records_refuse() {
    let w = world("tamper", &|_| 4, &|_, _| 0.5);
    let p = w
        .build
        .join("heldout")
        .join("scores")
        .join("2b-c")
        .join("test_time")
        .join("records.jsonl");
    let mut t = std::fs::read_to_string(&p).unwrap();
    t.push('\n');
    std::fs::write(&p, t).unwrap();
    assert!(
        decisions::run(&w.ledger, &w.build, "m", "c", None)
            .unwrap_err()
            .contains("differs")
    );

    // A record file whose rows differ from the comparators' refuses, even with its own sha.
    let v = world("misaligned", &|_| 4, &|_, _| 0.5);
    let text = std::fs::read_to_string(&v.ledger).unwrap();
    let mut out = String::new();
    for l in text.lines() {
        let mut r: Value = serde_json::from_str(l).unwrap();
        if r["kind"] == SCORES_KIND && r["arm"] == "a" && r["set"] == "test_time" {
            let p = PathBuf::from(r["records_path"].as_str().unwrap());
            let body = std::fs::read_to_string(&p).unwrap().replacen(
                "\"in_b1\":true",
                "\"in_b1\":false",
                1,
            );
            std::fs::write(&p, &body).unwrap();
            r["records_sha256"] = json!(sha256_hex(body.as_bytes()));
        }
        out.push_str(&r.to_string());
        out.push('\n');
    }
    std::fs::write(&v.ledger, out).unwrap();
    assert!(
        decisions::run(&v.ledger, &v.build, "m", "c", None)
            .unwrap_err()
            .contains("differ")
    );
}

#[test]
fn comparator_states_are_counted_not_refused() {
    let w = world("comparators", &|_| 4, &|_, _| 0.5);
    let loaded = decisions::load(&w.ledger, &w.build).unwrap();
    let set = &loaded.sets["test_time"];
    let amb = set
        .readers
        .iter()
        .filter(|r| r.0 == Reading::Ambiguous)
        .count();
    let unc = set
        .readers
        .iter()
        .filter(|r| r.1 == Reading::Uncovered)
        .count();
    assert_eq!(amb, 4);
    assert_eq!(unc, 6 * 4);
}
