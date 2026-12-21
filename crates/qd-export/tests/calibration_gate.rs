//! `qd-export` refuses to write a release unless every (trained family, slot shape as trained) has
//! a calibration entry and the fit's own recorded check for that entry ran and passed
//! (GAP-PREVIEW-DOES-NOT-SERVE-CODE-DEFECT-CLASS-2026-10-06,
//! GAP-16-OPTION-CALIBRATION-FAILS-AND-HAS-NO-ID-2026-10-06). The only way past is an explicit,
//! recorded per-family exclusion.
//!
//! Driven through the binary, as the box runs it, so the tests state the operator's command line.

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use qd_runtime::calibration::{CalibrationEntry, CalibrationTable};
use qd_runtime::calibration_fit::ECE_THRESHOLD;
use qd_runtime::schema::SlotKind;
use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_qd-export");

fn entry() -> CalibrationEntry {
    CalibrationEntry::new(1.1, 0.3, 0.1)
}

/// choice:5 and choice:16, plus a span entry when `with_span`.
fn table(with_span: bool) -> CalibrationTable {
    let t = CalibrationTable::new("gate-under-test")
        .with_letters(SlotKind::Choice, 5, entry())
        .with_letters(SlotKind::Choice, 16, entry());
    if with_span { t.with_span(entry()) } else { t }
}

fn write_json(path: &Path, value: &Value) -> PathBuf {
    std::fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
    path.to_path_buf()
}

fn ran(value: f64) -> Value {
    json!({"state": "ran", "bins": 15, "n": 500, "populated_bins": 9, "threshold": ECE_THRESHOLD,
           "value": value, "passed": value <= ECE_THRESHOLD})
}

fn not_run() -> Value {
    json!({"state": "not_run", "reason": "ECE needs at least 100 examples to be meaningful; got 20"})
}

/// The shape of `qd-calib-fit`'s report.json, restricted to what the gate reads.
fn report(
    table_sha: &str,
    ece_by_key: &[(&str, Value)],
    span_fitted: bool,
    threshold: f64,
) -> Value {
    let entries: serde_json::Map<String, Value> = ece_by_key
        .iter()
        .map(|(k, ece)| {
            (
                (*k).to_string(),
                json!({"kind": "choice", "n": 500, "scored": {"ece_after": ece}}),
            )
        })
        .collect();
    json!({
        "ece": {"bins": 15, "min_samples": 100, "threshold": threshold},
        "entries": entries,
        "span": if span_fitted { json!({"fitted": true, "scored": {"ece_after": ran(0.02)}}) } else { json!({"fitted": false}) },
        "tables": [{"file": "table.json", "sha256": table_sha}],
    })
}

struct Case {
    fx: common::Fixture,
    table: PathBuf,
    table_sha: String,
}

fn case(with_span: bool) -> Case {
    let fx = common::standard();
    let path = write_json(
        &fx.dir.0.join("table.json"),
        &serde_json::to_value(table(with_span)).unwrap(),
    );
    let table_sha = qd_runtime::hex(&qd_runtime::sha256(&std::fs::read(&path).unwrap()));
    Case {
        fx,
        table: path,
        table_sha,
    }
}

/// The train manifest the export reads: one entry per (family, shape) of `doc`
/// (`{family: [[key, ...], ...]}`), or entries recording no shape at all when `doc` is `None`.
fn train_manifest(c: &Case, doc: Option<&Value>) -> PathBuf {
    let mut entries: Vec<Value> = Vec::new();
    let mut push = |family: &str, shape: Option<&Value>| {
        let i = entries.len();
        let mut e = json!({
            "row_id": format!("train-row-{i}"), "content_hash": format!("{i:064x}"), "split": "train",
            "source_id": "test/source", "host": "test", "family_id": family,
            "repo_key": format!("repo-{i}"), "identity_key": format!("identity-{i}"),
            "licence_id": "MIT", "obligations": [],
        });
        if let Some(shape) = shape {
            e["slot_shape"] = shape.clone();
        }
        entries.push(e);
    };
    match doc {
        Some(doc) => {
            for (family, shapes) in doc.as_object().unwrap() {
                for shape in shapes.as_array().unwrap() {
                    push(family, Some(shape));
                }
            }
        }
        None => {
            for family in common::TRAINED_FAMILIES {
                push(family, None);
            }
        }
    }
    let mut m = json!({
        "manifest_format_version": 1, "split": "train", "data_snapshot_hash": "ab".repeat(32),
        "n_rows": entries.len(), "held_out_families": ["code.language_id", "qa.answerability"],
        "entries": entries,
    });
    if doc.is_some() {
        m["slot_shape_digest"] = common::slot_shape_digest(m["entries"].as_array().unwrap());
    }
    write_json(&c.fx.dir.0.join("train-shapes.json"), &m)
}

fn default_shapes() -> Value {
    json!({"code.defect_class": [["choice:5", "span"]], "devcouncil.verdict": [["choice:5"]]})
}

fn run(c: &Case, report: Option<&Value>, shapes: Option<&Value>, extra: &[&str]) -> Output {
    let mut cmd = Command::new(BIN);
    cmd.arg("--source")
        .arg(&c.fx.source)
        .arg("--base-snapshot")
        .arg(&c.fx.snapshot)
        .arg("--tokenizer-sha256")
        .arg(common::tokenizer_sha256(&c.fx.snapshot))
        .arg("--expect-vocab-size")
        .arg(common::VOCAB.to_string())
        .arg("--train-manifest")
        .arg(train_manifest(c, shapes))
        .arg("--calibration")
        .arg(&c.table)
        .arg("--out")
        .arg(&c.fx.out);
    if let Some(r) = report {
        cmd.arg("--calibration-report")
            .arg(write_json(&c.fx.dir.0.join("report.json"), r));
    }
    cmd.args(extra);
    cmd.output().expect("the binary runs")
}

fn refused(c: &Case, out: &Output, needle: &str) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("refused"), "{stderr}");
    assert!(stderr.contains(needle), "{needle:?} not in {stderr}");
    assert!(!c.fx.out.exists(), "a refused export left a release");
    assert!(c.fx.leftovers().is_empty(), "left {:?}", c.fx.leftovers());
}

fn all_passing(c: &Case) -> Value {
    report(
        &c.table_sha,
        &[("choice:5", ran(0.01)), ("choice:16", ran(0.02))],
        true,
        ECE_THRESHOLD,
    )
}

#[test]
fn a_table_with_no_fit_report_is_refused() {
    let c = case(true);
    let out = run(&c, None, Some(&default_shapes()), &[]);
    refused(&c, &out, "--calibration-report");
}

#[test]
fn a_train_manifest_that_records_no_slot_shapes_is_refused() {
    let c = case(true);
    let out = run(&c, Some(&all_passing(&c)), None, &[]);
    refused(&c, &out, "slot_shape");
}

#[test]
fn a_failing_recorded_check_is_refused_and_names_the_entry() {
    let c = case(true);
    let r = report(
        &c.table_sha,
        &[("choice:5", ran(0.01)), ("choice:16", ran(0.079))],
        true,
        ECE_THRESHOLD,
    );
    let shapes =
        json!({"code.defect_class": [["choice:16", "span"]], "devcouncil.verdict": [["choice:5"]]});
    let out = run(&c, Some(&r), Some(&shapes), &[]);
    refused(&c, &out, "choice:16");
    assert!(String::from_utf8_lossy(&out.stderr).contains("passed=false"));
}

#[test]
fn a_check_that_could_not_run_is_not_a_check_that_passed() {
    let c = case(true);
    let r = report(
        &c.table_sha,
        &[("choice:5", ran(0.01)), ("choice:16", not_run())],
        true,
        ECE_THRESHOLD,
    );
    let shapes =
        json!({"code.defect_class": [["choice:16", "span"]], "devcouncil.verdict": [["choice:5"]]});
    let out = run(&c, Some(&r), Some(&shapes), &[]);
    refused(&c, &out, "not_run");
}

#[test]
fn a_family_whose_trained_span_slot_has_no_entry_is_refused() {
    let c = case(false);
    let r = report(
        &c.table_sha,
        &[("choice:5", ran(0.01)), ("choice:16", ran(0.02))],
        false,
        ECE_THRESHOLD,
    );
    let out = run(&c, Some(&r), Some(&default_shapes()), &[]);
    refused(&c, &out, "code.defect_class");
    assert!(String::from_utf8_lossy(&out.stderr).contains("span"));
}

/// What qd-calib-fit wrote for a fitted span entry before `summarise_spans` recorded `ece_after`:
/// no ECE. A check the fit did not record is not one that passed.
#[test]
fn a_fitted_span_entry_with_no_recorded_check_is_refused() {
    let c = case(true);
    let mut r = all_passing(&c);
    r["span"] = json!({"fitted": true, "rows": 7238, "scored": {"n_scored": 7238, "answered_precision": 0.8}});
    let out = run(&c, Some(&r), Some(&default_shapes()), &[]);
    refused(&c, &out, "code.defect_class/span");
    assert!(String::from_utf8_lossy(&out.stderr).contains("records no ece_after"));
}

#[test]
fn a_shape_the_table_has_no_entry_for_is_refused() {
    let c = case(true);
    let shapes =
        json!({"code.defect_class": [["choice:7", "span"]], "devcouncil.verdict": [["choice:5"]]});
    let out = run(&c, Some(&all_passing(&c)), Some(&shapes), &[]);
    refused(&c, &out, "choice:7");
}

#[test]
fn a_family_the_train_manifest_has_no_rows_for_is_not_admitted_and_so_not_gated() {
    let c = case(true);
    let shapes = json!({"devcouncil.verdict": [["choice:5"]]});
    let out = run(&c, Some(&all_passing(&c)), Some(&shapes), &[]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let m: Value =
        serde_json::from_slice(&std::fs::read(c.fx.out.join("release_manifest.json")).unwrap())
            .unwrap();
    assert_eq!(m["trained_families"], json!(["devcouncil.verdict"]));
    assert_eq!(m["trained_slot_shapes"], shapes);
}

#[test]
fn a_report_for_another_table_is_refused() {
    let c = case(true);
    let r = report(
        &"0".repeat(64),
        &[("choice:5", ran(0.01)), ("choice:16", ran(0.02))],
        true,
        ECE_THRESHOLD,
    );
    let out = run(&c, Some(&r), Some(&default_shapes()), &[]);
    refused(&c, &out, "sha256");
}

#[test]
fn a_report_fitted_under_another_ece_threshold_is_refused() {
    let c = case(true);
    let r = report(
        &c.table_sha,
        &[("choice:5", ran(0.01)), ("choice:16", ran(0.02))],
        true,
        0.5,
    );
    let out = run(&c, Some(&r), Some(&default_shapes()), &[]);
    refused(&c, &out, "threshold");
}

/// The runtime builds its lookup key from the request's row count (`choice:5`), never from text a
/// manifest wrote. A table that spells the entry `choice:05` and a train manifest that spells the
/// shape the same way agree with each other and with a passing report, so the declared-shape
/// comparison passes; the runtime's own `CalibrationTable::lookup(choice, 5)` finds nothing and
/// would refuse every such request as `calibration_entry_missing`.
#[test]
fn a_shape_spelled_so_the_runtimes_lookup_misses_it_is_refused() {
    let mut c = case(true);
    let mut doc = serde_json::to_value(table(true)).unwrap();
    let letters = doc["letters"].as_object_mut().unwrap();
    let five = letters.remove("choice:5").unwrap();
    letters.insert("choice:05".to_string(), five);
    c.table = write_json(&c.fx.dir.0.join("table.json"), &doc);
    c.table_sha = qd_runtime::hex(&qd_runtime::sha256(&std::fs::read(&c.table).unwrap()));
    // The runtime really does miss it.
    let read: CalibrationTable = serde_json::from_value(doc).unwrap();
    assert!(read.lookup(None, "slot", SlotKind::Choice, 5).is_err());
    let r = report(
        &c.table_sha,
        &[("choice:05", ran(0.01)), ("choice:16", ran(0.02))],
        true,
        ECE_THRESHOLD,
    );
    let shapes = json!({"code.defect_class": [["choice:05", "span"]], "devcouncil.verdict": [["choice:05"]]});
    let out = run(&c, Some(&r), Some(&shapes), &[]);
    refused(&c, &out, "choice:05");
    assert!(String::from_utf8_lossy(&out.stderr).contains("runtime"));
}

/// A table that has an entry spelled `choice:0` and a train manifest that records the shape
/// `choice:0` agree with each other and with a passing report, and `CalibrationTable::lookup(choice,
/// 0)` finds the entry. The runtime still refuses to open a release recording the shape
/// (`release::is_slot_key`: no request has zero decode rows), so an export that passed the gate
/// would write a release nothing can serve. The gate must stop it, by the runtime's own rule.
#[test]
fn a_shape_no_request_can_produce_is_refused_though_the_table_has_the_entry() {
    let mut c = case(true);
    let mut doc = serde_json::to_value(table(true)).unwrap();
    let letters = doc["letters"].as_object_mut().unwrap();
    let five = letters.remove("choice:5").unwrap();
    letters.insert("choice:0".to_string(), five);
    c.table = write_json(&c.fx.dir.0.join("table.json"), &doc);
    c.table_sha = qd_runtime::hex(&qd_runtime::sha256(&std::fs::read(&c.table).unwrap()));
    // The runtime's lookup really does find it: only the shape rule can stop this.
    let read: CalibrationTable = serde_json::from_value(doc).unwrap();
    assert!(read.lookup(None, "slot", SlotKind::Choice, 0).is_ok());
    assert!(!qd_runtime::release::is_slot_key("choice:0"));
    let r = report(
        &c.table_sha,
        &[("choice:0", ran(0.01)), ("choice:16", ran(0.02))],
        true,
        ECE_THRESHOLD,
    );
    let shapes =
        json!({"code.defect_class": [["choice:0", "span"]], "devcouncil.verdict": [["choice:0"]]});
    let out = run(&c, Some(&r), Some(&shapes), &[]);
    refused(&c, &out, "choice:0");
}

#[test]
fn a_calibrated_table_whose_checks_all_passed_is_exported_and_the_gate_is_recorded() {
    let c = case(true);
    let out = run(&c, Some(&all_passing(&c)), Some(&default_shapes()), &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    let m: Value =
        serde_json::from_slice(&std::fs::read(c.fx.out.join("release_manifest.json")).unwrap())
            .unwrap();
    assert_eq!(
        m["trained_families"],
        json!(["code.defect_class", "devcouncil.verdict"])
    );
    assert_eq!(m["trained_slot_shapes"], default_shapes());
    assert_eq!(m["excluded_families"], json!([]));
    assert_eq!(
        m["calibration"]["gate"]["ece_threshold"],
        json!(ECE_THRESHOLD)
    );
    assert_eq!(m["calibration"]["gate"]["table_sha256"], json!(c.table_sha));
}

#[test]
fn an_explicit_exclusion_is_the_way_past_and_is_recorded() {
    let c = case(false);
    let r = report(
        &c.table_sha,
        &[("choice:5", ran(0.01)), ("choice:16", ran(0.02))],
        false,
        ECE_THRESHOLD,
    );
    let reason = "span is not fittable from verdicts (GAP-CALIB-SPAN-NOT-FITTABLE-FROM-VERDICTS)";
    let out = run(
        &c,
        Some(&r),
        Some(&default_shapes()),
        &["--exclude-family", &format!("code.defect_class={reason}")],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    let m: Value =
        serde_json::from_slice(&std::fs::read(c.fx.out.join("release_manifest.json")).unwrap())
            .unwrap();
    assert_eq!(m["trained_families"], json!(["devcouncil.verdict"]));
    assert_eq!(
        m["excluded_families"],
        json!([{"family": "code.defect_class", "reason": reason}])
    );
    assert_eq!(
        m["trained_slot_shapes"],
        json!({"devcouncil.verdict": [["choice:5"]]})
    );
}

#[test]
fn an_exclusion_without_a_reason_or_for_an_unknown_family_is_refused() {
    let c = case(false);
    let r = report(
        &c.table_sha,
        &[("choice:5", ran(0.01)), ("choice:16", ran(0.02))],
        false,
        ECE_THRESHOLD,
    );
    let out = run(
        &c,
        Some(&r),
        Some(&default_shapes()),
        &["--exclude-family", "code.defect_class="],
    );
    assert_ne!(out.status.code(), Some(0));
    assert!(!c.fx.out.exists());
    let out = run(
        &c,
        Some(&r),
        Some(&default_shapes()),
        &["--exclude-family", "no.such.family=because"],
    );
    refused(&c, &out, "no.such.family");
}

#[test]
fn a_release_without_a_table_needs_a_recorded_reason() {
    let c = case(true);
    let mut cmd = Command::new(BIN);
    cmd.arg("--source")
        .arg(&c.fx.source)
        .arg("--base-snapshot")
        .arg(&c.fx.snapshot)
        .arg("--tokenizer-sha256")
        .arg(common::tokenizer_sha256(&c.fx.snapshot))
        .arg("--expect-vocab-size")
        .arg(common::VOCAB.to_string())
        .arg("--train-manifest")
        .arg(&c.fx.train_manifest)
        .arg("--out")
        .arg(&c.fx.out);
    let out = cmd.output().unwrap();
    refused(&c, &out, "--uncalibrated-reason");
    cmd.arg("--uncalibrated-reason")
        .arg("trial export for a tower round trip; not served");
    let out = cmd.output().unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let m: Value =
        serde_json::from_slice(&std::fs::read(c.fx.out.join("release_manifest.json")).unwrap())
            .unwrap();
    assert_eq!(m["calibration"], Value::Null);
    assert_eq!(
        m["calibration_absent_reason"],
        json!("trial export for a tower round trip; not served")
    );
}

/// The `span` section of a report as `qd-calib-fit` writes it: fitted by `fit_span_entry` over
/// `rows`, scored in sample through the library's `summarise_spans`, not typed by hand. `groups`
/// is `(confidence, hits per 20)`, `per` rows each: a pointer puts `confidence` on its winner and
/// hits exactly `hits / 20` of the time by a fixed pattern.
fn fitted_span_section(groups: &[(f64, usize)], per: usize) -> Value {
    use qd_runtime::calibration_fit::{
        DEFAULT_ALPHA, DEFAULT_TARGET_PRECISION, SpanRows, fit_span_entry, score_span_rows,
        summarise_spans,
    };
    const W: usize = 6;
    let mut rows = SpanRows::new();
    for (g, (confidence, hits)) in groups.iter().enumerate() {
        let winner_logit = (confidence * (W - 1) as f64 / (1.0 - confidence)).ln() as f32;
        for j in 0..per {
            let gs = (j + g) % 5;
            let ge = gs + (j / 5) % (5 - gs);
            let pointer = |gold: usize, hit: bool| {
                let winner = if hit {
                    gold
                } else {
                    (gold + 1 + j % (W - 1)) % W
                };
                let mut logits = vec![0.0f32; W];
                logits[winner] = winner_logit;
                logits
            };
            rows.push(
                &pointer(gs, j % 20 < *hits),
                &pointer(ge, (j * 7 + 3) % 20 < *hits),
                gs,
                ge,
            )
            .unwrap();
        }
    }
    let entry = fit_span_entry(&rows, DEFAULT_ALPHA, DEFAULT_TARGET_PRECISION)
        .unwrap()
        .entry();
    let scored: Vec<_> = score_span_rows(&rows, &entry)
        .unwrap()
        .into_iter()
        .map(|s| Some((s, entry.clone())))
        .collect();
    json!({"fitted": true, "rows": rows.len(), "scored": summarise_spans(&scored, "in_sample").unwrap()})
}

/// A well-calibrated synthetic span fit is admitted, a miscalibrated one is refused. Before
/// `summarise_spans` recorded `/span/scored/ece_after`, the gate refused both: it found no check.
#[test]
fn a_span_fit_is_admitted_on_its_recorded_check_and_refused_when_miscalibrated() {
    let c = case(true);
    let mut r = all_passing(&c);
    r["span"] = fitted_span_section(&[(0.55, 11), (0.7, 14), (0.85, 17), (0.95, 19)], 100);
    assert_eq!(r["span"]["scored"]["ece_after"]["state"], "ran");
    let out = run(&c, Some(&r), Some(&default_shapes()), &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    let m: Value =
        serde_json::from_slice(&std::fs::read(c.fx.out.join("release_manifest.json")).unwrap())
            .unwrap();
    assert!(
        m["calibration"]["gate"]["ece_after_by_shape"]["span"]
            .as_f64()
            .unwrap()
            <= ECE_THRESHOLD
    );

    let c = case(true);
    let mut r = all_passing(&c);
    r["span"] = fitted_span_section(&[(0.5, 18), (0.9, 10)], 200);
    let out = run(&c, Some(&r), Some(&default_shapes()), &[]);
    refused(&c, &out, "code.defect_class/span");
    assert!(String::from_utf8_lossy(&out.stderr).contains("passed=false"));
}

#[test]
fn extended_calibration_schema_passes_gate_and_invalid_entry_is_refused() {
    use qd_runtime::calibration::{Calibrator, ConformalMode};
    use std::collections::BTreeMap;

    let mut platt = entry();
    platt.calibrator = Calibrator::Platt {
        slope: 1.15,
        intercept: -0.05,
    };
    platt.t_low = Some(0.2);
    platt.t_high = Some(0.8);
    platt.class_thresholds = BTreeMap::from([(0, 0.75), (1, 0.85)]);
    platt.conformal_mode = ConformalMode::Weighted {
        ess: 120.0,
        max_weight: 2.5,
    };

    let mut pava = entry();
    pava.calibrator = Calibrator::IsotonicPava {
        knots: vec![(0.0, 0.05), (0.5, 0.5), (1.0, 0.95)],
    };
    pava.conformal_mode = ConformalMode::Adaptive { aps_quantile: 0.85 };

    let ext_table = CalibrationTable::new("extended-gate")
        .with_letters(SlotKind::Choice, 5, platt)
        .with_letters(SlotKind::Choice, 16, pava)
        .with_span(entry());

    let c = case(true);
    let table_bytes = serde_json::to_vec_pretty(&ext_table).unwrap();
    std::fs::write(&c.table, &table_bytes).unwrap();
    let table_sha = qd_runtime::hex(&qd_runtime::sha256(&table_bytes));
    let r = report(
        &table_sha,
        &[("choice:5", ran(0.02)), ("choice:16", ran(0.03))],
        true,
        ECE_THRESHOLD,
    );
    let out = run(&c, Some(&r), Some(&default_shapes()), &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");

    let m: Value =
        serde_json::from_slice(&std::fs::read(c.fx.out.join("release_manifest.json")).unwrap())
            .unwrap();
    assert_eq!(
        m["calibration"]["gate"]["calibrator_modes"]["choice:5"],
        "platt"
    );
    assert_eq!(
        m["calibration"]["gate"]["calibrator_modes"]["choice:16"],
        "isotonic_pava"
    );
    assert_eq!(
        m["calibration"]["gate"]["conformal_modes"]["choice:5"],
        "weighted"
    );
    assert_eq!(
        m["calibration"]["gate"]["conformal_modes"]["choice:16"],
        "adaptive"
    );
    assert_eq!(
        m["calibration"]["gate"]["canonical_table_hash"],
        ext_table.hash()
    );

    // Invalid extended entry (t_low > t_high) must be refused by the gate.
    let mut bad = entry();
    bad.t_low = Some(0.9);
    bad.t_high = Some(0.2);
    let bad_table = CalibrationTable::new("bad-extended")
        .with_letters(SlotKind::Choice, 5, bad)
        .with_letters(SlotKind::Choice, 16, entry())
        .with_span(entry());
    let c_bad = case(true);
    let bad_bytes = serde_json::to_vec_pretty(&bad_table).unwrap();
    std::fs::write(&c_bad.table, &bad_bytes).unwrap();
    let bad_sha = qd_runtime::hex(&qd_runtime::sha256(&bad_bytes));
    let r_bad = report(
        &bad_sha,
        &[("choice:5", ran(0.02)), ("choice:16", ran(0.03))],
        true,
        ECE_THRESHOLD,
    );
    let out_bad = run(&c_bad, Some(&r_bad), Some(&default_shapes()), &[]);
    assert_ne!(out_bad.status.code(), Some(0));
}

#[test]
fn multi_family_shared_shape_retains_per_family_modes_and_ece() {
    use qd_runtime::calibration::{Calibrator, ConformalMode};

    let mut platt = entry();
    platt.calibrator = Calibrator::Platt {
        slope: 1.25,
        intercept: -0.1,
    };
    platt.conformal_mode = ConformalMode::Weighted {
        ess: 95.0,
        max_weight: 2.2,
    };

    let mut pava = entry();
    pava.calibrator = Calibrator::IsotonicPava {
        knots: vec![(0.0, 0.05), (0.5, 0.5), (1.0, 0.95)],
    };
    pava.conformal_mode = ConformalMode::Adaptive { aps_quantile: 0.9 };

    let fam_table = CalibrationTable::new("multi-family-gate")
        .with_family_letters("code.defect_class", SlotKind::Choice, 5, platt)
        .with_family_letters("devcouncil.verdict", SlotKind::Choice, 5, pava)
        .with_span(entry());

    let c = case(true);
    let table_bytes = serde_json::to_vec_pretty(&fam_table).unwrap();
    std::fs::write(&c.table, &table_bytes).unwrap();
    let table_sha = qd_runtime::hex(&qd_runtime::sha256(&table_bytes));
    let r = report(
        &table_sha,
        &[
            ("code.defect_class|choice:5", ran(0.011)),
            ("devcouncil.verdict|choice:5", ran(0.027)),
        ],
        true,
        ECE_THRESHOLD,
    );
    let out = run(&c, Some(&r), Some(&default_shapes()), &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");

    let m: Value =
        serde_json::from_slice(&std::fs::read(c.fx.out.join("release_manifest.json")).unwrap())
            .unwrap();
    let gate = &m["calibration"]["gate"];
    assert_eq!(
        gate["calibrator_modes"]["code.defect_class|choice:5"],
        "platt"
    );
    assert_eq!(
        gate["calibrator_modes"]["devcouncil.verdict|choice:5"],
        "isotonic_pava"
    );
    assert_eq!(
        gate["conformal_modes"]["code.defect_class|choice:5"],
        "weighted"
    );
    assert_eq!(
        gate["conformal_modes"]["devcouncil.verdict|choice:5"],
        "adaptive"
    );
    assert_eq!(
        gate["ece_after_by_shape"]["code.defect_class|choice:5"]
            .as_f64()
            .unwrap(),
        0.011
    );
    assert_eq!(
        gate["ece_after_by_shape"]["devcouncil.verdict|choice:5"]
            .as_f64()
            .unwrap(),
        0.027
    );
    assert!(gate["ece_after_by_shape"]["span"].as_f64().unwrap() <= ECE_THRESHOLD);
    assert!(gate["ece_after_by_shape"].get("choice:5").is_none());
}
