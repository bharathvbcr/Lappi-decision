//! What `qd-calib-fit` writes is what the runtime serves.
//!
//! The fitter writes `serde_json::to_vec` of a [`CalibrationTable`]. These tests read that file
//! back the only way the runtime can take a table — `serde_json` into the type, `validate`, then
//! [`Runtime::with_backend`] — and answer requests through it. There is no serve-time file reader
//! yet (`qd serve` builds the reference table in code); the day one exists it is this
//! deserialization plus a path, and these are the properties it inherits.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use qd_runtime::calibration::{CalibrationEntry, CalibrationTable, calibrate, calibrate_coral};
use qd_runtime::reference::ReferenceBackend;
use qd_runtime::registry::HeadRegistry;
use qd_runtime::render::RenderCaps;
use qd_runtime::runtime::Runtime;
use qd_runtime::schema::{CallerReading, DecisionRequest, Response, SlotKind};
use qd_runtime::wire::{Incoming, parse_line};
use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_qd-calib-fit");

/// A fresh directory under the target dir's tmp, unique to this test and this run.
fn scratch(test: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after 1970")
        .as_nanos();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("calib-fit-{test}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch");
    dir
}

/// SplitMix64: deterministic logits without a crate.
struct Mix(u64);
impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// One verdict file in `_verdict_lines`' shape: `choice` rows at 5 decode rows (four options),
/// `score` rows at 6 (five bins), and span rows, which carry no logits.
fn write_verdicts(path: &Path, eval_row: &str) {
    write_verdicts_with(path, eval_row, false);
}

/// The same, with `pointers` the span rows written since 2026-10-07: both pointers' scores over
/// a context's rows (6 to 35, the abstention last) and their gold rows, a seventh of them gold
/// abstentions, the gold winning about four times in five.
fn write_verdicts_with(path: &Path, eval_row: &str, pointers: bool) {
    let mut mix = Mix(11);
    let mut out = String::new();
    for i in 0..300 {
        for (kind, rows, slot) in [("choice", 5usize, "defect_class"), ("score", 6, "severity")] {
            let gold = (mix.next() % rows as u64) as usize;
            let mut logits: Vec<f32> = (0..rows).map(|_| (mix.unit() * 4.0) as f32).collect();
            let winner = if mix.unit() < 0.8 {
                gold
            } else {
                (gold + 1) % rows
            };
            logits[winner] += 3.0;
            let top = (0..rows).fold(0, |best, j| if logits[j] > logits[best] { j } else { best });
            let line = json!({
                "eval_row_id": eval_row, "seed": 0, "row_id": format!("r{i}"), "kind": kind,
                "slot_name": slot, "correct": top == gold, "top": top, "gold_row": gold,
                "rows": rows, "noul_row": rows - 1, "language": "python",
                "row_logits": logits.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
            });
            out.push_str(&line.to_string());
            out.push('\n');
        }
        let mut line = json!({
            "eval_row_id": eval_row, "seed": 0, "row_id": format!("r{i}"), "kind": "span",
            "slot_name": "defect_span", "correct": true, "top": [1, 2], "gold_row": null,
            "rows": 20, "noul_row": 19, "expected_abstain": false,
        });
        if pointers {
            let rows = 6 + (mix.next() % 30) as usize;
            let noul = rows - 1;
            let (gs, ge) = if i % 7 == 0 {
                (noul, noul)
            } else {
                let a = (mix.next() % noul as u64) as usize;
                (a, a + (mix.next() % (noul - a) as u64) as usize)
            };
            let mut pointer = |gold: usize| {
                let mut z: Vec<f32> = (0..rows).map(|_| (mix.unit() * 3.0) as f32).collect();
                if mix.unit() < 0.8 {
                    z[gold] += 4.0;
                }
                z
            };
            let (start, end) = (pointer(gs), pointer(ge));
            let top = |z: &[f32]| (0..rows).fold(0, |b, j| if z[j] > z[b] { j } else { b });
            for (k, v) in [
                ("rows", json!(rows)),
                ("noul_row", json!(noul)),
                ("expected_abstain", json!(gs == noul)),
                ("top", json!([top(&start), top(&end)])),
                (
                    "start_logits",
                    json!(start.iter().map(|v| f64::from(*v)).collect::<Vec<_>>()),
                ),
                (
                    "end_logits",
                    json!(end.iter().map(|v| f64::from(*v)).collect::<Vec<_>>()),
                ),
                ("gold_start", json!(gs)),
                ("gold_end", json!(ge)),
            ] {
                line[k] = v;
            }
        }
        out.push_str(&line.to_string());
        out.push('\n');
    }
    std::fs::write(path, out).expect("write verdicts");
}

fn fit(dir: &Path, extra: &[&str]) -> Value {
    fit_with(dir, extra, false)
}

fn fit_with(dir: &Path, extra: &[&str], pointers: bool) -> Value {
    let verdicts = dir.join("verdicts.jsonl");
    write_verdicts_with(&verdicts, "E-roundtrip", pointers);
    let out = dir.join("fit");
    let done = Command::new(BIN)
        .arg("--verdicts")
        .arg(&verdicts)
        .args(["--name", "roundtrip-v1", "--out-dir"])
        .arg(&out)
        .args(extra)
        .output()
        .expect("run qd-calib-fit");
    assert!(
        done.status.success(),
        "qd-calib-fit failed: {}",
        String::from_utf8_lossy(&done.stderr)
    );
    let report = std::fs::read(out.join("report.json")).expect("report");
    serde_json::from_slice(&report).expect("report is JSON")
}

fn request(slots: Value) -> DecisionRequest {
    let context = b"fn add(a: i32, b: i32) -> i32 {\n    todo!()\n}\n";
    let value = json!({
        "schema_version": 1, "task": "devcouncil.verdict",
        "context_b64": qd_runtime::b64::encode(context), "context_len": context.len(),
        "question": "Does this diff implement what the commit message claims?",
        "slots": slots, "route": "generic",
    });
    match parse_line(&serde_json::to_vec(&value).expect("serializes")) {
        Ok(Incoming::Request(request)) => *request,
        other => panic!("the test request was not accepted: {other:?}"),
    }
}

fn refusal_kind(response: &Response) -> Option<&'static str> {
    match response {
        Response::Refused(envelope) => Some(envelope.refusal.kind()),
        _ => None,
    }
}

/// The value `qd-calib-fit` fitted on `margin-2026-09-30/verdicts-s0.jsonl` (`choice:5`'s
/// conformal cutoff). serde_json's default float parser read its shortest representation back
/// one ulp high (…b9d1 for …b9d0) before `float_roundtrip` was enabled for this crate, so a
/// table loaded from the fitter's file was not the table that was fitted, and its `hash()` was
/// not the file's sha256.
#[test]
fn a_fitted_number_survives_the_trip_through_json_bit_for_bit() {
    let x = f64::from_bits(0x3fef_f2fa_0476_b9d0);
    let entry = CalibrationEntry::new(1.0, x, 0.0);
    let table = CalibrationTable::new("ulp").with_letters(SlotKind::Choice, 5, entry);
    let bytes = serde_json::to_vec(&table).expect("serializes");
    let back: CalibrationTable = serde_json::from_slice(&bytes).expect("parses");
    let read = back
        .lookup(None, "s", SlotKind::Choice, 5)
        .expect("entry")
        .conformal_quantile;
    assert_eq!(read.to_bits(), x.to_bits(), "wrote {x:?}, read {read:?}");
    assert_eq!(back.hash(), table.hash());
}

#[test]
fn the_fitted_file_is_the_table_the_runtime_answers_with() {
    let dir = scratch("all");
    let report = fit(&dir, &["--population", "all"]);
    let bytes = std::fs::read(dir.join("fit").join("table.json")).expect("table");

    // Hash-bound: the file's sha256 is CalibrationTable::hash() of what it holds, and the report
    // states that same hash.
    let table: CalibrationTable = serde_json::from_slice(&bytes).expect("the runtime's type");
    table.validate().expect("validates");
    let file_sha = qd_runtime::hex(&qd_runtime::sha256(&bytes));
    assert_eq!(table.hash(), file_sha);
    assert_eq!(report["tables"][0]["sha256"], json!(file_sha));
    assert_eq!(serde_json::to_vec(&table).expect("re-serializes"), bytes);

    // Every fitted entry is the one the report states, bit for bit.
    for key in ["choice:5", "score:6"] {
        let (kind, rows) = if key == "choice:5" {
            (SlotKind::Choice, 5)
        } else {
            (SlotKind::Score, 6)
        };
        let entry = table.lookup(None, "slot", kind, rows).expect("fitted");
        let fit = &report["entries"][key]["fit"];
        assert_eq!(entry.temperature, fit["temperature"].as_f64().unwrap());
        assert_eq!(entry.noul_margin, fit["noul_margin"].as_f64().unwrap());
        assert_eq!(
            entry.conformal_quantile,
            fit["conformal_quantile"].as_f64().unwrap()
        );
        assert_eq!(
            entry.conformal_quantile,
            1.0 - fit["nonconformity_quantile"].as_f64().unwrap()
        );
        assert!(entry.temperature != 1.0, "{key} was not fitted");
        match kind {
            SlotKind::Score => {
                calibrate_coral("slot", &vec![0.5f32; rows], entry).expect("calibrates coral")
            }
            SlotKind::Choice | SlotKind::Span => {
                calibrate("slot", &vec![0.5f32; rows], entry).expect("calibrates")
            }
        };
    }
    // A shape never fitted, and span, refuse rather than default.
    assert!(table.lookup(None, "slot", SlotKind::Choice, 3).is_err());
    assert!(table.lookup(None, "slot", SlotKind::Span, 20).is_err());

    // Through the runtime: the fitted shape answers, an unfitted one and span refuse.
    let runtime = Runtime::with_backend(
        Arc::new(ReferenceBackend::new(true).declaring_calibration(table.hash())),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("the runtime accepts the fitted table");
    assert_eq!(runtime.calibration().hash(), file_sha);
    let four = request(json!([{"name": "verdict", "type": "choice",
                                "options": ["stub", "logic", "cosmetic", "clean"]}]));
    let answered = runtime.answer(&four, None);
    assert_ne!(
        answered.caller_reading(),
        CallerReading::RequestRefused,
        "{answered:?}"
    );
    let bins = request(json!([{"name": "severity", "type": "score", "bins": 5}]));
    assert_eq!(refusal_kind(&runtime.answer(&bins, None)), None);
    let two = request(json!([{"name": "verdict", "type": "choice", "options": ["a", "b"]}]));
    assert_eq!(
        refusal_kind(&runtime.answer(&two, None)),
        Some("calibration_entry_missing")
    );
    let span = request(json!([{"name": "evidence", "type": "span"}]));
    assert_eq!(
        refusal_kind(&runtime.answer(&span, None)),
        Some("calibration_entry_missing")
    );
}

#[test]
fn two_fold_writes_both_fold_tables_and_no_pooled_one() {
    let dir = scratch("two-fold");
    let report = fit(&dir, &["--population", "two-fold", "--split-key", "k"]);
    let out = dir.join("fit");
    assert!(!out.join("table.json").exists());
    for (i, (file, name)) in [
        ("table.fold-a.json", "roundtrip-v1.fold-a"),
        ("table.fold-b.json", "roundtrip-v1.fold-b"),
    ]
    .into_iter()
    .enumerate()
    {
        let bytes = std::fs::read(out.join(file)).expect("fold table");
        let table: CalibrationTable = serde_json::from_slice(&bytes).expect("parses");
        table.validate().expect("validates");
        assert_eq!(table.name, name);
        assert_eq!(table.hash(), qd_runtime::hex(&qd_runtime::sha256(&bytes)));
        assert_eq!(report["tables"][i]["sha256"], json!(table.hash()));
        Runtime::with_backend(
            Arc::new(ReferenceBackend::new(true).declaring_calibration(table.hash())),
            table,
            HeadRegistry::new(),
            RenderCaps::DEFAULT,
        )
        .expect("the runtime accepts each fold table");
    }
    let scored = &report["entries"]["choice:5"]["scored"];
    assert_eq!(scored["how"], json!("out_of_fold"));
    assert_eq!(scored["n_scored"], json!(300));
    let counts = &report["population_counts"];
    assert_eq!(
        counts["fold_a_rows"].as_u64().unwrap() + counts["fold_b_rows"].as_u64().unwrap(),
        600
    );
}

fn runtime_with(table: CalibrationTable) -> Runtime {
    Runtime::with_backend(
        Arc::new(ReferenceBackend::new(true).declaring_calibration(table.hash())),
        table,
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("the runtime accepts the fitted table")
}

/// GAP-CALIB-SPAN-NOT-FITTABLE-FROM-VERDICTS, the complement of the refusal above: span lines
/// that carry their pointer distributions fit the span entry, the table carries it bit for bit as
/// reported, and a span request through `Runtime::answer` is answered, not refused. Through the
/// reference backend, so this is the runtime's half; a release's span head is another matter
/// (GAP-J7-EXPORT-SPAN-HEAD-UNSERVED).
#[test]
fn span_lines_with_their_pointer_distributions_fit_the_span_entry_and_a_span_request_answers() {
    let dir = scratch("span-all");
    let report = fit_with(&dir, &["--population", "all"], true);
    let span = &report["span"];
    assert_eq!(span["fitted"], json!(true), "{span}");
    assert_eq!(span["rows"], json!(300));
    assert_eq!(
        report["population_counts"]["span_rows_not_fitted"],
        json!(0)
    );
    assert_eq!(report["tables"][0]["span"], json!("fitted"));
    let bytes = std::fs::read(dir.join("fit").join("table.json")).expect("table");
    let table: CalibrationTable = serde_json::from_slice(&bytes).expect("the runtime's type");
    table.validate().expect("validates");
    let entry = table
        .lookup(None, "slot", SlotKind::Span, 20)
        .expect("span is fitted");
    let fit = &span["fit"];
    assert_eq!(entry.temperature, fit["temperature"].as_f64().unwrap());
    assert_eq!(entry.noul_margin, fit["noul_margin"].as_f64().unwrap());
    assert_eq!(
        entry.conformal_quantile,
        fit["conformal_quantile"].as_f64().unwrap()
    );
    assert!(entry.temperature != 1.0, "span was not fitted");
    assert!(
        !report["caveats"].as_array().unwrap().iter().any(|c| c
            .as_str()
            .unwrap()
            .contains("GAP-CALIB-SPAN-NOT-FITTABLE-FROM-VERDICTS")),
        "a fitted span entry is not caveated as unfitted"
    );
    assert_eq!(span["scored"]["n_scored"], json!(300));

    let runtime = runtime_with(table);
    let request = request(json!([{"name": "evidence", "type": "span"}]));
    let answered = runtime.answer(&request, None);
    assert_eq!(refusal_kind(&answered), None, "{answered:?}");
    assert_ne!(answered.caller_reading(), CallerReading::RequestRefused);
}

#[test]
fn the_span_entry_is_fitted_two_fold_with_the_letters_and_scored_out_of_fold() {
    let dir = scratch("span-two-fold");
    let report = fit_with(
        &dir,
        &["--population", "two-fold", "--split-key", "k"],
        true,
    );
    let span = &report["span"];
    assert_eq!(span["scored"]["how"], json!("out_of_fold"));
    assert_eq!(span["scored"]["n_scored"], json!(300));
    for (i, (file, fold)) in [("table.fold-a.json", "a"), ("table.fold-b.json", "b")]
        .into_iter()
        .enumerate()
    {
        assert_eq!(span["folds"][fold]["fitted"], json!(true));
        let bytes = std::fs::read(dir.join("fit").join(file)).expect("fold table");
        let table: CalibrationTable = serde_json::from_slice(&bytes).expect("parses");
        let entry = table
            .lookup(None, "slot", SlotKind::Span, 9)
            .expect("each fold fits span");
        assert_eq!(
            entry.temperature,
            span["folds"][fold]["temperature"].as_f64().unwrap()
        );
        assert_eq!(report["tables"][i]["span"], json!("fitted"));
    }
    // A span row's slots and its letter slots share a fold: the split is by row_id alone.
    let rows = std::fs::read_to_string(dir.join("fit").join("rows.jsonl")).expect("rows");
    let mut fold_of: std::collections::BTreeMap<String, String> = Default::default();
    for line in rows.lines() {
        let v: Value = serde_json::from_str(line).expect("row line");
        let (id, fold) = (v["row_id"].as_str().unwrap(), v["fold"].as_str().unwrap());
        assert_eq!(
            fold_of
                .entry(id.to_string())
                .or_insert_with(|| fold.to_string()),
            fold,
            "{id}"
        );
    }
}

#[test]
fn span_lines_with_and_without_their_distributions_are_refused_together() {
    let dir = scratch("span-mixed");
    let (with, without) = (dir.join("with.jsonl"), dir.join("without.jsonl"));
    write_verdicts_with(&with, "E-with", true);
    write_verdicts_with(&without, "E-without", false);
    let done = Command::new(BIN)
        .arg("--verdicts")
        .arg(&with)
        .arg("--verdicts")
        .arg(&without)
        .args(["--name", "n", "--population", "all", "--out-dir"])
        .arg(dir.join("fit"))
        .output()
        .expect("run");
    let err = String::from_utf8_lossy(&done.stderr);
    assert!(
        !done.status.success() && err.contains("all; refused"),
        "{err}"
    );
    assert!(!dir.join("fit").exists());
}

#[test]
fn an_existing_out_dir_and_a_meaningless_split_key_are_refused() {
    let dir = scratch("refusals");
    let verdicts = dir.join("verdicts.jsonl");
    write_verdicts(&verdicts, "E");
    let exists = dir.join("exists");
    std::fs::create_dir(&exists).expect("mkdir");
    for (args, needle) in [
        (
            vec!["--population", "all", "--out-dir", exists.to_str().unwrap()],
            "already exists",
        ),
        (
            vec!["--population", "all", "--split-key", "k", "--out-dir", "x"],
            "means nothing",
        ),
        (
            vec!["--population", "two-fold", "--out-dir", "y"],
            "needs a non-empty --split-key",
        ),
    ] {
        let done = Command::new(BIN)
            .arg("--verdicts")
            .arg(&verdicts)
            .args(["--name", "n"])
            .args(&args)
            .current_dir(&dir)
            .output()
            .expect("run");
        let err = String::from_utf8_lossy(&done.stderr);
        assert!(
            !done.status.success() && err.contains(needle),
            "{args:?}: {err}"
        );
    }
    assert!(!dir.join("x").exists() && !dir.join("y").exists());
}

/// An `--out-dir` whose parent does not exist is refused before any input is read. Before
/// this check the run fitted everything and then failed creating its staging directory --
/// inside `calib_fit_row.py`'s recorder block, so a fresh box would have written a `failed`
/// calibration row for a fit that was never going to land.
#[test]
fn an_out_dir_without_a_parent_is_refused_before_the_inputs_are_read() {
    let dir = scratch("no-parent");
    let done = Command::new(BIN)
        .args([
            "--verdicts",
            "never-read.jsonl",
            "--population",
            "all",
            "--name",
            "n",
        ])
        .args(["--out-dir", "missing/fit"])
        .current_dir(&dir)
        .output()
        .expect("run");
    let err = String::from_utf8_lossy(&done.stderr);
    assert!(
        !done.status.success() && err.contains("parent") && !err.contains("never-read"),
        "{err}"
    );
    assert!(!dir.join("missing").exists());
}

#[test]
fn per_family_entries_resolve_independently_and_abstain_all_abstains_100pct() {
    use qd_runtime::backend::{
        BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, SlotQuery,
        StateSnapshot,
    };
    use qd_runtime::refusal::BackendError;

    struct FixedBackend {
        inner: ReferenceBackend,
        logits: Vec<f32>,
    }
    impl DecisionBackend for FixedBackend {
        fn identity(&self) -> &BackendIdentity {
            self.inner.identity()
        }
        fn prefill(&self, prefix: &str) -> Result<PrefillHandle, BackendError> {
            self.inner.prefill(prefix)
        }
        fn snapshot(&self, handle: &PrefillHandle) -> Result<StateSnapshot, BackendError> {
            self.inner.snapshot(handle)
        }
        fn decode_slot(
            &self,
            _snapshot: &mut StateSnapshot,
            query: &SlotQuery<'_>,
            _mode: DecodeMode,
        ) -> Result<Logits, BackendError> {
            Ok(Logits {
                kind: query.kind,
                values: self.logits.clone(),
                final_hidden_row: None,
            })
        }
        fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
            self.inner.pooled_features(snapshot)
        }
    }

    let dir = scratch("by-family");
    let verdicts = dir.join("verdicts.jsonl");
    let mut out = String::new();
    // Both families share (score, 5) decode rows, but fam.strong is ~98% accurate under CORAL
    // (low noul_margin) while fam.weak is 0% accurate (forcing noul_margin > 1.0 abstain-all).
    for i in 0..600 {
        let strong = if i % 50 == 0 {
            json!({
                "eval_row_id": "E-fam", "seed": 0, "row_id": format!("s{i}"),
                "kind": "score", "slot_name": "sev", "family_id": "fam.strong",
                "correct": false, "top": 0, "gold_row": 1, "rows": 5, "noul_row": 4,
                "row_logits": [4.0, -0.3, -4.0, -4.0, -4.0],
            })
        } else {
            json!({
                "eval_row_id": "E-fam", "seed": 0, "row_id": format!("s{i}"),
                "kind": "score", "slot_name": "sev", "family_id": "fam.strong",
                "correct": true, "top": 0, "gold_row": 0, "rows": 5, "noul_row": 4,
                "row_logits": [4.0, -2.0, -4.0, -4.0, -4.0],
            })
        };
        let weak = json!({
            "eval_row_id": "E-fam", "seed": 0, "row_id": format!("w{i}"),
            "kind": "score", "slot_name": "sev", "family_id": "fam.weak",
            "correct": false, "top": 0, "gold_row": 1, "rows": 5, "noul_row": 4,
            "row_logits": [8.0, -8.0, -8.0, -8.0, -8.0],
        });
        out.push_str(&strong.to_string());
        out.push('\n');
        out.push_str(&weak.to_string());
        out.push('\n');
    }
    std::fs::write(&verdicts, out).expect("write verdicts");

    let fit_dir = dir.join("fit");
    let done = Command::new(BIN)
        .args(["--verdicts"])
        .arg(&verdicts)
        .args(["--population", "all", "--name", "fam-v1", "--out-dir"])
        .arg(&fit_dir)
        .output()
        .expect("run qd-calib-fit");
    assert!(
        done.status.success(),
        "qd-calib-fit failed: {}",
        String::from_utf8_lossy(&done.stderr)
    );

    let bytes = std::fs::read(fit_dir.join("table.json")).expect("table");
    let table: CalibrationTable = serde_json::from_slice(&bytes).expect("parse table");
    table.validate().expect("validate table");

    let strong_e = table
        .lookup(Some("fam.strong"), "sev", SlotKind::Score, 5)
        .expect("fam.strong entry");
    let weak_e = table
        .lookup(Some("fam.weak"), "sev", SlotKind::Score, 5)
        .expect("fam.weak entry");
    assert!(strong_e.noul_margin <= 1.0, "strong should retain rows");
    assert!(
        weak_e.noul_margin > 1.0,
        "weak unattainable precision must return > 1.0 abstain-all sentinel, got {}",
        weak_e.noul_margin
    );

    let backend = FixedBackend {
        inner: ReferenceBackend::new(true).declaring_calibration(table.hash()),
        // Cumulative CORAL logits selecting bin 1 (q0 ~ 1, q1 ~ 1, q2 ~ 0, q3 ~ 0, noul ~ 0).
        logits: vec![8.0, 8.0, -8.0, -8.0, -8.0],
    };
    let runtime = Runtime::with_backend(
        Arc::new(backend),
        table,
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("runtime");

    let make_req = |task: &str| {
        let context = b"fn f() {}\n";
        let value = json!({
            "schema_version": 1, "task": task,
            "context_b64": qd_runtime::b64::encode(context), "context_len": context.len(),
            "question": "Rate severity",
            "slots": [{"name": "sev", "type": "score", "bins": 4}],
            "route": "generic",
        });
        match parse_line(&serde_json::to_vec(&value).expect("json")) {
            Ok(Incoming::Request(r)) => *r,
            other => panic!("unexpected: {other:?}"),
        }
    };

    let strong_resp = runtime.answer(&make_req("fam.strong"), None);
    let Response::Ok(strong_ans) = strong_resp else {
        panic!("expected Ok for fam.strong, got {strong_resp:?}");
    };
    assert!(
        !strong_ans.slots["sev"].noul,
        "fam.strong should answer without abstaining"
    );

    let weak_resp = runtime.answer(&make_req("fam.weak"), None);
    let Response::Ok(weak_ans) = weak_resp else {
        panic!("expected Ok for fam.weak, got {weak_resp:?}");
    };
    assert!(
        weak_ans.slots["sev"].noul,
        "fam.weak with noul_margin > 1.0 must abstain on 100% of rows"
    );
}

#[test]
fn coral_score_verdicts_roundtrip_with_high_accuracy_and_non_abstain_margin() {
    let dir = scratch("coral-score");
    let verdicts = dir.join("verdicts.jsonl");
    let mut mix = Mix(77);
    let mut out = String::new();
    for i in 0..300 {
        let gold = (mix.next() % 5) as usize;
        let pred = if i % 150 == 0 { (gold + 1) % 5 } else { gold };
        let mut logits = [0.0f32; 6];
        for (j, slot) in logits.iter_mut().enumerate().take(5) {
            let noise = (mix.unit() - 0.5) as f32 * 0.2;
            *slot = if j <= pred { 4.5 + noise } else { -4.5 + noise };
        }
        logits[5] = -5.5;
        let line = json!({
            "eval_row_id": "E-coral", "seed": 0, "row_id": format!("c{i}"),
            "kind": "score", "slot_name": "severity",
            "correct": pred == gold, "top": pred, "gold_row": gold,
            "rows": 6, "noul_row": 5, "language": "rust",
            "row_logits": logits.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
        });
        out.push_str(&line.to_string());
        out.push('\n');
    }
    std::fs::write(&verdicts, out).expect("write verdicts");

    let fit_dir = dir.join("fit");
    let done = Command::new(BIN)
        .args(["--verdicts"])
        .arg(&verdicts)
        .args(["--population", "all", "--name", "coral-v1", "--out-dir"])
        .arg(&fit_dir)
        .output()
        .expect("run qd-calib-fit");
    assert!(
        done.status.success(),
        "qd-calib-fit failed: {}",
        String::from_utf8_lossy(&done.stderr)
    );

    let report: Value =
        serde_json::from_slice(&std::fs::read(fit_dir.join("report.json")).expect("report"))
            .expect("parse report");
    let entry_report = &report["entries"]["score:6"];
    assert_eq!(entry_report["verdict_top_disagreements"], json!(0));
    let noul_margin = entry_report["fit"]["noul_margin"].as_f64().unwrap();
    assert!(
        noul_margin <= 1.0,
        "CORAL score fit must not hit abstain-all sentinel 2.0, got {noul_margin}"
    );
    let retained_precision = entry_report["scored"]["retained_precision"]
        .as_f64()
        .unwrap();
    assert!(retained_precision >= 0.98, "precision {retained_precision}");
    let cov = entry_report["scored"]["conformal_coverage"]
        .as_f64()
        .unwrap();
    assert!(cov >= 0.90, "coverage {cov}");

    let table: CalibrationTable =
        serde_json::from_slice(&std::fs::read(fit_dir.join("table.json")).expect("table"))
            .expect("parse table");
    table.validate().expect("validate table");
    let e = table
        .lookup(None, "severity", SlotKind::Score, 6)
        .expect("score:6 entry");
    assert_eq!(e.noul_margin, noul_margin);
    let cal = calibrate_coral("severity", &[4.5, 4.5, -4.5, -4.5, -4.5, -5.5], e).unwrap();
    assert_eq!(cal.top, 1);
    assert!(cal.set.contains(&1));
}

#[test]
fn fitted_tables_populate_by_slot_and_pass_choice_head_score_posting() {
    use qd_runtime::choice_head::{ChoiceHead, DTYPE_F32, score_posting};
    use qd_runtime::slot_contract::v2_five_slot;

    let slots = [
        ("role_fit", 6usize, Some("prompt-v2")),
        ("sponsorship", 5, None),
        ("work_mode", 5, None),
        ("seniority", 6, None),
        ("domain_fit", 5, Some("prompt-v2")),
    ];

    let dir = scratch("by-slot-career");
    let verdicts = dir.join("verdicts.jsonl");
    let mut mix = Mix(42);
    let mut out = String::new();
    for i in 0..240 {
        for &(slot, rows, _) in &slots {
            let gold = (mix.next() % (rows - 1) as u64) as usize;
            let mut logits: Vec<f32> = (0..rows).map(|_| (mix.unit() * 2.0) as f32).collect();
            let winner = if mix.unit() < 0.85 {
                gold
            } else {
                (gold + 1) % (rows - 1)
            };
            logits[winner] += 4.0;
            let top = (0..rows).fold(0, |best, j| if logits[j] > logits[best] { j } else { best });
            let line = json!({
                "eval_row_id": "E-career",
                "seed": 0,
                "row_id": format!("post-{i}"),
                "family_id": "career.jd_triage",
                "kind": "choice",
                "slot_name": slot,
                "correct": top == gold,
                "top": top,
                "gold_row": gold,
                "rows": rows,
                "noul_row": rows - 1,
                "row_logits": logits.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
            });
            out.push_str(&line.to_string());
            out.push('\n');
        }
    }
    std::fs::write(&verdicts, out).expect("write verdicts");

    let v2 = v2_five_slot();
    let heads: Vec<ChoiceHead> = slots
        .iter()
        .map(|&(slot, rows, prompt)| ChoiceHead {
            slot: slot.to_string(),
            rows,
            hidden: 2,
            weight: vec![0.5; rows * 2],
            bias: vec![0.0; rows],
            dtype: DTYPE_F32.to_string(),
            fixture_sha256: v2.fixture_sha256.to_string(),
            prompt_hash: prompt.map(str::to_string),
        })
        .collect();

    // 1. --population all
    let out_all = dir.join("fit-all");
    let done = Command::new(BIN)
        .arg("--verdicts")
        .arg(&verdicts)
        .args(["--population", "all", "--name", "career-all", "--out-dir"])
        .arg(&out_all)
        .output()
        .expect("run qd-calib-fit all");
    assert!(
        done.status.success(),
        "qd-calib-fit all failed: {}",
        String::from_utf8_lossy(&done.stderr)
    );
    let bytes = std::fs::read(out_all.join("table.json")).expect("table.json");
    let table_all: CalibrationTable = serde_json::from_slice(&bytes).expect("parse table_all");
    table_all.validate().expect("validate table_all");
    assert_eq!(
        qd_runtime::hex(&qd_runtime::sha256(&bytes)),
        table_all.hash()
    );
    for &(slot, rows, _) in &slots {
        assert!(
            table_all.lookup_named_slot(slot, rows).is_ok(),
            "missing by_slot entry for {slot} in --population all"
        );
    }
    let scores = score_posting(&heads, &[1.0, 0.5], &table_all, Some("prompt-v2"))
        .expect("score_posting must succeed on --population all fitted table");
    assert_eq!(scores.len(), 5);

    // 2. --population two-fold
    let out_tf = dir.join("fit-twofold");
    let done = Command::new(BIN)
        .arg("--verdicts")
        .arg(&verdicts)
        .args([
            "--population",
            "two-fold",
            "--split-key",
            "career-split-v1",
            "--name",
            "career-tf",
            "--out-dir",
        ])
        .arg(&out_tf)
        .output()
        .expect("run qd-calib-fit two-fold");
    assert!(
        done.status.success(),
        "qd-calib-fit two-fold failed: {}",
        String::from_utf8_lossy(&done.stderr)
    );
    for file in ["table.fold-a.json", "table.fold-b.json"] {
        let bytes = std::fs::read(out_tf.join(file)).expect(file);
        let table: CalibrationTable = serde_json::from_slice(&bytes).expect("parse fold table");
        table.validate().expect("validate fold table");
        assert_eq!(qd_runtime::hex(&qd_runtime::sha256(&bytes)), table.hash());
        for &(slot, rows, _) in &slots {
            assert!(
                table.lookup_named_slot(slot, rows).is_ok(),
                "missing by_slot entry for {slot} in {file}"
            );
        }
        let scores = score_posting(&heads, &[1.0, 0.5], &table, Some("prompt-v2"))
            .unwrap_or_else(|e| panic!("score_posting failed on {file}: {e}"));
        assert_eq!(scores.len(), 5);
    }
}
