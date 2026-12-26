//! The score door (`qd_train::score_door::open_score_rows`) over the REAL writers: `qd-heads
//! r1-eval-export` (`run_eval`) and `qd-window-rows --path eval` (`qd_metal::window::run_rows`), on
//! made-up rows only. Off the Mac a pre-pass opens only by the registration's gate-row pins; every
//! pin and every recorded value moved alone is refused by class.
//!
//! Synthetic fixtures only: invented pairs lines (as `tests/r1_eval_export.rs` makes them), invented
//! gate rows, qd-metal's window fixture tokenizer extended with the fixture contexts' words (the
//! recipe of `tests/r1_chain.rs`). No real row, label or pool file is read.
#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use qd_heads::r1_export::{EvalInputs, run_eval};
use qd_metal::window::{RowsInputs, run_rows};
use qd_prep::synth_career;
use qd_runtime::window::WindowPath;
use qd_train::files::OsFiles;
use qd_train::pool_rule::RunTarget;
use qd_train::score_door::{
    Admission, GATE_ROWS_PIN, ScoreDoorError, ScoreRefusal, ScoreRows, open_score_rows,
};
use serde_json::{Map, Value, json};

/// One edit to a registration or summary, applied before the door is asked again.
type Edit = Box<dyn Fn(&mut Value)>;

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const WINDOW: u64 = 4096;
const N_LINES: usize = 5;
/// A well-formed sha256 that names nothing here: what a moved pin is moved to.
const OTHER_SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn here() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn sha(bytes: &[u8]) -> String {
    qd_runtime::hex(&qd_runtime::sha256(bytes))
}

fn sha_file(path: &Path) -> String {
    sha(&std::fs::read(path).unwrap())
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn doc(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// The words of `text` as the `Whitespace` pre-tokenizer splits it (`tests/r1_chain.rs`).
fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut run = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            run.push(ch);
            continue;
        }
        if !run.is_empty() {
            out.push(std::mem::take(&mut run));
        }
        if !ch.is_whitespace() {
            out.push(ch.to_string());
        }
    }
    if !run.is_empty() {
        out.push(run);
    }
    out
}

/// qd-metal's window fixture tokenizer with every word of `texts` it lacks appended.
fn tokenizer(root: &Path, texts: &[String]) -> PathBuf {
    let mut t = doc(&here().join("../qd-metal/tests/fixtures/window/tokenizer.json"));
    let vocab = t["model"]["vocab"]
        .as_object_mut()
        .expect("WordLevel vocab");
    let mut next = vocab.values().filter_map(Value::as_u64).max().expect("ids") + 1;
    for text in texts {
        for w in words(text) {
            if !vocab.contains_key(&w) {
                vocab.insert(w, json!(next));
                next += 1;
            }
        }
    }
    let path = root.join("tokenizer.json");
    write(&path, t.to_string().as_bytes());
    path
}

/// The registration the pre-pass runs on: windows only, no gate-row pin (the draft before the
/// pins amendment).
fn draft() -> Value {
    json!({"window": {"train": {"tokens": 2048}, "eval": {"tokens": WINDOW},
                      "serve": {"tokens": WINDOW}}})
}

fn scratch(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("qd-score-door-{}-{tag}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).unwrap();
    }
    std::fs::create_dir_all(&root).unwrap();
    root
}

fn pairs_line(i: usize) -> String {
    let slots: Map<String, Value> = synth_career::fixture()
        .unwrap()
        .iter()
        .map(|s| (s.slot.clone(), json!(s.options[i % s.options.len()])))
        .collect();
    format!(
        "{}\n",
        json!({"posting_key": format!("fixture-key-{i}"), "task": "career.jd_triage",
               "split": "val", "title": format!("Title {i}"), "location": "Remote",
               "description": format!("posting {i} A B"),
               "readers": [{"model": "s", "tier": "sonnet", "source": "teacher_store", "batch": "b",
                            "seed": 1, "uniform_batch": true, "slots": slots, "lines": 1}],
               "uniform_sample": true, "stratum": "s"})
    )
}

/// The val split exported by `qd-heads r1-eval-export` and fitted by `qd-window-rows --path eval`:
/// real-source rows, made up.
struct Val {
    root: PathBuf,
    draft: PathBuf,
    prepass: PathBuf,
}

fn val_prepass(tag: &str) -> Val {
    let root = scratch(tag);
    let build = root.join("build");
    let val: String = (0..N_LINES).map(pairs_line).collect();
    let pairs = build.join("pairs");
    write(&pairs.join("val.jsonl"), val.as_bytes());
    write(
        &pairs.join("report.json"),
        json!({"format": "qd-job-pairs.v2",
               "files": {"val.jsonl": {"sha256": sha_file(&pairs.join("val.jsonl"))}}})
        .to_string()
        .as_bytes(),
    );
    let held = build.join("heldout").join("pairs");
    write(&held.join("report.json"), b"{\"format\": \"held\"}\n");
    let j2 = root.join("ledger").join("job-model-j2-2026-11-11.jsonl");
    write(
        &j2,
        format!(
            "{}\n",
            json!({"kind": "job-model-j2-pairs",
                   "report_sha256": sha_file(&pairs.join("report.json")),
                   "held_report_sha256": sha_file(&held.join("report.json")),
                   "files_heldout": {}})
        )
        .as_bytes(),
    );
    let contexts: Vec<String> = (0..N_LINES)
        .map(|i| {
            synth_career::render(
                &format!("Title {i}"),
                "Remote",
                &format!("posting {i} A B"),
                "",
            )
            .0
        })
        .collect();
    let tok = tokenizer(&root, &contexts);
    let draft_path = root.join("draft.json");
    write(&draft_path, draft().to_string().as_bytes());
    let export = root.join("heldout").join("r1-val");
    run_eval(&EvalInputs {
        registration: &draft_path,
        tokenizer: &tok,
        build_root: &build,
        j2_ledger: &j2,
        split: "val",
        exclusions: None,
        out: &export,
        code_commit: COMMIT,
    })
    .expect("r1-eval-export writes the val export");
    let prepass = root.join("heldout").join("prepass-val");
    run_rows(&RowsInputs {
        registration: &draft_path,
        path: WindowPath::Eval,
        tokenizer: &tok,
        rows: &export.join("rows.jsonl"),
        out: &prepass,
    })
    .expect("qd-window-rows --path eval fits the export");
    Val {
        root,
        draft: draft_path,
        prepass,
    }
}

/// One gate row in the eval export's shape (k, request, row_id, slot, source, split; no label).
fn gate_line(n: usize, family: &str, source: &str) -> Value {
    let (slot, question, options): (&str, &str, &[&str]) = match family {
        "career.jd_role_fit" => (
            "role_fit",
            "Does this posting fit the candidate?",
            &["strong", "partial", "weak"],
        ),
        _ => (
            "seniority",
            "How senior is the role?",
            &["intern", "junior", "mid", "senior", "staff", "principal"],
        ),
    };
    let context = format!("gate posting {n} w1 w2 w3");
    json!({
        "k": options.len(),
        "request": {"schema_version": 1, "task": family, "route": "generic",
            "context_b64": qd_runtime::b64::encode(context.as_bytes()),
            "context_len": context.len(), "question": question,
            "slots": [{"name": slot, "type": "choice", "options": options}]},
        "row_id": format!("gate:{n}:{family}"), "slot": family, "source": source, "split": "gate",
    })
}

/// A made-up gate set through the same pre-pass, and a registration carrying its pins.
struct Gate {
    root: PathBuf,
    draft: PathBuf,
    prepass: PathBuf,
    pinned: PathBuf,
}

fn gate_with(tag: &str, sources: &[&str], path: WindowPath) -> Gate {
    let root = scratch(tag);
    let rows: Vec<Value> = sources
        .iter()
        .enumerate()
        .map(|(n, s)| {
            let fam = if n % 2 == 0 {
                "career.jd_role_fit"
            } else {
                "career.jd_seniority"
            };
            gate_line(n, fam, s)
        })
        .collect();
    let body: String = rows.iter().map(|r| format!("{r}\n")).collect();
    let rows_path = root.join("gate").join("rows.jsonl");
    write(&rows_path, body.as_bytes());
    let tok = tokenizer(&root, &[]);
    let draft_path = root.join("draft.json");
    write(&draft_path, draft().to_string().as_bytes());
    let prepass = root.join("prepass-gate");
    run_rows(&RowsInputs {
        registration: &draft_path,
        path,
        tokenizer: &tok,
        rows: &rows_path,
        out: &prepass,
    })
    .expect("qd-window-rows fits the gate rows");
    let pinned = root.join("pinned.json");
    write(
        &pinned,
        pinned_registration(&prepass).to_string().as_bytes(),
    );
    Gate {
        root,
        draft: draft_path,
        prepass,
        pinned,
    }
}

fn gate(tag: &str) -> Gate {
    gate_with(tag, &["synthetic"; 4], WindowPath::Eval)
}

/// The draft plus the pins amendment: `device_and_trainer.gate_rows` read off the pre-pass, in the
/// keys the registration draft uses.
fn pinned_registration(prepass: &Path) -> Value {
    let summary_bytes = std::fs::read(prepass.join("summary.json")).unwrap();
    let s: Value = serde_json::from_slice(&summary_bytes).unwrap();
    let mut by_slot: BTreeMap<String, u64> = BTreeMap::new();
    for l in std::fs::read_to_string(prepass.join("rows.jsonl"))
        .unwrap()
        .lines()
    {
        let v: Value = serde_json::from_str(l).unwrap();
        *by_slot
            .entry(v["slot"].as_str().unwrap().to_owned())
            .or_default() += 1;
    }
    let mut reg = draft();
    reg["device_and_trainer"] = json!({"gate_rows": {
        "source_rows_sha256": "5".repeat(64),
        "rows_sha256": s["rows_in_sha256"],
        "rows": s["rows"],
        "by_slot": by_slot,
        "prepass": {
            "window_tokens": s["window_tokens"],
            "summary_sha256": sha(&summary_bytes),
            "window_jsonl_sha256": s["window_jsonl_sha256"],
            "rows_out_sha256": s["rows_out_sha256"],
            "truncated_rows": s["truncated_rows"],
            "registration_sha256_at_run": s["registration_sha256"],
        },
    }});
    reg
}

fn open(reg: &Path, prepass: &Path, target: &RunTarget) -> Result<ScoreRows, ScoreDoorError> {
    open_score_rows(reg, prepass, target, &OsFiles)
}

fn class(r: Result<ScoreRows, ScoreDoorError>) -> ScoreRefusal {
    match r {
        Ok(rows) => panic!("opened ({:?}); a refusal was expected", rows.admission),
        Err(e) => e.class,
    }
}

fn off_mac() -> [RunTarget; 2] {
    [
        RunTarget::Cloud,
        RunTarget::CloudTrainRows {
            exception: "any-exception-id".into(),
        },
    ]
}

/// A registration file: `base` with `edit` applied.
fn variant(root: &Path, name: &str, base: &Path, edit: impl FnOnce(&mut Value)) -> PathBuf {
    let mut v = doc(base);
    edit(&mut v);
    let p = root.join(format!("{name}.json"));
    write(&p, v.to_string().as_bytes());
    p
}

fn rewrite_summary(prepass: &Path, edit: impl FnOnce(&mut Value)) {
    let p = prepass.join("summary.json");
    let mut s = doc(&p);
    edit(&mut s);
    write(&p, format!("{s:#}\n").as_bytes());
}

// (i) The val export through the real writers: refused off the Mac by class, opened on the Mac.
#[test]
fn a_val_export_is_refused_off_the_mac_and_opens_on_the_mac() {
    let v = val_prepass("val");
    for t in off_mac() {
        assert_eq!(
            class(open(&v.draft, &v.prepass, &t)),
            ScoreRefusal::PinAbsent,
            "{t:?}"
        );
    }
    let opened = open(&v.draft, &v.prepass, &RunTarget::Mac).expect("the Mac opens val");
    assert_eq!(opened.admission, Admission::MacEval);
    // A registration that pins some gate set does not make val a gate set off the Mac.
    let g = gate("val-vs-gate");
    for t in off_mac() {
        assert_eq!(
            class(open(&g.pinned, &v.prepass, &t)),
            ScoreRefusal::PinMismatch,
            "{t:?}"
        );
    }
    let mac = open(&g.pinned, &v.prepass, &RunTarget::Mac).expect("still val on the Mac");
    assert_eq!(mac.admission, Admission::MacEval);
    let _ = std::fs::remove_dir_all(&v.root);
}

// (ii) A made-up synthetic gate set, pre-passed on the draft, opens off the Mac by the pins the
// amended registration carries (its summary names the draft, not the amended file).
#[test]
fn a_pinned_synthetic_gate_set_opens_off_the_mac() {
    let g = gate("gate-opens");
    for t in off_mac().into_iter().chain([RunTarget::Mac]) {
        let r = open(&g.pinned, &g.prepass, &t).expect("the pinned gate set opens");
        assert_eq!(r.admission, Admission::RegisteredGateRows, "{t:?}");
        assert_eq!(r.rows, 4);
        assert_eq!(
            r.rows_jsonl,
            std::fs::read(g.prepass.join("rows.jsonl")).unwrap()
        );
    }
    assert_ne!(sha_file(&g.pinned), sha_file(&g.draft));
    let _ = std::fs::remove_dir_all(&g.root);
}

// (iii) Each pin moved alone is refused off the Mac, and on the Mac for the gate set.
#[test]
fn each_pin_moved_alone_is_refused() {
    let g = gate("pins-moved");
    let moves: Vec<(&str, Edit)> = vec![
        (
            "prepass/summary_sha256",
            Box::new(|v: &mut Value| v["prepass"]["summary_sha256"] = json!(OTHER_SHA)),
        ),
        (
            "prepass/window_jsonl_sha256",
            Box::new(|v: &mut Value| v["prepass"]["window_jsonl_sha256"] = json!(OTHER_SHA)),
        ),
        (
            "prepass/rows_out_sha256",
            Box::new(|v: &mut Value| v["prepass"]["rows_out_sha256"] = json!(OTHER_SHA)),
        ),
        (
            "prepass/registration_sha256_at_run",
            Box::new(|v: &mut Value| v["prepass"]["registration_sha256_at_run"] = json!(OTHER_SHA)),
        ),
        (
            "prepass/window_tokens",
            Box::new(|v: &mut Value| v["prepass"]["window_tokens"] = json!(WINDOW - 1)),
        ),
        (
            "prepass/truncated_rows",
            Box::new(|v: &mut Value| v["prepass"]["truncated_rows"] = json!(1)),
        ),
        ("rows", Box::new(|v: &mut Value| v["rows"] = json!(5))),
        (
            "by_slot",
            Box::new(|v: &mut Value| v["by_slot"]["career.jd_role_fit"] = json!(3)),
        ),
        (
            "by_slot extra",
            Box::new(|v: &mut Value| v["by_slot"]["career.jd_work_mode"] = json!(0)),
        ),
    ];
    for (name, mv) in &moves {
        let p = variant(&g.root, &name.replace(['/', ' '], "-"), &g.pinned, |r| {
            mv(&mut r["device_and_trainer"]["gate_rows"])
        });
        for t in off_mac() {
            assert_eq!(
                class(open(&p, &g.prepass, &t)),
                ScoreRefusal::PinMismatch,
                "{name} {t:?}"
            );
        }
        assert_eq!(
            class(open(&p, &g.prepass, &RunTarget::Mac)),
            ScoreRefusal::PinMismatch,
            "{name}"
        );
    }
    // rows_sha256 moved alone: off the Mac a mismatch; on the Mac the set is no longer the pinned
    // gate set, so it opens only as a Mac eval pre-pass.
    let p = variant(&g.root, "rows-sha", &g.pinned, |r| {
        r["device_and_trainer"]["gate_rows"]["rows_sha256"] = json!(OTHER_SHA)
    });
    for t in off_mac() {
        assert_eq!(
            class(open(&p, &g.prepass, &t)),
            ScoreRefusal::PinMismatch,
            "{t:?}"
        );
    }
    assert_eq!(
        open(&p, &g.prepass, &RunTarget::Mac).unwrap().admission,
        Admission::MacEval
    );
    // source_rows_sha256 names the rows before render; nothing in a pre-pass records it, so the
    // door checks its form only (the summary pin chains the rendered rows). Stated, not hidden.
    let p = variant(&g.root, "source-sha", &g.pinned, |r| {
        r["device_and_trainer"]["gate_rows"]["source_rows_sha256"] = json!(OTHER_SHA)
    });
    assert!(open(&p, &g.prepass, &RunTarget::Cloud).is_ok());
    let _ = std::fs::remove_dir_all(&g.root);
}

// (iii) Each recorded value moved alone: the two files, the summary's bytes, the window.
#[test]
fn each_recorded_value_moved_alone_is_refused() {
    for (tag, file) in [
        ("rows-moved", "rows.jsonl"),
        ("window-moved", "window.jsonl"),
    ] {
        let g = gate(tag);
        let p = g.prepass.join(file);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes.extend_from_slice(b"\n");
        write(&p, &bytes);
        for t in off_mac().into_iter().chain([RunTarget::Mac]) {
            assert_eq!(
                class(open(&g.pinned, &g.prepass, &t)),
                ScoreRefusal::FileHash,
                "{file} {t:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&g.root);
    }
    // The summary re-serialised: same values, other bytes. Off the Mac the summary pin refuses it.
    let g = gate("summary-moved");
    let s = doc(&g.prepass.join("summary.json"));
    write(&g.prepass.join("summary.json"), s.to_string().as_bytes());
    for t in off_mac() {
        assert_eq!(
            class(open(&g.pinned, &g.prepass, &t)),
            ScoreRefusal::PinMismatch,
            "{t:?}"
        );
    }
    // The registration's eval (and serve) window moved: the pre-pass was fitted to another one.
    let p = variant(&g.root, "window", &g.pinned, |r| {
        r["window"]["eval"]["tokens"] = json!(2048);
        r["window"]["serve"]["tokens"] = json!(2048);
    });
    for t in off_mac().into_iter().chain([RunTarget::Mac]) {
        assert_eq!(
            class(open(&p, &g.prepass, &t)),
            ScoreRefusal::WindowTokens,
            "{t:?}"
        );
    }
    // The summary's window_path is checked on every target: a train pre-pass is not scored.
    let train = gate_with("train-path", &["synthetic"; 2], WindowPath::Train);
    for t in off_mac().into_iter().chain([RunTarget::Mac]) {
        assert_eq!(
            class(open(&train.pinned, &train.prepass, &t)),
            ScoreRefusal::WindowPath,
            "{t:?}"
        );
    }
    // The summary parses under its bound.
    rewrite_summary(&g.prepass, |s| s["note"] = json!("x".repeat(2 << 20)));
    assert_eq!(
        class(open(&g.draft, &g.prepass, &RunTarget::Mac)),
        ScoreRefusal::Summary
    );
    let _ = std::fs::remove_dir_all(&g.root);
    let _ = std::fs::remove_dir_all(&train.root);
}

// (iv) PENDING, absent, uppercase and malformed pins are refused off the Mac.
#[test]
fn pending_absent_uppercase_and_malformed_pins_are_refused() {
    let g = gate("pin-forms");
    let cases: Vec<(&str, ScoreRefusal, Edit)> = vec![
        (
            "whole pin PENDING",
            ScoreRefusal::PinPending,
            Box::new(|r: &mut Value| {
                r["device_and_trainer"]["gate_rows"] = json!("PENDING: the pins amendment")
            }),
        ),
        (
            "rows_sha256 PENDING",
            ScoreRefusal::PinPending,
            Box::new(|r: &mut Value| {
                r["device_and_trainer"]["gate_rows"]["rows_sha256"] = json!("PENDING")
            }),
        ),
        (
            "summary PENDING",
            ScoreRefusal::PinPending,
            Box::new(|r: &mut Value| {
                r["device_and_trainer"]["gate_rows"]["prepass"]["summary_sha256"] =
                    json!("PENDING: after the pre-pass")
            }),
        ),
        (
            "no device_and_trainer",
            ScoreRefusal::PinAbsent,
            Box::new(|r: &mut Value| {
                r.as_object_mut().unwrap().remove("device_and_trainer");
            }),
        ),
        (
            "no gate_rows",
            ScoreRefusal::PinAbsent,
            Box::new(|r: &mut Value| r["device_and_trainer"] = json!({})),
        ),
        (
            "no prepass",
            ScoreRefusal::PinAbsent,
            Box::new(|r: &mut Value| {
                r["device_and_trainer"]["gate_rows"]
                    .as_object_mut()
                    .unwrap()
                    .remove("prepass");
            }),
        ),
        (
            "no summary pin",
            ScoreRefusal::PinAbsent,
            Box::new(|r: &mut Value| {
                r["device_and_trainer"]["gate_rows"]["prepass"]
                    .as_object_mut()
                    .unwrap()
                    .remove("summary_sha256");
            }),
        ),
        (
            "null rows_sha256",
            ScoreRefusal::PinAbsent,
            Box::new(|r: &mut Value| {
                r["device_and_trainer"]["gate_rows"]["rows_sha256"] = Value::Null
            }),
        ),
        (
            "uppercase rows_sha256",
            ScoreRefusal::PinMalformed,
            Box::new(|r: &mut Value| {
                let up = r["device_and_trainer"]["gate_rows"]["rows_sha256"]
                    .as_str()
                    .unwrap()
                    .to_uppercase();
                r["device_and_trainer"]["gate_rows"]["rows_sha256"] = json!(up);
            }),
        ),
        (
            "uppercase summary pin",
            ScoreRefusal::PinMalformed,
            Box::new(|r: &mut Value| {
                let up = r["device_and_trainer"]["gate_rows"]["prepass"]["summary_sha256"]
                    .as_str()
                    .unwrap()
                    .to_uppercase();
                r["device_and_trainer"]["gate_rows"]["prepass"]["summary_sha256"] = json!(up);
            }),
        ),
        (
            "short sha",
            ScoreRefusal::PinMalformed,
            Box::new(|r: &mut Value| {
                r["device_and_trainer"]["gate_rows"]["rows_sha256"] = json!("abc123")
            }),
        ),
        (
            "sha as a number",
            ScoreRefusal::PinMalformed,
            Box::new(|r: &mut Value| {
                r["device_and_trainer"]["gate_rows"]["prepass"]["window_jsonl_sha256"] = json!(7)
            }),
        ),
        (
            "count as a string",
            ScoreRefusal::PinMalformed,
            Box::new(|r: &mut Value| r["device_and_trainer"]["gate_rows"]["rows"] = json!("4")),
        ),
        (
            "gate_rows a list",
            ScoreRefusal::PinMalformed,
            Box::new(|r: &mut Value| r["device_and_trainer"]["gate_rows"] = json!([])),
        ),
        (
            "malformed source sha",
            ScoreRefusal::PinMalformed,
            Box::new(|r: &mut Value| {
                r["device_and_trainer"]["gate_rows"]["source_rows_sha256"] = json!("not-a-sha")
            }),
        ),
    ];
    for (i, (name, want, mv)) in cases.iter().enumerate() {
        let p = variant(&g.root, &format!("form-{i}"), &g.pinned, |r| mv(r));
        for t in off_mac() {
            assert_eq!(class(open(&p, &g.prepass, &t)), *want, "{name} {t:?}");
        }
    }
    assert_eq!(GATE_ROWS_PIN, "/device_and_trainer/gate_rows");
    let _ = std::fs::remove_dir_all(&g.root);
}

// (v) A manifest or registration that says synthetic, without the pins, is refused off the Mac;
// and a real row inside a pinned set is refused off the Mac under any setting.
#[test]
fn a_synthetic_claim_without_pins_and_a_real_row_are_refused_off_the_mac() {
    let g = gate("synthetic-claim");
    write(
        &g.root.join("export").join("manifest.json"),
        json!({"format": "qd-r1-text-rows.v2", "split": "train", "synthetic": true,
               "run_target": "cloud", "off_mac": "allowed"})
        .to_string()
        .as_bytes(),
    );
    let claim = variant(&g.root, "claim", &g.draft, |r| {
        r["device_and_trainer"] = json!({"gate_rows": {"synthetic": true}});
    });
    for reg in [&g.draft, &claim] {
        for t in off_mac() {
            assert_eq!(
                class(open(reg, &g.prepass, &t)),
                ScoreRefusal::PinAbsent,
                "{t:?}"
            );
        }
    }
    let mixed = gate_with(
        "real-row",
        &["synthetic", "real", "synthetic"],
        WindowPath::Eval,
    );
    for t in off_mac() {
        assert_eq!(
            class(open(&mixed.pinned, &mixed.prepass, &t)),
            ScoreRefusal::RealRowOffMac,
            "{t:?}"
        );
    }
    let mac =
        open(&mixed.pinned, &mixed.prepass, &RunTarget::Mac).expect("the Mac scores real rows");
    assert_eq!(mac.admission, Admission::RegisteredGateRows);
    let _ = std::fs::remove_dir_all(&g.root);
    let _ = std::fs::remove_dir_all(&mixed.root);
}

// (vi) A row longer than the window less the answer token, left uncut, is refused on every target
// even when every hash and pin agrees with it.
#[test]
fn an_over_window_row_left_uncut_is_refused() {
    let g = gate("over-window");
    let wpath = g.prepass.join("window.jsonl");
    let text = std::fs::read_to_string(&wpath).unwrap();
    let mut out = String::new();
    for (n, l) in text.lines().enumerate() {
        let mut v: Value = serde_json::from_str(l).unwrap();
        if n == 1 {
            v["slots"][0]["ids"] = json!(vec![7u32; WINDOW as usize]);
        }
        out.push_str(&v.to_string());
        out.push('\n');
    }
    write(&wpath, out.as_bytes());
    let new_sha = sha(out.as_bytes());
    rewrite_summary(&g.prepass, |s| s["window_jsonl_sha256"] = json!(new_sha));
    assert_eq!(
        class(open(&g.draft, &g.prepass, &RunTarget::Mac)),
        ScoreRefusal::OverWindow
    );
    write(
        &g.pinned,
        pinned_registration(&g.prepass).to_string().as_bytes(),
    );
    for t in off_mac().into_iter().chain([RunTarget::Mac]) {
        assert_eq!(
            class(open(&g.pinned, &g.prepass, &t)),
            ScoreRefusal::OverWindow,
            "{t:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&g.root);
}

// Check 1 also holds the two files to the summary's row count: a row dropped from rows.jsonl with
// its hash re-recorded is refused on the Mac, where no pin covers the summary.
#[test]
fn a_dropped_row_with_its_hash_re_recorded_is_refused() {
    let g = gate("row-count");
    let rpath = g.prepass.join("rows.jsonl");
    let text = std::fs::read_to_string(&rpath).unwrap();
    let kept: String = text.lines().take(3).map(|l| format!("{l}\n")).collect();
    write(&rpath, kept.as_bytes());
    let new_sha = sha(kept.as_bytes());
    rewrite_summary(&g.prepass, |s| s["rows_out_sha256"] = json!(new_sha));
    assert_eq!(
        class(open(&g.draft, &g.prepass, &RunTarget::Mac)),
        ScoreRefusal::PrepassRow
    );
    let _ = std::fs::remove_dir_all(&g.root);
}
