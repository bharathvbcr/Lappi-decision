//! Registration 1's scorer bridge (lane INT3, 2026-12-05): the letter-logits harness reads an eval
//! pre-pass (`qd-window-rows --path eval` over a `qd-heads r1-eval-export`) through
//! [`letter_rows::read_prepass_rows`], so the ids scored are the ids served (ruling R8). Every row
//! here is synthetic: `w<n>` words over the committed word-level tokenizer fixture.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use qd_metal::letter_rows::{self, SLOTS, check_window, read_prepass_rows};
use qd_metal::tokenizer::QwenTokenizer;
use qd_metal::window::{RowsInputs, run_rows, scoring_window};
use qd_prep::window_shards::REGISTRATION_1_FAMILIES;
use qd_runtime::window::{Window, WindowPath, ids_sha256};
use serde_json::{Map, Value, json};

/// The registered eval (and serve) window of these fixtures: small, so long rows are cut.
const WINDOW: u64 = 128;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/window")
        .join(name)
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "qd-metal-prepass-rows-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn sha(bytes: &[u8]) -> String {
    qd_runtime::hex(&qd_runtime::sha256(bytes))
}

fn eval_window(tokens: u64) -> Window {
    scoring_window(&json!({"window": {"eval": {"tokens": tokens}, "serve": {"tokens": tokens}}}))
        .unwrap()
}

fn words(n: usize) -> String {
    (0..n)
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// One eval export line, as `qd-heads r1-eval-export` writes it: exactly k, request, row_id, slot,
/// source and split, no label and no loss weight.
fn export_line(row_id: &str, family: &str, context: &str) -> Value {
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
    json!({
        "k": options.len(),
        "request": {"schema_version": 1, "task": family, "route": "generic",
            "context_b64": qd_runtime::b64::encode(context.as_bytes()),
            "context_len": context.len(), "question": question,
            "slots": [{"name": slot, "type": "choice", "options": options}]},
        "row_id": row_id, "slot": family, "source": "real", "split": "val",
    })
}

struct World {
    root: PathBuf,
    export: PathBuf,
    prepass: PathBuf,
    summary_sha256: String,
}

fn write_lines(path: &Path, lines: &[Value]) {
    let mut body = String::new();
    for l in lines {
        body.push_str(&l.to_string());
        body.push('\n');
    }
    std::fs::write(path, body).unwrap();
}

fn read_lines(path: &Path) -> Vec<Map<String, Value>> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn write_maps(path: &Path, lines: &[Map<String, Value>]) {
    let v: Vec<Value> = lines.iter().cloned().map(Value::Object).collect();
    write_lines(path, &v);
}

/// Re-pin the export's manifest to its rows.jsonl; returns the new rows sha256.
fn reseal_export(export: &Path) -> String {
    let bytes = std::fs::read(export.join("rows.jsonl")).unwrap();
    let manifest = json!({"format": "qd-r1-text-rows.v2", "run_target": "mac-local",
        "split": "val", "labels": "none: the references stay in the eval files, joined by row_id",
        "files": [{"name": "rows.jsonl", "sha256": sha(&bytes), "bytes": bytes.len()}]});
    std::fs::write(export.join("manifest.json"), manifest.to_string()).unwrap();
    sha(&bytes)
}

/// Re-derive the pre-pass summary's counts and hashes from its two files (and, when given, the
/// export it read), so a tamper test reaches the check it is about and not the summary's pin.
fn reseal(prepass: &Path, rows_in: Option<&str>) -> String {
    let path = prepass.join("summary.json");
    let mut s: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let win = read_lines(&prepass.join("window.jsonl"));
    s["rows"] = json!(read_lines(&prepass.join("rows.jsonl")).len());
    s["truncated_rows"] = json!(win.iter().filter(|w| w["truncated"] == json!(true)).count());
    s["tokens_cut_total"] = json!(
        win.iter()
            .map(|w| w["tokens_cut"].as_u64().unwrap())
            .sum::<u64>()
    );
    s["max_kept_tokens"] = json!(
        win.iter()
            .map(|w| w["kept_tokens"].as_u64().unwrap())
            .max()
            .unwrap_or(0)
    );
    s["rows_out_sha256"] = json!(sha(&std::fs::read(prepass.join("rows.jsonl")).unwrap()));
    s["window_jsonl_sha256"] = json!(sha(&std::fs::read(prepass.join("window.jsonl")).unwrap()));
    if let Some(r) = rows_in {
        s["rows_in_sha256"] = json!(r);
    }
    let bytes = format!("{s:#}\n");
    std::fs::write(&path, &bytes).unwrap();
    sha(bytes.as_bytes())
}

/// Four synthetic eval rows (two families, one long enough to be cut at the window), exported and
/// pre-passed at the registration's eval window.
fn world(name: &str, path: WindowPath) -> World {
    let root = scratch(name);
    let export = root.join("export");
    std::fs::create_dir_all(&export).unwrap();
    write_lines(
        &export.join("rows.jsonl"),
        &[
            export_line("val.jsonl:1:role_fit", "career.jd_role_fit", &words(3)),
            export_line("val.jsonl:2:role_fit", "career.jd_role_fit", &words(400)),
            export_line("val.jsonl:1:seniority", "career.jd_seniority", &words(5)),
            export_line("val.jsonl:3:seniority", "career.jd_seniority", &words(9)),
        ],
    );
    reseal_export(&export);
    let registration = root.join("registration.json");
    std::fs::write(
        &registration,
        json!({"window": {"train": {"tokens": WINDOW}, "eval": {"tokens": WINDOW},
                          "serve": {"tokens": WINDOW}}})
        .to_string(),
    )
    .unwrap();
    let prepass = root.join("prepass");
    run_rows(&RowsInputs {
        registration: &registration,
        path,
        tokenizer: &fixture("tokenizer.json"),
        rows: &export.join("rows.jsonl"),
        out: &prepass,
    })
    .expect("the pre-pass");
    let summary_sha256 = sha(&std::fs::read(prepass.join("summary.json")).unwrap());
    World {
        root,
        export,
        prepass,
        summary_sha256,
    }
}

impl World {
    fn read(&self, summary_sha256: &str) -> Result<letter_rows::PrepassRows, String> {
        read_prepass_rows(
            &self.prepass,
            summary_sha256,
            &self.export,
            &fixture("tokenizer.json"),
            &eval_window(WINDOW),
        )
    }
}

#[test]
fn the_scored_ids_are_the_pre_pass_ids_byte_for_byte_and_the_letters_are_the_answer_ids() {
    let w = world("ids", WindowPath::Eval);
    let got = w
        .read(&w.summary_sha256)
        .expect("a clean eval pre-pass is admitted");
    let win = read_lines(&w.prepass.join("window.jsonl"));
    assert_eq!(got.rows.len(), 4);
    assert_eq!(got.summary_sha256, w.summary_sha256);
    let tok_text = std::fs::read_to_string(fixture("tokenizer.json")).unwrap();
    let answer = qd_train::answer_ids::answer_ids_from_tokenizer_json(&tok_text).unwrap();
    let served_letters = *QwenTokenizer::load(&fixture("tokenizer.json"))
        .unwrap()
        .letter_ids();
    for (r, line) in got.rows.iter().zip(&win) {
        let entry = &line["slots"][0];
        let want: Vec<u32> = entry["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        let le = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(le(&r.ids), le(&want), "row {}: ids are window.jsonl's", r.i);
        assert_eq!(ids_sha256(&r.ids), entry["ids_sha256"].as_str().unwrap());
        assert_eq!(
            r.letters,
            answer[..r.k].to_vec(),
            "row {}: the first k answer ids",
            r.i
        );
        assert_eq!(
            r.letters,
            served_letters[..r.k].to_vec(),
            "the harness's own letter ids"
        );
    }
    assert_eq!(
        got.rows.iter().map(|r| r.k).collect::<Vec<_>>(),
        vec![3, 3, 6, 6]
    );
    let ids: Vec<&str> = got.refs.iter().map(|r| r.row_id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "val.jsonl:1:role_fit",
            "val.jsonl:2:role_fit",
            "val.jsonl:1:seniority",
            "val.jsonl:3:seniority"
        ]
    );
    // The long row was cut by the registered cut to the prompt budget, and is admitted there.
    assert_eq!(win[1]["truncated"], json!(true));
    assert_eq!(got.rows[1].ids.len() as u64, WINDOW - 1);
    // The harness's family list and lane S's are the same four families.
    let mut a: Vec<&str> = SLOTS.to_vec();
    let mut b: Vec<&str> = REGISTRATION_1_FAMILIES.iter().map(|(f, _)| *f).collect();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
    // The row-id map the references are joined on after scoring.
    let out = w.root.join("out");
    letter_rows::write_row_ids(&out, "arm", &got.refs).unwrap();
    let map = read_lines(&out.join("arm.row_ids.jsonl"));
    assert_eq!(map[2]["row_id"], json!("val.jsonl:1:seniority"));
    assert_eq!(map[2]["i"], json!(2));
    assert!(
        letter_rows::write_row_ids(&out, "arm", &got.refs).is_err(),
        "never overwritten"
    );
}

#[test]
fn a_tampered_ids_sha256_or_id_is_refused() {
    let w = world("ids-sha", WindowPath::Eval);
    let path = w.prepass.join("window.jsonl");
    let clean = read_lines(&path);
    let mut lines = clean.clone();
    lines[0]["slots"][0]["ids_sha256"] = json!("0".repeat(64));
    write_maps(&path, &lines);
    let err = w.read(&reseal(&w.prepass, None)).unwrap_err();
    assert!(err.contains("the ids hash to"), "{err}");
    let mut lines = clean;
    lines[2]["slots"][0]["ids"][1] = json!(7);
    write_maps(&path, &lines);
    let err = w.read(&reseal(&w.prepass, None)).unwrap_err();
    assert!(err.contains("the ids hash to"), "{err}");
}

#[test]
fn a_row_missing_from_either_file_is_refused() {
    let w = world("missing", WindowPath::Eval);
    let path = w.prepass.join("window.jsonl");
    let mut lines = read_lines(&path);
    lines.pop();
    write_maps(&path, &lines);
    let err = w.read(&reseal(&w.prepass, None)).unwrap_err();
    assert!(err.contains("window.jsonl 3"), "{err}");

    let w = world("missing-export", WindowPath::Eval);
    let path = w.export.join("rows.jsonl");
    let mut lines = read_lines(&path);
    lines.remove(1);
    write_maps(&path, &lines);
    let rows_in = reseal_export(&w.export);
    // Without the summary re-pinned to the shorter export, the pin catches it first.
    let err = w.read(&w.summary_sha256).unwrap_err();
    assert!(err.contains("not this eval export's"), "{err}");
    let err = w.read(&reseal(&w.prepass, Some(&rows_in))).unwrap_err();
    assert!(err.contains("a row is missing"), "{err}");
}

#[test]
fn a_reordered_file_is_refused() {
    let w = world("reorder", WindowPath::Eval);
    let path = w.prepass.join("window.jsonl");
    let mut lines = read_lines(&path);
    lines.swap(0, 1);
    write_maps(&path, &lines);
    let err = w.read(&reseal(&w.prepass, None)).unwrap_err();
    assert!(err.contains("same rows in the same order"), "{err}");

    let w = world("reorder-export", WindowPath::Eval);
    let path = w.export.join("rows.jsonl");
    let mut lines = read_lines(&path);
    lines.swap(2, 3);
    write_maps(&path, &lines);
    let rows_in = reseal_export(&w.export);
    let err = w.read(&reseal(&w.prepass, Some(&rows_in))).unwrap_err();
    assert!(err.contains("eval export line 3 is row"), "{err}");
}

#[test]
fn k_outside_two_to_sixteen_a_non_jd_slot_and_a_label_are_refused() {
    for (key, value, want) in [
        ("k", json!(1), "outside [2, 16]"),
        ("k", json!(17), "outside [2, 16]"),
        (
            "slot",
            json!("career.jd_triage"),
            "is not one this registration trains",
        ),
        (
            "slot",
            json!("form.email_intent"),
            "is not one this registration trains",
        ),
        ("label", json!(0), "carries \"label\""),
        ("loss_weight", json!(1.0), "carries \"loss_weight\""),
    ] {
        let w = world(&format!("field-{key}-{value}"), WindowPath::Eval);
        let path = w.prepass.join("rows.jsonl");
        let mut lines = read_lines(&path);
        lines[0].insert(key.to_owned(), value.clone());
        write_maps(&path, &lines);
        let err = w.read(&reseal(&w.prepass, None)).unwrap_err();
        assert!(err.contains(want), "{key}={value}: {err}");
    }
}

#[test]
fn a_row_the_registered_cut_could_not_have_produced_is_refused() {
    // The cut row holds window - 1 ids and is admitted (the test above); one id more, with
    // its counts and hash made consistent, is a row of exactly the window, which the cut never
    // makes.
    let w = world("bound", WindowPath::Eval);
    let path = w.prepass.join("window.jsonl");
    let mut lines = read_lines(&path);
    let entry = lines[1]["slots"][0].as_object_mut().unwrap();
    let mut ids: Vec<u32> = entry["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    assert_eq!(ids.len() as u64, WINDOW - 1);
    ids.insert(ids.len() - 1, ids[0]);
    entry.insert("ids_sha256".into(), json!(ids_sha256(&ids)));
    entry.insert("tokens".into(), json!(ids.len()));
    entry.insert("ids".into(), json!(ids));
    let cut = lines[1]["tokens_cut"].as_u64().unwrap();
    lines[1]["kept_tokens"] = json!(WINDOW);
    lines[1]["tokens_cut"] = json!(cut - 1);
    write_maps(&path, &lines);
    let err = w.read(&reseal(&w.prepass, None)).unwrap_err();
    assert!(
        err.contains(&format!("over the {WINDOW}-token window")),
        "{err}"
    );

    // The harness's own check, at the boundary on both sides (lane T's prompt budget).
    let w = world("bound-check", WindowPath::Eval);
    let got = w.read(&w.summary_sha256).unwrap();
    assert!(check_window(&got.rows, &eval_window(WINDOW)).is_ok());
    let err = check_window(&got.rows, &eval_window(WINDOW - 1)).unwrap_err();
    assert!(err.contains(&format!("{} ids", WINDOW - 1)), "{err}");
}

#[test]
fn the_tokenizer_window_path_and_pin_must_be_the_pre_passes() {
    let w = world("pins", WindowPath::Eval);
    let err = w.read(&"0".repeat(64)).unwrap_err();
    assert!(err.contains("not the pinned"), "{err}");
    let err = read_prepass_rows(
        &w.prepass,
        &w.summary_sha256,
        &w.export,
        &fixture("tokenizer.json"),
        &eval_window(WINDOW + 1),
    )
    .unwrap_err();
    assert!(
        err.contains(&format!("fitted to a window of {WINDOW}")),
        "{err}"
    );
    let other = w.root.join("tokenizer.json");
    let mut bytes = std::fs::read(fixture("tokenizer.json")).unwrap();
    bytes.push(b'\n');
    std::fs::write(&other, bytes).unwrap();
    let err = read_prepass_rows(
        &w.prepass,
        &w.summary_sha256,
        &w.export,
        &other,
        &eval_window(WINDOW),
    )
    .unwrap_err();
    assert!(err.contains("the pre-pass encoded with tokenizer"), "{err}");

    // A train pre-pass is not an eval one.
    let t = world("train-path", WindowPath::Eval);
    let path = t.prepass.join("summary.json");
    let mut s: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    s["window_path"] = json!("train");
    std::fs::write(&path, format!("{s:#}\n")).unwrap();
    let err = t.read(&reseal(&t.prepass, None)).unwrap_err();
    assert!(err.contains("window_path is \"train\""), "{err}");
}
