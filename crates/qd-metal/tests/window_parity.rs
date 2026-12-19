//! Train / eval / serve parity for the registration's context windows (ruling D4 as amended by
//! the lead's R8: train 2,048; eval and serve 4,096, the same value).
//!
//! * **train**: `qd-window-rows --path train` ([`qd_metal::window::run_rows`]), the pre-pass
//!   whose `window.jsonl` ids the shard writer consumes. Its ids must be what the server's
//!   encoding ([`qd_metal::window::served_encoding`]) makes of the same cut row, so a model
//!   trained on them sees the tokens it is later prefilled with.
//! * **eval**: `qd-window-rows --path eval` over val and held-out rows. Registration 1 scores them
//!   on the Mac through qd-metal (ruling D6) at the eval window.
//! * **serve**: [`qd_metal::window::served_ids`]: the runtime's cut at the serve window and the
//!   ids the Metal worker prefills and decodes (`Worker::prefill`'s encoding and
//!   `continuation_ids`). Eval and serve ids must be identical.
//!
//! The committed tokenizer is a word-level fixture: every width is exact, so the 2,047 / 2,048 /
//! 2,049 / 2,638 train rows and the 3,214 / 4,095 / 4,096 / 4,097 eval rows (ruling R8 as corrected
//! 01:05Z; widths as stored, the renderer's own `Z. noul` line included) land where named. It
//! cannot show a BPE merge across the cut; the ignored `snapshot_window_parity_real_tokenizer`
//! runs the same comparisons on the Qwen3.5 tokenizer when `QD_WINDOW_TOKENIZER` names its
//! `tokenizer.json`.
//!
//! `rows-<path>.jsonl` and `expected-<path>.json` beside the tokenizer are pinned: the shard
//! writer's follow-up checks its own ids against them from the same rows.

#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use qd_metal::tokenizer::QwenTokenizer;
use qd_metal::window::{RowsInputs, run_rows, served_encoding, served_ids};
use qd_runtime::render::{RenderCaps, render};
use qd_runtime::schema::DecisionRequest;
use qd_runtime::window::{Window, WindowPath, fit_request, ids_sha256};
use serde_json::{Value, json};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/window")
}

fn registration() -> PathBuf {
    fixtures().join("registration.json")
}

fn tokenizer() -> QwenTokenizer {
    QwenTokenizer::load(&fixtures().join("tokenizer.json")).unwrap()
}

fn window(path: WindowPath) -> Window {
    Window::from_registration_file(&registration(), path).unwrap()
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("qdwin-{tag}-{}", std::process::id()));
    if d.exists() {
        std::fs::remove_dir_all(&d).unwrap();
    }
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn wire(context: &str, slots: &Value) -> Value {
    json!({
        "schema_version": 1,
        "task": "career.jd_role_fit",
        "context_b64": qd_runtime::b64::encode(context.as_bytes()),
        "context_len": context.len(),
        "question": "Does this posting fit the candidate?",
        "slots": slots,
        "route": "generic",
    })
}

fn request(w: &Value) -> DecisionRequest {
    qd_runtime::wire::validate(w.as_object().unwrap()).unwrap()
}

fn one_slot() -> Value {
    json!([{"name": "role_fit", "type": "choice", "options": ["strong", "partial", "weak"]}])
}

fn two_slots() -> Value {
    json!([
        {"name": "role_fit", "type": "choice", "options": ["strong", "partial", "weak"]},
        {"name": "seniority", "type": "choice",
         "options": ["intern", "junior", "mid", "senior", "staff", "principal"]}
    ])
}

fn words(n: usize) -> String {
    (0..n)
        .map(|i| format!("w{}", i % 4000))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Uncut prompt widths, as the server encodes them.
fn widths(tok: &QwenTokenizer, req: &DecisionRequest) -> Vec<usize> {
    render(req, &RenderCaps::default())
        .unwrap()
        .prompts()
        .iter()
        .map(|p| tok.encode_untrusted(p).unwrap().len())
        .collect()
}

/// A one-slot context whose training sequence (prompt plus the answer token) is `seq` tokens.
fn ctx_for(tok: &QwenTokenizer, seq: usize) -> String {
    let frame = widths(tok, &request(&wire("w0", &one_slot())))[0] - 1;
    words(seq - 1 - frame)
}

/// The pinned rows for a path: (row id, wire request).
fn rows(tok: &QwenTokenizer, path: WindowPath) -> Vec<(String, Value)> {
    let (seqs, newline_seq, two_slot_words): (&[usize], usize, usize) = match path {
        WindowPath::Train => (&[2047, 2048, 2049, 2638], 2600, 3000),
        WindowPath::Eval | WindowPath::Serve => (&[3214, 4095, 4096, 4097], 4600, 5000),
    };
    let mut out = Vec::new();
    for &seq in seqs {
        out.push((format!("seq-{seq}"), wire(&ctx_for(tok, seq), &one_slot())));
    }
    // A posting that ends in a newline: the whitespace a segment-wise encode splits differently.
    out.push((
        "trailing-newline".into(),
        wire(&format!("{}\n", ctx_for(tok, newline_seq)), &one_slot()),
    ));
    // Two slots: one cut for the widest.
    out.push((
        "two-slots".into(),
        wire(&words(two_slot_words), &two_slots()),
    ));
    out
}

struct Run {
    tok: QwenTokenizer,
    rows: Vec<(String, Value)>,
    records: Vec<Value>,
    summary: Value,
}

/// The pre-pass over `path`'s pinned rows, at `path`'s registered window.
fn run(tag: &str, path: WindowPath) -> Run {
    let fx = fixtures();
    let tok = tokenizer();
    let rows = rows(&tok, path);
    let dir = scratch(tag);
    let input = dir.join("in.jsonl");
    let mut text = String::new();
    for (id, w) in &rows {
        text.push_str(&json!({"row_id": id, "request": w, "gold": []}).to_string());
        text.push('\n');
    }
    std::fs::write(&input, &text).unwrap();
    let out = dir.join("out");
    let s = run_rows(&RowsInputs {
        registration: &registration(),
        path,
        tokenizer: &fx.join("tokenizer.json"),
        rows: &input,
        out: &out,
    })
    .unwrap();
    let records = std::fs::read_to_string(out.join("window.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    pin(&format!("rows-{}.jsonl", path.key()), &text);
    std::fs::remove_dir_all(&dir).unwrap();
    Run {
        tok,
        rows,
        records,
        summary: s.summary,
    }
}

/// Compare `text` with the pinned fixture `name`, or write it under `QD_WINDOW_PIN_WRITE=1`.
fn pin(name: &str, text: &str) {
    let path = fixtures().join(name);
    if std::env::var_os("QD_WINDOW_PIN_WRITE").is_some() {
        std::fs::write(&path, text).unwrap();
    } else {
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            text,
            "{name} changed; regenerate with QD_WINDOW_PIN_WRITE=1 and say why"
        );
    }
}

fn ids_of(v: &Value) -> Vec<u32> {
    v["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| u32::try_from(x.as_u64().unwrap()).unwrap())
        .collect()
}

fn slot_ids(record: &Value) -> Vec<Vec<u32>> {
    record["slots"]
        .as_array()
        .unwrap()
        .iter()
        .map(ids_of)
        .collect()
}

fn expected_entry(fit: &qd_runtime::window::Fit, ids: &[Vec<u32>]) -> Value {
    json!({"truncated": fit.truncated, "tokens_cut": fit.tokens_cut,
           "full_tokens": fit.full_tokens, "kept_tokens": fit.kept_tokens,
           "ids_sha256": ids.iter().map(|i| ids_sha256(i)).collect::<Vec<_>>()})
}

#[test]
fn train_ids_are_what_the_server_encodes_for_the_same_cut_row() {
    let r = run("train-parity", WindowPath::Train);
    let caps = RenderCaps::default();
    let train = window(WindowPath::Train);
    let serve = window(WindowPath::Serve);
    let mut expected = serde_json::Map::new();
    for ((id, w), record) in r.rows.iter().zip(&r.records) {
        assert_eq!(record["row_id"], json!(id));
        let fit = fit_request(&request(w), &caps, &train, &r.tok).unwrap();
        let ids = slot_ids(record);
        assert_eq!(ids, fit.slot_ids, "{id}");
        // The server's own encoding of the cut row: the prefix untrusted, each slot's continuation.
        assert_eq!(
            served_encoding(&r.tok, &fit.request, &caps).unwrap(),
            ids,
            "{id}: train ids are not the server's encoding of the same text"
        );
        // Served at the serve window, a row already cut to 2,048 is not cut again.
        let (again, served) = served_ids(&r.tok, &fit.request, &caps, &serve).unwrap();
        assert!(!again.truncated, "{id}");
        assert_eq!(served, ids, "{id}");
        for (s, i) in record["slots"].as_array().unwrap().iter().zip(&ids) {
            assert_eq!(s["ids_sha256"], json!(ids_sha256(i)), "{id}");
            assert!(i.len() < train.tokens(), "{id}: over the train window");
        }
        assert_eq!(record["truncated"], json!(fit.truncated), "{id}");
        assert_eq!(record["tokens_cut"], json!(fit.tokens_cut), "{id}");
        expected.insert(id.clone(), expected_entry(&fit, &ids));
    }
    pin(
        "expected-train.json",
        &format!("{:#}\n", Value::Object(expected)),
    );
}

#[test]
fn eval_and_serve_produce_identical_ids_for_every_row() {
    let r = run("eval-parity", WindowPath::Eval);
    let caps = RenderCaps::default();
    let eval = window(WindowPath::Eval);
    let serve = window(WindowPath::Serve);
    assert_eq!(eval.tokens(), serve.tokens());
    let mut expected = serde_json::Map::new();
    for ((id, w), record) in r.rows.iter().zip(&r.records) {
        assert_eq!(record["row_id"], json!(id));
        let req = request(w);
        let (fit, served) = served_ids(&r.tok, &req, &caps, &serve).unwrap();
        let ids = slot_ids(record);
        assert_eq!(ids, served, "{id}: the eval pre-pass and serve ids differ");
        let (_, via_eval) = served_ids(&r.tok, &req, &caps, &eval).unwrap();
        assert_eq!(via_eval, served, "{id}");
        for i in &served {
            assert!(i.len() < serve.tokens(), "{id}: over the serve window");
        }
        assert_eq!(record["truncated"], json!(fit.truncated), "{id}");
        assert_eq!(record["tokens_cut"], json!(fit.tokens_cut), "{id}");
        expected.insert(id.clone(), expected_entry(&fit, &served));
    }
    pin(
        "expected-eval.json",
        &format!("{:#}\n", Value::Object(expected)),
    );
}

fn by_id<'a>(r: &'a Run, id: &str) -> &'a Value {
    r.records.iter().find(|t| t["row_id"] == json!(id)).unwrap()
}

fn check_counts(r: &Run, path: &str, window: usize, named: &[(&str, bool, usize)]) {
    for &(id, truncated, cut) in named {
        let t = by_id(r, id);
        assert_eq!(t["truncated"], json!(truncated), "{id}");
        assert_eq!(t["tokens_cut"], json!(cut), "{id}");
    }
    for (id, _) in &r.rows {
        let t = by_id(r, id);
        if t["truncated"] == json!(true) {
            assert_eq!(
                t["kept_tokens"],
                json!(window - 1),
                "{id}: cut to exactly the window"
            );
        }
    }
    let kept: Vec<u64> = by_id(r, "two-slots")["slots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["tokens"].as_u64().unwrap())
        .collect();
    assert_eq!(
        kept.iter().max().copied(),
        Some(window as u64 - 1),
        "{kept:?}"
    );
    let total: u64 = r
        .records
        .iter()
        .map(|t| t["tokens_cut"].as_u64().unwrap())
        .sum();
    let truncated = r
        .records
        .iter()
        .filter(|t| t["truncated"] == json!(true))
        .count();
    assert_eq!(r.summary["rows"], json!(r.rows.len()));
    assert_eq!(r.summary["truncated_rows"], json!(truncated));
    assert_eq!(r.summary["tokens_cut_total"], json!(total));
    assert_eq!(r.summary["window_path"], json!(path));
    assert_eq!(r.summary["window_tokens"], json!(window));
    assert_eq!(r.summary["max_kept_tokens"], json!(window - 1));
}

#[test]
fn train_widths_cut_and_ledger_counts_are_the_registered_rule() {
    let r = run("train-counts", WindowPath::Train);
    check_counts(
        &r,
        "train",
        2048,
        &[
            ("seq-2047", false, 0),
            ("seq-2048", false, 0),
            ("seq-2049", true, 1),
            ("seq-2638", true, 590),
            ("trailing-newline", true, 552),
        ],
    );
    assert_eq!(r.summary["truncated_rows"], json!(4));
}

#[test]
fn eval_widths_cut_and_ledger_counts_are_the_registered_rule() {
    let r = run("eval-counts", WindowPath::Eval);
    check_counts(
        &r,
        "eval",
        4096,
        &[
            ("seq-3214", false, 0),
            ("seq-4095", false, 0),
            ("seq-4096", false, 0),
            ("seq-4097", true, 1),
            ("trailing-newline", true, 504),
        ],
    );
    assert_eq!(r.summary["truncated_rows"], json!(3));
}

#[test]
fn the_readout_token_and_the_frame_are_those_of_the_uncut_row() {
    let caps = RenderCaps::default();
    let tok = tokenizer();
    for path in [WindowPath::Train, WindowPath::Eval] {
        let w = window(path);
        for (id, row) in rows(&tok, path) {
            let req = request(&row);
            let full = render(&req, &caps).unwrap();
            let fit = fit_request(&req, &caps, &w, &tok).unwrap();
            let served = served_encoding(&tok, &fit.request, &caps).unwrap();
            let cut = render(&fit.request, &caps).unwrap();
            assert_eq!(full.slots, cut.slots, "{id}: a slot line changed");
            let region = |p: &qd_runtime::render::RenderedPrompt| p.context_region();
            assert_eq!(
                full.prefix[region(&full).end..],
                cut.prefix[region(&cut).end..],
                "{id}: the question line changed"
            );
            for (p, ids) in full.prompts().iter().zip(&served) {
                let uncut = tok.encode_untrusted(p).unwrap();
                assert_eq!(uncut.last(), ids.last(), "{id}: the readout token moved");
                // Everything from the context-end marker on is the same ids.
                let tail = tok.encode_untrusted(&p[region(&full).end..]).unwrap().len();
                assert_eq!(uncut[uncut.len() - tail..], ids[ids.len() - tail..], "{id}");
            }
        }
    }
}

#[test]
fn a_row_whose_frame_cannot_fit_fails_the_whole_pre_pass_and_writes_nothing() {
    let fx = fixtures();
    let tok = tokenizer();
    let frame = widths(&tok, &request(&wire("w0", &one_slot())))[0];
    let dir = scratch("frame");
    let reg = dir.join("reg.json");
    // Room for the frame less one token: not even one context token fits.
    let body = json!({"window": {"train": {"tokens": frame}, "eval": {"tokens": 4096},
                                 "serve": {"tokens": 4096}}});
    std::fs::write(&reg, body.to_string()).unwrap();
    let input = dir.join("in.jsonl");
    let line = json!({"row_id": "r1", "request": wire(&words(50), &one_slot())});
    std::fs::write(&input, format!("{line}\n")).unwrap();
    let out = dir.join("out");
    let err = run_rows(&RowsInputs {
        registration: &reg,
        path: WindowPath::Train,
        tokenizer: &fx.join("tokenizer.json"),
        rows: &input,
        out: &out,
    })
    .unwrap_err();
    assert!(err.contains("r1") && err.contains("never cut"), "{err}");
    assert!(!out.exists() && !dir.join("out.partial").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_path_handed_a_window_it_is_not_registered_for_refuses() {
    let fx = fixtures();
    let tok = tokenizer();
    // The pre-pass builds train and eval rows; no rows file is served.
    let dir = scratch("wrong-path");
    let input = dir.join("in.jsonl");
    let line = json!({"row_id": "r1", "request": wire(&words(50), &one_slot())});
    std::fs::write(&input, format!("{line}\n")).unwrap();
    let out = dir.join("out");
    let err = run_rows(&RowsInputs {
        registration: &registration(),
        path: WindowPath::Serve,
        tokenizer: &fx.join("tokenizer.json"),
        rows: &input,
        out: &out,
    })
    .unwrap_err();
    assert!(err.contains("serve path's window"), "{err}");
    assert!(!out.exists() && !dir.join("out.partial").exists());
    // A registration with no eval window gives the eval pre-pass nothing to cut at.
    let reg = dir.join("reg.json");
    std::fs::write(
        &reg,
        json!({"window": {"train": {"tokens": 2048}}}).to_string(),
    )
    .unwrap();
    let err = run_rows(&RowsInputs {
        registration: &reg,
        path: WindowPath::Eval,
        tokenizer: &fx.join("tokenizer.json"),
        rows: &input,
        out: &out,
    })
    .unwrap_err();
    assert!(err.contains("window.eval.tokens"), "{err}");
    assert!(!out.exists());
    std::fs::remove_dir_all(&dir).unwrap();
    // The server cuts at the serve (or eval) window only.
    let req = request(&wire(&words(50), &one_slot()));
    let err = served_ids(
        &tok,
        &req,
        &RenderCaps::default(),
        &window(WindowPath::Train),
    )
    .unwrap_err();
    assert!(err.contains("train path's window"), "{err}");
}

/// The same parity on the real tokenizer: `QD_WINDOW_TOKENIZER=<snapshot>/tokenizer.json cargo
/// test -p qd-metal --test window_parity -- --ignored`. Synthetic postings only.
#[test]
#[ignore = "needs the Qwen3.5 tokenizer.json named by QD_WINDOW_TOKENIZER"]
fn snapshot_window_parity_real_tokenizer() {
    let path = std::env::var_os("QD_WINDOW_TOKENIZER").expect("QD_WINDOW_TOKENIZER is not set");
    let tok = QwenTokenizer::load(Path::new(&path)).unwrap();
    let caps = RenderCaps::default();
    let base = "Senior data engineer, platform team. You will build pipelines in Rust and Go; \
                own <tool_call> parsing, on-call rotation, and mentoring.\n\n";
    let cases: [(WindowPath, &[(usize, &str)]); 2] = [
        (
            WindowPath::Train,
            &[
                (1, ""),
                (60, ""),
                (61, ""),
                (90, "\n"),
                (90, "   "),
                (90, "\t"),
            ],
        ),
        (
            WindowPath::Serve,
            &[
                (1, ""),
                (100, ""),
                (110, ""),
                (150, "\n"),
                (150, "   "),
                (150, "\t"),
            ],
        ),
    ];
    for (wpath, reps_tails) in cases {
        let w = window(wpath);
        for &(reps, tail) in reps_tails {
            let ctx = format!("{}{tail}", base.repeat(reps));
            let req = request(&wire(&ctx, &two_slots()));
            let fit = fit_request(&req, &caps, &w, &tok).unwrap();
            let served = served_encoding(&tok, &fit.request, &caps).unwrap();
            assert_eq!(
                fit.slot_ids, served,
                "{wpath:?} {reps}{tail:?}: not the served ids"
            );
            if wpath == WindowPath::Serve {
                let (_, s) = served_ids(&tok, &req, &caps, &w).unwrap();
                assert_eq!(s, served, "{reps}{tail:?}");
            }
            for ids in &served {
                assert!(ids.len() <= w.prompt_budget(), "{wpath:?} {reps}{tail:?}");
            }
            if fit.truncated {
                assert!(
                    fit.kept_tokens + 64 >= w.prompt_budget(),
                    "{wpath:?} {reps}: cut too far"
                );
                let full = render(&req, &caps).unwrap();
                for (p, ids) in full.prompts().iter().zip(&served) {
                    assert_eq!(tok.encode_untrusted(p).unwrap().last(), ids.last());
                }
            }
            println!(
                "{} reps {reps} tail {tail:?}: truncated {} full {} kept {} cut {}",
                wpath.key(),
                fit.truncated,
                fit.full_tokens,
                fit.kept_tokens,
                fit.tokens_cut
            );
        }
    }
}
