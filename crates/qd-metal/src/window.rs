//! The context window on the Mac side: the shard pre-pass (`qd-window-rows`) and the ids a
//! served request is prefilled with. Both go through [`qd_runtime::window::fit_request`] with
//! [`QwenTokenizer`] as the measure, so a training row and a served request of the same posting
//! are cut at the same place and encode to the same ids.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use qd_runtime::render::{RenderCaps, render};
use qd_runtime::schema::DecisionRequest;
use qd_runtime::window::{Fit, Window, WindowPath, fit_request, ids_sha256};
use serde_json::{Map, Value, json};

use crate::backend::{PrefixBoundary, continuation_ids};
use crate::tokenizer::QwenTokenizer;

/// The eval/serve window a registration fixes (`window.eval.tokens`, which
/// [`Window::from_registration`] refuses unless it equals `window.serve.tokens`): the one reader the
/// letter-logits harness (`--window-registration`) and the D3 gate (its registration) take their
/// scoring window from, so neither carries a number of its own (ruling R8).
pub fn scoring_window(registration: &Value) -> Result<Window, String> {
    Window::from_registration(registration, WindowPath::Eval).map_err(|e| e.to_string())
}

/// [`scoring_window`] over a registration file (at most 16 MiB).
pub fn scoring_window_file(registration: &Path) -> Result<Window, String> {
    Window::from_registration_file(registration, WindowPath::Eval).map_err(|e| e.to_string())
}

/// The pre-pass output's format name, in its `summary.json` (owned by the score door, which reads it).
pub const ROWS_FORMAT: &str = qd_train::score_door::PREPASS_FORMAT;

/// Bounds on what the pre-pass reads.
const MAX_ROWS_BYTES: u64 = 4 << 30;
const MAX_LINE_BYTES: usize = 64 << 20;

/// The ids `qd serve` would prefill and decode for `request` under `window` (the registration's
/// eval or serve window; a train window is refused), one list per slot:
/// the runtime's cut ([`fit_request`] with the backend's encoder), then the prefix encoded as the
/// worker's prefill encodes it and each slot's continuation as its decode does
/// (`backend::continuation_ids`, crate-private). It runs no model, so a test can compare it with a training row.
pub fn served_ids(
    tok: &QwenTokenizer,
    request: &DecisionRequest,
    caps: &RenderCaps,
    window: &Window,
) -> Result<(Fit, Vec<Vec<u32>>), String> {
    window
        .require(&[WindowPath::Serve, WindowPath::Eval])
        .map_err(|e| e.to_string())?;
    let fit = fit_request(request, caps, window, tok).map_err(|e| e.to_string())?;
    let ids = served_encoding(tok, &fit.request, caps)?;
    Ok((fit, ids))
}

/// The ids the Metal worker prefills and decodes for `request` as it stands, one list per slot:
/// the prefix encoded as `Worker::prefill` encodes it and each slot's continuation as its decode
/// does (`backend::continuation_ids`, crate-private). No cut is made here; [`served_ids`] cuts first. A training row
/// already cut to the train window is checked against this: its ids must be what the server's
/// encoding makes of the same text.
pub fn served_encoding(
    tok: &QwenTokenizer,
    request: &DecisionRequest,
    caps: &RenderCaps,
) -> Result<Vec<Vec<u32>>, String> {
    let rendered = render(request, caps).map_err(|e| e.to_string())?;
    let (prefix_ids, offsets) = tok
        .encode_untrusted_with_offsets(&rendered.prefix)
        .map_err(|e| e.to_string())?;
    let boundary = PrefixBoundary::compute(tok, &rendered.prefix, &prefix_ids, &offsets)
        .map_err(|e| e.to_string())?;
    let state_tokens = u32::try_from(prefix_ids.len()).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(rendered.slots.len());
    for slot in &rendered.slots {
        let cont = continuation_ids(
            tok,
            0,
            state_tokens,
            &rendered.prefix,
            &prefix_ids,
            boundary,
            &slot.suffix,
            &slot.name,
            usize::MAX,
        )
        .map_err(|e| e.to_string())?;
        let mut ids = Vec::with_capacity(prefix_ids.len() + cont.len());
        ids.extend_from_slice(&prefix_ids);
        ids.extend_from_slice(&cont);
        out.push(ids);
    }
    Ok(out)
}

/// What one pre-pass run reads.
pub struct RowsInputs<'a> {
    pub registration: &'a Path,
    /// Which of the registration's windows: `train` for training rows, `eval` for val and
    /// held-out rows. `serve` is refused: no rows file is served.
    pub path: WindowPath,
    pub tokenizer: &'a Path,
    pub rows: &'a Path,
    pub out: &'a Path,
}

/// The run's counts, also written as `summary.json`: what the ledger row records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowsSummary {
    pub window_tokens: usize,
    pub rows: usize,
    pub truncated_rows: usize,
    pub tokens_cut_total: usize,
    pub max_kept_tokens: usize,
    pub summary: Value,
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(qd_runtime::hex(&qd_runtime::sha256(&bytes)))
}

/// `qd-window-rows`: fit every row of a JSONL file to the registration's window.
///
/// Each input line is a JSON object with a string `row_id` and a wire `request` (the shape
/// `python/qd_data/rows.py` writes). Three files land in `out` (which must not exist; it is
/// written as `out.partial` and renamed only when every row fitted):
///
/// * `rows.jsonl`: every line, in order, with `request.context_b64` / `context_len` replaced
///   by the cut context where a cut was made. Nothing else in a line changes.
/// * `window.jsonl`: per row, `truncated`, `tokens_cut`, `full_tokens`, `kept_tokens` and,
///   per slot, the prompt ids, their count and their sha256. The shard writer consumes these ids
///   (or asserts its own tokenization matches them) rather than cutting a second time.
/// * `summary.json`: the counts and hashes for the ledger row.
///
/// No row is dropped: a row that cannot fit fails the whole run, naming its line and row id.
pub fn run_rows(inp: &RowsInputs<'_>) -> Result<RowsSummary, String> {
    let window =
        Window::from_registration_file(inp.registration, inp.path).map_err(|e| e.to_string())?;
    window
        .require(&[WindowPath::Train, WindowPath::Eval])
        .map_err(|e| e.to_string())?;
    let tok = QwenTokenizer::load(inp.tokenizer).map_err(|e| e.to_string())?;
    if inp.out.exists() {
        return Err(format!(
            "{} exists: a pre-pass writes once",
            inp.out.display()
        ));
    }
    let partial = PathBuf::from(format!("{}.partial", inp.out.display()));
    if partial.exists() {
        return Err(format!(
            "{} exists from an interrupted run; look at it first",
            partial.display()
        ));
    }
    let size = std::fs::metadata(inp.rows)
        .map_err(|e| format!("{}: {e}", inp.rows.display()))?
        .len();
    if size > MAX_ROWS_BYTES {
        return Err(format!(
            "{} is {size} bytes, over the {MAX_ROWS_BYTES} bound",
            inp.rows.display()
        ));
    }
    std::fs::create_dir_all(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    let result = write_rows(&tok, &window, inp, &partial);
    match result {
        Ok(mut summary) => {
            std::fs::rename(&partial, inp.out)
                .map_err(|e| format!("{}: {e}", inp.out.display()))?;
            summary.summary["out"] = json!(inp.out.display().to_string());
            Ok(summary)
        }
        Err(e) => {
            let _kept = std::fs::remove_dir_all(&partial);
            Err(e)
        }
    }
}

fn write_rows(
    tok: &QwenTokenizer,
    window: &Window,
    inp: &RowsInputs<'_>,
    dir: &Path,
) -> Result<RowsSummary, String> {
    let caps = RenderCaps::default();
    let input =
        std::fs::File::open(inp.rows).map_err(|e| format!("{}: {e}", inp.rows.display()))?;
    let open = |name: &str| -> Result<std::io::BufWriter<std::fs::File>, String> {
        std::fs::File::create(dir.join(name))
            .map(std::io::BufWriter::new)
            .map_err(|e| format!("{name}: {e}"))
    };
    let mut rows_out = open("rows.jsonl")?;
    let mut window_out = open("window.jsonl")?;
    let (mut rows, mut truncated_rows, mut tokens_cut_total, mut max_kept) = (0, 0, 0, 0);
    for (n, line) in std::io::BufReader::new(input).lines().enumerate() {
        let at = n + 1;
        let line = line.map_err(|e| format!("line {at}: {e}"))?;
        if line.len() > MAX_LINE_BYTES {
            return Err(format!(
                "line {at} is over the {MAX_LINE_BYTES}-byte line bound"
            ));
        }
        let mut obj: Map<String, Value> = serde_json::from_str(&line)
            .map_err(|e| format!("line {at}: not a JSON object: {e}"))?;
        let row_id = obj
            .get("row_id")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| format!("line {at}: no row_id"))?
            .to_owned();
        let wire = obj
            .get_mut("request")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| format!("line {at} ({row_id}): no request object"))?;
        let request = qd_runtime::wire::validate(wire)
            .map_err(|r| format!("line {at} ({row_id}): request refused: {}", r.kind()))?;
        let fit = fit_request(&request, &caps, window, tok)
            .map_err(|e| format!("line {at} ({row_id}): {e}"))?;
        if fit.truncated {
            let cut = fit.request.context.as_bytes();
            wire.insert("context_b64".into(), json!(qd_runtime::b64::encode(cut)));
            wire.insert("context_len".into(), json!(cut.len()));
            truncated_rows += 1;
        }
        tokens_cut_total += fit.tokens_cut;
        max_kept = max_kept.max(fit.kept_tokens);
        let slots: Vec<Value> = fit
            .request
            .slots
            .iter()
            .zip(&fit.slot_ids)
            .map(|(spec, ids)| {
                json!({"slot": spec.name(), "tokens": ids.len(), "ids_sha256": ids_sha256(ids),
                       "ids": ids})
            })
            .collect();
        let record = json!({"row_id": row_id, "truncated": fit.truncated,
            "tokens_cut": fit.tokens_cut, "full_tokens": fit.full_tokens,
            "kept_tokens": fit.kept_tokens, "slots": slots});
        writeln!(rows_out, "{}", Value::Object(obj)).map_err(|e| format!("rows.jsonl: {e}"))?;
        writeln!(window_out, "{record}").map_err(|e| format!("window.jsonl: {e}"))?;
        rows += 1;
    }
    rows_out.flush().map_err(|e| format!("rows.jsonl: {e}"))?;
    window_out
        .flush()
        .map_err(|e| format!("window.jsonl: {e}"))?;
    drop(rows_out);
    drop(window_out);
    let summary = json!({
        "format": ROWS_FORMAT,
        "window_path": window.path().key(),
        "window_tokens": window.tokens(),
        "registration_sha256": sha256_file(inp.registration)?,
        "tokenizer_sha256": tok.hash(),
        "rows_in_sha256": sha256_file(inp.rows)?,
        "rows_out_sha256": sha256_file(&dir.join("rows.jsonl"))?,
        "window_jsonl_sha256": sha256_file(&dir.join("window.jsonl"))?,
        "rows": rows,
        "truncated_rows": truncated_rows,
        "tokens_cut_total": tokens_cut_total,
        "max_kept_tokens": max_kept,
        "note": "counts and sha256 only; rows.jsonl and window.jsonl hold row content and stay on the Mac",
    });
    std::fs::write(dir.join("summary.json"), format!("{summary:#}\n"))
        .map_err(|e| format!("summary.json: {e}"))?;
    Ok(RowsSummary {
        window_tokens: window.tokens(),
        rows,
        truncated_rows,
        tokens_cut_total,
        max_kept_tokens: max_kept,
        summary,
    })
}
