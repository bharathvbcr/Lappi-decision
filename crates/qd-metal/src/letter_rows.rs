//! The rows the letter-logits harness (`qd-metal-letter-logits`) reads and the files it writes.
//!
//! The harness puts qd-metal's served letter readout beside the torch scorer's on the same token
//! ids, so a probe can count where the two backends' decisions differ. This module is the CPU half:
//!
//! * [`read_rows`]: `qd-quick2-eval-rows.v1` rows (`{i, slot, ids, k, letters}`) and the quick2 gate
//!   rows (the same plus `source` and `label`), verified against a pinned sha256. The rows'
//!   own token ids are used; nothing is re-tokenized. A gate row's label is checked to be an integer
//!   and then dropped: [`LetterRow`] has no field for it, so no caller can read one.
//!   The bounds are `tools/job_lora_run.py`'s (`MAX_ROWS`, `MAX_ROW_TOKENS`, `MAX_OPTIONS`), so a row the
//!   torch scorer admits is a row this reader admits. One difference: serde_json keeps the last of
//!   two equal keys in an object, where the Python reader refuses the line.
//! * [`check_out_dir`]: rows read from under a held-out path segment are written under one too
//!   (`qd_prep::heldout::check_held_out_path`, the one owner of that check), so every training
//!   producer refuses the output (CLAUDE.md rule 3).
//! * [`write_arm`]: `<arm>.logits.f32` (little-endian f32, `[n, kmax]`, `-inf` past a row's k, the layout
//!   `tools/job_lora_run.py`'s `forward_rows` writes) and `<arm>.index.json`. Neither is ever overwritten.
//! * [`bf16_state_logits`]: the torch scorer's readout (the final-norm state rounded to bf16,
//!   dotted with the bf16 embedding rows in f32), reported beside the served one.
//! * [`read_arm`] and [`compare_arms`]: two arms' letter logits read back (this module's layout or
//!   the torch scorer's `qd-quick2-letter-logits.v1`) and how far apart they are, per slot; the
//!   definitions are on [`ParityStats`]. Two arms whose indexes name different rows files are
//!   not compared.
//! * [`read_gold`]: a gate rows file's labels, for the D3 quantisation gate's ECE only
//!   (`crate::quant_gate`).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Component, Path};

use qd_runtime::window::{Window, WindowPath};
use serde_json::{Map, Value, json};

/// The format of `<arm>.index.json`.
pub const LOGITS_FORMAT: &str = "qd-metal-letter-logits.v1";
/// The format of a D17 arm's index ([`write_d17_arm`]): every row holds all 17 readout logits,
/// the 16 option letters A..P then noul (`row_letters`), whatever the row's own option count
/// (kept as `options`). It compares only with another D17 arm.
pub const D17_LOGITS_FORMAT: &str = "qd-metal-d17-logits.v1";
/// The D17 readout's width: A..P and noul.
pub const D17_WIDTH: usize = 17;
/// The keys only a D17 index carries; extra metadata may not set them either.
const D17_LAYOUT_KEYS: [&str; 3] = ["options", "row_letters", "readout_id"];
/// The `readout_id` a D17 index carries: the 17-row readout `embed[answer ids] + D17`, all 17
/// scored per row (lane I's quant gate reads an arm's readout from this key).
pub const D17_READOUT_ID: &str = "d17";
/// `tools/job_lora_run.py` `MAX_ROWS`.
pub const MAX_ROWS: usize = 1_000_000;
/// `tools/job_lora_run.py` `MAX_ROW_TOKENS`.
pub const MAX_ROW_TOKENS: usize = 4096;
/// The `readout_id` of the served letter readout (`Model::score` over the row's k letters).
pub const READOUT_LETTERS: &str = "letters";
/// The `readout_id` of the descriptive bf16-state readout (the torch scorer's rounding).
pub const READOUT_LETTERS_BF16STATE: &str = "letters-bf16state";
/// `tools/job_lora_run.py` `MAX_OPTIONS`.
pub const MAX_OPTIONS: usize = 16;
/// A rows file larger than this is refused before it is parsed.
pub const MAX_ROWS_BYTES: u64 = 1 << 30;
/// `tools/job_lora_run.py` `SLOTS`.
pub const SLOTS: [&str; 4] = [
    "career.jd_role_fit",
    "career.jd_sponsorship",
    "career.jd_work_mode",
    "career.jd_seniority",
];
/// `tools/job_lora_run.py` `SOURCES`.
const SOURCES: [&str; 2] = ["real", "synthetic"];
const REQUIRED: [&str; 5] = ["i", "slot", "ids", "k", "letters"];
/// Gate rows carry both of these; eval rows carry neither.
const GATE_ONLY: [&str; 2] = ["source", "label"];
/// The keys `write_arm` owns in the index; extra metadata may not set them.
const LAYOUT_KEYS: [&str; 9] = [
    "format",
    "set",
    "arm",
    "n",
    "kmax",
    "k",
    "slots",
    "ordinals",
    "logits_sha256",
];

/// One row: its ordinal, slot, token ids and the token ids of its k option letters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LetterRow {
    pub i: usize,
    pub slot: String,
    pub ids: Vec<u32>,
    pub k: usize,
    pub letters: Vec<u32>,
}

fn u32_list(v: &Value, what: &str, at: &str) -> Result<Vec<u32>, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{at}: {what} is not a list"))?;
    arr.iter()
        .map(|x| {
            x.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| format!("{at}: {what} holds {x}, not a u32"))
        })
        .collect()
}

fn parse_row(line: &[u8], ordinal: usize) -> Result<LetterRow, String> {
    parse_row_label(line, ordinal).map(|(row, _)| row)
}

/// A row and, for a gate row, its label (validated as a non-negative integer).
fn parse_row_label(line: &[u8], ordinal: usize) -> Result<(LetterRow, Option<u64>), String> {
    let at = format!("rows line {}", ordinal + 1);
    let v: Value = serde_json::from_slice(line).map_err(|e| format!("{at}: not JSON: {e}"))?;
    let obj = v
        .as_object()
        .ok_or_else(|| format!("{at}: not a JSON object"))?;
    let keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    let required: BTreeSet<&str> = REQUIRED.into_iter().collect();
    let gate: BTreeSet<&str> = required.iter().copied().chain(GATE_ONLY).collect();
    if keys != required && keys != gate {
        return Err(format!(
            "{at}: keys are {keys:?}, not {required:?} (an eval row) or {gate:?} (a gate row)"
        ));
    }
    if keys == gate {
        let source = obj["source"].as_str().unwrap_or_default();
        if !SOURCES.contains(&source) {
            return Err(format!(
                "{at}: source {} is not one of {SOURCES:?}",
                obj["source"]
            ));
        }
        if obj["label"].as_u64().is_none() {
            return Err(format!("{at}: label is not a non-negative integer"));
        }
    }
    let label = obj.get("label").and_then(Value::as_u64);
    if obj["i"].as_u64() != Some(ordinal as u64) {
        return Err(format!("{at}: i is {}, the ordinal is {ordinal}", obj["i"]));
    }
    let slot = obj["slot"].as_str().unwrap_or_default();
    if !SLOTS.contains(&slot) {
        return Err(format!(
            "{at}: slot {} is not one of {SLOTS:?}",
            obj["slot"]
        ));
    }
    let ids = u32_list(&obj["ids"], "ids", &at)?;
    if ids.is_empty() || ids.len() > MAX_ROW_TOKENS {
        return Err(format!(
            "{at}: {} ids, outside 1..={MAX_ROW_TOKENS}",
            ids.len()
        ));
    }
    let letters = u32_list(&obj["letters"], "letters", &at)?;
    let k = obj["k"]
        .as_u64()
        .and_then(|k| usize::try_from(k).ok())
        .filter(|k| (2..=MAX_OPTIONS).contains(k))
        .ok_or_else(|| format!("{at}: k is {}, outside 2..={MAX_OPTIONS}", obj["k"]))?;
    if letters.len() != k {
        return Err(format!("{at}: k is {k} with {} letters", letters.len()));
    }
    if letters.iter().collect::<BTreeSet<_>>().len() != k {
        return Err(format!("{at}: the option letters are not distinct"));
    }
    Ok((
        LetterRow {
            i: ordinal,
            slot: slot.to_owned(),
            ids,
            k,
            letters,
        },
        label,
    ))
}

/// Every row of a JSONL file's bytes, in order. A blank line, an empty file and more than
/// [`MAX_ROWS`] rows are refused.
pub fn parse_rows(bytes: &[u8]) -> Result<Vec<LetterRow>, String> {
    let body = bytes.strip_suffix(b"\n").unwrap_or(bytes);
    if body.is_empty() {
        return Err("the rows file holds no rows".into());
    }
    let mut rows = Vec::new();
    for (n, line) in body.split(|&b| b == b'\n').enumerate() {
        if n >= MAX_ROWS {
            return Err(format!("the rows file holds more than {MAX_ROWS} rows"));
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            return Err(format!("rows line {} is blank", n + 1));
        }
        rows.push(parse_row(line, n)?);
    }
    Ok(rows)
}

/// A gate row's gold answer: its ordinal, slot, option count and label. Only the D3 quantisation
/// gate (`quant_gate`) reads these, to score ECE; the letter-logits harness reads [`LetterRow`],
/// which has no label, so a scorer still never sees one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoldRow {
    pub i: usize,
    pub slot: String,
    pub k: usize,
    pub label: usize,
}

/// The gold rows of a gate rows file (the eval row keys plus `source` and `label`), refused
/// unless the file hashes to `expect_sha256`, and refused when any row has no label (an eval
/// rows file is not gold). The bounds and checks are [`read_rows`]'.
pub fn read_gold(path: &Path, expect_sha256: &str) -> Result<Vec<GoldRow>, String> {
    let bytes = read_pinned(path, expect_sha256)?;
    let body = bytes.strip_suffix(b"\n").unwrap_or(&bytes);
    if body.is_empty() {
        return Err("the gold rows file holds no rows".into());
    }
    let mut gold = Vec::new();
    for (n, line) in body.split(|&b| b == b'\n').enumerate() {
        if n >= MAX_ROWS {
            return Err(format!("the rows file holds more than {MAX_ROWS} rows"));
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            return Err(format!("rows line {} is blank", n + 1));
        }
        let (row, label) = parse_row_label(line, n)?;
        let label = label
            .and_then(|l| usize::try_from(l).ok())
            .ok_or_else(|| format!("rows line {}: no label (an eval row is not gold)", n + 1))?;
        gold.push(GoldRow {
            i: row.i,
            slot: row.slot,
            k: row.k,
            label,
        });
    }
    Ok(gold)
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The rows of `path`, refused unless the file hashes to `expect_sha256`.
pub fn read_rows(path: &Path, expect_sha256: &str) -> Result<Vec<LetterRow>, String> {
    parse_rows(&read_pinned(path, expect_sha256)?)
}

fn read_pinned(path: &Path, expect_sha256: &str) -> Result<Vec<u8>, String> {
    if !is_sha256(expect_sha256) {
        return Err(format!(
            "the rows pin {expect_sha256:?} is not a lowercase sha256"
        ));
    }
    let bytes = qd_prep::files::read_bounded(path, MAX_ROWS_BYTES, "the rows file")?;
    let got = qd_runtime::hex(&qd_runtime::sha256(&bytes));
    if got != expect_sha256 {
        return Err(format!(
            "{}: sha256 is {got}, not the pinned {expect_sha256}",
            path.display()
        ));
    }
    Ok(bytes)
}

/// Refuse an output directory that a training producer could open when the rows came from a
/// held-out path: then the output must sit under a held-out segment too. No output may hold '..'.
pub fn check_out_dir(rows: &Path, out: &Path) -> Result<(), String> {
    if out.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "{}: an output path with a '..' segment",
            out.display()
        ));
    }
    if qd_prep::heldout::check_held_out_path(rows).is_ok() {
        qd_prep::heldout::check_held_out_path(out).map_err(|e| {
            format!("the rows sit under a held-out segment, the output does not: {e}")
        })?;
    }
    Ok(())
}

fn check_name(what: &str, name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && name.len() <= 32
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if ok {
        Ok(())
    } else {
        Err(format!("{what} {name:?} is not 1-32 of [A-Za-z0-9_-]"))
    }
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| {
            format!(
                "{}: {e} (an existing output is never overwritten)",
                path.display()
            )
        })?;
    f.write_all(bytes)
        .and_then(|()| f.sync_all())
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Refuse a row the registration's cut could not have produced (ruling R8): lane T's
/// [`qd_runtime::window::fit_request`] keeps at most [`Window::prompt_budget`] prompt tokens, the
/// window less the answer token, so a row longer than that was not fitted to this window by the
/// registered cut. Rows are cut before they reach a scorer, never here. `window` must be the
/// registration's eval (or serve) window, at most [`MAX_ROW_TOKENS`].
pub fn check_window(rows: &[LetterRow], window: &Window) -> Result<(), String> {
    window
        .require(&[WindowPath::Eval, WindowPath::Serve])
        .map_err(|e| e.to_string())?;
    let tokens = window.tokens();
    if tokens > MAX_ROW_TOKENS {
        return Err(format!("window {tokens} is outside 1..={MAX_ROW_TOKENS}"));
    }
    let budget = window.prompt_budget();
    match rows.iter().find(|r| r.ids.len() > budget) {
        Some(r) => Err(format!(
            "row {} holds {} ids, over the window of {tokens} tokens less the answer token \
             ({budget} prompt tokens, Window::prompt_budget): the registration's cut could not \
             have produced it; rows are cut to the window before they reach a scorer, never here",
            r.i,
            r.ids.len()
        )),
        None => Ok(()),
    }
}

/// One scored row's place in the eval export: its ordinal, the export's `row_id` and its family.
/// The references are joined to the logits through this after scoring, never before.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrepassRowRef {
    pub i: usize,
    pub row_id: String,
    pub slot: String,
}

/// The rows an eval pre-pass serves the harness, and where each came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrepassRows {
    pub rows: Vec<LetterRow>,
    pub refs: Vec<PrepassRowRef>,
    /// sha256 of the pre-pass's `summary.json`, which pins its `rows.jsonl` and `window.jsonl`.
    pub summary_sha256: String,
}

const MAX_SUMMARY_BYTES: u64 = 1 << 20;

/// Registration 1's scorer input (ruling R8: the ids scored are the ids served), read from an eval
/// pre-pass (`qd-window-rows --path eval` over a `qd-heads r1-eval-export`) and nothing else:
///
/// * `summary.json` must hash to `summary_sha256`; the pre-pass is then cross-checked by
///   `qd_prep::window_shards::check_eval_prepass` (lane S's reader, through its family list
///   `REGISTRATION_1_FAMILIES`): `rows.jsonl` and `window.jsonl` list the same rows in the same
///   order, every slot's ids hash to their recorded `ids_sha256`, k is the request's option
///   count in 2..=16, the family is one of the four, no row carries a label or a loss weight;
/// * the pre-pass was fitted to `window` (the registration's eval window) and read exactly the
///   export's `rows.jsonl` (its manifest's pin and the summary's `rows_in_sha256`), and the
///   export lists the same row ids in the same order;
/// * the letters are the first k of the 17 answer ids `qd_train::answer_ids` reads from
///   `tokenizer`, which must be the tokenizer the pre-pass encoded with (its sha256);
/// * every row is within [`check_window`].
///
/// The ids are window.jsonl's, unchanged: nothing is re-tokenised or re-cut here.
pub fn read_prepass_rows(
    prepass: &Path,
    summary_sha256: &str,
    export: &Path,
    tokenizer: &Path,
    window: &Window,
) -> Result<PrepassRows, String> {
    if !is_sha256(summary_sha256) {
        return Err(format!(
            "the pre-pass pin {summary_sha256:?} is not a lowercase sha256"
        ));
    }
    let summary_path = prepass.join("summary.json");
    let summary = qd_prep::files::read_bounded(&summary_path, MAX_SUMMARY_BYTES, "summary.json")?;
    let got = qd_runtime::hex(&qd_runtime::sha256(&summary));
    if got != summary_sha256 {
        return Err(format!(
            "{}: sha256 is {got}, not the pinned {summary_sha256}",
            summary_path.display()
        ));
    }
    let checked = qd_prep::window_shards::check_eval_prepass(
        prepass,
        &qd_prep::window_shards::REGISTRATION_1_FAMILIES,
    )?;
    window
        .require(&[WindowPath::Eval, WindowPath::Serve])
        .map_err(|e| e.to_string())?;
    if checked.window.tokens != window.tokens() as u64 {
        return Err(format!(
            "the pre-pass was fitted to a window of {} tokens, the registration's eval window is {}",
            checked.window.tokens,
            window.tokens()
        ));
    }
    check_export(export, &checked)?;
    let tok_bytes = qd_prep::files::read_bounded(
        tokenizer,
        qd_train::answer_ids::MAX_TOKENIZER_BYTES,
        "the tokenizer",
    )?;
    let tok_sha = qd_runtime::hex(&qd_runtime::sha256(&tok_bytes));
    if tok_sha != checked.tokenizer_sha256 {
        return Err(format!(
            "{}: sha256 is {tok_sha}, but the pre-pass encoded with tokenizer {}",
            tokenizer.display(),
            checked.tokenizer_sha256
        ));
    }
    let text = std::str::from_utf8(&tok_bytes)
        .map_err(|e| format!("{}: not UTF-8: {e}", tokenizer.display()))?;
    let answer_ids = qd_train::answer_ids::answer_ids_from_tokenizer_json(text)
        .map_err(|e| format!("{}: {e}", tokenizer.display()))?;
    let mut rows = Vec::with_capacity(checked.rows.len());
    let mut refs = Vec::with_capacity(checked.rows.len());
    for (i, r) in checked.rows.into_iter().enumerate() {
        let k = usize::try_from(r.k).map_err(|e| e.to_string())?;
        if !(2..=MAX_OPTIONS).contains(&k) {
            return Err(format!(
                "row {i} ({}): k {k} is outside 2..={MAX_OPTIONS}",
                r.row_id
            ));
        }
        if r.prompt_ids.is_empty() {
            return Err(format!("row {i} ({}): no prompt ids", r.row_id));
        }
        rows.push(LetterRow {
            i,
            slot: r.family.clone(),
            ids: r.prompt_ids,
            k,
            letters: answer_ids[..k].to_vec(),
        });
        refs.push(PrepassRowRef {
            i,
            row_id: r.row_id,
            slot: r.family,
        });
    }
    check_window(&rows, window)?;
    Ok(PrepassRows {
        rows,
        refs,
        summary_sha256: got,
    })
}

/// The eval export the pre-pass read: its manifest pins one `rows.jsonl`, which hashes to that pin
/// and to the summary's `rows_in_sha256`, and lists the pre-pass's row ids in the same order,
/// each with the manifest's split.
fn check_export(
    export: &Path,
    checked: &qd_prep::window_shards::CheckedEvalPrepass,
) -> Result<(), String> {
    let manifest_path = export.join("manifest.json");
    let manifest: Value = serde_json::from_slice(&qd_prep::files::read_bounded(
        &manifest_path,
        MAX_SUMMARY_BYTES,
        "the eval export's manifest.json",
    )?)
    .map_err(|e| format!("{}: not JSON: {e}", manifest_path.display()))?;
    let m = manifest_path.display();
    let pin = match manifest
        .get("files")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
    {
        Some([f]) if f.get("name").and_then(Value::as_str) == Some("rows.jsonl") => f
            .get("sha256")
            .and_then(Value::as_str)
            .filter(|s| is_sha256(s))
            .ok_or_else(|| format!("{m}: rows.jsonl's sha256 is not a lowercase sha256"))?,
        _ => return Err(format!("{m}: files is not exactly one rows.jsonl entry")),
    };
    let split = manifest
        .get("split")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{m}: no split"))?;
    let rows_path = export.join("rows.jsonl");
    let bytes = qd_prep::files::read_bounded(&rows_path, MAX_ROWS_BYTES, "the eval export's rows")?;
    let got = qd_runtime::hex(&qd_runtime::sha256(&bytes));
    if got != pin {
        return Err(format!(
            "{}: sha256 is {got}, not the manifest's {pin}",
            rows_path.display()
        ));
    }
    if got != checked.rows_in_sha256 {
        return Err(format!(
            "the pre-pass read rows {}, not this eval export's {got}",
            checked.rows_in_sha256
        ));
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| format!("{}: not UTF-8: {e}", rows_path.display()))?;
    let ids: Vec<String> = text
        .lines()
        .enumerate()
        .map(|(n, l)| {
            let v: Value = serde_json::from_str(l)
                .map_err(|e| format!("eval export line {}: not JSON: {e}", n + 1))?;
            if v.get("split").and_then(Value::as_str) != Some(split) {
                return Err(format!(
                    "eval export line {}: split is not the manifest's {split:?}",
                    n + 1
                ));
            }
            v.get("row_id")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("eval export line {}: no row_id", n + 1))
        })
        .collect::<Result<_, _>>()?;
    if ids.len() != checked.rows.len() {
        return Err(format!(
            "the eval export holds {} rows and the pre-pass {}: a row is missing from one of them",
            ids.len(),
            checked.rows.len()
        ));
    }
    if let Some((n, (a, b))) = ids
        .iter()
        .zip(&checked.rows)
        .enumerate()
        .find(|(_, (a, b))| **a != b.row_id)
    {
        return Err(format!(
            "eval export line {} is row {a:?} but the pre-pass's row {n} is {:?}: the two must list \
             the same rows in the same order",
            n + 1,
            b.row_id
        ));
    }
    if let Some(r) = checked.rows.iter().find(|r| r.split != split) {
        return Err(format!(
            "pre-pass row {:?} names split {:?}, the export's is {split:?}",
            r.row_id, r.split
        ));
    }
    Ok(())
}

/// Write `<out>/<arm>.row_ids.jsonl`: one `{i, row_id, slot}` line per scored row, so the logits
/// are joined to the references by `row_id` after scoring. Never overwritten.
pub fn write_row_ids(out: &Path, arm: &str, refs: &[PrepassRowRef]) -> Result<String, String> {
    check_name("arm", arm)?;
    let mut body = String::new();
    for r in refs {
        body.push_str(&json!({"i": r.i, "row_id": r.row_id, "slot": r.slot}).to_string());
        body.push('\n');
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    write_new(&out.join(format!("{arm}.row_ids.jsonl")), body.as_bytes())?;
    Ok(qd_runtime::hex(&qd_runtime::sha256(body.as_bytes())))
}

/// The index metadata of one harness arm: `common` (an object carrying the run's
/// `model_sha256` and `rows_sha256`, non-empty strings, and its `window`, a count in
/// `1..=MAX_ROW_TOKENS`) plus the arm's `readout` (prose) and `readout_id`. These are the keys
/// [`read_arm`] reads into [`Arm`] and the D3 gate checks, so a block missing one is refused here,
/// before an arm is written, rather than at the gate.
pub fn arm_meta(common: &Value, readout: &str, readout_id: &str) -> Result<Value, String> {
    let c = common
        .as_object()
        .ok_or("the common index metadata is not an object")?;
    for key in ["readout", "readout_id"] {
        if c.contains_key(key) {
            return Err(format!(
                "the common index metadata sets {key:?}, which is per arm"
            ));
        }
    }
    for key in ["model_sha256", "rows_sha256"] {
        if !c
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
        {
            return Err(format!(
                "the common index metadata carries no {key} (a non-empty string)"
            ));
        }
    }
    let window = c.get("window").and_then(Value::as_u64);
    if !window.is_some_and(|w| (1..=MAX_ROW_TOKENS as u64).contains(&w)) {
        return Err(format!(
            "the common index metadata's window is {}, not a count in 1..={MAX_ROW_TOKENS}",
            c.get("window").unwrap_or(&Value::Null)
        ));
    }
    if readout_id.is_empty() {
        return Err("an empty readout_id".into());
    }
    let mut m = c.clone();
    m.insert("readout".into(), json!(readout));
    m.insert("readout_id".into(), json!(readout_id));
    Ok(Value::Object(m))
}

/// Write one arm's `[n, kmax]` letter logits and their index under `out`; returns the logits
/// file's sha256. `extra` (an object) is merged into the index and may not set a layout key.
pub fn write_arm(
    out: &Path,
    arm: &str,
    set: &str,
    rows: &[LetterRow],
    logits: &[Vec<f32>],
    extra: &Value,
) -> Result<String, String> {
    write_logits(out, arm, set, rows, logits, extra, false)
}

/// Write one arm's D17 readout, `[n, 17]` (A..P then noul for every row), and its index
/// ([`D17_LOGITS_FORMAT`]: `k` is 17 for every row, each row's own option count is kept as
/// `options`, and `row_letters` names the column order). A row that is not 17 wide is refused.
pub fn write_d17_arm(
    out: &Path,
    arm: &str,
    set: &str,
    rows: &[LetterRow],
    logits: &[Vec<f32>],
    extra: &Value,
) -> Result<String, String> {
    write_logits(out, arm, set, rows, logits, extra, true)
}

fn write_logits(
    out: &Path,
    arm: &str,
    set: &str,
    rows: &[LetterRow],
    logits: &[Vec<f32>],
    extra: &Value,
    d17: bool,
) -> Result<String, String> {
    check_name("arm", arm)?;
    check_name("set", set)?;
    if rows.is_empty() || rows.len() != logits.len() {
        return Err(format!(
            "{} rows and {} logit rows",
            rows.len(),
            logits.len()
        ));
    }
    let extra = extra
        .as_object()
        .ok_or("the extra index metadata is not an object")?;
    let d17_keys: &[&str] = if d17 { &D17_LAYOUT_KEYS } else { &[] };
    if let Some(clash) = LAYOUT_KEYS
        .iter()
        .chain(d17_keys)
        .find(|k| extra.contains_key(**k))
    {
        return Err(format!(
            "the extra index metadata sets the layout key {clash:?}"
        ));
    }
    // The width each row is written at: its k, or all 17 readout rows.
    let width = |r: &LetterRow| if d17 { D17_WIDTH } else { r.k };
    for (r, l) in rows.iter().zip(logits) {
        if l.len() != width(r) {
            return Err(format!(
                "row {}: {} logits, not {} ({})",
                r.i,
                l.len(),
                width(r),
                if d17 {
                    "the 17 D17 rows A..P and noul"
                } else {
                    "its k"
                }
            ));
        }
        if l.iter().any(|x| !x.is_finite()) {
            return Err(format!("row {}: a non-finite letter logit {l:?}", r.i));
        }
    }
    let kmax = rows.iter().map(width).max().unwrap_or(0);
    let mut bytes = Vec::with_capacity(rows.len() * kmax * 4);
    for l in logits {
        for c in 0..kmax {
            bytes.extend_from_slice(&l.get(c).copied().unwrap_or(f32::NEG_INFINITY).to_le_bytes());
        }
    }
    let logits_path = out.join(format!("{arm}.logits.f32"));
    let index_path = out.join(format!("{arm}.index.json"));
    for p in [&logits_path, &index_path] {
        if p.exists() {
            return Err(format!(
                "{} exists; an output is never overwritten",
                p.display()
            ));
        }
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let sha = qd_runtime::hex(&qd_runtime::sha256(&bytes));
    let mut index: Map<String, Value> = extra.clone();
    let layout = json!({
        "format": if d17 { D17_LOGITS_FORMAT } else { LOGITS_FORMAT },
        "set": set,
        "arm": arm,
        "n": rows.len(),
        "kmax": kmax,
        "k": rows.iter().map(width).collect::<Vec<_>>(),
        "slots": rows.iter().map(|r| r.slot.as_str()).collect::<Vec<_>>(),
        "ordinals": rows.iter().map(|r| r.i).collect::<Vec<_>>(),
        "logits_sha256": sha,
    });
    if let Value::Object(m) = layout {
        index.extend(m);
    }
    if d17 {
        index.insert("readout_id".into(), json!(D17_READOUT_ID));
        index.insert(
            "options".into(),
            json!(rows.iter().map(|r| r.k).collect::<Vec<_>>()),
        );
        index.insert(
            "row_letters".into(),
            json!(qd_export::export::d17_row_letters()),
        );
    }
    let index_bytes = serde_json::to_vec(&Value::Object(index)).map_err(|e| e.to_string())?;
    write_new(&logits_path, &bytes)?;
    write_new(&index_path, &index_bytes)?;
    Ok(sha)
}

/// The torch scorer's letter readout: `hidden` (the final-norm state, already rounded to bf16) dotted
/// in f32 with each of `k` bf16 embedding rows (`emb_rows`, `[k, hidden]` bf16 bits).
pub fn bf16_state_logits(hidden: &[f32], emb_rows: &[u16], k: usize) -> Result<Vec<f32>, String> {
    let h = hidden.len();
    if h == 0 || k.checked_mul(h) != Some(emb_rows.len()) {
        return Err(format!(
            "{} embedding values for {k} rows of {h}",
            emb_rows.len()
        ));
    }
    Ok(emb_rows
        .chunks_exact(h)
        .map(|row| {
            row.iter()
                .zip(hidden)
                .map(|(&e, &x)| f32::from_bits(u32::from(e) << 16) * x)
                .sum()
        })
        .collect())
}

/// The torch scorer's index format (`tools/job_lora_run.py`); it shares this module's layout keys.
pub const TORCH_LOGITS_FORMAT: &str = "qd-quick2-letter-logits.v1";
/// An index file larger than this is refused before it is parsed.
pub const MAX_INDEX_BYTES: u64 = 64 << 20;

/// One arm read back: the rows' layout and each row's first k letter logits.
#[derive(Debug, Clone, PartialEq)]
pub struct Arm {
    pub format: String,
    pub k: Vec<usize>,
    pub slots: Vec<String>,
    pub ordinals: Vec<u64>,
    /// Row `j`'s first `k[j]` logits.
    pub logits: Vec<Vec<f32>>,
    /// sha256 of the logits file as read.
    pub logits_sha256: String,
    /// The pinned rows file the arm was scored on (`rows_sha256` in the index; the letter-logits
    /// harness writes it, the torch scorer's index has none).
    pub rows_sha256: Option<String>,
    /// The readout the logits come from (`readout_id` in the index: [`READOUT_LETTERS`] or
    /// [`READOUT_LETTERS_BF16STATE`] from the letter-logits harness).
    pub readout_id: Option<String>,
    /// The scored weights file's pin (`model_sha256` in the index).
    pub model_sha256: Option<String>,
    /// The token window the rows were scored at (`window` in the index; ruling R8 registers
    /// 4,096 for eval and serve). `None` for an index written before the window was recorded.
    pub window: Option<u64>,
}

fn usize_list(index: &Value, key: &str) -> Result<Vec<usize>, String> {
    index
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("the index has no {key} list"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| format!("{key}: {v} is not a count"))
        })
        .collect()
}

/// Read `index` and `logits` (little-endian f32, `[n, kmax]`). Refused: an unknown format, a
/// layout that disagrees with itself or with the file's length, a k outside `2..=kmax`, a
/// non-finite logit within a row's k, and a logits file that does not hash to `expect_sha256`.
pub fn read_arm(index: &Path, logits: &Path, expect_sha256: Option<&str>) -> Result<Arm, String> {
    let ibytes = qd_prep::files::read_bounded(index, MAX_INDEX_BYTES, "the index")?;
    let iv: Value = serde_json::from_slice(&ibytes)
        .map_err(|e| format!("{}: not JSON: {e}", index.display()))?;
    let format = iv
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let d17 = format == D17_LOGITS_FORMAT;
    if format != LOGITS_FORMAT && format != TORCH_LOGITS_FORMAT && !d17 {
        return Err(format!(
            "{}: format {format:?} is not {LOGITS_FORMAT}, {TORCH_LOGITS_FORMAT} or {D17_LOGITS_FORMAT}",
            index.display()
        ));
    }
    let n = iv
        .get("n")
        .and_then(Value::as_u64)
        .and_then(|x| usize::try_from(x).ok())
        .filter(|n| (1..=MAX_ROWS).contains(n))
        .ok_or_else(|| format!("{}: n is not 1..={MAX_ROWS}", index.display()))?;
    let kmax = iv
        .get("kmax")
        .and_then(Value::as_u64)
        .and_then(|x| usize::try_from(x).ok());
    let kmax = if d17 {
        kmax.filter(|k| *k == D17_WIDTH).ok_or_else(|| {
            format!(
                "{}: a D17 index has kmax {kmax:?}, not {D17_WIDTH}",
                index.display()
            )
        })?
    } else {
        kmax.filter(|k| (2..=MAX_OPTIONS).contains(k))
            .ok_or_else(|| format!("{}: kmax is not 2..={MAX_OPTIONS}", index.display()))?
    };
    let k = usize_list(&iv, "k")?;
    if d17 {
        if let Some(bad) = k.iter().find(|x| **x != D17_WIDTH) {
            return Err(format!(
                "{}: a D17 index has a k of {bad}; every row holds all {D17_WIDTH}",
                index.display()
            ));
        }
        let letters = iv.get("row_letters").and_then(Value::as_str);
        let want = qd_export::export::d17_row_letters();
        if letters != Some(want.as_str()) {
            return Err(format!(
                "{}: row_letters is {letters:?}, not {want:?}",
                index.display()
            ));
        }
    }
    let ordinals: Vec<u64> = usize_list(&iv, "ordinals")?
        .into_iter()
        .map(|x| x as u64)
        .collect();
    let slots: Vec<String> = iv
        .get("slots")
        .and_then(Value::as_array)
        .ok_or("the index has no slots list")?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or("a slot is not a string")
        })
        .collect::<Result<_, _>>()?;
    if k.len() != n || ordinals.len() != n || slots.len() != n {
        return Err(format!(
            "{}: n {n} but {} k, {} ordinals, {} slots",
            index.display(),
            k.len(),
            ordinals.len(),
            slots.len()
        ));
    }
    if let Some(bad) = k.iter().find(|&&x| x < 2 || x > kmax) {
        return Err(format!(
            "{}: a k of {bad} with kmax {kmax}",
            index.display()
        ));
    }
    let want = n * kmax * 4;
    let bytes = qd_prep::files::read_bounded(logits, want as u64, "the logits file")?;
    if bytes.len() != want {
        return Err(format!(
            "{}: {} bytes, not n {n} x kmax {kmax} x 4",
            logits.display(),
            bytes.len()
        ));
    }
    let logits_sha256 = qd_runtime::hex(&qd_runtime::sha256(&bytes));
    if let Some(pin) = expect_sha256
        && pin != logits_sha256
    {
        return Err(format!(
            "{}: sha256 is {logits_sha256}, not the pinned {pin}",
            logits.display()
        ));
    }
    let vals: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let mut rows = Vec::with_capacity(n);
    for (j, kj) in k.iter().enumerate() {
        let row = vals[j * kmax..j * kmax + kj].to_vec();
        if let Some(x) = row.iter().find(|x| !x.is_finite()) {
            return Err(format!(
                "{}: row {j} has a non-finite letter logit {x}",
                logits.display()
            ));
        }
        rows.push(row);
    }
    let opt_str = |key: &str| -> Result<Option<String>, String> {
        match iv.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(v) => Err(format!("{}: {key} is {v}, not a string", index.display())),
        }
    };
    Ok(Arm {
        format,
        k,
        slots,
        ordinals,
        logits: rows,
        logits_sha256,
        rows_sha256: opt_str("rows_sha256")?,
        readout_id: opt_str("readout_id")?,
        model_sha256: opt_str("model_sha256")?,
        window: match iv.get("window") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_u64().filter(|w| *w > 0).ok_or_else(|| {
                format!("{}: window is {v}, not a positive count", index.display())
            })?),
        },
    })
}

/// How one arm's letter logits differ from a reference arm's over a set of rows. Every quantity is
/// over each row's first k raw letter logits, `a` the compared arm and `b` the reference:
///
/// * `rel_l2` of a row: `||a - b||_2 / ||b||_2`; `max_rel_l2` and `mean_rel_l2` over rows,
///   `max_rel_l2_ordinal` the row ordinal where the max sits;
/// * `pooled_rel_l2`: `sqrt(sum_rows ||a - b||^2) / sqrt(sum_rows ||b||^2)`;
/// * `argmax_agree`: rows whose argmax (the first index of the largest logit) is the same in both;
/// * `max_abs_dlogp` and `mean_abs_dlogp`: `|log_softmax(a) - log_softmax(b)|` over every option of
///   every row, max and mean (the mean is over options, as `tools/lora_merge_probe.py`'s
///   `slot_reports`);
/// * `max_logprob_rel_l2`: `rel_l2` of the two log-softmax vectors, max over rows (descriptive: a
///   shift shared by every option of a row cancels in it, not in `rel_l2`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParityStats {
    pub n: usize,
    pub argmax_agree: usize,
    pub max_rel_l2: f64,
    pub max_rel_l2_ordinal: u64,
    pub mean_rel_l2: f64,
    pub pooled_rel_l2: f64,
    pub max_abs_dlogp: f64,
    pub mean_abs_dlogp: f64,
    pub max_logprob_rel_l2: f64,
}

#[derive(Debug, Default)]
struct Acc {
    n: usize,
    agree: usize,
    max_rel: f64,
    max_rel_ord: u64,
    sum_rel: f64,
    diff_sq: f64,
    ref_sq: f64,
    max_dlogp: f64,
    sum_dlogp: f64,
    options: usize,
    max_lp_rel: f64,
}

impl Acc {
    fn stats(&self) -> ParityStats {
        let div = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
        ParityStats {
            n: self.n,
            argmax_agree: self.agree,
            max_rel_l2: self.max_rel,
            max_rel_l2_ordinal: self.max_rel_ord,
            mean_rel_l2: div(self.sum_rel, self.n as f64),
            pooled_rel_l2: div(self.diff_sq.sqrt(), self.ref_sq.sqrt()),
            max_abs_dlogp: self.max_dlogp,
            mean_abs_dlogp: div(self.sum_dlogp, self.options as f64),
            max_logprob_rel_l2: self.max_lp_rel,
        }
    }
}

/// Both arms compared, overall and per slot, and the ordinals of the rows whose argmax differs.
#[derive(Debug, Clone, PartialEq)]
pub struct ParityReport {
    pub overall: ParityStats,
    pub per_slot: BTreeMap<String, ParityStats>,
    pub disagreements: Vec<u64>,
}

/// The first index of the largest value.
pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (j, x) in v.iter().enumerate().skip(1) {
        if *x > v[best] {
            best = j;
        }
    }
    best
}

/// `log_softmax` in f64 over f32 logits.
pub fn log_softmax(v: &[f32]) -> Vec<f64> {
    let top = v
        .iter()
        .fold(f64::NEG_INFINITY, |m, x| m.max(f64::from(*x)));
    let z = v
        .iter()
        .map(|x| (f64::from(*x) - top).exp())
        .sum::<f64>()
        .ln()
        + top;
    v.iter().map(|x| f64::from(*x) - z).collect()
}

fn rel_l2(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let d: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let r: f64 = b.iter().map(|y| y * y).sum();
    let rel = if r > 0.0 {
        d.sqrt() / r.sqrt()
    } else {
        d.sqrt()
    };
    (rel, d, r)
}

/// Compare `a` with `reference` row by row. Refused unless both read the same rows in the same
/// order: the same row count, ordinals, slots and k, and, when both indexes name them, the same
/// rows file and the same scoring window.
pub fn compare_arms(a: &Arm, reference: &Arm) -> Result<ParityReport, String> {
    let is_d17 = |x: &Arm| x.format == D17_LOGITS_FORMAT;
    if is_d17(a) != is_d17(reference) {
        return Err(format!(
            "the two arms are different readouts ({} against {}): a D17 arm's 17 rows compare only \
             with another D17 arm",
            a.format, reference.format
        ));
    }
    if a.k.len() != reference.k.len() {
        return Err(format!(
            "the arm holds {} rows, the reference {} rows",
            a.k.len(),
            reference.k.len()
        ));
    }
    if let (Some(x), Some(y)) = (&a.rows_sha256, &reference.rows_sha256)
        && x != y
    {
        return Err(format!(
            "the two arms were scored on different rows files ({x} and {y})"
        ));
    }
    if let (Some(x), Some(y)) = (a.window, reference.window)
        && x != y
    {
        return Err(format!(
            "the two arms were scored at different windows ({x} and {y} tokens)"
        ));
    }
    if a.ordinals != reference.ordinals {
        return Err("the two arms list different row ordinals".into());
    }
    if a.slots != reference.slots {
        return Err("the two arms list different slots".into());
    }
    if a.k != reference.k {
        return Err("the two arms list different k".into());
    }
    let mut overall = Acc::default();
    let mut per: BTreeMap<String, Acc> = BTreeMap::new();
    let mut disagreements = Vec::new();
    for j in 0..a.k.len() {
        let (x, y) = (&a.logits[j], &reference.logits[j]);
        let xf: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
        let yf: Vec<f64> = y.iter().map(|v| f64::from(*v)).collect();
        let (rel, d, r) = rel_l2(&xf, &yf);
        let (lx, ly) = (log_softmax(x), log_softmax(y));
        let (lp_rel, _, _) = rel_l2(&lx, &ly);
        let dlogp: Vec<f64> = lx.iter().zip(&ly).map(|(p, q)| (p - q).abs()).collect();
        let agree = argmax(x) == argmax(y);
        if !agree {
            disagreements.push(a.ordinals[j]);
        }
        let slot = per.entry(a.slots[j].clone()).or_default();
        for acc in [&mut overall, slot] {
            acc.n += 1;
            acc.agree += usize::from(agree);
            if rel > acc.max_rel || acc.n == 1 {
                acc.max_rel = rel;
                acc.max_rel_ord = a.ordinals[j];
            }
            acc.sum_rel += rel;
            acc.diff_sq += d;
            acc.ref_sq += r;
            acc.max_dlogp = dlogp.iter().fold(acc.max_dlogp, |m, v| m.max(*v));
            acc.sum_dlogp += dlogp.iter().sum::<f64>();
            acc.options += dlogp.len();
            acc.max_lp_rel = acc.max_lp_rel.max(lp_rel);
        }
    }
    Ok(ParityReport {
        overall: overall.stats(),
        per_slot: per
            .iter()
            .map(|(s, acc)| (s.clone(), acc.stats()))
            .collect(),
        disagreements,
    })
}

impl ParityStats {
    pub fn to_json(&self) -> Value {
        json!({
            "n": self.n,
            "argmax_agree": self.argmax_agree,
            "argmax_agreement": if self.n > 0 { self.argmax_agree as f64 / self.n as f64 } else { 0.0 },
            "max_rel_l2": self.max_rel_l2,
            "max_rel_l2_ordinal": self.max_rel_l2_ordinal,
            "mean_rel_l2": self.mean_rel_l2,
            "pooled_rel_l2": self.pooled_rel_l2,
            "max_abs_dlogp": self.max_abs_dlogp,
            "mean_abs_dlogp": self.mean_abs_dlogp,
            "max_logprob_rel_l2": self.max_logprob_rel_l2,
        })
    }
}

impl ParityReport {
    pub fn to_json(&self) -> Value {
        json!({
            "overall": self.overall.to_json(),
            "per_slot": self.per_slot.iter().map(|(s, v)| (s.clone(), v.to_json())).collect::<Map<_, _>>(),
            "argmax_disagreement_ordinals": self.disagreements,
        })
    }
}

/// Per-row latency in milliseconds: nearest-rank percentiles over the rows, plus the mean and max.
pub fn latency_summary(ms: &[f64]) -> Value {
    if ms.is_empty() {
        return json!(null);
    }
    let mut s = ms.to_vec();
    s.sort_by(f64::total_cmp);
    let rank = |p: f64| s[((p / 100.0 * s.len() as f64).ceil() as usize).clamp(1, s.len()) - 1];
    json!({
        "n": s.len(),
        "p50_ms": rank(50.0),
        "p90_ms": rank(90.0),
        "p99_ms": rank(99.0),
        "max_ms": s[s.len() - 1],
        "mean_ms": s.iter().sum::<f64>() / s.len() as f64,
    })
}
