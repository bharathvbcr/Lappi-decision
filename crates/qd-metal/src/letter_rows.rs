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
//!   The format (writer, [`read_arm`], [`LetterRow`], [`check_window`]) is owned by
//!   `qd_train::letter_logits` and re-exported here, so a scorer off the Mac writes the same bytes.
//! * [`bf16_state_logits`]: the torch scorer's readout (the final-norm state rounded to bf16,
//!   dotted with the bf16 embedding rows in f32), reported beside the served one.
//! * [`read_arm`] and [`compare_arms`]: two arms' letter logits read back (this module's layout or
//!   the torch scorer's `qd-quick2-letter-logits.v1`) and how far apart they are, per slot; the
//!   definitions are on [`ParityStats`]. Two arms whose indexes name different rows files are
//!   not compared.
//! * [`read_gold`]: a gate rows file's labels, for the D3 quantisation gate's ECE only
//!   (`crate::quant_gate`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

use qd_runtime::window::{Window, WindowPath};
use serde_json::{Map, Value, json};

// The letter-logits format (the arm writer and reader, their row type and constants, and the
// window bound a scored row is held to) lives in `qd_train::letter_logits`, which a scorer on the
// training host can build against; it is re-exported here under the paths every caller used.
pub use qd_train::letter_logits::{
    Arm, D17_LOGITS_FORMAT, D17_READOUT_ID, D17_WIDTH, LOGITS_FORMAT, LetterRow, MAX_INDEX_BYTES,
    MAX_OPTIONS, MAX_ROW_TOKENS, MAX_ROWS, READOUT_LETTERS, READOUT_LETTERS_BF16STATE,
    TORCH_LOGITS_FORMAT, arm_meta, check_window, read_arm, write_arm, write_d17_arm,
};
use qd_train::letter_logits::{check_name, write_new};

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
