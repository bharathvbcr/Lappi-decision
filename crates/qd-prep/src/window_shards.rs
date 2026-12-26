//! `qd-prep shards`: a shard set from lane T's context-window pre-pass, in Rust (ruling D5).
//!
//! The pre-pass (`qd-window-rows`, `qd_metal::window::run_rows`) fitted every row to the
//! registration's window with the one cut (`qd_runtime::window::fit_request`) and encoded each
//! slot's prompt as `qd serve` does (`encode_untrusted`). This module reads its three files,
//! checks them against each other, and hands the ids to the format's writer
//! (`qd_train::shard_writer`) with the gold letter's id appended. It never tokenises, renders or
//! cuts: train ids are the served ids.
//!
//! # The input
//!
//! * `rows.jsonl`: one line per row, the rows export's line as the pre-pass passed it through:
//!   `row_id`, the wire `request` (its context already cut where a cut was made), `slot` (the
//!   task family), `label` (the gold option's index in the request's order), `k` (the option
//!   count, noul not counted), `source` (`real` or `synthetic`) and `loss_weight`.
//! * `window.jsonl`: per row, in the same order, `truncated`, `tokens_cut`, `full_tokens`,
//!   `kept_tokens` and one slot entry with its prompt `ids`, their count and their sha256.
//! * `summary.json`: the window, the counts, the tokenizer's sha256 and the sha256 of the other
//!   two files.
//!
//! # Refusals
//!
//! Every one fails the whole write and nothing is written: the two files disagree on a row id or
//! the order; a row's ids do not hash to the recorded sha256 or count; the summary's counts or
//! file hashes are not what was read; a row id twice; no rows; a family outside the
//! registration's; a slot that is not a choice slot (registration 1 is choice-only); `k` not the
//! request's option count, or outside `[2, 16]`; `label >= k`; a missing or non-finite weight;
//! a sequence (prompt plus answer) over the window. The format's own refusals (the manifest door,
//! weights, buckets, contradictions, an existing out directory) are the writer's.
//!
//! # Content binding
//!
//! Each row's `content_sha256` is the sha256 of its line in `rows.jsonl`, without the newline.
//! With [`ContentBinding::PrepassRowLine`] the writer refuses a row whose manifest
//! `content_hash` is not that digest, so a manifest made by `qd-prep shards-manifest`
//! (`crate::window_manifest`) binds the set by row id and by content. A manifest written by the
//! Python pool path hashes a different body (`qd_data.manifest.row_content_hash`) and is bound by
//! row id only ([`ContentBinding::RowIdOnly`]).
//!
//! # Why the label indexes the request's order
//!
//! The pre-pass renders the first pass, whose permutation is empty (`render::SlotRender`): option
//! `i` is letter `OPTION_LETTERS[i]`, D17 row `i`. So the gold token is `answer_ids[label]`.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use qd_runtime::render::OPTION_LETTERS;
use qd_runtime::schema::SlotSpec;
use qd_runtime::window::ids_sha256;
use qd_train::held_out::DataConfig;
use qd_train::shard_writer::{WriteRequest, WriterPins, WriterSequence, write_shard_set};
use qd_train::shards::{SLOT_CHOICE, ShardHeader, WindowProvenance};
use serde_json::{Map, Value};

/// The pre-pass's format name in its `summary.json` (`qd_metal::window::ROWS_FORMAT`; owned by the
/// score door, which reads it).
pub const ROWS_FORMAT: &str = qd_train::score_door::PREPASS_FORMAT;
/// The D17 rows: sixteen option letters, then noul.
pub const ANSWER_ROWS: usize = 17;
/// Registration 1's families and each one's slot name (ruling D4: the four job-matching slots).
pub const REGISTRATION_1_FAMILIES: [(&str, &str); 4] = [
    (
        crate::synth_career::ROLE_FIT_FAMILY,
        crate::synth_career::ROLE_FIT_SLOT,
    ),
    (
        crate::synth_career::SPONSORSHIP_FAMILY,
        crate::synth_career::SPONSORSHIP_SLOT,
    ),
    (
        crate::synth_career::WORK_MODE_FAMILY,
        crate::synth_career::WORK_MODE_SLOT,
    ),
    (
        crate::synth_career::SENIORITY_FAMILY,
        crate::synth_career::SENIORITY_SLOT,
    ),
];
const SOURCES: [&str; 2] = ["real", "synthetic"];
/// Bounds on what is read.
const MAX_FILE_BYTES: u64 = 4 << 30;
const MAX_SUMMARY_BYTES: u64 = 1 << 20;

/// What one write reads, and the pins it cannot derive.
pub struct Inputs<'a> {
    /// The pre-pass's output directory.
    pub prepass: &'a Path,
    /// The training manifest the set is bound to (opened through the door).
    pub manifest: &'a Path,
    /// The door's config and anchor.
    pub config: &'a DataConfig,
    pub repo_root: &'a Path,
    pub allow_not_run_snapshot: bool,
    /// The 17 answer ids in D17 order: the token each letter, then noul, encodes to.
    pub answer_ids: [u32; ANSWER_ROWS],
    /// The tokenizer's vocabulary: the identity remap covers it.
    pub vocab_size: u64,
    /// `(family, slot name)` the registration trains.
    pub families: &'a [(&'a str, &'a str)],
    /// Whether the manifest's `content_hash` must be each row's line digest.
    pub content_binding: ContentBinding,
    /// The code fingerprint to record (empty records none).
    pub code_fingerprint: BTreeMap<String, String>,
    pub code_fingerprint_version: u64,
    pub corpus_rev: String,
    pub exclusions_sha256: String,
    pub created_at: String,
    /// Model architecture family contract (`"hybrid_gdn"` or `"dense"`).
    pub model_architecture: String,
    /// The shard directory; it must not exist.
    pub out: &'a Path,
}

/// How the writer binds a row to its manifest entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentBinding {
    /// By row id, and by `content_hash` equal to the sha256 of the row's `rows.jsonl` line
    /// (a manifest from `qd-prep shards-manifest`).
    PrepassRowLine,
    /// By row id only (a manifest whose `content_hash` hashes another body).
    RowIdOnly,
}

/// One pre-pass row, cross-checked, before an answer token is chosen for it.
#[derive(Debug, Clone, PartialEq)]
pub struct PrepassRow {
    pub row_id: String,
    /// The row's task family (its `slot` field).
    pub family: String,
    /// The family's slot name in the registration.
    pub slot_name: String,
    /// `real` or `synthetic`.
    pub source: String,
    /// The gold option's index in the request's order.
    pub label: u64,
    /// The pre-pass's prompt ids, as served.
    pub prompt_ids: Vec<u32>,
    pub loss_weight: f64,
    /// sha256 of the row's line in `rows.jsonl`, without its newline.
    pub line_sha256: String,
}

/// A pre-pass directory, cross-checked: its rows in file order and the window they were cut to.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckedPrepass {
    pub rows: Vec<PrepassRow>,
    pub window: WindowProvenance,
    pub tokenizer_sha256: String,
    /// The summary's `rows_in_sha256`: the rows export's `rows.jsonl` the pre-pass read.
    pub rows_in_sha256: String,
}

/// One eval pre-pass row, cross-checked: what a scorer reads. No label and no loss weight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalPrepassRow {
    pub row_id: String,
    /// The row's task family (its `slot` field).
    pub family: String,
    /// The family's slot name in the registration.
    pub slot_name: String,
    /// The option count (noul not counted), checked against the request's options.
    pub k: u64,
    /// The pre-pass's prompt ids, as served.
    pub prompt_ids: Vec<u32>,
    /// The eval split the export names.
    pub split: String,
}

/// An eval pre-pass directory, cross-checked ([`check_eval_prepass`]).
#[derive(Debug, Clone, PartialEq)]
pub struct CheckedEvalPrepass {
    pub rows: Vec<EvalPrepassRow>,
    pub window: WindowProvenance,
    pub tokenizer_sha256: String,
    /// The summary's `rows_in_sha256`: the eval export's `rows.jsonl` the pre-pass read.
    pub rows_in_sha256: String,
}

/// The rows of a pre-pass, checked, as the writer takes them, and the window they were cut to.
#[derive(Debug, Clone, PartialEq)]
pub struct Prepass {
    pub sequences: Vec<WriterSequence>,
    pub window: WindowProvenance,
    pub tokenizer_sha256: String,
    /// Each sequence's `rows.jsonl` line digest, in the order of `sequences`.
    pub line_sha256: Vec<String>,
}

fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>, String> {
    let len = std::fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    if len > max {
        return Err(format!(
            "{} is {len} bytes, over the {max} bound",
            path.display()
        ));
    }
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn sha256_hex(bytes: &[u8]) -> String {
    qd_runtime::hex(&qd_runtime::sha256(bytes))
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn lines(bytes: &[u8], name: &str) -> Result<Vec<Map<String, Value>>, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("{name}: not UTF-8: {e}"))?;
    text.lines()
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str::<Map<String, Value>>(l)
                .map_err(|e| format!("{name} line {}: not a JSON object: {e}", i + 1))
        })
        .collect()
}

fn get_u64(o: &Map<String, Value>, k: &str, at: &str) -> Result<u64, String> {
    o.get(k)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{at}: {k} is missing or not a non-negative integer"))
}

fn get_str<'v>(o: &'v Map<String, Value>, k: &str, at: &str) -> Result<&'v str, String> {
    o.get(k)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{at}: {k} is missing or not a string"))
}

/// What a pre-pass row carries beside the keys every row has: a training row its `label` and
/// `loss_weight`; an eval row (`qd-heads r1-eval-export`, scored and never trained on) neither,
/// and its `split` instead, so no reference reaches a scorer through these files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowKind {
    Train,
    Eval,
}

/// One cross-checked row, before its kind's fields are required.
struct CoreRow {
    row_id: String,
    family: String,
    slot_name: String,
    source: String,
    k: u64,
    label: Option<u64>,
    loss_weight: Option<f64>,
    split: Option<String>,
    prompt_ids: Vec<u32>,
    line_sha256: String,
}

struct CheckedCore {
    rows: Vec<CoreRow>,
    window: WindowProvenance,
    tokenizer_sha256: String,
    rows_in_sha256: String,
}

/// Read and cross-check a pre-pass directory of training rows.
pub fn check_prepass(dir: &Path, families: &[(&str, &str)]) -> Result<CheckedPrepass, String> {
    let core = check_core(dir, families, RowKind::Train)?;
    let rows = core
        .rows
        .into_iter()
        .map(|r| {
            Ok(PrepassRow {
                label: r.label.ok_or("a training row without its label")?,
                loss_weight: r
                    .loss_weight
                    .ok_or("a training row without its loss weight")?,
                row_id: r.row_id,
                family: r.family,
                slot_name: r.slot_name,
                source: r.source,
                prompt_ids: r.prompt_ids,
                line_sha256: r.line_sha256,
            })
        })
        .collect::<Result<Vec<_>, &str>>()
        .map_err(str::to_owned)?;
    Ok(CheckedPrepass {
        rows,
        window: core.window,
        tokenizer_sha256: core.tokenizer_sha256,
        rows_in_sha256: core.rows_in_sha256,
    })
}

/// Read and cross-check a pre-pass directory of eval rows (`qd-window-rows --path eval` over a
/// `qd-heads r1-eval-export`): every check [`check_prepass`] makes except the training fields,
/// and in their place a row carrying a `label` or a `loss_weight` is refused (eval rows are
/// label-free; references are joined by `row_id` after scoring), a row without a `split` is
/// refused, and so is a pre-pass whose summary is not the eval path's.
pub fn check_eval_prepass(
    dir: &Path,
    families: &[(&str, &str)],
) -> Result<CheckedEvalPrepass, String> {
    let core = check_core(dir, families, RowKind::Eval)?;
    let rows = core
        .rows
        .into_iter()
        .map(|r| {
            Ok(EvalPrepassRow {
                split: r.split.ok_or("an eval row without its split")?,
                row_id: r.row_id,
                family: r.family,
                slot_name: r.slot_name,
                k: r.k,
                prompt_ids: r.prompt_ids,
            })
        })
        .collect::<Result<Vec<_>, &str>>()
        .map_err(str::to_owned)?;
    Ok(CheckedEvalPrepass {
        rows,
        window: core.window,
        tokenizer_sha256: core.tokenizer_sha256,
        rows_in_sha256: core.rows_in_sha256,
    })
}

fn check_core(dir: &Path, families: &[(&str, &str)], kind: RowKind) -> Result<CheckedCore, String> {
    let rows_bytes = read_bounded(&dir.join("rows.jsonl"), MAX_FILE_BYTES)?;
    let window_bytes = read_bounded(&dir.join("window.jsonl"), MAX_FILE_BYTES)?;
    let summary_bytes = read_bounded(&dir.join("summary.json"), MAX_SUMMARY_BYTES)?;
    let summary: Map<String, Value> = serde_json::from_slice(&summary_bytes)
        .map_err(|e| format!("summary.json: not a JSON object: {e}"))?;
    let rows = lines(&rows_bytes, "rows.jsonl")?;
    // `lines` has checked the bytes are UTF-8 and split them the same way.
    let line_sha256: Vec<String> = String::from_utf8_lossy(&rows_bytes)
        .lines()
        .map(|l| sha256_hex(l.as_bytes()))
        .collect();
    let windows = lines(&window_bytes, "window.jsonl")?;
    if rows.is_empty() {
        return Err("rows.jsonl holds no rows: there is nothing to write".to_owned());
    }
    if rows.len() != windows.len() {
        return Err(format!(
            "rows.jsonl holds {} rows and window.jsonl {}: the two files describe different runs",
            rows.len(),
            windows.len()
        ));
    }
    let mut seen = HashSet::new();
    let mut checked = Vec::with_capacity(rows.len());
    let (mut truncated_rows, mut tokens_cut_total, mut max_kept) = (0u64, 0u64, 0u64);
    for (i, (row, win)) in rows.iter().zip(&windows).enumerate() {
        let at = format!("rows.jsonl line {}", i + 1);
        let row_id = get_str(row, "row_id", &at)?;
        if row_id.trim().is_empty() {
            return Err(format!("{at}: an empty row_id"));
        }
        let at = format!("{at} ({row_id})");
        let win_id = get_str(win, "row_id", &format!("window.jsonl line {}", i + 1))?;
        if win_id != row_id {
            return Err(format!(
                "{at}: window.jsonl line {} is row {win_id:?}; the two files must list the same \
                 rows in the same order",
                i + 1
            ));
        }
        if !seen.insert(row_id.to_owned()) {
            return Err(format!("{at}: this row_id appears more than once"));
        }
        let family = get_str(row, "slot", &at)?;
        let slot_name = families
            .iter()
            .find(|(f, _)| *f == family)
            .map(|(_, s)| *s)
            .ok_or_else(|| {
                format!("{at}: slot family {family:?} is not one this registration trains")
            })?;
        let source = get_str(row, "source", &at)?;
        if !SOURCES.contains(&source) {
            return Err(format!("{at}: source {source:?} is not real or synthetic"));
        }
        let (weight, label, split) = match kind {
            RowKind::Train => {
                let weight = row
                    .get("loss_weight")
                    .and_then(Value::as_f64)
                    .filter(|w| w.is_finite())
                    .ok_or_else(|| {
                        format!("{at}: loss_weight is missing or not a finite number")
                    })?;
                (Some(weight), Some(get_u64(row, "label", &at)?), None)
            }
            RowKind::Eval => {
                if let Some(key) = ["label", "loss_weight"]
                    .into_iter()
                    .find(|k| row.contains_key(*k))
                {
                    return Err(format!(
                        "{at}: an eval row carries {key:?}; eval rows are label-free (references \
                         are joined by row_id after scoring), so this is not an eval export"
                    ));
                }
                let split = get_str(row, "split", &at)?;
                if split.trim().is_empty() {
                    return Err(format!("{at}: an empty split"));
                }
                (None, None, Some(split.to_owned()))
            }
        };
        let k = get_u64(row, "k", &at)?;
        let wire = row
            .get("request")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{at}: no request object"))?;
        let request = qd_runtime::wire::validate(wire)
            .map_err(|r| format!("{at}: request refused: {}", r.kind()))?;
        let [slot] = request.slots.as_slice() else {
            return Err(format!(
                "{at}: the request has {} slots; a registration-1 row has one",
                request.slots.len()
            ));
        };
        let SlotSpec::Choice { name, options } = slot else {
            return Err(format!(
                "{at}: slot {:?} is not a choice slot; registration 1 reads out choices only (no \
                 span channel, ruling D4)",
                slot.name()
            ));
        };
        if name != slot_name {
            return Err(format!(
                "{at}: the request's slot is {name:?}, but family {family:?} is slot {slot_name:?}"
            ));
        }
        if !(2..=OPTION_LETTERS.len() as u64).contains(&k) {
            return Err(format!(
                "{at}: k {k} is outside [2, {}]: a choice has at least two options and at most one \
                 per letter",
                OPTION_LETTERS.len()
            ));
        }
        if k != options.len() as u64 {
            return Err(format!(
                "{at}: k {k} but the request offers {} options",
                options.len()
            ));
        }
        if let Some(label) = label
            && label >= k
        {
            return Err(format!("{at}: label {label} is not one of the {k} options"));
        }

        let wat = format!("window.jsonl line {} ({row_id})", i + 1);
        let slots = win
            .get("slots")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{wat}: no slots list"))?;
        let [entry] = slots.as_slice() else {
            return Err(format!(
                "{wat}: {} slot entries for a one-slot row",
                slots.len()
            ));
        };
        let entry = entry
            .as_object()
            .ok_or_else(|| format!("{wat}: a slot entry is not an object"))?;
        if get_str(entry, "slot", &wat)? != slot_name {
            return Err(format!("{wat}: the slot entry is not slot {slot_name:?}"));
        }
        let ids: Vec<u32> = entry
            .get("ids")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{wat}: no ids"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| format!("{wat}: an id {v} is not a u32"))
            })
            .collect::<Result<_, _>>()?;
        if get_u64(entry, "tokens", &wat)? != ids.len() as u64 {
            return Err(format!("{wat}: tokens does not count its ids"));
        }
        let recorded = get_str(entry, "ids_sha256", &wat)?;
        let found = ids_sha256(&ids);
        if recorded != found {
            return Err(format!(
                "{wat}: the ids hash to {found} but the pre-pass recorded {recorded}"
            ));
        }
        let truncated = win
            .get("truncated")
            .and_then(Value::as_bool)
            .ok_or_else(|| format!("{wat}: truncated is missing or not a boolean"))?;
        let cut = get_u64(win, "tokens_cut", &wat)?;
        let full = get_u64(win, "full_tokens", &wat)?;
        let kept = get_u64(win, "kept_tokens", &wat)?;
        if kept != ids.len() as u64 || full.checked_sub(kept) != Some(cut) || truncated != (cut > 0)
        {
            return Err(format!(
                "{wat}: truncated={truncated} tokens_cut={cut} full_tokens={full} \
                 kept_tokens={kept} do not describe {} kept ids",
                ids.len()
            ));
        }
        truncated_rows += u64::from(truncated);
        tokens_cut_total += cut;
        max_kept = max_kept.max(kept);
        checked.push(CoreRow {
            row_id: row_id.to_owned(),
            family: family.to_owned(),
            slot_name: slot_name.to_owned(),
            source: source.to_owned(),
            k,
            label,
            loss_weight: weight,
            split,
            prompt_ids: ids,
            line_sha256: line_sha256[i].clone(),
        });
    }

    let s = "summary.json";
    if get_str(&summary, "format", s)? != ROWS_FORMAT {
        return Err(format!("{s}: format is not {ROWS_FORMAT:?}"));
    }
    let path = get_str(&summary, "window_path", s)?.to_owned();
    if kind == RowKind::Eval && path != "eval" {
        return Err(format!(
            "{s}: window_path is {path:?}; eval rows are fitted to the registration's eval window"
        ));
    }
    let tokens = get_u64(&summary, "window_tokens", s)?;
    for (key, want) in [
        ("rows", rows.len() as u64),
        ("truncated_rows", truncated_rows),
        ("tokens_cut_total", tokens_cut_total),
        ("max_kept_tokens", max_kept),
    ] {
        let got = get_u64(&summary, key, s)?;
        if got != want {
            return Err(format!("{s}: {key} is {got} but the files hold {want}"));
        }
    }
    for (key, bytes) in [
        ("rows_out_sha256", &rows_bytes),
        ("window_jsonl_sha256", &window_bytes),
    ] {
        let got = get_str(&summary, key, s)?;
        let want = sha256_hex(bytes);
        if got != want {
            return Err(format!("{s}: {key} is {got} but the file hashes to {want}"));
        }
    }
    let tokenizer_sha256 = get_str(&summary, "tokenizer_sha256", s)?.to_owned();
    if !is_hex64(&tokenizer_sha256) {
        return Err(format!("{s}: tokenizer_sha256 is not a lower-case sha256"));
    }
    let rows_in_sha256 = get_str(&summary, "rows_in_sha256", s)?.to_owned();
    if !is_hex64(&rows_in_sha256) {
        return Err(format!("{s}: rows_in_sha256 is not a lower-case sha256"));
    }
    if let Some(r) = checked
        .iter()
        .find(|r| r.prompt_ids.len() as u64 + 1 > tokens)
    {
        return Err(format!(
            "row {:?} is {} tokens with its answer, over the {tokens}-token window the pre-pass \
             records; refused, never cut (the cut is the pre-pass's)",
            r.row_id,
            r.prompt_ids.len() + 1
        ));
    }
    Ok(CheckedCore {
        rows: checked,
        window: WindowProvenance {
            path,
            tokens,
            truncated_rows,
            tokens_cut_total,
            prepass_summary_sha256: sha256_hex(&summary_bytes),
        },
        tokenizer_sha256,
        rows_in_sha256,
    })
}

/// Read and cross-check a pre-pass directory ([`check_prepass`]), then append each row's gold
/// answer token: `answer_ids` turn a label into its token. No sequence carries a
/// `content_sha256`; each row's line digest is in [`Prepass::line_sha256`], in the same order.
pub fn read_prepass(
    dir: &Path,
    answer_ids: &[u32; ANSWER_ROWS],
    families: &[(&str, &str)],
) -> Result<Prepass, String> {
    if let Some(dup) = answer_ids
        .iter()
        .enumerate()
        .find(|(i, id)| answer_ids[..*i].contains(id))
    {
        return Err(format!(
            "answer id {} appears twice; the 17 ids are distinct",
            dup.1
        ));
    }
    let checked = check_prepass(dir, families)?;
    let line_sha256 = checked.rows.iter().map(|r| r.line_sha256.clone()).collect();
    let sequences = checked
        .rows
        .into_iter()
        .map(|r| {
            let mut ids = r.prompt_ids;
            ids.push(answer_ids[r.label as usize]);
            WriterSequence {
                row_id: r.row_id,
                slot_name: r.slot_name,
                slot_kind: SLOT_CHOICE,
                ids,
                loss_weight: r.loss_weight,
                content_sha256: None,
            }
        })
        .collect();
    Ok(Prepass {
        sequences,
        window: checked.window,
        tokenizer_sha256: checked.tokenizer_sha256,
        line_sha256,
    })
}

/// A set that trains any registration-1 family must name the corpus revision its rows were read at,
/// the exclusion list they passed through (a lower-case sha256) and the shard-content code that
/// produced it (a non-empty code fingerprint). Without them the reader can only report those checks
/// as not run, so the set is refused before anything is read or written.
pub fn check_registration_1_pins(inp: &Inputs<'_>) -> Result<(), String> {
    let r1 = inp
        .families
        .iter()
        .any(|(f, _)| REGISTRATION_1_FAMILIES.iter().any(|(r, _)| r == f));
    if !r1 {
        return Ok(());
    }
    let mut missing = Vec::new();
    if inp.corpus_rev.trim().is_empty() {
        missing.push("corpus_rev (--corpus-rev)");
    }
    let x = &inp.exclusions_sha256;
    if x.len() != 64
        || !x
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        missing.push("exclusions_sha256 (--exclusions-sha256, a lower-case sha256)");
    }
    if inp.code_fingerprint.is_empty() {
        missing.push("code fingerprint (--qd-data)");
    }
    if missing.is_empty() {
        return Ok(());
    }
    Err(format!(
        "a registration 1 shard set must state {}; refusing to write {}",
        missing.join(", "),
        inp.out.display()
    ))
}

/// Read the pre-pass and write the shard set. Returns the header written.
pub fn write(inp: &Inputs<'_>) -> Result<ShardHeader, String> {
    check_registration_1_pins(inp)?;
    let mut prepass = read_prepass(inp.prepass, &inp.answer_ids, inp.families)?;
    if inp.content_binding == ContentBinding::PrepassRowLine {
        for (s, sha) in prepass.sequences.iter_mut().zip(&prepass.line_sha256) {
            s.content_sha256 = Some(sha.clone());
        }
    }
    if let Some(id) = inp
        .answer_ids
        .iter()
        .find(|&&id| u64::from(id) >= inp.vocab_size)
    {
        return Err(format!(
            "answer id {id} is outside the {}-id vocabulary",
            inp.vocab_size
        ));
    }
    let pins = WriterPins {
        tokenizer_hash: prepass.tokenizer_sha256,
        vocab_size: inp.vocab_size,
        code_fingerprint: inp.code_fingerprint.clone(),
        code_fingerprint_version: inp.code_fingerprint_version,
        corpus_rev: inp.corpus_rev.clone(),
        prompt_format: u64::from(qd_runtime::render::PROMPT_FORMAT),
        exclusions_sha256: inp.exclusions_sha256.clone(),
        window: Some(prepass.window),
        created_at: inp.created_at.clone(),
        buckets: None,
        model_architecture: inp.model_architecture.clone(),
    };
    let run_target = qd_train::pool_rule::RunTarget::this_host();
    let req = WriteRequest {
        manifest: inp.manifest,
        config: inp.config,
        repo_root: inp.repo_root,
        allow_not_run_snapshot: inp.allow_not_run_snapshot,
        run_target: &run_target,
        out: inp.out,
    };
    write_shard_set(&req, prepass.sequences, &pins).map_err(|e| e.to_string())
}

/// `--answer-ids`: seventeen comma-separated token ids, D17 order.
pub fn parse_answer_ids(raw: &str) -> Result<[u32; ANSWER_ROWS], String> {
    let ids: Vec<u32> = raw
        .split(',')
        .map(|t| {
            t.trim()
                .parse::<u32>()
                .map_err(|e| format!("answer id {t:?}: {e}"))
        })
        .collect::<Result<_, _>>()?;
    <[u32; ANSWER_ROWS]>::try_from(ids.as_slice())
        .map_err(|_| format!("{} answer ids; D17 has {ANSWER_ROWS}", ids.len()))
}

/// Python's `datetime.now(UTC).isoformat()`: `YYYY-MM-DDTHH:MM:SS.ffffff+00:00`.
pub fn utc_now_isoformat() -> Result<String, String> {
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| e.to_string())?;
    let secs = d.as_secs();
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    Ok(format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}+00:00",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60,
        d.subsec_micros()
    ))
}

/// Header counts and hashes for the run's one line of output (no row content).
pub fn describe(h: &ShardHeader) -> String {
    format!(
        "shards: split={} n_sequences={} total_tokens={} max_seq_len={} buckets={} \
         shard_hash={} data_snapshot_hash={} loss_weight_sha256={} window={}",
        h.split,
        h.n_sequences,
        h.total_tokens,
        h.max_seq_len,
        h.buckets.len(),
        h.shard_hash().unwrap_or_default(),
        h.data_snapshot_hash,
        if h.loss_weight_sha256.is_empty() {
            "-"
        } else {
            &h.loss_weight_sha256
        },
        h.window
            .as_ref()
            .map(|w| format!(
                "{}:{} truncated_rows={} tokens_cut_total={}",
                w.path, w.tokens, w.truncated_rows, w.tokens_cut_total
            ))
            .unwrap_or_default(),
    )
}
