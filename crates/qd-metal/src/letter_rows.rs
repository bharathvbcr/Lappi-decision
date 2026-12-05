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

use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Component, Path};

use serde_json::{Map, Value, json};

/// The format of `<arm>.index.json`.
pub const LOGITS_FORMAT: &str = "qd-metal-letter-logits.v1";
/// `tools/job_lora_run.py` `MAX_ROWS`.
pub const MAX_ROWS: usize = 1_000_000;
/// `tools/job_lora_run.py` `MAX_ROW_TOKENS`.
pub const MAX_ROW_TOKENS: usize = 4096;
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
    Ok(LetterRow {
        i: ordinal,
        slot: slot.to_owned(),
        ids,
        k,
        letters,
    })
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

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The rows of `path`, refused unless the file hashes to `expect_sha256`.
pub fn read_rows(path: &Path, expect_sha256: &str) -> Result<Vec<LetterRow>, String> {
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
    parse_rows(&bytes)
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
    if let Some(clash) = LAYOUT_KEYS.iter().find(|k| extra.contains_key(**k)) {
        return Err(format!(
            "the extra index metadata sets the layout key {clash:?}"
        ));
    }
    for (r, l) in rows.iter().zip(logits) {
        if l.len() != r.k {
            return Err(format!("row {}: {} logits for k {}", r.i, l.len(), r.k));
        }
        if l.iter().any(|x| !x.is_finite()) {
            return Err(format!("row {}: a non-finite letter logit {l:?}", r.i));
        }
    }
    let kmax = rows.iter().map(|r| r.k).max().unwrap_or(0);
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
        "format": LOGITS_FORMAT,
        "set": set,
        "arm": arm,
        "n": rows.len(),
        "kmax": kmax,
        "k": rows.iter().map(|r| r.k).collect::<Vec<_>>(),
        "slots": rows.iter().map(|r| r.slot.as_str()).collect::<Vec<_>>(),
        "ordinals": rows.iter().map(|r| r.i).collect::<Vec<_>>(),
        "logits_sha256": sha,
    });
    if let Value::Object(m) = layout {
        index.extend(m);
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
