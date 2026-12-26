//! The score door: the one way a letter scorer opens rows, and the rule that off the Mac it opens
//! only a gate-row set the registration pins.
//!
//! Both scorers (`qd-metal-letter-logits` on the Mac, and a scorer on the training host) read the
//! output of `qd-window-rows --path eval`: `summary.json`, `window.jsonl` and `rows.jsonl` in one
//! pre-pass directory. The training host cannot run the pre-pass (`qd-window-rows` is a Mac
//! binary), so its pre-pass is built on the Mac and shipped; this door is what holds the shipped
//! files to the registration. [`open_score_rows`] judges that directory against the registration and the
//! run target, in the training door's vocabulary ([`RunTarget`], the [`ShardFiles`] seam, a typed
//! refusal naming its class and both values):
//!
//! 1. **Every target.** The summary parses under [`MAX_SUMMARY_BYTES`]; its format is the
//!    pre-pass's; its `window_path` is `eval` and its `window_tokens` equal the registration's
//!    `window.eval.tokens`, read through the one reader ([`Window::from_registration`]); the
//!    sha256 of `window.jsonl` and of `rows.jsonl` equal what the summary records, and the two
//!    files hold the summary's row count; no row's prompt is longer than the window less the answer
//!    token ([`check_prompt_tokens`], the bound `check_window` holds a scored row to).
//! 2. **Off the Mac** (any target but [`RunTarget::Mac`], `cloud-train-rows:<id>` included). The
//!    registration's pin at [`GATE_ROWS_PIN`] must be present, filled and well formed, and every
//!    value in it must equal the pre-pass: `rows_sha256` the summary's `rows_in_sha256`,
//!    `prepass.summary_sha256` the sha256 of the summary's bytes, the other `prepass` values the
//!    summary's (its `registration_sha256` against `prepass.registration_sha256_at_run`: the
//!    pre-pass ran on the draft before the pin was written, so the summary names that draft, not
//!    the file handed in), `rows` and `by_slot` the rows the files hold. And every row's
//!    `source` must be `synthetic`. There is no flag, exception id or manifest field that opens
//!    anything else off the Mac.
//! 3. **On the Mac.** A pre-pass whose `rows_in_sha256` is the registration's gate-row pin opens
//!    by the same pins (a stale summary is refused there too). Any other eval pre-pass (val, the
//!    held-out test sets) gets check 1 here and nothing wider: the rule that admits it is still
//!    `qd-metal-letter-logits`'s (`--prepass-sha256` and `qd_metal::letter_rows::read_prepass_rows`).
//!
//! Limit: `source_rows_sha256` (the gate rows before render) is checked for form only. Nothing in a
//! pre-pass records it, so the door cannot compare it; the summary pin chains the rendered rows,
//! and a wrong `source_rows_sha256` with right rendered rows is not refused here.
//!
//! The verified bytes of `rows.jsonl` and `window.jsonl` are returned in [`ScoreRows`]: a scorer
//! parses those and never opens the files again, so what was checked is what is scored.
//!
//! Why qd-train and not qd-prep, which owns the row-level cross-check
//! (`qd_prep::window_shards::check_eval_prepass`): qd-prep depends on qd-train, so this crate cannot
//! call it, and the training-host scorer depends on qd-train. The door therefore checks bytes, pins
//! and per-row lengths; the row-level parse stays with its owner.
//!
//! Security impact: narrows only. Before, nothing in Rust refused an eval pre-pass to a scorer off
//! the Mac (an export only declared `off_mac: never` in its manifest). Now every off-Mac open
//! without the registration's gate-row pins is refused. On the Mac nothing that opened before is
//! refused except a pre-pass that fails check 1, and nothing is admitted that was refused.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use qd_runtime::window::{Window, WindowPath};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::files::ShardFiles;
use crate::letter_logits::{check_prompt_tokens, check_scoring_window};
use crate::pool_rule::RunTarget;

/// The pre-pass's format name in its `summary.json` (`qd_metal::window::ROWS_FORMAT`,
/// `qd_prep::window_shards::ROWS_FORMAT`).
pub const PREPASS_FORMAT: &str = "qd-window-rows.v1";
/// Where a registration pins the gate-row set a scorer off the Mac may open.
pub const GATE_ROWS_PIN: &str = "/device_and_trainer/gate_rows";
/// A pin value that begins with this is not filled yet: a refusal, never a pass.
pub const PENDING_PREFIX: &str = "PENDING";
/// Bounds on what the door reads.
pub const MAX_REGISTRATION_BYTES: u64 = 16 << 20;
pub const MAX_SUMMARY_BYTES: u64 = 1 << 20;
pub const MAX_PREPASS_FILE_BYTES: u64 = 4 << 30;

/// Which check refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreRefusal {
    /// The registration could not be read or is not JSON.
    Registration,
    /// The registration's eval window could not be read, or is not a scoring window.
    Window,
    /// `summary.json` is missing, over its bound, not a JSON object, not the pre-pass's format, or
    /// lacks a field the door reads.
    Summary,
    /// The summary's `window_path` is not `eval`.
    WindowPath,
    /// The summary's `window_tokens` is not the registration's eval window.
    WindowTokens,
    /// `window.jsonl` or `rows.jsonl` does not hash to what the summary records.
    FileHash,
    /// A line of `window.jsonl` or `rows.jsonl` cannot be read, or the files do not hold the
    /// summary's row count.
    PrepassRow,
    /// A row's prompt is longer than the window less the answer token.
    OverWindow,
    /// The gate-row pin, or one of its keys, is absent.
    PinAbsent,
    /// The gate-row pin, or one of its keys, still says PENDING.
    PinPending,
    /// The gate-row pin, or one of its keys, is not of its form (a lowercase sha256, a count).
    PinMalformed,
    /// A pinned value differs from the pre-pass.
    PinMismatch,
    /// Off the Mac, a row whose `source` is not `synthetic`.
    RealRowOffMac,
}

/// A refusal: its class, what would have opened, and what was found. Raised, never returned as data.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[error("score door ({class:?}): expected {expected}, got {actual}. {detail}")]
pub struct ScoreDoorError {
    pub class: ScoreRefusal,
    pub expected: String,
    pub actual: String,
    pub detail: String,
}

fn refuse(
    class: ScoreRefusal,
    expected: impl Into<String>,
    actual: impl Into<String>,
    detail: impl Into<String>,
) -> ScoreDoorError {
    ScoreDoorError {
        class,
        expected: expected.into(),
        actual: actual.into(),
        detail: detail.into(),
    }
}

/// How a pre-pass was admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    /// The registration's gate-row set, by its pins (the only admission off the Mac).
    RegisteredGateRows,
    /// On the Mac, an eval pre-pass that is not the gate-row set: check 1 only; the Mac scorer's
    /// own rule admits it.
    MacEval,
}

/// An admitted pre-pass, with the bytes that were verified.
#[derive(Debug)]
pub struct ScoreRows {
    pub admission: Admission,
    /// The registration's eval window.
    pub window: Window,
    pub prepass: PathBuf,
    /// sha256 of `summary.json` as read.
    pub summary_sha256: String,
    /// The summary's `rows_in_sha256`: the rows the pre-pass read.
    pub rows_in_sha256: String,
    pub rows: u64,
    /// `rows.jsonl` and `window.jsonl` as hashed: parse these, never the files again.
    pub rows_jsonl: Vec<u8>,
    pub window_jsonl: Vec<u8>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    qd_runtime::hex(&qd_runtime::sha256(bytes))
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn read(
    files: &dyn ShardFiles,
    path: &Path,
    max: u64,
    class: ScoreRefusal,
) -> Result<Vec<u8>, ScoreDoorError> {
    files.read(path, max).map_err(|e| {
        refuse(
            class,
            format!("a regular file of at most {max} bytes"),
            e.to_string(),
            format!("{} could not be read", path.display()),
        )
    })
}

fn summary_str<'a>(s: &'a Map<String, Value>, key: &str) -> Result<&'a str, ScoreDoorError> {
    s.get(key).and_then(Value::as_str).ok_or_else(|| {
        refuse(
            ScoreRefusal::Summary,
            format!("summary.json {key} as a string"),
            format!("{:?}", s.get(key)),
            "the pre-pass writes it",
        )
    })
}

fn summary_u64(s: &Map<String, Value>, key: &str) -> Result<u64, ScoreDoorError> {
    s.get(key).and_then(Value::as_u64).ok_or_else(|| {
        refuse(
            ScoreRefusal::Summary,
            format!("summary.json {key} as a count"),
            format!("{:?}", s.get(key)),
            "the pre-pass writes it",
        )
    })
}

fn lines(bytes: &[u8], name: &str) -> Result<Vec<Map<String, Value>>, ScoreDoorError> {
    let text = std::str::from_utf8(bytes).map_err(|e| {
        refuse(
            ScoreRefusal::PrepassRow,
            format!("{name} as UTF-8"),
            e.to_string(),
            "",
        )
    })?;
    text.lines()
        .enumerate()
        .map(|(n, l)| {
            serde_json::from_str::<Map<String, Value>>(l).map_err(|e| {
                refuse(
                    ScoreRefusal::PrepassRow,
                    format!("{name} line {} as a JSON object", n + 1),
                    e.to_string(),
                    "",
                )
            })
        })
        .collect()
}

/// One key of the gate-row pin, present and filled: absent and PENDING are refusals by class.
fn pin_filled<'a>(
    obj: &'a Map<String, Value>,
    at: &str,
    key: &str,
) -> Result<&'a Value, ScoreDoorError> {
    let path = format!("{at}/{key}");
    match obj.get(key) {
        None | Some(Value::Null) => Err(refuse(
            ScoreRefusal::PinAbsent,
            format!("{path} filled"),
            "absent",
            "no pin, no way in off the Mac",
        )),
        Some(Value::String(s)) if s.starts_with(PENDING_PREFIX) => Err(refuse(
            ScoreRefusal::PinPending,
            format!("{path} filled"),
            s.clone(),
            "a pending pin is not a pin",
        )),
        Some(v) => Ok(v),
    }
}

/// A pinned lowercase sha256; any other form (uppercase, short, a number) is malformed.
fn pin_sha<'a>(
    obj: &'a Map<String, Value>,
    at: &str,
    key: &str,
) -> Result<&'a str, ScoreDoorError> {
    let v = pin_filled(obj, at, key)?;
    v.as_str().filter(|s| is_sha256(s)).ok_or_else(|| {
        refuse(
            ScoreRefusal::PinMalformed,
            format!("{at}/{key} as a lowercase sha256"),
            v.to_string(),
            "",
        )
    })
}

/// A pinned non-negative count.
fn pin_count(obj: &Map<String, Value>, at: &str, key: &str) -> Result<u64, ScoreDoorError> {
    let v = pin_filled(obj, at, key)?;
    v.as_u64().ok_or_else(|| {
        refuse(
            ScoreRefusal::PinMalformed,
            format!("{at}/{key} as a non-negative count"),
            v.to_string(),
            "",
        )
    })
}

fn pin_object<'a>(
    v: Option<&'a Value>,
    path: &str,
) -> Result<&'a Map<String, Value>, ScoreDoorError> {
    match v {
        None | Some(Value::Null) => Err(refuse(
            ScoreRefusal::PinAbsent,
            format!("{path} filled"),
            "absent",
            "no pin, no way in off the Mac",
        )),
        Some(Value::String(s)) if s.starts_with(PENDING_PREFIX) => Err(refuse(
            ScoreRefusal::PinPending,
            format!("{path} filled"),
            s.clone(),
            "a pending pin is not a pin",
        )),
        Some(Value::Object(m)) => Ok(m),
        Some(other) => Err(refuse(
            ScoreRefusal::PinMalformed,
            format!("{path} as an object"),
            other.to_string(),
            "",
        )),
    }
}

/// The registration's gate-row pin, every key read and of its form.
struct GatePins {
    rows_sha256: String,
    rows: u64,
    by_slot: BTreeMap<String, u64>,
    window_tokens: u64,
    summary_sha256: String,
    window_jsonl_sha256: String,
    rows_out_sha256: String,
    truncated_rows: u64,
    registration_sha256_at_run: String,
}

fn gate_pins(reg: &Value) -> Result<GatePins, ScoreDoorError> {
    let g = pin_object(reg.pointer(GATE_ROWS_PIN), GATE_ROWS_PIN)?;
    pin_sha(g, GATE_ROWS_PIN, "source_rows_sha256")?;
    let by_slot_at = format!("{GATE_ROWS_PIN}/by_slot");
    let by_slot_obj = pin_object(g.get("by_slot"), &by_slot_at)?;
    let mut by_slot = BTreeMap::new();
    for slot in by_slot_obj.keys() {
        by_slot.insert(slot.clone(), pin_count(by_slot_obj, &by_slot_at, slot)?);
    }
    let pp_at = format!("{GATE_ROWS_PIN}/prepass");
    let pp = pin_object(g.get("prepass"), &pp_at)?;
    Ok(GatePins {
        rows_sha256: pin_sha(g, GATE_ROWS_PIN, "rows_sha256")?.to_owned(),
        rows: pin_count(g, GATE_ROWS_PIN, "rows")?,
        by_slot,
        window_tokens: pin_count(pp, &pp_at, "window_tokens")?,
        summary_sha256: pin_sha(pp, &pp_at, "summary_sha256")?.to_owned(),
        window_jsonl_sha256: pin_sha(pp, &pp_at, "window_jsonl_sha256")?.to_owned(),
        rows_out_sha256: pin_sha(pp, &pp_at, "rows_out_sha256")?.to_owned(),
        truncated_rows: pin_count(pp, &pp_at, "truncated_rows")?,
        registration_sha256_at_run: pin_sha(pp, &pp_at, "registration_sha256_at_run")?.to_owned(),
    })
}

/// One pinned value against what the pre-pass holds.
fn same(key: &str, pinned: &str, found: &str, what: &str) -> Result<(), ScoreDoorError> {
    if pinned == found {
        return Ok(());
    }
    Err(refuse(
        ScoreRefusal::PinMismatch,
        format!("{GATE_ROWS_PIN}/{key} = {pinned}"),
        found,
        format!("{what} differs from the registration's pin"),
    ))
}

/// Every pinned value against the pre-pass, one statement per pin.
fn check_pins(
    p: &GatePins,
    summary: &Map<String, Value>,
    summary_sha256: &str,
    by_slot: &BTreeMap<String, u64>,
) -> Result<(), ScoreDoorError> {
    let rows_in = summary_str(summary, "rows_in_sha256")?;
    same(
        "rows_sha256",
        &p.rows_sha256,
        rows_in,
        "the summary's rows_in_sha256",
    )?;
    same(
        "prepass/summary_sha256",
        &p.summary_sha256,
        summary_sha256,
        "the sha256 of summary.json's bytes",
    )?;
    let window_jsonl = summary_str(summary, "window_jsonl_sha256")?;
    same(
        "prepass/window_jsonl_sha256",
        &p.window_jsonl_sha256,
        window_jsonl,
        "the summary's window_jsonl_sha256",
    )?;
    let rows_out = summary_str(summary, "rows_out_sha256")?;
    same(
        "prepass/rows_out_sha256",
        &p.rows_out_sha256,
        rows_out,
        "the summary's rows_out_sha256",
    )?;
    let at_run = summary_str(summary, "registration_sha256")?;
    same(
        "prepass/registration_sha256_at_run",
        &p.registration_sha256_at_run,
        at_run,
        "the registration the pre-pass ran on",
    )?;
    let rows = summary_u64(summary, "rows")?.to_string();
    same("rows", &p.rows.to_string(), &rows, "the summary's rows")?;
    let tokens = summary_u64(summary, "window_tokens")?.to_string();
    same(
        "prepass/window_tokens",
        &p.window_tokens.to_string(),
        &tokens,
        "the summary's window_tokens",
    )?;
    let truncated = summary_u64(summary, "truncated_rows")?.to_string();
    same(
        "prepass/truncated_rows",
        &p.truncated_rows.to_string(),
        &truncated,
        "the summary's truncated_rows",
    )?;
    same(
        "by_slot",
        &format!("{:?}", p.by_slot),
        &format!("{by_slot:?}"),
        "the rows per slot in rows.jsonl",
    )?;
    Ok(())
}

/// Open an eval pre-pass for a letter scorer: `registration` (its `window.eval.tokens` and, off the
/// Mac, its gate-row pin), the pre-pass directory `prepass`, and the `target` the scorer runs on
/// (production callers pass [`RunTarget::this_host`]). Every check in the module doc runs; the
/// first that fails is the refusal.
pub fn open_score_rows(
    registration: &Path,
    prepass: &Path,
    target: &RunTarget,
    files: &dyn ShardFiles,
) -> Result<ScoreRows, ScoreDoorError> {
    let reg_bytes = read(
        files,
        registration,
        MAX_REGISTRATION_BYTES,
        ScoreRefusal::Registration,
    )?;
    let reg: Value = serde_json::from_slice(&reg_bytes).map_err(|e| {
        refuse(
            ScoreRefusal::Registration,
            "a registration as JSON",
            e.to_string(),
            registration.display().to_string(),
        )
    })?;
    let window = Window::from_registration(&reg, WindowPath::Eval).map_err(|e| {
        refuse(
            ScoreRefusal::Window,
            "window.eval.tokens equal to window.serve.tokens",
            e.to_string(),
            "",
        )
    })?;
    check_scoring_window(&window)
        .map_err(|e| refuse(ScoreRefusal::Window, "a scoring window", e, ""))?;

    // Check 1: the summary, its window and the two files it hashes.
    let summary_bytes = read(
        files,
        &prepass.join("summary.json"),
        MAX_SUMMARY_BYTES,
        ScoreRefusal::Summary,
    )?;
    let summary_sha256 = sha256_hex(&summary_bytes);
    let summary: Map<String, Value> = serde_json::from_slice(&summary_bytes).map_err(|e| {
        refuse(
            ScoreRefusal::Summary,
            "summary.json as a JSON object",
            e.to_string(),
            "",
        )
    })?;
    let format = summary_str(&summary, "format")?;
    if format != PREPASS_FORMAT {
        return Err(refuse(
            ScoreRefusal::Summary,
            PREPASS_FORMAT,
            format,
            "summary.json format",
        ));
    }
    let path = summary_str(&summary, "window_path")?;
    if path != WindowPath::Eval.key() {
        return Err(refuse(
            ScoreRefusal::WindowPath,
            WindowPath::Eval.key(),
            path,
            "a scorer reads the eval pre-pass (qd-window-rows --path eval)",
        ));
    }
    let tokens = summary_u64(&summary, "window_tokens")?;
    if tokens != window.tokens() as u64 {
        return Err(refuse(
            ScoreRefusal::WindowTokens,
            format!("window.eval.tokens = {}", window.tokens()),
            tokens.to_string(),
            "the pre-pass was fitted to another window",
        ));
    }
    let mut verified = Vec::with_capacity(2);
    for (name, key) in [
        ("window.jsonl", "window_jsonl_sha256"),
        ("rows.jsonl", "rows_out_sha256"),
    ] {
        let recorded = summary_str(&summary, key)?.to_owned();
        let bytes = read(
            files,
            &prepass.join(name),
            MAX_PREPASS_FILE_BYTES,
            ScoreRefusal::FileHash,
        )?;
        let found = sha256_hex(&bytes);
        if found != recorded {
            return Err(refuse(
                ScoreRefusal::FileHash,
                format!("{name} sha256 = the summary's {key} {recorded}"),
                found,
                "the file is not the one the pre-pass wrote",
            ));
        }
        verified.push(bytes);
    }
    let rows_jsonl = verified.pop().unwrap_or_default();
    let window_jsonl = verified.pop().unwrap_or_default();
    let windows = lines(&window_jsonl, "window.jsonl")?;
    let rows = lines(&rows_jsonl, "rows.jsonl")?;
    let n = summary_u64(&summary, "rows")?;
    if windows.len() as u64 != n || rows.len() as u64 != n {
        return Err(refuse(
            ScoreRefusal::PrepassRow,
            format!("{n} rows in window.jsonl and rows.jsonl (the summary's rows)"),
            format!("{} and {}", windows.len(), rows.len()),
            "",
        ));
    }
    for (i, w) in windows.iter().enumerate() {
        let row_id = w.get("row_id").and_then(Value::as_str).unwrap_or("");
        let slots = w.get("slots").and_then(Value::as_array).ok_or_else(|| {
            refuse(
                ScoreRefusal::PrepassRow,
                format!("window.jsonl line {} slots", i + 1),
                "none",
                "",
            )
        })?;
        for s in slots {
            let ids = s.get("ids").and_then(Value::as_array).ok_or_else(|| {
                refuse(
                    ScoreRefusal::PrepassRow,
                    format!("window.jsonl line {} ids", i + 1),
                    "none",
                    "",
                )
            })?;
            check_prompt_tokens(&format!("{i} ({row_id:?})"), ids.len(), &window).map_err(|e| {
                refuse(
                    ScoreRefusal::OverWindow,
                    format!("at most {} prompt ids", window.prompt_budget()),
                    ids.len().to_string(),
                    e,
                )
            })?;
        }
    }
    let mut by_slot: BTreeMap<String, u64> = BTreeMap::new();
    for r in &rows {
        let slot = r
            .get("slot")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        *by_slot.entry(slot).or_default() += 1;
    }
    let rows_in_sha256 = summary_str(&summary, "rows_in_sha256")?.to_owned();

    // Checks 2 and 3: the gate-row pins.
    let off_mac = *target != RunTarget::Mac;
    let admission = if off_mac {
        check_pins(&gate_pins(&reg)?, &summary, &summary_sha256, &by_slot)?;
        if let Some((i, r)) = rows
            .iter()
            .enumerate()
            .find(|(_, r)| r.get("source").and_then(Value::as_str) != Some("synthetic"))
        {
            return Err(refuse(
                ScoreRefusal::RealRowOffMac,
                "source synthetic on every row",
                format!("rows.jsonl line {}: source {:?}", i + 1, r.get("source")),
                format!(
                    "the run target is {}: no real row is scored off the Mac under any setting",
                    target.render()
                ),
            ));
        }
        Admission::RegisteredGateRows
    } else {
        match gate_pins(&reg) {
            Ok(p) if p.rows_sha256 == rows_in_sha256 => {
                check_pins(&p, &summary, &summary_sha256, &by_slot)?;
                Admission::RegisteredGateRows
            }
            _ => Admission::MacEval,
        }
    };
    Ok(ScoreRows {
        admission,
        window,
        prepass: prepass.to_path_buf(),
        summary_sha256,
        rows_in_sha256,
        rows: n,
        rows_jsonl,
        window_jsonl,
    })
}
