//! The letter-logits output format: the files a letter scorer writes for one arm and reads back,
//! and the rows it scores. One owner, here, in a crate that does not link the Metal kernel crate,
//! so a scorer on the training host (Linux) writes the same bytes `qd-metal-letter-logits` writes
//! on the Mac. `qd_metal::letter_rows` re-exports every public item below under its old path, so
//! no caller changed when the format moved here.
//!
//! * [`write_arm`]: `<arm>.logits.f32` (little-endian f32, `[n, kmax]`, `-inf` past a row's k, the
//!   layout `tools/job_lora_run.py`'s `forward_rows` writes) and `<arm>.index.json`;
//!   [`write_d17_arm`] the same for the 17-row D17 readout. Neither file is ever overwritten.
//! * [`arm_meta`]: the per-arm index metadata [`read_arm`] reads back and the D3 gate checks.
//! * [`read_arm`]: an arm read back (this layout, the D17 layout, or the torch scorer's
//!   `qd-quick2-letter-logits.v1`). Index and logits are read through [`crate::files::OsFiles`],
//!   bounded, and a symlink at either path is refused.
//! * [`check_window`]: a row longer than the registration's eval window less the answer token is
//!   refused, never cut (ruling R8); [`check_prompt_tokens`] is that bound for one row, which the
//!   score door (`qd_train::score_door`) applies to a pre-pass's `window.jsonl`.
//!
//! Why qd-train: [`read_arm`] and [`write_d17_arm`] need `qd_export::export::d17_row_letters`, and
//! qd-export depends on qd-runtime, so qd-runtime cannot own this without a cycle; qd-train already
//! depends on qd-export, builds on Linux, and is what the training-host trainer depends on.

use std::io::Write;
use std::path::Path;

use qd_runtime::window::{Window, WindowPath};
use serde_json::{Map, Value, json};

use crate::files::{OsFiles, ShardFiles};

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

/// An arm or set name: 1 to 32 of `[A-Za-z0-9_-]`, so it is a file name and never a path.
pub fn check_name(what: &str, name: &str) -> Result<(), String> {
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

/// Create `path` (it must not exist), write `bytes` and sync: an output is never overwritten.
pub fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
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

/// The scoring window's own bound: `window` must be the registration's eval (or serve) window and
/// at most [`MAX_ROW_TOKENS`]. Returns its prompt budget ([`Window::prompt_budget`]).
pub fn check_scoring_window(window: &Window) -> Result<usize, String> {
    window
        .require(&[WindowPath::Eval, WindowPath::Serve])
        .map_err(|e| e.to_string())?;
    let tokens = window.tokens();
    if tokens > MAX_ROW_TOKENS {
        return Err(format!("window {tokens} is outside 1..={MAX_ROW_TOKENS}"));
    }
    Ok(window.prompt_budget())
}

/// One row's prompt against the window: lane T's [`qd_runtime::window::fit_request`] keeps at most
/// [`Window::prompt_budget`] prompt tokens, the window less the answer token, so a row of `ids`
/// prompt ids above that was not fitted to this window by the registered cut. `row` names the row
/// in the refusal.
pub fn check_prompt_tokens(
    row: &dyn std::fmt::Display,
    ids: usize,
    window: &Window,
) -> Result<(), String> {
    let (tokens, budget) = (window.tokens(), window.prompt_budget());
    if ids <= budget {
        return Ok(());
    }
    Err(format!(
        "row {row} holds {ids} ids, over the window of {tokens} tokens less the answer token \
         ({budget} prompt tokens, Window::prompt_budget): the registration's cut could not \
         have produced it; rows are cut to the window before they reach a scorer, never here"
    ))
}

/// Refuse a row the registration's cut could not have produced (ruling R8): every row through
/// [`check_prompt_tokens`] under a window [`check_scoring_window`] admits. Rows are cut before they
/// reach a scorer, never here.
pub fn check_window(rows: &[LetterRow], window: &Window) -> Result<(), String> {
    check_scoring_window(window)?;
    rows.iter()
        .try_for_each(|r| check_prompt_tokens(&r.i, r.ids.len(), window))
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
    let ibytes = read_capped(index, MAX_INDEX_BYTES, "the index")?;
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
    let bytes = read_capped(logits, want as u64, "the logits file")?;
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

/// The whole of `path` through [`OsFiles`], refused past `max` bytes or at a symlink.
fn read_capped(path: &Path, max: u64, what: &str) -> Result<Vec<u8>, String> {
    OsFiles
        .read(path, max)
        .map_err(|e| format!("{what} {}: {e}", path.display()))
}
