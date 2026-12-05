//! `qd-prep shards-manifest`: the door-format training manifest (`manifest_format_version` 1) for a
//! registration-1 pre-pass, so the shard set has a manifest the rule-3 door re-derives and nothing
//! has to be written by hand (lead ruling 2026-12-05, follow-up to lane S).
//!
//! # What it reads
//!
//! * The pre-pass output directory (`qd-window-rows`: `rows.jsonl`, `window.jsonl`,
//!   `summary.json`), cross-checked by [`crate::window_shards::check_prepass`], the shard writer's
//!   own reader: a pre-pass the writer would refuse gets no manifest either.
//! * The rows export's `manifest.json` (lane DC's `qd-heads r1-export`, format [`ROWS_FORMAT`]):
//!   its `files` entry for `rows.jsonl` must hash to the pre-pass summary's `rows_in_sha256`, and
//!   its row counts (total, per source, per family) must be the pre-pass's. No pool file is read.
//!
//! # What each entry says
//!
//! * `content_hash`: the sha256 of the row's line in the pre-pass `rows.jsonl` (the bytes between
//!   newlines). The shard writer re-derives it ([`crate::window_shards::ContentBinding`]) and refuses
//!   a row whose line does not hash to it, so rows bind to the manifest by row id and by content.
//! * `family_id`: the row's `slot` (its task family), one of the registration's.
//! * `source_id`, `host`, `licence_id`: a synthetic floor row is `lappi/synth-career`, `local`,
//!   `synthetic-by-rule`, the registered source and licence of the generator
//!   (`python/qd_data/sources.py`, `python/qd_data/licences.py`).
//! * A real row (ruling DC-3, 2026-12-05) is admitted only from a [`ROWS_FORMAT_V2`] export, whose
//!   real ids are `vani-agreed:<pool line, six digits>:<slot>` (`<slot>` the row's rows.jsonl
//!   `slot` value byte for byte, its family id, not the short slot name) and carry nothing derived from a
//!   posting key. Under [`ROWS_FORMAT`] (v1) a real row is refused, because a v1 real id is a
//!   digest of the posting key (`vani_pool::row_id_in`). Under any format a real row whose id is
//!   not exactly that shape, with its own slot value, is refused. Its `source_id` and `licence_id` are
//!   both exactly [`VANI_AGREED`] (what `qd_preflight::pool_policy` scans for), `host` is
//!   `local`. No registry holds that licence, deliberately: `python/qd_data` keeps refusing these
//!   rows by default.
//! * `repo_key`: `<source_id>:<family>`; `identity_key`: the row id (for a floor row,
//!   `floor:<sha256 of the synthetic context>`). Neither carries an owner identifier.
//! * `adapter_visibility`: `private` when any entry is real, derived from the rows and never a
//!   flag; absent (read as public) for a synthetic-only manifest.
//!
//! # The snapshot
//!
//! `data_snapshot_hash` is the door's own derivation ([`qd_train::held_out::manifest_snapshot_hash`]).
//! `status` is `ran`, passed, over every row cross-checked; the manifest is written to
//! `<out>.partial`, opened through the door (`open_training_manifest`, with no flag), and renamed
//! into place only then.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use qd_train::files::OsFiles;
use qd_train::held_out::{DataConfig, manifest_snapshot_hash, open_training_manifest};
use qd_train::pyjson;
use qd_train::tristate::{Coverage, TriState};
use serde_json::{Map, Value, json};

use crate::window_shards::{CheckedPrepass, check_prepass};

/// The rows export's manifest format (`qd-heads r1-export`, `r1_export::FORMAT`) before ruling
/// DC-3: a real row's id there may be a posting-key digest, so its real rows are refused.
pub const ROWS_FORMAT: &str = "qd-r1-text-rows.v1";
/// The rows export's format after ruling DC-3: real ids are `vani-agreed:<NNNNNN>:<slot>`.
pub const ROWS_FORMAT_V2: &str = "qd-r1-text-rows.v2";
/// A real row's source and licence id, exactly (`qd_prep::vani_pool::VANI_AGREED_SOURCE`).
pub const VANI_AGREED: &str = crate::vani_pool::VANI_AGREED_SOURCE;
/// The visibility a manifest holding any real row records.
pub const PRIVATE: &str = "private";
/// The only run target the rows export writes.
pub const ROWS_RUN_TARGET: &str = "mac-local";
/// The registered source of synthetic career rows (`qd_data.sources`, `qd-prep synth --kind career`).
pub const SYNTH_CAREER_SOURCE: &str = "lappi/synth-career";
/// That source's host and licence, as registered.
pub const SYNTH_HOST: &str = "local";
pub const SYNTH_LICENCE: &str = "synthetic-by-rule";
/// The manifest format version the door reads.
pub const MANIFEST_FORMAT_VERSION: i64 = 1;
const MAX_ROWS_MANIFEST_BYTES: u64 = 1 << 20;

fn sha256_hex(bytes: &[u8]) -> String {
    qd_runtime::hex(&qd_runtime::sha256(bytes))
}

fn obj<'v>(v: &'v Value, key: &str, at: &str) -> Result<&'v Map<String, Value>, String> {
    v.get(key)
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{at}: {key} is missing or not an object"))
}

fn count(v: &Value, key: &str, at: &str) -> Result<u64, String> {
    v.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{at}: {key} is missing or not a non-negative integer"))
}

/// Check the rows export's manifest against the pre-pass; returns its bytes' sha256 and its format.
fn check_rows_manifest(
    path: &Path,
    pre: &CheckedPrepass,
) -> Result<(String, &'static str), String> {
    let at = "rows-export manifest";
    let len = std::fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    if len > MAX_ROWS_MANIFEST_BYTES {
        return Err(format!(
            "{at} is {len} bytes, over the {MAX_ROWS_MANIFEST_BYTES} bound"
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let m: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("{at}: not a JSON object: {e}"))?;
    let format = match m.get("format").and_then(Value::as_str) {
        Some(ROWS_FORMAT) => ROWS_FORMAT,
        Some(ROWS_FORMAT_V2) => ROWS_FORMAT_V2,
        other => {
            return Err(format!(
                "{at}: format is {other:?}, not {ROWS_FORMAT:?} or {ROWS_FORMAT_V2:?}"
            ));
        }
    };
    for (key, want) in [("run_target", ROWS_RUN_TARGET), ("split", "train")] {
        if m.get(key).and_then(Value::as_str) != Some(want) {
            return Err(format!("{at}: {key} is not {want:?}"));
        }
    }
    let files = m
        .get("files")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{at}: no files list"))?;
    let rows_file: Vec<&Value> = files
        .iter()
        .filter(|f| f.get("name").and_then(Value::as_str) == Some("rows.jsonl"))
        .collect();
    let [rows_file] = rows_file.as_slice() else {
        return Err(format!(
            "{at}: files names rows.jsonl {} times, not once",
            rows_file.len()
        ));
    };
    let recorded = rows_file
        .get("sha256")
        .and_then(Value::as_str)
        .unwrap_or("");
    if recorded != pre.rows_in_sha256 {
        return Err(format!(
            "{at}: its rows.jsonl is {recorded:?}, but the pre-pass read rows {:?}; the two \
             describe different exports",
            pre.rows_in_sha256
        ));
    }
    let counts = obj(&m, "counts", at)?;
    let counts = Value::Object(counts.clone());
    let n = pre.rows.len() as u64;
    if count(&counts, "rows", at)? != n {
        return Err(format!("{at}: counts.rows is not the pre-pass's {n} rows"));
    }
    let by_source = Value::Object(obj(&counts, "by_source", at)?.clone());
    for source in ["real", "synthetic"] {
        let want = pre.rows.iter().filter(|r| r.source == source).count() as u64;
        if count(&by_source, source, at)? != want {
            return Err(format!(
                "{at}: counts.by_source.{source} is not the pre-pass's {want}"
            ));
        }
    }
    let mut by_family: BTreeMap<&str, u64> = BTreeMap::new();
    for r in &pre.rows {
        *by_family.entry(r.family.as_str()).or_default() += 1;
    }
    let recorded_by: BTreeMap<String, u64> = obj(&counts, "by_slot", at)?
        .iter()
        .map(|(k, v)| v.as_u64().map(|c| (k.clone(), c)))
        .collect::<Option<_>>()
        .ok_or_else(|| format!("{at}: counts.by_slot holds a non-integer count"))?;
    let found_by: BTreeMap<String, u64> = by_family
        .iter()
        .map(|(k, v)| ((*k).to_owned(), *v))
        .collect();
    if recorded_by != found_by {
        return Err(format!(
            "{at}: counts.by_slot is not the pre-pass's count per family"
        ));
    }
    Ok((sha256_hex(&bytes), format))
}

/// True when `id` is `vani-agreed:<six digits>:<slot>` exactly (ruling DC-3), where `<slot>` is
/// the row's rows.jsonl `slot` value byte for byte (its family id, e.g. `career.jd_role_fit`), not
/// the registration's short slot name.
fn is_ruled_real_id(id: &str, slot: &str) -> bool {
    id.strip_prefix(VANI_AGREED)
        .and_then(|rest| rest.strip_prefix(':'))
        .and_then(|rest| rest.split_once(':'))
        .is_some_and(|(line, s)| {
            line.len() == 6 && line.bytes().all(|b| b.is_ascii_digit()) && s == slot
        })
}

/// One entry's fields for a row, or the reason the row cannot be given one. `format` is the rows
/// export's.
fn entry(row: &crate::window_shards::PrepassRow, format: &str) -> Result<Value, String> {
    let (source_id, host, licence_id) = match row.source.as_str() {
        "synthetic" => (SYNTH_CAREER_SOURCE, SYNTH_HOST, SYNTH_LICENCE),
        "real" if format != ROWS_FORMAT_V2 => {
            return Err(format!(
                "row {:?}: a real row from a {format:?} export. A real row's id there may be a \
                 digest of its posting key (vani_pool::row_id_in); real rows are admitted only \
                 from a {ROWS_FORMAT_V2:?} export (ruling DC-3)",
                row.row_id
            ));
        }
        "real" if !is_ruled_real_id(&row.row_id, &row.family) => {
            return Err(format!(
                "row {:?}: a real row's id must be exactly vani-agreed:NNNNNN:{} (six digits, \
                 its own rows.jsonl slot value), so that nothing derived from a posting key names it \
                 (ruling DC-3)",
                row.row_id, row.family
            ));
        }
        "real" => (VANI_AGREED, SYNTH_HOST, VANI_AGREED),
        other => return Err(format!("row {:?}: source {other:?}", row.row_id)),
    };
    Ok(json!({
        "row_id": row.row_id,
        "content_hash": row.line_sha256,
        "split": "train",
        "source_id": source_id,
        "host": host,
        "family_id": row.family,
        "repo_key": format!("{source_id}:{}", row.family),
        "identity_key": row.row_id,
        "licence_id": licence_id,
        "obligations": [],
    }))
}

/// What one run reads and writes.
pub struct Inputs<'a> {
    pub prepass: &'a Path,
    pub rows_manifest: &'a Path,
    /// `(family, slot name)` the registration trains.
    pub families: &'a [(&'a str, &'a str)],
    pub config: &'a DataConfig,
    /// Anchor for the door's relative held-out roots.
    pub repo_root: &'a Path,
    /// The manifest file to create; it must not exist.
    pub out: &'a Path,
}

/// What was written: counts and hashes only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Written {
    pub n_rows: usize,
    pub data_snapshot_hash: String,
    pub manifest_sha256: String,
}

/// Build the manifest, open it through the door, and put it in place.
pub fn produce(inp: &Inputs<'_>) -> Result<Written, String> {
    if inp.out.exists() {
        return Err(format!(
            "{} exists: a manifest is written once",
            inp.out.display()
        ));
    }
    let partial = PathBuf::from(format!("{}.partial", inp.out.display()));
    if partial.exists() {
        return Err(format!(
            "{} exists from an interrupted run; look at it, then remove it",
            partial.display()
        ));
    }
    let pre = check_prepass(inp.prepass, inp.families)?;
    let (rows_manifest_sha256, format) = check_rows_manifest(inp.rows_manifest, &pre)?;
    let entries: Vec<Value> = pre
        .rows
        .iter()
        .map(|r| entry(r, format))
        .collect::<Result<_, _>>()?;
    let any_real = pre.rows.iter().any(|r| r.source == "real");
    let admitted: BTreeSet<&str> = entries
        .iter()
        .filter_map(|e| e.get("source_id").and_then(Value::as_str))
        .collect();
    let mut licence_histogram: BTreeMap<&str, u64> = BTreeMap::new();
    let mut host_histogram: BTreeMap<&str, u64> = BTreeMap::new();
    for e in &entries {
        for (key, hist) in [
            ("licence_id", &mut licence_histogram),
            ("host", &mut host_histogram),
        ] {
            if let Some(v) = e.get(key).and_then(Value::as_str) {
                *hist.entry(v).or_default() += 1;
            }
        }
    }
    let mut held: Vec<String> = inp.config.held_out_families().to_vec();
    held.sort();
    let n = entries.len() as u64;
    let status = TriState::Ran {
        passed: true,
        value: Value::from(n),
        coverage: Some(Coverage { n, n_total: n }),
        detail: "every pre-pass row cross-checked against window.jsonl, summary.json and the rows \
                 export's manifest by qd-prep shards-manifest"
            .to_owned(),
    }
    .to_json("status")
    .map_err(|e| e.to_string())?;
    let mut manifest = json!({
        "manifest_format_version": MANIFEST_FORMAT_VERSION,
        "split": "train",
        "n_rows": n,
        "config_fingerprint": {"seed": inp.config.seed(), "held_out_families": held},
        "admitted_source_ids": admitted,
        "refused_sources": {},
        "held_out_families": held,
        "licence_histogram": licence_histogram,
        "host_histogram": host_histogram,
        "status": status,
        "provenance": {
            "producer": "qd-prep shards-manifest",
            "prepass_summary_sha256": pre.window.prepass_summary_sha256,
            "rows_export_manifest_sha256": rows_manifest_sha256,
            "content_hash": "sha256 of the row's line in the pre-pass rows.jsonl",
        },
        "entries": entries,
    });
    if any_real {
        // Outside the hashed body, as Python's Manifest keeps it; derived from the rows, no flag.
        manifest["adapter_visibility"] = Value::from(PRIVATE);
    }
    let body = serde_json::to_vec(&manifest).map_err(|e| e.to_string())?;
    let snapshot = manifest_snapshot_hash(&body)?;
    manifest["data_snapshot_hash"] = Value::from(snapshot.clone());
    let mut text = pyjson::dumps_indented(&manifest, 2).map_err(|e| e.to_string())?;
    text.push('\n');
    write_new(&partial, text.as_bytes())?;
    // The door, unflagged, over the bytes as written: what a trainer will open.
    let opened = open_training_manifest(
        &partial,
        inp.config,
        inp.repo_root,
        false,
        &qd_train::pool_rule::RunTarget::this_host(),
        &OsFiles,
    );
    let opened = match opened {
        Ok(m) => m,
        Err(e) => {
            let _removed = std::fs::remove_file(&partial);
            return Err(format!(
                "the produced manifest does not open through the door: {e}"
            ));
        }
    };
    if opened.data_snapshot_hash != snapshot || opened.n_rows() != pre.rows.len() {
        let _removed = std::fs::remove_file(&partial);
        return Err("the door read a different snapshot or row count than was written".to_owned());
    }
    std::fs::rename(&partial, inp.out).map_err(|e| format!("{}: {e}", inp.out.display()))?;
    Ok(Written {
        n_rows: pre.rows.len(),
        data_snapshot_hash: snapshot,
        manifest_sha256: sha256_hex(text.as_bytes()),
    })
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(io)?;
    f.write_all(bytes).map_err(io)?;
    f.sync_all().map_err(io)
}
