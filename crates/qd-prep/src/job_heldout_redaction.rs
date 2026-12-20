//! The held-out redaction count owed by `amendment_2026_11_11_j3_pool` (`text`) and
//! `amendment_2026_11_13_j4_answers_and_pins` (`held_out_redaction_count`): under the default
//! text rule, train rows carry the redacted description while val and test lines stay raw, and
//! every head number is printed beside how many of the lines it was scored on redaction would
//! have changed or refused.
//!
//! **`qd-prep job-heldout-redaction`** ([`run`]) reads the jd lines `qd-prep job-pairs` wrote:
//! `val.jsonl` from the train-side pairs directory and `test_time.jsonl`, `test_employer.jsonl`
//! and `heldout_owner.jsonl` from the held-out one. Each report must hash to its pinned sha256
//! and each file to what its report records. Every line goes through the pools' own text screen
//! ([`crate::vani_pool::text_screen`]: redaction, the emptied check, and the residual and secret screens
//! on the redacted description and the key) and their title/location screen
//! ([`crate::job_pool::screen_title_location`]), with no door: these lines are held out by design.
//!
//! Counts per cell: lines, lines redaction changed (an email, phone or name span removed, the
//! pools' `redaction_changed` rule), spans removed by kind, lines the text screen would refuse
//! by kind and by `field:kind`, lines the title/location screen would refuse by `field:kind`,
//! and lines changed or refused. Cells: each split; `test_time/known_employer` and
//! `test_time/new_employer`; and each of those again on uniform-sample keys (`uniform/…`), the
//! keys teacher-referenced metrics use. No key, text, value, label or option is written.
//!
//! This is not a training process and nothing it writes is a training input: the output goes
//! only under a held-out path, mode 0444, whole or not at all.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

use crate::files;
use crate::heldout::check_held_out_path;
use crate::job_pairs::{JD_TASK, set_read_only};
use crate::job_pool::{screen_title_location, title_location_field_kinds};
use crate::sha256::sha256_hex;
use crate::vani_pool::{Refusal, text_screen};

pub const FORMAT: &str = "qd-job-heldout-redaction.v1";
const PAIRS_FORMATS: [&str; 2] = ["qd-job-pairs.v2", "qd-job-pairs.v3"];
const MAX_REPORT_BYTES: u64 = 16 << 20;
const MAX_LINES_BYTES: u64 = 1 << 31;
/// The split read from the train-side pairs directory, and those read from the held-out one:
/// every jd file a head number is selected or scored on.
const VAL: &str = "val";
const HELD: [&str; 3] = ["test_time", "test_employer", "heldout_owner"];

pub struct Inputs<'a> {
    /// `qd-prep job-pairs`' train-side output directory (holds `val.jsonl`).
    pub pairs_dir: &'a Path,
    /// The sha256 its `report.json` must hash to (the `job-model-j2-pairs` ledger row's).
    pub pairs_report_sha256: &'a str,
    /// `qd-prep job-pairs`' held-out output directory.
    pub heldout_pairs_dir: &'a Path,
    /// The sha256 its `report.json` must hash to.
    pub heldout_report_sha256: &'a str,
    /// The directory to create; refused unless it carries a held-out marker.
    pub out_dir: &'a Path,
}

/// One cell's counts.
#[derive(Default)]
struct Cell {
    lines: u64,
    redaction_changed: u64,
    spans: BTreeMap<&'static str, u64>,
    text_refused_by_kind: BTreeMap<String, u64>,
    text_refused_by_field_kind: BTreeMap<String, u64>,
    title_location_refused_by_field_kind: BTreeMap<String, u64>,
    title_location_refused_lines: u64,
    changed_or_refused: u64,
}

impl Cell {
    fn to_json(&self) -> Value {
        json!({
            "lines": self.lines,
            "redaction_changed": self.redaction_changed,
            "spans_removed": self.spans,
            "text_refused_by_kind": self.text_refused_by_kind,
            "text_refused_by_field_kind": self.text_refused_by_field_kind,
            "title_location_refused_lines": self.title_location_refused_lines,
            "title_location_refused_by_field_kind": self.title_location_refused_by_field_kind,
            "changed_or_refused": self.changed_or_refused,
        })
    }
}

/// What the pools' screens do to one line.
struct Verdict {
    changed: bool,
    spans: [(&'static str, usize); 4],
    text_refusal: Option<(&'static str, Vec<String>)>,
    title_location: Option<Vec<String>>,
}

fn verdict(key: &str, description: &str, title: &str, location: &str) -> Verdict {
    let (changed, spans, text_refusal) = match text_screen(key, description) {
        Ok(r) => {
            let spans = [
                ("emails", r.emails),
                ("phones", r.phones),
                ("names", r.names),
                ("urls", r.urls),
            ];
            (spans.iter().any(|(_, n)| *n > 0), spans, None)
        }
        Err(e) => {
            // A refused line's spans are the redactor's, read again: the refusal says only why.
            let r = crate::redact::redact(description);
            let spans = [
                ("emails", r.emails),
                ("phones", r.phones),
                ("names", r.names),
                ("urls", r.urls),
            ];
            // Counted by field:kind as job_pool's refuse_gated counts them: one per kind.
            let field_kinds = match &e {
                Refusal::Residual { field, kinds } => {
                    kinds.iter().map(|k| format!("{field}:{k}")).collect()
                }
                Refusal::Secret { field, .. } => vec![format!("{field}:secret")],
                _ => Vec::new(),
            };
            (
                spans.iter().any(|(_, n)| *n > 0),
                spans,
                Some((e.kind(), field_kinds)),
            )
        }
    };
    let title_location = screen_title_location(title, location)
        .err()
        .map(|_| title_location_field_kinds(title, location));
    Verdict {
        changed,
        spans,
        text_refusal,
        title_location,
    }
}

fn add(cell: &mut Cell, v: &Verdict) {
    cell.lines += 1;
    cell.redaction_changed += u64::from(v.changed);
    for (k, n) in v.spans {
        *cell.spans.entry(k).or_default() += n as u64;
    }
    if let Some((kind, field_kinds)) = &v.text_refusal {
        *cell
            .text_refused_by_kind
            .entry((*kind).to_owned())
            .or_default() += 1;
        for fk in field_kinds {
            *cell
                .text_refused_by_field_kind
                .entry(fk.clone())
                .or_default() += 1;
        }
    }
    if let Some(kinds) = &v.title_location {
        cell.title_location_refused_lines += 1;
        for k in kinds {
            *cell
                .title_location_refused_by_field_kind
                .entry(k.clone())
                .or_default() += 1;
        }
    }
    let refused = v.text_refusal.is_some() || v.title_location.is_some();
    cell.changed_or_refused += u64::from(v.changed || refused);
}

/// A pinned pairs report: its bytes hash to `want` and its format is in [`PAIRS_FORMATS`].
fn pinned(dir: &Path, want: &str, what: &str) -> Result<(Value, String), String> {
    let bytes = files::read_bounded(&dir.join("report.json"), MAX_REPORT_BYTES, what)?;
    let got = sha256_hex(&bytes);
    if got != want {
        return Err(format!("{what} hashes to {got}, not the pinned {want}"));
    }
    let report: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{what}: {e}"))?;
    if !PAIRS_FORMATS.contains(&report["format"].as_str().unwrap_or("")) {
        return Err(format!("{what} is not {}", PAIRS_FORMATS.join(" or ")));
    }
    Ok((report, got))
}

fn str_field<'a>(line: &'a Value, k: &str, at: &str) -> Result<&'a str, String> {
    line[k]
        .as_str()
        .ok_or_else(|| format!("{at}: no string {k:?}"))
}

/// The cells one line counts in.
fn cells(split: &str, line: &Value, at: &str) -> Result<Vec<String>, String> {
    let mut c = vec![split.to_owned()];
    if split == "test_time" {
        let stratum = line["stratum"]
            .as_str()
            .filter(|s| ["known_employer", "new_employer"].contains(s))
            .ok_or_else(|| {
                format!("{at}: a test_time line has no known_employer/new_employer stratum")
            })?;
        c.push(format!("{split}/{stratum}"));
    }
    let uniform = line["uniform_sample"]
        .as_bool()
        .ok_or_else(|| format!("{at}: no bool \"uniform_sample\""))?;
    if uniform {
        let u: Vec<String> = c.iter().map(|x| format!("uniform/{x}")).collect();
        c.extend(u);
    }
    Ok(c)
}

/// `qd-prep job-heldout-redaction`. Returns a one-line summary.
pub fn run(io: &Inputs<'_>) -> Result<String, String> {
    check_held_out_path(io.out_dir).map_err(|e| format!("--out-dir: {e}"))?;
    check_held_out_path(io.heldout_pairs_dir).map_err(|e| format!("--heldout-pairs-dir: {e}"))?;
    let (pairs_report, pairs_sha) = pinned(io.pairs_dir, io.pairs_report_sha256, "pairs report")?;
    let (held_report, held_sha) = pinned(
        io.heldout_pairs_dir,
        io.heldout_report_sha256,
        "held-out pairs report",
    )?;
    let sources: Vec<(&Path, &Value, String, &str)> =
        std::iter::once((io.pairs_dir, &pairs_report, format!("{VAL}.jsonl"), VAL))
            .chain(
                HELD.iter()
                    .map(|s| (io.heldout_pairs_dir, &held_report, format!("{s}.jsonl"), *s)),
            )
            .collect();
    let mut cells_out: BTreeMap<String, Cell> = BTreeMap::new();
    let mut files_read = serde_json::Map::new();
    for (dir, report, rel, split) in sources {
        let want = report["files"][&rel]["sha256"]
            .as_str()
            .ok_or_else(|| format!("the report beside {rel} records no sha256 for it"))?;
        let bytes = files::read_bounded(&dir.join(&rel), MAX_LINES_BYTES, &rel)?;
        let sha = sha256_hex(&bytes);
        if sha != want {
            return Err(format!("{rel} hashes to {sha}, not its report's {want}"));
        }
        let text = std::str::from_utf8(&bytes).map_err(|e| format!("{rel}: {e}"))?;
        let mut lines = 0u64;
        for (i, raw) in text.lines().enumerate() {
            let at = format!("{rel} line {}", i + 1);
            let line: Value = serde_json::from_str(raw).map_err(|e| format!("{at}: {e}"))?;
            if line["task"].as_str() != Some(JD_TASK) || line["split"].as_str() != Some(split) {
                return Err(format!("{at}: not a {JD_TASK} {split} line"));
            }
            let v = verdict(
                str_field(&line, "posting_key", &at)?,
                str_field(&line, "description", &at)?,
                str_field(&line, "title", &at)?,
                str_field(&line, "location", &at)?,
            );
            for c in cells(split, &line, &at)? {
                add(cells_out.entry(c).or_default(), &v);
            }
            lines += 1;
        }
        // A split with no lines still gets its cell, so a zero is a count, not an absence.
        cells_out.entry(split.to_owned()).or_default();
        files_read.insert(rel, json!({"sha256": sha, "lines": lines}));
    }
    let summary: Vec<String> = ["val", "test_time", "test_employer", "heldout_owner"]
        .iter()
        .map(|s| {
            let c = &cells_out[*s];
            format!(
                "{s} {}/{} changed or refused",
                c.changed_or_refused, c.lines
            )
        })
        .collect();
    let cells_json: serde_json::Map<String, Value> = cells_out
        .iter()
        .map(|(k, c)| (k.clone(), c.to_json()))
        .collect();
    let out = json!({
        "format": FORMAT,
        "inputs": {"pairs_report_sha256": pairs_sha, "heldout_report_sha256": held_sha,
                   "files": files_read},
        "screen": "vani_pool::text_screen (redaction, emptied check, residual and secret screens \
                   on the redacted description and the key) and job_pool::screen_title_location; \
                   no door",
        "cells": cells_json,
        "note": "counts only: no key, text, value, label or option. Held-out lines stay raw for \
                 every head arm; these are the lines the pools' screens would have changed or \
                 refused (amendment_2026_11_11_j3_pool text).",
    });
    files::write_new_dir(io.out_dir, |dir| {
        let p = dir.join("report.json");
        files::write_synced_new(&p, out.to_string().as_bytes())?;
        set_read_only(&p)
    })?;
    Ok(format!(
        "qd-prep job-heldout-redaction: {} -> {}",
        summary.join("; "),
        io.out_dir.display()
    ))
}

#[cfg(test)]
#[path = "job_heldout_redaction_tests.rs"]
mod tests;
