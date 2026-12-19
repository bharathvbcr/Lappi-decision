//! The job model's decidability step: step 2 of `amendment_2026_11_11_j3_pool` (jd) and of
//! `amendment_2026_11_11_j2_kbmatch_floor` (kb_match), before any agreement or metric is read.
//!
//! **`qd-prep job-decidability`** ([`run`]) reads the held-out lines `qd-prep job-pairs` wrote
//! (`test_time` and `test_employer`, jd and kb_match), after checking that the held-out report
//! hashes to its pinned sha256 and each file to what that report records. It counts the
//! Sonnet-reference readings per cell, slot and option, exactly as `job-pairs` defines the
//! reference: the Sonnet teacher-store reader of the line, on uniform-sample keys for jd and on
//! B1 keys for kb_match. Cells:
//!
//! - jd: `test_time`, `test_time/known_employer`, `test_time/new_employer`, `test_employer`, and
//!   each again on B1 keys alone (`b1/…`);
//! - kb_match: `test_time` and `test_employer`, each pooled and by production eligibility
//!   (`/eligible`, `/not_eligible`, `/eligibility_unknown`).
//!
//! The pooled counts must equal the held-out report's `sonnet_reference_class_counts` key for
//! key, or the run is refused: two readers of one file must not disagree about what it holds.
//! Each headline class ([`JD_HEADLINE`], [`KB_HEADLINE`]) is then declared decidable or
//! undecidable per cell with its n, against [`MIN_POSITIVES`] (`metrics.decidability`).
//!
//! The output carries counts by cell, slot and option and nothing else: no key, text, agreement
//! or second reader. It is held-out evidence, so it is written only under a held-out path, mode
//! 0444, whole or not at all.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

use crate::files;
use crate::heldout::check_held_out_path;
use crate::job_pairs::{JD_TASK, KB_SLOT, KB_TASK, set_read_only};
use crate::sha256::sha256_hex;

/// A headline class needs this many Sonnet-reference positives in a cell to be decidable.
pub const MIN_POSITIVES: u64 = 100;
/// `metrics.headline[0]`'s decision-bearing jd classes, as (slot, option).
pub const JD_HEADLINE: [(&str, &str); 3] = [
    ("sponsorship", "no_sponsorship"),
    ("sponsorship", "citizenship_or_clearance_required"),
    ("role_fit", "strong_fit"),
];
/// `metrics.headline[0]`'s kb_match classes.
pub const KB_HEADLINE: [(&str, &str); 2] = [(KB_SLOT, "core"), (KB_SLOT, "unrelated")];
const SPLITS: [&str; 2] = ["test_time", "test_employer"];
const HELD_FORMATS: [&str; 2] = ["qd-job-pairs.v2", "qd-job-pairs.v3"];
const MAX_REPORT_BYTES: u64 = 16 << 20;
const MAX_LINES_BYTES: u64 = 1 << 31;

pub struct Inputs<'a> {
    /// `qd-prep job-pairs`' held-out output directory.
    pub heldout_pairs_dir: &'a Path,
    /// The sha256 its `report.json` must hash to (the `job-model-j2-pairs` ledger row's).
    pub heldout_report_sha256: &'a str,
    /// The directory to create; refused unless it carries a held-out marker.
    pub out_dir: &'a Path,
}

/// Counts by cell, slot and option.
type Counts = BTreeMap<String, BTreeMap<String, BTreeMap<String, u64>>>;

fn bump(counts: &mut Counts, cell: &str, slot: &str, option: &str) {
    *counts
        .entry(cell.to_owned())
        .or_default()
        .entry(slot.to_owned())
        .or_default()
        .entry(option.to_owned())
        .or_default() += 1;
}

/// The Sonnet teacher-store reader's slots on a line, if it has one. The one Sonnet reference
/// reader: J4's head trainer (`qd-heads`) reads val labels through it too.
pub fn sonnet_slots(line: &Value) -> Option<&serde_json::Map<String, Value>> {
    line["readers"]
        .as_array()?
        .iter()
        .find(|r| r["tier"] == "sonnet" && r["source"] == "teacher_store")?["slots"]
        .as_object()
}

/// The cells a line counts in, for `task` in `split`. `None`: the line is not a reference line.
fn cells(task: &str, split: &str, line: &Value) -> Result<Option<Vec<String>>, String> {
    let flag = |k: &str| {
        line[k]
            .as_bool()
            .ok_or_else(|| format!("a {task} {split} line has no bool {k:?}"))
    };
    if task == JD_TASK {
        if !flag("uniform_sample")? {
            return Ok(None);
        }
        let mut c = vec![split.to_owned()];
        if split == "test_time" {
            let stratum = line["stratum"]
                .as_str()
                .filter(|s| ["known_employer", "new_employer"].contains(s))
                .ok_or("a jd test_time line has no known_employer/new_employer stratum")?;
            c.push(format!("{split}/{stratum}"));
        }
        if flag("in_b1")? {
            let b1: Vec<String> = c.iter().map(|x| format!("b1/{x}")).collect();
            c.extend(b1);
        }
        Ok(Some(c))
    } else {
        if !flag("in_b1")? {
            return Ok(None);
        }
        let eligibility = match &line["production_eligible"] {
            Value::Bool(true) => "eligible",
            Value::Bool(false) => "not_eligible",
            Value::Null => "eligibility_unknown",
            _ => {
                return Err(format!(
                    "a kb_match {split} line's production_eligible is not a bool or null"
                ));
            }
        };
        Ok(Some(vec![
            split.to_owned(),
            format!("{split}/{eligibility}"),
        ]))
    }
}

/// The headline declarations: every headline class in every cell of its task, with its n.
fn declare(counts: &BTreeMap<&str, Counts>) -> Value {
    let mut out = serde_json::Map::new();
    for (task, headline) in [(JD_TASK, &JD_HEADLINE[..]), (KB_TASK, &KB_HEADLINE[..])] {
        let mut cells = serde_json::Map::new();
        for (cell, slots) in &counts[task] {
            let mut classes = serde_json::Map::new();
            for (slot, option) in headline {
                let n = slots
                    .get(*slot)
                    .and_then(|o| o.get(*option))
                    .copied()
                    .unwrap_or(0);
                classes.insert(
                    format!("{slot}:{option}"),
                    json!({"n": n, "decidable": n >= MIN_POSITIVES}),
                );
            }
            cells.insert(cell.clone(), Value::Object(classes));
        }
        out.insert(task.to_owned(), Value::Object(cells));
    }
    Value::Object(out)
}

/// `qd-prep job-decidability`. Returns a one-line summary of decidable cells.
pub fn run(io: &Inputs<'_>) -> Result<String, String> {
    check_held_out_path(io.out_dir).map_err(|e| format!("--out-dir: {e}"))?;
    check_held_out_path(io.heldout_pairs_dir).map_err(|e| format!("--heldout-pairs-dir: {e}"))?;
    let report_bytes = files::read_bounded(
        &io.heldout_pairs_dir.join("report.json"),
        MAX_REPORT_BYTES,
        "held-out pairs report",
    )?;
    let got = sha256_hex(&report_bytes);
    if got != io.heldout_report_sha256 {
        return Err(format!(
            "the held-out pairs report hashes to {got}, not the pinned {}",
            io.heldout_report_sha256
        ));
    }
    let report: Value =
        serde_json::from_slice(&report_bytes).map_err(|e| format!("held-out pairs report: {e}"))?;
    if !HELD_FORMATS.contains(&report["format"].as_str().unwrap_or("")) {
        return Err(format!(
            "the held-out pairs report is not {}",
            HELD_FORMATS.join(" or ")
        ));
    }
    let mut counts: BTreeMap<&str, Counts> = BTreeMap::new();
    let mut pooled: BTreeMap<String, u64> = BTreeMap::new();
    let mut files_read = serde_json::Map::new();
    for task in [JD_TASK, KB_TASK] {
        let task_counts = counts.entry(task).or_default();
        for split in SPLITS {
            let rel = if task == JD_TASK {
                format!("{split}.jsonl")
            } else {
                format!("kb_match/{split}.jsonl")
            };
            let want = report["files"][&rel]["sha256"]
                .as_str()
                .ok_or_else(|| format!("the held-out pairs report records no sha256 for {rel}"))?;
            let bytes =
                files::read_bounded(&io.heldout_pairs_dir.join(&rel), MAX_LINES_BYTES, &rel)?;
            let sha = sha256_hex(&bytes);
            if sha != want {
                return Err(format!("{rel} hashes to {sha}, not the report's {want}"));
            }
            let text = std::str::from_utf8(&bytes).map_err(|e| format!("{rel}: {e}"))?;
            let mut lines = 0u64;
            for (i, raw) in text.lines().enumerate() {
                let line: Value =
                    serde_json::from_str(raw).map_err(|e| format!("{rel} line {}: {e}", i + 1))?;
                if line["task"].as_str() != Some(task) || line["split"].as_str() != Some(split) {
                    return Err(format!("{rel} line {}: not a {task} {split} line", i + 1));
                }
                lines += 1;
                let Some(cs) =
                    cells(task, split, &line).map_err(|e| format!("{rel} line {}: {e}", i + 1))?
                else {
                    continue;
                };
                let Some(slots) = sonnet_slots(&line) else {
                    continue;
                };
                for (slot, value) in slots {
                    let option = value.as_str().ok_or_else(|| {
                        format!("{rel} line {}: a slot value is not a string", i + 1)
                    })?;
                    for c in &cs {
                        bump(task_counts, c, slot, option);
                    }
                    *pooled
                        .entry(format!("{task}:{split}:{slot}:{option}"))
                        .or_default() += 1;
                }
            }
            files_read.insert(rel, json!({"sha256": sha, "lines": lines}));
        }
    }
    let recorded: BTreeMap<String, u64> = report["sonnet_reference_class_counts"]
        .as_object()
        .ok_or("the held-out pairs report has no sonnet_reference_class_counts")?
        .iter()
        .map(|(k, v)| {
            v.as_u64()
                .map(|n| (k.clone(), n))
                .ok_or_else(|| "a recorded reference count is not a count".to_owned())
        })
        .collect::<Result<_, _>>()?;
    if recorded != pooled {
        return Err(
            "the pooled Sonnet-reference counts differ from the held-out report's \
             sonnet_reference_class_counts; nothing is declared"
                .into(),
        );
    }
    let declarations = declare(&counts);
    let decidable: Vec<String> = declarations
        .as_object()
        .into_iter()
        .flatten()
        .flat_map(|(task, cells)| {
            cells
                .as_object()
                .into_iter()
                .flatten()
                .flat_map(move |(cell, classes)| {
                    classes
                        .as_object()
                        .into_iter()
                        .flatten()
                        .filter(|(_, d)| d["decidable"] == true)
                        .map(move |(class, _)| format!("{task}:{cell}:{class}"))
                })
        })
        .collect();
    let out = json!({
        "format": "qd-job-decidability.v1",
        "inputs": {"heldout_report_sha256": got, "files": files_read},
        "min_positives": MIN_POSITIVES,
        "reference": "the Sonnet teacher-store reader of each line: uniform-sample keys (jd), \
                      B1 keys (kb_match)",
        "counts": counts,
        "declarations": declarations,
        "note": "counts by cell, slot and option only: no key, text, agreement or second reader",
    });
    files::write_new_dir(io.out_dir, |dir| {
        let p = dir.join("report.json");
        files::write_synced_new(&p, out.to_string().as_bytes())?;
        set_read_only(&p)
    })?;
    Ok(format!(
        "qd-prep job-decidability: {} decidable headline cells -> {}",
        decidable.len(),
        io.out_dir.display()
    ))
}

#[cfg(test)]
#[path = "job_decidability_tests.rs"]
mod tests;
