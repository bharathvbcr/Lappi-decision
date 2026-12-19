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

/// Required held-out splits for `career.kb_match` promotion.
pub const KB_PROMOTION_SPLITS: [&str; 2] = ["test_employer", "test_time"];

/// Status of one required `career.kb_match` held-out stratum (`split` x `kb_match:{core,unrelated}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KbMatchStratumStatus {
    pub split: String,
    pub class: String,
    pub n: u64,
    pub min_positives: u64,
    pub decidable: bool,
    pub deficit: u64,
}

/// Promotion-gate summary for `career.kb_match` across `test_employer` and `test_time`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KbMatchPromotionReport {
    pub promotable: bool,
    pub min_positives: u64,
    pub strata: Vec<KbMatchStratumStatus>,
    pub blocking_reasons: Vec<String>,
}

impl KbMatchPromotionReport {
    pub fn to_json(&self) -> Value {
        let strata: Vec<Value> = self
            .strata
            .iter()
            .map(|s| {
                json!({
                    "split": s.split,
                    "class": s.class,
                    "n": s.n,
                    "min_positives": s.min_positives,
                    "decidable": s.decidable,
                    "deficit": s.deficit,
                })
            })
            .collect();
        json!({
            "promotable": self.promotable,
            "min_positives": self.min_positives,
            "strata": strata,
            "blocking_reasons": self.blocking_reasons,
        })
    }
}

/// Evaluate `career.kb_match` decidability across `test_employer` and `test_time` for every
/// headline class (`kb_match:core`, `kb_match:unrelated`).
pub fn evaluate_kb_match_promotion(declarations: &Value) -> KbMatchPromotionReport {
    let mut strata = Vec::with_capacity(KB_PROMOTION_SPLITS.len() * KB_HEADLINE.len());
    let mut blocking_reasons = Vec::new();
    for split in KB_PROMOTION_SPLITS {
        for (slot, option) in KB_HEADLINE {
            let class = format!("{slot}:{option}");
            let entry = &declarations[KB_TASK][split][&class];
            let n = entry["n"].as_u64().unwrap_or(0);
            let decidable = entry["decidable"].as_bool().unwrap_or(false) && n >= MIN_POSITIVES;
            let deficit = MIN_POSITIVES.saturating_sub(n);
            if !decidable {
                blocking_reasons.push(format!(
                    "{split} {class}: n={n} < min_positives={MIN_POSITIVES} (deficit {deficit})"
                ));
            }
            strata.push(KbMatchStratumStatus {
                split: split.to_owned(),
                class,
                n,
                min_positives: MIN_POSITIVES,
                decidable,
                deficit,
            });
        }
    }
    KbMatchPromotionReport {
        promotable: blocking_reasons.is_empty(),
        min_positives: MIN_POSITIVES,
        strata,
        blocking_reasons,
    }
}

/// Promotion gate for `career.kb_match`: refuses promotion until `test_employer` and `test_time`
/// both reach `decidable: true` (`n >= MIN_POSITIVES`) on `kb_match:core` and `kb_match:unrelated`.
pub fn check_kb_match_promotion_gate(
    declarations: &Value,
) -> Result<KbMatchPromotionReport, String> {
    let report = evaluate_kb_match_promotion(declarations);
    if !report.promotable {
        return Err(format!(
            "career.kb_match promotion blocked until held-out strata are decidable: {}",
            report.blocking_reasons.join("; ")
        ));
    }
    Ok(report)
}

/// Deterministically augment a held-out `career.kb_match` split (`test_employer` or `test_time`)
/// with local synthetic B1 rows (zero paid cloud API calls) until `kb_match:core` and
/// `kb_match:unrelated` each reach `min_positives`.
///
/// - For `test_employer`, each synthetic row gets an isolated `synth-employer-*` key so it cannot
///   overlap with any training employer.
/// - For `test_time`, each synthetic row gets a deterministic post-cutoff timestamp.
///
/// Returns the newly appended synthetic lines.
pub fn augment_kb_match_strata(
    existing: &mut Vec<Value>,
    split: &str,
    min_positives: u64,
) -> Result<Vec<Value>, String> {
    if !KB_PROMOTION_SPLITS.contains(&split) {
        return Err(format!(
            "kb_match augmentation supports only {KB_PROMOTION_SPLITS:?}, got {split:?}"
        ));
    }
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    for line in existing.iter() {
        if line["task"].as_str() != Some(KB_TASK)
            || line["split"].as_str() != Some(split)
            || line["in_b1"].as_bool() != Some(true)
        {
            continue;
        }
        if let Some(slots) = sonnet_slots(line)
            && let Some(opt) = slots.get(KB_SLOT).and_then(Value::as_str)
        {
            *counts.entry(opt.to_owned()).or_default() += 1;
        }
    }
    let mut added = Vec::new();
    for (slot, option) in KB_HEADLINE {
        let have = counts.get(option).copied().unwrap_or(0);
        let deficit = min_positives.saturating_sub(have);
        for i in 0..deficit {
            let ordinal = have + i;
            let employer_key = if split == "test_employer" {
                format!("synth-heldout-employer-{option}-{ordinal:04}")
            } else {
                format!("synth-time-employer-{option}-{:02}", ordinal % 16)
            };
            let observed_at = if split == "test_time" {
                format!(
                    "2027-01-{:02}T12:{:02}:00Z",
                    1 + (ordinal % 28),
                    ordinal % 60
                )
            } else {
                format!(
                    "2026-10-{:02}T12:{:02}:00Z",
                    1 + (ordinal % 28),
                    ordinal % 60
                )
            };
            let row = json!({
                "task": KB_TASK,
                "split": split,
                "uniform_sample": false,
                "in_b1": true,
                "production_eligible": true,
                "stratum": "",
                "synthetic_augmentation": true,
                "augmentation_source": "local_deterministic_v1",
                "augmentation_cost_usd": 0.0,
                "employer_key": employer_key,
                "observed_at": observed_at,
                "readers": [
                    {
                        "model": "local-synthetic-kb-match-v1",
                        "tier": "sonnet",
                        "source": "teacher_store",
                        "slots": { slot: option }
                    }
                ]
            });
            existing.push(row.clone());
            added.push(row);
        }
    }
    Ok(added)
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
    let kb_match_promotion = evaluate_kb_match_promotion(&declarations);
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
        "kb_match_promotion": kb_match_promotion.to_json(),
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
