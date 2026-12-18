//! The J4 synthetic floor (`labels.synthetic_floor`, `amendment_2026_11_14_j4_synthetic_floor`):
//! the career generator, seed 20261111, run at the smallest `rows_per_template` R* at which every
//! (slot, class) cell of the four jd slots holds at least 200 distinct rendered contexts.
//!
//! **`qd-prep job-floor`** ([`run`]) calls [`synth_career::generate`] and enforces both
//! content-level decontamination against the pinned held-out [`PostingDoor`] (screening both
//! full and header-stripped contexts before writing `rows.jsonl`) and a char n-gram linear
//! [`synth::leak_probe`] over the surviving drafts at R*. Rows are prefix-stable in R
//! (`scope_for` keys a row on seed, family, template and r only), so the driver steps R upward
//! by 1 from the config's minimum and stops at the first R where every cell is full after
//! decontamination.
//!
//! * **Distinct** is the sha256 of the context bytes, the `Target roles:` header included,
//!   counted per cell after exact duplicates are removed (the first in generation order is kept).
//!   A header-stripped count is reported beside it, never used.
//! * **Cross-class collision:** one context under two classes of one slot refuses the build.
//! * **Unreachable:** if R passes the config's maximum or a run passes `max_rows`, nothing is
//!   written and the error carries the per-cell counts (counts only), so it can be ledgered.
//! * **Overshoot** above the minimum is recorded, never trimmed.
//!
//! Output (`qd-job-floor.v1`): `rows.jsonl` (family, slot, class index, class, template, r,
//! context, context_sha256) and a counts-only `report.json`, written whole or not at all, mode
//! 0444. The config must hash to the sha256 the caller pins and holds no key this entry does not
//! know; the generator's `Config` is built from its seed and R only.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use serde_json::{Value, json};

use crate::decisions::Gold;
use crate::files;
use crate::heldout::refuse_training_input;
use crate::job_pairs::set_read_only;
use crate::job_pool::pinned_door;
use crate::posting_door::{self, PostingDoor};
use crate::sha256::sha256_hex;
use crate::synth::{self, Config, Draft, Kind, Probe};
use crate::synth_career;

pub const FORMAT: &str = "qd-job-floor.v1";
pub const CONFIG_FORMAT: &str = "qd-job-floor-config.v1";
const MAX_CONFIG_BYTES: u64 = 1 << 20;
const HEADER_PREFIX: &str = "Target roles: ";
/// Every key the config must carry, and the only keys it may carry.
const CONFIG_KEYS: [&str; 11] = [
    "distinct",
    "format",
    "generator",
    "kind",
    "max_rows",
    "min_distinct_per_cell",
    "output_format",
    "registered_by",
    "rows_per_template_max",
    "rows_per_template_min",
    "seed",
];

/// The floor config, `data/synth/career-floor-j4-2026-11-14.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FloorConfig {
    pub seed: u64,
    pub min_distinct_per_cell: usize,
    pub rows_per_template_min: usize,
    pub rows_per_template_max: usize,
    pub max_rows: usize,
}

fn uint(v: &Value, k: &str) -> Result<u64, String> {
    v[k].as_u64()
        .ok_or_else(|| format!("floor config: {k} is not a non-negative integer"))
}

fn usize_of(v: &Value, k: &str) -> Result<usize, String> {
    usize::try_from(uint(v, k)?).map_err(|e| format!("floor config: {k}: {e}"))
}

/// Parse the config, refusing a missing or unknown key, a wrong format or kind, and bounds past
/// the generator's own ([`synth::MAX_ROWS_PER_TEMPLATE`], [`synth::MAX_ROWS`]).
pub fn parse_config(bytes: &[u8]) -> Result<FloorConfig, String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| format!("floor config: {e}"))?;
    let obj = v.as_object().ok_or("floor config: not a JSON object")?;
    let keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    let known: BTreeSet<&str> = CONFIG_KEYS.into_iter().collect();
    if let Some(k) = keys.difference(&known).next() {
        return Err(format!("floor config: unknown key {k:?}"));
    }
    if let Some(k) = known.difference(&keys).next() {
        return Err(format!("floor config: missing key {k:?}"));
    }
    if v["format"].as_str() != Some(CONFIG_FORMAT) {
        return Err(format!("floor config: format is not {CONFIG_FORMAT}"));
    }
    if v["kind"].as_str() != Some("career") {
        return Err("floor config: kind is not career".into());
    }
    if v["output_format"].as_str() != Some(FORMAT) {
        return Err(format!("floor config: output_format is not {FORMAT}"));
    }
    let c = FloorConfig {
        seed: uint(&v, "seed")?,
        min_distinct_per_cell: usize_of(&v, "min_distinct_per_cell")?,
        rows_per_template_min: usize_of(&v, "rows_per_template_min")?,
        rows_per_template_max: usize_of(&v, "rows_per_template_max")?,
        max_rows: usize_of(&v, "max_rows")?,
    };
    if c.min_distinct_per_cell < 1 {
        return Err("floor config: min_distinct_per_cell must be at least 1".into());
    }
    if c.rows_per_template_min < 1 || c.rows_per_template_min > c.rows_per_template_max {
        return Err(
            "floor config: rows_per_template_min must be in 1..=rows_per_template_max".into(),
        );
    }
    if c.rows_per_template_max > synth::MAX_ROWS_PER_TEMPLATE {
        return Err(format!(
            "floor config: rows_per_template_max is above the generator's {}",
            synth::MAX_ROWS_PER_TEMPLATE
        ));
    }
    if c.max_rows < 1 || c.max_rows > synth::MAX_ROWS {
        return Err(format!(
            "floor config: max_rows must be in 1..={}",
            synth::MAX_ROWS
        ));
    }
    Ok(c)
}

/// The generator's config from the seed and R only, with standard career leak-probe parameters
/// used to evaluate surviving floor drafts at R*.
fn generator_config(seed: u64, rows_per_template: usize) -> Config {
    Config {
        kind: Kind::Career,
        seed,
        rows_per_template,
        val_templates_per_class: 1,
        heldout_templates_per_class: 0,
        injection_rate: 0.0,
        ngram_n: posting_door::NGRAM_N as u32,
        containment_threshold: posting_door::CONTAINMENT_THRESHOLD,
        target_sha256: BTreeMap::new(),
        probe: Probe {
            n_min: 3,
            n_max: 5,
            dim: 1 << 14,
            max_iter: 300,
            tol: 1e-4,
            lr: 0.05,
            l2_grid: vec![1e-4, 1e-3, 1e-2],
            max_val_accuracy: 0.95,
            report_only: BTreeMap::new(),
        },
        tools: None,
        route: None,
        slot_contract: None,
    }
}

/// One floor row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FloorRow {
    pub family: String,
    pub slot: String,
    pub class_index: usize,
    pub class: String,
    pub template: String,
    pub r: usize,
    pub context: String,
    pub context_sha256: String,
}

/// Drafts as floor rows. The generator emits each (family, template) as one block of exactly
/// `rows_per_template` rows, r = 0, 1, …; `r` is the position in the block, and a block of any
/// other length is refused.
pub fn rows_from_drafts(
    drafts: &[Draft],
    rows_per_template: usize,
) -> Result<Vec<FloorRow>, String> {
    let mut out = Vec::with_capacity(drafts.len());
    let mut i = 0;
    while i < drafts.len() {
        let (fam, tpl) = (drafts[i].family_id, drafts[i].template.as_str());
        let mut j = i;
        while j < drafts.len() && drafts[j].family_id == fam && drafts[j].template == tpl {
            j += 1;
        }
        if j - i != rows_per_template {
            return Err(format!(
                "{fam} template {tpl}: a block of {} rows, not rows_per_template {rows_per_template}",
                j - i
            ));
        }
        for (r, d) in drafts[i..j].iter().enumerate() {
            let class_index = match d.gold {
                Gold::Option(k) => k,
                Gold::Noul => return Err(format!("{fam} template {tpl}: a noul row")),
            };
            let class = d
                .options
                .get(class_index)
                .ok_or_else(|| format!("{fam} template {tpl}: gold {class_index} has no option"))?
                .clone();
            out.push(FloorRow {
                family: fam.to_owned(),
                slot: d.slot_name.to_owned(),
                class_index,
                class,
                template: tpl.to_owned(),
                r,
                context_sha256: sha256_hex(d.context.as_bytes()),
                context: d.context.clone(),
            });
        }
        i = j;
    }
    Ok(out)
}

/// The floor rows at R.
pub fn rows_at(seed: u64, rows_per_template: usize) -> Result<Vec<FloorRow>, String> {
    let generated = synth_career::generate(&generator_config(seed, rows_per_template))?;
    rows_from_drafts(&generated.drafts, rows_per_template)
}

/// The context with a leading `Target roles: …` header line and its blank line removed.
pub fn strip_header(context: &str) -> &str {
    if context.starts_with(HEADER_PREFIX)
        && let Some(at) = context.find("\n\n")
    {
        return &context[at + 2..];
    }
    context
}

/// One (slot, class) cell's counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cell {
    /// Rows the generator wrote.
    pub rows: usize,
    /// Distinct contexts (the registered count).
    pub distinct: usize,
    /// Distinct contexts with the header line stripped (reported only).
    pub distinct_header_stripped: usize,
}

/// Every (slot, class) cell of the fixture, in fixture order, at zero.
fn empty_cells() -> Result<BTreeMap<(String, String), Cell>, String> {
    let mut cells = BTreeMap::new();
    for spec in synth_career::fixture()? {
        for o in &spec.options {
            cells.insert((spec.slot.clone(), o.clone()), Cell::default());
        }
    }
    Ok(cells)
}

/// One cell's distinct context hashes, as written and with the header line stripped.
type DistinctSets<'a> = (BTreeSet<&'a str>, BTreeSet<String>);

/// Per-cell counts over `rows`, refusing one context under two classes of one slot, and a row
/// whose (slot, class) is not a fixture cell.
pub fn tally(rows: &[FloorRow]) -> Result<BTreeMap<(String, String), Cell>, String> {
    let mut cells = empty_cells()?;
    let mut class_of: HashMap<(&str, &str), &str> = HashMap::new();
    let mut seen: BTreeMap<(String, String), DistinctSets<'_>> = BTreeMap::new();
    for row in rows {
        if let Some(prev) = class_of.insert((&row.slot, &row.context_sha256), &row.class)
            && prev != row.class
        {
            return Err(format!(
                "cross-class collision in slot {}: one context under classes {prev:?} and {:?}",
                row.slot, row.class
            ));
        }
        let key = (row.slot.clone(), row.class.clone());
        let cell = cells.get_mut(&key).ok_or_else(|| {
            format!(
                "slot {} class {:?} is not a fixture cell",
                row.slot, row.class
            )
        })?;
        cell.rows += 1;
        let entry = seen.entry(key).or_default();
        entry.0.insert(&row.context_sha256);
        entry
            .1
            .insert(sha256_hex(strip_header(&row.context).as_bytes()));
    }
    for (key, (d, s)) in seen {
        if let Some(cell) = cells.get_mut(&key) {
            cell.distinct = d.len();
            cell.distinct_header_stripped = s.len();
        }
    }
    Ok(cells)
}

/// `rows` without exact duplicates (same slot, class and context): the first in generation
/// order is kept.
pub fn dedupe(rows: Vec<FloorRow>) -> Vec<FloorRow> {
    let mut seen: BTreeSet<(String, String, String)> = BTreeSet::new();
    rows.into_iter()
        .filter(|r| seen.insert((r.slot.clone(), r.class.clone(), r.context_sha256.clone())))
        .collect()
}

fn cells_json(cells: &BTreeMap<(String, String), Cell>, full: bool) -> Value {
    let mut out = serde_json::Map::new();
    for ((slot, class), c) in cells {
        let v = if full {
            json!({"rows": c.rows, "distinct": c.distinct,
                   "distinct_header_stripped": c.distinct_header_stripped})
        } else {
            json!(c.distinct)
        };
        out.entry(slot.clone())
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .map(|m| m.insert(class.clone(), v));
    }
    Value::Object(out)
}

/// Counts-only decontamination summary for a floor build. Never holds held-out keys or text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decontamination {
    pub held_out_postings: usize,
    pub screened_rows: usize,
    pub admitted_rows: usize,
    pub refused_rows: usize,
    pub refused_full: usize,
    pub refused_header_stripped: usize,
    pub refused_by_kind: BTreeMap<String, usize>,
}

/// Screen one synthetic floor context against `door` on both the full context and the
/// header-stripped context. Returns `Err((refusal_kind, via_header_stripped))` without leaking
/// any held-out posting key or text.
pub fn screen_context(door: &PostingDoor, context: &str) -> Result<(), (&'static str, bool)> {
    // Empty key cannot match any held-out posting key (PostingDoor forbids empty keys), so
    // screening judges content only.
    if let Err(r) = door.check("", context) {
        return Err((r.kind(), false));
    }
    let stripped = strip_header(context);
    if stripped != context
        && let Err(r) = door.check("", stripped)
    {
        return Err((r.kind(), true));
    }
    Ok(())
}

/// Run the char n-gram leak probe over surviving floor drafts at `r_star`. Fails closed if any
/// family's probe runs and exceeds the bound.
fn run_leak_probe(seed: u64, r_star: usize, drafts: &[Draft]) -> Result<Value, String> {
    let pcfg = generator_config(seed, r_star);
    let assembled = synth::assemble(&pcfg, drafts)?;
    let families: BTreeSet<&str> = drafts.iter().map(|d| d.family_id).collect();
    let mut per_family = serde_json::Map::new();
    let mut any_not_run = false;
    let mut over_bound = Vec::new();
    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    for family in families {
        let rows: Vec<&crate::decisions::Candidate> = assembled
            .candidates
            .iter()
            .filter(|c| c.family_id == family)
            .collect();
        let probe = synth::leak_probe(&pcfg, family, &rows, threads)?;
        if probe.get("state") != Some(&json!("ran")) {
            any_not_run = true;
        }
        if probe.get("passed") == Some(&Value::Bool(false)) {
            over_bound.push(family.to_owned());
        }
        per_family.insert(family.to_owned(), probe);
    }
    if !over_bound.is_empty() {
        return Err(format!(
            "leak probe over its bound ({}) for {over_bound:?}",
            pcfg.probe.max_val_accuracy
        ));
    }
    if any_not_run {
        Ok(json!({
            "state": "not_run",
            "reason": "at least one family had insufficient rows to fit or score the leak probe",
            "per_family": per_family,
        }))
    } else {
        Ok(json!({
            "state": "ran",
            "passed": true,
            "bound": pcfg.probe.max_val_accuracy,
            "per_family": per_family,
        }))
    }
}

/// The built floor: R*, the rows written, the counts at R* and R*−1, decontamination counts,
/// and measured leak-probe results.
pub struct Floor {
    pub r_star: usize,
    pub generated_rows: usize,
    pub rows: Vec<FloorRow>,
    pub cells: BTreeMap<(String, String), Cell>,
    /// Counts at R*−1, or `None` when R* is the config's minimum.
    pub cells_before: Option<BTreeMap<(String, String), Cell>>,
    pub decontamination: Decontamination,
    pub leak_probe: Value,
}

/// Step R from the config's minimum until every cell holds `min_distinct_per_cell` distinct
/// decontaminated contexts. Fails closed (counts only in the error) if R passes its maximum or
/// a run passes `max_rows`.
pub fn build(c: &FloorConfig, door: &PostingDoor) -> Result<Floor, String> {
    let mut before: Option<BTreeMap<(String, String), Cell>> = None;
    let mut screen_cache: HashMap<String, Result<(), (&'static str, bool)>> = HashMap::new();
    for r in c.rows_per_template_min..=c.rows_per_template_max {
        let generated = synth_career::generate(&generator_config(c.seed, r))?;
        let raw_rows = rows_from_drafts(&generated.drafts, r)?;
        if raw_rows.len() > c.max_rows {
            return Err(format!(
                "unreachable: R={r} generates {} rows, above max_rows {}; counts at R-1: {}",
                raw_rows.len(),
                c.max_rows,
                before
                    .as_ref()
                    .map_or(Value::Null, |b| cells_json(b, false))
            ));
        }
        let generated_rows = raw_rows.len();
        let mut decon = Decontamination {
            held_out_postings: door.len(),
            screened_rows: generated_rows,
            ..Default::default()
        };
        let mut clean_rows = Vec::with_capacity(generated_rows);
        let mut clean_drafts = Vec::with_capacity(generated_rows);
        for (row, draft) in raw_rows.into_iter().zip(generated.drafts) {
            let verdict = *screen_cache
                .entry(row.context_sha256.clone())
                .or_insert_with(|| screen_context(door, &row.context));
            match verdict {
                Ok(()) => {
                    decon.admitted_rows += 1;
                    clean_rows.push(row);
                    clean_drafts.push(draft);
                }
                Err((kind, via_stripped)) => {
                    decon.refused_rows += 1;
                    if via_stripped {
                        decon.refused_header_stripped += 1;
                    } else {
                        decon.refused_full += 1;
                    }
                    *decon.refused_by_kind.entry(kind.to_owned()).or_default() += 1;
                }
            }
        }
        let cells = tally(&clean_rows)?;
        if cells
            .values()
            .all(|x| x.distinct >= c.min_distinct_per_cell)
        {
            let rows = dedupe(clean_rows);
            let after = tally(&rows)?;
            if after.iter().any(|(k, x)| x.distinct != cells[k].distinct) {
                return Err("dedupe changed a distinct count".into());
            }
            let leak_probe = run_leak_probe(c.seed, r, &clean_drafts)?;
            return Ok(Floor {
                r_star: r,
                generated_rows,
                rows,
                cells,
                cells_before: before,
                decontamination: decon,
                leak_probe,
            });
        }
        before = Some(cells);
    }
    Err(format!(
        "unreachable: no R in {}..={} gives every cell {} distinct contexts; counts at R={}: {}",
        c.rows_per_template_min,
        c.rows_per_template_max,
        c.min_distinct_per_cell,
        c.rows_per_template_max,
        before
            .as_ref()
            .map_or(Value::Null, |b| cells_json(b, false))
    ))
}

/// The rows file, one JSON object per line.
pub fn rows_jsonl(rows: &[FloorRow]) -> String {
    let mut out = String::new();
    for r in rows {
        out.push_str(
            &json!({"family": r.family, "slot": r.slot, "class_index": r.class_index,
                    "class": r.class, "template": r.template, "r": r.r,
                    "context": r.context, "context_sha256": r.context_sha256})
            .to_string(),
        );
        out.push('\n');
    }
    out
}

/// The counts-only report.
pub fn report(
    floor: &Floor,
    config: &FloorConfig,
    config_sha256: &str,
    split_report_sha256: &str,
    signatures_sha256: &str,
    rows_sha256: &str,
) -> Value {
    let mut header: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for r in &floor.rows {
        let e = header.entry(r.slot.as_str()).or_default();
        if r.context.starts_with(HEADER_PREFIX) {
            e.0 += 1;
        } else {
            e.1 += 1;
        }
    }
    let header_share: serde_json::Map<String, Value> = header
        .iter()
        .map(|(s, (w, wo))| {
            (
                (*s).to_owned(),
                json!({"with_header": w, "without_header": wo}),
            )
        })
        .collect();
    json!({
        "format": FORMAT,
        "config_sha256": config_sha256,
        "fixture_sha256": synth_career::FIXTURE_SHA256,
        "seed": config.seed,
        "min_distinct_per_cell": config.min_distinct_per_cell,
        "r_star": floor.r_star,
        "generated_rows": floor.generated_rows,
        "rows": floor.rows.len(),
        "cells_at_r_star": cells_json(&floor.cells, true),
        "distinct_at_r_star_minus_1": floor.cells_before.as_ref().map_or(Value::Null, |b| cells_json(b, false)),
        "header_share_per_slot": header_share,
        "split": "train",
        "leak_probe": floor.leak_probe,
        "decontamination": {
            "state": "ran",
            "passed": true,
            "split_report_sha256": split_report_sha256,
            "signatures_sha256": signatures_sha256,
            "held_out_postings": floor.decontamination.held_out_postings,
            "ngram_n": posting_door::NGRAM_N,
            "containment_threshold": posting_door::CONTAINMENT_THRESHOLD,
            "jaccard_threshold": posting_door::JACCARD_THRESHOLD,
            "num_perm": posting_door::NUM_PERM,
            "checks": ["full_context", "header_stripped_context"],
            "screened_rows": floor.decontamination.screened_rows,
            "admitted_rows": floor.decontamination.admitted_rows,
            "refused_rows": floor.decontamination.refused_rows,
            "refused_full": floor.decontamination.refused_full,
            "refused_header_stripped": floor.decontamination.refused_header_stripped,
            "refused_by_kind": floor.decontamination.refused_by_kind,
        },
        "files": {"rows.jsonl": {"sha256": rows_sha256, "lines": floor.rows.len()}},
    })
}

pub struct Inputs<'a> {
    pub config: &'a Path,
    /// The sha256 the config must hash to (the floor amendment's).
    pub config_sha256: &'a str,
    /// `qd-prep job-split`'s output directory (`report.json`, `signatures.json`).
    pub split_dir: &'a Path,
    /// The sha256 its `report.json` must hash to.
    pub split_report_sha256: &'a str,
    pub out_dir: &'a Path,
}

/// `qd-prep job-floor`. Returns a one-line summary (counts only).
pub fn run(a: &Inputs<'_>) -> Result<String, String> {
    refuse_training_input(a.config, "--config")?;
    refuse_training_input(a.out_dir, "--out-dir")?;
    // The door first: with no usable held-out signature door no floor row is generated or written.
    let (door, signatures_sha256) = pinned_door(a.split_dir, a.split_report_sha256)?;
    let bytes = files::read_bounded(a.config, MAX_CONFIG_BYTES, "--config")?;
    let got = sha256_hex(&bytes);
    if got != a.config_sha256 {
        return Err(format!(
            "the floor config hashes to {got}, not the pinned {}",
            a.config_sha256
        ));
    }
    let config = parse_config(&bytes)?;
    let floor = build(&config, &door)?;
    let body = rows_jsonl(&floor.rows);
    let rows_sha256 = sha256_hex(body.as_bytes());
    let rep = report(
        &floor,
        &config,
        &got,
        a.split_report_sha256,
        &signatures_sha256,
        &rows_sha256,
    );
    files::write_new_dir(a.out_dir, |dir| {
        let rows_path = dir.join("rows.jsonl");
        files::write_synced_new(&rows_path, body.as_bytes())?;
        let rep_path = dir.join("report.json");
        files::write_synced_new(&rep_path, format!("{rep}\n").as_bytes())?;
        set_read_only(&rows_path)?;
        set_read_only(&rep_path)
    })?;
    Ok(format!(
        "job-floor: R*={} rows={} refused={} rows_sha256={rows_sha256} -> {}",
        floor.r_star,
        floor.rows.len(),
        floor.decontamination.refused_rows,
        a.out_dir.display()
    ))
}

#[cfg(test)]
#[path = "job_floor_tests.rs"]
mod tests;
