//! The J4 synthetic floor (`labels.synthetic_floor`, `amendment_2026_11_14_j4_synthetic_floor`):
//! the career generator, seed 20261111, run at the smallest `rows_per_template` R* at which every
//! (slot, class) cell of the four jd slots holds at least 200 distinct rendered contexts.
//!
//! **`qd-prep job-floor`** ([`run`]) calls [`synth_career::generate`] directly: no template split,
//! no option shuffle, no leak probe and no decontamination, because every floor row is train and
//! the registered rule names the generator, not the pool builder. Rows are prefix-stable in R
//! (`scope_for` keys a row on seed, family, template and r only), so the driver steps R upward
//! by 1 from the config's minimum and stops at the first R where every cell is full.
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

/// The generator's config from the seed and R only. `generate` reads no other field; the rest
/// are inert values no floor step uses (no split, probe or scan runs).
fn generator_config(seed: u64, rows_per_template: usize) -> Config {
    Config {
        kind: Kind::Career,
        seed,
        rows_per_template,
        val_templates_per_class: 0,
        heldout_templates_per_class: 0,
        injection_rate: 0.0,
        ngram_n: 0,
        containment_threshold: 0.0,
        target_sha256: BTreeMap::new(),
        probe: Probe {
            n_min: 0,
            n_max: 0,
            dim: 0,
            max_iter: 0,
            tol: 0.0,
            lr: 0.0,
            l2_grid: Vec::new(),
            max_val_accuracy: 0.0,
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

/// The built floor: R*, the rows written, and the counts at R* and R*−1.
pub struct Floor {
    pub r_star: usize,
    pub generated_rows: usize,
    pub rows: Vec<FloorRow>,
    pub cells: BTreeMap<(String, String), Cell>,
    /// Counts at R*−1, or `None` when R* is the config's minimum.
    pub cells_before: Option<BTreeMap<(String, String), Cell>>,
}

/// Step R from the config's minimum until every cell holds `min_distinct_per_cell` distinct
/// contexts. Fails closed (counts only in the error) if R passes its maximum or a run passes
/// `max_rows`.
pub fn build(c: &FloorConfig) -> Result<Floor, String> {
    let mut before: Option<BTreeMap<(String, String), Cell>> = None;
    for r in c.rows_per_template_min..=c.rows_per_template_max {
        let rows = rows_at(c.seed, r)?;
        if rows.len() > c.max_rows {
            return Err(format!(
                "unreachable: R={r} generates {} rows, above max_rows {}; counts at R-1: {}",
                rows.len(),
                c.max_rows,
                before
                    .as_ref()
                    .map_or(Value::Null, |b| cells_json(b, false))
            ));
        }
        let generated_rows = rows.len();
        let cells = tally(&rows)?;
        if cells
            .values()
            .all(|x| x.distinct >= c.min_distinct_per_cell)
        {
            let rows = dedupe(rows);
            let after = tally(&rows)?;
            if after.iter().any(|(k, x)| x.distinct != cells[k].distinct) {
                return Err("dedupe changed a distinct count".into());
            }
            return Ok(Floor {
                r_star: r,
                generated_rows,
                rows,
                cells,
                cells_before: before,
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
        "leak_probe": "not_run",
        "decontamination": "not_run",
        "files": {"rows.jsonl": {"sha256": rows_sha256, "lines": floor.rows.len()}},
    })
}

pub struct Inputs<'a> {
    pub config: &'a Path,
    /// The sha256 the config must hash to (the floor amendment's).
    pub config_sha256: &'a str,
    pub out_dir: &'a Path,
}

/// `qd-prep job-floor`. Returns a one-line summary (counts only).
pub fn run(a: &Inputs<'_>) -> Result<String, String> {
    refuse_training_input(a.config, "--config")?;
    refuse_training_input(a.out_dir, "--out-dir")?;
    let bytes = files::read_bounded(a.config, MAX_CONFIG_BYTES, "--config")?;
    let got = sha256_hex(&bytes);
    if got != a.config_sha256 {
        return Err(format!(
            "the floor config hashes to {got}, not the pinned {}",
            a.config_sha256
        ));
    }
    let config = parse_config(&bytes)?;
    let floor = build(&config)?;
    let body = rows_jsonl(&floor.rows);
    let rows_sha256 = sha256_hex(body.as_bytes());
    let rep = report(&floor, &config, &got, &rows_sha256);
    files::write_new_dir(a.out_dir, |dir| {
        let rows_path = dir.join("rows.jsonl");
        files::write_synced_new(&rows_path, body.as_bytes())?;
        let rep_path = dir.join("report.json");
        files::write_synced_new(&rep_path, format!("{rep}\n").as_bytes())?;
        set_read_only(&rows_path)?;
        set_read_only(&rep_path)
    })?;
    Ok(format!(
        "job-floor: R*={} rows={} rows_sha256={rows_sha256} -> {}",
        floor.r_star,
        floor.rows.len(),
        a.out_dir.display()
    ))
}

#[cfg(test)]
#[path = "job_floor_tests.rs"]
mod tests;
