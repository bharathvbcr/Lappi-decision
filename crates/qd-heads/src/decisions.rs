//! Step 11 order step 8: metrics, bootstrap, noise floors and the decisions row, from the
//! read-once records only (`amendment_2026_11_15_j4_step_11`, `amendment_2026_11_15_j4_decisions`;
//! Fable's Q4 ruling). Opens the records, the frozen rows and the pinned reports; never a held-out
//! line, a feature cache or a pairs file.
//!
//! Per-class numbers go to a mode-0444 report under `heldout/metrics/run-<n>/`; ledger rows carry
//! per-slot aggregates, cell n and flags, and the verdicts with the numbers they read.

use std::collections::{BTreeMap, HashMap};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_prep::files;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use serde_json::{Value, json};

use crate::heldout::{
    HEAD_ARMS, LedgerLine, frozen_line, head_frozen_kind, ledger_lines, manifest,
};
use crate::metrics::{
    CELLS, HEADLINE, Interval, MIN_POSITIVES, Reading, Row, SeedRec, TARGETS, cell_clusters, draws,
    in_cell, interval, parse_arm, parse_comparators, reader_metrics, resample_rows, seed_mean,
    seed_metrics, seed_range, threshold,
};
use crate::run::append_row;
use crate::score::{COMPARATORS_KIND, SCORES_KIND};

/// seed -> target -> headline class -> the val threshold (`None`: precision_unattainable_on_val).
pub type SlotThresholds = Vec<Vec<Vec<Option<f64>>>>;

pub const METRICS_KIND: &str = "job-model-j4-heldout-metrics";
pub const DECISIONS_KIND: &str = "job-model-j4-decisions";
pub const COMPARATOR_AGGREGATE_KIND: &str = "job-model-v2-d1-ultra-comparator-metrics";
pub const REPORT_FORMAT: &str = "qd-j4-heldout-metrics.v1";
pub const SETS: [&str; 2] = ["test_time", "test_employer"];
/// `noise_floor_and_comparisons` caps, in the comparison's units.
pub const CAP_MACRO_F1: f64 = 3.0;
pub const CAP_RECALL: f64 = 5.0;
pub const CAP_ECE: f64 = 0.02;
const MAX_RECORDS_BYTES: u64 = 1 << 30;

/// A side of a comparison.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Side {
    /// An arm's label: `<base>/<arm>` for heads and arm d, `a` for arm a.
    Arm(String),
    Haiku,
}

impl Side {
    fn label(&self) -> String {
        match self {
            Side::Arm(l) => l.clone(),
            Side::Haiku => "haiku".into(),
        }
    }
}

/// A compared metric.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Metric {
    MacroF1,
    EceCal,
    /// Per-class F1 of the slot's `h`-th headline class.
    F1(usize),
    /// Recall at precision 0.90 of the slot's `h`-th headline class.
    Recall90(usize),
}

impl Metric {
    fn name(self, headline: &[(usize, &str)]) -> String {
        match self {
            Metric::MacroF1 => "macro_f1".into(),
            Metric::EceCal => "ece_after_temperature".into(),
            Metric::F1(h) => format!("f1:{}", headline[h].1),
            Metric::Recall90(h) => format!("recall_at_p90:{}", headline[h].1),
        }
    }

    fn scale(self) -> f64 {
        match self {
            Metric::EceCal => 1.0,
            _ => 100.0,
        }
    }

    /// The registered cap; per-class F1 has none (`cap_note`).
    fn cap(self) -> Option<f64> {
        match self {
            Metric::MacroF1 => Some(CAP_MACRO_F1),
            Metric::Recall90(_) => Some(CAP_RECALL),
            Metric::EceCal => Some(CAP_ECE),
            Metric::F1(_) => None,
        }
    }

    /// Higher is better (ECE: lower is better).
    fn higher_better(self) -> bool {
        !matches!(self, Metric::EceCal)
    }
}

/// Seed-mean values of every metric on one multiset of records.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bundle {
    pub macro_f1: Option<f64>,
    pub ece_cal: Option<f64>,
    pub ece_ew15_cal: Option<f64>,
    pub ece_em15_cal: Option<f64>,
    pub f1: Vec<Option<f64>>,
    pub recall90: Vec<Option<f64>>,
}

impl Bundle {
    fn get(&self, m: Metric) -> Option<f64> {
        match m {
            Metric::MacroF1 => self.macro_f1,
            Metric::EceCal => self.ece_cal,
            Metric::F1(h) => self.f1.get(h).copied().flatten(),
            Metric::Recall90(h) => self.recall90.get(h).copied().flatten(),
        }
    }
}

/// One set's aligned records.
pub struct SetData {
    pub rows: Vec<Row>,
    pub arms: BTreeMap<String, Vec<Vec<SeedRec>>>,
    pub readers: Vec<(Reading, Reading)>,
}

/// Everything the decisions read.
pub struct World {
    pub specs: Vec<Spec>,
    pub sets: BTreeMap<String, SetData>,
    /// label -> slot -> seed -> target -> headline -> threshold.
    pub thresholds: BTreeMap<String, BTreeMap<String, SlotThresholds>>,
    /// (base, arm) -> slot -> selected-configuration val macro-F1 mean.
    pub val_f1: BTreeMap<(String, String), BTreeMap<String, f64>>,
    pub arm_d_branch: String,
    /// Line sha256 of every record-pass row read, and of the frozen rows.
    pub provenance: Value,
}

/// The slot's headline classes as (fixture option, name).
pub fn headline(spec: &Spec) -> Vec<(usize, &'static str)> {
    HEADLINE
        .iter()
        .filter(|(s, _)| *s == spec.slot)
        .filter_map(|(_, name)| {
            spec.options
                .iter()
                .position(|o| o == name)
                .map(|o| (o, *name))
        })
        .collect()
}

fn arm_bundle(
    idx: &[usize],
    seeds: &[Vec<SeedRec>],
    rows: &[Row],
    spec: &Spec,
    th: &[Vec<Vec<Option<f64>>>],
) -> (Bundle, Vec<Bundle>) {
    let hl: Vec<usize> = headline(spec).iter().map(|h| h.0).collect();
    let k = seeds.first().map_or(0, Vec::len);
    let per: Vec<Bundle> = (0..k)
        .map(|s| {
            let m = seed_metrics(idx, seeds, rows, s, spec.options.len(), &hl, &th[s]);
            Bundle {
                macro_f1: (!idx.is_empty() && m.macro_f1.is_finite()).then_some(m.macro_f1),
                ece_cal: m.ece_cal,
                ece_ew15_cal: m.ece_ew15_cal,
                ece_em15_cal: m.ece_em15_cal,
                f1: hl.iter().map(|&o| m.per_class_f1[o]).collect(),
                recall90: m.recall.iter().map(|r| r[0].0).collect(),
            }
        })
        .collect();
    (mean_bundle(&per, hl.len()), per)
}

fn mean_bundle(per: &[Bundle], h: usize) -> Bundle {
    let col = |f: &dyn Fn(&Bundle) -> Option<f64>| -> Option<f64> {
        seed_mean(&per.iter().map(f).collect::<Vec<_>>())
    };
    Bundle {
        macro_f1: col(&|b| b.macro_f1),
        ece_cal: col(&|b| b.ece_cal),
        ece_ew15_cal: col(&|b| b.ece_ew15_cal),
        ece_em15_cal: col(&|b| b.ece_em15_cal),
        f1: (0..h).map(|i| col(&|b| b.f1[i])).collect(),
        recall90: (0..h).map(|i| col(&|b| b.recall90[i])).collect(),
    }
}

fn haiku_bundle(idx: &[usize], set: &SetData, spec: &Spec) -> Bundle {
    let hl: Vec<usize> = headline(spec).iter().map(|h| h.0).collect();
    let haiku: Vec<Reading> = set.readers.iter().map(|r| r.1).collect();
    let m = reader_metrics(idx, &haiku, &set.rows, spec.options.len(), &hl);
    Bundle {
        macro_f1: (m.covered > 0 && m.macro_f1.is_finite()).then_some(m.macro_f1),
        ece_cal: None,
        ece_ew15_cal: None,
        ece_em15_cal: None,
        f1: hl.iter().map(|&o| m.per_class_f1[o]).collect(),
        recall90: vec![None; hl.len()],
    }
}

/// A record restriction within a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Restrict {
    All,
    HaikuCovered,
}

/// Minimum recommended cluster count for 80% power at two-sided alpha=0.05 on a 0.13 macro-F1
/// minimum detectable effect (`HANDOFF/job-model-lora-quick2-2026-11-19.md`).
pub const DEFAULT_MIN_CLUSTERS_FOR_POWER: usize = 30;

/// Cluster-level statistical power diagnostic for a held-out evaluation cell.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterPowerDiagnostic {
    pub cell: String,
    pub clusters: usize,
    pub min_required: usize,
    pub adequately_powered: bool,
    pub power_ratio: f64,
    pub minimum_detectable_effect_95: f64,
}

/// Required independent clusters for two-sided 80% power at alpha=0.05 given `target_mde` and
/// cluster-level outcome std `sigma`.
pub fn required_clusters_for_mde(target_mde: f64, sigma: f64) -> usize {
    if !(target_mde.is_finite() && target_mde > 0.0 && sigma.is_finite() && sigma > 0.0) {
        return DEFAULT_MIN_CLUSTERS_FOR_POWER;
    }
    // z_{0.975} + z_{0.80} = 1.95996 + 0.84162 = 2.80158
    let z = 2.801_58_f64;
    ((z * sigma / target_mde).powi(2)).ceil() as usize
}

/// Evaluate cluster statistical power for `cell` with `clusters` independent clusters.
pub fn evaluate_cluster_power(
    cell: &str,
    clusters: usize,
    min_required: usize,
) -> ClusterPowerDiagnostic {
    let min_req = min_required.max(1);
    let adequately_powered = clusters >= min_req;
    let power_ratio = (clusters as f64 / min_req as f64).min(1.0);
    // Conservative cluster-level std sigma=0.25 (worst-case binary/F1 variance upper bound).
    let minimum_detectable_effect_95 = if clusters == 0 {
        f64::INFINITY
    } else {
        2.801_58 * 0.25 / (clusters as f64).sqrt()
    };
    ClusterPowerDiagnostic {
        cell: cell.to_owned(),
        clusters,
        min_required: min_req,
        adequately_powered,
        power_ratio,
        minimum_detectable_effect_95,
    }
}

/// The cell's clusters and draws, and a lazy cache of seed-mean series.
pub struct Engine<'w> {
    pub w: &'w World,
    /// Per cell (CELLS order): cluster record lists and its draws.
    pub clusters: Vec<Vec<Vec<usize>>>,
    pub draws: Vec<Vec<Vec<usize>>>,
    pub cluster_ids: Vec<usize>,
    cache: HashMap<(Side, String, usize, Restrict, bool), Vec<Bundle>>,
}

impl<'w> Engine<'w> {
    pub fn new(w: &'w World) -> Result<Engine<'w>, String> {
        let mut clusters = Vec::new();
        let mut counts = Vec::new();
        for cell in CELLS {
            let set = w
                .sets
                .get(cell.1)
                .ok_or_else(|| format!("no records for {}", cell.1))?;
            let (ids, c) =
                cell_clusters(&set.rows, |r| in_cell(cell, cell.1, r.stratum.as_deref()));
            counts.push(ids.len());
            clusters.push(c);
        }
        let draws = draws(&counts);
        Ok(Engine {
            w,
            clusters,
            draws,
            cluster_ids: counts,
            cache: HashMap::new(),
        })
    }

    fn keep(
        &self,
        set: &SetData,
        slot: &str,
        restrict: Restrict,
        b1: bool,
    ) -> impl Fn(&Row) -> bool + use<> {
        let covered: Vec<bool> = set
            .readers
            .iter()
            .map(|r| matches!(r.1, Reading::Option(_)))
            .collect();
        let slot = slot.to_owned();
        let row_slot: HashMap<(usize, String), usize> = set
            .rows
            .iter()
            .enumerate()
            .map(|(i, r)| ((r.row, r.slot.clone()), i))
            .collect();
        move |r: &Row| {
            r.slot == slot
                && (!b1 || r.in_b1)
                && (restrict == Restrict::All
                    || row_slot
                        .get(&(r.row, r.slot.clone()))
                        .is_some_and(|&i| covered[i]))
        }
    }

    /// Record indices of the cell for a slot (point estimate).
    pub fn cell_rows(&self, cell: usize, slot: &str, restrict: Restrict, b1: bool) -> Vec<usize> {
        let set = &self.w.sets[CELLS[cell].1];
        let keep = self.keep(set, slot, restrict, b1);
        self.clusters[cell]
            .iter()
            .flatten()
            .copied()
            .filter(|&i| keep(&set.rows[i]))
            .collect()
    }

    fn bundle(
        &self,
        side: &Side,
        spec: &Spec,
        cell: usize,
        idx: &[usize],
    ) -> Result<(Bundle, Vec<Bundle>), String> {
        let set = &self.w.sets[CELLS[cell].1];
        match side {
            Side::Haiku => {
                let b = haiku_bundle(idx, set, spec);
                Ok((b.clone(), vec![b]))
            }
            Side::Arm(l) => {
                let seeds = set
                    .arms
                    .get(l)
                    .ok_or_else(|| format!("no records for {l}"))?;
                let th = &self.w.thresholds[l][&spec.slot];
                Ok(arm_bundle(idx, seeds, &set.rows, spec, th))
            }
        }
    }

    /// The point estimate: seed-mean bundle and per-seed bundles.
    pub fn point(
        &self,
        side: &Side,
        spec: &Spec,
        cell: usize,
        restrict: Restrict,
        b1: bool,
    ) -> Result<(Bundle, Vec<Bundle>, usize), String> {
        let idx = self.cell_rows(cell, &spec.slot, restrict, b1);
        let (m, per) = self.bundle(side, spec, cell, &idx)?;
        Ok((m, per, idx.len()))
    }

    /// The seed-mean bundle on every resample (cached).
    pub fn series(
        &mut self,
        side: &Side,
        spec: &Spec,
        cell: usize,
        restrict: Restrict,
        b1: bool,
    ) -> Result<&Vec<Bundle>, String> {
        let key = (side.clone(), spec.slot.clone(), cell, restrict, b1);
        if !self.cache.contains_key(&key) {
            let set = &self.w.sets[CELLS[cell].1];
            let keep = self.keep(set, &spec.slot, restrict, b1);
            let mut out = Vec::with_capacity(self.draws[cell].len());
            for d in &self.draws[cell] {
                let idx = resample_rows(d, &self.clusters[cell], &set.rows, &keep);
                out.push(self.bundle(side, spec, cell, &idx)?.0);
            }
            self.cache.insert(key.clone(), out);
        }
        Ok(&self.cache[&key])
    }
}

/// Whether every seed of `side` is precision_unattainable_on_val for headline `h`.
fn unattainable(w: &World, side: &Side, slot: &str, h: usize) -> bool {
    match side {
        Side::Haiku => false,
        Side::Arm(l) => w.thresholds[l][slot].iter().all(|s| s[0][h].is_none()),
    }
}

/// One paired comparison `a - b`, in the metric's units.
#[allow(clippy::too_many_arguments)]
pub fn compare(
    e: &mut Engine<'_>,
    a: &Side,
    b: &Side,
    spec: &Spec,
    cell: usize,
    restrict: Restrict,
    b1: bool,
    metric: Metric,
) -> Result<Value, String> {
    let hl = headline(spec);
    let name = metric.name(&hl);
    if let Metric::Recall90(h) = metric
        && unattainable(e.w, a, &spec.slot, h)
        && unattainable(e.w, b, &spec.slot, h)
    {
        return Ok(json!({"metric": name, "a": a.label(), "b": b.label(),
            "status": "not_evaluable",
            "reason": "both sides precision_unattainable_on_val (amendment_2026_11_15_j4_decisions.recall_not_evaluable)"}));
    }
    let sc = metric.scale();
    let (pa, pera, n) = e.point(a, spec, cell, restrict, b1)?;
    let (pb, perb, _) = e.point(b, spec, cell, restrict, b1)?;
    let va: Vec<Option<f64>> = pera.iter().map(|x| x.get(metric).map(|v| v * sc)).collect();
    let vb: Vec<Option<f64>> = perb.iter().map(|x| x.get(metric).map(|v| v * sc)).collect();
    let (Some(ma), Some(mb)) = (pa.get(metric), pb.get(metric)) else {
        return Ok(
            json!({"metric": name, "a": a.label(), "b": b.label(), "n": n,
                         "status": "undefined", "reason": "no defined value on the cell"}),
        );
    };
    let diff = (ma - mb) * sc;
    let sa: Vec<Option<f64>> = e
        .series(a, spec, cell, restrict, b1)?
        .iter()
        .map(|x| x.get(metric).map(|v| v * sc))
        .collect();
    let sb: Vec<Option<f64>> = e
        .series(b, spec, cell, restrict, b1)?
        .iter()
        .map(|x| x.get(metric).map(|v| v * sc))
        .collect();
    let iv: Option<Interval> = interval(&sa, &sb);
    let ra = if va.len() > 1 {
        seed_range(&va)
    } else {
        Some(0.0)
    };
    let rb = if vb.len() > 1 {
        seed_range(&vb)
    } else {
        Some(0.0)
    };
    let floor = match (ra, rb, iv) {
        (Some(x), Some(y), Some(i)) => Some(x.max(y).max(i.half_width)),
        _ => None,
    };
    let sign = sign_consistency(&va, &vb);
    let underpowered = match (floor, metric.cap()) {
        (Some(f), Some(c)) => f > c,
        (None, _) => true,
        (Some(_), None) => false,
    };
    let within = floor.is_some_and(|f| diff.abs() <= f);
    let better = floor.is_some_and(|f| {
        if metric.higher_better() {
            diff > f
        } else {
            diff < -f
        }
    });
    let worse = floor.is_some_and(|f| {
        if metric.higher_better() {
            diff < -f
        } else {
            diff > f
        }
    });
    Ok(
        json!({"metric": name, "a": a.label(), "b": b.label(), "n": n,
        "status": "evaluated", "a_mean": ma * sc, "b_mean": mb * sc, "difference": diff,
        "a_seed_range": ra, "b_seed_range": rb,
        "interval": iv.map(|i| json!({"lo": i.lo, "hi": i.hi, "half_width": i.half_width,
                                       "defined": i.defined, "undefined": i.undefined})),
        "floor": floor, "within_floor": within, "a_better_beyond_floor": better,
        "a_worse_beyond_floor": worse, "underpowered": underpowered,
        "cap": metric.cap(), "sign_consistency": sign}),
    )
}

fn sign_consistency(a: &[Option<f64>], b: &[Option<f64>]) -> Value {
    let pairs: Vec<(Option<f64>, Option<f64>)> = match (a.len(), b.len()) {
        (1, 1) => return json!("n/a"),
        (x, y) if x == y => a.iter().copied().zip(b.iter().copied()).collect(),
        (1, _) => b.iter().map(|&y| (a[0], y)).collect(),
        (_, 1) => a.iter().map(|&x| (x, b[0])).collect(),
        _ => return json!("n/a"),
    };
    let s: String = pairs
        .iter()
        .map(|p| match p {
            (Some(x), Some(y)) if x > y => '+',
            (Some(x), Some(y)) if x < y => '-',
            (Some(_), Some(_)) => '0',
            _ => '?',
        })
        .collect();
    json!(s)
}

// ---------------------------------------------------------------------------------------------
// Loading.

fn read_records(row: &Value) -> Result<String, String> {
    let path = PathBuf::from(
        row["records_path"]
            .as_str()
            .ok_or("a scores row has no records_path")?,
    );
    let bytes = files::read_bounded(&path, MAX_RECORDS_BYTES, "records")?;
    if row["records_sha256"] != sha256_hex(&bytes).as_str() {
        return Err(format!("{} differs from its scores row", path.display()));
    }
    String::from_utf8(bytes).map_err(|_| "records: not UTF-8".to_owned())
}

pub fn report_json(path: &Path, sha: &Value) -> Result<Value, String> {
    let bytes = files::read_bounded(path, 64 << 20, "a thresholds report")?;
    if *sha != sha256_hex(&bytes).as_str() {
        return Err(format!("{} differs from its pinned sha256", path.display()));
    }
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn slot_thresholds(classes_per_seed: &[&Value], spec: &Spec) -> Result<SlotThresholds, String> {
    let hl = headline(spec);
    classes_per_seed
        .iter()
        .map(|cl| {
            let cl = cl.as_array().ok_or("thresholds are not a list")?;
            TARGETS
                .iter()
                .map(|&t| {
                    hl.iter()
                        .map(|&(o, _)| threshold(cl, o, t))
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect()
}

/// Load the world: every listed arm's records for both sets, aligned with the comparators'.
pub fn load(ledger: &Path, build_root: &Path) -> Result<World, String> {
    let lines = ledger_lines(ledger)?;
    let man = manifest(&lines)?.row.clone();
    let specs = synth_career::fixture()?;
    let mut labels: Vec<(String, Option<String>, String)> = Vec::new();
    for base in crate::heldout::BASES {
        for arm in HEAD_ARMS {
            labels.push((
                format!("{base}/{}", arm.name()),
                Some(base.to_owned()),
                arm.name().to_owned(),
            ));
        }
    }
    labels.push(("a".into(), None, "a".into()));
    labels.push(("2b/d".into(), Some("2b".into()), "d".into()));
    let one =
        |kind: &str, arm: &str, base: &Option<String>, set: &str| -> Result<&LedgerLine, String> {
            let m: Vec<&LedgerLine> = lines
                .iter()
                .filter(|l| {
                    l.row["kind"] == kind
                        && l.row["arm"] == arm
                        && l.row["set"] == set
                        && l.row["base"] == json!(base)
                })
                .collect();
            match m.as_slice() {
                [l] => Ok(l),
                o => Err(format!(
                    "{} {kind} rows for {arm} {set}; exactly one is required",
                    o.len()
                )),
            }
        };
    let mut sets = BTreeMap::new();
    let mut prov = serde_json::Map::new();
    let mut binary: Option<Value> = None;
    for set in SETS {
        let c = one(COMPARATORS_KIND, "comparators", &None, set)?;
        let (rows, readers) = parse_comparators(&read_records(&c.row)?)?;
        prov.insert(format!("comparators/{set}"), json!(c.sha256));
        let mut arms = BTreeMap::new();
        for (label, base, arm) in &labels {
            let l = one(SCORES_KIND, arm, base, set)?;
            if l.row["row_index_sha256"] != c.row["row_index_sha256"] {
                return Err(format!(
                    "{label} {set}: its rows differ from the comparators'"
                ));
            }
            match &binary {
                None => binary = Some(l.row["binary_sha256"].clone()),
                Some(b) if *b == l.row["binary_sha256"] => {}
                Some(_) => return Err("the scoring passes ran on different binaries".into()),
            }
            let (r, seeds) = parse_arm(&read_records(&l.row)?, label)?;
            if r != rows {
                return Err(format!(
                    "{label} {set}: its record rows differ from the comparators'"
                ));
            }
            arms.insert(label.clone(), seeds);
            prov.insert(format!("{label}/{set}"), json!(l.sha256));
        }
        sets.insert(
            set.to_owned(),
            SetData {
                rows,
                arms,
                readers,
            },
        );
    }

    // Thresholds and val selection, from the frozen rows the manifest lists.
    let mut thresholds = BTreeMap::new();
    let mut val_f1 = BTreeMap::new();
    for base in crate::heldout::BASES {
        for arm in HEAD_ARMS {
            let f = frozen_line(&lines, &man, &head_frozen_kind(base), Some(arm.name()))?;
            let mut per = BTreeMap::new();
            let mut vf = BTreeMap::new();
            for (spec, s) in specs.iter().zip(
                f.row["slots"]
                    .as_array()
                    .ok_or("a frozen row has no slots")?,
            ) {
                let rp = PathBuf::from(
                    s["thresholds_report_path"]
                        .as_str()
                        .ok_or("no thresholds report")?,
                );
                let rep = report_json(&rp, &s["thresholds_report_sha256"])?;
                let seeds: Vec<&Value> = s["seeds"]
                    .as_array()
                    .ok_or("a frozen slot has no seeds")?
                    .iter()
                    .map(|sd| {
                        rep["per_seed"]
                            .as_array()
                            .and_then(|p| p.iter().find(|p| p["seed"] == sd["seed"]))
                            .map(|p| &p["thresholds"])
                            .ok_or_else(|| "a seed has no thresholds".to_owned())
                    })
                    .collect::<Result<_, _>>()?;
                per.insert(spec.slot.clone(), slot_thresholds(&seeds, spec)?);
                let sel = lines
                    .iter()
                    .find(|l| s["selection_line_sha256"] == l.sha256.as_str())
                    .ok_or("a frozen slot's selection row is not in the ledger")?;
                vf.insert(
                    spec.slot.clone(),
                    sel.row["val_macro_f1_mean"]
                        .as_f64()
                        .ok_or("a selection row has no val mean")?,
                );
            }
            thresholds.insert(format!("{base}/{}", arm.name()), per);
            val_f1.insert((base.to_owned(), arm.name().to_owned()), vf);
            prov.insert(format!("frozen/{base}/{}", arm.name()), json!(f.sha256));
        }
    }
    let fa = frozen_line(&lines, &man, crate::floors::FROZEN_KIND, None)?;
    let rep_a = report_json(
        &build_root.join("arm-a").join("val").join("report.json"),
        &fa.row["report_sha256"],
    )?;
    let fd = frozen_line(&lines, &man, crate::zero_shot::FROZEN_KIND, None)?;
    let rep_d = report_json(
        &build_root
            .join("arm-d")
            .join("2b")
            .join("val")
            .join("report.json"),
        &fd.row["thresholds_report_sha256"],
    )?;
    for (label, rep) in [("a", &rep_a), ("2b/d", &rep_d)] {
        let mut per = BTreeMap::new();
        for spec in &specs {
            per.insert(
                spec.slot.clone(),
                slot_thresholds(&[&rep["slots"][&spec.slot]["thresholds"]], spec)?,
            );
        }
        thresholds.insert(label.to_owned(), per);
    }
    prov.insert("frozen/a".into(), json!(fa.sha256));
    prov.insert("frozen/2b/d".into(), json!(fd.sha256));
    prov.insert(
        "scoring_binary_sha256".into(),
        binary.unwrap_or(Value::Null),
    );
    Ok(World {
        specs,
        sets,
        thresholds,
        val_f1,
        arm_d_branch: fd.row["context_branch"].as_str().unwrap_or("").to_owned(),
        provenance: Value::Object(prov),
    })
}

// ---------------------------------------------------------------------------------------------
// Decisions.

pub fn test_cells() -> [(usize, &'static str); 2] {
    [(0, "test_time"), (3, "test_employer")]
}

fn evaluated(c: &Value) -> Option<&Value> {
    (c["status"] == "evaluated").then_some(c)
}

fn decidable(e: &Engine<'_>, spec: &Spec, cell: usize) -> Vec<(usize, usize, bool)> {
    let set = &e.w.sets[CELLS[cell].1];
    let idx = e.cell_rows(cell, &spec.slot, Restrict::All, false);
    headline(spec)
        .iter()
        .enumerate()
        .map(|(h, &(o, _))| {
            let n = idx.iter().filter(|&&i| set.rows[i].reference == o).count();
            (h, n, n >= MIN_POSITIVES)
        })
        .collect()
}

/// The size pick's printed labels over one slot's comparisons (0.8B as side a), as
/// `amendment_2026_11_15_j4_size_pick_flag` defines them: only evaluated comparisons that are not
/// underpowered are read (each comparison's better/worse already means higher macro-F1 or recall,
/// lower ECE). `(0.8b_above_floor, 0.8b_mixed)`: above when some such comparison has 0.8B better
/// beyond the floor and none has it worse; mixed when one is better and another worse. Neither
/// changes the verdict.
pub fn size_pick_labels(comps: &[Value]) -> (bool, bool) {
    let read: Vec<&Value> = comps
        .iter()
        .filter_map(evaluated)
        .filter(|c| c["underpowered"] != true)
        .collect();
    let better = read.iter().any(|c| c["a_better_beyond_floor"] == true);
    let worse = read.iter().any(|c| c["a_worse_beyond_floor"] == true);
    (better && !worse, better && worse)
}

fn size_pick_slot(e: &mut Engine<'_>, spec: &Spec, cell: usize) -> Result<Value, String> {
    let a = Side::Arm("0.8b/c".into());
    let b = Side::Arm("2b/c".into());
    let mut metrics = vec![Metric::MacroF1, Metric::EceCal];
    let dec = decidable(e, spec, cell);
    metrics.extend(dec.iter().filter(|d| d.2).map(|d| Metric::Recall90(d.0)));
    let mut comps = Vec::new();
    for m in metrics {
        comps.push(compare(e, &a, &b, spec, cell, Restrict::All, false, m)?);
    }
    let ev: Vec<&Value> = comps.iter().filter_map(evaluated).collect();
    let underpowered = ev.iter().any(|c| c["underpowered"] == true)
        || comps.iter().any(|c| c["status"] == "undefined");
    let all_within = ev.iter().all(|c| c["within_floor"] == true);
    let (above, mixed) = size_pick_labels(&comps);
    let verdict = if underpowered {
        "2b"
    } else if all_within {
        "0.8b"
    } else {
        "2b"
    };
    Ok(
        json!({"slot": spec.slot, "verdict": verdict, "underpowered": underpowered,
        "flag_0_8b_above_floor": above, "label_0_8b_mixed": mixed,
        "undecidable_headline": dec.iter().filter(|d| !d.2).map(|d| json!({"class": headline(spec)[d.0].1, "n": d.1})).collect::<Vec<_>>(),
        "comparisons": comps}),
    )
}

fn tvzs_slot(e: &mut Engine<'_>, spec: &Spec, cell: usize) -> Result<Value, String> {
    let d = Side::Arm("2b/d".into());
    let bare_role = spec.slot == "role_fit" && e.w.arm_d_branch == "bare_unverified";
    let mut out = Vec::new();
    for arm in HEAD_ARMS {
        let a = Side::Arm(format!("2b/{}", arm.name()));
        let m = compare(e, &a, &d, spec, cell, Restrict::All, false, Metric::MacroF1)?;
        let verdict = if bare_role {
            "undetermined (role_fit under bare_unverified)"
        } else if m["status"] != "evaluated" || m["underpowered"] == true {
            "undetermined"
        } else if m["a_better_beyond_floor"] == true {
            "learned"
        } else {
            "learned nothing"
        };
        let mut beside = vec![compare(
            e,
            &a,
            &d,
            spec,
            cell,
            Restrict::All,
            false,
            Metric::EceCal,
        )?];
        for h in 0..headline(spec).len() {
            beside.push(compare(
                e,
                &a,
                &d,
                spec,
                cell,
                Restrict::All,
                false,
                Metric::F1(h),
            )?);
        }
        let cross = compare(
            e,
            &Side::Arm(format!("0.8b/{}", arm.name())),
            &d,
            spec,
            cell,
            Restrict::All,
            false,
            Metric::MacroF1,
        )?;
        out.push(json!({"arm": arm.name(), "verdict": verdict, "macro_f1": m,
            "report_only": beside, "cross_base_0_8b_no_verdict": cross}));
    }
    Ok(json!({"slot": spec.slot, "arms": out}))
}

/// The refuter's head arm, chosen on val (`amendment_2026_11_15_j4_decisions.refuter`).
pub fn best_head_arm(w: &World, slot: &str) -> Result<(String, f64), String> {
    let mut best: Option<(String, f64, (u8, u8))> = None;
    for base in ["0.8b", "2b"] {
        for arm in ["c", "c_synth"] {
            let v = *w
                .val_f1
                .get(&(base.to_owned(), arm.to_owned()))
                .and_then(|m| m.get(slot))
                .ok_or("a candidate has no val selection")?;
            let key = (u8::from(base == "2b"), u8::from(arm == "c"));
            let better = match &best {
                None => true,
                Some((_, bv, bk)) => v > *bv || (v == *bv && key > *bk),
            };
            if better {
                best = Some((format!("{base}/{arm}"), v, key));
            }
        }
    }
    best.map(|(l, v, _)| (l, v))
        .ok_or_else(|| "no candidate".into())
}

fn refuter_slot(e: &mut Engine<'_>, spec: &Spec, cell: usize) -> Result<Value, String> {
    let (best, val) = best_head_arm(e.w, &spec.slot)?;
    let head = Side::Arm(best.clone());
    let d = Side::Arm("2b/d".into());
    let mut metrics = vec![Metric::MacroF1];
    let dec = decidable(e, spec, cell);
    metrics.extend(dec.iter().filter(|x| x.2).map(|x| Metric::F1(x.0)));
    let mut gaps = Vec::new();
    for m in &metrics {
        let g = compare(
            e,
            &head,
            &Side::Haiku,
            spec,
            cell,
            Restrict::HaikuCovered,
            false,
            *m,
        )?;
        let gd = compare(
            e,
            &d,
            &Side::Haiku,
            spec,
            cell,
            Restrict::HaikuCovered,
            false,
            *m,
        )?;
        gaps.push((g, gd));
    }
    let bare_role = spec.slot == "role_fit" && e.w.arm_d_branch == "bare_unverified";
    let underpowered = gaps
        .iter()
        .any(|(g, _)| g["status"] != "evaluated" || g["underpowered"] == true);
    let below: Vec<usize> = (0..gaps.len())
        .filter(|&i| gaps[i].0["a_worse_beyond_floor"] == true)
        .collect();
    let d_below = below
        .iter()
        .any(|&i| gaps[i].1["status"] == "evaluated" && gaps[i].1["a_worse_beyond_floor"] == true);
    let verdict = if underpowered {
        "not pursued (underpowered)"
    } else if below.is_empty() {
        "not pursued"
    } else if bare_role {
        "not pursued (arm d role_fit under bare_unverified)"
    } else if d_below {
        "pursued"
    } else {
        "not pursued (head below the ceiling, arm d not below)"
    };
    // The test-best candidate, printed post hoc and not used.
    let mut post_hoc: Option<(String, f64)> = None;
    for l in ["0.8b/c", "0.8b/c_synth", "2b/c", "2b/c_synth"] {
        if let Some(v) = e
            .point(&Side::Arm(l.into()), spec, cell, Restrict::All, false)?
            .0
            .macro_f1
            && post_hoc.as_ref().is_none_or(|p| v > p.1)
        {
            post_hoc = Some((l.into(), v));
        }
    }
    Ok(
        json!({"slot": spec.slot, "best_head_arm": best, "best_head_arm_val_macro_f1": val,
        "verdict": verdict, "underpowered": underpowered,
        "test_best_post_hoc_not_used": post_hoc.map(|p| p.0),
        "gaps": gaps.iter().map(|(g, gd)| json!({"head_minus_haiku": g, "arm_d_minus_haiku": gd})).collect::<Vec<_>>()}),
    )
}

fn label_source_slot(e: &mut Engine<'_>, spec: &Spec, cell: usize) -> Result<Value, String> {
    let mut out = Vec::new();
    for base in ["0.8b", "2b"] {
        for (x, y) in [
            ("c", "c_prime"),
            ("c", "c_double_prime"),
            ("c_prime", "c_double_prime"),
        ] {
            let a = Side::Arm(format!("{base}/{x}"));
            let b = Side::Arm(format!("{base}/{y}"));
            let mut ms = vec![Metric::MacroF1];
            for h in 0..headline(spec).len() {
                ms.push(Metric::F1(h));
                ms.push(Metric::Recall90(h));
            }
            for m in ms {
                out.push(compare(e, &a, &b, spec, cell, Restrict::All, false, m)?);
            }
        }
    }
    Ok(json!({"slot": spec.slot, "reported_not_a_gate": out}))
}

/// Point values of every arm and comparator in a cell (and B1 beside), for the report.
fn cell_points(e: &mut Engine<'_>, spec: &Spec, cell: usize) -> Result<Value, String> {
    let set = &e.w.sets[CELLS[cell].1];
    let labels: Vec<String> = set.arms.keys().cloned().collect();
    let hl = headline(spec);
    let mut arms = serde_json::Map::new();
    for l in labels {
        let mut both = serde_json::Map::new();
        for b1 in [false, true] {
            let side = Side::Arm(l.clone());
            let (m, per, n) = e.point(&side, spec, cell, Restrict::All, b1)?;
            let s = e.series(&side, spec, cell, Restrict::All, b1)?.clone();
            let zeros = vec![Some(0.0); s.len()];
            // Each value with the percentile interval of its seed mean from the cell's own draw.
            let col = |f: &dyn Fn(&Bundle) -> Option<f64>| {
                let v: Vec<Option<f64>> = per.iter().map(f).collect();
                let own = interval(&s.iter().map(f).collect::<Vec<_>>(), &zeros);
                json!({"mean": seed_mean(&v), "range": seed_range(&v), "seeds": v,
                       "interval": own.map(|i| json!({"lo": i.lo, "hi": i.hi, "undefined": i.undefined}))})
            };
            both.insert(
                if b1 { "b1" } else { "all" }.into(),
                json!({"n": n, "macro_f1": col(&|b| b.macro_f1), "ece_after": col(&|b| b.ece_cal),
                    "ece_ew15_after": col(&|b| b.ece_ew15_cal),
                    "ece_em15_after": col(&|b| b.ece_em15_cal),
                    "per_class_f1": hl.iter().enumerate().map(|(h, x)| json!({"class": x.1, "f1": col(&|b| b.f1[h])})).collect::<Vec<_>>(),
                    "recall_at_p90": hl.iter().enumerate().map(|(h, x)| json!({"class": x.1, "recall": col(&|b| b.recall90[h])})).collect::<Vec<_>>(),
                    "mean_bundle_macro_f1": m.macro_f1}),
            );
        }
        arms.insert(l, Value::Object(both));
    }
    let idx = e.cell_rows(cell, &spec.slot, Restrict::All, false);
    let hlo: Vec<usize> = hl.iter().map(|h| h.0).collect();
    let mut comparators = serde_json::Map::new();
    for (name, pick) in [("d1", 0usize), ("haiku", 1usize)] {
        let r: Vec<Reading> = set
            .readers
            .iter()
            .map(|x| if pick == 0 { x.0 } else { x.1 })
            .collect();
        let m = reader_metrics(&idx, &r, &set.rows, spec.options.len(), &hlo);
        comparators.insert(name.into(), json!({"macro_f1": m.macro_f1, "per_class_f1": m.per_class_f1,
            "covered": m.covered, "uncovered": m.uncovered, "ambiguous": m.ambiguous,
            "coverage": if idx.is_empty() { Value::Null } else { json!(m.covered as f64 / idx.len() as f64) },
            "pr": m.pr}));
    }
    // The ceiling: Haiku's agreement, macro-F1 and per-class F1 with their own intervals.
    let cov = e.cell_rows(cell, &spec.slot, Restrict::HaikuCovered, false);
    let agree = cov
        .iter()
        .filter(|&&i| set.readers[i].1 == Reading::Option(set.rows[i].reference))
        .count();
    // The ceiling (addendum ceiling_values): agreement, macro-F1 and per-class F1, each with the
    // interval of the value itself from the cell's own draw.
    let keep_covered = e.keep(set, &spec.slot, Restrict::HaikuCovered, false);
    let agreement_series: Vec<Option<f64>> = e.draws[cell]
        .iter()
        .map(|d| {
            let r = resample_rows(d, &e.clusters[cell], &set.rows, &keep_covered);
            (!r.is_empty()).then(|| {
                r.iter()
                    .filter(|&&i| set.readers[i].1 == Reading::Option(set.rows[i].reference))
                    .count() as f64
                    / r.len() as f64
            })
        })
        .collect();
    let s = e
        .series(&Side::Haiku, spec, cell, Restrict::HaikuCovered, false)?
        .clone();
    let zeros = vec![Some(0.0); s.len()];
    let own = |v: &[Option<f64>]| {
        interval(v, &zeros).map(|i| json!({"lo": i.lo, "hi": i.hi, "undefined": i.undefined}))
    };
    let (hm, _, _) = e.point(&Side::Haiku, spec, cell, Restrict::HaikuCovered, false)?;
    let ceiling = json!({"n": cov.len(),
        "agreement": {"value": (!cov.is_empty()).then(|| agree as f64 / cov.len() as f64),
                      "interval": own(&agreement_series)},
        "macro_f1": {"value": hm.macro_f1, "interval": own(&s.iter().map(|b| b.macro_f1).collect::<Vec<_>>())},
        "per_class_f1": (0..hl.len()).map(|h| json!({"class": hl[h].1, "value": hm.f1[h],
            "interval": own(&s.iter().map(|b| b.f1[h]).collect::<Vec<_>>())})).collect::<Vec<_>>()});
    let dec = decidable(e, spec, cell);
    Ok(
        json!({"cell": CELLS[cell].0, "slot": spec.slot, "n": idx.len(),
        "decidability": dec.iter().map(|d| json!({"class": hl[d.0].1, "n": d.1, "decidable": d.2})).collect::<Vec<_>>(),
        "arms": arms, "comparators": comparators, "ceiling": ceiling}),
    )
}

fn agree(a: &Value, b: &Value) -> &'static str {
    if a == b { "agree" } else { "disagree" }
}

/// Compute everything. Returns (report, per-slot metrics rows, decisions row), unwritten.
pub fn evaluate(w: &World) -> Result<(Value, Vec<Value>, Value), String> {
    let mut e = Engine::new(w)?;
    let specs = w.specs.clone();
    let mut cells = Vec::new();
    for spec in &specs {
        for cell in 0..CELLS.len() {
            cells.push(cell_points(&mut e, spec, cell)?);
        }
    }
    let mut decisions = serde_json::Map::new();
    let mut flags = Vec::new();
    for (name, f) in [
        (
            "size_pick",
            size_pick_slot as fn(&mut Engine<'_>, &Spec, usize) -> Result<Value, String>,
        ),
        ("trained_vs_zero_shot", tvzs_slot),
        ("refuter", refuter_slot),
        ("label_source_report", label_source_slot),
    ] {
        let mut per = Vec::new();
        for spec in &specs {
            let primary = f(&mut e, spec, test_cells()[0].0)?;
            let beside = f(&mut e, spec, test_cells()[1].0)?;
            let ag = agree(&verdicts(&primary), &verdicts(&beside));
            if ag == "disagree" && name != "label_source_report" {
                flags.push(format!(
                    "{name} {}: test_time and test_employer disagree",
                    spec.slot
                ));
            }
            if primary["flag_0_8b_above_floor"] == true {
                flags.push(format!("size_pick {}: 0.8b_above_floor", spec.slot));
            }
            // The strata: the same comparisons from their own draws, report only.
            let known = f(&mut e, spec, 1)?;
            let new = f(&mut e, spec, 2)?;
            per.push(
                json!({"slot": spec.slot, "test_time": primary, "test_employer": beside,
                            "agreement": ag,
                            "strata_report_only": {"known_employer": known, "new_employer": new}}),
            );
        }
        decisions.insert(name.into(), json!(per));
    }
    let overall = if decisions["size_pick"]
        .as_array()
        .is_some_and(|a| a.iter().all(|s| s["test_time"]["verdict"] == "0.8b"))
    {
        "0.8b"
    } else {
        "2b"
    };
    let cluster_power: Vec<Value> = CELLS
        .iter()
        .zip(&e.cluster_ids)
        .map(|(c, &n)| {
            let diag = evaluate_cluster_power(c.0, n, DEFAULT_MIN_CLUSTERS_FOR_POWER);
            json!({
                "cell": diag.cell,
                "clusters": diag.clusters,
                "min_required": diag.min_required,
                "adequately_powered": diag.adequately_powered,
                "power_ratio": diag.power_ratio,
                "minimum_detectable_effect_95": diag.minimum_detectable_effect_95,
            })
        })
        .collect();
    let report = json!({"format": REPORT_FORMAT, "cells": cells, "decisions": decisions,
        "size_pick_overall": overall, "flags_for_owner": flags,
        "encoder_signal": "not_run (arm b not_run)",
        "cluster_counts": CELLS.iter().zip(&e.cluster_ids).map(|(c, n)| json!({"cell": c.0, "clusters": n})).collect::<Vec<_>>(),
        "cluster_power": cluster_power,
        "ece_gate": crate::calib_report::MAX_CALIBRATED_ECE_GATE,
        "label_provenance": crate::calib_report::teacher_agreement_provenance(),
        "provenance": w.provenance,
        "rules": ["amendment_2026_11_15_j4_step_11", "amendment_2026_11_15_j4_decisions",
                  "amendment_2026_11_15_j4_decisions_addendum",
                  "amendment_2026_11_15_j4_size_pick_flag"],
        "note": "per-class numbers and aggregates only: no row, key, text or label"});
    let mut rows = Vec::new();
    for spec in &specs {
        let mine: Vec<&Value> = report["cells"]
            .as_array()
            .map(|c| {
                c.iter()
                    .filter(|c| c["slot"] == spec.slot.as_str())
                    .collect()
            })
            .unwrap_or_default();
        let agg: Vec<Value> = mine
            .iter()
            .map(|c| {
                let cell_name = c["cell"].as_str().unwrap_or("");
                let arms: serde_json::Map<String, Value> = c["arms"]
                    .as_object()
                    .map(|m| {
                        m.iter()
                            .map(|(k, v)| {
                                let ece_ew15 = v["all"]["ece_ew15_after"]["mean"].as_f64();
                                let ece_em15 = v["all"]["ece_em15_after"]["mean"].as_f64();
                                let ece_gate = crate::calib_report::slot_ece_gate_json(
                                    &spec.slot,
                                    cell_name,
                                    ece_ew15,
                                    ece_em15,
                                    crate::calib_report::MAX_CALIBRATED_ECE_GATE,
                                );
                                (k.clone(), json!({"macro_f1": {"mean": v["all"]["macro_f1"]["mean"], "range": v["all"]["macro_f1"]["range"]},
                                                   "ece_after": {"mean": v["all"]["ece_after"]["mean"], "range": v["all"]["ece_after"]["range"]},
                                                   "ece_ew15_after": {"mean": ece_ew15, "range": v["all"]["ece_ew15_after"]["range"]},
                                                   "ece_gate": ece_gate}))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                json!({"cell": c["cell"], "n": c["n"],
                       "decidable": c["decidability"].as_array().map(|d| d.iter().map(|x| json!({"class": x["class"], "decidable": x["decidable"]})).collect::<Vec<_>>()),
                       "arms": arms,
                       "coverage": {"d1": c["comparators"]["d1"]["coverage"], "haiku": c["comparators"]["haiku"]["coverage"]}})
            })
            .collect();
        rows.push(
            json!({"kind": METRICS_KIND, "slot": spec.slot, "cells": agg,
                         "ece_gate": crate::calib_report::MAX_CALIBRATED_ECE_GATE,
                         "label_provenance": crate::calib_report::teacher_agreement_provenance()}),
        );
    }
    let verdict_rows: serde_json::Map<String, Value> = decisions
        .iter()
        .filter(|(k, _)| *k != "label_source_report")
        .map(|(k, v)| {
            let slots: Vec<Value> = v
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .map(|(i, s)| {
                    let mut read = Vec::new();
                    for cell in ["test_time", "test_employer"] {
                        numbers_read(&s[cell], &format!("decisions.{k}[{i}].{cell}"), &mut read);
                    }
                    json!({"slot": s["slot"], "test_time": verdicts(&s["test_time"]),
                           "test_employer": verdicts(&s["test_employer"]),
                           "agreement": s["agreement"], "numbers_read": read})
                })
                .collect();
            (k.clone(), json!(slots))
        })
        .collect();
    let decision_row = json!({"kind": DECISIONS_KIND, "verdicts": verdict_rows,
        "size_pick_overall": overall, "flags_for_owner": report["flags_for_owner"],
        "encoder_signal": "not_run", "label_source_report": "reported in the metrics report, not a gate"});
    Ok((report, rows, decision_row))
}

/// Every comparison under `v`: macro-F1 and ECE ones with their numbers; per-class ones as a
/// pointer into the report (addendum per_class_in_rows: the owner has not allowed per-class
/// numbers in a committed row).
fn numbers_read(v: &Value, path: &str, out: &mut Vec<Value>) {
    match v {
        Value::Object(m) if m.contains_key("metric") && m.contains_key("status") => {
            let metric = m["metric"].as_str().unwrap_or("");
            if metric == "macro_f1" || metric == "ece_after_temperature" {
                out.push(
                    json!({"metric": metric, "a": m["a"], "b": m["b"], "status": m["status"],
                    "difference": m.get("difference"), "floor": m.get("floor"),
                    "within_floor": m.get("within_floor"), "underpowered": m.get("underpowered"),
                    "sign_consistency": m.get("sign_consistency")}),
                );
            } else {
                out.push(json!({"metric": metric, "a": m["a"], "b": m["b"],
                                "report_field": path}));
            }
        }
        Value::Object(m) => {
            for (k, x) in m {
                if k != "strata_report_only" {
                    numbers_read(x, &format!("{path}.{k}"), out);
                }
            }
        }
        Value::Array(a) => {
            for (i, x) in a.iter().enumerate() {
                numbers_read(x, &format!("{path}[{i}]"), out);
            }
        }
        _ => {}
    }
}

/// The verdict fields of a decision value (for agreement and the ledger row).
fn verdicts(v: &Value) -> Value {
    if let Some(arms) = v["arms"].as_array() {
        return json!(
            arms.iter()
                .map(|a| json!({"arm": a["arm"], "verdict": a["verdict"]}))
                .collect::<Vec<_>>()
        );
    }
    if v.get("verdict").is_some() {
        let mut o = json!({"verdict": v["verdict"]});
        if let Some(b) = v.get("best_head_arm") {
            o["best_head_arm"] = b.clone();
        }
        return o;
    }
    json!("report only")
}

/// `qd-heads decisions`: evaluate, write `heldout/metrics/run-<n>/report.json` (0444) and the
/// rows. A rerun needs `defect` (and supersedes the newest decisions row); a first run refuses one.
pub fn run(
    ledger: &Path,
    build_root: &Path,
    exe: &str,
    code_commit: &str,
    defect: Option<&str>,
) -> Result<Value, String> {
    let lines = ledger_lines(ledger)?;
    let prior: Vec<&LedgerLine> = lines
        .iter()
        .filter(|l| l.row["kind"] == DECISIONS_KIND)
        .collect();
    let supersedes = match (prior.last(), defect) {
        (None, None) => None,
        (None, Some(_)) => return Err("no decisions row exists; --defect is for a rerun".into()),
        (Some(_), None) => {
            return Err(
                "a decisions row exists: a rerun names its defect (Fable's Q4 ruling)".into(),
            );
        }
        (Some(p), Some(d)) => Some((p.sha256.clone(), d.to_owned())),
    };
    let w = load(ledger, build_root)?;
    let (report, rows, mut decision) = evaluate(&w)?;
    let run_n = prior.len() + 1;
    let dir = build_root
        .join("heldout")
        .join("metrics")
        .join(format!("run-{run_n}"));
    if dir.exists() {
        return Err(format!("{} exists; look at it first", dir.display()));
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let body = format!("{report}\n");
    let path = dir.join("report.json");
    files::write_synced_new(&path, body.as_bytes())?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o444))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let sha = sha256_hex(body.as_bytes());
    let common = json!({"report_path": path, "report_sha256": sha, "binary_sha256": exe,
        "code_commit": code_commit, "run": run_n, "read_rows_line_sha256": w.provenance,
        "supersedes": supersedes.as_ref().map(|s| json!({"decisions_line_sha256": s.0, "defect": s.1}))});
    for mut r in rows {
        for (k, v) in common.as_object().into_iter().flatten() {
            r[k] = v.clone();
        }
        append_row(ledger, &r)?;
    }
    for (k, v) in common.as_object().into_iter().flatten() {
        decision[k] = v.clone();
    }
    let decision = append_row(ledger, &decision)?;
    Ok(decision)
}

/// Parse optional per-record `d1-ultra` confidence values (`d1_p` or `d1_confidence` in `[0, 1]`)
/// from a local comparator JSONL file, aligned with [`parse_comparators`].
pub fn parse_comparator_confidences(body: &str) -> Result<Vec<Option<f64>>, String> {
    let mut out = Vec::new();
    for (i, l) in body.lines().enumerate() {
        let at = format!("comparator record {}", i + 1);
        let v: Value = serde_json::from_str(l).map_err(|_| format!("{at}: not JSON"))?;
        let conf = match v.get("d1_p").or_else(|| v.get("d1_confidence")) {
            None | Some(Value::Null) => None,
            Some(val) => {
                let p = val
                    .as_f64()
                    .filter(|p| p.is_finite() && (0.0..=1.0).contains(p))
                    .ok_or_else(|| format!("{at}: invalid d1 confidence"))?;
                Some(p)
            }
        };
        out.push(conf);
    }
    Ok(out)
}

/// One cell's parsed comparator records for [`d1_ultra_aggregate_rows`], keyed by the cell's
/// name: the rows, each row's pair of readings, and each row's confidence when it has one.
pub type D1UltraSet = (Vec<Row>, Vec<(Reading, Reading)>, Vec<Option<f64>>);

/// Compute aggregate-only `d1-ultra` macro-F1 and ECE rows per slot and cell from parsed local
/// comparator records (zero paid API calls; never emits per-row keys, texts, or predictions).
pub fn d1_ultra_aggregate_rows(
    sets: &BTreeMap<String, D1UltraSet>,
    specs: &[Spec],
) -> Result<Vec<Value>, String> {
    let mut rows_out = Vec::new();
    for spec in specs {
        let hlo: Vec<usize> = headline(spec).iter().map(|h| h.0).collect();
        let mut cells_out = Vec::new();
        for cell in CELLS {
            let Some((rows, readers, confs)) = sets.get(cell.1) else {
                continue;
            };
            if rows.len() != readers.len() || rows.len() != confs.len() {
                return Err(format!(
                    "{}: comparator rows, readings, and confidences length mismatch",
                    cell.1
                ));
            }
            let idx: Vec<usize> = rows
                .iter()
                .enumerate()
                .filter(|(_, r)| r.slot == spec.slot && in_cell(cell, cell.1, r.stratum.as_deref()))
                .map(|(i, _)| i)
                .collect();
            let d1_readings: Vec<Reading> = readers.iter().map(|r| r.0).collect();
            let m = reader_metrics(&idx, &d1_readings, rows, spec.options.len(), &hlo);
            let mut ece_rows: Vec<(f64, usize, bool)> = Vec::new();
            for &i in &idx {
                if let (Reading::Option(pred), Some(p)) = (d1_readings[i], confs[i]) {
                    ece_rows.push((p, rows[i].row, pred == rows[i].reference));
                }
            }
            let ece_val = crate::metrics::ece(&mut ece_rows);
            let macro_f1_val = (m.covered > 0 && m.macro_f1.is_finite()).then_some(m.macro_f1);
            cells_out.push(json!({
                "cell": cell.0,
                "n": idx.len(),
                "covered": m.covered,
                "uncovered": m.uncovered,
                "ambiguous": m.ambiguous,
                "coverage": if idx.is_empty() { Value::Null } else { json!(m.covered as f64 / idx.len() as f64) },
                "macro_f1": macro_f1_val,
                "ece": ece_val,
                "ece_rows": ece_rows.len(),
                "ece_status": if ece_val.is_some() { "computed" } else { "unavailable_no_probabilities" },
            }));
        }
        rows_out.push(json!({
            "kind": COMPARATOR_AGGREGATE_KIND,
            "family": spec.task,
            "comparator": "d1-ultra",
            "slot": spec.slot,
            "paid_api_calls": 0,
            "cost_usd": 0.0,
            "cells": cells_out,
            "note": "offline aggregate d1-ultra comparator metrics from local mode-0400 records; zero paid API spend",
        }));
    }
    Ok(rows_out)
}

/// Offline reporter: read existing local mode-0400 comparator record files with
/// [`parse_comparators`], compute aggregate `d1-ultra` macro-F1 and ECE rows, and append them to
/// a chain-verified ledger with zero paid API calls.
pub fn report_d1_ultra_offline(
    comparator_files: &[(&str, &Path)],
    out_ledger: &Path,
    exe: &str,
    code_commit: &str,
) -> Result<Vec<Value>, String> {
    let specs = synth_career::fixture()?;
    let mut sets = BTreeMap::new();
    let mut input_shas = serde_json::Map::new();
    for &(set_name, path) in comparator_files {
        let body = files::read_bounded(path, MAX_RECORDS_BYTES, "comparator records")?;
        input_shas.insert(set_name.to_owned(), json!(sha256_hex(&body)));
        let text = String::from_utf8(body)
            .map_err(|_| format!("{}: comparator records are not UTF-8", path.display()))?;
        let (rows, readers) = parse_comparators(&text)?;
        let confs = parse_comparator_confidences(&text)?;
        sets.insert(set_name.to_owned(), (rows, readers, confs));
    }
    let rows = d1_ultra_aggregate_rows(&sets, &specs)?;
    let mut written = Vec::with_capacity(rows.len());
    for mut row in rows {
        row["comparator_records_sha256"] = Value::Object(input_shas.clone());
        row["binary_sha256"] = json!(exe);
        row["code_commit"] = json!(code_commit);
        written.push(append_row(out_ledger, &row)?);
    }
    Ok(written)
}
