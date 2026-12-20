//! Step 11 metrics from the read-once records only (`amendment_2026_11_15_j4_step_11`
//! `metrics_detail`, `bootstrap`, `cells`, `seeds`; registered `metrics` and
//! `noise_floor_and_comparisons`; Fable's Q4 ruling: this code reads records, frozen rows and
//! pinned reports, never a held-out line, a feature cache or a pairs file).
//!
//! Everything here is a pure function of aligned records; [`crate::decisions`] loads them and
//! writes the report and ledger rows.

use qd_train::np_random::{Pcg64, default_rng};
use qd_train::posting_head::metrics::macro_f1;
use serde_json::Value;

pub const RESAMPLES: usize = 2_000;
pub const BOOTSTRAP_SEED: u64 = 20_261_111;
pub const ECE_BINS: usize = 15;
/// `metrics.decidability`: a headline class needs this many Sonnet-reference positives in a cell.
pub const MIN_POSITIVES: usize = 100;
pub const TARGETS: [f64; 2] = [0.90, 0.80];
/// The cells, in the registered draw order: (name, set, stratum filter).
pub const CELLS: [(&str, &str, Option<&str>); 4] = [
    ("test_time", "test_time", None),
    (
        "test_time/known_employer",
        "test_time",
        Some("known_employer"),
    ),
    ("test_time/new_employer", "test_time", Some("new_employer")),
    ("test_employer", "test_employer", None),
];
/// The decision-bearing classes of `metrics.headline` (jd slots), by slot and option value.
pub const HEADLINE: [(&str, &str); 3] = [
    ("sponsorship", "no_sponsorship"),
    ("sponsorship", "citizenship_or_clearance_required"),
    ("role_fit", "strong_fit"),
];

/// One seed's record value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeedRec {
    pub seed: u64,
    pub top1: usize,
    pub p_raw: f64,
    pub p_cal: f64,
}

/// A comparator's reading of one record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    Option(usize),
    Uncovered,
    Ambiguous,
}

/// The shared fields of one record (identical across every record file of a set).
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub row: usize,
    pub slot: String,
    pub cluster: String,
    pub stratum: Option<String>,
    pub in_b1: bool,
    pub reference: usize,
}

fn row_of(v: &Value, at: &str) -> Result<Row, String> {
    Ok(Row {
        row: v["row"].as_u64().ok_or(format!("{at}: no row"))? as usize,
        slot: v["slot"]
            .as_str()
            .ok_or(format!("{at}: no slot"))?
            .to_owned(),
        cluster: v["cluster_id"]
            .as_str()
            .ok_or(format!("{at}: no cluster_id"))?
            .to_owned(),
        stratum: v["stratum"].as_str().map(str::to_owned),
        in_b1: v["in_b1"].as_bool().ok_or(format!("{at}: no in_b1"))?,
        reference: v["reference"]
            .as_u64()
            .ok_or(format!("{at}: no reference"))? as usize,
    })
}

/// An arm record file: its rows and per-record seed values (seeds in the file's order).
pub fn parse_arm(body: &str, what: &str) -> Result<(Vec<Row>, Vec<Vec<SeedRec>>), String> {
    let mut rows = Vec::new();
    let mut seeds = Vec::new();
    for (i, l) in body.lines().enumerate() {
        let at = format!("{what} record {}", i + 1);
        let v: Value = serde_json::from_str(l).map_err(|_| format!("{at}: not JSON"))?;
        rows.push(row_of(&v, &at)?);
        let s: Vec<SeedRec> = v["seeds"]
            .as_array()
            .ok_or(format!("{at}: no seeds"))?
            .iter()
            .map(|s| {
                Some(SeedRec {
                    seed: s["seed"].as_u64()?,
                    top1: s["top1"].as_u64()? as usize,
                    p_raw: s["p_raw"].as_f64()?,
                    p_cal: s["p_cal"].as_f64()?,
                })
            })
            .collect::<Option<_>>()
            .ok_or(format!("{at}: a malformed seed"))?;
        if s.is_empty() {
            return Err(format!("{at}: no seed value"));
        }
        seeds.push(s);
    }
    let k = seeds.first().map_or(0, Vec::len);
    if seeds
        .iter()
        .any(|s| s.len() != k || s.iter().zip(&seeds[0]).any(|(a, b)| a.seed != b.seed))
    {
        return Err(format!("{what}: records disagree on their seeds"));
    }
    Ok((rows, seeds))
}

fn reading(v: &Value, at: &str) -> Result<Reading, String> {
    match v {
        Value::Number(n) => n
            .as_u64()
            .map(|o| Reading::Option(o as usize))
            .ok_or(format!("{at}: a reading that is not an option index")),
        Value::String(s) if s == "uncovered" => Ok(Reading::Uncovered),
        Value::String(s) if s == "ambiguous" => Ok(Reading::Ambiguous),
        _ => Err(format!("{at}: an unknown reading")),
    }
}

/// The comparator record file: rows and (d1, haiku) per record.
/// Rows and (d1, haiku) readings, record by record.
pub type ComparatorRecords = (Vec<Row>, Vec<(Reading, Reading)>);

pub fn parse_comparators(body: &str) -> Result<ComparatorRecords, String> {
    let mut rows = Vec::new();
    let mut out = Vec::new();
    for (i, l) in body.lines().enumerate() {
        let at = format!("comparator record {}", i + 1);
        let v: Value = serde_json::from_str(l).map_err(|_| format!("{at}: not JSON"))?;
        rows.push(row_of(&v, &at)?);
        out.push((reading(&v["d1"], &at)?, reading(&v["haiku"], &at)?));
    }
    Ok((rows, out))
}

/// Whether a record of `set` counts in `cell`.
pub fn in_cell(cell: (&str, &str, Option<&str>), set: &str, stratum: Option<&str>) -> bool {
    cell.1 == set && cell.2.is_none_or(|s| stratum == Some(s))
}

/// The registered uniform: `(next_u64 >> 11) * 2^-53`, numpy's `random()`.
pub fn uniform(rng: &mut Pcg64) -> f64 {
    (rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// One resample: `n` cluster indices, each `floor(u * n)`.
pub fn draw(rng: &mut Pcg64, n: usize) -> Vec<usize> {
    (0..n)
        .map(|_| ((uniform(rng) * n as f64) as usize).min(n.saturating_sub(1)))
        .collect()
}

/// Every cell's [`RESAMPLES`] draws, the cells in [`CELLS`] order from one generator seeded
/// `[20261111]`. `n_clusters[i]` is cell i's cluster count.
pub fn draws(n_clusters: &[usize]) -> Vec<Vec<Vec<usize>>> {
    let mut rng = default_rng(&[BOOTSTRAP_SEED]);
    n_clusters
        .iter()
        .map(|&n| (0..RESAMPLES).map(|_| draw(&mut rng, n)).collect())
        .collect()
}

/// Equal-width 15-bin ECE (`ece_ew15`, canonical gated ECE metric shared with `qd-runtime`
/// and Python `qd_train.calibration_fit`). `None` on no row.
pub fn ece_ew15(rows: &[(f64, usize, bool)]) -> Option<f64> {
    if rows.is_empty() {
        return None;
    }
    let conf: Vec<f64> = rows.iter().map(|r| r.0).collect();
    let ok: Vec<bool> = rows.iter().map(|r| r.2).collect();
    qd_runtime::eval_metrics::ece_ew(&conf, &ok, ECE_BINS)
        .ok()
        .map(|(v, _)| v)
}

/// Equal-mass 15-bin ECE (`ece_em15`) over `(probability, row index, correct)`: rows sorted by
/// probability ascending, ties by row index; bin i takes sorted rows `floor(i n / 15)` to
/// `floor((i + 1) n / 15) - 1`; a bin with no row is skipped. `None` on no row.
pub fn ece_em15(rows: &mut [(f64, usize, bool)]) -> Option<f64> {
    let n = rows.len();
    if n == 0 {
        return None;
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut e = 0.0;
    for i in 0..ECE_BINS {
        let (lo, hi) = (i * n / ECE_BINS, (i + 1) * n / ECE_BINS);
        if hi <= lo {
            continue;
        }
        let bin = &rows[lo..hi];
        let conf: f64 = bin.iter().map(|r| r.0).sum::<f64>() / bin.len() as f64;
        let acc = bin.iter().filter(|r| r.2).count() as f64 / bin.len() as f64;
        e += (bin.len() as f64 / n as f64) * (acc - conf).abs();
    }
    Some(e)
}

/// Alias for [`ece_em15`] kept for registered J4 step-11 amendment compatibility.
/// For the canonical gated equal-width ECE metric, call [`ece_ew15`].
pub fn ece(rows: &mut [(f64, usize, bool)]) -> Option<f64> {
    ece_em15(rows)
}

/// A class's operating point on test: answered = top-1 is the class and its calibrated
/// probability is at least the val threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub positives: usize,
    pub answered: usize,
    pub correct: usize,
}

impl Point {
    /// `None` with no reference positive.
    pub fn recall(&self) -> Option<f64> {
        (self.positives > 0).then(|| self.correct as f64 / self.positives as f64)
    }

    pub fn precision(&self) -> Option<f64> {
        (self.answered > 0).then(|| self.correct as f64 / self.answered as f64)
    }
}

pub fn point(
    idx: &[usize],
    seeds: &[Vec<SeedRec>],
    refs: &[usize],
    s: usize,
    option: usize,
    threshold: f64,
) -> Point {
    let mut p = Point {
        positives: 0,
        answered: 0,
        correct: 0,
    };
    for &i in idx {
        let r = &seeds[i][s];
        let hit = refs[i] == option;
        p.positives += usize::from(hit);
        if r.top1 == option && r.p_cal >= threshold {
            p.answered += 1;
            p.correct += usize::from(hit);
        }
    }
    p
}

/// A seed's val threshold for a class at a target: `Some(t)` or `None` for
/// `precision_unattainable_on_val`. Refuses a thresholds list without that class and target.
pub fn threshold(classes: &[Value], option: usize, target: f64) -> Result<Option<f64>, String> {
    let c = classes
        .iter()
        .find(|c| c["option"] == option && c["target"].as_f64() == Some(target))
        .ok_or_else(|| format!("no val threshold entry for option {option} at {target}"))?;
    match (
        &c["at_target"],
        c["precision_unattainable_on_val"].as_bool(),
    ) {
        (Value::Object(a), Some(false)) => a["threshold"]
            .as_f64()
            .map(Some)
            .ok_or_else(|| "a threshold that is not a number".to_owned()),
        (Value::Null, Some(true)) => Ok(None),
        _ => Err(format!(
            "option {option} at {target}: an inconsistent threshold entry"
        )),
    }
}

/// Export all attainable per-class operating thresholds at `target` precision from a `classes`
/// thresholds array (as produced by the posting-head trainer) into the `BTreeMap<String, f64>`
/// shape consumed by `qd-runtime::CalibrationEntry::class_thresholds` and `qd-calib-fit`.
///
/// Key resolution order for each entry:
/// 1. `option_names[option]` if `option_names` is provided and in bounds,
/// 2. `entry["value"]` if it is a non-empty string,
/// 3. `option.to_string()`.
pub fn export_class_thresholds(
    classes: &[Value],
    target: f64,
    option_names: Option<&[String]>,
) -> Result<std::collections::BTreeMap<String, f64>, String> {
    if !target.is_finite() || target <= 0.0 || target > 1.0 {
        return Err(format!("target precision must be in (0, 1], got {target}"));
    }
    let mut out = std::collections::BTreeMap::new();
    for c in classes {
        if c["target"].as_f64() != Some(target) {
            continue;
        }
        let option = c["option"]
            .as_u64()
            .ok_or_else(|| "threshold entry missing integer `option`".to_owned())?
            as usize;
        let Some(t) = threshold(classes, option, target)? else {
            continue;
        };
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err(format!(
                "option {option} at {target}: threshold {t} is outside [0, 1]"
            ));
        }
        let key = option_names
            .and_then(|names| names.get(option))
            .cloned()
            .or_else(|| {
                c["value"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| option.to_string());
        out.insert(key, t);
    }
    Ok(out)
}

/// Convenience wrapper around [`export_class_thresholds`] that accepts either a bare JSON array
/// of class threshold entries or an object containing a `"classes"` array.
pub fn export_class_thresholds_from_report(
    report: &Value,
    target: f64,
    option_names: Option<&[String]>,
) -> Result<std::collections::BTreeMap<String, f64>, String> {
    let classes = report
        .as_array()
        .or_else(|| report.get("classes").and_then(Value::as_array))
        .ok_or_else(|| {
            "threshold report must be an array or an object with `classes`".to_owned()
        })?;
    export_class_thresholds(classes, target, option_names)
}

/// One seed's metrics over a multiset of records of one slot.
#[derive(Clone, Debug, PartialEq)]
pub struct SeedMetrics {
    pub macro_f1: f64,
    pub per_class_f1: Vec<Option<f64>>,
    /// Per headline option of the slot, per target: recall (0 when unattainable on val; `None`
    /// with no positive) and the point.
    pub recall: Vec<Vec<(Option<f64>, Point, bool)>>,
    pub ece_raw: Option<f64>,
    pub ece_cal: Option<f64>,
    /// Canonical gated equal-width 15-bin ECE (`ece_ew15`), raw and calibrated.
    pub ece_ew15_raw: Option<f64>,
    pub ece_ew15_cal: Option<f64>,
    /// Equal-mass 15-bin ECE (`ece_em15`), raw and calibrated.
    pub ece_em15_raw: Option<f64>,
    pub ece_em15_cal: Option<f64>,
}

/// `thresholds[t][h]`: the seed's val threshold for headline option `h` at target `t`.
pub fn seed_metrics(
    idx: &[usize],
    seeds: &[Vec<SeedRec>],
    rows: &[Row],
    s: usize,
    n_options: usize,
    headline: &[usize],
    thresholds: &[Vec<Option<f64>>],
) -> SeedMetrics {
    let preds: Vec<usize> = idx.iter().map(|&i| seeds[i][s].top1).collect();
    let refs_m: Vec<usize> = idx.iter().map(|&i| rows[i].reference).collect();
    let m = macro_f1(&preds, &refs_m, n_options);
    let refs: Vec<usize> = rows.iter().map(|r| r.reference).collect();
    let recall = headline
        .iter()
        .enumerate()
        .map(|(h, &o)| {
            TARGETS
                .iter()
                .enumerate()
                .map(|(t, _)| match thresholds[t][h] {
                    Some(th) => {
                        let p = point(idx, seeds, &refs, s, o, th);
                        (p.recall(), p, false)
                    }
                    None => {
                        let p = point(idx, seeds, &refs, s, o, f64::INFINITY);
                        (p.recall().map(|_| 0.0), p, true)
                    }
                })
                .collect()
        })
        .collect();
    // ECE ties break by the record's row index (the registered rule), never by its position in
    // `idx`: a resample lists rows in draw order, and position would move rows across bin edges.
    let mut raw: Vec<(f64, usize, bool)> = idx
        .iter()
        .map(|&i| {
            (
                seeds[i][s].p_raw,
                rows[i].row,
                seeds[i][s].top1 == rows[i].reference,
            )
        })
        .collect();
    let mut cal: Vec<(f64, usize, bool)> = idx
        .iter()
        .map(|&i| {
            (
                seeds[i][s].p_cal,
                rows[i].row,
                seeds[i][s].top1 == rows[i].reference,
            )
        })
        .collect();
    let ece_ew15_raw = ece_ew15(&raw);
    let ece_ew15_cal = ece_ew15(&cal);
    let ece_em15_raw = ece_em15(&mut raw);
    let ece_em15_cal = ece_em15(&mut cal);
    SeedMetrics {
        macro_f1: m.value,
        per_class_f1: m.per_option,
        recall,
        ece_raw: ece_em15_raw,
        ece_cal: ece_em15_cal,
        ece_ew15_raw,
        ece_ew15_cal,
        ece_em15_raw,
        ece_em15_cal,
    }
}

/// The mean of defined values, `None` if any is undefined (an arm's value is its seeds' mean).
pub fn seed_mean(xs: &[Option<f64>]) -> Option<f64> {
    let v: Option<Vec<f64>> = xs.iter().copied().collect();
    let v = v?;
    (!v.is_empty() && v.iter().all(|x| x.is_finite()))
        .then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// max - min over defined values.
pub fn seed_range(xs: &[Option<f64>]) -> Option<f64> {
    let v: Vec<f64> = xs.iter().flatten().copied().collect();
    if v.len() != xs.len() || v.is_empty() {
        return None;
    }
    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
    Some(hi - lo)
}

/// Comparator (or ceiling) metrics over covered records: macro-F1, per-class F1 and, per
/// headline option, (precision, recall); with covered, uncovered and ambiguous counts.
#[derive(Clone, Debug, PartialEq)]
pub struct ReaderMetrics {
    pub covered: usize,
    pub uncovered: usize,
    pub ambiguous: usize,
    pub macro_f1: f64,
    pub per_class_f1: Vec<Option<f64>>,
    pub pr: Vec<(Option<f64>, Option<f64>)>,
}

pub fn reader_metrics(
    idx: &[usize],
    readings: &[Reading],
    rows: &[Row],
    n_options: usize,
    headline: &[usize],
) -> ReaderMetrics {
    let mut preds = Vec::new();
    let mut refs = Vec::new();
    let (mut uncovered, mut ambiguous) = (0, 0);
    for &i in idx {
        match readings[i] {
            Reading::Option(o) => {
                preds.push(o);
                refs.push(rows[i].reference);
            }
            Reading::Uncovered => uncovered += 1,
            Reading::Ambiguous => ambiguous += 1,
        }
    }
    let m = macro_f1(&preds, &refs, n_options);
    let pr = headline
        .iter()
        .map(|&o| {
            let answered = preds.iter().filter(|&&p| p == o).count();
            let positives = refs.iter().filter(|&&r| r == o).count();
            let correct = preds
                .iter()
                .zip(&refs)
                .filter(|&(&p, &r)| p == o && r == o)
                .count();
            (
                (answered > 0).then(|| correct as f64 / answered as f64),
                (positives > 0).then(|| correct as f64 / positives as f64),
            )
        })
        .collect();
    ReaderMetrics {
        covered: preds.len(),
        uncovered,
        ambiguous,
        macro_f1: m.value,
        per_class_f1: m.per_option,
        pr,
    }
}

/// A paired percentile interval over the defined resamples of `a - b`: with the m defined
/// differences sorted ascending, lower = index floor(0.025 m), upper = index ceil(0.975 m) - 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
    pub half_width: f64,
    pub defined: usize,
    pub undefined: usize,
}

pub fn interval(a: &[Option<f64>], b: &[Option<f64>]) -> Option<Interval> {
    let mut d: Vec<f64> = a
        .iter()
        .zip(b)
        .filter_map(|(x, y)| Some((*x)? - (*y)?))
        .filter(|x| x.is_finite())
        .collect();
    let m = d.len();
    if m == 0 {
        return None;
    }
    d.sort_by(f64::total_cmp);
    let lo = d[(0.025 * m as f64).floor() as usize];
    let hi_i = ((0.975 * m as f64).ceil() as usize)
        .saturating_sub(1)
        .min(m - 1);
    let hi = d[hi_i];
    Some(Interval {
        lo,
        hi,
        half_width: (hi - lo) / 2.0,
        defined: m,
        undefined: a.len() - m,
    })
}

/// The registered noise floor: the larger of the seed ranges and the interval's half-width.
pub fn noise_floor(ranges: &[Option<f64>], iv: Option<&Interval>) -> Option<f64> {
    let r: Option<Vec<f64>> = ranges.iter().copied().collect();
    let half = iv?.half_width;
    Some(r?.into_iter().fold(half, f64::max))
}

/// The record indices of each of a cell's clusters, clusters ordered by id ascending.
pub fn cell_clusters(
    rows: &[Row],
    member: impl Fn(&Row) -> bool,
) -> (Vec<String>, Vec<Vec<usize>>) {
    let mut by: std::collections::BTreeMap<&str, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        if member(r) {
            by.entry(r.cluster.as_str()).or_default().push(i);
        }
    }
    let ids = by.keys().map(|s| (*s).to_owned()).collect();
    (ids, by.into_values().collect())
}

/// A resample's record indices of `slot`: every record of each drawn cluster, with repetition.
pub fn resample_rows(
    draw: &[usize],
    clusters: &[Vec<usize>],
    rows: &[Row],
    keep: impl Fn(&Row) -> bool,
) -> Vec<usize> {
    let mut out = Vec::new();
    for &c in draw {
        out.extend(clusters[c].iter().copied().filter(|&i| keep(&rows[i])));
    }
    out
}
