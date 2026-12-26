//! Fitting the [`CalibrationTable`](crate::calibration::CalibrationTable) this crate serves.
//!
//! The Rust owner of what `python/qd_train/calibration_fit.py` defines — `fit_temperature`,
//! `fit_noul_margin`, `expected_calibration_error` / `ece_gate`, and the bridge
//! `probability_cutoff_from_nonconformity` — together with
//! `qd_train.eval_harness.split_conformal_threshold`, whose nonconformity quantile that bridge
//! converts. `qd-calib-fit` (`src/bin/qd_calib_fit.rs`) is the only caller; the Python module
//! is now the reference oracle `python/tests/test_calib_fit_parity.py` pins this against.
//!
//! # Bit-exact, and what that takes
//!
//! The parity target is equality, not a tolerance. Three numpy behaviours are reproduced
//! exactly, each measured on numpy 2.5.0 / macOS arm64 before it was written down here:
//!
//! * **Summation.** `np.add.reduce` over float64 is numpy's *pairwise* sum (blocks of 8,
//!   unrolled, split in halves above 128 elements), initialised at 0.0, over the whole axis — no
//!   8192-element buffer chunking for a contiguous array. `ndarray.mean` is that sum divided by
//!   the count. A sequential sum differs in the last bits, and the ternary search below compares
//!   two nearly equal NLLs 400 times, so a last-bit difference moves the fitted temperature.
//!   [`pairwise_sum`] is the port.
//! * **`exp` / `log`.** `np.exp` and `np.log` on float64 return what the C library's `exp` and
//!   `log` return on this host (no SIMD float64 path on NEON). Rust's `f64::exp` / `f64::ln` call
//!   the same library on macOS. On another libm (glibc on the aarch64 box) both sides are
//!   deterministic but may differ from macOS in the last bit; parity was established on macOS.
//! * **The quantile.** `np.quantile(..., method="higher")` reads `sorted[ceil((n - 1) * q)]`,
//!   with `q = min(1, ceil((n + 1)(1 - alpha)) / n)` computed in float64 exactly as Python does.
//!
//! # Three quantities, two of them called a threshold
//!
//! `GAP-CALIB-CONFORMAL-SCALE-TWO-MEANINGS`: [`split_conformal_nonconformity`] returns `q̂` on
//! the **nonconformity** scale (`1 - p(true class)`), small for a good model.
//! [`CalibrationEntry::conformal_quantile`] is a **probability** cutoff (`p >= cutoff` enters the
//! set), `1 - q̂`. The margin `p_top - p_second` is the third quantity and the basis of
//! `noul_margin`. [`fit_entry`] takes the conversion through
//! [`probability_cutoff_from_nonconformity`] and nowhere else, so no caller holding `q̂` can
//! write it into the table directly.
//!
//! # What the fit reads
//!
//! Logits are `f32`, because [`calibrate`] — the function `answer.rs` serves through — takes
//! `&[f32]`. A verdict file's `row_logits` are bf16 widened to fp32, so this is the identity on
//! real data; on anything else it is the runtime's view of the number, not the file's.

use std::collections::BTreeMap;

// ojas-calibrate is the canonical owner of Platt, isotonic and dual-threshold fitting, which
// this module re-exports. The temperature search and the ECE stay the bit-exact port of
// `calibration_fit.py` above: ojas-calibrate's damped-Newton temperature fit lands up to 0.06
// away from the oracle's ternary search on flat objectives (a single-class entry, fifty spans),
// which test_calib_fit_parity.py's equality catches, so swapping them is a numerics decision of
// its own, not a refactor.
pub use ojas_calibrate::{
    BinningStrategy, CalibrationReport, Calibrator, DecisionOutcome, DualThresholdObjective,
    DualThresholdPolicy, DualThresholdSolution, DualThresholdSolver, IsotonicCalibrator,
    PlattConfig, PlattScaler, PriorShiftReport, ReliabilityBin, RiskCoveragePoint,
    TemperatureConfig, TemperatureScaler, adjust_prior_prob, adjust_prior_probs,
};
use ojas_core::Budget;

use crate::calibration::{
    CalibrationEntry, Calibrator as EntryCalibrator, ConformalMode, calibrate, calibrate_coral,
};
use crate::schema::{MIN_BINS, RESERVED_NOUL_ROWS};
use serde_json::{Value, json};

/// `fit_temperature`'s lower search bound (`calibration_fit.py`, `lo`).
pub const TEMPERATURE_LO: f64 = 0.05;
/// `fit_temperature`'s upper search bound (`hi`).
pub const TEMPERATURE_HI: f64 = 20.0;
/// `fit_temperature`'s ternary-search iterations (`iters`).
pub const TEMPERATURE_ITERS: usize = 200;
/// `ece_gate`'s bin count. Read-only (CLAUDE.md rule 2): reported against, never moved.
pub const ECE_BINS: usize = 15;
/// `ece_gate`'s sample floor, below which ECE is not run rather than reported.
pub const ECE_MIN_SAMPLES: usize = 100;
/// `ece_gate`'s bar.
pub const ECE_THRESHOLD: f64 = 0.05;
/// `split_conformal_threshold`'s default `alpha`: target coverage 0.90.
pub const DEFAULT_ALPHA: f64 = 0.1;
/// `fit_noul_margin`'s default retained-set precision.
pub const DEFAULT_TARGET_PRECISION: f64 = 0.95;
/// One-sided 95% normal quantile (`Phi^{-1}(0.95)`) for `wilson_lower_bound`.
pub const WILSON_Z: f64 = 1.6448536269514722;
/// Abstain-all sentinel for `noul_margin` (`> 1.0`), returned when no threshold achieves the
/// finite-sample precision lower bound. Because `margin = p_top - p_second <= 1.0`, every row
/// satisfies `margin < ABSTAIN_ALL_NOUL_MARGIN` and abstains.
pub const ABSTAIN_ALL_NOUL_MARGIN: f64 = 2.0;

/// numpy's `PW_BLOCKSIZE`.
const PAIRWISE_BLOCK: usize = 128;

type Result<T> = std::result::Result<T, String>;

macro_rules! ensure {
    ($cond:expr, $($arg:tt)+) => {
        if !$cond {
            return Err(format!($($arg)+));
        }
    };
}

/// Partition `0..n` into three deterministic, order-preserving, disjoint index subsets
/// `(temp_idx, margin_idx, conformal_idx)` so temperature scaling, `noul_margin` selection, and
/// split-conformal quantile estimation never share rows.
pub fn disjoint_three_way_split(n: usize) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    ensure!(
        n >= 3,
        "need at least 3 rows for disjoint temperature, margin, and conformal splits, got {n}"
    );
    let mut temp = Vec::with_capacity(n.div_ceil(3));
    let mut margin = Vec::with_capacity(n / 3 + 1);
    let mut conformal = Vec::with_capacity(n / 3);
    for i in 0..n {
        match i % 3 {
            0 => temp.push(i),
            1 => margin.push(i),
            _ => conformal.push(i),
        }
    }
    Ok((temp, margin, conformal))
}

/// Finite-sample Wilson score lower confidence bound for `successes` out of `trials` at
/// critical value `z` (one-sided 95% when `z = WILSON_Z`).
pub fn wilson_lower_bound(successes: usize, trials: usize, z: f64) -> f64 {
    if trials == 0 {
        return 0.0;
    }
    let n = trials as f64;
    let p = successes as f64 / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let half = z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt();
    ((center - half) / denom).max(0.0)
}

/// numpy's float64 pairwise summation, exactly (`DOUBLE_pairwise_sum` in `loops_utils.h.src`).
///
/// Below 8 elements a sequential sum from 0.0; up to 128, eight interleaved accumulators
/// combined as `((r0+r1)+(r2+r3)) + ((r4+r5)+(r6+r7))` and then the remainder; above that, split
/// at the largest multiple of 8 not above half and recurse.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for x in a {
            res += *x;
        }
        res
    } else if n <= PAIRWISE_BLOCK {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for (j, acc) in r.iter_mut().enumerate() {
                *acc += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// The letter rows of one table entry: one `(kind, rows)` shape, so every row has `width` logits.
#[derive(Debug, Clone, PartialEq)]
pub struct LetterRows {
    width: usize,
    logits: Vec<f32>,
    gold: Vec<usize>,
}

impl LetterRows {
    /// An empty set of rows `width` logits wide. A slot with fewer than two rows is not a question.
    pub fn new(width: usize) -> Result<Self> {
        ensure!(
            width >= 2,
            "a letter row needs at least 2 decode rows, got {width}"
        );
        Ok(Self {
            width,
            logits: Vec::new(),
            gold: Vec::new(),
        })
    }

    /// Append one row. Refuses a wrong width, a non-finite logit and a gold row outside the slot.
    pub fn push(&mut self, logits: &[f32], gold: usize) -> Result<()> {
        ensure!(
            logits.len() == self.width,
            "{} logits for a {}-row slot",
            logits.len(),
            self.width
        );
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "a logit is non-finite; a fit over it would fit nothing the runtime serves"
        );
        ensure!(
            gold < self.width,
            "gold row {gold} is outside a {}-row slot",
            self.width
        );
        self.logits.extend_from_slice(logits);
        self.gold.push(gold);
        Ok(())
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn len(&self) -> usize {
        self.gold.len()
    }

    pub fn is_empty(&self) -> bool {
        self.gold.is_empty()
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.logits[i * self.width..(i + 1) * self.width]
    }

    pub fn gold(&self, i: usize) -> usize {
        self.gold[i]
    }

    /// The rows at `indices`, in the order given — order is part of the fit, because the NLL and
    /// every mean are pairwise sums.
    pub fn subset(&self, indices: &[usize]) -> Result<Self> {
        let mut out = Self::new(self.width)?;
        for &i in indices {
            ensure!(
                i < self.len(),
                "row index {i} is outside {} rows",
                self.len()
            );
            out.logits.extend_from_slice(self.row(i));
            out.gold.push(self.gold[i]);
        }
        Ok(out)
    }
}

/// The fitted temperature, and whether it is an interior optimum at all.
///
/// The search always returns a number; these say when that number is not a minimum the data
/// located. Measured on the NLL itself rather than on where the search ended, because the NLL
/// of an entry that is never wrong underflows to exactly 0 below some temperature and the
/// search then wanders off the bound across a flat plateau — it does not stay at
/// [`TEMPERATURE_LO`] (a never-wrong two-row entry ends at T = 0.0817).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemperatureFit {
    pub temperature: f64,
    /// The NLL at [`TEMPERATURE_LO`] is no worse than at the fit: the minimum is at or below the
    /// lower bound. Every entry whose rows are all answered right lands here — sharpening a
    /// model that is never wrong always lowers its NLL.
    pub at_lower_bound: bool,
    /// The mirror case at [`TEMPERATURE_HI`]: an entry that is never right.
    pub at_upper_bound: bool,
}

/// Rows of logits for the NLL, each with its own width: a letter entry's rows are all one width,
/// a span entry's pointer rows are as wide as each context has lines.
struct NllRows<'a> {
    /// Every row's logits, widened, back to back.
    z: Vec<f64>,
    /// `(offset into z, width)` per row.
    bounds: Vec<(usize, usize)>,
    gold: &'a [usize],
}

fn calibration_budget(elements: usize) -> Budget {
    let bytes = (elements.saturating_mul(std::mem::size_of::<f64>()))
        .saturating_mul(16)
        .saturating_add(1 << 20);
    Budget::new(bytes as u64)
}

/// Reused buffers for [`nll`], so 400 evaluations allocate once.
struct NllScratch {
    shifted: Vec<f64>,
    exps: Vec<f64>,
    per_row: Vec<f64>,
}

/// `fit_temperature`'s `nll(t)`, operation for operation:
/// `s = z / t; s = s - s.max(axis=1); -(s[rows, y] - log(exp(s).sum(axis=1))).mean()`. Per row
/// it is the same arithmetic whatever the row's width, which is what lets one search serve the
/// span entry's ragged rows (`fit_span_temperature`).
fn nll(rows: &NllRows<'_>, t: f64, s: &mut NllScratch) -> f64 {
    for (i, &(offset, width)) in rows.bounds.iter().enumerate() {
        let row = &rows.z[offset..offset + width];
        // `np.maximum.reduce` keeps the earlier element on a tie, which only matters for the
        // sign of a zero; `d = s - max` then equals for both signs, and exp(+-0) is 1. Every
        // logit is finite (`LetterRows::push`, `SpanRows::push`), so `>` is the whole comparison.
        let mut max = row[0] / t;
        for (shifted, z) in s.shifted[..width].iter_mut().zip(row) {
            let v = z / t;
            *shifted = v;
            if v > max {
                max = v;
            }
        }
        for (shifted, e) in s.shifted[..width].iter_mut().zip(s.exps.iter_mut()) {
            *shifted -= max;
            *e = shifted.exp();
        }
        let log_sum = pairwise_sum(&s.exps[..width]).ln();
        s.per_row[i] = s.shifted[rows.gold[i]] - log_sum;
    }
    -(pairwise_sum(&s.per_row) / s.per_row.len() as f64)
}

/// The ternary search on `log T` over `[TEMPERATURE_LO, TEMPERATURE_HI]`,
/// [`TEMPERATURE_ITERS`] iterations, minimising [`nll`].
fn search_temperature(rows: &NllRows<'_>) -> Result<TemperatureFit> {
    ensure!(
        !rows.bounds.is_empty(),
        "logits must be 2-D and non-empty, got 0 rows"
    );
    let widest = rows.bounds.iter().map(|(_, w)| *w).max().unwrap_or(0);
    let mut scratch = NllScratch {
        shifted: vec![0.0; widest],
        exps: vec![0.0; widest],
        per_row: vec![0.0; rows.bounds.len()],
    };
    let (lo, hi) = (TEMPERATURE_LO.ln(), TEMPERATURE_HI.ln());
    let (mut a, mut b) = (lo, hi);
    for _ in 0..TEMPERATURE_ITERS {
        let m1 = a + (b - a) / 3.0;
        let m2 = b - (b - a) / 3.0;
        if nll(rows, m1.exp(), &mut scratch) < nll(rows, m2.exp(), &mut scratch) {
            b = m2;
        } else {
            a = m1;
        }
    }
    let temperature = ((a + b) / 2.0).exp();
    ensure!(
        temperature.is_finite() && temperature > 0.0,
        "the temperature search produced {temperature}"
    );
    let at_fit = nll(rows, temperature, &mut scratch);
    Ok(TemperatureFit {
        temperature,
        at_lower_bound: nll(rows, TEMPERATURE_LO, &mut scratch) <= at_fit,
        at_upper_bound: nll(rows, TEMPERATURE_HI, &mut scratch) <= at_fit,
    })
}

/// The temperature minimising held-out NLL: ternary search on `log T` over
/// `[TEMPERATURE_LO, TEMPERATURE_HI]`, [`TEMPERATURE_ITERS`] iterations — `fit_temperature`.
pub fn fit_temperature(rows: &LetterRows) -> Result<TemperatureFit> {
    let width = rows.width;
    search_temperature(&NllRows {
        z: rows.logits.iter().map(|v| f64::from(*v)).collect(),
        bounds: (0..rows.len()).map(|i| (i * width, width)).collect(),
        gold: &rows.gold,
    })
}

/// Mean negative log-likelihood of CORAL probabilities [`calibrate_coral`] at temperature `t`.
///
/// Gold probabilities are clamped to [`f64::MIN_POSITIVE`] before taking `ln` so zero-mass bins
/// produced by monotone projection never yield `-inf` or `NaN` during the search.
fn coral_nll(rows: &LetterRows, t: f64, per_row: &mut [f64]) -> Result<f64> {
    let t_only = temperature_only(t);
    for (i, slot) in per_row.iter_mut().enumerate() {
        let cal =
            calibrate_coral("calibration-fit", rows.row(i), &t_only).map_err(|e| e.to_string())?;
        let p_gold = cal.probs[rows.gold(i)].max(f64::MIN_POSITIVE);
        *slot = p_gold.ln();
    }
    Ok(-(pairwise_sum(per_row) / per_row.len() as f64))
}

/// The temperature minimising held-out CORAL NLL for ordinal `score` slots: ternary search on
/// `log T` over `[TEMPERATURE_LO, TEMPERATURE_HI]`, [`TEMPERATURE_ITERS`] iterations.
pub fn fit_temperature_coral(rows: &LetterRows) -> Result<TemperatureFit> {
    ensure!(
        !rows.is_empty(),
        "logits must be 2-D and non-empty, got 0 rows"
    );
    let min_rows = MIN_BINS as usize + RESERVED_NOUL_ROWS;
    ensure!(
        rows.width() >= min_rows,
        "CORAL score slot needs at least {min_rows} rows (2 bins + noul), got {}",
        rows.width()
    );
    let mut per_row = vec![0.0; rows.len()];
    let (lo, hi) = (TEMPERATURE_LO.ln(), TEMPERATURE_HI.ln());
    let (mut a, mut b) = (lo, hi);
    for _ in 0..TEMPERATURE_ITERS {
        let m1 = a + (b - a) / 3.0;
        let m2 = b - (b - a) / 3.0;
        if coral_nll(rows, m1.exp(), &mut per_row)? < coral_nll(rows, m2.exp(), &mut per_row)? {
            b = m2;
        } else {
            a = m1;
        }
    }
    let temperature = ((a + b) / 2.0).exp();
    ensure!(
        temperature.is_finite() && temperature > 0.0,
        "the temperature search produced {temperature}"
    );
    let at_fit = coral_nll(rows, temperature, &mut per_row)?;
    Ok(TemperatureFit {
        temperature,
        at_lower_bound: coral_nll(rows, TEMPERATURE_LO, &mut per_row)? <= at_fit,
        at_upper_bound: coral_nll(rows, TEMPERATURE_HI, &mut per_row)? <= at_fit,
    })
}

/// One row read through [`calibrate`] at one entry: the runtime's own view of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowScore {
    /// The winning row, first maximum (what `answer.rs` serves and `np.argmax` returns).
    pub top: usize,
    /// `p_top - p_second`: the reported `score`, compared against `noul_margin`.
    pub margin: f64,
    /// `p_top`: what ECE bins.
    pub confidence: f64,
    /// `p(gold)`: what the nonconformity score `1 - p(gold)` is made of.
    pub p_gold: f64,
    pub correct: bool,
    /// Rows in the conformal set (`p >= conformal_quantile`, plus the top row).
    pub set_size: usize,
    pub gold_in_set: bool,
}

/// Every row through [`calibrate`] at `entry`.
pub fn score_rows(rows: &LetterRows, entry: &CalibrationEntry) -> Result<Vec<RowScore>> {
    let mut out = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        let gold = rows.gold(i);
        let cal = calibrate("calibration-fit", rows.row(i), entry).map_err(|e| e.to_string())?;
        out.push(RowScore {
            top: cal.top,
            margin: cal.margin,
            confidence: cal.probs[cal.top],
            p_gold: cal.probs[gold],
            correct: cal.top == gold,
            set_size: cal.set.len(),
            gold_in_set: cal.set.contains(&gold),
        });
    }
    Ok(out)
}

/// Every ordinal `score` row through [`calibrate_coral`] at `entry`.
pub fn score_rows_coral(rows: &LetterRows, entry: &CalibrationEntry) -> Result<Vec<RowScore>> {
    let mut out = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        let gold = rows.gold(i);
        let cal =
            calibrate_coral("calibration-fit", rows.row(i), entry).map_err(|e| e.to_string())?;
        out.push(RowScore {
            top: cal.top,
            margin: cal.margin,
            confidence: cal.probs[cal.top],
            p_gold: cal.probs[gold],
            correct: cal.top == gold,
            set_size: cal.set.len(),
            gold_in_set: cal.set.contains(&gold),
        });
    }
    Ok(out)
}

/// The entry that reads rows at `temperature` and nothing else: a set holding only the top row,
/// no margin abstention. What the fit scores through before the other two parameters exist.
pub fn temperature_only(temperature: f64) -> CalibrationEntry {
    CalibrationEntry::new(temperature, 1.0, 0.0)
}

/// `fit_noul_margin`: the smallest observed margin whose retained set (`margin >= thr`) reaches
/// `target` precision under the finite-sample Wilson score lower confidence bound ([`WILSON_Z`]);
/// if no threshold satisfies the bound, returns [`ABSTAIN_ALL_NOUL_MARGIN`] (`> 1.0`) so the
/// runtime abstains on every row rather than retaining a noisy single maximum-margin row.
pub fn fit_noul_margin(margins: &[f64], correct: &[bool], target: f64) -> Result<f64> {
    ensure!(
        !margins.is_empty(),
        "margins must be 1-D and non-empty, got 0"
    );
    ensure!(
        margins.len() == correct.len(),
        "margins/correct length mismatch: {} vs {}",
        margins.len(),
        correct.len()
    );
    ensure!(
        margins.iter().all(|m| m.is_finite()),
        "margins contain a non-finite value"
    );
    ensure!(
        target > 0.0 && target <= 1.0,
        "target_precision must be in (0, 1], got {target}"
    );
    let n = margins.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| margins[*a].total_cmp(&margins[*b]));
    let total_right = correct.iter().filter(|c| **c).count();
    let mut right_below = 0usize;
    let mut i = 0usize;
    while i < n {
        let thr = margins[order[i]];
        let kept = n - i;
        let right = total_right - right_below;
        if wilson_lower_bound(right, kept, WILSON_Z) >= target {
            return Ok(thr);
        }
        while i < n && margins[order[i]] == thr {
            right_below += usize::from(correct[order[i]]);
            i += 1;
        }
    }
    Ok(ABSTAIN_ALL_NOUL_MARGIN)
}

/// `split_conformal_threshold`: `q̂` on the **nonconformity** scale, from each row's `p(gold)`.
///
/// Not a probability cutoff. [`probability_cutoff_from_nonconformity`] is the only way it may
/// reach a [`CalibrationEntry`].
pub fn split_conformal_nonconformity(p_gold: &[f64], alpha: f64) -> Result<f64> {
    ensure!(
        !p_gold.is_empty(),
        "calibration probs must be 2-D non-empty, got 0 rows"
    );
    ensure!(
        p_gold.iter().all(|p| p.is_finite()),
        "a calibrated probability is non-finite"
    );
    ensure!(
        alpha > 0.0 && alpha < 1.0,
        "alpha must be in (0, 1), got {alpha}"
    );
    let mut scores: Vec<f64> = p_gold.iter().map(|p| 1.0 - p).collect();
    scores.sort_by(f64::total_cmp);
    let n = scores.len();
    // Finite-sample correction, in Python's float order: `(n + 1) * (1 - alpha)`, `ceil`, then
    // int / int true division (correctly rounded, as IEEE division of the two exact values is).
    let q = (((n + 1) as f64 * (1.0 - alpha)).ceil() / n as f64).min(1.0);
    // `method="higher"`: `sorted[ceil((n - 1) * q)]`.
    let index = ((n - 1) as f64 * q).ceil() as usize;
    ensure!(index < n, "quantile index {index} is outside {n} scores");
    Ok(scores[index])
}

/// `probability_cutoff_from_nonconformity`: `1 - q̂`, the number `conformal_quantile` means.
pub fn probability_cutoff_from_nonconformity(q_hat: f64) -> Result<f64> {
    ensure!(
        q_hat.is_finite(),
        "nonconformity quantile must be a finite number, got {q_hat}"
    );
    ensure!(
        (0.0..=1.0).contains(&q_hat),
        "nonconformity quantile must be in [0, 1], got {q_hat}"
    );
    Ok(1.0 - q_hat)
}

/// `expected_calibration_error`: equal-width binned ECE (`ece_ew15` at `n_bins = 15`) over the
/// top-class confidence, and the number of bins that carried mass. Canonical gated ECE metric.
pub fn expected_calibration_error(
    confidence: &[f64],
    correct: &[bool],
    n_bins: usize,
) -> Result<(f64, usize)> {
    crate::eval_metrics::ece_ew(confidence, correct, n_bins)
}

/// Fit a binary Platt logistic calibrator through `ojas-calibrate`.
pub fn fit_platt(logits: &[f64], labels: &[bool], config: &PlattConfig) -> Result<PlattScaler> {
    let budget = calibration_budget(logits.len());
    PlattScaler::fit(logits, labels, config, &budget)
        .map_err(|e| format!("ojas-calibrate PlattScaler::fit: {e}"))
}

/// Fit a non-parametric PAVA isotonic calibrator through `ojas-calibrate`.
pub fn fit_isotonic(scores: &[f64], labels: &[bool]) -> Result<IsotonicCalibrator> {
    let budget = calibration_budget(scores.len() * 4);
    IsotonicCalibrator::fit(scores, labels, &budget)
        .map_err(|e| format!("ojas-calibrate IsotonicCalibrator::fit: {e}"))
}

/// Solve an optimal `(t_low, t_high)` selective-classification abstain band through
/// `ojas-calibrate`'s [`DualThresholdSolver`].
pub fn solve_dual_threshold(
    probs: &[f64],
    labels: &[bool],
    objective: &DualThresholdObjective,
) -> Result<DualThresholdSolution> {
    let budget = calibration_budget(probs.len() * 8 + objective.max_candidates * 4);
    DualThresholdSolver::solve(probs, labels, objective, &budget)
        .map_err(|e| format!("ojas-calibrate DualThresholdSolver::solve: {e}"))
}

/// Evaluate a [`DualThresholdPolicy`] under class-prior shift from `source_prior` to
/// `target_prior` through `ojas-calibrate`'s [`PriorShiftReport::evaluate`].
pub fn evaluate_prior_shift(
    probs: &[f64],
    labels: &[bool],
    source_prior: f64,
    target_prior: f64,
    policy: &DualThresholdPolicy,
) -> Result<PriorShiftReport> {
    let budget = calibration_budget(probs.len() * 8);
    PriorShiftReport::evaluate(probs, labels, source_prior, target_prior, policy, &budget)
        .map_err(|e| format!("ojas-calibrate PriorShiftReport::evaluate: {e}"))
}

/// J1's ECE bin count (`campaign/job-model-preregistered.json` `metrics.ece`): 15 equal-mass bins.
pub const ECE_EQUAL_MASS_BINS: usize = 15;

/// J1's ECE (`metrics.ece`; `amendment_2026_11_15_j4_step_11` `metrics_detail.ece`) over
/// `(probability, row index, correct)`: rows sorted by probability ascending, ties by row index;
/// bin i takes sorted rows `floor(i n / 15)` to `floor((i + 1) n / 15) - 1`; a bin with no row is
/// skipped. `None` on no row. The one owner: `qd-heads`' step-11 metrics and `qd-metal`'s D3
/// quantisation gate both call it. (`expected_calibration_error` above is the other, equal-width,
/// definition the calibration fit is pinned to; the two answer different registrations.)
pub fn ece_equal_mass(rows: &mut [(f64, usize, bool)]) -> Option<f64> {
    let n = rows.len();
    if n == 0 {
        return None;
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut e = 0.0;
    for i in 0..ECE_EQUAL_MASS_BINS {
        let (lo, hi) = (
            i * n / ECE_EQUAL_MASS_BINS,
            (i + 1) * n / ECE_EQUAL_MASS_BINS,
        );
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

/// What `ece_gate` returns, as data.
#[derive(Debug, Clone, PartialEq)]
pub enum EceState {
    Ran {
        value: f64,
        n: usize,
        populated_bins: usize,
        /// `value <= ECE_THRESHOLD`. Reported, not gated on, by every caller in this crate.
        passed: bool,
    },
    NotRun {
        reason: String,
    },
}

impl EceState {
    /// The report's shape, which `qd-export`'s calibration gate reads
    /// (`calibration_gate.rs::check_ece`): `ran` with its value and verdict, or `not_run` with
    /// the reason. One writer, so a letter entry and the span entry cannot drift apart.
    pub fn to_json(&self) -> Value {
        match self {
            EceState::Ran {
                value,
                n,
                populated_bins,
                passed,
            } => json!({
                "state": "ran", "value": value, "n": n, "populated_bins": populated_bins,
                "passed": passed, "threshold": ECE_THRESHOLD, "bins": ECE_BINS,
            }),
            EceState::NotRun { reason } => json!({"state": "not_run", "reason": reason}),
        }
    }
}

/// `ece_gate` at its defaults: not run below [`ECE_MIN_SAMPLES`], otherwise the ECE against
/// [`ECE_THRESHOLD`] over [`ECE_BINS`] bins.
pub fn ece_state(confidence: &[f64], correct: &[bool]) -> Result<EceState> {
    let n = confidence.len();
    if n < ECE_MIN_SAMPLES {
        return Ok(EceState::NotRun {
            reason: format!(
                "ECE needs at least {ECE_MIN_SAMPLES} examples to be meaningful; got {n}. A \
                 binned calibration error over a small sample measures the binning."
            ),
        });
    }
    let (value, populated_bins) = expected_calibration_error(confidence, correct, ECE_BINS)?;
    Ok(EceState::Ran {
        value,
        n,
        populated_bins,
        passed: value <= ECE_THRESHOLD,
    })
}

/// One fitted entry and the numbers it was made from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntryFit {
    pub n: usize,
    pub n_temp: usize,
    pub n_margin: usize,
    pub n_conformal: usize,
    pub temperature: TemperatureFit,
    /// `q̂`, nonconformity scale. Reported; never written into the table.
    pub nonconformity_quantile: f64,
    /// `1 - q̂`: what the table's `conformal_quantile` holds.
    pub conformal_quantile: f64,
    pub noul_margin: f64,
}

impl EntryFit {
    /// The runtime's entry. Ranges are checked where the fit is produced rather than where the
    /// table is loaded (`CalibrationEntryFit.__post_init__` / `CalibrationEntry::validate`).
    pub fn entry(&self) -> CalibrationEntry {
        CalibrationEntry::new(
            self.temperature.temperature,
            self.conformal_quantile,
            self.noul_margin,
        )
    }
}

/// Fit one entry on three disjoint splits ([`disjoint_three_way_split`]):
/// * `temp_idx` fits the temperature by NLL,
/// * `margin_idx` (scored at that temperature, excluding `top == noul_row`) fits `noul_margin`
///   via the Wilson lower bound at `target_precision`, and
/// * `conf_idx` (scored at that temperature) fits the split-conformal cutoff `1 - q̂` at `alpha`.
pub fn fit_entry(rows: &LetterRows, alpha: f64, target_precision: f64) -> Result<EntryFit> {
    let (temp_idx, margin_idx, conf_idx) = disjoint_three_way_split(rows.len())?;
    let temp_rows = rows.subset(&temp_idx)?;
    let margin_rows = rows.subset(&margin_idx)?;
    let conf_rows = rows.subset(&conf_idx)?;

    let temperature = fit_temperature(&temp_rows)?;
    let t_only = temperature_only(temperature.temperature);

    let noul_row = rows.width() - RESERVED_NOUL_ROWS;
    let scored_margin = score_rows(&margin_rows, &t_only)?;
    let mut margins = Vec::with_capacity(scored_margin.len());
    let mut correct = Vec::with_capacity(scored_margin.len());
    for s in &scored_margin {
        if s.top != noul_row {
            margins.push(s.margin);
            correct.push(s.correct);
        }
    }
    let noul_margin = if margins.is_empty() {
        ABSTAIN_ALL_NOUL_MARGIN
    } else {
        fit_noul_margin(&margins, &correct, target_precision)?
    };

    let scored_conf = score_rows(&conf_rows, &t_only)?;
    let p_gold: Vec<f64> = scored_conf.iter().map(|s| s.p_gold).collect();
    let nonconformity_quantile = split_conformal_nonconformity(&p_gold, alpha)?;
    let conformal_quantile = probability_cutoff_from_nonconformity(nonconformity_quantile)?;
    entry_fit(
        rows.len(),
        temp_idx.len(),
        margin_idx.len(),
        conf_idx.len(),
        temperature,
        nonconformity_quantile,
        conformal_quantile,
        noul_margin,
    )
}

/// Fit one ordinal `score` entry on three disjoint splits ([`disjoint_three_way_split`]) under
/// CORAL probabilities ([`calibrate_coral`]):
/// * `temp_idx` fits the temperature by CORAL NLL ([`fit_temperature_coral`]),
/// * `margin_idx` (scored via [`score_rows_coral`] at that temperature, excluding
///   `top == noul_row`) fits `noul_margin` via the Wilson lower bound at `target_precision`, and
/// * `conf_idx` (scored via [`score_rows_coral`] at that temperature) fits the split-conformal
///   cutoff `1 - q̂` at `alpha`.
pub fn fit_entry_coral(rows: &LetterRows, alpha: f64, target_precision: f64) -> Result<EntryFit> {
    let (temp_idx, margin_idx, conf_idx) = disjoint_three_way_split(rows.len())?;
    let temp_rows = rows.subset(&temp_idx)?;
    let margin_rows = rows.subset(&margin_idx)?;
    let conf_rows = rows.subset(&conf_idx)?;

    let temperature = fit_temperature_coral(&temp_rows)?;
    let t_only = temperature_only(temperature.temperature);

    let noul_row = rows.width() - RESERVED_NOUL_ROWS;
    let scored_margin = score_rows_coral(&margin_rows, &t_only)?;
    let mut margins = Vec::with_capacity(scored_margin.len());
    let mut correct = Vec::with_capacity(scored_margin.len());
    for s in &scored_margin {
        if s.top != noul_row {
            margins.push(s.margin);
            correct.push(s.correct);
        }
    }
    let noul_margin = if margins.is_empty() {
        ABSTAIN_ALL_NOUL_MARGIN
    } else {
        fit_noul_margin(&margins, &correct, target_precision)?
    };

    let scored_conf = score_rows_coral(&conf_rows, &t_only)?;
    let p_gold: Vec<f64> = scored_conf.iter().map(|s| s.p_gold).collect();
    let nonconformity_quantile = split_conformal_nonconformity(&p_gold, alpha)?;
    let conformal_quantile = probability_cutoff_from_nonconformity(nonconformity_quantile)?;
    entry_fit(
        rows.len(),
        temp_idx.len(),
        margin_idx.len(),
        conf_idx.len(),
        temperature,
        nonconformity_quantile,
        conformal_quantile,
        noul_margin,
    )
}

/// The checks every fitted entry passes, and the [`EntryFit`] they describe.
#[allow(clippy::too_many_arguments)]
fn entry_fit(
    n: usize,
    n_temp: usize,
    n_margin: usize,
    n_conformal: usize,
    temperature: TemperatureFit,
    nonconformity_quantile: f64,
    conformal_quantile: f64,
    noul_margin: f64,
) -> Result<EntryFit> {
    ensure!(
        temperature.temperature.is_finite() && temperature.temperature > 0.0,
        "temperature must be finite and > 0, got {}",
        temperature.temperature
    );
    ensure!(
        conformal_quantile.is_finite() && (0.0..=1.0).contains(&conformal_quantile),
        "conformal_quantile must be finite and in [0, 1], got {conformal_quantile}"
    );
    ensure!(
        noul_margin.is_finite() && noul_margin >= 0.0,
        "noul_margin must be finite and >= 0, got {noul_margin}"
    );
    Ok(EntryFit {
        n,
        n_temp,
        n_margin,
        n_conformal,
        temperature,
        nonconformity_quantile,
        conformal_quantile,
        noul_margin,
    })
}

/// The span rows of the table's one span entry: per row, the start and end pointers' scores over
/// the runtime's rows (`answer.rs::span_rows`: one per line start, the abstention last) and each
/// pointer's gold row. Rows differ in width, because contexts differ in line count.
///
/// What a span verdict line carries since 2026-10-07 (`tools/real_ft_run.py::_decode`:
/// `start_logits`, `end_logits`, `gold_start`, `gold_end`) —
/// `GAP-CALIB-SPAN-NOT-FITTABLE-FROM-VERDICTS`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpanRows {
    start: Vec<Vec<f32>>,
    end: Vec<Vec<f32>>,
    gold_start: Vec<usize>,
    gold_end: Vec<usize>,
}

impl SpanRows {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one row. Refuses what the runtime's pointer decode could not produce: unequal or
    /// fewer than two rows (a context has at least one line, plus the abstention), a non-finite
    /// score, a gold row outside the rows, one pointer's gold abstaining without the other's, and
    /// a gold span that runs backwards.
    pub fn push(
        &mut self,
        start: &[f32],
        end: &[f32],
        gold_start: usize,
        gold_end: usize,
    ) -> Result<()> {
        let rows = start.len();
        ensure!(
            end.len() == rows,
            "{rows} start scores and {} end scores: both pointers range over one context's rows",
            end.len()
        );
        ensure!(
            rows >= 2,
            "a span row needs at least 2 pointer rows (a line and the abstention), got {rows}"
        );
        ensure!(
            start.iter().chain(end).all(|v| v.is_finite()),
            "a pointer score is non-finite; a fit over it would fit nothing the runtime serves"
        );
        ensure!(
            gold_start < rows && gold_end < rows,
            "gold rows ({gold_start}, {gold_end}) are outside {rows} pointer rows"
        );
        let noul = rows - RESERVED_NOUL_ROWS;
        ensure!(
            (gold_start == noul) == (gold_end == noul),
            "gold rows ({gold_start}, {gold_end}): one pointer abstains (row {noul}) and the other \
             does not, which no span gold is"
        );
        ensure!(
            gold_start <= gold_end,
            "gold span ({gold_start}, {gold_end}) runs backwards"
        );
        self.start.push(start.to_vec());
        self.end.push(end.to_vec());
        self.gold_start.push(gold_start);
        self.gold_end.push(gold_end);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.gold_start.len()
    }

    pub fn is_empty(&self) -> bool {
        self.gold_start.is_empty()
    }

    /// Row `i`'s pointer rows, abstention included.
    pub fn width(&self, i: usize) -> usize {
        self.start[i].len()
    }

    /// The rows at `indices`, in the order given — order is part of the fit, as for
    /// [`LetterRows::subset`].
    pub fn subset(&self, indices: &[usize]) -> Result<Self> {
        let mut out = Self::new();
        for &i in indices {
            ensure!(
                i < self.len(),
                "row index {i} is outside {} rows",
                self.len()
            );
            out.start.push(self.start[i].clone());
            out.end.push(self.end[i].clone());
            out.gold_start.push(self.gold_start[i]);
            out.gold_end.push(self.gold_end[i]);
        }
        Ok(out)
    }
}

/// Per-example joint span log-likelihood under one temperature: for each span example `i`,
/// `log P_start(gold_start_i | T) + log P_end(gold_end_i | T)`, averaged over the `n` examples.
fn span_joint_nll(
    rows: &SpanRows,
    t: f64,
    shifted: &mut [f64],
    exps: &mut [f64],
    per_example: &mut [f64],
) -> f64 {
    let row_ll = |scores: &[f32], gold: usize, shifted: &mut [f64], exps: &mut [f64]| -> f64 {
        let width = scores.len();
        let mut max = f64::from(scores[0]) / t;
        for (dst, &raw) in shifted[..width].iter_mut().zip(scores) {
            let v = f64::from(raw) / t;
            *dst = v;
            if v > max {
                max = v;
            }
        }
        for (dst, e) in shifted[..width].iter_mut().zip(exps.iter_mut()) {
            *dst -= max;
            *e = dst.exp();
        }
        let log_sum = pairwise_sum(&exps[..width]).ln();
        shifted[gold] - log_sum
    };
    for i in 0..rows.len() {
        let ll_s = row_ll(&rows.start[i], rows.gold_start[i], shifted, exps);
        let ll_e = row_ll(&rows.end[i], rows.gold_end[i], shifted, exps);
        per_example[i] = ll_s + ll_e;
    }
    -(pairwise_sum(per_example) / per_example.len() as f64)
}

/// The span entry's temperature: one, because `answer.rs` reads both pointers through the one
/// span entry. Minimizes per-example joint NLL `-(1/n) * sum_i (log P_start(gs_i) + log P_end(ge_i))`
/// over the `n` span examples — `calibration_fit.py::fit_span_temperature`.
pub fn fit_span_temperature(rows: &SpanRows) -> Result<TemperatureFit> {
    ensure!(!rows.is_empty(), "span rows must be non-empty, got 0 rows");
    let widest = (0..rows.len()).map(|i| rows.width(i)).max().unwrap_or(0);
    let mut shifted = vec![0.0; widest];
    let mut exps = vec![0.0; widest];
    let mut per_example = vec![0.0; rows.len()];
    let (lo, hi) = (TEMPERATURE_LO.ln(), TEMPERATURE_HI.ln());
    let (mut a, mut b) = (lo, hi);
    for _ in 0..TEMPERATURE_ITERS {
        let m1 = a + (b - a) / 3.0;
        let m2 = b - (b - a) / 3.0;
        if span_joint_nll(rows, m1.exp(), &mut shifted, &mut exps, &mut per_example)
            < span_joint_nll(rows, m2.exp(), &mut shifted, &mut exps, &mut per_example)
        {
            b = m2;
        } else {
            a = m1;
        }
    }
    let temperature = ((a + b) / 2.0).exp();
    ensure!(
        temperature.is_finite() && temperature > 0.0,
        "the temperature search produced {temperature}"
    );
    let at_fit = span_joint_nll(rows, temperature, &mut shifted, &mut exps, &mut per_example);
    Ok(TemperatureFit {
        temperature,
        at_lower_bound: span_joint_nll(
            rows,
            TEMPERATURE_LO,
            &mut shifted,
            &mut exps,
            &mut per_example,
        ) <= at_fit,
        at_upper_bound: span_joint_nll(
            rows,
            TEMPERATURE_HI,
            &mut shifted,
            &mut exps,
            &mut per_example,
        ) <= at_fit,
    })
}

/// One span row read through [`calibrate`] at one entry, by `answer.rs`'s span rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpanScore {
    /// Each pointer's winning row, first maximum.
    pub start: usize,
    pub end: usize,
    /// `min(start.margin, end.margin)`: the span's reported `score`, against `noul_margin`.
    pub margin: f64,
    /// The span abstains whatever the margin: a pointer chose the abstention, or the end is
    /// before the start (`answer.rs`: "it is not a span").
    pub abstains_by_rule: bool,
    /// The verdict before the margin: right when it abstains by rule on a gold abstention, or
    /// points at exactly the gold span. What `noul_margin` is fitted against, as a letter row's
    /// `correct` is.
    pub correct: bool,
    /// The gold is the abstention.
    pub gold_abstains: bool,
    /// Each pointer's `p(gold)`, and whether its conformal set holds the gold.
    pub p_gold_start: f64,
    pub p_gold_end: f64,
    /// Joint gold probability `p_gold_start * p_gold_end` for per-example conformal scoring.
    pub p_gold_joint: f64,
    pub gold_in_set_start: bool,
    pub gold_in_set_end: bool,
    /// Whether the joint `(start, end)` gold is in the per-example conformal set.
    pub gold_in_set: bool,
    /// Each pointer's top probability after the entry's temperature.
    pub p_top_start: f64,
    pub p_top_end: f64,
    /// Joint top probability `p_top_start * p_top_end`: what per-example span ECE bins.
    pub p_top_joint: f64,
    /// Whether each pointer's winning row is its gold row (the abstention row included).
    pub start_hit: bool,
    pub end_hit: bool,
}

impl SpanScore {
    /// `answer.rs`'s span answer at `noul_margin`: answered iff no rule abstains and the margin
    /// reaches it.
    pub fn answered(&self, noul_margin: f64) -> bool {
        !self.abstains_by_rule && self.margin >= noul_margin
    }

    /// Whether what the runtime serves at `noul_margin` is right: the gold span when it answers,
    /// a gold abstention when it abstains.
    pub fn served_correct(&self, noul_margin: f64) -> bool {
        if self.answered(noul_margin) {
            self.correct
        } else {
            self.gold_abstains
        }
    }
}

/// Every span row through [`calibrate`] at `entry`, by `answer.rs`'s span rule.
pub fn score_span_rows(rows: &SpanRows, entry: &CalibrationEntry) -> Result<Vec<SpanScore>> {
    let mut out = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        let noul = rows.width(i) - RESERVED_NOUL_ROWS;
        let (gs, ge) = (rows.gold_start[i], rows.gold_end[i]);
        let start =
            calibrate("calibration-fit", &rows.start[i], entry).map_err(|e| e.to_string())?;
        let end = calibrate("calibration-fit", &rows.end[i], entry).map_err(|e| e.to_string())?;
        let abstains_by_rule = start.top == noul || end.top == noul || end.top < start.top;
        let gold_abstains = gs == noul;
        let p_gold_start = start.probs[gs];
        let p_gold_end = end.probs[ge];
        let p_gold_joint = p_gold_start * p_gold_end;
        let p_top_start = start.probs[start.top];
        let p_top_end = end.probs[end.top];
        let p_top_joint = p_top_start * p_top_end;
        let start_hit = start.top == gs;
        let end_hit = end.top == ge;
        let gold_in_set = p_gold_joint >= entry.conformal_quantile || (start_hit && end_hit);
        out.push(SpanScore {
            start: start.top,
            end: end.top,
            margin: start.margin.min(end.margin),
            abstains_by_rule,
            correct: if abstains_by_rule {
                gold_abstains
            } else {
                start_hit && end_hit
            },
            gold_abstains,
            p_gold_start,
            p_gold_end,
            p_gold_joint,
            gold_in_set_start: start.set.contains(&gs),
            gold_in_set_end: end.set.contains(&ge),
            gold_in_set,
            p_top_start,
            p_top_end,
            p_top_joint,
            start_hit,
            end_hit,
        });
    }
    Ok(out)
}

/// The span entry's calibration check over `n` joint `(start, end)` span examples.
/// Confidence is each example's joint top probability `p_top_start * p_top_end` after the fitted
/// temperature, and correctness is exact joint match `start_hit && end_hit`. Enforces
/// [`ECE_MIN_SAMPLES`] on true span example count `n` (so 50 spans do not pass as 100 pointers).
pub fn span_ece_state(scored: &[SpanScore]) -> Result<EceState> {
    let confidence: Vec<f64> = scored.iter().map(|s| s.p_top_joint).collect();
    let correct: Vec<bool> = scored.iter().map(|s| s.start_hit && s.end_hit).collect();
    ece_state(&confidence, &correct)
}

/// What scoring span rows with fitted parameters measured, by `answer.rs`'s span rule: the
/// report's `span.scored` section. `ece_after` is [`span_ece_state`] over the scored rows, which
/// is where `qd-export`'s gate reads a span entry's check (`/span/scored/ece_after`).
pub fn summarise_spans(
    scored: &[Option<(SpanScore, CalibrationEntry)>],
    how: &str,
) -> Result<Value> {
    let rows: Vec<&(SpanScore, CalibrationEntry)> = scored.iter().flatten().collect();
    let n = rows.len();
    let count = |f: &dyn Fn(&SpanScore, &CalibrationEntry) -> bool| {
        rows.iter().filter(|(s, e)| f(s, e)).count()
    };
    let answered = count(&|s, e| s.answered(e.noul_margin));
    let answered_correct = count(&|s, e| s.answered(e.noul_margin) && s.correct);
    let ratio = |num: usize, den: usize| -> Value {
        if den == 0 {
            Value::Null
        } else {
            json!(num as f64 / den as f64)
        }
    };
    let spans_covered = count(&|s, _| s.gold_in_set);
    let pointers_covered = rows
        .iter()
        .map(|(s, _)| usize::from(s.gold_in_set_start) + usize::from(s.gold_in_set_end))
        .sum::<usize>();
    let ece = if n == 0 {
        json!({"state": "not_run", "reason": "no row of this entry could be scored"})
    } else {
        let scores: Vec<SpanScore> = rows.iter().map(|(s, _)| *s).collect();
        span_ece_state(&scores)?.to_json()
    };
    Ok(json!({
        "how": how,
        "n_scored": n,
        "n_not_scored": scored.len() - n,
        "ece_after": ece,
        "gold_abstains": count(&|s, _| s.gold_abstains),
        "verdict_correct": count(&|s, _| s.correct),
        "abstained_by_rule": count(&|s, _| s.abstains_by_rule),
        "abstained_by_margin": count(&|s, e| !s.abstains_by_rule && s.margin < e.noul_margin),
        "answered": answered,
        "answered_correct": answered_correct,
        "answered_precision": ratio(answered_correct, answered),
        "served_correct": count(&|s, e| s.served_correct(e.noul_margin)),
        "served_accuracy": ratio(count(&|s, e| s.served_correct(e.noul_margin)), n),
        "span_conformal_coverage": ratio(spans_covered, n),
        "pointer_conformal_coverage": ratio(pointers_covered, 2 * n),
    }))
}

/// Fit the span entry on three disjoint splits ([`disjoint_three_way_split`]):
/// * `temp_idx` fits temperature via per-example joint NLL ([`fit_span_temperature`]),
/// * `margin_idx` (excluding `abstains_by_rule`) fits `noul_margin` via the Wilson lower bound,
/// * `conf_idx` fits the split-conformal cutoff `1 - q̂` over per-example joint `p_gold_joint`.
pub fn fit_span_entry(rows: &SpanRows, alpha: f64, target_precision: f64) -> Result<EntryFit> {
    let (temp_idx, margin_idx, conf_idx) = disjoint_three_way_split(rows.len())?;
    let temp_rows = rows.subset(&temp_idx)?;
    let margin_rows = rows.subset(&margin_idx)?;
    let conf_rows = rows.subset(&conf_idx)?;

    let temperature = fit_span_temperature(&temp_rows)?;
    let t_only = temperature_only(temperature.temperature);

    let scored_margin = score_span_rows(&margin_rows, &t_only)?;
    let mut margins = Vec::with_capacity(scored_margin.len());
    let mut correct = Vec::with_capacity(scored_margin.len());
    for s in &scored_margin {
        if !s.abstains_by_rule {
            margins.push(s.margin);
            correct.push(s.correct);
        }
    }
    let noul_margin = if margins.is_empty() {
        ABSTAIN_ALL_NOUL_MARGIN
    } else {
        fit_noul_margin(&margins, &correct, target_precision)?
    };

    let scored_conf = score_span_rows(&conf_rows, &t_only)?;
    let p_gold_joint: Vec<f64> = scored_conf.iter().map(|s| s.p_gold_joint).collect();
    let nonconformity_quantile = split_conformal_nonconformity(&p_gold_joint, alpha)?;
    let conformal_quantile = probability_cutoff_from_nonconformity(nonconformity_quantile)?;
    entry_fit(
        rows.len(),
        temp_idx.len(),
        margin_idx.len(),
        conf_idx.len(),
        temperature,
        nonconformity_quantile,
        conformal_quantile,
        noul_margin,
    )
}

/// Full selective-prediction summary built from [`RiskCoveragePoint`] operating points.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectivePredictionSummary {
    /// Area Under the Risk-Coverage curve (lower is better; in `[0.0, 1.0]`).
    pub aurc: f64,
    /// Optimal (oracle) AURC for a model with the same overall error rate.
    pub oracle_aurc: f64,
    /// Excess AURC (`aurc - oracle_aurc`; `0.0` for a perfect confidence ranking).
    pub e_aurc: f64,
    /// Tie-grouped risk-coverage operating points in descending confidence order.
    pub curve: Vec<RiskCoveragePoint>,
}

/// Difficulty stratification and abstention concentration summary on hard vs easy PRs.
#[derive(Debug, Clone, PartialEq)]
pub struct HardPrStratification {
    /// Enrichment ratio `(hard_abstained / total_abstained) / (hard_count / total_count)`.
    /// `None` when `total_abstained == 0` or `hard_count == 0`.
    pub concentration: Option<f64>,
    /// Share of all abstentions that fell on hard PRs (`hard_abstained / total_abstained`).
    pub hard_abstention_share: Option<f64>,
    /// Fraction of all evaluated PRs stratified as hard (`hard_count / total_count`).
    pub hard_base_rate: f64,
    /// Abstention rate among hard PRs (`hard_abstained / hard_count`).
    pub hard_abstention_rate: Option<f64>,
    /// Abstention rate among easy PRs (`easy_abstained / easy_count`).
    pub easy_abstention_rate: Option<f64>,
    /// Overall abstention rate (`total_abstained / total_count`).
    pub overall_abstention_rate: f64,
    /// Number of PRs stratified as hard.
    pub hard_count: usize,
    /// Number of PRs stratified as easy.
    pub easy_count: usize,
    /// Number of hard PRs that abstained.
    pub hard_abstained: usize,
    /// Number of easy PRs that abstained.
    pub easy_abstained: usize,
    /// Total abstained PRs (`hard_abstained + easy_abstained`).
    pub total_abstained: usize,
    /// Total evaluated PRs (`hard_count + easy_count`).
    pub total_count: usize,
    /// How difficulty strata were assigned (`"explicit"` or `"margin_quartile"`).
    pub stratification_source: &'static str,
}

#[inline]
fn canonical_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Build the canonical, permutation-invariant risk-coverage curve as [`RiskCoveragePoint`]s.
///
/// Samples are sorted descending by confidence and aggregated by exact score tie groups so
/// results are bit-identical regardless of input row order.
pub fn risk_coverage_curve(
    confidences: &[f64],
    correct: &[bool],
) -> Result<Vec<RiskCoveragePoint>> {
    ensure!(!confidences.is_empty(), "confidences must be non-empty");
    ensure!(
        confidences.len() == correct.len(),
        "confidences length ({}) != correct length ({})",
        confidences.len(),
        correct.len()
    );
    let mut pairs: Vec<(f64, bool)> = Vec::with_capacity(confidences.len());
    for (&raw_c, &ok) in confidences.iter().zip(correct.iter()) {
        ensure!(
            raw_c.is_finite(),
            "confidences must all be finite, got {raw_c}"
        );
        pairs.push((canonical_zero(raw_c), ok));
    }
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let n = pairs.len();
    let mut curve = Vec::new();
    let mut cum_accepted = 0usize;
    let mut cum_errors = 0usize;
    let mut idx = 0usize;
    while idx < n {
        let tau = pairs[idx].0;
        let tau_bits = tau.to_bits();
        while idx < n && pairs[idx].0.to_bits() == tau_bits {
            cum_accepted += 1;
            if !pairs[idx].1 {
                cum_errors += 1;
            }
            idx += 1;
        }
        let coverage = cum_accepted as f64 / n as f64;
        let abstained_count = n - cum_accepted;
        let abstention_rate = abstained_count as f64 / n as f64;
        let selective_risk = cum_errors as f64 / cum_accepted as f64;
        let weighted_cost = cum_errors as f64 / n as f64;
        curve.push(RiskCoveragePoint {
            t_low: tau,
            t_high: tau,
            coverage,
            abstention_rate,
            selective_risk,
            weighted_cost,
            accepted_count: cum_accepted,
            abstained_count,
            true_positives: cum_accepted - cum_errors,
            true_negatives: 0,
            false_positives: cum_errors,
            false_negatives: 0,
        });
    }
    Ok(curve)
}

/// Compute the full risk-coverage curve, AURC, oracle AURC, and E-AURC.
///
/// Delegates AURC and E-AURC to [`crate::eval_metrics::aurc`] and [`crate::eval_metrics::e_aurc`],
/// which step through each confidence tie group one sample at a time using the group's average
/// error rate. This matches the step-by-step finite-sample `oracle_aurc` so an optimal ranker
/// (including tied plateaus) achieves `e_aurc == 0.0`, while `curve` preserves the tie-grouped
/// operating points from [`risk_coverage_curve`].
///
/// With no ties the two are the same sum, `(1/N) * sum_k errors(k)/k`, but not the same rounding.
/// Tie-free inputs therefore keep the original step integration over `curve`, so reports written
/// before the delegation stay byte-identical (`tests/gate_report_exclude.rs`).
pub fn selective_prediction_summary(
    confidences: &[f64],
    correct: &[bool],
) -> Result<SelectivePredictionSummary> {
    let curve = risk_coverage_curve(confidences, correct)?;
    let n = confidences.len();

    let total_errors = correct.iter().filter(|ok| !**ok).count();
    let n_correct = n - total_errors;
    let mut oracle_sum = 0.0f64;
    for k in (n_correct + 1)..=n {
        oracle_sum += (k - n_correct) as f64 / k as f64;
    }
    let oracle_aurc = oracle_sum / n as f64;

    let (aurc, e_aurc) = if curve.len() == n {
        let mut aurc = 0.0f64;
        let mut prev_cov = 0.0f64;
        for pt in &curve {
            aurc += (pt.coverage - prev_cov) * pt.selective_risk;
            prev_cov = pt.coverage;
        }
        (aurc, aurc - oracle_aurc)
    } else {
        (
            crate::eval_metrics::aurc(confidences, correct)?,
            crate::eval_metrics::e_aurc(confidences, correct)?,
        )
    };

    Ok(SelectivePredictionSummary {
        aurc,
        oracle_aurc,
        e_aurc,
        curve,
    })
}

/// Stratify examples into hard vs easy PRs and compute hard-PR abstention concentration.
///
/// When `explicit_hard` is `Some`, uses those labels directly (`stratification_source = "explicit"`).
/// Otherwise, stratifies examples in the bottom quartile of top-2 probability margin
/// (`margin <= sorted_margins[(n - 1) / 4]`, `stratification_source = "margin_quartile"`).
pub fn hard_pr_abstention_concentration(
    margins: &[f64],
    abstained: &[bool],
    explicit_hard: Option<&[bool]>,
) -> Result<HardPrStratification> {
    ensure!(!margins.is_empty(), "margins must be non-empty");
    ensure!(
        margins.len() == abstained.len(),
        "margins length ({}) != abstained length ({})",
        margins.len(),
        abstained.len()
    );
    for &m in margins {
        ensure!(m.is_finite(), "margins must all be finite, got {m}");
    }
    let n = margins.len();
    let (hard_flags, source): (Vec<bool>, &'static str) = match explicit_hard {
        Some(flags) => {
            ensure!(
                flags.len() == n,
                "explicit_hard length ({}) != margins length ({n})",
                flags.len()
            );
            (flags.to_vec(), "explicit")
        }
        None => {
            let mut sorted: Vec<f64> = margins.iter().map(|&m| canonical_zero(m)).collect();
            sorted.sort_unstable_by(f64::total_cmp);
            let q25 = sorted[(n - 1) / 4];
            let flags = margins.iter().map(|&m| canonical_zero(m) <= q25).collect();
            (flags, "margin_quartile")
        }
    };

    let mut hard_count = 0usize;
    let mut hard_abstained = 0usize;
    let mut easy_abstained = 0usize;
    for (&is_hard, &is_abs) in hard_flags.iter().zip(abstained.iter()) {
        if is_hard {
            hard_count += 1;
            if is_abs {
                hard_abstained += 1;
            }
        } else if is_abs {
            easy_abstained += 1;
        }
    }
    let easy_count = n - hard_count;
    let total_abstained = hard_abstained + easy_abstained;
    let hard_base_rate = hard_count as f64 / n as f64;
    let overall_abstention_rate = total_abstained as f64 / n as f64;
    let hard_abstention_rate = (hard_count > 0).then(|| hard_abstained as f64 / hard_count as f64);
    let easy_abstention_rate = (easy_count > 0).then(|| easy_abstained as f64 / easy_count as f64);
    let hard_abstention_share =
        (total_abstained > 0).then(|| hard_abstained as f64 / total_abstained as f64);
    let concentration = match (hard_abstention_share, hard_count > 0) {
        (Some(share), true) => Some(share / hard_base_rate),
        _ => None,
    };

    Ok(HardPrStratification {
        concentration,
        hard_abstention_share,
        hard_base_rate,
        hard_abstention_rate,
        easy_abstention_rate,
        overall_abstention_rate,
        hard_count,
        easy_count,
        hard_abstained,
        easy_abstained,
        total_abstained,
        total_count: n,
        stratification_source: source,
    })
}

/// Which post-hoc calibrator to fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CalibratorKind {
    #[default]
    Temperature,
    Platt,
    IsotonicPava,
}

/// Which conformal prediction set method to fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConformalKind {
    #[default]
    Split,
    Weighted,
    Adaptive,
}

/// Options for [`fit_entry_with_options`]. Defaults match [`fit_entry`] exactly.
#[derive(Debug, Clone, PartialEq)]
pub struct FitOptions {
    pub calibrator: CalibratorKind,
    pub conformal: ConformalKind,
    pub fit_dual_thresholds: bool,
    pub dual_reject_error_cap: f64,
    pub class_precision_target: Option<f64>,
    pub class_min_positives: usize,
    pub weights: Option<Vec<f64>>,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            calibrator: CalibratorKind::Temperature,
            conformal: ConformalKind::Split,
            fit_dual_thresholds: false,
            dual_reject_error_cap: 0.05,
            class_precision_target: None,
            class_min_positives: 10,
            weights: None,
        }
    }
}

/// Extended fitted entry including calibrator mode, dual thresholds, per-class thresholds,
/// and shift-aware conformal mode.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtendedEntryFit {
    pub base: EntryFit,
    pub entry: CalibrationEntry,
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn log_odds_f64(p: f64) -> f64 {
    let c = p.clamp(1e-12, 1.0 - 1e-12);
    (c / (1.0 - c)).ln()
}

/// Fit Platt scaling `(slope, intercept)` minimizing binary cross-entropy NLL with damped
/// Newton-Raphson updates (`slope > 0`, `intercept` finite).
///
/// For 2-class rows, uses raw logit difference `z_0 - z_1` against `gold == 0`; for K > 2,
/// uses top-1 log-odds `log(p_top / (1 - p_top))` against `top == gold`.
pub fn fit_letter_platt(rows: &LetterRows) -> Result<(f64, f64)> {
    ensure!(
        !rows.is_empty(),
        "fit_letter_platt requires at least one row"
    );
    let t1 = temperature_only(1.0);
    let mut xs = Vec::with_capacity(rows.len());
    let mut ys = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        let logits = rows.row(i);
        let gold = rows.gold(i);
        if rows.width() == 2 {
            xs.push(f64::from(logits[0]) - f64::from(logits[1]));
            ys.push(if gold == 0 { 1.0 } else { 0.0 });
        } else {
            let cal = calibrate("platt-fit", logits, &t1).map_err(|e| e.to_string())?;
            xs.push(log_odds_f64(cal.probs[cal.top]));
            ys.push(if cal.top == gold { 1.0 } else { 0.0 });
        }
    }

    let n = xs.len() as f64;
    let reg = 1e-4;
    let loss = |a: f64, b: f64| -> f64 {
        let mut s = 0.0;
        for (&x, &y) in xs.iter().zip(&ys) {
            let z = a * x + b;
            let log1pexp = if z > 0.0 {
                z + (-z).exp().ln_1p()
            } else {
                z.exp().ln_1p()
            };
            s += log1pexp - y * z;
        }
        s / n + 0.5 * reg * ((a - 1.0) * (a - 1.0) + b * b)
    };

    let (mut a, mut b) = (1.0_f64, 0.0_f64);
    for _ in 0..60 {
        let (mut ga, mut gb) = (0.0, 0.0);
        let (mut haa, mut hab, mut hbb) = (0.0, 0.0, 0.0);
        for (&x, &y) in xs.iter().zip(&ys) {
            let p = sigmoid_f64(a * x + b);
            let diff = p - y;
            let w = (p * (1.0 - p)).max(1e-12);
            ga += diff * x;
            gb += diff;
            haa += w * x * x;
            hab += w * x;
            hbb += w;
        }
        ga = ga / n + reg * (a - 1.0);
        gb = gb / n + reg * b;
        haa = haa / n + reg;
        hab /= n;
        hbb = hbb / n + reg;
        let det = haa * hbb - hab * hab;
        if det.abs() < 1e-15 {
            break;
        }
        let da = -(hbb * ga - hab * gb) / det;
        let db = -(-hab * ga + haa * gb) / det;
        if da.abs() < 1e-10 && db.abs() < 1e-10 {
            break;
        }
        let cur = loss(a, b);
        let mut step = 1.0;
        while step > 1e-6 {
            let na = (a + step * da).clamp(1e-3, 50.0);
            let nb = (b + step * db).clamp(-50.0, 50.0);
            if loss(na, nb) <= cur {
                a = na;
                b = nb;
                break;
            }
            step *= 0.5;
        }
        if step <= 1e-6 {
            break;
        }
    }
    ensure!(
        a.is_finite() && a > 0.0 && b.is_finite(),
        "fit_platt produced non-finite parameters ({a}, {b})"
    );
    Ok((a, b))
}

/// Fit non-parametric isotonic regression via Pool Adjacent Violators Algorithm (PAVA).
///
/// Returns sorted `(upper_bound_x, calibrated_prob_y)` knots with both coordinates in `[0, 1]`
/// and monotonically non-decreasing.
pub fn fit_isotonic_pava(confidence: &[f64], correct: &[bool]) -> Result<Vec<(f64, f64)>> {
    ensure!(
        !confidence.is_empty(),
        "fit_isotonic_pava requires at least one row"
    );
    ensure!(
        confidence.len() == correct.len(),
        "confidence/correct length mismatch: {} vs {}",
        confidence.len(),
        correct.len()
    );
    ensure!(
        confidence
            .iter()
            .all(|c| c.is_finite() && (0.0..=1.0).contains(c)),
        "confidence values must be finite and in [0, 1]"
    );
    let mut order: Vec<usize> = (0..confidence.len()).collect();
    order.sort_by(|a, b| confidence[*a].total_cmp(&confidence[*b]));

    let mut blocks: Vec<(f64, usize, f64)> = Vec::new();
    let mut i = 0usize;
    while i < order.len() {
        let x = confidence[order[i]];
        let mut sum_y = 0.0;
        let mut count = 0usize;
        while i < order.len() && confidence[order[i]] == x {
            sum_y += if correct[order[i]] { 1.0 } else { 0.0 };
            count += 1;
            i += 1;
        }
        blocks.push((sum_y, count, x));
        while blocks.len() >= 2 {
            let n = blocks.len();
            let prev_mean = blocks[n - 2].0 / blocks[n - 2].1 as f64;
            let curr_mean = blocks[n - 1].0 / blocks[n - 1].1 as f64;
            if prev_mean > curr_mean {
                let curr = blocks.pop().unwrap();
                let prev = blocks.last_mut().unwrap();
                prev.0 += curr.0;
                prev.1 += curr.1;
                prev.2 = curr.2;
            } else {
                break;
            }
        }
    }
    let knots: Vec<(f64, f64)> = blocks
        .into_iter()
        .map(|(sum_y, count, max_x)| {
            (
                max_x.clamp(0.0, 1.0),
                (sum_y / count as f64).clamp(0.0, 1.0),
            )
        })
        .collect();
    Ok(knots)
}

/// Fit dual thresholds `(t_low, t_high)` on calibrated top-1 probabilities.
pub fn fit_dual_thresholds(
    confidence: &[f64],
    correct: &[bool],
    target_accept_precision: f64,
    max_reject_error: f64,
) -> Result<(f64, f64)> {
    ensure!(
        !confidence.is_empty(),
        "fit_dual_thresholds requires at least one row"
    );
    ensure!(
        confidence.len() == correct.len(),
        "confidence/correct length mismatch"
    );
    ensure!(
        confidence
            .iter()
            .all(|c| c.is_finite() && (0.0..=1.0).contains(c)),
        "confidence values must be finite and in [0, 1]"
    );
    ensure!(
        target_accept_precision > 0.0 && target_accept_precision <= 1.0,
        "target_accept_precision must be in (0, 1]"
    );
    ensure!(
        (0.0..=1.0).contains(&max_reject_error),
        "max_reject_error must be in [0, 1]"
    );

    let t_high = fit_noul_margin(confidence, correct, target_accept_precision)?.min(1.0);

    let mut order: Vec<usize> = (0..confidence.len()).collect();
    order.sort_by(|a, b| confidence[*a].total_cmp(&confidence[*b]));
    let mut t_low = 0.0_f64;
    let mut seen = 0usize;
    let mut false_rejects = 0usize;
    let mut i = 0usize;
    while i < order.len() {
        let thr = confidence[order[i]];
        if thr > t_high {
            break;
        }
        while i < order.len() && confidence[order[i]] == thr {
            seen += 1;
            false_rejects += usize::from(correct[order[i]]);
            i += 1;
        }
        let err = false_rejects as f64 / seen as f64;
        if err <= max_reject_error {
            t_low = thr;
        }
    }
    Ok((t_low.min(t_high), t_high))
}

/// Fit per-class operating thresholds matching `qd-train/src/posting_head/metrics.rs::class_threshold`
/// and `qd-heads/src/metrics.rs::point`.
pub fn fit_class_thresholds(
    probs: &[Vec<f64>],
    gold: &[usize],
    num_classes: usize,
    target_precision: f64,
    min_positives: usize,
) -> Result<BTreeMap<usize, f64>> {
    ensure!(
        probs.len() == gold.len(),
        "probs/gold length mismatch: {} vs {}",
        probs.len(),
        gold.len()
    );
    ensure!(
        target_precision > 0.0 && target_precision <= 1.0,
        "target_precision must be in (0, 1]"
    );
    let top: Vec<(usize, f64)> = probs
        .iter()
        .map(|p| {
            let mut best = 0usize;
            for (i, &v) in p.iter().enumerate().skip(1) {
                if v > p[best] {
                    best = i;
                }
            }
            (best, p[best])
        })
        .collect();

    let mut out = BTreeMap::new();
    for class_idx in 0..num_classes {
        let positives = gold.iter().filter(|&&g| g == class_idx).count();
        if positives < min_positives {
            continue;
        }
        let mut cands: Vec<f64> = top
            .iter()
            .filter(|(o, _)| *o == class_idx)
            .map(|(_, p)| *p)
            .collect();
        cands.sort_by(f64::total_cmp);
        cands.dedup();
        let mut best: Option<(f64, f64)> = None;
        for &t in &cands {
            let mut answered = 0usize;
            let mut correct = 0usize;
            for ((o, p), &g) in top.iter().zip(gold) {
                if *o == class_idx && *p >= t {
                    answered += 1;
                    correct += usize::from(g == class_idx);
                }
            }
            if answered == 0 {
                continue;
            }
            let precision = correct as f64 / answered as f64;
            let recall = correct as f64 / positives as f64;
            if precision >= target_precision {
                best = match best {
                    Some((br, bt)) if br > recall || (br == recall && bt >= t) => Some((br, bt)),
                    _ => Some((recall, t)),
                };
            }
        }
        if let Some((_, thr)) = best {
            out.insert(class_idx, thr);
        }
    }
    Ok(out)
}

/// Covariate-shift-weighted split-conformal nonconformity quantile (Tibshirani et al. 2019).
///
/// Returns `(q_hat_w, ess, max_weight)`.
pub fn weighted_split_conformal_nonconformity(
    p_gold: &[f64],
    weights: &[f64],
    alpha: f64,
) -> Result<(f64, f64, f64)> {
    ensure!(
        !p_gold.is_empty(),
        "weighted conformal requires at least one row"
    );
    ensure!(
        p_gold.len() == weights.len(),
        "p_gold/weights length mismatch: {} vs {}",
        p_gold.len(),
        weights.len()
    );
    ensure!(
        p_gold.iter().all(|p| p.is_finite()),
        "non-finite probability in weighted conformal"
    );
    ensure!(
        weights.iter().all(|w| w.is_finite() && *w > 0.0),
        "importance weights must be finite and > 0"
    );
    ensure!(
        alpha > 0.0 && alpha < 1.0,
        "alpha must be in (0, 1), got {alpha}"
    );

    let sum_w: f64 = pairwise_sum(weights);
    let sum_w2: f64 = pairwise_sum(&weights.iter().map(|w| w * w).collect::<Vec<_>>());
    let max_w = weights.iter().copied().fold(0.0_f64, f64::max);
    let ess = (sum_w * sum_w) / sum_w2;
    let denom = sum_w + max_w;

    let mut pairs: Vec<(f64, f64)> = p_gold
        .iter()
        .zip(weights)
        .map(|(&p, &w)| ((1.0 - p).clamp(0.0, 1.0), w / denom))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let target = 1.0 - alpha;
    let mut cum = 0.0;
    for (score, pw) in pairs {
        cum += pw;
        if cum >= target {
            return Ok((score, ess, max_w));
        }
    }
    Ok((1.0, ess, max_w))
}

/// Adaptive Prediction Sets (APS, Romano et al. 2020) nonconformity quantile.
pub fn adaptive_conformal_nonconformity(
    probs: &[Vec<f64>],
    gold: &[usize],
    alpha: f64,
) -> Result<f64> {
    ensure!(
        !probs.is_empty(),
        "adaptive conformal requires at least one row"
    );
    ensure!(
        probs.len() == gold.len(),
        "probs/gold length mismatch: {} vs {}",
        probs.len(),
        gold.len()
    );
    ensure!(
        alpha > 0.0 && alpha < 1.0,
        "alpha must be in (0, 1), got {alpha}"
    );
    let mut scores = Vec::with_capacity(probs.len());
    for (p, &g) in probs.iter().zip(gold) {
        ensure!(g < p.len(), "gold index {g} out of range {}", p.len());
        let mut order: Vec<usize> = (0..p.len()).collect();
        order.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then_with(|| a.cmp(b)));
        let mut acc = 0.0;
        for idx in order {
            acc += p[idx];
            if idx == g {
                break;
            }
        }
        scores.push(acc.clamp(0.0, 1.0));
    }
    scores.sort_by(f64::total_cmp);
    let n = scores.len();
    let q = (((n + 1) as f64 * (1.0 - alpha)).ceil() / n as f64).min(1.0);
    let index = ((n - 1) as f64 * q).ceil() as usize;
    ensure!(index < n, "quantile index {index} is outside {n} scores");
    Ok(scores[index])
}

/// Fit an entry with configurable calibrator mode, dual thresholds, per-class operating
/// thresholds, and shift-aware conformal mode.
pub fn fit_entry_with_options(
    rows: &LetterRows,
    alpha: f64,
    target_precision: f64,
    opts: &FitOptions,
) -> Result<ExtendedEntryFit> {
    if opts.calibrator == CalibratorKind::Temperature
        && opts.conformal == ConformalKind::Split
        && !opts.fit_dual_thresholds
        && opts.class_precision_target.is_none()
    {
        let base = fit_entry(rows, alpha, target_precision)?;
        let entry = base.entry();
        return Ok(ExtendedEntryFit { base, entry });
    }
    let temperature = fit_temperature(rows)?;
    let calibrator = match opts.calibrator {
        CalibratorKind::Temperature => EntryCalibrator::Temperature,
        CalibratorKind::Platt => {
            let (slope, intercept) = fit_letter_platt(rows)?;
            EntryCalibrator::Platt { slope, intercept }
        }
        CalibratorKind::IsotonicPava => {
            let base_scored = score_rows(rows, &temperature_only(temperature.temperature))?;
            let conf: Vec<f64> = base_scored.iter().map(|s| s.confidence).collect();
            let corr: Vec<bool> = base_scored.iter().map(|s| s.correct).collect();
            let knots = fit_isotonic_pava(&conf, &corr)?;
            EntryCalibrator::IsotonicPava { knots }
        }
    };

    let base_temp = match opts.calibrator {
        CalibratorKind::Platt => 1.0,
        CalibratorKind::Temperature | CalibratorKind::IsotonicPava => temperature.temperature,
    };
    let cal_only = CalibrationEntry {
        temperature: base_temp,
        conformal_quantile: 1.0,
        noul_margin: 0.0,
        calibrator: calibrator.clone(),
        ..CalibrationEntry::default()
    };

    let mut probs_rows = Vec::with_capacity(rows.len());
    let mut gold_rows = Vec::with_capacity(rows.len());
    let mut margins = Vec::with_capacity(rows.len());
    let mut confidences = Vec::with_capacity(rows.len());
    let mut correct = Vec::with_capacity(rows.len());
    let mut p_gold = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        let g = rows.gold(i);
        let c = calibrate("calibration-fit", rows.row(i), &cal_only).map_err(|e| e.to_string())?;
        margins.push(c.margin);
        confidences.push(c.probs[c.top]);
        correct.push(c.top == g);
        p_gold.push(c.probs[g]);
        probs_rows.push(c.probs);
        gold_rows.push(g);
    }

    let noul_margin = fit_noul_margin(&margins, &correct, target_precision)?;
    let (nonconformity_quantile, conformal_quantile, conformal_mode) = match opts.conformal {
        ConformalKind::Split => {
            let q = split_conformal_nonconformity(&p_gold, alpha)?;
            let cut = probability_cutoff_from_nonconformity(q)?;
            (q, cut, ConformalMode::Split)
        }
        ConformalKind::Weighted => {
            let default_w;
            let weights = match &opts.weights {
                Some(w) => w.as_slice(),
                None => {
                    default_w = vec![1.0; p_gold.len()];
                    &default_w
                }
            };
            let (q, ess, max_weight) =
                weighted_split_conformal_nonconformity(&p_gold, weights, alpha)?;
            let cut = probability_cutoff_from_nonconformity(q)?;
            (q, cut, ConformalMode::Weighted { ess, max_weight })
        }
        ConformalKind::Adaptive => {
            let aps_q = adaptive_conformal_nonconformity(&probs_rows, &gold_rows, alpha)?;
            let cut = probability_cutoff_from_nonconformity(aps_q)?;
            (
                aps_q,
                cut,
                ConformalMode::Adaptive {
                    aps_quantile: aps_q,
                },
            )
        }
    };

    let (t_low, t_high) = if opts.fit_dual_thresholds {
        let (lo, hi) = fit_dual_thresholds(
            &confidences,
            &correct,
            target_precision,
            opts.dual_reject_error_cap,
        )?;
        (Some(lo), Some(hi))
    } else {
        (None, None)
    };

    let class_thresholds = match opts.class_precision_target {
        Some(target) => fit_class_thresholds(
            &probs_rows,
            &gold_rows,
            rows.width(),
            target,
            opts.class_min_positives,
        )?,
        None => BTreeMap::new(),
    };

    let base = entry_fit(
        rows.len(),
        rows.len(),
        rows.len(),
        rows.len(),
        TemperatureFit {
            temperature: base_temp,
            ..temperature
        },
        nonconformity_quantile,
        conformal_quantile,
        noul_margin,
    )?;
    let entry = CalibrationEntry {
        temperature: base_temp,
        conformal_quantile,
        noul_margin,
        calibrator,
        t_low,
        t_high,
        class_thresholds,
        conformal_mode,
    };
    Ok(ExtendedEntryFit { base, entry })
}

/// Extended CORAL score entry fit supporting [`FitOptions`].
///
/// When `opts` matches [`FitOptions::default()`], delegates directly to [`fit_entry_coral`] so
/// default runs stay bit-exact with the Python CORAL calibration oracle.
pub fn fit_entry_coral_with_options(
    rows: &LetterRows,
    alpha: f64,
    target_precision: f64,
    opts: &FitOptions,
) -> Result<ExtendedEntryFit> {
    if opts.calibrator == CalibratorKind::Temperature
        && opts.conformal == ConformalKind::Split
        && !opts.fit_dual_thresholds
        && opts.class_precision_target.is_none()
    {
        let base = fit_entry_coral(rows, alpha, target_precision)?;
        let entry = base.entry();
        return Ok(ExtendedEntryFit { base, entry });
    }
    ensure!(
        opts.calibrator == CalibratorKind::Temperature,
        "CORAL score calibration only supports temperature calibrator"
    );
    let temperature = fit_temperature_coral(rows)?;
    let base_temp = temperature.temperature;
    let cal_only = CalibrationEntry {
        temperature: base_temp,
        conformal_quantile: 1.0,
        noul_margin: 0.0,
        calibrator: EntryCalibrator::Temperature,
        ..CalibrationEntry::default()
    };

    let mut probs_rows = Vec::with_capacity(rows.len());
    let mut gold_rows = Vec::with_capacity(rows.len());
    let mut margins = Vec::with_capacity(rows.len());
    let mut confidences = Vec::with_capacity(rows.len());
    let mut correct = Vec::with_capacity(rows.len());
    let mut p_gold = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        let g = rows.gold(i);
        let c = calibrate_coral("calibration-fit", rows.row(i), &cal_only)
            .map_err(|e| e.to_string())?;
        margins.push(c.margin);
        confidences.push(c.probs[c.top]);
        correct.push(c.top == g);
        p_gold.push(c.probs[g]);
        probs_rows.push(c.probs);
        gold_rows.push(g);
    }

    let noul_margin = fit_noul_margin(&margins, &correct, target_precision)?;
    let (nonconformity_quantile, conformal_quantile, conformal_mode) = match opts.conformal {
        ConformalKind::Split => {
            let q = split_conformal_nonconformity(&p_gold, alpha)?;
            let cut = probability_cutoff_from_nonconformity(q)?;
            (q, cut, ConformalMode::Split)
        }
        ConformalKind::Weighted => {
            let default_w;
            let weights = match &opts.weights {
                Some(w) => w.as_slice(),
                None => {
                    default_w = vec![1.0; p_gold.len()];
                    &default_w
                }
            };
            let (q, ess, max_weight) =
                weighted_split_conformal_nonconformity(&p_gold, weights, alpha)?;
            let cut = probability_cutoff_from_nonconformity(q)?;
            (q, cut, ConformalMode::Weighted { ess, max_weight })
        }
        ConformalKind::Adaptive => {
            let aps_q = adaptive_conformal_nonconformity(&probs_rows, &gold_rows, alpha)?;
            let cut = probability_cutoff_from_nonconformity(aps_q)?;
            (
                aps_q,
                cut,
                ConformalMode::Adaptive {
                    aps_quantile: aps_q,
                },
            )
        }
    };

    let (t_low, t_high) = if opts.fit_dual_thresholds {
        let (lo, hi) = fit_dual_thresholds(
            &confidences,
            &correct,
            target_precision,
            opts.dual_reject_error_cap,
        )?;
        (Some(lo), Some(hi))
    } else {
        (None, None)
    };

    let class_thresholds = match opts.class_precision_target {
        Some(target) => fit_class_thresholds(
            &probs_rows,
            &gold_rows,
            rows.width(),
            target,
            opts.class_min_positives,
        )?,
        None => BTreeMap::new(),
    };

    let base = entry_fit(
        rows.len(),
        rows.len(),
        rows.len(),
        rows.len(),
        TemperatureFit {
            temperature: base_temp,
            ..temperature
        },
        nonconformity_quantile,
        conformal_quantile,
        noul_margin,
    )?;
    let entry = CalibrationEntry {
        temperature: base_temp,
        conformal_quantile,
        noul_margin,
        calibrator: EntryCalibrator::Temperature,
        t_low,
        t_high,
        class_thresholds,
        conformal_mode,
    };
    Ok(ExtendedEntryFit { base, entry })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(width: usize, data: &[(&[f32], usize)]) -> LetterRows {
        let mut out = LetterRows::new(width).unwrap();
        for (logits, gold) in data {
            out.push(logits, *gold).unwrap();
        }
        out
    }

    /// A deterministic generator, so the tests need no crate: SplitMix64.
    struct Mix(u64);
    impl Mix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Rows whose gold wins with probability `skill`, logits scaled by `sharpness`.
    fn synthetic(n: usize, width: usize, skill: f64, sharpness: f32, seed: u64) -> LetterRows {
        let mut mix = Mix(seed);
        let mut out = LetterRows::new(width).unwrap();
        for _ in 0..n {
            let gold = (mix.next() % width as u64) as usize;
            let mut logits: Vec<f32> = (0..width).map(|_| mix.unit() as f32).collect();
            let winner = if mix.unit() < skill {
                gold
            } else {
                (gold + 1) % width
            };
            logits[winner] += 1.5;
            for v in &mut logits {
                *v *= sharpness;
            }
            out.push(&logits, gold).unwrap();
        }
        out
    }

    #[test]
    fn pairwise_sum_is_sequential_below_eight_and_blocked_above() {
        assert_eq!(pairwise_sum(&[]), 0.0);
        assert_eq!(pairwise_sum(&[1.0, 2.0, 3.0]), 6.0);
        // 1e16 + 1 + ... loses the ones sequentially; the 8-way blocks keep some.
        let mut a = vec![1e16];
        a.extend(std::iter::repeat_n(1.0, 15));
        let sequential = a.iter().fold(0.0, |s, x| s + x);
        assert_ne!(pairwise_sum(&a), sequential);
        // r0 = 1e16 + 1 (rounds to 1e16); r1..r7 = 2 each; combined then no remainder.
        assert_eq!(pairwise_sum(&a), 1e16 + 14.0);
    }

    #[test]
    fn pairwise_sum_splits_above_the_block_at_a_multiple_of_eight() {
        let a: Vec<f64> = (0..300).map(|i| 1.0 / (1.0 + i as f64)).collect();
        // 300 / 2 = 150, minus 150 % 8 = 144.
        assert_eq!(
            pairwise_sum(&a),
            pairwise_sum(&a[..144]) + pairwise_sum(&a[144..])
        );
    }

    #[test]
    fn fit_temperature_recovers_a_known_distortion() {
        let base = synthetic(4000, 5, 0.7, 1.0, 1);
        let t1 = fit_temperature(&base).unwrap().temperature;
        let mut scaled = LetterRows::new(5).unwrap();
        for i in 0..base.len() {
            let row: Vec<f32> = base.row(i).iter().map(|v| v * 3.0).collect();
            scaled.push(&row, base.gold(i)).unwrap();
        }
        let t3 = fit_temperature(&scaled).unwrap().temperature;
        assert!((t3 / t1 - 3.0).abs() < 0.01, "t1 {t1} t3 {t3}");
    }

    #[test]
    fn an_entry_never_wrong_or_never_right_has_no_interior_temperature() {
        let always = rows(3, &[(&[5.0, 0.0, 0.0], 0), (&[0.0, 4.0, 1.0], 1)]);
        let fit = fit_temperature(&always).unwrap();
        assert!(fit.at_lower_bound && !fit.at_upper_bound, "{fit:?}");
        // The search does not stay at the bound: the NLL underflows to 0 and goes flat.
        assert!(fit.temperature > TEMPERATURE_LO, "{fit:?}");
        let never = rows(3, &[(&[5.0, 0.0, 0.0], 1), (&[0.0, 4.0, 1.0], 2)]);
        let fit = fit_temperature(&never).unwrap();
        assert!(fit.at_upper_bound && !fit.at_lower_bound, "{fit:?}");
        let mixed = synthetic(500, 4, 0.7, 2.0, 3);
        let fit = fit_temperature(&mixed).unwrap();
        assert!(!fit.at_lower_bound && !fit.at_upper_bound, "{fit:?}");
    }

    #[test]
    fn non_finite_logits_and_bad_gold_rows_are_refused() {
        let mut r = LetterRows::new(3).unwrap();
        assert!(r.push(&[0.0, f32::NAN, 1.0], 0).is_err());
        assert!(r.push(&[0.0, f32::INFINITY, 1.0], 0).is_err());
        assert!(r.push(&[0.0, 1.0, 2.0], 3).is_err());
        assert!(r.push(&[0.0, 1.0], 0).is_err());
        assert!(r.is_empty());
        assert!(fit_temperature(&r).is_err());
        assert!(LetterRows::new(1).is_err());
    }

    #[test]
    fn disjoint_three_way_split_partitions_indices_without_overlap() {
        assert!(disjoint_three_way_split(0).is_err());
        assert!(disjoint_three_way_split(2).is_err());
        let (t, m, c) = disjoint_three_way_split(10).unwrap();
        assert_eq!(t, vec![0, 3, 6, 9]);
        assert_eq!(m, vec![1, 4, 7]);
        assert_eq!(c, vec![2, 5, 8]);
        let mut all = [t, m, c].concat();
        all.sort_unstable();
        assert_eq!(all, (0..10).collect::<Vec<_>>());
    }

    #[test]
    fn noul_margin_uses_wilson_lower_bound_and_abstains_all_when_unattainable() {
        // Small sample (2/2 correct): empirical precision is 1.0, but Wilson lower bound is
        // 2 / (2 + z^2) ≈ 0.425 < 0.95, so it abstains on all rows (> 1.0).
        let m = [0.1, 0.2, 0.5, 0.9];
        let c = [false, false, true, true];
        assert_eq!(
            fit_noul_margin(&m, &c, 0.95).unwrap(),
            ABSTAIN_ALL_NOUL_MARGIN
        );
        assert!(fit_noul_margin(&m, &c, 0.95).unwrap() > 1.0);
        // All wrong -> abstain-all sentinel (> 1.0), never max(margins).
        assert_eq!(
            fit_noul_margin(&[0.3, 0.7], &[false, false], 0.95).unwrap(),
            ABSTAIN_ALL_NOUL_MARGIN
        );
        // With 100 all-correct high-margin rows (Wilson lower bound ≈ 0.974 >= 0.95) and 20
        // low-margin wrong rows, the threshold lands at the start of the high-margin block.
        let mut margins = vec![0.1; 20];
        let mut correct = vec![false; 20];
        margins.extend(std::iter::repeat_n(0.8, 100));
        correct.extend(std::iter::repeat_n(true, 100));
        assert_eq!(fit_noul_margin(&margins, &correct, 0.95).unwrap(), 0.8);
        // With a lower target (0.75) that the whole set achieves (100/120 -> Wilson ≈ 0.770),
        // the threshold is 0.1.
        assert_eq!(fit_noul_margin(&margins, &correct, 0.75).unwrap(), 0.1);
        assert!(fit_noul_margin(&[], &[], 0.95).is_err());
        assert!(fit_noul_margin(&[0.1], &[true], 0.0).is_err());
        assert!(fit_noul_margin(&[f64::NAN], &[true], 0.9).is_err());
    }

    /// `GAP-CALIB-CONFORMAL-SCALE-TWO-MEANINGS`, in both regimes. At `q̂ = 0.5` the two scales
    /// coincide and writing `q̂` as the cutoff has no effect, so one fixture is not enough: a weak
    /// model (`q̂ > 0.5`) and a strong one (`q̂ < 0.5`) are both pinned, each far enough from 0.5
    /// that the two numbers cannot be confused, and in both the served set covers at least
    /// `1 - alpha` of the rows it was fitted on. For the weak model the un-converted value is
    /// also served, and collapses coverage — the failure the gap record measured.
    #[test]
    fn the_table_holds_the_probability_cutoff_not_the_nonconformity_quantile() {
        let alpha = 0.1;
        for (skill, sharpness, weak) in [(0.45, 2.0f32, true), (0.97, 3.0f32, false)] {
            let r = synthetic(2000, 5, skill, sharpness, 7);
            let fit = fit_entry(&r, alpha, DEFAULT_TARGET_PRECISION).unwrap();
            assert_eq!(fit.n_temp + fit.n_margin + fit.n_conformal, r.len());
            assert_eq!(fit.conformal_quantile, 1.0 - fit.nonconformity_quantile);
            assert_eq!(
                fit.nonconformity_quantile > 0.5,
                weak,
                "q_hat {} for skill {skill}",
                fit.nonconformity_quantile
            );
            assert!(
                (fit.conformal_quantile - fit.nonconformity_quantile).abs() > 0.2,
                "q_hat {} sits too near 0.5 to tell the scales apart",
                fit.nonconformity_quantile
            );
            let (_, _, conf_idx) = disjoint_three_way_split(r.len()).unwrap();
            let served = score_rows(&r.subset(&conf_idx).unwrap(), &fit.entry()).unwrap();
            let covered =
                served.iter().filter(|s| s.gold_in_set).count() as f64 / conf_idx.len() as f64;
            assert!(
                covered >= 1.0 - alpha,
                "coverage {covered} at skill {skill}"
            );
            if weak {
                let wrong = CalibrationEntry {
                    conformal_quantile: fit.nonconformity_quantile,
                    ..fit.entry()
                };
                let wrong_served = score_rows(&r.subset(&conf_idx).unwrap(), &wrong).unwrap();
                let wrong_cov = wrong_served.iter().filter(|s| s.gold_in_set).count() as f64
                    / conf_idx.len() as f64;
                assert!(
                    wrong_cov < 1.0 - alpha,
                    "weak model, wrong cutoff covers {wrong_cov}"
                );
            }
        }
    }

    #[test]
    fn the_conformal_index_is_numpys_higher_method() {
        // n = 9, alpha = 0.1: q = min(1, ceil(10 * 0.9) / 9) = 1, index ceil(8 * 1) = 8.
        let p: Vec<f64> = (1..=9).map(|i| i as f64 / 10.0).collect();
        assert_eq!(split_conformal_nonconformity(&p, 0.1).unwrap(), 1.0 - 0.1);
        // n = 20, alpha = 0.25: q = ceil(21 * 0.75) / 20 = 16 / 20 = 0.8, index ceil(19 * 0.8) = 16.
        let p: Vec<f64> = (0..20).map(|i| i as f64 / 20.0).collect();
        let mut scores: Vec<f64> = p.iter().map(|x| 1.0 - x).collect();
        scores.sort_by(f64::total_cmp);
        assert_eq!(split_conformal_nonconformity(&p, 0.25).unwrap(), scores[16]);
        assert!(split_conformal_nonconformity(&p, 0.0).is_err());
        assert!(split_conformal_nonconformity(&[], 0.1).is_err());
        assert!(probability_cutoff_from_nonconformity(1.5).is_err());
        assert!(probability_cutoff_from_nonconformity(f64::NAN).is_err());
        assert_eq!(probability_cutoff_from_nonconformity(0.25).unwrap(), 0.75);
    }

    #[test]
    fn ece_is_not_run_below_the_floor_and_puts_confidence_one_in_the_last_bin() {
        assert!(matches!(
            ece_state(&[0.9; 99], &[true; 99]).unwrap(),
            EceState::NotRun { .. }
        ));
        let (ece, populated) = expected_calibration_error(&[1.0, 1.0], &[true, true], 15).unwrap();
        assert_eq!((ece, populated), (0.0, 1));
        let (ece, populated) =
            expected_calibration_error(&[0.95, 0.55], &[false, true], 15).unwrap();
        assert_eq!(populated, 2);
        assert!((ece - (0.5 * 0.95 + 0.5 * 0.45)).abs() < 1e-15, "{ece}");
        match ece_state(&[0.9; 100], &[true; 100]).unwrap() {
            EceState::Ran {
                value, n, passed, ..
            } => {
                assert_eq!(n, 100);
                assert!((value - 0.1).abs() < 1e-12 && !passed, "{value}");
            }
            other => panic!("{other:?}"),
        }
    }

    fn span(data: &[(&[f32], &[f32], usize, usize)]) -> SpanRows {
        let mut out = SpanRows::new();
        for (start, end, gs, ge) in data {
            out.push(start, end, *gs, *ge).unwrap();
        }
        out
    }

    #[test]
    fn a_span_row_is_scored_by_answer_rs_rule() {
        let t1 = temperature_only(1.0);
        // Three lines and the abstention. Start on line 1, end on line 2, gold the same.
        let rows = span(&[
            (&[0.0, 4.0, 0.0, 0.0], &[0.0, 0.0, 4.0, 0.0], 1, 2),
            // End before start: abstains by rule, right only on a gold abstention.
            (&[0.0, 0.0, 4.0, 0.0], &[0.0, 4.0, 0.0, 0.0], 3, 3),
            // A pointer on the abstention: abstains by rule; the gold points, so wrong.
            (&[0.0, 4.0, 0.0, 0.0], &[0.0, 0.0, 0.0, 4.0], 1, 1),
            // Points at the wrong span.
            (&[4.0, 0.0, 0.0, 0.0], &[0.0, 4.0, 0.0, 0.0], 1, 2),
        ]);
        let s = score_span_rows(&rows, &t1).unwrap();
        assert_eq!(
            (s[0].start, s[0].end, s[0].abstains_by_rule, s[0].correct),
            (1, 2, false, true)
        );
        assert_eq!(
            (s[1].abstains_by_rule, s[1].gold_abstains, s[1].correct),
            (true, true, true)
        );
        assert_eq!((s[2].abstains_by_rule, s[2].correct), (true, false));
        assert_eq!((s[3].abstains_by_rule, s[3].correct), (false, false));
        // The span's score is the weaker pointer's margin.
        let start = calibrate("t", &[0.0, 4.0, 0.0, 0.0], &t1).unwrap();
        assert_eq!(s[0].margin, start.margin.min(start.margin));
        // Served: answered above the margin, abstained (and right only on gold abstention) below.
        assert!(s[0].served_correct(0.0) && !s[0].served_correct(1.0));
        assert!(s[1].served_correct(0.0) && !s[2].served_correct(0.0));
    }

    /// Span rows over six rows (five lines and the abstention), grouped by how sure the pointers
    /// are and how often they hit: `(confidence, hits per 20)`, `per` rows each. A pointer's
    /// logits put `confidence` on its winner and the rest uniform, and it hits exactly
    /// `hits / 20` of the time by a fixed pattern, so the data has no sampling noise. Where
    /// `hits / 20 == confidence` the pointers are calibrated at temperature 1.
    fn grouped_spans(groups: &[(f64, usize)], per: usize) -> SpanRows {
        const W: usize = 6;
        let mut out = SpanRows::new();
        for (g, (confidence, hits)) in groups.iter().enumerate() {
            let winner_logit = (confidence * (W - 1) as f64 / (1.0 - confidence)).ln() as f32;
            for j in 0..per {
                let gs = (j + g) % 5;
                let ge = gs + (j / 5) % (5 - gs);
                let pointer = |gold: usize, hit: bool| {
                    let winner = if hit {
                        gold
                    } else {
                        (gold + 1 + j % (W - 1)) % W
                    };
                    let mut logits = vec![0.0f32; W];
                    logits[winner] = winner_logit;
                    logits
                };
                let start = pointer(gs, j % 20 < *hits);
                let end = pointer(ge, (j * 7 + 3) % 20 < *hits);
                out.push(&start, &end, gs, ge).unwrap();
            }
        }
        out
    }

    fn span_ece_after_fit(rows: &SpanRows) -> EceState {
        let fit = fit_span_entry(rows, DEFAULT_ALPHA, DEFAULT_TARGET_PRECISION).unwrap();
        span_ece_state(&score_span_rows(rows, &fit.entry()).unwrap()).unwrap()
    }

    #[test]
    fn a_calibrated_span_fit_passes_its_check_and_a_miscalibrated_one_does_not() {
        // Confidence matches the hit rate in every group.
        let good = grouped_spans(&[(0.55, 11), (0.7, 14), (0.85, 17), (0.95, 19)], 100);
        match span_ece_after_fit(&good) {
            EceState::Ran {
                value, n, passed, ..
            } => {
                assert_eq!(n, 400, "one joint sample per span example");
                assert!(passed && value <= ECE_THRESHOLD, "ECE {value}");
            }
            other => panic!("{other:?}"),
        }
        // Confidence says nothing about the hits: the unsure pointers are right, the sure ones
        // half the time. One temperature cannot repair that.
        let bad = grouped_spans(&[(0.5, 18), (0.9, 10)], 200);
        match span_ece_after_fit(&bad) {
            EceState::Ran { value, passed, .. } => {
                assert!(!passed && value > ECE_THRESHOLD, "ECE {value}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_span_fit_over_too_few_examples_is_not_run_rather_than_passed() {
        let state = |per: usize| {
            let rows = grouped_spans(&[(0.7, 14)], per);
            span_ece_state(&score_span_rows(&rows, &temperature_only(1.0)).unwrap()).unwrap()
        };
        // 50 and 99 span examples are under ECE_MIN_SAMPLES = 100.
        assert!(matches!(state(50), EceState::NotRun { .. }));
        assert!(matches!(state(99), EceState::NotRun { .. }));
        assert!(matches!(state(100), EceState::Ran { n: 100, .. }));
    }

    #[test]
    fn the_span_summary_records_ece_where_the_export_gate_reads_it() {
        let rows = grouped_spans(&[(0.55, 11), (0.7, 14), (0.85, 17), (0.95, 19)], 100);
        let fit = fit_span_entry(&rows, DEFAULT_ALPHA, DEFAULT_TARGET_PRECISION).unwrap();
        let entry = fit.entry();
        let scored: Vec<_> = score_span_rows(&rows, &entry)
            .unwrap()
            .into_iter()
            .map(|s| Some((s, entry.clone())))
            .collect();
        let summary = summarise_spans(&scored, "in_sample").unwrap();
        assert_eq!(summary["ece_after"]["state"], "ran");
        assert_eq!(summary["ece_after"]["n"], 400);
        assert_eq!(summary["ece_after"]["threshold"], ECE_THRESHOLD);
        assert!(summary["span_conformal_coverage"].is_number());
        assert!(summary["pointer_conformal_coverage"].is_number());
        let none = summarise_spans(&[None, None], "in_sample").unwrap();
        assert_eq!(none["ece_after"]["state"], "not_run");
    }

    #[test]
    fn a_span_row_the_pointer_decode_could_not_produce_is_refused() {
        let mut r = SpanRows::new();
        for (start, end, gs, ge) in [
            (&[0.0, 1.0][..], &[0.0, 1.0, 2.0][..], 0, 0),
            (&[0.0][..], &[0.0][..], 0, 0),
            (&[0.0, f32::NAN][..], &[0.0, 1.0][..], 0, 0),
            (&[0.0, 1.0, 2.0][..], &[0.0, 1.0, 2.0][..], 3, 3),
            (&[0.0, 1.0, 2.0][..], &[0.0, 1.0, 2.0][..], 0, 2),
            (&[0.0, 1.0, 2.0][..], &[0.0, 1.0, 2.0][..], 1, 0),
        ] {
            assert!(
                r.push(start, end, gs, ge).is_err(),
                "{start:?} {end:?} {gs} {ge}"
            );
        }
        assert!(r.is_empty());
    }

    #[test]
    fn a_span_entry_is_fitted_and_its_temperature_is_the_ragged_nll_minimum() {
        let mut mix = Mix(7);
        let mut rows = SpanRows::new();
        for i in 0..400 {
            let width = 3 + (mix.next() % 40) as usize;
            let noul = width - 1;
            let (gs, ge) = if i % 5 == 0 {
                (noul, noul)
            } else {
                let a = (mix.next() as usize) % noul;
                (a, a + (mix.next() as usize) % (noul - a))
            };
            let mut start: Vec<f32> = (0..width).map(|_| (mix.unit() * 2.0) as f32).collect();
            let mut end: Vec<f32> = (0..width).map(|_| (mix.unit() * 2.0) as f32).collect();
            if mix.unit() < 0.85 {
                start[gs] += 5.0;
                end[ge] += 5.0;
            }
            rows.push(&start, &end, gs, ge).unwrap();
        }
        let fit = fit_span_entry(&rows, DEFAULT_ALPHA, DEFAULT_TARGET_PRECISION).unwrap();
        assert_eq!(fit.n, 400);
        assert_eq!(fit.n_temp + fit.n_margin + fit.n_conformal, 400);
        let t = fit.temperature.temperature;
        assert!(
            !fit.temperature.at_lower_bound && !fit.temperature.at_upper_bound,
            "{t}"
        );
        // The NLL on the temperature split at the fit is no worse than a little either side.
        let (temp_idx, margin_idx, _) = disjoint_three_way_split(rows.len()).unwrap();
        let temp_rows = rows.subset(&temp_idx).unwrap();
        let ragged = |t: f64| {
            let mut sum = 0.0;
            for i in 0..temp_rows.len() {
                for (z, g) in [
                    (&temp_rows.start[i], temp_rows.gold_start[i]),
                    (&temp_rows.end[i], temp_rows.gold_end[i]),
                ] {
                    let c = calibrate("t", z, &temperature_only(t)).unwrap();
                    sum -= c.probs[g].ln();
                }
            }
            sum
        };
        assert!(ragged(t) <= ragged(t * 1.05) && ragged(t) <= ragged(t / 1.05));
        // On the margin split, either every answered row abstains (> 1.0) or the retained
        // answered set meets the Wilson lower bound >= target.
        let scored = score_span_rows(&rows.subset(&margin_idx).unwrap(), &fit.entry()).unwrap();
        let answered: Vec<&SpanScore> = scored
            .iter()
            .filter(|s| s.answered(fit.noul_margin))
            .collect();
        if fit.noul_margin > 1.0 {
            assert!(answered.is_empty());
        } else {
            let right = answered.iter().filter(|s| s.correct).count();
            assert!(
                wilson_lower_bound(right, answered.len(), WILSON_Z) >= DEFAULT_TARGET_PRECISION
            );
        }
        assert!((0.0..=1.0).contains(&fit.conformal_quantile));
    }

    #[test]
    fn platt_isotonic_dual_class_and_shift_conformal_fitting() {
        let r = synthetic(600, 4, 0.75, 2.5, 42);

        // Platt scaling
        let platt_opts = FitOptions {
            calibrator: CalibratorKind::Platt,
            conformal: ConformalKind::Adaptive,
            fit_dual_thresholds: true,
            class_precision_target: Some(0.80),
            class_min_positives: 5,
            ..FitOptions::default()
        };
        let p_fit = fit_entry_with_options(&r, 0.1, 0.90, &platt_opts).unwrap();
        assert!(matches!(
            p_fit.entry.calibrator,
            EntryCalibrator::Platt { .. }
        ));
        assert!(matches!(
            p_fit.entry.conformal_mode,
            ConformalMode::Adaptive { .. }
        ));
        let (t_lo, t_hi) = (p_fit.entry.t_low.unwrap(), p_fit.entry.t_high.unwrap());
        assert!(t_lo <= t_hi && (0.0..=1.0).contains(&t_lo) && (0.0..=1.0).contains(&t_hi));
        let p_scored = score_rows(&r, &p_fit.entry).unwrap();
        let aps_cov = p_scored.iter().filter(|s| s.gold_in_set).count() as f64 / r.len() as f64;
        assert!(
            aps_cov >= 0.90,
            "APS conformal coverage {aps_cov} below 0.90"
        );
        assert!(p_scored.iter().all(|s| s.set_size >= 1));

        // Isotonic PAVA + covariate-shift-weighted conformal
        let weights: Vec<f64> = (0..r.len())
            .map(|i| if i % 3 == 0 { 2.5 } else { 1.0 })
            .collect();
        let iso_opts = FitOptions {
            calibrator: CalibratorKind::IsotonicPava,
            conformal: ConformalKind::Weighted,
            fit_dual_thresholds: true,
            class_precision_target: Some(0.85),
            class_min_positives: 5,
            weights: Some(weights),
            ..FitOptions::default()
        };
        let i_fit = fit_entry_with_options(&r, 0.1, 0.90, &iso_opts).unwrap();
        match &i_fit.entry.calibrator {
            EntryCalibrator::IsotonicPava { knots } => {
                assert!(!knots.is_empty());
                for w in knots.windows(2) {
                    assert!(w[0].0 <= w[1].0 && w[0].1 <= w[1].1);
                }
            }
            other => panic!("expected IsotonicPava, got {other:?}"),
        }
        match i_fit.entry.conformal_mode {
            ConformalMode::Weighted { ess, max_weight } => {
                assert!(ess > 0.0 && ess < r.len() as f64);
                assert!((max_weight - 2.5).abs() < 1e-12);
            }
            other => panic!("expected Weighted, got {other:?}"),
        }
        let i_scored = score_rows(&r, &i_fit.entry).unwrap();
        assert!(i_scored.iter().all(|s| s.set_size >= 1));
    }

    #[test]
    fn pava_merges_adjacent_violators_into_monotonic_knots() {
        let conf = [0.1, 0.3, 0.5, 0.7, 0.9];
        let corr = [true, false, true, false, true];
        let knots = fit_isotonic_pava(&conf, &corr).unwrap();
        assert!(!knots.is_empty());
        for w in knots.windows(2) {
            assert!(w[0].0 <= w[1].0, "x not monotonic: {knots:?}");
            assert!(w[0].1 <= w[1].1, "y not monotonic: {knots:?}");
        }
    }

    #[test]
    fn ojas_calibrate_platt_isotonic_and_dual_threshold_work() {
        let budget = calibration_budget(64);
        let logits = [-3.0, -2.0, -1.0, -0.4, 0.4, 1.0, 2.0, 3.0];
        let labels = [false, false, false, false, true, true, true, true];
        let platt = fit_platt(&logits, &labels, &PlattConfig::default()).unwrap();
        let p = platt.calibrate(&[-2.5, 2.5], &budget).unwrap();
        assert!(p[0] < p[1]);
        let wrapped = Calibrator::Platt(platt);
        let json = wrapped.to_json();
        assert_eq!(Calibrator::from_json(&json).unwrap(), wrapped);

        let scores = [0.05, 0.15, 0.3, 0.45, 0.55, 0.7, 0.85, 0.95];
        let iso = fit_isotonic(&scores, &labels).unwrap();
        let pi = iso.calibrate(&[0.1, 0.9], &budget).unwrap();
        assert!(pi[0] <= pi[1]);

        let sol =
            solve_dual_threshold(&scores, &labels, &DualThresholdObjective::default()).unwrap();
        assert!(sol.policy.t_low() <= sol.policy.t_high());
        let pt = sol.policy.evaluate(&scores, &labels).unwrap();
        assert!(pt.accepted_count + pt.abstained_count <= scores.len());
        assert!((0.0..=1.0).contains(&pt.coverage));
    }

    #[test]
    fn fit_temperature_coral_recovers_scale_and_handles_zero_mass_bins() {
        // Synthetic 5-bin CORAL rows (+ noul = 6 columns) with known temperature distortion.
        let mut mix = Mix(42);
        let mut base = LetterRows::new(6).unwrap();
        let mut scaled = LetterRows::new(6).unwrap();
        for _ in 0..300 {
            let gold = (mix.next() % 5) as usize;
            let pred = if mix.unit() < 0.85 {
                gold
            } else {
                (gold + 1) % 5
            };
            let mut z = vec![0.0f32; 6];
            for (j, slot) in z.iter_mut().enumerate().take(5) {
                let noise = (mix.unit() - 0.5) as f32 * 0.4;
                *slot = if j <= pred { 2.5 + noise } else { -2.5 + noise };
            }
            z[5] = -3.0 + (mix.unit() - 0.5) as f32 * 0.2;
            base.push(&z, gold).unwrap();
            let z3: Vec<f32> = z.iter().map(|v| v * 3.0).collect();
            scaled.push(&z3, gold).unwrap();
        }
        let t1 = fit_temperature_coral(&base).unwrap();
        let t3 = fit_temperature_coral(&scaled).unwrap();
        assert!(!t1.at_lower_bound && !t1.at_upper_bound, "{t1:?}");
        assert!(
            (t3.temperature / t1.temperature - 3.0).abs() < 0.05,
            "t1={} t3={}",
            t1.temperature,
            t3.temperature
        );

        // Non-monotone logits where monotone projection yields 0.0 mass on gold bin 1 must not
        // produce NaN or infinite loss during ternary search.
        let mut zero_mass = LetterRows::new(4).unwrap();
        zero_mass.push(&[0.0, 2.0, 2.0, -4.0], 1).unwrap();
        zero_mass.push(&[4.0, -4.0, -4.0, -4.0], 0).unwrap();
        zero_mass.push(&[4.0, 4.0, -4.0, -4.0], 1).unwrap();
        let fit = fit_temperature_coral(&zero_mass).unwrap();
        assert!(fit.temperature.is_finite() && fit.temperature > 0.0);

        // Reject fewer than 3 rows (2 bins + noul).
        let mut too_narrow = LetterRows::new(2).unwrap();
        too_narrow.push(&[1.0, -1.0], 0).unwrap();
        assert!(fit_temperature_coral(&too_narrow).is_err());
    }

    #[test]
    fn fit_entry_coral_fits_ordinal_score_rows_and_preserves_coverage() {
        let mut mix = Mix(99);
        let mut rows = LetterRows::new(6).unwrap();
        for _ in 0..300 {
            let gold = (mix.next() % 5) as usize;
            let pred = if mix.unit() < 0.99 {
                gold
            } else {
                (gold + 1) % 5
            };
            let mut z = vec![0.0f32; 6];
            for (j, slot) in z.iter_mut().enumerate().take(5) {
                *slot = if j <= pred { 4.0 } else { -4.0 };
            }
            z[5] = -5.0;
            rows.push(&z, gold).unwrap();
        }
        let fit = fit_entry_coral(&rows, DEFAULT_ALPHA, DEFAULT_TARGET_PRECISION).unwrap();
        assert_eq!(fit.n_temp + fit.n_margin + fit.n_conformal, 300);
        assert!(
            fit.noul_margin <= 1.0,
            "high-accuracy CORAL rows must not hit abstain-all sentinel, got {}",
            fit.noul_margin
        );
        let (_, _, conf_idx) = disjoint_three_way_split(rows.len()).unwrap();
        let scored = score_rows_coral(&rows.subset(&conf_idx).unwrap(), &fit.entry()).unwrap();
        let acc = scored.iter().filter(|s| s.correct).count() as f64 / scored.len() as f64;
        assert!(acc >= 0.95, "CORAL accuracy {acc}");
        let cov = scored.iter().filter(|s| s.gold_in_set).count() as f64 / scored.len() as f64;
        assert!(cov >= 1.0 - DEFAULT_ALPHA, "CORAL coverage {cov}");
    }
}
