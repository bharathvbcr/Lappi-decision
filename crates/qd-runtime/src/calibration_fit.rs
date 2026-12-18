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

pub use ojas_calibrate::{
    BinningStrategy, CalibrationReport, Calibrator, DecisionOutcome, DualThresholdObjective,
    DualThresholdPolicy, DualThresholdSolution, DualThresholdSolver, IsotonicCalibrator,
    PlattConfig, PlattScaler, ReliabilityBin, RiskCoveragePoint, TemperatureConfig,
    TemperatureScaler,
};
use ojas_core::{Budget, exp_f64, ln_f64};

use crate::calibration::{CalibrationEntry, calibrate};
use crate::schema::RESERVED_NOUL_ROWS;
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

/// Exact mean NLL of `softmax(z / t)` at each row's gold index using `ojas_core::exp_f64` and
/// `ojas_core::ln_f64` in deterministic index order.
fn nll_exact(rows: &NllRows<'_>, t: f64) -> f64 {
    let beta = 1.0 / t;
    let mut total = 0.0f64;
    for (i, &(offset, width)) in rows.bounds.iter().enumerate() {
        let row = &rows.z[offset..offset + width];
        let mut max_val = f64::NEG_INFINITY;
        for &z in row {
            let scaled = beta * z;
            if scaled > max_val {
                max_val = scaled;
            }
        }
        let mut sum_exp = 0.0f64;
        for &z in row {
            sum_exp += exp_f64(beta * z - max_val);
        }
        let lse = max_val + ln_f64(sum_exp);
        total += lse - beta * row[rows.gold[i]];
    }
    total / rows.bounds.len() as f64
}

/// Damped 1D Newton solver on convex NLL over `beta = 1 / T` in
/// `[1 / TEMPERATURE_HI, 1 / TEMPERATURE_LO]` for ragged-width rows, matching
/// `ojas_calibrate::TemperatureScaler` math (`ojas_core::exp_f64` / `ln_f64`, fixed-order `f64`).
fn search_temperature_ragged(rows: &NllRows<'_>) -> Result<TemperatureFit> {
    ensure!(
        !rows.bounds.is_empty(),
        "logits must be 2-D and non-empty, got 0 rows"
    );
    let cfg = TemperatureConfig {
        min_temperature: TEMPERATURE_LO,
        max_temperature: TEMPERATURE_HI,
        ..TemperatureConfig::default()
    };
    let beta_min = 1.0 / cfg.max_temperature;
    let beta_max = 1.0 / cfg.min_temperature;
    let inv_n = 1.0 / rows.bounds.len() as f64;
    let widest = rows.bounds.iter().map(|(_, w)| *w).max().unwrap_or(0);
    let mut probs = vec![0.0f64; widest];

    let mut eval = |beta: f64| -> (f64, f64, f64) {
        let mut nll = 0.0f64;
        let mut grad = 0.0f64;
        let mut hess = 0.0f64;
        for (i, &(offset, width)) in rows.bounds.iter().enumerate() {
            let row = &rows.z[offset..offset + width];
            let target = rows.gold[i];
            let mut max_val = f64::NEG_INFINITY;
            for &z in row {
                let s = beta * z;
                if s > max_val {
                    max_val = s;
                }
            }
            let mut sum_exp = 0.0f64;
            for c in 0..width {
                let e = exp_f64(beta * row[c] - max_val);
                probs[c] = e;
                sum_exp += e;
            }
            nll += (max_val + ln_f64(sum_exp)) - beta * row[target];
            let inv_sum = 1.0 / sum_exp;
            let mut mean_z = 0.0f64;
            for c in 0..width {
                let pc = probs[c] * inv_sum;
                probs[c] = pc;
                mean_z += pc * row[c];
            }
            grad += mean_z - row[target];
            let mut var_z = 0.0f64;
            for c in 0..width {
                let diff = row[c] - mean_z;
                var_z += probs[c] * diff * diff;
            }
            hess += var_z;
        }
        (nll * inv_n, grad * inv_n, hess * inv_n)
    };

    let mut beta = 1.0f64.clamp(beta_min, beta_max);
    let (mut loss, mut grad, mut hess) = eval(beta);
    for _ in 0..cfg.max_iters {
        if grad.abs() <= cfg.tol
            || (beta <= beta_min && grad >= 0.0)
            || (beta >= beta_max && grad <= 0.0)
        {
            break;
        }
        let denom = hess + cfg.damping;
        if denom <= 0.0 || !denom.is_finite() {
            break;
        }
        let raw_step = -grad / denom;
        if !raw_step.is_finite() || raw_step == 0.0 {
            break;
        }
        let mut alpha = 1.0f64;
        let mut accepted = false;
        for _ in 0..32 {
            let cand = (beta + alpha * raw_step).clamp(beta_min, beta_max);
            let actual_step = cand - beta;
            if actual_step == 0.0 {
                break;
            }
            let (cand_loss, cand_grad, cand_hess) = eval(cand);
            if cand_loss.is_finite()
                && cand_grad.is_finite()
                && cand_hess.is_finite()
                && cand_loss <= loss + 1e-4 * grad * actual_step
            {
                beta = cand;
                loss = cand_loss;
                grad = cand_grad;
                hess = cand_hess;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    let temperature = 1.0 / beta;
    ensure!(
        temperature.is_finite() && temperature > 0.0,
        "the temperature search produced {temperature}"
    );
    let at_fit = nll_exact(rows, temperature);
    Ok(TemperatureFit {
        temperature,
        at_lower_bound: nll_exact(rows, TEMPERATURE_LO) <= at_fit,
        at_upper_bound: nll_exact(rows, TEMPERATURE_HI) <= at_fit,
    })
}

/// The temperature minimising held-out NLL, fitted through `ojas-calibrate`'s
/// [`TemperatureScaler::fit_multiclass_f32`] over `[TEMPERATURE_LO, TEMPERATURE_HI]`.
pub fn fit_temperature(rows: &LetterRows) -> Result<TemperatureFit> {
    ensure!(
        !rows.is_empty(),
        "logits must be 2-D and non-empty, got 0 rows"
    );
    let cfg = TemperatureConfig {
        min_temperature: TEMPERATURE_LO,
        max_temperature: TEMPERATURE_HI,
        ..TemperatureConfig::default()
    };
    let budget = calibration_budget(rows.logits.len() + rows.width);
    let scaler =
        TemperatureScaler::fit_multiclass_f32(&rows.logits, rows.width, &rows.gold, &cfg, &budget)
            .map_err(|e| format!("ojas-calibrate TemperatureScaler::fit_multiclass_f32: {e}"))?;
    let temperature = scaler.temperature();
    let nll_rows = NllRows {
        z: rows.logits.iter().map(|v| f64::from(*v)).collect(),
        bounds: (0..rows.len())
            .map(|i| (i * rows.width, rows.width))
            .collect(),
        gold: &rows.gold,
    };
    let at_fit = nll_exact(&nll_rows, temperature);
    Ok(TemperatureFit {
        temperature,
        at_lower_bound: nll_exact(&nll_rows, TEMPERATURE_LO) <= at_fit,
        at_upper_bound: nll_exact(&nll_rows, TEMPERATURE_HI) <= at_fit,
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

/// The entry that reads rows at `temperature` and nothing else: a set holding only the top row,
/// no margin abstention. What the fit scores through before the other two parameters exist.
pub fn temperature_only(temperature: f64) -> CalibrationEntry {
    CalibrationEntry {
        temperature,
        conformal_quantile: 1.0,
        noul_margin: 0.0,
    }
}

/// `fit_noul_margin`: the smallest observed margin whose retained set (`margin >= thr`) reaches
/// `target` precision; if none does, the largest observed margin.
///
/// The Python sweeps `np.unique(margins)` and recomputes the retained set each time, which is
/// quadratic; this sorts once and walks suffix counts. The counts are integers and the ratio is
/// the same IEEE division, so the returned threshold is the same number.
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
        if (right as f64) / (kept as f64) >= target {
            return Ok(thr);
        }
        while i < n && margins[order[i]] == thr {
            right_below += usize::from(correct[order[i]]);
            i += 1;
        }
    }
    Ok(margins[order[n - 1]])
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

/// `expected_calibration_error`: fixed-width binned ECE over the top-class confidence, and the
/// number of bins that carried mass, computed through `ojas-calibrate`'s [`CalibrationReport`].
pub fn expected_calibration_error(
    confidence: &[f64],
    correct: &[bool],
    n_bins: usize,
) -> Result<(f64, usize)> {
    ensure!(
        !confidence.is_empty(),
        "probs must be 2-D and non-empty, got 0 rows"
    );
    ensure!(
        confidence.len() == correct.len(),
        "confidence/correct length mismatch: {} vs {}",
        confidence.len(),
        correct.len()
    );
    ensure!(
        confidence.iter().all(|c| c.is_finite()),
        "probs contain a non-finite value"
    );
    ensure!(n_bins >= 1, "n_bins must be >= 1, got {n_bins}");
    let budget = calibration_budget(confidence.len() + n_bins * 4);
    let report = CalibrationReport::binary(
        confidence,
        correct,
        n_bins,
        BinningStrategy::FixedWidth,
        &budget,
    )
    .map_err(|e| format!("ojas-calibrate CalibrationReport::binary: {e}"))?;
    let populated = report.bins.iter().filter(|b| b.count > 0).count();
    Ok((report.ece, populated))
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
        CalibrationEntry {
            temperature: self.temperature.temperature,
            conformal_quantile: self.conformal_quantile,
            noul_margin: self.noul_margin,
        }
    }
}

/// Fit one entry: the temperature on the rows' NLL, then — on the rows read through
/// [`calibrate`] at that temperature — `noul_margin` on the margins at `target_precision`, and
/// the conformal cutoff as `1 - q̂` at `alpha`.
pub fn fit_entry(rows: &LetterRows, alpha: f64, target_precision: f64) -> Result<EntryFit> {
    let temperature = fit_temperature(rows)?;
    let scored = score_rows(rows, &temperature_only(temperature.temperature))?;
    let margins: Vec<f64> = scored.iter().map(|s| s.margin).collect();
    let correct: Vec<bool> = scored.iter().map(|s| s.correct).collect();
    let p_gold: Vec<f64> = scored.iter().map(|s| s.p_gold).collect();
    let noul_margin = fit_noul_margin(&margins, &correct, target_precision)?;
    let nonconformity_quantile = split_conformal_nonconformity(&p_gold, alpha)?;
    let conformal_quantile = probability_cutoff_from_nonconformity(nonconformity_quantile)?;
    entry_fit(
        rows.len(),
        temperature,
        nonconformity_quantile,
        conformal_quantile,
        noul_margin,
    )
}

/// The checks every fitted entry passes, and the [`EntryFit`] they describe.
fn entry_fit(
    n: usize,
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
    for (name, v) in [
        ("conformal_quantile", conformal_quantile),
        ("noul_margin", noul_margin),
    ] {
        ensure!(
            v.is_finite() && (0.0..=1.0).contains(&v),
            "{name} must be finite and in [0, 1], got {v}"
        );
    }
    Ok(EntryFit {
        n,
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

/// The span entry's temperature: one, because `answer.rs` reads both pointers through the one
/// span entry. The NLL is over `2n` pointer rows interleaved `start_0, end_0, start_1, ...`, each
/// at its own gold — `calibration_fit.py::fit_span_temperature`.
pub fn fit_span_temperature(rows: &SpanRows) -> Result<TemperatureFit> {
    let mut z = Vec::new();
    let mut bounds = Vec::with_capacity(2 * rows.len());
    let mut gold = Vec::with_capacity(2 * rows.len());
    for i in 0..rows.len() {
        for (scores, g) in [
            (&rows.start[i], rows.gold_start[i]),
            (&rows.end[i], rows.gold_end[i]),
        ] {
            bounds.push((z.len(), scores.len()));
            z.extend(scores.iter().map(|v| f64::from(*v)));
            gold.push(g);
        }
    }
    if !bounds.is_empty() && bounds.iter().all(|(_, w)| *w == bounds[0].1) {
        let width = bounds[0].1;
        let cfg = TemperatureConfig {
            min_temperature: TEMPERATURE_LO,
            max_temperature: TEMPERATURE_HI,
            ..TemperatureConfig::default()
        };
        let budget = calibration_budget(z.len() + width);
        let scaler = TemperatureScaler::fit_multiclass(&z, width, &gold, &cfg, &budget)
            .map_err(|e| format!("ojas-calibrate TemperatureScaler::fit_multiclass: {e}"))?;
        let temperature = scaler.temperature();
        let nll_rows = NllRows {
            z,
            bounds,
            gold: &gold,
        };
        let at_fit = nll_exact(&nll_rows, temperature);
        return Ok(TemperatureFit {
            temperature,
            at_lower_bound: nll_exact(&nll_rows, TEMPERATURE_LO) <= at_fit,
            at_upper_bound: nll_exact(&nll_rows, TEMPERATURE_HI) <= at_fit,
        });
    }
    search_temperature_ragged(&NllRows {
        z,
        bounds,
        gold: &gold,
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
    pub gold_in_set_start: bool,
    pub gold_in_set_end: bool,
    /// Each pointer's top probability after the entry's temperature: what ECE bins, as a letter
    /// row's [`RowScore::confidence`] is. A pointer is a choice over the context's rows.
    pub p_top_start: f64,
    pub p_top_end: f64,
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
        out.push(SpanScore {
            start: start.top,
            end: end.top,
            margin: start.margin.min(end.margin),
            abstains_by_rule,
            correct: if abstains_by_rule {
                gold_abstains
            } else {
                (start.top, end.top) == (gs, ge)
            },
            gold_abstains,
            p_gold_start: start.probs[gs],
            p_gold_end: end.probs[ge],
            gold_in_set_start: start.set.contains(&gs),
            gold_in_set_end: end.set.contains(&ge),
            p_top_start: start.probs[start.top],
            p_top_end: end.probs[end.top],
            start_hit: start.top == gs,
            end_hit: end.top == ge,
        });
    }
    Ok(out)
}

/// The span entry's calibration check (Fable Q4, 2026-10-18): the letter check applied to what a
/// pointer is, a choice over rows. Confidence is each pointer's top probability after the fitted
/// temperature, correct is that pointer hitting its gold row, and both pointers are pooled
/// (2n samples, as [`fit_span_entry`] pools `p(gold)` for the conformal cutoff). The registered
/// constants of [`ece_state`] apply unchanged: [`ECE_BINS`], [`ECE_THRESHOLD`], and not run
/// below [`ECE_MIN_SAMPLES`] samples. No threshold is set here.
pub fn span_ece_state(scored: &[SpanScore]) -> Result<EceState> {
    let mut confidence = Vec::with_capacity(2 * scored.len());
    let mut correct = Vec::with_capacity(2 * scored.len());
    for s in scored {
        confidence.extend([s.p_top_start, s.p_top_end]);
        correct.extend([s.start_hit, s.end_hit]);
    }
    ece_state(&confidence, &correct)
}

/// What scoring span rows with fitted parameters measured, by `answer.rs`'s span rule: the
/// report's `span.scored` section. `ece_after` is [`span_ece_state`] over the scored rows, which
/// is where `qd-export`'s gate reads a span entry's check (`/span/scored/ece_after`).
/// `pointer_conformal_coverage` is reported, not gated: its target `1 - alpha` is not a
/// registered gate.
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
        "pointer_conformal_coverage": ratio(pointers_covered, 2 * n),
    }))
}

/// Fit the span entry: the temperature on both pointers' NLL ([`fit_span_temperature`]); then, on
/// the rows read at that temperature, `noul_margin` on `min(start.margin, end.margin)` against
/// each row's verdict ([`SpanScore::correct`]) at `target_precision`, as a letter entry's is on
/// its margin; and the conformal cutoff as `1 - q̂` at `alpha` over both pointers' `p(gold)`,
/// interleaved as the NLL is. A span answer carries no conformal set (`answer.rs` serves
/// `null`), so that cutoff is fitted for the table's shape and read by nothing yet.
pub fn fit_span_entry(rows: &SpanRows, alpha: f64, target_precision: f64) -> Result<EntryFit> {
    let temperature = fit_span_temperature(rows)?;
    let scored = score_span_rows(rows, &temperature_only(temperature.temperature))?;
    let margins: Vec<f64> = scored.iter().map(|s| s.margin).collect();
    let correct: Vec<bool> = scored.iter().map(|s| s.correct).collect();
    let p_gold: Vec<f64> = scored
        .iter()
        .flat_map(|s| [s.p_gold_start, s.p_gold_end])
        .collect();
    let noul_margin = fit_noul_margin(&margins, &correct, target_precision)?;
    let nonconformity_quantile = split_conformal_nonconformity(&p_gold, alpha)?;
    let conformal_quantile = probability_cutoff_from_nonconformity(nonconformity_quantile)?;
    entry_fit(
        rows.len(),
        temperature,
        nonconformity_quantile,
        conformal_quantile,
        noul_margin,
    )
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
    fn noul_margin_is_the_lowest_margin_reaching_the_target_or_the_largest() {
        let m = [0.1, 0.2, 0.5, 0.9];
        let c = [false, false, true, true];
        assert_eq!(fit_noul_margin(&m, &c, 0.95).unwrap(), 0.5);
        assert_eq!(fit_noul_margin(&m, &c, 0.5).unwrap(), 0.1);
        assert_eq!(
            fit_noul_margin(&[0.3, 0.7], &[false, false], 0.95).unwrap(),
            0.7
        );
        // Ties are one threshold: both 0.2s are kept or dropped together.
        let m = [0.2, 0.2, 0.4];
        let c = [true, false, true];
        assert_eq!(fit_noul_margin(&m, &c, 0.6).unwrap(), 0.2);
        assert_eq!(fit_noul_margin(&m, &c, 0.7).unwrap(), 0.4);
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
            let served = score_rows(&r, &fit.entry()).unwrap();
            let covered = served.iter().filter(|s| s.gold_in_set).count() as f64 / r.len() as f64;
            assert!(
                covered >= 1.0 - alpha,
                "coverage {covered} at skill {skill}"
            );
            if weak {
                let wrong = CalibrationEntry {
                    conformal_quantile: fit.nonconformity_quantile,
                    ..fit.entry()
                };
                let wrong_served = score_rows(&r, &wrong).unwrap();
                let wrong_cov =
                    wrong_served.iter().filter(|s| s.gold_in_set).count() as f64 / r.len() as f64;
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
                assert_eq!(n, 800, "two pointers per row, pooled");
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
    fn a_span_fit_over_too_few_pointers_is_not_run_rather_than_passed() {
        let state = |per: usize| {
            let rows = grouped_spans(&[(0.7, 14)], per);
            span_ece_state(&score_span_rows(&rows, &temperature_only(1.0)).unwrap()).unwrap()
        };
        // 49 rows = 98 pointer samples, one under ECE_MIN_SAMPLES.
        assert!(matches!(state(49), EceState::NotRun { .. }));
        assert!(matches!(state(50), EceState::Ran { n: 100, .. }));
    }

    #[test]
    fn the_span_summary_records_ece_where_the_export_gate_reads_it() {
        let rows = grouped_spans(&[(0.55, 11), (0.7, 14), (0.85, 17), (0.95, 19)], 100);
        let fit = fit_span_entry(&rows, DEFAULT_ALPHA, DEFAULT_TARGET_PRECISION).unwrap();
        let entry = fit.entry();
        let scored: Vec<_> = score_span_rows(&rows, &entry)
            .unwrap()
            .into_iter()
            .map(|s| Some((s, entry)))
            .collect();
        let summary = summarise_spans(&scored, "in_sample").unwrap();
        assert_eq!(summary["ece_after"]["state"], "ran");
        assert_eq!(summary["ece_after"]["n"], 800);
        assert_eq!(summary["ece_after"]["threshold"], ECE_THRESHOLD);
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
        let t = fit.temperature.temperature;
        assert!(
            !fit.temperature.at_lower_bound && !fit.temperature.at_upper_bound,
            "{t}"
        );
        // The NLL at the fit is no worse than a little either side of it.
        let ragged = |t: f64| {
            let mut sum = 0.0;
            for i in 0..rows.len() {
                for (z, g) in [
                    (&rows.start[i], rows.gold_start[i]),
                    (&rows.end[i], rows.gold_end[i]),
                ] {
                    let c = calibrate("t", z, &temperature_only(t)).unwrap();
                    sum -= c.probs[g].ln();
                }
            }
            sum
        };
        assert!(ragged(t) <= ragged(t * 1.05) && ragged(t) <= ragged(t / 1.05));
        // The fitted margin reaches the target on the rows it was fitted on, or abstains on all
        // but the widest: fit_noul_margin's contract.
        let scored = score_span_rows(&rows, &fit.entry()).unwrap();
        let retained: Vec<&SpanScore> = scored
            .iter()
            .filter(|s| s.margin >= fit.noul_margin)
            .collect();
        let right = retained.iter().filter(|s| s.correct).count();
        assert!(right as f64 / retained.len() as f64 >= DEFAULT_TARGET_PRECISION);
        assert!((0.0..=1.0).contains(&fit.conformal_quantile));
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
}
