//! Calibrated scores and split-conformal sets.
//!
//! `docs/schema-api.md`: *"`conformal_set` is a **split-conformal** set on calibrated scores —
//! margin, not entropy. The audits attribute 'entropy as confidence' to the Laya spec as a defect;
//! entropy is not used here."*
//!
//! So: temperature-scale the logits, softmax, and then
//!
//! * `score` is the **margin** `p_top - p_second`. It is not entropy, and there is no code path in
//!   this module that computes one.
//! * `conformal_set` is every row whose calibrated probability is at least the fitted quantile for
//!   that (slot kind, row count). When no row clears the quantile, the set is empty and maps to
//!   `noul` at runtime.
//! * `noul` fires when the reserved abstain row wins, or when the margin is below the fitted
//!   abstain threshold for that entry.
//!
//! # A missing entry is a refusal
//!
//! The thresholds are **per (slot kind, row count)**, because that is the granularity the plan
//! calibrates at. A request for a shape the table was never fitted for is
//! [`Refusal::CalibrationEntryMissing`], not a default: an uncalibrated answer would carry a
//! `score` and a `conformal_set` that were never fitted, and nothing downstream could tell.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use ojas_calibrate::{IsotonicCalibrator, PlattScaler};

use crate::refusal::{BackendError, Refusal};
use crate::schema::{MAX_BINS, MAX_OPTIONS, MIN_BINS, MIN_OPTIONS, RESERVED_NOUL_ROWS, SlotKind};

/// Post-hoc probability calibrator applied to logits / probabilities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Calibrator {
    /// Scalar temperature scaling (`logits / temperature`) followed by softmax.
    #[default]
    Temperature,
    /// Platt scaling, applied through `ojas-calibrate`'s [`PlattScaler`]: logistic calibration
    /// `sigmoid(slope * log_odds + intercept)` over temperature-scaled probabilities (exact binary
    /// Platt scaling for 2 classes, monotonic top-1 confidence calibration with proportional
    /// renormalization for K > 2).
    Platt { slope: f64, intercept: f64 },
    /// Non-parametric isotonic regression via Pool Adjacent Violators Algorithm (PAVA), fitted and
    /// applied through `ojas-calibrate`'s [`IsotonicCalibrator`]: sorted `(x, y)` knots mapping raw
    /// top-1 confidence to calibrated probability by piecewise-linear interpolation, with
    /// proportional renormalization of the remaining classes.
    IsotonicPava { knots: Vec<(f64, f64)> },
}

impl Calibrator {
    pub fn is_temperature(&self) -> bool {
        matches!(self, Calibrator::Temperature)
    }

    pub fn mode_name(&self) -> &'static str {
        match self {
            Calibrator::Temperature => "temperature",
            Calibrator::Platt { .. } => "platt",
            Calibrator::IsotonicPava { .. } => "isotonic_pava",
        }
    }

    fn validate(&self, key: &str) -> Result<(), String> {
        match self {
            Calibrator::Temperature => Ok(()),
            Calibrator::Platt { slope, intercept } => {
                if !(slope.is_finite() && *slope > 0.0) {
                    return Err(format!("{key}: platt.slope must be finite and > 0"));
                }
                if !intercept.is_finite() {
                    return Err(format!("{key}: platt.intercept must be finite"));
                }
                Ok(())
            }
            Calibrator::IsotonicPava { knots } => {
                if knots.is_empty() {
                    return Err(format!("{key}: isotonic_pava.knots must be non-empty"));
                }
                let mut prev_x = -1.0_f64;
                let mut prev_y = -1.0_f64;
                for (i, &(x, y)) in knots.iter().enumerate() {
                    if !(x.is_finite() && (0.0..=1.0).contains(&x)) {
                        return Err(format!(
                            "{key}: isotonic_pava.knots[{i}].0 must be finite and in [0, 1]"
                        ));
                    }
                    if !(y.is_finite() && (0.0..=1.0).contains(&y)) {
                        return Err(format!(
                            "{key}: isotonic_pava.knots[{i}].1 must be finite and in [0, 1]"
                        ));
                    }
                    if i > 0 && x < prev_x {
                        return Err(format!(
                            "{key}: isotonic_pava.knots x values must be non-decreasing"
                        ));
                    }
                    if i > 0 && y < prev_y {
                        return Err(format!(
                            "{key}: isotonic_pava.knots y values must be non-decreasing"
                        ));
                    }
                    prev_x = x;
                    prev_y = y;
                }
                Ok(())
            }
        }
    }
}

/// Shift-aware conformal prediction set construction mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ConformalMode {
    /// Standard exchangeable split-conformal: include row `i` iff `p_i >= conformal_quantile`.
    /// No row is forced in: when none clears the quantile the set is empty and the slot abstains.
    #[default]
    Split,
    /// Covariate-shift-weighted split-conformal (Tibshirani et al. 2019): `conformal_quantile`
    /// holds the importance-weighted cutoff `1 - q_hat_w`; `ess` and `max_weight` record the
    /// calibration weight diagnostics.
    Weighted { ess: f64, max_weight: f64 },
    /// Adaptive Prediction Sets (APS, Romano et al. 2020): sort classes descending by probability
    /// and include until cumulative probability reaches `aps_quantile`. The first row taken is
    /// `top`, so an APS set is never empty; split and weighted sets can be, and an empty set
    /// abstains.
    Adaptive { aps_quantile: f64 },
}

impl ConformalMode {
    pub fn is_split(&self) -> bool {
        matches!(self, ConformalMode::Split)
    }

    pub fn mode_name(&self) -> &'static str {
        match self {
            ConformalMode::Split => "split",
            ConformalMode::Weighted { .. } => "weighted",
            ConformalMode::Adaptive { .. } => "adaptive",
        }
    }

    fn validate(&self, key: &str) -> Result<(), String> {
        match self {
            ConformalMode::Split => Ok(()),
            ConformalMode::Weighted { ess, max_weight } => {
                if !(ess.is_finite() && *ess > 0.0) {
                    return Err(format!("{key}: conformal_mode.ess must be finite and > 0"));
                }
                if !(max_weight.is_finite() && *max_weight > 0.0) {
                    return Err(format!(
                        "{key}: conformal_mode.max_weight must be finite and > 0"
                    ));
                }
                Ok(())
            }
            ConformalMode::Adaptive { aps_quantile } => {
                if !(aps_quantile.is_finite() && (0.0..=1.0).contains(aps_quantile)) {
                    return Err(format!(
                        "{key}: conformal_mode.aps_quantile must be finite and in [0, 1]"
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Confidence band under optional dual thresholds (`t_low`, `t_high`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfidenceBand {
    /// Calibrated winning probability is below `t_low`.
    Low,
    /// Calibrated winning probability falls in `[t_low, t_high)` — uncertain mid-band.
    Uncertain,
    /// Calibrated winning probability meets or exceeds `t_high` (or no dual thresholds are set).
    High,
}

/// One fitted entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationEntry {
    /// Temperature for the scaling step. `1.0` means the logits were already calibrated.
    pub temperature: f64,
    /// The split-conformal quantile: rows at or above this calibrated probability enter the set.
    pub conformal_quantile: f64,
    /// Below this margin the answer abstains. This is the runtime half of the abstain rule; the
    /// other half is the permuted second pass.
    pub noul_margin: f64,
    /// Optional lower bound of a dual-threshold abstention band on calibrated winning probability
    /// `p_cal`. Omitted from JSON when `None` so existing tables preserve their SHA-256 hash.
    /// Pluggable post-hoc calibrator (`temperature`, `platt`, or `isotonic_pava`). Omitted from
    /// JSON when `temperature` so existing tables preserve their SHA-256 hash.
    #[serde(default, skip_serializing_if = "Calibrator::is_temperature")]
    pub calibrator: Calibrator,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_low: Option<f64>,
    /// Optional upper bound of a dual-threshold abstention band on calibrated winning probability
    /// `p_cal`. Scores below `t_high` (including the uncertain band `[t_low, t_high)`) abstain.
    /// Omitted from JSON when `None` so existing tables preserve their SHA-256 hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_high: Option<f64>,
    /// Optional per-class calibrated probability (`p_cal`) operating thresholds, keyed by option
    /// name (e.g. `"no_sponsorship"`) or stringified row index (e.g. `"1"`). Omitted from JSON
    /// when empty so existing tables preserve their SHA-256 hash.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub class_thresholds: BTreeMap<String, f64>,
    /// Shift-aware conformal mode (`split`, `weighted`, or `adaptive`). Omitted from JSON when
    /// `split` so existing tables preserve their SHA-256 hash.
    #[serde(default, skip_serializing_if = "ConformalMode::is_split")]
    pub conformal_mode: ConformalMode,
}

impl Default for CalibrationEntry {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            conformal_quantile: 0.0,
            noul_margin: 0.0,
            calibrator: Calibrator::Temperature,
            t_low: None,
            t_high: None,
            class_thresholds: BTreeMap::new(),
            conformal_mode: ConformalMode::Split,
        }
    }
}

impl CalibrationEntry {
    /// Construct an entry with scalar temperature, conformal quantile, and margin only.
    pub fn new(temperature: f64, conformal_quantile: f64, noul_margin: f64) -> Self {
        Self {
            temperature,
            conformal_quantile,
            noul_margin,
            ..Self::default()
        }
    }

    /// Attach dual-threshold abstention band cutoffs `(t_low, t_high)` on calibrated `p_cal`.
    pub fn with_dual_thresholds(mut self, t_low: Option<f64>, t_high: Option<f64>) -> Self {
        self.t_low = t_low;
        self.t_high = t_high;
        self
    }

    /// Attach a per-class `p_cal` operating threshold for a class name or row index string.
    pub fn with_class_threshold(mut self, class: impl Into<String>, threshold: f64) -> Self {
        self.class_thresholds.insert(class.into(), threshold);
        self
    }

    /// Replace the per-class `p_cal` threshold map.
    pub fn with_class_thresholds(mut self, thresholds: BTreeMap<String, f64>) -> Self {
        self.class_thresholds = thresholds;
        self
    }

    /// Look up the fitted per-class `p_cal` threshold for the winning class, checking the option
    /// name first and falling back to the stringified row index.
    pub fn class_threshold(&self, option_name: Option<&str>, row_index: usize) -> Option<f64> {
        option_name
            .and_then(|name| self.class_thresholds.get(name).copied())
            .or_else(|| self.class_thresholds.get(&row_index.to_string()).copied())
    }

    /// Classify `p_cal` against the optional dual thresholds `(t_low, t_high)`.
    pub fn classify_band(&self, p_cal: f64) -> ConfidenceBand {
        match (self.t_low, self.t_high) {
            (Some(lo), Some(hi)) => {
                if p_cal < lo {
                    ConfidenceBand::Low
                } else if p_cal < hi {
                    ConfidenceBand::Uncertain
                } else {
                    ConfidenceBand::High
                }
            }
            (None, Some(hi)) => {
                if p_cal < hi {
                    ConfidenceBand::Uncertain
                } else {
                    ConfidenceBand::High
                }
            }
            (Some(lo), None) => {
                if p_cal < lo {
                    ConfidenceBand::Low
                } else {
                    ConfidenceBand::High
                }
            }
            (None, None) => ConfidenceBand::High,
        }
    }

    /// Whether the runtime should abstain for a winning class with calibrated probability `p_cal`
    /// and margin `margin`.
    ///
    /// Abstains when:
    /// 1. `margin < self.noul_margin`, OR
    /// 2. `p_cal` falls below the dual-threshold confidence band (`classify_band(p_cal) != High`), OR
    /// 3. a per-class operating threshold exists for `(option_name, row_index)` and `p_cal < thr`
    ///    (matching `qd-heads/src/metrics.rs::point`: answered iff `top1 == option && p_cal >= thr`).
    pub fn should_abstain(
        &self,
        p_cal: f64,
        margin: f64,
        option_name: Option<&str>,
        row_index: usize,
    ) -> bool {
        if margin < self.noul_margin {
            return true;
        }
        if self.classify_band(p_cal) != ConfidenceBand::High {
            return true;
        }
        if let Some(thr) = self.class_threshold(option_name, row_index)
            && p_cal < thr
        {
            return true;
        }
        false
    }

    fn validate(&self, key: &str) -> Result<(), String> {
        if !(self.temperature.is_finite() && self.temperature > 0.0) {
            return Err(format!("{key}: temperature must be finite and > 0"));
        }
        if !(self.conformal_quantile.is_finite() && (0.0..=1.0).contains(&self.conformal_quantile))
        {
            return Err(format!("{key}: conformal_quantile must be in [0, 1]"));
        }
        if !(self.noul_margin.is_finite() && self.noul_margin >= 0.0) {
            return Err(format!("{key}: noul_margin must be finite and >= 0"));
        }
        if let Some(lo) = self.t_low
            && !(lo.is_finite() && (0.0..=1.0).contains(&lo))
        {
            return Err(format!("{key}: t_low must be finite and in [0, 1]"));
        }
        if let Some(hi) = self.t_high
            && !(hi.is_finite() && (0.0..=1.0).contains(&hi))
        {
            return Err(format!("{key}: t_high must be finite and in [0, 1]"));
        }
        if let (Some(lo), Some(hi)) = (self.t_low, self.t_high)
            && lo > hi
        {
            return Err(format!("{key}: t_low ({lo}) must be <= t_high ({hi})"));
        }
        for (class_key, &thr) in &self.class_thresholds {
            if class_key.is_empty() {
                return Err(format!(
                    "{key}: class_thresholds contains an empty class key"
                ));
            }
            if !(thr.is_finite() && (0.0..=1.0).contains(&thr)) {
                return Err(format!(
                    "{key}: class_thresholds[{class_key:?}] must be finite and in [0, 1]"
                ));
            }
        }
        self.calibrator.validate(key)?;
        self.conformal_mode.validate(key)?;
        Ok(())
    }
}

/// Inverse covariance storage for [`FeatureOodDetector::RelativeMahalanobis`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "storage", rename_all = "snake_case")]
pub enum PrecisionMatrix {
    /// Diagonal inverse covariance (length `dim`, each entry finite and > 0).
    Diagonal { diag: Vec<f64> },
    /// Row-major `dim x dim` inverse covariance (length `dim * dim`, all entries finite).
    Full { entries: Vec<f64> },
}

impl PrecisionMatrix {
    fn validate(&self, dim: usize, label: &str) -> Result<(), String> {
        match self {
            PrecisionMatrix::Diagonal { diag } => {
                if diag.len() != dim {
                    return Err(format!(
                        "{label}: expected {dim} diagonal entries, got {}",
                        diag.len()
                    ));
                }
                for (i, v) in diag.iter().enumerate() {
                    if !(v.is_finite() && *v > 0.0) {
                        return Err(format!("{label}: diag[{i}] must be finite and > 0"));
                    }
                }
                Ok(())
            }
            PrecisionMatrix::Full { entries } => {
                let want = dim
                    .checked_mul(dim)
                    .ok_or_else(|| format!("{label}: dim*dim overflows usize"))?;
                if entries.len() != want {
                    return Err(format!(
                        "{label}: expected {want} full precision entries, got {}",
                        entries.len()
                    ));
                }
                for (i, v) in entries.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(format!("{label}: entries[{i}] must be finite"));
                    }
                }
                Ok(())
            }
        }
    }

    fn quad_form(&self, diff: &[f64]) -> f64 {
        match self {
            PrecisionMatrix::Diagonal { diag } => {
                diff.iter().zip(diag.iter()).map(|(d, p)| d * d * p).sum()
            }
            PrecisionMatrix::Full { entries } => {
                let dim = diff.len();
                let mut total = 0.0f64;
                for (i, &di) in diff.iter().enumerate() {
                    let row = &entries[i * dim..(i + 1) * dim];
                    let row_dot: f64 = row.iter().zip(diff.iter()).map(|(p, dj)| p * dj).sum();
                    total += di * row_dot;
                }
                total
            }
        }
    }
}

/// Optional feature-space OOD detector hash-bound inside [`CalibrationTable`].
///
/// Higher scores indicate more out-of-distribution hidden states; inputs with
/// `score > conformal_threshold` abstain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FeatureOodDetector {
    /// Mahalanobis or Relative Mahalanobis distance on the final-norm hidden vector.
    /// When `background_mean` and `background_precision` are present, computes
    /// `D_M(x; mean, precision) - D_M(x; background_mean, background_precision)`.
    RelativeMahalanobis {
        dim: usize,
        mean: Vec<f64>,
        precision: PrecisionMatrix,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        background_mean: Option<Vec<f64>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        background_precision: Option<PrecisionMatrix>,
        conformal_threshold: f64,
        conformal_alpha: f64,
        calibration_n: usize,
    },
    /// k-th nearest cosine distance (`1.0 - cos(x, p)`) against L2-normalized ID prototypes.
    KnnCosine {
        dim: usize,
        k: usize,
        prototypes: Vec<Vec<f32>>,
        conformal_threshold: f64,
        conformal_alpha: f64,
        calibration_n: usize,
    },
}

impl FeatureOodDetector {
    pub fn dim(&self) -> usize {
        match self {
            FeatureOodDetector::RelativeMahalanobis { dim, .. }
            | FeatureOodDetector::KnnCosine { dim, .. } => *dim,
        }
    }

    pub fn conformal_threshold(&self) -> f64 {
        match self {
            FeatureOodDetector::RelativeMahalanobis {
                conformal_threshold,
                ..
            }
            | FeatureOodDetector::KnnCosine {
                conformal_threshold,
                ..
            } => *conformal_threshold,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let (dim, threshold, alpha, cal_n) = match self {
            FeatureOodDetector::RelativeMahalanobis {
                dim,
                conformal_threshold,
                conformal_alpha,
                calibration_n,
                ..
            }
            | FeatureOodDetector::KnnCosine {
                dim,
                conformal_threshold,
                conformal_alpha,
                calibration_n,
                ..
            } => (*dim, *conformal_threshold, *conformal_alpha, *calibration_n),
        };
        if dim == 0 {
            return Err("feature_ood: dim must be > 0".to_string());
        }
        if !threshold.is_finite() {
            return Err("feature_ood: conformal_threshold must be finite".to_string());
        }
        if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
            return Err("feature_ood: conformal_alpha must be finite and in (0, 1)".to_string());
        }
        if cal_n == 0 {
            return Err("feature_ood: calibration_n must be >= 1".to_string());
        }
        match self {
            FeatureOodDetector::RelativeMahalanobis {
                dim,
                mean,
                precision,
                background_mean,
                background_precision,
                ..
            } => {
                if mean.len() != *dim {
                    return Err(format!(
                        "feature_ood.mean: expected {dim} elements, got {}",
                        mean.len()
                    ));
                }
                if let Some(i) = mean.iter().position(|v| !v.is_finite()) {
                    return Err(format!("feature_ood.mean[{i}] must be finite"));
                }
                precision.validate(*dim, "feature_ood.precision")?;
                match (background_mean, background_precision) {
                    (Some(bg_mean), Some(bg_prec)) => {
                        if bg_mean.len() != *dim {
                            return Err(format!(
                                "feature_ood.background_mean: expected {dim} elements, got {}",
                                bg_mean.len()
                            ));
                        }
                        if let Some(i) = bg_mean.iter().position(|v| !v.is_finite()) {
                            return Err(format!("feature_ood.background_mean[{i}] must be finite"));
                        }
                        bg_prec.validate(*dim, "feature_ood.background_precision")?;
                    }
                    (None, None) => {}
                    _ => {
                        return Err(
                            "feature_ood: background_mean and background_precision must both be set or both omitted"
                                .to_string(),
                        );
                    }
                }
                Ok(())
            }
            FeatureOodDetector::KnnCosine {
                dim, k, prototypes, ..
            } => {
                if *k == 0 {
                    return Err("feature_ood: k must be >= 1".to_string());
                }
                if prototypes.len() < *k {
                    return Err(format!(
                        "feature_ood: need at least k={k} prototypes, got {}",
                        prototypes.len()
                    ));
                }
                for (idx, proto) in prototypes.iter().enumerate() {
                    if proto.len() != *dim {
                        return Err(format!(
                            "feature_ood.prototypes[{idx}]: expected {dim} elements, got {}",
                            proto.len()
                        ));
                    }
                    let mut norm_sq = 0.0f64;
                    for (j, v) in proto.iter().enumerate() {
                        if !v.is_finite() {
                            return Err(format!(
                                "feature_ood.prototypes[{idx}][{j}] must be finite"
                            ));
                        }
                        norm_sq += f64::from(*v) * f64::from(*v);
                    }
                    if norm_sq <= 1e-12 {
                        return Err(format!(
                            "feature_ood.prototypes[{idx}]: norm must be non-zero"
                        ));
                    }
                }
                Ok(())
            }
        }
    }

    /// Compute the feature-space OOD score for one final-norm hidden vector.
    pub fn score(&self, hidden: &[f32]) -> Result<f64, BackendError> {
        let dim = self.dim();
        if hidden.len() != dim {
            return Err(BackendError::DecodeFailed {
                detail: format!(
                    "feature_ood: expected hidden vector of width {dim}, got {}",
                    hidden.len()
                ),
            });
        }
        if let Some(i) = hidden.iter().position(|v| !v.is_finite()) {
            return Err(BackendError::DecodeFailed {
                detail: format!("feature_ood: hidden[{i}] is not finite"),
            });
        }
        let value = match self {
            FeatureOodDetector::RelativeMahalanobis {
                mean,
                precision,
                background_mean,
                background_precision,
                ..
            } => {
                let diff: Vec<f64> = hidden
                    .iter()
                    .zip(mean.iter())
                    .map(|(x, m)| f64::from(*x) - *m)
                    .collect();
                let fg = precision.quad_form(&diff);
                if let (Some(bg_mean), Some(bg_prec)) = (background_mean, background_precision) {
                    let bg_diff: Vec<f64> = hidden
                        .iter()
                        .zip(bg_mean.iter())
                        .map(|(x, m)| f64::from(*x) - *m)
                        .collect();
                    fg - bg_prec.quad_form(&bg_diff)
                } else {
                    fg
                }
            }
            FeatureOodDetector::KnnCosine { k, prototypes, .. } => {
                let h_norm = hidden
                    .iter()
                    .map(|x| f64::from(*x) * f64::from(*x))
                    .sum::<f64>()
                    .sqrt();
                if !(h_norm.is_finite() && h_norm > 1e-12) {
                    return Err(BackendError::DecodeFailed {
                        detail: "feature_ood: hidden vector has zero or non-finite norm"
                            .to_string(),
                    });
                }
                let mut dists: Vec<f64> = Vec::with_capacity(prototypes.len());
                for proto in prototypes {
                    let mut dot = 0.0f64;
                    let mut p_norm_sq = 0.0f64;
                    for (x, p) in hidden.iter().zip(proto.iter()) {
                        let pf = f64::from(*p);
                        dot += f64::from(*x) * pf;
                        p_norm_sq += pf * pf;
                    }
                    let cos = (dot / (h_norm * p_norm_sq.sqrt())).clamp(-1.0, 1.0);
                    dists.push(1.0 - cos);
                }
                dists.sort_by(f64::total_cmp);
                dists[*k - 1]
            }
        };
        if !value.is_finite() {
            return Err(BackendError::DecodeFailed {
                detail: format!("feature_ood: computed non-finite score {value}"),
            });
        }
        Ok(value)
    }

    /// True iff `hidden`'s OOD score strictly exceeds the calibrated conformal threshold.
    pub fn is_ood(&self, hidden: &[f32]) -> Result<bool, BackendError> {
        Ok(self.score(hidden)? > self.conformal_threshold())
    }
}

/// The fitted table, keyed by the shape it was fitted for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationTable {
    pub name: String,
    /// `(slot kind, total decode rows including the reserved `noul` row) -> entry`.
    letters: BTreeMap<String, CalibrationEntry>,
    /// A `span` slot's row count is the context's line count, so it cannot be enumerated; one entry
    /// covers the pointer head.
    span: Option<CalibrationEntry>,
    /// One entry per choice-slot name. `role_fit` and `seniority` both have six rows and must not
    /// share the `(choice, 6)` letters entry. Empty on every table that was fitted before slot
    /// identity existed, and omitted from the hash when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    by_slot: BTreeMap<String, CalibrationEntry>,
    /// Optional feature-space OOD detector and conformal threshold. Omitted from serialization and
    /// hash when absent so existing tables retain byte-identical hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    feature_ood: Option<FeatureOodDetector>,
    /// One entry per `(task_family, slot_kind, rows)` triple, keyed as
    /// `"{task_family}|{kind}:{rows}"`. Checked ahead of generic `letters` keys so unrelated
    /// families sharing an option count (such as multiple `choice:16` tasks) do not share one
    /// temperature or margin. Empty on legacy tables and omitted from serialization and hash when
    /// empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    by_family: BTreeMap<String, CalibrationEntry>,
}

fn letters_key(kind: SlotKind, rows: usize) -> String {
    format!("{}:{rows}", kind.as_str())
}

/// Canonical per-family key: `"{family}|{kind}:{rows}"`.
pub fn family_letters_key(family: &str, kind: SlotKind, rows: usize) -> String {
    format!("{family}|{}:{rows}", kind.as_str())
}

impl CalibrationTable {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            letters: BTreeMap::new(),
            span: None,
            by_slot: BTreeMap::new(),
            feature_ood: None,
            by_family: BTreeMap::new(),
        }
    }

    /// Attach a fitted feature-space OOD detector and split-conformal threshold.
    pub fn with_feature_ood(mut self, detector: FeatureOodDetector) -> Self {
        self.feature_ood = Some(detector);
        self
    }

    /// The fitted feature-space OOD detector, if this table carries one.
    pub fn feature_ood(&self) -> Option<&FeatureOodDetector> {
        self.feature_ood.as_ref()
    }

    /// A calibration entry that belongs to one slot, not to every slot with the same row count.
    pub fn with_slot(mut self, slot: impl Into<String>, entry: CalibrationEntry) -> Self {
        self.by_slot.insert(slot.into(), entry);
        self
    }

    /// A calibration entry scoped to one `(task_family, slot_kind, rows)` triple.
    pub fn with_family_letters(
        mut self,
        family: impl AsRef<str>,
        kind: SlotKind,
        rows: usize,
        entry: CalibrationEntry,
    ) -> Self {
        self.by_family
            .insert(family_letters_key(family.as_ref(), kind, rows), entry);
        self
    }

    pub fn with_letters(mut self, kind: SlotKind, rows: usize, entry: CalibrationEntry) -> Self {
        self.letters.insert(letters_key(kind, rows), entry);
        self
    }

    pub fn with_span(mut self, entry: CalibrationEntry) -> Self {
        self.span = Some(entry);
        self
    }

    /// Refuse a table whose entries are not usable, at construction rather than at decode.
    pub fn validate(&self) -> Result<(), String> {
        for (key, entry) in &self.letters {
            entry.validate(key)?;
        }
        if let Some(entry) = &self.span {
            entry.validate("span")?;
        }
        for (key, entry) in &self.by_slot {
            entry.validate(key)?;
        }
        if let Some(ood) = &self.feature_ood {
            ood.validate()?;
        }
        for (key, entry) in &self.by_family {
            entry.validate(key)?;
        }
        Ok(())
    }

    pub fn lookup(
        &self,
        family: Option<&str>,
        slot: &str,
        kind: SlotKind,
        rows: usize,
    ) -> Result<&CalibrationEntry, Refusal> {
        if kind != SlotKind::Span {
            if let Some(entry) = self.by_slot.get(slot) {
                return Ok(entry);
            }
            if let Some(fam) = family
                && let Some(entry) = self.by_family.get(&family_letters_key(fam, kind, rows))
            {
                return Ok(entry);
            }
        }
        let found = match kind {
            SlotKind::Span => self.span.as_ref(),
            SlotKind::Choice | SlotKind::Score => self.letters.get(&letters_key(kind, rows)),
        };
        found.ok_or_else(|| Refusal::CalibrationEntryMissing {
            slot: slot.to_string(),
            slot_type: kind.as_str().to_string(),
            rows,
        })
    }

    /// The entry stored for `slot` alone. Does not fall back to `(choice, rows)`, so two slots
    /// with the same option count cannot share a calibration.
    pub fn lookup_named_slot(&self, slot: &str, rows: usize) -> Result<&CalibrationEntry, Refusal> {
        self.by_slot
            .get(slot)
            .ok_or_else(|| Refusal::CalibrationEntryMissing {
                slot: slot.to_string(),
                slot_type: SlotKind::Choice.as_str().to_string(),
                rows,
            })
    }

    /// SHA-256 over the canonical serialization, so a table can be hash-bound like the weights.
    pub fn hash(&self) -> String {
        // `BTreeMap` serializes in key order and the struct field order is fixed, so this is
        // canonical without a separate canonicalizer.
        match serde_json::to_vec(self) {
            Ok(bytes) => crate::hex(&crate::sha256(&bytes)),
            // Serializing a BTreeMap of plain numbers cannot fail. If it somehow did, a hash that
            // cannot be computed must not be a hash that matches everything.
            Err(e) => crate::hex(&crate::sha256(
                format!("qd-calibration-unserializable:{e}").as_bytes(),
            )),
        }
    }

    /// The table that ships with [`crate::reference::ReferenceBackend`].
    ///
    /// **These numbers were not fitted on anything.** They are placeholders in the only sense the
    /// repo allows one: they belong to a backend that already declares `is_model: false` and whose
    /// every answer is `degraded`, so no number derived from them can reach a caller unflagged. A
    /// real table is loaded from a file and hash-bound; see [`CalibrationTable::validate`].
    pub fn reference() -> Self {
        let mut table = Self::new("reference-uncalibrated-v1");
        // Named-option and ordinal slots: every legal row count, which is the named count plus the
        // reserved `noul` row.
        let lo = MIN_OPTIONS.min(MIN_BINS as usize);
        let hi = MAX_OPTIONS.max(MAX_BINS as usize);
        for named in lo..=hi {
            let rows = named + RESERVED_NOUL_ROWS;
            let entry = CalibrationEntry::new(1.0, 0.5 / rows as f64, 0.02);
            table = table
                .with_letters(SlotKind::Choice, rows, entry.clone())
                .with_letters(SlotKind::Score, rows, entry);
        }
        table.with_span(CalibrationEntry::new(1.0, 0.0, 0.0))
    }

    /// Every `(key, entry)` pair in deterministic order: letters, span, by_slot (`slot:{name}`),
    /// then by_family (`family:{family}|{kind}:{rows}`).
    pub fn iter_entries(&self) -> Vec<(String, &CalibrationEntry)> {
        let mut out = Vec::new();
        for (k, e) in &self.letters {
            out.push((k.clone(), e));
        }
        if let Some(e) = &self.span {
            out.push(("span".to_string(), e));
        }
        for (k, e) in &self.by_slot {
            out.push((format!("slot:{k}"), e));
        }
        for (k, e) in &self.by_family {
            out.push((format!("family:{k}"), e));
        }
        out
    }
}

/// The calibrated view of one decode.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibrated {
    pub probs: Vec<f64>,
    /// Row index of the winner.
    pub top: usize,
    /// `p_top - p_second`. The reported `score`. Never entropy.
    pub margin: f64,
    /// Row indices in the split-conformal set, ascending. Can be empty when no row clears
    /// `conformal_quantile`.
    pub set: Vec<usize>,
}

/// The row index of the largest probability; the first index wins a tie.
fn argmax(probs: &[f64]) -> usize {
    let mut top = 0usize;
    for (i, p) in probs.iter().enumerate() {
        if *p > probs[top] {
            top = i;
        }
    }
    top
}

/// Clamp a probability strictly inside `(0, 1)` before taking log-odds.
fn log_odds(p: f64) -> f64 {
    let clamped = p.clamp(1e-12, 1.0 - 1e-12);
    (clamped / (1.0 - clamped)).ln()
}

/// Replace the top-class probability with `q_top` and scale the remaining classes proportionally
/// so the vector still sums to 1.
fn rescale_with_top_prob(probs: &[f64], top: usize, q_top: f64) -> Vec<f64> {
    let k = probs.len();
    if k == 1 {
        return vec![1.0];
    }
    let q_top = q_top.clamp(0.0, 1.0);
    let rem_target = 1.0 - q_top;
    let rem_orig: f64 = probs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != top)
        .map(|(_, p)| *p)
        .sum();
    let mut out = vec![0.0; k];
    out[top] = q_top;
    if rem_orig > 0.0 {
        let scale = rem_target / rem_orig;
        for (i, &p) in probs.iter().enumerate() {
            if i != top {
                out[i] = p * scale;
            }
        }
    } else {
        let uniform = rem_target / (k - 1) as f64;
        for (i, slot) in out.iter_mut().enumerate() {
            if i != top {
                *slot = uniform;
            }
        }
    }
    out
}

/// Apply the entry's post-hoc calibrator to the temperature-scaled softmax. `Temperature` is the
/// identity; `Platt` and `IsotonicPava` evaluate through `ojas-calibrate`, the one owner of
/// those maps, so the fit and the runtime cannot drift apart.
fn apply_calibrator(
    slot: &str,
    calibrator: &Calibrator,
    scaled: &[f64],
    base_probs: Vec<f64>,
) -> Result<Vec<f64>, BackendError> {
    let refuse = |what: &str, e: ojas_core::OjasError| BackendError::DecodeFailed {
        detail: format!("slot `{slot}`: {what} calibrator refused: {e}"),
    };
    match calibrator {
        Calibrator::Temperature => Ok(base_probs),
        Calibrator::Platt { slope, intercept } => {
            let platt = PlattScaler::new(*slope, *intercept).map_err(|e| refuse("platt", e))?;
            if base_probs.len() == 2 {
                let p0 = platt
                    .calibrate_logit(scaled[0] - scaled[1])
                    .map_err(|e| refuse("platt", e))?;
                Ok(vec![p0, 1.0 - p0])
            } else {
                let top = argmax(&base_probs);
                let q_top = platt
                    .calibrate_logit(log_odds(base_probs[top]))
                    .map_err(|e| refuse("platt", e))?;
                Ok(rescale_with_top_prob(&base_probs, top, q_top))
            }
        }
        Calibrator::IsotonicPava { knots } => {
            let (xs, ys): (Vec<f64>, Vec<f64>) = knots.iter().copied().unzip();
            let iso = IsotonicCalibrator::new(xs, ys).map_err(|e| refuse("isotonic_pava", e))?;
            let top = argmax(&base_probs);
            let q_top = iso
                .calibrate_score(base_probs[top])
                .map_err(|e| refuse("isotonic_pava", e))?;
            Ok(rescale_with_top_prob(&base_probs, top, q_top))
        }
    }
}

/// The conformal set, ascending. `Split` and `Weighted` take every row at or above
/// `conformal_quantile` and can be empty, which abstains (an empty set is not widened to `top`).
/// `Adaptive` (APS) takes rows in descending probability until their mass reaches
/// `aps_quantile`; its first row is `top`.
fn conformal_set(probs: &[f64], entry: &CalibrationEntry) -> Vec<usize> {
    match &entry.conformal_mode {
        ConformalMode::Split | ConformalMode::Weighted { .. } => probs
            .iter()
            .enumerate()
            .filter(|(_, p)| **p >= entry.conformal_quantile)
            .map(|(i, _)| i)
            .collect(),
        ConformalMode::Adaptive { aps_quantile } => {
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]).then_with(|| a.cmp(b)));
            let mut acc = 0.0;
            let mut picked = Vec::new();
            for i in order {
                picked.push(i);
                acc += probs[i];
                if acc >= *aps_quantile {
                    break;
                }
            }
            picked.sort_unstable();
            picked
        }
    }
}

/// Temperature-scale, softmax, apply the entry's post-hoc calibrator, and read off the margin and
/// the conformal set.
pub fn calibrate(
    slot: &str,
    logits: &[f32],
    entry: &CalibrationEntry,
) -> Result<Calibrated, BackendError> {
    if logits.is_empty() {
        return Err(BackendError::LogitShapeMismatch {
            slot: slot.to_string(),
            expected: 1,
            actual: 0,
        });
    }
    let scaled: Vec<f64> = logits
        .iter()
        .map(|v| *v as f64 / entry.temperature)
        .collect();
    // Stabilised softmax. `scaled` is non-empty and every element is finite (the backend's logits
    // were checked and the temperature is > 0), so the fold has a maximum.
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if !(sum.is_finite() && sum > 0.0) {
        return Err(BackendError::DecodeFailed {
            detail: format!(
                "slot `{slot}`: softmax denominator is {sum}, so no calibrated probability exists"
            ),
        });
    }
    let base_probs: Vec<f64> = exps.iter().map(|e| e / sum).collect();
    let probs = apply_calibrator(slot, &entry.calibrator, &scaled, base_probs)?;

    let mut top = 0usize;
    for (i, p) in probs.iter().enumerate() {
        if *p > probs[top] {
            top = i;
        }
    }
    let second = probs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != top)
        .map(|(_, p)| *p)
        .fold(0.0f64, f64::max);
    let margin = probs[top] - second;

    let set = conformal_set(&probs, entry);

    Ok(Calibrated {
        probs,
        top,
        margin,
        set,
    })
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Temperature-scale and decode cumulative CORAL-style ordinal probabilities for a `score` slot.
///
/// The `logits` slice has `K + 1` rows: `K >= 2` ordered bin logits (`0..K`) representing
/// cumulative survival `P(y >= j)` for `j = 0..K`, plus the reserved `noul` logit at index `K`.
/// Cumulative survival probabilities are projected to be monotone non-increasing (`q[j] =
/// min(q[j-1], sigmoid(s[j]))`), differenced into bin masses `p_raw[j] = q[j] - q[j+1]` (with
/// `q[K] = 0`), paired with `p_raw[K] = sigmoid(s[K])` for `noul`, and normalized to sum to 1.
pub fn calibrate_coral(
    slot: &str,
    logits: &[f32],
    entry: &CalibrationEntry,
) -> Result<Calibrated, BackendError> {
    let min_rows = MIN_BINS as usize + RESERVED_NOUL_ROWS;
    if logits.len() < min_rows {
        return Err(BackendError::LogitShapeMismatch {
            slot: slot.to_string(),
            expected: min_rows,
            actual: logits.len(),
        });
    }
    let noul_row = logits.len() - RESERVED_NOUL_ROWS;
    let scaled: Vec<f64> = logits
        .iter()
        .map(|v| *v as f64 / entry.temperature)
        .collect();

    // Monotone non-increasing cumulative survival probabilities q[0..noul_row].
    let mut q = Vec::with_capacity(noul_row);
    let mut running = sigmoid(scaled[0]);
    q.push(running);
    for &s in &scaled[1..noul_row] {
        running = running.min(sigmoid(s));
        q.push(running);
    }

    let mut p_raw = Vec::with_capacity(logits.len());
    for j in 0..(noul_row - 1) {
        p_raw.push((q[j] - q[j + 1]).max(0.0));
    }
    p_raw.push(q[noul_row - 1].max(0.0));
    p_raw.push(sigmoid(scaled[noul_row]));

    let sum: f64 = p_raw.iter().sum();
    if !(sum.is_finite() && sum > 0.0) {
        return Err(BackendError::DecodeFailed {
            detail: format!(
                "slot `{slot}`: CORAL denominator is {sum}, so no calibrated probability exists"
            ),
        });
    }
    let probs: Vec<f64> = p_raw.iter().map(|p| p / sum).collect();

    let mut top = 0usize;
    for (i, p) in probs.iter().enumerate() {
        if *p > probs[top] {
            top = i;
        }
    }
    let second = probs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != top)
        .map(|(_, p)| *p)
        .fold(0.0f64, f64::max);
    let margin = probs[top] - second;

    let mut set: Vec<usize> = probs
        .iter()
        .enumerate()
        .filter(|(_, p)| **p >= entry.conformal_quantile)
        .map(|(i, _)| i)
        .collect();
    if !set.contains(&top) {
        set.push(top);
        set.sort_unstable();
    }

    Ok(Calibrated {
        probs,
        top,
        margin,
        set,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(temperature: f64) -> CalibrationEntry {
        CalibrationEntry::new(temperature, 0.2, 0.1)
    }

    #[test]
    fn role_fit_and_seniority_do_not_share_an_entry() {
        let shared = entry(9.0);
        let table = CalibrationTable::new("job")
            .with_letters(SlotKind::Choice, 6, shared.clone())
            .with_slot("role_fit", entry(1.5))
            .with_slot("seniority", entry(0.7));
        let role = table.lookup_named_slot("role_fit", 6).unwrap();
        let seniority = table.lookup_named_slot("seniority", 6).unwrap();
        assert_ne!(role.temperature, seniority.temperature);
        assert_ne!(role.temperature, shared.temperature);
        assert!(table.lookup_named_slot("sponsorship", 5).is_err());
        let via_lookup = table.lookup(None, "role_fit", SlotKind::Choice, 6).unwrap();
        assert_eq!(via_lookup.temperature, 1.5);
        let reference = serde_json::to_value(CalibrationTable::reference()).unwrap();
        assert!(
            reference.get("by_slot").is_none(),
            "an empty slot map must not change the reference table's bytes"
        );
        assert!(
            reference.get("by_family").is_none(),
            "an empty family map must not change the reference table's bytes"
        );
    }

    #[test]
    fn by_family_takes_precedence_over_letters_and_isolates_same_shape_families() {
        let generic = entry(5.0);
        let table = CalibrationTable::new("multi-family")
            .with_letters(SlotKind::Choice, 16, generic)
            .with_family_letters("family.alpha", SlotKind::Choice, 16, entry(1.2))
            .with_family_letters("family.beta", SlotKind::Choice, 16, entry(2.8));

        assert_eq!(
            table
                .lookup(Some("family.alpha"), "ans", SlotKind::Choice, 16)
                .unwrap()
                .temperature,
            1.2
        );
        assert_eq!(
            table
                .lookup(Some("family.beta"), "ans", SlotKind::Choice, 16)
                .unwrap()
                .temperature,
            2.8
        );
        // Unknown family falls back to generic letters entry.
        assert_eq!(
            table
                .lookup(Some("family.other"), "ans", SlotKind::Choice, 16)
                .unwrap()
                .temperature,
            5.0
        );
        // Without a generic letters entry, an uncalibrated family refuses.
        let family_only = CalibrationTable::new("family-only").with_family_letters(
            "family.alpha",
            SlotKind::Choice,
            16,
            entry(1.2),
        );
        assert!(
            family_only
                .lookup(Some("family.beta"), "ans", SlotKind::Choice, 16)
                .is_err()
        );
    }

    #[test]
    fn noul_margin_accepts_abstain_all_sentinel_and_rejects_invalid_values() {
        let ok = CalibrationEntry::new(1.0, 0.5, 2.0);
        let table =
            CalibrationTable::new("abstain-all").with_letters(SlotKind::Choice, 5, ok.clone());
        assert!(table.validate().is_ok());

        for bad_margin in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad = CalibrationEntry {
                noul_margin: bad_margin,
                ..ok.clone()
            };
            let t = CalibrationTable::new("bad").with_letters(SlotKind::Choice, 5, bad);
            assert!(
                t.validate().is_err(),
                "accepted bad noul_margin {bad_margin}"
            );
        }
    }

    #[test]
    fn calibrate_coral_decodes_cumulative_ordinal_probabilities() {
        let e = CalibrationEntry::new(1.0, 0.25, 0.05);
        // 5 bins + noul: strongly predicts bin 3 (index 2: y >= 0, 1, 2 true; y >= 3, 4 false; noul false).
        let cal = calibrate_coral("severity", &[6.0, 5.0, 4.0, -5.0, -6.0, -6.0], &e).unwrap();
        assert_eq!(cal.top, 2);
        assert!(cal.probs[2] > 0.95, "probs {:?}", cal.probs);
        assert!((cal.probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(cal.set, vec![2]);

        // Uncertain between bin 2 (index 1) and bin 3 (index 2).
        let unc = calibrate_coral("severity", &[6.0, 5.0, 0.0, -5.0, -6.0, -6.0], &e).unwrap();
        assert!(
            unc.probs[1] > 0.45 && unc.probs[2] > 0.45,
            "{:?}",
            unc.probs
        );
        assert_eq!(unc.set, vec![1, 2]);

        // Abstain (noul_row = 5) wins when noul logit is high and cumulative logits are negative.
        let noul = calibrate_coral("severity", &[-6.0, -6.0, -6.0, -6.0, -6.0, 6.0], &e).unwrap();
        assert_eq!(noul.top, 5);
        assert!(noul.probs[5] > 0.99, "{:?}", noul.probs);
    }

    #[test]
    fn conformal_set_is_empty_when_no_row_clears_quantile() {
        let entry = CalibrationEntry::new(1.0, 0.9, 0.05);
        let cal = calibrate("verdict", &[0.5, 0.2, 0.0], &entry).unwrap();
        assert_eq!(cal.top, 0);
        assert!(cal.probs[cal.top] < entry.conformal_quantile);
        assert!(
            cal.set.is_empty(),
            "no row cleared conformal_quantile, so set must be empty: {:?}",
            cal.set
        );
    }

    #[test]
    fn conformal_set_contains_rows_clearing_quantile_in_ascending_order() {
        let entry = CalibrationEntry::new(1.0, 0.3, 0.05);
        let cal = calibrate("verdict", &[0.0, 1.0, 1.2], &entry).unwrap();
        assert_eq!(cal.top, 2);
        assert_eq!(cal.set, vec![1, 2]);
    }

    #[test]
    fn legacy_json_deserializes_with_defaults_and_preserves_canonical_bytes() {
        let legacy = r#"{"name":"legacy","letters":{"choice:3":{"temperature":1.25,"conformal_quantile":0.15,"noul_margin":0.05}},"span":null}"#;
        let table: CalibrationTable = serde_json::from_str(legacy).unwrap();
        table.validate().unwrap();
        let e = table.lookup(None, "s", SlotKind::Choice, 3).unwrap();
        assert_eq!(e.calibrator, Calibrator::Temperature);
        assert_eq!(e.conformal_mode, ConformalMode::Split);
        assert_eq!(e.t_low, None);
        assert_eq!(e.t_high, None);
        assert!(e.class_thresholds.is_empty());
        // Re-serializing omits all default extended fields so SHA-256 hashes stay identical.
        let bytes = serde_json::to_vec(&table).unwrap();
        assert_eq!(std::str::from_utf8(&bytes).unwrap(), legacy);
        let back: CalibrationTable = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(back.hash(), table.hash());
    }

    #[test]
    fn float_roundtrip_and_hash_stability_across_all_calibrator_modes() {
        let mut class_thresholds = BTreeMap::new();
        class_thresholds.insert("0".to_string(), 0.8765432109876543);
        class_thresholds.insert("approve".to_string(), 0.7234567890123456);

        let platt = CalibrationEntry {
            conformal_quantile: 0.12345678901234568,
            noul_margin: 0.05,
            calibrator: Calibrator::Platt {
                slope: 1.3718281828459045,
                intercept: -0.2718281828459045,
            },
            t_low: Some(0.25),
            t_high: Some(0.75),
            class_thresholds: class_thresholds.clone(),
            conformal_mode: ConformalMode::Weighted {
                ess: 412.5,
                max_weight: 2.75,
            },
            ..CalibrationEntry::default()
        };
        let pava = CalibrationEntry {
            conformal_quantile: 0.1,
            noul_margin: 0.02,
            calibrator: Calibrator::IsotonicPava {
                knots: vec![(0.4, 0.35), (0.7, 0.68), (1.0, 0.94)],
            },
            t_low: Some(0.3),
            t_high: Some(0.8),
            class_thresholds,
            conformal_mode: ConformalMode::Adaptive { aps_quantile: 0.92 },
            ..CalibrationEntry::default()
        };
        let table = CalibrationTable::new("unified-v2")
            .with_letters(SlotKind::Choice, 3, entry(1.2))
            .with_letters(SlotKind::Choice, 5, platt)
            .with_slot("security_triage", pava);
        table.validate().unwrap();
        let bytes = serde_json::to_vec(&table).unwrap();
        let back: CalibrationTable = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(back, table);
        assert_eq!(back.hash(), table.hash());
    }

    /// PR #49's band test, read through PR #50's rule (the one the train serves): every `p_cal`
    /// below `t_high` abstains, the low band included. #49's `Reject` band answered there.
    #[test]
    fn dual_threshold_and_per_class_abstention_for_temperature_platt_and_pava() {
        let abstains = |e: &CalibrationEntry, c: &Calibrated| {
            e.should_abstain(c.probs[c.top], c.margin, None, c.top)
        };
        let temp_entry =
            CalibrationEntry::new(1.0, 0.2, 0.0).with_dual_thresholds(Some(0.35), Some(0.80));
        let hi = calibrate("s", &[4.0, 0.0, 0.0], &temp_entry).unwrap();
        assert_eq!(
            temp_entry.classify_band(hi.probs[hi.top]),
            ConfidenceBand::High
        );
        assert!(!abstains(&temp_entry, &hi));
        let mid = calibrate("s", &[1.0, 0.0, 0.0], &temp_entry).unwrap();
        assert!(mid.probs[mid.top] > 0.35 && mid.probs[mid.top] < 0.80);
        assert_eq!(
            temp_entry.classify_band(mid.probs[mid.top]),
            ConfidenceBand::Uncertain
        );
        assert!(abstains(&temp_entry, &mid));
        // Uniform over 4 rows (0.25 < t_low): the low band abstains too.
        let lo = calibrate("s", &[0.0, 0.0, 0.0, 0.0], &temp_entry).unwrap();
        assert_eq!(
            temp_entry.classify_band(lo.probs[lo.top]),
            ConfidenceBand::Low
        );
        assert!(abstains(&temp_entry, &lo));

        let platt_entry = CalibrationEntry {
            calibrator: Calibrator::Platt {
                slope: 1.5,
                intercept: -0.5,
            },
            ..CalibrationEntry::default()
        }
        .with_dual_thresholds(Some(0.3), Some(0.85));
        let p_mid = calibrate("s", &[1.0, 0.0, 0.0], &platt_entry).unwrap();
        assert!(abstains(&platt_entry, &p_mid));
        let p_hi = calibrate("s", &[5.0, 0.0, 0.0], &platt_entry).unwrap();
        assert!(!abstains(&platt_entry, &p_hi));

        let pava_entry = CalibrationEntry {
            calibrator: Calibrator::IsotonicPava {
                knots: vec![(0.6, 0.55), (0.85, 0.82), (1.0, 0.95)],
            },
            conformal_mode: ConformalMode::Adaptive { aps_quantile: 0.90 },
            ..CalibrationEntry::default()
        }
        .with_class_threshold("0", 0.90);
        // Raw p_top ~0.69 interpolates to ~0.65 on the knots: under the class threshold.
        let iso_mid = calibrate("s", &[1.5, 0.0, 0.0], &pava_entry).unwrap();
        assert_eq!(iso_mid.top, 0);
        assert!(abstains(&pava_entry, &iso_mid), "{:?}", iso_mid.probs);
        assert!(iso_mid.set.contains(&iso_mid.top));
        // Raw p_top ~0.987 interpolates to ~0.94: at or over the class threshold.
        let iso_hi = calibrate("s", &[5.0, 0.0, 0.0], &pava_entry).unwrap();
        assert!(!abstains(&pava_entry, &iso_hi), "{:?}", iso_hi.probs);
        assert!(iso_hi.set.contains(&iso_hi.top));
    }

    /// The runtime evaluates Platt and isotonic entries through `ojas-calibrate`, so a fitted
    /// `IsotonicCalibrator`'s knots read back to the same calibrated top probability.
    #[test]
    fn isotonic_entry_reads_through_ojas_calibrate_interpolation() {
        let knots = vec![(0.6, 0.55), (0.85, 0.82), (1.0, 0.95)];
        let entry = CalibrationEntry {
            calibrator: Calibrator::IsotonicPava {
                knots: knots.clone(),
            },
            ..CalibrationEntry::default()
        };
        let logits = [1.5f32, 0.0, 0.0];
        let raw = calibrate("s", &logits, &CalibrationEntry::default()).unwrap();
        let cal = calibrate("s", &logits, &entry).unwrap();
        let (xs, ys): (Vec<f64>, Vec<f64>) = knots.into_iter().unzip();
        let want = IsotonicCalibrator::new(xs, ys)
            .unwrap()
            .calibrate_score(raw.probs[raw.top])
            .unwrap();
        assert_eq!(cal.probs[cal.top].to_bits(), want.to_bits());
        assert!((cal.probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    /// #39's rule survives the shift-aware modes: a weighted cutoff no row clears is an empty set,
    /// not a set widened to `top`.
    #[test]
    fn weighted_conformal_set_can_be_empty_and_adaptive_set_never_is() {
        let weighted = CalibrationEntry {
            conformal_quantile: 0.9,
            conformal_mode: ConformalMode::Weighted {
                ess: 10.0,
                max_weight: 2.0,
            },
            ..CalibrationEntry::default()
        };
        let cal = calibrate("verdict", &[0.5, 0.2, 0.0], &weighted).unwrap();
        assert!(cal.set.is_empty(), "{:?}", cal.set);
        let adaptive = CalibrationEntry {
            conformal_quantile: 0.9,
            conformal_mode: ConformalMode::Adaptive { aps_quantile: 0.5 },
            ..CalibrationEntry::default()
        };
        let cal = calibrate("verdict", &[0.5, 0.2, 0.0], &adaptive).unwrap();
        assert!(cal.set.contains(&cal.top), "{:?}", cal.set);
    }

    #[test]
    fn validation_refuses_bad_extended_entries() {
        let bad_cases = [
            CalibrationEntry::default().with_dual_thresholds(Some(0.8), Some(0.2)),
            CalibrationEntry::default().with_dual_thresholds(Some(1.5), None),
            CalibrationEntry {
                calibrator: Calibrator::Platt {
                    slope: -1.0,
                    intercept: 0.0,
                },
                ..CalibrationEntry::default()
            },
            CalibrationEntry {
                calibrator: Calibrator::IsotonicPava { knots: vec![] },
                ..CalibrationEntry::default()
            },
            CalibrationEntry {
                calibrator: Calibrator::IsotonicPava {
                    knots: vec![(0.5, 0.8), (0.9, 0.4)],
                },
                ..CalibrationEntry::default()
            },
            CalibrationEntry {
                conformal_mode: ConformalMode::Weighted {
                    ess: 0.0,
                    max_weight: 1.0,
                },
                ..CalibrationEntry::default()
            },
            CalibrationEntry {
                conformal_mode: ConformalMode::Adaptive { aps_quantile: 1.5 },
                ..CalibrationEntry::default()
            },
            CalibrationEntry::default().with_class_threshold("", 0.5),
        ];
        for (i, bad) in bad_cases.iter().enumerate() {
            assert!(
                bad.validate("test").is_err(),
                "case {i} should fail validation"
            );
        }
        // #50 admits one-sided dual thresholds (#49 required both or neither).
        assert!(
            CalibrationEntry::default()
                .with_dual_thresholds(None, Some(0.7))
                .validate("test")
                .is_ok()
        );
    }
}
