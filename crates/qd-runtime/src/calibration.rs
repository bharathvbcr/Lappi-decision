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

use ojas_calibrate::{
    Calibrator, DecisionOutcome, DualThresholdPolicy, IsotonicCalibrator, PlattScaler,
    TemperatureScaler, adjust_prior_prob,
};
use serde::{Deserialize, Serialize};

use crate::refusal::{BackendError, Refusal};
use crate::schema::{MAX_BINS, MAX_OPTIONS, MIN_BINS, MIN_OPTIONS, RESERVED_NOUL_ROWS, SlotKind};

/// Post-hoc calibrator configuration persisted inside [`CalibrationEntry`].
///
/// Delegates parameter validation and probability mapping directly to `ojas-calibrate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CalibratorSpec {
    /// Temperature scaling (`logits / temperature`), backed by `ojas_calibrate::TemperatureScaler`.
    Temperature { temperature: f64 },
    /// Binary Platt logistic scaling (`sigmoid(slope * z + intercept)`), backed by
    /// `ojas_calibrate::PlattScaler`.
    Platt { slope: f64, intercept: f64 },
    /// Non-parametric monotonic isotonic calibration, backed by
    /// `ojas_calibrate::IsotonicCalibrator`.
    Isotonic {
        x_knots: Vec<f64>,
        y_knots: Vec<f64>,
    },
}

impl CalibratorSpec {
    /// Wrap a fitted [`TemperatureScaler`].
    pub fn from_temperature(scaler: &TemperatureScaler) -> Self {
        Self::Temperature {
            temperature: scaler.temperature(),
        }
    }

    /// Wrap a fitted [`PlattScaler`].
    pub fn from_platt(scaler: &PlattScaler) -> Self {
        Self::Platt {
            slope: scaler.slope(),
            intercept: scaler.intercept(),
        }
    }

    /// Wrap a fitted [`IsotonicCalibrator`].
    pub fn from_isotonic(cal: &IsotonicCalibrator) -> Self {
        Self::Isotonic {
            x_knots: cal.x_knots().to_vec(),
            y_knots: cal.y_knots().to_vec(),
        }
    }

    /// Validate and convert into `ojas_calibrate::Calibrator` without duplicating math or checks.
    pub fn to_ojas(&self) -> Result<Calibrator, String> {
        match self {
            CalibratorSpec::Temperature { temperature } => TemperatureScaler::new(*temperature)
                .map(Calibrator::Temperature)
                .map_err(|e| format!("invalid temperature calibrator: {e}")),
            CalibratorSpec::Platt { slope, intercept } => PlattScaler::new(*slope, *intercept)
                .map(Calibrator::Platt)
                .map_err(|e| format!("invalid platt calibrator: {e}")),
            CalibratorSpec::Isotonic { x_knots, y_knots } => {
                IsotonicCalibrator::new(x_knots.clone(), y_knots.clone())
                    .map(Calibrator::Isotonic)
                    .map_err(|e| format!("invalid isotonic calibrator: {e}"))
            }
        }
    }
}

/// Dual-threshold selective classification bounds persisted inside [`CalibrationEntry`].
///
/// Delegates validation and decision logic directly to `ojas_calibrate::DualThresholdPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DualThresholdSpec {
    pub t_low: f64,
    pub t_high: f64,
}

impl DualThresholdSpec {
    /// Wrap a validated [`DualThresholdPolicy`].
    pub fn from_ojas(policy: &DualThresholdPolicy) -> Self {
        Self {
            t_low: policy.t_low(),
            t_high: policy.t_high(),
        }
    }

    /// Validate and convert into `ojas_calibrate::DualThresholdPolicy`.
    pub fn to_ojas(&self) -> Result<DualThresholdPolicy, String> {
        DualThresholdPolicy::new(self.t_low, self.t_high)
            .map_err(|e| format!("invalid dual_threshold policy: {e}"))
    }
}

/// Class-prior shift metadata for Bayes prior-odds reweighting via
/// `ojas_calibrate::adjust_prior_prob`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PriorShiftSpec {
    /// Positive base rate in the source (calibration/validation) distribution, strictly in `(0, 1)`.
    pub source_prior: f64,
    /// Positive base rate in the target (serving/deployment) distribution, strictly in `(0, 1)`.
    pub target_prior: f64,
}

impl PriorShiftSpec {
    /// Validate through `ojas_calibrate::adjust_prior_prob` so prior bounds match `ojas-calibrate`.
    pub fn validate(&self) -> Result<(), String> {
        adjust_prior_prob(0.5, self.source_prior, self.target_prior)
            .map(|_| ())
            .map_err(|e| format!("invalid prior_shift metadata: {e}"))
    }
}

/// Likelihood-ratio covariate-shift-weighted conformal quantile metadata persisted in
/// [`CalibrationTable`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedConformalMetadata {
    /// Miscoverage level `alpha` in `(0, 1)`.
    pub alpha: f64,
    /// Weighted nonconformity quantile `q_hat` in `[0, 1]`.
    pub nonconformity_quantile: f64,
    /// Probability cutoff `1 - q_hat` in `[0, 1]`.
    pub probability_cutoff: f64,
    /// Kish effective sample size `(sum w)^2 / sum(w^2)` over calibration weights.
    pub effective_sample_size: f64,
    /// Number of calibration points used to fit the weighted quantile.
    pub calibration_n: usize,
    /// Minimum calibration likelihood-ratio weight.
    pub min_weight: f64,
    /// Maximum calibration likelihood-ratio weight.
    pub max_weight: f64,
    /// Mean calibration likelihood-ratio weight.
    pub mean_weight: f64,
    /// Test-point likelihood-ratio weight included in the Tibshirani et al. (2019) denominator.
    pub test_weight: f64,
}

impl WeightedConformalMetadata {
    pub fn validate(&self) -> Result<(), String> {
        if !(self.alpha.is_finite() && self.alpha > 0.0 && self.alpha < 1.0) {
            return Err("weighted_conformal: alpha must be finite and in (0, 1)".to_string());
        }
        if !(self.nonconformity_quantile.is_finite()
            && (0.0..=1.0).contains(&self.nonconformity_quantile))
        {
            return Err(
                "weighted_conformal: nonconformity_quantile must be finite and in [0, 1]"
                    .to_string(),
            );
        }
        if !(self.probability_cutoff.is_finite() && (0.0..=1.0).contains(&self.probability_cutoff))
        {
            return Err(
                "weighted_conformal: probability_cutoff must be finite and in [0, 1]".to_string(),
            );
        }
        if self.calibration_n == 0 {
            return Err("weighted_conformal: calibration_n must be >= 1".to_string());
        }
        if !(self.effective_sample_size.is_finite() && self.effective_sample_size > 0.0) {
            return Err(
                "weighted_conformal: effective_sample_size must be finite and > 0".to_string(),
            );
        }
        for (name, val) in [
            ("min_weight", self.min_weight),
            ("max_weight", self.max_weight),
            ("mean_weight", self.mean_weight),
            ("test_weight", self.test_weight),
        ] {
            if !(val.is_finite() && val > 0.0) {
                return Err(format!("weighted_conformal: {name} must be finite and > 0"));
            }
        }
        if self.min_weight > self.max_weight {
            return Err("weighted_conformal: min_weight must be <= max_weight".to_string());
        }
        Ok(())
    }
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
    /// Optional post-hoc calibrator (`Temperature`, `Platt`, or `Isotonic`) backed by
    /// `ojas-calibrate`. Omitted when absent so legacy `CalibrationTable` hashes are byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrator: Option<CalibratorSpec>,
    /// Optional dual-threshold abstention policy `(t_low, t_high)` backed by
    /// `ojas_calibrate::DualThresholdPolicy`. Omitted when absent for legacy hash compatibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dual_threshold: Option<DualThresholdSpec>,
    /// Optional source/target class-prior shift metadata backed by
    /// `ojas_calibrate::adjust_prior_prob`. Omitted when absent for legacy hash compatibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_shift: Option<PriorShiftSpec>,
}

impl CalibrationEntry {
    /// Construct a legacy temperature-only entry with no optional post-hoc extensions.
    pub fn new(temperature: f64, conformal_quantile: f64, noul_margin: f64) -> Self {
        Self {
            temperature,
            conformal_quantile,
            noul_margin,
            calibrator: None,
            dual_threshold: None,
            prior_shift: None,
        }
    }

    /// Attach a post-hoc calibrator specification.
    pub fn with_calibrator(mut self, calibrator: CalibratorSpec) -> Self {
        self.calibrator = Some(calibrator);
        self
    }

    /// Attach a dual-threshold selective classification policy.
    pub fn with_dual_threshold(mut self, dual_threshold: DualThresholdSpec) -> Self {
        self.dual_threshold = Some(dual_threshold);
        self
    }

    /// Attach source/target class-prior shift metadata.
    pub fn with_prior_shift(mut self, prior_shift: PriorShiftSpec) -> Self {
        self.prior_shift = Some(prior_shift);
        self
    }

    /// True if this entry uses any non-legacy post-hoc calibration, prior shift, or dual-threshold
    /// policy that depends on canonical option ordering.
    pub fn has_shift_or_posthoc(&self) -> bool {
        self.calibrator.is_some() || self.dual_threshold.is_some() || self.prior_shift.is_some()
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
        if let Some(cal) = &self.calibrator {
            cal.to_ojas().map_err(|e| format!("{key}: {e}"))?;
        }
        if let Some(dt) = &self.dual_threshold {
            dt.to_ojas().map_err(|e| format!("{key}: {e}"))?;
        }
        if let Some(ps) = &self.prior_shift {
            ps.validate().map_err(|e| format!("{key}: {e}"))?;
        }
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
    /// Optional likelihood-ratio covariate-shift-weighted conformal metadata. Omitted from
    /// serialization and hash when absent so existing tables retain byte-identical hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    weighted_conformal: Option<WeightedConformalMetadata>,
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
            weighted_conformal: None,
        }
    }

    /// Attach fitted likelihood-ratio covariate-shift-weighted conformal metadata.
    pub fn with_weighted_conformal(mut self, metadata: WeightedConformalMetadata) -> Self {
        self.weighted_conformal = Some(metadata);
        self
    }

    /// The fitted weighted conformal metadata, if this table carries it.
    pub fn weighted_conformal(&self) -> Option<&WeightedConformalMetadata> {
        self.weighted_conformal.as_ref()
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
        if let Some(wc) = &self.weighted_conformal {
            wc.validate()?;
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
            let entry = CalibrationEntry::new(
                1.0,
                // A set that would otherwise admit every row on a flat distribution is not a set;
                // scaling the quantile with the row count keeps it informative at every k.
                0.5 / rows as f64,
                0.02,
            );
            table = table
                .with_letters(SlotKind::Choice, rows, entry.clone())
                .with_letters(SlotKind::Score, rows, entry);
        }
        table.with_span(CalibrationEntry::new(1.0, 0.0, 0.0))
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
    /// Optional selective classification outcome from `ojas_calibrate::DualThresholdPolicy` when
    /// `CalibrationEntry::dual_threshold` is configured.
    pub decision: Option<DecisionOutcome>,
}

fn require_finite_probs(slot: &str, probs: &[f64]) -> Result<(), BackendError> {
    for (i, &p) in probs.iter().enumerate() {
        if !(p.is_finite() && (0.0..=1.0).contains(&p)) {
            return Err(BackendError::DecodeFailed {
                detail: format!("slot `{slot}`: calibrated probability[{i}] is invalid ({p})"),
            });
        }
    }
    Ok(())
}

fn apply_prior_shift(
    slot: &str,
    probs: &mut [f64],
    prior_shift: &PriorShiftSpec,
) -> Result<(), BackendError> {
    if probs.len() < 2 {
        return Ok(());
    }
    let has_noul = probs.len() >= 3;
    let noul_row = probs.len() - RESERVED_NOUL_ROWS;
    if has_noul {
        let mut raw_top = 0usize;
        for (i, p) in probs.iter().enumerate() {
            if *p > probs[raw_top] {
                raw_top = i;
            }
        }
        if raw_top == noul_row {
            return Ok(());
        }
    }
    let active_len = if has_noul { noul_row } else { probs.len() };
    let active_sum: f64 = probs[..active_len].iter().sum();
    if !(active_sum.is_finite() && active_sum > 0.0) {
        return Err(BackendError::DecodeFailed {
            detail: format!("slot `{slot}`: non-noul probability sum is {active_sum}"),
        });
    }
    let p0_cond = (probs[0] / active_sum).clamp(0.0, 1.0);
    let p0_shifted = adjust_prior_prob(p0_cond, prior_shift.source_prior, prior_shift.target_prior)
        .map_err(|e| BackendError::DecodeFailed {
            detail: format!("slot `{slot}`: adjust_prior_prob failed: {e}"),
        })?;
    if active_len == 2 {
        probs[0] = p0_shifted;
        probs[1] = (1.0 - p0_shifted).clamp(0.0, 1.0);
        if has_noul {
            probs[noul_row] = 0.0;
        }
    } else {
        let rest_sum: f64 = probs[1..active_len].iter().sum();
        let target_rest = (1.0 - p0_shifted).clamp(0.0, 1.0);
        probs[0] = p0_shifted;
        if rest_sum > 0.0 {
            for p in &mut probs[1..active_len] {
                *p = (*p / rest_sum) * target_rest;
            }
        } else {
            let uniform = target_rest / (active_len - 1) as f64;
            for p in &mut probs[1..active_len] {
                *p = uniform;
            }
        }
        if has_noul {
            probs[noul_row] = 0.0;
        }
    }
    Ok(())
}

fn evaluate_dual_threshold(
    slot: &str,
    probs: &[f64],
    top: &mut usize,
    dual_threshold: &DualThresholdSpec,
) -> Result<DecisionOutcome, BackendError> {
    let policy = dual_threshold
        .to_ojas()
        .map_err(|detail| BackendError::DecodeFailed {
            detail: format!("slot `{slot}`: {detail}"),
        })?;
    let has_noul = probs.len() >= 3;
    let noul_row = probs.len() - RESERVED_NOUL_ROWS;
    if has_noul && *top == noul_row {
        return Ok(DecisionOutcome::Abstain);
    }
    let active_len = if has_noul { noul_row } else { probs.len() };
    if active_len == 2 {
        let denom = probs[0] + probs[1];
        let p_pos = if denom > 0.0 {
            (probs[0] / denom).clamp(0.0, 1.0)
        } else {
            return Err(BackendError::DecodeFailed {
                detail: format!("slot `{slot}`: binary probability denominator is {denom}"),
            });
        };
        let outcome = policy
            .decide(p_pos)
            .map_err(|e| BackendError::DecodeFailed {
                detail: format!("slot `{slot}`: DualThresholdPolicy::decide failed: {e}"),
            })?;
        match outcome {
            DecisionOutcome::Positive => *top = 0,
            DecisionOutcome::Negative => *top = 1,
            DecisionOutcome::Abstain => {}
        }
        Ok(outcome)
    } else {
        policy
            .decide(probs[*top])
            .map_err(|e| BackendError::DecodeFailed {
                detail: format!("slot `{slot}`: DualThresholdPolicy::decide failed: {e}"),
            })
    }
}

/// Temperature-scale (or apply a configured `ojas-calibrate` Platt/isotonic calibrator, optional
/// Bayes prior-odds reweighting, and optional `DualThresholdPolicy`), and read off the margin and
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
    let eff_temperature = match &entry.calibrator {
        Some(CalibratorSpec::Temperature { temperature }) => {
            if !(temperature.is_finite() && *temperature > 0.0) {
                return Err(BackendError::DecodeFailed {
                    detail: format!("slot `{slot}`: invalid calibrator temperature {temperature}"),
                });
            }
            *temperature
        }
        _ => entry.temperature,
    };
    let scaled: Vec<f64> = logits.iter().map(|v| *v as f64 / eff_temperature).collect();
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
    let mut probs: Vec<f64> = exps.iter().map(|e| e / sum).collect();

    // Apply Platt or Isotonic post-hoc calibration through `ojas-calibrate` when configured.
    if let Some(cal_spec) = &entry.calibrator {
        let cal = cal_spec
            .to_ojas()
            .map_err(|detail| BackendError::DecodeFailed {
                detail: format!("slot `{slot}`: {detail}"),
            })?;
        match cal {
            Calibrator::Temperature(_) => {}
            Calibrator::Platt(platt) => {
                let has_noul = logits.len() >= 3;
                let noul_row = logits.len() - RESERVED_NOUL_ROWS;
                let noul_wins = has_noul && {
                    let mut raw_top = 0usize;
                    for (i, p) in probs.iter().enumerate() {
                        if *p > probs[raw_top] {
                            raw_top = i;
                        }
                    }
                    raw_top == noul_row
                };
                if !noul_wins {
                    let active_len = if has_noul { noul_row } else { logits.len() };
                    if active_len == 2 {
                        let z = logits[0] as f64 - logits[1] as f64;
                        let p0 =
                            platt
                                .calibrate_logit(z)
                                .map_err(|e| BackendError::DecodeFailed {
                                    detail: format!("slot `{slot}`: PlattScaler failed: {e}"),
                                })?;
                        probs[0] = p0;
                        probs[1] = (1.0 - p0).clamp(0.0, 1.0);
                        if has_noul {
                            probs[noul_row] = 0.0;
                        }
                    } else if active_len > 2 {
                        let mut raw = Vec::with_capacity(active_len);
                        for &z in &logits[..active_len] {
                            let p = platt.calibrate_logit(z as f64).map_err(|e| {
                                BackendError::DecodeFailed {
                                    detail: format!("slot `{slot}`: PlattScaler failed: {e}"),
                                }
                            })?;
                            raw.push(p);
                        }
                        let raw_sum: f64 = raw.iter().sum();
                        if !(raw_sum.is_finite() && raw_sum > 0.0) {
                            return Err(BackendError::DecodeFailed {
                                detail: format!("slot `{slot}`: Platt multiclass sum is {raw_sum}"),
                            });
                        }
                        for i in 0..active_len {
                            probs[i] = raw[i] / raw_sum;
                        }
                        if has_noul {
                            probs[noul_row] = 0.0;
                        }
                    }
                }
            }
            Calibrator::Isotonic(iso) => {
                let has_noul = logits.len() >= 3;
                let noul_row = logits.len() - RESERVED_NOUL_ROWS;
                let noul_wins = has_noul && {
                    let mut raw_top = 0usize;
                    for (i, p) in probs.iter().enumerate() {
                        if *p > probs[raw_top] {
                            raw_top = i;
                        }
                    }
                    raw_top == noul_row
                };
                if !noul_wins {
                    let active_len = if has_noul { noul_row } else { logits.len() };
                    if active_len == 2 {
                        let denom = probs[0] + probs[1];
                        if !(denom.is_finite() && denom > 0.0) {
                            return Err(BackendError::DecodeFailed {
                                detail: format!(
                                    "slot `{slot}`: isotonic binary denominator is {denom}"
                                ),
                            });
                        }
                        let p_raw = (probs[0] / denom).clamp(0.0, 1.0);
                        let p0 =
                            iso.calibrate_score(p_raw)
                                .map_err(|e| BackendError::DecodeFailed {
                                    detail: format!(
                                        "slot `{slot}`: IsotonicCalibrator failed: {e}"
                                    ),
                                })?;
                        probs[0] = p0;
                        probs[1] = (1.0 - p0).clamp(0.0, 1.0);
                        if has_noul {
                            probs[noul_row] = 0.0;
                        }
                    } else if active_len > 2 {
                        let mut raw = Vec::with_capacity(active_len);
                        for &p_in in &probs[..active_len] {
                            let p = iso.calibrate_score(p_in).map_err(|e| {
                                BackendError::DecodeFailed {
                                    detail: format!(
                                        "slot `{slot}`: IsotonicCalibrator failed: {e}"
                                    ),
                                }
                            })?;
                            raw.push(p);
                        }
                        let raw_sum: f64 = raw.iter().sum();
                        if !(raw_sum.is_finite() && raw_sum > 0.0) {
                            return Err(BackendError::DecodeFailed {
                                detail: format!(
                                    "slot `{slot}`: isotonic multiclass sum is {raw_sum}"
                                ),
                            });
                        }
                        for i in 0..active_len {
                            probs[i] = raw[i] / raw_sum;
                        }
                        if has_noul {
                            probs[noul_row] = 0.0;
                        }
                    }
                }
            }
        }
    }

    if let Some(ps) = &entry.prior_shift {
        apply_prior_shift(slot, &mut probs, ps)?;
    }

    require_finite_probs(slot, &probs)?;

    let mut top = 0usize;
    for (i, p) in probs.iter().enumerate() {
        if *p > probs[top] {
            top = i;
        }
    }
    let decision = match &entry.dual_threshold {
        Some(dt) => Some(evaluate_dual_threshold(slot, &probs, &mut top, dt)?),
        None => None,
    };

    let second = probs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != top)
        .map(|(_, p)| *p)
        .fold(0.0f64, f64::max);
    let margin = (probs[top] - second).max(0.0);

    let set: Vec<usize> = probs
        .iter()
        .enumerate()
        .filter(|(_, p)| **p >= entry.conformal_quantile)
        .map(|(i, _)| i)
        .collect();

    Ok(Calibrated {
        probs,
        top,
        margin,
        set,
        decision,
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
    let mut probs: Vec<f64> = p_raw.iter().map(|p| p / sum).collect();
    if let Some(ps) = &entry.prior_shift {
        apply_prior_shift(slot, &mut probs, ps)?;
    }
    require_finite_probs(slot, &probs)?;

    let mut top = 0usize;
    for (i, p) in probs.iter().enumerate() {
        if *p > probs[top] {
            top = i;
        }
    }
    let decision = match &entry.dual_threshold {
        Some(dt) => Some(evaluate_dual_threshold(slot, &probs, &mut top, dt)?),
        None => None,
    };
    let second = probs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != top)
        .map(|(_, p)| *p)
        .fold(0.0f64, f64::max);
    let margin = (probs[top] - second).max(0.0);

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
        decision,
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
}
