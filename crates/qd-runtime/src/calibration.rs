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
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::refusal::{BackendError, Refusal};
use crate::schema::{MAX_BINS, MAX_OPTIONS, MIN_BINS, MIN_OPTIONS, RESERVED_NOUL_ROWS, SlotKind};

/// One fitted entry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationEntry {
    /// Temperature for the scaling step. `1.0` means the logits were already calibrated.
    pub temperature: f64,
    /// The split-conformal quantile: rows at or above this calibrated probability enter the set.
    pub conformal_quantile: f64,
    /// Below this margin the answer abstains. This is the runtime half of the abstain rule; the
    /// other half is the permuted second pass.
    pub noul_margin: f64,
}

impl CalibrationEntry {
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
        Ok(())
    }
}

/// Schema version tag for [`CalibrationEntryV2`].
pub const CALIBRATION_ENTRY_V2_SCHEMA_VERSION: u32 = 2;

/// Dual-threshold abstention band `[t_low, t_high)` on calibrated top probability.
///
/// Requires `0.0 <= t_low <= t_high <= 1.0`. A probability `p` abstains (`noul`) iff
/// `t_low <= p < t_high`. When `t_low == t_high`, the abstention band is empty.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DualThresholdBand {
    pub t_low: f64,
    pub t_high: f64,
}

impl DualThresholdBand {
    pub fn validate(&self, label: &str) -> Result<(), String> {
        if !(self.t_low.is_finite() && (0.0..=1.0).contains(&self.t_low)) {
            return Err(format!("{label}: t_low must be finite and in [0, 1]"));
        }
        if !(self.t_high.is_finite() && (0.0..=1.0).contains(&self.t_high)) {
            return Err(format!("{label}: t_high must be finite and in [0, 1]"));
        }
        if self.t_low > self.t_high {
            return Err(format!(
                "{label}: t_low ({}) must be <= t_high ({})",
                self.t_low, self.t_high
            ));
        }
        Ok(())
    }

    /// True iff calibrated probability `prob` falls inside the abstention band `[t_low, t_high)`.
    pub fn contains(&self, prob: f64) -> bool {
        prob >= self.t_low && prob < self.t_high
    }
}

/// Version-tagged v2 calibration entry supporting dual thresholds (`t_low`, `t_high`) and
/// per-class threshold bands while remaining backward-compatible with v1 [`CalibrationEntry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationEntryV2 {
    /// Schema version tag; must be [`CALIBRATION_ENTRY_V2_SCHEMA_VERSION`] (`2`).
    pub schema_version: u32,
    /// Temperature for the scaling step. `1.0` means the logits were already calibrated.
    pub temperature: f64,
    /// The split-conformal quantile: rows at or above this calibrated probability enter the set.
    pub conformal_quantile: f64,
    /// Below this margin the answer abstains.
    pub noul_margin: f64,
    /// Optional global lower bound of the dual-threshold abstention band `[t_low, t_high)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_low: Option<f64>,
    /// Optional global upper bound of the dual-threshold abstention band `[t_low, t_high)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_high: Option<f64>,
    /// Optional per-class dual-threshold bands keyed by predicted class/option label.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_class_thresholds: BTreeMap<String, DualThresholdBand>,
}

impl CalibrationEntryV2 {
    /// Upgrade a legacy v1 [`CalibrationEntry`] into a v2 entry with no dual-threshold bands.
    pub fn from_v1(entry: CalibrationEntry) -> Self {
        Self {
            schema_version: CALIBRATION_ENTRY_V2_SCHEMA_VERSION,
            temperature: entry.temperature,
            conformal_quantile: entry.conformal_quantile,
            noul_margin: entry.noul_margin,
            t_low: None,
            t_high: None,
            per_class_thresholds: BTreeMap::new(),
        }
    }

    /// Project the v1 calibration fields (`temperature`, `conformal_quantile`, `noul_margin`).
    pub fn as_v1(&self) -> CalibrationEntry {
        CalibrationEntry {
            temperature: self.temperature,
            conformal_quantile: self.conformal_quantile,
            noul_margin: self.noul_margin,
        }
    }

    /// Validate schema version, base v1 parameters, global `(t_low, t_high)`, and per-class bands.
    pub fn validate(&self, key: &str) -> Result<(), String> {
        if self.schema_version != CALIBRATION_ENTRY_V2_SCHEMA_VERSION {
            return Err(format!(
                "{key}: unsupported CalibrationEntryV2 schema_version {} (expected {})",
                self.schema_version, CALIBRATION_ENTRY_V2_SCHEMA_VERSION
            ));
        }
        self.as_v1().validate(key)?;
        match (self.t_low, self.t_high) {
            (Some(t_low), Some(t_high)) => {
                DualThresholdBand { t_low, t_high }.validate(key)?;
            }
            (None, None) => {}
            _ => {
                return Err(format!(
                    "{key}: t_low and t_high must both be set or both omitted"
                ));
            }
        }
        for (class_label, band) in &self.per_class_thresholds {
            if class_label.trim().is_empty() {
                return Err(format!("{key}: per_class_thresholds key must be non-empty"));
            }
            band.validate(&format!("{key}.per_class_thresholds[{class_label}]"))?;
        }
        Ok(())
    }

    /// Resolve the active dual-threshold band for `class_label`, preferring an explicit per-class
    /// override and falling back to the entry's global `(t_low, t_high)`.
    pub fn threshold_band_for(&self, class_label: Option<&str>) -> Option<DualThresholdBand> {
        if let Some(label) = class_label
            && let Some(band) = self.per_class_thresholds.get(label)
        {
            return Some(*band);
        }
        match (self.t_low, self.t_high) {
            (Some(t_low), Some(t_high)) => Some(DualThresholdBand { t_low, t_high }),
            _ => None,
        }
    }

    /// True iff `prob` falls inside the resolved dual-threshold abstention band `[t_low, t_high)`.
    pub fn abstains_on_dual_threshold(&self, prob: f64, class_label: Option<&str>) -> bool {
        self.threshold_band_for(class_label)
            .is_some_and(|band| band.contains(prob))
    }

    /// Parse either a v1 [`CalibrationEntry`] JSON object (no `schema_version` or
    /// `schema_version == 1`) or a v2 [`CalibrationEntryV2`] JSON object (`schema_version == 2`),
    /// upgrading v1 inputs via [`CalibrationEntryV2::from_v1`] and validating the result.
    pub fn from_json_value(value: &serde_json::Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "calibration entry must be a JSON object".to_string())?;
        let version = match obj.get("schema_version") {
            None => 1u64,
            Some(v) => v
                .as_u64()
                .ok_or_else(|| "calibration entry schema_version must be an integer".to_string())?,
        };
        let entry = match version {
            1 => {
                if obj.contains_key("t_low")
                    || obj.contains_key("t_high")
                    || obj.contains_key("per_class_thresholds")
                {
                    return Err(
                        "v1 calibration entry must not carry v2 threshold fields without schema_version=2"
                            .to_string(),
                    );
                }
                let v1: CalibrationEntry = serde_json::from_value(value.clone())
                    .map_err(|e| format!("invalid v1 calibration entry: {e}"))?;
                Self::from_v1(v1)
            }
            2 => serde_json::from_value(value.clone())
                .map_err(|e| format!("invalid v2 calibration entry: {e}"))?,
            other => {
                return Err(format!(
                    "unsupported calibration entry schema_version {other} (expected 1 or 2)"
                ));
            }
        };
        entry.validate("entry")?;
        Ok(entry)
    }

    /// Parse either a v1 or v2 calibration entry from a JSON string.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let value: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| format!("invalid calibration JSON: {e}"))?;
        Self::from_json_value(&value)
    }

    /// Load either a v1 or v2 calibration entry from a JSON file on disk.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_json_str(&raw)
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
    /// Optional v2 entries keyed identically to `letters`. Omitted when empty so v1 tables keep
    /// byte-identical serialization and hashes.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    v2_letters: BTreeMap<String, CalibrationEntryV2>,
    /// Optional v2 span entry. Omitted when absent so v1 tables keep byte-identical hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    v2_span: Option<CalibrationEntryV2>,
    /// Optional v2 entries keyed identically to `by_slot`. Omitted when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    v2_by_slot: BTreeMap<String, CalibrationEntryV2>,
    /// Optional v2 entries keyed identically to `by_family`. Omitted when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    v2_by_family: BTreeMap<String, CalibrationEntryV2>,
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
            v2_letters: BTreeMap::new(),
            v2_span: None,
            v2_by_slot: BTreeMap::new(),
            v2_by_family: BTreeMap::new(),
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

    /// Attach a v2 calibration entry for `(kind, rows)`, also populating the v1 projection.
    pub fn with_v2_letters(
        mut self,
        kind: SlotKind,
        rows: usize,
        entry: CalibrationEntryV2,
    ) -> Self {
        let key = letters_key(kind, rows);
        self.letters.insert(key.clone(), entry.as_v1());
        self.v2_letters.insert(key, entry);
        self
    }

    /// Attach a v2 calibration entry for a named slot, also populating the v1 projection.
    pub fn with_v2_slot(mut self, slot: impl Into<String>, entry: CalibrationEntryV2) -> Self {
        let key = slot.into();
        self.by_slot.insert(key.clone(), entry.as_v1());
        self.v2_by_slot.insert(key, entry);
        self
    }

    /// Attach a v2 calibration entry scoped to `(family, kind, rows)`.
    pub fn with_v2_family_letters(
        mut self,
        family: impl AsRef<str>,
        kind: SlotKind,
        rows: usize,
        entry: CalibrationEntryV2,
    ) -> Self {
        let key = family_letters_key(family.as_ref(), kind, rows);
        self.by_family.insert(key.clone(), entry.as_v1());
        self.v2_by_family.insert(key, entry);
        self
    }

    /// Attach a v2 calibration entry for `span` slots, also populating the v1 projection.
    pub fn with_v2_span(mut self, entry: CalibrationEntryV2) -> Self {
        self.span = Some(entry.as_v1());
        self.v2_span = Some(entry);
        self
    }

    /// Look up an optional v2 entry with the same precedence as [`CalibrationTable::lookup`].
    pub fn lookup_v2(
        &self,
        family: Option<&str>,
        slot: &str,
        kind: SlotKind,
        rows: usize,
    ) -> Option<&CalibrationEntryV2> {
        if kind != SlotKind::Span {
            if let Some(entry) = self.v2_by_slot.get(slot) {
                return Some(entry);
            }
            if let Some(fam) = family
                && let Some(entry) = self.v2_by_family.get(&family_letters_key(fam, kind, rows))
            {
                return Some(entry);
            }
        }
        match kind {
            SlotKind::Span => self.v2_span.as_ref(),
            SlotKind::Choice | SlotKind::Score => self.v2_letters.get(&letters_key(kind, rows)),
        }
    }

    /// Parse a calibration table from either v1 JSON (plain [`CalibrationEntry`] records) or v2
    /// JSON (where entries carry `schema_version: 2` with optional `t_low`/`t_high`/
    /// `per_class_thresholds`, or explicit `v2_*` maps).
    pub fn from_v1_or_v2_json(raw: &str) -> Result<Self, String> {
        let value: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| format!("invalid calibration table JSON: {e}"))?;
        let obj = value
            .as_object()
            .ok_or_else(|| "calibration table must be a JSON object".to_string())?;
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "calibration table missing string `name`".to_string())?;
        let mut table = CalibrationTable::new(name);

        let parse_map = |field: &str| -> Result<Vec<(String, CalibrationEntryV2, bool)>, String> {
            let Some(raw_map) = obj.get(field) else {
                return Ok(Vec::new());
            };
            let map = raw_map
                .as_object()
                .ok_or_else(|| format!("calibration table `{field}` must be a JSON object"))?;
            let mut out = Vec::with_capacity(map.len());
            for (k, v) in map {
                let is_v2 = v
                    .as_object()
                    .and_then(|o| o.get("schema_version"))
                    .and_then(|sv| sv.as_u64())
                    == Some(u64::from(CALIBRATION_ENTRY_V2_SCHEMA_VERSION));
                let entry = CalibrationEntryV2::from_json_value(v)
                    .map_err(|e| format!("{field}[{k}]: {e}"))?;
                out.push((k.clone(), entry, is_v2));
            }
            Ok(out)
        };

        for (k, entry, is_v2) in parse_map("letters")? {
            table.letters.insert(k.clone(), entry.as_v1());
            if is_v2 {
                table.v2_letters.insert(k, entry);
            }
        }
        for (k, entry, is_v2) in parse_map("by_slot")? {
            table.by_slot.insert(k.clone(), entry.as_v1());
            if is_v2 {
                table.v2_by_slot.insert(k, entry);
            }
        }
        for (k, entry, is_v2) in parse_map("by_family")? {
            table.by_family.insert(k.clone(), entry.as_v1());
            if is_v2 {
                table.v2_by_family.insert(k, entry);
            }
        }
        if let Some(span_val) = obj.get("span")
            && !span_val.is_null()
        {
            let is_v2 = span_val
                .as_object()
                .and_then(|o| o.get("schema_version"))
                .and_then(|sv| sv.as_u64())
                == Some(u64::from(CALIBRATION_ENTRY_V2_SCHEMA_VERSION));
            let entry =
                CalibrationEntryV2::from_json_value(span_val).map_err(|e| format!("span: {e}"))?;
            table.span = Some(entry.as_v1());
            if is_v2 {
                table.v2_span = Some(entry);
            }
        }
        if let Some(ood_val) = obj.get("feature_ood")
            && !ood_val.is_null()
        {
            let ood: FeatureOodDetector = serde_json::from_value(ood_val.clone())
                .map_err(|e| format!("invalid feature_ood: {e}"))?;
            table.feature_ood = Some(ood);
        }
        for (k, entry, _) in parse_map("v2_letters")? {
            table
                .letters
                .entry(k.clone())
                .or_insert_with(|| entry.as_v1());
            table.v2_letters.insert(k, entry);
        }
        for (k, entry, _) in parse_map("v2_by_slot")? {
            table
                .by_slot
                .entry(k.clone())
                .or_insert_with(|| entry.as_v1());
            table.v2_by_slot.insert(k, entry);
        }
        for (k, entry, _) in parse_map("v2_by_family")? {
            table
                .by_family
                .entry(k.clone())
                .or_insert_with(|| entry.as_v1());
            table.v2_by_family.insert(k, entry);
        }
        if let Some(v2_span_val) = obj.get("v2_span")
            && !v2_span_val.is_null()
        {
            let entry = CalibrationEntryV2::from_json_value(v2_span_val)
                .map_err(|e| format!("v2_span: {e}"))?;
            table.span.get_or_insert_with(|| entry.as_v1());
            table.v2_span = Some(entry);
        }

        table.validate()?;
        Ok(table)
    }

    /// Load a calibration table from either a v1 or v2 JSON file on disk.
    pub fn load_v1_or_v2_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_v1_or_v2_json(&raw)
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
        for (key, entry) in &self.v2_letters {
            entry.validate(&format!("v2_letters[{key}]"))?;
        }
        if let Some(entry) = &self.v2_span {
            entry.validate("v2_span")?;
        }
        for (key, entry) in &self.v2_by_slot {
            entry.validate(&format!("v2_by_slot[{key}]"))?;
        }
        for (key, entry) in &self.v2_by_family {
            entry.validate(&format!("v2_by_family[{key}]"))?;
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
            let entry = CalibrationEntry {
                temperature: 1.0,
                // A set that would otherwise admit every row on a flat distribution is not a set;
                // scaling the quantile with the row count keeps it informative at every k.
                conformal_quantile: 0.5 / rows as f64,
                noul_margin: 0.02,
            };
            table = table
                .with_letters(SlotKind::Choice, rows, entry)
                .with_letters(SlotKind::Score, rows, entry);
        }
        table.with_span(CalibrationEntry {
            temperature: 1.0,
            conformal_quantile: 0.0,
            noul_margin: 0.0,
        })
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

/// Temperature-scale, softmax, and read off the margin and the conformal set.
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
    let probs: Vec<f64> = exps.iter().map(|e| e / sum).collect();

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
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(temperature: f64) -> CalibrationEntry {
        CalibrationEntry {
            temperature,
            conformal_quantile: 0.2,
            noul_margin: 0.1,
        }
    }

    #[test]
    fn role_fit_and_seniority_do_not_share_an_entry() {
        let shared = entry(9.0);
        let table = CalibrationTable::new("job")
            .with_letters(SlotKind::Choice, 6, shared)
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
        let ok = CalibrationEntry {
            temperature: 1.0,
            conformal_quantile: 0.5,
            noul_margin: 2.0,
        };
        let table = CalibrationTable::new("abstain-all").with_letters(SlotKind::Choice, 5, ok);
        assert!(table.validate().is_ok());

        for bad_margin in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad = CalibrationEntry {
                noul_margin: bad_margin,
                ..ok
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
        let e = CalibrationEntry {
            temperature: 1.0,
            conformal_quantile: 0.25,
            noul_margin: 0.05,
        };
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
    fn calibrate_coral_emits_empty_set_when_no_row_clears_quantile() {
        let e = CalibrationEntry {
            temperature: 1.0,
            conformal_quantile: 0.95,
            noul_margin: 0.05,
        };
        // Predicts bin 2 (index 1) with high margin (> 0.05) but top prob < 0.95.
        let cal = calibrate_coral("severity", &[4.0, 1.5, -1.0, -4.0, -4.0], &e).unwrap();
        assert_ne!(cal.top, 4);
        assert!(cal.probs[cal.top] < e.conformal_quantile);
        assert!(cal.margin >= e.noul_margin);
        assert!(
            cal.set.is_empty(),
            "calibrate_coral must not force top into conformal set when no row clears quantile: {:?}",
            cal.set
        );
    }

    #[test]
    fn conformal_set_is_empty_when_no_row_clears_quantile() {
        let entry = CalibrationEntry {
            temperature: 1.0,
            conformal_quantile: 0.9,
            noul_margin: 0.05,
        };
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
        let entry = CalibrationEntry {
            temperature: 1.0,
            conformal_quantile: 0.3,
            noul_margin: 0.05,
        };
        let cal = calibrate("verdict", &[0.0, 1.0, 1.2], &entry).unwrap();
        assert_eq!(cal.top, 2);
        assert_eq!(cal.set, vec![1, 2]);
    }

    #[test]
    fn calibration_entry_v2_parses_v1_and_v2_json_and_validates_thresholds() {
        // Legacy v1 JSON (no schema_version) upgrades cleanly to v2 with no dual thresholds.
        let v1_json = r#"{"temperature": 1.25, "conformal_quantile": 0.2, "noul_margin": 0.05}"#;
        let from_v1 = CalibrationEntryV2::from_json_str(v1_json).unwrap();
        assert_eq!(from_v1.schema_version, CALIBRATION_ENTRY_V2_SCHEMA_VERSION);
        assert_eq!(from_v1.temperature, 1.25);
        assert_eq!(from_v1.t_low, None);
        assert_eq!(from_v1.t_high, None);
        assert!(from_v1.per_class_thresholds.is_empty());
        assert!(!from_v1.abstains_on_dual_threshold(0.5, Some("defect")));

        // V2 JSON with global [t_low, t_high) and per-class override.
        let v2_json = r#"{
            "schema_version": 2,
            "temperature": 1.1,
            "conformal_quantile": 0.15,
            "noul_margin": 0.02,
            "t_low": 0.30,
            "t_high": 0.70,
            "per_class_thresholds": {
                "security": { "t_low": 0.20, "t_high": 0.90 }
            }
        }"#;
        let v2 = CalibrationEntryV2::from_json_str(v2_json).unwrap();
        assert_eq!(v2.schema_version, 2);
        assert_eq!(v2.t_low, Some(0.30));
        assert_eq!(v2.t_high, Some(0.70));
        // Global band [0.30, 0.70): 0.29 answers, 0.50 abstains, 0.70 answers.
        assert!(!v2.abstains_on_dual_threshold(0.29, Some("cosmetic")));
        assert!(v2.abstains_on_dual_threshold(0.30, Some("cosmetic")));
        assert!(v2.abstains_on_dual_threshold(0.50, Some("cosmetic")));
        assert!(!v2.abstains_on_dual_threshold(0.70, Some("cosmetic")));
        // Per-class override for "security" [0.20, 0.90): 0.80 abstains, 0.90 answers.
        assert!(v2.abstains_on_dual_threshold(0.80, Some("security")));
        assert!(!v2.abstains_on_dual_threshold(0.90, Some("security")));

        // Invalid cases must fail closed.
        for bad in [
            r#"{"schema_version": 3, "temperature": 1.0, "conformal_quantile": 0.2, "noul_margin": 0.05}"#,
            r#"{"temperature": 1.0, "conformal_quantile": 0.2, "noul_margin": 0.05, "t_low": 0.2, "t_high": 0.8}"#,
            r#"{"schema_version": 2, "temperature": 1.0, "conformal_quantile": 0.2, "noul_margin": 0.05, "t_low": 0.2}"#,
            r#"{"schema_version": 2, "temperature": 1.0, "conformal_quantile": 0.2, "noul_margin": 0.05, "t_low": 0.8, "t_high": 0.3}"#,
            r#"{"schema_version": 2, "temperature": 1.0, "conformal_quantile": 0.2, "noul_margin": 0.05, "t_low": -0.1, "t_high": 0.5}"#,
        ] {
            assert!(
                CalibrationEntryV2::from_json_str(bad).is_err(),
                "expected invalid calibration JSON to fail: {bad}"
            );
        }
    }

    #[test]
    fn calibration_table_preserves_v1_hash_and_loads_both_v1_and_v2_files() {
        let v1_table = CalibrationTable::new("legacy-v1").with_letters(
            SlotKind::Choice,
            4,
            CalibrationEntry {
                temperature: 1.0,
                conformal_quantile: 0.2,
                noul_margin: 0.05,
            },
        );
        let v1_json_val = serde_json::to_value(&v1_table).unwrap();
        assert!(v1_json_val.get("v2_letters").is_none());
        assert!(v1_json_val.get("v2_span").is_none());
        assert!(v1_json_val.get("v2_by_slot").is_none());
        assert!(v1_json_val.get("v2_by_family").is_none());

        let v1_raw = serde_json::to_string(&v1_table).unwrap();
        let loaded_v1 = CalibrationTable::from_v1_or_v2_json(&v1_raw).unwrap();
        assert_eq!(loaded_v1, v1_table);
        assert_eq!(loaded_v1.hash(), v1_table.hash());
        assert!(
            loaded_v1
                .lookup_v2(None, "verdict", SlotKind::Choice, 4)
                .is_none()
        );

        let v2_table_raw = r#"{
            "name": "dual-threshold-v2",
            "letters": {
                "choice:4": {
                    "schema_version": 2,
                    "temperature": 1.0,
                    "conformal_quantile": 0.1,
                    "noul_margin": 0.01,
                    "t_low": 0.25,
                    "t_high": 0.85,
                    "per_class_thresholds": {
                        "alpha": { "t_low": 0.20, "t_high": 0.95 }
                    }
                }
            },
            "span": null
        }"#;
        let tmp_dir = std::env::temp_dir();
        let v1_path = tmp_dir.join("lappi_calib_v1_test.json");
        let v2_path = tmp_dir.join("lappi_calib_v2_test.json");
        std::fs::write(&v1_path, &v1_raw).unwrap();
        std::fs::write(&v2_path, v2_table_raw).unwrap();

        let from_v1_file = CalibrationTable::load_v1_or_v2_file(&v1_path).unwrap();
        let from_v2_file = CalibrationTable::load_v1_or_v2_file(&v2_path).unwrap();
        let _ = std::fs::remove_file(&v1_path);
        let _ = std::fs::remove_file(&v2_path);

        assert_eq!(from_v1_file.hash(), v1_table.hash());
        let v2_entry = from_v2_file
            .lookup_v2(None, "verdict", SlotKind::Choice, 4)
            .expect("v2 entry must be loaded");
        assert_eq!(v2_entry.t_low, Some(0.25));
        assert_eq!(v2_entry.t_high, Some(0.85));
        assert!(v2_entry.abstains_on_dual_threshold(0.90, Some("alpha")));
        assert!(!v2_entry.abstains_on_dual_threshold(0.90, Some("beta")));
    }
}
