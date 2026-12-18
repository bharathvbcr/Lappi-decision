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
//!   that (slot kind, row count), with the top row always present so the set is never empty.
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

use crate::refusal::{BackendError, Refusal};
use crate::schema::{MAX_BINS, MAX_OPTIONS, MIN_BINS, MIN_OPTIONS, RESERVED_NOUL_ROWS, SlotKind};

/// Post-hoc probability calibrator applied to logits / probabilities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Calibrator {
    /// Scalar temperature scaling (`logits / temperature`) followed by softmax.
    #[default]
    Temperature,
    /// Platt scaling: logistic calibration `sigmoid(slope * log_odds + intercept)` over
    /// temperature-scaled probabilities (exact binary Platt scaling for 2 classes, monotonic
    /// top-1 confidence calibration with proportional renormalization for K > 2).
    Platt { slope: f64, intercept: f64 },
    /// Non-parametric isotonic regression via Pool Adjacent Violators Algorithm (PAVA).
    /// Sorted `(upper_bound, calibrated_prob)` knots mapping raw top-1 confidence to calibrated
    /// probability, with proportional renormalization of remaining classes.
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
    #[default]
    Split,
    /// Covariate-shift-weighted split-conformal (Tibshirani et al. 2019): `conformal_quantile`
    /// holds the importance-weighted cutoff `1 - q_hat_w`; `ess` and `max_weight` record the
    /// calibration weight diagnostics.
    Weighted { ess: f64, max_weight: f64 },
    /// Adaptive Prediction Sets (APS, Romano et al. 2020): sort classes descending by probability
    /// and include until cumulative probability reaches `aps_quantile`, always including `top`.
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

/// Selective-classification decision band produced by dual thresholds (`t_low`, `t_high`)
/// and/or `noul_margin` / per-class thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionBand {
    /// Confident accept (`p_top >= t_high`, or no dual thresholds and not abstaining).
    Accept,
    /// Confident low-score / reject band (`p_top <= t_low`).
    Reject,
    /// Uncertain band (`t_low < p_top < t_high`), failed per-class threshold, or `margin < noul_margin`.
    Abstain,
}

/// One fitted entry.
///
/// Backward compatibility: JSON files containing only `temperature`, `conformal_quantile`, and
/// `noul_margin` deserialize cleanly with `Calibrator::Temperature`, `ConformalMode::Split`,
/// `t_low: None`, `t_high: None`, and empty `class_thresholds`, and serialize to the exact same
/// canonical bytes so existing SHA-256 table hashes are preserved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationEntry {
    /// Temperature for the scaling step. `1.0` means the logits were already calibrated.
    pub temperature: f64,
    /// The split-conformal quantile: rows at or above this calibrated probability enter the set.
    pub conformal_quantile: f64,
    /// Below this margin the answer abstains. This is the runtime half of the abstain rule; the
    /// other half is the permuted second pass.
    pub noul_margin: f64,
    /// Pluggable post-hoc calibrator (`temperature`, `platt`, or `isotonic_pava`).
    #[serde(default, skip_serializing_if = "Calibrator::is_temperature")]
    pub calibrator: Calibrator,
    /// Lower dual-threshold bound: scores strictly between `t_low` and `t_high` abstain cleanly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_low: Option<f64>,
    /// Upper dual-threshold bound: scores `>= t_high` auto-accept; scores in `(t_low, t_high)` abstain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_high: Option<f64>,
    /// Per-class operating thresholds (`row_index -> min_calibrated_prob`). When the winning row
    /// has an entry and `probs[top] < threshold`, the slot abstains.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub class_thresholds: BTreeMap<usize, f64>,
    /// Shift-aware conformal mode (`split`, `weighted`, or `adaptive`).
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
    /// Construct a scalar-temperature entry with default extended fields.
    pub fn new(temperature: f64, conformal_quantile: f64, noul_margin: f64) -> Self {
        Self {
            temperature,
            conformal_quantile,
            noul_margin,
            ..Self::default()
        }
    }

    fn validate(&self, key: &str) -> Result<(), String> {
        if !(self.temperature.is_finite() && self.temperature > 0.0) {
            return Err(format!("{key}: temperature must be finite and > 0"));
        }
        if !(self.conformal_quantile.is_finite() && (0.0..=1.0).contains(&self.conformal_quantile))
        {
            return Err(format!("{key}: conformal_quantile must be in [0, 1]"));
        }
        if !(self.noul_margin.is_finite() && (0.0..=1.0).contains(&self.noul_margin)) {
            return Err(format!("{key}: noul_margin must be in [0, 1]"));
        }
        self.calibrator.validate(key)?;
        match (self.t_low, self.t_high) {
            (None, None) => {}
            (Some(lo), Some(hi)) => {
                if !(lo.is_finite() && (0.0..=1.0).contains(&lo)) {
                    return Err(format!("{key}: t_low must be finite and in [0, 1]"));
                }
                if !(hi.is_finite() && (0.0..=1.0).contains(&hi)) {
                    return Err(format!("{key}: t_high must be finite and in [0, 1]"));
                }
                if lo > hi {
                    return Err(format!("{key}: t_low ({lo}) must be <= t_high ({hi})"));
                }
            }
            _ => {
                return Err(format!(
                    "{key}: t_low and t_high must either both be set or both be omitted"
                ));
            }
        }
        for (&class_idx, &thr) in &self.class_thresholds {
            if !(thr.is_finite() && (0.0..=1.0).contains(&thr)) {
                return Err(format!(
                    "{key}: class_thresholds[{class_idx}] must be finite and in [0, 1]"
                ));
            }
        }
        self.conformal_mode.validate(key)?;
        Ok(())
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
}

fn letters_key(kind: SlotKind, rows: usize) -> String {
    format!("{}:{rows}", kind.as_str())
}

impl CalibrationTable {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            letters: BTreeMap::new(),
            span: None,
            by_slot: BTreeMap::new(),
        }
    }

    /// A calibration entry that belongs to one slot, not to every slot with the same row count.
    pub fn with_slot(mut self, slot: impl Into<String>, entry: CalibrationEntry) -> Self {
        self.by_slot.insert(slot.into(), entry);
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
        Ok(())
    }

    pub fn lookup(
        &self,
        slot: &str,
        kind: SlotKind,
        rows: usize,
    ) -> Result<&CalibrationEntry, Refusal> {
        if kind != SlotKind::Span
            && let Some(entry) = self.by_slot.get(slot)
        {
            return Ok(entry);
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

    /// Return all `(key, &CalibrationEntry)` pairs in deterministic order (letters, span, by_slot).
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
    /// Row indices in the conformal set, ascending, always containing `top`.
    pub set: Vec<usize>,
    /// Dual-threshold selective-classification band (`Accept`, `Reject`, or `Abstain`).
    pub band: DecisionBand,
    /// Whether the runtime must abstain under `noul_margin`, dual thresholds `(t_low, t_high)`,
    /// or per-class operating thresholds.
    pub should_abstain: bool,
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Clamp probability strictly inside `(0, 1)` before taking log-odds.
fn log_odds(p: f64) -> f64 {
    let clamped = p.clamp(1e-12, 1.0 - 1e-12);
    (clamped / (1.0 - clamped)).ln()
}

/// Replace the top-class probability with `q_top` and scale all remaining classes proportionally
/// so the probability vector remains valid and sums to 1.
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

/// Apply the configured post-hoc calibrator (`Temperature`, `Platt`, or `IsotonicPava`),
/// compute margin, build the conformal set (`Split`, `Weighted`, or `Adaptive`), and evaluate
/// dual thresholds (`t_low`, `t_high`), per-class thresholds, and `noul_margin`.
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

    let mut base_top = 0usize;
    for (i, p) in base_probs.iter().enumerate() {
        if *p > base_probs[base_top] {
            base_top = i;
        }
    }

    let probs = match &entry.calibrator {
        Calibrator::Temperature => base_probs,
        Calibrator::Platt { slope, intercept } => {
            if logits.len() == 2 {
                let diff = scaled[0] - scaled[1];
                let p0 = sigmoid(slope * diff + intercept);
                vec![p0, 1.0 - p0]
            } else {
                let q_top = sigmoid(slope * log_odds(base_probs[base_top]) + intercept);
                rescale_with_top_prob(&base_probs, base_top, q_top)
            }
        }
        Calibrator::IsotonicPava { knots } => {
            if knots.is_empty() {
                return Err(BackendError::DecodeFailed {
                    detail: format!("slot `{slot}`: isotonic_pava calibrator has no knots"),
                });
            }
            let p_raw = base_probs[base_top];
            let idx = knots
                .partition_point(|(x, _)| *x < p_raw)
                .min(knots.len() - 1);
            let q_top = knots[idx].1;
            rescale_with_top_prob(&base_probs, base_top, q_top)
        }
    };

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

    let mut set: Vec<usize> = match &entry.conformal_mode {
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
    };
    if !set.contains(&top) {
        set.push(top);
        set.sort_unstable();
    }

    let p_top = probs[top];
    let mut band = match (entry.t_low, entry.t_high) {
        (Some(t_low), Some(t_high)) => {
            if p_top >= t_high {
                DecisionBand::Accept
            } else if p_top <= t_low {
                DecisionBand::Reject
            } else {
                DecisionBand::Abstain
            }
        }
        _ => {
            if margin < entry.noul_margin {
                DecisionBand::Abstain
            } else {
                DecisionBand::Accept
            }
        }
    };
    let class_abstain = entry
        .class_thresholds
        .get(&top)
        .is_some_and(|&thr| p_top < thr);
    let margin_abstain = margin < entry.noul_margin;
    if class_abstain || margin_abstain {
        band = DecisionBand::Abstain;
    }
    let should_abstain = band == DecisionBand::Abstain;

    Ok(Calibrated {
        probs,
        top,
        margin,
        set,
        band,
        should_abstain,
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
        let via_lookup = table.lookup("role_fit", SlotKind::Choice, 6).unwrap();
        assert_eq!(via_lookup.temperature, 1.5);
        let reference = serde_json::to_value(CalibrationTable::reference()).unwrap();
        assert!(
            reference.get("by_slot").is_none(),
            "an empty slot map must not change the reference table's bytes"
        );
    }

    #[test]
    fn legacy_json_deserializes_with_defaults_and_preserves_canonical_bytes() {
        let legacy = r#"{"name":"legacy","letters":{"choice:3":{"temperature":1.25,"conformal_quantile":0.15,"noul_margin":0.05}},"span":null}"#;
        let table: CalibrationTable = serde_json::from_str(legacy).unwrap();
        table.validate().unwrap();
        let e = table.lookup("s", SlotKind::Choice, 3).unwrap();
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
        class_thresholds.insert(0, 0.8765432109876543);
        class_thresholds.insert(1, 0.7234567890123456);

        let platt = CalibrationEntry {
            temperature: 1.0,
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
        };
        let pava = CalibrationEntry {
            temperature: 1.0,
            conformal_quantile: 0.1,
            noul_margin: 0.02,
            calibrator: Calibrator::IsotonicPava {
                knots: vec![(0.4, 0.35), (0.7, 0.68), (1.0, 0.94)],
            },
            t_low: Some(0.3),
            t_high: Some(0.8),
            class_thresholds,
            conformal_mode: ConformalMode::Adaptive { aps_quantile: 0.92 },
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

    #[test]
    fn dual_threshold_and_per_class_abstention_for_temperature_platt_and_pava() {
        // Temperature with dual thresholds [0.35, 0.80]:
        let temp_entry = CalibrationEntry {
            temperature: 1.0,
            conformal_quantile: 0.2,
            noul_margin: 0.0,
            calibrator: Calibrator::Temperature,
            t_low: Some(0.35),
            t_high: Some(0.80),
            class_thresholds: BTreeMap::new(),
            conformal_mode: ConformalMode::Split,
        };
        // High confidence -> Accept
        let hi = calibrate("s", &[4.0, 0.0, 0.0], &temp_entry).unwrap();
        assert_eq!(hi.band, DecisionBand::Accept);
        assert!(!hi.should_abstain);
        // Middle confidence (~0.58) -> between t_low and t_high -> Abstain
        let mid = calibrate("s", &[1.0, 0.0, 0.0], &temp_entry).unwrap();
        assert!(mid.probs[mid.top] > 0.35 && mid.probs[mid.top] < 0.80);
        assert_eq!(mid.band, DecisionBand::Abstain);
        assert!(mid.should_abstain);
        // Very low confidence (uniform over 4 classes = 0.25 <= 0.35) -> Reject
        let lo = calibrate("s", &[0.0, 0.0, 0.0, 0.0], &temp_entry).unwrap();
        assert_eq!(lo.band, DecisionBand::Reject);
        assert!(!lo.should_abstain);

        // Platt calibrator with dual thresholds
        let platt_entry = CalibrationEntry {
            calibrator: Calibrator::Platt {
                slope: 1.5,
                intercept: -0.5,
            },
            t_low: Some(0.3),
            t_high: Some(0.85),
            ..CalibrationEntry::default()
        };
        let p_mid = calibrate("s", &[1.0, 0.0, 0.0], &platt_entry).unwrap();
        assert!(p_mid.should_abstain);
        let p_hi = calibrate("s", &[5.0, 0.0, 0.0], &platt_entry).unwrap();
        assert!(!p_hi.should_abstain);

        // Isotonic PAVA calibrator with per-class threshold
        let mut class_thr = BTreeMap::new();
        class_thr.insert(0, 0.90);
        let pava_entry = CalibrationEntry {
            calibrator: Calibrator::IsotonicPava {
                knots: vec![(0.6, 0.55), (0.85, 0.82), (1.0, 0.95)],
            },
            class_thresholds: class_thr,
            conformal_mode: ConformalMode::Adaptive { aps_quantile: 0.90 },
            ..CalibrationEntry::default()
        };
        let iso_mid = calibrate("s", &[1.5, 0.0, 0.0], &pava_entry).unwrap();
        assert_eq!(iso_mid.top, 0);
        assert!(iso_mid.should_abstain, "p_top 0.82 < class threshold 0.90");
        assert!(iso_mid.set.contains(&iso_mid.top));
        let iso_hi = calibrate("s", &[5.0, 0.0, 0.0], &pava_entry).unwrap();
        assert!(!iso_hi.should_abstain, "p_top 0.95 >= class threshold 0.90");
        assert!(iso_hi.set.contains(&iso_hi.top));
    }

    #[test]
    fn validation_refuses_bad_extended_entries() {
        let bad_cases = [
            CalibrationEntry {
                t_low: Some(0.8),
                t_high: Some(0.2),
                ..CalibrationEntry::default()
            },
            CalibrationEntry {
                t_low: Some(0.2),
                t_high: None,
                ..CalibrationEntry::default()
            },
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
        ];
        for (i, bad) in bad_cases.iter().enumerate() {
            assert!(
                bad.validate("test").is_err(),
                "case {i} should fail validation"
            );
        }
    }
}
