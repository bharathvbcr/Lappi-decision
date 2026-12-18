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
}

impl CalibrationEntry {
    /// Construct an entry with scalar temperature, conformal quantile, and margin only.
    pub fn new(temperature: f64, conformal_quantile: f64, noul_margin: f64) -> Self {
        Self {
            temperature,
            conformal_quantile,
            noul_margin,
            t_low: None,
            t_high: None,
            class_thresholds: BTreeMap::new(),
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
        if !(self.noul_margin.is_finite() && (0.0..=1.0).contains(&self.noul_margin)) {
            return Err(format!("{key}: noul_margin must be in [0, 1]"));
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
            let entry = CalibrationEntry::new(1.0, 0.5 / rows as f64, 0.02);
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
    /// Row indices in the split-conformal set, ascending, always containing `top`.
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
        let via_lookup = table.lookup("role_fit", SlotKind::Choice, 6).unwrap();
        assert_eq!(via_lookup.temperature, 1.5);
        let reference = serde_json::to_value(CalibrationTable::reference()).unwrap();
        assert!(
            reference.get("by_slot").is_none(),
            "an empty slot map must not change the reference table's bytes"
        );
    }
}
