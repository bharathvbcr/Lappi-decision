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
            by_family: BTreeMap::new(),
        }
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
}
