//! Four full-precision choice heads on one posting vector.
//!
//! `qd-metal` serves these through [`score_posting`]. There is no int8 or int4 path: a head
//! whose dtype is not `float32` is refused. Each head's fixture sha must be the career fixture.
//! `role_fit` also requires its prompt hash. The other three slots do not consult one.
//! Calibration is [`CalibrationTable::lookup_named_slot`], so two slots with six rows do not
//! share an entry.

use crate::calibration::CalibrationTable;

/// The career fixture `synth_career::FIXTURE_SHA256`. qd-metal does not depend on qd-prep, so
/// the pin is repeated here.
pub const FIXTURE_SHA256: &str = "0cf04ad791d67fb04bf4e1c5be9b3206f61cf356dddf0a3054c9a8b5a13be47d";

pub const DTYPE_F32: &str = "float32";

/// Slot order of the career fixture.
pub const SLOTS: [&str; 4] = ["role_fit", "sponsorship", "work_mode", "seniority"];

/// One slot head. `weight` is `[rows, hidden]` row-major, `bias` is `[rows]`, both f32.
#[derive(Clone, Debug)]
pub struct ChoiceHead {
    pub slot: String,
    pub rows: usize,
    pub hidden: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub dtype: String,
    pub fixture_sha256: String,
    /// Required for `role_fit`. Ignored for the other three slots.
    pub prompt_hash: Option<String>,
}

/// One slot's full-precision raw unscaled logits, and the calibration temperature that downstream
/// [`crate::calibration::calibrate`] will scale them by.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotScore {
    pub slot: String,
    pub logits: Vec<f32>,
    pub temperature: f64,
}

impl ChoiceHead {
    /// Refuse a head whose fixture binding does not match, a non-f32 dtype, or (for `role_fit`
    /// only) a prompt hash that is missing or different.
    pub fn bind(&self, prompt_hash: Option<&str>) -> Result<(), String> {
        if self.dtype != DTYPE_F32 {
            return Err(format!(
                "{}: dtype {:?} is not full precision",
                self.slot, self.dtype
            ));
        }
        if self.fixture_sha256 != FIXTURE_SHA256 {
            return Err(format!(
                "{}: fixture sha {:?} does not match {FIXTURE_SHA256}",
                self.slot, self.fixture_sha256
            ));
        }
        if self.rows == 0 || self.hidden == 0 {
            return Err(format!("{}: empty head", self.slot));
        }
        if self.weight.len() != self.rows * self.hidden || self.bias.len() != self.rows {
            return Err(format!(
                "{}: weight has {} values and bias {}, the shape is {} by {}",
                self.slot,
                self.weight.len(),
                self.bias.len(),
                self.rows,
                self.hidden
            ));
        }
        if self.weight.iter().any(|v| !v.is_finite()) || self.bias.iter().any(|v| !v.is_finite()) {
            return Err(format!("{}: a weight is non-finite", self.slot));
        }
        if self.slot == "role_fit" {
            match (self.prompt_hash.as_deref(), prompt_hash) {
                (Some(want), Some(got)) if want == got && !want.is_empty() => {}
                _ => {
                    return Err("role_fit: prompt hash does not match".into());
                }
            }
        }
        Ok(())
    }

    /// One row of logits. The dot product and the bias accumulate in f64 and round to f32 once.
    pub fn logits(&self, vector: &[f32]) -> Result<Vec<f32>, String> {
        if vector.len() != self.hidden {
            return Err(format!(
                "{}: the posting vector has {} values, the head width is {}",
                self.slot,
                vector.len(),
                self.hidden
            ));
        }
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let row = &self.weight[r * self.hidden..(r + 1) * self.hidden];
            let mut acc = f64::from(self.bias[r]);
            for (w, x) in row.iter().zip(vector) {
                acc += f64::from(*w) * f64::from(*x);
            }
            let y = acc as f32;
            if !y.is_finite() {
                return Err(format!("{}: logit {r} is {y}", self.slot));
            }
            out.push(y);
        }
        Ok(out)
    }
}

/// Score one prefill's posting vector with the four heads, returning raw unscaled logits alongside
/// each slot's calibration temperature for downstream [`crate::calibration::calibrate`]. A missing
/// per-slot entry is a refusal, not a fall back to `choice:N`.
pub fn score_posting(
    heads: &[ChoiceHead],
    vector: &[f32],
    table: &CalibrationTable,
    prompt_hash: Option<&str>,
) -> Result<Vec<SlotScore>, String> {
    let mut out = Vec::with_capacity(SLOTS.len());
    for slot in SLOTS {
        let head = heads
            .iter()
            .find(|h| h.slot == slot)
            .ok_or_else(|| format!("no head for {slot}"))?;
        head.bind(prompt_hash)?;
        let entry = table
            .lookup_named_slot(slot, head.rows)
            .map_err(|e| e.to_string())?;
        let logits = head.logits(vector)?;
        out.push(SlotScore {
            slot: (*slot).to_owned(),
            logits,
            temperature: entry.temperature,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{CalibrationEntry, CalibrationTable};

    fn head(
        slot: &str,
        rows: usize,
        dtype: &str,
        fixture: &str,
        prompt: Option<&str>,
    ) -> ChoiceHead {
        let hidden = 2;
        ChoiceHead {
            slot: slot.to_owned(),
            rows,
            hidden,
            weight: vec![0.5; rows * hidden],
            bias: vec![0.0; rows],
            dtype: dtype.to_owned(),
            fixture_sha256: fixture.to_owned(),
            prompt_hash: prompt.map(str::to_owned),
        }
    }

    fn four(prompt: Option<&str>) -> Vec<ChoiceHead> {
        vec![
            head("role_fit", 6, DTYPE_F32, FIXTURE_SHA256, prompt),
            head("sponsorship", 5, DTYPE_F32, FIXTURE_SHA256, None),
            head("work_mode", 5, DTYPE_F32, FIXTURE_SHA256, None),
            head("seniority", 6, DTYPE_F32, FIXTURE_SHA256, None),
        ]
    }

    fn table() -> CalibrationTable {
        CalibrationTable::new("job-slots")
            .with_slot(
                "role_fit",
                CalibrationEntry {
                    temperature: 1.5,
                    conformal_quantile: 0.2,
                    noul_margin: 0.1,
                },
            )
            .with_slot(
                "sponsorship",
                CalibrationEntry {
                    temperature: 1.1,
                    conformal_quantile: 0.2,
                    noul_margin: 0.1,
                },
            )
            .with_slot(
                "work_mode",
                CalibrationEntry {
                    temperature: 1.2,
                    conformal_quantile: 0.2,
                    noul_margin: 0.1,
                },
            )
            .with_slot(
                "seniority",
                CalibrationEntry {
                    temperature: 0.7,
                    conformal_quantile: 0.4,
                    noul_margin: 0.3,
                },
            )
            .with_letters(
                crate::schema::SlotKind::Choice,
                6,
                CalibrationEntry {
                    temperature: 9.0,
                    conformal_quantile: 0.2,
                    noul_margin: 0.1,
                },
            )
    }

    #[test]
    fn four_slots_score_in_full_precision_from_their_own_calibration() {
        let scores = score_posting(
            &four(Some("prompt-a")),
            &[1.0, 1.0],
            &table(),
            Some("prompt-a"),
        )
        .unwrap();
        assert_eq!(scores.len(), 4);
        assert_eq!(scores[0].slot, "role_fit");
        assert_eq!(scores[3].slot, "seniority");
        assert_ne!(scores[0].temperature, scores[3].temperature);
        assert_eq!(scores[0].logits.len(), 6);
        assert_eq!(scores[1].logits.len(), 5);
        assert!(
            scores
                .iter()
                .all(|s| s.logits.iter().all(|z| z.is_finite()))
        );
        let role = scores[0].temperature;
        let shared = table()
            .lookup("other", crate::schema::SlotKind::Choice, 6)
            .unwrap()
            .temperature;
        assert_ne!(role, shared);
    }

    #[test]
    fn score_posting_returns_raw_unscaled_logits_for_single_scaling_in_calibrate() {
        let heads = four(Some("prompt-a"));
        let vector = [0.25, -0.5];
        let scores = score_posting(&heads, &vector, &table(), Some("prompt-a")).unwrap();
        for (head, score) in heads.iter().zip(&scores) {
            assert_eq!(score.slot, head.slot);
            assert_eq!(
                score.logits,
                head.logits(&vector).unwrap(),
                "score_posting must return raw unscaled logits for {}",
                head.slot
            );
        }
        // Same weights and input vector produce identical raw logits even when temperatures differ.
        assert_ne!(scores[0].temperature, scores[3].temperature);
        assert_eq!(scores[0].logits[0], scores[3].logits[0]);
    }

    #[test]
    fn a_wrong_fixture_is_refused_and_role_fit_requires_its_prompt_hash() {
        let mut heads = four(Some("prompt-a"));
        heads[1].fixture_sha256 = "deadbeef".into();
        let err = score_posting(&heads, &[1.0, 1.0], &table(), Some("prompt-a")).unwrap_err();
        assert!(err.contains("fixture sha"), "{err}");

        let heads = four(Some("prompt-a"));
        let err = score_posting(&heads, &[1.0, 1.0], &table(), Some("prompt-b")).unwrap_err();
        assert!(err.contains("prompt hash"), "{err}");
        let err = score_posting(&heads, &[1.0, 1.0], &table(), None).unwrap_err();
        assert!(err.contains("prompt hash"), "{err}");

        let mut heads = four(Some("prompt-a"));
        heads[1].prompt_hash = Some("not-consulted".into());
        let scores = score_posting(&heads, &[1.0, 1.0], &table(), Some("prompt-a")).unwrap();
        assert_eq!(scores[1].slot, "sponsorship");

        let mut heads = four(Some("prompt-a"));
        heads[2].dtype = "int8".into();
        let err = score_posting(&heads, &[1.0, 1.0], &table(), Some("prompt-a")).unwrap_err();
        assert!(err.contains("full precision"), "{err}");

        let mut heads = four(Some("prompt-a"));
        heads[3].dtype = "int4".into();
        let err = score_posting(&heads, &[1.0, 1.0], &table(), Some("prompt-a")).unwrap_err();
        assert!(err.contains("full precision"), "{err}");
    }
}
