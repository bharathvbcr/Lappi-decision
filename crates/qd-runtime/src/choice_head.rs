//! Four full-precision choice heads on one posting vector.
//!
//! `qd-metal` serves these through [`score_posting`]. There is no int8 or int4 path: a head
//! whose dtype is not `float32` is refused. Each head's fixture sha must be the career fixture.
//! `role_fit` also requires its prompt hash. The other three slots do not consult one.
//! Calibration is [`CalibrationTable::lookup_named_slot`], so two slots with six rows do not
//! share an entry.

use crate::calibration::{CalibrationEntry, CalibrationTable, calibrate};
use crate::schema::RESERVED_NOUL_ROWS;
use crate::slot_contract::{
    FIXTURE_V2_SHA256, SlotContract, contract_by_fixture_sha256, default_v1,
};

/// The career v1 fixture `synth_career::FIXTURE_SHA256`.
pub const FIXTURE_SHA256: &str = FIXTURE_V2_SHA256;

pub const DTYPE_F32: &str = "float32";

/// Slot order of the v1 career fixture.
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

/// One slot's full-precision raw unscaled logits, its calibration entry parameters, and the
/// calibrated decision summary (winner, margin, split-conformal set, OOD status, and abstention
/// flag) computed through [`crate::calibration::calibrate`] and [`CalibrationTable::feature_ood`].
#[derive(Clone, Debug, PartialEq)]
pub struct SlotScore {
    pub slot: String,
    pub logits: Vec<f32>,
    pub temperature: f64,
    pub conformal_quantile: f64,
    pub noul_margin: f64,
    pub top: usize,
    pub margin: f64,
    pub conformal_set: Vec<usize>,
    pub ood: bool,
    pub abstained: bool,
}

impl SlotScore {
    /// Calibrate raw unscaled `logits` against `entry` and construct a [`SlotScore`].
    pub fn from_entry(
        slot: impl Into<String>,
        logits: Vec<f32>,
        entry: &CalibrationEntry,
        ood: bool,
    ) -> Result<Self, String> {
        let slot = slot.into();
        let cal = calibrate(&slot, &logits, entry).map_err(|e| e.to_string())?;
        let noul_row = logits.len().saturating_sub(RESERVED_NOUL_ROWS);
        let abstained =
            ood || cal.top == noul_row || cal.set.is_empty() || cal.margin < entry.noul_margin;
        Ok(Self {
            slot,
            logits,
            temperature: entry.temperature,
            conformal_quantile: entry.conformal_quantile,
            noul_margin: entry.noul_margin,
            top: cal.top,
            margin: cal.margin,
            conformal_set: cal.set,
            ood,
            abstained,
        })
    }
}

impl ChoiceHead {
    /// Refuse a head whose fixture binding does not match a registered slot contract, a non-f32
    /// dtype, or a prompt hash that is missing or different on a prompt-hash-bound slot
    /// (`role_fit` under `v1-4slot`; `role_fit` and `domain_fit` under `v2-5slot`).
    pub fn bind(&self, prompt_hash: Option<&str>) -> Result<(), String> {
        let contract = contract_by_fixture_sha256(&self.fixture_sha256).map_err(|_| {
            format!(
                "{}: fixture sha {:?} does not match any registered slot contract (v1: {FIXTURE_SHA256})",
                self.slot, self.fixture_sha256
            )
        })?;
        self.bind_for_contract(contract, prompt_hash)
    }

    /// Bind this head against a specific [`SlotContract`].
    pub fn bind_for_contract(
        &self,
        contract: &SlotContract,
        prompt_hash: Option<&str>,
    ) -> Result<(), String> {
        if self.dtype != DTYPE_F32 {
            return Err(format!(
                "{}: dtype {:?} is not full precision",
                self.slot, self.dtype
            ));
        }
        if self.fixture_sha256 != contract.fixture_sha256 {
            return Err(format!(
                "{}: fixture sha {:?} does not match {} (contract {})",
                self.slot, self.fixture_sha256, contract.fixture_sha256, contract.contract_id
            ));
        }
        if !contract.contains_slot(&self.slot) {
            return Err(format!(
                "{}: slot is outside active slot contract {}",
                self.slot, contract.contract_id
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
        if contract.requires_prompt_hash(&self.slot) {
            match (self.prompt_hash.as_deref(), prompt_hash) {
                (Some(want), Some(got)) if want == got && !want.is_empty() => {}
                _ => {
                    return Err(format!("{}: prompt hash does not match", self.slot));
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

/// Score one prefill's posting vector using the slot contract resolved from the heads' fixture
/// digest (defaulting to `v1-4slot` when empty so missing-head errors stay identical), returning
/// raw unscaled logits alongside each slot's calibration temperature for downstream
/// [`crate::calibration::calibrate`]. A missing per-slot entry is a refusal, not a fall back to
/// `choice:N`.
pub fn score_posting(
    heads: &[ChoiceHead],
    vector: &[f32],
    table: &CalibrationTable,
    prompt_hash: Option<&str>,
) -> Result<Vec<SlotScore>, String> {
    let contract = match heads.first() {
        Some(first) => contract_by_fixture_sha256(&first.fixture_sha256).map_err(|_| {
            format!(
                "{}: fixture sha {:?} does not match any registered slot contract (v1: {FIXTURE_SHA256})",
                first.slot, first.fixture_sha256
            )
        })?,
        None => default_v1(),
    };
    score_posting_with_contract(contract, heads, vector, table, prompt_hash)
}

/// Score one prefill's posting vector against an explicit [`SlotContract`]. Every head must
/// belong to the contract, and every slot in the contract must have a bound head and calibration
/// entry.
pub fn score_posting_with_contract(
    contract: &SlotContract,
    heads: &[ChoiceHead],
    vector: &[f32],
    table: &CalibrationTable,
    prompt_hash: Option<&str>,
) -> Result<Vec<SlotScore>, String> {
    for head in heads {
        if !contract.contains_slot(&head.slot) {
            return Err(format!(
                "{}: slot is outside active slot contract {}",
                head.slot, contract.contract_id
            ));
        }
    }
    let slots = contract.slot_names();
    let mut out = Vec::with_capacity(slots.len());
    let mut cached_ood: Option<bool> = None;
    for slot in slots {
        let head = heads
            .iter()
            .find(|h| h.slot == slot)
            .ok_or_else(|| format!("no head for {slot}"))?;
        head.bind_for_contract(contract, prompt_hash)?;
        let entry = table
            .lookup_named_slot(slot, head.rows)
            .map_err(|e| e.to_string())?;
        let logits = head.logits(vector)?;
        let is_ood = match cached_ood {
            Some(v) => v,
            None => {
                let v = match table.feature_ood() {
                    Some(detector) => detector.is_ood(vector).map_err(|e| e.to_string())?,
                    None => false,
                };
                cached_ood = Some(v);
                v
            }
        };
        out.push(SlotScore::from_entry(slot, logits, entry, is_ood)?);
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
            .lookup(None, "other", crate::schema::SlotKind::Choice, 6)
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

    #[test]
    fn five_slot_v2_contract_scores_domain_fit_and_enforces_prompt_hash() {
        let v2 = crate::slot_contract::v2_five_slot();
        let mut heads = vec![
            head("role_fit", 6, DTYPE_F32, &v2.fixture_sha256, Some("p-v2")),
            head("sponsorship", 5, DTYPE_F32, &v2.fixture_sha256, None),
            head("work_mode", 5, DTYPE_F32, &v2.fixture_sha256, None),
            head("seniority", 6, DTYPE_F32, &v2.fixture_sha256, None),
            head("domain_fit", 5, DTYPE_F32, &v2.fixture_sha256, Some("p-v2")),
        ];
        let tbl = table().with_slot(
            "domain_fit",
            CalibrationEntry {
                temperature: 1.3,
                conformal_quantile: 0.25,
                noul_margin: 0.12,
            },
        );
        let scores = score_posting(&heads, &[1.0, 1.0], &tbl, Some("p-v2")).unwrap();
        assert_eq!(scores.len(), 5);
        assert_eq!(scores[4].slot, "domain_fit");
        assert_eq!(scores[4].logits.len(), 5);

        // Missing prompt_hash on domain_fit fails closed under v2.
        heads[4].prompt_hash = None;
        let err = score_posting(&heads, &[1.0, 1.0], &tbl, Some("p-v2")).unwrap_err();
        assert!(
            err.contains("domain_fit") && err.contains("prompt hash"),
            "{err}"
        );

        // Passing a 5th head under v1-4slot fails closed.
        heads[4].prompt_hash = Some("p-v2".into());
        let err = score_posting_with_contract(
            crate::slot_contract::default_v1(),
            &heads,
            &[1.0, 1.0],
            &tbl,
            Some("p-v2"),
        )
        .unwrap_err();
        assert!(
            err.contains("domain_fit") && err.contains("v1-4slot"),
            "{err}"
        );
    }

    #[test]
    fn score_posting_enforces_noul_margin_conformal_set_and_feature_ood() {
        use crate::calibration::{FeatureOodDetector, PrecisionMatrix};

        // Construct heads where option 0 wins clearly on vector [1.0, 0.0].
        let mut heads = four(Some("prompt-a"));
        for h in &mut heads {
            h.weight = vec![0.0; h.rows * h.hidden];
            h.bias = vec![0.0; h.rows];
            // Row 0 responds strongly to x[0].
            h.weight[0] = 6.0;
        }

        // 1. In-distribution, high margin, non-empty conformal set -> answered (not abstained).
        let ood_detector = FeatureOodDetector::RelativeMahalanobis {
            dim: 2,
            mean: vec![1.0, 0.0],
            precision: PrecisionMatrix::Diagonal {
                diag: vec![1.0, 1.0],
            },
            background_mean: None,
            background_precision: None,
            conformal_threshold: 4.0,
            conformal_alpha: 0.1,
            calibration_n: 100,
        };
        let tbl = table().with_feature_ood(ood_detector);
        let scores = score_posting(&heads, &[1.0, 0.0], &tbl, Some("prompt-a")).unwrap();
        for s in &scores {
            assert!(!s.ood, "{} should be in-distribution", s.slot);
            assert!(!s.abstained, "{} should not abstain: {s:?}", s.slot);
            assert_eq!(s.top, 0);
            assert!(!s.conformal_set.is_empty());
            assert!(s.margin >= s.noul_margin);
        }

        // 2. Low margin (margin < noul_margin) triggers abstention.
        let low_margin_scores =
            score_posting(&heads, &[0.05, 0.0], &tbl, Some("prompt-a")).unwrap();
        for s in &low_margin_scores {
            assert!(!s.ood);
            assert!(s.margin < s.noul_margin, "{s:?}");
            assert!(s.abstained, "low margin must abstain for {}", s.slot);
        }

        // 3. Empty conformal set triggers abstention even when margin >= noul_margin.
        let strict_conformal = tbl.clone().with_slot(
            "role_fit",
            CalibrationEntry {
                temperature: 1.5,
                conformal_quantile: 0.9999,
                noul_margin: 0.01,
            },
        );
        let scores =
            score_posting(&heads, &[1.0, 0.0], &strict_conformal, Some("prompt-a")).unwrap();
        let role = &scores[0];
        assert_eq!(role.slot, "role_fit");
        assert!(role.conformal_set.is_empty(), "{role:?}");
        assert!(role.margin >= role.noul_margin, "{role:?}");
        assert!(role.abstained, "empty conformal set must abstain: {role:?}");

        // 4. OOD posting vector triggers abstention even when logits have huge margin.
        let ood_scores = score_posting(&heads, &[10.0, 10.0], &tbl, Some("prompt-a")).unwrap();
        for s in &ood_scores {
            assert!(s.ood, "far vector must be flagged OOD for {}", s.slot);
            assert!(s.abstained, "OOD vector must abstain for {}", s.slot);
        }
    }
}
