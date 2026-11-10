//! The qd-metal serve entry for the four job-choice heads.
//!
//! One prefill produces one posting vector. Each slot head reads that vector at full precision
//! and is scaled by its own calibration entry. The bind, the dot product and the refusal live
//! in [`qd_runtime::choice_head`]; this function is the path a serve call uses. No int8 or int4
//! head is accepted there.

use qd_runtime::calibration::CalibrationTable;
use qd_runtime::choice_head::{ChoiceHead, SlotScore};

/// Score one prefill. `prefill` is the posting vector that prefill kept, `[hidden]`.
pub fn score_prefill(
    heads: &[ChoiceHead],
    prefill: &[f32],
    table: &CalibrationTable,
    prompt_hash: Option<&str>,
) -> Result<Vec<SlotScore>, String> {
    qd_runtime::choice_head::score_posting(heads, prefill, table, prompt_hash)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qd_runtime::calibration::{CalibrationEntry, CalibrationTable};
    use qd_runtime::choice_head::{DTYPE_F32, FIXTURE_SHA256, SLOTS};

    fn head(slot: &str, rows: usize) -> ChoiceHead {
        ChoiceHead {
            slot: slot.to_owned(),
            rows,
            hidden: 2,
            weight: vec![0.25; rows * 2],
            bias: vec![0.0; rows],
            dtype: DTYPE_F32.to_owned(),
            fixture_sha256: FIXTURE_SHA256.to_owned(),
            prompt_hash: (slot == "role_fit").then(|| "prompt-a".to_owned()),
        }
    }

    #[test]
    fn one_prefill_scores_four_slots_in_full_precision() {
        let heads = vec![
            head("role_fit", 6),
            head("sponsorship", 5),
            head("work_mode", 5),
            head("seniority", 6),
        ];
        let mut table = CalibrationTable::new("job-slots");
        for (slot, temperature) in [
            ("role_fit", 1.5),
            ("sponsorship", 1.1),
            ("work_mode", 1.2),
            ("seniority", 0.7),
        ] {
            table = table.with_slot(
                slot,
                CalibrationEntry {
                    temperature,
                    conformal_quantile: 0.2,
                    noul_margin: 0.1,
                },
            );
        }
        let scores = score_prefill(&heads, &[1.0, 1.0], &table, Some("prompt-a")).unwrap();
        assert_eq!(scores.len(), SLOTS.len());
        for (score, slot) in scores.iter().zip(SLOTS) {
            assert_eq!(score.slot, slot);
            assert!(score.temperature.is_finite());
            assert!(score.logits.iter().all(|z| z.is_finite()));
        }
        assert_ne!(scores[0].temperature, scores[3].temperature);
        assert_eq!(scores[0].logits.len(), 6);
        assert_eq!(scores[3].logits.len(), 6);
        assert_eq!(scores[1].logits.len(), 5);
        assert_eq!(scores[2].logits.len(), 5);
    }
}
