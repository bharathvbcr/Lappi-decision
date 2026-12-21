//! Portable JSON serialization and ECE gate helpers for `ojas-calibrate` diagnostics
//! persisted by `quick2_score::freeze`, `quick2_score::report_row`, and `decisions`.

use ojas_calibrate::{CalibrationReport, DualThresholdPolicy};
use serde_json::{Value, json};

/// Registered maximum calibrated ECE gate across all `career.jd_*` slots
/// (`campaign/job-model-lora-v2-preregistered.json`).
pub const MAX_CALIBRATED_ECE_GATE: f64 = 0.05;

/// Explicit provenance block marking all reported macro-F1 and ECE metrics as teacher agreement
/// (Sonnet/Haiku) rather than owner ground truth (`AUDIT/job-model-2026-11-09/fable-ruling-2026-11-28-v2-path.md`).
pub fn teacher_agreement_provenance() -> Value {
    json!({
        "kind": "teacher_agreement_only",
        "is_owner_ground_truth": false,
        "owner_slot_labels": 0,
        "d1_ultra_committed_metric_rows": 0,
        "reference": "Sonnet/Haiku teacher labels (0 per-slot owner labels exist; 0 committed d1-ultra held-out metric rows)",
        "ruling_ref": "AUDIT/job-model-2026-11-09/fable-ruling-2026-11-28-v2-path.md:L15-L16",
    })
}

/// Serialize an optional [`CalibrationReport`] (including multiclass Brier score and fixed-width
/// 15-bin ECE) into JSON.
pub fn calibration_report_json(report: Option<&CalibrationReport>) -> Value {
    match report {
        Some(r) => json!({
            "sample_count": r.sample_count,
            "ece": r.ece,
            "mce": r.mce,
            "brier_score": r.brier_score,
            "nll": r.nll,
            "bins": r.bins.iter().map(|b| json!({
                "lower": b.lower,
                "upper": b.upper,
                "count": b.count,
                "mean_confidence": b.mean_confidence,
                "empirical_accuracy": b.empirical_accuracy,
                "calibration_gap": b.calibration_gap,
            })).collect::<Vec<_>>(),
        }),
        None => Value::Null,
    }
}

/// Serialize per-option [`DualThresholdPolicy`] abstain bands (`t_low`, `t_high`) into JSON.
pub fn dual_thresholds_json(policies: &[DualThresholdPolicy]) -> Value {
    Value::Array(
        policies
            .iter()
            .enumerate()
            .map(|(option, p)| {
                json!({
                    "option": option,
                    "t_low": p.t_low(),
                    "t_high": p.t_high(),
                })
            })
            .collect(),
    )
}

/// Build the per-seed validation report JSON object persisted by `quick2_score::freeze`.
pub fn per_seed_val_report_json(
    seed: u64,
    temperature: Value,
    val_macro_f1: f64,
    per_option_f1: &[Option<f64>],
    thresholds: &[Value],
    report: Option<&CalibrationReport>,
    dual_thresholds: &[DualThresholdPolicy],
) -> Value {
    let ece_cal = report.map(|r| r.ece);
    json!({
        "seed": seed,
        "temperature": temperature,
        "val_macro_f1": val_macro_f1,
        "per_option_f1": per_option_f1,
        "thresholds": thresholds,
        "brier_score": report.map(|r| r.brier_score),
        "ece_cal": ece_cal,
        "ece_gate": MAX_CALIBRATED_ECE_GATE,
        "passes_ece_gate": ece_cal.is_some_and(|e| e.is_finite() && e <= MAX_CALIBRATED_ECE_GATE),
        "calibration_report": calibration_report_json(report),
        "dual_thresholds": dual_thresholds_json(dual_thresholds),
    })
}

/// Build a per-slot calibrated ECE gate summary for held-out reports (`quick2_score::report_row`
/// and `decisions::evaluate`).
///
/// The canonical gated metric is equal-width 15-bin calibrated ECE (`ece_ew15_cal`); equal-mass
/// 15-bin calibrated ECE (`ece_em15_cal`) is reported alongside it for J4 step-11 continuity.
pub fn slot_ece_gate_json(
    slot: &str,
    set: &str,
    ece_ew15_cal: Option<f64>,
    ece_em15_cal: Option<f64>,
    gate: f64,
) -> Value {
    let passes = ece_ew15_cal.is_some_and(|e| e.is_finite() && e <= gate);
    json!({
        "slot": slot,
        "set": set,
        "ece_ew15_cal": ece_ew15_cal,
        "ece_em15_cal": ece_em15_cal,
        "ece_gate": gate,
        "passes_ece_gate": passes,
        "metric_provenance": "teacher_agreement_only",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_calibrate::{BinningStrategy, DualThresholdObjective, DualThresholdSolver};
    use ojas_core::Budget;

    #[test]
    fn per_seed_val_report_persists_brier_score_ece_and_dual_thresholds() {
        let n_options = 3usize;
        let mut flat_probs = Vec::new();
        let mut refs = Vec::new();
        for i in 0..120 {
            let gold = i % n_options;
            let mut row = [0.05, 0.05, 0.05];
            row[gold] = 0.90;
            flat_probs.extend_from_slice(&row);
            refs.push(gold);
        }
        let budget = Budget::new(1 << 20);
        let report = CalibrationReport::multiclass(
            &flat_probs,
            n_options,
            &refs,
            15,
            BinningStrategy::FixedWidth,
            &budget,
        )
        .expect("multiclass report");

        let mut policies = Vec::new();
        for o in 0..n_options {
            let opt_probs: Vec<f64> = (0..refs.len())
                .map(|i| flat_probs[i * n_options + o])
                .collect();
            let opt_labels: Vec<bool> = refs.iter().map(|&r| r == o).collect();
            let sol = DualThresholdSolver::solve(
                &opt_probs,
                &opt_labels,
                &DualThresholdObjective::default(),
                &budget,
            )
            .expect("dual threshold");
            policies.push(sol.policy);
        }

        let entry = per_seed_val_report_json(
            0,
            json!({"t": 1.0, "beta": 1.0}),
            0.95,
            &[Some(0.95), Some(0.95), Some(0.95)],
            &[],
            Some(&report),
            &policies,
        );

        let brier = entry["brier_score"].as_f64().expect("brier_score present");
        assert!(brier.is_finite() && brier >= 0.0, "brier={brier}");
        assert_eq!(
            entry["calibration_report"]["brier_score"].as_f64(),
            Some(brier)
        );
        assert_eq!(
            entry["calibration_report"]["sample_count"].as_u64(),
            Some(120)
        );
        let ece = entry["calibration_report"]["ece"]
            .as_f64()
            .expect("calibration_report.ece present");
        assert!(ece.is_finite() && ece >= 0.0, "ece={ece}");
        assert_eq!(entry["ece_cal"].as_f64(), Some(ece));
        assert_eq!(entry["ece_gate"].as_f64(), Some(MAX_CALIBRATED_ECE_GATE));

        let dt = entry["dual_thresholds"]
            .as_array()
            .expect("dual_thresholds array");
        assert_eq!(dt.len(), n_options);
        for (idx, item) in dt.iter().enumerate() {
            assert_eq!(item["option"].as_u64(), Some(idx as u64));
            let lo = item["t_low"].as_f64().expect("t_low");
            let hi = item["t_high"].as_f64().expect("t_high");
            assert!(0.0 <= lo && lo <= hi && hi <= 1.0, "lo={lo}, hi={hi}");
        }
    }

    #[test]
    fn slot_ece_gate_evaluates_against_0_05_threshold_and_marks_provenance() {
        let pass = slot_ece_gate_json(
            "role_fit",
            "test_employer",
            Some(0.032),
            Some(0.035),
            MAX_CALIBRATED_ECE_GATE,
        );
        assert_eq!(pass["slot"], "role_fit");
        assert_eq!(pass["set"], "test_employer");
        assert_eq!(pass["ece_gate"], 0.05);
        assert_eq!(pass["passes_ece_gate"], true);
        assert_eq!(pass["metric_provenance"], "teacher_agreement_only");

        let fail = slot_ece_gate_json(
            "sponsorship",
            "test_employer",
            Some(0.1091),
            Some(0.1091),
            MAX_CALIBRATED_ECE_GATE,
        );
        assert_eq!(fail["passes_ece_gate"], false);

        let missing = slot_ece_gate_json(
            "work_mode",
            "test_time",
            None,
            None,
            MAX_CALIBRATED_ECE_GATE,
        );
        assert_eq!(missing["passes_ece_gate"], false);

        let prov = teacher_agreement_provenance();
        assert_eq!(prov["kind"], "teacher_agreement_only");
        assert_eq!(prov["is_owner_ground_truth"], false);
        assert_eq!(prov["owner_slot_labels"], 0);
        assert_eq!(prov["d1_ultra_committed_metric_rows"], 0);
    }
}
