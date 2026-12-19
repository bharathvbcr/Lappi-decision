//! Portable JSON serialization helpers for `ojas-calibrate` diagnostics persisted by
//! `quick2_score::freeze`.

use ojas_calibrate::{CalibrationReport, DualThresholdPolicy};
use serde_json::{Value, json};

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
    json!({
        "seed": seed,
        "temperature": temperature,
        "val_macro_f1": val_macro_f1,
        "per_option_f1": per_option_f1,
        "thresholds": thresholds,
        "brier_score": report.map(|r| r.brier_score),
        "calibration_report": calibration_report_json(report),
        "dual_thresholds": dual_thresholds_json(dual_thresholds),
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
}
