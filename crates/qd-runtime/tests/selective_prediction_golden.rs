use std::path::PathBuf;

use qd_runtime::calibration_fit::{hard_pr_abstention_concentration, selective_prediction_summary};
use serde_json::Value;

#[test]
fn rust_selective_prediction_matches_golden_fixture() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/selective_prediction_golden.json");
    let raw = std::fs::read_to_string(&fixture_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", fixture_path.display()));
    let golden: Value = serde_json::from_str(&raw).expect("valid golden JSON");
    let tol = golden["tolerance"].as_f64().expect("tolerance float");
    let cases = golden["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let confs: Vec<f64> = case["confidences"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let correct: Vec<bool> = case["correct"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let margins: Vec<f64> = case["margins"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let abstained: Vec<bool> = case["abstained"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let is_hard: Vec<bool> = case["is_hard"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let exp = &case["expected"];

        let summary = selective_prediction_summary(&confs, &correct).unwrap();
        assert!(
            (summary.aurc - exp["aurc"].as_f64().unwrap()).abs() <= tol,
            "{name}: aurc mismatch: got {}, expected {}",
            summary.aurc,
            exp["aurc"]
        );
        assert!(
            (summary.oracle_aurc - exp["oracle_aurc"].as_f64().unwrap()).abs() <= tol,
            "{name}: oracle_aurc mismatch"
        );
        assert!(
            (summary.e_aurc - exp["e_aurc"].as_f64().unwrap()).abs() <= tol,
            "{name}: e_aurc mismatch"
        );
        assert_eq!(
            summary.curve.len(),
            exp["curve_len"].as_u64().unwrap() as usize,
            "{name}: curve length mismatch"
        );

        let strat = hard_pr_abstention_concentration(&margins, &abstained, Some(&is_hard)).unwrap();
        assert!(
            (strat.concentration.unwrap()
                - exp["hard_pr_abstention_concentration"].as_f64().unwrap())
            .abs()
                <= tol,
            "{name}: concentration mismatch"
        );
        assert!(
            (strat.hard_abstention_share.unwrap() - exp["hard_abstention_share"].as_f64().unwrap())
                .abs()
                <= tol,
            "{name}: hard_abstention_share mismatch"
        );
        assert!(
            (strat.hard_base_rate - exp["hard_base_rate"].as_f64().unwrap()).abs() <= tol,
            "{name}: hard_base_rate mismatch"
        );
    }
}
