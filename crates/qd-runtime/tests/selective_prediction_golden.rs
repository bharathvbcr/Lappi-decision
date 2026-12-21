use std::path::PathBuf;

use qd_runtime::calibration_fit::{hard_pr_abstention_concentration, selective_prediction_summary};
use qd_runtime::eval_metrics;
use serde_json::Value;

const AURC_TOL: f64 = 1e-12;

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
            (summary.aurc - exp["aurc"].as_f64().unwrap()).abs() <= AURC_TOL,
            "{name}: aurc mismatch: got {}, expected {}",
            summary.aurc,
            exp["aurc"]
        );
        assert!(
            (summary.oracle_aurc - exp["oracle_aurc"].as_f64().unwrap()).abs() <= AURC_TOL,
            "{name}: oracle_aurc mismatch: got {}, expected {}",
            summary.oracle_aurc,
            exp["oracle_aurc"]
        );
        assert!(
            (summary.e_aurc - exp["e_aurc"].as_f64().unwrap()).abs() <= AURC_TOL,
            "{name}: e_aurc mismatch: got {}, expected {}",
            summary.e_aurc,
            exp["e_aurc"]
        );
        assert!(
            (summary.aurc - eval_metrics::aurc(&confs, &correct).unwrap()).abs() <= AURC_TOL,
            "{name}: aurc diverges from eval_metrics::aurc"
        );
        assert!(
            (summary.e_aurc - eval_metrics::e_aurc(&confs, &correct).unwrap()).abs() <= AURC_TOL,
            "{name}: e_aurc diverges from eval_metrics::e_aurc"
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

#[test]
fn optimal_tied_ranker_achieves_zero_e_aurc_and_matches_eval_metrics() {
    let confs = [0.9, 0.9, 0.2, 0.2];
    let correct = [true, true, false, false];
    let summary = selective_prediction_summary(&confs, &correct).unwrap();
    assert_eq!(summary.e_aurc, 0.0);
    assert!(!summary.e_aurc.is_sign_negative());
    assert!((summary.aurc - summary.oracle_aurc).abs() <= AURC_TOL);
    assert_eq!(summary.curve.len(), 2);

    // IsotonicPava-style 5-plateau distribution.
    let mut pava_confs = Vec::with_capacity(200);
    let mut pava_correct = Vec::with_capacity(200);
    for (conf, n_ok, n_err) in [
        (0.95, 38usize, 2usize),
        (0.80, 32, 8),
        (0.60, 24, 16),
        (0.40, 16, 24),
        (0.15, 6, 34),
    ] {
        pava_confs.extend(std::iter::repeat_n(conf, n_ok + n_err));
        pava_correct.extend(std::iter::repeat_n(true, n_ok));
        pava_correct.extend(std::iter::repeat_n(false, n_err));
    }
    let sp = selective_prediction_summary(&pava_confs, &pava_correct).unwrap();
    assert!((sp.aurc - eval_metrics::aurc(&pava_confs, &pava_correct).unwrap()).abs() <= AURC_TOL);
    assert!(
        (sp.e_aurc - eval_metrics::e_aurc(&pava_confs, &pava_correct).unwrap()).abs() <= AURC_TOL
    );
    assert_eq!(sp.curve.len(), 5);

    let rev_confs: Vec<f64> = pava_confs.iter().copied().rev().collect();
    let rev_correct: Vec<bool> = pava_correct.iter().copied().rev().collect();
    let sp_rev = selective_prediction_summary(&rev_confs, &rev_correct).unwrap();
    assert!((sp.aurc - sp_rev.aurc).abs() <= AURC_TOL);
    assert!((sp.e_aurc - sp_rev.e_aurc).abs() <= AURC_TOL);
    assert_eq!(sp.curve.len(), sp_rev.curve.len());
}

#[test]
fn signed_zero_grouping_and_validation_errors_preserved() {
    let sp_signed = selective_prediction_summary(&[0.5, -0.0, 0.0], &[true, true, false]).unwrap();
    let sp_canon = selective_prediction_summary(&[0.5, 0.0, 0.0], &[true, true, false]).unwrap();
    assert_eq!(sp_signed.curve.len(), 2);
    assert!((sp_signed.aurc - sp_canon.aurc).abs() <= AURC_TOL);
    assert!((sp_signed.e_aurc - sp_canon.e_aurc).abs() <= AURC_TOL);

    assert!(
        selective_prediction_summary(&[], &[])
            .unwrap_err()
            .contains("non-empty")
    );
    assert!(
        selective_prediction_summary(&[0.5, 0.4], &[true])
            .unwrap_err()
            .contains("length")
    );
    assert!(
        selective_prediction_summary(&[0.5, f64::NAN], &[true, false])
            .unwrap_err()
            .contains("finite")
    );
    assert!(
        selective_prediction_summary(&[0.5, f64::INFINITY], &[true, false])
            .unwrap_err()
            .contains("finite")
    );
}
