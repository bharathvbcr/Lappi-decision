//! Cross-language golden fixture parity tests for `qd_runtime::eval_metrics`.
//!
//! Reads the shared `fixtures/eval_metrics_golden.json` verified by
//! `python/tests/test_eval_metrics_parity.py` and asserts every metric agrees within `1e-12`.

use std::fs;
use std::path::PathBuf;

use qd_runtime::eval_metrics::{
    DEFAULT_ECE_BINS, SELECTIVE_RISK_TARGETS, aurc, brier_score, classwise_ece, coverage_at_risk,
    e_aurc, ece_em, ece_ew, maximum_calibration_error,
};
use serde_json::Value;

const TOL: f64 = 1e-12;

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("fixtures/eval_metrics_golden.json")
}

fn assert_close(case: &str, metric: &str, got: f64, want: f64) {
    let diff = (got - want).abs();
    assert!(
        diff <= TOL,
        "case {case} metric {metric}: got {got:.16}, want {want:.16}, diff {diff:.3e} > {TOL:.1e}"
    );
}

#[test]
fn golden_fixtures_match_python_within_1e_12() {
    let raw = fs::read_to_string(golden_path()).expect("read fixtures/eval_metrics_golden.json");
    let doc: Value = serde_json::from_str(&raw).expect("parse golden json");
    let cases = doc["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let probs_owned: Vec<Vec<f64>> = case["probs"]
            .as_array()
            .expect("probs array")
            .iter()
            .map(|row| {
                row.as_array()
                    .expect("prob row")
                    .iter()
                    .map(|v| v.as_f64().expect("prob float"))
                    .collect()
            })
            .collect();
        let probs: Vec<&[f64]> = probs_owned.iter().map(Vec::as_slice).collect();
        let labels: Vec<usize> = case["labels"]
            .as_array()
            .expect("labels array")
            .iter()
            .map(|v| v.as_u64().expect("label int") as usize)
            .collect();

        let mut conf = Vec::with_capacity(probs.len());
        let mut correct = Vec::with_capacity(probs.len());
        for (row, &y) in probs.iter().zip(&labels) {
            let (best_c, &best_p) =
                row.iter()
                    .enumerate()
                    .fold(
                        (0usize, &row[0]),
                        |best, (c, p)| {
                            if *p > *best.1 { (c, p) } else { best }
                        },
                    );
            conf.push(best_p);
            correct.push(best_c == y);
        }

        let expected = &case["expected"];

        let (ew, ew_bins) = ece_ew(&conf, &correct, DEFAULT_ECE_BINS).expect("ece_ew");
        assert_close(name, "ece_ew15", ew, expected["ece_ew15"].as_f64().unwrap());
        assert_eq!(
            ew_bins as u64,
            expected["ece_ew15_populated_bins"].as_u64().unwrap(),
            "case {name} ece_ew15_populated_bins"
        );

        let (em, em_bins) = ece_em(&conf, &correct, DEFAULT_ECE_BINS).expect("ece_em");
        assert_close(name, "ece_em15", em, expected["ece_em15"].as_f64().unwrap());
        assert_eq!(
            em_bins as u64,
            expected["ece_em15_populated_bins"].as_u64().unwrap(),
            "case {name} ece_em15_populated_bins"
        );

        let (mce_val, mce_bins) =
            maximum_calibration_error(&conf, &correct, DEFAULT_ECE_BINS).expect("mce");
        assert_close(name, "mce", mce_val, expected["mce"].as_f64().unwrap());
        assert_eq!(
            mce_bins as u64,
            expected["mce_populated_bins"].as_u64().unwrap(),
            "case {name} mce_populated_bins"
        );

        let brier_val = brier_score(&probs, &labels).expect("brier_score");
        assert_close(
            name,
            "brier",
            brier_val,
            expected["brier"].as_f64().unwrap(),
        );

        let cw_val = classwise_ece(&probs, &labels, DEFAULT_ECE_BINS).expect("classwise_ece");
        assert_close(
            name,
            "classwise_ece",
            cw_val,
            expected["classwise_ece"].as_f64().unwrap(),
        );

        let aurc_val = aurc(&conf, &correct).expect("aurc");
        assert_close(name, "aurc", aurc_val, expected["aurc"].as_f64().unwrap());

        let e_aurc_val = e_aurc(&conf, &correct).expect("e_aurc");
        assert_close(
            name,
            "e_aurc",
            e_aurc_val,
            expected["e_aurc"].as_f64().unwrap(),
        );
        assert!(e_aurc_val >= 0.0, "case {name}: e_aurc < 0");

        let cov_map = expected["coverage_at_risk"].as_object().unwrap();
        for target in SELECTIVE_RISK_TARGETS {
            let key = format!("{target:.2}");
            let got = coverage_at_risk(&conf, &correct, target).expect("coverage_at_risk");
            let want = cov_map[&key].as_f64().unwrap();
            assert_close(name, &format!("coverage_at_risk_{key}"), got, want);
        }
    }
}

#[test]
fn selective_risk_is_permutation_invariant_under_ties() {
    let conf = [0.8, 0.8, 0.8, 0.5, 0.5, 0.5];
    let correct = [true, false, true, false, true, false];
    let rev_conf: Vec<f64> = conf.iter().copied().rev().collect();
    let rev_correct: Vec<bool> = correct.iter().copied().rev().collect();

    assert_close(
        "ties",
        "aurc",
        aurc(&conf, &correct).unwrap(),
        aurc(&rev_conf, &rev_correct).unwrap(),
    );
    assert_close(
        "ties",
        "e_aurc",
        e_aurc(&conf, &correct).unwrap(),
        e_aurc(&rev_conf, &rev_correct).unwrap(),
    );
    for target in SELECTIVE_RISK_TARGETS {
        assert_close(
            "ties",
            &format!("cov_{target:.2}"),
            coverage_at_risk(&conf, &correct, target).unwrap(),
            coverage_at_risk(&rev_conf, &rev_correct, target).unwrap(),
        );
    }
}
