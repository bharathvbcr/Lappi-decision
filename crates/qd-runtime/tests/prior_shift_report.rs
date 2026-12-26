//! `calibration_fit::evaluate_prior_shift`: the wrapper reaches `ojas-calibrate` with a budget
//! that fits, leaves an unshifted prior alone, and passes refusals on.

use qd_runtime::calibration_fit::{DualThresholdPolicy, adjust_prior_prob, evaluate_prior_shift};

const PROBS: [f64; 6] = [0.05, 0.2, 0.45, 0.55, 0.8, 0.95];
const LABELS: [bool; 6] = [false, false, true, false, true, true];

#[test]
fn an_unshifted_prior_changes_nothing_and_a_shift_moves_every_probability() {
    let policy = DualThresholdPolicy::new(0.3, 0.7).unwrap();
    let same = evaluate_prior_shift(&PROBS, &LABELS, 0.5, 0.5, &policy).unwrap();
    assert_eq!(
        same.unweighted_point,
        policy.evaluate(&PROBS, &LABELS).unwrap()
    );
    for p in PROBS {
        assert!((adjust_prior_prob(p, 0.5, 0.5).unwrap() - p).abs() < 1e-12);
        assert!(adjust_prior_prob(p, 0.5, 0.1).unwrap() < p);
    }

    let rare = evaluate_prior_shift(&PROBS, &LABELS, 0.5, 0.1, &policy).unwrap();
    assert!(rare.unweighted_point != same.unweighted_point);
}

#[test]
fn bad_input_is_an_error() {
    let policy = DualThresholdPolicy::new(0.3, 0.7).unwrap();
    assert!(evaluate_prior_shift(&[], &[], 0.5, 0.5, &policy).is_err());
    assert!(evaluate_prior_shift(&PROBS, &LABELS[..5], 0.5, 0.5, &policy).is_err());
    assert!(evaluate_prior_shift(&PROBS, &LABELS, 0.0, 0.5, &policy).is_err());
}
