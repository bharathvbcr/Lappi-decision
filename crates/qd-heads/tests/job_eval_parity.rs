//! Tests for job-matching description redaction parity, prompt template parity,
//! test_employer cluster power diagnostics, and extended test_time scorer cap.

use qd_heads::decisions::{
    DEFAULT_MIN_CLUSTERS_FOR_POWER, evaluate_cluster_power, required_clusters_for_mde,
};
use qd_heads::quick2_score::{TEST_EMPLOYER_CAP_S, TEST_TIME_CAP_S, heldout_cap_with_override};
use qd_heads::zero_shot::{PromptMode, RedactionMode};

#[test]
fn redaction_mode_matches_training_redactor() {
    let raw = "Senior Rust Engineer. Contact recruiter@example.com or (415) 555-1234 for details.";
    assert_eq!(RedactionMode::Raw.apply(raw).as_ref(), raw);

    let redacted = RedactionMode::Redact.apply(raw);
    let train_redacted = qd_prep::redact::redact(raw).text;
    assert_eq!(redacted.as_ref(), train_redacted);
    assert!(!redacted.contains("recruiter@example.com"));
    assert!(!redacted.contains("415"));
}

#[test]
fn prompt_mode_labels_and_summaries_are_consistent() {
    let bare = PromptMode::Bare;
    assert_eq!(bare.label(), "bare");
    assert_eq!(bare.summary(), "");

    let summary = PromptMode::Summary("Target: Systems / ML infrastructure".to_owned());
    assert_eq!(summary.label(), "summary");
    assert_eq!(summary.summary(), "Target: Systems / ML infrastructure");
}

// The old 7,200 s default timed `test_time` out; the cap must stay above it (checked at compile time).
const _: () = assert!(TEST_TIME_CAP_S > 7200);

#[test]
fn test_time_cap_resolves_7200s_limit_with_override_support() {
    // PR #50's hygiene cap (16 h, tools/job_lora_score.py DEFAULT_CAP_S); #49 had 12 h.
    assert_eq!(TEST_TIME_CAP_S, 16 * 3600);
    assert_eq!(
        heldout_cap_with_override("test_time", None),
        Some(TEST_TIME_CAP_S)
    );
    assert_eq!(
        heldout_cap_with_override("test_employer", None),
        Some(TEST_EMPLOYER_CAP_S)
    );
    assert_eq!(
        heldout_cap_with_override("test_time", Some(28_800)),
        Some(28_800)
    );
}

#[test]
fn cluster_power_diagnostics_flag_underpowered_test_employer() {
    let under = evaluate_cluster_power("test_employer", 11, DEFAULT_MIN_CLUSTERS_FOR_POWER);
    assert!(!under.adequately_powered);
    assert!(under.power_ratio < 0.5);
    assert!(under.minimum_detectable_effect_95 > 0.20);

    let powered = evaluate_cluster_power("test_employer", 36, DEFAULT_MIN_CLUSTERS_FOR_POWER);
    assert!(powered.adequately_powered);
    assert_eq!(powered.power_ratio, 1.0);
    assert!(powered.minimum_detectable_effect_95 < 0.13);

    let req = required_clusters_for_mde(0.13, 0.25);
    assert!(
        (28..=32).contains(&req),
        "expected ~29-30 clusters, got {req}"
    );
}
