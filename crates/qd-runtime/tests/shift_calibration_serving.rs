//! Integration tests for `ojas-calibrate` serving (`PlattScaler`, `IsotonicCalibrator`,
//! `DualThresholdPolicy`, `adjust_prior_prob`), legacy `CalibrationTable` hash compatibility,
//! likelihood-ratio weighted conformal prediction under covariate shift, and span calibration.

mod common;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use qd_runtime::backend::{
    BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, SlotQuery, StateSnapshot,
};
use qd_runtime::calibration::{
    CalibrationEntry, CalibrationTable, CalibratorSpec, DualThresholdSpec, PriorShiftSpec,
    calibrate,
};
use qd_runtime::calibration_fit::{
    DEFAULT_ALPHA, DEFAULT_TARGET_PRECISION, DualThresholdObjective, DualThresholdPolicy,
    PlattConfig, SpanRows, adjust_prior_prob, adjust_prior_probs, evaluate_prior_shift,
    fit_isotonic, fit_platt, fit_span_entry, solve_dual_threshold, split_conformal_nonconformity,
    weighted_conformal_nonconformity,
};
use qd_runtime::reference::ReferenceBackend;
use qd_runtime::refusal::BackendError;
use qd_runtime::registry::{HeadMatrix, HeadRegistry, RegisteredHead};
use qd_runtime::render::{RenderCaps, second_pass_permutation};
use qd_runtime::runtime::Runtime;
use qd_runtime::schema::{Response, SlotKind, SlotValue};
use serde_json::json;

struct ScriptedBackend {
    identity: BackendIdentity,
    inner: ReferenceBackend,
    decodes: Mutex<Vec<Vec<f32>>>,
    features: Vec<f32>,
}

impl ScriptedBackend {
    fn new(table: &CalibrationTable, decodes: Vec<Vec<f32>>, features: Vec<f32>) -> Self {
        let inner = ReferenceBackend::new(true);
        let mut identity = inner.identity().clone();
        identity.name = "shift-test".to_string();
        identity.is_model = true;
        identity.calibration_hash = table.hash();
        Self {
            identity,
            inner,
            decodes: Mutex::new(decodes),
            features,
        }
    }
}

impl DecisionBackend for ScriptedBackend {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn prefill(&self, prefix: &str) -> Result<PrefillHandle, BackendError> {
        self.inner.prefill(prefix)
    }

    fn snapshot(&self, handle: &PrefillHandle) -> Result<StateSnapshot, BackendError> {
        self.inner.snapshot(handle)
    }

    fn decode_slot(
        &self,
        _snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        _mode: DecodeMode,
    ) -> Result<Logits, BackendError> {
        let mut q = self.decodes.lock().unwrap();
        let values = q.remove(0);
        assert_eq!(values.len(), query.rows);
        Ok(Logits {
            kind: query.kind,
            values,
            final_hidden_row: None,
        })
    }

    fn pooled_features(&self, _snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
        Ok(self.features.clone())
    }
}

fn binary_request(task: &str, route: &str) -> qd_runtime::schema::DecisionRequest {
    let ctx = b"diff --git a/a.py b/a.py\n+return x\n";
    let val = json!({
        "schema_version": 1,
        "task": task,
        "context_b64": qd_runtime::b64::encode(ctx),
        "context_len": ctx.len(),
        "question": "Does this input trigger the alert?",
        "slots": [{
            "name": "alert",
            "type": "choice",
            "options": ["yes", "no"]
        }],
        "route": route,
    });
    common::validated(&val)
}

#[test]
fn legacy_calibration_table_json_deserializes_with_byte_identical_hash() {
    let legacy_json = r#"{"name":"legacy-v1","letters":{"choice:3":{"temperature":1.25,"conformal_quantile":0.15,"noul_margin":0.05}},"span":null}"#;
    let expected_hash = qd_runtime::hex(&qd_runtime::sha256(legacy_json.as_bytes()));

    let parsed: CalibrationTable = serde_json::from_str(legacy_json).expect("legacy json parses");
    assert!(parsed.validate().is_ok());
    assert_eq!(
        serde_json::to_string(&parsed).unwrap(),
        legacy_json,
        "legacy table serialization must omit absent optional fields"
    );
    assert_eq!(
        parsed.hash(),
        expected_hash,
        "legacy CalibrationTable::hash must be byte-identical"
    );

    let constructed = CalibrationTable::new("legacy-v1").with_letters(
        SlotKind::Choice,
        3,
        CalibrationEntry::new(1.25, 0.15, 0.05),
    );
    assert_eq!(constructed.hash(), expected_hash);
}

#[test]
fn calibration_table_validate_fails_closed_on_invalid_prior_dual_threshold_and_calibrator() {
    let base = CalibrationEntry::new(1.0, 0.1, 0.05);

    // Invalid priors outside (0, 1) or non-finite.
    for (pi_s, pi_t) in [
        (0.0, 0.5),
        (1.0, 0.5),
        (-0.1, 0.5),
        (0.5, 0.0),
        (0.5, 1.0),
        (f64::NAN, 0.5),
        (0.5, f64::INFINITY),
    ] {
        let bad = base.clone().with_prior_shift(PriorShiftSpec {
            source_prior: pi_s,
            target_prior: pi_t,
        });
        let tbl = CalibrationTable::new("bad-prior").with_letters(SlotKind::Choice, 3, bad);
        assert!(
            tbl.validate().is_err(),
            "must reject invalid prior ({pi_s}, {pi_t})"
        );
    }

    // Malformed DualThresholdPolicy bounds.
    for (lo, hi) in [
        (0.8, 0.3),
        (-0.1, 0.5),
        (0.2, 1.1),
        (f64::NAN, 0.5),
        (0.2, f64::INFINITY),
    ] {
        let bad = base.clone().with_dual_threshold(DualThresholdSpec {
            t_low: lo,
            t_high: hi,
        });
        let tbl = CalibrationTable::new("bad-dt").with_letters(SlotKind::Choice, 3, bad);
        assert!(
            tbl.validate().is_err(),
            "must reject invalid dual threshold ({lo}, {hi})"
        );
    }

    // Non-monotone isotonic knots.
    let bad_iso = base.clone().with_calibrator(CalibratorSpec::Isotonic {
        x_knots: vec![0.1, 0.5, 0.9],
        y_knots: vec![0.2, 0.8, 0.4],
    });
    let tbl = CalibrationTable::new("bad-iso").with_letters(SlotKind::Choice, 3, bad_iso);
    assert!(tbl.validate().is_err());

    // Non-finite Platt slope.
    let bad_platt = base.with_calibrator(CalibratorSpec::Platt {
        slope: f64::NAN,
        intercept: 0.0,
    });
    let tbl = CalibrationTable::new("bad-platt").with_letters(SlotKind::Choice, 3, bad_platt);
    assert!(tbl.validate().is_err());
}

#[test]
fn answer_generic_and_registered_wire_platt_isotonic_prior_shift_and_dual_threshold() {
    // 1. Fit PlattScaler and DualThresholdPolicy via ojas-calibrate.
    let train_logits = [-3.0, -2.0, -1.0, -0.3, 0.3, 1.0, 2.0, 3.0];
    let train_labels = [false, false, false, false, true, true, true, true];
    let platt = fit_platt(&train_logits, &train_labels, &PlattConfig::default()).unwrap();
    let policy = DualThresholdPolicy::new(0.25, 0.75).unwrap();

    let entry = CalibrationEntry::new(1.0, 0.05, 0.0)
        .with_calibrator(CalibratorSpec::from_platt(&platt))
        .with_prior_shift(PriorShiftSpec {
            source_prior: 0.5,
            target_prior: 0.1,
        })
        .with_dual_threshold(DualThresholdSpec::from_ojas(&policy));

    let table = CalibrationTable::new("security-platt-shift").with_family_letters(
        "security.prompt_injection",
        SlotKind::Choice,
        3,
        entry.clone(),
    );
    assert!(table.validate().is_ok());

    // Verify shifted probability matches direct ojas_calibrate::adjust_prior_prob.
    let raw_z = 2.0f32;
    let p_platt = platt.calibrate_logit(raw_z as f64).unwrap();
    let p_expected = adjust_prior_prob(p_platt, 0.5, 0.1).unwrap();
    let cal_mid = calibrate("alert", &[raw_z, 0.0, -10.0], &entry).unwrap();
    assert!((cal_mid.probs[0] - p_expected).abs() < 1e-12);
    // Because target_prior = 0.1 lowered p_pos into [0.25, 0.75), DualThresholdPolicy abstains!
    assert!(
        (0.25..0.75).contains(&p_expected),
        "p_expected={p_expected} should land in abstain band [0.25, 0.75)"
    );

    // 2. Test answer_generic: abstains in uncertain band, accepts clear positive and clear negative.
    let req = binary_request("security.prompt_injection", "generic");
    let perm = second_pass_permutation(&req.digest(), "alert", 2);
    let make_pass2 = |canon: &[f32; 3]| -> Vec<f32> {
        let mut p2 = vec![0.0f32; 3];
        for (row, &orig) in perm.iter().enumerate() {
            p2[row] = canon[orig];
        }
        p2[2] = canon[2];
        p2
    };

    // Uncertain after prior shift -> noul = true.
    let mid_p1 = [raw_z, 0.0, -10.0];
    let backend = Arc::new(ScriptedBackend::new(
        &table,
        vec![mid_p1.to_vec(), make_pass2(&mid_p1)],
        vec![1.0, 0.0],
    ));
    let rt = Runtime::with_backend(
        backend,
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .unwrap();
    match rt.answer(&req, None) {
        Response::Ok(env) => {
            assert!(env.slots["alert"].noul, "expected abstention in band");
        }
        other => panic!("unexpected response: {other:?}"),
    }

    // Strong positive -> clears t_high=0.75 even after target_prior=0.1 -> "yes".
    let pos_p1 = [5.0f32, -5.0, -10.0];
    let backend = Arc::new(ScriptedBackend::new(
        &table,
        vec![pos_p1.to_vec(), make_pass2(&pos_p1)],
        vec![1.0, 0.0],
    ));
    let rt = Runtime::with_backend(
        backend,
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .unwrap();
    match rt.answer(&req, None) {
        Response::Ok(env) => {
            let slot = &env.slots["alert"];
            assert!(!slot.noul);
            assert_eq!(slot.value, Some(SlotValue::Choice("yes".to_string())));
        }
        other => panic!("unexpected response: {other:?}"),
    }

    // 3. Test answer_registered with IsotonicCalibrator + DualThresholdPolicy.
    let scores = [0.05, 0.15, 0.30, 0.45, 0.55, 0.70, 0.85, 0.95];
    let iso = fit_isotonic(&scores, &train_labels).unwrap();
    let sol =
        solve_dual_threshold(&scores, &train_labels, &DualThresholdObjective::default()).unwrap();
    let report = evaluate_prior_shift(&scores, &train_labels, 0.5, 0.2, &sol.policy).unwrap();
    assert_eq!(report.shifted_probs.len(), scores.len());
    let batch_shifted =
        adjust_prior_probs(&scores, 0.5, 0.2, &ojas_core::Budget::new(1 << 16)).unwrap();
    assert_eq!(report.shifted_probs, batch_shifted);

    let iso_entry = CalibrationEntry::new(1.0, 0.05, 0.0)
        .with_calibrator(CalibratorSpec::from_isotonic(&iso))
        .with_dual_threshold(DualThresholdSpec::new_unchecked(0.3, 0.7));
    let iso_table = CalibrationTable::new("security-iso").with_family_letters(
        "security.prompt_injection",
        SlotKind::Choice,
        3,
        iso_entry,
    );
    let backend = Arc::new(ScriptedBackend::new(&iso_table, vec![], vec![1.0, 0.0]));
    let backbone = backend.identity().weight_hash.clone();
    let mut reg = HeadRegistry::new();
    let mut slots = BTreeMap::new();
    // Row 0 = [4.0, 0.0], Row 1 = [-4.0, 0.0], Row 2 (noul) = [-10.0, 0.0].
    slots.insert(
        "alert".to_string(),
        HeadMatrix {
            rows: vec![vec![4.0, 0.0], vec![-4.0, 0.0], vec![-10.0, 0.0]],
        },
    );
    reg.insert(RegisteredHead {
        task: "security.prompt_injection".to_string(),
        head_hash: "h-sec".to_string(),
        backbone_hash: backbone,
        feature_dim: 2,
        slots,
    });
    let rt = Runtime::with_backend(backend, iso_table, reg, RenderCaps::DEFAULT).unwrap();
    let reg_req = binary_request("security.prompt_injection", "registered");
    match rt.answer(&reg_req, None) {
        Response::Ok(env) => {
            let slot = &env.slots["alert"];
            assert!(!slot.noul);
            assert_eq!(slot.value, Some(SlotValue::Choice("yes".to_string())));
        }
        other => panic!("unexpected response: {other:?}"),
    }
}

trait DualThresholdSpecExt {
    fn new_unchecked(t_low: f64, t_high: f64) -> Self;
}

impl DualThresholdSpecExt for DualThresholdSpec {
    fn new_unchecked(t_low: f64, t_high: f64) -> Self {
        Self { t_low, t_high }
    }
}

#[test]
fn weighted_conformal_recovers_coverage_under_covariate_shift_and_matches_uniform() {
    let alpha = 0.1;

    // 1. Uniform weights match the exact finite-sample Tibshirani order statistic
    //    k = ceil((1 - alpha) * (n + 1)) (1-indexed), and match split_conformal_nonconformity
    //    identically when method="higher" lands on the same rank (e.g. n = 9, alpha = 0.1).
    let p_gold_9: Vec<f64> = (0..9).map(|i| 0.5 + 0.05 * i as f64).collect();
    let uniform_w_9 = vec![2.5; p_gold_9.len()];
    let unweighted_9 = split_conformal_nonconformity(&p_gold_9, alpha).unwrap();
    let weighted_9 = weighted_conformal_nonconformity(&p_gold_9, &uniform_w_9, 2.5, alpha).unwrap();
    assert!((weighted_9.nonconformity_quantile - unweighted_9).abs() < 1e-12);
    assert!((weighted_9.metadata.effective_sample_size - p_gold_9.len() as f64).abs() < 1e-9);

    let p_gold: Vec<f64> = (0..100).map(|i| 0.5 + 0.004 * i as f64).collect();
    let uniform_w = vec![2.5; p_gold.len()];
    let weighted_uniform =
        weighted_conformal_nonconformity(&p_gold, &uniform_w, 2.5, alpha).unwrap();
    let mut sorted_scores: Vec<f64> = p_gold.iter().map(|p| 1.0 - p).collect();
    sorted_scores.sort_by(f64::total_cmp);
    let expected_idx = ((1.0 - alpha) * (p_gold.len() + 1) as f64).ceil() as usize - 1;
    assert!((weighted_uniform.nonconformity_quantile - sorted_scores[expected_idx]).abs() < 1e-12);
    assert!((weighted_uniform.metadata.effective_sample_size - p_gold.len() as f64).abs() < 1e-9);

    // 2. Covariate shift: calibration split is 80% easy (p_gold ~ 0.92, weight 0.25) and 20% hard
    //    (p_gold ~ 0.55, weight 4.0). Shifted test split is 80% hard and 20% easy.
    let mut cal_p = Vec::new();
    let mut cal_w = Vec::new();
    for i in 0..160 {
        cal_p.push(0.90 + 0.0005 * (i % 20) as f64);
        cal_w.push(0.25);
    }
    for i in 0..40 {
        cal_p.push(0.45 + 0.005 * (i % 20) as f64);
        cal_w.push(4.0);
    }
    let unw_q = split_conformal_nonconformity(&cal_p, alpha).unwrap();
    let unw_cut = 1.0 - unw_q;
    let w_fit = weighted_conformal_nonconformity(&cal_p, &cal_w, 4.0, alpha).unwrap();

    // Evaluate empirical coverage on shifted test split (80% hard, 20% easy).
    let mut test_p = Vec::new();
    for i in 0..40 {
        test_p.push(0.90 + 0.0005 * (i % 20) as f64);
    }
    for i in 0..160 {
        test_p.push(0.45 + 0.005 * (i % 20) as f64);
    }
    let unw_cov = test_p.iter().filter(|&&p| p >= unw_cut).count() as f64 / test_p.len() as f64;
    let w_cov = test_p
        .iter()
        .filter(|&&p| p >= w_fit.probability_cutoff)
        .count() as f64
        / test_p.len() as f64;
    assert!(
        unw_cov < 1.0 - alpha,
        "unweighted cutoff {unw_cut} should under-cover under covariate shift, got {unw_cov}"
    );
    assert!(
        w_cov >= 1.0 - alpha,
        "weighted cutoff {} must recover target coverage >= {}, got {w_cov}",
        w_fit.probability_cutoff,
        1.0 - alpha
    );

    // 3. Persist metadata in CalibrationTable and verify round-trip + validation.
    let tbl = CalibrationTable::new("cov-shift-v1")
        .with_letters(
            SlotKind::Choice,
            3,
            CalibrationEntry::new(1.0, w_fit.probability_cutoff, 0.05),
        )
        .with_weighted_conformal(w_fit.metadata.clone());
    assert!(tbl.validate().is_ok());
    let bytes = serde_json::to_vec(&tbl).unwrap();
    let back: CalibrationTable = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(back.weighted_conformal(), Some(&w_fit.metadata));
    assert_eq!(back.hash(), tbl.hash());
}

#[test]
fn fitted_span_entry_serves_code_defect_class_without_calibration_entry_missing() {
    let mut rows = SpanRows::new();
    for i in 0..30 {
        let mut start = vec![0.0f32; 5];
        let mut end = vec![0.0f32; 5];
        let gs = i % 4;
        let ge = gs;
        start[gs] = 6.0;
        end[ge] = 6.0;
        rows.push(&start, &end, gs, ge).unwrap();
    }
    let span_fit = fit_span_entry(&rows, DEFAULT_ALPHA, DEFAULT_TARGET_PRECISION).unwrap();
    let table = CalibrationTable::new("defect-with-span")
        .with_span(span_fit.entry())
        .with_letters(SlotKind::Choice, 5, CalibrationEntry::new(1.0, 0.1, 0.05));
    assert!(table.validate().is_ok());
    assert!(
        table
            .lookup(Some("code.defect_class"), "span", SlotKind::Span, 5)
            .is_ok()
    );
}

#[test]
fn v2_5slot_career_jd_evaluation_under_test_employer_and_test_time_covariate_shift() {
    use qd_runtime::slot_contract::{CONTRACT_V2_5SLOT, contract_by_id};

    let contract = contract_by_id(CONTRACT_V2_5SLOT).expect("v2-5slot contract registered");
    assert_eq!(contract.slots.len(), 5);

    let alpha = 0.1;
    let mut cal_p = Vec::new();
    let mut employer_weights = Vec::new();
    let mut time_weights = Vec::new();
    for i in 0..80 {
        cal_p.push(0.88 + 0.001 * (i % 10) as f64);
        employer_weights.push(0.3);
        time_weights.push(0.4);
    }
    for i in 0..20 {
        cal_p.push(0.48 + 0.005 * (i % 10) as f64);
        employer_weights.push(3.8);
        time_weights.push(3.4);
    }

    let emp_fit = weighted_conformal_nonconformity(&cal_p, &employer_weights, 3.8, alpha).unwrap();
    let time_fit = weighted_conformal_nonconformity(&cal_p, &time_weights, 3.4, alpha).unwrap();

    let mut table = CalibrationTable::new("career-v2-5slot-shift")
        .with_weighted_conformal(emp_fit.metadata.clone());
    for (idx, entry_spec) in contract.slots.iter().enumerate() {
        let cutoff = if idx % 2 == 0 {
            emp_fit.probability_cutoff
        } else {
            time_fit.probability_cutoff
        };
        table = table.with_family_letters(
            &entry_spec.family,
            SlotKind::Choice,
            entry_spec.probe_rows,
            CalibrationEntry::new(1.0, cutoff, 0.0),
        );
    }
    assert!(table.validate().is_ok());
    assert_eq!(table.weighted_conformal(), Some(&emp_fit.metadata));

    let ctx = b"Role: Staff Systems Engineer. Location: Remote. Sponsorship: Yes. Domain: Infra.";
    for entry_spec in &contract.slots {
        let n_opts = entry_spec.option_count;
        let options: Vec<String> = (0..n_opts).map(|i| format!("opt_{i}")).collect();
        let req_val = json!({
            "schema_version": 1,
            "task": entry_spec.family,
            "context_b64": qd_runtime::b64::encode(ctx),
            "context_len": ctx.len(),
            "question": format!("Classify {}", entry_spec.slot),
            "slots": [{
                "name": entry_spec.slot,
                "type": "choice",
                "options": options,
            }],
            "route": "generic",
        });
        let req = common::validated(&req_val);
        let perm = second_pass_permutation(&req.digest(), &entry_spec.slot, n_opts);
        let mut p1 = vec![-2.0f32; entry_spec.probe_rows];
        p1[0] = 3.0;
        p1[n_opts] = -8.0;
        let mut p2 = vec![0.0f32; entry_spec.probe_rows];
        for (row, &orig) in perm.iter().enumerate() {
            p2[row] = p1[orig];
        }
        p2[n_opts] = p1[n_opts];

        let backend = Arc::new(ScriptedBackend::new(&table, vec![p1, p2], vec![1.0, 0.0]));
        let rt = Runtime::with_backend(
            backend,
            table.clone(),
            HeadRegistry::new(),
            RenderCaps::DEFAULT,
        )
        .unwrap();
        match rt.answer(&req, None) {
            Response::Ok(env) => {
                let slot = &env.slots[&entry_spec.slot];
                assert!(
                    !slot.noul,
                    "family {} should emit confident decision above weighted conformal cutoff",
                    entry_spec.family
                );
                assert_eq!(slot.value, Some(SlotValue::Choice(options[0].clone())));
            }
            other => panic!("unexpected response for {}: {other:?}", entry_spec.family),
        }
    }
}
