//! Integration tests for unified post-hoc calibration (pluggable calibrators,
//! dual thresholds, per-class thresholds, shift-aware conformal modes) and
//! `code.defect_class` span serving.

use std::collections::BTreeMap;
use std::sync::Arc;

use qd_runtime::calibration::{
    CalibrationEntry, CalibrationTable, Calibrator, ConfidenceBand, ConformalMode, calibrate,
};
use qd_runtime::calibration_fit::{
    CalibratorKind, ConformalKind, FitOptions, LetterRows, fit_class_thresholds,
    fit_dual_thresholds, fit_entry_with_options,
};
use qd_runtime::reference::ReferenceBackend;
use qd_runtime::refusal::Refusal;
use qd_runtime::registry::HeadRegistry;
use qd_runtime::render::RenderCaps;
use qd_runtime::runtime::Runtime;
use qd_runtime::schema::{DecisionRequest, Response, SlotKind};
use qd_runtime::wire::{Incoming, parse_line};
use serde_json::json;

fn parse_req(value: serde_json::Value) -> DecisionRequest {
    match parse_line(&serde_json::to_vec(&value).expect("serializes")) {
        Ok(Incoming::Request(req)) => *req,
        other => panic!("request not accepted: {other:?}"),
    }
}

fn runtime_with_table(table: CalibrationTable) -> Runtime {
    Runtime::with_backend(
        Arc::new(ReferenceBackend::new(true).declaring_calibration(table.hash())),
        table,
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("runtime assembles")
}

#[test]
fn defect_class_span_serves_when_fitted_and_refuses_when_missing() {
    let context = b"file: math.py\n\n@@ -1,2 +1,2 @@\n def divide(a, b):\n-    return a + b\n+    return a / b\n";
    let req = parse_req(json!({
        "schema_version": 1,
        "task": "code.defect_class",
        "context_b64": qd_runtime::b64::encode(context),
        "context_len": context.len(),
        "question": "Locate the defective line and classify the defect.",
        "slots": [
            {"name": "defect", "type": "choice",
             "options": ["zero_div", "null_deref", "off_by_one", "none"]},
            {"name": "location", "type": "span"}
        ],
        "route": "generic"
    }));

    // Table without a span entry must refuse with CalibrationEntryMissing.
    let no_span = CalibrationTable::new("no-span").with_letters(
        SlotKind::Choice,
        5,
        CalibrationEntry::new(1.0, 0.2, 0.05),
    );
    let rt_missing = runtime_with_table(no_span);
    match rt_missing.answer(&req, None) {
        Response::Refused(env) => assert!(
            matches!(env.refusal, Refusal::CalibrationEntryMissing { .. }),
            "expected CalibrationEntryMissing, got {:?}",
            env.refusal
        ),
        other => panic!("expected refusal when span entry missing, got {other:?}"),
    }

    // Table with a fitted span entry serves the request cleanly.
    let mut span_entry = CalibrationEntry::new(1.15, 0.12, 0.02);
    span_entry.calibrator = Calibrator::Platt {
        slope: 1.05,
        intercept: -0.02,
    };
    let with_span = CalibrationTable::new("with-span")
        .with_letters(SlotKind::Choice, 5, CalibrationEntry::new(1.0, 0.2, 0.05))
        .with_span(span_entry);
    let rt_ok = runtime_with_table(with_span);
    match rt_ok.answer(&req, None) {
        Response::Ok(ans) => {
            assert_eq!(ans.slots.len(), 2);
            assert!(ans.slots.contains_key("defect"));
            assert!(ans.slots.contains_key("location"));
        }
        other => panic!("expected Ok response with fitted span entry, got {other:?}"),
    }
}

#[test]
fn generic_route_abstains_via_dual_and_class_thresholds() {
    let context = b"fn check() -> bool { true }\n";
    let req = parse_req(json!({
        "schema_version": 1,
        "task": "security.triage",
        "context_b64": qd_runtime::b64::encode(context),
        "context_len": context.len(),
        "question": "Classify the security severity.",
        "slots": [
            {"name": "severity", "type": "choice",
             "options": ["critical", "high", "medium", "low"]}
        ],
        "route": "generic"
    }));

    // Dual thresholds where t_low=0.05, t_high=0.999 force abstention on typical
    // reference-backend logits even with noul_margin=0.0.
    let mut dual_entry = CalibrationEntry::new(1.0, 0.05, 0.0);
    dual_entry.t_low = Some(0.05);
    dual_entry.t_high = Some(0.999);
    let table = CalibrationTable::new("dual-abstain").with_letters(SlotKind::Choice, 5, dual_entry);
    let rt = runtime_with_table(table);
    match rt.answer(&req, None) {
        Response::Ok(ans) => {
            let slot = ans.slots.get("severity").expect("severity slot");
            assert!(
                slot.noul,
                "dual thresholds (t_high=0.999) must trigger abstention (noul)"
            );
        }
        other => panic!("expected Ok response, got {other:?}"),
    }

    // Per-class threshold on all classes above 0.999 also triggers abstention.
    let mut class_entry = CalibrationEntry::new(1.0, 0.05, 0.0);
    let mut cutoffs = BTreeMap::new();
    for c in 0..5 {
        cutoffs.insert(c.to_string(), 0.999);
    }
    class_entry.class_thresholds = cutoffs;
    let table2 =
        CalibrationTable::new("class-abstain").with_letters(SlotKind::Choice, 5, class_entry);
    let rt2 = runtime_with_table(table2);
    match rt2.answer(&req, None) {
        Response::Ok(ans) => {
            let slot = ans.slots.get("severity").expect("severity slot");
            assert!(
                slot.noul,
                "per-class threshold above top probability must trigger abstention (noul)"
            );
        }
        other => panic!("expected Ok response, got {other:?}"),
    }
}

#[test]
fn fit_extended_modes_roundtrip_and_preserve_hash() {
    let mut rows = LetterRows::new(4).unwrap();
    for i in 0..60 {
        let g = i % 4;
        let mut logits = [0.1f32, 0.2, 0.15, 0.05];
        if i % 5 == 0 {
            logits[(g + 1) % 4] += 1.2;
        } else {
            logits[g] += 2.2;
        }
        rows.push(&logits, g).unwrap();
    }

    for (cal, conf) in [
        (CalibratorKind::Platt, ConformalKind::Weighted),
        (CalibratorKind::IsotonicPava, ConformalKind::Adaptive),
        (CalibratorKind::Temperature, ConformalKind::Split),
    ] {
        let weights = if conf == ConformalKind::Weighted {
            Some((0..rows.len()).map(|i| 1.0 + (i % 3) as f64).collect())
        } else {
            None
        };
        let opts = FitOptions {
            calibrator: cal,
            conformal: conf,
            weights,
        };
        let mut fitted = fit_entry_with_options(&rows, 0.1, 0.85, &opts).expect("fit succeeds");
        // Dual and per-class thresholds: PR #50's fitters, read through the fitted calibrator.
        let (t_low, t_high) =
            fit_dual_thresholds(&rows, &fitted.entry, 0.6, 0.85).expect("dual thresholds");
        let classes = fit_class_thresholds(&rows, &fitted.entry, 0.8, 3).expect("class thresholds");
        fitted.entry = fitted
            .entry
            .with_dual_thresholds(Some(t_low), Some(t_high))
            .with_class_thresholds(classes);
        CalibrationTable::new("check")
            .with_letters(SlotKind::Choice, 4, fitted.entry.clone())
            .validate()
            .expect("fitted entry valid");

        match conf {
            ConformalKind::Weighted => assert!(matches!(
                fitted.entry.conformal_mode,
                ConformalMode::Weighted { .. }
            )),
            ConformalKind::Adaptive => assert!(matches!(
                fitted.entry.conformal_mode,
                ConformalMode::Adaptive { .. }
            )),
            ConformalKind::Split => {
                assert_eq!(fitted.entry.conformal_mode, ConformalMode::Split)
            }
        }

        let table = CalibrationTable::new("extended-fit").with_letters(
            SlotKind::Choice,
            4,
            fitted.entry.clone(),
        );
        let bytes = serde_json::to_vec(&table).expect("serialize");
        let parsed: CalibrationTable = serde_json::from_slice(&bytes).expect("deserialize");
        assert_eq!(parsed.hash(), table.hash());

        let cal_out = calibrate("test", rows.row(0), &fitted.entry).expect("calibrate");
        assert!((cal_out.probs.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let p_top = cal_out.probs[cal_out.top];
        // Every band under `t_high` abstains (PR #50's rule).
        if fitted.entry.classify_band(p_top) != ConfidenceBand::High {
            assert!(
                fitted
                    .entry
                    .should_abstain(p_top, cal_out.margin, None, cal_out.top)
            );
        }
    }
}
