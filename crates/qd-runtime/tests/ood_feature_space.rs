//! Feature-space OOD detector tests: `CalibrationTable` validation & hash-binding,
//! `RelativeMahalanobis` and `KnnCosine` scoring, `answer_generic` abstention enforcement,
//! malformed hidden-state refusal, and `SlotIsolationCheck::Ran` preservation.

use qd_runtime::answer::{AnswerContext, answer};
use qd_runtime::backend::{
    BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, SlotQuery, StateSnapshot,
};
use qd_runtime::calibration::{
    CalibrationEntry, CalibrationTable, FeatureOodDetector, PrecisionMatrix,
};
use qd_runtime::context::Context;
use qd_runtime::reference::ReferenceBackend;
use qd_runtime::refusal::{BackendError, QdError};
use qd_runtime::registry::HeadRegistry;
use qd_runtime::render::RenderCaps;
use qd_runtime::schema::{DecisionRequest, HashExpectation, Route, SlotKind, SlotSpec, SlotValue};

struct HiddenScriptedBackend {
    inner: ReferenceBackend,
    identity: BackendIdentity,
    hidden: Vec<f32>,
}

impl HiddenScriptedBackend {
    fn new(table: &CalibrationTable, hidden: Vec<f32>) -> Self {
        let inner = ReferenceBackend::new(true).declaring_calibration(table.hash());
        let mut identity = inner.identity().clone();
        identity.is_model = true;
        identity.state_host_visible = true;
        Self {
            inner,
            identity,
            hidden,
        }
    }
}

impl DecisionBackend for HiddenScriptedBackend {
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
        snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        mode: DecodeMode,
    ) -> Result<Logits, BackendError> {
        // Always produce a high-margin, permutation-consistent choice answer ("alpha")
        // so that only the feature-space OOD detector can trigger abstention.
        let mut values = vec![-8.0f32; query.rows];
        let winner_row = query
            .suffix
            .lines()
            .filter_map(|line| line.split_once(". "))
            .enumerate()
            .find_map(|(idx, (_letter, text))| (text == "alpha").then_some(idx))
            .unwrap_or(0);
        if winner_row < query.rows {
            values[winner_row] = 8.0;
        }
        // Verify read-only mode does not touch snapshot; write-back delegates to inner.
        if mode == DecodeMode::WriteBack {
            let _ = self.inner.decode_slot(snapshot, query, mode)?;
        }
        Ok(Logits {
            kind: query.kind,
            values,
            final_hidden_row: Some(self.hidden.clone()),
        })
    }

    fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
        self.inner.pooled_features(snapshot)
    }
}

fn choice_request() -> DecisionRequest {
    DecisionRequest {
        schema_version: 1,
        task: "openjev.nli".to_string(),
        route: Route::Generic,
        context: Context::from_bytes(b"Premise: water freezes at 0C.".to_vec()),
        question: "Does the premise entail the hypothesis?".to_string(),
        slots: vec![SlotSpec::Choice {
            name: "verdict".to_string(),
            options: vec!["alpha".to_string(), "beta".to_string(), "gamma".to_string()],
        }],
        expect: HashExpectation::default(),
    }
}

fn base_table() -> CalibrationTable {
    CalibrationTable::new("ood-test-v1").with_letters(
        SlotKind::Choice,
        4,
        CalibrationEntry {
            temperature: 1.0,
            conformal_quantile: 0.1,
            noul_margin: 0.05,
            ..Default::default()
        },
    )
}

#[test]
fn calibration_table_hash_binds_feature_ood_and_preserves_legacy_hash() {
    let legacy = base_table();
    let legacy_json = serde_json::to_value(&legacy).unwrap();
    assert!(
        legacy_json.get("feature_ood").is_none(),
        "absent feature_ood must be omitted from canonical JSON"
    );

    let det_a = FeatureOodDetector::RelativeMahalanobis {
        dim: 4,
        mean: vec![0.0, 0.0, 0.0, 0.0],
        precision: PrecisionMatrix::Diagonal {
            diag: vec![1.0, 1.0, 1.0, 1.0],
        },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 4.0,
        conformal_alpha: 0.05,
        calibration_n: 100,
    };
    let with_a = legacy.clone().with_feature_ood(det_a);
    assert!(with_a.validate().is_ok());
    assert_ne!(legacy.hash(), with_a.hash());

    // Round-trip through JSON preserves exact hash.
    let bytes = serde_json::to_vec(&with_a).unwrap();
    let reloaded: CalibrationTable = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(reloaded, with_a);
    assert_eq!(reloaded.hash(), with_a.hash());
}

#[test]
fn calibration_table_validate_refuses_malformed_feature_ood_stats() {
    let bad_cases = vec![
        // Wrong mean length
        FeatureOodDetector::RelativeMahalanobis {
            dim: 4,
            mean: vec![0.0, 0.0],
            precision: PrecisionMatrix::Diagonal { diag: vec![1.0; 4] },
            background_mean: None,
            background_precision: None,
            conformal_threshold: 2.0,
            conformal_alpha: 0.05,
            calibration_n: 10,
        },
        // Non-positive diagonal precision
        FeatureOodDetector::RelativeMahalanobis {
            dim: 2,
            mean: vec![0.0, 0.0],
            precision: PrecisionMatrix::Diagonal {
                diag: vec![1.0, 0.0],
            },
            background_mean: None,
            background_precision: None,
            conformal_threshold: 2.0,
            conformal_alpha: 0.05,
            calibration_n: 10,
        },
        // Unpaired background_mean without background_precision
        FeatureOodDetector::RelativeMahalanobis {
            dim: 2,
            mean: vec![0.0, 0.0],
            precision: PrecisionMatrix::Diagonal {
                diag: vec![1.0, 1.0],
            },
            background_mean: Some(vec![0.0, 0.0]),
            background_precision: None,
            conformal_threshold: 2.0,
            conformal_alpha: 0.05,
            calibration_n: 10,
        },
        // Invalid alpha
        FeatureOodDetector::KnnCosine {
            dim: 2,
            k: 1,
            prototypes: vec![vec![1.0, 0.0]],
            conformal_threshold: 0.2,
            conformal_alpha: 1.0,
            calibration_n: 10,
        },
        // Too few prototypes for k
        FeatureOodDetector::KnnCosine {
            dim: 2,
            k: 3,
            prototypes: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            conformal_threshold: 0.2,
            conformal_alpha: 0.05,
            calibration_n: 10,
        },
        // Zero-norm prototype
        FeatureOodDetector::KnnCosine {
            dim: 2,
            k: 1,
            prototypes: vec![vec![0.0, 0.0]],
            conformal_threshold: 0.2,
            conformal_alpha: 0.05,
            calibration_n: 10,
        },
    ];

    for bad in bad_cases {
        let table = base_table().with_feature_ood(bad);
        assert!(
            table.validate().is_err(),
            "malformed feature_ood must fail validate()"
        );
    }
}

#[test]
fn answer_generic_abstains_on_relative_mahalanobis_ood_and_preserves_slot_isolation() {
    let detector = FeatureOodDetector::RelativeMahalanobis {
        dim: 4,
        mean: vec![1.0, 0.0, 0.0, 0.0],
        precision: PrecisionMatrix::Diagonal {
            diag: vec![2.0, 2.0, 2.0, 2.0],
        },
        background_mean: Some(vec![0.0, 0.0, 0.0, 0.0]),
        background_precision: Some(PrecisionMatrix::Diagonal {
            diag: vec![0.5, 0.5, 0.5, 0.5],
        }),
        conformal_threshold: 3.0,
        conformal_alpha: 0.05,
        calibration_n: 500,
    };
    let table = base_table().with_feature_ood(detector);
    table.validate().unwrap();
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();
    let req = choice_request();

    // In-distribution hidden state near mean -> answers "alpha", not degraded (SlotIsolationCheck::Ran).
    let id_backend = HiddenScriptedBackend::new(&table, vec![1.05, 0.02, -0.01, 0.0]);
    let id_ctx = AnswerContext {
        backend: &id_backend,
        calibration: &table,
        registry: &registry,
        caps: &caps,
        deadline: None,
        degraded: false,
        window: None,
    };
    let id_env = answer(&id_ctx, &req).unwrap();
    assert!(!id_env.degraded, "SlotIsolationCheck must have run");
    let id_slot = &id_env.slots["verdict"];
    assert!(!id_slot.noul);
    assert_eq!(id_slot.value, Some(SlotValue::Choice("alpha".to_string())));

    // OOD hidden state far from mean -> abstains even though logits are high-margin & consistent.
    let ood_backend = HiddenScriptedBackend::new(&table, vec![-3.0, 2.5, 1.5, -2.0]);
    let ood_ctx = AnswerContext {
        backend: &ood_backend,
        calibration: &table,
        registry: &registry,
        caps: &caps,
        deadline: None,
        degraded: false,
        window: None,
    };
    let ood_env = answer(&ood_ctx, &req).unwrap();
    assert!(!ood_env.degraded, "SlotIsolationCheck must have run");
    let ood_slot = &ood_env.slots["verdict"];
    assert!(ood_slot.noul, "OOD hidden state must abstain");
    assert!(ood_slot.value.is_none());
}

#[test]
fn answer_generic_abstains_on_knn_cosine_ood_and_refuses_dim_mismatch() {
    let detector = FeatureOodDetector::KnnCosine {
        dim: 4,
        k: 2,
        prototypes: vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.98, 0.199, 0.0, 0.0],
            vec![0.96, 0.0, 0.28, 0.0],
        ],
        conformal_threshold: 0.15,
        conformal_alpha: 0.05,
        calibration_n: 200,
    };
    let table = base_table().with_feature_ood(detector);
    table.validate().unwrap();
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();
    let req = choice_request();

    // Aligned vector -> low cosine distance -> answered.
    let id_backend = HiddenScriptedBackend::new(&table, vec![0.99, 0.1, 0.05, 0.0]);
    let id_env = answer(
        &AnswerContext {
            backend: &id_backend,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .unwrap();
    assert!(!id_env.slots["verdict"].noul);

    // Orthogonal vector -> cosine distance 1.0 > 0.15 -> abstained.
    let ood_backend = HiddenScriptedBackend::new(&table, vec![0.0, 0.0, 0.0, 1.0]);
    let ood_env = answer(
        &AnswerContext {
            backend: &ood_backend,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .unwrap();
    assert!(ood_env.slots["verdict"].noul);

    // Dimension mismatch -> BackendError::DecodeFailed.
    let bad_backend = HiddenScriptedBackend::new(&table, vec![1.0, 0.0]);
    let err = answer(
        &AnswerContext {
            backend: &bad_backend,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        QdError::Backend(BackendError::DecodeFailed { .. })
    ));
}

/// Flexible test backend for exercising `Choice`, `Score`, `Span`, `answer_registered`, and
/// `job_choice_answer` with explicit control over logits and `Option<Vec<f32>>` hidden rows.
struct RouteOodBackend {
    inner: ReferenceBackend,
    identity: BackendIdentity,
    /// Per-call logits for `decode_slot` (popped in order, falling back to last if exhausted).
    scripted_logits: std::sync::Mutex<std::collections::VecDeque<Vec<f32>>>,
    decode_hidden: Option<Vec<f32>>,
    registered_hidden: Option<Vec<f32>>,
    job_scores: Option<Vec<qd_runtime::choice_head::SlotScore>>,
}

impl RouteOodBackend {
    fn new(
        table: &CalibrationTable,
        scripted_logits: Vec<Vec<f32>>,
        decode_hidden: Option<Vec<f32>>,
        registered_hidden: Option<Vec<f32>>,
        job_scores: Option<Vec<qd_runtime::choice_head::SlotScore>>,
    ) -> Self {
        let inner = ReferenceBackend::new(true).declaring_calibration(table.hash());
        let mut identity = inner.identity().clone();
        identity.is_model = true;
        identity.state_host_visible = true;
        Self {
            inner,
            identity,
            scripted_logits: std::sync::Mutex::new(scripted_logits.into()),
            decode_hidden,
            registered_hidden,
            job_scores,
        }
    }
}

impl DecisionBackend for RouteOodBackend {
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
        let mut q = self.scripted_logits.lock().unwrap();
        let values = if q.len() > 1 {
            q.pop_front().unwrap()
        } else if let Some(front) = q.front() {
            front.clone()
        } else {
            let mut v = vec![-8.0f32; query.rows];
            v[0] = 8.0;
            v
        };
        Ok(Logits {
            kind: query.kind,
            values,
            final_hidden_row: self.decode_hidden.clone(),
        })
    }

    fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
        self.inner.pooled_features(snapshot)
    }

    fn final_hidden_row(
        &self,
        _snapshot: &StateSnapshot,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        Ok(self.registered_hidden.clone())
    }

    fn score_job_slots(
        &self,
        _snapshot: &StateSnapshot,
    ) -> Result<Vec<qd_runtime::choice_head::SlotScore>, BackendError> {
        self.job_scores
            .clone()
            .ok_or_else(|| BackendError::Unavailable {
                detail: "no job scores configured".into(),
            })
    }
}

fn simple_detector() -> FeatureOodDetector {
    FeatureOodDetector::RelativeMahalanobis {
        dim: 4,
        mean: vec![1.0, 0.0, 0.0, 0.0],
        precision: PrecisionMatrix::Diagonal {
            diag: vec![1.0, 1.0, 1.0, 1.0],
        },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 1.0,
        conformal_alpha: 0.05,
        calibration_n: 100,
    }
}

#[test]
fn score_slot_abstains_when_coral_conformal_set_is_empty() {
    use qd_runtime::calibration::calibrate_coral;

    // Top probability is ~0.72 (< 0.95 conformal_quantile), margin is ~0.55 (>= 0.05 noul_margin),
    // and top is bin 2 (index 1 != noul_row 4). Before removing forced `top` insertion in
    // `calibrate_coral`, `cal.set` was `[1]` and the Score slot answered instead of abstaining.
    let entry = CalibrationEntry {
        temperature: 1.0,
        conformal_quantile: 0.95,
        noul_margin: 0.05,
        ..Default::default()
    };
    let logits = vec![4.0f32, 1.5, -1.0, -4.0, -4.0];
    let cal = calibrate_coral("severity", &logits, &entry).unwrap();
    assert_ne!(cal.top, 4);
    assert!(cal.margin >= entry.noul_margin);
    assert!(cal.set.is_empty(), "expected empty CORAL conformal set");

    let table = CalibrationTable::new("coral-empty-set").with_letters(SlotKind::Score, 5, entry);
    let backend = RouteOodBackend::new(&table, vec![logits], None, None, None);
    let req = DecisionRequest {
        schema_version: 1,
        task: "code.severity".to_string(),
        route: Route::Generic,
        context: Context::from_bytes(b"fn f() -> i32 { 1 }\n".to_vec()),
        question: "Rate severity".to_string(),
        slots: vec![SlotSpec::Score {
            name: "severity".to_string(),
            bins: 4,
        }],
        expect: HashExpectation::default(),
    };
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();
    let env = answer(
        &AnswerContext {
            backend: &backend,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .unwrap();
    let slot = &env.slots["severity"];
    assert!(
        slot.noul,
        "Score slot must abstain on empty CORAL conformal set: {slot:?}"
    );
    assert!(slot.value.is_none());
    assert!(slot.conformal_set.is_none());
}

#[test]
fn choice_ood_abstention_reports_symmetric_min_score() {
    use qd_runtime::calibration::calibrate;

    let entry = CalibrationEntry {
        temperature: 1.0,
        conformal_quantile: 0.1,
        noul_margin: 0.05,
        ..Default::default()
    };
    let table = CalibrationTable::new("choice-ood-score")
        .with_letters(SlotKind::Choice, 4, entry.clone())
        .with_feature_ood(simple_detector());

    // Pass 1 has a much higher margin than pass 2; OOD abstention must report
    // `score = cal.margin.min(cal2.margin)`, not `cal.margin`.
    let pass1 = vec![8.0f32, -8.0, -8.0, -8.0];
    let pass2 = vec![1.0f32, 0.0, 0.0, -8.0];
    let cal1 = calibrate("verdict", &pass1, &entry).unwrap();
    let cal2 = calibrate("verdict", &pass2, &entry).unwrap();
    assert!(cal2.margin < cal1.margin);
    let expected_score = cal1.margin.min(cal2.margin);

    let backend = RouteOodBackend::new(
        &table,
        vec![pass1, pass2],
        Some(vec![10.0, 10.0, 10.0, 10.0]), // OOD
        None,
        None,
    );
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();
    let env = answer(
        &AnswerContext {
            backend: &backend,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &choice_request(),
    )
    .unwrap();
    let slot = &env.slots["verdict"];
    assert!(slot.noul);
    assert!(
        (slot.score - expected_score).abs() < 1e-12,
        "Choice OOD must report min(cal.margin, cal2.margin) = {expected_score}, got {}",
        slot.score
    );
}

#[test]
fn all_five_routes_fail_closed_when_feature_ood_configured_and_hidden_missing() {
    use qd_runtime::choice_head::SlotScore;
    use qd_runtime::reference::REFERENCE_FEATURE_DIM;
    use qd_runtime::registry::{HeadMatrix, RegisteredHead};
    use std::collections::BTreeMap;

    let entry = CalibrationEntry {
        temperature: 1.0,
        conformal_quantile: 0.1,
        noul_margin: 0.05,
        ..Default::default()
    };
    let table = CalibrationTable::new("fail-closed-all-routes")
        .with_letters(SlotKind::Choice, 4, entry.clone())
        .with_letters(SlotKind::Score, 5, entry.clone())
        .with_span(entry.clone())
        .with_slot("role_fit", entry)
        .with_feature_ood(simple_detector());
    table.validate().unwrap();
    let caps = RenderCaps::default();

    // 1. Generic Choice with final_hidden_row: None -> DecodeFailed.
    {
        let backend = RouteOodBackend::new(
            &table,
            vec![vec![8.0, -8.0, -8.0, -8.0], vec![8.0, -8.0, -8.0, -8.0]],
            None,
            None,
            None,
        );
        let err = answer(
            &AnswerContext {
                backend: &backend,
                calibration: &table,
                registry: &HeadRegistry::default(),
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &choice_request(),
        )
        .unwrap_err();
        assert!(
            matches!(err, QdError::Backend(BackendError::DecodeFailed { .. })),
            "Choice must fail closed when final_hidden_row is None: {err:?}"
        );
    }

    // 2. Generic Score with final_hidden_row: None -> DecodeFailed.
    {
        let score_req = DecisionRequest {
            schema_version: 1,
            task: "code.severity".to_string(),
            route: Route::Generic,
            context: Context::from_bytes(b"fn f() -> i32 { 1 }\n".to_vec()),
            question: "Rate severity".to_string(),
            slots: vec![SlotSpec::Score {
                name: "severity".to_string(),
                bins: 4,
            }],
            expect: HashExpectation::default(),
        };
        let backend = RouteOodBackend::new(
            &table,
            vec![vec![6.0, 5.0, -5.0, -6.0, -6.0]],
            None,
            None,
            None,
        );
        let err = answer(
            &AnswerContext {
                backend: &backend,
                calibration: &table,
                registry: &HeadRegistry::default(),
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &score_req,
        )
        .unwrap_err();
        assert!(
            matches!(err, QdError::Backend(BackendError::DecodeFailed { .. })),
            "Score must fail closed when final_hidden_row is None: {err:?}"
        );
    }

    // 3. Generic Span with final_hidden_row: None -> DecodeFailed; OOD -> abstain; ID -> answer.
    {
        let span_req = DecisionRequest {
            schema_version: 1,
            task: "code.locate".to_string(),
            route: Route::Generic,
            context: Context::from_bytes(b"line one\nline two\nline three\n".to_vec()),
            question: "Where is the bug?".to_string(),
            slots: vec![SlotSpec::Span {
                name: "loc".to_string(),
            }],
            expect: HashExpectation::default(),
        };
        // Missing hidden row -> DecodeFailed
        let missing_backend = RouteOodBackend::new(
            &table,
            vec![vec![8.0, -8.0, -8.0, -8.0], vec![-8.0, 8.0, -8.0, -8.0]],
            None,
            None,
            None,
        );
        let err = answer(
            &AnswerContext {
                backend: &missing_backend,
                calibration: &table,
                registry: &HeadRegistry::default(),
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &span_req,
        )
        .unwrap_err();
        assert!(
            matches!(err, QdError::Backend(BackendError::DecodeFailed { .. })),
            "Span must fail closed when final_hidden_row is None: {err:?}"
        );

        // OOD hidden row -> abstains
        let ood_backend = RouteOodBackend::new(
            &table,
            vec![vec![8.0, -8.0, -8.0, -8.0], vec![-8.0, 8.0, -8.0, -8.0]],
            Some(vec![10.0, 10.0, 10.0, 10.0]),
            None,
            None,
        );
        let ood_env = answer(
            &AnswerContext {
                backend: &ood_backend,
                calibration: &table,
                registry: &HeadRegistry::default(),
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &span_req,
        )
        .unwrap();
        assert!(ood_env.slots["loc"].noul, "Span must abstain on OOD hidden");

        // ID hidden row -> answers
        let id_backend = RouteOodBackend::new(
            &table,
            vec![vec![8.0, -8.0, -8.0, -8.0], vec![-8.0, 8.0, -8.0, -8.0]],
            Some(vec![1.0, 0.0, 0.0, 0.0]),
            None,
            None,
        );
        let id_env = answer(
            &AnswerContext {
                backend: &id_backend,
                calibration: &table,
                registry: &HeadRegistry::default(),
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &span_req,
        )
        .unwrap();
        assert!(
            !id_env.slots["loc"].noul,
            "Span must answer on ID hidden: {:?}",
            id_env.slots["loc"]
        );
    }

    // 4. Registered route with final_hidden_row: None -> DecodeFailed; OOD -> abstain; ID -> answer.
    {
        let mut reg_req = choice_request();
        reg_req.route = Route::Registered;
        let ref_backend = ReferenceBackend::new(true);
        let backbone = ref_backend.identity().weight_hash.clone();
        // Construct a head matrix whose row 0 strongly beats rows 1..3 for ReferenceBackend's
        // pooled_features (which are deterministic non-zero unit-ish floats).
        let handle = ref_backend.prefill("ignored").unwrap();
        let snap = ref_backend.snapshot(&handle).unwrap();
        let _ = snap;
        // Build a backend to query exact pooled_features for `reg_req`.
        let probe_backend = RouteOodBackend::new(&table, vec![], None, None, None);
        let prompt = qd_runtime::render::render(&reg_req, &caps).unwrap();
        let ph = probe_backend.prefill(&prompt.prefix).unwrap();
        let ps = probe_backend.snapshot(&ph).unwrap();
        let feats = probe_backend.pooled_features(&ps).unwrap();
        let strong_row: Vec<f32> = feats.iter().map(|v| v * 20.0).collect();
        let neg_row: Vec<f32> = feats.iter().map(|v| -v * 20.0).collect();
        let mut slots = BTreeMap::new();
        slots.insert(
            "verdict".to_string(),
            HeadMatrix {
                rows: vec![strong_row, neg_row.clone(), neg_row.clone(), neg_row],
            },
        );
        let mut registry = HeadRegistry::new();
        registry.insert(RegisteredHead {
            task: "openjev.nli".to_string(),
            head_hash: "head-ood".to_string(),
            backbone_hash: backbone,
            feature_dim: REFERENCE_FEATURE_DIM,
            slots,
        });

        // Missing hidden -> DecodeFailed
        let err = answer(
            &AnswerContext {
                backend: &probe_backend,
                calibration: &table,
                registry: &registry,
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &reg_req,
        )
        .unwrap_err();
        assert!(
            matches!(err, QdError::Backend(BackendError::DecodeFailed { .. })),
            "answer_registered must fail closed when final_hidden_row is None: {err:?}"
        );

        // OOD hidden -> abstain
        let ood_backend = RouteOodBackend::new(
            &table,
            vec![],
            None,
            Some(vec![10.0, 10.0, 10.0, 10.0]),
            None,
        );
        let ood_env = answer(
            &AnswerContext {
                backend: &ood_backend,
                calibration: &table,
                registry: &registry,
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &reg_req,
        )
        .unwrap();
        assert!(
            ood_env.slots["verdict"].noul,
            "answer_registered must abstain on OOD hidden"
        );

        // ID hidden -> answer
        let id_backend =
            RouteOodBackend::new(&table, vec![], None, Some(vec![1.0, 0.0, 0.0, 0.0]), None);
        let id_env = answer(
            &AnswerContext {
                backend: &id_backend,
                calibration: &table,
                registry: &registry,
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &reg_req,
        )
        .unwrap();
        assert!(
            !id_env.slots["verdict"].noul,
            "answer_registered must answer on ID hidden: {:?}",
            id_env.slots["verdict"]
        );
    }

    // 5. job_choice_answer with final_hidden_row: None -> DecodeFailed; OOD -> abstain; ID -> answer.
    {
        let job_req = DecisionRequest {
            schema_version: 1,
            task: "job.triage".to_string(),
            route: Route::Generic,
            context: Context::from_bytes(b"Senior Rust Systems Engineer\n".to_vec()),
            question: "Role fit?".to_string(),
            slots: vec![SlotSpec::Choice {
                name: "role_fit".to_string(),
                options: vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()],
            }],
            expect: HashExpectation::default(),
        };
        let make_score = |hidden: Option<Vec<f32>>| {
            vec![SlotScore {
                slot: "role_fit".to_string(),
                logits: vec![8.0, -8.0, -8.0, -8.0, -8.0, -8.0],
                temperature: 1.0,
                final_hidden_row: hidden,
            }]
        };

        // Missing hidden -> DecodeFailed
        let missing_backend =
            RouteOodBackend::new(&table, vec![], None, None, Some(make_score(None)));
        let err = answer(
            &AnswerContext {
                backend: &missing_backend,
                calibration: &table,
                registry: &HeadRegistry::default(),
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &job_req,
        )
        .unwrap_err();
        assert!(
            matches!(err, QdError::Backend(BackendError::DecodeFailed { .. })),
            "job_choice_answer must fail closed when final_hidden_row is None: {err:?}"
        );

        // OOD hidden -> abstain
        let ood_backend = RouteOodBackend::new(
            &table,
            vec![],
            None,
            None,
            Some(make_score(Some(vec![10.0, 10.0, 10.0, 10.0]))),
        );
        let ood_env = answer(
            &AnswerContext {
                backend: &ood_backend,
                calibration: &table,
                registry: &HeadRegistry::default(),
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &job_req,
        )
        .unwrap();
        assert!(
            ood_env.slots["role_fit"].noul,
            "job_choice_answer must abstain on OOD hidden"
        );

        // ID hidden -> answer
        let id_backend = RouteOodBackend::new(
            &table,
            vec![],
            None,
            None,
            Some(make_score(Some(vec![1.0, 0.0, 0.0, 0.0]))),
        );
        let id_env = answer(
            &AnswerContext {
                backend: &id_backend,
                calibration: &table,
                registry: &HeadRegistry::default(),
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &job_req,
        )
        .unwrap();
        assert!(
            !id_env.slots["role_fit"].noul,
            "job_choice_answer must answer on ID hidden: {:?}",
            id_env.slots["role_fit"]
        );
    }
}

#[test]
fn choice_two_pass_checks_second_hidden_fails_closed_and_returns_symmetric_score() {
    use qd_runtime::calibration::calibrate;
    use qd_runtime::render::second_pass_permutation;

    type ScriptedDecode = (Vec<f32>, Option<Vec<f32>>);

    struct TwoPassHiddenBackend {
        inner: ReferenceBackend,
        identity: BackendIdentity,
        decodes: std::sync::Mutex<std::collections::VecDeque<ScriptedDecode>>,
    }

    impl TwoPassHiddenBackend {
        fn new(table: &CalibrationTable, decodes: Vec<ScriptedDecode>) -> Self {
            let inner = ReferenceBackend::new(true).declaring_calibration(table.hash());
            let mut identity = inner.identity().clone();
            identity.is_model = true;
            identity.state_host_visible = true;
            Self {
                inner,
                identity,
                decodes: std::sync::Mutex::new(decodes.into()),
            }
        }
    }

    impl DecisionBackend for TwoPassHiddenBackend {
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
            let (values, final_hidden_row) = self
                .decodes
                .lock()
                .unwrap()
                .pop_front()
                .expect("scripted decode exhausted");
            Ok(Logits {
                kind: query.kind,
                values,
                final_hidden_row,
            })
        }

        fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
            self.inner.pooled_features(snapshot)
        }
    }

    let entry = CalibrationEntry::new(1.0, 0.1, 0.05);
    let table = CalibrationTable::new("choice-sym-ood")
        .with_letters(SlotKind::Choice, 4, entry.clone())
        .with_feature_ood(simple_detector());
    table.validate().unwrap();

    let req = choice_request();
    let perm = second_pass_permutation(&req.digest(), "verdict", 3);
    // Pass 1 picks option 0 ("alpha") with high margin; pass 2 agrees on "alpha" at its permuted
    // position with a strictly smaller margin so min(cal.margin, cal2.margin) == cal2.margin.
    let pass1_logits = vec![8.0f32, -8.0, -8.0, -8.0];
    let pass2_winner = perm.iter().position(|&orig| orig == 0).unwrap();
    let mut pass2_logits = vec![0.0f32; 4];
    pass2_logits[pass2_winner] = 2.0;

    let cal1 = calibrate("verdict", &pass1_logits, &entry).unwrap();
    let cal2 = calibrate("verdict", &pass2_logits, &entry).unwrap();
    let expected_score = cal1.margin.min(cal2.margin);
    assert!(cal2.margin < cal1.margin);

    let id_vec = vec![1.0f32, 0.0, 0.0, 0.0];
    let ood_vec = vec![1.0f32, 4.0, 0.0, 0.0];
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();

    // Case 1: pass 1 is ID, pass 2 is OOD -> abstains with symmetric score = min(cal1, cal2).
    let backend = TwoPassHiddenBackend::new(
        &table,
        vec![
            (pass1_logits.clone(), Some(id_vec.clone())),
            (pass2_logits.clone(), Some(ood_vec)),
        ],
    );
    let env = answer(
        &AnswerContext {
            backend: &backend,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .unwrap();
    let slot = &env.slots["verdict"];
    assert!(slot.noul, "OOD on pass 2 must abstain");
    assert!(slot.value.is_none());
    assert!(
        (slot.score - expected_score).abs() < 1e-12,
        "expected symmetric score {expected_score}, got {}",
        slot.score
    );

    // Case 2: pass 1 is ID, pass 2 omits final_hidden_row -> fails closed with DecodeFailed.
    let backend = TwoPassHiddenBackend::new(
        &table,
        vec![(pass1_logits, Some(id_vec)), (pass2_logits, None)],
    );
    let err = answer(
        &AnswerContext {
            backend: &backend,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .unwrap_err();
    assert!(
        matches!(err, QdError::Backend(BackendError::DecodeFailed { .. })),
        "Choice must fail closed with DecodeFailed when pass 2 final_hidden_row is None: {err:?}"
    );
}

/// Scripted Choice backend that returns a distinct `Option<Vec<f32>>` hidden row on each
/// `decode_slot` pass while always agreeing on `"alpha"` with high margin.
struct PerPassHiddenBackend {
    inner: ReferenceBackend,
    identity: BackendIdentity,
    hiddens: std::sync::Mutex<std::collections::VecDeque<Option<Vec<f32>>>>,
}

impl PerPassHiddenBackend {
    fn new(table: &CalibrationTable, hiddens: Vec<Option<Vec<f32>>>) -> Self {
        let inner = ReferenceBackend::new(true).declaring_calibration(table.hash());
        let mut identity = inner.identity().clone();
        identity.is_model = true;
        identity.state_host_visible = true;
        Self {
            inner,
            identity,
            hiddens: std::sync::Mutex::new(hiddens.into()),
        }
    }
}

impl DecisionBackend for PerPassHiddenBackend {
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
        let mut values = vec![-8.0f32; query.rows];
        let winner_row = query
            .suffix
            .lines()
            .filter_map(|line| line.split_once(". "))
            .enumerate()
            .find_map(|(idx, (_letter, text))| (text == "alpha").then_some(idx))
            .unwrap_or(0);
        if winner_row < query.rows {
            values[winner_row] = 8.0;
        }
        let mut q = self.hiddens.lock().unwrap();
        let final_hidden_row = q.pop_front().flatten();
        Ok(Logits {
            kind: query.kind,
            values,
            final_hidden_row,
        })
    }

    fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
        self.inner.pooled_features(snapshot)
    }
}

#[test]
fn choice_second_pass_ood_abstains_and_missing_second_pass_hidden_fails_closed() {
    let table = base_table().with_feature_ood(simple_detector());
    table.validate().unwrap();
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();
    let req = choice_request();

    // Pass 1 is in-distribution, pass 2 is OOD -> must abstain instead of answering "alpha".
    let second_ood_backend = PerPassHiddenBackend::new(
        &table,
        vec![
            Some(vec![1.0, 0.0, 0.0, 0.0]),
            Some(vec![10.0, 10.0, 10.0, 10.0]),
        ],
    );
    let env = answer(
        &AnswerContext {
            backend: &second_ood_backend,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .unwrap();
    assert!(!env.degraded, "SlotIsolationCheck must have run");
    let slot = &env.slots["verdict"];
    assert!(
        slot.noul,
        "Choice must abstain when pass 1 is ID and pass 2 is OOD: {slot:?}"
    );
    assert!(slot.value.is_none());

    // Pass 1 is in-distribution, pass 2 omits final_hidden_row -> must fail closed with DecodeFailed.
    let second_missing_backend =
        PerPassHiddenBackend::new(&table, vec![Some(vec![1.0, 0.0, 0.0, 0.0]), None]);
    let err = answer(
        &AnswerContext {
            backend: &second_missing_backend,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .unwrap_err();
    assert!(
        matches!(err, QdError::Backend(BackendError::DecodeFailed { .. })),
        "Choice must fail closed when pass 2 omits final_hidden_row: {err:?}"
    );

    // Pass 1 is OOD, pass 2 omits final_hidden_row -> must NOT short-circuit; must fail closed.
    let no_short_circuit_backend =
        PerPassHiddenBackend::new(&table, vec![Some(vec![10.0, 10.0, 10.0, 10.0]), None]);
    let err = answer(
        &AnswerContext {
            backend: &no_short_circuit_backend,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .unwrap_err();
    assert!(
        matches!(err, QdError::Backend(BackendError::DecodeFailed { .. })),
        "Choice must check pass 2 without short-circuiting when pass 1 is OOD: {err:?}"
    );
}
