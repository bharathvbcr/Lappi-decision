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
        CalibrationEntry::new(1.0, 0.1, 0.05),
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

#[test]
fn choice_ood_abstention_returns_symmetric_min_score_and_none_hidden_fails_closed() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct AsymmetricHiddenBackend {
        inner: ReferenceBackend,
        identity: BackendIdentity,
        hidden: Option<Vec<f32>>,
        call: AtomicUsize,
    }

    impl AsymmetricHiddenBackend {
        fn new(table: &CalibrationTable, hidden: Option<Vec<f32>>) -> Self {
            let inner = ReferenceBackend::new(true).declaring_calibration(table.hash());
            let mut identity = inner.identity().clone();
            identity.is_model = true;
            identity.state_host_visible = true;
            Self {
                inner,
                identity,
                hidden,
                call: AtomicUsize::new(0),
            }
        }
    }

    impl DecisionBackend for AsymmetricHiddenBackend {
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
            let idx = self.call.fetch_add(1, Ordering::SeqCst);
            let mut values = vec![-2.0f32; query.rows];
            let winner_row = query
                .suffix
                .lines()
                .filter_map(|line| line.split_once(". "))
                .enumerate()
                .find_map(|(i, (_letter, text))| (text == "alpha").then_some(i))
                .unwrap_or(0);
            // Pass 1 has much higher margin than pass 2 so min(cal1.margin, cal2.margin) < cal1.margin.
            values[winner_row] = if idx.is_multiple_of(2) { 8.0 } else { 0.5 };
            Ok(Logits {
                kind: query.kind,
                values,
                final_hidden_row: self.hidden.clone(),
            })
        }
        fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
            self.inner.pooled_features(snapshot)
        }
    }

    let detector = FeatureOodDetector::RelativeMahalanobis {
        dim: 4,
        mean: vec![1.0, 0.0, 0.0, 0.0],
        precision: PrecisionMatrix::Diagonal {
            diag: vec![2.0, 2.0, 2.0, 2.0],
        },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 3.0,
        conformal_alpha: 0.05,
        calibration_n: 500,
    };
    let table = base_table().with_feature_ood(detector);
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();
    let req = choice_request();

    // 1. OOD hidden row -> must abstain with symmetric min score (< 0.95), NOT pass-1 cal.margin (~0.9999).
    let ood_backend = AsymmetricHiddenBackend::new(&table, Some(vec![-5.0, 5.0, 5.0, -5.0]));
    let env = answer(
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
    let slot = &env.slots["verdict"];
    assert!(slot.noul, "OOD must abstain");
    assert!(
        slot.score < 0.90,
        "Choice OOD abstention must return symmetric min score, got {}",
        slot.score
    );

    // 2. final_hidden_row: None with feature_ood configured -> must fail closed (abstain).
    let none_backend = AsymmetricHiddenBackend::new(&table, None);
    let env_none = answer(
        &AnswerContext {
            backend: &none_backend,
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
    assert!(
        env_none.slots["verdict"].noul,
        "feature_ood configured with final_hidden_row: None must fail closed"
    );
}

#[test]
fn score_slot_abstains_on_coral_empty_conformal_set_and_none_hidden_fails_closed() {
    struct ScoreScriptedBackend {
        inner: ReferenceBackend,
        identity: BackendIdentity,
        logits: Vec<f32>,
        hidden: Option<Vec<f32>>,
    }

    impl ScoreScriptedBackend {
        fn new(table: &CalibrationTable, logits: Vec<f32>, hidden: Option<Vec<f32>>) -> Self {
            let inner = ReferenceBackend::new(true).declaring_calibration(table.hash());
            let mut identity = inner.identity().clone();
            identity.is_model = true;
            identity.state_host_visible = true;
            Self {
                inner,
                identity,
                logits,
                hidden,
            }
        }
    }

    impl DecisionBackend for ScoreScriptedBackend {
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
            Ok(Logits {
                kind: query.kind,
                values: self.logits.clone(),
                final_hidden_row: self.hidden.clone(),
            })
        }
        fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
            self.inner.pooled_features(snapshot)
        }
    }

    let score_req = DecisionRequest {
        schema_version: 1,
        task: "openjev.severity".to_string(),
        route: Route::Generic,
        context: Context::from_bytes(b"Error log: minor warning.".to_vec()),
        question: "Rate severity 1..4.".to_string(),
        slots: vec![SlotSpec::Score {
            name: "severity".to_string(),
            bins: 4,
        }],
        expect: HashExpectation::default(),
    };
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();

    // 1. CORAL with high conformal_quantile (0.9) and uncertain logits -> empty set -> abstains.
    let coral_table = CalibrationTable::new("coral-empty-test").with_letters(
        SlotKind::Score,
        5,
        CalibrationEntry::new(1.0, 0.9, 0.0),
    );
    let unc_backend =
        ScoreScriptedBackend::new(&coral_table, vec![0.1, 0.0, -0.1, -0.2, -0.3], None);
    let env_empty = answer(
        &AnswerContext {
            backend: &unc_backend,
            calibration: &coral_table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &score_req,
    )
    .unwrap();
    assert!(
        env_empty.slots["severity"].noul,
        "Score slot must abstain when calibrate_coral returns an empty conformal set"
    );

    // 2. Score slot with feature_ood configured and final_hidden_row: None -> fails closed even on confident logits.
    let detector = FeatureOodDetector::RelativeMahalanobis {
        dim: 4,
        mean: vec![1.0, 0.0, 0.0, 0.0],
        precision: PrecisionMatrix::Diagonal { diag: vec![2.0; 4] },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 3.0,
        conformal_alpha: 0.05,
        calibration_n: 500,
    };
    let ood_table = CalibrationTable::new("score-ood-test")
        .with_letters(SlotKind::Score, 5, CalibrationEntry::new(1.0, 0.1, 0.05))
        .with_feature_ood(detector);
    let none_backend =
        ScoreScriptedBackend::new(&ood_table, vec![8.0, -4.0, -4.0, -4.0, -4.0], None);
    let env_none = answer(
        &AnswerContext {
            backend: &none_backend,
            calibration: &ood_table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &score_req,
    )
    .unwrap();
    assert!(
        env_none.slots["severity"].noul,
        "Score slot must fail closed when feature_ood is configured and final_hidden_row is None"
    );
}

#[test]
fn span_slot_enforces_feature_ood_and_fails_closed_when_hidden_none() {
    struct SpanScriptedBackend {
        inner: ReferenceBackend,
        identity: BackendIdentity,
        hidden: Option<Vec<f32>>,
    }

    impl SpanScriptedBackend {
        fn new(table: &CalibrationTable, hidden: Option<Vec<f32>>) -> Self {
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

    impl DecisionBackend for SpanScriptedBackend {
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
            // Valid span: line 1..=2 (row 0..=1).
            let target = match query.kind {
                qd_runtime::backend::QueryKind::PointerStart => 0,
                qd_runtime::backend::QueryKind::PointerEnd => 1.min(query.rows.saturating_sub(2)),
                _ => 0,
            };
            values[target] = 8.0;
            Ok(Logits {
                kind: query.kind,
                values,
                final_hidden_row: self.hidden.clone(),
            })
        }
        fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
            self.inner.pooled_features(snapshot)
        }
    }

    let detector = FeatureOodDetector::RelativeMahalanobis {
        dim: 4,
        mean: vec![1.0, 0.0, 0.0, 0.0],
        precision: PrecisionMatrix::Diagonal { diag: vec![2.0; 4] },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 3.0,
        conformal_alpha: 0.05,
        calibration_n: 500,
    };
    let table = CalibrationTable::new("span-ood-test")
        .with_span(CalibrationEntry::new(1.0, 0.1, 0.05))
        .with_feature_ood(detector);
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();
    let req = DecisionRequest {
        schema_version: 1,
        task: "openjev.span".to_string(),
        route: Route::Generic,
        context: Context::from_bytes(b"line one\nline two\nline three".to_vec()),
        question: "Which lines?".to_string(),
        slots: vec![SlotSpec::Span {
            name: "evidence".to_string(),
        }],
        expect: HashExpectation::default(),
    };

    // ID hidden -> answers span 1..=2.
    let id_backend = SpanScriptedBackend::new(&table, Some(vec![1.0, 0.0, 0.0, 0.0]));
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
    assert!(!id_env.slots["evidence"].noul);

    // OOD hidden -> abstains.
    let ood_backend = SpanScriptedBackend::new(&table, Some(vec![-5.0, 5.0, 5.0, -5.0]));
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
    assert!(ood_env.slots["evidence"].noul);

    // None hidden -> fails closed.
    let none_backend = SpanScriptedBackend::new(&table, None);
    let none_env = answer(
        &AnswerContext {
            backend: &none_backend,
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
    assert!(none_env.slots["evidence"].noul);
}

#[test]
fn registered_route_enforces_feature_ood_on_pooled_features() {
    use qd_runtime::registry::{HeadMatrix, RegisteredHead};
    use std::collections::BTreeMap;

    struct PooledScriptedBackend {
        inner: ReferenceBackend,
        identity: BackendIdentity,
        features: Vec<f32>,
    }

    impl PooledScriptedBackend {
        fn new(table: &CalibrationTable, features: Vec<f32>) -> Self {
            let inner = ReferenceBackend::new(true).declaring_calibration(table.hash());
            let mut identity = inner.identity().clone();
            identity.is_model = true;
            identity.state_host_visible = true;
            Self {
                inner,
                identity,
                features,
            }
        }
    }

    impl DecisionBackend for PooledScriptedBackend {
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
            self.inner.decode_slot(snapshot, query, mode)
        }
        fn pooled_features(&self, _snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
            Ok(self.features.clone())
        }
    }

    let detector = FeatureOodDetector::RelativeMahalanobis {
        dim: 4,
        mean: vec![1.0, 0.0, 0.0, 0.0],
        precision: PrecisionMatrix::Diagonal { diag: vec![2.0; 4] },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 3.0,
        conformal_alpha: 0.05,
        calibration_n: 500,
    };
    let table = CalibrationTable::new("reg-ood-test")
        .with_letters(SlotKind::Choice, 3, CalibrationEntry::new(1.0, 0.1, 0.05))
        .with_feature_ood(detector);

    let id_backend = PooledScriptedBackend::new(&table, vec![1.0, 0.0, 0.0, 0.0]);
    let mut slots_map = BTreeMap::new();
    slots_map.insert(
        "verdict".to_string(),
        HeadMatrix {
            // Strongly favors row 0 for both ID ([1,0,0,0]) and OOD ([-5,5,5,-5]) vectors
            // (dot product +8 vs -8 on ID, +50 vs -50 on OOD) so only feature_ood triggers abstention.
            rows: vec![
                vec![8.0, 10.0, 10.0, 0.0],
                vec![-8.0, -10.0, -10.0, 0.0],
                vec![-8.0, -10.0, -10.0, 0.0],
            ],
        },
    );
    let mut registry = HeadRegistry::default();
    registry.insert(RegisteredHead {
        task: "openjev.nli".to_string(),
        head_hash: "head-reg-ood-test".to_string(),
        backbone_hash: id_backend.identity().weight_hash.clone(),
        feature_dim: 4,
        slots: slots_map,
    });
    let caps = RenderCaps::default();
    let req = DecisionRequest {
        schema_version: 1,
        task: "openjev.nli".to_string(),
        route: Route::Registered,
        context: Context::from_bytes(b"Premise: water freezes at 0C.".to_vec()),
        question: "Verdict?".to_string(),
        slots: vec![SlotSpec::Choice {
            name: "verdict".to_string(),
            options: vec!["yes".to_string(), "no".to_string()],
        }],
        expect: HashExpectation::default(),
    };

    // ID pooled features -> answered.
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

    // OOD pooled features -> abstained.
    let ood_backend = PooledScriptedBackend::new(&table, vec![-5.0, 5.0, 5.0, -5.0]);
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
}

#[test]
fn job_choice_route_enforces_feature_ood_and_fails_closed_when_hidden_none() {
    use qd_runtime::choice_head::SlotScore;

    struct JobChoiceScriptedBackend {
        inner: ReferenceBackend,
        identity: BackendIdentity,
        hidden: Option<Vec<f32>>,
    }

    impl JobChoiceScriptedBackend {
        fn new(table: &CalibrationTable, hidden: Option<Vec<f32>>) -> Self {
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

    impl DecisionBackend for JobChoiceScriptedBackend {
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
            self.inner.decode_slot(snapshot, query, mode)
        }
        fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
            self.inner.pooled_features(snapshot)
        }
        fn score_job_slots(
            &self,
            _snapshot: &StateSnapshot,
        ) -> Result<Vec<SlotScore>, BackendError> {
            Ok(vec![SlotScore {
                slot: "work_mode".to_string(),
                logits: vec![8.0, -4.0, -4.0, -4.0],
                temperature: 1.0,
                final_hidden_row: self.hidden.clone(),
            }])
        }
    }

    let detector = FeatureOodDetector::RelativeMahalanobis {
        dim: 4,
        mean: vec![1.0, 0.0, 0.0, 0.0],
        precision: PrecisionMatrix::Diagonal { diag: vec![2.0; 4] },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 3.0,
        conformal_alpha: 0.05,
        calibration_n: 500,
    };
    let table = CalibrationTable::new("job-ood-test")
        .with_letters(SlotKind::Choice, 4, CalibrationEntry::new(1.0, 0.1, 0.05))
        .with_feature_ood(detector);
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();
    let req = DecisionRequest {
        schema_version: 1,
        task: "openjev.job".to_string(),
        route: Route::Generic,
        context: Context::from_bytes(b"Fully remote senior Rust role.".to_vec()),
        question: "What is the work mode?".to_string(),
        slots: vec![SlotSpec::Choice {
            name: "work_mode".to_string(),
            options: vec![
                "remote".to_string(),
                "hybrid".to_string(),
                "onsite".to_string(),
            ],
        }],
        expect: HashExpectation::default(),
    };

    // ID hidden -> answers "remote".
    let id_backend = JobChoiceScriptedBackend::new(&table, Some(vec![1.0, 0.0, 0.0, 0.0]));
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
    assert!(!id_env.slots["work_mode"].noul);
    assert_eq!(
        id_env.slots["work_mode"].value,
        Some(SlotValue::Choice("remote".to_string()))
    );

    // OOD hidden -> abstains.
    let ood_backend = JobChoiceScriptedBackend::new(&table, Some(vec![-5.0, 5.0, 5.0, -5.0]));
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
    assert!(ood_env.slots["work_mode"].noul);

    // None hidden -> fails closed.
    let none_backend = JobChoiceScriptedBackend::new(&table, None);
    let none_env = answer(
        &AnswerContext {
            backend: &none_backend,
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
    assert!(none_env.slots["work_mode"].noul);
}

#[test]
fn dual_thresholds_abstain_between_t_low_and_t_high_at_runtime() {
    use qd_runtime::calibration::DualThreshold;

    struct MidConfidenceBackend {
        inner: ReferenceBackend,
        identity: BackendIdentity,
        winner_logit: f32,
    }

    impl MidConfidenceBackend {
        fn new(table: &CalibrationTable, winner_logit: f32) -> Self {
            let inner = ReferenceBackend::new(true).declaring_calibration(table.hash());
            let mut identity = inner.identity().clone();
            identity.is_model = true;
            identity.state_host_visible = true;
            Self {
                inner,
                identity,
                winner_logit,
            }
        }
    }

    impl DecisionBackend for MidConfidenceBackend {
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
            let mut values = vec![0.0f32; query.rows];
            let winner_row = query
                .suffix
                .lines()
                .filter_map(|line| line.split_once(". "))
                .enumerate()
                .find_map(|(idx, (_letter, text))| (text == "alpha").then_some(idx))
                .unwrap_or(0);
            values[winner_row] = self.winner_logit;
            Ok(Logits {
                kind: query.kind,
                values,
                final_hidden_row: None,
            })
        }
        fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
            self.inner.pooled_features(snapshot)
        }
    }

    let entry = CalibrationEntry::new(1.0, 0.1, 0.05)
        .with_dual_thresholds(Some(0.20), Some(0.80))
        .with_class_threshold(
            "alpha",
            DualThreshold {
                t_low: Some(0.25),
                t_high: Some(0.85),
            },
        );
    let table = CalibrationTable::new("dual-runtime-test").with_letters(SlotKind::Choice, 4, entry);
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();
    let req = choice_request();

    // Margin ~0.55 (between t_low=0.25 and t_high=0.85) -> abstains.
    let mid_backend = MidConfidenceBackend::new(&table, 1.8);
    let mid_env = answer(
        &AnswerContext {
            backend: &mid_backend,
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
    assert!(
        mid_env.slots["verdict"].noul,
        "score {} between t_low and t_high must abstain",
        mid_env.slots["verdict"].score
    );

    // Margin > 0.95 (>= t_high=0.85) -> answers "alpha".
    let hi_backend = MidConfidenceBackend::new(&table, 6.0);
    let hi_env = answer(
        &AnswerContext {
            backend: &hi_backend,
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
    assert!(!hi_env.slots["verdict"].noul);
    assert_eq!(
        hi_env.slots["verdict"].value,
        Some(SlotValue::Choice("alpha".to_string()))
    );
}
