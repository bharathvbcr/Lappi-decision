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
