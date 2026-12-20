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

type ScriptedDecode = (Vec<f32>, Option<Vec<f32>>);

/// Scripted backend returning per-call logits and optional `final_hidden_row`, plus optional
/// `pooled_features` and `score_job_slots` outputs so all five serving routes can be tested.
struct MultiRouteHiddenBackend {
    inner: ReferenceBackend,
    identity: BackendIdentity,
    decodes: std::sync::Mutex<std::collections::VecDeque<ScriptedDecode>>,
    pooled: Vec<f32>,
    job_scores: Option<Vec<qd_runtime::choice_head::SlotScore>>,
}

impl MultiRouteHiddenBackend {
    fn new(
        table: &CalibrationTable,
        decodes: Vec<ScriptedDecode>,
        pooled: Vec<f32>,
        job_scores: Option<Vec<qd_runtime::choice_head::SlotScore>>,
    ) -> Self {
        let inner = ReferenceBackend::new(true).declaring_calibration(table.hash());
        let mut identity = inner.identity().clone();
        identity.is_model = true;
        identity.state_host_visible = true;
        Self {
            inner,
            identity,
            decodes: std::sync::Mutex::new(decodes.into()),
            pooled,
            job_scores,
        }
    }
}

impl DecisionBackend for MultiRouteHiddenBackend {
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

    fn pooled_features(&self, _snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
        Ok(self.pooled.clone())
    }

    fn score_job_slots(
        &self,
        _snapshot: &StateSnapshot,
    ) -> Result<Vec<qd_runtime::choice_head::SlotScore>, BackendError> {
        match &self.job_scores {
            Some(scores) => Ok(scores.clone()),
            None => Err(BackendError::Unavailable {
                detail: "no job heads loaded".to_string(),
            }),
        }
    }
}

fn diag_detector() -> FeatureOodDetector {
    FeatureOodDetector::RelativeMahalanobis {
        dim: 4,
        mean: vec![1.0, 0.0, 0.0, 0.0],
        precision: PrecisionMatrix::Diagonal {
            diag: vec![2.0, 2.0, 2.0, 2.0],
        },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 2.0,
        conformal_alpha: 0.05,
        calibration_n: 100,
    }
}

#[test]
fn choice_two_pass_checks_second_hidden_fails_closed_and_returns_symmetric_score() {
    use qd_runtime::calibration::calibrate;
    use qd_runtime::render::second_pass_permutation;

    let entry = CalibrationEntry {
        temperature: 1.0,
        conformal_quantile: 0.1,
        noul_margin: 0.05,
    };
    let table = CalibrationTable::new("choice-sym-ood")
        .with_letters(SlotKind::Choice, 4, entry)
        .with_feature_ood(diag_detector());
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
    let backend = MultiRouteHiddenBackend::new(
        &table,
        vec![
            (pass1_logits.clone(), Some(id_vec.clone())),
            (pass2_logits.clone(), Some(ood_vec.clone())),
        ],
        vec![],
        None,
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

    // Case 2: pass 1 is OOD, pass 2 is ID -> abstains with symmetric score = min(cal1, cal2).
    let backend = MultiRouteHiddenBackend::new(
        &table,
        vec![
            (pass1_logits.clone(), Some(ood_vec)),
            (pass2_logits.clone(), Some(id_vec.clone())),
        ],
        vec![],
        None,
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
    assert!(slot.noul, "OOD on pass 1 must abstain");
    assert!(
        (slot.score - expected_score).abs() < 1e-12,
        "expected symmetric score {expected_score}, got {}",
        slot.score
    );

    // Case 3: pass 1 is None (missing hidden state) -> fails closed with symmetric score.
    let backend = MultiRouteHiddenBackend::new(
        &table,
        vec![
            (pass1_logits.clone(), None),
            (pass2_logits.clone(), Some(id_vec.clone())),
        ],
        vec![],
        None,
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
    assert!(env.slots["verdict"].noul, "None on pass 1 must fail closed");
    assert!((env.slots["verdict"].score - expected_score).abs() < 1e-12);

    // Case 4: pass 2 is None (missing hidden state) -> fails closed with symmetric score.
    let backend = MultiRouteHiddenBackend::new(
        &table,
        vec![(pass1_logits, Some(id_vec)), (pass2_logits, None)],
        vec![],
        None,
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
    assert!(env.slots["verdict"].noul, "None on pass 2 must fail closed");
    assert!((env.slots["verdict"].score - expected_score).abs() < 1e-12);
}

#[test]
fn score_span_job_choice_and_registered_routes_enforce_fail_closed_feature_ood() {
    use qd_runtime::choice_head::SlotScore;
    use qd_runtime::registry::{HeadMatrix, RegisteredHead};
    use std::collections::BTreeMap;

    let entry = CalibrationEntry {
        temperature: 1.0,
        conformal_quantile: 0.1,
        noul_margin: 0.05,
    };
    let table = CalibrationTable::new("all-routes-ood")
        .with_letters(SlotKind::Choice, 4, entry)
        .with_letters(SlotKind::Score, 4, entry)
        .with_span(entry)
        .with_slot("role_fit", entry)
        .with_feature_ood(diag_detector());
    table.validate().unwrap();

    let id_vec = vec![1.0f32, 0.0, 0.0, 0.0];
    let ood_vec = vec![1.0f32, 4.0, 0.0, 0.0];
    let caps = RenderCaps::default();
    let empty_registry = HeadRegistry::default();

    // --- 1. SlotSpec::Score ---
    let score_req = DecisionRequest {
        schema_version: 1,
        task: "openjev.nli".to_string(),
        route: Route::Generic,
        context: Context::from_bytes(b"line one\nline two\n".to_vec()),
        question: "Severity?".to_string(),
        slots: vec![SlotSpec::Score {
            name: "severity".to_string(),
            bins: 3,
        }],
        expect: HashExpectation::default(),
    };
    // CORAL logits for 3 bins + noul strongly predicting bin 2 (index 1).
    let score_logits = vec![6.0f32, 5.0, -6.0, -6.0];
    for (hidden, expect_noul, label) in [
        (Some(id_vec.clone()), false, "Score ID answers"),
        (Some(ood_vec.clone()), true, "Score OOD abstains"),
        (None, true, "Score None fails closed"),
    ] {
        let backend = MultiRouteHiddenBackend::new(
            &table,
            vec![(score_logits.clone(), hidden)],
            vec![],
            None,
        );
        let env = answer(
            &AnswerContext {
                backend: &backend,
                calibration: &table,
                registry: &empty_registry,
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &score_req,
        )
        .unwrap();
        assert_eq!(env.slots["severity"].noul, expect_noul, "{label}");
    }

    // --- 2. SlotSpec::Span ---
    let span_req = DecisionRequest {
        schema_version: 1,
        task: "openjev.nli".to_string(),
        route: Route::Generic,
        context: Context::from_bytes(b"line 1\nline 2\nline 3\n".to_vec()),
        question: "Where?".to_string(),
        slots: vec![SlotSpec::Span {
            name: "loc".to_string(),
        }],
        expect: HashExpectation::default(),
    };
    // 3 lines + noul = 4 rows; start=line 1 (row 0), end=line 2 (row 1).
    let start_logits = vec![6.0f32, -6.0, -6.0, -6.0];
    let end_logits = vec![-6.0f32, 6.0, -6.0, -6.0];
    for (h_start, h_end, expect_noul, label) in [
        (
            Some(id_vec.clone()),
            Some(id_vec.clone()),
            false,
            "Span ID answers",
        ),
        (
            Some(ood_vec.clone()),
            Some(id_vec.clone()),
            true,
            "Span start OOD abstains",
        ),
        (
            Some(id_vec.clone()),
            Some(ood_vec.clone()),
            true,
            "Span end OOD abstains",
        ),
        (
            None,
            Some(id_vec.clone()),
            true,
            "Span start None fails closed",
        ),
        (
            Some(id_vec.clone()),
            None,
            true,
            "Span end None fails closed",
        ),
    ] {
        let backend = MultiRouteHiddenBackend::new(
            &table,
            vec![(start_logits.clone(), h_start), (end_logits.clone(), h_end)],
            vec![],
            None,
        );
        let env = answer(
            &AnswerContext {
                backend: &backend,
                calibration: &table,
                registry: &empty_registry,
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &span_req,
        )
        .unwrap();
        assert_eq!(env.slots["loc"].noul, expect_noul, "{label}");
    }

    // --- 3. job_choice_answer ---
    let job_req = DecisionRequest {
        schema_version: 1,
        task: "openjev.nli".to_string(),
        route: Route::Generic,
        context: Context::from_bytes(b"Senior Rust engineer role.".to_vec()),
        question: "Role fit?".to_string(),
        slots: vec![SlotSpec::Choice {
            name: "role_fit".to_string(),
            options: vec!["strong".to_string(), "weak".to_string(), "no".to_string()],
        }],
        expect: HashExpectation::default(),
    };
    let job_logits = vec![6.0f32, -6.0, -6.0, -6.0];
    for (hidden, expect_noul, label) in [
        (Some(id_vec.clone()), false, "job_choice ID answers"),
        (Some(ood_vec.clone()), true, "job_choice OOD abstains"),
        (None, true, "job_choice None fails closed"),
    ] {
        let scores = vec![SlotScore {
            slot: "role_fit".to_string(),
            logits: job_logits.clone(),
            temperature: 1.0,
            final_hidden_row: hidden,
        }];
        let backend = MultiRouteHiddenBackend::new(&table, vec![], vec![], Some(scores));
        let env = answer(
            &AnswerContext {
                backend: &backend,
                calibration: &table,
                registry: &empty_registry,
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            },
            &job_req,
        )
        .unwrap();
        assert_eq!(env.slots["role_fit"].noul, expect_noul, "{label}");
    }

    // --- 4. answer_registered ---
    let mut head_slots = BTreeMap::new();
    head_slots.insert(
        "verdict".to_string(),
        HeadMatrix {
            rows: vec![
                vec![8.0, 0.0, 0.0, 0.0],
                vec![-8.0, 0.0, 0.0, 0.0],
                vec![-8.0, 0.0, 0.0, 0.0],
                vec![-8.0, 0.0, 0.0, 0.0],
            ],
        },
    );
    let mut reg_backend_proto = MultiRouteHiddenBackend::new(&table, vec![], id_vec.clone(), None);
    let backbone_hash = reg_backend_proto.identity().weight_hash.clone();
    let mut registry = HeadRegistry::new();
    registry.insert(RegisteredHead {
        task: "openjev.nli".to_string(),
        head_hash: "head1234".to_string(),
        backbone_hash,
        feature_dim: 4,
        slots: head_slots,
    });
    let mut reg_req = choice_request();
    reg_req.route = Route::Registered;

    // ID pooled features -> answers "alpha".
    let env_id = answer(
        &AnswerContext {
            backend: &reg_backend_proto,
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
    assert!(!env_id.slots["verdict"].noul, "registered ID must answer");

    // OOD pooled features -> abstains.
    reg_backend_proto.pooled = ood_vec;
    let env_ood = answer(
        &AnswerContext {
            backend: &reg_backend_proto,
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
    assert!(env_ood.slots["verdict"].noul, "registered OOD must abstain");
}
