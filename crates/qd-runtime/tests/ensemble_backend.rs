//! `EnsembleBackend`: N members, one decode — the mean of the members' per-row log-softmax —
//! and every way it refuses rather than serve fewer members than it names.

use std::sync::Arc;

use qd_runtime::backend::{
    BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, QueryKind, SlotQuery,
    StateBuffer, StateSnapshot,
};
use qd_runtime::calibration::{
    CalibrationEntry, CalibrationTable, FeatureOodDetector, PrecisionMatrix,
};
use qd_runtime::ensemble::{EnsembleBackend, MAX_MEMBERS, ensemble_weight_hash};
use qd_runtime::reference::ReferenceBackend;
use qd_runtime::refusal::BackendError;
use qd_runtime::registry::HeadRegistry;
use qd_runtime::render::RenderCaps;
use qd_runtime::runtime::Runtime;
use qd_runtime::schema::{DecisionRequest, Response};
use qd_runtime::wire::{Incoming, parse_line};
use serde_json::json;

#[derive(Clone, Copy)]
enum Fault {
    None,
    Fails,
    NonFinite,
    WritesState,
    /// Claims host-visible state (the reference identity does) but prefills and snapshots none.
    EmptyState,
}

/// The reference backend's prefill and snapshot, with chosen logits and a chosen identity.
struct Scripted {
    inner: ReferenceBackend,
    identity: BackendIdentity,
    logits: Vec<f32>,
    hidden: Option<Vec<f32>>,
    follow_option: Option<String>,
    fault: Fault,
}

fn identity(weight: &str) -> BackendIdentity {
    let mut id = ReferenceBackend::new(true).identity().clone();
    id.weight_hash = qd_runtime::hex(&qd_runtime::sha256(weight.as_bytes()));
    id
}

fn member(weight: &str, logits: &[f32]) -> Scripted {
    Scripted {
        inner: ReferenceBackend::new(true),
        identity: identity(weight),
        logits: logits.to_vec(),
        hidden: None,
        follow_option: None,
        fault: Fault::None,
    }
}

impl DecisionBackend for Scripted {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn prefill(&self, prefix: &str) -> Result<PrefillHandle, BackendError> {
        let mut handle = self.inner.prefill(prefix)?;
        if let Fault::EmptyState = self.fault {
            handle.state = StateBuffer::opaque();
        }
        Ok(handle)
    }

    fn snapshot(&self, handle: &PrefillHandle) -> Result<StateSnapshot, BackendError> {
        let mut snapshot = self.inner.snapshot(handle)?;
        if let Fault::EmptyState = self.fault {
            snapshot.state = StateBuffer::opaque();
        }
        Ok(snapshot)
    }

    fn decode_slot(
        &self,
        snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        _mode: DecodeMode,
    ) -> Result<Logits, BackendError> {
        let mut values: Vec<f32> = if let Some(opt) = &self.follow_option {
            let mut v = vec![-8.0f32; query.rows];
            let winner_row = query
                .suffix
                .lines()
                .filter_map(|line| line.split_once(". "))
                .enumerate()
                .find_map(|(idx, (_letter, text))| (text == opt).then_some(idx))
                .unwrap_or(0);
            if winner_row < query.rows {
                v[winner_row] = 8.0;
            }
            v
        } else {
            (0..query.rows)
                .map(|r| self.logits[r % self.logits.len()])
                .collect()
        };
        match self.fault {
            Fault::None => {}
            Fault::Fails => {
                return Err(BackendError::DecodeFailed {
                    detail: "scripted failure".to_string(),
                });
            }
            Fault::NonFinite => values[1] = f32::NAN,
            Fault::WritesState => snapshot.state.as_mut_bytes().push(0xAB),
            Fault::EmptyState => {}
        }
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

const A: [f32; 5] = [2.0, 0.5, -1.0, 0.0, -3.0];
const B: [f32; 5] = [0.1, 1.9, -0.4, 0.7, -2.2];
const C: [f32; 5] = [-1.0, 0.0, 3.5, 0.2, -0.5];

fn three() -> Vec<Arc<dyn DecisionBackend>> {
    vec![
        Arc::new(member("seed-0", &A)),
        Arc::new(member("seed-1", &B)),
        Arc::new(member("seed-2", &C)),
    ]
}

fn log_softmax(v: &[f32]) -> Vec<f64> {
    let max = v
        .iter()
        .map(|x| f64::from(*x))
        .fold(f64::NEG_INFINITY, f64::max);
    let lse = max
        + v.iter()
            .map(|x| (f64::from(*x) - max).exp())
            .sum::<f64>()
            .ln();
    v.iter().map(|x| f64::from(*x) - lse).collect()
}

fn softmax(v: &[f64]) -> Vec<f64> {
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = v.iter().map(|x| (x - max).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

fn decode(backend: &EnsembleBackend, rows: usize) -> Result<Logits, BackendError> {
    let handle = backend.prefill("a prefix")?;
    let mut snapshot = backend.snapshot(&handle)?;
    let query = SlotQuery {
        slot_name: "class",
        suffix: " suffix",
        rows,
        kind: QueryKind::Letters,
    };
    backend.decode_slot(&mut snapshot, &query, DecodeMode::ReadOnly)
}

#[test]
fn the_ensemble_returns_the_mean_of_the_members_row_log_softmax() {
    let ensemble = EnsembleBackend::new(three()).expect("three agreeing members");
    let got = decode(&ensemble, 5).expect("decodes");
    assert_eq!(got.kind, QueryKind::Letters);
    let (a, b, c) = (log_softmax(&A), log_softmax(&B), log_softmax(&C));
    for (row, value) in got.values.iter().enumerate() {
        let want = (a[row] + b[row] + c[row]) / 3.0;
        assert!(
            (f64::from(*value) - want).abs() < 1e-6,
            "row {row}: {value} vs {want}"
        );
    }
}

#[test]
fn the_mean_log_softmax_and_the_mean_logit_give_one_distribution() {
    // Each member's log-normaliser is one constant across its rows, so the mean of the
    // log-softmaxes differs from the mean of the raw logits by a constant, and softmax over the
    // rows forgets it. A gate row that averages either computes the runtime's distribution.
    let ensemble = EnsembleBackend::new(three()).expect("three agreeing members");
    let got: Vec<f64> = decode(&ensemble, 5)
        .expect("decodes")
        .values
        .iter()
        .map(|v| f64::from(*v))
        .collect();
    let mean_logits: Vec<f64> = (0..5)
        .map(|r| (f64::from(A[r]) + f64::from(B[r]) + f64::from(C[r])) / 3.0)
        .collect();
    for (p, q) in softmax(&got).iter().zip(softmax(&mean_logits)) {
        assert!((p - q).abs() < 1e-6, "{p} vs {q}");
    }
}

#[test]
fn the_identity_is_the_members_combined() {
    let ensemble = EnsembleBackend::new(three()).expect("builds");
    let id = ensemble.identity();
    let members = [identity("seed-0"), identity("seed-1"), identity("seed-2")];
    let hashes: Vec<&str> = members.iter().map(|m| m.weight_hash.as_str()).collect();
    assert_eq!(id.weight_hash, ensemble_weight_hash(&hashes));
    assert!(!hashes.contains(&id.weight_hash.as_str()));
    assert_eq!(id.tokenizer_hash, members[0].tokenizer_hash);
    assert_eq!(id.label_set_hash, members[0].label_set_hash);
    assert_eq!(id.calibration_hash, members[0].calibration_hash);
    assert!(id.name.starts_with("ensemble/3["), "{}", id.name);
    // Order is part of the identity: the mean is the same, the record of what was averaged is not.
    let reversed: Vec<&str> = hashes.iter().rev().copied().collect();
    assert_ne!(ensemble_weight_hash(&reversed), id.weight_hash);
}

#[track_caller]
fn refused(members: Vec<Arc<dyn DecisionBackend>>, needle: &str) {
    match EnsembleBackend::new(members) {
        Err(BackendError::Unavailable { detail }) => {
            assert!(detail.contains(needle), "{needle:?} not in {detail}")
        }
        Err(other) => panic!("expected unavailable, got {other:?}"),
        Ok(_) => panic!("an ensemble that cannot be averaged honestly was built"),
    }
}

#[test]
fn a_partial_or_oversized_ensemble_is_never_built() {
    refused(vec![Arc::new(member("seed-0", &A))], "2 to");
    let many: Vec<Arc<dyn DecisionBackend>> = (0..=MAX_MEMBERS)
        .map(|i| Arc::new(member(&format!("seed-{i}"), &A)) as Arc<dyn DecisionBackend>)
        .collect();
    refused(many, "2 to");
}

#[test]
fn members_that_disagree_or_repeat_are_refused() {
    for (field, edit) in [
        ("tokenizer_hash", 0usize),
        ("label_set_hash", 1),
        ("calibration_hash", 2),
    ] {
        let mut odd = member("seed-1", &B);
        match edit {
            0 => odd.identity.tokenizer_hash = "t".repeat(64),
            1 => odd.identity.label_set_hash = "l".repeat(64),
            _ => odd.identity.calibration_hash = CalibrationTable::new("other").hash(),
        }
        refused(
            vec![
                Arc::new(member("seed-0", &A)),
                Arc::new(odd),
                Arc::new(member("seed-2", &C)),
            ],
            field,
        );
    }
    refused(
        vec![
            Arc::new(member("seed-0", &A)),
            Arc::new(member("seed-1", &B)),
            Arc::new(member("seed-0", &C)),
        ],
        "one tower averaged twice",
    );
}

#[test]
fn one_failing_member_fails_the_decode_and_names_itself() {
    let mut failing = member("seed-1", &B);
    failing.fault = Fault::Fails;
    let ensemble = EnsembleBackend::new(vec![
        Arc::new(member("seed-0", &A)),
        Arc::new(failing),
        Arc::new(member("seed-2", &C)),
    ])
    .expect("builds");
    match decode(&ensemble, 5) {
        Err(BackendError::DecodeFailed { detail }) => {
            assert!(detail.contains("ensemble member 1"), "{detail}");
            assert!(detail.contains("scripted failure"), "{detail}");
        }
        other => panic!("the mean of two members was returned for three: {other:?}"),
    }
}

#[test]
fn a_member_with_a_non_finite_logit_fails_the_decode_and_names_itself() {
    let mut nan = member("seed-2", &C);
    nan.fault = Fault::NonFinite;
    let ensemble = EnsembleBackend::new(vec![
        Arc::new(member("seed-0", &A)),
        Arc::new(member("seed-1", &B)),
        Arc::new(nan),
    ])
    .expect("builds");
    match decode(&ensemble, 5) {
        Err(BackendError::DecodeFailed { detail }) => {
            assert!(detail.contains("ensemble member 2"), "{detail}");
            assert!(detail.contains("non-finite"), "{detail}");
        }
        other => panic!("a NaN was averaged away: {other:?}"),
    }
}

#[test]
fn a_corrupt_ensemble_state_is_refused() {
    let ensemble = EnsembleBackend::new(three()).expect("builds");
    let handle = ensemble.prefill("a prefix").expect("prefills");
    let mut snapshot = ensemble.snapshot(&handle).expect("snapshots");
    let query = SlotQuery {
        slot_name: "class",
        suffix: " suffix",
        rows: 5,
        kind: QueryKind::Letters,
    };
    let mut truncated = snapshot.clone();
    let n = truncated.state.len();
    truncated.state.as_mut_bytes().truncate(n - 1);
    assert!(matches!(
        ensemble.decode_slot(&mut truncated, &query, DecodeMode::ReadOnly),
        Err(BackendError::DecodeFailed { .. })
    ));
    snapshot.state.as_mut_bytes().push(0);
    match ensemble.decode_slot(&mut snapshot, &query, DecodeMode::ReadOnly) {
        Err(BackendError::DecodeFailed { detail }) => {
            assert!(detail.contains("follow the last member"), "{detail}")
        }
        other => panic!("a trailing byte was accepted: {other:?}"),
    }
}

fn request() -> DecisionRequest {
    let context = b"fn add(a: i32, b: i32) -> i32 {\n    todo!()\n}\n";
    let value = json!({
        "schema_version": 1, "task": "devcouncil.verdict",
        "context_b64": qd_runtime::b64::encode(context), "context_len": context.len(),
        "question": "Does this diff implement what the commit message claims?",
        "slots": [{"name": "verdict", "type": "choice",
                   "options": ["stub", "logic", "cosmetic", "clean"]}],
        "route": "generic",
    });
    match parse_line(&serde_json::to_vec(&value).expect("serializes")) {
        Ok(Incoming::Request(request)) => *request,
        other => panic!("the test request was not accepted: {other:?}"),
    }
}

fn runtime(members: Vec<Arc<dyn DecisionBackend>>) -> Runtime {
    Runtime::with_backend(
        Arc::new(EnsembleBackend::new(members).expect("builds")),
        CalibrationTable::reference(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles")
}

#[test]
fn the_runtime_answers_through_an_ensemble_and_its_readonly_check_covers_every_member() {
    match runtime(three()).answer(&request(), None) {
        Response::Ok(_) => {}
        other => panic!("an ensemble of agreeing members must answer: {other:?}"),
    }
    let mut writer = member("seed-1", &B);
    writer.fault = Fault::WritesState;
    let members: Vec<Arc<dyn DecisionBackend>> = vec![
        Arc::new(member("seed-0", &A)),
        Arc::new(writer),
        Arc::new(member("seed-2", &C)),
    ];
    match runtime(members).answer(&request(), None) {
        Response::Error(envelope) => {
            assert_eq!(
                envelope.error.kind(),
                "readonly_violated",
                "{:?}",
                envelope.error
            )
        }
        other => {
            panic!("a member that wrote its state under a read-only decode was missed: {other:?}")
        }
    }
}

/// Fail-first (Fable ruling 2, section 3): a member that claims host-visible state but hands none
/// was framed into a non-empty ensemble state, so the slot-isolation check recorded `Ran` for an
/// answer it compared nothing of. The ensemble now refuses that member before any decode.
#[test]
fn a_member_claiming_visible_state_but_handing_none_is_refused() {
    let members = || -> Vec<Arc<dyn DecisionBackend>> {
        let mut empty = member("seed-1", &B);
        empty.fault = Fault::EmptyState;
        assert!(
            empty.identity.state_host_visible,
            "the case: the member claims visible state"
        );
        vec![
            Arc::new(member("seed-0", &A)),
            Arc::new(empty),
            Arc::new(member("seed-2", &C)),
        ]
    };
    let backend = EnsembleBackend::new(members()).expect("builds");
    match backend.prefill("a prefix") {
        Err(BackendError::PrefillFailed { detail }) => {
            assert!(
                detail.contains("member 1") && detail.contains("handed none"),
                "{detail}"
            );
        }
        other => panic!("an empty member state was framed and accepted: {other:?}"),
    }
    match runtime(members()).answer(&request(), None) {
        Response::Ok(envelope) => panic!(
            "answered (degraded = {}) over a member whose state nothing compared",
            envelope.degraded
        ),
        Response::Error(_) => {}
        other => panic!("expected the backend error, got {other:?}"),
    }
}

struct HiddenMember {
    inner: ReferenceBackend,
    identity: BackendIdentity,
    hidden: Option<Vec<f32>>,
}

impl HiddenMember {
    fn new(weight: &str, cal_hash: &str, hidden: Option<Vec<f32>>) -> Self {
        let inner = ReferenceBackend::new(true).declaring_calibration(cal_hash.to_string());
        let mut id = inner.identity().clone();
        id.is_model = true;
        id.state_host_visible = true;
        id.weight_hash = qd_runtime::hex(&qd_runtime::sha256(weight.as_bytes()));
        Self {
            inner,
            identity: id,
            hidden,
        }
    }
}

impl DecisionBackend for HiddenMember {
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
        let mut values = vec![-8.0f32; query.rows];
        let winner_row = query
            .suffix
            .lines()
            .filter_map(|line| line.split_once(". "))
            .enumerate()
            .find_map(|(idx, (_letter, text))| (text == "clean").then_some(idx))
            .unwrap_or(0);
        if winner_row < query.rows {
            values[winner_row] = 8.0;
        }
        if mode == DecodeMode::WriteBack {
            let _ = self.inner.decode_slot(snapshot, query, mode)?;
        }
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

#[test]
fn ensemble_aggregates_member_hidden_rows_and_enforces_fail_closed_feature_ood() {
    use qd_runtime::schema::{SlotKind, SlotValue};

    let detector = FeatureOodDetector::RelativeMahalanobis {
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
    };
    let table = CalibrationTable::new("ensemble-ood")
        .with_letters(SlotKind::Choice, 5, CalibrationEntry::new(1.0, 0.1, 0.05))
        .with_feature_ood(detector);
    table.validate().unwrap();
    let cal_hash = table.hash();

    // 1. Matching member hidden rows -> element-wise mean is returned and ID query answers.
    let id_members: Vec<Arc<dyn DecisionBackend>> = vec![
        Arc::new(HiddenMember::new(
            "ens-id-0",
            &cal_hash,
            Some(vec![0.9, 0.1, -0.1, 0.0]),
        )),
        Arc::new(HiddenMember::new(
            "ens-id-1",
            &cal_hash,
            Some(vec![1.1, -0.1, 0.1, 0.0]),
        )),
    ];
    let id_ensemble = EnsembleBackend::new(id_members).unwrap();
    let decoded = decode(&id_ensemble, 5).unwrap();
    let mean = decoded
        .final_hidden_row
        .expect("matching member hidden rows must produce an aggregated mean");
    assert_eq!(mean.len(), 4);
    assert!((mean[0] - 1.0).abs() < 1e-6);
    assert!(mean[1].abs() < 1e-6);
    assert!(mean[2].abs() < 1e-6);
    assert!(mean[3].abs() < 1e-6);

    let id_rt = Runtime::with_backend(
        Arc::new(id_ensemble),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::default(),
    )
    .unwrap();
    match id_rt.answer(&request(), None) {
        Response::Ok(env) => {
            let slot = &env.slots["verdict"];
            assert!(
                !slot.noul,
                "in-distribution ensemble query must not abstain"
            );
            assert_eq!(slot.value, Some(SlotValue::Choice("clean".to_string())));
        }
        other => panic!("expected Ok response, got {other:?}"),
    }

    // 2. OOD member hidden rows -> aggregated mean is OOD -> abstains.
    let ood_members: Vec<Arc<dyn DecisionBackend>> = vec![
        Arc::new(HiddenMember::new(
            "ens-ood-0",
            &cal_hash,
            Some(vec![1.0, 4.0, 0.0, 0.0]),
        )),
        Arc::new(HiddenMember::new(
            "ens-ood-1",
            &cal_hash,
            Some(vec![1.0, 6.0, 0.0, 0.0]),
        )),
    ];
    let ood_rt = Runtime::with_backend(
        Arc::new(EnsembleBackend::new(ood_members).unwrap()),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::default(),
    )
    .unwrap();
    match ood_rt.answer(&request(), None) {
        Response::Ok(env) => {
            assert!(
                env.slots["verdict"].noul,
                "OOD ensemble hidden vector must abstain"
            );
        }
        other => panic!("expected Ok response with abstention, got {other:?}"),
    }

    // 3. Any member omitting final_hidden_row -> decode_slot returns None -> fail-closed DecodeFailed.
    let missing_members: Vec<Arc<dyn DecisionBackend>> = vec![
        Arc::new(HiddenMember::new(
            "ens-miss-0",
            &cal_hash,
            Some(vec![1.0, 0.0, 0.0, 0.0]),
        )),
        Arc::new(HiddenMember::new("ens-miss-1", &cal_hash, None)),
    ];
    let missing_ensemble = EnsembleBackend::new(missing_members).unwrap();
    assert!(
        decode(&missing_ensemble, 5)
            .unwrap()
            .final_hidden_row
            .is_none(),
        "missing member hidden row must aggregate to None"
    );
    let missing_rt = Runtime::with_backend(
        Arc::new(missing_ensemble),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::default(),
    )
    .unwrap();
    match missing_rt.answer(&request(), None) {
        Response::Error(envelope) => {
            assert_eq!(
                envelope.error.kind(),
                "decode_failed",
                "missing member hidden row must fail closed with decode_failed: {:?}",
                envelope.error
            );
        }
        other => panic!("expected Error response (decode_failed), got {other:?}"),
    }

    // 4. Mismatched member hidden dimensions -> decode_slot returns None -> fail-closed DecodeFailed.
    let mismatch_members: Vec<Arc<dyn DecisionBackend>> = vec![
        Arc::new(HiddenMember::new(
            "ens-dim-0",
            &cal_hash,
            Some(vec![1.0, 0.0, 0.0, 0.0]),
        )),
        Arc::new(HiddenMember::new(
            "ens-dim-1",
            &cal_hash,
            Some(vec![1.0, 0.0]),
        )),
    ];
    let mismatch_ensemble = EnsembleBackend::new(mismatch_members).unwrap();
    assert!(
        decode(&mismatch_ensemble, 5)
            .unwrap()
            .final_hidden_row
            .is_none(),
        "mismatched member hidden dims must aggregate to None"
    );
    let mismatch_rt = Runtime::with_backend(
        Arc::new(mismatch_ensemble),
        table,
        HeadRegistry::new(),
        RenderCaps::default(),
    )
    .unwrap();
    match mismatch_rt.answer(&request(), None) {
        Response::Error(envelope) => {
            assert_eq!(
                envelope.error.kind(),
                "decode_failed",
                "mismatched member hidden dims must fail closed with decode_failed: {:?}",
                envelope.error
            );
        }
        other => panic!("expected Error response (decode_failed), got {other:?}"),
    }
}

fn ood_calibration_table() -> CalibrationTable {
    let detector = FeatureOodDetector::RelativeMahalanobis {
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
    };
    CalibrationTable::new("ensemble-ood-v1")
        .with_letters(
            qd_runtime::schema::SlotKind::Choice,
            5,
            CalibrationEntry {
                temperature: 1.0,
                conformal_quantile: 0.1,
                noul_margin: 0.05,
                ..Default::default()
            },
        )
        .with_feature_ood(detector)
}

fn member_with_hidden(
    weight: &str,
    name: &str,
    table: &CalibrationTable,
    hidden: Option<Vec<f32>>,
) -> Scripted {
    let mut m = member(weight, &A);
    m.identity.name = name.to_string();
    m.identity.calibration_hash = table.hash();
    m.identity.is_model = true;
    m.identity.state_host_visible = true;
    m.hidden = hidden;
    m.follow_option = Some("stub".to_string());
    m
}

#[test]
fn ensemble_propagates_f64_mean_hidden_row_for_feature_ood() {
    let table = ood_calibration_table();
    table.validate().unwrap();

    // 1. Aligned hidden rows: verify exact f64 mean narrowed once to f32, and ID answers.
    let h0 = vec![0.7f32, -0.3, 0.2, 0.1];
    let h1 = vec![1.1f32, 0.1, -0.4, 0.2];
    let h2 = vec![1.2f32, 0.2, 0.2, -0.3];
    let id_members: Vec<Arc<dyn DecisionBackend>> = vec![
        Arc::new(member_with_hidden(
            "id-0",
            "tower-a",
            &table,
            Some(h0.clone()),
        )),
        Arc::new(member_with_hidden(
            "id-1",
            "tower-b",
            &table,
            Some(h1.clone()),
        )),
        Arc::new(member_with_hidden(
            "id-2",
            "tower-c",
            &table,
            Some(h2.clone()),
        )),
    ];
    let id_ensemble = EnsembleBackend::new(id_members).expect("builds");
    let got = decode(&id_ensemble, 5).expect("decodes");
    let mean = got
        .final_hidden_row
        .as_ref()
        .expect("ensemble must propagate mean final_hidden_row when all members return Some");
    assert_eq!(mean.len(), 4);
    for j in 0..4 {
        let expected = ((f64::from(h0[j]) + f64::from(h1[j]) + f64::from(h2[j])) / 3.0) as f32;
        assert_eq!(
            mean[j].to_bits(),
            expected.to_bits(),
            "coord {j}: got {} vs expected {expected}",
            mean[j]
        );
    }

    let id_rt = Runtime::with_backend(
        Arc::new(id_ensemble),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    match id_rt.answer(&request(), None) {
        Response::Ok(env) => {
            assert!(!env.degraded, "SlotIsolationCheck must have run");
            let slot = &env.slots["verdict"];
            assert!(
                !slot.noul,
                "in-distribution ensemble mean hidden must answer: {slot:?}"
            );
        }
        other => panic!("expected Ok answer for ID ensemble, got {other:?}"),
    }

    // 2. OOD mean hidden -> abstains through Runtime with feature_ood enabled.
    let ood_members: Vec<Arc<dyn DecisionBackend>> = vec![
        Arc::new(member_with_hidden(
            "ood-0",
            "tower-a",
            &table,
            Some(vec![6.0, 5.0, -4.0, 3.0]),
        )),
        Arc::new(member_with_hidden(
            "ood-1",
            "tower-b",
            &table,
            Some(vec![8.0, 7.0, -6.0, 5.0]),
        )),
        Arc::new(member_with_hidden(
            "ood-2",
            "tower-c",
            &table,
            Some(vec![7.0, 6.0, -5.0, 4.0]),
        )),
    ];
    let ood_rt = Runtime::with_backend(
        Arc::new(EnsembleBackend::new(ood_members).expect("builds")),
        table.clone(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    match ood_rt.answer(&request(), None) {
        Response::Ok(env) => {
            assert!(!env.degraded, "SlotIsolationCheck must have run");
            let slot = &env.slots["verdict"];
            assert!(slot.noul, "OOD ensemble mean hidden must abstain: {slot:?}");
            assert!(slot.value.is_none());
        }
        other => panic!("expected Ok abstention for OOD ensemble, got {other:?}"),
    }

    // 3. All members return None -> decode_slot returns None, and OOD-enabled Runtime fails closed.
    let none_members: Vec<Arc<dyn DecisionBackend>> = vec![
        Arc::new(member_with_hidden("none-0", "tower-a", &table, None)),
        Arc::new(member_with_hidden("none-1", "tower-b", &table, None)),
    ];
    let none_ensemble = EnsembleBackend::new(none_members).expect("builds");
    let got_none = decode(&none_ensemble, 5).expect("decodes");
    assert!(got_none.final_hidden_row.is_none());
    let none_rt = Runtime::with_backend(
        Arc::new(none_ensemble),
        table,
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("assembles");
    match none_rt.answer(&request(), None) {
        Response::Error(env) => assert_eq!(env.error.kind(), "decode_failed", "{:?}", env.error),
        other => panic!(
            "expected decode_failed when all members omit hidden under feature_ood, got {other:?}"
        ),
    }
}
