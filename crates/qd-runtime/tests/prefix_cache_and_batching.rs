//! Integration tests for prompt-format-3 shared-context prefix caching and multi-slot batching.

mod common;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use qd_runtime::Response;
use qd_runtime::backend::{
    BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, SlotQuery, StateSnapshot,
};
use qd_runtime::calibration::CalibrationTable;
use qd_runtime::reference::ReferenceBackend;
use qd_runtime::refusal::BackendError;
use qd_runtime::registry::HeadRegistry;
use qd_runtime::render::RenderCaps;
use qd_runtime::runtime::Runtime;
use serde_json::json;

/// Wraps `ReferenceBackend` with a prefix cache keyed by `prefix` bytes and records
/// `decode_slots` batch sizes so we can verify both Req 1/2 (prefix reuse) and Req 3 (batching).
struct CachingBatchSpy {
    inner: ReferenceBackend,
    cache: Mutex<HashMap<[u8; 32], PrefillHandle>>,
    prefill_misses: AtomicUsize,
    prefill_hits: AtomicUsize,
    batch_sizes: Mutex<Vec<usize>>,
}

impl CachingBatchSpy {
    fn new() -> Self {
        Self {
            inner: ReferenceBackend::new(true),
            cache: Mutex::new(HashMap::new()),
            prefill_misses: AtomicUsize::new(0),
            prefill_hits: AtomicUsize::new(0),
            batch_sizes: Mutex::new(Vec::new()),
        }
    }
}

impl DecisionBackend for CachingBatchSpy {
    fn identity(&self) -> &BackendIdentity {
        self.inner.identity()
    }

    fn prefill(&self, prefix: &str) -> Result<PrefillHandle, BackendError> {
        let key = qd_runtime::sha256(prefix.as_bytes());
        if let Some(cached) = self.cache.lock().unwrap().get(&key).cloned() {
            self.prefill_hits.fetch_add(1, Ordering::SeqCst);
            return Ok(cached);
        }
        self.prefill_misses.fetch_add(1, Ordering::SeqCst);
        let handle = self.inner.prefill(prefix)?;
        self.cache.lock().unwrap().insert(key, handle.clone());
        Ok(handle)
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

    fn decode_slots(
        &self,
        snapshot: &mut StateSnapshot,
        queries: &[SlotQuery<'_>],
        mode: DecodeMode,
    ) -> Result<Vec<Logits>, BackendError> {
        self.batch_sizes.lock().unwrap().push(queries.len());
        self.inner.decode_slots(snapshot, queries, mode)
    }

    fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
        self.inner.pooled_features(snapshot)
    }
}

#[test]
fn four_routed_jd_triage_requests_over_shared_context_hit_prefix_cache_three_times() {
    let spy = Arc::new(CachingBatchSpy::new());
    let runtime = Runtime::with_backend(
        Arc::clone(&spy) as Arc<dyn DecisionBackend>,
        CalibrationTable::reference(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("runtime builds");

    let context = "Title: Principal Rust Engineer\nLocation: Remote\nComp: $240k-$280k\n\nBuild Metal inference kernels.\n";
    let requests = [
        (
            "career.jd_work_mode",
            "Where is the work done?",
            json!([{"name": "work_mode", "type": "choice", "options": ["remote", "hybrid", "onsite", "not_stated"]}]),
        ),
        (
            "career.jd_seniority",
            "What seniority level is this role?",
            json!([{"name": "seniority", "type": "choice", "options": ["junior", "mid", "senior", "staff"]}]),
        ),
        (
            "career.jd_role_fit",
            "How well does this role match?",
            json!([{"name": "role_fit", "type": "choice", "options": ["strong", "moderate", "weak", "none"]}]),
        ),
        (
            "career.jd_comp",
            "Is compensation stated?",
            json!([{"name": "comp", "type": "choice", "options": ["band", "single", "equity", "none"]}]),
        ),
    ];

    for (task, question, slots) in requests {
        let mut req = common::sample_request();
        req["task"] = json!(task);
        req["question"] = json!(question);
        req["context_b64"] = json!(qd_runtime::b64::encode(context.as_bytes()));
        req["context_len"] = json!(context.len());
        req["slots"] = slots;
        let response = runtime.answer(&common::validated(&req), None);
        assert!(
            matches!(response, Response::Ok(_)),
            "expected ok response, got {response:?}"
        );
    }

    assert_eq!(
        spy.prefill_misses.load(Ordering::SeqCst),
        1,
        "shared context must be prefilled exactly once across all four routed slots"
    );
    assert_eq!(
        spy.prefill_hits.load(Ordering::SeqCst),
        3,
        "remaining three routed slots must hit the prefix cache"
    );
}

#[test]
fn multi_slot_generic_request_batches_all_letter_queries_in_one_decode_slots_call() {
    let spy = Arc::new(CachingBatchSpy::new());
    let runtime = Runtime::with_backend(
        Arc::clone(&spy) as Arc<dyn DecisionBackend>,
        CalibrationTable::reference(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("runtime builds");

    let context = "Title: Principal Rust Engineer\nLocation: Remote\nComp: $240k-$280k\n\nBuild Metal inference kernels.\n";
    let mut req = common::sample_request();
    req["task"] = json!("career.jd_triage");
    req["question"] = json!("Classify this job posting.");
    req["context_b64"] = json!(qd_runtime::b64::encode(context.as_bytes()));
    req["context_len"] = json!(context.len());
    req["slots"] = json!([
        {"name": "work_mode", "type": "choice", "options": ["remote", "hybrid", "onsite", "not_stated"]},
        {"name": "seniority", "type": "choice", "options": ["junior", "mid", "senior", "staff"]},
        {"name": "role_fit", "type": "choice", "options": ["strong", "moderate", "weak", "none"]},
        {"name": "comp", "type": "choice", "options": ["band", "single", "equity", "none"]}
    ]);

    let response = runtime.answer(&common::validated(&req), None);
    let Response::Ok(env) = response else {
        panic!("expected ok response, got {response:?}");
    };
    assert_eq!(env.slots.len(), 4);
    assert_eq!(spy.prefill_misses.load(Ordering::SeqCst), 1);
    assert_eq!(
        *spy.batch_sizes.lock().unwrap(),
        vec![8],
        "four choice slots (2 passes each) must batch into one 8-query decode_slots call"
    );
}
