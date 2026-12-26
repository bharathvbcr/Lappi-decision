//! Shared fixtures for the integration tests.
//!
//! Every test builds its request as **wire bytes** and pushes them through the public entry points,
//! because that is the only way a caller can reach this crate. A test that constructed a
//! `DecisionRequest` directly would be testing a path no caller has.

#![allow(dead_code)]

use std::sync::Arc;
use std::time::Duration;

use qd_runtime::backend::{
    BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, SlotQuery, StateBuffer,
    StateSnapshot,
};
use qd_runtime::calibration::CalibrationTable;
use qd_runtime::reference::ReferenceBackend;
use qd_runtime::refusal::BackendError;
use qd_runtime::registry::HeadRegistry;
use qd_runtime::render::RenderCaps;
use qd_runtime::runtime::{Runtime, RuntimeConfig};
use qd_runtime::schema::DecisionRequest;
use qd_runtime::service::{Service, ServiceConfig};
use qd_runtime::wire::{Incoming, parse_line};
use serde_json::{Value, json};

/// The context used by most tests: a stubbed function, three lines.
pub const SAMPLE_CONTEXT: &str = "fn add(a: i32, b: i32) -> i32 {\n    todo!()\n}\n";

pub const SAMPLE_QUESTION: &str = "Does this diff implement what the commit message claims?";

/// A well-formed wire request with one slot of each kind.
pub fn sample_request() -> Value {
    request_with_slots(
        SAMPLE_CONTEXT.as_bytes(),
        json!([
            {"name": "verdict", "type": "choice", "options": ["stub", "logic", "cosmetic", "clean"]},
            {"name": "severity", "type": "score", "bins": 5},
            {"name": "evidence", "type": "span"}
        ]),
    )
}

/// `docs/schema-api.md`: the context crosses the wire as `context_b64` plus a required
/// `context_len`, and there is no second accepted form. Every fixture goes through here, so a
/// change to the encoding is one edit rather than a sweep.
pub fn request_with_slots(context: &[u8], slots: Value) -> Value {
    json!({
        "schema_version": 1,
        "task": "devcouncil.verdict",
        "context_b64": qd_runtime::b64::encode(context),
        "context_len": context.len(),
        "question": SAMPLE_QUESTION,
        "slots": slots,
        "route": "generic"
    })
}

pub fn line(value: &Value) -> Vec<u8> {
    serde_json::to_vec(value).expect("test fixture serializes")
}

/// Parse a wire request the way the service does, and fail the test if it was refused.
pub fn validated(value: &Value) -> DecisionRequest {
    match parse_line(&line(value)) {
        Ok(Incoming::Request(request)) => *request,
        Ok(Incoming::Op(op)) => panic!("expected a request, got the control op {op:?}"),
        Err(refusal) => panic!("fixture was refused: {refusal}"),
    }
}

/// A service with the deterministic reference backend switched on.
pub fn reference_service() -> Service {
    Service::new(ServiceConfig {
        runtime: RuntimeConfig {
            caps: RenderCaps::DEFAULT,
            enable_reference_backend: true,
        },
        ..ServiceConfig::default()
    })
}

/// A service with **no** backend, which is the shipping default.
pub fn backendless_service() -> Service {
    Service::new(ServiceConfig::default())
}

pub fn reference_runtime() -> Runtime {
    Runtime::with_backend(
        Arc::new(ReferenceBackend::new(true)),
        CalibrationTable::reference(),
        HeadRegistry::new(),
        RenderCaps::DEFAULT,
    )
    .expect("the reference runtime assembles")
}

/// Read a reply's `status` tag.
pub fn status_of(reply: &[u8]) -> String {
    serde_json::from_slice::<Value>(reply)
        .ok()
        .and_then(|v| v.get("status").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| format!("<unparseable reply: {}>", String::from_utf8_lossy(reply)))
}

/// Read a refusal reply's `refusal.kind`.
pub fn refusal_kind(reply: &[u8]) -> String {
    serde_json::from_slice::<Value>(reply)
        .ok()
        .and_then(|v| {
            v.get("refusal")
                .and_then(|r| r.get("kind"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| format!("<no refusal.kind in: {}>", String::from_utf8_lossy(reply)))
}

// -- test backends ------------------------------------------------------------------------------

/// Wraps the reference backend and changes exactly one behaviour, so a test that fails names the
/// behaviour it was about.
pub struct Wrapped {
    inner: ReferenceBackend,
    identity: BackendIdentity,
    behaviour: Behaviour,
}

pub enum Behaviour {
    /// Writes to the snapshot even when asked for a read-only decode. Must be caught.
    LeaksUnderReadonly,
    /// Declares itself a model with host-visible state. The **control** for `OpaqueState`: with
    /// this, `degraded` must be false, so a `degraded` seen under `OpaqueState` is attributable to
    /// the unrunnable check and to nothing else.
    ClaimsToBeAModel,
    /// Declares itself a model whose state is **not** host-visible, so the slot-isolation check
    /// cannot run.
    OpaqueState,
    /// Declares host-visible state, then snapshots none: an empty state buffer hashes the same
    /// either side of any decode, so the check must read as not run.
    ClaimsVisibleStateButHasNone,
    /// Poisons on prefill.
    PoisonsOnPrefill,
    /// Sleeps in prefill when the prompt names `slow-task`.
    SlowForTask { delay: Duration },
    /// Returns one logit row too few.
    WrongLogitShape,
    /// Returns a NaN in row 0.
    NonFiniteLogit,
}

impl Wrapped {
    pub fn new(behaviour: Behaviour) -> Self {
        let inner = ReferenceBackend::new(true);
        let mut identity = inner.identity().clone();
        match behaviour {
            Behaviour::OpaqueState => {
                identity.name = "test-opaque-state".to_string();
                identity.is_model = true;
                identity.state_host_visible = false;
            }
            Behaviour::ClaimsToBeAModel => {
                identity.name = "test-claims-to-be-a-model".to_string();
                identity.is_model = true;
            }
            Behaviour::ClaimsVisibleStateButHasNone => {
                identity.name = "test-visible-but-empty-state".to_string();
                identity.is_model = true;
            }
            _ => {}
        }
        Self {
            inner,
            identity,
            behaviour,
        }
    }

    pub fn runtime(behaviour: Behaviour) -> Runtime {
        Runtime::with_backend(
            Arc::new(Self::new(behaviour)),
            CalibrationTable::reference(),
            HeadRegistry::new(),
            RenderCaps::DEFAULT,
        )
        .expect("the wrapped runtime assembles")
    }
}

impl DecisionBackend for Wrapped {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn prefill(&self, prefix: &str) -> Result<PrefillHandle, BackendError> {
        match &self.behaviour {
            Behaviour::PoisonsOnPrefill => Err(BackendError::Poisoned {
                reason: "the test backend poisons on every prefill".to_string(),
            }),
            Behaviour::SlowForTask { delay } if prefix.contains("slow-task") => {
                std::thread::sleep(*delay);
                self.inner.prefill(prefix)
            }
            _ => self.inner.prefill(prefix),
        }
    }

    fn snapshot(&self, handle: &PrefillHandle) -> Result<StateSnapshot, BackendError> {
        let mut snapshot = self.inner.snapshot(handle)?;
        if let Behaviour::ClaimsVisibleStateButHasNone = self.behaviour {
            snapshot.state = StateBuffer::opaque();
        }
        Ok(snapshot)
    }

    fn decode_slot(
        &self,
        snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        mode: DecodeMode,
    ) -> Result<Logits, BackendError> {
        match &self.behaviour {
            Behaviour::LeaksUnderReadonly => {
                // Ask the inner backend for a real write-back whatever the caller said. This is the
                // bug the runtime must catch, written deliberately.
                self.inner
                    .decode_slot(snapshot, query, DecodeMode::WriteBack)
            }
            Behaviour::WrongLogitShape => {
                let mut logits = self.inner.decode_slot(snapshot, query, mode)?;
                logits.values.pop();
                Ok(logits)
            }
            Behaviour::NonFiniteLogit => {
                let mut logits = self.inner.decode_slot(snapshot, query, mode)?;
                if let Some(first) = logits.values.first_mut() {
                    *first = f32::NAN;
                }
                Ok(logits)
            }
            _ => self.inner.decode_slot(snapshot, query, mode),
        }
    }

    fn pooled_features(&self, snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
        self.inner.pooled_features(snapshot)
    }
}

/// A socket path inside the per-user temp directory, short enough for `sun_path`.
pub fn temp_socket_path(tag: &str) -> std::path::PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("qd-{tag}-{}-{unique}.sock", std::process::id()))
}

// -- the Jev HTTP adapter's scripted model -----------------------------------------------------

/// A model-claiming backend whose answers are scripted from the **context text**, so a test steers
/// each slot through the real HTTP and wire path rather than by constructing a reply.
///
/// Directive lines in the context, one per line, start with `@stub `:
///
/// * `@stub <slot>=<option>` answers that option at probability 0.9 (first-pass softmax);
/// * `@stub <slot>=<option>@<p>` answers it at probability `p`;
/// * `@stub <slot>=noul` picks the reserved abstain row;
/// * `@stub slow=<ms>` sleeps that long in prefill.
///
/// A slot with no directive abstains. The winner is found by **content** in the rendered options,
/// so the permuted second pass agrees and the answer survives it. The other rows share the rest of
/// the mass equally, so every probability the adapter reports is known to the test.
pub struct JevStub {
    inner: ReferenceBackend,
    identity: BackendIdentity,
}

impl JevStub {
    pub fn new() -> Self {
        let inner = ReferenceBackend::new(true);
        let mut identity = inner.identity().clone();
        identity.name = "test-jev-stub".to_string();
        identity.is_model = true;
        Self { inner, identity }
    }

    pub fn service(request_timeout: Duration, max_in_flight: usize) -> Arc<Service> {
        let backend: Arc<dyn DecisionBackend> = Arc::new(Self::new());
        Arc::new(Service::with_factory(
            ServiceConfig {
                request_timeout,
                max_in_flight,
                ..ServiceConfig::default()
            },
            Arc::new(move || {
                Runtime::with_backend(
                    Arc::clone(&backend),
                    CalibrationTable::reference(),
                    HeadRegistry::new(),
                    RenderCaps::DEFAULT,
                )
            }),
        ))
    }
}

impl Default for JevStub {
    fn default() -> Self {
        Self::new()
    }
}

fn stub_options_in(suffix: &str) -> Vec<String> {
    let (Some(start), Some(end)) = (
        suffix.find("<|qd_options_begin|>\n"),
        suffix.find("<|qd_options_end|>"),
    ) else {
        return Vec::new();
    };
    suffix[start + "<|qd_options_begin|>\n".len()..end]
        .lines()
        .map(|line| {
            line.split_once(". ")
                .map(|(_, text)| text)
                .unwrap_or("")
                .to_string()
        })
        .collect()
}

impl DecisionBackend for JevStub {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn prefill(&self, prefix: &str) -> Result<PrefillHandle, BackendError> {
        let directives: Vec<&str> = prefix
            .lines()
            .filter_map(|line| line.strip_prefix("@stub "))
            .collect();
        for directive in &directives {
            if let Some(ms) = directive.strip_prefix("slow=") {
                std::thread::sleep(Duration::from_millis(ms.trim().parse().unwrap_or(0)));
            }
        }
        let mut handle = self.inner.prefill(prefix)?;
        // Never empty: an empty buffer reads as a state the host cannot see, which degrades.
        let mut state = b"stub\n".to_vec();
        state.extend_from_slice(directives.join("\n").as_bytes());
        handle.state = StateBuffer::from_bytes(state);
        Ok(handle)
    }

    fn snapshot(&self, handle: &PrefillHandle) -> Result<StateSnapshot, BackendError> {
        self.inner.snapshot(handle)
    }

    fn decode_slot(
        &self,
        snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        _mode: DecodeMode,
    ) -> Result<Logits, BackendError> {
        let noul_row = query.rows - 1;
        let state = String::from_utf8_lossy(snapshot.state.as_bytes()).into_owned();
        let directive = state
            .lines()
            .filter_map(|line| line.split_once('='))
            .find(|(slot, _)| *slot == query.slot_name)
            .map(|(_, value)| value.to_string());
        let (winner, p_top) = match directive {
            None => (noul_row, 0.9),
            Some(value) => {
                let (name, p) = match value.split_once('@') {
                    Some((name, p)) => (name.to_string(), p.parse::<f64>().unwrap_or(0.9)),
                    None => (value.clone(), 0.9),
                };
                if name == "noul" {
                    (noul_row, p)
                } else {
                    let row = stub_options_in(query.suffix)
                        .iter()
                        .take(noul_row)
                        .position(|o| *o == name)
                        .unwrap_or(noul_row);
                    (row, p)
                }
            }
        };
        // One row at logit L, the rest at 0: p_top = e^L / (e^L + others), so e^L = others * p/(1-p).
        let others = (query.rows - 1) as f64;
        let top_logit = (others * p_top / (1.0 - p_top)).ln() as f32;
        let values = (0..query.rows)
            .map(|row| if row == winner { top_logit } else { 0.0 })
            .collect();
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
