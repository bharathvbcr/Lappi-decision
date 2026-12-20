//! [`MetalBackend`]: the [`DecisionBackend`] over [`crate::model::Model`].
//!
//! # One GPU-owning thread, a bounded queue
//!
//! tessl's `GpuRuntime` is deliberately `!Send` (Metal encoders are thread-affine; see the
//! `compile_fail` doctest in `tessl/src/runtime.rs`), while `DecisionBackend: Send + Sync`. The
//! only way to meet both without an `unsafe impl` is the shape plan Phase 4 asks for anyway: one
//! worker thread creates the runtime, loads the weights and owns every GPU object; the backend
//! handle holds a **bounded** `sync_channel` to it. A full queue is
//! [`BackendError::Overloaded`], never an unbounded wait; a job that outlives the deadline is
//! [`BackendError::DeadlineExceeded`].
//!
//! # The state buffer the runtime hashes
//!
//! `qd_runtime::answer` hashes `StateSnapshot::state` before and after every read-only decode.
//! The real state is in device memory (tens to hundreds of MB), so the host mirror is a 52-byte
//! record: magic, entry id, token count, and the SHA-256 of the state **as read back from the
//! device** ([`crate::model::PrefixState::digest`]). [`MetalBackend::decode_slot`] recomputes that
//! digest from device memory after every decode and writes it into the snapshot, so a decode
//! that wrote any byte of the state moves the runtime's hash. That is why
//! `state_host_visible` is `true`: the check the runtime runs is a check of the device state,
//! not of a host copy that could disagree with it.
//!
//! # The span slot, and D17
//!
//! A release that carries `span_head.safetensors` with provenance [`crate::span::open`] accepts
//! serves `PointerStart` / `PointerEnd` queries: at **prefill** the worker maps the context's
//! lines to token positions (from the tokenizer's offsets of the prefix) and keeps the tower's
//! final-norm hidden state at them with the entry; at **decode** it reads the query's hidden state
//! (the last token of the slot's suffix) and scores `line_count + 1` rows, abstain last. A head
//! that is present and refused (no provenance, a blend that was not pre-registered, another
//! contract) answers every span query with the reason; a release with no head answers with the old
//! "the base weights have no pointer head". Choice and score slots are served either way. With a
//! `d17.safetensors` the letter rows are `embed[answer ids] + D17` ([`crate::model::Model::set_answer_delta`]).
//!
//! The same prefill keeps the final-norm hidden state of the last real token. That vector is the
//! job posting: [`DecisionBackend::pooled_features`] returns it, and
//! [`DecisionBackend::score_job_slots`] scores the four full-precision choice heads on it, each
//! divided by its own calibration entry. A release without those heads leaves letter decode as it
//! was.
//!
//! # Snapshots and the prefix cache
//!
//! A prefill is cached by `prompt_digest` (SHA-256 of the prefix): a second request over the
//! same prefix skips the prefill (plan Lane B: *"the biggest win is not a kernel — it is prefix
//! reuse"*). A snapshot shares the prefill's device state; a [`DecodeMode::WriteBack`] decode
//! replaces the snapshot's state with the continuation's end state (new buffers), so it never
//! changes the prefill or another snapshot. The trait has no release call, so entries are held
//! in a bounded LRU; decoding an evicted snapshot is a [`BackendError::DecodeFailed`] that says
//! so — never a silent re-prefill.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::thread::JoinHandle;
use std::time::Duration;

use qd_runtime::BackendError;
use qd_runtime::backend::{
    BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, QueryKind, SlotQuery,
    StateBuffer, StateSnapshot,
};
use qd_runtime::choice_head::SlotScore;

use crate::choice::ServedChoices;
use crate::error::{MetalError, Result};
use crate::lora::{self, LoraConfig};
use crate::model::{Model, PrefixState};
use crate::span::{SpanCandidates, SpanPrefix, SpanServing};
use crate::tokenizer::QwenTokenizer;

/// The name in every answer this backend produces.
pub const BACKEND_NAME: &str = "qd-metal/qwen3.5-2b-base/tessl";

const STATE_MAGIC: &[u8; 4] = b"QDM1";
/// Bytes of the host-side state record.
pub const STATE_RECORD_BYTES: usize = 4 + 8 + 8 + 32;

/// How the backend is built. Every field is stated by the caller; nothing is defaulted silently.
#[derive(Debug, Clone)]
pub struct MetalConfig {
    /// The Qwen3.5-2B-Base snapshot directory; `None` resolves the one in the HF cache.
    pub snapshot: Option<PathBuf>,
    /// Hash of the calibration table the runtime is built with. The backend reports it; it does
    /// not own the table.
    pub calibration_hash: String,
    /// Jobs that may wait for the GPU thread. Beyond this, requests are refused `Overloaded`.
    pub queue_capacity: usize,
    /// Prefills and snapshots held at once (LRU beyond this).
    pub max_entries: usize,
    /// Longest prefix + continuation, in tokens. Bounds every state and workspace.
    pub max_tokens: usize,
    /// How long a caller waits for one job.
    pub job_timeout: Duration,
    /// The four job-choice heads, when the release carries them. `None` keeps letter decode.
    pub choice: Option<ServedChoices>,
    /// Explicit byte cap on thread-local `DIGEST_SCRATCH` retention. `None` uses
    /// [`crate::model::DEFAULT_DIGEST_SCRATCH_CAP_BYTES`].
    pub digest_scratch_cap_bytes: Option<usize>,
    /// Optional runtime LoRA adapter served without mutating base weights.
    pub lora: Option<LoraConfig>,
}

/// The 52-byte host record for a device state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateRecord {
    pub entry: u64,
    pub tokens: u64,
    pub digest: [u8; 32],
}

impl StateRecord {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(STATE_RECORD_BYTES);
        b.extend_from_slice(STATE_MAGIC);
        b.extend_from_slice(&self.entry.to_le_bytes());
        b.extend_from_slice(&self.tokens.to_le_bytes());
        b.extend_from_slice(&self.digest);
        b
    }

    pub fn parse(bytes: &[u8]) -> std::result::Result<Self, String> {
        if bytes.len() != STATE_RECORD_BYTES {
            return Err(format!(
                "state record is {} bytes, not {STATE_RECORD_BYTES}; it was not produced by {BACKEND_NAME}",
                bytes.len()
            ));
        }
        if &bytes[..4] != STATE_MAGIC {
            return Err(format!("state record magic is not {STATE_MAGIC:?}"));
        }
        let u64_at = |at: usize| {
            let mut w = [0u8; 8];
            w.copy_from_slice(&bytes[at..at + 8]);
            u64::from_le_bytes(w)
        };
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&bytes[20..52]);
        Ok(Self {
            entry: u64_at(4),
            tokens: u64_at(12),
            digest,
        })
    }
}

struct OwnedQuery {
    suffix: String,
    slot: String,
    rows: usize,
    kind: QueryKind,
}

/// The fields [`batchable`] looks at. Suffix text is not one of them: token length is decided
/// after `continuation_ids`, by [`equal_length_batch`].
struct QueryHead {
    rows: usize,
    kind: QueryKind,
}

impl QueryHead {
    fn from_slot(q: &SlotQuery<'_>) -> Self {
        Self {
            rows: q.rows,
            kind: q.kind,
        }
    }

    fn from_owned(q: &OwnedQuery) -> Self {
        Self {
            rows: q.rows,
            kind: q.kind,
        }
    }
}

/// Whether these queries may share batched read-only forwards over one [`PrefixState`].
///
/// Admits two or more [`DecodeMode::ReadOnly`] letter queries where at least two share a row
/// count (so at least one group batches with `batch >= 2`; [`Worker::decode_batch`] groups by
/// `(seq_len, rows)` and never pads). Write-back is excluded because `Model::run`'s `keep_state`
/// is batch 1. Pointer heads are excluded because they score hidden states, not letter rows.
fn batchable(mode: DecodeMode, queries: &[QueryHead]) -> bool {
    if mode != DecodeMode::ReadOnly
        || queries.len() < 2
        || !queries.iter().all(|q| q.kind == QueryKind::Letters)
    {
        return false;
    }
    // At least one pair must share the same row count to form a batch >= 2.
    for (i, a) in queries.iter().enumerate() {
        if queries[i + 1..].iter().any(|b| b.rows == a.rows) {
            return true;
        }
    }
    false
}

enum Job {
    Prefill {
        prefix: String,
        reply: SyncSender<std::result::Result<PrefillHandle, BackendError>>,
    },
    Snapshot {
        handle: PrefillHandle,
        reply: SyncSender<std::result::Result<StateSnapshot, BackendError>>,
    },
    Decode {
        snapshot: StateSnapshot,
        suffix: String,
        slot: String,
        rows: usize,
        kind: QueryKind,
        mode: DecodeMode,
        reply: SyncSender<std::result::Result<(Logits, StateSnapshot), BackendError>>,
    },
    DecodeBatch {
        snapshot: StateSnapshot,
        queries: Vec<OwnedQuery>,
        mode: DecodeMode,
        reply: SyncSender<std::result::Result<(Vec<Logits>, StateSnapshot), BackendError>>,
    },
    Pooled {
        snapshot: StateSnapshot,
        reply: SyncSender<std::result::Result<Vec<f32>, BackendError>>,
    },
    ScoreChoices {
        snapshot: StateSnapshot,
        reply: SyncSender<std::result::Result<Vec<SlotScore>, BackendError>>,
    },
    ScoreKbMatch {
        snapshot: StateSnapshot,
        digest_sha256: String,
        reply: SyncSender<std::result::Result<SlotScore, BackendError>>,
    },
}

pub struct MetalBackend {
    identity: BackendIdentity,
    /// `None` only inside `drop`, which closes the channel before joining the worker.
    tx: Option<SyncSender<Job>>,
    queue_capacity: usize,
    job_timeout: Duration,
    worker: Option<JoinHandle<()>>,
    /// The tokenizer the worker prefills with, loaded from the same `tokenizer.json`, so the
    /// runtime can fit a request to a window before it reaches the worker. `None` for the CPU
    /// choice fixture, which serves no window.
    encoder: Option<Arc<QwenTokenizer>>,
}

impl MetalBackend {
    /// Start the GPU thread, load the model and tokenizer on it, and wait until it is ready.
    pub fn start(config: MetalConfig) -> Result<Self> {
        if config.queue_capacity == 0 || config.max_entries == 0 || config.max_tokens == 0 {
            return Err(MetalError::Config(
                "queue_capacity, max_entries and max_tokens must all be non-zero".into(),
            ));
        }
        if config.calibration_hash.trim().is_empty() {
            return Err(MetalError::Config("calibration_hash is empty".into()));
        }
        let snapshot = crate::config::resolve_snapshot(config.snapshot.as_deref())?;
        let encoder = Arc::new(QwenTokenizer::load(&snapshot.join("tokenizer.json"))?);
        let (tx, rx) = mpsc::sync_channel::<Job>(config.queue_capacity);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<BackendIdentity>>(1);
        let worker_cfg = config.clone();
        let handle = std::thread::Builder::new()
            .name("qd-metal-gpu".into())
            .spawn(move || {
                let worker = Worker::new(&snapshot, &worker_cfg);
                match worker {
                    Ok(w) => {
                        let id = w.identity(&worker_cfg.calibration_hash);
                        if ready_tx.send(Ok(id)).is_ok() {
                            w.serve(rx);
                        }
                    }
                    Err(e) => {
                        // The starter is waiting on this; if it is gone there is no one to tell.
                        let _gone = ready_tx.send(Err(e));
                    }
                }
            })
            .map_err(|e| MetalError::Gpu(format!("spawn GPU thread: {e}")))?;
        let identity = ready_rx.recv().map_err(|_| {
            MetalError::Gpu("the GPU thread exited before reporting ready".into())
        })??;
        Ok(Self {
            identity,
            tx: Some(tx),
            queue_capacity: config.queue_capacity,
            job_timeout: config.job_timeout,
            worker: Some(handle),
            encoder: Some(encoder),
        })
    }

    fn submit<T>(
        &self,
        make: impl FnOnce(SyncSender<std::result::Result<T, BackendError>>) -> Job,
    ) -> std::result::Result<T, BackendError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let tx = self.tx.as_ref().ok_or_else(|| BackendError::Unavailable {
            detail: "the qd-metal backend is shutting down".into(),
        })?;
        match tx.try_send(make(reply_tx)) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                return Err(BackendError::Overloaded {
                    limit: self.queue_capacity,
                });
            }
            Err(TrySendError::Disconnected(_)) => {
                return Err(BackendError::Unavailable {
                    detail: "the qd-metal GPU thread has exited".into(),
                });
            }
        }
        match reply_rx.recv_timeout(self.job_timeout) {
            Ok(r) => r,
            Err(RecvTimeoutError::Timeout) => Err(BackendError::DeadlineExceeded {
                limit_ms: u64::try_from(self.job_timeout.as_millis()).unwrap_or(u64::MAX),
            }),
            Err(RecvTimeoutError::Disconnected) => Err(BackendError::Unavailable {
                detail: "the qd-metal GPU thread dropped the job without answering".into(),
            }),
        }
    }
}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        // Close the channel first: the worker finishes what is queued, then `recv` fails and it
        // exits. (Sending a shutdown message instead could fail on a full queue and leave the
        // join waiting on a worker blocked in `recv` forever.)
        drop(self.tx.take());
        if let Some(h) = self.worker.take() {
            // A panicked worker has already failed every job it held; nothing to add.
            let _joined = h.join();
        }
    }
}

impl DecisionBackend for MetalBackend {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn prompt_encoder(&self) -> Option<&dyn qd_runtime::window::PromptEncoder> {
        self.encoder
            .as_deref()
            .map(|t| t as &dyn qd_runtime::window::PromptEncoder)
    }

    fn prefill(&self, prefix: &str) -> std::result::Result<PrefillHandle, BackendError> {
        let prefix = prefix.to_string();
        self.submit(|reply| Job::Prefill { prefix, reply })
    }

    fn snapshot(&self, handle: &PrefillHandle) -> std::result::Result<StateSnapshot, BackendError> {
        let handle = handle.clone();
        self.submit(|reply| Job::Snapshot { handle, reply })
    }

    fn decode_slot(
        &self,
        snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        mode: DecodeMode,
    ) -> std::result::Result<Logits, BackendError> {
        let job_snapshot = snapshot.clone();
        let suffix = query.suffix.to_string();
        let slot = query.slot_name.to_string();
        let (rows, kind) = (query.rows, query.kind);
        let (logits, updated) = self.submit(|reply| Job::Decode {
            snapshot: job_snapshot,
            suffix,
            slot,
            rows,
            kind,
            mode,
            reply,
        })?;
        // The worker re-read the device state after the decode; the runtime hashes this.
        *snapshot = updated;
        Ok(logits)
    }

    fn decode_slots(
        &self,
        snapshot: &mut StateSnapshot,
        queries: &[SlotQuery<'_>],
        mode: DecodeMode,
    ) -> std::result::Result<Vec<Logits>, BackendError> {
        if queries.is_empty() {
            return Err(BackendError::DecodeFailed {
                detail: "decode_slots was given no queries".into(),
            });
        }
        let heads: Vec<QueryHead> = queries.iter().map(QueryHead::from_slot).collect();
        // Write-back, a pointer head, one query, or queries with no shared row count stay on
        // `decode_slot`. keep_state is batch 1.
        if !batchable(mode, &heads) {
            let mut out = Vec::with_capacity(queries.len());
            for query in queries {
                out.push(self.decode_slot(snapshot, query, mode)?);
            }
            return Ok(out);
        }
        let job_snapshot = snapshot.clone();
        let owned: Vec<OwnedQuery> = queries
            .iter()
            .map(|q| OwnedQuery {
                suffix: q.suffix.to_string(),
                slot: q.slot_name.to_string(),
                rows: q.rows,
                kind: q.kind,
            })
            .collect();
        let (logits, updated) = self.submit(|reply| Job::DecodeBatch {
            snapshot: job_snapshot,
            queries: owned,
            mode,
            reply,
        })?;
        *snapshot = updated;
        Ok(logits)
    }

    fn pooled_features(
        &self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Vec<f32>, BackendError> {
        let snapshot = snapshot.clone();
        self.submit(|reply| Job::Pooled { snapshot, reply })
    }

    fn score_job_slots(
        &self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Vec<SlotScore>, BackendError> {
        let snapshot = snapshot.clone();
        self.submit(|reply| Job::ScoreChoices { snapshot, reply })
    }

    fn score_kb_match(
        &self,
        snapshot: &StateSnapshot,
        digest_sha256: &str,
    ) -> std::result::Result<SlotScore, BackendError> {
        let snapshot = snapshot.clone();
        let digest_sha256 = digest_sha256.to_owned();
        self.submit(|reply| Job::ScoreKbMatch {
            snapshot,
            digest_sha256,
            reply,
        })
    }
}

// ------------------------------------------------------------------ worker ---

struct Entry {
    /// Device state after the tower's prefill. `None` only when this worker has no tower and the
    /// posting vector was stored for the choice heads; letter decode cannot run on that entry.
    state: Option<Rc<PrefixState>>,
    /// Token count `state` covers. Kept beside `state` so a snapshot does not need the device.
    tokens: u32,
    /// The text `state` covers: the prefill's prefix, extended by any write-back.
    prefix: Rc<str>,
    /// `prefix`'s tokens; always `tokens` long.
    prefix_ids: Rc<[u32]>,
    /// The span head's per-prefix inputs, computed at the prefill and shared by its snapshots.
    span: Rc<SpanPrefix>,
    /// Final-norm hidden state of the last real token. The four choice heads read this vector.
    posting: Rc<[f32]>,
    /// Set for a cached prefill, which decodes never touch (they go through a snapshot).
    is_prefill: bool,
    /// The original prefill's `prompt_digest`, which every handle and snapshot carries.
    prompt_digest: [u8; 32],
    digest: [u8; 32],
    last_used: u64,
}

/// The loaded Qwen tower. Absent only for the choice-fixture worker, which never runs a forward.
struct Tower {
    model: Model,
    tok: QwenTokenizer,
}

struct Worker {
    tower: Option<Tower>,
    /// Posting vector stored by a worker with no tower. `None` once a tower is loaded.
    stored_posting: Option<Rc<[f32]>>,
    /// Whether this release serves a span head, and which.
    span: SpanServing,
    /// The four job-choice heads, when the release carries them.
    choice: Option<ServedChoices>,
    entries: HashMap<u64, Entry>,
    /// prompt_digest -> the prefill entry for it (never written back to).
    prefills: HashMap<[u8; 32], u64>,
    prefix_cache_hits: u64,
    prefix_cache_misses: u64,
    next_id: u64,
    clock: u64,
    max_entries: usize,
    max_tokens: usize,
    poisoned: Option<String>,
}

fn prefill_failed(e: MetalError) -> BackendError {
    BackendError::PrefillFailed {
        detail: e.to_string(),
    }
}

fn decode_failed(e: impl std::fmt::Display) -> BackendError {
    BackendError::DecodeFailed {
        detail: e.to_string(),
    }
}

impl Worker {
    fn new(snapshot: &std::path::Path, cfg: &MetalConfig) -> Result<Self> {
        let rt = tessl::GpuRuntime::new().map_err(MetalError::Gpu)?;
        rt.set_async_encode(true).map_err(MetalError::Gpu)?;
        let mut model = Model::load(&rt, snapshot)?;
        if let Some(cap) = cfg.digest_scratch_cap_bytes {
            model.set_digest_scratch_cap_bytes(cap);
        }
        let tok = QwenTokenizer::load(&snapshot.join("tokenizer.json"))?;
        // A D17 changes every letter score, so a release whose D17 is unbound or unreadable does
        // not start (a span head is refused lazily instead: choice does not depend on it).
        let release_d17 = crate::weights::open_answer_delta(snapshot, model.config().hidden)?;
        if let Some(delta) = release_d17 {
            model.set_answer_delta(delta, *tok.letter_ids())?;
        }
        if let Some(lora_cfg) = &cfg.lora {
            let host = lora::load_host_adapter(
                &lora_cfg.adapter_path,
                model.config(),
                model.weight_hash(),
                &lora_cfg.pins,
            )?;
            let gpu_lora = lora::upload_adapter(&rt, &host)?;
            model.set_lora(gpu_lora)?;
            if let Some(adapter_d17) = host.d17 {
                if model.has_answer_delta() {
                    return Err(MetalError::Weights(
                        "both the release d17.safetensors and the LoRA adapter carry d17.delta; \
                         serve only one readout delta"
                            .into(),
                    ));
                }
                model.set_answer_delta(adapter_d17, *tok.letter_ids())?;
            }
        }
        let span = crate::span::open(snapshot, model.config().hidden);
        Ok(Self {
            tower: Some(Tower { model, tok }),
            stored_posting: None,
            span,
            choice: cfg.choice.clone(),
            entries: HashMap::new(),
            prefills: HashMap::new(),
            prefix_cache_hits: 0,
            prefix_cache_misses: 0,
            next_id: 1,
            clock: 0,
            max_entries: cfg.max_entries,
            max_tokens: cfg.max_tokens,
            poisoned: None,
        })
    }

    /// The real worker loop, with no GPU tower. Every prefill stores `posting` in the field the
    /// GPU prefill fills from `final_hidden`. [`Worker::serve`] then scores `Job::ScoreChoices`
    /// and `Job::Pooled` by the same methods a loaded tower uses.
    #[cfg(test)]
    fn choice_fixture(served: ServedChoices, posting: Rc<[f32]>) -> Result<Self> {
        if posting.is_empty() {
            return Err(MetalError::Config("the posting vector is empty".into()));
        }
        Ok(Self {
            tower: None,
            stored_posting: Some(posting),
            span: SpanServing::Absent,
            choice: Some(served),
            entries: HashMap::new(),
            prefills: HashMap::new(),
            prefix_cache_hits: 0,
            prefix_cache_misses: 0,
            next_id: 1,
            clock: 0,
            max_entries: 4,
            max_tokens: 4096,
            poisoned: None,
        })
    }

    fn identity(&self, calibration_hash: &str) -> BackendIdentity {
        let tower = self
            .tower
            .as_ref()
            .expect("the tower is loaded before its identity is read");
        let letters: Vec<u8> = tower
            .tok
            .letter_ids()
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        // The head the answers read: the tied embedding's letter rows, plus D17 and the span head
        // when the release carries them. A release with neither hashes exactly as it always did.
        let mut head = match tower.model.answer_delta_digest() {
            None => b"qd-metal.head.tied-embedding-letter-rows.v1\0".to_vec(),
            Some(_) => b"qd-metal.head.tied-embedding-letter-rows-plus-d17.v1\0".to_vec(),
        };
        head.extend_from_slice(&tower.model.embed_digest());
        if let Some(d17) = tower.model.answer_delta_digest() {
            head.extend_from_slice(&d17);
        }
        head.extend_from_slice(&letters);
        if let SpanServing::Ready(span) = &self.span {
            head.extend_from_slice(b"qd-metal.span-head.v1\0");
            head.extend_from_slice(&span.file_sha256());
        }
        if let Some(choice) = &self.choice {
            head.extend_from_slice(b"qd-metal.choice-heads.f32.v1\0");
            head.extend_from_slice(&choice.weight_digest());
        }
        if let Some(lora_sha) = tower.model.lora_adapter_digest() {
            head.extend_from_slice(b"qd-metal.lora-adapter.v1\0");
            head.extend_from_slice(&lora_sha);
        }
        let mut labels = b"qd-metal.label-set.v1\0ABCDEFGHIJKLMNOPZ\0".to_vec();
        labels.extend_from_slice(&letters);
        BackendIdentity {
            name: BACKEND_NAME.to_string(),
            tokenizer_hash: tower.tok.hash().to_string(),
            weight_hash: tower.model.weight_hash().to_string(),
            head_hash: qd_runtime::hex(&qd_runtime::sha256(&head)),
            label_set_hash: qd_runtime::hex(&qd_runtime::sha256(&labels)),
            calibration_hash: calibration_hash.to_string(),
            is_model: true,
            state_host_visible: true,
        }
    }

    fn serve(mut self, rx: Receiver<Job>) {
        // Ends when the backend drops its sender and the queue is drained.
        while let Ok(job) = rx.recv() {
            // A caller that timed out has dropped its receiver; a failed send has no one to tell.
            match job {
                Job::Prefill { prefix, reply } => {
                    let r = self.guard().and_then(|()| self.prefill(&prefix));
                    let _gone = reply.send(r);
                }
                Job::Snapshot { handle, reply } => {
                    let r = self.guard().and_then(|()| self.snapshot(&handle));
                    let _gone = reply.send(r);
                }
                Job::Decode {
                    snapshot,
                    suffix,
                    slot,
                    rows,
                    kind,
                    mode,
                    reply,
                } => {
                    let r = self
                        .guard()
                        .and_then(|()| self.decode(snapshot, &suffix, &slot, rows, kind, mode));
                    let _gone = reply.send(r);
                }
                Job::DecodeBatch {
                    snapshot,
                    queries,
                    mode,
                    reply,
                } => {
                    let r = self
                        .guard()
                        .and_then(|()| self.decode_batch(snapshot, &queries, mode));
                    let _gone = reply.send(r);
                }
                Job::Pooled { snapshot, reply } => {
                    let r = self.guard().and_then(|()| self.pooled(&snapshot));
                    let _gone = reply.send(r);
                }
                Job::ScoreChoices { snapshot, reply } => {
                    let r = self.guard().and_then(|()| self.score_choices(&snapshot));
                    let _gone = reply.send(r);
                }
                Job::ScoreKbMatch {
                    snapshot,
                    digest_sha256,
                    reply,
                } => {
                    let r = self
                        .guard()
                        .and_then(|()| self.score_kb_match(&snapshot, &digest_sha256));
                    let _gone = reply.send(r);
                }
            }
        }
    }

    fn guard(&self) -> std::result::Result<(), BackendError> {
        match &self.poisoned {
            Some(reason) => Err(BackendError::Poisoned {
                reason: reason.clone(),
            }),
            None => Ok(()),
        }
    }

    /// A GPU failure poisons the worker: tessl marks its runtime unusable after an encode or
    /// submit failure, and state written by a half-run command buffer cannot be trusted.
    fn note(&mut self, e: &MetalError) {
        if matches!(e, MetalError::Gpu(_)) {
            self.poisoned = Some(e.to_string());
        }
    }

    fn pooled(&mut self, snapshot: &StateSnapshot) -> std::result::Result<Vec<f32>, BackendError> {
        let id = self
            .lookup(&snapshot.backend, &snapshot.state, &snapshot.prompt_digest)
            .map_err(|detail| BackendError::PrefillFailed { detail })?;
        let now = self.tick();
        let e = self
            .entries
            .get_mut(&id)
            .ok_or_else(|| decode_failed("snapshot entry vanished"))?;
        refuse_prefill_handle(e.is_prefill)?;
        e.last_used = now;
        if e.posting.is_empty() {
            return Err(BackendError::Unavailable {
                detail: "this prefill kept no posting vector".into(),
            });
        }
        Ok(e.posting.to_vec())
    }

    fn score_choices(
        &mut self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Vec<SlotScore>, BackendError> {
        if self.choice.is_none() {
            return Err(BackendError::Unavailable {
                detail: "the four choice heads are not in this release".into(),
            });
        }
        let id = self
            .lookup(&snapshot.backend, &snapshot.state, &snapshot.prompt_digest)
            .map_err(decode_failed)?;
        let (posting, is_prefill) = {
            let e = self
                .entries
                .get(&id)
                .ok_or_else(|| decode_failed("snapshot entry vanished"))?;
            (Rc::clone(&e.posting), e.is_prefill)
        };
        refuse_prefill_handle(is_prefill)?;
        let Some(served) = &self.choice else {
            return Err(BackendError::Unavailable {
                detail: "the four choice heads are not in this release".into(),
            });
        };
        served.score(&posting).map_err(decode_failed)
    }

    fn score_kb_match(
        &mut self,
        snapshot: &StateSnapshot,
        digest_sha256: &str,
    ) -> std::result::Result<SlotScore, BackendError> {
        if self
            .choice
            .as_ref()
            .and_then(|c| c.kb_match.as_ref())
            .is_none()
        {
            return Err(BackendError::Unavailable {
                detail: "no career.kb_match head is loaded in this release".into(),
            });
        }
        let id = self
            .lookup(&snapshot.backend, &snapshot.state, &snapshot.prompt_digest)
            .map_err(decode_failed)?;
        let (posting, is_prefill) = {
            let e = self
                .entries
                .get(&id)
                .ok_or_else(|| decode_failed("snapshot entry vanished"))?;
            (Rc::clone(&e.posting), e.is_prefill)
        };
        refuse_prefill_handle(is_prefill)?;
        let Some(served) = &self.choice else {
            return Err(BackendError::Unavailable {
                detail: "no career.kb_match head is loaded in this release".into(),
            });
        };
        match served.score_kb_match(&posting, digest_sha256) {
            Ok(Some(score)) => Ok(score),
            Ok(None) => Err(BackendError::Unavailable {
                detail: "no career.kb_match head is loaded in this release".into(),
            }),
            Err(e) => Err(decode_failed(e)),
        }
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn insert(&mut self, entry: Entry) -> u64 {
        while self.entries.len() >= self.max_entries {
            let Some((&oldest, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_used) else {
                break;
            };
            self.entries.remove(&oldest);
            self.prefills.retain(|_, id| *id != oldest);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.entries.insert(id, entry);
        id
    }

    fn record(&self, id: u64) -> std::result::Result<StateRecord, String> {
        let e = self
            .entries
            .get(&id)
            .ok_or_else(|| format!("entry {id} is gone"))?;
        Ok(StateRecord {
            entry: id,
            tokens: u64::from(e.tokens),
            digest: e.digest,
        })
    }

    fn prefill(&mut self, prefix: &str) -> std::result::Result<PrefillHandle, BackendError> {
        let prompt_digest = qd_runtime::sha256(prefix.as_bytes());
        let now = self.tick();
        if let Some(&id) = self.prefills.get(&prompt_digest)
            && let Some(e) = self.entries.get_mut(&id)
            && &*e.prefix == prefix
        {
            self.prefix_cache_hits += 1;
            e.last_used = now;
            let tokens = e.tokens as usize;
            let rec = self
                .record(id)
                .map_err(|m| BackendError::PrefillFailed { detail: m })?;
            return Ok(PrefillHandle {
                backend: BACKEND_NAME.to_string(),
                prompt_digest,
                token_count: tokens,
                state: StateBuffer::from_bytes(rec.to_bytes()),
            });
        }
        self.prefix_cache_misses += 1;
        if self.tower.is_none() {
            return self.prefill_stored(prefix, prompt_digest, now);
        }
        let (ids, offsets) = self
            .tower
            .as_ref()
            .ok_or_else(|| prefill_failed(MetalError::Config("this worker has no model".into())))?
            .tok
            .encode_untrusted_with_offsets(prefix)
            .map_err(prefill_failed)?;
        if ids.is_empty() {
            return Err(prefill_failed(MetalError::Input(
                "the prefix encodes to no tokens".into(),
            )));
        }
        if ids.len() > self.max_tokens {
            return Err(prefill_failed(MetalError::Input(format!(
                "the prefix is {} tokens; this backend serves at most {}",
                ids.len(),
                self.max_tokens
            ))));
        }
        let n_tokens = ids.len();
        let prefilled = self
            .tower
            .as_mut()
            .ok_or_else(|| prefill_failed(MetalError::Config("this worker has no model".into())))?
            .model
            .prefill(&ids);
        let result = prefilled.and_then(|(out, state)| {
            let digest = state.digest()?;
            let span = self.span_prefix(prefix, &offsets, &out)?;
            let last = u32::try_from(n_tokens - 1).map_err(|_| {
                MetalError::Input(format!(
                    "the prefix's last token index {} does not fit in u32",
                    n_tokens - 1
                ))
            })?;
            let posting = self
                .tower
                .as_mut()
                .ok_or_else(|| MetalError::Config("this worker has no model".into()))?
                .model
                .final_hidden(&out, &[last])?;
            Ok((state, digest, span, posting))
        });
        let (state, digest, span, posting) = match result {
            Ok(v) => v,
            Err(e) => {
                self.note(&e);
                return Err(prefill_failed(e));
            }
        };
        let tokens = state.tokens();
        let id = self.insert(Entry {
            state: Some(Rc::new(state)),
            tokens,
            prefix: Rc::from(prefix),
            prefix_ids: Rc::from(ids),
            span: Rc::new(span),
            posting: Rc::from(posting),
            is_prefill: true,
            prompt_digest,
            digest,
            last_used: now,
        });
        self.prefills.insert(prompt_digest, id);
        let rec = self
            .record(id)
            .map_err(|m| BackendError::PrefillFailed { detail: m })?;
        Ok(PrefillHandle {
            backend: BACKEND_NAME.to_string(),
            prompt_digest,
            token_count: tokens as usize,
            state: StateBuffer::from_bytes(rec.to_bytes()),
        })
    }

    /// Prefill when this worker has no tower. The posting vector is the one the fixture stored,
    /// which is the field a GPU prefill fills from `final_hidden` of the last real token.
    fn prefill_stored(
        &mut self,
        prefix: &str,
        prompt_digest: [u8; 32],
        now: u64,
    ) -> std::result::Result<PrefillHandle, BackendError> {
        let posting = self
            .stored_posting
            .clone()
            .ok_or_else(|| BackendError::PrefillFailed {
                detail: "this worker has no model".into(),
            })?;
        let mut bytes = Vec::with_capacity(posting.len() * 4);
        for value in posting.iter() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let digest = qd_runtime::sha256(&bytes);
        let tokens = 1u32;
        let id = self.insert(Entry {
            state: None,
            tokens,
            prefix: Rc::from(prefix),
            prefix_ids: Rc::from([0u32]),
            span: Rc::new(SpanPrefix::NotComputed),
            posting,
            is_prefill: true,
            prompt_digest,
            digest,
            last_used: now,
        });
        self.prefills.insert(prompt_digest, id);
        let rec = self
            .record(id)
            .map_err(|m| BackendError::PrefillFailed { detail: m })?;
        Ok(PrefillHandle {
            backend: BACKEND_NAME.to_string(),
            prompt_digest,
            token_count: tokens as usize,
            state: StateBuffer::from_bytes(rec.to_bytes()),
        })
    }

    /// The span head's inputs for a prefix just prefilled: the context's lines mapped to tokens, and
    /// the tower's hidden state at them. A prefix whose lines cannot be mapped is not a failed
    /// prefill (its choice slots are fine): it is a [`SpanPrefix::Refused`] that span queries
    /// report. A GPU failure is an error.
    fn span_prefix(
        &self,
        prefix: &str,
        offsets: &[(usize, usize)],
        out: &crate::model::RunOutput,
    ) -> Result<SpanPrefix> {
        if !matches!(self.span, SpanServing::Ready(_)) {
            return Ok(SpanPrefix::NotComputed);
        }
        match crate::span::plan_candidates(prefix, offsets) {
            Err(e) => Ok(SpanPrefix::Refused(e.to_string())),
            Ok(tokens) => {
                let rows = tokens
                    .iter()
                    .map(|&t| {
                        u32::try_from(t)
                            .map_err(|_| MetalError::Input(format!("token {t} exceeds u32")))
                    })
                    .collect::<Result<Vec<u32>>>()?;
                let hidden = self
                    .tower
                    .as_ref()
                    .ok_or_else(|| MetalError::Config("this worker has no model".into()))?
                    .model
                    .final_hidden(out, &rows)?;
                Ok(SpanPrefix::Ready(SpanCandidates { tokens, hidden }))
            }
        }
    }

    fn lookup(
        &self,
        backend: &str,
        state: &StateBuffer,
        prompt_digest: &[u8; 32],
    ) -> std::result::Result<u64, String> {
        if backend != BACKEND_NAME {
            return Err(format!(
                "state belongs to backend {backend:?}, not {BACKEND_NAME}"
            ));
        }
        let rec = StateRecord::parse(state.as_bytes())?;
        let e = self.entries.get(&rec.entry).ok_or_else(|| {
            format!(
                "state entry {} is no longer held (evicted after {} newer entries, or from an \
                 earlier process); prefill again",
                rec.entry, self.max_entries
            )
        })?;
        if &e.prompt_digest != prompt_digest || u64::from(e.tokens) != rec.tokens {
            return Err(format!(
                "state entry {} does not match the handle it came with",
                rec.entry
            ));
        }
        Ok(rec.entry)
    }

    fn snapshot(
        &mut self,
        handle: &PrefillHandle,
    ) -> std::result::Result<StateSnapshot, BackendError> {
        let id = self
            .lookup(&handle.backend, &handle.state, &handle.prompt_digest)
            .map_err(|detail| BackendError::PrefillFailed { detail })?;
        let now = self.tick();
        let src = &self.entries[&id];
        let tokens = src.tokens as usize;
        let entry = Entry {
            state: src.state.clone(),
            tokens: src.tokens,
            prefix: Rc::clone(&src.prefix),
            prefix_ids: Rc::clone(&src.prefix_ids),
            span: Rc::clone(&src.span),
            posting: Rc::clone(&src.posting),
            is_prefill: false,
            prompt_digest: src.prompt_digest,
            digest: src.digest,
            last_used: now,
        };
        let new_id = self.insert(entry);
        let rec = self
            .record(new_id)
            .map_err(|detail| BackendError::PrefillFailed { detail })?;
        Ok(StateSnapshot {
            backend: BACKEND_NAME.to_string(),
            prompt_digest: handle.prompt_digest,
            token_count: tokens,
            state: StateBuffer::from_bytes(rec.to_bytes()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode(
        &mut self,
        mut snapshot: StateSnapshot,
        suffix: &str,
        slot: &str,
        rows: usize,
        kind: QueryKind,
        mode: DecodeMode,
    ) -> std::result::Result<(Logits, StateSnapshot), BackendError> {
        // A pointer query needs a served head; without one it is refused before any forward, with
        // the reason (no head in the release, or a head the loader would not serve).
        match (&self.span, kind) {
            (_, QueryKind::Letters) => {}
            (SpanServing::Absent, _) => refuse_non_letter(kind, slot)?,
            (SpanServing::Refused(reason), _) => return Err(refuse_span_head(kind, slot, reason)),
            (SpanServing::Ready(_), _) => {}
        }
        let id = self
            .lookup(&snapshot.backend, &snapshot.state, &snapshot.prompt_digest)
            .map_err(decode_failed)?;
        if kind == QueryKind::Letters && self.choice.is_some() {
            let (posting, is_prefill) = {
                let e = self
                    .entries
                    .get(&id)
                    .ok_or_else(|| decode_failed("snapshot entry vanished"))?;
                (Rc::clone(&e.posting), e.is_prefill)
            };
            let Some(served) = &self.choice else {
                return Err(decode_failed(
                    "the four choice heads are not in this release",
                ));
            };
            match served.slot_logits(&posting, slot, rows) {
                Ok(Some(values)) => {
                    refuse_prefill_handle(is_prefill)?;
                    return Ok((
                        Logits {
                            kind,
                            values,
                            final_hidden_row: Some(posting.to_vec()),
                        },
                        snapshot,
                    ));
                }
                Ok(None) => {}
                Err(e) => return Err(decode_failed(e)),
            }
        }
        let answers = if kind == QueryKind::Letters {
            let tower = self
                .tower
                .as_ref()
                .ok_or_else(|| decode_failed("this worker has no model"))?;
            tower.tok.answer_ids(rows).map_err(decode_failed)?
        } else {
            Vec::new()
        };
        let now = self.tick();
        let (state, prefix, prefix_ids, span_prefix) = {
            let e = self
                .entries
                .get_mut(&id)
                .ok_or_else(|| decode_failed("snapshot entry vanished"))?;
            refuse_prefill_handle(e.is_prefill)?;
            e.last_used = now;
            (
                e.state.clone(),
                Rc::clone(&e.prefix),
                Rc::clone(&e.prefix_ids),
                Rc::clone(&e.span),
            )
        };
        let state = state.ok_or_else(|| decode_failed("this snapshot has no device state"))?;
        // The context's lines, mapped at the prefill. The runtime asks for `line_count + 1` rows;
        // a head scored over any other count is refused here, not truncated or padded.
        let candidates: Option<&SpanCandidates> = match (&*span_prefix, kind) {
            (_, QueryKind::Letters) => None,
            (SpanPrefix::Ready(c), _) => {
                if rows != c.tokens.len() + 1 {
                    return Err(decode_failed(format!(
                        "slot `{slot}` asks the {} head for {rows} rows, but the context has {} lines \
                         (line_count + 1 = {})",
                        kind.as_str(),
                        c.tokens.len(),
                        c.tokens.len() + 1
                    )));
                }
                Some(c)
            }
            (SpanPrefix::Refused(reason), _) => {
                return Err(decode_failed(format!(
                    "slot `{slot}`: the {} head cannot be read for this context: {reason}",
                    kind.as_str()
                )));
            }
            (SpanPrefix::NotComputed, _) => {
                return Err(decode_failed(format!(
                    "slot `{slot}`: this prefix was prefilled without the span head's inputs"
                )));
            }
        };
        let (cont, all, whole) = {
            let tower = self
                .tower
                .as_ref()
                .ok_or_else(|| decode_failed("this worker has no model"))?;
            continuation_ids(
                &tower.tok,
                id,
                state.tokens(),
                &prefix,
                &prefix_ids,
                suffix,
                slot,
                self.max_tokens,
            )?
        };
        let seq = u32::try_from(cont.len()).map_err(decode_failed)?;
        let keep = mode == DecodeMode::WriteBack;
        let result = (|| -> Result<ContinuationOutput> {
            let mut out = self
                .tower
                .as_mut()
                .ok_or_else(|| MetalError::Config("this worker has no model".into()))?
                .model
                .run(&cont, 1, seq, Some(&state), keep, None)?;
            // The query is the last token of the suffix: the position the letters and span head
            // both read. Extract the post-final-norm hidden vector (width 2048) alongside logits.
            let query_hidden = self
                .tower
                .as_mut()
                .ok_or_else(|| MetalError::Config("this worker has no model".into()))?
                .model
                .final_hidden(&out, &[seq - 1])?;
            let values = match (candidates, &self.span) {
                (Some(c), SpanServing::Ready(head)) => {
                    let scores = head.scores(&c.hidden, c.tokens.len(), &query_hidden)?;
                    if kind == QueryKind::PointerStart {
                        scores.start
                    } else {
                        scores.end
                    }
                }
                _ => {
                    self.tower
                        .as_mut()
                        .ok_or_else(|| MetalError::Config("this worker has no model".into()))?
                        .model
                        .score(&out, &[seq - 1], &answers)?
                        .logits
                }
            };
            let new_state = out.state.take();
            // The digest is re-read from the device after the decode ran.
            let digest = match &new_state {
                Some(s) => s.digest()?,
                None => state.digest()?,
            };
            Ok((values, query_hidden, new_state, digest))
        })();
        let (values, query_hidden, new_state, digest) = match result {
            Ok(v) => v,
            Err(e) => {
                self.note(&e);
                return Err(decode_failed(e));
            }
        };
        let e = self
            .entries
            .get_mut(&id)
            .ok_or_else(|| decode_failed("snapshot entry vanished during the decode"))?;
        if let Some(s) = new_state {
            // Write-back: the state now covers prefix + suffix, and so does the entry's text.
            e.tokens = s.tokens();
            e.state = Some(Rc::new(s));
            e.prefix = Rc::from(whole.as_str());
            e.prefix_ids = Rc::from(all);
        }
        e.digest = digest;
        let rec = StateRecord {
            entry: id,
            tokens: u64::from(e.tokens),
            digest,
        };
        snapshot.token_count = e.tokens as usize;
        snapshot.state = StateBuffer::from_bytes(rec.to_bytes());
        Ok((
            Logits {
                kind,
                values,
                final_hidden_row: Some(query_hidden),
            },
            snapshot,
        ))
    }

    /// Two or more read-only letter queries over a shared [`PrefixState`].
    ///
    /// Queries are grouped by `(suffix_token_len, answer_rows)` so every group of equal length and
    /// row count runs in one batched forward without padding (padding would attend). Single-member
    /// groups still run over the same prefix state in batch 1, and the device state digest is
    /// re-read once after all groups complete.
    fn decode_batch(
        &mut self,
        snapshot: StateSnapshot,
        queries: &[OwnedQuery],
        mode: DecodeMode,
    ) -> std::result::Result<(Vec<Logits>, StateSnapshot), BackendError> {
        let heads: Vec<QueryHead> = queries.iter().map(QueryHead::from_owned).collect();
        // A job-choice slot is scored from the posting vector, not from a letter-row batch.
        if let Some(served) = &self.choice
            && queries
                .iter()
                .any(|q| served.contains_slot(q.slot.as_str()))
        {
            return self.decode_each(snapshot, queries, mode);
        }
        // Same predicate as `decode_slots`. A write-back, a pointer head, one query, or queries
        // with no shared row count never reach `model.run` here.
        if !batchable(mode, &heads) {
            return self.decode_each(snapshot, queries, mode);
        }
        let id = self
            .lookup(&snapshot.backend, &snapshot.state, &snapshot.prompt_digest)
            .map_err(decode_failed)?;
        let now = self.tick();
        let (state, prefix, prefix_ids) = {
            let e = self
                .entries
                .get_mut(&id)
                .ok_or_else(|| decode_failed("snapshot entry vanished"))?;
            refuse_prefill_handle(e.is_prefill)?;
            e.last_used = now;
            (
                e.state.clone(),
                Rc::clone(&e.prefix),
                Rc::clone(&e.prefix_ids),
            )
        };
        let state = state.ok_or_else(|| decode_failed("this snapshot has no device state"))?;
        // Every suffix takes the same continuation checks as `decode` (boundary merge, empty
        // suffix, token-count mismatch, max tokens) before any forward.
        let (conts, answers_by_rows) = {
            let tower = self
                .tower
                .as_ref()
                .ok_or_else(|| decode_failed("this worker has no model"))?;
            let mut conts: Vec<Vec<u32>> = Vec::with_capacity(queries.len());
            let mut answers_by_rows: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            for q in queries {
                let (c, _, _) = continuation_ids(
                    &tower.tok,
                    id,
                    state.tokens(),
                    &prefix,
                    &prefix_ids,
                    &q.suffix,
                    &q.slot,
                    self.max_tokens,
                )?;
                if !answers_by_rows.contains_key(&q.rows) {
                    let ans = tower.tok.answer_ids(q.rows).map_err(decode_failed)?;
                    answers_by_rows.insert(q.rows, ans);
                }
                conts.push(c);
            }
            (conts, answers_by_rows)
        };

        // Group query indices by `(seq_len, rows)` — no padding across unequal lengths.
        let mut groups: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (idx, (q, cont)) in queries.iter().zip(&conts).enumerate() {
            groups.entry((cont.len(), q.rows)).or_default().push(idx);
        }

        // If every group is singleton (all distinct lengths), fall back to `decode_each`.
        if groups.values().all(|g| g.len() < 2) {
            return self.decode_each(snapshot, queries, mode);
        }

        let mut out_slots: Vec<Option<Logits>> = vec![None; queries.len()];
        let digest = (|| -> Result<[u8; 32]> {
            let model = &mut self
                .tower
                .as_mut()
                .ok_or_else(|| MetalError::Config("this worker has no model".into()))?
                .model;
            let hidden_dim = model.config().hidden;
            for ((_seq_len, rows), indices) in &groups {
                let slices: Vec<&[u32]> = indices.iter().map(|&i| conts[i].as_slice()).collect();
                let (ids, seq) = equal_length_batch_many(&slices).ok_or_else(|| {
                    MetalError::Input("batched continuation group has invalid length".into())
                })?;
                let batch = u32::try_from(indices.len()).map_err(|_| {
                    MetalError::Input(format!(
                        "batched continuation count {} exceeds u32",
                        indices.len()
                    ))
                })?;
                let score_at = batch_score_rows_many(batch, seq).ok_or_else(|| {
                    MetalError::Input(format!(
                        "batched continuation of {batch} x {seq} tokens has no in-range score row"
                    ))
                })?;
                let answers = &answers_by_rows[rows];
                let out = model.run(&ids, batch, seq, Some(&state), false, None)?;
                let scores = model.score(&out, &score_at, answers)?;
                let expected_logits = answers.len() * indices.len();
                if scores.logits.len() != expected_logits {
                    return Err(MetalError::Gpu(format!(
                        "batched decode returned {} logits, want {expected_logits}",
                        scores.logits.len(),
                    )));
                }
                let hidden = model.final_hidden(&out, &score_at)?;
                let expected_hidden = hidden_dim * indices.len();
                if hidden.len() != expected_hidden {
                    return Err(MetalError::Gpu(format!(
                        "batched decode returned {} hidden values, want {expected_hidden}",
                        hidden.len(),
                    )));
                }
                let n = answers.len();
                for (pos, &orig_idx) in indices.iter().enumerate() {
                    out_slots[orig_idx] = Some(Logits {
                        kind: queries[orig_idx].kind,
                        values: scores.logits[pos * n..(pos + 1) * n].to_vec(),
                        final_hidden_row: Some(
                            hidden[pos * hidden_dim..(pos + 1) * hidden_dim].to_vec(),
                        ),
                    });
                }
            }
            state.digest()
        })();
        let digest = match digest {
            Ok(d) => d,
            Err(e) => {
                self.note(&e);
                return Err(decode_failed(e));
            }
        };
        let mut snapshot = snapshot;
        let e = self
            .entries
            .get_mut(&id)
            .ok_or_else(|| decode_failed("snapshot entry vanished during the decode"))?;
        e.digest = digest;
        let rec = StateRecord {
            entry: id,
            tokens: u64::from(e.tokens),
            digest,
        };
        snapshot.token_count = e.tokens as usize;
        snapshot.state = StateBuffer::from_bytes(rec.to_bytes());
        let logits: Vec<Logits> = out_slots
            .into_iter()
            .enumerate()
            .map(|(i, slot)| {
                slot.ok_or_else(|| decode_failed(format!("batched decode missed query {i}")))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((logits, snapshot))
    }

    fn decode_each(
        &mut self,
        snapshot: StateSnapshot,
        queries: &[OwnedQuery],
        mode: DecodeMode,
    ) -> std::result::Result<(Vec<Logits>, StateSnapshot), BackendError> {
        let mut snapshot = snapshot;
        let mut logits = Vec::with_capacity(queries.len());
        for q in queries {
            let (row, next) = self.decode(snapshot, &q.suffix, &q.slot, q.rows, q.kind, mode)?;
            snapshot = next;
            logits.push(row);
        }
        Ok((logits, snapshot))
    }
}

fn refuse_non_letter(kind: QueryKind, slot: &str) -> std::result::Result<(), BackendError> {
    if kind == QueryKind::Letters {
        return Ok(());
    }
    Err(decode_failed(format!(
        "slot `{slot}` asks for the {} head; the base weights have no pointer head, only \
         the tied LM head's letter rows",
        kind.as_str()
    )))
}

/// A pointer query against a release whose span head is present but not served.
fn refuse_span_head(kind: QueryKind, slot: &str, reason: &str) -> BackendError {
    decode_failed(format!(
        "slot `{slot}` asks for the {} head; this release carries a span head the loader does not \
         serve: {reason}",
        kind.as_str()
    ))
}

fn refuse_prefill_handle(is_prefill: bool) -> std::result::Result<(), BackendError> {
    if is_prefill {
        Err(decode_failed(
            "decode was handed a prefill handle's state, not a snapshot's; the cached \
             prefill is shared by later requests and is never decoded from directly",
        ))
    } else {
        Ok(())
    }
}

/// Row-major ids for one batch-2 continuation, when both passes have the same non-zero length.
///
/// A shorter row is not padded: padding would attend, and the score would land on the pad
/// instead of the suffix's last token. Empty rows are not a forward (`Model::run` rejects
/// `seq == 0`). A length that does not fit in `u32` is `None`, so the caller takes two decodes
/// and each one still refuses before `model.run`.
pub(crate) fn equal_length_batch(a: &[u32], b: &[u32]) -> Option<(Vec<u32>, u32)> {
    equal_length_batch_many(&[a, b])
}

/// Row-major ids for an N-row continuation when all rows have the same non-zero length.
pub(crate) fn equal_length_batch_many(rows: &[&[u32]]) -> Option<(Vec<u32>, u32)> {
    let first = *rows.first()?;
    if first.is_empty() {
        return None;
    }
    let seq = u32::try_from(first.len()).ok()?;
    if rows.iter().any(|r| r.len() != first.len()) {
        return None;
    }
    let total = first.len().checked_mul(rows.len())?;
    let mut ids = Vec::with_capacity(total);
    for r in rows {
        ids.extend_from_slice(r);
    }
    Some((ids, seq))
}

#[cfg(test)]
fn shared_seq_len(a: usize, b: usize) -> Option<u32> {
    if a == 0 || a != b {
        return None;
    }
    u32::try_from(a).ok()
}

/// Last-token rows of a batch-2 forward, row-major: `seq - 1` and `2 * seq - 1`.
///
/// `None` when `seq` is 0 or `2 * seq` does not fit in `u32`. A wrapping multiply would score
/// the wrong row. `decode_batch` and `decision::run_decision` both refuse on `None` before
/// `model.run`. The slow path never multiplies.
pub(crate) fn batch_score_rows(seq: u32) -> Option<[u32; 2]> {
    let first = seq.checked_sub(1)?;
    let second = seq.checked_mul(2)?.checked_sub(1)?;
    Some([first, second])
}

/// Last-token rows of a `batch`-row forward of length `seq`: `seq - 1, 2*seq - 1, ..., batch*seq - 1`.
pub(crate) fn batch_score_rows_many(batch: u32, seq: u32) -> Option<Vec<u32>> {
    if batch == 0 || seq == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(batch as usize);
    for b in 1..=batch {
        let end = seq.checked_mul(b)?.checked_sub(1)?;
        out.push(end);
    }
    Some(out)
}

/// The 8 arguments are the call's whole input (the entry's id and state length are only there
/// to refuse a mismatch); every caller, tests included, passes them by name in this order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn continuation_ids(
    tok: &QwenTokenizer,
    id: u64,
    state_tokens: u32,
    prefix: &str,
    prefix_ids: &[u32],
    suffix: &str,
    slot: &str,
    max_tokens: usize,
) -> std::result::Result<(Vec<u32>, Vec<u32>, String), BackendError> {
    // The continuation's tokens are those of prefix + suffix after the prefix's: the model
    // must see exactly what one pass over the whole prompt would. A tokenization that merges
    // across the boundary is refused, not approximated.
    let mut whole = String::with_capacity(prefix.len() + suffix.len());
    whole.push_str(prefix);
    whole.push_str(suffix);
    let all = tok.encode_untrusted(&whole).map_err(decode_failed)?;
    if all.len() <= prefix_ids.len() || all[..prefix_ids.len()] != prefix_ids[..] {
        return Err(decode_failed(format!(
            "slot `{slot}`: prefix + suffix does not tokenize as the prefix's tokens followed \
             by the suffix's ({} vs {} prefix tokens); the continuation would not be the prompt",
            all.len(),
            prefix_ids.len()
        )));
    }
    if state_tokens as usize != prefix_ids.len() {
        return Err(decode_failed(format!(
            "entry {id}: state holds {} tokens but its text is {}",
            state_tokens,
            prefix_ids.len()
        )));
    }
    let cont = all[prefix_ids.len()..].to_vec();
    if cont.is_empty() {
        return Err(decode_failed(format!(
            "slot `{slot}`: the suffix adds no tokens"
        )));
    }
    if state_tokens as usize + cont.len() > max_tokens {
        return Err(decode_failed(format!(
            "prefix + suffix is {} tokens; this backend serves at most {}",
            state_tokens as usize + cont.len(),
            max_tokens
        )));
    }
    Ok((cont, all, whole))
}

/// Spawn the real [`Worker::serve`] loop with no GPU tower. Prefill stores `posting` in the field
/// a GPU prefill fills from `final_hidden`. `pooled_features` and `score_job_slots` are the
/// production methods: the worker handles `Job::Pooled` and `Job::ScoreChoices`.
/// One continuation's letter logits, final hidden row, kept prefix state (write-back only) and
/// state digest.
type ContinuationOutput = (Vec<f32>, Vec<f32>, Option<PrefixState>, [u8; 32]);

#[cfg(test)]
pub(crate) fn start_choice_host(served: ServedChoices, posting: Vec<f32>) -> Result<MetalBackend> {
    if posting.is_empty() {
        return Err(MetalError::Config("the posting vector is empty".into()));
    }
    let identity = BackendIdentity {
        name: BACKEND_NAME.to_string(),
        tokenizer_hash: "choice-fixture".into(),
        weight_hash: "choice-fixture".into(),
        head_hash: qd_runtime::hex(&served.weight_digest()),
        label_set_hash: "choice-fixture".into(),
        calibration_hash: served.table.hash(),
        is_model: true,
        state_host_visible: true,
    };
    let (tx, rx) = mpsc::sync_channel::<Job>(4);
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);
    // The worker is built on the thread that serves it. Its `Rc` fields, and the GPU tower's
    // Metal objects, are not `Send`. `Worker::new` does the same for a real model.
    let handle = std::thread::Builder::new()
        .name("qd-metal-choice-fixture".into())
        .spawn(move || {
            let worker = match Worker::choice_fixture(served, Rc::from(posting)) {
                Ok(worker) => worker,
                Err(err) => {
                    let _gone = ready_tx.send(Err(err));
                    return;
                }
            };
            if ready_tx.send(Ok(())).is_ok() {
                worker.serve(rx);
            }
        })
        .map_err(|e| MetalError::Gpu(format!("spawn choice fixture: {e}")))?;
    ready_rx
        .recv()
        .map_err(|_| MetalError::Gpu("the choice worker exited before reporting ready".into()))??;
    Ok(MetalBackend {
        identity,
        tx: Some(tx),
        queue_capacity: 4,
        job_timeout: Duration::from_secs(30),
        worker: Some(handle),
        encoder: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_record_round_trips_and_refuses_foreign_bytes() {
        let r = StateRecord {
            entry: 7,
            tokens: 1234,
            digest: [9; 32],
        };
        let b = r.to_bytes();
        assert_eq!(b.len(), STATE_RECORD_BYTES);
        assert_eq!(StateRecord::parse(&b).unwrap(), r);
        assert!(StateRecord::parse(&b[..51]).unwrap_err().contains("52"));
        let mut bad = b.clone();
        bad[0] = b'X';
        assert!(StateRecord::parse(&bad).unwrap_err().contains("magic"));
        // The reference backend's 512-byte state is not one of ours.
        assert!(StateRecord::parse(&[0u8; 512]).is_err());
    }

    #[test]
    fn a_changed_digest_changes_the_bytes_the_runtime_hashes() {
        let a = StateRecord {
            entry: 1,
            tokens: 5,
            digest: [0; 32],
        };
        let b = StateRecord {
            digest: [1; 32],
            ..a
        };
        assert_ne!(
            StateBuffer::from_bytes(a.to_bytes()).digest(),
            StateBuffer::from_bytes(b.to_bytes()).digest()
        );
    }

    #[test]
    fn the_backend_handle_is_send_and_sync() {
        fn require<T: Send + Sync>() {}
        require::<MetalBackend>();
    }

    /// Attacks the continuation boundary: a suffix whose tokens merge into the prefix must be
    /// refused, an empty suffix must be refused, and a suffix that really continues must come
    /// back as exactly the tail of the joint encoding. No GPU.
    #[test]
    #[ignore = "needs the model snapshot's tokenizer"]
    fn continuation_ids_refuses_a_merged_boundary_and_an_empty_suffix() {
        let snap = crate::config::resolve_snapshot(None).expect("snapshot");
        let tok = QwenTokenizer::load(&snap.join("tokenizer.json")).expect("tokenizer");
        let texts = [
            "hello",
            "unhappy",
            "foo bar",
            "a b",
            "prefix suffix",
            "12345",
            "The cat",
            "in the",
        ];
        let mut merges = 0usize;
        let mut kept = 0usize;
        for text in texts {
            let joint = tok.encode_untrusted(text).unwrap();
            for split in 1..text.len() {
                if !text.is_char_boundary(split) {
                    continue;
                }
                let (prefix, suffix) = text.split_at(split);
                if suffix.is_empty() {
                    continue;
                }
                let prefix_ids = tok.encode_untrusted(prefix).unwrap();
                let result = continuation_ids(
                    &tok,
                    1,
                    u32::try_from(prefix_ids.len()).unwrap(),
                    prefix,
                    &prefix_ids,
                    suffix,
                    "probe",
                    10_000,
                );
                let aligns =
                    joint.len() > prefix_ids.len() && joint[..prefix_ids.len()] == prefix_ids[..];
                if aligns {
                    let (cont, all, whole) = result.expect("a real continuation was refused");
                    assert_eq!(all, joint, "{prefix:?}|{suffix:?}");
                    assert_eq!(cont, joint[prefix_ids.len()..], "{prefix:?}|{suffix:?}");
                    assert_eq!(whole, format!("{prefix}{suffix}"));
                    kept += 1;
                    let tight = continuation_ids(
                        &tok,
                        1,
                        u32::try_from(prefix_ids.len()).unwrap(),
                        prefix,
                        &prefix_ids,
                        suffix,
                        "probe",
                        prefix_ids.len() + cont.len(),
                    );
                    assert!(tight.is_ok(), "exact max_tokens must fit");
                    let over = continuation_ids(
                        &tok,
                        1,
                        u32::try_from(prefix_ids.len()).unwrap(),
                        prefix,
                        &prefix_ids,
                        suffix,
                        "probe",
                        prefix_ids.len() + cont.len() - 1,
                    );
                    assert!(over.is_err(), "one token over max_tokens must be refused");
                } else {
                    assert!(
                        result.is_err(),
                        "accepted a boundary that does not continue: {prefix:?}|{suffix:?}"
                    );
                    merges += 1;
                }
            }
        }
        assert!(
            kept > 0,
            "no continuation aligned; the probes never exercised the success path"
        );
        assert!(
            merges > 0,
            "no boundary merge in the probes; the refusal path was not exercised"
        );

        let prefix_ids = tok.encode_untrusted("hello").unwrap();
        let empty = continuation_ids(
            &tok,
            1,
            u32::try_from(prefix_ids.len()).unwrap(),
            "hello",
            &prefix_ids,
            "",
            "empty",
            10_000,
        );
        assert!(empty.is_err(), "an empty suffix must not decode");

        let mismatch = continuation_ids(
            &tok,
            7,
            u32::try_from(prefix_ids.len()).unwrap() + 3,
            "hello",
            &prefix_ids,
            " there",
            "mismatch",
            10_000,
        );
        assert!(
            mismatch.is_err(),
            "a state whose token count disagrees with its text must be refused"
        );
    }

    fn letters(rows: usize) -> QueryHead {
        QueryHead {
            rows,
            kind: QueryKind::Letters,
        }
    }

    fn head(rows: usize, kind: QueryKind) -> QueryHead {
        QueryHead { rows, kind }
    }

    /// Removing any one arm of `batchable` admits a forward `Model::run` cannot score correctly:
    /// write-back needs `keep_state`, which is batch 1; a pointer head would be scored as letters;
    /// a different row count would score both passes with one answer-id list.
    #[test]
    fn the_batch_path_admits_two_or_more_readonly_letter_queries_with_shared_rows() {
        let pair = [letters(5), letters(5)];
        assert!(
            batchable(DecodeMode::ReadOnly, &pair),
            "the product choice path is this shape"
        );
        assert!(
            batchable(DecodeMode::ReadOnly, &[letters(5), letters(5), letters(5)]),
            "three equal-row letter queries must batch"
        );
        assert!(
            batchable(
                DecodeMode::ReadOnly,
                &[letters(5), letters(5), letters(6), letters(6)]
            ),
            "multi-slot letter queries with shared row-count groups must batch"
        );
        assert!(
            !batchable(DecodeMode::WriteBack, &pair),
            "write-back must not take the batch path"
        );
        assert!(
            !batchable(DecodeMode::ReadOnly, &[letters(5)]),
            "a single query must not"
        );
        assert!(!batchable(DecodeMode::ReadOnly, &[]), "no queries must not");
        assert!(
            !batchable(DecodeMode::ReadOnly, &[letters(5), letters(6)]),
            "two queries with different row counts have no pair to batch"
        );
        assert!(
            !batchable(DecodeMode::ReadOnly, &[letters(6), letters(5)]),
            "different row counts must not, either order"
        );
        let pointers = [
            head(5, QueryKind::PointerStart),
            head(5, QueryKind::PointerEnd),
        ];
        assert!(
            !batchable(DecodeMode::ReadOnly, &pointers),
            "pointer heads must not"
        );
        assert!(
            !batchable(
                DecodeMode::ReadOnly,
                &[letters(5), head(5, QueryKind::PointerStart)]
            ),
            "a mixed letter and pointer pair must not"
        );
        assert!(
            !batchable(
                DecodeMode::ReadOnly,
                &[head(5, QueryKind::PointerEnd), letters(5)]
            ),
            "a pointer first must not"
        );
        assert!(
            !batchable(DecodeMode::WriteBack, &pointers),
            "write-back of pointer heads must not"
        );
        assert_eq!(
            batch_score_rows_many(4, 3),
            Some(vec![2, 5, 8, 11]),
            "4-way batch score rows"
        );
        assert_eq!(batch_score_rows_many(0, 3), None);
        assert_eq!(batch_score_rows_many(4, 0), None);
    }

    #[test]
    fn unequal_or_empty_continuations_are_not_packed_and_the_score_row_does_not_wrap() {
        let (ids, seq) = equal_length_batch(&[1, 2, 3], &[4, 5, 6]).unwrap();
        assert_eq!(seq, 3);
        assert_eq!(ids, vec![1, 2, 3, 4, 5, 6], "row-major, no pad token");
        assert_eq!(ids.len(), 6, "a padded pack would be longer than both rows");
        assert!(equal_length_batch(&[1, 2], &[3, 4, 5]).is_none());
        assert!(equal_length_batch(&[3, 4, 5], &[1, 2]).is_none());
        assert!(equal_length_batch(&[], &[]).is_none());
        assert!(equal_length_batch(&[7], &[]).is_none());
        assert!(equal_length_batch(&[], &[7]).is_none());

        assert_eq!(shared_seq_len(4, 4), Some(4));
        assert_eq!(shared_seq_len(0, 0), None);
        assert_eq!(shared_seq_len(2, 3), None);
        let past_u32 = (u32::MAX as usize).saturating_add(1);
        if past_u32 > u32::MAX as usize {
            assert_eq!(shared_seq_len(past_u32, past_u32), None);
        }

        assert_eq!(batch_score_rows(1), Some([0, 1]));
        assert_eq!(batch_score_rows(3), Some([2, 5]));
        assert_eq!(
            batch_score_rows(0),
            None,
            "seq 0 would underflow the score index"
        );
        assert_eq!(batch_score_rows(u32::MAX), None);
        assert_eq!(batch_score_rows(1 << 31), None, "2 * seq must not wrap");
        let half = u32::MAX / 2;
        let second = u32::try_from(u64::from(half) * 2 - 1).unwrap();
        assert_eq!(batch_score_rows(half), Some([half - 1, second]));
    }

    #[test]
    fn a_pointer_head_and_a_prefill_handle_are_refused_before_any_forward() {
        for kind in [QueryKind::PointerStart, QueryKind::PointerEnd] {
            let err = refuse_non_letter(kind, "evidence").expect_err("pointer head");
            let BackendError::DecodeFailed { detail } = err else {
                panic!("expected DecodeFailed, got {err:?}");
            };
            assert!(
                detail.contains("pointer"),
                "the slow path's refusal must name the head: {detail}"
            );
        }
        assert!(refuse_non_letter(QueryKind::Letters, "verdict").is_ok());

        let err = refuse_prefill_handle(true).expect_err("prefill handle");
        let BackendError::DecodeFailed { detail } = err else {
            panic!("expected DecodeFailed, got {err:?}");
        };
        assert!(
            detail.contains("prefill handle"),
            "decode must refuse a shared prefill: {detail}"
        );
        assert!(refuse_prefill_handle(false).is_ok());
    }

    /// The same refusals `decode` makes, on a WordLevel fixture so `cargo test` does not load
    /// the 2B snapshot. `decode_batch` calls this function for both suffixes before `model.run`.
    #[test]
    fn continuation_ids_refuses_empty_overflow_mismatch_and_a_non_continuation() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/mini_letter_tokenizer.json");
        let tok = QwenTokenizer::load(&path).expect("mini letter tokenizer");
        let prefix = "hello";
        let prefix_ids = tok.encode_untrusted(prefix).expect("prefix");
        assert_eq!(
            prefix_ids.len(),
            1,
            "fixture prefix should be one token: {prefix_ids:?}"
        );
        let state_tokens = u32::try_from(prefix_ids.len()).unwrap();

        let empty = continuation_ids(
            &tok,
            1,
            state_tokens,
            prefix,
            &prefix_ids,
            "",
            "empty",
            10_000,
        );
        assert!(empty.is_err(), "an empty suffix must not decode");

        let blank = continuation_ids(
            &tok,
            1,
            state_tokens,
            prefix,
            &prefix_ids,
            "   ",
            "blank",
            10_000,
        );
        assert!(
            blank.is_err(),
            "whitespace that adds no token must not decode"
        );

        let broken = continuation_ids(
            &tok,
            1,
            state_tokens,
            prefix,
            &prefix_ids,
            "world",
            "broken",
            10_000,
        );
        assert!(
            broken.is_err(),
            "a suffix that does not continue the prefix's tokens must not decode"
        );

        let (cont, all, whole) = continuation_ids(
            &tok,
            1,
            state_tokens,
            prefix,
            &prefix_ids,
            " world",
            "ok",
            10_000,
        )
        .expect("a real continuation");
        assert_eq!(whole, "hello world");
        assert_eq!(cont, all[prefix_ids.len()..]);
        assert!(!cont.is_empty());
        let world = tok.encode_untrusted("world").unwrap();
        assert_eq!(cont, world);

        let fit = prefix_ids.len() + cont.len();
        assert!(
            continuation_ids(
                &tok,
                1,
                state_tokens,
                prefix,
                &prefix_ids,
                " world",
                "fit",
                fit
            )
            .is_ok(),
            "exact max_tokens must fit"
        );
        let over = continuation_ids(
            &tok,
            1,
            state_tokens,
            prefix,
            &prefix_ids,
            " world",
            "over",
            fit - 1,
        );
        assert!(over.is_err(), "one token over max_tokens must be refused");

        let mismatch = continuation_ids(
            &tok,
            7,
            state_tokens + 3,
            prefix,
            &prefix_ids,
            " world",
            "mismatch",
            10_000,
        );
        assert!(
            mismatch.is_err(),
            "a state whose token count disagrees with its text must be refused"
        );

        let (longer, _, _) = continuation_ids(
            &tok,
            1,
            state_tokens,
            prefix,
            &prefix_ids,
            " world there",
            "long",
            10_000,
        )
        .expect("two-token continuation");
        assert_ne!(cont.len(), longer.len());
        assert!(
            equal_length_batch(&cont, &longer).is_none(),
            "unequal continuations must not become one padded forward"
        );
        let (packed, seq) = equal_length_batch(&cont, &cont).unwrap();
        assert_eq!(seq as usize, cont.len());
        assert_eq!(packed.len(), cont.len() * 2);
        assert_eq!(&packed[..cont.len()], cont.as_slice());
        assert_eq!(&packed[cont.len()..], cont.as_slice());
    }
}
