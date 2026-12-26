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

use std::collections::HashMap;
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

/// Whether these queries may share one batch-2 forward.
///
/// The only admitted shape is exactly two [`DecodeMode::ReadOnly`] letter queries with the same
/// row count. Write-back is excluded because `Model::run`'s `keep_state` is batch 1. A pointer
/// head is excluded because it scores hidden states, not letter rows, and a batch would score
/// letter rows for it. One query has nothing to batch. Three or more stay one decode each. Different
/// row counts would score both passes with the first query's answer ids.
fn batchable(mode: DecodeMode, queries: &[QueryHead]) -> bool {
    matches!(
        queries,
        [a, b] if mode == DecodeMode::ReadOnly
            && a.kind == QueryKind::Letters
            && b.kind == QueryKind::Letters
            && a.rows == b.rows
    )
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
        compact_mode: bool,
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
    /// Active job-choice slot contract (`v1-4slot` or `v2-5slot`) when choice heads are loaded.
    slot_contract: Option<&'static qd_runtime::slot_contract::SlotContract>,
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
        let slot_contract = config.choice.as_ref().map(|c| c.contract);
        Ok(Self {
            identity,
            tx: Some(tx),
            queue_capacity: config.queue_capacity,
            job_timeout: config.job_timeout,
            worker: Some(handle),
            encoder: Some(encoder),
            slot_contract,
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
        // Write-back, a pointer head, one query, three or more, or two letter queries with
        // different row counts stay on `decode_slot`. keep_state is batch 1.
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

    fn active_slot_contract(&self) -> Option<&'static qd_runtime::slot_contract::SlotContract> {
        self.slot_contract
    }

    fn final_hidden_row(
        &self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Option<Vec<f32>>, BackendError> {
        self.pooled_features(snapshot).map(Some)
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
        compact_mode: bool,
    ) -> std::result::Result<SlotScore, BackendError> {
        let snapshot = snapshot.clone();
        let digest_sha256 = digest_sha256.to_owned();
        self.submit(|reply| Job::ScoreKbMatch {
            snapshot,
            digest_sha256,
            compact_mode,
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
    /// Verified bounded-tail anchor in `prefix` / `prefix_ids` for `O(|suffix|)` continuation checks.
    boundary: PrefixBoundary,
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
        // A merged LoRA release (lane W) is admitted whole, every file re-hashed and its pins bound
        // to the tower's header, before a weight is read.
        if qd_export::lora_merge::is_merged_release(snapshot) {
            qd_export::lora_merge::verify_merged_release(snapshot, None)
                .map_err(|e| MetalError::Weights(format!("{}: {e}", snapshot.display())))?;
        }
        let rt = tessl::GpuRuntime::new().map_err(MetalError::Gpu)?;
        rt.set_async_encode(true).map_err(MetalError::Gpu)?;
        let mut model = Model::load(&rt, snapshot)?;
        let tok = QwenTokenizer::load(&snapshot.join("tokenizer.json"))?;
        // A D17 changes every letter score, so a release whose D17 is unbound or unreadable does
        // not start (a span head is refused lazily instead: choice does not depend on it).
        if let Some(delta) = crate::weights::open_answer_delta(snapshot, model.config().hidden)? {
            model.set_answer_delta(delta, *tok.letter_ids())?;
        }
        let span = crate::span::open(snapshot, model.config().hidden);
        Ok(Self {
            tower: Some(Tower { model, tok }),
            stored_posting: None,
            span,
            choice: cfg.choice.clone(),
            entries: HashMap::new(),
            prefills: HashMap::new(),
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
                    compact_mode,
                    reply,
                } => {
                    let r = self.guard().and_then(|()| {
                        self.score_kb_match(&snapshot, &digest_sha256, compact_mode)
                    });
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
        compact_mode: bool,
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
        match served.score_kb_match(&posting, digest_sha256, compact_mode) {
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
        let boundary = PrefixBoundary::compute(
            &self
                .tower
                .as_ref()
                .ok_or_else(|| {
                    prefill_failed(MetalError::Config("this worker has no model".into()))
                })?
                .tok,
            prefix,
            &ids,
            &offsets,
        )
        .map_err(prefill_failed)?;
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
            boundary,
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
            boundary: PrefixBoundary::full(),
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
            boundary: src.boundary,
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
        snapshot: StateSnapshot,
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
        let (state, prefix, prefix_ids, boundary, span_prefix) = {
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
                e.boundary,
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
        let cont = {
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
                boundary,
                suffix,
                slot,
                self.max_tokens,
            )?
        };
        self.decode_prepared(
            snapshot, id, &state, &cont, suffix, kind, mode, &answers, candidates,
        )
    }

    /// Execute one decode from precomputed continuation ids without retokenizing.
    #[allow(clippy::too_many_arguments)]
    fn decode_prepared(
        &mut self,
        mut snapshot: StateSnapshot,
        id: u64,
        state: &Rc<PrefixState>,
        cont: &[u32],
        suffix: &str,
        kind: QueryKind,
        mode: DecodeMode,
        answers: &[u32],
        candidates: Option<&SpanCandidates>,
    ) -> std::result::Result<(Logits, StateSnapshot), BackendError> {
        let seq = u32::try_from(cont.len()).map_err(decode_failed)?;
        let keep = mode == DecodeMode::WriteBack;
        let result = (|| -> Result<ContinuationOutput> {
            let mut out = self
                .tower
                .as_mut()
                .ok_or_else(|| MetalError::Config("this worker has no model".into()))?
                .model
                .run(cont, 1, seq, Some(state), keep, None)?;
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
                        .score(&out, &[seq - 1], answers)?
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
        let tokens = if let Some(s) = new_state {
            // Write-back: allocate the extended prefix text/ids and advance the tail boundary only
            // on the write-back path so read-only decodes never copy the full prefix.
            let (whole, all, prev_boundary) = {
                let e = self
                    .entries
                    .get(&id)
                    .ok_or_else(|| decode_failed("snapshot entry vanished during the decode"))?;
                let mut whole = String::with_capacity(e.prefix.len() + suffix.len());
                whole.push_str(&e.prefix);
                whole.push_str(suffix);
                let mut all = Vec::with_capacity(e.prefix_ids.len() + cont.len());
                all.extend_from_slice(&e.prefix_ids);
                all.extend_from_slice(cont);
                (whole, all, e.boundary)
            };
            let boundary = {
                let tower = self
                    .tower
                    .as_ref()
                    .ok_or_else(|| decode_failed("this worker has no model"))?;
                PrefixBoundary::advance(&tower.tok, &whole, &all, prev_boundary)
                    .map_err(decode_failed)?
            };
            let e = self
                .entries
                .get_mut(&id)
                .ok_or_else(|| decode_failed("snapshot entry vanished during the decode"))?;
            e.tokens = s.tokens();
            e.state = Some(Rc::new(s));
            e.prefix = Rc::from(whole.as_str());
            e.prefix_ids = Rc::from(all);
            e.boundary = boundary;
            e.digest = digest;
            e.tokens
        } else {
            let e = self
                .entries
                .get_mut(&id)
                .ok_or_else(|| decode_failed("snapshot entry vanished during the decode"))?;
            e.digest = digest;
            e.tokens
        };
        let rec = StateRecord {
            entry: id,
            tokens: u64::from(tokens),
            digest,
        };
        snapshot.token_count = tokens as usize;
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

    /// Two read-only letter queries. Equal suffix lengths are one forward; anything else is two
    /// single decodes. A length mismatch is not padded: padding would attend.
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
        // Same predicate as `decode_slots`. A write-back, a pointer head, one query, three
        // queries, or two letter queries with different row counts never reach `model.run` here.
        if !batchable(mode, &heads) {
            return self.decode_each(snapshot, queries, mode);
        }
        let id = self
            .lookup(&snapshot.backend, &snapshot.state, &snapshot.prompt_digest)
            .map_err(decode_failed)?;
        let answers = {
            let tower = self
                .tower
                .as_ref()
                .ok_or_else(|| decode_failed("this worker has no model"))?;
            tower
                .tok
                .answer_ids(queries[0].rows)
                .map_err(decode_failed)?
        };
        let now = self.tick();
        let (state, prefix, prefix_ids, boundary) = {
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
                e.boundary,
            )
        };
        let state = state.ok_or_else(|| decode_failed("this snapshot has no device state"))?;
        struct BatchCtx<'a> {
            worker: &'a mut Worker,
            snapshot: Option<StateSnapshot>,
        }
        let mut ctx = BatchCtx {
            worker: self,
            snapshot: Some(snapshot),
        };
        let [r0, r1] = run_two_query_batch(
            &mut ctx,
            |ctx, i| {
                let tower = ctx
                    .worker
                    .tower
                    .as_ref()
                    .ok_or_else(|| decode_failed("this worker has no model"))?;
                continuation_ids(
                    &tower.tok,
                    id,
                    state.tokens(),
                    &prefix,
                    &prefix_ids,
                    boundary,
                    &queries[i].suffix,
                    &queries[i].slot,
                    ctx.worker.max_tokens,
                )
            },
            |ctx, ids, seq| {
                let Some(score_at) = batch_score_rows(seq) else {
                    return Err(decode_failed(format!(
                        "batched continuation of {seq} tokens has no in-range score row"
                    )));
                };
                let result = (|| -> Result<BatchedContinuationOutput> {
                    // Read-only: keep_state is batch 1, and `batchable` has already refused write-back.
                    let model = &mut ctx
                        .worker
                        .tower
                        .as_mut()
                        .ok_or_else(|| MetalError::Config("this worker has no model".into()))?
                        .model;
                    let out = model.run(&ids, 2, seq, Some(&state), false, None)?;
                    let scores = model.score(&out, &score_at, &answers)?;
                    if scores.logits.len() != answers.len() * 2 {
                        return Err(MetalError::Gpu(format!(
                            "batched decode returned {} logits, want {}",
                            scores.logits.len(),
                            answers.len() * 2
                        )));
                    }
                    let hidden = model.final_hidden(&out, &score_at)?;
                    let hidden_dim = model.config().hidden;
                    if hidden.len() != hidden_dim * 2 {
                        return Err(MetalError::Gpu(format!(
                            "batched decode returned {} hidden values, want {}",
                            hidden.len(),
                            hidden_dim * 2
                        )));
                    }
                    let digest = state.digest()?;
                    Ok((scores.logits, hidden, hidden_dim, digest))
                })();
                let (values, hidden, hidden_dim, digest) = match result {
                    Ok(v) => v,
                    Err(e) => {
                        ctx.worker.note(&e);
                        return Err(decode_failed(e));
                    }
                };
                let mut snapshot = ctx
                    .snapshot
                    .take()
                    .ok_or_else(|| decode_failed("batch snapshot missing"))?;
                let e =
                    ctx.worker.entries.get_mut(&id).ok_or_else(|| {
                        decode_failed("snapshot entry vanished during the decode")
                    })?;
                e.digest = digest;
                let rec = StateRecord {
                    entry: id,
                    tokens: u64::from(e.tokens),
                    digest,
                };
                snapshot.token_count = e.tokens as usize;
                snapshot.state = StateBuffer::from_bytes(rec.to_bytes());
                ctx.snapshot = Some(snapshot);
                let n = answers.len();
                Ok([
                    Logits {
                        kind: queries[0].kind,
                        values: values[..n].to_vec(),
                        final_hidden_row: Some(hidden[..hidden_dim].to_vec()),
                    },
                    Logits {
                        kind: queries[1].kind,
                        values: values[n..].to_vec(),
                        final_hidden_row: Some(hidden[hidden_dim..].to_vec()),
                    },
                ])
            },
            |ctx, i, cont| {
                // Unequal lengths execute sequentially from the precomputed continuation ids
                // without calling `decode_each` or retokenizing either query.
                let snapshot = ctx
                    .snapshot
                    .take()
                    .ok_or_else(|| decode_failed("batch snapshot missing"))?;
                let (row, next) = ctx.worker.decode_prepared(
                    snapshot,
                    id,
                    &state,
                    cont,
                    &queries[i].suffix,
                    queries[i].kind,
                    mode,
                    &answers,
                    None,
                )?;
                ctx.snapshot = Some(next);
                Ok(row)
            },
        )?;
        let snapshot = ctx
            .snapshot
            .take()
            .ok_or_else(|| decode_failed("batch snapshot missing"))?;
        Ok((vec![r0, r1], snapshot))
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
    let seq = shared_seq_len(a.len(), b.len())?;
    let mut ids = Vec::with_capacity(a.len() * 2);
    ids.extend_from_slice(a);
    ids.extend_from_slice(b);
    Some((ids, seq))
}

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

/// Dispatch a 2-query batch after tokenizing each suffix once: equal lengths run `run_batch`,
/// unequal lengths pass the precomputed continuations directly to `run_single` without retokenizing.
fn run_two_query_batch<C, T, FEncode, FBatch, FSingle>(
    ctx: &mut C,
    mut encode: FEncode,
    run_batch: FBatch,
    mut run_single: FSingle,
) -> std::result::Result<[T; 2], BackendError>
where
    FEncode: FnMut(&mut C, usize) -> std::result::Result<Vec<u32>, BackendError>,
    FBatch: FnOnce(&mut C, Vec<u32>, u32) -> std::result::Result<[T; 2], BackendError>,
    FSingle: FnMut(&mut C, usize, &[u32]) -> std::result::Result<T, BackendError>,
{
    let c0 = encode(ctx, 0)?;
    let c1 = encode(ctx, 1)?;
    if let Some((ids, seq)) = equal_length_batch(&c0, &c1) {
        run_batch(ctx, ids, seq)
    } else {
        let r0 = run_single(ctx, 0, &c0)?;
        let r1 = run_single(ctx, 1, &c1)?;
        Ok([r0, r1])
    }
}

/// Verified bounded-tail anchor in a cached prefix so `continuation_ids` only encodes the tail
/// plus suffix on the common read-only path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefixBoundary {
    pub(crate) tail_byte_start: usize,
    pub(crate) tail_tok_start: usize,
}

impl PrefixBoundary {
    const MIN_TAIL_BYTES: usize = 64;
    const MAX_VERIFICATION_CANDIDATES: usize = 4;

    pub(crate) const fn full() -> Self {
        Self {
            tail_byte_start: 0,
            tail_tok_start: 0,
        }
    }

    /// Select a clean token boundary right after a newline separator that keeps at least
    /// `max(max_added_tag_len, 64)` bytes and at least one token in the tail, verified once
    /// against `encode_untrusted`. Falls back to `PrefixBoundary::full()` when the prefix is short
    /// or no clean cut validates.
    pub(crate) fn compute(
        tok: &QwenTokenizer,
        prefix: &str,
        prefix_ids: &[u32],
        offsets: &[(usize, usize)],
    ) -> Result<Self> {
        let min_tail_bytes = tok.max_added_tag_len().max(Self::MIN_TAIL_BYTES);
        if prefix.len() <= min_tail_bytes
            || prefix_ids.len() <= 1
            || offsets.len() != prefix_ids.len()
        {
            return Ok(Self::full());
        }
        let max_cut_byte = prefix.len() - min_tail_bytes;
        let mut checked = 0usize;
        for tok_idx in (1..prefix_ids.len()).rev() {
            let (tok_start, _) = offsets[tok_idx];
            let prev_end = offsets[tok_idx - 1].1;
            if prev_end > tok_start || tok_start > prefix.len() {
                continue;
            }
            let Some(cut) = Self::newline_cut(prefix, prev_end, tok_start, max_cut_byte) else {
                continue;
            };
            if !prefix.is_char_boundary(cut) {
                continue;
            }
            if tok.encode_untrusted(&prefix[cut..])? == prefix_ids[tok_idx..] {
                return Ok(Self {
                    tail_byte_start: cut,
                    tail_tok_start: tok_idx,
                });
            }
            checked += 1;
            if checked >= Self::MAX_VERIFICATION_CANDIDATES {
                break;
            }
        }
        Ok(Self::full())
    }

    /// Advance an existing boundary after `DecodeMode::WriteBack` appends a suffix, encoding only
    /// `whole[prev.tail_byte_start..]` instead of the full prefix.
    pub(crate) fn advance(
        tok: &QwenTokenizer,
        whole: &str,
        all: &[u32],
        prev: Self,
    ) -> Result<Self> {
        let valid_prev = prev.tail_byte_start <= whole.len()
            && whole.is_char_boundary(prev.tail_byte_start)
            && prev.tail_tok_start <= all.len();
        let base = if valid_prev { prev } else { Self::full() };
        let tail_text = &whole[base.tail_byte_start..];
        let tail_ids = &all[base.tail_tok_start..];
        let (encoded_ids, encoded_offsets) = tok.encode_untrusted_with_offsets(tail_text)?;
        if encoded_ids != tail_ids {
            return Ok(Self::full());
        }
        let local = Self::compute(tok, tail_text, tail_ids, &encoded_offsets)?;
        if local.tail_byte_start > 0 {
            Ok(Self {
                tail_byte_start: base.tail_byte_start + local.tail_byte_start,
                tail_tok_start: base.tail_tok_start + local.tail_tok_start,
            })
        } else {
            Ok(base)
        }
    }

    fn newline_cut(
        prefix: &str,
        prev_end: usize,
        tok_start: usize,
        max_cut_byte: usize,
    ) -> Option<usize> {
        if prev_end > max_cut_byte {
            return None;
        }
        let search_end = tok_start.min(max_cut_byte);
        if prev_end < search_end
            && let Some(rel) = prefix[prev_end..search_end].rfind('\n')
        {
            let cut = prev_end + rel + 1;
            if cut > 0 && cut <= max_cut_byte {
                return Some(cut);
            }
        }
        if prev_end > 0 && prefix.as_bytes()[prev_end - 1] == b'\n' {
            return Some(prev_end);
        }
        None
    }
}

/// Validate that `prefix + suffix` continues `prefix_ids` and return the continuation token ids.
///
/// Validates against the cached bounded prefix tail first (`O(|suffix|)`), falling back to full
/// joint `encode_untrusted(prefix + suffix)` if the bounded tail does not match `tail_ids`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn continuation_ids(
    tok: &QwenTokenizer,
    id: u64,
    state_tokens: u32,
    prefix: &str,
    prefix_ids: &[u32],
    boundary: PrefixBoundary,
    suffix: &str,
    slot: &str,
    max_tokens: usize,
) -> std::result::Result<Vec<u32>, BackendError> {
    if state_tokens as usize != prefix_ids.len() {
        return Err(decode_failed(format!(
            "entry {id}: state holds {} tokens but its text is {}",
            state_tokens,
            prefix_ids.len()
        )));
    }
    let use_tail = boundary.tail_byte_start > 0
        && boundary.tail_byte_start <= prefix.len()
        && prefix.is_char_boundary(boundary.tail_byte_start)
        && boundary.tail_tok_start <= prefix_ids.len();
    let (tail_byte_start, tail_tok_start) = if use_tail {
        (boundary.tail_byte_start, boundary.tail_tok_start)
    } else {
        (0, 0)
    };

    // Fast path: encode only prefix[tail_byte_start..] + suffix and verify it begins with
    // prefix_ids[tail_tok_start..] and adds at least one token.
    let tail = &prefix[tail_byte_start..];
    let tail_ids = &prefix_ids[tail_tok_start..];
    let mut tail_whole = String::with_capacity(tail.len() + suffix.len());
    tail_whole.push_str(tail);
    tail_whole.push_str(suffix);
    let joint_tail = tok.encode_untrusted(&tail_whole).map_err(decode_failed)?;
    if joint_tail.len() > tail_ids.len() && joint_tail[..tail_ids.len()] == tail_ids[..] {
        let cont = joint_tail[tail_ids.len()..].to_vec();
        if state_tokens as usize + cont.len() > max_tokens {
            return Err(decode_failed(format!(
                "prefix + suffix is {} tokens; this backend serves at most {}",
                state_tokens as usize + cont.len(),
                max_tokens
            )));
        }
        return Ok(cont);
    }

    // Fallback: when a bounded tail was used and did not match, run full joint validation so rare
    // boundary anomalies produce the exact same token ids or refusal contract.
    let all = if tail_byte_start > 0 {
        let mut whole = String::with_capacity(prefix.len() + suffix.len());
        whole.push_str(prefix);
        whole.push_str(suffix);
        tok.encode_untrusted(&whole).map_err(decode_failed)?
    } else {
        joint_tail
    };
    if all.len() <= prefix_ids.len() || all[..prefix_ids.len()] != prefix_ids[..] {
        return Err(decode_failed(format!(
            "slot `{slot}`: prefix + suffix does not tokenize as the prefix's tokens followed \
             by the suffix's ({} vs {} prefix tokens); the continuation would not be the prompt",
            all.len(),
            prefix_ids.len()
        )));
    }
    let cont = all[prefix_ids.len()..].to_vec();
    if state_tokens as usize + cont.len() > max_tokens {
        return Err(decode_failed(format!(
            "prefix + suffix is {} tokens; this backend serves at most {}",
            state_tokens as usize + cont.len(),
            max_tokens
        )));
    }
    Ok(cont)
}

/// Spawn the real [`Worker::serve`] loop with no GPU tower. Prefill stores `posting` in the field
/// a GPU prefill fills from `final_hidden`. `pooled_features` and `score_job_slots` are the
/// production methods: the worker handles `Job::Pooled` and `Job::ScoreChoices`.
/// One continuation's letter logits, final hidden row, kept prefix state (write-back only) and
/// state digest.
type ContinuationOutput = (Vec<f32>, Vec<f32>, Option<PrefixState>, [u8; 32]);
/// One batched continuation's letter logits, final hidden row, score row and state digest.
type BatchedContinuationOutput = (Vec<f32>, Vec<f32>, usize, [u8; 32]);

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
    let slot_contract = Some(served.contract);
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
        slot_contract,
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
                let (prefix_ids, offsets) = tok.encode_untrusted_with_offsets(prefix).unwrap();
                let boundary =
                    PrefixBoundary::compute(&tok, prefix, &prefix_ids, &offsets).unwrap();
                let result = continuation_ids(
                    &tok,
                    1,
                    u32::try_from(prefix_ids.len()).unwrap(),
                    prefix,
                    &prefix_ids,
                    boundary,
                    suffix,
                    "probe",
                    10_000,
                );
                let aligns =
                    joint.len() > prefix_ids.len() && joint[..prefix_ids.len()] == prefix_ids[..];
                if aligns {
                    let cont = result.expect("a real continuation was refused");
                    let mut all = prefix_ids.clone();
                    all.extend_from_slice(&cont);
                    assert_eq!(all, joint, "{prefix:?}|{suffix:?}");
                    assert_eq!(cont, joint[prefix_ids.len()..], "{prefix:?}|{suffix:?}");
                    kept += 1;
                    let tight = continuation_ids(
                        &tok,
                        1,
                        u32::try_from(prefix_ids.len()).unwrap(),
                        prefix,
                        &prefix_ids,
                        boundary,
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
                        boundary,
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

        let (prefix_ids, offsets) = tok.encode_untrusted_with_offsets("hello").unwrap();
        let boundary = PrefixBoundary::compute(&tok, "hello", &prefix_ids, &offsets).unwrap();
        let empty = continuation_ids(
            &tok,
            1,
            u32::try_from(prefix_ids.len()).unwrap(),
            "hello",
            &prefix_ids,
            boundary,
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
            boundary,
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
    fn the_batch_path_is_only_two_readonly_letter_queries_of_equal_rows() {
        let pair = [letters(5), letters(5)];
        assert!(
            batchable(DecodeMode::ReadOnly, &pair),
            "the product choice path is this shape"
        );
        assert!(
            !batchable(DecodeMode::WriteBack, &pair),
            "write-back must not take the batch-2 path"
        );
        assert!(
            !batchable(DecodeMode::ReadOnly, &[letters(5)]),
            "a single query must not"
        );
        assert!(!batchable(DecodeMode::ReadOnly, &[]), "no queries must not");
        assert!(
            !batchable(DecodeMode::ReadOnly, &[letters(5), letters(5), letters(5)]),
            "three queries must not"
        );
        assert!(
            !batchable(DecodeMode::ReadOnly, &[letters(5), letters(6)]),
            "different row counts must not"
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
        let (prefix_ids, offsets) = tok.encode_untrusted_with_offsets(prefix).expect("prefix");
        let boundary = PrefixBoundary::compute(&tok, prefix, &prefix_ids, &offsets).expect("bound");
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
            boundary,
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
            boundary,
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
            boundary,
            "world",
            "broken",
            10_000,
        );
        assert!(
            broken.is_err(),
            "a suffix that does not continue the prefix's tokens must not decode"
        );

        let cont = continuation_ids(
            &tok,
            1,
            state_tokens,
            prefix,
            &prefix_ids,
            boundary,
            " world",
            "ok",
            10_000,
        )
        .expect("a real continuation");
        let joint = tok.encode_untrusted("hello world").unwrap();
        assert_eq!(cont, joint[prefix_ids.len()..]);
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
                boundary,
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
            boundary,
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
            boundary,
            " world",
            "mismatch",
            10_000,
        );
        assert!(
            mismatch.is_err(),
            "a state whose token count disagrees with its text must be refused"
        );

        let longer = continuation_ids(
            &tok,
            1,
            state_tokens,
            prefix,
            &prefix_ids,
            boundary,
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

    fn load_added_tag_letter_tokenizer() -> QwenTokenizer {
        let base_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/mini_letter_tokenizer.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&base_path).unwrap()).unwrap();
        json["added_tokens"] = serde_json::json!([
            {
                "id": 100,
                "content": "<tool_call>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": true,
                "special": false
            },
            {
                "id": 101,
                "content": "</tool_call>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": true,
                "special": false
            }
        ]);
        let vocab = json["model"]["vocab"].as_object_mut().unwrap();
        vocab.insert("<".into(), serde_json::json!(30));
        vocab.insert(">".into(), serde_json::json!(31));
        vocab.insert("/".into(), serde_json::json!(32));
        vocab.insert("tool_call".into(), serde_json::json!(33));
        vocab.insert("tool_".into(), serde_json::json!(34));
        vocab.insert("call".into(), serde_json::json!(35));
        let path = std::env::temp_dir().join(format!(
            "qd_metal_added_tag_letter_{}.json",
            std::process::id()
        ));
        std::fs::write(&path, serde_json::to_string(&json).unwrap()).unwrap();
        let tok = QwenTokenizer::load(&path).expect("added-tag letter tokenizer");
        let _ = std::fs::remove_file(&path);
        tok
    }

    #[test]
    fn bounded_tail_matches_joint_encoding_across_boundaries_tags_and_writeback() {
        let tok = load_added_tag_letter_tokenizer();
        assert_eq!(tok.max_added_tag_len(), "</tool_call>".len());

        // 1. Long newline-delimited prefix selects a non-zero bounded tail >= 64 bytes.
        let mut prefix = String::new();
        for _ in 0..20 {
            prefix.push_str("hello world there\n");
        }
        let (prefix_ids, offsets) = tok.encode_untrusted_with_offsets(&prefix).unwrap();
        let boundary = PrefixBoundary::compute(&tok, &prefix, &prefix_ids, &offsets).unwrap();
        assert!(
            boundary.tail_byte_start > 0 && boundary.tail_tok_start > 0,
            "expected a bounded tail cut for a multi-line prefix: {boundary:?}"
        );
        assert!(
            prefix.len() - boundary.tail_byte_start >= 64,
            "tail must keep at least 64 bytes"
        );
        let state_tokens = u32::try_from(prefix_ids.len()).unwrap();

        for suffix in [
            "hello world\n",
            "there",
            "",
            "   \n  ",
            "hello <tool_call> world",
        ] {
            let joint = tok.encode_untrusted(&format!("{prefix}{suffix}")).unwrap();
            let aligns =
                joint.len() > prefix_ids.len() && joint[..prefix_ids.len()] == prefix_ids[..];
            let res = continuation_ids(
                &tok,
                1,
                state_tokens,
                &prefix,
                &prefix_ids,
                boundary,
                suffix,
                "slot",
                10_000,
            );
            if aligns {
                let cont = res.unwrap_or_else(|e| panic!("unexpected refusal for {suffix:?}: {e}"));
                assert_eq!(cont, joint[prefix_ids.len()..], "suffix={suffix:?}");
                assert!(
                    !cont.contains(&100) && !cont.contains(&101),
                    "added tag id leaked into continuation: {cont:?}"
                );
            } else {
                assert!(res.is_err(), "expected refusal for {suffix:?}");
            }
        }

        // 2. Non-newline long prefix falls back to full prefix (tail_byte_start == 0) with exact parity.
        let no_nl_prefix = "hello world ".repeat(20);
        let (no_nl_ids, no_nl_offsets) = tok.encode_untrusted_with_offsets(&no_nl_prefix).unwrap();
        let no_nl_boundary =
            PrefixBoundary::compute(&tok, &no_nl_prefix, &no_nl_ids, &no_nl_offsets).unwrap();
        assert_eq!(no_nl_boundary, PrefixBoundary::full());
        let cont = continuation_ids(
            &tok,
            2,
            u32::try_from(no_nl_ids.len()).unwrap(),
            &no_nl_prefix,
            &no_nl_ids,
            no_nl_boundary,
            "there",
            "no_nl",
            10_000,
        )
        .unwrap();
        let joint = tok
            .encode_untrusted(&format!("{no_nl_prefix}there"))
            .unwrap();
        assert_eq!(cont, joint[no_nl_ids.len()..]);

        // 3. Split added tag across prefix and suffix boundary (`...<tool_` + `call>...`).
        let split_prefix = format!("{prefix}hello <tool_");
        let (split_ids, split_offsets) = tok.encode_untrusted_with_offsets(&split_prefix).unwrap();
        let split_boundary =
            PrefixBoundary::compute(&tok, &split_prefix, &split_ids, &split_offsets).unwrap();
        assert!(split_boundary.tail_byte_start > 0);
        let split_suffix = "call> world";
        let split_joint = tok
            .encode_untrusted(&format!("{split_prefix}{split_suffix}"))
            .unwrap();
        assert!(
            !split_joint.contains(&100),
            "joint untrusted encoding must never emit <tool_call>"
        );
        let split_res = continuation_ids(
            &tok,
            3,
            u32::try_from(split_ids.len()).unwrap(),
            &split_prefix,
            &split_ids,
            split_boundary,
            split_suffix,
            "split_tag",
            10_000,
        );
        let split_aligns =
            split_joint.len() > split_ids.len() && split_joint[..split_ids.len()] == split_ids[..];
        if split_aligns {
            let cont = split_res.expect("aligned split tag");
            assert_eq!(cont, split_joint[split_ids.len()..]);
            assert!(!cont.contains(&100));
        } else {
            assert!(
                split_res.is_err(),
                "split added tag that alters prefix tokens must be refused"
            );
        }

        // 4. WriteBack boundary advancement keeps subsequent continuations exact.
        let wb_suffix =
            "hello world there\nhello world there\nhello world there\nhello world there\n";
        let wb_cont = continuation_ids(
            &tok,
            4,
            state_tokens,
            &prefix,
            &prefix_ids,
            boundary,
            wb_suffix,
            "wb",
            10_000,
        )
        .unwrap();
        let whole = format!("{prefix}{wb_suffix}");
        let mut all = prefix_ids.clone();
        all.extend_from_slice(&wb_cont);
        let advanced = PrefixBoundary::advance(&tok, &whole, &all, boundary).unwrap();
        assert!(
            advanced.tail_byte_start > boundary.tail_byte_start,
            "write-back should advance boundary forward: {boundary:?} -> {advanced:?}"
        );
        let next_suffix = "there world\n";
        let next_cont = continuation_ids(
            &tok,
            4,
            u32::try_from(all.len()).unwrap(),
            &whole,
            &all,
            advanced,
            next_suffix,
            "wb_next",
            10_000,
        )
        .unwrap();
        let next_joint = tok
            .encode_untrusted(&format!("{whole}{next_suffix}"))
            .unwrap();
        assert_eq!(next_cont, next_joint[all.len()..]);

        // 5. max_tokens and state_tokens checks on bounded tail.
        let fit = all.len() + next_cont.len();
        assert!(
            continuation_ids(
                &tok,
                4,
                u32::try_from(all.len()).unwrap(),
                &whole,
                &all,
                advanced,
                next_suffix,
                "fit",
                fit,
            )
            .is_ok()
        );
        assert!(
            continuation_ids(
                &tok,
                4,
                u32::try_from(all.len()).unwrap(),
                &whole,
                &all,
                advanced,
                next_suffix,
                "over",
                fit - 1,
            )
            .is_err()
        );
        assert!(
            continuation_ids(
                &tok,
                4,
                u32::try_from(all.len()).unwrap() + 1,
                &whole,
                &all,
                advanced,
                next_suffix,
                "mismatch",
                10_000,
            )
            .is_err()
        );
    }

    #[test]
    fn unequal_length_batch_fallback_tokenizes_each_query_once() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/mini_letter_tokenizer.json");
        let tok = QwenTokenizer::load(&path).expect("mini letter tokenizer");
        let prefix = "hello world there\n".repeat(10);
        let (prefix_ids, offsets) = tok.encode_untrusted_with_offsets(&prefix).unwrap();
        let boundary = PrefixBoundary::compute(&tok, &prefix, &prefix_ids, &offsets).unwrap();
        let state_tokens = u32::try_from(prefix_ids.len()).unwrap();

        // Unequal-length pair: 1 token vs 2 tokens -> sequential fallback with precomputed ids.
        let unequal = ["world", "world there"];
        struct Counts {
            encode_calls: usize,
            batch_calls: usize,
            single_inputs: Vec<Vec<u32>>,
        }
        let mut counts = Counts {
            encode_calls: 0,
            batch_calls: 0,
            single_inputs: Vec::new(),
        };
        let out = run_two_query_batch(
            &mut counts,
            |c, i| {
                c.encode_calls += 1;
                continuation_ids(
                    &tok,
                    1,
                    state_tokens,
                    &prefix,
                    &prefix_ids,
                    boundary,
                    unequal[i],
                    "slot",
                    10_000,
                )
            },
            |c, _ids, _seq| {
                c.batch_calls += 1;
                Ok([0usize, 1usize])
            },
            |c, i, cont| {
                c.single_inputs.push(cont.to_vec());
                Ok(i)
            },
        )
        .expect("unequal batch fallback");
        assert_eq!(out, [0, 1]);
        assert_eq!(
            counts.encode_calls, 2,
            "unequal-length fallback must tokenize each query once, not twice"
        );
        assert_eq!(counts.batch_calls, 0);
        assert_eq!(counts.single_inputs.len(), 2);
        assert_eq!(
            counts.single_inputs[0],
            tok.encode_untrusted("world").unwrap()
        );
        assert_eq!(
            counts.single_inputs[1],
            tok.encode_untrusted("world there").unwrap()
        );

        // Equal-length pair: 1 token vs 1 token -> single batched call, no sequential fallback.
        let equal = ["world", "there"];
        let mut eq_counts = Counts {
            encode_calls: 0,
            batch_calls: 0,
            single_inputs: Vec::new(),
        };
        let out = run_two_query_batch(
            &mut eq_counts,
            |c, i| {
                c.encode_calls += 1;
                continuation_ids(
                    &tok,
                    1,
                    state_tokens,
                    &prefix,
                    &prefix_ids,
                    boundary,
                    equal[i],
                    "slot",
                    10_000,
                )
            },
            |c, ids, seq| {
                c.batch_calls += 1;
                assert_eq!(seq, 1);
                assert_eq!(ids.len(), 2);
                Ok([10usize, 20usize])
            },
            |c, i, cont| {
                c.single_inputs.push(cont.to_vec());
                Ok(i)
            },
        )
        .expect("equal batch");
        assert_eq!(out, [10, 20]);
        assert_eq!(eq_counts.encode_calls, 2);
        assert_eq!(eq_counts.batch_calls, 1);
        assert!(eq_counts.single_inputs.is_empty());
    }
}
