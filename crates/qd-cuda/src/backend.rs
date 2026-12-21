//! [`CudaBackend`]: the [`DecisionBackend`] over `ojas-cuda`.
//!
//! # Fail-closed CUDA ownership
//!
//! `ojas_cuda::CudaBackend` is `!Send` when compiled with `feature = "cuda"` (its runtime holds
//! thread-affine CUDA / cuBLAS handles), while [`DecisionBackend`] requires `Send + Sync`.
//! [`CudaBackend`] follows the same single-worker-thread pattern as `qd-metal`: one dedicated
//! thread opens `ojas_cuda::CudaBackend`, loads the weights, and serves jobs over a bounded
//! `sync_channel`.
//!
//! Opening [`CudaBackend`] **never** falls back to CPU: when `feature = "cuda"` is off or no CUDA
//! device is present, [`CudaBackend::open`] returns [`CudaServeError::Device`] directly. Runtime
//! `OjasError::DeviceLost` and `OjasError::CapacityExceeded` (including structured
//! `CapacityDetail`) are mapped via [`crate::error::map_ojas_error`] into [`BackendError`].

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use ojas_core::{Backend, Budget, DType, OjasError, Tensor};
use ojas_io::CheckpointView;
use ojas_nn::{DenseCausalLm, Eval, ParamStore};
use qd_runtime::BackendError;
use qd_runtime::backend::{
    BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, QueryKind, SlotQuery,
    StateBuffer, StateSnapshot,
};

use crate::config::{ModelConfig, Qwen35Config};
use crate::error::{CudaServeError, Result, map_ojas_error};
use crate::tokenizer::CudaTokenizer;

/// Default backend name prefix reported in [`BackendIdentity::name`].
pub const BACKEND_NAME_PREFIX: &str = "qd-cuda";

const STATE_MAGIC: &[u8; 4] = b"QDC1";

/// Bytes of the host-side state record (`magic[4] + entry[8] + tokens[8] + digest[32]`).
pub const STATE_RECORD_BYTES: usize = 4 + 8 + 8 + 32;

/// Configuration for opening [`CudaBackend`] or [`CudaDecisionEngine`].
#[derive(Debug, Clone)]
pub struct CudaConfig {
    /// Snapshot directory containing `config.json`, `tokenizer.json`, and either
    /// `model.safetensors` or `model.safetensors.index.json` + shard files.
    pub snapshot: PathBuf,
    /// Hash of the calibration table bound by the caller.
    pub calibration_hash: String,
    /// Maximum number of queued jobs before returning [`BackendError::Overloaded`].
    pub queue_capacity: usize,
    /// Maximum number of cached prefill / snapshot entries held in the LRU table.
    pub max_entries: usize,
    /// Maximum sequence length (prefix + suffix) in tokens.
    pub max_tokens: usize,
    /// Explicit byte budget passed to `ojas-core` / `ojas-cuda`.
    pub budget_bytes: u64,
    /// CUDA device ordinal to open (0 for the first GPU).
    pub device_ordinal: usize,
    /// Per-job deadline before returning [`BackendError::DeadlineExceeded`].
    pub job_timeout: Duration,
}

impl CudaConfig {
    /// Validate configuration parameters fail-closed before touching the device or filesystem.
    pub fn validate(&self) -> Result<()> {
        if self.queue_capacity == 0 || self.max_entries == 0 || self.max_tokens == 0 {
            return Err(CudaServeError::Config(
                "queue_capacity, max_entries, and max_tokens must all be non-zero".into(),
            ));
        }
        if self.budget_bytes == 0 {
            return Err(CudaServeError::Config(
                "budget_bytes must be non-zero".into(),
            ));
        }
        if self.calibration_hash.trim().is_empty() {
            return Err(CudaServeError::Config(
                "calibration_hash must not be empty".into(),
            ));
        }
        Ok(())
    }
}

/// The 52-byte host-visible record representing a cached device state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateRecord {
    pub entry: u64,
    pub tokens: u64,
    pub digest: [u8; 32],
}

impl StateRecord {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(STATE_RECORD_BYTES);
        out.extend_from_slice(STATE_MAGIC);
        out.extend_from_slice(&self.entry.to_le_bytes());
        out.extend_from_slice(&self.tokens.to_le_bytes());
        out.extend_from_slice(&self.digest);
        out
    }

    pub fn parse(bytes: &[u8], expected_backend: &str) -> std::result::Result<Self, String> {
        if bytes.len() != STATE_RECORD_BYTES {
            return Err(format!(
                "state record is {} bytes, not {STATE_RECORD_BYTES}; it was not produced by {expected_backend}",
                bytes.len()
            ));
        }
        if &bytes[..4] != STATE_MAGIC {
            return Err(format!("state record magic is not {STATE_MAGIC:?}"));
        }
        let u64_at = |at: usize| {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[at..at + 8]);
            u64::from_le_bytes(buf)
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

enum LoadedModel {
    Qwen3 {
        model: DenseCausalLm,
        _store: ParamStore,
    },
    Qwen35 {
        config: Qwen35Config,
        embed_tokens: Tensor,
        norm_weight: Tensor,
    },
}

#[derive(Clone)]
struct CachedState {
    prompt_digest: [u8; 32],
    tokens: Vec<u32>,
    pooled: Vec<f32>,
    state_digest: [u8; 32],
    last_access: u64,
}

/// Result of running a letter-logit decode pass: `(logits, pooled_hidden, state_digest)`.
type DecodePassResult = (Vec<f32>, Vec<f32>, [u8; 32]);

/// Core serving engine parameterized over an [`ojas_core::Backend`].
///
/// Production code constructs this inside [`CudaBackend`] with `B = ojas_cuda::CudaBackend`.
/// Tests may instantiate it with a host backend to verify the full [`DecisionBackend`] contract
/// without a physical GPU.
pub struct CudaDecisionEngine<B: Backend> {
    backend: B,
    budget: Budget,
    model: LoadedModel,
    tokenizer: Arc<CudaTokenizer>,
    identity: BackendIdentity,
    max_entries: usize,
    max_tokens: usize,
    next_entry: u64,
    clock: u64,
    entries: HashMap<u64, CachedState>,
    prefix_cache: HashMap<[u8; 32], u64>,
}

impl<B: Backend + Clone> CudaDecisionEngine<B> {
    /// Load and validate a checkpoint against `backend` and `budget`.
    pub fn open(backend: B, budget: Budget, config: &CudaConfig) -> Result<Self> {
        config.validate()?;
        let model_cfg = ModelConfig::load(&config.snapshot)?;
        let tokenizer = Arc::new(CudaTokenizer::load(
            &config.snapshot.join("tokenizer.json"),
        )?);
        let weight_hash = validate_and_hash_checkpoint(&config.snapshot, &model_cfg)?;

        let model = match model_cfg {
            ModelConfig::Qwen3(_) => {
                let (lm, store) = DenseCausalLm::from_hf_dir(&config.snapshot, &backend, &budget)
                    .map_err(classify_load_error)?;
                LoadedModel::Qwen3 {
                    model: lm,
                    _store: store,
                }
            }
            ModelConfig::Qwen35(q35) => {
                let (embed_tokens, norm_weight) =
                    load_qwen35_tensors(&config.snapshot, &q35, &backend, &budget)?;
                LoadedModel::Qwen35 {
                    config: q35,
                    embed_tokens,
                    norm_weight,
                }
            }
        };

        let model_family = match &model {
            LoadedModel::Qwen3 { .. } => "qwen3",
            LoadedModel::Qwen35 { .. } => "qwen3.5-2b-base",
        };
        let identity = BackendIdentity {
            name: format!("{BACKEND_NAME_PREFIX}/{model_family}/ojas-cuda"),
            tokenizer_hash: tokenizer.hash().to_string(),
            weight_hash,
            head_hash: "none".to_string(),
            label_set_hash: "letter-slice-17".to_string(),
            calibration_hash: config.calibration_hash.clone(),
            is_model: true,
            state_host_visible: true,
        };

        Ok(Self {
            backend,
            budget,
            model,
            tokenizer,
            identity,
            max_entries: config.max_entries,
            max_tokens: config.max_tokens,
            next_entry: 1,
            clock: 0,
            entries: HashMap::new(),
            prefix_cache: HashMap::new(),
        })
    }

    pub fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    pub fn tokenizer(&self) -> &Arc<CudaTokenizer> {
        &self.tokenizer
    }

    fn touch_clock(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn insert_entry(&mut self, state: CachedState) -> u64 {
        if self.entries.len() >= self.max_entries
            && let Some((&oldest_id, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_access)
            && let Some(removed) = self.entries.remove(&oldest_id)
            && self.prefix_cache.get(&removed.prompt_digest) == Some(&oldest_id)
        {
            self.prefix_cache.remove(&removed.prompt_digest);
        }
        let id = self.next_entry;
        self.next_entry = self.next_entry.saturating_add(1);
        self.entries.insert(id, state);
        id
    }

    fn run_hidden_last_token(&self, tokens: &[u32]) -> std::result::Result<Vec<f32>, OjasError> {
        let seq_len = tokens.len();
        let input_ids = Tensor::from_u32(tokens, &[1, seq_len], &self.budget)?;
        let hidden_3d = match &self.model {
            LoadedModel::Qwen3 { model, .. } => {
                let mut eval = Eval::new(self.backend.clone());
                model.forward_hidden(&mut eval, &input_ids)?
            }
            LoadedModel::Qwen35 {
                config,
                embed_tokens,
                norm_weight,
            } => {
                let h = self.backend.embedding_forward(embed_tokens, &input_ids)?;
                self.backend
                    .rms_norm_forward(&h, norm_weight, config.rms_norm_eps)?
            }
        };
        let host = self.backend.download(&hidden_3d)?;
        let slice = host.f32_slice()?;
        let hidden_size = match &self.model {
            LoadedModel::Qwen3 { model, .. } => model.config().hidden_size,
            LoadedModel::Qwen35 { config, .. } => config.hidden_size,
        };
        let start = (seq_len - 1) * hidden_size;
        Ok(slice[start..start + hidden_size].to_vec())
    }

    fn run_letter_logits(
        &self,
        tokens: &[u32],
        answer_ids: &[u32],
    ) -> std::result::Result<DecodePassResult, OjasError> {
        let seq_len = tokens.len();
        let input_ids = Tensor::from_u32(tokens, &[1, seq_len], &self.budget)?;
        match &self.model {
            LoadedModel::Qwen3 { model, .. } => {
                let mut eval = Eval::new(self.backend.clone());
                let hidden_3d = model.forward_hidden(&mut eval, &input_ids)?;
                let hidden_host = self.backend.download(&hidden_3d)?;
                let hidden_slice = hidden_host.f32_slice()?;
                let hidden_size = model.config().hidden_size;
                let last_start = (seq_len - 1) * hidden_size;
                let last_hidden = hidden_slice[last_start..last_start + hidden_size].to_vec();
                let digest = hash_f32_slice(&last_hidden);

                let logits_3d = model.forward_logits(&mut eval, &input_ids)?;
                let logits_host = self.backend.download(&logits_3d)?;
                let logits_slice = logits_host.f32_slice()?;
                let vocab = model.config().vocab_size;
                let row_start = (seq_len - 1) * vocab;
                let row = &logits_slice[row_start..row_start + vocab];
                let mut out = Vec::with_capacity(answer_ids.len());
                for &id in answer_ids {
                    out.push(row[id as usize]);
                }
                Ok((out, last_hidden, digest))
            }
            LoadedModel::Qwen35 {
                config,
                embed_tokens,
                norm_weight,
            } => {
                let h = self.backend.embedding_forward(embed_tokens, &input_ids)?;
                let normed = self
                    .backend
                    .rms_norm_forward(&h, norm_weight, config.rms_norm_eps)?;
                let hidden_host = self.backend.download(&normed)?;
                let hidden_slice = hidden_host.f32_slice()?;
                let last_start = (seq_len - 1) * config.hidden_size;
                let last_hidden =
                    hidden_slice[last_start..last_start + config.hidden_size].to_vec();
                let digest = hash_f32_slice(&last_hidden);

                let logits_3d = self.backend.linear_forward(&normed, embed_tokens)?;
                let logits_host = self.backend.download(&logits_3d)?;
                let logits_slice = logits_host.f32_slice()?;
                let row_start = (seq_len - 1) * config.vocab_size;
                let row = &logits_slice[row_start..row_start + config.vocab_size];
                let mut out = Vec::with_capacity(answer_ids.len());
                for &id in answer_ids {
                    out.push(row[id as usize]);
                }
                Ok((out, last_hidden, digest))
            }
        }
    }

    /// Score raw prompt token IDs over explicit answer-letter token IDs without CPU fallback.
    ///
    /// Returns `(letter_logits, digest_ms)`.
    pub fn score_token_ids(
        &self,
        prompt_ids: &[u32],
        letter_ids: &[u32],
    ) -> std::result::Result<Vec<f32>, BackendError> {
        if prompt_ids.is_empty() {
            return Err(BackendError::PrefillFailed {
                detail: "prompt_ids must not be empty".into(),
            });
        }
        if prompt_ids.len() > self.max_tokens {
            return Err(BackendError::PrefillFailed {
                detail: format!(
                    "prompt_ids length {} exceeds max_tokens {}",
                    prompt_ids.len(),
                    self.max_tokens
                ),
            });
        }
        if letter_ids.is_empty() {
            return Err(BackendError::DecodeFailed {
                detail: "letter_ids must not be empty".into(),
            });
        }
        let (values, _hidden, _digest) = self
            .run_letter_logits(prompt_ids, letter_ids)
            .map_err(|e| map_ojas_error("score_token_ids", e))?;
        for (row, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(BackendError::NonFiniteLogit {
                    slot: "score_token_ids".to_string(),
                    row,
                });
            }
        }
        Ok(values)
    }

    /// Execute `DecisionBackend::prefill`.
    pub fn prefill(&mut self, prefix: &str) -> std::result::Result<PrefillHandle, BackendError> {
        let prompt_digest = qd_runtime::sha256(prefix.as_bytes());
        if let Some(&entry_id) = self.prefix_cache.get(&prompt_digest)
            && let Some(entry) = self.entries.get(&entry_id).cloned()
        {
            let now = self.touch_clock();
            if let Some(e) = self.entries.get_mut(&entry_id) {
                e.last_access = now;
            }
            let rec = StateRecord {
                entry: entry_id,
                tokens: entry.tokens.len() as u64,
                digest: entry.state_digest,
            };
            return Ok(PrefillHandle {
                backend: self.identity.name.clone(),
                prompt_digest,
                token_count: entry.tokens.len(),
                state: StateBuffer::from_bytes(rec.to_bytes()),
            });
        }

        let tokens = self
            .tokenizer
            .encode(prefix)
            .map_err(|e| BackendError::PrefillFailed {
                detail: e.to_string(),
            })?;
        if tokens.is_empty() {
            return Err(BackendError::PrefillFailed {
                detail: "prefix encoded to zero tokens".into(),
            });
        }
        if tokens.len() > self.max_tokens {
            return Err(BackendError::PrefillFailed {
                detail: format!(
                    "prefix token count {} exceeds max_tokens {}",
                    tokens.len(),
                    self.max_tokens
                ),
            });
        }

        let pooled = self
            .run_hidden_last_token(&tokens)
            .map_err(|e| map_ojas_error("prefill", e))?;
        let state_digest = hash_f32_slice(&pooled);
        let token_count = tokens.len();
        let now = self.touch_clock();
        let entry_id = self.insert_entry(CachedState {
            prompt_digest,
            tokens,
            pooled,
            state_digest,
            last_access: now,
        });
        self.prefix_cache.insert(prompt_digest, entry_id);

        let rec = StateRecord {
            entry: entry_id,
            tokens: token_count as u64,
            digest: state_digest,
        };
        Ok(PrefillHandle {
            backend: self.identity.name.clone(),
            prompt_digest,
            token_count,
            state: StateBuffer::from_bytes(rec.to_bytes()),
        })
    }

    /// Execute `DecisionBackend::snapshot`.
    pub fn snapshot(
        &mut self,
        handle: &PrefillHandle,
    ) -> std::result::Result<StateSnapshot, BackendError> {
        if handle.backend != self.identity.name {
            return Err(BackendError::DecodeFailed {
                detail: format!(
                    "prefill handle belongs to backend {:?}, not {:?}",
                    handle.backend, self.identity.name
                ),
            });
        }
        let rec = StateRecord::parse(handle.state.as_bytes(), &self.identity.name)
            .map_err(|detail| BackendError::DecodeFailed { detail })?;
        let source =
            self.entries
                .get(&rec.entry)
                .cloned()
                .ok_or_else(|| BackendError::DecodeFailed {
                    detail: format!("prefill entry {} was evicted from the cache", rec.entry),
                })?;
        let now = self.touch_clock();
        let snap_id = self.insert_entry(CachedState {
            prompt_digest: source.prompt_digest,
            tokens: source.tokens.clone(),
            pooled: source.pooled.clone(),
            state_digest: source.state_digest,
            last_access: now,
        });
        let snap_rec = StateRecord {
            entry: snap_id,
            tokens: source.tokens.len() as u64,
            digest: source.state_digest,
        };
        Ok(StateSnapshot {
            backend: self.identity.name.clone(),
            prompt_digest: handle.prompt_digest,
            token_count: source.tokens.len(),
            state: StateBuffer::from_bytes(snap_rec.to_bytes()),
        })
    }

    /// Execute `DecisionBackend::decode_slot`.
    pub fn decode_slot(
        &mut self,
        snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        mode: DecodeMode,
    ) -> std::result::Result<Logits, BackendError> {
        if snapshot.backend != self.identity.name {
            return Err(BackendError::DecodeFailed {
                detail: format!(
                    "snapshot belongs to backend {:?}, not {:?}",
                    snapshot.backend, self.identity.name
                ),
            });
        }
        if query.kind != QueryKind::Letters {
            return Err(BackendError::DecodeFailed {
                detail: format!(
                    "the base weights have no pointer head for {:?} slot `{}`",
                    query.kind, query.slot_name
                ),
            });
        }
        let rec = StateRecord::parse(snapshot.state.as_bytes(), &self.identity.name)
            .map_err(|detail| BackendError::DecodeFailed { detail })?;
        let entry =
            self.entries
                .get(&rec.entry)
                .cloned()
                .ok_or_else(|| BackendError::DecodeFailed {
                    detail: format!("snapshot entry {} was evicted from the cache", rec.entry),
                })?;

        let suffix_tokens =
            self.tokenizer
                .encode(query.suffix)
                .map_err(|e| BackendError::DecodeFailed {
                    detail: e.to_string(),
                })?;
        let total_tokens = entry.tokens.len().saturating_add(suffix_tokens.len());
        if total_tokens > self.max_tokens {
            return Err(BackendError::DecodeFailed {
                detail: format!(
                    "prefix + suffix token count {total_tokens} exceeds max_tokens {}",
                    self.max_tokens
                ),
            });
        }
        let answer_ids =
            self.tokenizer
                .answer_ids(query.rows)
                .map_err(|e| BackendError::DecodeFailed {
                    detail: e.to_string(),
                })?;

        let mut combined = Vec::with_capacity(total_tokens);
        combined.extend_from_slice(&entry.tokens);
        combined.extend_from_slice(&suffix_tokens);

        let (values, next_pooled, next_digest) = self
            .run_letter_logits(&combined, &answer_ids)
            .map_err(|e| map_ojas_error("decode", e))?;

        for (row, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(BackendError::NonFiniteLogit {
                    slot: query.slot_name.to_string(),
                    row,
                });
            }
        }

        let now = self.touch_clock();
        match mode {
            DecodeMode::ReadOnly => {
                if let Some(e) = self.entries.get_mut(&rec.entry) {
                    e.last_access = now;
                }
            }
            DecodeMode::WriteBack => {
                if let Some(e) = self.entries.get_mut(&rec.entry) {
                    e.tokens = combined;
                    e.pooled = next_pooled;
                    e.state_digest = next_digest;
                    e.last_access = now;
                }
                let updated = StateRecord {
                    entry: rec.entry,
                    tokens: total_tokens as u64,
                    digest: next_digest,
                };
                snapshot.token_count = total_tokens;
                snapshot.state = StateBuffer::from_bytes(updated.to_bytes());
            }
        }

        Ok(Logits {
            kind: QueryKind::Letters,
            values,
            final_hidden_row: None,
        })
    }

    /// Execute `DecisionBackend::pooled_features`.
    pub fn pooled_features(
        &mut self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Vec<f32>, BackendError> {
        if snapshot.backend != self.identity.name {
            return Err(BackendError::DecodeFailed {
                detail: format!(
                    "snapshot belongs to backend {:?}, not {:?}",
                    snapshot.backend, self.identity.name
                ),
            });
        }
        let rec = StateRecord::parse(snapshot.state.as_bytes(), &self.identity.name)
            .map_err(|detail| BackendError::DecodeFailed { detail })?;
        let pooled = self
            .entries
            .get(&rec.entry)
            .map(|e| e.pooled.clone())
            .ok_or_else(|| BackendError::DecodeFailed {
                detail: format!("snapshot entry {} was evicted from the cache", rec.entry),
            })?;
        let now = self.touch_clock();
        if let Some(e) = self.entries.get_mut(&rec.entry) {
            e.last_access = now;
        }
        Ok(pooled)
    }
}

/// Thread-safe wrapper around [`CudaDecisionEngine`] for `Send` backends (e.g. `CpuBackend` in
/// integration tests). Production CUDA serving uses [`CudaBackend`].
pub struct LocalDecisionBackend<B: Backend + Clone + Send> {
    identity: BackendIdentity,
    encoder: Arc<CudaTokenizer>,
    engine: Mutex<CudaDecisionEngine<B>>,
}

impl<B: Backend + Clone + Send> LocalDecisionBackend<B> {
    pub fn open(backend: B, budget: Budget, config: &CudaConfig) -> Result<Self> {
        let engine = CudaDecisionEngine::open(backend, budget, config)?;
        let identity = engine.identity().clone();
        let encoder = Arc::clone(engine.tokenizer());
        Ok(Self {
            identity,
            encoder,
            engine: Mutex::new(engine),
        })
    }
}

impl<B: Backend + Clone + Send> DecisionBackend for LocalDecisionBackend<B> {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn prompt_encoder(&self) -> Option<&dyn qd_runtime::window::PromptEncoder> {
        Some(self.encoder.as_ref())
    }

    fn prefill(&self, prefix: &str) -> std::result::Result<PrefillHandle, BackendError> {
        let mut guard = self.engine.lock().map_err(|_| BackendError::Poisoned {
            reason: "local decision engine mutex poisoned".into(),
        })?;
        guard.prefill(prefix)
    }

    fn snapshot(&self, handle: &PrefillHandle) -> std::result::Result<StateSnapshot, BackendError> {
        let mut guard = self.engine.lock().map_err(|_| BackendError::Poisoned {
            reason: "local decision engine mutex poisoned".into(),
        })?;
        guard.snapshot(handle)
    }

    fn decode_slot(
        &self,
        snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        mode: DecodeMode,
    ) -> std::result::Result<Logits, BackendError> {
        let mut guard = self.engine.lock().map_err(|_| BackendError::Poisoned {
            reason: "local decision engine mutex poisoned".into(),
        })?;
        guard.decode_slot(snapshot, query, mode)
    }

    fn pooled_features(
        &self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Vec<f32>, BackendError> {
        let mut guard = self.engine.lock().map_err(|_| BackendError::Poisoned {
            reason: "local decision engine mutex poisoned".into(),
        })?;
        guard.pooled_features(snapshot)
    }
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
        slot_name: String,
        suffix: String,
        rows: usize,
        kind: QueryKind,
        mode: DecodeMode,
        reply: SyncSender<std::result::Result<(Logits, StateSnapshot), BackendError>>,
    },
    Pooled {
        snapshot: StateSnapshot,
        reply: SyncSender<std::result::Result<Vec<f32>, BackendError>>,
    },
    ScoreIds {
        prompt_ids: Vec<u32>,
        letter_ids: Vec<u32>,
        reply: SyncSender<std::result::Result<Vec<f32>, BackendError>>,
    },
}

/// Production CUDA [`DecisionBackend`] backed by `ojas-cuda`.
///
/// Always opens a real `ojas_cuda::CudaBackend` on a dedicated device thread and fails closed when
/// CUDA is unavailable or a device/capacity fault occurs. Never falls back to CPU.
pub struct CudaBackend {
    identity: BackendIdentity,
    tx: Option<SyncSender<Job>>,
    queue_capacity: usize,
    job_timeout: Duration,
    worker: Option<JoinHandle<()>>,
    encoder: Arc<CudaTokenizer>,
}

impl CudaBackend {
    /// Open `ojas_cuda::CudaBackend` on a dedicated GPU thread and load the configured checkpoint.
    ///
    /// Fails closed with [`CudaServeError::Device`] when `feature = "cuda"` is not enabled or no
    /// CUDA device is present. Never falls back to CPU.
    pub fn open(config: CudaConfig) -> Result<Self> {
        config.validate()?;
        let encoder = Arc::new(CudaTokenizer::load(
            &config.snapshot.join("tokenizer.json"),
        )?);
        let (tx, rx) = mpsc::sync_channel::<Job>(config.queue_capacity);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<BackendIdentity>>(1);

        let queue_capacity = config.queue_capacity;
        let job_timeout = config.job_timeout;
        let worker_cfg = config;

        let worker = std::thread::Builder::new()
            .name("qd-cuda-worker".to_string())
            .spawn(move || {
                let budget = Budget::new(worker_cfg.budget_bytes);
                let cuda_backend = match ojas_cuda::CudaBackend::open_ordinal(
                    worker_cfg.device_ordinal,
                    budget.clone(),
                ) {
                    Ok(b) => b,
                    Err(err) => {
                        let _ = ready_tx.send(Err(CudaServeError::Device(format!(
                            "failed to open CUDA device {} (no CPU fallback): {err}",
                            worker_cfg.device_ordinal
                        ))));
                        return;
                    }
                };
                let mut engine = match CudaDecisionEngine::open(cuda_backend, budget, &worker_cfg) {
                    Ok(engine) => engine,
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                };
                if ready_tx.send(Ok(engine.identity().clone())).is_err() {
                    return;
                }
                serve_loop(&mut engine, rx);
            })
            .map_err(|e| CudaServeError::Device(format!("failed to spawn qd-cuda worker: {e}")))?;

        match ready_rx.recv() {
            Ok(Ok(identity)) => Ok(Self {
                identity,
                tx: Some(tx),
                queue_capacity,
                job_timeout,
                worker: Some(worker),
                encoder,
            }),
            Ok(Err(err)) => {
                let _ = worker.join();
                Err(err)
            }
            Err(_) => {
                let _ = worker.join();
                Err(CudaServeError::Device(
                    "qd-cuda worker exited before signaling readiness".into(),
                ))
            }
        }
    }

    /// Score raw prompt token IDs over explicit letter token IDs on the CUDA worker thread.
    pub fn score_token_ids(
        &self,
        prompt_ids: &[u32],
        letter_ids: &[u32],
    ) -> std::result::Result<Vec<f32>, BackendError> {
        let prompt_ids = prompt_ids.to_vec();
        let letter_ids = letter_ids.to_vec();
        self.send_and_wait(|reply| Job::ScoreIds {
            prompt_ids,
            letter_ids,
            reply,
        })
    }

    fn send_and_wait<T>(
        &self,
        make_job: impl FnOnce(SyncSender<std::result::Result<T, BackendError>>) -> Job,
    ) -> std::result::Result<T, BackendError> {
        let tx = self.tx.as_ref().ok_or_else(|| BackendError::Poisoned {
            reason: "qd-cuda backend is shutting down".into(),
        })?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        match tx.try_send(make_job(reply_tx)) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                return Err(BackendError::Overloaded {
                    limit: self.queue_capacity,
                });
            }
            Err(TrySendError::Disconnected(_)) => {
                return Err(BackendError::Poisoned {
                    reason: "qd-cuda worker thread disconnected".into(),
                });
            }
        }
        match reply_rx.recv_timeout(self.job_timeout) {
            Ok(res) => res,
            Err(RecvTimeoutError::Timeout) => Err(BackendError::DeadlineExceeded {
                limit_ms: self.job_timeout.as_millis().min(u64::MAX as u128) as u64,
            }),
            Err(RecvTimeoutError::Disconnected) => Err(BackendError::Poisoned {
                reason: "qd-cuda worker exited while handling job".into(),
            }),
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl DecisionBackend for CudaBackend {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn prompt_encoder(&self) -> Option<&dyn qd_runtime::window::PromptEncoder> {
        Some(self.encoder.as_ref())
    }

    fn prefill(&self, prefix: &str) -> std::result::Result<PrefillHandle, BackendError> {
        let owned = prefix.to_string();
        self.send_and_wait(|reply| Job::Prefill {
            prefix: owned,
            reply,
        })
    }

    fn snapshot(&self, handle: &PrefillHandle) -> std::result::Result<StateSnapshot, BackendError> {
        let owned = handle.clone();
        self.send_and_wait(|reply| Job::Snapshot {
            handle: owned,
            reply,
        })
    }

    fn decode_slot(
        &self,
        snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        mode: DecodeMode,
    ) -> std::result::Result<Logits, BackendError> {
        let snap_owned = snapshot.clone();
        let slot_name = query.slot_name.to_string();
        let suffix = query.suffix.to_string();
        let rows = query.rows;
        let kind = query.kind;
        let (logits, updated_snapshot) = self.send_and_wait(|reply| Job::Decode {
            snapshot: snap_owned,
            slot_name,
            suffix,
            rows,
            kind,
            mode,
            reply,
        })?;
        *snapshot = updated_snapshot;
        Ok(logits)
    }

    fn pooled_features(
        &self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Vec<f32>, BackendError> {
        let owned = snapshot.clone();
        self.send_and_wait(|reply| Job::Pooled {
            snapshot: owned,
            reply,
        })
    }
}

fn serve_loop<B: Backend + Clone>(engine: &mut CudaDecisionEngine<B>, rx: Receiver<Job>) {
    while let Ok(job) = rx.recv() {
        match job {
            Job::Prefill { prefix, reply } => {
                let _ = reply.send(engine.prefill(&prefix));
            }
            Job::Snapshot { handle, reply } => {
                let _ = reply.send(engine.snapshot(&handle));
            }
            Job::Decode {
                mut snapshot,
                slot_name,
                suffix,
                rows,
                kind,
                mode,
                reply,
            } => {
                let query = SlotQuery {
                    slot_name: &slot_name,
                    suffix: &suffix,
                    rows,
                    kind,
                };
                let res = engine
                    .decode_slot(&mut snapshot, &query, mode)
                    .map(|l| (l, snapshot));
                let _ = reply.send(res);
            }
            Job::Pooled { snapshot, reply } => {
                let _ = reply.send(engine.pooled_features(&snapshot));
            }
            Job::ScoreIds {
                prompt_ids,
                letter_ids,
                reply,
            } => {
                let _ = reply.send(engine.score_token_ids(&prompt_ids, &letter_ids));
            }
        }
    }
}

fn classify_load_error(err: OjasError) -> CudaServeError {
    match err {
        OjasError::CapacityExceeded {
            requested,
            cap,
            live,
            detail,
        } => CudaServeError::Capacity(crate::error::format_capacity_exceeded(
            requested,
            cap,
            live,
            detail.as_deref(),
        )),
        OjasError::DeviceLost { backend, detail } => {
            CudaServeError::Device(format!("device lost on {backend:?}: {detail}"))
        }
        other => CudaServeError::Weights(other.to_string()),
    }
}

fn validate_and_hash_checkpoint(snapshot: &Path, cfg: &ModelConfig) -> Result<String> {
    let view = CheckpointView::open(snapshot)
        .map_err(|e| CudaServeError::Weights(format!("{}: {e}", snapshot.display())))?;

    let mut names: Vec<&str> = view.names().collect();
    names.sort_unstable();

    for &name in &names {
        if name.ends_with(".scales") || name.ends_with(".biases") {
            return Err(CudaServeError::Weights(format!(
                "packed quantized tensor {name:?} is refused"
            )));
        }
    }

    let mut manifest = Vec::new();
    manifest.extend_from_slice(cfg.model_family().as_bytes());
    manifest.push(b'\n');
    for &name in &names {
        let info = view
            .tensor_info(name)
            .ok_or_else(|| CudaServeError::Weights(format!("missing tensor info for {name:?}")))?;
        manifest.extend_from_slice(name.as_bytes());
        manifest.push(b':');
        manifest.extend_from_slice(format!("{:?}:{:?}", info.dtype, info.shape).as_bytes());
        manifest.push(b'\n');
    }
    Ok(qd_runtime::hex(&qd_runtime::sha256(&manifest)))
}

fn load_qwen35_tensors<B: Backend>(
    snapshot: &Path,
    cfg: &Qwen35Config,
    backend: &B,
    budget: &Budget,
) -> Result<(Tensor, Tensor)> {
    let view = CheckpointView::open(snapshot)
        .map_err(|e| CudaServeError::Weights(format!("{}: {e}", snapshot.display())))?;

    let embed_name = "model.language_model.embed_tokens.weight";
    let norm_name = "model.language_model.norm.weight";

    let (embed_shape, embed_vals) = view
        .shard(embed_name)
        .and_then(|s| s.read_f32_widened(embed_name))
        .map_err(|e| CudaServeError::Weights(format!("{embed_name}: {e}")))?;
    if embed_shape != [cfg.vocab_size as u64, cfg.hidden_size as u64] {
        return Err(CudaServeError::Weights(format!(
            "{embed_name} shape {embed_shape:?} != [{}, {}]",
            cfg.vocab_size, cfg.hidden_size
        )));
    }
    let (norm_shape, norm_vals) = view
        .shard(norm_name)
        .and_then(|s| s.read_f32_widened(norm_name))
        .map_err(|e| CudaServeError::Weights(format!("{norm_name}: {e}")))?;
    if norm_shape != [cfg.hidden_size as u64] {
        return Err(CudaServeError::Weights(format!(
            "{norm_name} shape {norm_shape:?} != [{}]",
            cfg.hidden_size
        )));
    }

    let embed_host = Tensor::from_f32(&embed_vals, &[cfg.vocab_size, cfg.hidden_size], budget)
        .map_err(classify_load_error)?;
    let norm_host =
        Tensor::from_f32(&norm_vals, &[cfg.hidden_size], budget).map_err(classify_load_error)?;

    let embed_dev = backend.upload(&embed_host).map_err(classify_load_error)?;
    let norm_dev = backend.upload(&norm_host).map_err(classify_load_error)?;
    debug_assert_eq!(embed_dev.dtype(), DType::F32);
    debug_assert_eq!(norm_dev.dtype(), DType::F32);
    Ok((embed_dev, norm_dev))
}

fn hash_f32_slice(values: &[f32]) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    qd_runtime::sha256(&bytes)
}
