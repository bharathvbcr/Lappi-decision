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
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use ojas_core::{Backend, Budget, DType, OjasError, Tensor};
use ojas_io::CheckpointView;
use ojas_model::qwen35::{
    Qwen35CacheSnapshot, Qwen35CacheStep, Qwen35HybridCache, Qwen35Norms, Qwen35Params, Qwen35Spec,
    Qwen35Tables, forward_hidden_cached, place_hf, precompute_norms_for_spec,
};
use ojas_model::{Eval, Graph};
use qd_runtime::BackendError;
use qd_runtime::backend::{
    BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, QueryKind, SlotQuery,
    StateBuffer, StateSnapshot,
};

use crate::config::ModelConfig;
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

struct LoadedModel {
    spec: Qwen35Spec,
    params: Qwen35Params<Tensor>,
    norms: Qwen35Norms<Tensor>,
    tables: Qwen35Tables,
    cache: Qwen35HybridCache,
}

#[derive(Clone)]
struct CachedState {
    prompt_digest: [u8; 32],
    token_count: usize,
    pooled: Vec<f32>,
    state_digest: [u8; 32],
    cache_snapshot: Arc<Qwen35CacheSnapshot>,
    last_access: u64,
}

/// Result of running a cached suffix decode pass: `(letter_logits, last_hidden, staged_step)`.
type DecodePassResult = (Vec<f32>, Vec<f32>, Option<Qwen35CacheStep>);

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
        let view =
            Arc::new(CheckpointView::open(&config.snapshot).map_err(|e| {
                CudaServeError::Weights(format!("{}: {e}", config.snapshot.display()))
            })?);
        let weight_hash = validate_and_hash_checkpoint(&view, &model_cfg)?;

        let spec = model_cfg.spec().clone();
        let params = place_hf(
            &backend,
            &spec,
            &view,
            model_cfg.tower_prefix(),
            DType::F32,
            DType::F32,
        )
        .map_err(classify_load_error)?;
        let tables = Qwen35Tables::new_on(&spec, config.max_tokens, &backend)
            .map_err(classify_load_error)?;
        let mut eval = Eval::new(backend.clone());
        let norms = precompute_norms_for_spec(&mut eval, &spec, &params.frozen_view(), &tables)
            .map_err(classify_load_error)?;
        let cache = Qwen35HybridCache::new(&backend, &spec, config.max_tokens)
            .map_err(classify_load_error)?;

        let model = LoadedModel {
            spec,
            params,
            norms,
            tables,
            cache,
        };

        let identity = BackendIdentity {
            name: format!(
                "{BACKEND_NAME_PREFIX}/{}/ojas-cuda",
                model_cfg.identity_model_family()
            ),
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

    fn evict_if_full(&mut self) {
        if self.entries.len() >= self.max_entries
            && let Some((&oldest_id, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_access)
            && let Some(removed) = self.entries.remove(&oldest_id)
            && self.prefix_cache.get(&removed.prompt_digest) == Some(&oldest_id)
        {
            self.prefix_cache.remove(&removed.prompt_digest);
        }
    }

    fn insert_entry(&mut self, state: CachedState) -> u64 {
        self.evict_if_full();
        let id = self.next_entry;
        self.next_entry = self.next_entry.saturating_add(1);
        self.entries.insert(id, state);
        id
    }

    fn extract_last_row(
        &self,
        hidden_3d: &Tensor,
        seq_len: usize,
    ) -> std::result::Result<Tensor, OjasError> {
        let d = self.model.spec.hidden;
        let row_bytes = d * hidden_3d.dtype().size();
        hidden_3d.narrow((seq_len - 1) * row_bytes, &[1, d], &[d, 1])
    }

    fn run_prefill_cached(
        &mut self,
        tokens: &[u32],
    ) -> std::result::Result<(Vec<f32>, Arc<Qwen35CacheSnapshot>), OjasError> {
        let seq_len = tokens.len();
        let input_ids = Tensor::from_u32(tokens, &[1, seq_len], &self.budget)?;
        self.model.cache.reset();
        let mut eval = Eval::new(self.backend.clone());
        let (hidden_3d, step) = forward_hidden_cached(
            &mut eval,
            &self.model.spec,
            &self.model.params,
            &self.model.norms,
            &input_ids,
            &self.model.tables,
            &mut self.model.cache,
        )?;
        let last_row = self.extract_last_row(&hidden_3d, seq_len)?;
        self.backend.sync()?;
        let last_host = self.backend.download(&last_row)?;
        let pooled = last_host.f32_slice()?.to_vec();
        self.model.cache.commit(step);
        self.evict_if_full();
        let snapshot = self.model.cache.snapshot(&self.backend)?;
        Ok((pooled, Arc::new(snapshot)))
    }

    fn run_suffix_decode(
        &mut self,
        cache_snapshot: &Qwen35CacheSnapshot,
        prefix_pooled: &[f32],
        suffix_tokens: &[u32],
        answer_ids: &[u32],
    ) -> std::result::Result<DecodePassResult, OjasError> {
        self.model.cache.restore(&self.backend, cache_snapshot)?;
        self.decode_from_cache(prefix_pooled, suffix_tokens, answer_ids)
    }

    /// Advance the live cache by `suffix_tokens` and project the last row onto `answer_ids`.
    ///
    /// The returned step is staged, not committed. `prefix_pooled` is the hidden row projected
    /// when `suffix_tokens` is empty.
    fn decode_from_cache(
        &mut self,
        prefix_pooled: &[f32],
        suffix_tokens: &[u32],
        answer_ids: &[u32],
    ) -> std::result::Result<DecodePassResult, OjasError> {
        let head = self
            .model
            .params
            .lm_head
            .as_ref()
            .unwrap_or(&self.model.params.embed);

        let (last_row, step) = if suffix_tokens.is_empty() {
            let d = self.model.spec.hidden;
            let host = Tensor::from_f32(prefix_pooled, &[1, d], &self.budget)?;
            let dev = self.backend.upload(&host)?;
            (dev, None)
        } else {
            let seq_len = suffix_tokens.len();
            let input_ids = Tensor::from_u32(suffix_tokens, &[1, seq_len], &self.budget)?;
            let mut eval = Eval::new(self.backend.clone());
            let (hidden_3d, step) = forward_hidden_cached(
                &mut eval,
                &self.model.spec,
                &self.model.params,
                &self.model.norms,
                &input_ids,
                &self.model.tables,
                &mut self.model.cache,
            )?;
            let last_row = self.extract_last_row(&hidden_3d, seq_len)?;
            (last_row, Some(step))
        };

        let mut eval = Eval::new(self.backend.clone());
        let logits_2d = eval.linear(&last_row, head)?;
        self.backend.sync()?;

        let last_hidden = if suffix_tokens.is_empty() {
            prefix_pooled.to_vec()
        } else {
            let hidden_host = self.backend.download(&last_row)?;
            hidden_host.f32_slice()?.to_vec()
        };

        let logits_host = self.backend.download(&logits_2d)?;
        let logits_row = logits_host.f32_slice()?;
        let mut out = Vec::with_capacity(answer_ids.len());
        for &id in answer_ids {
            out.push(logits_row[id as usize]);
        }
        Ok((out, last_hidden, step))
    }

    /// Score a raw token sequence at its last position for the requested `answer_ids`.
    ///
    /// Runs the whole sequence once from an empty cache and commits nothing, so prefill handles
    /// and snapshots held by the caller are unaffected. Fails closed on empty inputs, a sequence
    /// longer than `max_tokens`, any id outside the vocabulary, backend/CUDA errors, or
    /// non-finite logits.
    pub fn score_token_ids(
        &mut self,
        tokens: &[u32],
        answer_ids: &[u32],
    ) -> std::result::Result<Vec<f32>, BackendError> {
        if tokens.is_empty() {
            return Err(BackendError::DecodeFailed {
                detail: "tokens must be non-empty".into(),
            });
        }
        if answer_ids.is_empty() {
            return Err(BackendError::DecodeFailed {
                detail: "answer_ids must be non-empty".into(),
            });
        }
        if tokens.len() > self.max_tokens {
            return Err(BackendError::DecodeFailed {
                detail: format!(
                    "token count {} exceeds max_tokens {}",
                    tokens.len(),
                    self.max_tokens
                ),
            });
        }
        let vocab = self.model.spec.vocab;
        for (what, ids) in [("prompt", tokens), ("answer", answer_ids)] {
            if let Some(id) = ids.iter().find(|&&id| id as usize >= vocab) {
                return Err(BackendError::DecodeFailed {
                    detail: format!("{what} token id {id} out of range for vocab size {vocab}"),
                });
            }
        }
        self.model.cache.reset();
        let (values, _hidden, _step) = self
            .decode_from_cache(&[], tokens, answer_ids)
            .map_err(|e| map_ojas_error("decode", e))?;
        for (row, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(BackendError::NonFiniteLogit {
                    slot: "prompt_score".into(),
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
            && let Some(entry) = self.entries.get(&entry_id)
        {
            let token_count = entry.token_count;
            let state_digest = entry.state_digest;
            let now = self.touch_clock();
            if let Some(e) = self.entries.get_mut(&entry_id) {
                e.last_access = now;
            }
            let rec = StateRecord {
                entry: entry_id,
                tokens: token_count as u64,
                digest: state_digest,
            };
            return Ok(PrefillHandle {
                backend: self.identity.name.clone(),
                prompt_digest,
                token_count,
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

        let token_count = tokens.len();
        let (pooled, cache_snapshot) = self
            .run_prefill_cached(&tokens)
            .map_err(|e| map_ojas_error("prefill", e))?;
        let state_digest = hash_f32_slice(&pooled);
        let now = self.touch_clock();
        let entry_id = self.insert_entry(CachedState {
            prompt_digest,
            token_count,
            pooled,
            state_digest,
            cache_snapshot,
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
        let token_count = source.token_count;
        let state_digest = source.state_digest;
        let snap_id = self.insert_entry(CachedState {
            prompt_digest: source.prompt_digest,
            token_count,
            pooled: source.pooled,
            state_digest,
            cache_snapshot: Arc::clone(&source.cache_snapshot),
            last_access: now,
        });
        let snap_rec = StateRecord {
            entry: snap_id,
            tokens: token_count as u64,
            digest: state_digest,
        };
        Ok(StateSnapshot {
            backend: self.identity.name.clone(),
            prompt_digest: handle.prompt_digest,
            token_count,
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
        let total_tokens = entry.token_count.saturating_add(suffix_tokens.len());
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

        let (values, next_hidden, step_opt) = self
            .run_suffix_decode(
                &entry.cache_snapshot,
                &entry.pooled,
                &suffix_tokens,
                &answer_ids,
            )
            .map_err(|e| map_ojas_error("decode", e))?;

        for (row, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(BackendError::NonFiniteLogit {
                    slot: query.slot_name.to_string(),
                    row,
                });
            }
        }
        for (i, &v) in next_hidden.iter().enumerate() {
            if !v.is_finite() {
                return Err(BackendError::DecodeFailed {
                    detail: format!(
                        "slot `{}`: final_hidden_row[{i}] is not finite ({v})",
                        query.slot_name
                    ),
                });
            }
        }

        let next_digest = hash_f32_slice(&next_hidden);
        let now = self.touch_clock();
        match mode {
            DecodeMode::ReadOnly => {
                if let Some(e) = self.entries.get_mut(&rec.entry) {
                    e.last_access = now;
                }
            }
            DecodeMode::WriteBack => {
                let next_snapshot = if let Some(step) = step_opt {
                    self.model.cache.commit(step);
                    let snap = self
                        .model
                        .cache
                        .snapshot(&self.backend)
                        .map_err(|e| map_ojas_error("decode", e))?;
                    Arc::new(snap)
                } else {
                    Arc::clone(&entry.cache_snapshot)
                };
                if let Some(e) = self.entries.get_mut(&rec.entry) {
                    e.token_count = total_tokens;
                    e.pooled = next_hidden.clone();
                    e.state_digest = next_digest;
                    e.cache_snapshot = next_snapshot;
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
            final_hidden_row: Some(next_hidden),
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

    /// Execute `DecisionBackend::final_hidden_row`.
    pub fn final_hidden_row(
        &mut self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Option<Vec<f32>>, BackendError> {
        self.pooled_features(snapshot).map(Some)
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

    fn final_hidden_row(
        &self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Option<Vec<f32>>, BackendError> {
        let mut guard = self.engine.lock().map_err(|_| BackendError::Poisoned {
            reason: "local decision engine mutex poisoned".into(),
        })?;
        guard.final_hidden_row(snapshot)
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
    FinalHiddenRow {
        snapshot: StateSnapshot,
        reply: SyncSender<std::result::Result<Option<Vec<f32>>, BackendError>>,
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

    fn final_hidden_row(
        &self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Option<Vec<f32>>, BackendError> {
        let owned = snapshot.clone();
        self.send_and_wait(|reply| Job::FinalHiddenRow {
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
            Job::FinalHiddenRow { snapshot, reply } => {
                let _ = reply.send(engine.final_hidden_row(&snapshot));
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

fn validate_and_hash_checkpoint(view: &CheckpointView, cfg: &ModelConfig) -> Result<String> {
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

fn hash_f32_slice(values: &[f32]) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    qd_runtime::sha256(&bytes)
}
