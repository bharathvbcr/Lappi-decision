//! Native CUDA `DecisionBackend` implementation for dense Qwen 3 (`Qwen/Qwen3-8B`).
//!
//! `CudaDecisionBackend::open` probes the real CUDA device via `ojas_cuda::CudaBackend::open_ordinal`
//! and fails closed with [`CudaError::NoDevice`] when no NVIDIA GPU is available (never silently
//! falling back to CPU).
//!
//! The core serving logic lives in [`LocalDecisionBackend<B>`], generic over `ojas_core::Backend`,
//! so deterministic unit and parity tests can exercise the exact same config validation, safetensors
//! refusal checks, tokenization, `DenseCausalLm` forward pass, snapshot isolation, and readout logic
//! on `CpuBackend` without requiring a physical GPU on the test host.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use ojas_core::{Backend, Budget, Tensor};
use ojas_nn::{DenseArchitecture, DenseCausalLm, Eval, ParamStore};
use qd_runtime::backend::{
    BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, QueryKind, SlotQuery,
    StateBuffer, StateSnapshot,
};
use qd_runtime::refusal::BackendError;

use crate::config::{CudaModelConfig, validate_and_hash_weights};
use crate::error::{CudaError, Result};
use crate::tokenizer::QwenTokenizer;

/// Configuration bounds for [`LocalDecisionBackend`] / [`CudaDecisionBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaBackendOptions {
    /// Maximum total sequence length (prefix + suffix) admitted in one forward pass.
    pub max_tokens: usize,
    /// Maximum live snapshots held concurrently before refusing with [`CudaError::CapacityExceeded`].
    pub max_snapshots: usize,
    /// CUDA device ordinal passed to `ojas_cuda::CudaBackend::open_ordinal`.
    pub device_ordinal: usize,
    /// Device/host tensor allocation budget in bytes.
    pub memory_budget_bytes: u64,
}

impl Default for CudaBackendOptions {
    fn default() -> Self {
        Self {
            max_tokens: 16_384,
            max_snapshots: 64,
            device_ordinal: 0,
            memory_budget_bytes: 24 << 30,
        }
    }
}

#[derive(Clone)]
struct SnapshotEntry {
    is_prefill: bool,
    prompt_digest: [u8; 32],
    token_ids: Vec<u32>,
    posting: Vec<f32>,
}

struct SnapshotStore {
    next_id: u64,
    entries: HashMap<u64, SnapshotEntry>,
}

impl SnapshotStore {
    fn new() -> Self {
        Self {
            next_id: 1,
            entries: HashMap::new(),
        }
    }

    fn insert(&mut self, entry: SnapshotEntry, max_snapshots: usize) -> Result<(u64, StateBuffer)> {
        if self.entries.len() >= max_snapshots {
            return Err(CudaError::CapacityExceeded(format!(
                "snapshot table full ({} >= max_snapshots={max_snapshots})",
                self.entries.len()
            )));
        }
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| CudaError::CapacityExceeded("snapshot id counter overflowed".into()))?;
        let state = encode_state_buffer(id, &entry.token_ids, &entry.posting);
        self.entries.insert(id, entry);
        Ok((id, state))
    }
}

fn encode_state_buffer(id: u64, token_ids: &[u32], posting: &[f32]) -> StateBuffer {
    let mut payload = Vec::with_capacity(8 + 4 + token_ids.len() * 4 + posting.len() * 4);
    payload.extend_from_slice(&id.to_le_bytes());
    payload.extend_from_slice(&(token_ids.len() as u32).to_le_bytes());
    for &t in token_ids {
        payload.extend_from_slice(&t.to_le_bytes());
    }
    for &v in posting {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let digest = qd_runtime::sha256(&payload);
    let mut buf = Vec::with_capacity(8 + 32);
    buf.extend_from_slice(&id.to_le_bytes());
    buf.extend_from_slice(&digest);
    StateBuffer::from_bytes(buf)
}

fn decode_snapshot_id(buf: &StateBuffer) -> Result<u64> {
    let bytes = buf.as_bytes();
    if bytes.len() != 40 {
        return Err(CudaError::Input(format!(
            "invalid state buffer length {} (expected 40)",
            bytes.len()
        )));
    }
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[..8]);
    Ok(u64::from_le_bytes(raw))
}

/// Generic `DecisionBackend` over any `ojas_core::Backend` running [`DenseCausalLm`].
pub struct LocalDecisionBackend<B: Backend + Clone + Send + Sync + 'static> {
    backend: B,
    budget: Budget,
    model: DenseCausalLm,
    _store: ParamStore,
    cfg: CudaModelConfig,
    tok: QwenTokenizer,
    identity: BackendIdentity,
    opts: CudaBackendOptions,
    snapshots: Mutex<SnapshotStore>,
}

/// Production CUDA serving backend backed by `ojas_cuda::CudaBackend`.
pub type CudaDecisionBackend = LocalDecisionBackend<ojas_cuda::CudaBackend>;

impl CudaDecisionBackend {
    /// Open a dense Qwen 3 checkpoint on the NVIDIA CUDA device specified by `opts.device_ordinal`.
    ///
    /// Fails closed with [`CudaError::NoDevice`] when no CUDA device or driver is available;
    /// never falls back to CPU execution.
    pub fn open(snapshot: &Path, opts: CudaBackendOptions) -> Result<Self> {
        // Validate config and weights first so invalid checkpoints fail cleanly even before GPU init.
        let cfg = CudaModelConfig::load(snapshot)?;
        if !cfg.is_qwen3_dense() {
            return Err(CudaError::Config(format!(
                "model_type={} (has_gdn={}, attn_output_gate={}) is not dense Qwen 3",
                cfg.model_type, cfg.has_gdn, cfg.attn_output_gate
            )));
        }
        let _ = validate_and_hash_weights(snapshot, &cfg)?;

        let budget = Budget::new(opts.memory_budget_bytes);
        let backend = ojas_cuda::CudaBackend::open_ordinal(opts.device_ordinal, budget.clone())
            .map_err(|e| {
                CudaError::NoDevice(format!("cuda ordinal {}: {e}", opts.device_ordinal))
            })?;
        Self::open_with_backend(backend, budget, snapshot, opts, "qd-cuda")
    }
}

impl<B: Backend + Clone + Send + Sync + 'static> LocalDecisionBackend<B> {
    /// Open a dense Qwen 3 checkpoint on an explicit `ojas_core::Backend` instance.
    pub fn open_with_backend(
        backend: B,
        budget: Budget,
        snapshot: &Path,
        opts: CudaBackendOptions,
        backend_name: &str,
    ) -> Result<Self> {
        let cfg = CudaModelConfig::load(snapshot)?;
        if !cfg.is_qwen3_dense() {
            return Err(CudaError::Config(format!(
                "model_type={} (has_gdn={}, attn_output_gate={}) is not dense Qwen 3",
                cfg.model_type, cfg.has_gdn, cfg.attn_output_gate
            )));
        }
        let weight_hash = validate_and_hash_weights(snapshot, &cfg)?;
        let tok = QwenTokenizer::load(snapshot)?;

        let (model, store) = DenseCausalLm::from_hf_dir(snapshot, &backend, &budget)
            .map_err(|e| CudaError::Weights(format!("DenseCausalLm::from_hf_dir: {e}")))?;
        if model.config().architecture != DenseArchitecture::Qwen3 {
            return Err(CudaError::Config(format!(
                "expected DenseArchitecture::Qwen3, got {:?}",
                model.config().architecture
            )));
        }

        let identity = BackendIdentity {
            name: backend_name.to_owned(),
            tokenizer_hash: tok.file_hash().to_owned(),
            weight_hash,
            head_hash: String::new(),
            label_set_hash: String::new(),
            calibration_hash: String::new(),
            is_model: true,
            state_host_visible: true,
        };

        Ok(Self {
            backend,
            budget,
            model,
            _store: store,
            cfg,
            tok,
            identity,
            opts,
            snapshots: Mutex::new(SnapshotStore::new()),
        })
    }

    /// Validated model configuration.
    pub fn config(&self) -> &CudaModelConfig {
        &self.cfg
    }

    /// Tokenizer loaded from the checkpoint.
    pub fn tokenizer(&self) -> &QwenTokenizer {
        &self.tok
    }

    fn effective_max_tokens(&self) -> usize {
        self.opts.max_tokens.min(self.cfg.max_position_embeddings)
    }

    fn download_f32(&self, tensor: &Tensor) -> Result<Vec<f32>> {
        let host = if tensor.device().is_some() {
            self.backend
                .download(tensor)
                .map_err(|e| CudaError::Device(format!("download tensor: {e}")))?
        } else {
            tensor.clone()
        };
        host.to_f32_vec()
            .map_err(|e| CudaError::Device(format!("read f32 values: {e}")))
    }

    fn forward_last_hidden(&self, ids: &[u32]) -> Result<(Vec<f32>, Tensor)> {
        let seq_len = ids.len();
        if seq_len == 0 {
            return Err(CudaError::Input("empty token sequence".into()));
        }
        let max_tok = self.effective_max_tokens();
        if seq_len > max_tok {
            return Err(CudaError::CapacityExceeded(format!(
                "sequence length {seq_len} exceeds max_tokens {max_tok}"
            )));
        }
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.cfg.vocab) {
            return Err(CudaError::Input(format!(
                "token id {bad} is outside vocabulary size {}",
                self.cfg.vocab
            )));
        }
        let input_ids = Tensor::from_u32(ids, &[1, seq_len], &self.budget)
            .map_err(|e| CudaError::Device(format!("build input_ids: {e}")))?;
        let mut eval = Eval::new(self.backend.clone());
        let hidden = self
            .model
            .forward_hidden(&mut eval, &input_ids)
            .map_err(|e| CudaError::Device(format!("forward_hidden: {e}")))?;
        let hidden_f32 = self.download_f32(&hidden)?;
        let h = self.cfg.hidden;
        let last_start = (seq_len - 1) * h;
        let last_hidden = hidden_f32[last_start..last_start + h].to_vec();
        Ok((last_hidden, hidden))
    }

    fn forward_last_hidden_and_logits(
        &self,
        ids: &[u32],
        answer_ids: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (last_hidden, hidden_tensor) = self.forward_last_hidden(ids)?;
        let mut eval = Eval::new(self.backend.clone());
        let logits_tensor = self
            .model
            .forward_logits_from_hidden(&mut eval, hidden_tensor)
            .map_err(|e| CudaError::Device(format!("forward_logits_from_hidden: {e}")))?;
        let logits_f32 = self.download_f32(&logits_tensor)?;
        let v = self.cfg.vocab;
        let last_row = &logits_f32[(ids.len() - 1) * v..ids.len() * v];
        let mut values = Vec::with_capacity(answer_ids.len());
        for &aid in answer_ids {
            let score = last_row[aid as usize];
            if !score.is_finite() {
                return Err(CudaError::Device(format!(
                    "non-finite logit {score} at answer token id {aid}"
                )));
            }
            values.push(score);
        }
        Ok((last_hidden, values))
    }
}

impl<B: Backend + Clone + Send + Sync + 'static> DecisionBackend for LocalDecisionBackend<B> {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn prompt_encoder(&self) -> Option<&dyn qd_runtime::window::PromptEncoder> {
        Some(&self.tok)
    }

    fn prefill(&self, prefix: &str) -> std::result::Result<PrefillHandle, BackendError> {
        let ids = self
            .tok
            .encode(prefix)
            .map_err(CudaError::into_prefill_error)?;
        let (posting, _) = self
            .forward_last_hidden(&ids)
            .map_err(CudaError::into_prefill_error)?;
        let prompt_digest = qd_runtime::sha256(prefix.as_bytes());
        let token_count = ids.len();
        let entry = SnapshotEntry {
            is_prefill: true,
            prompt_digest,
            token_ids: ids,
            posting,
        };
        let mut store = self.snapshots.lock().map_err(|_| BackendError::Poisoned {
            reason: "qd-cuda snapshot lock poisoned".into(),
        })?;
        let (_, state) = store
            .insert(entry, self.opts.max_snapshots)
            .map_err(CudaError::into_prefill_error)?;
        Ok(PrefillHandle {
            backend: self.identity.name.clone(),
            prompt_digest,
            token_count,
            state,
        })
    }

    fn snapshot(&self, handle: &PrefillHandle) -> std::result::Result<StateSnapshot, BackendError> {
        if handle.backend != self.identity.name {
            return Err(BackendError::PrefillFailed {
                detail: format!(
                    "prefill handle belongs to backend `{}`, not `{}`",
                    handle.backend, self.identity.name
                ),
            });
        }
        let id = decode_snapshot_id(&handle.state).map_err(CudaError::into_prefill_error)?;
        let mut store = self.snapshots.lock().map_err(|_| BackendError::Poisoned {
            reason: "qd-cuda snapshot lock poisoned".into(),
        })?;
        let base = store
            .entries
            .get(&id)
            .cloned()
            .ok_or_else(|| BackendError::PrefillFailed {
                detail: format!("unknown prefill handle id {id}"),
            })?;
        if base.prompt_digest != handle.prompt_digest {
            return Err(BackendError::PrefillFailed {
                detail: "prefill handle prompt_digest mismatch".into(),
            });
        }
        let cloned = SnapshotEntry {
            is_prefill: false,
            prompt_digest: base.prompt_digest,
            token_ids: base.token_ids,
            posting: base.posting,
        };
        let token_count = cloned.token_ids.len();
        let (_, state) = store
            .insert(cloned, self.opts.max_snapshots)
            .map_err(CudaError::into_prefill_error)?;
        Ok(StateSnapshot {
            backend: self.identity.name.clone(),
            prompt_digest: handle.prompt_digest,
            token_count,
            state,
        })
    }

    fn decode_slot(
        &self,
        snapshot: &mut StateSnapshot,
        query: &SlotQuery<'_>,
        mode: DecodeMode,
    ) -> std::result::Result<Logits, BackendError> {
        if query.kind != QueryKind::Letters {
            return Err(BackendError::DecodeFailed {
                detail: format!(
                    "slot `{}` asks for the {} head; qd-cuda base weights serve only letter rows",
                    query.slot_name,
                    query.kind.as_str()
                ),
            });
        }
        if snapshot.backend != self.identity.name {
            return Err(BackendError::DecodeFailed {
                detail: format!(
                    "snapshot belongs to backend `{}`, not `{}`",
                    snapshot.backend, self.identity.name
                ),
            });
        }
        let id = decode_snapshot_id(&snapshot.state).map_err(CudaError::into_decode_error)?;
        let answer_ids = self
            .tok
            .answer_ids(query.rows)
            .map_err(CudaError::into_decode_error)?;
        let suffix_ids = self
            .tok
            .encode(query.suffix)
            .map_err(CudaError::into_decode_error)?;

        let prefix_ids = {
            let store = self.snapshots.lock().map_err(|_| BackendError::Poisoned {
                reason: "qd-cuda snapshot lock poisoned".into(),
            })?;
            let entry = store
                .entries
                .get(&id)
                .ok_or_else(|| BackendError::DecodeFailed {
                    detail: format!("unknown snapshot id {id}"),
                })?;
            if entry.is_prefill {
                return Err(BackendError::DecodeFailed {
                    detail: "cannot decode directly from a prefill handle; call snapshot() first"
                        .into(),
                });
            }
            if entry.prompt_digest != snapshot.prompt_digest {
                return Err(BackendError::DecodeFailed {
                    detail: "snapshot prompt_digest mismatch".into(),
                });
            }
            entry.token_ids.clone()
        };

        let mut combined = Vec::with_capacity(prefix_ids.len() + suffix_ids.len());
        combined.extend_from_slice(&prefix_ids);
        combined.extend_from_slice(&suffix_ids);

        let (last_hidden, values) = self
            .forward_last_hidden_and_logits(&combined, &answer_ids)
            .map_err(CudaError::into_decode_error)?;

        if mode == DecodeMode::WriteBack {
            let mut store = self.snapshots.lock().map_err(|_| BackendError::Poisoned {
                reason: "qd-cuda snapshot lock poisoned".into(),
            })?;
            if let Some(entry) = store.entries.get_mut(&id) {
                entry.token_ids = combined;
                entry.posting = last_hidden.clone();
                snapshot.token_count = entry.token_ids.len();
                snapshot.state = encode_state_buffer(id, &entry.token_ids, &entry.posting);
            }
        }

        Ok(Logits {
            kind: QueryKind::Letters,
            values,
            final_hidden_row: Some(last_hidden),
        })
    }

    fn pooled_features(
        &self,
        snapshot: &StateSnapshot,
    ) -> std::result::Result<Vec<f32>, BackendError> {
        let id = decode_snapshot_id(&snapshot.state).map_err(CudaError::into_decode_error)?;
        let store = self.snapshots.lock().map_err(|_| BackendError::Poisoned {
            reason: "qd-cuda snapshot lock poisoned".into(),
        })?;
        let entry = store
            .entries
            .get(&id)
            .ok_or_else(|| BackendError::DecodeFailed {
                detail: format!("unknown snapshot id {id}"),
            })?;
        Ok(entry.posting.clone())
    }
}
