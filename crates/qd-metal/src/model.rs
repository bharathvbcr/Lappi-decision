//! The GPU model: real Qwen3.5-2B weights uploaded once, a prefill that leaves a
//! [`PrefixState`], continuations that read that state without writing it, and answer-row scoring.
//!
//! The layer loop is `tessl/src/bin/bench_qwen35_layers.rs` (commit 3c9b67d) with real weights
//! and state carried in and out:
//!
//! ```text
//! resid = embed(ids)                       host gather of the bf16 table, widened to f32
//! per layer:
//!   xb = rms_norm_bf16(resid, 1 + w_in_norm)
//!   GDN:  proj = xb @ W_in;  qkv = conv1d_silu(proj[:, :conv_dim], conv state)
//!         o = gdn_chunk_forward | gdn_recurrent (qkv, gates(proj), GDN state)
//!         y = gated_rms_norm(o, z(proj), w) -> bf16;  resid += y @ W_out
//!   attn: proj = xb @ W_in
//!         prefill:       attn_qk_norm_rope -> q, K/V cache;   o = flash_attn_rows
//!         continuation:  attn_qk_norm_rope_suffix -> q, suffix K/V;
//!                        o = attn_prefix_rows(q, shared prefix K/V, suffix K/V)
//!         y = o * sigmoid(gate) -> bf16;  resid += y @ W_o
//!   xb = rms_norm_bf16(resid, 1 + w_post_norm)
//!   resid += cast_bf16(silu(xb @ W_gate) * (xb @ W_up)) @ W_down
//! logits = score_answer_rows(resid[slot rows], final norm (w_offset 1), embed[answer ids])
//! ```
//!
//! # The 17-row readout, and the span head's hidden state
//!
//! With a D17 ([`Model::set_answer_delta`], from a release's `d17.safetensors`) the last line reads
//! `embed[answer ids] + D17`: the rows are composed on the host in f32 (a letter's embedding row
//! widened from bf16, plus its D17 row) and scored from an f32 head by the same kernel
//! (`qwen35_score_rows` is generic over the head's dtype and widens bf16 exactly), so a D17 of zero
//! reproduces today's scores bit for bit (`tests/gpu_span.rs`). [`Model::final_hidden`] is the
//! tower's `last_hidden_state` rows for the span head (`crate::span`).
//!
//! # State, and what "read-only" means here
//!
//! A [`PrefixState`] is every layer's carried state after a prefix: the conv history and the
//! recurrent GDN state for the 18 GDN layers, the K/V cache for the 6 attention layers. A
//! continuation ([`Model::run`] with `start = Some(state)`) reads all of it in place and writes
//! none of it: GDN and conv through `StateIn::Snapshot` (tessl never writes a snapshot and refuses
//! one as a `state_out`), attention through `qwen35::attn_prefix_rows`, which reads the prefix
//! K/V as a [`qwen35::SharedPrefix`] and takes each row's own suffix K/V from a separate cache.
//! The snapshot-hash test (`tests/gpu.rs`) checks the device bytes are unchanged.
//!
//! # Many questions, one prefix
//!
//! N questions over one prefix run as N batch rows, and nothing of the prefix is copied: GDN and
//! conv state are read at batch stride 0 (`StateIn::Snapshot`), and the prefix K/V at stride 0
//! (`attn_prefix_rows`, tessl 7095bec). The only copy is [`concat_kv`], and only when a
//! write-back (batch 1) has to materialise the new state's contiguous `prefix ‖ suffix` cache.

use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

use tessl::gemm::cast_f32_to_bf16_into;
use tessl::qwen35::{
    self, AttnShape, AttnTargets, Cols, GdnParams, GdnProjLayout, GdnWorkspace, LmHead, OutCols,
    QkvColumns, StateIn,
};
use tessl::tensor::gpu_copy;
use tessl::{DType, Epilogue, GemmBackend, GpuBuffer, GpuRuntime, Tensor, gemm, gemm_epilogue, nn};

use crate::config::ModelConfig;
use crate::error::{GpuContext, MetalError, Result};
use crate::lora::{GpuLoraPair, LoraTarget, RuntimeLora};
use crate::safetensors::SafeTensorsSet;
use crate::weights::{self, AnswerDelta, HostLayer, HostMixer, TEXT_PREFIX, TensorDigest};

const BACKEND: GemmBackend = GemmBackend::TensorOps;

/// Continuations of at most this many tokens use the token-by-token GDN kernel; longer ones use
/// the chunked kernel. tessl's guidance: prefer the chunked path past a few dozen tokens.
pub const RECURRENT_MAX_SEQ: u32 = 16;

/// Layers prepared on the CPU at once during load (bounds the host copies held at a time).
const LOAD_PARALLEL_LAYERS: usize = 6;

/// The v1 prefix-state record's domain tag.
const DIGEST_V1_TAG: &[u8] = b"qd-metal.prefix-state.v1\0";

/// The digest scratch kept between digests is bounded by a state of this many tokens:
/// `qd-metal-serve`'s default `--max-tokens` (bin/serve.rs), further capped by
/// [`DEFAULT_DIGEST_SCRATCH_CAP_BYTES`] unless overridden via
/// [`Model::set_digest_scratch_cap_bytes`].
pub const DIGEST_SCRATCH_RETAIN_TOKENS: u32 = 16_384;

/// Default explicit byte cap on thread-local `DIGEST_SCRATCH` retention (256 MiB).
/// Any digest over a larger state releases its scratch buffer immediately after hashing so the
/// GPU worker thread does not retain >400 MiB of host RAM indefinitely.
pub const DEFAULT_DIGEST_SCRATCH_CAP_BYTES: usize = 256 << 20;

/// Device bytes of a batch-1 [`PrefixState`] of `tokens` tokens on `cfg`, the
/// [`PrefixState::nbytes`] of such a state: per GDN layer the conv state `[conv_dim, kernel - 1]`
/// and the recurrent state, per attention layer K and V `[tokens, kv_heads, head_dim]`, all f32.
pub fn prefix_state_nbytes(cfg: &ModelConfig, tokens: u32) -> Result<usize> {
    let fixed = if cfg.n_gdn() > 0 {
        let gdn = cfg.gdn_layout()?;
        let conv = gdn.conv_dim() as usize * (cfg.conv_kernel as usize - 1);
        let recurrent = gdn.dims(1, 1).state_elems_per_row();
        cfg.n_gdn().checked_mul(conv + recurrent)
    } else {
        Some(0)
    };
    let per_pos = cfg.kv_heads as usize * cfg.head_dim as usize;
    let elems = fixed
        .zip(
            cfg.n_attention()
                .checked_mul(2 * per_pos)
                .and_then(|n| n.checked_mul(tokens as usize)),
        )
        .and_then(|(fixed, kv)| fixed.checked_add(kv))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            MetalError::Input(format!(
                "a {tokens}-token prefix state overflows usize bytes"
            ))
        })?;
    Ok(elems)
}

/// The most scratch a thread keeps between digests: the state of [`DIGEST_SCRATCH_RETAIN_TOKENS`].
fn digest_scratch_retain_bytes(cfg: &ModelConfig) -> Result<usize> {
    prefix_state_nbytes(cfg, DIGEST_SCRATCH_RETAIN_TOKENS)
}

/// Release `scratch` if it holds more than `keep` bytes of capacity.
fn release_oversized_scratch(scratch: &mut Vec<u8>, keep: usize) {
    if scratch.capacity() > keep {
        *scratch = Vec::new();
    }
}

thread_local! {
    /// The host copy the parallel digest hashes, reused across digests on this thread. A copy is
    /// needed at all because tessl's host lease is exclusive — one live mapping per runtime
    /// (`runtime.rs` `acquire_access`) — and `GpuRuntime` is `!Send`, so the mapped bytes cannot be
    /// handed to hashing threads; owned bytes can. Copying runs at memory bandwidth, a few ms at
    /// 8K, against hundreds of ms of single-threaded SHA-256.
    static DIGEST_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// The v1 record over per-buffer SHA-256s: the domain tag, the token count, then for each buffer
/// in [`PrefixState`]'s fixed order its tag, its byte length and its SHA-256, all hashed once.
fn digest_v1<'a>(
    tokens: u32,
    parts: impl IntoIterator<Item = (&'a str, usize, [u8; 32])>,
) -> [u8; 32] {
    let mut acc = Vec::with_capacity(DIGEST_V1_TAG.len() + 4 + 48 * (8 + 8 + 32));
    acc.extend_from_slice(DIGEST_V1_TAG);
    acc.extend_from_slice(&tokens.to_le_bytes());
    for (tag, len, hash) in parts {
        acc.extend_from_slice(tag.as_bytes());
        acc.extend_from_slice(&(len as u64).to_le_bytes());
        acc.extend_from_slice(&hash);
    }
    qd_runtime::sha256(&acc)
}

struct GdnWeights {
    w_in: Tensor,
    w_out: Tensor,
    conv_w: GpuBuffer,
    a_log: GpuBuffer,
    dt_bias: GpuBuffer,
    norm_w: GpuBuffer,
}

struct AttnWeights {
    w_in: Tensor,
    w_out: Tensor,
    q_norm: GpuBuffer,
    k_norm: GpuBuffer,
}

enum Mixer {
    /// `slot` indexes the GDN entries of a [`PrefixState`].
    Gdn { w: GdnWeights, slot: usize },
    /// `slot` indexes the attention entries of a [`PrefixState`].
    Attn { w: AttnWeights, slot: usize },
}

struct Layer {
    in_norm: GpuBuffer,
    post_norm: GpuBuffer,
    mixer: Mixer,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
}

/// Every layer's carried state after a prefix of `tokens` tokens (batch 1).
pub struct PrefixState {
    tokens: u32,
    /// Per GDN layer: `[conv_dim, kernel - 1]` f32.
    conv: Vec<GpuBuffer>,
    /// Per GDN layer: `[v_heads, 128, v_dim]` f32.
    gdn: Vec<GpuBuffer>,
    /// Per attention layer: `[1, tokens, kv_heads, head_dim]` f32, capacity exactly `tokens`.
    k: Vec<GpuBuffer>,
    v: Vec<GpuBuffer>,
    /// [`digest_scratch_retain_bytes`] of the model that built this state.
    scratch_retain_bytes: usize,
}

impl PrefixState {
    pub fn tokens(&self) -> u32 {
        self.tokens
    }

    /// Device bytes this state holds.
    pub fn nbytes(&self) -> usize {
        self.buffers().map(|(_, b)| b.nbytes()).sum()
    }

    fn buffers(&self) -> impl Iterator<Item = (&'static str, &GpuBuffer)> {
        self.conv
            .iter()
            .map(|b| ("conv", b))
            .chain(self.gdn.iter().map(|b| ("gdn", b)))
            .chain(self.k.iter().map(|b| ("k", b)))
            .chain(self.v.iter().map(|b| ("v", b)))
    }

    /// SHA-256 over the state **as it is in device memory**: the token count, then each
    /// buffer's tag, length and SHA-256, in a fixed order (the v1 record, [`digest_v1`]). Reading
    /// maps the shared buffers, which first waits for every GPU command already encoded. Each
    /// buffer is one ordinary SHA-256, computed in parallel across buffers
    /// ([`qd_runtime::sha256_slices_parallel`]): the bytes a one-thread loop would give, which
    /// the 2026-10-03 A/B rows checked bit for bit before the one-thread loop was deleted.
    pub fn digest(&self) -> Result<[u8; 32]> {
        DIGEST_SCRATCH.with(|cell| {
            let mut scratch = cell.try_borrow_mut().map_err(|_| {
                MetalError::State("the prefix-state digest re-entered itself on one thread".into())
            })?;
            let out = self.digest_parallel(&mut scratch);
            release_oversized_scratch(&mut scratch, self.scratch_retain_bytes);
            out
        })
    }

    /// Copy every buffer into `scratch`, one host mapping at a time (each dropped before the next
    /// is taken: the lease is exclusive), then hash the copies in parallel.
    fn digest_parallel(&self, scratch: &mut Vec<u8>) -> Result<[u8; 32]> {
        scratch.clear();
        scratch.reserve(self.nbytes());
        let mut spans: Vec<(&'static str, std::ops::Range<usize>)> = Vec::new();
        for (tag, b) in self.buffers() {
            let start = scratch.len();
            {
                let bytes = b.try_contents_u8().gpu("map state for hashing")?;
                scratch.extend_from_slice(&bytes);
            }
            spans.push((tag, start..scratch.len()));
        }
        let slices: Vec<&[u8]> = spans.iter().map(|(_, r)| &scratch[r.clone()]).collect();
        let hashes =
            qd_runtime::sha256_slices_parallel(&slices, qd_runtime::SHA256_PARALLEL_MAX_WORKERS);
        Ok(digest_v1(
            self.tokens,
            spans
                .iter()
                .zip(hashes)
                .map(|((tag, r), h)| (*tag, r.len(), h)),
        ))
    }
}

/// Called after every layer with the layer index and the residual stream `[rows, hidden]`.
pub type LayerObserver<'a> = dyn FnMut(usize, &[f32]) -> Result<()> + 'a;

/// A forward pass's residual stream and, when asked for, the state after it.
pub struct RunOutput {
    /// `[batch * seq, hidden]` f32, before the final norm.
    pub resid: Tensor,
    pub batch: u32,
    pub seq: u32,
    pub state: Option<PrefixState>,
}

/// Answer-row scores for each slot row: logits and the log-softmax over the answer set.
#[derive(Debug, Clone, PartialEq)]
pub struct Scores {
    pub n_answers: usize,
    /// `[n_slots, n_answers]`
    pub logits: Vec<f32>,
    /// `[n_slots, n_answers]`
    pub logprobs: Vec<f32>,
}

pub struct Model {
    rt: Arc<GpuRuntime>,
    cfg: ModelConfig,
    gdn: Option<GdnProjLayout>,
    layers: Vec<Layer>,
    final_norm: GpuBuffer,
    /// The checkpoint's final-norm weight `w` (the kernel applies `w_offset + w`), for the span
    /// head's host-side hidden state.
    final_norm_host: Vec<f32>,
    /// `[vocab, hidden]` bf16: the embedding (and, when tied, the LM head).
    embed: Tensor,
    /// `[vocab, hidden]` bf16: untied LM head (`lm_head.weight`), or `None` when tied to `embed`.
    lm_head: Option<Tensor>,
    weight_hash: String,
    embed_digest: [u8; 32],
    /// D17 and the 17 letter ids it is indexed by, when the release carries one.
    readout: Option<Readout>,
    /// The composed `[n, hidden]` f32 head for the last answer set scored, so a request's repeated
    /// decodes do not recompose and re-upload it.
    composed: RefCell<Option<(Vec<u32>, GpuBuffer)>>,
    /// Explicit byte cap on thread-local `DIGEST_SCRATCH` retention for states built by this model.
    digest_scratch_cap_bytes: usize,
    /// Optional runtime LoRA adapter applied in-place during forward passes without mutating base weights.
    lora: Option<RuntimeLora>,
}

/// `embed[answer ids] + D17`: D17's rows are the 17 letters' in `letter_ids` order.
struct Readout {
    delta: AnswerDelta,
    letter_ids: [u32; 17],
}

fn upload_f32(rt: &Arc<GpuRuntime>, data: &[f32], what: &str) -> Result<GpuBuffer> {
    let b = rt.alloc_buffer_hot(data.len().max(1) * 4).gpu(what)?;
    {
        let mut dst = b.try_contents_f32().gpu(what)?;
        dst[..data.len()].copy_from_slice(data);
    }
    Ok(b)
}

fn upload_u32(rt: &Arc<GpuRuntime>, data: &[u32], what: &str) -> Result<GpuBuffer> {
    let b = rt.alloc_buffer(data.len().max(1) * 4).gpu(what)?;
    {
        let mut dst = b.try_contents_u32().gpu(what)?;
        dst[..data.len()].copy_from_slice(data);
    }
    Ok(b)
}

fn upload_bf16(
    rt: &Arc<GpuRuntime>,
    rows: usize,
    cols: usize,
    bits: &[u16],
    what: &str,
) -> Result<Tensor> {
    if bits.len() != rows * cols {
        return Err(MetalError::Weights(format!(
            "{what}: {} elements for [{rows}, {cols}]",
            bits.len()
        )));
    }
    let t = rt.alloc_tensor_bf16_hot(&[rows, cols]).gpu(what)?;
    {
        let mut dst = t.buffer.try_contents_u16().gpu(what)?;
        dst[..bits.len()].copy_from_slice(bits);
    }
    Ok(t)
}

fn scratch_f32(rt: &Arc<GpuRuntime>, elems: usize, what: &str) -> Result<GpuBuffer> {
    rt.alloc_buffer(elems.max(1) * 4).gpu(what)
}

/// State buffers outlive the call: hot, so they stay resident rather than being recycled.
fn state_f32(rt: &Arc<GpuRuntime>, elems: usize, what: &str) -> Result<GpuBuffer> {
    rt.alloc_buffer_hot(elems.max(1) * 4).gpu(what)
}

fn to_u32(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| MetalError::Input(format!("{what} = {v} exceeds u32")))
}

fn residual_add() -> Epilogue<'static> {
    Epilogue {
        beta: 1.0,
        ..Epilogue::default()
    }
}

/// Accumulate `(scale) * (input @ pair.a_t) @ pair.b_t` into `dst` without mutating base weights.
#[allow(clippy::too_many_arguments)]
fn apply_lora_pair(
    input: &Tensor,
    pair: &GpuLoraPair,
    dst: &Tensor,
    scale: f32,
    tmp_f32: &Tensor,
    tmp_bf16: &Tensor,
    what: &str,
) -> Result<()> {
    gemm(input, &pair.a_t, tmp_f32, BACKEND).gpu(what)?;
    cast_f32_to_bf16_into(tmp_f32, tmp_bf16).gpu(what)?;
    gemm_epilogue(
        tmp_bf16,
        &pair.b_t,
        dst,
        BACKEND,
        Epilogue {
            alpha: scale,
            beta: 1.0,
            ..Epilogue::default()
        },
    )
    .gpu(what)?;
    Ok(())
}

/// Attention of a continuation's queries over a shared prefix plus each row's own suffix.
///
/// Every continuation goes through here. One query per row (`tq == 1`) takes tessl's split-KV
/// `qwen35::attn_prefix_decode` (72eb526; bit-identical to `nn::flash_attn_decode` over a copied
/// prefix, its `o` is `[batch, heads, 256]`, the same bytes as `[batch, 1, heads, 256]`); more
/// takes `attn_prefix_rows`, whose one simdgroup per (row, head) walks all `P + S` keys and is
/// the wrong shape for a single query.
///
/// The live suffix length is one device u32 for the whole batch, so every row of a call has
/// the same suffix length. [`Model::run`] guarantees it: it takes `batch` rows of one `seq`, so
/// questions of different lengths are grouped by length by the caller, never padded.
#[allow(clippy::too_many_arguments)]
fn prefix_attention(
    rt: &Arc<GpuRuntime>,
    q: &GpuBuffer,
    prefix: qwen35::SharedPrefix<'_>,
    suffix_k: &GpuBuffer,
    suffix_v: &GpuBuffer,
    suffix_len: &GpuBuffer,
    q_pos: &GpuBuffer,
    o: &GpuBuffer,
    dims: nn::AttnDims,
) -> Result<()> {
    if dims.tq == 1 {
        // tessl (b295441) made the split-KV partial-pass scratch caller-owned. One query per row
        // means a one-token suffix, so the key capacity is the prefix plus that one token (a
        // larger suffix buffer is refused by tessl's own scratch check, not run). Allocated per
        // call, as tessl did internally before it took the argument.
        let scratch =
            nn::DecodeScratch::new(rt, dims.batch, dims.heads, prefix.len as usize + 1, 256)
                .gpu("attn_prefix_decode scratch")?;
        qwen35::attn_prefix_decode(
            rt, q, prefix, suffix_k, suffix_v, suffix_len, q_pos, o, &scratch, dims, false,
        )
        .gpu("attn_prefix_decode")
    } else {
        qwen35::attn_prefix_rows(
            rt, q, prefix, suffix_k, suffix_v, suffix_len, q_pos, o, dims, false,
        )
        .gpu("attn_prefix_rows")
    }
}

/// `prefix ‖ suffix` as one contiguous batch-1 cache of `p + s` positions: the attention state a
/// write-back leaves. The only K/V copy on the continuation path.
fn concat_kv(
    rt: &Arc<GpuRuntime>,
    prefix: &GpuBuffer,
    p: usize,
    suffix: &GpuBuffer,
    s: usize,
    per_pos: usize,
) -> Result<GpuBuffer> {
    let out = state_f32(rt, (p + s) * per_pos, "write-back kv")?;
    for (src, off, n) in [(prefix, 0, p), (suffix, p, s)] {
        if n == 0 {
            continue;
        }
        let from = Tensor::from_buffer(rt, src.clone(), &[n * per_pos], DType::F32, 0)
            .gpu("write-back kv source")?;
        let to = Tensor::from_buffer(
            rt,
            out.clone(),
            &[n * per_pos],
            DType::F32,
            off * per_pos * 4,
        )
        .gpu("write-back kv destination")?;
        gpu_copy(&from, &to).gpu("write-back kv copy")?;
    }
    Ok(out)
}

/// Every intermediate of one pass, sized for `rows = batch * seq`.
struct Acts {
    rows: usize,
    resid: Tensor,
    xb: Tensor,
    g_proj: Option<Tensor>,
    g_qkv: Option<GpuBuffer>,
    g_o: Option<GpuBuffer>,
    g_y: Option<Tensor>,
    g_ws: Option<GdnWorkspace>,
    a_proj: Tensor,
    a_q: GpuBuffer,
    a_o: GpuBuffer,
    a_y: Tensor,
    /// `[seq]`: the live K/V length. A prefill has no prefix, so it is `flash_attn_rows`' `tkv`;
    /// a continuation's is its suffix length, as `attn_prefix_rows` takes it.
    kv_len: GpuBuffer,
    q_pos: GpuBuffer,
    kv_pos: GpuBuffer,
    m_gate: Tensor,
    m_up: Tensor,
    m_mid: Tensor,
    m_midb: Tensor,
}

impl Model {
    /// Load the text tower from `snapshot` onto `rt`. `rt` must have TensorOps (bf16 GEMM).
    pub fn load(rt: &Arc<GpuRuntime>, snapshot: &Path) -> Result<Self> {
        if !rt.has_tensorops() {
            return Err(MetalError::Gpu(
                "bf16 GEMMs need the TensorOps backend, which this device lacks".into(),
            ));
        }
        let cfg = ModelConfig::load(snapshot)?;
        let st =
            SafeTensorsSet::open_snapshot(snapshot, |name| weights::is_text_tensor(&cfg, name))?;
        weights::check_text_tensor_set(&st, &cfg)?;
        let (h, v) = (cfg.hidden, cfg.vocab);

        let embed_name = format!("{}embed_tokens.weight", cfg.tower_prefix);
        st.expect(&embed_name, &[v, h], &[crate::safetensors::Dtype::Bf16])?;
        let embed = rt.alloc_tensor_bf16_hot(&[v, h]).gpu("embed")?;
        let embed_digest = {
            let mut dst = embed.buffer.try_contents_u8().gpu("embed")?;
            let n = v * h * 2;
            st.read_into(&embed_name, &mut dst[..n])?;
            qd_runtime::sha256(&dst[..n])
        };
        let mut digests: Vec<TensorDigest> = vec![(embed_name, embed_digest)];

        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            let head_name = qd_export::layout::LM_HEAD_TENSOR.to_string();
            st.expect(&head_name, &[v, h], &[crate::safetensors::Dtype::Bf16])?;
            let head = rt.alloc_tensor_bf16_hot(&[v, h]).gpu("lm_head")?;
            let head_digest = {
                let mut dst = head.buffer.try_contents_u8().gpu("lm_head")?;
                let n = v * h * 2;
                st.read_into(&head_name, &mut dst[..n])?;
                qd_runtime::sha256(&dst[..n])
            };
            digests.push((head_name, head_digest));
            Some(head)
        };

        let norm_name = format!("{}norm.weight", cfg.tower_prefix);
        let final_norm_host = {
            let info = st
                .expect(
                    &norm_name,
                    &[h],
                    &[
                        crate::safetensors::Dtype::Bf16,
                        crate::safetensors::Dtype::F32,
                    ],
                )?
                .clone();
            let mut bytes = vec![0u8; info.nbytes()];
            st.read_into(&norm_name, &mut bytes)?;
            digests.push((norm_name, qd_runtime::sha256(&bytes)));
            crate::safetensors::widen(info.dtype, &bytes)
        };
        let final_norm = upload_f32(rt, &final_norm_host, "final norm")?;

        let gdn = if cfg.n_gdn() > 0 {
            Some(cfg.gdn_layout()?)
        } else {
            None
        };
        let attn_width = cfg.attn_proj_width() as usize;
        let mut layers = Vec::with_capacity(cfg.n_layers());
        let (mut n_gdn, mut n_attn) = (0usize, 0usize);
        let indices: Vec<usize> = (0..cfg.n_layers()).collect();
        for chunk in indices.chunks(LOAD_PARALLEL_LAYERS) {
            let prepared: Vec<Result<HostLayer>> = std::thread::scope(|s| {
                let handles: Vec<_> = chunk
                    .iter()
                    .map(|&i| {
                        let (st, cfg) = (&st, &cfg);
                        s.spawn(move || weights::prepare_layer(st, cfg, i))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|hd| {
                        hd.join().unwrap_or_else(|_| {
                            Err(MetalError::Weights(
                                "a layer-preparation thread panicked".into(),
                            ))
                        })
                    })
                    .collect()
            });
            for host in prepared {
                let host = host?;
                digests.extend(host.digests.iter().cloned());
                let tag = |n: &str| format!("layer {} {n}", host.index);
                let mixer = match &host.mixer {
                    HostMixer::Gdn {
                        w_in,
                        w_out,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                    } => {
                        let gdn = gdn.as_ref().ok_or_else(|| {
                            MetalError::Config("GDN layer present without GDN layout".into())
                        })?;
                        let m = Mixer::Gdn {
                            w: GdnWeights {
                                w_in: upload_bf16(
                                    rt,
                                    h,
                                    gdn.width() as usize,
                                    w_in,
                                    &tag("gdn w_in"),
                                )?,
                                w_out: upload_bf16(
                                    rt,
                                    gdn.value_dim() as usize,
                                    h,
                                    w_out,
                                    &tag("gdn w_out"),
                                )?,
                                conv_w: upload_f32(rt, conv_w, &tag("conv"))?,
                                a_log: upload_f32(rt, a_log, &tag("A_log"))?,
                                dt_bias: upload_f32(rt, dt_bias, &tag("dt_bias"))?,
                                norm_w: upload_f32(rt, norm_w, &tag("gated norm"))?,
                            },
                            slot: n_gdn,
                        };
                        n_gdn += 1;
                        m
                    }
                    HostMixer::Attn {
                        w_in,
                        w_out,
                        q_norm,
                        k_norm,
                    } => {
                        let m = Mixer::Attn {
                            w: AttnWeights {
                                w_in: upload_bf16(rt, h, attn_width, w_in, &tag("attn w_in"))?,
                                w_out: upload_bf16(
                                    rt,
                                    (cfg.q_heads * cfg.head_dim) as usize,
                                    h,
                                    w_out,
                                    &tag("attn w_out"),
                                )?,
                                q_norm: upload_f32(rt, q_norm, &tag("q_norm"))?,
                                k_norm: upload_f32(rt, k_norm, &tag("k_norm"))?,
                            },
                            slot: n_attn,
                        };
                        n_attn += 1;
                        m
                    }
                };
                layers.push(Layer {
                    in_norm: upload_f32(rt, &host.in_norm, &tag("input norm"))?,
                    post_norm: upload_f32(rt, &host.post_norm, &tag("post norm"))?,
                    mixer,
                    w_gate: upload_bf16(rt, h, cfg.intermediate, &host.w_gate, &tag("gate"))?,
                    w_up: upload_bf16(rt, h, cfg.intermediate, &host.w_up, &tag("up"))?,
                    w_down: upload_bf16(rt, cfg.intermediate, h, &host.w_down, &tag("down"))?,
                });
            }
        }
        rt.synchronize().gpu("weight upload")?;
        let weight_hash = weights::weight_hash(&mut digests);
        let digest_scratch_cap_bytes =
            digest_scratch_retain_bytes(&cfg)?.min(DEFAULT_DIGEST_SCRATCH_CAP_BYTES);
        Ok(Self {
            rt: Arc::clone(rt),
            cfg,
            gdn,
            layers,
            final_norm,
            final_norm_host,
            embed,
            lm_head,
            weight_hash,
            embed_digest,
            readout: None,
            composed: RefCell::new(None),
            digest_scratch_cap_bytes,
            lora: None,
        })
    }

    /// Override the explicit byte cap on thread-local `DIGEST_SCRATCH` retention.
    pub fn set_digest_scratch_cap_bytes(&mut self, cap_bytes: usize) {
        self.digest_scratch_cap_bytes = cap_bytes;
    }

    /// The configured byte cap on thread-local `DIGEST_SCRATCH` retention.
    pub fn digest_scratch_cap_bytes(&self) -> usize {
        self.digest_scratch_cap_bytes
    }

    /// Attach a validated runtime LoRA adapter without mutating any base weights.
    pub fn set_lora(&mut self, lora: RuntimeLora) -> Result<()> {
        if lora.layers.len() != self.layers.len() {
            return Err(MetalError::Weights(format!(
                "LoRA adapter has {} layers, but model has {}",
                lora.layers.len(),
                self.layers.len()
            )));
        }
        self.lora = Some(lora);
        Ok(())
    }

    /// Detach any active runtime LoRA adapter, restoring base-model-only forward passes.
    pub fn clear_lora(&mut self) {
        self.lora = None;
    }

    /// SHA-256 of the attached runtime LoRA adapter file, if any.
    pub fn lora_adapter_digest(&self) -> Option<[u8; 32]> {
        self.lora.as_ref().map(|l| l.adapter_sha256)
    }

    /// Serve the answer rows as `embed[answer ids] + D17`. `letter_ids` are the 17 answer letters'
    /// token ids, `A`..`P` then noul, in D17's row order; a later [`Model::score`] over any other
    /// id is refused (D17 has no row for it).
    pub fn set_answer_delta(&mut self, delta: AnswerDelta, letter_ids: [u32; 17]) -> Result<()> {
        if delta.hidden() != self.cfg.hidden {
            return Err(MetalError::Weights(format!(
                "D17 is {} wide, the tower is {}",
                delta.hidden(),
                self.cfg.hidden
            )));
        }
        if let Some(bad) = letter_ids.iter().find(|&&id| id as usize >= self.cfg.vocab) {
            return Err(MetalError::Input(format!(
                "letter id {bad} is outside the vocabulary"
            )));
        }
        self.readout = Some(Readout { delta, letter_ids });
        *self.composed.borrow_mut() = None;
        Ok(())
    }

    /// Whether the answer rows carry a D17.
    pub fn has_answer_delta(&self) -> bool {
        self.readout.is_some()
    }

    /// SHA-256 of the D17 file the answer rows carry, if any.
    pub fn answer_delta_digest(&self) -> Option<[u8; 32]> {
        self.readout.as_ref().map(|r| r.delta.file_sha256())
    }

    /// The tower's `last_hidden_state` at `rows` of `out`, row-major `[rows.len(), hidden]` f32: the
    /// residual stream after the last layer, through the final norm, rounded to bf16 (what a bf16
    /// tower emits and what the span head was trained on). Waits for the GPU.
    pub fn final_hidden(&self, out: &RunOutput, rows: &[u32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let total = out.batch.checked_mul(out.seq).ok_or_else(|| {
            MetalError::Input(format!("{} x {} rows overflow u32", out.batch, out.seq))
        })?;
        if let Some(bad) = rows.iter().find(|&&r| r >= total) {
            return Err(MetalError::Input(format!(
                "hidden row {bad} is outside the {total} rows run"
            )));
        }
        let resid = out
            .resid
            .buffer
            .try_contents_f32()
            .gpu("map the residual stream")?;
        let mut hidden = Vec::with_capacity(rows.len() * h);
        for &r in rows {
            let at = r as usize * h;
            hidden.extend(crate::span::final_hidden_row_with_offset(
                &resid[at..at + h],
                &self.final_norm_host,
                self.cfg.rms_norm_w_offset(),
                self.cfg.rms_eps,
            ));
        }
        Ok(hidden)
    }

    /// The pre-norm residual rows, for the convention test only: what a head that read the stream
    /// before the final norm would have been fed.
    pub fn residual_rows(&self, out: &RunOutput, rows: &[u32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let total = out.batch.checked_mul(out.seq).unwrap_or(0);
        if let Some(bad) = rows.iter().find(|&&r| r >= total) {
            return Err(MetalError::Input(format!(
                "residual row {bad} is outside the {total} rows run"
            )));
        }
        let resid = out
            .resid
            .buffer
            .try_contents_f32()
            .gpu("map the residual stream")?;
        Ok(rows
            .iter()
            .flat_map(|&r| resid[r as usize * h..(r as usize + 1) * h].to_vec())
            .collect())
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn runtime(&self) -> &Arc<GpuRuntime> {
        &self.rt
    }

    /// SHA-256 over every tensor this model read (name + bytes digest), hex.
    pub fn weight_hash(&self) -> &str {
        &self.weight_hash
    }

    /// SHA-256 of the tied embedding / LM head bytes.
    pub fn embed_digest(&self) -> [u8; 32] {
        self.embed_digest
    }

    /// Gather the bf16 embedding rows of `ids` into `resid` as f32, on the host: the first write
    /// of every [`Model::run`], whose caller checked `ids` against the vocabulary. Mapping the
    /// table and the residual commits and waits for every GPU command already encoded. A one-
    /// dispatch GPU gather (`tessl::qwen35::embed_rows`) gave the same bits and measured no faster
    /// (ledger mac-qd-metal-2026-10-02, total min 409.7 vs 410.5 ms at T=512, 4,275.7 vs 4,281.1
    /// at T=8192), so it was deleted.
    fn embed_rows(&self, ids: &[u32], resid: &Tensor) -> Result<()> {
        let h = self.cfg.hidden;
        let mut rows = vec![0f32; ids.len() * h];
        {
            let table = self.embed.buffer.try_contents_u16().gpu("map embedding")?;
            for (i, &id) in ids.iter().enumerate() {
                let id = id as usize;
                let src = &table[id * h..(id + 1) * h];
                for (d, &s) in rows[i * h..(i + 1) * h].iter_mut().zip(src) {
                    *d = tessl::tensor::bf16_bits_to_f32(s);
                }
            }
        }
        let mut dst = resid.buffer.try_contents_f32().gpu("map residual")?;
        dst[..rows.len()].copy_from_slice(&rows);
        Ok(())
    }

    fn acts(&self, batch: u32, seq: u32, prefix: u32, chunked: bool) -> Result<Acts> {
        let rt = &self.rt;
        let rows = (batch as usize) * (seq as usize);
        let (h, inter) = (self.cfg.hidden, self.cfg.intermediate);
        let qd = (self.cfg.q_heads * self.cfg.head_dim) as usize;
        // Every position of prefix + continuation must fit the kernels' u32 indexing.
        prefix.checked_add(seq).ok_or_else(|| {
            MetalError::Input("prefix + continuation exceeds u32 positions".into())
        })?;
        // The MLP's element count is passed to the kernels as u32; refuse it here, before any
        // allocation or dispatch, rather than in the layer loop after earlier layers are encoded.
        // Saturating: a product past usize is past u32 too, and `to_u32` names it.
        to_u32(rows.saturating_mul(inter), "mlp elements")?;
        let (g_proj, g_qkv, g_o, g_y, g_ws) = if let Some(gdn) = &self.gdn {
            let vd = gdn.value_dim() as usize;
            let gp = rt
                .alloc_tensor_f32(&[rows, gdn.width() as usize])
                .gpu("gdn proj")?;
            if gp.byte_offset() != 0 {
                return Err(MetalError::Gpu(
                    "the qwen35 kernels and the embedding gather address the projections and the \
                     residual from their buffer's start"
                        .into(),
                ));
            }
            let ws = if chunked {
                Some(GdnWorkspace::new(rt, &gdn.dims(batch, seq)).gpu("gdn workspace")?)
            } else {
                None
            };
            (
                Some(gp),
                Some(scratch_f32(rt, rows * gdn.conv_dim() as usize, "gdn qkv")?),
                Some(scratch_f32(rt, rows * vd, "gdn out")?),
                Some(rt.alloc_tensor_bf16(&[rows, vd]).gpu("gdn y")?),
                ws,
            )
        } else {
            (None, None, None, None, None)
        };
        let a_proj = rt
            .alloc_tensor_f32(&[rows, self.cfg.attn_proj_width() as usize])
            .gpu("attn proj")?;
        let resid = rt.alloc_tensor_f32(&[rows, h]).gpu("resid")?;
        for t in [&a_proj, &resid] {
            if t.byte_offset() != 0 {
                return Err(MetalError::Gpu(
                    "the qwen35 kernels and the embedding gather address the projections and the \
                     residual from their buffer's start"
                        .into(),
                ));
            }
        }
        Ok(Acts {
            rows,
            resid,
            xb: rt.alloc_tensor_bf16(&[rows, h]).gpu("xb")?,
            g_proj,
            g_qkv,
            g_o,
            g_y,
            g_ws,
            a_proj,
            a_q: scratch_f32(rt, rows * qd, "attn q")?,
            a_o: scratch_f32(rt, rows * qd, "attn out")?,
            a_y: rt.alloc_tensor_bf16(&[rows, qd]).gpu("attn y")?,
            kv_len: upload_u32(rt, &[seq], "kv len")?,
            q_pos: upload_u32(rt, &[prefix], "q pos")?,
            kv_pos: upload_u32(rt, &[0], "kv pos")?,
            m_gate: rt.alloc_tensor_f32(&[rows, inter]).gpu("mlp gate")?,
            m_up: rt.alloc_tensor_f32(&[rows, inter]).gpu("mlp up")?,
            m_mid: rt.alloc_tensor_f32(&[rows, inter]).gpu("mlp mid")?,
            m_midb: rt.alloc_tensor_bf16(&[rows, inter]).gpu("mlp mid bf16")?,
        })
    }

    /// One forward pass over `batch` rows of `seq` tokens (`ids` row-major, `batch * seq`).
    ///
    /// * `start = None` is a prefill from nothing; `Some(state)` continues every row from that
    ///   state, which is read and never written.
    /// * `keep_state` (batch 1 only) returns the state after this pass: for a prefill, the
    ///   prefix state; for a continuation, the state after prefix + these tokens.
    /// * `observe`, when given, is called after every layer with the residual stream
    ///   (`[batch * seq, hidden]`). It synchronizes per layer, so it is for parity only.
    pub fn run(
        &self,
        ids: &[u32],
        batch: u32,
        seq: u32,
        start: Option<&PrefixState>,
        keep_state: bool,
        mut observe: Option<&mut LayerObserver<'_>>,
    ) -> Result<RunOutput> {
        let rt = &self.rt;
        let cfg = &self.cfg;
        if batch == 0 || seq == 0 {
            return Err(MetalError::Input(format!(
                "batch {batch} x seq {seq} is empty"
            )));
        }
        let rows = (batch as usize)
            .checked_mul(seq as usize)
            .ok_or_else(|| MetalError::Input("batch x seq overflows".into()))?;
        if ids.len() != rows {
            return Err(MetalError::Input(format!(
                "{} ids for batch {batch} x seq {seq}",
                ids.len()
            )));
        }
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= cfg.vocab) {
            return Err(MetalError::Input(format!(
                "token id {bad} is outside the {}-row vocabulary",
                cfg.vocab
            )));
        }
        if keep_state && batch != 1 {
            return Err(MetalError::Input("keep_state is for batch 1".into()));
        }
        if let Some(s) = start
            && (s.conv.len() != cfg.n_gdn() || s.k.len() != cfg.n_attention())
        {
            return Err(MetalError::State(
                "prefix state does not match this model's layers".into(),
            ));
        }
        let prefix = start.map_or(0, |s| s.tokens);
        let recurrent = start.is_some() && seq <= RECURRENT_MAX_SEQ;
        let a = self.acts(batch, seq, prefix, !recurrent)?;
        self.embed_rows(ids, &a.resid)?;

        let lora_scratch = match &self.lora {
            Some(lora) => Some((
                rt.alloc_tensor_f32(&[rows, lora.rank])
                    .gpu("lora tmp f32")?,
                rt.alloc_tensor_bf16(&[rows, lora.rank])
                    .gpu("lora tmp bf16")?,
            )),
            None => None,
        };

        let (h, eps) = (cfg.hidden, cfg.rms_eps);
        let rows_u = to_u32(rows, "rows")?;
        let hidden_u = to_u32(h, "hidden")?;
        let kw = cfg.conv_kernel;
        let qd = cfg.q_heads * cfg.head_dim;
        let per_pos = (cfg.kv_heads * cfg.head_dim) as usize;

        let mut state_conv = Vec::new();
        let mut state_gdn = Vec::new();
        let mut state_k = Vec::new();
        let mut state_v = Vec::new();

        for (li, layer) in self.layers.iter().enumerate() {
            nn::rms_norm_bf16(
                rt,
                &a.resid.buffer,
                &layer.in_norm,
                &a.xb.buffer,
                rows_u,
                hidden_u,
                eps,
            )
            .gpu("input norm")?;
            match &layer.mixer {
                Mixer::Gdn { w, slot } => {
                    let gdn = self.gdn.as_ref().ok_or_else(|| {
                        MetalError::State("GDN layer present without GDN layout".into())
                    })?;
                    let conv_dim = gdn.conv_dim();
                    let vd = gdn.value_dim();
                    let g_proj_t = a.g_proj.as_ref().ok_or_else(|| {
                        MetalError::State("GDN layer present without GDN projection buffer".into())
                    })?;
                    let g_qkv = a.g_qkv.as_ref().ok_or_else(|| {
                        MetalError::State("GDN layer present without GDN qkv buffer".into())
                    })?;
                    let g_o = a.g_o.as_ref().ok_or_else(|| {
                        MetalError::State("GDN layer present without GDN out buffer".into())
                    })?;
                    let g_y = a.g_y.as_ref().ok_or_else(|| {
                        MetalError::State("GDN layer present without GDN y buffer".into())
                    })?;
                    let proj = &g_proj_t.buffer;
                    qwen35::fused_projection(&a.xb, &w.w_in, g_proj_t, BACKEND)
                        .gpu("gdn in-proj")?;
                    if let (Some(lora), Some((tmp_f32, tmp_bf16))) = (&self.lora, &lora_scratch) {
                        for target in [LoraTarget::GdnInQkv, LoraTarget::GdnInZ] {
                            if let Some(pair) = lora.layers[li].get(&target) {
                                apply_lora_pair(
                                    &a.xb,
                                    pair,
                                    &a.g_proj,
                                    lora.scale,
                                    tmp_f32,
                                    tmp_bf16,
                                    target.suffix(),
                                )?;
                            }
                        }
                    }
                    let conv_in = match start {
                        Some(s) => StateIn::Snapshot(&s.conv[*slot]),
                        None => StateIn::Zero,
                    };
                    let conv_out = if keep_state {
                        Some(state_f32(
                            rt,
                            batch as usize * conv_dim as usize * (kw as usize - 1),
                            "conv state",
                        )?)
                    } else {
                        None
                    };
                    qwen35::conv1d_silu(
                        rt,
                        Cols::dense(proj, gdn.width()),
                        &w.conv_w,
                        kw,
                        conv_in,
                        g_qkv,
                        conv_out.as_ref(),
                        batch,
                        seq,
                        conv_dim,
                    )
                    .gpu("conv1d_silu")?;
                    let dims = gdn.dims(batch, seq);
                    let gdn_in = match start {
                        Some(s) => StateIn::Snapshot(&s.gdn[*slot]),
                        None => StateIn::Zero,
                    };
                    let gdn_out = if keep_state {
                        Some(state_f32(
                            rt,
                            batch as usize * dims.state_elems_per_row(),
                            "gdn state",
                        )?)
                    } else {
                        None
                    };
                    let params = GdnParams {
                        a_log: &w.a_log,
                        dt_bias: &w.dt_bias,
                    };
                    match &a.g_ws {
                        Some(ws) => qwen35::gdn_chunk_forward(
                            rt,
                            &dims,
                            &gdn.conv_qkv(g_qkv),
                            &gdn.gates(proj),
                            &params,
                            gdn_in,
                            ws,
                            Cols::dense(g_o, vd),
                            gdn_out.as_ref(),
                        )
                        .gpu("gdn_chunk_forward")?,
                        None => qwen35::gdn_recurrent(
                            rt,
                            &dims,
                            &gdn.conv_qkv(g_qkv),
                            &gdn.gates(proj),
                            &params,
                            gdn_in,
                            Cols::dense(g_o, vd),
                            gdn_out.as_ref(),
                        )
                        .gpu("gdn_recurrent")?,
                    }
                    qwen35::gated_rms_norm(
                        rt,
                        Cols::dense(g_o, vd),
                        gdn.z(proj),
                        &w.norm_w,
                        OutCols {
                            cols: Cols::dense(&g_y.buffer, vd),
                            dtype: DType::BF16,
                        },
                        rows_u,
                        cfg.gdn_v_heads,
                        cfg.gdn_v_dim,
                        eps,
                    )
                    .gpu("gated_rms_norm")?;
                    qwen35::project_residual(g_y, &w.w_out, &a.resid, BACKEND)
                        .gpu("gdn out-proj")?;
                    if let (Some(lora), Some((tmp_f32, tmp_bf16))) = (&self.lora, &lora_scratch)
                        && let Some(pair) = lora.layers[li].get(&LoraTarget::GdnOut)
                    {
                        apply_lora_pair(
                            &a.g_y,
                            pair,
                            &a.resid,
                            lora.scale,
                            tmp_f32,
                            tmp_bf16,
                            LoraTarget::GdnOut.suffix(),
                        )?;
                    }
                    if let (Some(c), Some(g)) = (conv_out, gdn_out) {
                        state_conv.push(c);
                        state_gdn.push(g);
                    }
                }
                Mixer::Attn { w, slot } => {
                    let pc = Cols::dense(&a.a_proj.buffer, cfg.attn_proj_width());
                    qwen35::fused_projection(&a.xb, &w.w_in, &a.a_proj, BACKEND)
                        .gpu("attn in-proj")?;
                    if let (Some(lora), Some((tmp_f32, tmp_bf16))) = (&self.lora, &lora_scratch) {
                        for target in [LoraTarget::AttnQ, LoraTarget::AttnK, LoraTarget::AttnV] {
                            if let Some(pair) = lora.layers[li].get(&target) {
                                apply_lora_pair(
                                    &a.xb,
                                    pair,
                                    &a.a_proj,
                                    lora.scale,
                                    tmp_f32,
                                    tmp_bf16,
                                    target.suffix(),
                                )?;
                            }
                        }
                    }
                    let shape = AttnShape {
                        batch,
                        seq,
                        q_heads: cfg.q_heads,
                        kv_heads: cfg.kv_heads,
                        head_dim: cfg.head_dim,
                        rotary_dim: cfg.rotary_dim,
                    };
                    let dims = nn::AttnDims {
                        batch,
                        tq: seq,
                        heads: cfg.q_heads,
                        heads_kv: cfg.kv_heads,
                        window: 0,
                        scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                    };
                    if cfg.attn_output_gate {
                        // Qwen3.5 gated attention path (head_dim == 256, zero-copy shared prefix).
                        let own = batch as usize * seq as usize * per_pos;
                        let alloc = if keep_state && start.is_none() {
                            state_f32
                        } else {
                            scratch_f32
                        };
                        let (kc, vc) = (alloc(rt, own, "k cache")?, alloc(rt, own, "v cache")?);
                        let targets = AttnTargets {
                            q_out: &a.a_q,
                            k_cache: &kc,
                            v_cache: &vc,
                        };
                        match start {
                            None => {
                                qwen35::attn_qk_norm_rope(
                                    rt,
                                    &shape,
                                    pc,
                                    &w.q_norm,
                                    &w.k_norm,
                                    &targets,
                                    0,
                                    cfg.rope_theta,
                                    eps,
                                )
                                .gpu("attn_qk_norm_rope")?;
                                nn::flash_attn_rows(
                                    rt,
                                    &a.a_q,
                                    &kc,
                                    &vc,
                                    &a.a_o,
                                    &a.kv_len,
                                    &a.q_pos,
                                    &a.kv_pos,
                                    dims,
                                    cfg.head_dim,
                                    false,
                                )
                                .gpu("flash_attn_rows")?;
                            }
                            Some(s) => {
                                qwen35::attn_qk_norm_rope_suffix(
                                    rt,
                                    &shape,
                                    pc,
                                    &w.q_norm,
                                    &w.k_norm,
                                    &targets,
                                    prefix,
                                    0,
                                    cfg.rope_theta,
                                    eps,
                                )
                                .gpu("attn_qk_norm_rope_suffix")?;
                                prefix_attention(
                                    rt,
                                    &a.a_q,
                                    qwen35::SharedPrefix {
                                        k: &s.k[*slot],
                                        v: &s.v[*slot],
                                        len: prefix,
                                    },
                                    &kc,
                                    &vc,
                                    &a.kv_len,
                                    &a.q_pos,
                                    &a.a_o,
                                    dims,
                                )?;
                            }
                        }
                        qwen35::attn_output_gate(
                            rt,
                            &a.a_o,
                            pc,
                            OutCols {
                                cols: Cols::dense(&a.a_y.buffer, qd),
                                dtype: DType::BF16,
                            },
                            rows_u,
                            cfg.q_heads,
                            cfg.head_dim,
                        )
                        .gpu("attn_output_gate")?;
                        gemm_epilogue(&a.a_y, &w.w_out, &a.resid, BACKEND, residual_add())
                            .gpu("attn o-proj")?;
                        if let (Some(lora), Some((tmp_f32, tmp_bf16))) = (&self.lora, &lora_scratch)
                            && let Some(pair) = lora.layers[li].get(&LoraTarget::AttnO)
                        {
                            apply_lora_pair(
                                &a.a_y,
                                pair,
                                &a.resid,
                                lora.scale,
                                tmp_f32,
                                tmp_bf16,
                                LoraTarget::AttnO.suffix(),
                            )?;
                        }
                        if keep_state {
                            let (k, v) = match start {
                                None => (kc, vc),
                                Some(s) => (
                                    concat_kv(
                                        rt,
                                        &s.k[*slot],
                                        prefix as usize,
                                        &kc,
                                        seq as usize,
                                        per_pos,
                                    )?,
                                    concat_kv(
                                        rt,
                                        &s.v[*slot],
                                        prefix as usize,
                                        &vc,
                                        seq as usize,
                                        per_pos,
                                    )?,
                                ),
                            };
                            state_k.push(k);
                            state_v.push(v);
                        }
                    } else {
                        // Qwen3 dense ungated attention path (per-head QK-Norm before RoPE,
                        // standard RMSNorm weight_bias = 0.0, head_dim 128 or 256).
                        let kv_dim = cfg.kv_heads * cfg.head_dim;
                        let cols = QkvColumns {
                            q_head_stride: cfg.head_dim,
                            k_col: qd,
                            v_col: qd + kv_dim,
                            v_norm: false,
                        };
                        let total_len = prefix + seq;
                        let total_elems = batch as usize * total_len as usize * per_pos;
                        let alloc = if keep_state { state_f32 } else { scratch_f32 };
                        let (kc, vc) = (
                            alloc(rt, total_elems, "k cache")?,
                            alloc(rt, total_elems, "v cache")?,
                        );
                        if let Some(s) = start
                            && prefix > 0
                        {
                            let prefix_elems = prefix as usize * per_pos;
                            let row_stride_bytes = total_len as usize * per_pos * 4;
                            let src_k = Tensor::from_buffer(
                                rt,
                                s.k[*slot].clone(),
                                &[prefix_elems],
                                DType::F32,
                                0,
                            )
                            .gpu("prefix k source")?;
                            let src_v = Tensor::from_buffer(
                                rt,
                                s.v[*slot].clone(),
                                &[prefix_elems],
                                DType::F32,
                                0,
                            )
                            .gpu("prefix v source")?;
                            for b in 0..batch as usize {
                                let dst_k = Tensor::from_buffer(
                                    rt,
                                    kc.clone(),
                                    &[prefix_elems],
                                    DType::F32,
                                    b * row_stride_bytes,
                                )
                                .gpu("prefix k dest")?;
                                let dst_v = Tensor::from_buffer(
                                    rt,
                                    vc.clone(),
                                    &[prefix_elems],
                                    DType::F32,
                                    b * row_stride_bytes,
                                )
                                .gpu("prefix v dest")?;
                                gpu_copy(&src_k, &dst_k).gpu("prefix k copy")?;
                                gpu_copy(&src_v, &dst_v).gpu("prefix v copy")?;
                            }
                        }
                        let targets = AttnTargets {
                            q_out: &a.a_q,
                            k_cache: &kc,
                            v_cache: &vc,
                        };
                        qwen35::attn_qk_norm_rope_columns(
                            rt,
                            &shape,
                            pc,
                            cols,
                            cfg.rms_norm_w_offset(),
                            &w.q_norm,
                            &w.k_norm,
                            &targets,
                            DType::F32,
                            prefix,
                            cfg.rope_theta,
                            eps,
                        )
                        .gpu("attn_qk_norm_rope_columns")?;
                        let total_kv_len = if prefix == 0 {
                            a.kv_len.clone()
                        } else {
                            upload_u32(rt, &[total_len], "total kv len")?
                        };
                        nn::flash_attn_rows(
                            rt,
                            &a.a_q,
                            &kc,
                            &vc,
                            &a.a_o,
                            &total_kv_len,
                            &a.q_pos,
                            &a.kv_pos,
                            dims,
                            cfg.head_dim,
                            false,
                        )
                        .gpu("flash_attn_rows")?;
                        let a_o_tensor = Tensor::from_buffer(
                            rt,
                            a.a_o.clone(),
                            &[rows, qd as usize],
                            DType::F32,
                            0,
                        )
                        .gpu("attn out tensor")?;
                        cast_f32_to_bf16_into(&a_o_tensor, &a.a_y).gpu("attn out cast")?;
                        gemm_epilogue(&a.a_y, &w.w_out, &a.resid, BACKEND, residual_add())
                            .gpu("attn o-proj")?;
                        if let (Some(lora), Some((tmp_f32, tmp_bf16))) = (&self.lora, &lora_scratch)
                            && let Some(pair) = lora.layers[li].get(&LoraTarget::AttnO)
                        {
                            apply_lora_pair(
                                &a.a_y,
                                pair,
                                &a.resid,
                                lora.scale,
                                tmp_f32,
                                tmp_bf16,
                                LoraTarget::AttnO.suffix(),
                            )?;
                        }
                        if keep_state {
                            state_k.push(kc);
                            state_v.push(vc);
                        }
                    }
                }
            }
            // MLP
            nn::rms_norm_bf16(
                rt,
                &a.resid.buffer,
                &layer.post_norm,
                &a.xb.buffer,
                rows_u,
                hidden_u,
                eps,
            )
            .gpu("post norm")?;
            gemm(&a.xb, &layer.w_gate, &a.m_gate, BACKEND).gpu("mlp gate")?;
            if let (Some(lora), Some((tmp_f32, tmp_bf16))) = (&self.lora, &lora_scratch)
                && let Some(pair) = lora.layers[li].get(&LoraTarget::MlpGate)
            {
                apply_lora_pair(
                    &a.xb,
                    pair,
                    &a.m_gate,
                    lora.scale,
                    tmp_f32,
                    tmp_bf16,
                    LoraTarget::MlpGate.suffix(),
                )?;
            }
            gemm(&a.xb, &layer.w_up, &a.m_up, BACKEND).gpu("mlp up")?;
            if let (Some(lora), Some((tmp_f32, tmp_bf16))) = (&self.lora, &lora_scratch)
                && let Some(pair) = lora.layers[li].get(&LoraTarget::MlpUp)
            {
                apply_lora_pair(
                    &a.xb,
                    pair,
                    &a.m_up,
                    lora.scale,
                    tmp_f32,
                    tmp_bf16,
                    LoraTarget::MlpUp.suffix(),
                )?;
            }
            let n_mid = to_u32(rows * cfg.intermediate, "mlp elements")?;
            nn::mlp_silu(rt, &a.m_gate.buffer, &a.m_up.buffer, &a.m_mid.buffer, n_mid)
                .gpu("mlp_silu")?;
            cast_f32_to_bf16_into(&a.m_mid, &a.m_midb).gpu("mlp cast")?;
            gemm_epilogue(&a.m_midb, &layer.w_down, &a.resid, BACKEND, residual_add())
                .gpu("mlp down")?;
            if let (Some(lora), Some((tmp_f32, tmp_bf16))) = (&self.lora, &lora_scratch)
                && let Some(pair) = lora.layers[li].get(&LoraTarget::MlpDown)
            {
                apply_lora_pair(
                    &a.m_midb,
                    pair,
                    &a.resid,
                    lora.scale,
                    tmp_f32,
                    tmp_bf16,
                    LoraTarget::MlpDown.suffix(),
                )?;
            }

            if let Some(f) = observe.as_deref_mut() {
                rt.synchronize().gpu("observe sync")?;
                let resid = a.resid.buffer.try_contents_f32().gpu("observe map")?;
                f(li, &resid[..a.rows * h])?;
            }
        }

        let state = if keep_state {
            Some(PrefixState {
                tokens: prefix + seq,
                conv: state_conv,
                gdn: state_gdn,
                k: state_k,
                v: state_v,
                scratch_retain_bytes: self.digest_scratch_cap_bytes,
            })
        } else {
            None
        };
        Ok(RunOutput {
            resid: a.resid,
            batch,
            seq,
            state,
        })
    }

    /// Score `answers` at the given rows of `out`'s residual stream (final norm + tied LM head,
    /// restricted to the answer rows). Waits for the GPU.
    pub fn score(&self, out: &RunOutput, slot_rows: &[u32], answers: &[u32]) -> Result<Scores> {
        let rt = &self.rt;
        // `RunOutput`'s fields are public: a hand-built one must not wrap past the row check.
        let rows = out.batch.checked_mul(out.seq).ok_or_else(|| {
            MetalError::Input(format!("{} x {} rows overflow u32", out.batch, out.seq))
        })?;
        if slot_rows.is_empty() || answers.is_empty() {
            return Err(MetalError::Input(
                "scoring needs at least one slot row and one answer".into(),
            ));
        }
        if let Some(bad) = slot_rows.iter().find(|&&r| r >= rows) {
            return Err(MetalError::Input(format!(
                "slot row {bad} is outside the {rows} rows run"
            )));
        }
        if let Some(bad) = answers.iter().find(|&&id| id as usize >= self.cfg.vocab) {
            return Err(MetalError::Input(format!(
                "answer id {bad} is outside the vocabulary"
            )));
        }
        let n_slots = to_u32(slot_rows.len(), "slots")?;
        let n_answers = to_u32(answers.len(), "answers")?;
        let slots = upload_u32(rt, slot_rows, "slots")?;
        // The tied embedding (or untied lm_head) scored by id, or, with a D17, the composed
        // `[n, hidden]` f32 rows scored by position.
        let head_tensor = self.lm_head.as_ref().unwrap_or(&self.embed);
        let (head, head_dtype, head_vocab, ans) = match &self.readout {
            None => (
                head_tensor.buffer.clone(),
                DType::BF16,
                to_u32(self.cfg.vocab, "vocab")?,
                upload_u32(rt, answers, "answers")?,
            ),
            Some(readout) => {
                let identity: Vec<u32> = (0..n_answers).collect();
                (
                    self.composed_head(readout, answers)?,
                    DType::F32,
                    n_answers,
                    upload_u32(rt, &identity, "answer positions")?,
                )
            }
        };
        let n_out = slot_rows.len() * answers.len();
        let logits = scratch_f32(rt, n_out, "logits")?;
        let logprobs = scratch_f32(rt, n_out, "logprobs")?;
        qwen35::score_answer_rows(
            rt,
            &out.resid.buffer,
            rows,
            to_u32(self.cfg.hidden, "hidden")?,
            &slots,
            n_slots,
            &self.final_norm,
            self.cfg.rms_norm_w_offset(),
            self.cfg.rms_eps,
            LmHead {
                weight: &head,
                dtype: head_dtype,
                vocab: head_vocab,
            },
            &ans,
            n_answers,
            &logits,
            &logprobs,
        )
        .gpu("score_answer_rows")?;
        let read = |b: &GpuBuffer| -> Result<Vec<f32>> {
            let m = b.try_contents_f32().gpu("read scores")?;
            Ok(m[..n_out].to_vec())
        };
        Ok(Scores {
            n_answers: answers.len(),
            logits: read(&logits)?,
            logprobs: read(&logprobs)?,
        })
    }

    /// `embed[answers] + D17` as an `[n, hidden]` f32 buffer, cached for the last answer set.
    fn composed_head(&self, readout: &Readout, answers: &[u32]) -> Result<GpuBuffer> {
        if let Some((ids, buffer)) = &*self.composed.borrow()
            && ids == answers
        {
            return Ok(buffer.clone());
        }
        let h = self.cfg.hidden;
        let head_tensor = self.lm_head.as_ref().unwrap_or(&self.embed);
        let mut rows = vec![0f32; answers.len() * h];
        {
            let table = head_tensor.buffer.try_contents_u16().gpu("map lm head")?;
            for (i, &id) in answers.iter().enumerate() {
                let letter = readout.letter_ids.iter().position(|&l| l == id).ok_or_else(|| {
                    MetalError::Input(format!(
                        "answer id {id} is not one of the 17 answer letters, so D17 has no row for it"
                    ))
                })?;
                weights::compose_answer_row(
                    &table[id as usize * h..(id as usize + 1) * h],
                    readout.delta.row(letter),
                    &mut rows[i * h..(i + 1) * h],
                );
            }
        }
        let buffer = upload_f32(&self.rt, &rows, "D17 answer rows")?;
        *self.composed.borrow_mut() = Some((answers.to_vec(), buffer.clone()));
        Ok(buffer)
    }

    /// Prefill `ids` from nothing and keep the state.
    pub fn prefill(&self, ids: &[u32]) -> Result<(RunOutput, PrefixState)> {
        let seq = to_u32(ids.len(), "prefill tokens")?;
        let mut out = self.run(ids, 1, seq, None, true, None)?;
        let state = out
            .state
            .take()
            .ok_or_else(|| MetalError::State("prefill kept no state".into()))?;
        Ok((out, state))
    }
}

/// The single safetensors file holding the text tower. A multi-file checkpoint is refused: this
/// loader reads one file, and a text tower split across several is not what it was built for.
pub fn weights_file(snapshot: &Path) -> Result<std::path::PathBuf> {
    weights_file_for_prefix(snapshot, TEXT_PREFIX)
}

/// Like [`weights_file`], filtering `model.safetensors.index.json` by an explicit tower prefix.
pub fn weights_file_for_prefix(snapshot: &Path, tower_prefix: &str) -> Result<std::path::PathBuf> {
    let index = snapshot.join("model.safetensors.index.json");
    if index.is_file() {
        let text = std::fs::read_to_string(&index)
            .map_err(|e| MetalError::Weights(format!("{}: {e}", index.display())))?;
        let v: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| MetalError::Weights(format!("{}: {e}", index.display())))?;
        let map = v
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| MetalError::Weights(format!("{}: no weight_map", index.display())))?;
        let mut files: Vec<&str> = map
            .iter()
            .filter(|(k, _)| k.starts_with(tower_prefix))
            .filter_map(|(_, f)| f.as_str())
            .collect();
        files.sort_unstable();
        files.dedup();
        return match files.as_slice() {
            [one] => Ok(snapshot.join(one)),
            other => Err(MetalError::Weights(format!(
                "the text tower spans {} files ({other:?}); this loader reads exactly one",
                other.len()
            ))),
        };
    }
    let single = snapshot.join("model.safetensors");
    if single.is_file() {
        return Ok(single);
    }
    Err(MetalError::Weights(format!(
        "{}: no safetensors index or model.safetensors",
        snapshot.display()
    )))
}

#[cfg(test)]
mod digest_record_tests {
    use super::{
        DIGEST_SCRATCH_RETAIN_TOKENS, digest_scratch_retain_bytes, digest_v1, prefix_state_nbytes,
        release_oversized_scratch,
    };
    use crate::config::ModelConfig;
    use crate::config::tests_support::{QWEN3_8B, QWEN35_2B};

    /// The v1 record against an independent oracle: Python's `hashlib` over the same layout
    /// (`AUDIT/qdm-digest-2026-10-03/digest_v1_oracle.py`). It pins the record layout the GPU
    /// pins rely on without a GPU, and with qd-runtime's `sha256_parallel_tests` (each parallel
    /// hash equals the one-thread `sha256`) it is the tessl-independent guard on the digest code.
    #[test]
    fn the_v1_record_matches_an_independent_oracle() {
        let k: Vec<u8> = (0..=255u8).cycle().take(768).collect();
        let parts: [(&str, &[u8]); 4] = [("conv", b"abc"), ("gdn", b""), ("k", &k), ("v", b"\x00")];
        let got = digest_v1(
            7,
            parts
                .iter()
                .map(|(t, b)| (*t, b.len(), qd_runtime::sha256(b))),
        );
        assert_eq!(
            qd_runtime::hex(&got),
            "a1b6d7a836b2b373bcc9b3f2da2e3195ae7ae503a68e71934cabd39945d44079"
        );
    }

    /// The size formula against states measured on the GPU: `state_mb` of the 2026-10-03 A/B
    /// rows (147da0cc, 28505f4c) at prefixes of 115, 399, 762, 2033 and 8185 tokens.
    #[test]
    fn prefix_state_bytes_match_the_measured_states() {
        let cfg = ModelConfig::from_json(QWEN35_2B).unwrap();
        for (tokens, bytes) in [
            (115, 23_027_712),
            (399, 30_007_296),
            (762, 38_928_384),
            (2033, 70_164_480),
            (8185, 221_356_032),
        ] {
            assert_eq!(
                prefix_state_nbytes(&cfg, tokens).unwrap(),
                bytes,
                "{tokens} tokens"
            );
        }
    }

    /// Fail-first (Fable ruling 2, #1): the retain cap was a fixed 256 MiB, below the ~423 MB
    /// state of the 16,384 tokens `qd-metal-serve` admits by default, so that scratch was released
    /// after every digest and re-faulted on the next. The capacity is reserved, never touched.
    #[test]
    fn the_scratch_of_a_default_max_tokens_state_is_kept() {
        let cfg = ModelConfig::from_json(QWEN35_2B).unwrap();
        let state = prefix_state_nbytes(&cfg, DIGEST_SCRATCH_RETAIN_TOKENS).unwrap();
        assert!(
            state > 256 << 20,
            "the case this test is about: {state} bytes"
        );
        let keep = digest_scratch_retain_bytes(&cfg).unwrap();
        let mut scratch: Vec<u8> = Vec::with_capacity(state);
        release_oversized_scratch(&mut scratch, keep);
        assert!(
            scratch.capacity() >= state,
            "a {state}-byte scratch was released (keep {keep})"
        );
        // One token past the bound is released: the cap still bounds.
        let mut longer: Vec<u8> = Vec::with_capacity(keep + 1);
        release_oversized_scratch(&mut longer, keep);
        assert_eq!(longer.capacity(), 0);
    }

    #[test]
    fn qwen3_8b_prefix_state_bytes_has_zero_gdn_overhead() {
        let cfg = ModelConfig::from_json(QWEN3_8B).unwrap();
        // 36 attention layers * 2 (K, V) * (8 * 128) * 100 tokens * 4 bytes/f32
        assert_eq!(
            prefix_state_nbytes(&cfg, 100).unwrap(),
            36 * 2 * (8 * 128) * 100 * 4
        );
        assert_eq!(prefix_state_nbytes(&cfg, 0).unwrap(), 0);
    }
}
