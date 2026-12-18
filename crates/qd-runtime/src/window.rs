//! The context window: the widest sequence a registration trains, scores and serves (ruling D4;
//! registration 1's `window` block: 2,048 tokens). [`fit_request`] is the **one** truncation
//! function. The shard pre-pass (`qd-heads window-rows`), the Mac scorer and `qd serve` all call
//! it, so a row is cut the same way on every path.
//!
//! # The rule
//!
//! Only posting-context tokens are removed, from the **end** of the context segment. The
//! instruction, the question line, the option lines, the noul line and the answer marker are
//! rendered byte for byte as in the uncut row, so the readout token (the last prompt token) is the
//! same token. No row is dropped for width: a row is cut, or it is refused because its frame alone
//! does not fit ([`WindowError::FrameOverWindow`]).
//!
//! # What the window bounds
//!
//! A **training sequence**: the prompt plus the one answer token the shard writer appends
//! (`python/qd_train/shards.py` `training_texts`: `target_index = lengths - 2`), which is what
//! the trainer's window check reads (the shard header's `max_seq_len`). So a prompt keeps at most
//! `window - 1` tokens, and `qd serve` prefills the same prompt a training row holds.
//!
//! # How the cut is made, and why on text
//!
//! The cut is chosen in tokens and applied to the **posting**: the kept context is the posting up
//! to the end of a context token, at a raw character boundary. Every path then renders and
//! tokenizes the cut request exactly as it tokenizes an uncut one (the shard writer and qd-metal
//! both encode the whole prompt text), so the ids are the same ids on every path because they are
//! the encoding of the same bytes, and no backend needs an ids-level entry point. A text cut can
//! still move a token at the boundary (a BPE merge across the cut), so the function **checks**
//! that the head and the tail encode exactly as in the uncut row and walks the cut back until they
//! do; it never reports a cut it did not verify.
//!
//! # Multi-slot requests
//!
//! `qd serve` prefills one prefix for every slot of a request, so a request is cut once, for its
//! widest slot, and every slot of a training row built from that request is cut the same way.
//!
//! The `docs/schema-api.md` rule *"over the cap is a refusal, never a truncation"* is about the byte
//! caps and is unchanged: this cut applies only where a registration names a window.

use std::path::Path;

use crate::context::Context;
use crate::refusal::Refusal;
use crate::render::{RenderCaps, RenderedPrompt, escape_block_boundaries, render};
use crate::schema::{DecisionRequest, SlotSpec};

/// Which path a window serves. Registration 1 (lead ruling R8, 2026-12-05) fixes two values:
/// `train` (the shard build: 2,048) and `eval` / `serve` (val and held-out scoring, `qd serve`:
/// 4,096). Eval and serve must be identical: what is reported is what is served.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowPath {
    Train,
    Eval,
    Serve,
}

impl WindowPath {
    /// The key under the registration's `window` object.
    pub fn key(self) -> &'static str {
        match self {
            WindowPath::Train => "train",
            WindowPath::Eval => "eval",
            WindowPath::Serve => "serve",
        }
    }

    /// `train`, `eval` or `serve`.
    pub fn parse(s: &str) -> Result<Self, WindowConfigError> {
        match s {
            "train" => Ok(WindowPath::Train),
            "eval" => Ok(WindowPath::Eval),
            "serve" => Ok(WindowPath::Serve),
            other => Err(WindowConfigError::UnknownPath(other.to_owned())),
        }
    }
}

/// The window a registration fixed for one path, in tokens. The only constructors read a
/// registration's `window.<path>.tokens`, so the number has one source and no default, and a
/// window carries the path it was read for: a caller handed another path's window refuses
/// ([`Window::require`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    tokens: usize,
    path: WindowPath,
}

/// A registration whose window cannot be read, or a window used on a path it was not read for.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WindowConfigError {
    #[error(
        "the registration has no integer `window.{0}.tokens`: no window is registered for that path"
    )]
    Missing(&'static str),
    #[error(
        "`window.{path}.tokens` is {tokens}; a window holds at least one prompt token and the answer token"
    )]
    TooSmall { path: &'static str, tokens: u64 },
    #[error("`window.{path}.tokens` is {tokens}, which does not fit this platform's usize")]
    TooLarge { path: &'static str, tokens: u64 },
    #[error(
        "`window.eval.tokens` is {eval} and `window.serve.tokens` is {serve}: eval and serve must \
         be one window, or a reported metric is not the served one (ruling R8)"
    )]
    EvalServeDiffer { eval: u64, serve: u64 },
    #[error("`{0}` is not a window path (train, eval, serve)")]
    UnknownPath(String),
    #[error(
        "this is the {got} path's window; a caller serving {want} refuses it (ruling R8: one \
         window per path)"
    )]
    WrongPath { want: String, got: &'static str },
    #[error("{path}: {detail}")]
    File { path: String, detail: String },
}

fn registered_tokens(
    registration: &serde_json::Value,
    path: WindowPath,
) -> Result<u64, WindowConfigError> {
    registration
        .get("window")
        .and_then(|w| w.get(path.key()))
        .and_then(|w| w.get("tokens"))
        .and_then(serde_json::Value::as_u64)
        .ok_or(WindowConfigError::Missing(path.key()))
}

impl Window {
    /// The window a registration (`campaign/*-preregistered*.json`) fixes for `path`, read from
    /// `window.<path>.tokens`. Reading `eval` or `serve` also reads the other and refuses a
    /// registration where the two differ.
    pub fn from_registration(
        registration: &serde_json::Value,
        path: WindowPath,
    ) -> Result<Self, WindowConfigError> {
        let raw = registered_tokens(registration, path)?;
        if matches!(path, WindowPath::Eval | WindowPath::Serve) {
            let eval = registered_tokens(registration, WindowPath::Eval)?;
            let serve = registered_tokens(registration, WindowPath::Serve)?;
            if eval != serve {
                return Err(WindowConfigError::EvalServeDiffer { eval, serve });
            }
        }
        if raw < 2 {
            return Err(WindowConfigError::TooSmall {
                path: path.key(),
                tokens: raw,
            });
        }
        let tokens = usize::try_from(raw).map_err(|_| WindowConfigError::TooLarge {
            path: path.key(),
            tokens: raw,
        })?;
        Ok(Self { tokens, path })
    }

    /// [`Self::from_registration`] over a registration file (at most 16 MiB).
    pub fn from_registration_file(
        path: &Path,
        which: WindowPath,
    ) -> Result<Self, WindowConfigError> {
        let file_err = |detail: String| WindowConfigError::File {
            path: path.display().to_string(),
            detail,
        };
        let meta = std::fs::metadata(path).map_err(|e| file_err(e.to_string()))?;
        if meta.len() > 16 << 20 {
            return Err(file_err(format!(
                "{} bytes is over the 16 MiB bound",
                meta.len()
            )));
        }
        let bytes = std::fs::read(path).map_err(|e| file_err(e.to_string()))?;
        let value: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|e| file_err(format!("not JSON: {e}")))?;
        Self::from_registration(&value, which)
    }

    /// Refuse unless this window was read for one of `paths`. Each caller states the paths it
    /// serves: the runtime eval and serve, the shard pre-pass train and eval.
    pub fn require(&self, paths: &[WindowPath]) -> Result<(), WindowConfigError> {
        if paths.contains(&self.path) {
            Ok(())
        } else {
            Err(WindowConfigError::WrongPath {
                want: paths
                    .iter()
                    .map(|p| p.key())
                    .collect::<Vec<_>>()
                    .join(" or "),
                got: self.path.key(),
            })
        }
    }

    /// The path this window was read for.
    pub fn path(&self) -> WindowPath {
        self.path
    }

    /// The window, in tokens of a training sequence (prompt plus the answer token).
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// The most prompt tokens a row keeps: the window less the answer token.
    pub fn prompt_budget(&self) -> usize {
        self.tokens - 1
    }
}

/// Token ids and each id's `(start, end)` byte span in the encoded text.
pub type Encoded = (Vec<u32>, Vec<(usize, usize)>);

/// A tokenizer, as the window needs it: ids and each id's `(start, end)` byte span in `text`,
/// with no special tokens added. Each path passes the encoder it tokenizes with, so the widths
/// the cut is chosen on are that path's own.
pub trait PromptEncoder: Send + Sync {
    fn encode_with_offsets(&self, text: &str) -> Result<Encoded, String>;
}

/// A request fitted to a window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fit {
    /// The request every path renders: the input itself when nothing was cut, otherwise the same
    /// request with its context cut.
    pub request: DecisionRequest,
    /// Whether any context was removed. For the ledger row.
    pub truncated: bool,
    /// Prompt tokens removed from the widest slot: `full_tokens - kept_tokens`. For the ledger row.
    pub tokens_cut: usize,
    /// The widest slot's prompt tokens before the cut.
    pub full_tokens: usize,
    /// The widest slot's prompt tokens after the cut; at most `window - 1`.
    pub kept_tokens: usize,
    /// Each slot's prompt ids (prefix plus that slot's suffix, through `<|qd_answer|>`), in
    /// request order, as the encoder gave them for `request`.
    pub slot_ids: Vec<Vec<u32>>,
}

/// Why a request could not be fitted. Each is loud; none returns a partial row.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WindowError {
    #[error("render: {0}")]
    Render(Refusal),
    #[error("encode: {0}")]
    Encode(String),
    #[error(
        "the prompt outside the context is {frame_tokens} tokens with the least context kept; the \
         {window}-token window holds {budget} prompt tokens, so the question, options, noul line \
         and answer cannot fit and are never cut"
    )]
    FrameOverWindow {
        window: usize,
        budget: usize,
        frame_tokens: usize,
    },
    #[error(
        "slot `{slot}` is a span and the row needs a cut: its gold names context lines a cut \
         could remove, so it is refused, not cut"
    )]
    SpanSlotCut { slot: String },
    #[error(
        "no cut of the context keeps the frame's tokens as they are in the uncut row ({detail}); \
         refused rather than served a prompt the trainer never saw"
    )]
    BoundaryUnstable { detail: String },
}

/// How a serve-time window failure reaches the caller. A render refusal stays the refusal it is.
/// The rest are `prefill_failed`: the prompt this backend would have to prefill is not one the
/// registration's window allows. A dedicated refusal kind would be a wire-contract change (the
/// golden corpus in `fixtures/wire/` and its Python mirror), which this module does not make.
impl From<WindowError> for crate::refusal::QdError {
    fn from(e: WindowError) -> Self {
        match e {
            WindowError::Render(r) => r.into(),
            other => crate::refusal::BackendError::PrefillFailed {
                detail: format!("window: {other}"),
            }
            .into(),
        }
    }
}

/// The SHA-256 of ids as little-endian `u32`s, hex: what a ledger row or a parity fixture pins.
pub fn ids_sha256(ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    crate::hex(&crate::sha256(&bytes))
}

/// A rendered request and each slot's encoding.
struct Measured {
    rendered: RenderedPrompt,
    slots: Vec<Encoded>,
}

impl Measured {
    fn widest(&self) -> usize {
        self.slots
            .iter()
            .map(|(ids, _)| ids.len())
            .max()
            .unwrap_or(0)
    }

    /// Per slot: the ids wholly before the context region, and the ids from the context-end
    /// marker on. These must not change when the context is cut.
    fn frame(&self) -> Vec<(Vec<u32>, Vec<u32>)> {
        let region = self.rendered.context_region();
        // `render` writes "\n" then the context-end marker after the region.
        let tail_from = region.end + 1;
        self.slots
            .iter()
            .map(|(ids, offs)| {
                let head = ids
                    .iter()
                    .zip(offs)
                    .filter(|(_, o)| o.1 <= region.start)
                    .map(|(i, _)| *i)
                    .collect();
                let tail = ids
                    .iter()
                    .zip(offs)
                    .filter(|(_, o)| o.0 >= tail_from)
                    .map(|(i, _)| *i)
                    .collect();
                (head, tail)
            })
            .collect()
    }
}

fn measure(
    request: &DecisionRequest,
    caps: &RenderCaps,
    enc: &dyn PromptEncoder,
) -> Result<Measured, WindowError> {
    let rendered = render(request, caps).map_err(WindowError::Render)?;
    let mut slots = Vec::with_capacity(rendered.slots.len());
    for prompt in rendered.prompts() {
        let (ids, offs) = enc
            .encode_with_offsets(&prompt)
            .map_err(WindowError::Encode)?;
        if ids.len() != offs.len() {
            return Err(WindowError::Encode(format!(
                "{} ids but {} offsets for one text",
                ids.len(),
                offs.len()
            )));
        }
        slots.push((ids, offs));
    }
    Ok(Measured { rendered, slots })
}

fn with_context(request: &DecisionRequest, raw: &[u8]) -> DecisionRequest {
    DecisionRequest {
        context: Context::from_bytes(raw.to_vec()),
        ..request.clone()
    }
}

/// Fit `request` to `window`, measured with `enc`. See the module docs for the rule.
pub fn fit_request(
    request: &DecisionRequest,
    caps: &RenderCaps,
    window: &Window,
    enc: &dyn PromptEncoder,
) -> Result<Fit, WindowError> {
    let budget = window.prompt_budget();
    let full = measure(request, caps, enc)?;
    let full_tokens = full.widest();
    if full_tokens <= budget {
        return Ok(Fit {
            request: request.clone(),
            truncated: false,
            tokens_cut: 0,
            full_tokens,
            kept_tokens: full_tokens,
            slot_ids: full.slots.into_iter().map(|(ids, _)| ids).collect(),
        });
    }
    if let Some(span) = request
        .slots
        .iter()
        .find(|s| matches!(s, SlotSpec::Span { .. }))
    {
        return Err(WindowError::SpanSlotCut {
            slot: span.name().to_string(),
        });
    }

    let raw = request.context.as_bytes();
    let raw_text = std::str::from_utf8(raw).map_err(|e| {
        WindowError::Render(Refusal::ContextNotUtf8 {
            offset: e.valid_up_to(),
            invalid_len: e.error_len().unwrap_or(0),
        })
    })?;
    let cuts = cut_points(&full, raw_text);
    let refuse_frame = |frame_tokens: usize| WindowError::FrameOverWindow {
        window: window.tokens(),
        budget,
        frame_tokens,
    };
    let Some(&first) = cuts.first() else {
        return Err(refuse_frame(full_tokens));
    };
    let least = measure(&with_context(request, &raw[..first]), caps, enc)?;
    if least.widest() > budget {
        return Err(refuse_frame(least.widest()));
    }

    // The largest cut that fits, by bisection over the candidates (`cuts[lo]` always fits).
    let fits = |i: usize| -> Result<Option<Measured>, WindowError> {
        let m = measure(&with_context(request, &raw[..cuts[i]]), caps, enc)?;
        Ok((m.widest() <= budget).then_some(m))
    };
    let (mut lo, mut hi) = (0usize, cuts.len() - 1);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid)?.is_some() {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    // Walk back until the frame encodes as in the uncut row (a merge across the cut can change it).
    let want = full.frame();
    let mut last_detail = String::new();
    for i in (0..=lo).rev() {
        let Some(kept) = fits(i)? else {
            last_detail = format!("cut {i} no longer fits");
            continue;
        };
        if kept.frame() == want {
            let kept_tokens = kept.widest();
            return Ok(Fit {
                request: with_context(request, &raw[..cuts[i]]),
                truncated: true,
                tokens_cut: full_tokens - kept_tokens,
                full_tokens,
                kept_tokens,
                slot_ids: kept.slots.into_iter().map(|(ids, _)| ids).collect(),
            });
        }
        last_detail = format!("at {} context bytes the frame's ids differ", cuts[i]);
    }
    Err(WindowError::BoundaryUnstable {
        detail: last_detail,
    })
}

/// The raw byte offsets the context may be cut at, ascending: each end of a token that lies wholly
/// inside the rendered context region, mapped back through the escaping to a raw unit boundary,
/// keeping only cuts that leave a context the renderer accepts (not empty, not all whitespace)
/// and that remove something.
fn cut_points(full: &Measured, raw: &str) -> Vec<usize> {
    let region = full.rendered.context_region();
    let boundaries = escape_block_boundaries(raw);
    // The widest slot's encoding; every slot shares the prefix, so any one names the same tokens.
    let Some((_, offs)) = full.slots.iter().max_by_key(|(ids, _)| ids.len()) else {
        return Vec::new();
    };
    let mut cuts: Vec<usize> = offs
        .iter()
        .filter(|(s, e)| *s >= region.start && *e <= region.end && *e > region.start)
        .filter_map(|(_, e)| {
            let esc = e - region.start;
            boundaries
                .binary_search_by_key(&esc, |(_, x)| *x)
                .ok()
                .map(|k| boundaries[k].0)
        })
        .filter(|&r| r < raw.len() && raw[..r].chars().any(|c| !crate::is_wire_whitespace(c)))
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}
