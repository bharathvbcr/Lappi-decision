//! Arm d (`amendment_2026_11_14_j4_arm_d_context`, Fable's ruling of 2026-11-15): zero-shot
//! first-letter option logits on Qwen3.5-2B-Base.
//!
//! Per eval line and slot: `synth_career::render` (the normalized target summary or none, by
//! branch), the request built through `qd_runtime::wire::validate`, `qd_runtime::render::render`
//! (prompt format 2) and `prompt_for(slot)`; three encodes with `add_special_tokens` false (the
//! prefix through the context-begin line, the escaped context, the rest), the context's ids cut to
//! 4,096 minus the frame. All prompts go through one `posting_forward::forward_last` call; the
//! final-norm state at each prompt's last token is dotted (host f64) with the tied embedding rows
//! of the slot's option letters, read exactly from the weights file. No noul row, no permuted
//! second pass, no D17.
//!
//! Privacy: prompts live in memory only. Errors and reports name kinds, counts and line numbers,
//! never text; the logits file holds line numbers and logits, never a label.

use std::collections::{BTreeMap, HashSet};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use qd_export::bf16::{bf16_bits_to_f32, bf16_is_finite};
use qd_export::safetensors::{Dtype, SafeTensorsFile};
use qd_prep::job_decidability::sonnet_slots;
use qd_prep::job_pairs::JD_TASK;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use qd_runtime::render::{NOUL_LETTER, OPTION_LETTERS, RenderCaps, render};
use serde_json::{Value, json};

/// The prompt cap (`amendment_2026_11_14_j4_arm_d_context.prompt.cut`).
pub const MAX_TOKENS: usize = qd_span_extract::posting_arm::MAX_TOKENS;
/// `qd-span-extract posting-features`' defaults (its main.rs `--batch-tokens 8192 --max-rows 8
/// --device-gib 20 --host-gib 12`), so arm d forwards under the bounds the features did.
pub const BATCH_TOKENS: usize = 8192;
pub const MAX_ROWS: usize = 8;
pub const DEVICE_GIB: u64 = 20;
pub const HOST_GIB: u64 = 12;
/// Arm d is 2B only.
pub const BASE: &str = "2b";
pub const VAL_KIND: &str = "job-model-j4-arm-d-val-2b";
pub const TEST_KIND: &str = "job-model-j4-arm-d-test-2b";
pub const FROZEN_KIND: &str = "job-model-j4-arm-d-frozen-2b";
/// Not `job-model-j4-binary-bridge-2b`: a row of that kind whose `binaries.b2` is not the floor
/// binary refuses every 2B head fit (gate.rs, refusal v). Fable's ruling Q3.
pub const BRIDGE_KIND: &str = "job-model-j4-arm-d-bridge-2b";
pub const LOGITS_FORMAT: &str = "qd-j4-arm-d-logits.v1";
pub const SCHEMA_VERSION: u64 = 1;

const MAX_LINES_BYTES: u64 = 512 << 20;

/// The 17 letter ids as qd-metal's letter decode takes them (qd-metal tokenizer.rs:41-60): each
/// of A..P then Z encoded alone, `add_special_tokens` false, exactly one token, all distinct.
/// Copied rule, not a call: qd-metal pulls tessl's Metal runtime, which qd-heads does not link.
pub fn letter_ids(tok: &tokenizers::Tokenizer) -> Result<Vec<u32>, String> {
    let mut ids = Vec::with_capacity(OPTION_LETTERS.len() + 1);
    for &b in OPTION_LETTERS.iter().chain(std::iter::once(&NOUL_LETTER)) {
        let letter = (b as char).to_string();
        let enc = tok
            .encode(letter.as_str(), false)
            .map_err(|_| format!("letter {letter}: encode failed"))?;
        match enc.get_ids() {
            [id] => {
                if ids.contains(id) {
                    return Err(format!("letter {letter} shares its id with another letter"));
                }
                ids.push(*id);
            }
            other => {
                return Err(format!(
                    "letter {letter} is {} tokens, not one; refused",
                    other.len()
                ));
            }
        }
    }
    Ok(ids)
}

/// Every `tie_word_embeddings` the config states must be true. Returns whether any was stated.
pub fn check_tied(config: &Value) -> Result<bool, String> {
    fn walk(v: &Value, found: &mut Vec<bool>) -> Result<(), String> {
        match v {
            Value::Object(m) => {
                for (k, x) in m {
                    if k == "tie_word_embeddings" {
                        found.push(x.as_bool().ok_or("tie_word_embeddings is not a bool")?);
                    }
                    walk(x, found)?;
                }
            }
            Value::Array(a) => {
                for x in a {
                    walk(x, found)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    let mut found = Vec::new();
    walk(config, &mut found)?;
    if found.iter().any(|t| !t) {
        return Err("the config states untied embeddings; arm d reads the tied rows".into());
    }
    Ok(!found.is_empty())
}

/// The rows of `{prefix}embed_tokens.weight` at `ids`, widened exactly from bf16. Refuses a
/// dtype other than BF16, a shape other than `[vocab, hidden]`, any `lm_head.weight` (untied),
/// an id out of range and a non-finite value.
pub fn letter_rows(
    weights: &Path,
    prefix: &str,
    ids: &[u32],
    hidden: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let st = SafeTensorsFile::open(weights).map_err(|e| e.to_string())?;
    if st.tensors().keys().any(|k| k.ends_with("lm_head.weight")) {
        return Err("the weights hold an lm_head.weight: not tied".into());
    }
    let name = format!("{prefix}embed_tokens.weight");
    let info = st
        .tensors()
        .get(&name)
        .ok_or_else(|| format!("no {name} in the weights"))?;
    if info.dtype != Dtype::Bf16 {
        return Err(format!("{name} is {}, not BF16", info.dtype.as_str()));
    }
    let [vocab, width] = info.shape.as_slice() else {
        return Err(format!(
            "{name} has shape {:?}, not [vocab, hidden]",
            info.shape
        ));
    };
    if *width != hidden {
        return Err(format!(
            "{name} is {width} wide; the tower's hidden is {hidden}"
        ));
    }
    let mut rows = Vec::with_capacity(ids.len());
    let mut buf = vec![0u8; hidden * 2];
    for &id in ids {
        let i = id as usize;
        if i >= *vocab {
            return Err(format!("letter id {id} is outside a {vocab}-row embedding"));
        }
        st.read_tensor_range(info, (i * hidden * 2) as u64, &mut buf)
            .map_err(|e| e.to_string())?;
        let mut row = Vec::with_capacity(hidden);
        for c in buf.as_chunks::<2>().0 {
            let b = u16::from_le_bytes(*c);
            if !bf16_is_finite(b) {
                return Err(format!("letter id {id}: a non-finite embedding value"));
            }
            row.push(bf16_bits_to_f32(b));
        }
        rows.push(row);
    }
    Ok(rows)
}

/// `h · row` for each row, accumulated in f64 (host f64 over exact bf16-to-f32 rows).
pub fn dot_logits(h: &[f32], rows: &[Vec<f32>]) -> Vec<f64> {
    rows.iter()
        .map(|r| {
            h.iter()
                .zip(r)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        })
        .collect()
}

/// Why a prompt could not be built. Kinds only, never text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptRefusal {
    Validate(&'static str),
    Render(&'static str),
    NoSlot,
    Region,
    Encode,
    /// An added-token id in the frame (prefix or rest), which is markers and fixture text only.
    FrameAddedToken,
    FrameTooLong {
        frame: usize,
    },
    EmptyContext,
}

impl std::fmt::Display for PromptRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PromptRefusal::Validate(k) => write!(f, "wire::validate refused ({k})"),
            PromptRefusal::Render(k) => write!(f, "render refused ({k})"),
            PromptRefusal::NoSlot => write!(f, "the rendered prompt has no such slot"),
            PromptRefusal::Region => write!(f, "the context region is not inside the prompt"),
            PromptRefusal::Encode => write!(f, "encode failed"),
            PromptRefusal::FrameAddedToken => {
                write!(
                    f,
                    "an added-token id in the prompt frame (markers or fixture text)"
                )
            }
            PromptRefusal::FrameTooLong { frame } => {
                write!(
                    f,
                    "the frame is {frame} tokens, leaving no context under {MAX_TOKENS}"
                )
            }
            PromptRefusal::EmptyContext => write!(f, "the context encodes to no token"),
        }
    }
}

/// One prompt's ids and counts. `ids` is never written anywhere.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    pub ids: Vec<u32>,
    pub frame_tokens: usize,
    pub context_tokens_full: usize,
    /// Cut by `synth_career::render` at 24,576 bytes.
    pub byte_cut: bool,
    /// Context ids cut to `MAX_TOKENS - frame_tokens`.
    pub frame_cut: bool,
    /// The context part holds an added-token id (Fable Q1: a caveat, not a refusal).
    pub context_added_token: bool,
}

fn encode(tok: &tokenizers::Tokenizer, s: &str) -> Result<Vec<u32>, PromptRefusal> {
    tok.encode(s, false)
        .map(|e| e.get_ids().to_vec())
        .map_err(|_| PromptRefusal::Encode)
}

/// Description redaction mode for train/eval parity (`HANDOFF/job-model-lora-quick2-2026-11-19.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RedactionMode {
    /// Legacy raw description text.
    #[default]
    Raw,
    /// Apply `qd_prep::redact::redact` (matching job-matching training rows).
    Redact,
}

impl RedactionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            RedactionMode::Raw => "raw",
            RedactionMode::Redact => "redacted",
        }
    }

    pub fn apply(self, description: &str) -> std::borrow::Cow<'_, str> {
        match self {
            RedactionMode::Raw => std::borrow::Cow::Borrowed(description),
            RedactionMode::Redact => {
                std::borrow::Cow::Owned(qd_prep::redact::redact(description).text)
            }
        }
    }
}

/// Prompt template mode for train/eval parity across bare and summary-conditioned runs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PromptMode {
    /// Bare prompt (empty target summary).
    #[default]
    Bare,
    /// Verified target summary prepended before the posting title.
    Summary(String),
}

impl PromptMode {
    pub fn summary(&self) -> &str {
        match self {
            PromptMode::Bare => "",
            PromptMode::Summary(s) => s.as_str(),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            PromptMode::Bare => "bare",
            PromptMode::Summary(_) => "summary",
        }
    }
}

/// Build one slot's prompt for one posting with explicit prompt template and redaction parity.
#[allow(clippy::too_many_arguments)]
pub fn build_prompt_unified(
    tok: &tokenizers::Tokenizer,
    added: &HashSet<u32>,
    spec: &Spec,
    title: &str,
    location: &str,
    description: &str,
    prompt_mode: &PromptMode,
    redaction: RedactionMode,
) -> Result<Prompt, PromptRefusal> {
    let desc = redaction.apply(description);
    let (context, byte_cut) = synth_career::render(title, location, &desc, prompt_mode.summary());
    build_prompt_from_context(tok, added, spec, &context, byte_cut).map(|(prompt, _)| prompt)
}

/// Build one slot's prompt for one posting. `summary` is the normalized target summary, or ""
/// for the bare branch.
pub fn build_prompt(
    tok: &tokenizers::Tokenizer,
    added: &HashSet<u32>,
    spec: &Spec,
    title: &str,
    location: &str,
    description: &str,
    summary: &str,
) -> Result<Prompt, PromptRefusal> {
    let mode = if summary.is_empty() {
        PromptMode::Bare
    } else {
        PromptMode::Summary(summary.to_owned())
    };
    build_prompt_unified(
        tok,
        added,
        spec,
        title,
        location,
        description,
        &mode,
        RedactionMode::Raw,
    )
}

/// [`build_prompt`] for a context that is already rendered (`synth_career::render`'s output, or
/// a synthetic floor row's context, which is that output byte for byte), with `byte_cut` as the
/// render reported it. Also returns the prompt's text (the frame around the escaped context) for
/// the screens that read text; the text is never written by arm d. One body for both callers, so
/// the ids a pool row and a floor row get are cut and framed identically.
pub fn build_prompt_from_context(
    tok: &tokenizers::Tokenizer,
    added: &HashSet<u32>,
    spec: &Spec,
    context: &str,
    byte_cut: bool,
) -> Result<(Prompt, String), PromptRefusal> {
    prompt_from_wire(
        tok,
        added,
        &spec.slot,
        &wire_request(spec, context),
        byte_cut,
    )
}

/// The wire request one slot's prompt is rendered from: `spec`'s task, question and options as
/// one choice slot over `context`, route generic. [`build_prompt_from_context`] renders it; the
/// registration-1 text export (`r1_export`) writes it, so both start from the same request.
pub fn wire_request(spec: &Spec, context: &str) -> Value {
    json!({
        "schema_version": SCHEMA_VERSION,
        "task": spec.task,
        "context_b64": qd_runtime::b64::encode(context.as_bytes()),
        "context_len": context.len(),
        "question": spec.question,
        "slots": [{"name": spec.slot, "type": "choice", "options": spec.options}],
        "route": "generic",
    })
}

/// [`build_prompt_from_context`]'s body for a wire request already built: validated through
/// `qd_runtime::wire::validate`, rendered, and slot `slot`'s prompt encoded segment-wise and cut
/// to [`MAX_TOKENS`]. Returns the prompt and its text.
pub fn prompt_from_wire(
    tok: &tokenizers::Tokenizer,
    added: &HashSet<u32>,
    slot: &str,
    wire: &Value,
    byte_cut: bool,
) -> Result<(Prompt, String), PromptRefusal> {
    let obj = wire
        .as_object()
        .ok_or(PromptRefusal::Validate("not an object"))?;
    let req = qd_runtime::wire::validate(obj).map_err(|r| PromptRefusal::Validate(r.kind()))?;
    let rendered =
        render(&req, &RenderCaps::default()).map_err(|r| PromptRefusal::Render(r.kind()))?;
    let prompt = rendered.prompt_for(slot).ok_or(PromptRefusal::NoSlot)?;
    let prompt_text = prompt.to_owned();
    let r = rendered.context_region();
    let head = prompt.get(..r.start).ok_or(PromptRefusal::Region)?;
    let ctx = prompt.get(r.clone()).ok_or(PromptRefusal::Region)?;
    let rest = prompt.get(r.end..).ok_or(PromptRefusal::Region)?;
    let a = encode(tok, head)?;
    let mut b = encode(tok, ctx)?;
    let c = encode(tok, rest)?;
    if a.iter().chain(&c).any(|id| added.contains(id)) {
        return Err(PromptRefusal::FrameAddedToken);
    }
    if b.is_empty() {
        return Err(PromptRefusal::EmptyContext);
    }
    let context_added_token = b.iter().any(|id| added.contains(id));
    let frame = a.len() + c.len();
    if frame >= MAX_TOKENS {
        return Err(PromptRefusal::FrameTooLong { frame });
    }
    let budget = MAX_TOKENS - frame;
    let context_tokens_full = b.len();
    let frame_cut = b.len() > budget;
    b.truncate(budget);
    let mut ids = a;
    ids.extend(b);
    ids.extend(c);
    Ok((
        Prompt {
            ids,
            frame_tokens: frame,
            context_tokens_full,
            byte_cut,
            frame_cut,
            context_added_token,
        },
        prompt_text,
    ))
}

/// The ids of every added token the tokenizer declares.
pub fn added_ids(tok: &tokenizers::Tokenizer) -> HashSet<u32> {
    tok.get_added_tokens_decoder().keys().copied().collect()
}

/// The context branch (`context.branch_verified` / `branch_unverified`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Branch {
    VaniHeaderVerified {
        summary: String,
        prompt_hash: String,
        vani_commit: String,
        summary_file_sha256: String,
    },
    BareUnverified,
}

impl Branch {
    pub fn label(&self) -> &'static str {
        match self {
            Branch::VaniHeaderVerified { .. } => "vani_header_verified",
            Branch::BareUnverified => "bare_unverified",
        }
    }

    pub fn summary(&self) -> &str {
        match self {
            Branch::VaniHeaderVerified { summary, .. } => summary,
            Branch::BareUnverified => "",
        }
    }
}

pub const SUMMARY_FILE: &str = "summary.txt";
pub const SUMMARY_SIDECAR: &str = "summary.sha256";
pub const MATCH_FILE: &str = "vani-match.json";

/// Read the branch the caller names, holding it to the files under `arm_d_dir`: the bare branch
/// refuses if any of the three files exists; the verified branch needs all three, the summary
/// mode 0400 and hashing to the sidecar, normalized already, and a match record whose
/// `prompt_hash` equals `bindings.jd_prompt_hash`. No error names the summary's content.
pub fn read_branch(arm_d_dir: &Path, named: &str, jd_prompt_hash: &str) -> Result<Branch, String> {
    let paths = [SUMMARY_FILE, SUMMARY_SIDECAR, MATCH_FILE].map(|f| arm_d_dir.join(f));
    let present = paths.iter().filter(|p| p.exists()).count();
    match named {
        "bare_unverified" => {
            if present > 0 {
                return Err(format!(
                    "--context-branch bare_unverified, but {present} of the verified branch's files \
                     exist under {}; settle the branch first",
                    arm_d_dir.display()
                ));
            }
            Ok(Branch::BareUnverified)
        }
        "vani_header_verified" => {
            if present != 3 {
                return Err(format!(
                    "--context-branch vani_header_verified needs all three files; {present} exist"
                ));
            }
            let mode = std::fs::metadata(&paths[0])
                .map_err(|e| format!("{SUMMARY_FILE}: {e}"))?
                .permissions()
                .mode()
                & 0o777;
            if mode != 0o400 {
                return Err(format!("{SUMMARY_FILE} is mode {mode:o}, not 400"));
            }
            let bytes = std::fs::read(&paths[0]).map_err(|e| format!("{SUMMARY_FILE}: {e}"))?;
            let sha = sha256_hex(&bytes);
            let side = std::fs::read_to_string(&paths[1])
                .map_err(|e| format!("{SUMMARY_SIDECAR}: {e}"))?;
            if side.split_whitespace().next() != Some(sha.as_str()) {
                return Err(format!("{SUMMARY_FILE} does not hash to its sidecar"));
            }
            let summary =
                String::from_utf8(bytes).map_err(|_| format!("{SUMMARY_FILE} is not UTF-8"))?;
            let norm = synth_career::normalize_summary(&summary)
                .map_err(|_| format!("{SUMMARY_FILE} is refused by normalize_summary"))?;
            if norm != summary || summary.is_empty() {
                return Err(format!(
                    "{SUMMARY_FILE} is not a normalized, non-empty summary"
                ));
            }
            let m: Value = serde_json::from_slice(
                &std::fs::read(&paths[2]).map_err(|e| format!("{MATCH_FILE}: {e}"))?,
            )
            .map_err(|e| format!("{MATCH_FILE}: {e}"))?;
            let hash = m["prompt_hash"].as_str().unwrap_or("");
            let commit = m["vani_commit"].as_str().unwrap_or("");
            if m["prompt_hash_match"] != json!(true) || hash != jd_prompt_hash || commit.is_empty()
            {
                return Err(format!(
                    "{MATCH_FILE} does not record a match on bindings.jd_prompt_hash with a Vani commit"
                ));
            }
            Ok(Branch::VaniHeaderVerified {
                summary,
                prompt_hash: hash.to_owned(),
                vani_commit: commit.to_owned(),
                summary_file_sha256: sha,
            })
        }
        other => Err(format!(
            "--context-branch {other:?}: vani_header_verified or bare_unverified"
        )),
    }
}

/// One eval line: where it is, its posting text, and (val) its reference per slot.
pub struct EvalLine {
    pub source: String,
    pub line: usize,
    pub title: String,
    pub location: String,
    pub description: String,
    pub stratum: Option<String>,
    /// Slot -> the Sonnet reading's option index (only slots with a reading).
    pub refs: BTreeMap<String, usize>,
}

/// Whether eval descriptions are redacted identically to training descriptions before rendering
/// (`HANDOFF/job-model-lora-quick2-2026-11-19.md` evaluation hygiene).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvalRedactionPolicy {
    /// Legacy behaviour: pass raw eval descriptions unchanged (preserves frozen replays).
    None,
    /// Apply `qd_prep::vani_pool::screen_eval_text` (`qd_prep::redact::redact`) to every eval
    /// description so train and eval share the exact same PII/identifier redaction transform.
    #[default]
    UnifiedWithTrain,
}

/// Cross-arm prompt alignment check: verifies that two arms rendered the same slot with the
/// same prompt frame (header + options + suffix) and token budget so arm comparisons do not
/// confound model differences with prompt drift.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptAlignment {
    pub slot: String,
    pub frame_sha256: String,
    pub max_tokens: usize,
    pub redaction: EvalRedactionPolicy,
}

/// Fingerprint the prompt frame for `(spec, summary, redaction)` so two evaluation arms can
/// assert they share identical framing and redaction before scoring.
pub fn prompt_alignment_fingerprint(
    spec: &Spec,
    summary: &str,
    redaction: EvalRedactionPolicy,
) -> PromptAlignment {
    let probe_wire = wire_request(spec, "__ALIGNMENT_PROBE__");
    let frame_material = format!(
        "slot={}|task={}|q={}|opts={:?}|summary={}|max_tokens={}|redaction={:?}|wire={}",
        spec.slot,
        spec.task,
        spec.question,
        spec.options,
        summary,
        MAX_TOKENS,
        redaction,
        probe_wire
    );
    PromptAlignment {
        slot: spec.slot.clone(),
        frame_sha256: sha256_hex(frame_material.as_bytes()),
        max_tokens: MAX_TOKENS,
        redaction,
    }
}

/// Refuse cross-arm comparisons whose prompt framing or redaction policies disagree.
pub fn verify_prompt_alignment(
    arm_a_name: &str,
    arm_a: &PromptAlignment,
    arm_b_name: &str,
    arm_b: &PromptAlignment,
) -> Result<(), String> {
    if arm_a.slot != arm_b.slot {
        return Err(format!(
            "prompt alignment mismatch: {arm_a_name} slot `{}` != {arm_b_name} slot `{}`",
            arm_a.slot, arm_b.slot
        ));
    }
    if arm_a.redaction != arm_b.redaction {
        return Err(format!(
            "prompt alignment mismatch on slot `{}`: {arm_a_name} redaction {:?} != {arm_b_name} redaction {:?}",
            arm_a.slot, arm_a.redaction, arm_b.redaction
        ));
    }
    if arm_a.frame_sha256 != arm_b.frame_sha256 || arm_a.max_tokens != arm_b.max_tokens {
        return Err(format!(
            "prompt alignment mismatch on slot `{}`: {arm_a_name} frame {} (max_tokens={}) != {arm_b_name} frame {} (max_tokens={})",
            arm_a.slot, arm_a.frame_sha256, arm_a.max_tokens, arm_b.frame_sha256, arm_b.max_tokens
        ));
    }
    Ok(())
}

/// The eval lines of one file: uniform-sample `career.jd_triage` lines; per slot, only lines with
/// a Sonnet teacher reading (the heads' eval rows, load.rs). Descriptions are screened with
/// `qd_prep::vani_pool::screen_eval_text` (`EvalRedactionPolicy::UnifiedWithTrain`) to match
/// training. Errors name the line, never a value.
pub fn eval_lines(rel: &str, body: &[u8], specs: &[Spec]) -> Result<Vec<EvalLine>, String> {
    eval_lines_with_redaction(rel, body, specs, EvalRedactionPolicy::UnifiedWithTrain)
}

/// [`eval_lines`] with an explicit [`EvalRedactionPolicy`]. Under
/// [`EvalRedactionPolicy::UnifiedWithTrain`], each line's `description` is passed through
/// `qd_prep::redact::redact` so eval text undergoes the identical redaction applied to training
/// pools.
pub fn eval_lines_with_redaction(
    rel: &str,
    body: &[u8],
    specs: &[Spec],
    redaction: EvalRedactionPolicy,
) -> Result<Vec<EvalLine>, String> {
    let text = std::str::from_utf8(body).map_err(|_| format!("{rel}: not UTF-8"))?;
    let mut out = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let at = format!("{rel} line {}", i + 1);
        let v: Value = serde_json::from_str(raw).map_err(|_| format!("{at}: not JSON"))?;
        if v["task"].as_str() != Some(JD_TASK) {
            return Err(format!("{at}: not a career.jd_triage line"));
        }
        if v["uniform_sample"].as_bool() != Some(true) {
            continue;
        }
        let mut refs = BTreeMap::new();
        if let Some(m) = sonnet_slots(&v) {
            for spec in specs {
                if let Some(r) = m.get(&spec.slot) {
                    let name = r.as_str().ok_or(format!("{at}: a non-string reading"))?;
                    let o = spec
                        .options
                        .iter()
                        .position(|x| x == name)
                        .ok_or(format!("{at}: a reading outside the fixture's options"))?;
                    refs.insert(spec.slot.clone(), o);
                }
            }
        }
        if refs.is_empty() {
            continue;
        }
        let field = |k: &str| {
            v[k].as_str()
                .map(str::to_owned)
                .ok_or(format!("{at}: no string {k}"))
        };
        let title = field("title")?;
        let location = field("location")?;
        let raw_description = field("description")?;
        let description = match redaction {
            EvalRedactionPolicy::None => raw_description,
            EvalRedactionPolicy::UnifiedWithTrain => {
                qd_prep::vani_pool::screen_eval_text(&raw_description).text
            }
        };
        // Refused under every redaction policy: a line whose text still carries PII or a
        // credential-shaped string after the policy ran never reaches a prompt.
        for (name, val) in [
            ("title", title.as_str()),
            ("location", location.as_str()),
            ("description", description.as_str()),
        ] {
            let kinds = qd_prep::redact::residual(val);
            if !kinds.is_empty() {
                return Err(format!("{at}: {name} carries residual PII ({kinds:?})"));
            }
            if qd_prep::code_screen::secret_like_prefix(val).is_some() {
                return Err(format!("{at}: {name} carries a credential-shaped string"));
            }
        }
        out.push(EvalLine {
            source: rel.to_owned(),
            line: i + 1,
            title,
            location,
            description,
            stratum: v["stratum"].as_str().map(str::to_owned),
            refs,
        });
    }
    Ok(out)
}

/// Read a file whose sha256 is pinned, bounded.
pub fn read_pinned(path: &Path, want: &str) -> Result<Vec<u8>, String> {
    let len = std::fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    if len > MAX_LINES_BYTES {
        return Err(format!("{}: {len} bytes is over the bound", path.display()));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let got = sha256_hex(&bytes);
    if got != want {
        return Err(format!(
            "{} hashes to {got}, not its pin {want}",
            path.display()
        ));
    }
    Ok(bytes)
}

/// Per-slot prompt counts, printed and ledgered beside every arm d number.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    pub rows: usize,
    pub byte_cut: usize,
    pub frame_cut: usize,
    pub context_added_token: usize,
    pub longest_prompt: usize,
}

impl Counts {
    pub fn add(&mut self, p: &Prompt) {
        self.rows += 1;
        self.byte_cut += usize::from(p.byte_cut);
        self.frame_cut += usize::from(p.frame_cut);
        self.context_added_token += usize::from(p.context_added_token);
        self.longest_prompt = self.longest_prompt.max(p.ids.len());
    }

    pub fn json(&self) -> Value {
        json!({"rows": self.rows, "byte_cut": self.byte_cut, "frame_cut": self.frame_cut,
               "context_added_token": self.context_added_token,
               "longest_prompt_tokens": self.longest_prompt})
    }
}

/// One slot's prompts over `lines` with explicit prompt template and redaction mode.
pub fn slot_prompts_unified(
    tok: &tokenizers::Tokenizer,
    added: &HashSet<u32>,
    spec: &Spec,
    lines: &[EvalLine],
    prompt_mode: &PromptMode,
    redaction: RedactionMode,
) -> Result<(Vec<(usize, Prompt)>, Counts), String> {
    let mut out = Vec::new();
    let mut counts = Counts::default();
    for (i, l) in lines.iter().enumerate() {
        if !l.refs.contains_key(&spec.slot) {
            continue;
        }
        let p = build_prompt_unified(
            tok,
            added,
            spec,
            &l.title,
            &l.location,
            &l.description,
            prompt_mode,
            redaction,
        )
        .map_err(|r| format!("{} line {} slot {}: {r}", l.source, l.line, spec.slot))?;
        counts.add(&p);
        out.push((i, p));
    }
    Ok((out, counts))
}

/// One slot's prompts over `lines`: (line index, prompt). Every eval line with a reading for the
/// slot gets a prompt; a refused prompt refuses the run (no row is dropped).
pub fn slot_prompts(
    tok: &tokenizers::Tokenizer,
    added: &HashSet<u32>,
    spec: &Spec,
    lines: &[EvalLine],
    summary: &str,
) -> Result<(Vec<(usize, Prompt)>, Counts), String> {
    let mode = if summary.is_empty() {
        PromptMode::Bare
    } else {
        PromptMode::Summary(summary.to_owned())
    };
    slot_prompts_unified(tok, added, spec, lines, &mode, RedactionMode::Raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_specs() -> Vec<Spec> {
        vec![Spec {
            slot: "role_fit".into(),
            task: "career.jd_role_fit".into(),
            question: "Classify role fit.".into(),
            options: vec!["strong_fit".into(), "mismatch".into()],
        }]
    }

    /// The refusal `eval_lines` gives for `bytes`; panics if it admitted them instead.
    fn refusal(bytes: &[u8], specs: &[Spec]) -> String {
        let Err(e) = eval_lines("val.jsonl", bytes, specs) else {
            panic!("eval_lines admitted a row it should have refused");
        };
        e
    }

    fn eval_row(title: &str, location: &str, description: &str) -> Vec<u8> {
        let line = json!({
            "task": JD_TASK,
            "uniform_sample": true,
            "title": title,
            "location": location,
            "description": description,
            "readers": [{
                "tier": "sonnet",
                "source": "teacher_store",
                "slots": {"role_fit": "strong_fit"}
            }]
        });
        format!("{line}\n").into_bytes()
    }

    #[test]
    fn eval_lines_redacts_description_and_screens_title_and_location() {
        let specs = test_specs();
        let ok = eval_lines(
            "val.jsonl",
            &eval_row(
                "Staff Systems Engineer",
                "Remote, US",
                "Build reliable systems. Contact jobs@acme.example or https://calendly.com/jane/30m",
            ),
            &specs,
        )
        .unwrap();
        assert_eq!(ok.len(), 1);
        assert!(ok[0].description.contains("[EMAIL]"));
        assert!(ok[0].description.contains("[URL]"));
        assert!(!ok[0].description.contains("jobs@acme.example"));

        let err_title = refusal(
            &eval_row("Recruiter: Jane Doe", "Remote", "Clean description text"),
            &specs,
        );
        assert!(err_title.contains("title") && err_title.contains("residual PII"));

        let err_loc = refusal(
            &eval_row(
                "Engineer",
                "Contact jobs@acme.example",
                "Clean description text",
            ),
            &specs,
        );
        assert!(err_loc.contains("location") && err_loc.contains("residual PII"));

        let err_secret = refusal(
            &eval_row(
                "Engineer",
                "Remote",
                "Token sk-ant-api03-1234567890abcdef1234567890abcdef1234567890",
            ),
            &specs,
        );
        assert!(err_secret.contains("description") && err_secret.contains("credential-shaped"));
    }
}
