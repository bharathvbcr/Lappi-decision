//! `career.kb_match` choice-slot contract, redaction guard, digest-hash binding, and scoring.
//!
//! Matches Vani's `internal/decide/kbmatch/kbmatch.go` contract:
//! - task: `career.kb_match`
//! - slot: `kb_match`
//! - four ordered options: `core`, `partial`, `adjacent`, `unrelated` (plus reserved `noul` row -> 5 probe rows)
//! - owner sections (`JOB SEEKER'S TARGET ROLES:` and `JOB SEEKER'S EXPERIENCE:`) sit before
//!   `JOB POSTING:` and must carry zero residual identifying terms before inference runs.
//! - full-precision f32 choice head bound to the redacted experience digest's SHA-256 hash,
//!   calibrated through [`CalibrationTable::lookup_named_slot`] so `kb_match` never shares a
//!   `choice:5` entry with `sponsorship`, `work_mode`, or `domain_fit`.

use crate::calibration::CalibrationTable;
use crate::caller_record::secret_like_prefix;
use crate::choice_head::{DTYPE_F32, SlotScore};
use crate::refusal::Refusal;
use crate::schema::{DecisionRequest, RESERVED_NOUL_ROWS, SlotSpec};

/// Task ID matching Vani's `kbmatch.Task`.
pub const KB_MATCH_TASK: &str = "career.kb_match";
/// Slot name matching Vani's `kbmatch.Slot`.
pub const KB_MATCH_SLOT: &str = "kb_match";
/// Ordered options matching Vani's `jobinsight.KBMatchOrder`.
pub const KB_MATCH_OPTIONS: [&str; 4] = ["core", "partial", "adjacent", "unrelated"];
/// Probe rows for `kb_match`: 4 options + 1 reserved `noul` row.
pub const KB_MATCH_PROBE_ROWS: usize = KB_MATCH_OPTIONS.len() + RESERVED_NOUL_ROWS;
/// Maximum redacted full digest size in bytes (matching Vani's `MaxDigestBytes`).
pub const MAX_DIGEST_BYTES: usize = 6 << 10;
/// Maximum redacted compact digest size in bytes (matching Vani's `MaxCompactBytes`).
pub const MAX_COMPACT_BYTES: usize = 2 << 10;

const HEADER_TARGET: &str = "JOB SEEKER'S TARGET ROLES:\n";
const HEADER_EXP_FULL: &str = "\n\nJOB SEEKER'S EXPERIENCE:\n";
const HEADER_EXP_COMPACT: &str = "\n\nJOB SEEKER'S EXPERIENCE (stack terms and entry titles):\n";
const HEADER_FOCUS: &str =
    "\nTHE JOB SEEKER'S EXPERIENCE CLOSEST TO THIS POSTING (picked by an embedding model):\n";
const HEADER_POSTING: &str = "\nJOB POSTING:\n";

const IDENTIFYING_PHRASES: [&str; 9] = [
    "h1b",
    "h-1b",
    "green card",
    "us citizen",
    "u.s. citizen",
    "work authorization",
    "visa status",
    "social security",
    "ssn",
];

/// Extracted owner sections from a `career.kb_match` context (everything before `JOB POSTING:`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnerSections<'a> {
    pub owner_block: &'a str,
    pub target_summary: &'a str,
    pub experience_digest: &'a str,
    pub focus_lines: Option<&'a str>,
    pub compact_mode: bool,
}

/// Verified `career.kb_match` request binding computed before inference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KbMatchBinding {
    /// Lowercase hex SHA-256 of the redacted experience digest text.
    pub digest_sha256: String,
    /// True when the request used the compact digest + embedding focus lines layout.
    pub compact_mode: bool,
}

/// SHA-256 hex digest of a redacted experience digest (matching Vani's `Digest.SHA256`).
pub fn digest_sha256(digest_text: &str) -> String {
    crate::hex(&crate::sha256(digest_text.as_bytes()))
}

/// Parse the owner sections from a `career.kb_match` context string.
///
/// Fails closed if the owner experience section or `JOB POSTING:` boundary is missing, or if the
/// digest is empty or exceeds the bounded cap.
pub fn extract_owner_sections(context: &str) -> Result<OwnerSections<'_>, Refusal> {
    let Some((owner_block, _posting)) = context.split_once(HEADER_POSTING) else {
        return Err(Refusal::MalformedRequest {
            detail: "career.kb_match context is missing the `JOB POSTING:` boundary".into(),
        });
    };
    let (target_raw, rest, compact_mode) =
        if let Some((before, after)) = owner_block.split_once(HEADER_EXP_FULL) {
            (before, after, false)
        } else if let Some((before, after)) = owner_block.split_once(HEADER_EXP_COMPACT) {
            (before, after, true)
        } else {
            return Err(Refusal::MalformedRequest {
                detail: "career.kb_match context is missing the `JOB SEEKER'S EXPERIENCE:` section"
                    .into(),
            });
        };
    let target_summary = target_raw.strip_prefix(HEADER_TARGET).unwrap_or(target_raw);
    let (experience_digest, focus_lines) = if compact_mode {
        if let Some((compact, focus)) = rest.split_once(HEADER_FOCUS) {
            (compact, Some(focus))
        } else {
            (rest, None)
        }
    } else {
        (rest, None)
    };
    if crate::is_blank(experience_digest) {
        return Err(Refusal::MalformedRequest {
            detail: "career.kb_match experience digest is empty".into(),
        });
    }
    let cap = if compact_mode {
        MAX_COMPACT_BYTES
    } else {
        MAX_DIGEST_BYTES
    };
    if experience_digest.len() > cap {
        return Err(Refusal::MalformedRequest {
            detail: format!(
                "career.kb_match experience digest is {} bytes, over cap of {cap}",
                experience_digest.len()
            ),
        });
    }
    Ok(OwnerSections {
        owner_block,
        target_summary,
        experience_digest,
        focus_lines,
        compact_mode,
    })
}

fn has_residual_email(text: &str) -> bool {
    if text
        .chars()
        .any(|c| matches!(c, '@' | '\u{ff20}' | '\u{fe6b}'))
    {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    for marker in ["[at]", "(at)", "{at}", "<at>"] {
        if lower.contains(marker) {
            return true;
        }
    }
    false
}

fn has_residual_phone(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_digit() || c == '+' || c == '(' {
            let start = i;
            let mut digits = 0usize;
            let mut sep_count = 0usize;
            let mut has_paren_or_plus = c == '+' || c == '(';
            let mut prev_sep = false;
            while i < chars.len() && i - start < 24 {
                let ch = chars[i];
                if ch.is_ascii_digit() {
                    digits += 1;
                    prev_sep = false;
                } else if matches!(ch, ' ' | '-' | '.' | '(' | ')' | '+') {
                    if ch == '+' || ch == '(' || ch == ')' {
                        has_paren_or_plus = true;
                    }
                    if !prev_sep && digits > 0 {
                        sep_count += 1;
                    }
                    prev_sep = true;
                } else {
                    break;
                }
                i += 1;
            }
            // Match 10-15 digit phone runs, avoiding 6-digit salary ranges like 120000-150000.
            let slice: String = chars[start..i].iter().collect();
            let looks_like_salary_range = !has_paren_or_plus
                && slice.contains('-')
                && slice.split('-').count() == 2
                && slice.split('-').all(|p| {
                    let t = p.trim();
                    (5..=6).contains(&t.len()) && t.chars().all(|ch| ch.is_ascii_digit())
                });
            if (10..=15).contains(&digits)
                && !looks_like_salary_range
                && (has_paren_or_plus || sep_count >= 2 || (digits == 10 && sep_count == 0))
            {
                return true;
            }
        } else {
            i += 1;
        }
    }
    false
}

fn has_residual_url(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("linkedin.com/in/")
        || lower.contains("github.com/")
}

fn contains_word_ci(haystack_lower: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return false;
    }
    let bytes = haystack_lower.as_bytes();
    let nlen = needle_lower.len();
    let mut from = 0;
    while let Some(pos) = haystack_lower[from..].find(needle_lower) {
        let start = from + pos;
        let end = start + nlen;
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

/// Check owner text (target summary + experience digest + optional focus lines) for residual
/// identifying terms. Returns static category names on failure and never echoes owner text.
pub fn check_owner_redaction(
    owner_text: &str,
    extra_identifying_terms: &[&str],
) -> Result<(), Vec<&'static str>> {
    let mut kinds = Vec::new();
    if has_residual_email(owner_text) {
        kinds.push("email");
    }
    if has_residual_phone(owner_text) {
        kinds.push("phone");
    }
    if has_residual_url(owner_text) {
        kinds.push("url");
    }
    if secret_like_prefix(owner_text).is_some() {
        kinds.push("credential");
    }
    let lower = owner_text.to_ascii_lowercase();
    if IDENTIFYING_PHRASES
        .iter()
        .any(|phrase| contains_word_ci(&lower, phrase))
    {
        kinds.push("identifying_phrase");
    }
    if extra_identifying_terms
        .iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .any(|term| contains_word_ci(&lower, &term))
    {
        kinds.push("identifying_term");
    }
    if kinds.is_empty() { Ok(()) } else { Err(kinds) }
}

/// Validate a `career.kb_match` request before inference:
/// 1. Slot contract: single choice slot `kb_match` with ordered options `["core", "partial", "adjacent", "unrelated"]`.
/// 2. Owner section structure and bounded digest size.
/// 3. Fail-closed redaction check over owner text (never the job posting).
/// 4. Returns the computed `digest_sha256` binding.
pub fn admit_kb_match_request(request: &DecisionRequest) -> Result<KbMatchBinding, Refusal> {
    admit_kb_match_request_with_terms(request, &[])
}

/// Like [`admit_kb_match_request`], with additional caller-supplied identifying terms to refuse.
pub fn admit_kb_match_request_with_terms(
    request: &DecisionRequest,
    extra_identifying_terms: &[&str],
) -> Result<KbMatchBinding, Refusal> {
    if request.task != KB_MATCH_TASK {
        return Err(Refusal::MalformedRequest {
            detail: format!("expected task {KB_MATCH_TASK:?}, got {:?}", request.task),
        });
    }
    if request.slots.len() != 1 {
        return Err(Refusal::MalformedRequest {
            detail: format!(
                "career.kb_match expects exactly 1 slot ({KB_MATCH_SLOT:?}), got {}",
                request.slots.len()
            ),
        });
    }
    match &request.slots[0] {
        SlotSpec::Choice { name, options } if name == KB_MATCH_SLOT => {
            let got: Vec<&str> = options.iter().map(String::as_str).collect();
            if got.as_slice() != KB_MATCH_OPTIONS.as_slice() {
                return Err(Refusal::MalformedRequest {
                    detail: format!(
                        "career.kb_match slot options must be {KB_MATCH_OPTIONS:?}, got {got:?}"
                    ),
                });
            }
        }
        other => {
            return Err(Refusal::MalformedRequest {
                detail: format!(
                    "career.kb_match expects choice slot {KB_MATCH_SLOT:?}, got {:?}",
                    other.name()
                ),
            });
        }
    }
    let context_str =
        std::str::from_utf8(request.context.as_bytes()).map_err(|e| Refusal::ContextNotUtf8 {
            offset: e.valid_up_to(),
            invalid_len: e.error_len().unwrap_or(1),
        })?;
    let sections = extract_owner_sections(context_str)?;
    if let Err(kinds) = check_owner_redaction(sections.owner_block, extra_identifying_terms) {
        return Err(Refusal::MalformedRequest {
            detail: format!(
                "career.kb_match refused: residual identifying terms survived redaction ({})",
                kinds.join(", ")
            ),
        });
    }
    Ok(KbMatchBinding {
        digest_sha256: digest_sha256(sections.experience_digest),
        compact_mode: sections.compact_mode,
    })
}

/// Full-precision choice head for `career.kb_match`, bound to a redacted KB digest SHA-256.
#[derive(Clone, Debug)]
pub struct KbMatchHead {
    pub rows: usize,
    pub hidden: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub dtype: String,
    /// Required SHA-256 hex digest of the full redacted knowledge-base digest (`d.Text`).
    pub digest_sha256: String,
    /// Optional SHA-256 hex digest of the compact redacted knowledge-base digest (`d.Compact`)
    /// used when Vani sends compact+focus requests.
    pub compact_digest_sha256: Option<String>,
}

impl KbMatchHead {
    /// Fail closed unless this head is full-precision f32, shaped for the 5 `kb_match` probe rows,
    /// finite, and bound to `expected_digest_sha256` for the request mode (`compact_mode`).
    ///
    /// Full-digest requests (`compact_mode == false`) verify against `self.digest_sha256`.
    /// Compact+focus requests (`compact_mode == true`) verify against `self.compact_digest_sha256`
    /// and fail closed if `compact_digest_sha256` is absent, empty, or mismatched.
    pub fn bind(&self, expected_digest_sha256: &str, compact_mode: bool) -> Result<(), String> {
        if self.dtype != DTYPE_F32 {
            return Err(format!(
                "{KB_MATCH_SLOT}: dtype {:?} is not full precision",
                self.dtype
            ));
        }
        if self.rows != KB_MATCH_PROBE_ROWS {
            return Err(format!(
                "{KB_MATCH_SLOT}: head has {} rows, expected {KB_MATCH_PROBE_ROWS}",
                self.rows
            ));
        }
        if self.hidden == 0 {
            return Err(format!("{KB_MATCH_SLOT}: empty head"));
        }
        if self.weight.len() != self.rows * self.hidden || self.bias.len() != self.rows {
            return Err(format!(
                "{KB_MATCH_SLOT}: weight has {} values and bias {}, the shape is {} by {}",
                self.weight.len(),
                self.bias.len(),
                self.rows,
                self.hidden
            ));
        }
        if self.weight.iter().any(|v| !v.is_finite()) || self.bias.iter().any(|v| !v.is_finite()) {
            return Err(format!("{KB_MATCH_SLOT}: a weight is non-finite"));
        }
        if self.digest_sha256.is_empty() {
            return Err(format!("{KB_MATCH_SLOT}: head digest sha256 is empty"));
        }
        if compact_mode {
            let Some(head_compact) = self
                .compact_digest_sha256
                .as_deref()
                .filter(|s| !s.is_empty())
            else {
                return Err(format!(
                    "{KB_MATCH_SLOT}: compact digest sha256 is not bound on head (request {expected_digest_sha256:?})"
                ));
            };
            if expected_digest_sha256.is_empty() || head_compact != expected_digest_sha256 {
                return Err(format!(
                    "{KB_MATCH_SLOT}: compact digest sha256 does not match (head {head_compact:?}, request {expected_digest_sha256:?})"
                ));
            }
        } else if expected_digest_sha256.is_empty() || self.digest_sha256 != expected_digest_sha256
        {
            return Err(format!(
                "{KB_MATCH_SLOT}: digest sha256 does not match (head {:?}, request {:?})",
                self.digest_sha256, expected_digest_sha256
            ));
        }
        Ok(())
    }

    /// Raw unscaled logits accumulated in f64 and rounded once to f32.
    pub fn logits(&self, vector: &[f32]) -> Result<Vec<f32>, String> {
        if vector.len() != self.hidden {
            return Err(format!(
                "{KB_MATCH_SLOT}: the posting vector has {} values, the head width is {}",
                vector.len(),
                self.hidden
            ));
        }
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let row = &self.weight[r * self.hidden..(r + 1) * self.hidden];
            let mut acc = f64::from(self.bias[r]);
            for (w, x) in row.iter().zip(vector) {
                acc += f64::from(*w) * f64::from(*x);
            }
            let y = acc as f32;
            if !y.is_finite() {
                return Err(format!("{KB_MATCH_SLOT}: logit {r} is {y}"));
            }
            out.push(y);
        }
        Ok(out)
    }
}

/// Score a `career.kb_match` posting vector through its bound full-precision head and isolated
/// per-slot calibration entry (`by_slot["kb_match"]`).
pub fn score_kb_match(
    head: &KbMatchHead,
    vector: &[f32],
    table: &CalibrationTable,
    expected_digest_sha256: &str,
    compact_mode: bool,
) -> Result<SlotScore, String> {
    head.bind(expected_digest_sha256, compact_mode)?;
    let entry = table
        .lookup_named_slot(KB_MATCH_SLOT, head.rows)
        .map_err(|e| e.to_string())?;
    let logits = head.logits(vector)?;
    Ok(SlotScore {
        slot: KB_MATCH_SLOT.to_owned(),
        logits,
        temperature: entry.temperature,
        // The posting vector the head read, as the job-choice heads report it, so a configured
        // feature_ood detector scores kb_match on the same features.
        final_hidden_row: Some(vector.to_vec()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answer::{AnswerContext, answer};
    use crate::backend::{
        BackendIdentity, DecisionBackend, DecodeMode, Logits, PrefillHandle, SlotQuery,
        StateBuffer, StateSnapshot,
    };
    use crate::calibration::{CalibrationEntry, CalibrationTable};
    use crate::context::Context;
    use crate::refusal::{BackendError, QdError};
    use crate::registry::HeadRegistry;
    use crate::render::RenderCaps;
    use crate::schema::{Route, SlotValue};

    const CLEAN_DIGEST: &str = "Rust, Metal, GPU kernels, distributed systems\n\
- Systems Engineer\n\
    * Built local Metal inference kernels and calibrated decision runtimes.\n";

    fn clean_context(digest: &str) -> String {
        format!(
            "JOB SEEKER'S TARGET ROLES:\nStaff Systems / ML Infrastructure Engineer\n\n\
             JOB SEEKER'S EXPERIENCE:\n{digest}\n\
             JOB POSTING:\nTitle: Staff ML Systems Engineer\nLocation: Remote\n\n\
             Build local GPU inference runtimes. Contact recruiter@company.com or 415-555-0199."
        )
    }

    fn kb_request(context: &str) -> DecisionRequest {
        DecisionRequest {
            schema_version: 1,
            task: KB_MATCH_TASK.into(),
            route: Route::Generic,
            context: Context::from_bytes(context.as_bytes().to_vec()),
            question: "Pick how close the work is.".into(),
            slots: vec![SlotSpec::Choice {
                name: KB_MATCH_SLOT.into(),
                options: KB_MATCH_OPTIONS.iter().map(|s| (*s).to_owned()).collect(),
            }],
            expect: Default::default(),
        }
    }

    struct StubKbBackend {
        identity: BackendIdentity,
        head: KbMatchHead,
        table: CalibrationTable,
        posting: Vec<f32>,
    }

    impl DecisionBackend for StubKbBackend {
        fn identity(&self) -> &BackendIdentity {
            &self.identity
        }

        fn prefill(&self, prompt: &str) -> Result<PrefillHandle, BackendError> {
            Ok(PrefillHandle {
                backend: self.identity.name.clone(),
                prompt_digest: crate::sha256(prompt.as_bytes()),
                token_count: 16,
                state: StateBuffer::from_bytes(vec![1, 2, 3, 4]),
            })
        }

        fn snapshot(&self, handle: &PrefillHandle) -> Result<StateSnapshot, BackendError> {
            Ok(StateSnapshot {
                backend: handle.backend.clone(),
                prompt_digest: handle.prompt_digest,
                token_count: handle.token_count,
                state: handle.state.clone(),
            })
        }

        fn decode_slot(
            &self,
            _snapshot: &mut StateSnapshot,
            _query: &SlotQuery<'_>,
            _mode: DecodeMode,
        ) -> Result<Logits, BackendError> {
            Err(BackendError::Unavailable {
                detail: "stub uses kb_match head".into(),
            })
        }

        fn pooled_features(&self, _snapshot: &StateSnapshot) -> Result<Vec<f32>, BackendError> {
            Ok(self.posting.clone())
        }

        fn score_kb_match(
            &self,
            _snapshot: &StateSnapshot,
            digest_sha256: &str,
            compact_mode: bool,
        ) -> Result<SlotScore, BackendError> {
            score_kb_match(
                &self.head,
                &self.posting,
                &self.table,
                digest_sha256,
                compact_mode,
            )
            .map_err(|detail| BackendError::DecodeFailed { detail })
        }
    }

    fn kb_table() -> CalibrationTable {
        CalibrationTable::new("kb-test").with_slot(
            KB_MATCH_SLOT,
            CalibrationEntry {
                temperature: 1.0,
                conformal_quantile: 0.2,
                noul_margin: 0.1,
                ..Default::default()
            },
        )
    }

    fn stub_identity() -> BackendIdentity {
        BackendIdentity {
            name: "stub-kb".into(),
            tokenizer_hash: "tok".into(),
            weight_hash: "weights".into(),
            head_hash: "heads".into(),
            label_set_hash: "labels".into(),
            calibration_hash: kb_table().hash(),
            is_model: true,
            state_host_visible: true,
        }
    }

    fn make_head(bias: [f32; 5], digest: &str) -> KbMatchHead {
        make_head_with_compact(bias, digest, None)
    }

    fn make_head_with_compact(
        bias: [f32; 5],
        digest: &str,
        compact_digest: Option<&str>,
    ) -> KbMatchHead {
        KbMatchHead {
            rows: KB_MATCH_PROBE_ROWS,
            hidden: 2,
            weight: vec![0.0; KB_MATCH_PROBE_ROWS * 2],
            bias: bias.to_vec(),
            dtype: DTYPE_F32.into(),
            digest_sha256: digest.into(),
            compact_digest_sha256: compact_digest.map(str::to_owned),
        }
    }

    const CLEAN_COMPACT: &str = "Rust, Metal, GPU kernels, distributed systems\n\
- Systems Engineer\n";

    fn compact_focus_context(compact: &str, focus: &str) -> String {
        format!(
            "JOB SEEKER'S TARGET ROLES:\nStaff Systems / ML Infrastructure Engineer\n\n\
             JOB SEEKER'S EXPERIENCE (stack terms and entry titles):\n{compact}\n\
             THE JOB SEEKER'S EXPERIENCE CLOSEST TO THIS POSTING (picked by an embedding model):\n{focus}\n\
             JOB POSTING:\nTitle: Staff ML Systems Engineer\nLocation: Remote\n\n\
             Build local GPU inference runtimes. Contact recruiter@company.com or 415-555-0199."
        )
    }

    #[test]
    fn clean_request_admits_and_ignores_employer_contact_in_posting() {
        let ctx = clean_context(CLEAN_DIGEST);
        let req = kb_request(&ctx);
        let binding = admit_kb_match_request(&req).unwrap();
        assert_eq!(binding.digest_sha256, digest_sha256(CLEAN_DIGEST));
        assert!(!binding.compact_mode);
    }

    #[test]
    fn residual_identifying_terms_in_owner_sections_are_refused_before_inference() {
        let bad_digests = [
            ("email", "Contact alice@example.com for details\n"),
            ("obfuscated email", "Contact alice [at] example.com\n"),
            ("phone", "Call 415-555-0199 for references\n"),
            ("url", "Profile: https://linkedin.com/in/alice\n"),
            ("visa", "Requires H-1B transfer for roles\n"),
            ("secret", "Token sk-ant-1234567890abcdef\n"),
        ];
        for (label, bad) in bad_digests {
            let ctx = clean_context(bad);
            let req = kb_request(&ctx);
            let err = admit_kb_match_request(&req).unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains("residual identifying terms"),
                "{label}: unexpected error {msg}"
            );
            assert!(
                !msg.contains("alice") && !msg.contains("415-555-0199"),
                "{label}: refusal must not echo owner text: {msg}"
            );
        }
    }

    #[test]
    fn answer_returns_calibrated_options_and_noul_and_refuses_digest_mismatch() {
        let ctx = clean_context(CLEAN_DIGEST);
        let req = kb_request(&ctx);
        let digest = digest_sha256(CLEAN_DIGEST);
        let table = kb_table();
        let registry = HeadRegistry::new();
        let caps = RenderCaps::default();

        for (idx, expected) in KB_MATCH_OPTIONS.iter().enumerate() {
            let mut bias = [-2.0f32; 5];
            bias[idx] = 4.0;
            let backend = StubKbBackend {
                identity: stub_identity(),
                head: make_head(bias, &digest),
                table: table.clone(),
                posting: vec![1.0, 0.5],
            };
            let actx = AnswerContext {
                backend: &backend,
                calibration: &table,
                registry: &registry,
                caps: &caps,
                deadline: None,
                degraded: false,
                window: None,
            };
            let env = answer(&actx, &req).unwrap();
            let slot = &env.slots[KB_MATCH_SLOT];
            assert!(!slot.noul, "expected {expected} not noul");
            assert_eq!(slot.value, Some(SlotValue::Choice((*expected).to_owned())));
        }

        // Row 4 (noul) wins -> abstained.
        let backend_noul = StubKbBackend {
            identity: stub_identity(),
            head: make_head([-2.0, -2.0, -2.0, -2.0, 5.0], &digest),
            table: table.clone(),
            posting: vec![1.0, 0.5],
        };
        let actx_noul = AnswerContext {
            backend: &backend_noul,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        };
        let env_noul = answer(&actx_noul, &req).unwrap();
        assert!(env_noul.slots[KB_MATCH_SLOT].noul);

        // Digest hash mismatch fails closed.
        let backend_mismatch = StubKbBackend {
            identity: stub_identity(),
            head: make_head([4.0, -2.0, -2.0, -2.0, -2.0], "deadbeef"),
            table: table.clone(),
            posting: vec![1.0, 0.5],
        };
        let actx_mismatch = AnswerContext {
            backend: &backend_mismatch,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        };
        let err = answer(&actx_mismatch, &req).unwrap_err();
        assert!(
            matches!(err, QdError::Backend(BackendError::DecodeFailed { ref detail }) if detail.contains("digest sha256")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn non_f32_kb_match_head_is_refused() {
        let digest = digest_sha256(CLEAN_DIGEST);
        let mut head = make_head([1.0; 5], &digest);
        head.dtype = "int8".into();
        let err = score_kb_match(&head, &[1.0, 1.0], &kb_table(), &digest, false).unwrap_err();
        assert!(err.contains("full precision"), "{err}");
    }

    #[test]
    fn compact_focus_mode_binds_compact_digest_and_fails_closed_when_unbound_or_mismatched() {
        let focus = "- Systems Engineer: Built local Metal inference kernels.\n";
        let ctx = compact_focus_context(CLEAN_COMPACT, focus);
        let req = kb_request(&ctx);
        let binding = admit_kb_match_request(&req).unwrap();
        assert!(binding.compact_mode);
        assert_eq!(binding.digest_sha256, digest_sha256(CLEAN_COMPACT));

        let full_digest = digest_sha256(CLEAN_DIGEST);
        let compact_digest = digest_sha256(CLEAN_COMPACT);
        assert_ne!(full_digest, compact_digest);

        let table = kb_table();
        let registry = HeadRegistry::new();
        let caps = RenderCaps::default();

        // Bound compact_digest_sha256 scores compact+focus requests cleanly.
        let backend_ok = StubKbBackend {
            identity: stub_identity(),
            head: make_head_with_compact(
                [4.0, -2.0, -2.0, -2.0, -2.0],
                &full_digest,
                Some(&compact_digest),
            ),
            table: table.clone(),
            posting: vec![1.0, 0.5],
        };
        let actx_ok = AnswerContext {
            backend: &backend_ok,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        };
        let env = answer(&actx_ok, &req).unwrap();
        assert_eq!(
            env.slots[KB_MATCH_SLOT].value,
            Some(SlotValue::Choice("core".to_owned()))
        );

        // Full-digest request still verifies against digest_sha256 on the same head.
        let full_req = kb_request(&clean_context(CLEAN_DIGEST));
        let full_env = answer(&actx_ok, &full_req).unwrap();
        assert_eq!(
            full_env.slots[KB_MATCH_SLOT].value,
            Some(SlotValue::Choice("core".to_owned()))
        );

        // Compact+focus request fails closed when compact_digest_sha256 is absent.
        let backend_unbound = StubKbBackend {
            identity: stub_identity(),
            head: make_head([4.0, -2.0, -2.0, -2.0, -2.0], &full_digest),
            table: table.clone(),
            posting: vec![1.0, 0.5],
        };
        let actx_unbound = AnswerContext {
            backend: &backend_unbound,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        };
        let err = answer(&actx_unbound, &req).unwrap_err();
        assert!(
            matches!(err, QdError::Backend(BackendError::DecodeFailed { ref detail }) if detail.contains("compact digest sha256")),
            "expected fail-closed unbound compact digest error, got: {err:?}"
        );

        // Compact+focus request fails closed when compact_digest_sha256 mismatches.
        let backend_mismatch = StubKbBackend {
            identity: stub_identity(),
            head: make_head_with_compact(
                [4.0, -2.0, -2.0, -2.0, -2.0],
                &full_digest,
                Some("deadbeef"),
            ),
            table: table.clone(),
            posting: vec![1.0, 0.5],
        };
        let actx_mismatch = AnswerContext {
            backend: &backend_mismatch,
            calibration: &table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        };
        let err = answer(&actx_mismatch, &req).unwrap_err();
        assert!(
            matches!(err, QdError::Backend(BackendError::DecodeFailed { ref detail }) if detail.contains("compact digest sha256")),
            "expected fail-closed mismatched compact digest error, got: {err:?}"
        );

        // Redaction guard still refuses identifying terms in focus lines before inference.
        let leaky_ctx = compact_focus_context(
            CLEAN_COMPACT,
            "- Systems Engineer: Reach alice@example.com for details.\n",
        );
        let leaky_req = kb_request(&leaky_ctx);
        let err = admit_kb_match_request(&leaky_req).unwrap_err();
        assert!(err.to_string().contains("residual identifying terms"));
        assert!(!err.to_string().contains("alice"));
    }
}
