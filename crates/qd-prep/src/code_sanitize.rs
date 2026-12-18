//! AST-aware code sanitization boundary for training pools and preflight screening.
//!
//! One Rust owner for every Rust and Python code builder:
//! - **Secrets are never redacted in place.** Any match against
//!   [`qd_runtime::caller_record::secret_like_prefix`] rejects the entire row so partial tokens
//!   never reach training weights.
//! - **AST-scoped PII redaction.** Supported languages (`Rust`, `Go`, `Python`, `TypeScript`/TSX,
//!   `Swift`) are parsed with the workspace's pinned `tree-sitter` grammars; emails and phone
//!   numbers are replaced with `[EMAIL]` / `[PHONE]` **only** inside comment and string-literal
//!   AST nodes, leaving code decorators (`@MainActor`, `@dataclass`) and executable tokens
//!   untouched and keeping line counts unchanged so diff hunk spans remain aligned.
//! - **Fail-closed fallback.** Any file that fails to parse cleanly, retains residual PII after
//!   redaction, or is in an unsupported language containing PII is rejected whole.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::{Duration, Instant};

use qd_lang::{LangId, language_from_path};
use serde_json::{Value, json};
use tree_sitter::{Language, Node, Parser};

use crate::redact::{
    EMAIL_PLACEHOLDER, PHONE_PLACEHOLDER, digit, email_spans, keyword_before, phone_spans,
    replace_spans,
};

/// Maximum source size parsed by tree-sitter (matches `qd-mutate`'s `MAX_SOURCE_BYTES`).
pub const MAX_SOURCE_BYTES: usize = 10 * 1024 * 1024;
/// Wall-clock budget for a single tree-sitter parse.
const PARSE_BUDGET: Duration = Duration::from_secs(5);
/// Maximum AST depth allowed during iterative validation and span collection.
const MAX_TREE_DEPTH: usize = 400;
/// Maximum AST nodes visited per file.
const MAX_NODE_VISITS: usize = 4_000_000;
/// Maximum JSONL request line size for `qd-prep sanitize` (32 MiB to accommodate 10 MiB sources
/// with JSON escaping).
const MAX_BATCH_LINE_BYTES: usize = 32 * 1024 * 1024;

/// Output of a successful sanitization pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sanitized {
    pub text: String,
    pub emails_redacted: usize,
    pub phones_redacted: usize,
}

impl Sanitized {
    pub fn was_redacted(&self) -> bool {
        self.emails_redacted > 0 || self.phones_redacted > 0
    }
}

/// Why a source file or text record was rejected whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectReason {
    /// Matched `qd_runtime::caller_record::secret_like_prefix`. Never redacted in place.
    SecretLike(&'static str),
    /// Contained a NUL byte.
    NulByte,
    /// Exceeded `MAX_SOURCE_BYTES`.
    TooLarge,
    /// Failed to parse cleanly with tree-sitter (syntax errors, timeout, or depth/node bound).
    ParseFailed,
    /// Unsupported language containing PII (cannot AST-redact safely).
    UnsupportedLanguagePii(&'static str),
    /// Retained residual PII after redaction (e.g. inside executable identifiers or unredacted
    /// prose/diff).
    ResidualPii(&'static str),
}

impl RejectReason {
    /// Stable refusal histogram key for manifests and reports.
    pub fn key(self) -> &'static str {
        match self {
            RejectReason::SecretLike(_) => "secret_like",
            RejectReason::NulByte => "nul_byte",
            RejectReason::TooLarge => "file_too_large",
            RejectReason::ParseFailed => "parse_failed",
            RejectReason::UnsupportedLanguagePii(_) => "unsupported_language_pii",
            RejectReason::ResidualPii(_) => "residual_pii",
        }
    }
}

impl std::fmt::Display for RejectReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RejectReason::SecretLike(prefix) => write!(f, "secret_like:{prefix}"),
            RejectReason::NulByte => f.write_str("nul_byte"),
            RejectReason::TooLarge => f.write_str("file_too_large"),
            RejectReason::ParseFailed => f.write_str("parse_failed"),
            RejectReason::UnsupportedLanguagePii(kind) => {
                write!(f, "unsupported_language_pii:{kind}")
            }
            RejectReason::ResidualPii(kind) => write!(f, "residual_pii:{kind}"),
        }
    }
}

/// Cumulative redaction and rejection counts for pool manifests and reports.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SanitizeCounts {
    pub redacted_rows: u64,
    pub emails_redacted: u64,
    pub phones_redacted: u64,
    pub rejected: BTreeMap<String, u64>,
}

impl SanitizeCounts {
    pub fn record_ok(&mut self, s: &Sanitized) {
        if s.was_redacted() {
            self.redacted_rows += 1;
            self.emails_redacted += s.emails_redacted as u64;
            self.phones_redacted += s.phones_redacted as u64;
        }
    }

    pub fn record_reject(&mut self, reason: RejectReason) {
        *self.rejected.entry(reason.key().to_owned()).or_default() += 1;
    }

    pub fn add(&mut self, other: &SanitizeCounts) {
        self.redacted_rows += other.redacted_rows;
        self.emails_redacted += other.emails_redacted;
        self.phones_redacted += other.phones_redacted;
        for (k, v) in &other.rejected {
            *self.rejected.entry(k.clone()).or_default() += v;
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "redacted_rows": self.redacted_rows,
            "emails_redacted": self.emails_redacted,
            "phones_redacted": self.phones_redacted,
            "rejected_by_reason": self.rejected,
        })
    }
}

/// Return the pinned tree-sitter [`Language`] for `lang`, using the TSX dialect when `path_hint`
/// ends with `.tsx`.
fn grammar_for(lang: LangId, path_hint: Option<&str>) -> Language {
    match lang {
        LangId::Rust => tree_sitter_rust::LANGUAGE.into(),
        LangId::Go => tree_sitter_go::LANGUAGE.into(),
        LangId::Python => tree_sitter_python::LANGUAGE.into(),
        LangId::TypeScript => {
            if path_hint.is_some_and(|p| p.ends_with(".tsx")) {
                tree_sitter_typescript::LANGUAGE_TSX.into()
            } else {
                tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()
            }
        }
        LangId::Swift => tree_sitter_swift::LANGUAGE.into(),
    }
}

/// Whether `node.kind()` is a comment or string-literal text leaf/container whose interior may
/// safely have emails and phone numbers redacted without touching executable code or interpolated
/// expressions.
fn is_redactable_node(lang: LangId, kind: &str) -> bool {
    match lang {
        LangId::Rust => matches!(
            kind,
            "line_comment" | "block_comment" | "string_literal" | "raw_string_literal"
        ),
        LangId::Go => matches!(
            kind,
            "comment" | "interpreted_string_literal" | "raw_string_literal"
        ),
        LangId::Python => matches!(kind, "comment" | "string_content"),
        LangId::TypeScript => matches!(
            kind,
            "comment" | "html_comment" | "string_fragment" | "jsx_text"
        ),
        LangId::Swift => matches!(
            kind,
            "comment"
                | "multiline_comment"
                | "line_str_text"
                | "multi_line_str_text"
                | "raw_str_part"
        ),
    }
}

/// Detect code-safe residual PII in arbitrary text (source code, diffs, or examples).
///
/// Unlike [`crate::redact::residual`], this does **not** flag bare `@` tokens (such as Swift
/// `@MainActor`, Python `@dataclass`, TypeScript `@Injectable()`, or Rust `x @ 1..=5`) or bare
/// unbroken digit literals (such as `1000000000`) unless preceded by a phone keyword.
///
/// Returns `Some("email")` or `Some("phone")` on the first match, or `None` when clean.
pub fn residual_pii(text: &str) -> Option<&'static str> {
    let chars: Vec<char> = text.chars().collect();
    if !email_spans(&chars).is_empty() {
        return Some("email");
    }
    for (s, e) in phone_spans(&chars) {
        let formatted = chars[s..e].iter().any(|c| digit(*c).is_none());
        if formatted || keyword_before(&chars, s) {
            return Some("phone");
        }
    }
    None
}

/// Read-only secret + PII screen used by `qd-preflight`'s `secret_pii_screen` tier.
///
/// Returns `Some("secret")`, `Some("email")`, or `Some("phone")` if the text carries a
/// credential prefix or unredacted PII, or `None` when clean.
pub fn screen_text(text: &str) -> Option<&'static str> {
    if qd_runtime::caller_record::secret_like_prefix(text).is_some() {
        return Some("secret");
    }
    residual_pii(text)
}

/// Screen a JSON value recursively for secrets and residual PII (used by `swe_rebench_filter`).
pub fn screen_json_value(value: &Value) -> Result<(), RejectReason> {
    match value {
        Value::String(s) => {
            if let Some(prefix) = qd_runtime::caller_record::secret_like_prefix(s) {
                return Err(RejectReason::SecretLike(prefix));
            }
            if s.as_bytes().contains(&0) {
                return Err(RejectReason::NulByte);
            }
            if let Some(kind) = residual_pii(s) {
                return Err(RejectReason::ResidualPii(kind));
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                screen_json_value(item)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, v) in map {
                if let Some(prefix) = qd_runtime::caller_record::secret_like_prefix(k) {
                    return Err(RejectReason::SecretLike(prefix));
                }
                if let Some(kind) = residual_pii(k) {
                    return Err(RejectReason::ResidualPii(kind));
                }
                screen_json_value(v)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Screen non-AST text such as unified diffs (`commit_type.rs`) or commit subjects: hard-rejects
/// secrets and any residual PII without modifying the text.
pub fn sanitize_prose_or_diff(text: &str) -> Result<Sanitized, RejectReason> {
    if let Some(prefix) = qd_runtime::caller_record::secret_like_prefix(text) {
        return Err(RejectReason::SecretLike(prefix));
    }
    if text.as_bytes().contains(&0) {
        return Err(RejectReason::NulByte);
    }
    if let Some(kind) = residual_pii(text) {
        return Err(RejectReason::ResidualPii(kind));
    }
    Ok(Sanitized {
        text: text.to_owned(),
        emails_redacted: 0,
        phones_redacted: 0,
    })
}

/// Redact emails and phone numbers inside a single comment or string-literal slice.
///
/// Neither `email_spans` nor `phone_spans` matches across `\n` or `\r`, so line counts are
/// preserved identically.
fn redact_emails_and_phones(slice: &str) -> (String, usize, usize) {
    let chars: Vec<char> = slice.chars().collect();
    let emails = email_spans(&chars);
    let after_email = if emails.is_empty() {
        slice.to_owned()
    } else {
        replace_spans(&chars, &emails, EMAIL_PLACEHOLDER)
    };
    let chars2: Vec<char> = after_email.chars().collect();
    let phones = phone_spans(&chars2);
    let after_phone = if phones.is_empty() {
        after_email
    } else {
        replace_spans(&chars2, &phones, PHONE_PLACEHOLDER)
    };
    (after_phone, emails.len(), phones.len())
}

/// Sanitize a source file through the AST-aware redaction boundary.
///
/// 1. Any `SECRET_PREFIXES` match rejects the entire row immediately.
/// 2. NUL bytes and files exceeding `MAX_SOURCE_BYTES` reject the entire row.
/// 3. Unsupported languages (`lang == None`) reject if any PII is present, otherwise pass
///    unchanged.
/// 4. Supported languages are parsed with their pinned `tree-sitter` grammar. Unparseable files
///    (syntax errors, timeout, excessive depth/nodes) are rejected whole.
/// 5. Emails and phone numbers inside comment and string-literal AST nodes are redacted in place
///    with `[EMAIL]` / `[PHONE]` while keeping line counts unchanged.
/// 6. Post-redaction verification rejects the row if any residual PII remains anywhere in the
///    output.
pub fn sanitize_code(
    source: &str,
    lang: Option<LangId>,
    path_hint: Option<&str>,
) -> Result<Sanitized, RejectReason> {
    if let Some(prefix) = qd_runtime::caller_record::secret_like_prefix(source) {
        return Err(RejectReason::SecretLike(prefix));
    }
    if source.as_bytes().contains(&0) {
        return Err(RejectReason::NulByte);
    }
    if source.len() > MAX_SOURCE_BYTES {
        return Err(RejectReason::TooLarge);
    }

    let Some(lang) = lang else {
        if let Some(kind) = residual_pii(source) {
            return Err(RejectReason::UnsupportedLanguagePii(kind));
        }
        return Ok(Sanitized {
            text: source.to_owned(),
            emails_redacted: 0,
            phones_redacted: 0,
        });
    };

    let grammar = grammar_for(lang, path_hint);
    let mut parser = Parser::new();
    if parser.set_language(&grammar).is_err() {
        return Err(RejectReason::ParseFailed);
    }

    let deadline = Instant::now() + PARSE_BUDGET;
    let mut over_budget = false;
    let tree = {
        let mut cancel = |_: &tree_sitter::ParseState| -> bool {
            if Instant::now() >= deadline {
                over_budget = true;
                return true;
            }
            false
        };
        let options = tree_sitter::ParseOptions::new().progress_callback(&mut cancel);
        let bytes = source.as_bytes();
        parser.parse_with_options(
            &mut |offset: usize, _| {
                if offset < bytes.len() {
                    &bytes[offset..]
                } else {
                    &[][..]
                }
            },
            None,
            Some(options),
        )
    };

    let tree = match tree {
        Some(t) if !over_budget => t,
        _ => return Err(RejectReason::ParseFailed),
    };

    // Single iterative pass: reject any ERROR/MISSING node or depth/node-budget breach, and
    // collect disjoint comment/string byte ranges in source order.
    let root = tree.root_node();
    if root.has_error() {
        return Err(RejectReason::ParseFailed);
    }

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut stack: Vec<(Node<'_>, usize)> = vec![(root, 1)];
    let mut visited = 0usize;

    while let Some((node, depth)) = stack.pop() {
        visited += 1;
        if visited > MAX_NODE_VISITS || depth > MAX_TREE_DEPTH {
            return Err(RejectReason::ParseFailed);
        }
        if node.is_error() || node.is_missing() {
            return Err(RejectReason::ParseFailed);
        }
        if is_redactable_node(lang, node.kind()) {
            let start = node.start_byte();
            let end = node.end_byte();
            if start < end && source.is_char_boundary(start) && source.is_char_boundary(end) {
                ranges.push((start, end));
            }
            // Do not descend into a matched leaf/container node so ranges stay disjoint.
            continue;
        }
        // Push children in reverse order so the stack pops them left-to-right.
        let child_count = node.child_count();
        for idx in (0..child_count).rev() {
            if let Some(child) = node.child(idx) {
                stack.push((child, depth + 1));
            }
        }
    }

    let mut out = String::with_capacity(source.len());
    let mut cursor = 0usize;
    let mut total_emails = 0usize;
    let mut total_phones = 0usize;

    for (start, end) in ranges {
        if start < cursor {
            continue;
        }
        out.push_str(&source[cursor..start]);
        let (redacted, emails, phones) = redact_emails_and_phones(&source[start..end]);
        // Guarantee no residual email or phone inside the redacted comment/string itself.
        let post_chars: Vec<char> = redacted.chars().collect();
        if !email_spans(&post_chars).is_empty() {
            return Err(RejectReason::ResidualPii("email"));
        }
        if !phone_spans(&post_chars).is_empty() {
            return Err(RejectReason::ResidualPii("phone"));
        }
        out.push_str(&redacted);
        total_emails += emails;
        total_phones += phones;
        cursor = end;
    }
    out.push_str(&source[cursor..]);

    // Line-count preservation invariant for hunk alignment.
    debug_assert_eq!(
        out.bytes().filter(|&b| b == b'\n').count(),
        source.bytes().filter(|&b| b == b'\n').count(),
        "redaction changed LF line count"
    );
    debug_assert_eq!(
        out.bytes().filter(|&b| b == b'\r').count(),
        source.bytes().filter(|&b| b == b'\r').count(),
        "redaction changed CR count"
    );

    // Post-redaction whole-file residual check.
    if let Some(prefix) = qd_runtime::caller_record::secret_like_prefix(&out) {
        return Err(RejectReason::SecretLike(prefix));
    }
    if let Some(kind) = residual_pii(&out) {
        return Err(RejectReason::ResidualPii(kind));
    }

    Ok(Sanitized {
        text: out,
        emails_redacted: total_emails,
        phones_redacted: total_phones,
    })
}

/// `qd-prep sanitize --input IN --output OUT`: batch-sanitize JSONL source records.
///
/// Each input line is a JSON object: `{"id": "...", "path": "..."?, "language": "..."?, "source": "..."}`.
/// Each output line is a JSON object in the exact same order:
/// - `{"id": "...", "status": "ok", "source": "...", "emails_redacted": N, "phones_redacted": M}`
/// - `{"id": "...", "status": "rejected", "reason": "..."}`
pub fn run_batch(input: &Path, output: &Path) -> Result<String, String> {
    if output.exists() {
        return Err(format!(
            "{} already exists; refusing to overwrite",
            output.display()
        ));
    }
    let file = File::open(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let mut reader = BufReader::new(file);
    let mut out_bytes: Vec<u8> = Vec::new();
    let mut line_buf = Vec::new();
    let mut line_no = 0usize;
    let mut kept = 0u64;
    let mut counts = SanitizeCounts::default();

    loop {
        line_buf.clear();
        let n = reader
            .read_until(b'\n', &mut line_buf)
            .map_err(|e| format!("{}: {e}", input.display()))?;
        if n == 0 {
            break;
        }
        line_no += 1;
        if line_buf.len() > MAX_BATCH_LINE_BYTES {
            return Err(format!(
                "{}:{line_no}: line exceeds {MAX_BATCH_LINE_BYTES} bytes",
                input.display()
            ));
        }
        let line = std::str::from_utf8(&line_buf)
            .map_err(|e| format!("{}:{line_no}: invalid UTF-8: {e}", input.display()))?
            .trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            continue;
        }
        let obj: Value = serde_json::from_str(line)
            .map_err(|e| format!("{}:{line_no}: invalid JSON: {e}", input.display()))?;
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{}:{line_no}: missing string field `id`", input.display()))?;
        let source = obj.get("source").and_then(Value::as_str).ok_or_else(|| {
            format!(
                "{}:{line_no}: missing string field `source`",
                input.display()
            )
        })?;
        let path = obj.get("path").and_then(Value::as_str);
        let lang_str = obj.get("language").and_then(Value::as_str);
        let lang = path
            .and_then(language_from_path)
            .or_else(|| lang_str.and_then(LangId::parse));

        let reply = match sanitize_code(source, lang, path) {
            Ok(s) => {
                kept += 1;
                counts.record_ok(&s);
                json!({
                    "id": id,
                    "status": "ok",
                    "source": s.text,
                    "emails_redacted": s.emails_redacted,
                    "phones_redacted": s.phones_redacted,
                })
            }
            Err(reason) => {
                counts.record_reject(reason);
                json!({
                    "id": id,
                    "status": "rejected",
                    "reason": reason.key(),
                })
            }
        };
        serde_json::to_writer(&mut out_bytes, &reply).map_err(|e| e.to_string())?;
        out_bytes.push(b'\n');
    }

    crate::files::write_synced_new(output, &out_bytes)?;
    let rejected_total: u64 = counts.rejected.values().sum();
    Ok(format!(
        "qd-prep sanitize: {} kept ({} redacted: {} emails, {} phones), {} rejected -> {}",
        kept,
        counts.redacted_rows,
        counts.emails_redacted,
        counts.phones_redacted,
        rejected_total,
        output.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_emails_and_phones_in_comments_and_strings_across_all_five_languages_preserving_lines()
     {
        let cases: &[(&str, LangId, &str, &str)] = &[
            (
                "main.rs",
                LangId::Rust,
                "// Copyright 2026 Alice <alice@example.com>\n\
                 // Call +1 (415) 555-1234 for support\n\
                 fn main() {\n\
                     let msg = \"contact bob@acme.org or 415-555-9876\";\n\
                     let x = 42;\n\
                     if let y @ 1..=50 = x { println!(\"{msg} {y}\"); }\n\
                 }\n",
                "// Copyright 2026 Alice <[EMAIL]>\n\
                 // Call [PHONE] for support\n\
                 fn main() {\n\
                     let msg = \"contact [EMAIL] or [PHONE]\";\n\
                     let x = 42;\n\
                     if let y @ 1..=50 = x { println!(\"{msg} {y}\"); }\n\
                 }\n",
            ),
            (
                "main.go",
                LangId::Go,
                "package main\n\
                 // Maintainer: carol@example.co.uk, +44 20 7946 0958\n\
                 func greet() string {\n\
                 \treturn \"reach dave@example.com\"\n\
                 }\n",
                "package main\n\
                 // Maintainer: [EMAIL], [PHONE]\n\
                 func greet() string {\n\
                 \treturn \"reach [EMAIL]\"\n\
                 }\n",
            ),
            (
                "app.py",
                LangId::Python,
                "# Author: eve@example.org, tel (415) 555-0199\n\
                 from dataclasses import dataclass\n\
                 \n\
                 @dataclass\n\
                 class User:\n\
                     name: str\n\
                     def note(self) -> str:\n\
                         return f\"Hello {self.name}, email ops@example.com\"\n",
                "# Author: [EMAIL], tel [PHONE]\n\
                 from dataclasses import dataclass\n\
                 \n\
                 @dataclass\n\
                 class User:\n\
                     name: str\n\
                     def note(self) -> str:\n\
                         return f\"Hello {self.name}, email [EMAIL]\"\n",
            ),
            (
                "widget.ts",
                LangId::TypeScript,
                "/** @param id user id; author frank@example.io */\n\
                 function label(id: string): string {\n\
                     return `ID=${id} support +1 415 555 2222`;\n\
                 }\n",
                "/** @param id user id; author [EMAIL] */\n\
                 function label(id: string): string {\n\
                     return `ID=${id} support [PHONE]`;\n\
                 }\n",
            ),
            (
                "view.swift",
                LangId::Swift,
                "// Created by Grace (grace@example.com) on 2026-01-01\n\
                 @MainActor\n\
                 struct Panel {\n\
                     func help(_ code: Int) -> String {\n\
                         return \"Code \\(code): call 415-555-0100\"\n\
                     }\n\
                 }\n",
                "// Created by Grace ([EMAIL]) on 2026-01-01\n\
                 @MainActor\n\
                 struct Panel {\n\
                     func help(_ code: Int) -> String {\n\
                         return \"Code \\(code): call [PHONE]\"\n\
                     }\n\
                 }\n",
            ),
        ];

        for (path, lang, src, expected) in cases {
            let res = sanitize_code(src, Some(*lang), Some(path))
                .unwrap_or_else(|e| panic!("{path} failed: {e}"));
            assert_eq!(res.text, *expected, "{path}");
            assert_eq!(
                res.text.lines().count(),
                src.lines().count(),
                "{path} line count changed"
            );
            assert!(res.was_redacted(), "{path} should report redactions");
        }
    }

    #[test]
    fn decorators_stay_untouched_and_clean_code_has_zero_redactions() {
        let swift =
            "@MainActor\nfinal class Store {\n    @Published var count: Int = 1000000000\n}\n";
        let res = sanitize_code(swift, Some(LangId::Swift), Some("Store.swift")).unwrap();
        assert_eq!(res.text, swift);
        assert!(!res.was_redacted());

        let py = "@dataclass\nclass Item:\n    x: int = 1\n";
        let res = sanitize_code(py, Some(LangId::Python), Some("item.py")).unwrap();
        assert_eq!(res.text, py);
        assert!(!res.was_redacted());
    }

    #[test]
    fn secret_prefixes_reject_whole_row_even_inside_comments_or_strings() {
        let tokens = [
            "sk-ant-api03-1234567890abcdef",
            "sk-proj-1234567890abcdef",
            "ghp_1234567890abcdef1234",
            "gho_1234567890abcdef1234",
            "ghs_1234567890abcdef1234",
            "github_pat_1234567890abcdef",
            "glpat-1234567890abcdef",
            "xoxb-1234567890abcdef",
            "xoxp-1234567890abcdef",
            "AKIAIOSFODNN7EXAMPLE",
            "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGqeQe",
            "-----BEGIN PRIVATE KEY-----",
        ];
        for tok in tokens {
            let py = format!("# key: {tok}\ndef f():\n    return 1\n");
            let err = sanitize_code(&py, Some(LangId::Python), Some("a.py")).unwrap_err();
            assert_eq!(err.key(), "secret_like", "token {tok} must be rejected");
        }
    }

    #[test]
    fn unparseable_file_with_pii_is_rejected_whole() {
        let broken = "def broken(:\n    # owner@example.com\n    return ((((\n";
        let err = sanitize_code(broken, Some(LangId::Python), Some("broken.py")).unwrap_err();
        assert_eq!(err, RejectReason::ParseFailed);
    }

    #[test]
    fn unsupported_language_with_pii_is_rejected_and_clean_passes() {
        let with_pii = "Maintainer: alice@example.com\n";
        let err = sanitize_code(with_pii, None, Some("README.md")).unwrap_err();
        assert_eq!(err.key(), "unsupported_language_pii");

        let clean = "# Project README\nNo emails or secrets here.\n";
        let ok = sanitize_code(clean, None, Some("README.md")).unwrap();
        assert_eq!(ok.text, clean);
    }

    #[test]
    fn tsx_files_parse_cleanly_with_tsx_grammar() {
        let tsx =
            "// author: dev@example.com\nexport function Btn() { return <button>Hi</button>; }\n";
        let res = sanitize_code(tsx, Some(LangId::TypeScript), Some("Btn.tsx")).unwrap();
        assert!(res.text.contains("// author: [EMAIL]"));
        assert!(res.text.contains("<button>Hi</button>"));
    }

    #[test]
    fn batch_round_trip_writes_exact_order_and_status() {
        let dir = std::env::temp_dir().join(format!("qd-sanitize-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let inp = dir.join("in.jsonl");
        let out = dir.join("out.jsonl");
        let lines = [
            json!({"id": "1", "path": "a.py", "source": "# alice@example.com\ndef f():\n    return 1\n"}),
            json!({"id": "2", "path": "b.py", "source": "KEY = 'ghp_1234567890abcdef1234'\n"}),
            json!({"id": "3", "path": "c.py", "source": "def broken(:\n    # x@y.com\n"}),
        ];
        std::fs::write(
            &inp,
            lines
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();
        let msg = run_batch(&inp, &out).unwrap();
        assert!(msg.contains("1 kept"), "{msg}");
        let raw = std::fs::read_to_string(&out).unwrap();
        let got: Vec<Value> = raw
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(got.len(), 3);
        assert_eq!(got[0]["status"], "ok");
        assert_eq!(got[0]["emails_redacted"], 1);
        assert!(got[0]["source"].as_str().unwrap().contains("[EMAIL]"));
        assert_eq!(got[1]["status"], "rejected");
        assert_eq!(got[1]["reason"], "secret_like");
        assert_eq!(got[2]["status"], "rejected");
        assert_eq!(got[2]["reason"], "parse_failed");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
