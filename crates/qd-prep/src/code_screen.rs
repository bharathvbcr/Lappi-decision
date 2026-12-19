//! Reject-on-match secret and PII screening for source code, text, and commit diffs.
//!
//! **One Rust implementation, one oracle.** `qd-prep screen` exposes this module to Python
//! pipelines (`python/qd_data/code_screen.py`) over an atomic request/reply binary frame, and
//! every Rust converter (`convert.rs`, `convert_inject.rs`, `commit_type.rs`, `own_swift.rs`,
//! `natural_bugs.rs`) invokes it in-process. Both Rust unit tests and Python integration tests
//! run every case of `fixtures/caller/code-screen-cases.json`.
//!
//! Unlike [`crate::redact::residual`] (which is tuned for job-posting prose and treats any stray
//! `@` as an email and any 10-digit run as a phone number), this screen is safe to run on raw
//! Swift, Python, TypeScript, Go, and Rust source code without mutating admitted files:
//!
//! * **Secrets (`secret_like`)**: delegates directly to
//!   [`qd_runtime::caller_record::secret_like_prefix`] (24 prefixes, four structured detectors,
//!   and calibrated Shannon entropy detection).
//! * **Emails (`pii_email`)**: high-precision `local@domain.tld` with no whitespace around `@`,
//!   at least two domain labels, and an ASCII-alphabetic TLD of length >= 2 (so `@MainActor`,
//!   `@dataclass`, `@Component`, `x @ Some(y)`, `a @ b.foo`, `tokio@1.35.0`, and `user@localhost`
//!   stay clean).
//! * **Phone numbers (`pii_phone`)**: high-precision formatted phone shapes (`(415) 555-1234`,
//!   `+1 (415) 555-1234`, `415-555-1234`, `415.555.1234`, `1-415-555-1234`, `+44 20 7946 0958`,
//!   `+14155551234`, or a phone keyword followed by a separated 7..=15-digit number), keeping
//!   timestamps (`1700000000`), parenthesized literals (`(12345678)`), IPv4 addresses, dates,
//!   version numbers, and UUIDs clean.

pub use qd_runtime::caller_record::{SECRET_PREFIXES, secret_like_prefix, shannon_entropy};
use serde_json::Value;

use crate::wire::Cursor;

/// Wire request magic for `qd-prep screen --input IN --output OUT` (little-endian).
///
/// Format:
/// ```text
/// magic[8] = "QDPSRN01" | n_records: u64
/// per record:
///   n_fields: u32
///   per field:
///     byte_len: u32 | utf8_bytes[byte_len]
/// ```
pub const INPUT_MAGIC: &[u8; 8] = b"QDPSRN01";
/// Wire reply magic for `qd-prep screen --input IN --output OUT` (little-endian).
///
/// Format:
/// ```text
/// magic[8] = "QDPSOK01" | n_records: u64
/// per record:
///   verdict: u8 (0 = clean, 1 = secret_like, 2 = pii_email, 3 = pii_phone)
///   detail_len: u16 | detail_utf8[detail_len]
/// ```
pub const OUTPUT_MAGIC: &[u8; 8] = b"QDPSOK01";
/// Upper bound on one `qd-prep screen` request file (1 GiB).
pub const MAX_INPUT_BYTES: u64 = 1 << 30;
/// Upper bound on records per `qd-prep screen` request.
pub const MAX_RECORDS: u64 = 1 << 24;
/// Upper bound on fields per record in one `qd-prep screen` request.
pub const MAX_FIELDS_PER_RECORD: u32 = 1 << 16;

const VERDICT_CLEAN: u8 = 0;
const VERDICT_SECRET_LIKE: u8 = 1;
const VERDICT_PII_EMAIL: u8 = 2;
const VERDICT_PII_PHONE: u8 = 3;

const AT_SIGNS: [char; 3] = ['@', '\u{ff20}', '\u{fe6b}'];
const MAX_PHONE_RUN: usize = 32;
const PHONE_KEYWORDS: [&str; 7] = [
    "tel",
    "telephone",
    "phone",
    "cell",
    "mobile",
    "fax",
    "whatsapp",
];

/// Why a piece of source code or commit diff was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeRefusal {
    SecretLike(&'static str),
    PiiEmail,
    PiiPhone,
}

impl CodeRefusal {
    /// Stable manifest / drop-counter reason string, matching Python `qd_data.code_screen`.
    pub fn reason(self) -> &'static str {
        match self {
            CodeRefusal::SecretLike(_) => "secret_like",
            CodeRefusal::PiiEmail => "pii_email",
            CodeRefusal::PiiPhone => "pii_phone",
        }
    }
}

fn is_email_local(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '%' | '+' | '-')
}

fn is_domain_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '-'
}

/// Whether `text` contains a high-precision `local@domain.tld` email address without treating
/// stray `@` tokens (decorators, attributes, pattern bindings, matmul, semver) as emails.
pub fn has_code_email(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    for i in 0..len {
        if !AT_SIGNS.contains(&chars[i]) {
            continue;
        }
        // Walk backwards over local-part characters (no whitespace allowed before `@`).
        let mut start = i;
        while start > 0 && is_email_local(chars[start - 1]) {
            start -= 1;
        }
        if start == i {
            continue;
        }
        if start > 0 && AT_SIGNS.contains(&chars[start - 1]) {
            continue;
        }
        let local = &chars[start..i];
        if local.first() == Some(&'.') || local.last() == Some(&'.') {
            continue;
        }
        if !local.iter().any(|c| c.is_ascii_alphanumeric()) {
            continue;
        }
        if local.windows(2).any(|w| w[0] == '.' && w[1] == '.') {
            continue;
        }

        // Walk forwards over dotted domain labels (no whitespace allowed after `@`).
        let mut j = i + 1;
        let mut labels = 0usize;
        let mut last_start = j;
        let mut last_end = j;
        let mut domain_ok = true;
        loop {
            let begin = j;
            while j < len && is_domain_char(chars[j]) {
                j += 1;
            }
            if j == begin {
                domain_ok = false;
                break;
            }
            if chars[begin] == '-' || chars[j - 1] == '-' {
                domain_ok = false;
                break;
            }
            labels += 1;
            last_start = begin;
            last_end = j;
            if j + 1 < len && chars[j] == '.' && is_domain_char(chars[j + 1]) {
                j += 1;
            } else {
                break;
            }
        }
        if !domain_ok || labels < 2 {
            continue;
        }
        let tld = &chars[last_start..last_end];
        if tld.len() < 2 || !tld.iter().all(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        let tail_ok = last_end >= len
            || !(chars[last_end].is_ascii_alphanumeric()
                || chars[last_end] == '_'
                || chars[last_end] == '-');
        if tail_ok {
            return true;
        }
    }
    false
}

fn is_phone_sep(c: char) -> bool {
    matches!(
        c,
        ' ' | '-' | '.' | '(' | ')' | '\u{2013}' | '\u{2014}' | '\u{2011}' | '\u{a0}'
    )
}

fn is_dash(c: char) -> bool {
    matches!(c, '-' | '\u{2013}' | '\u{2014}' | '\u{2011}')
}

fn is_ident_boundary(c: char) -> bool {
    !(c.is_ascii_alphanumeric() || c == '_')
}

fn phone_keyword_before(chars: &[char], start: usize) -> bool {
    let from = start.saturating_sub(20);
    let before: String = chars[from..start]
        .iter()
        .collect::<String>()
        .to_ascii_lowercase();
    before
        .split(|c: char| !c.is_ascii_alphabetic())
        .any(|w| PHONE_KEYWORDS.contains(&w))
}

fn digit_groups(run: &[char]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut n = 0usize;
    for &c in run {
        if c.is_ascii_digit() {
            n += 1;
        } else if n > 0 {
            out.push(n);
            n = 0;
        }
    }
    if n > 0 {
        out.push(n);
    }
    out
}

/// Check balanced parentheses: either none, or one `(` and one `)` enclosing a 2..=4 digit group.
fn check_parens(run: &[char]) -> Option<Option<usize>> {
    let opens: Vec<usize> = run
        .iter()
        .enumerate()
        .filter_map(|(idx, &c)| (c == '(').then_some(idx))
        .collect();
    let closes: Vec<usize> = run
        .iter()
        .enumerate()
        .filter_map(|(idx, &c)| (c == ')').then_some(idx))
        .collect();
    match (opens.as_slice(), closes.as_slice()) {
        ([], []) => Some(None),
        ([o], [c]) if o < c => {
            let inside = &run[o + 1..*c];
            if (2..=4).contains(&inside.len()) && inside.iter().all(|ch| ch.is_ascii_digit()) {
                Some(Some(inside.len()))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_code_phone(chars: &[char], start: usize, run: &[char]) -> bool {
    let Some(paren_digits) = check_parens(run) else {
        return false;
    };
    let g = digit_groups(run);
    let d: usize = g.iter().sum();
    if !(7..=15).contains(&d) {
        return false;
    }

    let seps: Vec<char> = run
        .iter()
        .copied()
        .filter(|c| !c.is_ascii_digit() && *c != '+')
        .collect();
    let only_dashes = !seps.is_empty() && seps.iter().all(|c| is_dash(*c));
    let only_dots = !seps.is_empty() && seps.iter().all(|c| *c == '.');

    // Exclude dates and year ranges.
    let date_shape = matches!(g.as_slice(), [4, 2, 2] | [2, 2, 4])
        && seps.iter().all(|c| matches!(c, '-' | '.' | '/'));
    let year_range = g.iter().all(|&n| n == 4) && only_dashes;
    if date_shape || year_range {
        return false;
    }

    // Rule 1: Parenthesized 3-digit area code with 7 trailing digits (optional leading +1 / 1).
    if paren_digits == Some(3) {
        let rest_ok = matches!(g.as_slice(), [3, 3, 4] | [3, 7])
            || (matches!(g.as_slice(), [1, 3, 3, 4] | [1, 3, 7])
                && run.iter().find(|c| c.is_ascii_digit()) == Some(&'1'));
        if rest_ok {
            return true;
        }
    }

    // Rule 2: Formatted US/NANP 10-digit or 1-prefixed 11-digit with dashes or dots.
    if only_dashes || only_dots {
        if g.as_slice() == [3, 3, 4] {
            return true;
        }
        if g.as_slice() == [1, 3, 3, 4] && run[0] == '1' {
            return true;
        }
    }

    // Rule 3: International `+` format (10..=15 digits).
    if run[0] == '+' && (10..=15).contains(&d) {
        if g.len() >= 3 && g[0] <= 3 && !only_dots {
            return true;
        }
        if g.len() == 1 && (11..=15).contains(&d) && matches!(run.get(1), Some('1'..='9')) {
            // Avoid flagging powers of ten like `+10000000000`.
            if run[2..].iter().any(|&c| c != '0') {
                return true;
            }
        }
    }

    // Rule 4: Explicit phone keyword within 20 chars + separated 7..=15 digit number.
    !seps.is_empty() && !only_dots && phone_keyword_before(chars, start)
}

/// Whether `text` contains a high-precision phone number while avoiding bare integer constants,
/// timestamps, parenthesized numeric literals, IPv4 addresses, dates, and version strings.
pub fn has_code_phone(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    for i in 0..len {
        let c = chars[i];
        let starts = c.is_ascii_digit()
            || (c == '+'
                && chars
                    .get(i + 1)
                    .is_some_and(|n| matches!(n, '1'..='9') || *n == ' ' || *n == '('))
            || (c == '(' && chars.get(i + 1).is_some_and(|n| n.is_ascii_digit()));
        let left_ok = i == 0 || is_ident_boundary(chars[i - 1]);
        if !starts || !left_ok {
            continue;
        }
        let mut j = i + 1;
        while j < len
            && j - i < MAX_PHONE_RUN
            && (chars[j].is_ascii_digit() || is_phone_sep(chars[j]))
        {
            j += 1;
        }
        let mut end = j;
        while end > i + 1 && !chars[end - 1].is_ascii_digit() {
            end -= 1;
        }
        let right_ok = end >= len || is_ident_boundary(chars[end]);
        if end > i + 1 && right_ok && is_code_phone(&chars, i, &chars[i..end]) {
            return true;
        }
    }
    false
}

/// Screen a single source code or commit diff string. Priority order: secret, email, phone.
pub fn screen_code(text: &str) -> Option<CodeRefusal> {
    if let Some(prefix) = secret_like_prefix(text) {
        return Some(CodeRefusal::SecretLike(prefix));
    }
    if has_code_email(text) {
        return Some(CodeRefusal::PiiEmail);
    }
    if has_code_phone(text) {
        return Some(CodeRefusal::PiiPhone);
    }
    None
}

/// Screen multiple code fields (e.g. `pre_content` and `post_content`), returning the first match.
pub fn screen_code_fields(fields: &[&str]) -> Option<CodeRefusal> {
    for &field in fields {
        if let Some(refusal) = screen_code(field) {
            return Some(refusal);
        }
    }
    None
}

/// Recursively screen every string value in a JSON structure (e.g. a SWE-rebench row).
pub fn screen_json_strings(value: &Value) -> Option<CodeRefusal> {
    match value {
        Value::String(s) => screen_code(s),
        Value::Array(items) => items.iter().find_map(screen_json_strings),
        Value::Object(map) => map.values().find_map(screen_json_strings),
        _ => None,
    }
}

/// Parse a `QDPSRN01` batch screening request into per-record UTF-8 field slices.
pub fn parse_screen_request(buf: &[u8]) -> Result<Vec<Vec<&str>>, String> {
    let mut cur = Cursor::new(buf);
    let magic_range = cur.take(8, "screen request magic")?;
    let magic = &buf[magic_range];
    if magic != INPUT_MAGIC {
        return Err(format!(
            "screen request magic mismatch: expected {INPUT_MAGIC:?}, got {magic:?}"
        ));
    }
    let n_records_u64 = cur.u64("n_records")?;
    if n_records_u64 > MAX_RECORDS {
        return Err(format!(
            "screen request has {n_records_u64} records, over MAX_RECORDS={MAX_RECORDS}"
        ));
    }
    let n_records = usize::try_from(n_records_u64)
        .map_err(|_| format!("n_records {n_records_u64} overflows usize"))?;
    let mut records = Vec::with_capacity(n_records.min(65_536));
    for rec_idx in 0..n_records {
        let n_fields = cur.u32("n_fields")?;
        if n_fields > MAX_FIELDS_PER_RECORD {
            return Err(format!(
                "record {rec_idx} has {n_fields} fields, over MAX_FIELDS_PER_RECORD={MAX_FIELDS_PER_RECORD}"
            ));
        }
        let mut fields = Vec::with_capacity(n_fields as usize);
        for field_idx in 0..n_fields {
            let byte_len = cur.u32("field byte_len")? as usize;
            let raw_range = cur.take(byte_len, "field utf8 bytes")?;
            let text = std::str::from_utf8(&buf[raw_range]).map_err(|e| {
                format!("record {rec_idx} field {field_idx} is not valid UTF-8: {e}")
            })?;
            fields.push(text);
        }
        records.push(fields);
    }
    if cur.at != buf.len() {
        return Err(format!(
            "screen request has {} trailing byte(s) after {n_records} record(s)",
            buf.len() - cur.at
        ));
    }
    Ok(records)
}

/// Encode per-record screening verdicts as a `QDPSOK01` reply.
pub fn encode_screen_reply(verdicts: &[Option<CodeRefusal>]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(16 + verdicts.len() * 4);
    out.extend_from_slice(OUTPUT_MAGIC);
    out.extend_from_slice(&(verdicts.len() as u64).to_le_bytes());
    for verdict in verdicts {
        match verdict {
            None => {
                out.push(VERDICT_CLEAN);
                out.extend_from_slice(&0u16.to_le_bytes());
            }
            Some(CodeRefusal::SecretLike(detail)) => {
                let d = detail.as_bytes();
                let dlen = u16::try_from(d.len())
                    .map_err(|_| format!("secret detail length {} overflows u16", d.len()))?;
                out.push(VERDICT_SECRET_LIKE);
                out.extend_from_slice(&dlen.to_le_bytes());
                out.extend_from_slice(d);
            }
            Some(CodeRefusal::PiiEmail) => {
                out.push(VERDICT_PII_EMAIL);
                out.extend_from_slice(&0u16.to_le_bytes());
            }
            Some(CodeRefusal::PiiPhone) => {
                out.push(VERDICT_PII_PHONE);
                out.extend_from_slice(&0u16.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Execute `qd-prep screen`: parse `QDPSRN01`, screen every record deterministically across
/// `threads`, and encode `QDPSOK01`.
pub fn run_screen(buf: &[u8], threads: usize) -> Result<(Vec<u8>, String), String> {
    let records = parse_screen_request(buf)?;
    let n = records.len();
    let workers = threads.max(1).min(n.max(1));
    let mut verdicts: Vec<Option<CodeRefusal>> = vec![None; n];

    if workers == 1 || n < 64 {
        for (slot, fields) in verdicts.iter_mut().zip(&records) {
            *slot = screen_code_fields(fields);
        }
    } else {
        let chunk_size = n.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut rest = verdicts.as_mut_slice();
            let mut offset = 0usize;
            while !rest.is_empty() {
                let take = chunk_size.min(rest.len());
                let (out_chunk, tail) = rest.split_at_mut(take);
                rest = tail;
                let in_chunk = &records[offset..offset + take];
                offset += take;
                scope.spawn(move || {
                    for (slot, fields) in out_chunk.iter_mut().zip(in_chunk) {
                        *slot = screen_code_fields(fields);
                    }
                });
            }
        });
    }

    let refused = verdicts.iter().filter(|v| v.is_some()).count();
    let bytes = encode_screen_reply(&verdicts)?;
    Ok((
        bytes,
        format!("qd-prep screen: {n} record(s), {refused} refused on {workers} thread(s)"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn oracle_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures")
            .join("caller")
            .join("code-screen-cases.json")
    }

    fn case_text(case: &Value) -> String {
        if let Some(text) = case.get("text").and_then(Value::as_str) {
            return text.to_owned();
        }
        if let Some(parts) = case.get("parts").and_then(Value::as_array) {
            return parts
                .iter()
                .map(|p| p.as_str().expect("part string"))
                .collect::<String>();
        }
        panic!("case has neither text nor parts: {case}");
    }

    #[test]
    fn every_oracle_case_matches_its_verdict() {
        let bytes = std::fs::read(oracle_path()).expect("read code-screen-cases.json");
        let doc: Value = serde_json::from_slice(&bytes).expect("parse oracle");
        let cases = doc["cases"].as_array().expect("cases array");
        assert!(!cases.is_empty(), "oracle must not be empty");
        for case in cases {
            let name = case["name"].as_str().expect("case name");
            let expect = case["expect"].as_str().expect("case expect");
            let text = case_text(case);
            let got = screen_code(&text).map_or("clean", CodeRefusal::reason);
            assert_eq!(got, expect, "case {name:?}: text={text:?}");
        }
    }

    #[test]
    fn screen_code_fields_catches_prior_and_post_snapshots() {
        let secret = concat!("ghp_", "0123456789abcdef");
        assert_eq!(
            screen_code_fields(&[secret, "fn clean() {}"]),
            Some(CodeRefusal::SecretLike("ghp_"))
        );
        assert_eq!(
            screen_code_fields(&["fn clean() {}", "contact alice@example.com"]),
            Some(CodeRefusal::PiiEmail)
        );
        assert_eq!(
            screen_code_fields(&["@MainActor\nfunc a() {}", "@dataclass\nclass B: pass"]),
            None
        );
    }

    #[test]
    fn screen_json_strings_walks_nested_objects_and_arrays() {
        let v = serde_json::json!({
            "instance_id": "a__b-1",
            "patch": "diff --git a/x.py b/x.py\n+contact = '(415) 555-1234'\n",
            "nested": ["clean", {"more": "clean"}]
        });
        assert_eq!(screen_json_strings(&v), Some(CodeRefusal::PiiPhone));
    }

    #[test]
    fn oracle_covers_all_verdict_classes() {
        let bytes = std::fs::read(oracle_path()).expect("read code-screen-cases.json");
        let doc: Value = serde_json::from_slice(&bytes).expect("parse oracle");
        let cases = doc["cases"].as_array().expect("cases array");
        let verdicts: std::collections::BTreeSet<&str> = cases
            .iter()
            .map(|c| c["expect"].as_str().expect("expect"))
            .collect();
        for required in ["clean", "secret_like", "pii_email", "pii_phone"] {
            assert!(verdicts.contains(required), "missing verdict {required}");
        }
    }

    #[test]
    fn oracle_covers_all_24_secret_prefixes() {
        let bytes = std::fs::read(oracle_path()).expect("read code-screen-cases.json");
        let doc: Value = serde_json::from_slice(&bytes).expect("parse oracle");
        let texts: Vec<String> = doc["cases"]
            .as_array()
            .expect("cases array")
            .iter()
            .map(case_text)
            .collect();
        for prefix in SECRET_PREFIXES {
            assert!(
                texts.iter().any(|t| t.contains(prefix)),
                "oracle is missing SECRET_PREFIXES entry {prefix:?}"
            );
        }
    }

    #[test]
    fn shannon_entropy_calibration_separates_secrets_from_hex_and_identifiers() {
        assert_eq!(shannon_entropy(""), 0.0);
        assert!(shannon_entropy("aaaaaaaaaaaaaaaaaaaaaaaa") < 0.01);
        assert!(
            shannon_entropy("b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a")
                <= 4.0
        );
        let secret = concat!("k9P3mX7qL2vN8wR4", "tY6zB1cD5fG0hJ8kM2nQ");
        assert!(shannon_entropy(secret) >= 4.5);
        assert_eq!(
            screen_code(secret),
            Some(CodeRefusal::SecretLike("high-entropy"))
        );
    }

    fn encode_request(records: &[Vec<&str>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(INPUT_MAGIC);
        out.extend_from_slice(&(records.len() as u64).to_le_bytes());
        for fields in records {
            out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
            for f in fields {
                out.extend_from_slice(&(f.len() as u32).to_le_bytes());
                out.extend_from_slice(f.as_bytes());
            }
        }
        out
    }

    #[test]
    fn run_screen_wire_roundtrip_and_thread_determinism() {
        let secret = concat!("sk_li", "ve_0123456789abcdef");
        let mut records: Vec<Vec<&str>> = Vec::new();
        for i in 0..100 {
            match i % 4 {
                0 => records.push(vec!["fn clean() {}", "@MainActor"]),
                1 => records.push(vec!["ok", secret]),
                2 => records.push(vec!["// alice@example.com"]),
                _ => records.push(vec!["tel: (415) 555-1234"]),
            }
        }
        let req = encode_request(&records);
        let (reply_1, _) = run_screen(&req, 1).expect("single-thread");
        let (reply_4, _) = run_screen(&req, 4).expect("multi-thread");
        assert_eq!(reply_1, reply_4, "verdicts must be thread-count invariant");
        assert_eq!(&reply_1[..8], OUTPUT_MAGIC);
        let count = u64::from_le_bytes(reply_1[8..16].try_into().unwrap());
        assert_eq!(count, 100);
    }

    #[test]
    fn parse_screen_request_refuses_bad_magic_and_trailing_bytes() {
        let mut bad_magic = encode_request(&[vec!["clean"]]);
        bad_magic[0] = b'X';
        assert!(parse_screen_request(&bad_magic).is_err());

        let mut trailing = encode_request(&[vec!["clean"]]);
        trailing.push(0);
        assert!(parse_screen_request(&trailing).is_err());
    }
}
