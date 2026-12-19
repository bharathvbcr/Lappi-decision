//! Caller records: what an app saw, chose and later observed around one decision point.
//!
//! `docs/caller-contract.md` is the contract; this module is its single checker. Every calling app
//! writes these lines in its own language (Swift, Go, Rust), and none of them is trusted to have
//! written them right: [`validate_line`] is what any later reader runs first, and the
//! `qd-caller-records` binary runs it over a store.
//!
//! Three properties are enforced here rather than hoped for:
//!
//! * **Not admitted.** `admission` has exactly one legal value, `not_admitted`. Real caller data is
//!   not training or eval data (the human's "Synthetic only", 2026-10-06); moving a record into
//!   either needs a new human decision and a new `record_version`, never an app setting.
//! * **Held out by path.** The store lives under a `heldout` path segment
//!   ([`STORE_RELATIVE_TO_HOME`]), so `qd-train`'s rule-3 door refuses it through its existing
//!   marker layer with no new code, and [`check_store_path`] refuses a record file stored anywhere
//!   else.
//! * **Shape, not trust.** Unknown keys are refused, every reading is one of a closed set, and the
//!   `lappi` block must be internally consistent (a refusal names its kind, an answer carries
//!   slots). A secret-shaped string anywhere in the record refuses the whole line: the app's own
//!   redactor is the first line of defence and this is the backstop.

use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value};

/// The `record` discriminant on every line.
pub const RECORD: &str = "lappi.caller_record";
/// The only version this checker reads. A new field or a new admission value is a new version.
pub const RECORD_VERSION: u64 = 1;
/// The only legal `admission` value under version 1.
pub const ADMISSION_NOT_ADMITTED: &str = "not_admitted";
/// One line's cap. A record is structured facts about one decision, not a copy of its inputs.
pub const MAX_RECORD_BYTES: usize = 64 * 1024;
/// The store, relative to `$HOME`. The `heldout` segment is load-bearing: it is what makes
/// `qd-train` refuse the store (`crates/qd-train/tests/caller_records_are_held_out.rs` pins the
/// same literal).
pub const STORE_RELATIVE_TO_HOME: &str = "Library/Application Support/Lappi/heldout/caller-records";
/// Path segments that mark a held-out tree, case-folded. Matches `qd-train`'s default markers.
pub const HELD_OUT_MARKERS: [&str; 3] = ["heldout", "held_out", "held-out"];

/// What a caller read off one exchange with Lappi, or why there was none.
///
/// The first four are [`crate::schema::CallerReading`]'s four, spelled as on the wire; the last
/// two are the caller-side states the runtime cannot see.
pub const READINGS: [&str; 6] = [
    "model_answered",
    "model_abstained",
    "request_refused",
    "backend_failed",
    "unavailable",
    "not_asked",
];

/// High-confidence credential prefixes. A backstop, not a redactor: the app redacts before it
/// writes, and a line that still carries one of these is refused whole.
pub const SECRET_PREFIXES: [&str; 24] = [
    "sk-ant-",
    "sk-proj-",
    "sk-svcacct-",
    "ghp_",
    "gho_",
    "ghs_",
    "ghu_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "xapp-",
    "AKIA",
    "ASIA",
    "AIza",
    "sk_live_",
    "rk_live_",
    "whsec_",
    "hf_",
    "npm_",
    "pypi-",
    "SG.",
    "-----BEGIN",
];

/// Database and broker URL schemes screened for embedded passwords.
const DB_URL_SCHEMES: [&str; 14] = [
    "postgres",
    "postgresql",
    "mysql",
    "mariadb",
    "mongodb",
    "mongodb+srv",
    "redis",
    "rediss",
    "amqp",
    "amqps",
    "mssql",
    "sqlserver",
    "cockroachdb",
    "clickhouse",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordKind {
    Decision,
    Outcome,
}

impl RecordKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RecordKind::Decision => "decision",
            RecordKind::Outcome => "outcome",
        }
    }
}

/// What a valid line says about itself, enough to pair outcomes with decisions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordSummary {
    pub kind: RecordKind,
    pub record_id: String,
    pub app: String,
    pub decision_point: String,
    /// `None` for an outcome line.
    pub reading: Option<String>,
}

/// Why a line is not a valid caller record. Each names the check and what it saw.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RecordError {
    #[error("the line is {got} bytes, over the {cap}-byte record cap")]
    TooLarge { got: usize, cap: usize },
    #[error("the line is not UTF-8")]
    NotUtf8,
    #[error("the line is not a JSON object: {0}")]
    NotJsonObject(String),
    #[error(
        "{path}: unknown key {key:?}; a version-{RECORD_VERSION} record has exactly {expected}"
    )]
    UnknownKey {
        path: String,
        key: String,
        expected: String,
    },
    #[error("{path}: missing key {key:?}")]
    MissingKey { path: String, key: String },
    #[error("{path}: expected {expected}, got {got}")]
    Invalid {
        path: String,
        expected: String,
        got: String,
    },
    #[error("{path}: {why}")]
    Inconsistent { path: String, why: String },
    #[error(
        "{path}: a string carries a {prefix:?}-prefixed credential shape; the line is refused whole"
    )]
    SecretLike { path: String, prefix: String },
    #[error("{path}: a caller record must be stored under a held-out path segment ({markers:?})")]
    NotHeldOutPath {
        path: String,
        markers: [&'static str; 3],
    },
}

/// `$HOME/` + [`STORE_RELATIVE_TO_HOME`], or `None` when `$HOME` is unset (never a relative
/// fallback, which would land the store in whatever directory the app happened to start in).
pub fn default_store_root() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    if home.is_empty() {
        return None;
    }
    Some(PathBuf::from(home).join(STORE_RELATIVE_TO_HOME))
}

/// Refuse a record file that is not under a held-out segment. Lexical, by design: the check is
/// about where the bytes were *put*, and `qd-train`'s door resolves symlinks on its own side.
pub fn check_store_path(path: &Path) -> Result<(), RecordError> {
    let held = path.components().any(|c| match c {
        Component::Normal(seg) => seg
            .to_str()
            .is_some_and(|s| HELD_OUT_MARKERS.iter().any(|m| s.eq_ignore_ascii_case(m))),
        _ => false,
    });
    if held {
        Ok(())
    } else {
        Err(RecordError::NotHeldOutPath {
            path: path.display().to_string(),
            markers: HELD_OUT_MARKERS,
        })
    }
}

/// Validate one line (without its trailing newline).
pub fn validate_line(line: &[u8]) -> Result<RecordSummary, RecordError> {
    if line.len() > MAX_RECORD_BYTES {
        return Err(RecordError::TooLarge {
            got: line.len(),
            cap: MAX_RECORD_BYTES,
        });
    }
    let text = std::str::from_utf8(line).map_err(|_| RecordError::NotUtf8)?;
    let value: Value =
        serde_json::from_str(text).map_err(|e| RecordError::NotJsonObject(e.to_string()))?;
    screen_secrets(&value, "$")?;
    let Value::Object(obj) = value else {
        return Err(RecordError::NotJsonObject(kind_of(&value).to_string()));
    };

    let kind = match req_str(&obj, "$", "kind")? {
        "decision" => RecordKind::Decision,
        "outcome" => RecordKind::Outcome,
        other => return Err(invalid("$.kind", "\"decision\" or \"outcome\"", other)),
    };
    let expected: &[&str] = match kind {
        RecordKind::Decision => &[
            "record",
            "record_version",
            "kind",
            "record_id",
            "app",
            "app_version",
            "decision_point",
            "created_at",
            "admission",
            "facts",
            "app_choice",
            "lappi",
            "redaction",
        ],
        RecordKind::Outcome => &[
            "record",
            "record_version",
            "kind",
            "record_id",
            "app",
            "app_version",
            "decision_point",
            "created_at",
            "admission",
            "observed",
            "redaction",
        ],
    };
    exact_keys(&obj, "$", expected)?;

    let record = req_str(&obj, "$", "record")?;
    if record != RECORD {
        return Err(invalid("$.record", RECORD, record));
    }
    match obj.get("record_version").and_then(Value::as_u64) {
        Some(RECORD_VERSION) => {}
        _ => {
            return Err(invalid(
                "$.record_version",
                &RECORD_VERSION.to_string(),
                &obj["record_version"].to_string(),
            ));
        }
    }
    let record_id = req_str(&obj, "$", "record_id")?;
    if record_id.len() != 32
        || !record_id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(invalid(
            "$.record_id",
            "32 lowercase hex characters",
            record_id,
        ));
    }
    let app = req_str(&obj, "$", "app")?;
    if !is_ident(app, 32, false) {
        return Err(invalid(
            "$.app",
            "a lowercase identifier [a-z][a-z0-9-]{0,31}",
            app,
        ));
    }
    let app_version = req_str(&obj, "$", "app_version")?;
    if app_version.is_empty() || app_version.len() > 64 {
        return Err(invalid("$.app_version", "1-64 characters", app_version));
    }
    let decision_point = req_str(&obj, "$", "decision_point")?;
    if !is_ident(decision_point, 128, true) {
        return Err(invalid(
            "$.decision_point",
            "a dotted lowercase identifier of at most 128 bytes",
            decision_point,
        ));
    }
    let created_at = req_str(&obj, "$", "created_at")?;
    if !is_utc_timestamp(created_at) {
        return Err(invalid(
            "$.created_at",
            "an RFC 3339 UTC timestamp YYYY-MM-DDTHH:MM:SS[.fff]Z",
            created_at,
        ));
    }
    let admission = req_str(&obj, "$", "admission")?;
    if admission != ADMISSION_NOT_ADMITTED {
        return Err(only_not_admitted(admission));
    }
    check_redaction(&obj)?;

    let reading = match kind {
        RecordKind::Decision => {
            req_object(&obj, "$", "facts")?;
            req_object(&obj, "$", "app_choice")?;
            Some(check_lappi(req_object(&obj, "$", "lappi")?)?)
        }
        RecordKind::Outcome => {
            req_object(&obj, "$", "observed")?;
            None
        }
    };

    Ok(RecordSummary {
        kind,
        record_id: record_id.to_string(),
        app: app.to_string(),
        decision_point: decision_point.to_string(),
        reading,
    })
}

fn only_not_admitted(got: &str) -> RecordError {
    RecordError::Inconsistent {
        path: "$.admission".into(),
        why: format!(
            "only {ADMISSION_NOT_ADMITTED:?} is legal under version {RECORD_VERSION}, got {got:?}: \
             admitting caller data to training or eval is a human decision, not a record field"
        ),
    }
}

fn check_redaction(obj: &Map<String, Value>) -> Result<(), RecordError> {
    let red = req_object(obj, "$", "redaction")?;
    exact_keys(red, "$.redaction", &["policy", "fields_redacted"])?;
    let policy = req_str(red, "$.redaction", "policy")?;
    if policy.is_empty() || policy.len() > 64 {
        return Err(invalid(
            "$.redaction.policy",
            "the redactor's name, 1-64 characters",
            policy,
        ));
    }
    if red.get("fields_redacted").and_then(Value::as_u64).is_none() {
        return Err(invalid(
            "$.redaction.fields_redacted",
            "a non-negative integer",
            &red["fields_redacted"].to_string(),
        ));
    }
    Ok(())
}

fn check_lappi(lappi: &Map<String, Value>) -> Result<String, RecordError> {
    let p = "$.lappi";
    exact_keys(
        lappi,
        p,
        &[
            "asked",
            "task",
            "reading",
            "kind",
            "backend",
            "slots",
            "latency_ms",
        ],
    )?;
    let asked = lappi
        .get("asked")
        .and_then(Value::as_bool)
        .ok_or_else(|| invalid("$.lappi.asked", "a boolean", &lappi["asked"].to_string()))?;
    let reading = req_str(lappi, p, "reading")?;
    if !READINGS.contains(&reading) {
        return Err(invalid(
            "$.lappi.reading",
            &format!("one of {READINGS:?}"),
            reading,
        ));
    }
    let task = opt_str(lappi, p, "task")?;
    let kind = opt_str(lappi, p, "kind")?;
    let backend = opt_str(lappi, p, "backend")?;
    let slots = match &lappi["slots"] {
        Value::Null => None,
        Value::Object(m) => Some(m),
        other => {
            return Err(invalid(
                "$.lappi.slots",
                "an object or null",
                kind_of(other),
            ));
        }
    };
    match &lappi["latency_ms"] {
        Value::Null => {}
        v if v.as_u64().is_some() => {}
        other => {
            return Err(invalid(
                "$.lappi.latency_ms",
                "a non-negative integer or null",
                &other.to_string(),
            ));
        }
    }

    let inconsistent = |why: &str| RecordError::Inconsistent {
        path: p.into(),
        why: why.into(),
    };
    if asked != (reading != "not_asked") {
        return Err(inconsistent(
            "asked is false exactly when reading is \"not_asked\"",
        ));
    }
    if asked && task.is_none() {
        return Err(inconsistent("a request that was sent names its task"));
    }
    match reading {
        "model_answered" | "model_abstained" => {
            if slots.is_none() || backend.is_none() {
                return Err(inconsistent(
                    "an answer carries its slots and the backend that gave them",
                ));
            }
            if kind.is_some() {
                return Err(inconsistent("an answer has no refusal or error kind"));
            }
        }
        "request_refused" | "backend_failed" | "unavailable" => {
            if kind.is_none() {
                return Err(inconsistent(
                    "a refusal, backend error or unavailability names its kind",
                ));
            }
            if slots.is_some() {
                return Err(inconsistent("only an answer carries slots"));
            }
        }
        _ => {
            if kind.is_some() || slots.is_some() || backend.is_some() {
                return Err(inconsistent(
                    "a decision Lappi was not asked carries no reply fields",
                ));
            }
        }
    }
    Ok(reading.to_string())
}

/// The first credential-shaped prefix or structured secret category in `s`:
///
/// 1. One of [`SECRET_PREFIXES`] at a word boundary (a prefix inside a word, `TASKAKIA`, is not a
///    credential's start) followed by at least twelve token characters (a PEM header needs none;
///    dotted prefixes such as `SG.` allow dots in their body).
/// 2. Pure-`std` structured detectors returning static category labels (`"jwt"`, `"bearer"`,
///    `"db-url-cred"`, `"kv-secret"`) with placeholder guards so template configs do not trigger
///    false drops.
///
/// Every occurrence is considered, so a benign or placeholder first hit does not hide a real later
/// one. The one screen: `qd-prep commit-type` and the job-posting pools screen text with this
/// function rather than carrying a second pattern set.
pub fn secret_like_prefix(s: &str) -> Option<&'static str> {
    for prefix in SECRET_PREFIXES {
        let allow_dot = prefix.contains('.');
        for (at, _) in s.match_indices(prefix) {
            let boundary = at == 0
                || !s[..at]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
            let body = &s[at + prefix.len()..];
            let long_enough = prefix.starts_with("-----")
                || body
                    .chars()
                    .take_while(|c| {
                        c.is_ascii_alphanumeric()
                            || *c == '_'
                            || *c == '-'
                            || (allow_dot && *c == '.')
                    })
                    .count()
                    >= 12;
            if boundary && long_enough {
                return Some(prefix);
            }
        }
    }
    if let Some(kind) = detect_jwt(s) {
        return Some(kind);
    }
    if let Some(kind) = detect_bearer(s) {
        return Some(kind);
    }
    if let Some(kind) = detect_db_url_cred(s) {
        return Some(kind);
    }
    if let Some(kind) = detect_kv_secret(s) {
        return Some(kind);
    }
    detect_high_entropy_secret(s)
}

fn is_word_boundary_before(s: &str, at: usize) -> bool {
    at == 0
        || !s[..at]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric())
}

fn is_base64url_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '-' || c == '_'
}

fn is_placeholder(val: &str) -> bool {
    if val.is_empty() {
        return true;
    }
    if (val.starts_with('<') && val.ends_with('>'))
        || (val.starts_with("{{") && val.ends_with("}}"))
        || (val.starts_with("${") && val.ends_with('}'))
    {
        return true;
    }
    if let Some(rest) = val.strip_prefix('$') {
        let mut chars = rest.chars();
        if matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return true;
        }
    }
    let bytes = val.as_bytes();
    if bytes.len() >= 3 && bytes.iter().all(|&b| b == bytes[0]) {
        return true;
    }
    let lower = val.to_ascii_lowercase();
    if lower.contains("redacted")
        || lower.contains("changeme")
        || lower.contains("change_me")
        || lower.contains("change-me")
        || lower.contains("placeholder")
        || lower.starts_with("your_")
        || lower.starts_with("your-")
        || lower.starts_with("replace_")
        || lower.starts_with("replace-")
        || lower.starts_with("insert_")
        || lower.starts_with("insert-")
    {
        return true;
    }
    let trimmed = lower.trim_matches(|c| matches!(c, '[' | ']' | '<' | '>'));
    matches!(
        trimmed,
        "pass"
            | "password"
            | "pwd"
            | "secret"
            | "token"
            | "key"
            | "apikey"
            | "api_key"
            | "api-key"
            | "example"
            | "sample"
            | "dummy"
            | "fake"
            | "test"
            | "none"
            | "null"
            | "todo"
            | "tbd"
            | "fixme"
            | "xxx"
            | "xxxx"
    )
}

/// Three-segment base64url JWT starting with `eyJ` at a word boundary.
fn detect_jwt(s: &str) -> Option<&'static str> {
    const MIN_SEGMENT_LEN: usize = 10;
    for (at, _) in s.match_indices("eyJ") {
        if !is_word_boundary_before(s, at) {
            continue;
        }
        let rest = &s[at..];
        let seg1_len = rest
            .char_indices()
            .take_while(|&(_, c)| is_base64url_char(c))
            .map(|(i, c)| i + c.len_utf8())
            .last()
            .unwrap_or(0);
        if seg1_len < MIN_SEGMENT_LEN {
            continue;
        }
        let Some(after_dot1) = rest[seg1_len..].strip_prefix('.') else {
            continue;
        };
        let seg2_len = after_dot1
            .char_indices()
            .take_while(|&(_, c)| is_base64url_char(c))
            .map(|(i, c)| i + c.len_utf8())
            .last()
            .unwrap_or(0);
        if seg2_len < MIN_SEGMENT_LEN {
            continue;
        }
        let Some(after_dot2) = after_dot1[seg2_len..].strip_prefix('.') else {
            continue;
        };
        let seg3_len = after_dot2
            .char_indices()
            .take_while(|&(_, c)| is_base64url_char(c))
            .map(|(i, c)| i + c.len_utf8())
            .last()
            .unwrap_or(0);
        if seg3_len < MIN_SEGMENT_LEN {
            continue;
        }
        let seg1 = &rest[..seg1_len];
        let seg2 = &after_dot1[..seg2_len];
        let seg3 = &after_dot2[..seg3_len];
        if !is_placeholder(seg1) && !is_placeholder(seg2) && !is_placeholder(seg3) {
            return Some("jwt");
        }
    }
    None
}

/// Extracts an unquoted token starting at the beginning of `s`, keeping balanced `{...}` intact
/// so `${VAR}` and `{{TEMPLATE}}` placeholders are passed whole to [`is_placeholder`].
fn extract_unquoted_token(s: &str) -> &str {
    let mut brace_depth = 0usize;
    let mut end = s.len();
    for (i, c) in s.char_indices() {
        if c == '{' {
            brace_depth += 1;
            continue;
        }
        if c == '}' {
            if brace_depth > 0 {
                brace_depth -= 1;
                continue;
            }
            end = i;
            break;
        }
        if c.is_whitespace() || matches!(c, '"' | '\'' | '`' | ',' | ';' | ')' | ']' | '#') {
            end = i;
            break;
        }
    }
    &s[..end]
}

/// Case-insensitive `Authorization: Bearer <token>` header (including quoted JSON/JS forms).
fn detect_bearer(s: &str) -> Option<&'static str> {
    const AUTH: &[u8] = b"authorization";
    const BEARER: &[u8] = b"bearer";
    const MIN_TOKEN_CHARS: usize = 16;

    let bytes = s.as_bytes();
    if bytes.len() < AUTH.len() + BEARER.len() + 2 {
        return None;
    }
    for i in 0..=bytes.len() - AUTH.len() {
        if !bytes[i..i + AUTH.len()].eq_ignore_ascii_case(AUTH) {
            continue;
        }
        if !is_word_boundary_before(s, i) {
            continue;
        }
        let mut p = i + AUTH.len();
        if p < bytes.len() && matches!(bytes[p], b'"' | b'\'') {
            p += 1;
        }
        while p < bytes.len() && matches!(bytes[p], b' ' | b'\t') {
            p += 1;
        }
        if p >= bytes.len() || !matches!(bytes[p], b':' | b'=') {
            continue;
        }
        p += 1;
        while p < bytes.len() && matches!(bytes[p], b' ' | b'\t') {
            p += 1;
        }
        if p < bytes.len() && matches!(bytes[p], b'"' | b'\'') {
            p += 1;
        }
        if p + BEARER.len() > bytes.len()
            || !bytes[p..p + BEARER.len()].eq_ignore_ascii_case(BEARER)
        {
            continue;
        }
        p += BEARER.len();
        let ws_start = p;
        while p < bytes.len() && matches!(bytes[p], b' ' | b'\t') {
            p += 1;
        }
        if p == ws_start {
            continue;
        }
        let token = extract_unquoted_token(&s[p..]);
        if token.chars().count() >= MIN_TOKEN_CHARS && !is_placeholder(token) {
            return Some("bearer");
        }
    }
    None
}

/// Database or broker URL with an embedded non-empty, non-placeholder password.
fn detect_db_url_cred(s: &str) -> Option<&'static str> {
    let bytes = s.as_bytes();
    for (at, _) in s.match_indices("://") {
        let mut scheme_start = at;
        while scheme_start > 0 {
            let b = bytes[scheme_start - 1];
            if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.') {
                scheme_start -= 1;
            } else {
                break;
            }
        }
        if scheme_start == at || !is_word_boundary_before(s, scheme_start) {
            continue;
        }
        let scheme = &s[scheme_start..at];
        if !DB_URL_SCHEMES
            .iter()
            .any(|known| scheme.eq_ignore_ascii_case(known))
        {
            continue;
        }
        let after = &s[at + 3..];
        let auth_end = after
            .char_indices()
            .find(|&(_, c)| {
                c.is_whitespace() || matches!(c, '/' | '?' | '#' | '"' | '\'' | '`' | ',' | ';')
            })
            .map(|(i, _)| i)
            .unwrap_or(after.len());
        let authority = &after[..auth_end];
        let Some((userinfo, host)) = authority.rsplit_once('@') else {
            continue;
        };
        if host.is_empty() {
            continue;
        }
        let Some((_, pass)) = userinfo.split_once(':') else {
            continue;
        };
        if !pass.is_empty() && !is_placeholder(pass) {
            return Some("db-url-cred");
        }
    }
    None
}

fn is_sensitive_key(key: &str) -> bool {
    if key.is_empty() {
        return false;
    }
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for c in key.chars() {
        if c == '_' || c == '-' {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
            prev_lower = false;
            continue;
        }
        if prev_lower && c.is_ascii_uppercase() && !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
        cur.push(c.to_ascii_lowercase());
        prev_lower = c.is_ascii_lowercase();
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    let Some(last) = words.last().map(String::as_str) else {
        return false;
    };
    if matches!(last, "password" | "passwd" | "secret" | "token") {
        return true;
    }
    if last == "key"
        && words.len() >= 2
        && matches!(
            words[words.len() - 2].as_str(),
            "api"
                | "secret"
                | "access"
                | "private"
                | "signing"
                | "encryption"
                | "master"
                | "auth"
                | "client"
                | "service"
        )
    {
        return true;
    }
    matches!(
        last,
        "apikey"
            | "apisecret"
            | "secretkey"
            | "accesskey"
            | "privatekey"
            | "clientsecret"
            | "authtoken"
            | "accesstoken"
            | "refreshtoken"
            | "apitoken"
            | "bearertoken"
            | "secrettoken"
            | "dbpassword"
    )
}

fn is_non_secret_code_expr(val: &str) -> bool {
    val.contains('(')
        || val.starts_with("http://")
        || val.starts_with("https://")
        || val.starts_with("process.env.")
        || val.starts_with("os.environ")
        || val.starts_with("std::env")
        || val.starts_with("./")
        || val.starts_with("../")
}

/// Sensitive key-value assignments (`=`, `:`, `:=`) with at least 16 non-whitespace value chars.
fn detect_kv_secret(s: &str) -> Option<&'static str> {
    const MIN_VALUE_CHARS: usize = 16;
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        let sep_start = match b {
            b'=' => {
                if (i > 0 && matches!(bytes[i - 1], b'=' | b'!' | b'<' | b'>'))
                    || (i + 1 < bytes.len() && matches!(bytes[i + 1], b'=' | b'>'))
                {
                    continue;
                }
                if i > 0 && bytes[i - 1] == b':' {
                    i - 1
                } else {
                    i
                }
            }
            b':' => {
                if (i > 0 && bytes[i - 1] == b':')
                    || (i + 1 < bytes.len() && matches!(bytes[i + 1], b':' | b'/' | b'='))
                {
                    continue;
                }
                i
            }
            _ => continue,
        };

        let mut left = sep_start;
        while left > 0 && matches!(bytes[left - 1], b' ' | b'\t') {
            left -= 1;
        }
        if left > 0 && matches!(bytes[left - 1], b'"' | b'\'') {
            left -= 1;
        }
        let key_end = left;
        while left > 0
            && (bytes[left - 1].is_ascii_alphanumeric() || matches!(bytes[left - 1], b'_' | b'-'))
        {
            left -= 1;
        }
        let key = &s[left..key_end];
        if !is_sensitive_key(key) {
            continue;
        }

        let mut right = i + 1;
        while right < bytes.len() && matches!(bytes[right], b' ' | b'\t') {
            right += 1;
        }
        if right >= bytes.len() {
            continue;
        }

        let val = if matches!(bytes[right], b'"' | b'\'' | b'`') {
            let quote = bytes[right] as char;
            let inner = &s[right + 1..];
            let Some(close) = inner.find(quote) else {
                continue;
            };
            let quoted = &inner[..close];
            if quoted.chars().any(char::is_whitespace) {
                continue;
            }
            quoted
        } else {
            let unquoted = extract_unquoted_token(&s[right..]);
            if is_non_secret_code_expr(unquoted) {
                continue;
            }
            unquoted
        };

        if val.chars().count() >= MIN_VALUE_CHARS && !is_placeholder(val) {
            return Some("kv-secret");
        }
    }
    None
}

/// Minimum token length (in ASCII bytes) for the calibrated Shannon entropy detector.
const ENTROPY_MIN_LEN: usize = 24;
/// Minimum Shannon entropy (bits per byte) for a high-entropy secret token.
/// Pure lowercase hex (git SHAs, SHA-256 digests) is bounded above by `log2(16) = 4.0`.
const ENTROPY_THRESHOLD: f64 = 4.5;

/// Computes the Shannon entropy (bits per byte) of `s`. Returns `0.0` for empty strings.
pub fn shannon_entropy(s: &str) -> f64 {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return 0.0;
    }
    let mut counts = [0u32; 256];
    for &b in bytes {
        counts[b as usize] += 1;
    }
    let len = bytes.len() as f64;
    let mut entropy = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = f64::from(c) / len;
            entropy -= p * p.log2();
        }
    }
    entropy
}

fn is_entropy_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'_' | b'-')
}

/// Calibrated high-entropy token detector for unlabeled credentials (such as AWS secret access
/// keys or random base64/base62 API tokens) without flagging git SHAs, SHA-256 digests, UUIDs,
/// `base64,` data URIs, URLs, file paths, or CamelCase/snake_case identifiers.
///
/// A candidate token must:
/// - be delimited by non-token characters (note `.`, `:`, `?`, `&`, `#`, `@`, whitespace, quotes,
///   and brackets all end a token, excluding URLs, domain names, and dotted module paths),
/// - have length `>= 24`,
/// - not be immediately preceded by a `base64,` data URI prefix,
/// - contain at least one ASCII uppercase letter, one ASCII lowercase letter, and two ASCII digits,
/// - not start or end with `/`, contain more than 3 `/` characters, start with `0x`/`0X`, or match
///   [`is_placeholder`],
/// - have Shannon entropy `>= 4.5` bits/byte.
pub fn detect_high_entropy_secret(s: &str) -> Option<&'static str> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if !is_entropy_token_byte(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < len && is_entropy_token_byte(bytes[i]) {
            i += 1;
        }
        let token = &s[start..i];
        if token.len() < ENTROPY_MIN_LEN {
            continue;
        }
        let preceded_by_dot = start > 0 && bytes[start - 1] == b'.';
        let followed_by_internal_dot =
            i + 1 < len && bytes[i] == b'.' && is_entropy_token_byte(bytes[i + 1]);
        if preceded_by_dot || followed_by_internal_dot {
            continue;
        }
        let mut bstart = start.saturating_sub(16);
        while bstart < start && !s.is_char_boundary(bstart) {
            bstart += 1;
        }
        if s[bstart..start].to_ascii_lowercase().contains("base64,") {
            continue;
        }
        if token.starts_with('/')
            || token.ends_with('/')
            || token.starts_with("0x")
            || token.starts_with("0X")
        {
            continue;
        }
        let mut has_upper = false;
        let mut has_lower = false;
        let mut digits = 0usize;
        let mut slashes = 0usize;
        for &b in token.as_bytes() {
            if b.is_ascii_uppercase() {
                has_upper = true;
            } else if b.is_ascii_lowercase() {
                has_lower = true;
            } else if b.is_ascii_digit() {
                digits += 1;
            } else if b == b'/' {
                slashes += 1;
            }
        }
        if !has_upper || !has_lower || digits < 2 || slashes > 3 {
            continue;
        }
        if is_placeholder(token) {
            continue;
        }
        if shannon_entropy(token) >= ENTROPY_THRESHOLD {
            return Some("high-entropy");
        }
    }
    None
}

fn screen_secrets(value: &Value, path: &str) -> Result<(), RecordError> {
    match value {
        Value::String(s) => match secret_like_prefix(s) {
            Some(prefix) => Err(RecordError::SecretLike {
                path: path.into(),
                prefix: prefix.into(),
            }),
            None => Ok(()),
        },
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                screen_secrets(item, &format!("{path}[{i}]"))?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, v) in map {
                screen_secrets(&Value::String(k.clone()), &format!("{path}.<key>"))?;
                screen_secrets(v, &format!("{path}.{k}"))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn is_ident(s: &str, max: usize, dotted: bool) -> bool {
    if s.is_empty() || s.len() > max {
        return false;
    }
    let parts: Vec<&str> = if dotted {
        s.split('.').collect()
    } else {
        vec![s]
    };
    parts.iter().all(|part| {
        let mut chars = part.chars();
        matches!(chars.next(), Some('a'..='z'))
            && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
    })
}

fn is_utc_timestamp(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 20 || b[b.len() - 1] != b'Z' {
        return false;
    }
    let digits = |r: std::ops::Range<usize>| b[r].iter().all(u8::is_ascii_digit);
    let shape = digits(0..4)
        && b[4] == b'-'
        && digits(5..7)
        && b[7] == b'-'
        && digits(8..10)
        && b[10] == b'T'
        && digits(11..13)
        && b[13] == b':'
        && digits(14..16)
        && b[16] == b':'
        && digits(17..19);
    if !shape {
        return false;
    }
    let frac = &b[19..b.len() - 1];
    let frac_ok = frac.is_empty()
        || (frac[0] == b'.'
            && (2..=10).contains(&frac.len())
            && frac[1..].iter().all(u8::is_ascii_digit));
    let num = |r: std::ops::Range<usize>| s[r].parse::<u32>().unwrap_or(u32::MAX);
    frac_ok
        && (1..=12).contains(&num(5..7))
        && (1..=31).contains(&num(8..10))
        && num(11..13) <= 23
        && num(14..16) <= 59
        && num(17..19) <= 60
}

fn exact_keys(obj: &Map<String, Value>, path: &str, expected: &[&str]) -> Result<(), RecordError> {
    for key in obj.keys() {
        if !expected.contains(&key.as_str()) {
            return Err(RecordError::UnknownKey {
                path: path.into(),
                key: key.clone(),
                expected: format!("{expected:?}"),
            });
        }
    }
    for key in expected {
        if !obj.contains_key(*key) {
            return Err(RecordError::MissingKey {
                path: path.into(),
                key: (*key).into(),
            });
        }
    }
    Ok(())
}

fn req_str<'a>(obj: &'a Map<String, Value>, path: &str, key: &str) -> Result<&'a str, RecordError> {
    match obj.get(key) {
        Some(Value::String(s)) => Ok(s),
        Some(other) => Err(invalid(
            &format!("{path}.{key}"),
            "a string",
            kind_of(other),
        )),
        None => Err(RecordError::MissingKey {
            path: path.into(),
            key: key.into(),
        }),
    }
}

fn opt_str<'a>(
    obj: &'a Map<String, Value>,
    path: &str,
    key: &str,
) -> Result<Option<&'a str>, RecordError> {
    match obj.get(key) {
        Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if !s.is_empty() && s.len() <= 256 => Ok(Some(s)),
        Some(other) => Err(invalid(
            &format!("{path}.{key}"),
            "a 1-256 character string or null",
            &other.to_string(),
        )),
        None => Err(RecordError::MissingKey {
            path: path.into(),
            key: key.into(),
        }),
    }
}

fn req_object<'a>(
    obj: &'a Map<String, Value>,
    path: &str,
    key: &str,
) -> Result<&'a Map<String, Value>, RecordError> {
    match obj.get(key) {
        Some(Value::Object(m)) => Ok(m),
        Some(other) => Err(invalid(
            &format!("{path}.{key}"),
            "an object",
            kind_of(other),
        )),
        None => Err(RecordError::MissingKey {
            path: path.into(),
            key: key.into(),
        }),
    }
}

fn invalid(path: &str, expected: &str, got: &str) -> RecordError {
    RecordError::Invalid {
        path: path.into(),
        expected: expected.into(),
        got: got.into(),
    }
}

fn kind_of(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

#[cfg(test)]
mod high_entropy_period_tests {
    use super::*;

    #[test]
    fn sentence_ending_high_entropy_secret_is_flagged_while_dotted_identifiers_stay_clean() {
        let secret = concat!("k9P3mX7qL2vN8wR4", "tY6zB1cD5fG0hJ8kM2nQ");
        assert!(shannon_entropy(secret) >= ENTROPY_THRESHOLD);

        // Sentence-ending secrets followed by a period must be flagged.
        let at_eof = format!("Use API token {secret}.");
        assert_eq!(
            detect_high_entropy_secret(&at_eof),
            Some("high-entropy"),
            "trailing period at end of string must not bypass entropy detection"
        );
        let before_next_sentence = format!("Rotate {secret}. Then restart the worker.");
        assert_eq!(
            detect_high_entropy_secret(&before_next_sentence),
            Some("high-entropy"),
            "trailing period before whitespace must not bypass entropy detection"
        );
        let in_quotes = format!("Token is \"{secret}.\"");
        assert_eq!(
            detect_high_entropy_secret(&in_quotes),
            Some("high-entropy"),
            "trailing period before closing quote must not bypass entropy detection"
        );
        let in_parens = format!("(token {secret}.)");
        assert_eq!(
            detect_high_entropy_secret(&in_parens),
            Some("high-entropy"),
            "trailing period before closing paren must not bypass entropy detection"
        );

        // Dotted identifiers, package paths, domains, and file extensions must stay unflagged.
        assert_eq!(
            detect_high_entropy_secret("com.example.pkg.FooBarBaz"),
            None
        );
        assert_eq!(
            detect_high_entropy_secret(&format!("com.example.pkg.{secret}")),
            None
        );
        assert_eq!(
            detect_high_entropy_secret(&format!("{secret}.example.com")),
            None
        );
        assert_eq!(detect_high_entropy_secret(&format!("{secret}.rs")), None);
    }
}
