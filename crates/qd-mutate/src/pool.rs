//! The input pool, and the function identity that keeps splits honest.
//!
//! A pool record is one agent-authored file: the post-image text, plus the line ranges the agent's
//! diff touched. The mutation lands **inside** one of those hunks, so the model learns to read
//! hunks and not file headers.
//!
//! `hunks` is optional and its absence is **carried, not defaulted**. A record with no hunks is a
//! whole file with no diff attached; every site in it is fair game, and every example produced from
//! it is stamped `hunk_constrained: false` and counted separately in the manifest. That is the
//! difference between a constrained sample and an unconstrained one, and presenting the second as
//! the first is exactly the "capped sample reported as complete coverage" failure.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};

use qd_runtime::code_screen::{CodeRefusal, screen_code};
use serde::{Deserialize, Serialize};

use crate::lang::LangId;
use crate::span::LineSpan;

/// The path-to-language map the pool is read with. Owned by `qd-lang` (its tests carry the
/// cases), so the serving runtime's admission check reads the same map without the grammars.
pub use qd_lang::language_from_path;

/// Largest single pool record. A record is one source file plus metadata, and the parser refuses
/// anything over `parse::MAX_SOURCE_BYTES` anyway; this stops a malformed line from being buffered
/// before that refusal can happen.
pub const MAX_RECORD_BYTES: usize = 12 * 1024 * 1024;
/// Records one `read_jsonl` will take. Bounded like every other fan-out here; the CLI's `--limit`
/// is the knob a caller turns, and this is the ceiling it cannot exceed.
pub const MAX_RECORDS: usize = 5_000_000;

/// A line range the agent's diff touched: 1-based, inclusive on both ends, in `source`
/// coordinates — the same convention as [`LineSpan`], because a second convention for the same
/// thing is how an off-by-one gets in.
pub type Hunk = LineSpan;

/// `(repo, path, symbol_name, arity)`.
///
/// **Not** the diff hash. The same function reformatted has a different diff hash and would walk
/// straight through a hash-based split check; this identity does not move when the layout does.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FunctionIdentity {
    pub repo: String,
    pub path: String,
    pub symbol: String,
    pub arity: usize,
}

impl std::fmt::Display for FunctionIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}:{}:{}/{}",
            self.repo, self.path, self.symbol, self.arity
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolRecord {
    pub id: String,
    pub repo: String,
    pub path: String,
    /// Overrides the extension when the pool knows better. Absent means "infer from `path`".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<LangId>,
    /// The post-image file: what the agent's diff produced.
    pub source: String,
    /// The line ranges the agent touched. `None` is "no diff attached", which is carried through to
    /// every example rather than silently treated as "the whole file is a hunk".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hunks: Option<Vec<Hunk>>,
    /// The **pre**-image: the file as it stood before the agent's own diff.
    ///
    /// `None` for a pool walked off local sources — a file on disk has no prior version attached,
    /// which is the same reason `hunks` is optional there. Carried rather than defaulted, for the
    /// same reason as `hunks`: "there was no before-image" and "the before-image was identical"
    /// are different facts and only one of them is a clean example.
    ///
    /// It exists because `clean` needed it. `generate.rs` calls a clean example "the original
    /// agent diff, unmodified", and could not produce one: with only the post-image it emitted
    /// `before == after` and an empty diff. On the commitpackft corpus that made `diff == ""`
    /// hold for exactly the 8,450 clean rows and no others, so a model reading diffs could answer
    /// `clean` from the LENGTH of its context (`AUDIT/after-vs-diff-leak.md`). The before-image is
    /// what makes a clean example a real change to read rather than an absence to detect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_source: Option<String>,
}

impl PoolRecord {
    /// The record's language, from the explicit field or the path extension.
    pub fn language(&self) -> Option<LangId> {
        self.language.or_else(|| language_from_path(&self.path))
    }

    pub fn identity(&self, symbol: &str, arity: usize) -> FunctionIdentity {
        FunctionIdentity {
            repo: self.repo.clone(),
            path: self.path.clone(),
            symbol: symbol.to_string(),
            arity,
        }
    }
}

#[derive(Debug)]
pub enum PoolError {
    Io {
        detail: String,
    },
    /// A malformed line stops the read and names itself. A pool this crate cannot parse in full is
    /// a pool whose record count in the manifest would be a fiction.
    Malformed {
        line: u64,
        detail: String,
    },
    LineTooLong {
        line: u64,
        bytes: usize,
    },
    TooManyRecords {
        cap: usize,
    },
    /// The content guard refused the line: a caller record (never training data, CLAUDE.md
    /// rule 3) or bytes it could not scan. `detail` is the guard's own refusal.
    CallerRecord {
        line: u64,
        detail: String,
    },
}

impl std::fmt::Display for PoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PoolError::Io { detail } => write!(f, "reading the pool: {detail}"),
            PoolError::Malformed { line, detail } => {
                write!(f, "pool line {line} is not a record: {detail}")
            }
            PoolError::LineTooLong { line, bytes } => write!(
                f,
                "pool line {line} is {bytes} bytes, over the {MAX_RECORD_BYTES}-byte cap"
            ),
            PoolError::TooManyRecords { cap } => write!(f, "pool exceeds {cap} records"),
            PoolError::CallerRecord { detail, .. } => f.write_str(detail),
        }
    }
}

impl std::error::Error for PoolError {}

/// Screen a [`PoolRecord`]'s `source` and optional `prior_source` for secrets or PII.
pub fn screen_record(record: &PoolRecord) -> Option<CodeRefusal> {
    screen_code(&record.source).or_else(|| record.prior_source.as_deref().and_then(screen_code))
}

/// Read a JSONL pool, refusing any caller record by content and dropping records that match the
/// shared secret/PII screen ([`qd_runtime::code_screen::screen_code`]). Blank lines are skipped;
/// anything else that is not a record is an error.
pub fn read_jsonl(reader: impl Read) -> Result<Vec<PoolRecord>, PoolError> {
    let (records, _screened) = read_jsonl_screened(reader)?;
    Ok(records)
}

/// Like [`read_jsonl`], also returning per-reason drop counts for records rejected by
/// [`screen_record`].
pub fn read_jsonl_screened(
    reader: impl Read,
) -> Result<(Vec<PoolRecord>, BTreeMap<String, u64>), PoolError> {
    let mut buffered = BufReader::new(reader);
    let mut out = Vec::new();
    let mut screened_refused: BTreeMap<String, u64> = BTreeMap::new();
    let mut line_number = 0u64;
    let mut buf = Vec::new();
    loop {
        buf.clear();
        // `read_until` rather than `lines()`: a line over the cap must be refused by length, not
        // discovered as an allocation failure.
        let read = buffered
            .read_until(b'\n', &mut buf)
            .map_err(|e| PoolError::Io {
                detail: e.to_string(),
            })?;
        if read == 0 {
            break;
        }
        line_number += 1;
        if buf.len() > MAX_RECORD_BYTES {
            return Err(PoolError::LineTooLong {
                line: line_number,
                bytes: buf.len(),
            });
        }
        // The canonical content guard (`qd-prep`'s, the one the oracle
        // `fixtures/caller/guard-cases.json` holds all four implementations to), run on every
        // line before it is parsed, so a caller record never becomes a pool record and bytes it
        // cannot scan are refused rather than read as a malformed pool.
        qd_prep::heldout::refuse_caller_record_bytes(&buf, &format!("pool line {line_number}"))
            .map_err(|detail| PoolError::CallerRecord {
                line: line_number,
                detail,
            })?;
        let line = String::from_utf8_lossy(&buf);
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if out.len() >= MAX_RECORDS {
            return Err(PoolError::TooManyRecords { cap: MAX_RECORDS });
        }
        let record: PoolRecord = serde_json::from_str(line).map_err(|e| PoolError::Malformed {
            line: line_number,
            detail: e.to_string(),
        })?;
        if let Some(refusal) = screen_record(&record) {
            *screened_refused
                .entry(refusal.reason().to_string())
                .or_insert(0) += 1;
            continue;
        }
        out.push(record);
    }
    Ok((out, screened_refused))
}

/// Count records by language, for the manifest's "what was in the pool" column.
pub fn language_census(records: &[PoolRecord]) -> BTreeMap<String, u64> {
    let mut out: BTreeMap<String, u64> = BTreeMap::new();
    for record in records {
        let key = record
            .language()
            .map(|l| l.as_str().to_string())
            .unwrap_or_else(|| "unrecognised".to_string());
        *out.entry(key).or_insert(0) += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_absent_hunk_list_stays_absent_rather_than_becoming_the_whole_file() {
        let json = r#"{"id":"r1","repo":"o/r","path":"a.rs","source":"fn f() {}\n"}"#;
        let records = read_jsonl(json.as_bytes()).expect("parses");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].hunks, None);
    }

    #[test]
    fn hunks_round_trip_in_the_span_convention() {
        // One physical line: the reader is line-delimited, so a pretty-printed record is two
        // truncated ones.
        let json = r#"{"id":"r1","repo":"o/r","path":"a.rs","source":"fn f() {}\n","hunks":[{"start_line":2,"end_line":4}]}"#;
        let records = read_jsonl(json.as_bytes()).expect("parses");
        assert_eq!(
            records[0].hunks.as_deref(),
            Some(&[LineSpan::new(2, 4)][..])
        );
    }

    #[test]
    fn a_malformed_line_names_its_line_number_rather_than_being_skipped() {
        let jsonl =
            "{\"id\":\"a\",\"repo\":\"o/r\",\"path\":\"a.rs\",\"source\":\"x\"}\nnot json\n";
        match read_jsonl(jsonl.as_bytes()) {
            Err(PoolError::Malformed { line, .. }) => assert_eq!(line, 2),
            other => panic!("expected a malformed-line error, got {other:?}"),
        }
    }

    #[test]
    fn blank_lines_are_skipped_and_do_not_shift_the_line_number() {
        let jsonl =
            "\n\n{\"id\":\"a\",\"repo\":\"o/r\",\"path\":\"a.rs\",\"source\":\"x\"}\n\nbad\n";
        match read_jsonl(jsonl.as_bytes()) {
            Err(PoolError::Malformed { line, .. }) => assert_eq!(line, 5),
            other => panic!("expected a malformed-line error, got {other:?}"),
        }
    }

    #[test]
    fn an_explicit_language_overrides_the_extension() {
        let json =
            r#"{"id":"r1","repo":"o/r","path":"a.txt","language":"rust","source":"fn f(){}"}"#;
        let records = read_jsonl(json.as_bytes()).expect("parses");
        assert_eq!(records[0].language(), Some(LangId::Rust));
    }

    const OK: &str = r#"{"id":"a","repo":"o/r","path":"a.rs","source":"x"}"#;

    /// A copy of an app's caller-record file is refused by content, wherever it was copied from.
    #[test]
    fn a_caller_record_file_is_refused_by_content() {
        let copy = include_bytes!("../../../fixtures/caller/valid-records.jsonl");
        match read_jsonl(&copy[..]) {
            Err(PoolError::CallerRecord { line, .. }) => assert_eq!(line, 1),
            other => panic!("expected a caller-record refusal, got {other:?}"),
        }
    }

    /// The characters `str.splitlines()` splits on beyond `\n`. The reader splits on `\n` alone.
    const SPLITLINES_SEPARATORS: [char; 9] = [
        '\r', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}', '\u{2029}',
    ];

    /// U+0085, U+2028 and U+2029 are legal raw inside a JSON string and are data: a row that holds
    /// one is one record, not two truncated ones.
    #[test]
    fn a_splitlines_separator_inside_a_string_value_stays_one_record() {
        let source = "a\u{85}b\u{2028}c\u{2029}d";
        let line =
            serde_json::json!({"id":"a","repo":"o/r","path":"a.rs","source":source}).to_string();
        assert!(
            line.contains('\u{2028}'),
            "serde_json writes U+2028 raw, which is the point"
        );
        let records = read_jsonl(format!("{line}\n{line}\n").as_bytes()).expect("parses");
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].source, source);
    }

    /// A caller record behind any other line separator is refused: the guard splits on `\n` and
    /// refuses a line that holds one outside a string, so a reader that splits on it cannot find
    /// a record the guard passed.
    #[test]
    fn a_caller_record_behind_a_splitlines_separator_is_refused() {
        let rec =
            r#"{"record":"lappi.caller_record","id":"a","repo":"o/r","path":"a.rs","source":"x"}"#;
        for sep in SPLITLINES_SEPARATORS {
            let jsonl = format!("{OK}{sep}{rec}\n");
            match read_jsonl(jsonl.as_bytes()) {
                Err(PoolError::CallerRecord { line, .. }) => assert_eq!(line, 1, "{sep:?}"),
                other => panic!("{sep:?}: expected a caller-record refusal, got {other:?}"),
            }
        }
    }

    /// A line that is also a structurally valid pool record, with the marker as an extra key,
    /// would parse; the guard refuses it, and names the line it sits on.
    #[test]
    fn a_pool_shaped_caller_record_is_refused_with_its_line() {
        let rec =
            r#"{"record":"lappi.caller_record","id":"a","repo":"o/r","path":"a.rs","source":"x"}"#;
        let jsonl = format!("{OK}\n{OK}\n{rec}\n");
        match read_jsonl(jsonl.as_bytes()) {
            Err(PoolError::CallerRecord { line, .. }) => assert_eq!(line, 3),
            other => panic!("expected a caller-record refusal, got {other:?}"),
        }
    }

    /// Compressed bytes cannot be scanned and are refused, not passed as a pool.
    #[test]
    fn unscannable_bytes_are_refused_not_passed() {
        match read_jsonl(&[0x1f_u8, 0x8b, 8, 0][..]) {
            Err(PoolError::CallerRecord { .. }) => {}
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// A pool source that merely talks about caller records (its text is JSON-escaped inside
    /// `source`) is not a caller record.
    #[test]
    fn a_source_that_mentions_the_prefix_is_not_a_caller_record() {
        let src = "const P: &str = \"lappi.caller_record\"; // \"record\"";
        let line =
            serde_json::json!({"id":"a","repo":"o/r","path":"a.rs","source":src}).to_string();
        assert_eq!(read_jsonl(line.as_bytes()).unwrap().len(), 1);
    }

    /// Text that only quotes the format is not a caller record: a pool row of this repository's
    /// own source, with another `record` key, reads as a pool row.
    #[test]
    fn a_row_that_quotes_the_record_format_is_not_a_caller_record() {
        let src = "let rec = r#\"{\\\"record\\\":\\\"lappi.caller_record\\\"}\"#;";
        let line = serde_json::json!({
            "record": "decisions.json", "id": "a", "repo": "o/r", "path": "a.rs", "source": src,
        })
        .to_string();
        assert_eq!(read_jsonl(line.as_bytes()).unwrap().len(), 1);
    }

    #[test]
    fn identity_is_not_the_diff_hash() {
        let record = PoolRecord {
            id: "r".to_string(),
            repo: "o/r".to_string(),
            path: "a.rs".to_string(),
            language: None,
            source: String::new(),
            hunks: None,
            prior_source: None,
        };
        assert_eq!(record.identity("f", 2), record.identity("f", 2));
        assert_ne!(record.identity("f", 2), record.identity("f", 3));
    }

    #[test]
    fn pool_records_with_secrets_or_pii_are_dropped_by_read_jsonl() {
        let secret_src = format!(
            "fn auth() -> &'static str {{ \"{}{}\" }}\n",
            "ghp_", "0123456789abcdef"
        );
        let secret_line = serde_json::json!({
            "id": "r-secret",
            "repo": "o/r",
            "path": "a.rs",
            "source": secret_src,
        })
        .to_string();
        let prior_email_line = serde_json::json!({
            "id": "r-prior-email",
            "repo": "o/r",
            "path": "b.rs",
            "source": "fn clean() {}\n",
            "prior_source": "// contact alice@example.com\nfn clean() {}\n",
        })
        .to_string();
        let phone_line = serde_json::json!({
            "id": "r-phone",
            "repo": "o/r",
            "path": "c.rs",
            "source": "// support: +1 (415) 555-1234\nfn help() {}\n",
        })
        .to_string();
        let clean_line = serde_json::json!({
            "id": "r-clean",
            "repo": "o/r",
            "path": "d.rs",
            "source": "fn add(a: i32, b: i32) -> i32 { a + b }\n",
        })
        .to_string();

        let jsonl = format!("{secret_line}\n{prior_email_line}\n{phone_line}\n{clean_line}\n");
        let records = read_jsonl(jsonl.as_bytes()).expect("parses");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].id, "r-clean");
    }
}
