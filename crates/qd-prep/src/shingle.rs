//! Code-aware token shingles (`code-v1`), the near-duplicate shingle PR #35 asked for, with
//! `qd-prep shingle` as its one implementation: `qd_data.minhash.shingle(..., mode="code-v1")` is
//! a thin client over it, and `python/tests/test_qd_prep_shingle_parity.py` holds the Python
//! reference (PR #35's own code) that the committed fixture
//! `crates/qd-prep/tests/fixtures/shingle-parity.json` pins this module to.
//!
//! A document becomes tokens in three steps, each exactly as the reference does it:
//!
//! 1. **Diff markers.** Per `\n`-separated line, one trailing `\r` is dropped; a line starting
//!    `diff --git `, `index `, `--- ` or `+++ ` becomes empty; an `@@` line keeps only what follows
//!    its closing `@@` (nothing when there is none); any other line starting `+` (but not `+++`)
//!    or `-` (but not `---`) loses that one character.
//! 2. **Comments.** `/* ... */` becomes one space (its newlines kept), `// ...` and `# ...` run
//!    to the end of the line; none of the three is seen inside a `"` or `'` literal, which ends
//!    at its closing quote or the end of the line, with `\\` escaping one character.
//! 3. **Tokens.** `re.findall` of `\w+`, then the multi-character operators in [`OPERATORS`]'s
//!    order (the first that matches wins, as a regex alternation does), then any one character
//!    that is neither a word nor a whitespace character. `\w` is Python's
//!    ([`crate::pyunicode::is_word`]) and whitespace is `str.isspace` ([`is_py_space`]). When
//!    stripping leaves no token of a document that is not blank, the unstripped text is
//!    tokenised instead, so a comment-only document never shingles to nothing.
//!
//! Shingles are the space-joined `k`-grams of the tokens. Fewer than `k` tokens give one shingle
//! (the whole sequence), except a short patch: at least three tokens, one of them in
//! [`CODE_OPERATORS`], gives its `min(k, 2)`-grams. Text past `max_doc_bytes` is cut on a
//! character boundary first and the result says so.
//!
//! A code point the word table's Unicode version leaves unassigned is refused
//! ([`crate::pyunicode::check_assigned`]): a newer Python may call it a word character.
//!
//! Request (`QDPSHIN1`), little-endian:
//!
//! ```text
//! magic 8 | mode u32 (1 = code-v1) | k u32 | max_doc_bytes u64 | n_docs u64
//!         | n_docs x u32 lengths | the documents' UTF-8 bytes, concatenated
//! ```
//!
//! Reply (`QDPSHOK1`):
//!
//! ```text
//! magic 8 | n_docs u64 | per doc: truncated u8 | n_tokens u64 | n_shingles u32
//!                       | n_shingles x u32 lengths | the shingles' bytes, in byte order
//! ```

use std::collections::BTreeSet;

use crate::pyunicode;
use crate::wire::Cursor;

pub const INPUT_MAGIC: &[u8; 8] = b"QDPSHIN1";
pub const OUTPUT_MAGIC: &[u8; 8] = b"QDPSHOK1";
/// `qd_data.config.SHINGLE_CODE_V1`'s code on the wire. Whitespace shingles stay in Python.
pub const MODE_CODE_V1: u32 = 1;
/// One request's bound.
pub const MAX_INPUT_BYTES: u64 = 1 << 30;
/// Documents per request.
pub const MAX_DOCS: u64 = 1 << 24;
/// `k` above this is refused: no caller shingles wider than a sentence.
pub const MAX_K: u32 = 64;

/// The multi-character operators, in the reference regex's alternation order.
pub const OPERATORS: [&str; 35] = [
    "===", "!==", "<<=", ">>=", "**=", "//=", "...", "..=", "!=", "==", "<=", ">=", "&&", "||",
    "->", "=>", "::", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<", ">>", "++", "--", "**",
    "//", ":=", "?.", "??", "..",
];

/// Tokens whose presence makes a short document a patch (`_CODE_OPERATORS`).
pub const CODE_OPERATORS: [&str; 54] = [
    "===", "!==", "<<=", ">>=", "**=", "//=", "...", "..=", "!=", "==", "<=", ">=", "&&", "||",
    "->", "=>", "::", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<", ">>", "++", "--", "**",
    "//", ":=", "?.", "??", "..", "=", "<", ">", "&", "|", "+", "*", "/", "%", "^", "~", "(", ")",
    "[", "]", "{", "}", ";", "\\",
];

/// CPython's `str.isspace` (`_PyUnicode_IsWhitespace`): bidirectional class WS, B or S, or
/// category Zs. The parity fixture carries Python's own list over every code point.
pub fn is_py_space(c: char) -> bool {
    matches!(
        u32::from(c),
        0x09..=0x0D
            | 0x1C..=0x20
            | 0x85
            | 0xA0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
    )
}

/// Step 1: unified-diff headers and markers removed line by line.
fn strip_diff(text: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    for raw_line in text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.starts_with("diff --git ")
            || line.starts_with("index ")
            || line.starts_with("--- ")
            || line.starts_with("+++ ")
        {
            out.push("");
            continue;
        }
        let kept = if let Some(rest) = line.strip_prefix("@@") {
            rest.find("@@").map_or("", |end| &rest[end + 2..])
        } else if (line.starts_with('+') && !line.starts_with("+++"))
            || (line.starts_with('-') && !line.starts_with("---"))
        {
            &line[1..]
        } else {
            line
        };
        out.push(kept);
    }
    out.join("\n")
}

/// Step 2: comments removed outside quote literals.
fn strip_comments(text: &str) -> String {
    let s: Vec<char> = text.chars().collect();
    let n = s.len();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    while i < n {
        let ch = s[i];
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q || ch == '\n' {
                in_quote = None;
            }
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == '"' || ch == '\'' {
            in_quote = Some(ch);
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == '/' && i + 1 < n && s[i + 1] == '*' {
            i += 2;
            while i + 1 < n && !(s[i] == '*' && s[i + 1] == '/') {
                if s[i] == '\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = if i + 1 < n { i + 2 } else { n };
            out.push(' ');
            continue;
        }
        if (ch == '/' && i + 1 < n && s[i + 1] == '/') || ch == '#' {
            while i < n && s[i] != '\n' {
                i += 1;
            }
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Step 3: `_CODE_TOKEN.findall(text)`.
fn findall(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < text.len() {
        let rest = &text[at..];
        let c = rest.chars().next().expect("at is below the length");
        if pyunicode::is_word(c) {
            let end = rest
                .char_indices()
                .find(|&(_, d)| !pyunicode::is_word(d))
                .map_or(rest.len(), |(i, _)| i);
            out.push(&rest[..end]);
            at += end;
        } else if let Some(op) = OPERATORS.iter().find(|op| rest.starts_with(**op)) {
            out.push(&rest[..op.len()]);
            at += op.len();
        } else {
            if !is_py_space(c) {
                out.push(&rest[..c.len_utf8()]);
            }
            at += c.len_utf8();
        }
    }
    out
}

/// The code-aware tokens of `text` (`_code_tokens`).
pub fn code_tokens(text: &str) -> Vec<String> {
    let stripped = strip_comments(&strip_diff(text));
    let tokens = findall(&stripped);
    if tokens.is_empty() && !text.chars().all(is_py_space) {
        return findall(text).into_iter().map(str::to_owned).collect();
    }
    tokens.into_iter().map(str::to_owned).collect()
}

/// One document's shingles.
#[derive(Debug, PartialEq, Eq)]
pub struct Shingled {
    pub shingles: BTreeSet<String>,
    pub truncated: bool,
    pub n_tokens: usize,
}

/// `qd_data.minhash.shingle(text, k=k, max_doc_bytes=max_doc_bytes, mode="code-v1")`.
pub fn shingle(text: &str, k: usize, max_doc_bytes: usize) -> Result<Shingled, String> {
    if k < 1 {
        return Err(format!("shingle size must be >= 1, got {k}"));
    }
    if max_doc_bytes < 1 {
        return Err(format!("max_doc_bytes must be >= 1, got {max_doc_bytes}"));
    }
    pyunicode::check_assigned(text)?;
    let truncated = text.len() > max_doc_bytes;
    let text = if truncated {
        let mut end = max_doc_bytes;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        &text[..end]
    } else {
        text
    };
    let tokens = code_tokens(text);
    let grams =
        |width: usize| -> BTreeSet<String> { tokens.windows(width).map(|w| w.join(" ")).collect() };
    let shingles = if tokens.len() < k {
        if tokens.len() >= 3 && tokens.iter().any(|t| CODE_OPERATORS.contains(&t.as_str())) {
            grams(k.min(2))
        } else if tokens.is_empty() {
            BTreeSet::new()
        } else {
            BTreeSet::from([tokens.join(" ")])
        }
    } else {
        grams(k)
    };
    Ok(Shingled {
        shingles,
        truncated,
        n_tokens: tokens.len(),
    })
}

/// A parsed request.
#[derive(Debug)]
pub struct Request<'b> {
    pub k: usize,
    pub max_doc_bytes: usize,
    pub docs: Vec<&'b str>,
}

/// Parse and validate a request.
pub fn parse(buf: &[u8]) -> Result<Request<'_>, String> {
    if buf.len() as u64 > MAX_INPUT_BYTES {
        return Err(format!(
            "input is {} bytes; the bound is {MAX_INPUT_BYTES}",
            buf.len()
        ));
    }
    let mut c = Cursor::new(buf);
    if &buf[c.take(8, "the magic")?] != INPUT_MAGIC {
        return Err(format!(
            "input does not start with {:?}",
            String::from_utf8_lossy(INPUT_MAGIC)
        ));
    }
    let mode = c.u32("mode")?;
    if mode != MODE_CODE_V1 {
        return Err(format!(
            "shingle mode {mode} is not {MODE_CODE_V1} (code-v1); whitespace shingles are \
             qd_data.minhash's own"
        ));
    }
    let k = c.u32("k")?;
    if k == 0 || k > MAX_K {
        return Err(format!("k {k} is outside 1..={MAX_K}"));
    }
    let max_doc_bytes = c.u64("max_doc_bytes")?;
    if max_doc_bytes == 0 || max_doc_bytes > MAX_INPUT_BYTES {
        return Err(format!(
            "max_doc_bytes {max_doc_bytes} is outside 1..={MAX_INPUT_BYTES}"
        ));
    }
    let n_docs = c.u64("n_docs")?;
    if n_docs > MAX_DOCS {
        return Err(format!("{n_docs} documents; the bound is {MAX_DOCS}"));
    }
    let n = n_docs as usize;
    let lengths = c.take(
        n.checked_mul(4).ok_or("the length count overflows")?,
        "document lengths",
    )?;
    let mut docs = Vec::with_capacity(n);
    for (i, len) in buf[lengths].as_chunks::<4>().0.iter().enumerate() {
        let range = c.take(u32::from_le_bytes(*len) as usize, "document bytes")?;
        let doc = std::str::from_utf8(&buf[range])
            .map_err(|e| format!("document {i} is not UTF-8: {e}"))?;
        docs.push(doc);
    }
    if c.at != buf.len() {
        return Err(format!(
            "{} byte(s) follow the last document",
            buf.len() - c.at
        ));
    }
    Ok(Request {
        k: k as usize,
        max_doc_bytes: max_doc_bytes as usize,
        docs,
    })
}

/// The reply's bytes (`QDPSHOK1`).
pub fn encode_output(results: &[Shingled]) -> Result<Vec<u8>, String> {
    let mut out = OUTPUT_MAGIC.to_vec();
    out.extend_from_slice(&(results.len() as u64).to_le_bytes());
    for r in results {
        out.push(u8::from(r.truncated));
        out.extend_from_slice(&(r.n_tokens as u64).to_le_bytes());
        let n = u32::try_from(r.shingles.len()).map_err(|_| "too many shingles in one document")?;
        out.extend_from_slice(&n.to_le_bytes());
        for s in &r.shingles {
            let len = u32::try_from(s.len()).map_err(|_| "a shingle passes 4 GiB")?;
            out.extend_from_slice(&len.to_le_bytes());
        }
        for s in &r.shingles {
            out.extend_from_slice(s.as_bytes());
        }
    }
    Ok(out)
}

/// `qd-prep shingle`: request bytes in, reply bytes and a summary line out. Documents are
/// independent, so the reply does not depend on `_threads`; they are shingled in order.
pub fn run_shingle(buf: &[u8], _threads: usize) -> Result<(Vec<u8>, String), String> {
    let request = parse(buf)?;
    let mut results = Vec::with_capacity(request.docs.len());
    for (i, doc) in request.docs.iter().enumerate() {
        results.push(
            shingle(doc, request.k, request.max_doc_bytes)
                .map_err(|e| format!("document {i}: {e}"))?,
        );
    }
    let truncated = results.iter().filter(|r| r.truncated).count();
    Ok((
        encode_output(&results)?,
        format!(
            "qd-prep shingle: {} documents, code-v1, k={} ({truncated} truncated at {} bytes)",
            results.len(),
            request.k,
            request.max_doc_bytes
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(items: &[&str]) -> BTreeSet<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn diff_markers_and_comments_do_not_change_the_shingles_but_an_operator_flip_does() {
        let a = "@@ -10,2 +10,2 @@\n+if a != b:\n+    return x <= y  # guard bounds\n";
        let b =
            "--- a/foo.py\n+++ b/foo.py\n-if a != b:\n-    return x <= y  // different comment\n";
        let flipped = "if a == b:\n    return x < y\n";
        let (sa, sb, sf) = (
            shingle(a, 5, 1 << 18).unwrap(),
            shingle(b, 5, 1 << 18).unwrap(),
            shingle(flipped, 5, 1 << 18).unwrap(),
        );
        assert!(sa.shingles.len() > 1);
        assert_eq!(sa.shingles, sb.shingles);
        assert!(sa.shingles.is_disjoint(&sf.shingles));
    }

    #[test]
    fn a_short_patch_uses_bigrams_and_a_short_sentence_one_shingle() {
        let tiny = shingle("+a != b  # fix", 5, 1 << 18).unwrap();
        assert_eq!(tiny.shingles, set(&["a !=", "!= b"]));
        assert_eq!(tiny.n_tokens, 3);
        let words = shingle("just three words", 5, 1 << 18).unwrap();
        assert_eq!(words.shingles, set(&["just three words"]));
    }

    #[test]
    fn a_comment_only_document_is_tokenised_unstripped_and_a_blank_one_is_empty() {
        let only = shingle("# just a note", 5, 1 << 18).unwrap();
        assert_eq!(only.shingles, set(&["# just a note"]));
        let blank = shingle(" \u{3000}\n\u{1c}", 5, 1 << 18).unwrap();
        assert!(blank.shingles.is_empty() && blank.n_tokens == 0);
    }

    #[test]
    fn quotes_hide_comment_markers_and_end_at_the_line() {
        let s = shingle("x = '#not' # gone\ny = \"a//b\"", 1, 1 << 18).unwrap();
        assert!(s.shingles.contains("not") && s.shingles.contains("b"));
        assert!(!s.shingles.contains("gone"));
    }

    #[test]
    fn truncation_cuts_on_a_character_boundary_and_says_so() {
        let s = shingle("ab é", 1, 4).unwrap();
        assert!(s.truncated);
        assert_eq!(s.shingles, set(&["ab"]));
    }

    #[test]
    fn requests_round_trip_and_malformed_ones_are_refused() {
        let mut buf = INPUT_MAGIC.to_vec();
        for v in [MODE_CODE_V1, 5] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(1u64 << 18).to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        for d in ["a b", "x != y"] {
            buf.extend_from_slice(&(d.len() as u32).to_le_bytes());
        }
        buf.extend_from_slice(b"a bx != y");
        let (reply, _) = run_shingle(&buf, 1).unwrap();
        assert_eq!(&reply[..8], OUTPUT_MAGIC);
        assert_eq!(u64::from_le_bytes(reply[8..16].try_into().unwrap()), 2);
        let mut mode = buf.clone();
        mode[8] = 0;
        assert!(parse(&mode).unwrap_err().contains("mode"));
        let mut k = buf.clone();
        k[12..16].copy_from_slice(&0u32.to_le_bytes());
        assert!(parse(&k).unwrap_err().contains("k 0"));
        let mut trailing = buf.clone();
        trailing.push(b'z');
        assert!(parse(&trailing).unwrap_err().contains("follow the last"));
        let mut bad_utf8 = buf.clone();
        let last = bad_utf8.len() - 1;
        bad_utf8[last] = 0xFF;
        assert!(parse(&bad_utf8).unwrap_err().contains("UTF-8"));
        assert!(
            shingle("a \u{0378} b", 5, 1 << 18).is_err(),
            "U+0378 is unassigned"
        );
    }
}
