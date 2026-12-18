//! Code-aware lexical tokenization and short-target matching: ONE matcher for `qd-prep`,
//! pool builders, replay decontamination, and `qd-train-data`.
//!
//! Word-only 8-gram containment strips code operators and punctuation and is blind to targets
//! shorter than `n` tokens. This module provides:
//!
//! 1. **Lexical code normalization** ([`strip_diff_and_comments`], [`code_tokens`]):
//!    - Strips unified-diff metadata (`diff --git`, `index`, `---`, `+++`, `@@ ... @@`) and
//!      leading `+`/`-` diff hunk markers.
//!    - Strips `/* ... */`, `// ...`, and `# ...` comments outside quoted strings.
//!    - Preserves multi-character operators (`!=`, `==`, `<=`, `>=`, `&&`, `||`, `->`, `=>`,
//!      `::`, `+=`, `-=`, etc.) and single-character punctuation/operator tokens alongside
//!      lowercased Unicode `\w+` identifiers/words ([`crate::pyunicode`]).
//! 2. **Line-level and whole-text short-target hashing** ([`ShortTargets`]):
//!    - Code targets (containing code operators/delimiters) are normalized with [`code_normalised`]
//!      so `a != b` never matches `a == b`.
//!    - Prose targets (no code operators) are normalized with [`normalised`] (lowercased `\w+`
//!      words).
//!    - Matches both whole-text equality AND embedded line / multi-line windows inside longer
//!      rows, plus short code `code_k`-gram containment for short operator-heavy patches embedded
//!      inside longer lines or files.

use std::collections::{BTreeMap, BTreeSet};

use crate::blake2b::Keyed;
use crate::pyunicode;

/// Default k-gram length for short code targets containing operators/punctuation.
pub const DEFAULT_CODE_K: usize = 3;

/// The rule's name, written into the containment attestation (`exact_short.rule`) and required
/// by `qd_train.exclusions.read_exclusions` and `qd-train-data`, so a list made without this
/// code-aware tier is refused.
pub const EXACT_SHORT_RULE: &str = "exact-short-v2: code-aware lexical tokenizer (strips \
    unified-diff markers and comments, keeps operators and punctuation) with shorter code \
    k-grams and line-level normalized short-target hashing; both whole-row and embedded \
    short-target matches are enforced hits";

/// Multi-character operators matched greedily (3-char before 2-char).
const MULTI_CHAR_OPS_3: &[&str] = &["===", "!==", "<<=", ">>=", "**=", "//=", "...", "..="];
const MULTI_CHAR_OPS_2: &[&str] = &[
    "!=", "==", "<=", ">=", "&&", "||", "->", "=>", "::", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
    "^=", "<<", ">>", "++", "--", "**", "//", ":=", "?.", "??", "..",
];

/// Returns `true` if `tok` is a code operator or syntax delimiter that distinguishes code
/// expressions from plain prose punctuation (e.g. `!=`, `<=`, `=`, `(`, `)`, `{`, `}`, `;`).
pub fn is_code_operator_token(tok: &str) -> bool {
    if MULTI_CHAR_OPS_3.contains(&tok) || MULTI_CHAR_OPS_2.contains(&tok) {
        return true;
    }
    matches!(
        tok,
        "=" | "<"
            | ">"
            | "&"
            | "|"
            | "+"
            | "*"
            | "%"
            | "^"
            | "~"
            | "("
            | ")"
            | "["
            | "]"
            | "{"
            | "}"
            | ";"
            | "\\"
    )
}

/// Strip unified-diff headers/prefixes and `/* ... */`, `// ...`, `# ...` comments (outside
/// quoted strings) while preserving line structure.
pub fn strip_diff_and_comments(text: &str) -> String {
    // Pass 1: strip unified-diff metadata and leading '+'/'-' hunk markers per line.
    let mut diff_stripped = String::with_capacity(text.len());
    for (idx, raw_line) in text.split('\n').enumerate() {
        if idx > 0 {
            diff_stripped.push('\n');
        }
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.starts_with("diff --git ")
            || line.starts_with("index ")
            || line.starts_with("--- ")
            || line.starts_with("+++ ")
        {
            continue;
        }
        let line = if let Some(rest) = line.strip_prefix("@@") {
            if let Some(pos) = rest.find("@@") {
                &rest[pos + 2..]
            } else {
                ""
            }
        } else if (line.starts_with('+') && !line.starts_with("+++"))
            || (line.starts_with('-') && !line.starts_with("---"))
        {
            &line[1..]
        } else {
            line
        };
        diff_stripped.push_str(line);
    }

    // Pass 2: strip block comments (`/* ... */`) and line comments (`// ...`, `# ...`)
    // outside single- and double-quoted string literals.
    let bytes = diff_stripped.as_bytes();
    let mut out = String::with_capacity(diff_stripped.len());
    let mut i = 0;
    let mut in_quote: Option<u8> = None;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q || b == b'\n' {
                // The closing quote, or a newline: a string literal does not span lines.
                in_quote = None;
            }
            // Copy one full UTF-8 char starting at `i`.
            let ch = diff_stripped[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_quote = Some(b);
            out.push(b as char);
            i += 1;
            continue;
        }
        // Block comment: /* ... */
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            } else {
                i = bytes.len();
            }
            out.push(' ');
            continue;
        }
        // Line comment: // ... or # ...
        if (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') || b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let ch = diff_stripped[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Tokenize already-stripped, lowercased text into words (`\w+`), multi-char operators, and
/// single-char punctuation/operators.
fn tokenize_lowered(lowered: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let bytes = lowered.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = lowered[i..].chars().next().unwrap();
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        if pyunicode::is_word(ch) {
            let start = i;
            i += ch.len_utf8();
            while i < bytes.len() {
                let next = lowered[i..].chars().next().unwrap();
                if pyunicode::is_word(next) {
                    i += next.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(lowered[start..i].to_owned());
            continue;
        }
        // Check 3-char, then 2-char multi-character operators.
        let rest = &lowered[i..];
        if let Some(&op) = MULTI_CHAR_OPS_3.iter().find(|&&op| rest.starts_with(op)) {
            tokens.push(op.to_owned());
            i += op.len();
            continue;
        }
        if let Some(&op) = MULTI_CHAR_OPS_2.iter().find(|&&op| rest.starts_with(op)) {
            tokens.push(op.to_owned());
            i += op.len();
            continue;
        }
        if ch.is_ascii_punctuation() {
            tokens.push(ch.to_string());
        }
        i += ch.len_utf8();
    }
    tokens
}

/// Code-aware lexical tokens of `text`: strips diff markers and comments, lowercases via
/// `pyunicode`, and keeps identifiers/words, multi-char operators, and ASCII punctuation.
pub fn code_tokens(text: &str) -> Vec<String> {
    let stripped = strip_diff_and_comments(text);
    let lowered = pyunicode::lower(&stripped);
    tokenize_lowered(&lowered)
}

/// Whether `tokens` contains any code operator or syntax delimiter.
pub fn has_code_operator(tokens: &[String]) -> bool {
    tokens.iter().any(|t| is_code_operator_token(t))
}

/// Code-aware normalized string: code tokens joined by a single space.
pub fn code_normalised(text: &str) -> String {
    code_tokens(text).join(" ")
}

/// `text` lower-cased and reduced to its `\w+` words joined by one space.
pub fn normalised(text: &str) -> String {
    let stripped = strip_diff_and_comments(text);
    let lowered = pyunicode::lower(&stripped);
    pyunicode::words(&lowered).join(" ")
}

/// How many `\w+` words `text` has (after stripping diff markers and comments).
pub fn word_count(text: &str) -> usize {
    let stripped = strip_diff_and_comments(text);
    let lowered = pyunicode::lower(&stripped);
    pyunicode::words(&lowered).len()
}

/// How many code-aware tokens `text` has.
pub fn token_count(text: &str) -> usize {
    code_tokens(text).len()
}

/// Hash a slice of tokens into distinct sorted 64-bit BLAKE2b k-gram digests.
pub fn token_kgrams(tokens: &[String], k: usize, hasher: &Keyed) -> Result<Vec<u64>, String> {
    if k == 0 || tokens.len() < k {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(tokens.len() + 1 - k);
    let mut joined = String::new();
    for window in tokens.windows(k) {
        joined.clear();
        for (i, w) in window.iter().enumerate() {
            if i > 0 {
                joined.push(' ');
            }
            joined.push_str(w);
        }
        out.push(hasher.u64_be(joined.as_bytes())?);
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Classify a normalized target string and count its non-empty lines for short-target matching.
fn short_key(text: &str) -> Option<(String, bool, usize)> {
    let stripped = strip_diff_and_comments(text);
    let lowered = pyunicode::lower(&stripped);
    let toks = tokenize_lowered(&lowered);
    if toks.is_empty() {
        return None;
    }
    let is_code = has_code_operator(&toks);
    let key = if is_code {
        toks.join(" ")
    } else {
        let words = pyunicode::words(&lowered);
        if words.is_empty() {
            return None;
        }
        words.join(" ")
    };
    let non_empty_lines = stripped
        .lines()
        .filter(|l| {
            let ll = pyunicode::lower(l);
            if is_code {
                !tokenize_lowered(&ll).is_empty()
            } else {
                !pyunicode::words(&ll).is_empty()
            }
        })
        .count()
        .max(1);
    Some((key, is_code, non_empty_lines))
}

/// A target set's short targets (fewer than `n` code tokens, or fewer than `n` words for prose),
/// supporting both whole-text and line-level embedded matching plus short code `code_k`-grams.
#[derive(Clone, Debug, Default)]
pub struct ShortTargets {
    /// Code-normalized short target key -> target row indices (ascending).
    code_by_text: BTreeMap<String, Vec<usize>>,
    /// Prose-normalized short target key -> target row indices (ascending).
    prose_by_text: BTreeMap<String, Vec<usize>>,
    /// Distinct non-empty line counts among code short targets.
    code_line_lens: BTreeSet<usize>,
    /// Distinct non-empty line counts among prose short targets.
    prose_line_lens: BTreeSet<usize>,
    /// Code k-gram inverted index for short code targets (`code_k <= tokens.len() < n`).
    code_k_rows_of: BTreeMap<u64, Vec<usize>>,
    /// Number of distinct code k-grams per target index (for short code targets).
    code_k_sizes: BTreeMap<usize, u32>,
    /// The target key text for each target index (for reporting).
    key_of_row: BTreeMap<usize, String>,
    n: usize,
    code_k: usize,
}

impl ShortTargets {
    /// Build short-target index among `texts` (`(row index, text)`), for n-grams of `n` tokens
    /// and short code k-grams of `DEFAULT_CODE_K.min(n)`.
    pub fn build<'a>(texts: impl IntoIterator<Item = (usize, &'a str)>, n: usize) -> Self {
        Self::build_with_code_k(texts, n, DEFAULT_CODE_K.min(n.max(1)))
    }

    /// Build short-target index with an explicit `code_k` for short code k-grams.
    pub fn build_with_code_k<'a>(
        texts: impl IntoIterator<Item = (usize, &'a str)>,
        n: usize,
        code_k: usize,
    ) -> Self {
        let eff_code_k = code_k.clamp(1, n.max(1));
        let mut code_by_text: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut prose_by_text: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut code_line_lens: BTreeSet<usize> = BTreeSet::new();
        let mut prose_line_lens: BTreeSet<usize> = BTreeSet::new();
        let mut code_k_rows_of: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        let mut code_k_sizes: BTreeMap<usize, u32> = BTreeMap::new();
        let mut key_of_row: BTreeMap<usize, String> = BTreeMap::new();
        let hasher = Keyed::new(&[], 8).expect("blake2b 8-byte unkeyed");

        for (i, text) in texts {
            let toks = code_tokens(text);
            if toks.is_empty() || toks.len() >= n {
                continue;
            }
            let Some((key, is_code, line_len)) = short_key(text) else {
                continue;
            };
            key_of_row.insert(i, key.clone());
            if is_code {
                code_by_text.entry(key).or_default().push(i);
                code_line_lens.insert(line_len);
                if toks.len() >= eff_code_k
                    && let Ok(grams) = token_kgrams(&toks, eff_code_k, &hasher)
                    && !grams.is_empty()
                {
                    code_k_sizes.insert(i, grams.len() as u32);
                    for g in grams {
                        code_k_rows_of.entry(g).or_default().push(i);
                    }
                }
            } else {
                prose_by_text.entry(key).or_default().push(i);
                prose_line_lens.insert(line_len);
            }
        }
        ShortTargets {
            code_by_text,
            prose_by_text,
            code_line_lens,
            prose_line_lens,
            code_k_rows_of,
            code_k_sizes,
            key_of_row,
            n,
            code_k: eff_code_k,
        }
    }

    /// The n this was built for.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The short code k-gram size this was built for.
    pub fn code_k(&self) -> usize {
        self.code_k
    }

    /// Short target rows (not distinct texts).
    pub fn rows(&self) -> usize {
        self.code_by_text.values().map(Vec::len).sum::<usize>()
            + self.prose_by_text.values().map(Vec::len).sum::<usize>()
    }

    /// Distinct short target texts.
    pub fn distinct(&self) -> usize {
        self.code_by_text.len() + self.prose_by_text.len()
    }

    pub fn is_empty(&self) -> bool {
        self.code_by_text.is_empty() && self.prose_by_text.is_empty()
    }

    /// Every distinct normalised short target text and its rows, in text order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[usize])> {
        self.code_by_text
            .iter()
            .chain(self.prose_by_text.iter())
            .map(|(k, v)| (k.as_str(), v.as_slice()))
    }

    /// The target rows whose normalised text equals the whole of `text`'s.
    pub fn whole(&self, text: &str) -> Option<&[usize]> {
        let stripped = strip_diff_and_comments(text);
        let lowered = pyunicode::lower(&stripped);
        let toks = tokenize_lowered(&lowered);
        if toks.is_empty() {
            return None;
        }
        if has_code_operator(&toks) {
            let key = toks.join(" ");
            self.code_by_text.get(&key).map(Vec::as_slice)
        } else {
            let key = pyunicode::words(&lowered).join(" ");
            self.prose_by_text.get(&key).map(Vec::as_slice)
        }
    }

    /// Match `text` against short targets using:
    /// 1. Whole-text normalized equality,
    /// 2. Line-level (and sliding multi-line window) normalized equality, and
    /// 3. Short code `code_k`-gram containment at `threshold` (e.g. `a != b` embedded inside
    ///    `if (a != b) return 1;`).
    ///
    /// Returns `(target_row_index, shared_kgrams, target_kgrams)` sorted by `target_row_index`.
    /// Whole/line exact matches have `(0, 0)` unless also matched by code k-grams.
    pub fn match_rows(&self, text: &str, threshold: f64) -> Vec<(usize, u32, u32)> {
        if self.is_empty() {
            return Vec::new();
        }
        let mut hits: BTreeMap<usize, (u32, u32)> = BTreeMap::new();
        let stripped = strip_diff_and_comments(text);
        let lowered = pyunicode::lower(&stripped);

        // 1 & 2a: Code short targets (whole + line/window).
        if !self.code_by_text.is_empty() {
            let all_toks = tokenize_lowered(&lowered);
            if !all_toks.is_empty() {
                let whole_key = all_toks.join(" ");
                if let Some(ts) = self.code_by_text.get(&whole_key) {
                    for &t in ts {
                        hits.entry(t).or_insert((0, 0));
                    }
                }
            }
            let line_norms: Vec<String> = lowered
                .lines()
                .map(|l| tokenize_lowered(l).join(" "))
                .filter(|s| !s.is_empty())
                .collect();
            for &win_len in &self.code_line_lens {
                if win_len == 0 || win_len > line_norms.len() {
                    continue;
                }
                for window in line_norms.windows(win_len) {
                    let candidate = window.join(" ");
                    if let Some(ts) = self.code_by_text.get(&candidate) {
                        for &t in ts {
                            hits.entry(t).or_insert((0, 0));
                        }
                    }
                }
            }
        }

        // 1 & 2b: Prose short targets (whole + line/window).
        if !self.prose_by_text.is_empty() {
            let whole_words = pyunicode::words(&lowered).join(" ");
            if !whole_words.is_empty()
                && let Some(ts) = self.prose_by_text.get(&whole_words)
            {
                for &t in ts {
                    hits.entry(t).or_insert((0, 0));
                }
            }
            let line_norms: Vec<String> = lowered
                .lines()
                .map(|l| pyunicode::words(l).join(" "))
                .filter(|s| !s.is_empty())
                .collect();
            for &win_len in &self.prose_line_lens {
                if win_len == 0 || win_len > line_norms.len() {
                    continue;
                }
                for window in line_norms.windows(win_len) {
                    let candidate = window.join(" ");
                    if let Some(ts) = self.prose_by_text.get(&candidate) {
                        for &t in ts {
                            hits.entry(t).or_insert((0, 0));
                        }
                    }
                }
            }
        }

        // 3: Short code k-gram containment (catches `a != b` inside `if a != b:`).
        if !self.code_k_rows_of.is_empty() {
            let toks = tokenize_lowered(&lowered);
            if toks.len() >= self.code_k {
                let hasher = Keyed::new(&[], 8).expect("blake2b 8-byte unkeyed");
                if let Ok(grams) = token_kgrams(&toks, self.code_k, &hasher) {
                    let mut counts: BTreeMap<usize, u32> = BTreeMap::new();
                    for g in grams {
                        if let Some(ts) = self.code_k_rows_of.get(&g) {
                            for &t in ts {
                                *counts.entry(t).or_insert(0) += 1;
                            }
                        }
                    }
                    for (t, c) in counts {
                        let denom = self.code_k_sizes[&t];
                        if f64::from(c) / f64::from(denom) >= threshold {
                            hits.insert(t, (c, denom));
                        }
                    }
                }
            }
        }

        hits.into_iter().map(|(t, (s, d))| (t, s, d)).collect()
    }

    /// The normalised short targets matched inside `text` (whole, line-embedded, or code k-gram).
    pub fn embedded<'a>(&'a self, text: &str) -> Vec<&'a str> {
        let mut found: BTreeSet<&str> = BTreeSet::new();
        for (row_idx, _, _) in self.match_rows(text, 0.5) {
            if let Some(k) = self.key_of_row.get(&row_idx) {
                found.insert(k.as_str());
            }
        }
        found.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalisation_lowers_and_drops_punctuation() {
        assert_eq!(
            normalised("  Set a Timer, for TEN minutes! "),
            "set a timer for ten minutes"
        );
        assert_eq!(normalised("what's up"), "what s up");
        assert_eq!(word_count("what's up"), 3);
    }

    #[test]
    fn code_tokenizer_strips_diff_markers_and_comments_and_keeps_operators() {
        let patch = "@@ -1,3 +1,3 @@\n+if (a != b) { // fix condition\n-    return x <= y; /* old */\n+# python comment\n";
        let toks = code_tokens(patch);
        assert_eq!(
            toks,
            vec![
                "if", "(", "a", "!=", "b", ")", "{", "return", "x", "<=", "y", ";"
            ]
        );
        assert!(has_code_operator(&toks));
    }

    #[test]
    fn operator_flip_does_not_match() {
        let targets = ShortTargets::build([(0, "+a != b // fix"), (1, "+x <= y")], 8);
        assert!(
            !targets
                .match_rows("def f(a, b):\n    if a != b:\n        return 1", 0.5)
                .is_empty()
        );
        assert!(
            targets
                .match_rows("def f(a, b):\n    if a == b:\n        return 1", 0.5)
                .is_empty()
        );
        assert!(
            !targets
                .match_rows("if (x <= y) { do_thing(); }", 0.5)
                .is_empty()
        );
        assert!(
            targets
                .match_rows("if (x < y) { do_thing(); }", 0.5)
                .is_empty()
        );
    }

    #[test]
    fn whole_matches_only_the_whole_text_and_embedded_matches_a_line() {
        let targets = ShortTargets::build(
            [
                (0, "Thank you!"),
                (1, "a much longer target of many words here today"),
            ],
            8,
        );
        assert_eq!(targets.distinct(), 1);
        assert_eq!(targets.whole("thank  YOU"), Some(&[0][..]));
        assert_eq!(targets.whole("please thank you"), None);
        let text = "a longer row\nthank you\nmore text";
        assert_eq!(targets.whole(text), None);
        assert_eq!(targets.embedded(text), vec!["thank you"]);
        assert_eq!(targets.match_rows(text, 0.5), vec![(0, 0, 0)]);
    }

    #[test]
    fn a_target_of_n_or_more_words_is_not_short_and_an_empty_one_is_nothing() {
        let t = ShortTargets::build([(0, "one two three"), (1, "..."), (2, "x")], 3);
        // `...` is a 3-char operator token (1 token), `x` is 1 token, `one two three` is 3 tokens (>= n).
        assert_eq!(t.whole("one two three"), None);
        assert_eq!(t.whole("x"), Some(&[2][..]));
    }
}
