//! Pure-Rust lexical normalization for code-aware containment matching.
//!
//! Strips line comments (`// ...`, `# ...`) and block comments (`/* ... */`), normalizes
//! string literals (`"..."`, `'...'`, `` `...` ``, `"""..."""`, `'''...'''`) to `STR`,
//! normalizes standalone numeric literals to `NUM`, and collapses whitespace.
//!
//! Pure Rust (`std` only) with zero C dependencies so `qd-prep` continues to cross-compile
//! cleanly for aarch64 hosts without a Rust toolchain.

/// Version identifier written into `attestation.json` (`normalization.version`) and verified
/// by `qd_train.exclusions.read_exclusions`.
pub const LEXICAL_NORM_VERSION: &str = "lex-norm-v1";

/// Human-readable description of the lexical normalization pass written into
/// `attestation.json` (`normalization.rule`).
pub const LEXICAL_NORM_RULE: &str = "lex-norm-v1: pure-Rust lexical normalization alongside raw \
    word n-grams; strips //, #, and /* */ comments, collapses whitespace, and normalizes string \
    literals to STR and numeric literals to NUM before computing n-gram hashes";

/// Return `true` if `ch` is an identifier/word character that can precede an apostrophe or
/// numeric suffix (preventing English contractions like `don't` or identifiers like `idx2`
/// from being misparsed as string or numeric literals).
fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// Normalize source code lexically:
/// - Strip `/* ... */` block comments and `// ...` / `# ...` line comments.
/// - Replace string literals (`"""..."""`, `'''...'''`, `"..."`, single-line `'...'`, `` `...` ``,
///   with optional Python prefixes `r`, `b`, `f`, `u`, `rb`, `rf`, `br`, `fr`) with `STR`.
/// - Replace standalone ASCII numeric literals (hex, binary, octal, int, float, scientific)
///   with `NUM`.
/// - Collapse all whitespace runs into a single ASCII space.
pub fn normalize_code_lexical(text: &str) -> String {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;
    let mut last_char: Option<char> = None;

    let push_space = |out: &mut String| {
        if !out.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
    };

    let push_token = |out: &mut String, tok: &str| {
        push_space(out);
        out.push_str(tok);
        out.push(' ');
    };

    while i < len {
        let b = bytes[i];

        // 1. Whitespace -> collapse to single space.
        if b.is_ascii_whitespace() {
            push_space(&mut out);
            last_char = Some(' ');
            i += 1;
            continue;
        }

        // 2. Line comments: `// ...` and `# ...`
        if (b == b'/' && i + 1 < len && bytes[i + 1] == b'/') || b == b'#' {
            push_space(&mut out);
            last_char = Some(' ');
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // 3. Block comments: `/* ... */`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            push_space(&mut out);
            last_char = Some(' ');
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }

        // 4. Python string prefix before a quote (`r"..."`, `f'...'`, `rb"""..."""`, etc.)
        if !last_char.is_some_and(is_word_char)
            && let Some(quote_idx) = python_string_prefix_end(bytes, i)
        {
            let quote = bytes[quote_idx];
            if let Some(after) = consume_string_literal(bytes, quote_idx, quote) {
                push_token(&mut out, "STR");
                last_char = Some(' ');
                i = after;
                continue;
            }
        }

        // 5. Triple-quoted strings (`"""..."""`, `'''...'''`), double-quoted (`"..."`),
        //    backtick strings (`` `...` ``), and single-quoted (`'...'` when not an apostrophe
        //    or Rust lifetime).
        if b == b'"'
            || b == b'`'
            || (b == b'\''
                && !last_char.is_some_and(is_word_char)
                && !is_rust_lifetime(bytes, i, last_char))
        {
            if let Some(after) = consume_string_literal(bytes, i, b) {
                push_token(&mut out, "STR");
                last_char = Some(' ');
                i = after;
                continue;
            }
        }

        // 6. Standalone ASCII numeric literals (not part of an identifier like `idx2`).
        if b.is_ascii_digit() && !last_char.is_some_and(is_word_char) {
            i = consume_number(bytes, i);
            push_token(&mut out, "NUM");
            last_char = Some(' ');
            continue;
        }

        // 7. Regular UTF-8 character.
        let ch = text[i..].chars().next().expect("valid utf-8 boundary");
        if ch.is_whitespace() {
            push_space(&mut out);
            last_char = Some(' ');
        } else {
            out.push(ch);
            last_char = Some(ch);
        }
        i += ch.len_utf8();
    }

    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Return `true` if `bytes[start..]` looks like a Rust lifetime (`'a`, `'static`, `'_`)
/// rather than a single-quoted string or char literal.
fn is_rust_lifetime(bytes: &[u8], start: usize, last_char: Option<char>) -> bool {
    // Only consider when preceded by `<`, `&`, `+`, or `,` (after optional whitespace) or when
    // `'ident` is immediately followed by a non-quote delimiter (`>`, ` `, `,`, `)`, `+`, `:`).
    if start + 1 >= bytes.len() {
        return false;
    }
    // Triple-quoted `'''` is a Python string, not a lifetime.
    if start + 2 < bytes.len() && bytes[start + 1] == b'\'' && bytes[start + 2] == b'\'' {
        return false;
    }
    let first = bytes[start + 1];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    let mut j = start + 2;
    while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
        j += 1;
    }
    // If immediately closed by `'`, it's a char/string literal like `'a'` or `'foo'`.
    if j < bytes.len() && bytes[j] == b'\'' {
        return false;
    }
    // Preceded by `<` or `&` (e.g. `<'a>`, `&'a str`), it's definitely a Rust lifetime.
    matches!(last_char, Some('<' | '&'))
}

/// If `bytes[i..]` starts with a 1- or 2-char Python string prefix (`r`, `b`, `f`, `u`, `rb`,
/// `rf`, `br`, `fr`, case-insensitive) immediately followed by `"` or `'`, return the index
/// of the quote byte.
fn python_string_prefix_end(bytes: &[u8], i: usize) -> Option<usize> {
    let is_prefix = |c: u8| matches!(c.to_ascii_lowercase(), b'r' | b'b' | b'f' | b'u');
    if i + 1 < bytes.len() && is_prefix(bytes[i]) && matches!(bytes[i + 1], b'"' | b'\'') {
        return Some(i + 1);
    }
    if i + 2 < bytes.len()
        && is_prefix(bytes[i])
        && is_prefix(bytes[i + 1])
        && bytes[i].to_ascii_lowercase() != bytes[i + 1].to_ascii_lowercase()
        && matches!(bytes[i + 2], b'"' | b'\'')
    {
        return Some(i + 2);
    }
    None
}

/// Consume a string literal starting at `start` (where `bytes[start] == quote`).
/// Returns `Some(next_index)` if a valid string literal was consumed, or `None` if an unclosed
/// single-quoted token (e.g. a Rust lifetime `'a`) should be left as regular text.
fn consume_string_literal(bytes: &[u8], start: usize, quote: u8) -> Option<usize> {
    let len = bytes.len();
    // Triple-quoted string (`"""..."""` or `'''...'''`).
    if (quote == b'"' || quote == b'\'')
        && start + 2 < len
        && bytes[start + 1] == quote
        && bytes[start + 2] == quote
    {
        let mut i = start + 3;
        while i < len {
            if bytes[i] == b'\\' && i + 1 < len {
                i += 2;
                continue;
            }
            if i + 2 < len
                && bytes[i] == quote
                && bytes[i + 1] == quote
                && bytes[i + 2] == quote
            {
                return Some(i + 3);
            }
            i += 1;
        }
        return Some(len);
    }

    // Backtick template/raw string (may span lines).
    if quote == b'`' {
        let mut i = start + 1;
        while i < len {
            if bytes[i] == b'\\' && i + 1 < len {
                i += 2;
                continue;
            }
            if bytes[i] == b'`' {
                return Some(i + 1);
            }
            i += 1;
        }
        return None;
    }

    // Single-line `"` or `'` string literal.
    let mut i = start + 1;
    while i < len {
        let c = bytes[i];
        if c == b'\n' {
            // Unclosed on this line: e.g. Rust lifetime `'a` or stray quote.
            return None;
        }
        if c == b'\\' && i + 1 < len {
            i += 2;
            continue;
        }
        if c == quote {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

/// Consume an ASCII numeric literal starting at `start` (`bytes[start]` is an ASCII digit).
fn consume_number(bytes: &[u8], start: usize) -> usize {
    let len = bytes.len();
    let mut i = start;

    // Base-prefixed integers: 0x..., 0b..., 0o...
    if bytes[i] == b'0' && i + 1 < len {
        match bytes[i + 1] {
            b'x' | b'X' => {
                i += 2;
                while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
                return i;
            }
            b'b' | b'B' => {
                i += 2;
                while i < len && matches!(bytes[i], b'0' | b'1' | b'_') {
                    i += 1;
                }
                return i;
            }
            b'o' | b'O' => {
                i += 2;
                while i < len && (matches!(bytes[i], b'0'..=b'7' | b'_')) {
                    i += 1;
                }
                return i;
            }
            _ => {}
        }
    }

    // Decimal integer / float / scientific notation.
    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }
    if i + 1 < len && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        i += 1;
        while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    if i < len && matches!(bytes[i], b'e' | b'E') {
        let mut j = i + 1;
        if j < len && matches!(bytes[j], b'+' | b'-') {
            j += 1;
        }
        if j < len && bytes[j].is_ascii_digit() {
            i = j;
            while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_line_and_block_comments_and_collapses_whitespace() {
        let code = "fn add(a: i32, /* inline */ b: i32) -> i32 {\n    // compute sum\n    a + b\n}\n";
        assert_eq!(
            normalize_code_lexical(code),
            "fn add(a: i32, b: i32) -> i32 { a + b }"
        );

        let py = "def f(x): # comment\n    # full line comment\n    return x\n";
        assert_eq!(normalize_code_lexical(py), "def f(x): return x");
    }

    #[test]
    fn normalizes_string_and_numeric_literals_and_preserves_identifiers() {
        let a = r#"msg = f"hello {x}"; count = 42; ratio = 3.14e-2; mask = 0xff_00; idx2 = 1"#;
        let b = r#"msg = "other text"; count = 999; ratio = 0.001; mask = 0x12; idx2 = 0"#;
        assert_eq!(normalize_code_lexical(a), normalize_code_lexical(b));
        let norm = normalize_code_lexical(a);
        assert!(norm.contains("STR"), "{norm}");
        assert!(norm.contains("NUM"), "{norm}");
        assert!(norm.contains("idx2"), "identifier digit preserved: {norm}");
    }

    #[test]
    fn preserves_contractions_and_rust_lifetimes() {
        let prose = "don't touch what's working";
        assert_eq!(normalize_code_lexical(prose), "don't touch what's working");

        let rust_fn = "fn borrow<'a>(x: &'a str) -> &'a str { x }";
        assert_eq!(
            normalize_code_lexical(rust_fn),
            "fn borrow<'a>(x: &'a str) -> &'a str { x }"
        );
    }

    #[test]
    fn normalizes_humaneval_docstring_comments_indentation_and_strings() {
        let orig = r#"
def has_close_elements(numbers, threshold):
    """ Check if any two numbers are closer than threshold """
    for idx, elem in enumerate(numbers):
        for idx2, elem2 in enumerate(numbers):
            if idx != idx2:
                distance = abs(elem - elem2)
                if distance < threshold:
                    return True
    return False
"#;
        let modified = r#"
def has_close_elements(numbers, threshold):
        """ Completely rewritten docstring with different words """
        # Added comment explaining the nested loop
        for idx, elem in enumerate(numbers):
                for idx2, elem2 in enumerate(numbers):
                        if idx != idx2:
                                distance = abs(elem - elem2) # inline note
                                if distance < threshold:
                                        return True
        return False
"#;
        assert_eq!(
            normalize_code_lexical(orig),
            normalize_code_lexical(modified)
        );
    }
}
