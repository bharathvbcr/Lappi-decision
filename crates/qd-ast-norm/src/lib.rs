//! Tree-sitter AST canonicalizer with lexical fallback for offline code decontamination.
//!
//! Isolated in its own crate so `qd-prep` stays pure Rust (no C dependencies for aarch64
//! cross-compilation) while reusing the exact `tree-sitter` and grammar versions pinned in
//! workspace `Cargo.toml`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use qd_lang::LangId;
use serde::{Deserialize, Serialize};
use tree_sitter::{Language, Node, Parser};

/// Normalization mode recorded when a snippet parsed cleanly via tree-sitter.
pub const NORMALIZATION_MODE_AST: &str = "ast_canonical_v1";
/// Normalization mode recorded when a snippet fell back to lexical normalization.
pub const NORMALIZATION_MODE_LEXICAL: &str = "lexical_fallback_v1";
/// Pipeline-level normalization mode recorded in `attestation.json`.
pub const NORMALIZATION_PIPELINE_MODE: &str = "ast_with_lexical_fallback_v1";

/// Training row family prefixes routed through AST canonicalization (matching `qd-prep`).
pub const COVERED_CODE_FAMILIES: [&str; 4] = ["code.*", "pr.*", "swe.*", "security.*"];

/// Whether `family` is a code-bearing family (`code.*`, `pr.*`, `swe.*`, or `security.*`)
/// that should be routed through AST canonicalization with lexical fallback.
pub fn is_ast_normalized_family(family: &str) -> bool {
    family.starts_with("code.")
        || family.starts_with("pr.")
        || family.starts_with("swe.")
        || family.starts_with("security.")
}

/// Maximum source size in bytes accepted for AST parsing before falling back to lexical mode.
pub const MAX_AST_SOURCE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum AST walk depth to prevent pathological nesting.
pub const MAX_AST_DEPTH: usize = 512;
/// Maximum AST nodes visited per snippet.
pub const MAX_AST_NODES: usize = 1_000_000;

/// Exact workspace-pinned tree-sitter and grammar versions (matching `Cargo.toml`).
pub fn grammar_versions() -> BTreeMap<&'static str, &'static str> {
    BTreeMap::from([
        ("tree-sitter", "0.25"),
        ("rust", "0.23"),
        ("go", "0.23"),
        ("python", "0.23"),
        ("typescript", "0.23"),
        ("swift", "0.7"),
    ])
}

/// Which normalization path produced a canonical token stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizationMode {
    AstCanonical,
    LexicalFallback,
}

impl NormalizationMode {
    pub fn as_str(self) -> &'static str {
        match self {
            NormalizationMode::AstCanonical => NORMALIZATION_MODE_AST,
            NormalizationMode::LexicalFallback => NORMALIZATION_MODE_LEXICAL,
        }
    }
}

/// Canonicalized output for a single code snippet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizedCode {
    pub tokens: Vec<String>,
    pub canonical_text: String,
    pub mode: NormalizationMode,
    pub language: Option<LangId>,
}

/// Return the workspace tree-sitter `Language` for a supported `LangId`.
pub fn ts_language(lang: LangId) -> Language {
    match lang {
        LangId::Rust => tree_sitter_rust::LANGUAGE.into(),
        LangId::Go => tree_sitter_go::LANGUAGE.into(),
        LangId::Python => tree_sitter_python::LANGUAGE.into(),
        LangId::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
        LangId::Swift => tree_sitter_swift::LANGUAGE.into(),
    }
}

/// Canonicalize `source` using tree-sitter when `lang` is supported and parses without syntax
/// errors; otherwise fall back to lexical normalization so unparseable or unsupported code is
/// never skipped.
pub fn normalize(source: &str, lang: Option<LangId>) -> NormalizedCode {
    if let Some(lang_id) = lang
        && !source.is_empty()
        && source.len() <= MAX_AST_SOURCE_BYTES
        && !source.as_bytes().contains(&0)
        && let Some(tokens) = ast_normalize(source, lang_id)
    {
        let canonical_text = tokens.join(" ");
        return NormalizedCode {
            tokens,
            canonical_text,
            mode: NormalizationMode::AstCanonical,
            language: Some(lang_id),
        };
    }
    let tokens = lexical_normalize_tokens(source);
    let canonical_text = tokens.join(" ");
    NormalizedCode {
        tokens,
        canonical_text,
        mode: NormalizationMode::LexicalFallback,
        language: lang,
    }
}

/// Canonicalize `source` using a file path or language name hint (e.g., `"solution.py"` or `"rust"`).
pub fn normalize_with_hint(source: &str, hint: Option<&str>) -> NormalizedCode {
    let lang = hint.and_then(|h| {
        LangId::parse(&h.to_ascii_lowercase()).or_else(|| qd_lang::language_from_path(h))
    });
    normalize(source, lang)
}

fn is_comment_kind(kind: &str) -> bool {
    matches!(
        kind,
        "comment"
            | "line_comment"
            | "block_comment"
            | "multiline_comment"
            | "doc_comment"
            | "html_comment"
    )
}

fn is_identifier_kind(kind: &str) -> bool {
    matches!(
        kind,
        "identifier"
            | "field_identifier"
            | "shorthand_field_identifier"
            | "property_identifier"
            | "shorthand_property_identifier"
            | "shorthand_property_identifier_pattern"
            | "simple_identifier"
    )
}

fn is_string_container_kind(kind: &str) -> bool {
    matches!(
        kind,
        "string"
            | "string_literal"
            | "raw_string_literal"
            | "interpreted_string_literal"
            | "byte_string_literal"
            | "char_literal"
            | "template_string"
            | "line_string_literal"
            | "multi_line_string_literal"
            | "raw_str_literal"
    )
}

fn is_numeric_literal_kind(kind: &str) -> bool {
    matches!(
        kind,
        "integer"
            | "float"
            | "number"
            | "integer_literal"
            | "float_literal"
            | "int_literal"
            | "imaginary_literal"
            | "rune_literal"
            | "hex_literal"
            | "oct_literal"
            | "bin_literal"
            | "real_literal"
    )
}

fn is_bool_literal_kind(kind: &str) -> bool {
    matches!(kind, "true" | "false" | "boolean_literal")
}

fn is_null_literal_kind(kind: &str) -> bool {
    matches!(kind, "none" | "nil" | "null" | "nil_literal")
}

fn is_python_docstring(node: Node<'_>, lang: LangId) -> bool {
    if lang != LangId::Python || node.kind() != "expression_statement" {
        return false;
    }
    if node.named_child_count() != 1 {
        return false;
    }
    let Some(child) = node.named_child(0) else {
        return false;
    };
    if child.kind() != "string" {
        return false;
    }
    // Only strip docstrings when they appear as a standalone statement in a module or block.
    matches!(node.parent().map(|p| p.kind()), Some("module" | "block"))
}

/// Map punctuation/operators/keywords into `\w+`-safe canonical tokens so the output is preserved
/// verbatim by `\w+` word n-gram scanners (like `qd-prep containment`).
fn canonical_syntax_token(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mapped = match trimmed {
        "(" => "LPAREN",
        ")" => "RPAREN",
        "{" => "LBRACE",
        "}" => "RBRACE",
        "[" => "LBRACK",
        "]" => "RBRACK",
        "," => "COMMA",
        ":" => "COLON",
        ";" => "SEMI",
        "." => "DOT",
        ".." => "DOTDOT",
        "..=" => "DOTDOTEQ",
        "..." => "ELLIPSIS",
        "::" => "COLONCOLON",
        "->" => "ARROW",
        "=>" => "FATARROW",
        "+" => "OP_ADD",
        "-" => "OP_SUB",
        "*" => "OP_MUL",
        "/" => "OP_DIV",
        "//" => "OP_FLOORDIV",
        "%" => "OP_MOD",
        "**" => "OP_POW",
        "=" => "OP_ASSIGN",
        ":=" => "OP_WALRUS",
        "+=" => "OP_ADD_ASSIGN",
        "-=" => "OP_SUB_ASSIGN",
        "*=" => "OP_MUL_ASSIGN",
        "/=" => "OP_DIV_ASSIGN",
        "%=" => "OP_MOD_ASSIGN",
        "==" => "OP_EQ",
        "===" => "OP_SEQ",
        "!=" => "OP_NE",
        "!==" => "OP_SNE",
        "<" => "OP_LT",
        "<=" => "OP_LE",
        ">" => "OP_GT",
        ">=" => "OP_GE",
        "&&" => "OP_AND",
        "||" => "OP_OR",
        "!" => "OP_NOT",
        "&" => "OP_BITAND",
        "|" => "OP_BITOR",
        "^" => "OP_BITXOR",
        "~" => "OP_BITNOT",
        "<<" => "OP_SHL",
        ">>" => "OP_SHR",
        "?" => "OP_QMARK",
        "@" => "OP_AT",
        "#" => "OP_HASH",
        _ => {
            if trimmed
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                return Some(format!("KW_{}", trimmed.to_ascii_uppercase()));
            }
            return None;
        }
    };
    Some(mapped.to_string())
}

fn ast_normalize(source: &str, lang: LangId) -> Option<Vec<String>> {
    let mut parser = Parser::new();
    parser.set_language(&ts_language(lang)).ok()?;
    let tree = parser.parse(source, None)?;
    let root = tree.root_node();
    if root.has_error() {
        return None;
    }

    let mut id_map: HashMap<&str, String> = HashMap::new();
    let mut next_id: usize = 0;
    let mut tokens: Vec<String> = Vec::new();
    let mut stack: Vec<(Node<'_>, usize)> = vec![(root, 0)];
    let mut visited: usize = 0;

    while let Some((node, depth)) = stack.pop() {
        visited += 1;
        if visited > MAX_AST_NODES || depth > MAX_AST_DEPTH {
            return None;
        }
        let kind = node.kind();
        if is_comment_kind(kind) || (node.is_extra() && kind.contains("comment")) {
            continue;
        }
        if is_python_docstring(node, lang) {
            continue;
        }
        if is_string_container_kind(kind) {
            tokens.push("LIT_STR".to_string());
            continue;
        }
        if is_numeric_literal_kind(kind) {
            tokens.push("LIT_NUM".to_string());
            continue;
        }
        if is_bool_literal_kind(kind) {
            tokens.push("LIT_BOOL".to_string());
            continue;
        }
        if is_null_literal_kind(kind) {
            tokens.push("LIT_NULL".to_string());
            continue;
        }
        if is_identifier_kind(kind) && node.child_count() == 0 {
            let text = source.get(node.start_byte()..node.end_byte()).unwrap_or("");
            if !text.is_empty() {
                let placeholder = id_map
                    .entry(text)
                    .or_insert_with(|| {
                        let p = format!("ID_{next_id}");
                        next_id += 1;
                        p
                    })
                    .clone();
                tokens.push(placeholder);
            }
            continue;
        }
        if node.child_count() == 0 {
            let text = source.get(node.start_byte()..node.end_byte()).unwrap_or("");
            if let Some(tok) = canonical_syntax_token(text) {
                if matches!(tok.as_str(), "RPAREN" | "RBRACK" | "RBRACE")
                    && tokens.last().map(String::as_str) == Some("COMMA")
                {
                    tokens.pop();
                }
                tokens.push(tok);
            }
            continue;
        }

        // Push children in reverse order so pre-order traversal visits left-to-right.
        let mut cursor = node.walk();
        let children: Vec<Node<'_>> = node.children(&mut cursor).collect();
        for child in children.into_iter().rev() {
            stack.push((child, depth + 1));
        }
    }

    if tokens.is_empty() {
        return None;
    }
    Some(tokens)
}

/// Fallback lexical normalizer for unsupported languages or syntax-error snippets.
///
/// Strips `/* ... */`, `// ...`, and `# ...` comments (while respecting quoted strings),
/// collapses whitespace/formatting, and emits deterministic `\w+`-safe tokens.
pub fn lexical_normalize_tokens(source: &str) -> Vec<String> {
    let stripped = strip_comments(source);
    let bytes = stripped.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Quoted string literal -> LIT_STR
        if b == b'"' || b == b'\'' || b == b'`' {
            let quote = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            tokens.push("LIT_STR".to_string());
            continue;
        }
        // Numeric literal -> LIT_NUM
        if b.is_ascii_digit() {
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
            {
                i += 1;
            }
            tokens.push("LIT_NUM".to_string());
            continue;
        }
        // Word / identifier / keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &stripped[start..i];
            tokens.push(word.to_ascii_lowercase());
            continue;
        }
        // Multi-character operators (check 3-char, 2-char, then 1-char)
        let mut matched = false;
        for len in [3usize, 2, 1] {
            if i + len <= bytes.len()
                && let Some(slice) = stripped.get(i..i + len)
                && let Some(tok) = canonical_syntax_token(slice)
            {
                tokens.push(tok);
                i += len;
                matched = true;
                break;
            }
        }
        if !matched {
            i += 1;
        }
    }
    tokens
}

fn strip_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        // Preserve string literals verbatim so comment markers inside strings are not stripped.
        if b == b'"' || b == b'\'' || b == b'`' {
            let quote = b;
            out.push(b as char);
            i += 1;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'\\' && i + 1 < bytes.len() {
                    out.push(c as char);
                    out.push(bytes[i + 1] as char);
                    i += 2;
                    continue;
                }
                if let Some(ch) = source[i..].chars().next() {
                    out.push(ch);
                    i += ch.len_utf8();
                    if ch as u32 == u32::from(quote) {
                        break;
                    }
                } else {
                    break;
                }
            }
            continue;
        }
        // Block comment /* ... */
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
            continue;
        }
        // Line comment // ...
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
            continue;
        }
        // Hash line comment # ...
        if b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
            continue;
        }
        if let Some(ch) = source[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Distinct token `n`-grams joined by single spaces.
pub fn token_ngrams(tokens: &[String], n: usize) -> BTreeSet<String> {
    if n == 0 || tokens.len() < n {
        return BTreeSet::new();
    }
    tokens.windows(n).map(|w| w.join(" ")).collect()
}

/// Fraction of `target_tokens`'s distinct `n`-grams contained in `source_tokens`.
pub fn containment(source_tokens: &[String], target_tokens: &[String], n: usize) -> f64 {
    let target_grams = token_ngrams(target_tokens, n);
    if target_grams.is_empty() {
        return 0.0;
    }
    let source_grams = token_ngrams(source_tokens, n);
    let shared = target_grams.intersection(&source_grams).count();
    (shared as f64) / (target_grams.len() as f64)
}

/// Whether `source` contains at least `threshold` of `target`'s normalized `n`-grams.
pub fn is_contained(
    source: &str,
    source_lang: Option<LangId>,
    target: &str,
    target_lang: Option<LangId>,
    n: usize,
    threshold: f64,
) -> (bool, f64, NormalizationMode, NormalizationMode) {
    let src = normalize(source, source_lang);
    let tgt = normalize(target, target_lang);
    let score = containment(&src.tokens, &tgt.tokens, n);
    (score >= threshold, score, src.mode, tgt.mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_renamed_commented_reformatted_benchmark_is_excluded() {
        let benchmark = r#"
def has_close_elements(numbers, threshold):
    """Check if any two numbers are closer than threshold."""
    for idx, elem in enumerate(numbers):
        for idx2, elem2 in enumerate(numbers):
            if idx != idx2:
                distance = abs(elem - elem2)
                if distance < threshold:
                    return True
    return False
"#;
        let refactored = r#"
# Completely rewritten comment explaining our custom helper
def check_proximity(
    values,
    limit,
):
    # Outer loop over elements
    for i, first in enumerate(values):
        for j, second in enumerate(values):
            if i != j:
                gap = abs(first - second)  # compute delta
                if gap < limit:
                    return True
    return False
"#;
        let (hit, score, src_mode, tgt_mode) = is_contained(
            refactored,
            Some(LangId::Python),
            benchmark,
            Some(LangId::Python),
            8,
            0.5,
        );
        assert_eq!(src_mode, NormalizationMode::AstCanonical);
        assert_eq!(tgt_mode, NormalizationMode::AstCanonical);
        assert!(
            hit,
            "expected refactored Python copy to match; score={score}"
        );
        assert!(
            (score - 1.0).abs() < 1e-9,
            "expected identical canonical AST token stream (score=1.0), got {score}"
        );
    }

    #[test]
    fn rust_renamed_commented_reformatted_benchmark_is_excluded() {
        let benchmark = r#"
/// Computes factorial iteratively.
pub fn factorial(n: u64) -> u64 {
    let mut acc = 1;
    for i in 1..=n {
        acc *= i;
    }
    acc
}
"#;
        let refactored = r#"
/* Brand new block comment */
pub fn compute_prod(
    limit: u64,
) -> u64 {
    let mut total = 1;
    // iterate from 1 to limit
    for k in 1..=limit {
        total *= k;
    }
    total
}
"#;
        let (hit, score, src_mode, tgt_mode) = is_contained(
            refactored,
            Some(LangId::Rust),
            benchmark,
            Some(LangId::Rust),
            8,
            0.5,
        );
        assert_eq!(src_mode, NormalizationMode::AstCanonical);
        assert_eq!(tgt_mode, NormalizationMode::AstCanonical);
        assert!(hit, "expected refactored Rust copy to match; score={score}");
        assert!(
            (score - 1.0).abs() < 1e-9,
            "expected identical canonical AST token stream (score=1.0), got {score}"
        );
    }

    #[test]
    fn go_typescript_and_swift_normalize_via_ast() {
        let go_a = "package main\n// comment\nfunc add(a int, b int) int { return a + b }\n";
        let go_b = "package main\nfunc sum(x int, y int) int {\n  return x + y\n}\n";
        let (hit, score, m1, m2) =
            is_contained(go_b, Some(LangId::Go), go_a, Some(LangId::Go), 8, 0.5);
        assert_eq!(
            (m1, m2),
            (
                NormalizationMode::AstCanonical,
                NormalizationMode::AstCanonical
            )
        );
        assert!(hit && (score - 1.0).abs() < 1e-9, "go score={score}");

        let ts_a = "function mul(a: number, b: number): number { /* c */ return a * b; }";
        let ts_b = "function prod(x: number, y: number): number {\n return x * y;\n}";
        let (hit, score, m1, m2) = is_contained(
            ts_b,
            Some(LangId::TypeScript),
            ts_a,
            Some(LangId::TypeScript),
            8,
            0.5,
        );
        assert_eq!(
            (m1, m2),
            (
                NormalizationMode::AstCanonical,
                NormalizationMode::AstCanonical
            )
        );
        assert!(hit && (score - 1.0).abs() < 1e-9, "ts score={score}");

        let sw_a = "func sub(a: Int, b: Int) -> Int { // hi\n return a - b }";
        let sw_b = "func diff(x: Int, y: Int) -> Int {\n return x - y\n}";
        let (hit, score, m1, m2) =
            is_contained(sw_b, Some(LangId::Swift), sw_a, Some(LangId::Swift), 8, 0.5);
        assert_eq!(
            (m1, m2),
            (
                NormalizationMode::AstCanonical,
                NormalizationMode::AstCanonical
            )
        );
        assert!(hit && (score - 1.0).abs() < 1e-9, "swift score={score}");
    }

    #[test]
    fn broken_syntax_falls_back_to_lexical_and_still_excludes_comment_edited_copy() {
        let broken_target = r#"
def broken_func(x, y:
    # original comment
    total = x + y * 2
    return total + 1
"#;
        let broken_copy = r#"
def broken_func(x, y:
    # completely different comment here
    total = x + y * 2
    return total + 1
"#;
        let (hit, score, src_mode, tgt_mode) = is_contained(
            broken_copy,
            Some(LangId::Python),
            broken_target,
            Some(LangId::Python),
            8,
            0.5,
        );
        assert_eq!(src_mode, NormalizationMode::LexicalFallback);
        assert_eq!(tgt_mode, NormalizationMode::LexicalFallback);
        assert!(
            hit,
            "broken syntax fallback should still catch comment-edited copy; score={score}"
        );
        assert!((score - 1.0).abs() < 1e-9, "score={score}");
    }

    #[test]
    fn unsupported_language_falls_back_to_lexical_and_excludes_comment_edited_copy() {
        let ruby_target = r#"
# Ruby benchmark snippet
def compute_score(items, factor)
  sum = 0
  items.each { |x| sum += x * factor }
  sum
end
"#;
        let ruby_copy = r#"
# Edited comment in unsupported language
def compute_score(items, factor)
  sum = 0
  items.each { |x| sum += x * factor }
  sum
end
"#;
        let (hit, score, src_mode, tgt_mode) =
            is_contained(ruby_copy, None, ruby_target, None, 8, 0.5);
        assert_eq!(src_mode, NormalizationMode::LexicalFallback);
        assert_eq!(tgt_mode, NormalizationMode::LexicalFallback);
        assert!(
            hit,
            "unsupported language fallback should still catch copy; score={score}"
        );
        assert!((score - 1.0).abs() < 1e-9, "score={score}");
    }

    #[test]
    fn unrelated_functions_do_not_match() {
        let a = "def add(a, b):\n    return a + b\n";
        let b = "class Server:\n    def handle(self, req):\n        if req is None:\n            raise ValueError('bad')\n        return [req, 1, 2, 3]\n";
        let (hit, score, _, _) =
            is_contained(b, Some(LangId::Python), a, Some(LangId::Python), 8, 0.5);
        assert!(!hit, "unrelated functions should not match; score={score}");
    }

    #[test]
    fn grammar_versions_match_workspace_pins() {
        let v = grammar_versions();
        assert_eq!(v.get("tree-sitter"), Some(&"0.25"));
        assert_eq!(v.get("rust"), Some(&"0.23"));
        assert_eq!(v.get("go"), Some(&"0.23"));
        assert_eq!(v.get("python"), Some(&"0.23"));
        assert_eq!(v.get("typescript"), Some(&"0.23"));
        assert_eq!(v.get("swift"), Some(&"0.7"));
    }

    #[test]
    fn covered_code_families_include_code_pr_swe_and_security() {
        assert!(is_ast_normalized_family("code.defect_class"));
        assert!(is_ast_normalized_family("pr.review"));
        assert!(is_ast_normalized_family("swe.patch"));
        assert!(is_ast_normalized_family("security.vuln"));
        assert!(!is_ast_normalized_family("intent.domain"));
        assert!(!is_ast_normalized_family("knowledge.multiple_choice"));
        assert_eq!(
            COVERED_CODE_FAMILIES,
            ["code.*", "pr.*", "swe.*", "security.*"]
        );
    }
}
