"""``qd-prep shingle`` (``code-v1``) pinned to the Python reference PR #35 wrote.

PR #35 replaced ``qd_data.minhash.shingle`` with a code-aware tokeniser in Python only, which
broke Rust/Python parity and was taken out of the train. The tokeniser now lives once, in
``crates/qd-prep/src/shingle.rs``, and ``shingle(..., mode="code-v1")`` is its client. PR #35's
own code is kept below, unchanged, as the oracle:

* the committed fixture ``crates/qd-prep/tests/fixtures/shingle-parity.json`` is the oracle's
  answer on every case (``test_the_committed_fixture_is_the_references_answer``), and the
  Rust test ``crates/qd-prep/tests/shingle_parity.rs`` reproduces it without Python;
* the binary reproduces every case through the client (``qd_prep_bin``);
* the fixture carries ``str.isspace`` over every code point, which Rust's ``is_py_space`` must
  equal.

Regenerate the fixture with ``python python/tests/test_qd_prep_shingle_parity.py --write``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Final

import pytest

from qd_data.minhash import (
    DEFAULT_MAX_DOC_BYTES,
    SHINGLE_CODE_V1,
    ShingleUnavailable,
    shingle_many,
)

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "crates" / "qd-prep" / "tests" / "fixtures" / "shingle-parity.json"

# -- PR #35's reference, verbatim (python/qd_data/minhash.py at 966bb9e0^) ----------------------

_CODE_TOKEN: Final[re.Pattern[str]] = re.compile(
    r"\w+|===|!==|<<=|>>=|\*\*=|//=|\.\.\.|\.\.=|"
    r"!=|==|<=|>=|&&|\|\||->|=>|::|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>|\+\+|--|\*\*|//|:=|\?\.|\?\?|\.\.|"
    r"[^\w\s]"
)
_CODE_OPERATORS: Final[frozenset[str]] = frozenset({
    "===", "!==", "<<=", ">>=", "**=", "//=", "...", "..=",
    "!=", "==", "<=", ">=", "&&", "||", "->", "=>", "::",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<", ">>",
    "++", "--", "**", "//", ":=", "?.", "??", "..",
    "=", "<", ">", "&", "|", "+", "*", "/", "%", "^", "~",
    "(", ")", "[", "]", "{", "}", ";", "\\",
})


def _strip_diff_and_comments(text: str) -> str:
    """Strip unified-diff markers and ``/* ... */``, ``// ...``, ``# ...`` comments."""
    diff_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if (
            line.startswith("diff --git ")
            or line.startswith("index ")
            or line.startswith("--- ")
            or line.startswith("+++ ")
        ):
            diff_lines.append("")
            continue
        if line.startswith("@@"):
            end = line.find("@@", 2)
            line = line[end + 2 :] if end != -1 else ""
        elif (line.startswith("+") and not line.startswith("+++")) or (
            line.startswith("-") and not line.startswith("---")
        ):
            line = line[1:]
        diff_lines.append(line)
    diff_stripped = "\n".join(diff_lines)

    out: list[str] = []
    i = 0
    n = len(diff_stripped)
    in_quote: str | None = None
    escaped = False
    while i < n:
        ch = diff_stripped[i]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote or ch == "\n":
                in_quote = None
            out.append(ch)
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and diff_stripped[i + 1] == "*":
            i += 2
            while i + 1 < n and not (diff_stripped[i] == "*" and diff_stripped[i + 1] == "/"):
                if diff_stripped[i] == "\n":
                    out.append("\n")
                i += 1
            i = i + 2 if i + 1 < n else n
            out.append(" ")
            continue
        if (ch == "/" and i + 1 < n and diff_stripped[i + 1] == "/") or ch == "#":
            while i < n and diff_stripped[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _code_tokens(text: str) -> list[str]:
    """Case-preserving code-aware lexical tokens."""
    stripped = _strip_diff_and_comments(text)
    tokens = _CODE_TOKEN.findall(stripped)
    if not tokens and text.strip():
        # Never collapse a non-empty comment/marker-only document to an empty shingle set.
        tokens = _CODE_TOKEN.findall(text)
    return tokens



def reference_shingles(text: str, *, k: int, max_doc_bytes: int) -> dict[str, Any]:
    """PR #35's ``shingle`` body over :func:`_code_tokens`."""
    raw = text.encode("utf-8")
    truncated = len(raw) > max_doc_bytes
    if truncated:
        raw = raw[:max_doc_bytes]
        text = raw.decode("utf-8", errors="ignore")
    tokens = _code_tokens(text)
    if len(tokens) < k:
        if len(tokens) >= 3 and any(t in _CODE_OPERATORS for t in tokens):
            eff_k = min(k, 2)
            grams = [" ".join(tokens[i : i + eff_k]) for i in range(len(tokens) - eff_k + 1)]
        else:
            grams = [" ".join(tokens)] if tokens else []
    else:
        grams = [" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]
    return {"shingles": sorted(set(grams), key=lambda g: g.encode("utf-8")),
            "truncated": truncated, "n_tokens": len(tokens)}


# -- the cases ---------------------------------------------------------------------------------

_PATCH_A = "@@ -10,2 +10,2 @@\n+if a != b:\n+    return x <= y  # guard bounds\n"
_PATCH_B = "--- a/foo.py\n+++ b/foo.py\n-if a != b:\n-    return x <= y  // different comment\n"
_PROSE = ("The northern valley survey recorded that the river moved two kilometres east over a "
          "century, cutting channels through farmland and leaving lakes behind.")

CASES: Final[tuple[tuple[str, str, int, int], ...]] = (
    ("patch-a", _PATCH_A, 5, DEFAULT_MAX_DOC_BYTES),
    ("patch-b", _PATCH_B, 5, DEFAULT_MAX_DOC_BYTES),
    ("operator-flip", "if a == b:\n    return x < y\n", 5, DEFAULT_MAX_DOC_BYTES),
    ("short-patch", "+a != b  # fix", 5, DEFAULT_MAX_DOC_BYTES),
    ("short-plain", "a != b", 5, DEFAULT_MAX_DOC_BYTES),
    ("short-words", "just three words", 5, DEFAULT_MAX_DOC_BYTES),
    ("block-comment", "int a; /* one\n two */ int b;\n", 3, DEFAULT_MAX_DOC_BYTES),
    ("block-unterminated", "x = 1 /* open\nstill open\n", 3, DEFAULT_MAX_DOC_BYTES),
    ("block-at-end", "y /*\n", 1, DEFAULT_MAX_DOC_BYTES),
    ("crlf-diff", "diff --git a/x b/x\r\nindex 1..2 100644\r\n@@ -1 +1 @@ ctx(\r\n"
     "-old = 1\r\n+new = 2\r\n", 2, DEFAULT_MAX_DOC_BYTES),
    ("marker-lookalikes", "+++x\n---y\n@@ no close\n++z\n--w\n-- v\n", 1, DEFAULT_MAX_DOC_BYTES),
    ("quotes-escapes", "say \"a \\\" # kept\" # dropped\nnext 'b // kept' // gone", 2,
     DEFAULT_MAX_DOC_BYTES),
    ("apostrophe-prose", "don't # stop here\nthe next line", 2, DEFAULT_MAX_DOC_BYTES),
    ("operators", "a <<= b >>= c ... d ..= e ?. f ?? g := h -> i => j :: k === l !== m ** n "
     "**= o //= p && q || r ++ s -- t ^= u %= v |= w &= x .. y", 3, DEFAULT_MAX_DOC_BYTES),
    ("unicode-words", "naïve café über 数据 ٣٤ ½ x² ǅ ⅷ _under_", 2, DEFAULT_MAX_DOC_BYTES),
    ("unicode-spaces", "a\u00a0b\u3000c\u001fd\u0085e\u2028f\u200bg\u180eh", 2,
     DEFAULT_MAX_DOC_BYTES),
    ("marks-and-symbols", "e\u0301 a\u20dd ✓ → €5 \u00ad", 2, DEFAULT_MAX_DOC_BYTES),
    ("comment-only-hash", "# a note only", 5, DEFAULT_MAX_DOC_BYTES),
    ("comment-only-slashes", "// a note only", 5, DEFAULT_MAX_DOC_BYTES),
    ("comment-only-block", "/* a note */", 5, DEFAULT_MAX_DOC_BYTES),
    ("blank", " \t\n\u3000 ", 5, DEFAULT_MAX_DOC_BYTES),
    ("backslash-line", "a = \\\nb \\ c", 2, DEFAULT_MAX_DOC_BYTES),
    ("prose", _PROSE, 5, DEFAULT_MAX_DOC_BYTES),
    ("truncated-multibyte", "éééééééééé", 1, 5),
    ("truncated-mid-token", "alpha beta gamma delta", 5, 12),
    ("k-one", "f(x) + g[y];", 1, DEFAULT_MAX_DOC_BYTES),
)


def _isspace_ranges() -> list[list[int]]:
    out: list[list[int]] = []
    for cp in range(sys.maxunicode + 1):
        if chr(cp).isspace():
            if out and out[-1][1] == cp - 1:
                out[-1][1] = cp
            else:
                out.append([cp, cp])
    return out


def build_fixture() -> dict[str, Any]:
    """The fixture, from the reference alone."""
    return {
        "generated_by": "python/tests/test_qd_prep_shingle_parity.py::build_fixture",
        "mode": SHINGLE_CODE_V1,
        "isspace_ranges": _isspace_ranges(),
        "cases": [
            {"name": name, "text": text, "k": k, "max_doc_bytes": bound,
             "expect": reference_shingles(text, k=k, max_doc_bytes=bound)}
            for name, text, k, bound in CASES
        ],
    }


def test_the_committed_fixture_is_the_references_answer() -> None:
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == build_fixture()


def test_the_cases_are_not_vacuous() -> None:
    """The cases exercise what PR #35 was for: diff markers and comments do not change the
    shingles, an operator flip does, and a short patch is bigrams."""
    got = {c["name"]: c["expect"] for c in build_fixture()["cases"]}
    assert got["patch-a"]["shingles"] == got["patch-b"]["shingles"]
    assert len(got["patch-a"]["shingles"]) > 1
    assert not set(got["patch-a"]["shingles"]) & set(got["operator-flip"]["shingles"])
    assert got["short-patch"]["shingles"] == ["!= b", "a !="]
    assert got["truncated-multibyte"]["truncated"] and got["blank"]["shingles"] == []


def test_qd_prep_shingle_reproduces_every_case(qd_prep_bin: Path) -> None:
    for case in build_fixture()["cases"]:
        [got] = shingle_many([case["text"]], k=case["k"], max_doc_bytes=case["max_doc_bytes"],
                             mode=SHINGLE_CODE_V1, binary=qd_prep_bin)
        want = case["expect"]
        assert sorted(got.shingles) == [s.encode("utf-8") for s in want["shingles"]], case["name"]
        assert (got.truncated, got.n_tokens) == (want["truncated"], want["n_tokens"]), case["name"]


def test_one_request_answers_every_document_in_order(qd_prep_bin: Path) -> None:
    cases = build_fixture()["cases"]
    texts = [c["text"] for c in cases if c["max_doc_bytes"] == DEFAULT_MAX_DOC_BYTES
             and c["k"] == 5]
    batch = shingle_many(texts, k=5, mode=SHINGLE_CODE_V1, binary=qd_prep_bin)
    one_by_one = [shingle_many([t], k=5, mode=SHINGLE_CODE_V1, binary=qd_prep_bin)[0]
                  for t in texts]
    assert batch == one_by_one and len(batch) == len(texts) > 3


def test_a_missing_binary_is_unavailable_not_a_python_fallback(tmp_path: Path) -> None:
    with pytest.raises(ShingleUnavailable):
        shingle_many(["a b c"], k=5, mode=SHINGLE_CODE_V1, binary=tmp_path / "no-qd-prep")


def test_an_unassigned_code_point_is_refused_by_name(qd_prep_bin: Path) -> None:
    with pytest.raises(ShingleUnavailable, match="unassigned"):
        shingle_many(["a \u0378 b"], k=5, mode=SHINGLE_CODE_V1, binary=qd_prep_bin)


def test_an_unknown_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="shingle mode"):
        shingle_many(["a"], k=5, mode="code-v0")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        raise SystemExit("usage: test_qd_prep_shingle_parity.py --write")
    FIXTURE.write_text(json.dumps(build_fixture(), indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
