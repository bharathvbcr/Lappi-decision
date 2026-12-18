"""Reject-on-match secret and PII screening for source code and commit diffs.

**One rule, two implementations, one oracle.** ``crates/qd-prep/src/code_screen.rs`` mirrors
this module, and both run every case of ``fixtures/caller/code-screen-cases.json``; a behaviour
change is a change to that file first.

Unlike prose redactors that treat any stray ``@`` as an email and any 10-digit run as a phone
number, this screen is safe to run on raw Swift, Python, TypeScript, Go, and Rust source code
without mutating admitted files:

* ``secret_like``: mirrors ``qd_runtime::caller_record::secret_like_prefix`` (all 12
  ``SECRET_PREFIXES`` at a word boundary, with at least 12 token characters or a PEM header).
* ``pii_email``: high-precision ``local@domain.tld`` with no whitespace around ``@``, at least
  two domain labels, and an ASCII-alphabetic TLD of length >= 2.
* ``pii_phone``: high-precision formatted phone shapes, keeping timestamps, parenthesised
  numeric literals, IPv4 addresses, dates, version strings, and UUIDs clean.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "SECRET_PREFIXES",
    "has_code_email",
    "has_code_phone",
    "screen_code",
    "screen_code_fields",
    "secret_like_prefix",
]

#: Mirrors ``crates/qd-runtime/src/caller_record.rs`` ``SECRET_PREFIXES``.
SECRET_PREFIXES: Final[tuple[str, ...]] = (
    "sk-ant-",
    "sk-proj-",
    "ghp_",
    "gho_",
    "ghs_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "AKIA",
    "AIza",
    "-----BEGIN",
)

_AT_SIGNS: Final[frozenset[str]] = frozenset({"@", "\uff20", "\ufe6b"})
_MAX_PHONE_RUN: Final[int] = 32
_PHONE_KEYWORDS: Final[frozenset[str]] = frozenset(
    {"tel", "telephone", "phone", "cell", "mobile", "fax", "whatsapp"}
)
_PHONE_SEPS: Final[frozenset[str]] = frozenset(
    {" ", "-", ".", "(", ")", "\u2013", "\u2014", "\u2011", "\u00a0"}
)
_DASHES: Final[frozenset[str]] = frozenset({"-", "\u2013", "\u2014", "\u2011"})


def _is_ascii_alnum(c: str) -> bool:
    return c.isascii() and c.isalnum()


def _is_ascii_alpha(c: str) -> bool:
    return c.isascii() and c.isalpha()


def _is_ascii_digit(c: str) -> bool:
    return "0" <= c <= "9"


def _is_email_local(c: str) -> bool:
    return _is_ascii_alnum(c) or c in "._%+-"


def _is_domain_char(c: str) -> bool:
    return _is_ascii_alnum(c) or c == "-"


def _is_ident_boundary(c: str) -> bool:
    return not (_is_ascii_alnum(c) or c == "_")


def secret_like_prefix(text: str) -> str | None:
    """First credential-shaped prefix in ``text``, mirroring ``qd_runtime::caller_record``."""
    for prefix in SECRET_PREFIXES:
        pos = 0
        while True:
            at = text.find(prefix, pos)
            if at == -1:
                break
            pos = at + 1
            boundary = at == 0 or not _is_ascii_alnum(text[at - 1])
            if not boundary:
                continue
            if prefix.startswith("-----"):
                return prefix
            body_start = at + len(prefix)
            count = 0
            idx = body_start
            n = len(text)
            while idx < n and (_is_ascii_alnum(text[idx]) or text[idx] in "_-"):
                count += 1
                if count >= 12:
                    return prefix
                idx += 1
    return None


def has_code_email(text: str) -> bool:
    """Whether ``text`` contains a high-precision ``local@domain.tld`` email address."""
    n = len(text)
    for i, ch in enumerate(text):
        if ch not in _AT_SIGNS:
            continue
        start = i
        while start > 0 and _is_email_local(text[start - 1]):
            start -= 1
        if start == i:
            continue
        if start > 0 and text[start - 1] in _AT_SIGNS:
            continue
        local = text[start:i]
        if local[0] == "." or local[-1] == ".":
            continue
        if not any(_is_ascii_alnum(c) for c in local):
            continue
        if ".." in local:
            continue

        j = i + 1
        labels = 0
        last_start = j
        last_end = j
        domain_ok = True
        while True:
            begin = j
            while j < n and _is_domain_char(text[j]):
                j += 1
            if j == begin:
                domain_ok = False
                break
            if text[begin] == "-" or text[j - 1] == "-":
                domain_ok = False
                break
            labels += 1
            last_start = begin
            last_end = j
            if j + 1 < n and text[j] == "." and _is_domain_char(text[j + 1]):
                j += 1
            else:
                break
        if not domain_ok or labels < 2:
            continue
        tld = text[last_start:last_end]
        if len(tld) < 2 or not all(_is_ascii_alpha(c) for c in tld):
            continue
        tail_ok = last_end >= n or not (_is_ascii_alnum(text[last_end]) or text[last_end] in "_-")
        if tail_ok:
            return True
    return False


def _phone_keyword_before(text: str, start: int) -> bool:
    before = text[max(0, start - 20) : start].lower()
    word: list[str] = []
    for c in before:
        if _is_ascii_alpha(c):
            word.append(c)
        elif word:
            if "".join(word) in _PHONE_KEYWORDS:
                return True
            word.clear()
    return bool(word) and "".join(word) in _PHONE_KEYWORDS


def _digit_groups(run: str) -> list[int]:
    out: list[int] = []
    count = 0
    for c in run:
        if _is_ascii_digit(c):
            count += 1
        elif count > 0:
            out.append(count)
            count = 0
    if count > 0:
        out.append(count)
    return out


def _check_parens(run: str) -> tuple[bool, int | None]:
    opens = [idx for idx, c in enumerate(run) if c == "("]
    closes = [idx for idx, c in enumerate(run) if c == ")"]
    if not opens and not closes:
        return True, None
    if len(opens) == 1 and len(closes) == 1 and opens[0] < closes[0]:
        inside = run[opens[0] + 1 : closes[0]]
        if 2 <= len(inside) <= 4 and all(_is_ascii_digit(c) for c in inside):
            return True, len(inside)
    return False, None


def _is_code_phone(text: str, start: int, run: str) -> bool:
    ok, paren_digits = _check_parens(run)
    if not ok:
        return False
    groups = _digit_groups(run)
    total = sum(groups)
    if not (7 <= total <= 15):
        return False

    seps = [c for c in run if not _is_ascii_digit(c) and c != "+"]
    only_dashes = bool(seps) and all(c in _DASHES for c in seps)
    only_dots = bool(seps) and all(c == "." for c in seps)

    date_shape = groups in ([4, 2, 2], [2, 2, 4]) and all(c in "-./" for c in seps)
    year_range = all(g == 4 for g in groups) and only_dashes
    if date_shape or year_range:
        return False

    if paren_digits == 3:
        first_digit = next((c for c in run if _is_ascii_digit(c)), None)
        if groups in ([3, 3, 4], [3, 7]) or (
            groups in ([1, 3, 3, 4], [1, 3, 7]) and first_digit == "1"
        ):
            return True

    if only_dashes or only_dots:
        if groups == [3, 3, 4]:
            return True
        if groups == [1, 3, 3, 4] and run[0] == "1":
            return True

    if run[0] == "+" and 10 <= total <= 15:
        if len(groups) >= 3 and groups[0] <= 3 and not only_dots:
            return True
        if (
            len(groups) == 1
            and 11 <= total <= 15
            and len(run) > 1
            and "1" <= run[1] <= "9"
            and any(c != "0" for c in run[2:])
        ):
            return True

    return bool(seps and not only_dots and _phone_keyword_before(text, start))


def has_code_phone(text: str) -> bool:
    """Whether ``text`` contains a high-precision formatted phone number."""
    n = len(text)
    for i, c in enumerate(text):
        nxt = text[i + 1] if i + 1 < n else ""
        starts = (
            _is_ascii_digit(c)
            or (c == "+" and bool(nxt) and (("1" <= nxt <= "9") or nxt in " ("))
            or (c == "(" and bool(nxt) and _is_ascii_digit(nxt))
        )
        left_ok = i == 0 or _is_ident_boundary(text[i - 1])
        if not starts or not left_ok:
            continue
        j = i + 1
        while (
            j < n
            and j - i < _MAX_PHONE_RUN
            and (_is_ascii_digit(text[j]) or text[j] in _PHONE_SEPS)
        ):
            j += 1
        end = j
        while end > i + 1 and not _is_ascii_digit(text[end - 1]):
            end -= 1
        right_ok = end >= n or _is_ident_boundary(text[end])
        if end > i + 1 and right_ok and _is_code_phone(text, i, text[i:end]):
            return True
    return False


def screen_code(text: str) -> str | None:
    """Screen a single source code or diff string. Returns refusal reason or ``None``."""
    if secret_like_prefix(text) is not None:
        return "secret_like"
    if has_code_email(text):
        return "pii_email"
    if has_code_phone(text):
        return "pii_phone"
    return None


def screen_code_fields(*fields: str) -> str | None:
    """Screen multiple code fields, returning the first refusal reason or ``None``."""
    for field in fields:
        refusal = screen_code(field)
        if refusal is not None:
            return refusal
    return None
