"""Reject-on-match secret and PII screening for source code and commit diffs.

**One rule, two implementations, one oracle.** ``crates/qd-prep/src/code_screen.rs`` mirrors
this module, and both run every case of ``fixtures/caller/code-screen-cases.json``; a behaviour
change is a change to that file first.

Unlike prose redactors that treat any stray ``@`` as an email and any 10-digit run as a phone
number, this screen is safe to run on raw Swift, Python, TypeScript, Go, and Rust source code
without mutating admitted files:

* ``secret_like``: mirrors ``qd_runtime::caller_record::secret_like_prefix`` (all 24
  ``SECRET_PREFIXES`` at a word boundary, plus structured detectors for JWTs,
  ``Authorization: Bearer`` headers, database URLs with embedded passwords, and sensitive
  key-value assignments, with placeholder guards).
* ``secret_entropy``: mirrors ``qd_runtime::caller_record::has_high_entropy_secret``
  (deterministic Shannon entropy over unlabeled high-entropy token literals, keeping UUIDs,
  git SHAs, base64 data URIs, and normal identifiers clean).
* ``pii_email``: high-precision ``local@domain.tld`` with no whitespace around ``@``, at least
  two domain labels, and an ASCII-alphabetic TLD of length >= 2.
* ``pii_phone``: high-precision formatted phone shapes, keeping timestamps, parenthesised
  numeric literals, IPv4 addresses, dates, version strings, and UUIDs clean.
"""

from __future__ import annotations

import math
from typing import Final

__all__ = [
    "DB_URL_SCHEMES",
    "SECRET_PREFIXES",
    "has_code_email",
    "has_code_phone",
    "has_high_entropy_secret",
    "screen_code",
    "screen_code_fields",
    "secret_like_prefix",
    "shannon_entropy",
]

#: Mirrors ``crates/qd-runtime/src/caller_record.rs`` ``SECRET_PREFIXES``.
SECRET_PREFIXES: Final[tuple[str, ...]] = (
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
)

#: Mirrors ``crates/qd-runtime/src/caller_record.rs`` ``DB_URL_SCHEMES``.
DB_URL_SCHEMES: Final[tuple[str, ...]] = (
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
)
_DB_URL_SCHEMES_LOWER: Final[frozenset[str]] = frozenset(s.lower() for s in DB_URL_SCHEMES)

_PLACEHOLDER_SUBSTRINGS: Final[tuple[str, ...]] = (
    "redacted",
    "changeme",
    "change_me",
    "change-me",
    "placeholder",
)
_PLACEHOLDER_PREFIXES: Final[tuple[str, ...]] = (
    "your_",
    "your-",
    "replace_",
    "replace-",
    "insert_",
    "insert-",
)
_PLACEHOLDER_EXACT: Final[frozenset[str]] = frozenset(
    {
        "pass",
        "password",
        "pwd",
        "secret",
        "token",
        "key",
        "apikey",
        "api_key",
        "api-key",
        "example",
        "sample",
        "dummy",
        "fake",
        "test",
        "none",
        "null",
        "todo",
        "tbd",
        "fixme",
        "xxx",
        "xxxx",
    }
)
_SENSITIVE_KEY_LAST: Final[frozenset[str]] = frozenset(
    {"password", "passwd", "secret", "token"}
)
_SENSITIVE_KEY_MODIFIERS: Final[frozenset[str]] = frozenset(
    {
        "api",
        "secret",
        "access",
        "private",
        "signing",
        "encryption",
        "master",
        "auth",
        "client",
        "service",
    }
)
_SENSITIVE_KEY_COMPOUND: Final[frozenset[str]] = frozenset(
    {
        "apikey",
        "apisecret",
        "secretkey",
        "accesskey",
        "privatekey",
        "clientsecret",
        "authtoken",
        "accesstoken",
        "refreshtoken",
        "apitoken",
        "bearertoken",
        "secrettoken",
        "dbpassword",
    }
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


def _is_word_boundary_before(text: str, at: int) -> bool:
    return at == 0 or not _is_ascii_alnum(text[at - 1])


def _is_base64url_char(c: str) -> bool:
    return _is_ascii_alnum(c) or c in "-_"


def _is_placeholder(val: str) -> bool:
    if not val:
        return True
    if (
        (val.startswith("<") and val.endswith(">"))
        or (val.startswith("{{") and val.endswith("}}"))
        or (val.startswith("${") and val.endswith("}"))
    ):
        return True
    if val.startswith("$"):
        rest = val[1:]
        if (
            rest
            and (_is_ascii_alpha(rest[0]) or rest[0] == "_")
            and all(_is_ascii_alnum(c) or c == "_" for c in rest[1:])
        ):
            return True
    raw = val.encode("utf-8")
    if len(raw) >= 3 and all(b == raw[0] for b in raw):
        return True
    lower = val.lower()
    if any(sub in lower for sub in _PLACEHOLDER_SUBSTRINGS) or lower.startswith(
        _PLACEHOLDER_PREFIXES
    ):
        return True
    trimmed = lower.strip("[]<>")
    return trimmed in _PLACEHOLDER_EXACT


def _extract_unquoted_token(s: str) -> str:
    brace_depth = 0
    end = len(s)
    for i, c in enumerate(s):
        if c == "{":
            brace_depth += 1
            continue
        if c == "}":
            if brace_depth > 0:
                brace_depth -= 1
                continue
            end = i
            break
        if c.isspace() or c in "\"'`,;)]#":
            end = i
            break
    return s[:end]


def _detect_jwt(s: str) -> str | None:
    min_seg = 10
    pos = 0
    n = len(s)
    while True:
        at = s.find("eyJ", pos)
        if at == -1:
            return None
        pos = at + 1
        if not _is_word_boundary_before(s, at):
            continue
        i = at
        while i < n and _is_base64url_char(s[i]):
            i += 1
        if i - at < min_seg or i >= n or s[i] != ".":
            continue
        seg1 = s[at:i]
        j_start = i + 1
        j = j_start
        while j < n and _is_base64url_char(s[j]):
            j += 1
        if j - j_start < min_seg or j >= n or s[j] != ".":
            continue
        seg2 = s[j_start:j]
        k_start = j + 1
        k = k_start
        while k < n and _is_base64url_char(s[k]):
            k += 1
        if k - k_start < min_seg:
            continue
        seg3 = s[k_start:k]
        if not _is_placeholder(seg1) and not _is_placeholder(seg2) and not _is_placeholder(seg3):
            return "jwt"


def _detect_bearer(s: str) -> str | None:
    auth = "authorization"
    bearer = "bearer"
    min_token_chars = 16
    n = len(s)
    if n < len(auth) + len(bearer) + 2:
        return None
    lower = s.lower()
    pos = 0
    while True:
        i = lower.find(auth, pos)
        if i == -1:
            return None
        pos = i + 1
        if not _is_word_boundary_before(s, i):
            continue
        p = i + len(auth)
        if p < n and s[p] in "\"'":
            p += 1
        while p < n and s[p] in " \t":
            p += 1
        if p >= n or s[p] not in ":=":
            continue
        p += 1
        while p < n and s[p] in " \t":
            p += 1
        if p < n and s[p] in "\"'":
            p += 1
        if p + len(bearer) > n or lower[p : p + len(bearer)] != bearer:
            continue
        p += len(bearer)
        ws_start = p
        while p < n and s[p] in " \t":
            p += 1
        if p == ws_start:
            continue
        token = _extract_unquoted_token(s[p:])
        if len(token) >= min_token_chars and not _is_placeholder(token):
            return "bearer"


def _detect_db_url_cred(s: str) -> str | None:
    pos = 0
    while True:
        at = s.find("://", pos)
        if at == -1:
            return None
        pos = at + 1
        scheme_start = at
        while scheme_start > 0 and (
            _is_ascii_alnum(s[scheme_start - 1]) or s[scheme_start - 1] in "+-."
        ):
            scheme_start -= 1
        if scheme_start == at or not _is_word_boundary_before(s, scheme_start):
            continue
        scheme = s[scheme_start:at].lower()
        if scheme not in _DB_URL_SCHEMES_LOWER:
            continue
        after = s[at + 3 :]
        auth_end = len(after)
        for idx, ch in enumerate(after):
            if ch.isspace() or ch in "/?#\"'`,;":
                auth_end = idx
                break
        authority = after[:auth_end]
        if "@" not in authority:
            continue
        userinfo, host = authority.rsplit("@", 1)
        if not host or ":" not in userinfo:
            continue
        _, password = userinfo.split(":", 1)
        if password and not _is_placeholder(password):
            return "db-url-cred"


def _is_sensitive_key(key: str) -> bool:
    if not key:
        return False
    words: list[str] = []
    cur: list[str] = []
    prev_lower = False
    for c in key:
        if c in "_-":
            if cur:
                words.append("".join(cur))
                cur.clear()
            prev_lower = False
            continue
        if prev_lower and c.isascii() and c.isupper() and cur:
            words.append("".join(cur))
            cur.clear()
        cur.append(c.lower())
        prev_lower = c.isascii() and c.islower()
    if cur:
        words.append("".join(cur))
    if not words:
        return False
    last = words[-1]
    if last in _SENSITIVE_KEY_LAST:
        return True
    if last == "key" and len(words) >= 2 and words[-2] in _SENSITIVE_KEY_MODIFIERS:
        return True
    return last in _SENSITIVE_KEY_COMPOUND


def _is_non_secret_code_expr(val: str) -> bool:
    return (
        "(" in val
        or val.startswith("http://")
        or val.startswith("https://")
        or val.startswith("process.env.")
        or val.startswith("os.environ")
        or val.startswith("std::env")
        or val.startswith("./")
        or val.startswith("../")
    )


def _detect_kv_secret(s: str) -> str | None:
    min_value_chars = 16
    n = len(s)
    for i, ch in enumerate(s):
        if ch == "=":
            if (i > 0 and s[i - 1] in "=!<>") or (i + 1 < n and s[i + 1] in "=>"):
                continue
            sep_start = i - 1 if i > 0 and s[i - 1] == ":" else i
        elif ch == ":":
            if (i > 0 and s[i - 1] == ":") or (i + 1 < n and s[i + 1] in ":/="):
                continue
            sep_start = i
        else:
            continue

        left = sep_start
        while left > 0 and s[left - 1] in " \t":
            left -= 1
        if left > 0 and s[left - 1] in "\"'":
            left -= 1
        key_end = left
        while left > 0 and (_is_ascii_alnum(s[left - 1]) or s[left - 1] in "_-"):
            left -= 1
        key = s[left:key_end]
        if not _is_sensitive_key(key):
            continue

        right = i + 1
        while right < n and s[right] in " \t":
            right += 1
        if right >= n:
            continue

        if s[right] in "\"'`":
            quote = s[right]
            inner = s[right + 1 :]
            close = inner.find(quote)
            if close == -1:
                continue
            val = inner[:close]
            if any(c.isspace() for c in val):
                continue
        else:
            val = _extract_unquoted_token(s[right:])
            if _is_non_secret_code_expr(val):
                continue

        if len(val) >= min_value_chars and not _is_placeholder(val):
            return "kv-secret"
    return None


def secret_like_prefix(text: str) -> str | None:
    """First credential-shaped prefix or structured secret category in ``text``.

    Mirrors ``qd_runtime::caller_record::secret_like_prefix``.
    """
    n = len(text)
    for prefix in SECRET_PREFIXES:
        allow_dot = "." in prefix
        pos = 0
        while True:
            at = text.find(prefix, pos)
            if at == -1:
                break
            pos = at + 1
            if not _is_word_boundary_before(text, at):
                continue
            if prefix.startswith("-----"):
                return prefix
            idx = at + len(prefix)
            count = 0
            while idx < n and (
                _is_ascii_alnum(text[idx])
                or text[idx] in "_-"
                or (allow_dot and text[idx] == ".")
            ):
                count += 1
                if count >= 12:
                    return prefix
                idx += 1
    for detector in (_detect_jwt, _detect_bearer, _detect_db_url_cred, _detect_kv_secret):
        found = detector(text)
        if found is not None:
            return found
    return None


def shannon_entropy(s: str) -> float:
    """Deterministic Shannon entropy in bits per byte over ``s``."""
    raw = s.encode("utf-8")
    if not raw:
        return 0.0
    counts: dict[int, int] = {}
    for b in raw:
        counts[b] = counts.get(b, 0) + 1
    n = float(len(raw))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_entropy_token_body_char(c: str) -> bool:
    return _is_ascii_alnum(c) or c in "_-+/"


def has_high_entropy_secret(text: str) -> bool:
    """Whether ``text`` contains an unlabeled high-entropy token literal.

    Mirrors ``qd_runtime::caller_record::has_high_entropy_secret``. Keeps UUIDs, hex digests /
    git SHAs, ``data:...;base64,...`` URIs, URLs, file paths, placeholders, and normal identifiers
    clean.
    """
    min_len = 24
    min_entropy = 4.5
    hex_chars = frozenset("0123456789abcdefABCDEF-")

    n = len(text)
    i = 0
    while i < n:
        if not _is_entropy_token_body_char(text[i]):
            i += 1
            continue
        j = i + 1
        while j < n and _is_entropy_token_body_char(text[j]):
            j += 1
        pad = 0
        while j < n and text[j] == "=" and pad < 2:
            j += 1
            pad += 1

        start = i
        end = j
        while start < end and text[start] in "-_/":
            start += 1
        while end > start and text[end - 1] in "-_/":
            end -= 1

        if end - start >= min_len:
            tok = text[start:end]
            before_lower = text[max(0, start - 16) : start].lower()
            skip_context = "base64," in before_lower or before_lower.endswith("://")
            if not skip_context and not _is_placeholder(tok):
                has_slash_or_plus = "/" in tok or "+" in tok
                has_dash_or_under = "-" in tok or "_" in tok
                mixes_b64_and_url = has_slash_or_plus and has_dash_or_under
                too_many_seps = (
                    tok.count("-") >= 3 or tok.count("_") >= 3 or tok.count("/") >= 3
                )
                is_hex_or_uuid = all(c in hex_chars for c in tok)
                if not mixes_b64_and_url and not too_many_seps and not is_hex_or_uuid:
                    has_lower = any("a" <= c <= "z" for c in tok)
                    has_upper = any("A" <= c <= "Z" for c in tok)
                    has_digit = any("0" <= c <= "9" for c in tok)
                    if (
                        has_lower
                        and has_upper
                        and has_digit
                        and shannon_entropy(tok) >= min_entropy
                    ):
                        return True
        i = j
    return False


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
    if has_high_entropy_secret(text):
        return "secret_entropy"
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
