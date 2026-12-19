"""Fail-closed Python client for the unified Rust ``qd-prep screen`` boundary.

All secret and PII detection logic lives in one Rust implementation:
``crates/qd-runtime/src/caller_record.rs`` (24 credential prefixes, four structured detectors,
and calibrated Shannon entropy detection) and ``crates/qd-prep/src/code_screen.rs``
(code-safe email and phone screens). This module contains zero duplicate prefix tables or
detector parsers; every call delegates to ``qd-prep screen --input IN --output OUT`` using the
atomic request/reply binary wire format (``QDPSRN01`` -> ``QDPSOK01``) and fails closed with
:class:`CodeScreenUnavailable` if the binary is missing, outdated, exits non-zero, or returns
a malformed reply.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

__all__ = [
    "INPUT_MAGIC",
    "OUTPUT_MAGIC",
    "PREP_BIN_ENV",
    "CodeScreenUnavailable",
    "has_code_email",
    "has_code_phone",
    "json_string_leaves",
    "prep_binary",
    "screen_batch",
    "screen_batch_detailed",
    "screen_code",
    "screen_code_fields",
    "secret_like_prefix",
]

PREP_BIN_ENV: Final[str] = "QD_PREP_BIN"
INPUT_MAGIC: Final[bytes] = b"QDPSRN01"
OUTPUT_MAGIC: Final[bytes] = b"QDPSOK01"

#: Maximum request payload per ``qd-prep screen`` invocation (128 MiB).
_MAX_CHUNK_BYTES: Final[int] = 128 << 20
_DEFAULT_TIMEOUT_S: Final[float] = 120.0
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]

_VERDICT_REASONS: Final[dict[int, str | None]] = {
    0: None,
    1: "secret_like",
    2: "pii_email",
    3: "pii_phone",
}

_BUILD_HINT: Final[str] = (
    "Build it with `cargo build --release -p qd-prep --bin qd-prep` and set "
    f"{PREP_BIN_ENV} to its path."
)


class CodeScreenUnavailable(RuntimeError):
    """Raised when the Rust ``qd-prep screen`` engine cannot run or returns an invalid reply.

    Screening always fails closed: Python never falls back to a partial local rule list.
    """


def prep_binary(binary: Path | None = None) -> Path:
    """Resolve the executable ``qd-prep`` binary, or fail closed."""
    if binary is not None:
        p = Path(binary)
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise CodeScreenUnavailable(
                f"qd-prep binary {p} does not exist or is not executable. {_BUILD_HINT}"
            )
        return p

    named = os.environ.get(PREP_BIN_ENV, "").strip()
    if named:
        p = Path(named)
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise CodeScreenUnavailable(
                f"{PREP_BIN_ENV}={named!r} does not exist or is not executable. {_BUILD_HINT}"
            )
        return p

    for candidate in (
        _REPO_ROOT / "target" / "release" / "qd-prep",
        _REPO_ROOT / "target" / "debug" / "qd-prep",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    found = shutil.which("qd-prep")
    if found:
        p = Path(found)
        if p.is_file() and os.access(p, os.X_OK):
            return p

    raise CodeScreenUnavailable(
        f"qd-prep binary not found ({PREP_BIN_ENV} is unset and no built binary exists under "
        f"{_REPO_ROOT / 'target'}). {_BUILD_HINT}"
    )


def json_string_leaves(value: Any) -> tuple[str, ...]:
    """Recursively collect every string leaf from a JSON-like structure."""
    if isinstance(value, str):
        return (value,)
    out: list[str] = []
    stack: list[Any] = [value]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            out.append(cur)
        elif isinstance(cur, dict):
            # Preserve deterministic traversal order.
            for v in reversed(list(cur.values())):
                stack.append(v)
        elif isinstance(cur, (list, tuple)):
            for item in reversed(cur):
                stack.append(item)
    return tuple(out)


def _encode_chunk(records: Sequence[Sequence[bytes]]) -> bytes:
    parts: list[bytes] = [INPUT_MAGIC, struct.pack("<Q", len(records))]
    for fields in records:
        parts.append(struct.pack("<I", len(fields)))
        for raw in fields:
            parts.append(struct.pack("<I", len(raw)))
            parts.append(raw)
    return b"".join(parts)


def _decode_reply(
    buf: bytes, *, expected_records: int, binary: Path
) -> list[tuple[str, str] | None]:
    if len(buf) < 16:
        raise CodeScreenUnavailable(
            f"{binary} screen wrote a truncated {len(buf)}-byte reply (expected >= 16 bytes)"
        )
    if buf[:8] != OUTPUT_MAGIC:
        raise CodeScreenUnavailable(
            f"{binary} screen reply magic mismatch: expected {OUTPUT_MAGIC!r}, got {buf[:8]!r}"
        )
    (n_records,) = struct.unpack_from("<Q", buf, 8)
    if n_records != expected_records:
        raise CodeScreenUnavailable(
            f"{binary} screen returned {n_records} verdicts for {expected_records} records"
        )
    at = 16
    n = len(buf)
    out: list[tuple[str, str] | None] = []
    for idx in range(n_records):
        if at + 3 > n:
            raise CodeScreenUnavailable(
                f"{binary} screen reply truncated at verdict {idx} (offset {at}/{n})"
            )
        verdict, detail_len = struct.unpack_from("<BH", buf, at)
        at += 3
        if at + detail_len > n:
            raise CodeScreenUnavailable(
                f"{binary} screen reply truncated inside detail for verdict {idx}"
            )
        detail_bytes = buf[at : at + detail_len]
        at += detail_len
        if verdict not in _VERDICT_REASONS:
            raise CodeScreenUnavailable(
                f"{binary} screen returned unknown verdict code {verdict} at record {idx}"
            )
        reason = _VERDICT_REASONS[verdict]
        if reason is None:
            out.append(None)
        else:
            try:
                detail = detail_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise CodeScreenUnavailable(
                    f"{binary} screen returned non-UTF-8 detail at record {idx}: {exc}"
                ) from exc
            out.append((reason, detail))
    if at != n:
        raise CodeScreenUnavailable(
            f"{binary} screen reply has {n - at} trailing byte(s) after {n_records} verdict(s)"
        )
    return out


def _invoke_screen(
    binary: Path,
    encoded_records: Sequence[Sequence[bytes]],
    *,
    threads: int | None,
    timeout_s: float,
) -> list[tuple[str, str] | None]:
    request = _encode_chunk(encoded_records)
    with tempfile.TemporaryDirectory(prefix="qd-prep-screen-") as tmp:
        req_path = Path(tmp) / "request.bin"
        reply_path = Path(tmp) / "reply.bin"
        req_path.write_bytes(request)
        cmd = [str(binary), "screen", "--input", str(req_path), "--output", str(reply_path)]
        if threads is not None:
            cmd += ["--threads", str(threads)]
        try:
            done = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CodeScreenUnavailable(
                f"{binary} screen timed out after {timeout_s:.1f}s"
            ) from exc
        except OSError as exc:
            raise CodeScreenUnavailable(
                f"{binary} screen could not be executed ({exc}). {_BUILD_HINT}"
            ) from exc
        if done.returncode != 0:
            stderr = done.stderr.strip()[-1000:]
            raise CodeScreenUnavailable(
                f"{binary} screen exited {done.returncode} (missing/outdated binary or bad input): "
                f"{stderr}"
            )
        if not reply_path.is_file():
            raise CodeScreenUnavailable(
                f"{binary} screen exited 0 without writing reply file {reply_path}"
            )
        reply_bytes = reply_path.read_bytes()
    return _decode_reply(reply_bytes, expected_records=len(encoded_records), binary=binary)


def screen_batch_detailed(
    records: Sequence[Sequence[str]],
    *,
    binary: Path | None = None,
    threads: int | None = None,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> list[tuple[str, str] | None]:
    """Batch-screen ``records`` via ``qd-prep screen``.

    Returns ``(reason, detail)`` per refused record or ``None`` when clean.
    """
    exe = prep_binary(binary)
    if not records:
        return []

    results: list[tuple[str, str] | None] = []
    chunk: list[list[bytes]] = []
    chunk_bytes = 16

    for rec_idx, fields in enumerate(records):
        encoded_fields: list[bytes] = []
        rec_bytes = 4
        for field_idx, text in enumerate(fields):
            if not isinstance(text, str):
                raise TypeError(
                    f"record {rec_idx} field {field_idx} must be str, got {type(text).__name__}"
                )
            raw = text.encode("utf-8")
            encoded_fields.append(raw)
            rec_bytes += 4 + len(raw)

        if chunk and chunk_bytes + rec_bytes > _MAX_CHUNK_BYTES:
            results.extend(_invoke_screen(exe, chunk, threads=threads, timeout_s=timeout_s))
            chunk = []
            chunk_bytes = 16

        chunk.append(encoded_fields)
        chunk_bytes += rec_bytes

    if chunk:
        results.extend(_invoke_screen(exe, chunk, threads=threads, timeout_s=timeout_s))

    return results


def screen_batch(
    records: Sequence[Sequence[str]],
    *,
    binary: Path | None = None,
    threads: int | None = None,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> list[str | None]:
    """Batch-screen ``records`` via ``qd-prep screen``.

    Returns one refusal reason (``"secret_like"``, ``"pii_email"``, ``"pii_phone"``) or ``None``
    per record, in input order. Fails closed with :class:`CodeScreenUnavailable` if ``qd-prep``
    is unavailable.
    """
    detailed = screen_batch_detailed(records, binary=binary, threads=threads, timeout_s=timeout_s)
    return [None if item is None else item[0] for item in detailed]


def secret_like_prefix(text: str) -> str | None:
    """First credential-shaped prefix/category in ``text``, delegated to ``qd-prep screen``."""
    verdict = screen_batch_detailed(((text,),))[0]
    if verdict is not None and verdict[0] == "secret_like":
        return verdict[1]
    return None


def has_code_email(text: str) -> bool:
    """Whether ``text`` triggers the ``pii_email`` screen in ``qd-prep screen``."""
    return screen_code(text) == "pii_email"


def has_code_phone(text: str) -> bool:
    """Whether ``text`` triggers the ``pii_phone`` screen in ``qd-prep screen``."""
    return screen_code(text) == "pii_phone"


def screen_code(text: str) -> str | None:
    """Screen a single text via ``qd-prep screen``. Returns refusal reason or ``None``."""
    return screen_batch(((text,),))[0]


def screen_code_fields(*fields: str) -> str | None:
    """Screen multiple fields as one record via ``qd-prep screen``."""
    return screen_batch((fields,))[0]
