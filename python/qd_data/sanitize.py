"""Thin Python client for the Rust ``qd-prep sanitize`` AST-aware redaction boundary.

Python carries **no** duplicate secret or PII patterns: every source file from
``qd_data.pool_builder`` and ``tools/build_commitpackft_pool.py`` is routed through the single
Rust sanitizer in ``crates/qd-prep/src/code_sanitize.rs``.

Following the contract in ``crates/qd-prep/src/lib.rs``, if ``QD_PREP_BIN`` is unset, missing,
not executable, exits non-zero, or returns anything other than the exact shape requested, this
module fails loudly with :class:`SanitizerUnavailable` rather than emitting unscreened rows.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = [
    "PREP_BIN_ENV",
    "SanitizeItem",
    "SanitizeResult",
    "SanitizerUnavailable",
    "prep_binary",
    "sanitize_batch",
]

#: Environment variable naming the compiled ``qd-prep`` binary (same convention as
#: ``tools/linear_control_native.py`` and ``python/tests/conftest.py``).
PREP_BIN_ENV: Final[str] = "QD_PREP_BIN"

#: Default timeout (seconds) for one ``qd-prep sanitize`` batch call.
DEFAULT_TIMEOUT_S: Final[float] = 600.0

_BUILD_HINT: Final[str] = (
    "build it with `cargo build --release -p qd-prep` and set "
    f"{PREP_BIN_ENV} to its absolute path"
)


class SanitizerUnavailable(RuntimeError):
    """Raised when ``qd-prep sanitize`` cannot be located, executed, or validated."""


@dataclass(frozen=True, slots=True)
class SanitizeItem:
    id: str
    path: str
    source: str
    language: str | None = None


@dataclass(frozen=True, slots=True)
class SanitizeResult:
    id: str
    ok: bool
    source: str | None = None
    reason: str | None = None
    emails_redacted: int = 0
    phones_redacted: int = 0


def prep_binary() -> Path:
    """Return the executable ``qd-prep`` binary from ``QD_PREP_BIN``, or fail loudly."""
    named = os.environ.get(PREP_BIN_ENV, "")
    if not named:
        raise SanitizerUnavailable(
            f"{PREP_BIN_ENV} is unset; refusing to emit unscreened rows. {_BUILD_HINT}"
        )
    binary = Path(named)
    if not binary.is_absolute() or not binary.is_file() or not os.access(binary, os.X_OK):
        raise SanitizerUnavailable(
            f"{PREP_BIN_ENV}={binary} is not an absolute path to an executable file; {_BUILD_HINT}"
        )
    return binary


def sanitize_batch(
    items: Sequence[SanitizeItem],
    *,
    binary: Path | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[SanitizeResult]:
    """Sanitize a batch of source items through ``qd-prep sanitize``.

    Always validates the binary even when ``items`` is empty, so a missing binary fails loudly.
    """
    exe = prep_binary() if binary is None else binary
    if not exe.is_absolute() or not exe.is_file() or not os.access(exe, os.X_OK):
        raise SanitizerUnavailable(
            f"{PREP_BIN_ENV}={exe} is not an absolute path to an executable file; {_BUILD_HINT}"
        )
    if not items:
        return []

    with tempfile.TemporaryDirectory(prefix="qd-prep-sanitize-") as tmp:
        req_path = Path(tmp) / "request.jsonl"
        reply_path = Path(tmp) / "reply.jsonl"
        with req_path.open("w", encoding="utf-8") as fh:
            for item in items:
                payload: dict[str, object] = {
                    "id": item.id,
                    "path": item.path,
                    "source": item.source,
                }
                if item.language is not None:
                    payload["language"] = item.language
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

        cmd = [str(exe), "sanitize", "--input", str(req_path), "--output", str(reply_path)]
        try:
            done = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout_s, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise SanitizerUnavailable(
                f"{exe} sanitize exceeded {timeout_s:.0f}s timeout"
            ) from exc
        except OSError as exc:
            raise SanitizerUnavailable(
                f"{exe} sanitize could not be executed ({exc}); {_BUILD_HINT}"
            ) from exc

        if done.returncode != 0:
            stderr = done.stderr.strip() or "<empty stderr>"
            raise SanitizerUnavailable(
                f"{exe} sanitize exited {done.returncode}: {stderr}"
            )
        if not reply_path.is_file():
            raise SanitizerUnavailable(f"{exe} sanitize wrote no output file at {reply_path}")

        lines = [
            line for line in reply_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if len(lines) != len(items):
            raise SanitizerUnavailable(
                f"{exe} sanitize returned {len(lines)} lines for {len(items)} inputs"
            )

        results: list[SanitizeResult] = []
        for item, raw_line in zip(items, lines, strict=True):
            try:
                obj = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise SanitizerUnavailable(
                    f"{exe} sanitize returned malformed JSON: {exc}"
                ) from exc
            if not isinstance(obj, dict) or obj.get("id") != item.id:
                raise SanitizerUnavailable(
                    f"{exe} sanitize reply id mismatch: expected {item.id!r}, got {obj!r}"
                )
            status = obj.get("status")
            if status == "ok":
                source = obj.get("source")
                emails = obj.get("emails_redacted", 0)
                phones = obj.get("phones_redacted", 0)
                if (
                    not isinstance(source, str)
                    or not isinstance(emails, int)
                    or not isinstance(phones, int)
                ):
                    raise SanitizerUnavailable(
                        f"{exe} sanitize returned invalid ok payload for {item.id!r}"
                    )
                results.append(
                    SanitizeResult(
                        id=item.id,
                        ok=True,
                        source=source,
                        emails_redacted=emails,
                        phones_redacted=phones,
                    )
                )
            elif status == "rejected":
                reason = obj.get("reason")
                if not isinstance(reason, str) or not reason:
                    raise SanitizerUnavailable(
                        f"{exe} sanitize returned invalid rejected payload for {item.id!r}"
                    )
                results.append(SanitizeResult(id=item.id, ok=False, reason=reason))
            else:
                raise SanitizerUnavailable(
                    f"{exe} sanitize returned unknown status {status!r} for {item.id!r}"
                )
        return results
