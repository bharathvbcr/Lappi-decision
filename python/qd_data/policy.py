"""Bridge from Python mixture builds to the Rust ``qd-policy-check`` profile evaluator.

All training-profile rules live in the single checked-in JSON contract
(``docs/training-policy.json``) and are evaluated by ``crates/qd-preflight``'s
``pool_policy::evaluate_manifest_profile``. Python never duplicates those rules and never
silently skips validation: if the compiled ``qd-policy-check`` binary is unavailable or fails
to execute, validation returns ``NotRun``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from qd_train.tristate import NotRun, Ran, TriState

from .licences import AdapterVisibility
from .rows import DataRow

__all__ = [
    "DEFAULT_POLICY_PATH",
    "DEFAULT_TRAINING_PROFILE",
    "QD_POLICY_CHECK_BIN_ENV",
    "PolicyCheckOutcome",
    "evaluate_rows_with_rust",
    "profile_visibility_hint",
    "resolve_policy_check_bin",
]

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]

#: Default checked-in versioned JSON training policy contract.
DEFAULT_POLICY_PATH: Final[Path] = _REPO_ROOT / "docs" / "training-policy.json"

#: Default training profile used when a caller does not specify one explicitly.
DEFAULT_TRAINING_PROFILE: Final[str] = "general-private"

#: Environment variable naming an explicit ``qd-policy-check`` executable.
QD_POLICY_CHECK_BIN_ENV: Final[str] = "QD_POLICY_CHECK_BIN"


def _is_hex64(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def resolve_policy_check_bin(explicit: Path | None = None) -> Path | None:
    """Locate the compiled ``qd-policy-check`` binary, or ``None`` if unavailable.

    If ``explicit`` or ``$QD_POLICY_CHECK_BIN`` is set, only that path is checked (never falling
    back around an explicit override).
    """
    if explicit is not None:
        return explicit if (explicit.is_file() and os.access(explicit, os.X_OK)) else None

    env_path = os.environ.get(QD_POLICY_CHECK_BIN_ENV)
    if env_path is not None:
        if not env_path.strip():
            return None
        candidate = Path(env_path)
        return candidate if (candidate.is_file() and os.access(candidate, os.X_OK)) else None

    target_root = Path(os.environ.get("CARGO_TARGET_DIR") or (_REPO_ROOT / "target"))
    for profile_dir in ("release", "debug"):
        candidate = target_root / profile_dir / "qd-policy-check"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    found = shutil.which("qd-policy-check")
    return Path(found) if found is not None else None


def profile_visibility_hint(policy_path: Path, profile_name: str) -> AdapterVisibility:
    """Read a profile's declared visibility for Python per-row ``admit_licence_for`` checks.

    Fails closed to ``AdapterVisibility.PUBLIC`` whenever the file cannot be read or the profile
    is missing/not ``"private"``; the authoritative check still runs in Rust ``qd-policy-check``.
    """
    try:
        raw = json.loads(policy_path.read_text(encoding="utf-8"))
        vis = raw["profiles"][profile_name]["visibility"]
    except (OSError, ValueError, KeyError, TypeError):
        return AdapterVisibility.PUBLIC
    if vis == AdapterVisibility.PRIVATE.value:
        return AdapterVisibility.PRIVATE
    return AdapterVisibility.PUBLIC


@dataclass(frozen=True, slots=True)
class PolicyCheckOutcome:
    """Result of invoking Rust ``qd-policy-check`` on the surviving mixture rows."""

    status: TriState
    profile: str
    policy_sha256: str | None = None


def evaluate_rows_with_rust(
    *,
    rows: Sequence[DataRow],
    licence_histogram: Mapping[str, int],
    profile: str,
    policy_path: Path = DEFAULT_POLICY_PATH,
    visibility: AdapterVisibility = AdapterVisibility.PUBLIC,
    binary: Path | None = None,
) -> PolicyCheckOutcome:
    """Invoke ``qd-policy-check`` over ``rows`` and fail closed on any error or violation."""
    bin_path = resolve_policy_check_bin(binary)
    if bin_path is None:
        return PolicyCheckOutcome(
            status=NotRun(
                reason=(
                    "qd-policy-check binary is unavailable; build it with "
                    "`cargo build -p qd-preflight --bin qd-policy-check` or set "
                    f"{QD_POLICY_CHECK_BIN_ENV} (validation is never silently skipped)"
                )
            ),
            profile=profile,
            policy_sha256=None,
        )

    payload = {
        "adapter_visibility": visibility.value,
        "licence_histogram": dict(sorted(licence_histogram.items())),
        "entries": [
            {
                "row_id": row.row_id,
                "source_id": row.source_id,
                "licence_id": row.licence_id,
            }
            for row in rows
        ],
    }
    cmd = [
        str(bin_path),
        "--policy",
        str(policy_path),
        "--profile",
        profile,
        "--manifest",
        "-",
        "--visibility",
        visibility.value,
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(payload).encode("utf-8"),
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return PolicyCheckOutcome(
            status=NotRun(reason=f"failed to execute qd-policy-check ({bin_path}): {exc}"),
            profile=profile,
            policy_sha256=None,
        )

    stdout_text = proc.stdout.decode("utf-8", errors="replace").strip()
    try:
        result = json.loads(stdout_text) if stdout_text else None
    except ValueError:
        result = None

    if not isinstance(result, dict):
        stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
        return PolicyCheckOutcome(
            status=NotRun(
                reason=(
                    f"qd-policy-check exited {proc.returncode} with non-JSON output: "
                    f"{stderr_text or stdout_text or '<empty>'}"
                )
            ),
            profile=profile,
            policy_sha256=None,
        )

    raw_sha = result.get("policy_sha256")
    policy_sha = raw_sha if _is_hex64(raw_sha) else None
    detail = str(result.get("detail") or f"qd-policy-check exited {proc.returncode}")

    if proc.returncode == 3 or result.get("status") == "not_run":
        return PolicyCheckOutcome(
            status=NotRun(reason=detail),
            profile=profile,
            policy_sha256=policy_sha,
        )

    if proc.returncode == 0 and result.get("passed") is True and policy_sha is not None:
        return PolicyCheckOutcome(
            status=Ran(
                passed=True,
                value=len(rows),
                n=len(rows),
                n_total=len(rows),
                detail=detail,
            ),
            profile=profile,
            policy_sha256=policy_sha,
        )

    if proc.returncode == 1 or result.get("passed") is False:
        return PolicyCheckOutcome(
            status=Ran(
                passed=False,
                value=0,
                n=0,
                n_total=len(rows),
                detail=detail,
            ),
            profile=profile,
            policy_sha256=policy_sha,
        )

    return PolicyCheckOutcome(
        status=NotRun(
            reason=f"qd-policy-check returned unexpected status (exit={proc.returncode}): {detail}"
        ),
        profile=profile,
        policy_sha256=policy_sha,
    )
