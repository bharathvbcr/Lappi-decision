"""Preflight attestation verification shared by all Python training entrypoints.

Matches ``crates/qd-preflight/src/attestation.rs`` and
``crates/qd-preflight/src/prereg_bind.rs::compute_dir_payload_sha256`` byte for byte.
Every trainer verifies an attestation bound to its ``train_manifest_sha256`` and shard
directory before opening any shard tensor.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from qd_train.artifacts import ShardHeader
from qd_train.tristate import Ran, TriState, parse_tristate

ATTESTATION_SCHEMA_VERSION: Final[int] = 1
ATTESTATION_FORMAT: Final[str] = "qd-preflight-attestation/v1"
ATTESTATION_ENV: Final[str] = "QD_PREFLIGHT_ATTESTATION"
REQUIRED_GATES: Final[tuple[str, ...]] = ("policy", "preflight", "train_data", "prereg_bind")
SHARD_PAYLOAD_FILES: Final[tuple[str, ...]] = (
    "header.json",
    "loss_weight.npy",
    "offsets.npy",
    "remap.json",
    "remap.npz",
    "sequence_index.json",
    "supervision.npz",
    "tokens.u32",
)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")


class PreflightAttestationRefusal(RuntimeError):
    """Raised when a trainer is invoked without a valid, matching preflight attestation."""


@dataclass(frozen=True, slots=True)
class PreflightAttestation:
    schema_version: int
    format: str
    trainer: str
    train_manifest_sha256: str
    shard_hash: str
    shard_payload_sha256: str
    shard_dir: str
    head_commit: str
    gates: dict[str, TriState]
    overall: TriState
    attestation_sha256: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def compute_shard_payload_sha256(directory: Path) -> str:
    """Compute the deterministic payload SHA-256 over sorted files in ``directory``.

    Matches ``qd_preflight::prereg_bind::compute_dir_payload_sha256`` byte for byte.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise PreflightAttestationRefusal(f"{directory} is not a directory")
    if (directory / "header.json").is_file():
        names = sorted(name for name in SHARD_PAYLOAD_FILES if (directory / name).is_file())
    else:
        names = sorted(p.name for p in directory.iterdir() if p.is_file())
    if not names:
        raise PreflightAttestationRefusal(f"{directory} contains no payload files")
    h = hashlib.sha256()
    for name in names:
        digest = _sha256_file(directory / name)
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(digest.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def compute_attestation_sha256(raw: dict[str, Any]) -> str:
    """Compute SHA-256 of canonical sorted-key compact JSON without ``attestation_sha256``."""
    body = {k: v for k, v in raw.items() if k != "attestation_sha256"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def resolve_attestation_path(explicit: Path | str | None = None) -> Path:
    """Resolve attestation path from explicit CLI flag or ``QD_PREFLIGHT_ATTESTATION``."""
    if explicit is not None:
        return Path(explicit)
    env_val = os.environ.get(ATTESTATION_ENV, "").strip()
    if env_val:
        return Path(env_val)
    raise PreflightAttestationRefusal(
        f"refused: no preflight attestation provided (pass --preflight-attestation or set "
        f"{ATTESTATION_ENV}; launch training through `qd-train-launch train`)"
    )


def verify_preflight_attestation(
    attestation_path: Path | str | None,
    *,
    expected_trainer: str,
    manifest_path: Path,
    shard_dir: Path,
) -> PreflightAttestation:
    """Verify a preflight attestation JSON against trainer, manifest, and shard directory."""
    path = resolve_attestation_path(attestation_path)
    if not path.is_file():
        raise PreflightAttestationRefusal(f"refused: preflight attestation {path} does not exist")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightAttestationRefusal(
            f"refused: malformed preflight attestation {path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise PreflightAttestationRefusal(f"refused: attestation {path} must be a JSON object")

    if raw.get("schema_version") != ATTESTATION_SCHEMA_VERSION:
        raise PreflightAttestationRefusal(
            f"refused: unsupported attestation schema_version {raw.get('schema_version')!r}"
        )
    if raw.get("format") != ATTESTATION_FORMAT:
        raise PreflightAttestationRefusal(
            f"refused: unexpected attestation format {raw.get('format')!r}"
        )

    recorded_digest = raw.get("attestation_sha256")
    if not isinstance(recorded_digest, str) or not _SHA256_RE.fullmatch(recorded_digest):
        raise PreflightAttestationRefusal(
            "refused: attestation_sha256 is missing or not a valid sha256"
        )
    expected_digest = compute_attestation_sha256(raw)
    if recorded_digest != expected_digest:
        raise PreflightAttestationRefusal(
            f"refused: attestation digest mismatch (recorded {recorded_digest}, "
            f"computed {expected_digest}); attestation file was tampered with"
        )

    trainer = raw.get("trainer")
    if trainer != expected_trainer:
        raise PreflightAttestationRefusal(
            f"refused: attestation is for trainer {trainer!r}, not {expected_trainer!r}"
        )

    try:
        overall = parse_tristate(raw.get("overall"), field=f"{path}:overall")
    except Exception as exc:
        raise PreflightAttestationRefusal(f"refused: invalid overall verdict: {exc}") from exc
    if not (isinstance(overall, Ran) and overall.passed):
        raise PreflightAttestationRefusal(
            f"refused: attestation overall verdict is not PASS ({overall!r})"
        )

    raw_gates = raw.get("gates")
    if not isinstance(raw_gates, dict):
        raise PreflightAttestationRefusal("refused: attestation gates must be a JSON object")
    parsed_gates: dict[str, TriState] = {}
    for gate_name, gate_val in raw_gates.items():
        try:
            parsed_gates[str(gate_name)] = parse_tristate(
                gate_val, field=f"{path}:gates.{gate_name}"
            )
        except Exception as exc:
            raise PreflightAttestationRefusal(
                f"refused: invalid gate {gate_name!r}: {exc}"
            ) from exc
    for req_gate in REQUIRED_GATES:
        state = parsed_gates.get(req_gate)
        if state is None:
            raise PreflightAttestationRefusal(
                f"refused: attestation is missing required gate {req_gate!r}"
            )
        if not (isinstance(state, Ran) and state.passed):
            raise PreflightAttestationRefusal(
                f"refused: attestation gate {req_gate!r} did not pass ({state!r})"
            )

    head_commit = raw.get("head_commit")
    if not isinstance(head_commit, str) or not head_commit.strip():
        raise PreflightAttestationRefusal("refused: attestation carries an empty head_commit")

    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise PreflightAttestationRefusal(f"refused: manifest {manifest_path} does not exist")
    actual_manifest_sha = _sha256_file(manifest_path)
    att_manifest_sha = raw.get("train_manifest_sha256")
    if att_manifest_sha != actual_manifest_sha:
        raise PreflightAttestationRefusal(
            f"refused: train_manifest_sha256 mismatch (attestation {att_manifest_sha!r}, "
            f"actual {actual_manifest_sha!r})"
        )

    shard_dir = Path(shard_dir)
    if not shard_dir.is_dir():
        raise PreflightAttestationRefusal(f"refused: shard dir {shard_dir} does not exist")
    canon_shard = str(shard_dir.resolve())
    att_shard_dir = raw.get("shard_dir")
    if att_shard_dir != canon_shard:
        raise PreflightAttestationRefusal(
            f"refused: attestation shard_dir {att_shard_dir!r} does not match requested "
            f"{canon_shard!r}"
        )

    actual_payload_sha = compute_shard_payload_sha256(shard_dir)
    att_payload_sha = raw.get("shard_payload_sha256")
    if att_payload_sha != actual_payload_sha:
        raise PreflightAttestationRefusal(
            f"refused: shard_payload_sha256 mismatch (attestation {att_payload_sha!r}, "
            f"actual {actual_payload_sha!r}); shard files changed after preflight"
        )

    att_shard_hash = raw.get("shard_hash")
    if not isinstance(att_shard_hash, str) or not _SHA256_RE.fullmatch(att_shard_hash):
        raise PreflightAttestationRefusal("refused: attestation shard_hash is not a valid sha256")
    header_path = shard_dir / "header.json"
    if header_path.is_file():
        try:
            header = ShardHeader.from_json(json.loads(header_path.read_text(encoding="utf-8")))
            derived_hash = header.shard_hash()
        except Exception as exc:
            raise PreflightAttestationRefusal(
                f"refused: shard header.json failed re-derivation: {exc}"
            ) from exc
        if derived_hash != att_shard_hash:
            raise PreflightAttestationRefusal(
                f"refused: shard_hash mismatch (attestation {att_shard_hash}, "
                f"re-derived {derived_hash})"
            )

    return PreflightAttestation(
        schema_version=ATTESTATION_SCHEMA_VERSION,
        format=ATTESTATION_FORMAT,
        trainer=expected_trainer,
        train_manifest_sha256=actual_manifest_sha,
        shard_hash=att_shard_hash,
        shard_payload_sha256=actual_payload_sha,
        shard_dir=canon_shard,
        head_commit=head_commit,
        gates=parsed_gates,
        overall=overall,
        attestation_sha256=recorded_digest,
    )
