"""Deterministic one-time migration for the six legacy unchained J-track ledgers.

Backfills ``protocol_metadata`` (migration provenance) and valid ``prev_row_hash`` SHA-256
chains across all 361 rows in the six J-track ledger files that were originally written
without hash chains, while preserving every original measurement key and value verbatim.

Pre-migration SHA-256 checksums and line counts are archived in
:data:`ARCHIVED_PRE_MIGRATION_PINS` and in ``docs/ledger-schema.md`` for audit traceability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import types
from collections.abc import Mapping
from pathlib import Path

MIGRATION_ID = "backfill-jtrack-chain-v1"

ARCHIVED_PRE_MIGRATION_PINS: Mapping[str, tuple[str, int]] = types.MappingProxyType(
    {
        "cuda-fla-attribution-quick-2026-11-19.jsonl": (
            "ef14f66c3f7bbb6e50257b31d1a0a7183d19b9fb0a38cb462333ecb6471132f6",
            10,
        ),
        "job-model-j2-2026-11-11.jsonl": (
            "e055f7d20c144805a36f80815976aedd8ad7c653a1d54a9a4b81f10260a409b7",
            2,
        ),
        "job-model-j3-2026-11-12.jsonl": (
            "71ad3220bbf834ceb76710ad6eb0e984488042f85c41b597cf7f2b9cca46876f",
            3,
        ),
        "job-model-j4-2026-11-13.jsonl": (
            "d1240e009bbc6dd998f96288e53f3eb1ca3c4120d3752ca4f2890089916c9f05",
            312,
        ),
        "job-model-j5-quick-2026-11-19.jsonl": (
            "146015493d070479cff908816849f7e9ecb4f3d6fbd67b3088562feaba1eab29",
            9,
        ),
        "job-model-lora-quick2-2026-11-19.jsonl": (
            "a8c7c99d12d3ce47209305841081e1a83e16f69eb15918bf6afbdc9c4c73983e",
            25,
        ),
    }
)


def migrate_file(path: Path) -> tuple[int, str]:
    """Deterministically migrate one unchained J-track ledger file in place.

    Returns ``(row_count, post_migration_sha256)``.
    """
    pin = ARCHIVED_PRE_MIGRATION_PINS.get(path.name)
    if pin is None:
        raise ValueError(f"{path.name} is not in ARCHIVED_PRE_MIGRATION_PINS")
    want_sha, want_lines = pin
    raw_bytes = path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != want_sha:
        raise ValueError(
            f"{path.name}: pre-migration sha256 mismatch: got {actual_sha}, expected {want_sha}"
        )

    raw_lines = [ln for ln in raw_bytes.split(b"\n") if ln.strip()]
    if len(raw_lines) != want_lines:
        raise ValueError(
            f"{path.name}: line count mismatch: got {len(raw_lines)}, expected {want_lines}"
        )

    out_lines: list[bytes] = []
    prev_hash: str | None = None
    for idx, line in enumerate(raw_lines, start=1):
        obj = json.loads(line.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError(f"{path.name} line {idx}: expected JSON object")
        if "prev_row_hash" in obj:
            raise ValueError(f"{path.name} line {idx}: already has prev_row_hash")
        if "protocol_metadata" in obj:
            raise ValueError(f"{path.name} line {idx}: already has protocol_metadata")

        migrated = dict(obj)
        migrated["protocol_metadata"] = {
            "migration": MIGRATION_ID,
            "original_file_sha256": want_sha,
            "original_line_index": idx,
            "original_line_sha256": hashlib.sha256(line).hexdigest(),
            "schema": "flat_job_row",
            "source_file": path.name,
            "track": "j-track",
        }
        migrated["prev_row_hash"] = prev_hash
        encoded = json.dumps(migrated, sort_keys=True, separators=(",", ":")).encode("utf-8")
        out_lines.append(encoded)
        prev_hash = hashlib.sha256(encoded).hexdigest()

    new_bytes = b"\n".join(out_lines) + b"\n"
    path.write_bytes(new_bytes)
    return len(out_lines), hashlib.sha256(new_bytes).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("ledger"), help="Ledger directory")
    args = parser.parse_args()

    total_rows = 0
    for name in sorted(ARCHIVED_PRE_MIGRATION_PINS):
        path = args.dir / name
        rows, new_sha = migrate_file(path)
        total_rows += rows
        print(f"migrated {name}: {rows} rows -> sha256 {new_sha}")
    print(f"total migrated: {total_rows} rows across {len(ARCHIVED_PRE_MIGRATION_PINS)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
