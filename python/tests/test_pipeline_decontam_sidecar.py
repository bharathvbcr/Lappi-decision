"""End-to-end verification of the pipeline exclusion requirement, shard decontamination sidecar,
and the Rust ``qd-train-data`` preflight gate."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

import real_tokenizer_pipeline as pipeline  # noqa: E402

from qd_train.exclusions import (  # noqa: E402
    ATTESTATION_NAME,
    ATTESTATION_VERSION,
    EXCLUSIONS_NAME,
    Exclusions,
)
from qd_train.tristate import Ran  # noqa: E402


def _make_exclusions(tmp_path: Path, keys: list[str]) -> Exclusions:
    tmp_path.mkdir(parents=True, exist_ok=True)
    raw = "".join(f"{k}\n" for k in keys).encode("utf-8")
    excl_path = tmp_path / EXCLUSIONS_NAME
    excl_path.write_bytes(raw)
    att = {
        "version": ATTESTATION_VERSION,
        "tool": "qd-prep containment",
        "n": 8,
        "code_k": 3,
        "threshold": 0.5,
        "exact_short": {
            "rule": (
                "exact-short-v2: code-aware normalised whole + embedded line + code k-gram match"
            ),
        },
        "exclusions_sha256": hashlib.sha256(raw).hexdigest(),
        "n_exclusions": len(keys),
        "clean": True,
        "remaining_hits": {"val": 0, "heldout": 0},
        "excluded_from": "train",
        "corpus": {"rev": "test"},
    }
    (tmp_path / ATTESTATION_NAME).write_text(json.dumps(att), encoding="utf-8")
    return Exclusions(
        path=excl_path,
        keys=frozenset(keys),
        sha256=hashlib.sha256(raw).hexdigest(),
        attestation=att,
    )


def _fake_row(row_id: str, text: str) -> object:
    # Minimal DataRow-like object whose request is intentionally unrenderable so
    # _example_text_for_sidecar falls back cleanly to dedupe_text.
    return SimpleNamespace(
        row_id=row_id,
        source_id="x/y",
        family_id="code.bugfix",
        request=None,
        dedupe_text=text,
    )


def test_training_build_refuses_missing_exclusion_bundle() -> None:
    with pytest.raises(SystemExit, match="--exclude-identity-keys"):
        pipeline.require_exclusion_bundle(
            exclude_identity_keys=None,
            purpose="train",
            report_only_slice=None,
            v6_data_rules=True,
        )

    # Non-training or report-only or legacy-v5 builds are not blocked here.
    pipeline.require_exclusion_bundle(
        exclude_identity_keys=None,
        purpose="smoke",
        report_only_slice=None,
        v6_data_rules=True,
    )
    pipeline.require_exclusion_bundle(
        exclude_identity_keys=None,
        purpose="train",
        report_only_slice=Path("slice.json"),
        v6_data_rules=True,
    )
    pipeline.require_exclusion_bundle(
        exclude_identity_keys=None,
        purpose="train",
        report_only_slice=None,
        v6_data_rules=False,
    )


def test_sidecar_written_by_pipeline_passes_and_fails_closed_in_qd_train_data(
    tmp_path: Path,
) -> None:
    qd_train_data = REPO / "target" / "release" / "qd-train-data"
    if not qd_train_data.is_file():
        pytest.skip("target/release/qd-train-data not built")

    shard_dir = tmp_path / "shards" / "train"
    shard_dir.mkdir(parents=True)
    pool_dir = tmp_path / "data" / "pool"
    pool_dir.mkdir(parents=True)

    snapshot_hash = "snap-e2e-001"
    (shard_dir / "header.json").write_text(
        json.dumps({"data_snapshot_hash": snapshot_hash}),
        encoding="utf-8",
    )
    (pool_dir / "train.json").write_text(
        json.dumps(
            {
                "data_snapshot_hash": snapshot_hash,
                "n_rows": 1,
                "entries": [
                    {
                        "row_id": "pool:1",
                        "source_id": "x/y",
                        "family_id": "code.bugfix",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    targets_path = tmp_path / "targets.jsonl"
    targets_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "t-long",
                        "text": "the quick brown fox jumps over the lazy dog in the quiet forest",
                    }
                ),
                json.dumps({"id": "t-op", "text": "return x <= y"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    exclusions = _make_exclusions(tmp_path / "excl_clean", ["excluded-key-1"])
    split_report = SimpleNamespace(
        task_holdout_content_disjoint=Ran(passed=True, value=0, n=1, n_total=1),
    )

    clean_rows = [
        _fake_row(
            "pool:1",
            "def validate(a, b, x, y):\n    if a == b:\n        return x < y\n    return False",
        ),
    ]
    sidecar_path = pipeline.write_decontam_sidecar(
        shard_dir,
        data_snapshot_hash=snapshot_hash,
        shard_hash="shard-hash-1",
        exclusions=exclusions,
        train_rows=clean_rows,  # type: ignore[arg-type]
        split_report=split_report,  # type: ignore[arg-type]
        excluded_rows=1,
    )
    assert sidecar_path.is_file()
    assert (shard_dir / pipeline.SHARD_EXAMPLES_NAME).is_file()

    # 1. Clean shard directory with sidecar passes qd-train-data automatically without --examples.
    res_ok = subprocess.run(
        [
            str(qd_train_data),
            "--train",
            str(shard_dir),
            "--target",
            f"bench={targets_path}",
            "--threads",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr

    # 2. Embedded short operator patch inside a longer training file fails closed.
    dirty_rows = [
        _fake_row(
            "pool:1",
            "def validate(a, b, x, y):\n"
            "    # embedded patch\n"
            "    if a != b:\n"
            "        return x <= y\n"
            "    return False",
        ),
    ]
    pipeline.write_decontam_sidecar(
        shard_dir,
        data_snapshot_hash=snapshot_hash,
        shard_hash="shard-hash-2",
        exclusions=exclusions,
        train_rows=dirty_rows,  # type: ignore[arg-type]
        split_report=split_report,  # type: ignore[arg-type]
        excluded_rows=1,
    )
    res_dirty = subprocess.run(
        [
            str(qd_train_data),
            "--train",
            str(shard_dir),
            "--target",
            f"bench={targets_path}",
            "--threads",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_dirty.returncode == 1, res_dirty.stdout + res_dirty.stderr

    # 3. Missing sidecar fails closed.
    sidecar_path.unlink()
    res_missing = subprocess.run(
        [
            str(qd_train_data),
            "--train",
            str(shard_dir),
            "--target",
            f"bench={targets_path}",
            "--threads",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing.returncode == 1, res_missing.stdout + res_missing.stderr
