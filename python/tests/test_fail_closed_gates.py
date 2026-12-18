"""Fail-closed gates for training shard builds and unscanned shard headers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

import real_tokenizer_pipeline as pipeline  # noqa: E402

from qd_data.config import DataConfig  # noqa: E402
from qd_data.fingerprint import FINGERPRINT_VERSION, shard_code_fingerprint  # noqa: E402
from qd_data.render import PROMPT_FORMAT  # noqa: E402
from qd_train.artifacts import (  # noqa: E402
    ShardContractViolation,
    ShardHeader,
    assert_shard_trainable,
)


def _sample_header(*, unscanned: bool = False) -> ShardHeader:
    return ShardHeader(
        split="train",
        data_snapshot_hash="a" * 64,
        tokenizer_hash="b" * 64,
        remap_hash="c" * 64,
        vocab_size=128,
        n_sequences=4,
        total_tokens=64,
        max_seq_len=32,
        buckets=(32, 64),
        code_fingerprint=shard_code_fingerprint(),
        code_fingerprint_version=FINGERPRINT_VERSION,
        prompt_format=PROMPT_FORMAT,
        created_at="2026-10-19T00:00:00+00:00",
        unscanned=unscanned,
    )


def test_training_pipeline_refuses_missing_exclude_identity_keys(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--exclude-identity-keys is required"):
        pipeline.run(
            out=tmp_path,
            max_pairs=1,
            blank_line_runs=False,
            rev="HEAD",
            purpose="train",
            exclude_identity_keys=None,
        )


def test_training_pipeline_refuses_allow_unscanned_with_exclusions(tmp_path: Path) -> None:
    dummy = tmp_path / "exclusions.txt"
    dummy.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="--allow-unscanned cannot be combined"):
        pipeline.run(
            out=tmp_path,
            max_pairs=1,
            blank_line_runs=False,
            rev="HEAD",
            purpose="train",
            exclude_identity_keys=dummy,
            allow_unscanned=True,
        )


def test_unscanned_shard_header_is_hashed_and_refused_by_gates(tmp_path: Path) -> None:
    clean = _sample_header(unscanned=False)
    unscanned = _sample_header(unscanned=True)
    assert clean.shard_hash() != unscanned.shard_hash()
    raw = unscanned.to_json()
    assert raw["unscanned"] is True
    assert ShardHeader.from_json(raw) == unscanned

    # Stripping unscanned invalidates shard_hash.
    tampered = dict(raw)
    del tampered["unscanned"]
    with pytest.raises(ShardContractViolation, match="shard_hash"):
        ShardHeader.from_json(tampered)

    # Gate population check refuses unscanned headers.
    with pytest.raises(ShardContractViolation, match="unscanned=True"):
        unscanned.require_gate_population(where=str(tmp_path))

    # Training reader gate refuses unscanned headers unless allow_unscanned=True.
    shard_dir = tmp_path / "shards" / "train"
    shard_dir.mkdir(parents=True)
    with pytest.raises(ShardContractViolation, match="marked unscanned"):
        assert_shard_trainable(
            unscanned, config=DataConfig(), path=shard_dir, repo_root=tmp_path
        )

    # Diagnostic opt-in read-back succeeds when allow_unscanned=True.
    checks = assert_shard_trainable(
        unscanned,
        config=DataConfig(),
        path=shard_dir,
        repo_root=tmp_path,
        allow_unscanned=True,
    )
    assert checks["shard_split_trainable"].passed
