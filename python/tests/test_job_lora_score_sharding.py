"""Tests for tools/job_lora_score.py extended wall-clock cap and sharded scoring."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import job_lora_score as scorer  # noqa: E402


def test_max_cap_exceeds_7200s_for_test_time() -> None:
    # #50 raised the cap to 24h (test_time runs to completion); #49 asked for at least 12h.
    assert scorer.MAX_CAP_S >= 12 * 3600.0
    assert scorer.MAX_CAP_S > 7200.0
    args = scorer.parse_args(
        [
            "--registration",
            "reg.json",
            "--rows-dir",
            "heldout/rows",
            "--base",
            "base",
            "--adapter",
            "adapter.safetensors",
            "--adapter-sha256",
            "0" * 64,
            "--seed",
            "0",
            "--out",
            "heldout/out",
            "--wall-clock-cap-s",
            "28800",
            "--shard-index",
            "1",
            "--shard-count",
            "4",
        ]
    )
    assert args.wall_clock_cap_s == 28800.0
    assert args.shard_index == 1
    assert args.shard_count == 4


def test_select_shard_rows_partitions_contiguously() -> None:
    rows = tuple(
        scorer.EvalRow(i=i, slot="career.jd_role_fit", ids=(1, 2), k=4, letters=(10, 11, 12, 13))
        for i in range(10)
    )
    shards = [scorer.select_shard_rows(rows, idx, 3) for idx in range(3)]
    assert [len(s) for s in shards] == [4, 3, 3]
    reconstructed = [r for s in shards for r in s]
    assert reconstructed == list(rows)

    with pytest.raises(scorer.ScoreRefusal):
        scorer.select_shard_rows(rows, 3, 3)
    with pytest.raises(scorer.ScoreRefusal):
        scorer.select_shard_rows(rows, 0, 0)


def test_merge_shard_outputs_lossless_and_enforces_heldout(tmp_path: Path) -> None:
    heldout = tmp_path / "heldout"
    s0 = heldout / "shard0"
    s1 = heldout / "shard1"
    merged = heldout / "merged"
    for d in (s0, s1):
        d.mkdir(parents=True, exist_ok=True)

    a0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="<f4")
    a1 = np.array([[7.0, 8.0, 9.0]], dtype="<f4")
    a0.tofile(s0 / "logits.f32")
    a1.tofile(s1 / "logits.f32")
    base_idx = {
        "format": scorer.LOGITS_FORMAT,
        "kmax": 3,
        "rows_manifest_sha256": "a" * 64,
        "adapter_sha256": "b" * 64,
        "seed": 0,
        "dtype": "bf16",
        "device": "mps",
    }
    (s0 / "index.json").write_text(
        json.dumps(
            {
                **base_idx,
                "n": 2,
                "k": [3, 3],
                "slots": ["career.jd_role_fit", "career.jd_role_fit"],
                "ordinals": [0, 1],
                "forward_wall_s": 100.0,
            }
        ),
        encoding="utf-8",
    )
    (s1 / "index.json").write_text(
        json.dumps(
            {
                **base_idx,
                "n": 1,
                "k": [3],
                "slots": ["career.jd_role_fit"],
                "ordinals": [2],
                "forward_wall_s": 50.0,
            }
        ),
        encoding="utf-8",
    )
    for d in (s0, s1):
        (d / "env.json").write_text(json.dumps({"device": "mps"}), encoding="utf-8")

    # Non-heldout output path must be refused.
    with pytest.raises(scorer.ScoreRefusal, match="held-out"):
        scorer.merge_shard_outputs([s0, s1], tmp_path / "train" / "merged")

    res = scorer.merge_shard_outputs([s0, s1], merged)
    assert res["n"] == 3
    assert res["merged_shards"] == 2
    assert res["forward_wall_s"] == pytest.approx(150.0)
    got = np.fromfile(merged / "logits.f32", dtype="<f4").reshape(3, 3)
    np.testing.assert_array_equal(got, np.concatenate([a0, a1], axis=0))