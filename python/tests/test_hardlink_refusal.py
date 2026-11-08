"""Rule 3 and hardlinks (card ft-c5ea3e71, item 8; Fable's ruling, option c).

A hardlink into held-out data is a second name no path layer sees, but it is the same inode. The
door builds the ``(st_dev, st_ino)`` set of every file under the held-out roots and refuses a
training member in it; it refuses outright a held-out file that itself has ``st_nlink > 1``. A
training member with ``st_nlink > 1`` that shares no inode with held-out data (a pool twin pair)
is ADMITTED and counted, not refused. Nothing is relinked.

Rust mirror: ``crates/qd-train/tests/hardlink_refusal.rs``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from test_shards import snapshot  # noqa: F401 - fixture
from test_shards import train_shards as _built_shards  # noqa: F401 - fixture

from qd_data.errors import HeldOutViolation
from qd_train import data_access
from qd_train.data_access import (
    assert_path_not_held_out,
    check_training_path,
    held_out_check_report,
    held_out_identities,
    open_training_data,
)
from qd_train.shards import TOKENS_NAME, ShardReader, assert_shard_files_trainable
from qd_train.tristate import Ran


@pytest.fixture
def train_shards(_built_shards):  # noqa: F811 - the aliased fixture is requested by name
    return _built_shards


def _held_out_file(snap, name: str = "secret.jsonl") -> Path:
    held = snap.root / "data" / "heldout" / name
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_bytes(b'{"held":"out"}\n')
    return held


def _pool_file(snap, name: str = "rows.jsonl") -> Path:
    pool = snap.root / "data" / "pool" / name
    pool.parent.mkdir(parents=True, exist_ok=True)
    pool.write_bytes(b'{"a":1}\n')
    return pool


def test_control_single_name_files_are_admitted_and_count_one(train_shards) -> None:
    snap, out, _ = train_shards
    ShardReader(out, config=snap.config, repo_root=snap.root)
    pool = _pool_file(snap)
    assert check_training_path(pool, config=snap.config, repo_root=snap.root) == 1


def test_a_training_path_hardlinked_to_a_held_out_file_is_refused(train_shards) -> None:
    snap, _out, _ = train_shards
    held = _held_out_file(snap)
    pool = snap.root / "data" / "pool" / "stolen.jsonl"
    os.link(held, pool)
    with pytest.raises(HeldOutViolation) as err:
        assert_path_not_held_out(pool, config=snap.config, repo_root=snap.root)
    assert "held-out data" in str(err.value)
    assert str(pool) in str(err.value)


def test_a_symlink_to_a_file_hardlinked_to_held_out_data_is_refused(train_shards, tmp_path) -> None:
    snap, _out, _ = train_shards
    held = _held_out_file(snap)
    twin = tmp_path / "elsewhere" / "twin.jsonl"
    twin.parent.mkdir()
    os.link(held, twin)
    link = snap.root / "data" / "pool" / "rows.jsonl"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(twin)
    with pytest.raises(HeldOutViolation, match="held-out data"):
        assert_path_not_held_out(link, config=snap.config, repo_root=snap.root)


def test_a_shard_member_hardlinked_to_held_out_data_is_refused_by_the_sweep(train_shards) -> None:
    snap, out, _ = train_shards
    held = _held_out_file(snap, TOKENS_NAME)
    held.write_bytes((out / TOKENS_NAME).read_bytes())
    (out / TOKENS_NAME).unlink()
    os.link(held, out / TOKENS_NAME)
    with pytest.raises(HeldOutViolation, match="held-out data"):
        assert_shard_files_trainable(out, config=snap.config, repo_root=snap.root)
    with pytest.raises(HeldOutViolation, match="held-out data"):
        ShardReader(out, config=snap.config, repo_root=snap.root)


def test_a_training_side_twin_pair_is_admitted_and_counted(train_shards) -> None:
    snap, _out, _ = train_shards
    a = _pool_file(snap, "convert-a.jsonl")
    b = snap.root / "data" / "pool-runner" / "convert-a.jsonl"
    b.parent.mkdir(parents=True)
    os.link(a, b)
    assert check_training_path(a, config=snap.config, repo_root=snap.root) == 2
    assert_path_not_held_out(b, config=snap.config, repo_root=snap.root)  # no raise
    report = held_out_check_report([a, b], config=snap.config, repo_root=snap.root)
    assert isinstance(report, Ran) and report.passed
    assert "2 of 2 path(s) have st_nlink > 1" in report.detail
    assert "admitted, counted" in report.detail


def test_a_manifest_that_is_one_of_a_twin_pair_is_admitted_and_the_check_says_so(
    train_shards, tmp_path
) -> None:
    snap, _out, _ = train_shards
    manifest = snap.paths["train"]
    os.link(manifest, snap.root / "data" / "pool" / "train-twin.json")
    data = open_training_data(manifest, config=snap.config, repo_root=snap.root)
    detail = data.checks["path_not_held_out"].detail
    assert "st_nlink = 2" in detail and "admitted, counted" in detail


def test_a_held_out_file_with_two_names_is_refused_whenever_a_linked_member_is_checked(
    train_shards,
) -> None:
    snap, _out, _ = train_shards
    held = _held_out_file(snap)
    os.link(held, snap.root / "data" / "heldout" / "second-name.jsonl")  # nlink 2, both held out
    a = _pool_file(snap, "pair-a.jsonl")
    os.link(a, snap.root / "data" / "pool" / "pair-b.jsonl")  # an unrelated training twin pair
    with pytest.raises(HeldOutViolation, match="held-out files with one name"):
        assert_path_not_held_out(a, config=snap.config, repo_root=snap.root)
    with pytest.raises(HeldOutViolation, match="st_nlink = 2"):
        held_out_identities(config=snap.config, repo_root=snap.root)


def test_a_directory_member_is_not_a_hardlink_question(train_shards) -> None:
    snap, out, _ = train_shards
    (out / "subdir" / "inner").mkdir(parents=True)
    assert (out / "subdir").stat().st_nlink > 1
    assert_shard_files_trainable(out, config=snap.config, repo_root=snap.root)


def test_a_held_out_walk_that_cannot_finish_is_refused_not_passed(
    train_shards, monkeypatch
) -> None:
    snap, _out, _ = train_shards
    _held_out_file(snap, "one.jsonl")
    _held_out_file(snap, "two.jsonl")
    monkeypatch.setattr(data_access, "MAX_HELD_OUT_WALK_FILES", 1)
    with pytest.raises(HeldOutViolation, match="held-out files to list"):
        held_out_identities(config=snap.config, repo_root=snap.root)


def test_no_held_out_root_on_disk_means_an_empty_set(tmp_path) -> None:
    from qd_data.config import DataConfig

    config = DataConfig.legacy_v5()
    assert held_out_identities(config=config, repo_root=tmp_path) == frozenset()
