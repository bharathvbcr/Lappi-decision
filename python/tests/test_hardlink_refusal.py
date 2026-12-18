"""Rule 3 and hardlinks (card ft-c5ea3e71, item 8; Fable's ruling 1, reduced by construction).

A training path that is another name for a held-out file raises that file's link count to at
least two, so the door's guard is: walk the configured held-out roots (only when a training member
has ``st_nlink > 1``) and refuse if any held-out file has more than one name. There is no separate
inode-membership test; it could never fire first. A training twin pair with no held-out link is
ADMITTED and counted. A held-out root that cannot be examined (anything but "absent") is refused,
never read as absent; an absent root is admitted and reported. Nothing is relinked.

Rust mirror: ``crates/qd-train/tests/hardlink_refusal.rs`` and ``hardlink_door.rs``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from test_shards import snapshot  # noqa: F401 - fixture
from test_shards import train_shards as _built_shards  # noqa: F401 - fixture

from qd_data.config import DataConfig
from qd_data.errors import HeldOutViolation
from qd_train import data_access
from qd_train.data_access import (
    assert_path_not_held_out,
    check_held_out_links,
    check_training_path,
    held_out_check_report,
    open_training_data,
)
from qd_train.pool_rule import this_host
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
    ShardReader(out, manifest=snap.paths["train"], config=snap.config, repo_root=snap.root)
    pool = _pool_file(snap)
    assert check_training_path(pool, config=snap.config, repo_root=snap.root).count == 1


def test_a_training_path_hardlinked_to_a_held_out_file_is_refused(train_shards) -> None:
    snap, _out, _ = train_shards
    held = _held_out_file(snap)
    pool = snap.root / "data" / "pool" / "stolen.jsonl"
    os.link(held, pool)
    with pytest.raises(HeldOutViolation) as err:
        assert_path_not_held_out(pool, config=snap.config, repo_root=snap.root)
    assert "st_nlink = 2" in str(err.value)
    assert str(held) in str(err.value)


def test_a_symlink_to_a_file_hardlinked_to_held_out_data_is_refused(train_shards, tmp_path) -> None:
    snap, _out, _ = train_shards
    held = _held_out_file(snap)
    twin = tmp_path / "elsewhere" / "twin.jsonl"
    twin.parent.mkdir()
    os.link(held, twin)
    link = snap.root / "data" / "pool" / "rows.jsonl"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(twin)
    with pytest.raises(HeldOutViolation, match="st_nlink = 2"):
        assert_path_not_held_out(link, config=snap.config, repo_root=snap.root)


def test_a_shard_member_hardlinked_to_held_out_data_is_refused_by_the_sweep(train_shards) -> None:
    snap, out, _ = train_shards
    held = _held_out_file(snap, TOKENS_NAME)
    held.write_bytes((out / TOKENS_NAME).read_bytes())
    (out / TOKENS_NAME).unlink()
    os.link(held, out / TOKENS_NAME)
    with pytest.raises(HeldOutViolation, match="st_nlink = 2"):
        assert_shard_files_trainable(out, config=snap.config, repo_root=snap.root)
    with pytest.raises(HeldOutViolation, match="st_nlink = 2"):
        ShardReader(out, manifest=snap.paths["train"], config=snap.config, repo_root=snap.root)


def test_a_training_side_twin_pair_is_admitted_and_counted(train_shards) -> None:
    snap, _out, _ = train_shards
    a = _pool_file(snap, "convert-a.jsonl")
    b = snap.root / "data" / "pool-runner" / "convert-a.jsonl"
    b.parent.mkdir(parents=True)
    os.link(a, b)
    assert check_training_path(a, config=snap.config, repo_root=snap.root).count == 2
    assert_path_not_held_out(b, config=snap.config, repo_root=snap.root)  # no raise
    report = held_out_check_report([a, b], config=snap.config, repo_root=snap.root)
    assert isinstance(report, Ran) and report.passed
    assert "2 of 2 path(s) have st_nlink > 1" in report.detail
    assert "admitted, counted" in report.detail


def test_a_manifest_that_is_one_of_a_twin_pair_is_admitted_and_the_check_says_so(
    train_shards,
) -> None:
    snap, _out, _ = train_shards
    manifest = snap.paths["train"]
    os.link(manifest, snap.root / "data" / "pool" / "train-twin.json")
    data = open_training_data(
        manifest, config=snap.config, repo_root=snap.root, run_target=this_host()
    )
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
        check_held_out_links(config=snap.config, repo_root=snap.root)


def test_an_absent_held_out_root_is_admitted_and_reported_never_silent(tmp_path) -> None:
    config = DataConfig.legacy_v5()
    absent = check_held_out_links(config=config, repo_root=tmp_path)
    assert absent and all(not p.exists() for p in absent)
    a = tmp_path / "pool" / "a.jsonl"
    a.parent.mkdir()
    a.write_bytes(b"{}\n")
    os.link(a, tmp_path / "pool" / "b.jsonl")
    report = held_out_check_report([a], config=config, repo_root=tmp_path)
    assert isinstance(report, Ran) and report.passed
    assert f"held-out root absent: {absent[0]}" in report.detail


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_a_held_out_root_that_cannot_be_examined_is_refused_not_read_as_absent(tmp_path) -> None:
    """The adversary's case [9]: the held-out root's parent has mode 000, so stat raises EACCES.
    The walk used ``is_dir()`` (False on EACCES, so "absent") and admitted a hardlinked member."""
    config = DataConfig.legacy_v5()
    locked = tmp_path / "locked"
    held = locked / "data" / "heldout" / "secret.jsonl"
    held.parent.mkdir(parents=True)
    held.write_bytes(b"{}\n")
    pool = tmp_path / "pool" / "stolen.jsonl"
    pool.parent.mkdir()
    os.link(held, pool)
    locked.chmod(0)
    try:
        with pytest.raises(HeldOutViolation, match="cannot be examined"):
            assert_path_not_held_out(pool, config=config, repo_root=locked)
    finally:
        locked.chmod(0o755)


def test_n_twins_in_one_check_trigger_one_held_out_walk(train_shards, monkeypatch) -> None:
    """The adversary's cost finding: every multiply-linked member re-walked the held-out tree
    (0.6 s per member on 200,000 files). One scan per report / sweep runs it once."""
    snap, _out, _ = train_shards
    walks: list[int] = []
    real = data_access.check_held_out_links

    def counting(**kwargs):
        walks.append(1)
        return real(**kwargs)

    monkeypatch.setattr(data_access, "check_held_out_links", counting)
    twins = []
    for i in range(5):
        a = _pool_file(snap, f"t{i}-a.jsonl")
        os.link(a, snap.root / "data" / "pool" / f"t{i}-b.jsonl")
        twins.append(a)
    report = held_out_check_report(twins, config=snap.config, repo_root=snap.root)
    assert isinstance(report, Ran) and report.passed
    assert "5 of 5 path(s) have st_nlink > 1" in report.detail
    assert len(walks) == 1
    scan = data_access.HeldOutLinkScan(config=snap.config, repo_root=snap.root)
    for a in twins:
        assert_path_not_held_out(a, config=snap.config, repo_root=snap.root, scan=scan)
    assert scan.walks == 1
