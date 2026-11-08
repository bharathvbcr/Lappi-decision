"""Rule 3 and hardlinks: a training member with ``st_nlink > 1`` is refused.

Fable's ruling on the held-out residual (card ft-c5ea3e71, item 8): a hardlink into held-out data
is invisible to every path-based door and to the (dev, ino) identity check, because the second
name is an ordinary path in a training directory. The policy is to refuse a training member whose
link count is above one, never to relink or delete it. The check runs on the OPENED descriptor
where there is one (a link made after the sweep and before the open is seen), and on the path
where there is not (the sweep).

Rust mirrors: ``crates/qd-prep/src/heldout.rs`` and ``crates/qd-train/tests/hardlink_refusal.rs``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from test_shards import snapshot  # noqa: F401 - fixture
from test_shards import train_shards as _built_shards  # noqa: F401 - fixture

from qd_data.caller_records import assert_no_caller_records
from qd_data.errors import HeldOutViolation
from qd_train.data_access import open_training_data
from qd_train.shards import (
    OFFSETS_NAME,
    TOKENS_NAME,
    ShardReader,
    assert_shard_files_trainable,
    open_shard_member,
)


@pytest.fixture
def train_shards(_built_shards):  # noqa: F811 - the aliased fixture is requested by name
    return _built_shards


def _held_out_file(tmp_path: Path, body: bytes = b'{"a":1}\n') -> Path:
    held = tmp_path / "heldout" / "secret.jsonl"
    held.parent.mkdir(parents=True)
    held.write_bytes(body)
    return held


def test_control_single_link_files_are_admitted(train_shards, tmp_path) -> None:
    snap, out, _ = train_shards
    ShardReader(out, config=snap.config, repo_root=snap.root)
    pool = tmp_path / "pool" / "rows.jsonl"
    pool.parent.mkdir()
    pool.write_bytes(b'{"a":1}\n')
    assert_no_caller_records(pool)


def test_a_pool_file_hardlinked_to_held_out_data_is_refused(tmp_path) -> None:
    held = _held_out_file(tmp_path)
    pool = tmp_path / "pool" / "rows.jsonl"
    pool.parent.mkdir()
    os.link(held, pool)
    with pytest.raises(HeldOutViolation) as err:
        assert_no_caller_records(pool)
    assert "st_nlink" in str(err.value)
    assert str(pool) in str(err.value)


def test_a_symlink_to_a_hardlinked_file_is_refused(tmp_path) -> None:
    held = _held_out_file(tmp_path)
    twin = tmp_path / "twin.jsonl"
    os.link(held, twin)
    link = tmp_path / "pool" / "rows.jsonl"
    link.parent.mkdir()
    link.symlink_to(twin)
    with pytest.raises(HeldOutViolation, match="st_nlink"):
        assert_no_caller_records(link)


@pytest.mark.parametrize("name", [TOKENS_NAME, OFFSETS_NAME])
def test_a_shard_member_hardlinked_to_held_out_data_is_refused_by_the_sweep(
    train_shards, tmp_path, name
) -> None:
    snap, out, _ = train_shards
    held = tmp_path / "heldout" / name
    held.parent.mkdir()
    held.write_bytes((out / name).read_bytes())
    (out / name).unlink()
    os.link(held, out / name)
    with pytest.raises(HeldOutViolation, match="st_nlink"):
        assert_shard_files_trainable(out, config=snap.config, repo_root=snap.root)
    with pytest.raises(HeldOutViolation, match="st_nlink"):
        ShardReader(out, config=snap.config, repo_root=snap.root)


def test_a_link_made_after_the_sweep_and_before_the_open_is_refused_on_the_descriptor(
    train_shards, tmp_path
) -> None:
    snap, out, _ = train_shards
    identities = assert_shard_files_trainable(out, config=snap.config, repo_root=snap.root)
    # The sweep saw one name. A second name appears before the open: same (dev, ino), so the
    # identity check alone passes it; only the link count on the opened descriptor shows it.
    os.link(out / TOKENS_NAME, tmp_path / "second-name")
    with pytest.raises(HeldOutViolation, match="st_nlink"):
        open_shard_member(out / TOKENS_NAME, identities)


def test_a_directory_member_is_not_refused_for_its_link_count(train_shards) -> None:
    snap, out, _ = train_shards
    (out / "subdir").mkdir()
    (out / "subdir" / "inner").mkdir()  # a directory with a subdirectory has nlink > 2
    assert (out / "subdir").stat().st_nlink > 1
    assert_shard_files_trainable(out, config=snap.config, repo_root=snap.root)


def test_a_manifest_hardlinked_elsewhere_is_refused_by_open_training_data(
    train_shards, tmp_path
) -> None:
    snap, _out, _ = train_shards
    manifest = snap.paths["train"]
    open_training_data(manifest, config=snap.config, repo_root=snap.root)  # control: one name
    os.link(manifest, tmp_path / "second-name.json")
    with pytest.raises(HeldOutViolation, match="st_nlink"):
        open_training_data(manifest, config=snap.config, repo_root=snap.root)
