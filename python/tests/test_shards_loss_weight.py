"""Per-row ``loss_weight`` from the pool to the shard (ruling D4, 2026-12-04; lane P).

The pool row's ``weight`` reaches a shard as ``loss_weight.npy`` (int32 milli-units, one per
sequence) pinned by the header's ``loss_weight_sha256``. The encoding is lane C's, in Rust
(``qd_train::shards::encode_loss_weights``); ``crates/qd-train/tests/loss_weight_python.rs`` reads
the set this module's writer produces, so the two languages cannot drift apart unseen.

* an all-1.0 pool writes the shard it always wrote: no file, no pin, every other byte
  unchanged (``data/shards_all_one_golden.json`` was taken from the code before this change);
* mixed weights land per sequence (a row with two slots gives both sequences its weight), in the
  writer's order, and the pin is the sha256 of the file;
* a weight that would round, is out of range, is not a number, or rides on a non-train split is
  refused, never dropped.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_shards as ts

from qd_data.config import DataConfig
from qd_data.decisions import rewrite_typed_decision
from qd_data.licences import LicenceConfig
from qd_data.loaders import MalformedRowRefusal, parse_typed_decision
from qd_data.rows import LOSS_WEIGHT_KEY
from qd_train.artifacts import ShardContractViolation, ShardHeader
from qd_train.shards import LOSS_WEIGHT_NAME, ShardReader, encode_loss_weights


@pytest.fixture
def snapshot(tmp_path):
    return ts._snapshot(tmp_path)


GOLDEN = Path(__file__).resolve().parent / "data" / "shards_all_one_golden.json"
VOLATILE_HEADER_KEYS = ("created_at", "code_fingerprint", "shard_hash", "model_architecture")


def _digests(directory: Path) -> dict[str, str]:
    """The oracle-style per-file digests; the header without its run- and code-dependent keys."""
    out: dict[str, str] = {}
    for p in sorted(directory.iterdir()):
        raw = p.read_bytes()
        if p.name == "header.json":
            header = json.loads(raw)
            assert header["model_architecture"] == "hybrid_gdn"
            for key in VOLATILE_HEADER_KEYS:
                header.pop(key, None)
            raw = json.dumps(header, sort_keys=True).encode()
        out[p.name] = hashlib.sha256(raw).hexdigest()[:16]
    return out


def _weighted(rows, weights: dict[int, str]):
    """``rows`` with ``weights[i]`` as row i's loss-weight metadata."""
    return [
        dataclasses.replace(r, metadata={**r.metadata, LOSS_WEIGHT_KEY: weights[i]})
        if i in weights
        else r
        for i, r in enumerate(rows)
    ]


def _write_train(snapshot, out: Path, rows) -> ShardHeader:
    return ts._write(snapshot, "train", out, rows=rows)


def test_an_all_one_pool_writes_the_shard_it_always_wrote(snapshot, tmp_path):
    out = tmp_path / "plain"
    _write_train(snapshot, out, list(snapshot.rows["train"]))
    assert LOSS_WEIGHT_NAME not in {p.name for p in out.iterdir()}
    assert "loss_weight_sha256" not in json.loads((out / "header.json").read_text())
    assert _digests(out) == json.loads(GOLDEN.read_text())


def test_explicit_unit_weights_are_the_same_shard(snapshot, tmp_path):
    rows = list(snapshot.rows["train"])
    out = tmp_path / "ones"
    _write_train(snapshot, out, _weighted(rows, {i: "1.0" for i in range(len(rows))}))
    assert _digests(out) == json.loads(GOLDEN.read_text())


def test_mixed_weights_are_written_per_sequence_and_pinned(snapshot, tmp_path):
    rows = list(snapshot.rows["train"])
    cycle = ["0.5", "1.0", "2.0", "0.25", "1.5"]
    by_row = {r.row_id: cycle[i % 5] for i, r in enumerate(rows)}
    out = tmp_path / "mixed"
    header = _write_train(snapshot, out, _weighted(rows, dict(enumerate(by_row.values()))))
    raw = (out / LOSS_WEIGHT_NAME).read_bytes()
    assert header.loss_weight_sha256 == hashlib.sha256(raw).hexdigest()
    index = json.loads((out / "sequence_index.json").read_text())
    expected = [float(by_row[s["row_id"]]) for s in index["sequences"]]
    assert len(set(expected)) > 1
    # The same bytes lane C's Rust encoder makes for these weights.
    encoded, digest = encode_loss_weights(expected)
    assert (encoded, digest) == (raw, header.loss_weight_sha256)
    milli = np.load(out / LOSS_WEIGHT_NAME)
    assert milli.dtype == np.dtype("<i4")
    assert milli.tolist() == [round(w * 1000) for w in expected]
    # The header on disk verifies, pin included, and the pin cannot be edited out or swapped.
    on_disk = json.loads((out / "header.json").read_text())
    assert on_disk["loss_weight_sha256"] == header.loss_weight_sha256
    assert ShardHeader.from_json(on_disk).loss_weight_sha256 == header.loss_weight_sha256
    for edited in ({**on_disk, "loss_weight_sha256": "0" * 64},
                   {k: v for k, v in on_disk.items() if k != "loss_weight_sha256"}):
        with pytest.raises(ShardContractViolation):
            ShardHeader.from_json(edited)


@pytest.mark.parametrize(
    "bad", ["0", "0.0", "-1.0", "64.001", "65", "0.0005", "0.3333", "nan", "inf", "abc", ""]
)
def test_a_weight_that_would_round_or_is_out_of_range_is_refused(snapshot, tmp_path, bad):
    rows = list(snapshot.rows["train"])
    with pytest.raises((ShardContractViolation, ValueError), match="loss"):
        _write_train(snapshot, tmp_path / "bad", _weighted(rows, {0: bad}))
    assert not (tmp_path / "bad" / "header.json").exists()


def test_the_edges_of_the_range_are_accepted(snapshot, tmp_path):
    rows = list(snapshot.rows["train"])
    out = tmp_path / "edges"
    _write_train(snapshot, out, _weighted(rows, {0: "0.001", 1: "64.0"}))
    milli = np.load(out / LOSS_WEIGHT_NAME)
    assert milli.min() == 1 and milli.max() == 64000


def test_a_non_unit_weight_on_a_val_set_is_refused_not_dropped(snapshot, tmp_path):
    rows = list(snapshot.rows["val"])
    with pytest.raises(ShardContractViolation, match="loss"):
        ts._write(snapshot, "val", tmp_path / "val", rows=_weighted(rows, {0: "0.5"}))


def test_the_python_reader_refuses_a_weighted_set_it_cannot_apply(snapshot, tmp_path):
    rows = list(snapshot.rows["train"])
    out = tmp_path / "mixed"
    _write_train(snapshot, out, _weighted(rows, {0: "0.5"}))
    with pytest.raises(ShardContractViolation, match="loss weight"):
        ShardReader(out, manifest=snapshot.paths["train"], config=snapshot.config,
                    repo_root=snapshot.root)


def _pool_line(**extra):
    base = {
        "id": "f:0", "source_id": "lappi/synth-career", "family_id": "career.jd_work_mode",
        "stratum": "career.jd_work_mode/remote", "split": "train", "group_key": "g",
        "licence": "synthetic-by-rule", "context": "c", "slot_name": "work_mode",
        "options": ["remote", "onsite"], "gold_option": "remote", "gold_noul": False,
        "label_basis": "by_construction",
    }
    return {**base, **extra}


def test_a_pool_rows_weight_reaches_the_data_row_only_when_it_is_not_one():
    # #47: a synthetic-by-rule row is admitted only by an explicit human opt-in; this pool's
    # one source is opted in, and nothing else is.
    config = DataConfig(licence=LicenceConfig(
        admitted_sources_by_human={"lappi/synth-career": "loss-weight fixture opt-in"}
    ))

    def row(**extra):
        raw = parse_typed_decision(_pool_line(**extra), where="t")
        return rewrite_typed_decision(raw, family_id=raw.family_id, index=0, config=config)

    assert parse_typed_decision(_pool_line(), where="t").weight == 1.0
    assert LOSS_WEIGHT_KEY not in row().metadata
    assert LOSS_WEIGHT_KEY not in row(weight=1.0).metadata
    assert float(row(weight=0.5).metadata[LOSS_WEIGHT_KEY]) == 0.5
    # A weight is part of what the row says, so it is not in the content hash: the same example
    # at another weight is the same example.
    from qd_data.rows import row_content_hash

    assert row_content_hash(row()) == row_content_hash(row(weight=0.5))


@pytest.mark.parametrize("bad", [0, 0.0, -1.0, 65.0, True, "0.5", None, float("nan")])
def test_a_pool_row_with_a_malformed_weight_is_refused(bad):
    with pytest.raises(MalformedRowRefusal):
        parse_typed_decision(_pool_line(weight=bad), where="t")
