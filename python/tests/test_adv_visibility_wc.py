"""Adversarial attack tests on lane wC's adapter_visibility writer (python side)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from data_fixtures import small_corpus

from qd_data.config import DataConfig
from qd_data.dedupe import dedupe
from qd_data.manifest import Manifest, build_manifests
from qd_data.mixture import build_mixture
from qd_data.split import split


def _build(**kw: object) -> dict[str, Manifest]:
    config = DataConfig.legacy_v5()
    mixture = build_mixture(small_corpus(24), config=config)
    report = dedupe(list(mixture.rows), config=config)
    sr = split(report, config=config)
    return build_manifests(
        config=config, mixture=mixture, dedupe_report=report, split_report=sr,
        provenance={"built_at_utc": "2026-11-08T00:00:00+00:00"}, **kw,  # type: ignore[arg-type]
    )


BAD = ["Private", " private", "private\n", "PRIVATE", "рrivate", "privatе", "", "true",
       True, False, 1, ["private"], {"v": "private"}, "private​", "public ", "Public"]


@pytest.mark.parametrize("bad", BAD, ids=repr)
def test_writer_refuses(bad: object) -> None:
    with pytest.raises(ValueError):
        _build(adapter_visibility=bad)


@pytest.mark.parametrize("bad", BAD, ids=repr)
def test_reader_refuses(tmp_path: Path, bad: object) -> None:
    p = tmp_path / "t.json"
    _build(adapter_visibility="public")["train"].write(p, allow_not_run=True)
    raw = json.loads(p.read_text())
    raw["adapter_visibility"] = bad
    p.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        Manifest.read(p)


def test_null_reads_public(tmp_path: Path) -> None:
    p = tmp_path / "t.json"
    _build()["train"].write(p, allow_not_run=True)
    raw = json.loads(p.read_text())
    raw["adapter_visibility"] = None
    p.write_text(json.dumps(raw))
    assert Manifest.read(p).adapter_visibility == "public"


def test_duplicate_key_python_last_wins(tmp_path: Path) -> None:
    p = tmp_path / "t.json"
    _build(adapter_visibility="public")["train"].write(p, allow_not_run=True)
    text = p.read_text().replace('"adapter_visibility": "public"',
                                 '"adapter_visibility": "private",\n  "adapter_visibility": "public"')
    p.write_text(text)
    assert Manifest.read(p).adapter_visibility == "public"
    p.write_text(p.read_text().replace('"adapter_visibility": "private",\n  "adapter_visibility": "public"',
                                       '"adapter_visibility": "public",\n  "adapter_visibility": "private"'))
    assert Manifest.read(p).adapter_visibility == "private"


def test_flip_not_detected_by_snapshot_hash(tmp_path: Path) -> None:
    p = tmp_path / "t.json"
    _build()["train"].write(p, allow_not_run=True)
    raw = json.loads(p.read_text())
    raw["adapter_visibility"] = "private"
    p.write_text(json.dumps(raw))
    m = Manifest.read(p)  # does NOT raise: the data_snapshot_hash cannot see the flip
    assert m.adapter_visibility == "private"


def test_every_split_and_replay_agree() -> None:
    ms = _build(adapter_visibility="private")
    assert {m.adapter_visibility for m in ms.values()} == {"private"}
