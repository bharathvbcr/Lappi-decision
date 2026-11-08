"""The writer of ``adapter_visibility`` (qd_data.manifest) and the reader that fails closed on it.

W2a (ft-951c360d) added gate 4 to ``qd-release-check``: a release is public unless BOTH its train
manifest and its release manifest say ``private``, and a public release may not have been trained
on a BY-SA, research-only or vani-agreed row. Nothing wrote the field, so every release failed.
This file pins the train-manifest writer:

* ``private`` comes only from the caller's explicit statement; saying nothing writes ``public``,
  and a value that is neither spelling is refused, not coerced;
* a manifest written before the field existed still reads, as ``public``;
* the field is not in ``data_snapshot_hash`` (recording it moves no existing hash);
* end to end, with the real ``qd-release-check`` binary: a private release over BY-SA rows passes
  gate 4 and the same release stated public fails it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from data_fixtures import small_corpus

from qd_data.config import DataConfig
from qd_data.dedupe import dedupe
from qd_data.manifest import Manifest, build_manifests, data_snapshot_hash
from qd_data.mixture import build_mixture
from qd_data.split import split

REPO = Path(__file__).resolve().parents[2]
WEIGHT = "6f7b9ba73bca3a0b2e4ec9b2c0fc2aa6e7459f7e3286b26386633a222667dfcb"
CALIB = "7e56b34e378907adccc7cfc0a086507d81c762ed6627694a0a59c3c977aeb677"


def _build(**kwargs: object) -> dict[str, Manifest]:
    config = DataConfig.legacy_v5()
    mixture = build_mixture(small_corpus(24), config=config)
    report = dedupe(list(mixture.rows), config=config)
    split_report = split(report, config=config)
    return build_manifests(
        config=config, mixture=mixture, dedupe_report=report, split_report=split_report,
        provenance={"built_at_utc": "2026-11-08T00:00:00+00:00"}, **kwargs,  # type: ignore[arg-type]
    )


def test_a_build_that_states_nothing_writes_public(tmp_path: Path) -> None:
    for manifest in _build().values():
        assert manifest.to_json()["adapter_visibility"] == "public"
    path = tmp_path / "train.json"
    _build()["train"].write(path, allow_not_run=True)
    assert json.loads(path.read_text(encoding="utf-8"))["adapter_visibility"] == "public"


def test_private_is_written_only_when_the_caller_states_it(tmp_path: Path) -> None:
    manifests = _build(adapter_visibility="private")
    assert {m.to_json()["adapter_visibility"] for m in manifests.values()} == {"private"}
    path = tmp_path / "train.json"
    manifests["train"].write(path, allow_not_run=True)
    assert Manifest.read(path).adapter_visibility == "private"


@pytest.mark.parametrize("bad", ["Private", "PUBLIC", "secret", "", " private", None, True, 1])
def test_a_value_that_is_neither_spelling_is_refused_not_coerced(bad: object) -> None:
    with pytest.raises(ValueError, match="adapter_visibility"):
        _build(adapter_visibility=bad)
    train = _build()["train"]
    with pytest.raises(ValueError, match="adapter_visibility"):
        dataclasses.replace(train, adapter_visibility=bad)


def test_a_manifest_written_before_the_field_existed_reads_as_public(tmp_path: Path) -> None:
    path = tmp_path / "old.json"
    _build()["train"].write(path, allow_not_run=True)
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["adapter_visibility"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert Manifest.read(path).adapter_visibility == "public"


def test_a_manifest_edited_to_an_unknown_visibility_is_refused_on_read(tmp_path: Path) -> None:
    path = tmp_path / "edited.json"
    _build()["train"].write(path, allow_not_run=True)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["adapter_visibility"] = "internal"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="adapter_visibility"):
        Manifest.read(path)


def test_recording_visibility_moves_no_data_snapshot_hash() -> None:
    public, private = _build(), _build(adapter_visibility="private")
    assert data_snapshot_hash(public) == data_snapshot_hash(private)
    assert public["train"].snapshot_hash() == private["train"].snapshot_hash()


# -- end to end against the real qd-release-check ------------------------------------------------


def _bysa_train_manifest(path: Path, visibility: str) -> bytes:
    """A train manifest written by the real writer, one of whose rows is CC BY-SA."""
    train = _build(adapter_visibility=visibility)["train"]
    first, *rest = train.entries
    train = dataclasses.replace(
        train, entries=(dataclasses.replace(first, licence_id="cc-by-sa-4.0"), *rest)
    )
    train.write(path, allow_not_run=True)
    return path.read_bytes()


def _release(d: Path, *, train_visibility: str, release_visibility: str | None) -> Path:
    rel = d / "rel"
    rel.mkdir()
    train = _bysa_train_manifest(rel / "train-manifest.json", train_visibility)
    manifest: dict[str, object] = {
        "format": "qd-release.v2",
        "trained_families": ["code.defect_class"],
        "excluded_families": [],
        "train_manifest": {
            "path": str(rel / "train-manifest.json"),
            "sha256": hashlib.sha256(train).hexdigest(),
            "ledger_binding": {"verified": True, "train_manifest_sha256": "ab" * 32},
        },
        "expected_identity": {"weight_hash": WEIGHT, "calibration_hash": CALIB},
    }
    if release_visibility is not None:
        manifest["adapter_visibility"] = release_visibility
    (rel / "release_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return rel


def _gate4(release_check_bin: Path, rel: Path, tmp: Path) -> str:
    results = tmp / "results.jsonl"
    results.write_text("", encoding="utf-8")
    done = subprocess.run(
        [str(release_check_bin), "check", "--release", str(rel), "--results", str(results),
         "--min-answered", "1", "--repo", str(REPO)],
        capture_output=True, text=True, timeout=120, check=False,
    )
    lines = [ln for ln in done.stdout.splitlines() if "adapter_visibility" in ln]
    assert len(lines) == 1, (done.returncode, done.stdout, done.stderr)
    return lines[0]


def test_a_private_release_over_by_sa_rows_passes_gate_4(
    release_check_bin: Path, tmp_path: Path
) -> None:
    rel = _release(tmp_path, train_visibility="private", release_visibility="private")
    line = _gate4(release_check_bin, rel, tmp_path)
    assert line.startswith("Pass adapter_visibility"), line


def test_a_public_release_over_by_sa_rows_fails_gate_4(
    release_check_bin: Path, tmp_path: Path
) -> None:
    # What the writers record when nobody states a visibility: public on both sides.
    rel = _release(tmp_path, train_visibility="public", release_visibility="public")
    line = _gate4(release_check_bin, rel, tmp_path)
    assert line.startswith("Fail adapter_visibility"), line


def test_a_release_whose_manifest_does_not_say_private_is_public(
    release_check_bin: Path, tmp_path: Path
) -> None:
    # The train manifest says private but the release manifest never did (an existing release).
    rel = _release(tmp_path, train_visibility="private", release_visibility=None)
    line = _gate4(release_check_bin, rel, tmp_path)
    assert line.startswith("Fail adapter_visibility"), line
