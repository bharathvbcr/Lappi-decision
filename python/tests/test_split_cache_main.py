"""``real_ft_run --split-cache DIR``, end to end on the toy corpus: opt-in, a metric, the same rows.

PLUMBING ON THE TOY CORPUS, NOT THE v5 DATA. A tiny real-backbone tower is trained for three
steps, and its final snapshot is scored for the OOD-only trajectory row three ways:

- without the flag;
- with it, on an empty directory (a miss: the rebuild runs and is stored);
- with it again, with ``ft_split_rows`` replaced by a function that fails if called (a hit).

The three eval rows must agree in every field except:

- the row identity;
- ``metrics.split_cache``, which is absent without the flag and is ``miss`` then ``hit``
  with it.

The suite verdict files must agree byte for byte. The v5-data A/B is in
HANDOFF/v6-startup-2026-10-04.md.
"""

from __future__ import annotations

import contextlib
import io
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="torch is an optional 'mac' extra, not in .venv")
pytest.importorskip("transformers", reason="transformers is an optional 'mac' extra")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))

import real_ft_run as rft  # noqa: E402
import split_cache  # noqa: E402
from test_real_ft_family_metrics import _tokenizer_json  # noqa: E402
from test_real_ft_rungd_flags import (  # noqa: E402, F401 - corpus is a fixture
    REV,
    _deterministic_restored,
    _only,
    _patch_module,
    _run,
    _tiny_backbone,
    corpus,
)
from test_score_plan_trajectory import (  # noqa: E402
    _IDENTITY,
    _eval_rows,
    _lines,
    _toy_ood,
    _without,
)


def _hermetic_inputs(real: Callable[..., tuple[dict[str, Path], dict[str, object]]], pool: Path):
    """``rft.split_rebuild_inputs`` with the repository's ``data/pool`` tree replaced by ``pool``.

    The split cache's key hashes every file under the repo pool (``split_cache._Hasher.input``
    walks it, following symlinks) and rule 3 then checks each one
    (``split_cache.check_held_out``). On a checkout whose ignored ``data/pool`` holds a
    ``heldout`` path segment (the main checkout's ``data/pool/.build-b/**/data/heldout``) that
    raises ``HeldOutViolation``, correctly. The toy test is about the cache's plumbing and must
    not depend on what a host keeps under ``data/pool``, so it keys a tree of its own."""
    def inputs(**kw: object) -> tuple[dict[str, Path], dict[str, object]]:
        found, facts = real(**kw)
        assert "repo_data_pool" in found, sorted(found)
        return {**found, "repo_data_pool": pool}, facts

    return inputs


def _main(toy, *argv: str, rebuild_refused: bool = False) -> tuple[int, str]:
    """``main`` under the toy harness's patches; with ``rebuild_refused`` the split rebuild
    fails if anything calls it."""
    out = io.StringIO()
    with (
        pytest.MonkeyPatch.context() as mp,
        _deterministic_restored(),
        contextlib.redirect_stdout(out),
    ):
        _patch_module(mp, rft, toy)
        _tiny_backbone(mp)
        pool = toy.out / "hermetic-repo-pool"
        pool.mkdir(exist_ok=True)
        (pool / "pool.txt").write_text("a tree of the test's own\n", encoding="utf-8")
        mp.setattr(rft, "split_rebuild_inputs", _hermetic_inputs(rft.split_rebuild_inputs, pool))
        if rebuild_refused:
            def refused(**kw):
                raise AssertionError("a split-cache hit must not rebuild the split")
            mp.setattr(rft, "ft_split_rows", refused)
        code = rft.main(list(argv))
    return code, out.getvalue()


def test_plumbing_toy_corpus_split_cache_off_miss_hit_write_the_same_rows(
    corpus, tmp_path, monkeypatch  # noqa: F811 - the fixture imported from test_real_ft_rungd_flags
):
    ck = tmp_path / "ck"
    ft = _only(
        _run(corpus, tmp_path / "ft.jsonl", "--deterministic", "--max-steps", "3",
             "--checkpoint-dir", str(ck), "--retain-tower-every", "3", real=True, short=True),
        "ft",
    )
    _toy_ood(monkeypatch)
    record = tmp_path / "general-record.json"
    record.write_text("{}", encoding="utf-8")
    tokenizer = _tokenizer_json(tmp_path / "tokenizer.json")
    common = (
        "--out", str(corpus.out), "--rev", REV, "--devices", "cpu", "--seeds", "0",
        "--real-backbone", str(corpus.snapshot), "--ft-ledger", str(tmp_path / "ft.jsonl"),
        "--tokenizer-json", str(tokenizer), "--ood", "--ood-general-record", str(record),
        "--ft-row-id", ft.row_id, "--score-checkpoint", str(ck / "epoch-seed0-cpu-step3.json"),
    )
    cache = tmp_path / "split-cache"
    runs = {
        "off": (),
        "miss": ("--split-cache", str(cache)),
        "hit": ("--split-cache", str(cache)),
    }
    rows: dict[str, dict] = {}
    lines: dict[str, list[dict]] = {}
    text: dict[str, str] = {}
    for name, extra in runs.items():
        ledger = tmp_path / f"{name}.jsonl"
        verdicts = tmp_path / f"{name}-traj.jsonl"
        code, text[name] = _main(
            corpus, *common, "--ledger", str(ledger), "--suite-verdicts-out", str(verdicts),
            *extra, rebuild_refused=name == "hit",
        )
        assert code == 0, text[name]
        (rows[name],) = _eval_rows(ledger)
        lines[name] = _lines(verdicts, rows[name]["row_id"])

    assert "split_cache" not in rows["off"]["metrics"], "off: the rows are what they were"
    assert "split cache" not in text["off"]
    for name in ("miss", "hit"):
        metric = rows[name]["metrics"]["split_cache"]
        assert metric["state"] == "ran" and metric["value"] == name
        assert metric["passed"] is True
    assert "READ FROM the split cache" in text["hit"] and "NOT rebuilt" in text["hit"]
    assert "STORED" in text["miss"]
    key = rows["hit"]["metrics"]["split_cache"]["detail"].split(";")[0]
    assert key == rows["miss"]["metrics"]["split_cache"]["detail"].split(";")[0]
    assert (cache / (key.removeprefix("key ") + ".rows.pkl")).is_file()

    # Not recipe: the three rows are one protocol.
    assert rows["off"]["recipe"] == rows["miss"]["recipe"] == rows["hit"]["recipe"]
    off = _without(rows["off"], _IDENTITY)
    for name in ("miss", "hit"):
        cached = _without(rows[name], _IDENTITY)
        cached["metrics"] = {k: v for k, v in cached["metrics"].items() if k != "split_cache"}
        assert cached == off, name
        assert lines[name] == lines["off"], name


def test_an_unsafe_split_cache_dir_is_refused_before_anything_is_read(tmp_path):
    bad = tmp_path / "shared"
    bad.mkdir()
    bad.chmod(0o777)
    with pytest.raises(SystemExit, match="group- or world-writable"):
        rft.main(["--out", str(tmp_path / "no-such-build"), "--split-cache", str(bad)])


def test_the_split_cache_flag_is_documented_as_off_by_default_and_not_recipe():
    help_text = io.StringIO()
    with contextlib.redirect_stdout(help_text), pytest.raises(SystemExit):
        rft.main(["--help"])
    flat = " ".join(help_text.getvalue().split())
    assert "--split-cache DIR" in flat
    assert "Off by default. Not recipe" in flat


def test_a_heldout_dir_under_the_repo_pool_trips_the_key_unless_the_test_keys_its_own_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cause of the toy test's red in the main checkout, reproduced in a tmp repo: the
    unpatched ``split_rebuild_inputs`` names ``REPO/data/pool``; a ``heldout`` directory under it
    (as main's ignored ``data/pool/.build-b/**/data/heldout``) is walked into the key's covered
    files and ``check_held_out`` raises ``HeldOutViolation``. The hermetic inputs the toy test now
    runs under key a tree of their own, so the same planted directory is never read."""
    from qd_data.config import DataConfig
    from qd_data.errors import HeldOutViolation

    repo = tmp_path / "repo"
    planted = repo / "data" / "pool" / ".build-b" / "shards" / "x" / "data" / "heldout"
    planted.mkdir(parents=True)
    (planted / "heldout.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(rft, "REPO", repo)
    config = DataConfig()

    def covered(inputs: dict[str, Path]) -> tuple[str, ...]:
        hasher = split_cache._Hasher()
        for path in inputs.values():
            hasher.input(path)
        return hasher.covered

    real, _ = rft.split_rebuild_inputs(
        general_record=None, exclude_identity_keys=None, repo_history=False
    )
    assert real["repo_data_pool"] == repo / "data" / "pool"
    with pytest.raises(HeldOutViolation, match="held-out"):
        split_cache.check_held_out([], [], covered=covered(real), config=config, repo=repo)

    own = tmp_path / "own-pool"
    own.mkdir()
    (own / "pool.txt").write_text("x\n", encoding="utf-8")
    hermetic, _ = _hermetic_inputs(rft.split_rebuild_inputs, own)(
        general_record=None, exclude_identity_keys=None, repo_history=False
    )
    split_cache.check_held_out([], [], covered=covered(hermetic), config=config, repo=repo)
