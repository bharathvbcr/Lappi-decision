"""The pre-dedupe drop list (``qd_train.exclusions.drop_before_dedupe``, the pipeline's and the
trainer's ``--drop-before-dedupe``): the human's ratification of Fable's option B, ~21:52Z
2026-10-03 (``AUDIT/finalize-2026-10-03/human-answers-2026-10-03-a7.md``).

``qd_data.dedupe`` keeps the lexically smallest unit of a near-duplicate component whatever
its split, so a train row whose key sorts first removes its val twin, and an exclusion after
the split cannot bring that twin back. The knock-out tests reproduce it on decision-pool
rows whose val and train copies share one text, then show the list restoring the val rows.
Every test here fails before the list existed: ``drop_before_dedupe``, ``split_before_dedupe``,
the corpus key and ``--dedupe-report-out`` are new.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_fixtures import small_corpus  # noqa: E402
from trainer_gates import clean_exclusions  # noqa: E402

from qd_data.config import DataConfig  # noqa: E402
from qd_data.dedupe import dedupe  # noqa: E402
from qd_data.loaders import MmluRow  # noqa: E402
from qd_data.mixture import build_mixture  # noqa: E402
from qd_data.rows import DataRow  # noqa: E402
from qd_data.split import split  # noqa: E402
from qd_train.exclusions import (  # noqa: E402
    PRE_DEDUPE_DROPS_KEY,
    ExclusionRefusal,
    drop_before_dedupe,
    pre_dedupe_drops_identity,
    split_before_dedupe,
)

VOCAB = ["amber", "basalt", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "iris",
         "juniper", "kestrel", "lagoon", "meadow", "nectar", "opal", "prism", "quartz",
         "raven", "sierra", "tundra"]


def _corpus() -> dict[str, list[object]]:
    """``small_corpus(24)``, MMLU rows of both pinned splits (``validation`` is val, ``test``
    is train), and decision-pool rows: three val rows each with a train row of exactly the
    same text in another group -- the first v5 build's decider/procedural case, deduped on the
    exact-content path, where "openjev.policy-train:" sorts ahead of "-val:" -- and
    distinct train rows besides."""
    from test_decisions_pool import OPEN_JEV, _row

    rng = random.Random(20261003)
    raw = small_corpus(24)
    mmlu: list[MmluRow] = []
    for j in range(12):
        q = " ".join(rng.choice(VOCAB) for _ in range(25))
        mmlu.append(MmluRow(subject=f"s{j % 4}", question=f"clean {j} {q}?",
                            choices=(f"p{j}", f"q{j}", f"r{j}", f"s{j}"), answer_index=2,
                            upstream_split="validation" if j % 3 == 0 else "test"))
    raw["cais/mmlu"] = mmlu
    pool = []
    for j in range(3):
        text = f"Which candidate satisfies requirement {j}?\n\n{{\"n\": {j}, \"twin\": true}}"
        for split_name, group in (("val", f"v{j}"), ("train", f"t{j}")):
            pool.append(_row(example_id=f"openjev:{group}/0/choice", group_key=group,
                             split=split_name, context=text))
    for j in range(6):
        pool.append(_row(example_id=f"openjev:g{j}/0/choice", group_key=f"g{j}",
                         context=" ".join(f"term{j}x{k}" for k in range(16))))
    raw[OPEN_JEV] = pool
    return raw


def _rows():
    return build_mixture(_corpus(), config=DataConfig.legacy_v5()).rows


def _write(path: Path, keys: list[str]) -> Path:
    path.write_bytes(b"".join(k.encode("utf-8") + b"\n" for k in keys))
    return path


def _knockers(rows) -> tuple[list[str], list[str]]:
    """(train twins, val rows): the val rows dedupe drops, on either path, and the train rows
    kept in their place."""
    from qd_data.dedupe import content_unit_key

    config = DataConfig.legacy_v5()
    report = dedupe(list(rows), config=config)
    by_unit = {content_unit_key(r): r for r in rows}
    clusters = [(c.kept_unit_key, c.dropped_unit_keys) for c in report.clusters] + [
        (c.kept_unit_key or c.minhash_unit_key, c.dropped_unit_keys)
        for c in report.exact_content_clusters
    ]
    val_lost, twins = [], []
    for kept_key, dropped in clusters:
        kept = by_unit[kept_key]
        for d in dropped:
            lost = by_unit[d]
            if split_before_dedupe(lost, config=config) == "val":
                assert split_before_dedupe(kept, config=config) == "train"
                val_lost.append(lost.identity_key)
                twins.append(kept.identity_key)
    return sorted(set(twins), key=str.encode), sorted(set(val_lost), key=str.encode)


def test_split_before_dedupe_is_splits_own_assignment_row_for_row() -> None:
    config = DataConfig.legacy_v5()
    report = dedupe(list(_rows()), config=config)
    got = split(report, config=config)
    assigned = {a.row_id: a.split for a in got.assignments}
    assert assigned
    for row in report.kept:
        assert split_before_dedupe(row, config=config) == assigned[row.row_id], row.row_id
    assert {"train", "val"} <= set(assigned.values())


def test_a_val_row_knocked_out_by_its_train_twin_survives_when_the_twin_leaves_first(
    tmp_path: Path,
) -> None:
    config = DataConfig.legacy_v5()
    rows = _rows()
    twins, lost = _knockers(rows)
    # The defect, reproduced: dedupe keeps the train twin and the val row is in no split.
    assert twins and lost, "the MMLU pairs did not reproduce the knock-out"
    plain = split(dedupe(list(rows), config=config), config=config)
    plain_val = {r.identity_key for r in plain.rows_by_split["val"]}
    assert plain_val.isdisjoint(lost)
    listed = _write(tmp_path / "drops.txt", twins)
    kept, drops, dropped = drop_before_dedupe(rows, listed, config=config)
    assert drops is not None and drops.keys == frozenset(twins)
    assert drops.sha256 == hashlib.sha256(listed.read_bytes()).hexdigest()
    assert {r.identity_key for r in dropped} == set(twins)
    assert len(kept) + len(dropped) == len(rows)
    fixed = split(dedupe(list(kept), config=config), config=config)
    fixed_val = {r.identity_key for r in fixed.rows_by_split["val"]}
    assert set(lost) <= fixed_val, "the val rows did not come back"
    # Nothing else moved: val gains exactly the restored rows, held-out is what it was.
    assert fixed_val - plain_val == set(lost)
    assert ({r.row_id for r in fixed.rows_by_split["heldout"]}
            == {r.row_id for r in plain.rows_by_split["heldout"]})
    for name in ("val", "heldout"):
        assert all(r.identity_key not in twins for r in fixed.rows_by_split[name])


def test_without_a_list_the_rows_are_the_rows() -> None:
    rows = _rows()
    kept, drops, dropped = drop_before_dedupe(rows, None, config=DataConfig.legacy_v5())
    assert kept == tuple(rows) and drops is None and dropped == ()
    assert pre_dedupe_drops_identity(None) == {}


def test_a_list_naming_a_val_row_is_refused_before_any_row_moves(tmp_path: Path) -> None:
    rows = _rows()
    _twins, lost = _knockers(rows)
    with pytest.raises(ExclusionRefusal, match="would be split out of train"):
        drop_before_dedupe(
            rows, _write(tmp_path / "d.txt", lost[:1]), config=DataConfig.legacy_v5()
        )


def test_a_list_naming_no_row_or_malformed_is_refused(tmp_path: Path) -> None:
    rows = _rows()
    config = DataConfig.legacy_v5()
    with pytest.raises(ExclusionRefusal, match="name no row of this corpus"):
        drop_before_dedupe(rows, _write(tmp_path / "a.txt", ["no-such-key"]), config=config)
    with pytest.raises(ExclusionRefusal, match="byte-sorted and unique"):
        drop_before_dedupe(rows, _write(tmp_path / "b.txt", ["b", "a"]), config=config)
    with pytest.raises(ExclusionRefusal, match="no key"):
        drop_before_dedupe(rows, _write(tmp_path / "c.txt", []), config=config)
    with pytest.raises(ExclusionRefusal, match="unreadable"):
        drop_before_dedupe(rows, tmp_path / "missing.txt", config=config)


def test_the_corpus_names_the_list_only_when_given(tmp_path: Path) -> None:
    """The list's sha256 is part of the corpus an exclusion list's attestation names, so a scan
    made without it does not match a build with it, and every earlier corpus is unchanged."""
    import real_tokenizer_pipeline as pipeline

    base = dict(rev="r", max_pairs=60, commitpackft=None, defect_class=None,
                defect_max_rows=None, repo_history=False)
    listed = _write(tmp_path / "drops.txt", ["k"])
    without = pipeline.corpus_identity(**base)
    assert PRE_DEDUPE_DROPS_KEY not in without
    with_list = pipeline.corpus_identity(**base, drop_before_dedupe=listed)
    assert with_list == {
        **without, PRE_DEDUPE_DROPS_KEY: hashlib.sha256(b"k\n").hexdigest()
    }


@pytest.mark.usefixtures("qd_prep")
def test_the_pipeline_and_the_trainers_rebuild_drop_the_same_rows_and_keep_the_val_twin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A decision pool whose val row has a train row of exactly its text keyed ahead of it
    ("openjev.policy-train:" sorts before "-val:"; pool rows are deduped on the exact-content
    path, as the first v5 build's were). The pipeline's build with the list writes
    the val row; without it, dedupe drops it. ``real_ft_run.ft_splits`` with the same list
    rebuilds exactly the manifests the pipeline wrote, which is what the trainer, the
    containment scan and the linear control rebuild through.

    Legacy v5 data rules throughout (``DataConfig.legacy_v5()`` for the fixture and the
    rebuild, ``v6_data_rules=False`` for the pipeline's build). The knock-out this test is built
    on is a property of the v5 rules: measured on this fixture, the v5 build's dedupe drops the
    val row ``v0`` in favour of its train twin, and the v6 build's drops the train twin and
    writes ``v0`` with no list at all (the identity keys are the same under both). So under v6
    there is no knock-out for the list to undo, and the test would fail its own "the fixture
    did not reproduce the knock-out" check. The v6 counterpart, which drops plain train
    duplicates, is ``test_v6_dedupe_drops_the_same_plain_train_duplicates_in_the_pipeline_and_
    the_trainers_rebuild`` below."""
    pytest.importorskip("torch")
    import real_ft_run as rft
    import real_tokenizer_pipeline as pipeline
    from repo_git import resolve_rev
    from test_decisions_pool import _line, _write_pool
    from test_real_ft_general_record import (
        PINNED,
        _manifest_ids,
        _ManifestsWritten,
        _StubTokenizer,
    )

    from qd_data.decisions import load_decision_pool, rewrite_typed_decision

    twin = " ".join(f"word{j}" for j in range(24))
    lines = [
        _line(id="openjev:v0/0/choice", group_key="v0", split="val", context=twin,
              options=["K0", "P0", "Q0"], gold_option="P0"),
        _line(id="openjev:t0/0/choice", group_key="t0", split="train", context=twin,
              options=["K0", "P0", "Q0"], gold_option="P0"),
    ] + [
        _line(id=f"openjev:g{i}/0/choice", group_key=f"g{i}", split="train",
              context=" ".join(f"term{i}x{j}" for j in range(16)),
              options=[f"K{i}", f"P{i}", f"Q{i}"], gold_option=f"P{i}")
        for i in range(1, 6)
    ]
    pool = _write_pool(tmp_path / "pool", lines)
    loaded = load_decision_pool(pool)
    built = {
        r.group_key: rewrite_typed_decision(r, family_id=r.family_id, index=i,
                                            config=DataConfig.legacy_v5())
        for rows in loaded.raw.values() for i, r in enumerate(rows)
    }
    keys = {g: row.identity_key for g, row in built.items()}
    listed = _write(tmp_path / "drops.txt", [keys["t0"]])
    rev = resolve_rev(REPO, PINNED)
    monkeypatch.setattr(pipeline.RealTokenizer, "load", lambda **_: _StubTokenizer())

    def stop(*_a: object, **_k: object) -> None:
        raise _ManifestsWritten

    monkeypatch.setattr(pipeline, "census", stop)
    config = DataConfig.legacy_v5()
    # Each arm is its own corpus (the drop list's sha256 is in it), so each names a clean scan's
    # list for itself (PR #59: a training build without one is refused); neither removes a row.
    scans = {
        name: clean_exclusions(tmp_path / f"scan-{name}", config=config, rev=rev, max_pairs=3,
                               decisions_pool=pool, pre_dedupe_drops=drops)
        for name, drops in (("plain", None), ("dropped", listed))
    }
    for name, drops in (("plain", None), ("dropped", listed)):
        with pytest.raises(_ManifestsWritten):
            pipeline.run(out=tmp_path / name, max_pairs=3, blank_line_runs=False, rev=rev,
                         v6_data_rules=False,
                         decisions_pool=pool, pre_dedupe_drops=drops,
                         exclude_identity_keys=scans[name],
                         dedupe_report_out=tmp_path / f"{name}-dedupe.json")
    # The plain build's own dedupe report names the knock-out: the train twin kept, the val
    # row removed in its favour. With the list, no component holds the val row.
    def components(report: dict) -> list[dict]:
        return [*report["clusters"], *report.get("exact_content_clusters", [])]

    plain_report = json.loads((tmp_path / "plain-dedupe.json").read_text(encoding="utf-8"))
    [knock] = [c for c in components(plain_report)
               if any(d.startswith(keys["v0"] + "|") for d in c["dropped_unit_keys"])]
    assert (knock.get("kept_unit_key") or knock["minhash_unit_key"]).startswith(keys["t0"] + "|")
    dropped_report = json.loads((tmp_path / "dropped-dedupe.json").read_text(encoding="utf-8"))
    assert not any(keys["v0"] in json.dumps(c) for c in components(dropped_report))
    with pytest.raises(SystemExit, match="written once"):
        pipeline.run(out=tmp_path / "again", max_pairs=3, blank_line_runs=False, rev=rev,
                     v6_data_rules=False,
                     decisions_pool=pool, exclude_identity_keys=scans["plain"],
                     dedupe_report_out=tmp_path / "plain-dedupe.json")
    val = "data/pool/val.json"
    assert built["v0"].row_id not in _manifest_ids(tmp_path / "plain" / val), (
        "the fixture did not reproduce the knock-out"
    )
    assert built["v0"].row_id in _manifest_ids(tmp_path / "dropped" / val)
    splits = rft.ft_splits(commitpackft=None, max_pairs=3, rev=rev, config=config,
                           decisions_pool=pool, pre_dedupe_drops=listed,
                           exclude_identity_keys=scans["dropped"])
    for name, rel in (("train", "data/pool/train.json"), ("val", val),
                      ("heldout", "data/heldout/heldout.json")):
        assert sorted(r.row_id for r in splits[name]) == _manifest_ids(tmp_path / "dropped" / rel)
    assert keys["v0"] in {r.identity_key for r in splits["val"]}
    assert keys["t0"] not in {r.identity_key for rows in splits.values() for r in rows}


# -- the v6 rules: a plain train duplicate, pipeline against trainer ---------------------------

#: The pool's identity key is ``<family>-<pinned split>:<group>::<blake2b of context + options>``
#: (``qd_data.decisions.rewrite_typed_decision``) and its ``dedupe_text`` is the context and the
#: options joined by LF, so the exact-content path (``qd_data.dedupe._exact_content_clusters``)
#: calls two pool rows duplicates only when those bytes are equal: the digest is
#: ``blake2b(dedupe_text.encode("utf-8"))``, with no whitespace folding and no JSON parsing.
_V6_OPTIONS = ["K0", "P0", "Q0"]


def _v6_pool_lines() -> list[dict[str, object]]:
    """Pool lines for the v6 build: no val row is knocked out by a train twin, and the dedupe
    has plain train duplicates to drop. Groups, all in family ``openjev.policy``:

    * ``a0``/``a1``: two train rows of one text (one duplicate);
    * ``b0``/``b1``/``b2``: three train rows of one text (two duplicates of one row);
    * ``w0``/``w1``: texts differing only in one inner space (not duplicates);
    * ``j0``/``j1``: texts holding the same JSON object with its keys in another order (not
      duplicates: the digest is over bytes, and nobody parses the context);
    * ``v0`` (val) and ``t0`` (train) of one text: under v6 the val row is kept and the train
      twin dropped, the reverse of v5 (``DataConfig.dedupe_keep_rule``);
    * ``g1``..``g5``: distinct train rows.
    """
    from test_decisions_pool import _line

    def line(group: str, split_name: str, context: str) -> dict[str, object]:
        return _line(id=f"openjev:{group}/0/choice", group_key=group, split=split_name,
                     context=context, options=_V6_OPTIONS, gold_option="P0")

    def head(tag: str) -> str:
        return f"Which candidate satisfies requirement {tag}?\n\n"

    pairs = {
        "a": head("A") + " ".join(f"alpha{k}" for k in range(12)),
        "b": head("B") + " ".join(f"beta{k}" for k in range(12)),
        "w0": head("W") + " ".join(f"omega{k}" for k in range(12)),
        "j0": 'Which candidate satisfies requirement J?\n\n{"n": 1, "twin": true}',
        "j1": 'Which candidate satisfies requirement J?\n\n{"twin": true, "n": 1}',
        "v": head("V") + " ".join(f"gamma{k}" for k in range(12)),
    }
    pairs["w1"] = pairs["w0"].replace("omega0 omega1", "omega0  omega1")
    assert pairs["w1"] != pairs["w0"]
    lines = [
        line("a0", "train", pairs["a"]), line("a1", "train", pairs["a"]),
        line("b0", "train", pairs["b"]), line("b1", "train", pairs["b"]),
        line("b2", "train", pairs["b"]),
        line("w0", "train", pairs["w0"]), line("w1", "train", pairs["w1"]),
        line("j0", "train", pairs["j0"]), line("j1", "train", pairs["j1"]),
        line("v0", "val", pairs["v"]), line("t0", "train", pairs["v"]),
    ]
    lines += [line(f"g{i}", "train", " ".join(f"term{i}x{j}" for j in range(16)))
              for i in range(1, 6)]
    return lines


def _expected_dedupe_drops(built: dict[str, DataRow], listed: set[str]) -> set[str]:
    """The identity keys v6 dedupe must drop, stated from the rule and not from ``dedupe``: of
    the rows of one ``dedupe_text`` (less those a pre-dedupe list removed first) the most
    protected split's smallest identity key stays (val over train, then the byte-smallest key),
    and every other one goes. Every group's rows share one options list, so the identity key's
    digest is equal inside a text and the group name decides the order."""
    by_text: dict[str, list[DataRow]] = {}
    for row in built.values():
        if row.identity_key not in listed:
            by_text.setdefault(row.dedupe_text, []).append(row)
    rank = {"train": 0, "val": 1}
    gone: set[str] = set()
    for members in by_text.values():
        ordered = sorted(members, key=lambda r: (
            -rank[split_before_dedupe(r, config=DataConfig())], r.identity_key.encode("utf-8")
        ))
        gone.update(r.identity_key for r in ordered[1:])
    return gone


@pytest.mark.usefixtures("qd_prep")
def test_v6_dedupe_drops_the_same_plain_train_duplicates_in_the_pipeline_and_the_trainers_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drop list under the v6 rules (``DataConfig()``, ``pipeline.run``'s default; no
    ``legacy_v5``). The v5 test above needs a val row knocked out by a train twin, which only
    v5's lexical keep rule does; here the duplicates are plain train rows and the pipeline's
    dedupe has to drop them, and the trainer's rebuild (``real_ft_run.ft_splits``, what the
    trainer, the containment scan and the linear control rebuild through) has to drop the same
    rows.

    Both arms (no list, and ``--drop-before-dedupe`` naming the first of the three duplicates
    ``b0``) are held to three things: the dropped rows are the ones the rule says (computed here
    from the rule, not from ``dedupe``), the pipeline's own dedupe report names them, and the
    trainer's rebuild keeps exactly the rows the pipeline wrote, split by split. Parity is
    asserted as sets of row ids per split, in sorted order: the manifest writes its entries
    sorted by row id (``qd_data.manifest``: ``sorted(..., key=lambda e: e.row_id)``), so the
    pipeline exposes no row order to compare, and the trainer's ``ft_splits`` lists are compared
    as sorted ids (an ordered comparison was tried and fails on clean code for that reason).
    The dropped rows are compared as sets across the report, the manifests and the rule: the
    report is grouped by text digest, a hash with no order to compare; the order inside one
    cluster (byte-sorted unit keys, ``_exact_content_clusters`` iterates
    ``sorted(exact_keys)``) is asserted on the report itself. Out of scope: a MinHash-searched
    unit and ``searched_owner`` (this pipeline run has no commitpackft and no general record, so
    every row of the pool is exact-content)

    A text differing in one inner space, and one with its JSON keys in another order, are not
    duplicates: the digest is the blake2b of the text's bytes (``qd_data.dedupe.text_digest``).
    Under v6 the val row ``v0`` is kept and its train twin ``t0`` dropped with no list at all."""
    pytest.importorskip("torch")
    import real_ft_run as rft
    import real_tokenizer_pipeline as pipeline
    from repo_git import resolve_rev
    from test_decisions_pool import _write_pool
    from test_real_ft_general_record import (
        PINNED,
        _ManifestsWritten,
        _StubTokenizer,
    )

    from qd_data.decisions import load_decision_pool, rewrite_typed_decision

    config = DataConfig()
    assert config.dedupe_keep_rule == "split_priority", "this test is for the v6 rules"
    pool = _write_pool(tmp_path / "pool", _v6_pool_lines())
    loaded = load_decision_pool(pool)
    built = {
        r.group_key: rewrite_typed_decision(r, family_id=r.family_id, index=i, config=config)
        for rows in loaded.raw.values() for i, r in enumerate(rows)
    }
    keys = {g: row.identity_key for g, row in built.items()}
    assert len(set(keys.values())) == len(keys)
    by_id = {row.row_id: g for g, row in built.items()}
    rev = resolve_rev(REPO, PINNED)
    monkeypatch.setattr(pipeline.RealTokenizer, "load", lambda **_: _StubTokenizer())

    def stop(*_a: object, **_k: object) -> None:
        raise _ManifestsWritten

    monkeypatch.setattr(pipeline, "census", stop)
    listed_path = _write(tmp_path / "drops.txt", [keys["b0"]])
    arms = {"plain": (None, set()), "listed": (listed_path, {keys["b0"]})}
    expected_by_arm = {
        "plain": {"a1", "b1", "b2", "t0"},
        "listed": {"a1", "b2", "t0"},
    }
    for name, (drops, listed) in arms.items():
        # A clean scan's list for this arm's corpus (PR #59); it removes no row.
        scan = clean_exclusions(tmp_path / f"scan-{name}", config=config, rev=rev, max_pairs=3,
                                decisions_pool=pool, pre_dedupe_drops=drops)
        with pytest.raises(_ManifestsWritten):
            pipeline.run(out=tmp_path / name, max_pairs=3, blank_line_runs=False, rev=rev,
                         decisions_pool=pool, pre_dedupe_drops=drops,
                         exclude_identity_keys=scan,
                         dedupe_report_out=tmp_path / f"{name}-dedupe.json")
        # The rule, stated independently, and what it says here.
        expected = _expected_dedupe_drops(built, listed)
        assert expected == {keys[g] for g in expected_by_arm[name]}, name

        report = json.loads((tmp_path / f"{name}-dedupe.json").read_text(encoding="utf-8"))
        clusters = [*report["clusters"], *report.get("exact_content_clusters", [])]
        reported = {u.split("|")[0] for c in clusters for u in c["dropped_unit_keys"]}
        assert reported == expected, (name, "the pipeline's dedupe report")
        for c in clusters:
            assert list(c["dropped_unit_keys"]) == sorted(c["dropped_unit_keys"], key=str.encode)

        manifests = {
            "train": "data/pool/train.json", "val": "data/pool/val.json",
            "heldout": "data/heldout/heldout.json",
        }
        # The manifest's entries as written (sorted by row id by ``qd_data.manifest``).
        written = {
            s: [e["row_id"] for e in json.loads(
                (tmp_path / name / rel).read_text(encoding="utf-8"))["entries"]]
            for s, rel in manifests.items()
        }
        written_all = {i for ids in written.values() for i in ids}
        # ``pipeline.run`` keeps its default ``repo_history=True``, so the manifests also hold this
        # repository's history rows (``cpft:`` and ``squad:``, read from git at ``rev``): not
        # built here. They are restricted out of the drop arithmetic below, and asserted to be
        # nothing but history rows (no pool row of this fixture's family is missing from
        # ``built``); the parity check after it still covers them, since the trainer rebuilds the
        # same history rows.
        extra = written_all - set(by_id)
        assert not any(i.startswith("decision:") for i in extra), sorted(extra)[:3]
        gone = {r.identity_key for r in built.values()} - {
            built[by_id[i]].identity_key for i in written_all - extra
        }
        assert gone == expected | listed, (name, "the manifests the pipeline wrote")

        splits = rft.ft_splits(commitpackft=None, max_pairs=3, rev=rev, config=config,
                               decisions_pool=pool, pre_dedupe_drops=drops,
                               exclude_identity_keys=scan)
        for split_name in manifests:
            assert sorted(r.row_id for r in splits[split_name]) == sorted(written[split_name]), (
                name, split_name, "the trainer's rebuild is not the pipeline's split"
            )
        # The distinguishing rows: the inner-space and key-order variants survive, and so does
        # the val row whose train twin v5 would have kept.
        survivors = {r.identity_key for rows in splits.values() for r in rows}
        for g in ("w0", "w1", "j0", "j1", "v0", "g1"):
            assert keys[g] in survivors, (name, g)
        assert keys["t0"] not in survivors
        assert keys["v0"] in {r.identity_key for r in splits["val"]}
