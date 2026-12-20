"""The task holdout holds out tasks, and now content too (M12).

GAP-PORTED-HELDOUT-FAMILY-CONTENT-OVERLAPS-TRAIN: a commitpackft row feeds trained families
and the held-out ``code.language_id`` at once, and replay drawn from training shards hit
held-out content on 222 of 234 rows. ``task_holdout_content_disjoint`` reports it by exact key.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_fixtures import clinc_row, commitpackft_row, small_corpus, squad_row

from qd_data.config import DataConfig
from qd_data.dedupe import dedupe
from qd_data.mixture import build_mixture
from qd_data.split import split, task_holdout_overlap
from qd_train.tristate import NotRun, Ran


def _split(corpus: dict[str, list[object]], config: DataConfig):
    mixture = build_mixture(corpus, config=config)
    return split(dedupe(list(mixture.rows), config=config), config=config), mixture


def test_commitpackft_rows_feeding_a_trained_and_the_held_out_family_are_reported() -> None:
    config = DataConfig.legacy_v5()
    report, _ = _split(small_corpus(24), config)
    check = report.task_holdout_content_disjoint
    assert isinstance(check, Ran)
    assert not check.passed and check.value and check.value > 0
    # the same raw row's trained families are the ones that overlap
    split_of = {a.row_id: a.split for a in report.assignments}
    kept = [r for rows in report.rows_by_split.values() for r in rows]
    overlap = task_holdout_overlap(kept, split_of=split_of, config=config)
    assert overlap and all(rid.startswith("cpft:") for rid in overlap)
    assert all("identity_key" in kinds for kinds in overlap.values())


def test_the_status_refuses_only_when_the_config_says_so() -> None:
    config = DataConfig.legacy_v5()
    corpus = small_corpus(24)
    report, _ = _split(corpus, config)
    assert not isinstance(report.status, Ran) or report.status.passed
    gated, _ = _split(corpus, replace(config, refuse_task_holdout_content_overlap=True))
    assert isinstance(gated.status, Ran) and not gated.status.passed
    assert "task_holdout_content_disjoint" in gated.status.detail


def test_a_corpus_with_no_shared_content_passes() -> None:
    config = replace(DataConfig.legacy_v5(), refuse_task_holdout_content_overlap=True)
    corpus = {
        "clinc/clinc_oos": [clinc_row(i) for i in range(24)],
        "rajpurkar/squad_v2": [
            squad_row(i, family="qa.answerability" if i % 4 == 0 else "qa.answer_span")
            for i in range(24)
        ],
    }
    report, _ = _split(corpus, config)
    check = report.task_holdout_content_disjoint
    assert isinstance(check, Ran) and check.passed, check
    assert isinstance(report.status, Ran) and report.status.passed


def test_no_held_out_row_is_not_run_rather_than_passed() -> None:
    config = replace(DataConfig.legacy_v5(), refuse_task_holdout_content_overlap=True)
    report, _ = _split({"clinc/clinc_oos": [clinc_row(i) for i in range(12)]}, config)
    assert isinstance(report.task_holdout_content_disjoint, NotRun)


def test_default_data_config_refuses_task_holdout_content_overlap() -> None:
    """Current default DataConfig enforces task_holdout_content_disjoint (fail-closed)."""
    cfg = DataConfig()
    assert cfg.refuse_task_holdout_content_overlap is True
    assert DataConfig.legacy_v5().refuse_task_holdout_content_overlap is False


def test_a_copy_under_another_path_is_caught_by_the_content_digest() -> None:
    config = DataConfig.legacy_v5()
    mixture = build_mixture({"bigcode/commitpackft": [commitpackft_row(i) for i in range(8)]},
                            config=config)
    rows = list(mixture.rows)
    held = next(r for r in rows if config.is_held_out_family(r.family_id))
    trained = next(r for r in rows if not config.is_held_out_family(r.family_id))
    moved = replace(trained, identity_key="other/repo::elsewhere.py", dedupe_text=held.dedupe_text)
    others = [r for r in rows if r.row_id != trained.row_id]
    split_of = {r.row_id: "train" for r in rows}
    overlap = task_holdout_overlap([*others, moved], split_of=split_of, config=config)
    assert overlap[moved.row_id] == ("content_digest",)


def test_default_v6_build_partitions_commitpackft_and_passes_the_overlap_gate() -> None:
    config = DataConfig()
    assert config.refuse_task_holdout_content_overlap is True
    assert config.commitpackft_repo_partition is True
    assert DataConfig.legacy_v5().refuse_task_holdout_content_overlap is False
    assert DataConfig.legacy_v5().commitpackft_repo_partition is False

    corpus = {
        "bigcode/commitpackft": [
            commitpackft_row(i, repo=f"org/project_{i}") for i in range(40)
        ]
    }
    report, mixture = _split(corpus, config)
    by_family = {
        fam: [r for r in mixture.rows if r.family_id == fam]
        for fam in ("code.language_id", "code.commit_intent", "code.change_scope")
    }
    assert all(by_family.values()), "all three commitpackft families must be non-empty"

    split_of = {a.row_id: a.split for a in report.assignments}
    kept = [r for rows in report.rows_by_split.values() for r in rows]
    assert task_holdout_overlap(kept, split_of=split_of, config=config) == {}
    assert isinstance(report.task_holdout_content_disjoint, Ran)
    assert report.task_holdout_content_disjoint.passed
    assert report.task_holdout_content_disjoint.value == 0
    assert isinstance(report.content_disjoint_families, Ran)
    assert report.content_disjoint_families.passed
    assert isinstance(report.status, Ran) and report.status.passed


def test_default_v6_status_fails_closed_on_identity_cluster_or_digest_overlap() -> None:
    from qd_data.split import CLUSTER_KEY_METADATA

    config = DataConfig()
    corpus = {
        "bigcode/commitpackft": [
            commitpackft_row(i, repo=f"org/project_{i}") for i in range(40)
        ]
    }
    mixture = build_mixture(corpus, config=config)
    base_rows = list(mixture.rows)
    base_dedupe = dedupe(base_rows, config=config)
    base_report = split(base_dedupe, config=config)
    held = next(r for r in base_rows if r.family_id == "code.language_id")
    # Pick a trained row that lands in a training split (train or val).
    train_ids = {a.row_id for a in base_report.assignments if a.split in ("train", "val")}
    trained = next(
        r for r in base_rows
        if r.row_id in train_ids and r.family_id == "code.commit_intent"
    )
    others = [r for r in base_rows if r.row_id not in (held.row_id, trained.row_id)]

    # 1. Shared identity_key
    leak_identity = replace(trained, identity_key=held.identity_key)
    # Since the train's within-repo dedupe (#53/#71/#90), a row sharing the held-out row's
    # identity_key is one unit with it and dedupe keeps only the held-out row, so the leak never
    # reaches split. That is pinned here; split's own check is then fed the leak past dedupe,
    # as case 3 does.
    deduped_id = dedupe([*others, held, leak_identity], config=config)
    assert held.row_id in {r.row_id for r in deduped_id.kept}
    assert leak_identity.row_id in deduped_id.dropped_row_ids
    rep_id = split(replace(base_dedupe, kept=(*others, held, leak_identity)), config=config)
    assert isinstance(rep_id.status, Ran) and not rep_id.status.passed
    assert "task_holdout_content_disjoint" in rep_id.status.detail

    # 2. Shared cluster_key
    held_cluster = replace(held, metadata={**held.metadata, CLUSTER_KEY_METADATA: "fn::shared"})
    leak_cluster = replace(
        trained, metadata={**trained.metadata, CLUSTER_KEY_METADATA: "fn::shared"}
    )
    rep_cl = split(dedupe([*others, held_cluster, leak_cluster], config=config), config=config)
    assert isinstance(rep_cl.status, Ran) and not rep_cl.status.passed
    assert "task_holdout_content_disjoint" in rep_cl.status.detail

    # 3. Shared dedupe_text digest (under a different repo and path, bypassing dedupe via
    # replace() on base_dedupe so split()'s own check is exercised directly).
    leak_digest = replace(
        trained,
        identity_key="org/other::copied.py",
        dedupe_text=held.dedupe_text,
    )
    rep_dig = split(replace(base_dedupe, kept=(*others, held, leak_digest)), config=config)
    assert isinstance(rep_dig.status, Ran) and not rep_dig.status.passed
    assert "task_holdout_content_disjoint" in rep_dig.status.detail
