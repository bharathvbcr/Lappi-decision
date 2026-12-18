"""``bigcode/commitpackft`` is partitioned by repository between ``code.language_id``
and ``{code.commit_intent, code.change_scope}`` (Q13, M12).

GAP-PORTED-HELDOUT-FAMILY-CONTENT-OVERLAPS-TRAIN: previously one commitpackft row fed
both trained code families and the held-out ``code.language_id`` family, so replay drawn
from training shards overlapped held-out content on 222 of 234 rows. Partitioning by
``repo_key`` (never commit or row) keeps held-out and trained commitpackft families
content-disjoint while still allowing ``code.commit_intent`` and ``code.change_scope``
to share repositories.
"""

from __future__ import annotations

import dataclasses

import pytest
from data_fixtures import commitpackft_repo_for, commitpackft_row

from qd_data.config import DataConfig
from qd_data.dedupe import dedupe
from qd_data.loaders import CommitPackFtRow
from qd_data.mixture import RowRefused, build_mixture, rewrite_commitpackft
from qd_data.split import (
    COMMITPACKFT_CONTENT_DISJOINT_PAIRS,
    COMMITPACKFT_HELD_OUT_FAMILY,
    COMMITPACKFT_LANGUAGE_ID_REPO_FRACTION,
    COMMITPACKFT_REPO_FAMILIES,
    COMMITPACKFT_TRAINED_FAMILIES,
    CONTENT_DISJOINT_FAMILIES,
    commitpackft_repo_families,
    content_disjoint_families,
    split,
)
from qd_train.tristate import Ran


def _commitpackft_rows(n_repos: int = 40, per_repo: int = 2) -> list[CommitPackFtRow]:
    """Several commits per repository, over many repositories."""
    out: list[CommitPackFtRow] = []
    idx = 0
    for r in range(n_repos):
        repo = f"org/repo_{r:03d}"
        for c in range(per_repo):
            out.append(
                commitpackft_row(
                    idx,
                    repo=repo,
                    path=f"src/file_{r}_{c}.py",
                )
            )
            idx += 1
    return out


def test_the_commitpackft_partition_parameters_are_pinned() -> None:
    """0.2: proposed Q13 share (matching SQuAD's 0.2). Moving it re-partitions the
    held-out code.language_id set, so it must show up as a changed test."""
    assert COMMITPACKFT_LANGUAGE_ID_REPO_FRACTION == 0.2
    assert COMMITPACKFT_HELD_OUT_FAMILY == "code.language_id"
    assert COMMITPACKFT_TRAINED_FAMILIES == ("code.commit_intent", "code.change_scope")
    assert COMMITPACKFT_REPO_FAMILIES == (
        "code.language_id",
        "code.commit_intent",
        "code.change_scope",
    )
    assert frozenset(("code.language_id", "code.commit_intent")) in CONTENT_DISJOINT_FAMILIES
    assert frozenset(("code.language_id", "code.change_scope")) in CONTENT_DISJOINT_FAMILIES
    assert frozenset(("code.commit_intent", "code.change_scope")) not in CONTENT_DISJOINT_FAMILIES
    assert len(COMMITPACKFT_CONTENT_DISJOINT_PAIRS) == 2


def test_the_repo_decides_the_family_group_and_is_stable() -> None:
    seed = DataConfig().seed
    assert commitpackft_repo_families("acme/widget", seed=seed) == commitpackft_repo_families(
        "acme/widget", seed=seed
    )
    share = (
        sum(
            commitpackft_repo_families(f"org/r{i}", seed=seed) == (COMMITPACKFT_HELD_OUT_FAMILY,)
            for i in range(4000)
        )
        / 4000
    )
    assert share == pytest.approx(COMMITPACKFT_LANGUAGE_ID_REPO_FRACTION, abs=0.02)
    with pytest.raises(ValueError, match="empty repo_key"):
        commitpackft_repo_families("   ", seed=seed)


def test_no_repo_identity_or_context_crosses_between_language_id_and_trained_families() -> None:
    config = DataConfig()
    raws = _commitpackft_rows()
    mixture = build_mixture({"bigcode/commitpackft": raws}, config=config)
    assert isinstance(mixture.status, Ran) and mixture.status.passed, mixture.status

    by_family: dict[str, list] = {f: [] for f in COMMITPACKFT_REPO_FAMILIES}
    for r in mixture.rows:
        by_family[r.family_id].append(r)
    assert all(by_family.values()), "all three commitpackft families must be built"

    # code.commit_intent and code.change_scope share repositories by design.
    assert {r.repo_key for r in by_family["code.commit_intent"]} == {
        r.repo_key for r in by_family["code.change_scope"]
    }

    # Neither trained family shares repo_key, identity_key, or context with code.language_id.
    for trained_fam in COMMITPACKFT_TRAINED_FAMILIES:
        for key in (
            lambda r: r.repo_key,
            lambda r: r.identity_key,
            lambda r: r.request.context,
        ):
            assert not {key(r) for r in by_family[COMMITPACKFT_HELD_OUT_FAMILY]} & {
                key(r) for r in by_family[trained_fam]
            }

    # Routed, not refused: the other group's rows are not data-quality losses.
    assert "commitpackft_repo_reserved_for_other_family" not in mixture.refusals.get(
        "bigcode/commitpackft", {}
    )
    for fam in COMMITPACKFT_REPO_FAMILIES:
        cov = mixture.family_coverage[fam]
        assert isinstance(cov, Ran)
        assert cov.n == cov.n_total == len(by_family[fam])
        assert "routed to another family by design" in cov.detail

    report = split(dedupe(list(mixture.rows), config=config), config=config)
    assert isinstance(report.content_disjoint_families, Ran)
    assert report.content_disjoint_families.passed
    assert isinstance(report.task_holdout_content_disjoint, Ran)
    assert report.task_holdout_content_disjoint.passed
    assert report.task_holdout_content_disjoint.value == 0
    assert isinstance(report.status, Ran) and report.status.passed


@pytest.mark.parametrize("trained_family", COMMITPACKFT_TRAINED_FAMILIES)
def test_an_unpartitioned_row_crossing_into_language_id_fails_split_checks(
    trained_family: str,
) -> None:
    """The split-level check catches unpartitioned rows that bypassed mixture routing."""
    config = DataConfig()
    repo = commitpackft_repo_for(trained_family, stem="org/leak")
    raw = commitpackft_row(100, repo=repo)
    trained_row = rewrite_commitpackft(
        raw,
        family_id=trained_family,
        index=0,
        config=config,
        decoy_message="an unrelated commit message",
    )
    leaked = dataclasses.replace(
        trained_row,
        family_id=COMMITPACKFT_HELD_OUT_FAMILY,
        row_id=f"cpft:code.language_id:{raw.commit}:leak",
    )
    state = content_disjoint_families([trained_row, leaked])
    assert isinstance(state, Ran) and not state.passed
    for label in ("repo_key", "identity_key", "context"):
        assert label in state.detail

    background = list(
        build_mixture(
            {"bigcode/commitpackft": _commitpackft_rows(n_repos=40, per_repo=1)},
            config=config,
        ).rows
    )
    report = split(dedupe([*background, trained_row, leaked], config=config), config=config)
    assert isinstance(report.content_disjoint_families, Ran)
    assert not report.content_disjoint_families.passed
    assert isinstance(report.status, Ran) and not report.status.passed
    assert "content_disjoint_families" in report.status.detail


def test_rewrite_commitpackft_refuses_a_repo_owned_by_the_other_group() -> None:
    """Fail closed for a caller that reaches rewrite_commitpackft without build_mixture."""
    config = DataConfig()
    held_repo = commitpackft_repo_for(COMMITPACKFT_HELD_OUT_FAMILY, stem="org/held")
    trained_repo = commitpackft_repo_for("code.commit_intent", stem="org/trained")

    held_raw = commitpackft_row(1, repo=held_repo)
    for trained_fam in COMMITPACKFT_TRAINED_FAMILIES:
        with pytest.raises(RowRefused) as exc:
            rewrite_commitpackft(
                held_raw,
                family_id=trained_fam,
                index=0,
                config=config,
                decoy_message="another commit message",
            )
        assert exc.value.reason_code == "commitpackft_repo_reserved_for_other_family"
    assert (
        rewrite_commitpackft(
            held_raw, family_id=COMMITPACKFT_HELD_OUT_FAMILY, index=0, config=config
        ).family_id
        == COMMITPACKFT_HELD_OUT_FAMILY
    )

    trained_raw = commitpackft_row(2, repo=trained_repo)
    with pytest.raises(RowRefused) as exc:
        rewrite_commitpackft(
            trained_raw, family_id=COMMITPACKFT_HELD_OUT_FAMILY, index=0, config=config
        )
    assert exc.value.reason_code == "commitpackft_repo_reserved_for_other_family"
    assert (
        rewrite_commitpackft(
            trained_raw,
            family_id="code.commit_intent",
            index=0,
            config=config,
            decoy_message="another commit message",
        ).family_id
        == "code.commit_intent"
    )
    assert (
        rewrite_commitpackft(
            trained_raw, family_id="code.change_scope", index=0, config=config
        ).family_id
        == "code.change_scope"
    )
