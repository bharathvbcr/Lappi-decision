"""A source that pins its splits decides the row's split, not the repo hash.

``cais/mmlu`` publishes test/dev/validation splits and ``Source.pinned_splits`` maps them to
ours (test and dev train, validation val); ``general.rewrite_mmlu`` records the result as
``metadata[PINNED_SPLIT_KEY]``. ``split()`` ignored it and hashed every MMLU subject by
``repo_key``, so validation subjects landed in train. A pinned value outside ``SPLITS`` is
refused rather than defaulted.
"""

from __future__ import annotations

import dataclasses

import pytest
from data_fixtures import commitpackft_row

from qd_data.config import SPLITS, DataConfig
from qd_data.dedupe import dedupe
from qd_data.mixture import build_mixture
from qd_data.sources import PINNED_SPLIT_KEY
from qd_data.split import assign_repo, split


def _rows() -> list:
    config = DataConfig()
    mixture = build_mixture(
        {"bigcode/commitpackft": [commitpackft_row(i) for i in range(30)]}, config=config,
        families=["code.commit_intent"],
    )
    return list(mixture.rows)


def _pin(row, value: str):
    return dataclasses.replace(row, metadata={**row.metadata, PINNED_SPLIT_KEY: value})


def test_a_pinned_split_overrides_the_repo_hash() -> None:
    config = DataConfig()
    rows = _rows()
    hashed = {
        r.row_id: assign_repo(r.repo_key, seed=config.seed,
                              train_fraction=config.train_fraction,
                              val_fraction=config.val_fraction)
        for r in rows
    }
    target = next(r for r in rows if hashed[r.row_id] == "train")
    pinned = [_pin(r, "val") if r.row_id == target.row_id else r for r in rows]
    report = split(dedupe(pinned, config=config), config=config)
    where = {a.row_id: a for a in report.assignments}
    assert where[target.row_id].split == "val"
    assert where[target.row_id].repo_split == "val"
    # Unpinned rows are untouched.
    for r in rows:
        if r.row_id != target.row_id:
            assert where[r.row_id].split == hashed[r.row_id]


def test_a_pinned_value_outside_splits_is_refused() -> None:
    config = DataConfig()
    rows = _rows()
    bad = [_pin(rows[0], "validation"), *rows[1:]]
    assert "validation" not in SPLITS
    with pytest.raises(ValueError, match="is not one"):
        split(dedupe(bad, config=config), config=config)


def test_commit_type_and_defect_class_share_own_repos_split_and_pass_repo_disjoint() -> None:
    from qd_data.decisions import rewrite_typed_decision
    from qd_data.defect_class import DEFECT_FAMILY_ID, DefectRow
    from qd_data.loaders import TypedDecisionRow
    from qd_data.mixture import rewrite_defect_class

    config = DataConfig()
    slug = "bharathvbcr/shared-own-repo"
    commit_row = rewrite_typed_decision(
        TypedDecisionRow(
            example_id=f"commit-type:{slug}:111111111111",
            source_id="lappi/own-commits",
            family_id="gitpulse.commit_type",
            stratum="gitpulse.commit_type/feat",
            split="train",
            group_key=slug,
            licence="owner-granted",
            context="diff --git a/src/lib.rs b/src/lib.rs\n+pub fn alpha() -> i32 { 1 }\n",
            slot_name="commit_type",
            options=(
                "feat", "fix", "refactor", "docs", "test", "chore",
                "perf", "build", "ci", "style", "revert",
            ),
            gold_option="feat",
            gold_noul=False,
            label_basis="by_construction",
        ),
        family_id="gitpulse.commit_type",
        index=0,
        config=config,
    )
    defect_row = rewrite_defect_class(
        DefectRow(
            example_id="own-repo-defect-0",
            pool_id="own-swift",
            repo=slug,
            path="src/calc.rs",
            symbol="calc",
            arity=2,
            language="rust",
            mutation_class="logic",
            operator="swap_binop",
            diff=(
                "@@ -1,3 +1,3 @@\n"
                "-fn calc(a: i32, b: i32) -> i32 { a + b }\n"
                "+fn calc(a: i32, b: i32) -> i32 { a - b }\n"
            ),
            diff_span=(3, 3),
            span_refusal=None,
            licence="owner-granted",
        ),
        family_id=DEFECT_FAMILY_ID,
        index=0,
        config=config,
    )
    assert commit_row.repo_key == defect_row.repo_key == slug
    assert PINNED_SPLIT_KEY not in commit_row.metadata
    assert PINNED_SPLIT_KEY not in defect_row.metadata

    report = split(dedupe([commit_row, defect_row], config=config), config=config)
    where = {a.row_id: a for a in report.assignments}
    expected = assign_repo(
        slug,
        seed=config.seed,
        train_fraction=config.train_fraction,
        val_fraction=config.val_fraction,
    )
    assert where[commit_row.row_id].repo_split == expected
    assert where[defect_row.row_id].repo_split == expected
    assert where[commit_row.row_id].repo_split == where[defect_row.row_id].repo_split
    assert report.repo_disjoint.passed is True
