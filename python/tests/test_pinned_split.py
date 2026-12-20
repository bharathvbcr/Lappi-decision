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


def test_same_repo_commits_and_defect_class_share_split_and_pass_repo_disjoint() -> None:
    from qd_data.decisions import TypedDecisionRow, pool_data_config, rewrite_typed_decision
    from qd_data.rows import DataRow, GoldAnswer
    from qd_data.schema import ChoiceSlot, Request
    from qd_train.tristate import Ran

    config = pool_data_config()
    commits = [
        rewrite_typed_decision(
            TypedDecisionRow(
                example_id=f"commit-type:alice/repo:{sha}",
                source_id="lappi/own-commits",
                family_id="gitpulse.commit_type",
                stratum="gitpulse.commit_type/feat",
                split="train",
                group_key="alice/repo",
                licence="owner-granted",
                context=f"diff --git a/f{i}.py b/f{i}.py\n+val_{i} = {i}\n",
                slot_name="commit_type",
                options=("feat", "fix"),
                gold_option="feat",
                gold_noul=False,
                label_basis="by_construction",
            ),
            family_id="gitpulse.commit_type",
            index=i,
            config=config,
        )
        for i, sha in enumerate(("111111111111", "222222222222"))
    ]
    defect_row = DataRow(
        row_id="defect:alice/repo:a.py:0",
        source_id="bharathvbcr/own-repositories",
        host="local",
        family_id="code.defect_class",
        repo_key="alice/repo",
        identity_key="alice/repo::a.py",
        licence_id="owner-granted",
        obligations=(),
        request=Request(
            task="code.defect_class",
            context=b"def check():\n    return 42\n",
            question="Which defect?",
            slots=(ChoiceSlot(name="defect", options=("none", "bug")),),
            example_id="defect:alice/repo:a.py:0",
        ),
        gold=(GoldAnswer(slot_name="defect", value="none"),),
        dedupe_text="def check():\n    return 42\n",
    )
    report = split(dedupe([*commits, defect_row], config=config), config=config)
    splits = {a.repo_split for a in report.assignments}
    expected = assign_repo(
        "alice/repo",
        seed=config.seed,
        train_fraction=config.train_fraction,
        val_fraction=config.val_fraction,
    )
    assert splits == {expected}
    assert isinstance(report.repo_disjoint, Ran) and report.repo_disjoint.passed is True


@pytest.mark.parametrize(
    ("train_key", "val_key"),
    [
        ("decision:commit-type:alice/repo@111111111111",
         "decision:commit-type:alice/repo@222222222222"),
        ("gitpulse.commit_type-train:alice/repo@111111111111",
         "gitpulse.commit_type-val:alice/repo@222222222222"),
        ("alice/repo", "gitpulse.commit_type-val:alice/repo"),
    ],
)
def test_adversarial_same_canonical_repo_across_splits_fails_repo_disjoint(
    train_key: str, val_key: str
) -> None:
    from qd_data.rows import DataRow, GoldAnswer
    from qd_data.schema import ChoiceSlot, Request
    from qd_train.tristate import Ran

    config = DataConfig()

    def _adv_row(row_id: str, repo_key: str, pinned: str, body: str) -> DataRow:
        return DataRow(
            row_id=row_id,
            source_id="lappi/own-commits",
            host="local",
            family_id="gitpulse.commit_type",
            repo_key=repo_key,
            identity_key=f"{repo_key}::{row_id}",
            licence_id="owner-granted",
            obligations=(),
            request=Request(
                task="gitpulse.commit_type",
                context=body.encode("utf-8"),
                question="q?",
                slots=(ChoiceSlot(name="commit_type", options=("feat", "fix")),),
                example_id=row_id,
            ),
            gold=(GoldAnswer(slot_name="commit_type", value="feat"),),
            dedupe_text=body,
            metadata={PINNED_SPLIT_KEY: pinned},
        )

    rows = [
        _adv_row("r-train", train_key, "train", "alpha beta gamma delta epsilon zeta"),
        _adv_row("r-val", val_key, "val", "one two three four five six seven"),
    ]
    report = split(dedupe(rows, config=config), config=config)
    assert isinstance(report.repo_disjoint, Ran)
    assert report.repo_disjoint.passed is False
    assert "alice/repo" in report.repo_disjoint.detail
