"""``real_tokenizer_pipeline.rederive_split_after_exclusions`` (Fable's ruling 4, approved by the
owner 2026-11-10).

``split`` computed its post-conditions over the pre-exclusion rows, and the exclusion list and
the contrast rows then changed train without re-checking: the v6 rebuild's manifest said
``composed_file_near_duplicate_disjoint`` failed on 68 offenders, every one a train row the same
build had excluded (GAP-PIPELINE-SPLIT-STATUS-COMPUTED-BEFORE-EXCLUSIONS-2026-11-10). Pinned here,
on the composed-file fixtures of ``test_composed_file_near_duplicates.py``: an excluded offender
gives ``ran, passed``; an offender that stayed, or one a contrast row brings in, still fails; a
row that would move split, or a val change, is refused; nothing applied returns the report itself.

Every test fails on the pre-change code: the function does not exist. Torch-free.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
from data_fixtures import code_body

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import real_tokenizer_pipeline as pipeline

from qd_data.config import DataConfig
from qd_data.dedupe import dedupe
from qd_data.rows import DataRow, GoldAnswer
from qd_data.schema import ChoiceSlot, Request
from qd_data.split import SplitReport, assign_repo, split
from qd_train.tristate import Ran

CONFIG = DataConfig()


def _block(path: str, body: str) -> str:
    plus = "\n".join("+" + line for line in body.splitlines())
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -0,0 +1,40 @@\n{plus}\n"


def _row(row_id: str, *, repo: str, text: str) -> DataRow:
    family = "code.defect_class"
    return DataRow(
        row_id=row_id, source_id="qd-mutate/commitpackft", host="local", family_id=family,
        repo_key=repo, identity_key=f"{repo}::{row_id}", licence_id="mit",
        obligations=("attribution",),
        request=Request(
            task=family, context=text.encode("utf-8"), question="q?",
            slots=(ChoiceSlot(name="implements_claim", options=("yes", "no")),),
            example_id=row_id,
        ),
        gold=(GoldAnswer(slot_name="implements_claim", value="yes"),),
        dedupe_text=text,
    )


def _repo_in(split_name: str, prefix: str) -> str:
    for i in range(2000):
        repo = f"{prefix}{i:04d}"
        got = assign_repo(
            repo, seed=CONFIG.seed, train_fraction=CONFIG.train_fraction,
            val_fraction=CONFIG.val_fraction,
        )
        if got == split_name:
            return repo
    raise AssertionError(f"no repo reached {split_name}")


def _near_copy(body: str) -> str:
    lines = body.splitlines()
    lines[7] = lines[7] + "  # touched"
    return "\n".join(lines)


def _composed(tag: str, files: dict[str, str]) -> str:
    return "".join(_block(f"{tag}/{p}", b) for p, b in files.items())


TRAIN, TRAIN2 = _repo_in("train", "org/t"), _repo_in("train", "org/u")
VAL = _repo_in("val", "org/v")
FILES = {f"f{i}.py": code_body(f"unit{i}", lines=40) for i in range(4)}
CLEAN = {f"g{i}.py": code_body(f"clean{i}", lines=40) for i in range(4)}


def _pre() -> tuple[SplitReport, object]:
    """A forked composed train row (offender), a clean composed train row, and the val row
    its file forks."""
    rows = [
        _row("offender", repo=TRAIN, text=_composed("a", FILES)),
        _row("clean", repo=TRAIN2, text=_composed("b", CLEAN)),
        _row("single-val", repo=VAL, text=_block("lib/other.py", _near_copy(FILES["f2.py"]))),
    ]
    report = dedupe(rows, config=CONFIG)
    return split(report, config=CONFIG), report


def _without(pre: SplitReport, row_id: str) -> SplitReport:
    train = tuple(r for r in pre.rows_by_split["train"] if r.row_id != row_id)
    return dataclasses.replace(pre, rows_by_split={**pre.rows_by_split, "train": train})


def _composed_check(report: SplitReport) -> Ran:
    check = report.composed_file_near_duplicate_disjoint
    assert isinstance(check, Ran), check
    return check


def test_the_fixture_fails_before_any_exclusion() -> None:
    pre, _ = _pre()
    assert _composed_check(pre).passed is False
    assert pre.status.to_json()["passed"] is False


def test_an_excluded_offender_gives_ran_and_passed() -> None:
    pre, dedupe_report = _pre()
    post = _without(pre, "offender")
    assert _composed_check(post).passed is False, "the defect: post carries pre's check"
    got = pipeline.rederive_split_after_exclusions(
        pre, post, dedupe_report=dedupe_report, config=CONFIG
    )
    check = _composed_check(got)
    assert check.passed is True, check
    assert got.status.to_json()["passed"] is True
    assert got.rows_by_split is post.rows_by_split, "the rows are post's, untouched"
    assert {a.row_id for a in got.assignments} == {"clean", "single-val"}


def test_an_offender_that_stayed_still_fails() -> None:
    pre, dedupe_report = _pre()
    got = pipeline.rederive_split_after_exclusions(
        pre, _without(pre, "clean"), dedupe_report=dedupe_report, config=CONFIG
    )
    assert _composed_check(got).passed is False
    assert got.status.to_json()["passed"] is False


def test_an_offender_a_contrast_row_brings_in_fails() -> None:
    pre, dedupe_report = _pre()
    post = _without(pre, "offender")
    contrast = _row("contrast-1", repo=TRAIN, text=_composed("c", FILES))
    post = dataclasses.replace(
        post,
        rows_by_split={**post.rows_by_split, "train": (*post.rows_by_split["train"], contrast)},
    )
    got = pipeline.rederive_split_after_exclusions(
        pre, post, dedupe_report=dedupe_report, config=CONFIG
    )
    check = _composed_check(got)
    assert check.passed is False and "contrast-1" in check.detail, check


def test_a_row_that_would_move_split_is_refused() -> None:
    pre, dedupe_report = _pre()
    stray = _row("stray", repo=VAL, text=_composed("d", CLEAN))  # planned into val, held in train
    post = dataclasses.replace(
        pre, rows_by_split={**pre.rows_by_split, "train": (*pre.rows_by_split["train"], stray)}
    )
    with pytest.raises(SystemExit, match="would move split"):
        pipeline.rederive_split_after_exclusions(
            pre, post, dedupe_report=dedupe_report, config=CONFIG
        )


def test_a_val_change_is_refused() -> None:
    pre, dedupe_report = _pre()
    post = dataclasses.replace(pre, rows_by_split={**pre.rows_by_split, "val": ()})
    with pytest.raises(SystemExit, match="the val split changed"):
        pipeline.rederive_split_after_exclusions(
            pre, post, dedupe_report=dedupe_report, config=CONFIG
        )


def test_nothing_applied_returns_the_report_itself() -> None:
    pre, dedupe_report = _pre()
    assert pipeline.rederive_split_after_exclusions(
        pre, pre, dedupe_report=dedupe_report, config=CONFIG
    ) is pre
