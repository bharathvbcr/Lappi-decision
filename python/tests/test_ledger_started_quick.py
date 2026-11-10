"""A recorder's ``started`` row carries the quick flag the run was constructed with.

Before: the started row was always ``quick: false``, so a run registered as quick (the parity
check's v2: "every leg writes its row with quick = true") wrote one non-quick row per run; the
torch legs' started rows 783deebf and 84d25ece read ``quick: false`` beside quick terminal rows
(Fable's ruling of 2026-11-10 on the parity check). Truncation still marks only the terminal
row: the started row cannot know the run will stop early.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from qd_train.ledger import Environment, Ledger, Protocol, RunRecorder  # noqa: E402

PROTOCOL = Protocol(data_snapshot_hash="d" * 64, tokenizer_hash="t" * 64,
                    backbone_commit="standin", recipe_hash="r" * 64, seed=0)


def _rows(tmp_path: Path, *, quick: bool, reason: str | None) -> list:
    ledger = Ledger(tmp_path / "ledger" / "x.jsonl")
    with RunRecorder(
        ledger, protocol=PROTOCOL, run_kind="eval", repo=REPO,
        env=Environment.detect(device="cpu"), wall_clock_s=1.0, cost=None, quick=quick,
        quick_reason=reason,
    ):
        pass
    return ledger.rows(include_started=True)


def test_a_quick_run_writes_a_quick_started_row(tmp_path: Path) -> None:
    rows = _rows(tmp_path, quick=True, reason="smoke: 60 steps, one seed")
    assert [r.status for r in rows] == ["started", "completed"]
    assert [r.quick for r in rows] == [True, True]
    assert rows[0].quick_reason == "smoke: 60 steps, one seed"


def test_a_full_run_writes_a_full_started_row(tmp_path: Path) -> None:
    rows = _rows(tmp_path, quick=False, reason=None)
    assert [(r.quick, r.quick_reason) for r in rows] == [(False, None), (False, None)]
