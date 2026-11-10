"""``qd_train.ledger._git_commit`` leaves out only the ledger file the row is appended to.

GAP-V5-BUILD-ROW-DIRTY-FROM-UNTRACKED-LEDGER-2026-10-03: a recorder's ``started`` row creates or
extends its ledger, so before this every ``completed`` row in a repo ledger read ``-dirty`` from
its own output (the 2026-11-10 parity build: started row clean, completed row 240 ms later
``-dirty``, the ledger the only path in ``git status``). Mirrored by Rust
``qd_train::ledger::git_commit`` (crates/qd-train/tests/git_commit_own_ledger.rs).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from qd_train.ledger import (  # noqa: E402
    Environment,
    Ledger,
    Protocol,
    RunRecorder,
    _git_commit,
)

_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=_ENV,
    ).stdout.strip()


def _repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    (repo / "ledger").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "code.txt").write_text("code\n", encoding="utf-8")
    _git(repo, "add", "code.txt")
    _git(repo, "commit", "-q", "-m", "c")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_the_rows_own_untracked_ledger_does_not_make_it_dirty(tmp_path: Path) -> None:
    repo, head = _repo(tmp_path)
    ledger = repo / "ledger" / "x.jsonl"
    ledger.write_text("{}\n", encoding="utf-8")
    assert _git_commit(repo, writing=ledger) == head
    assert _git_commit(repo) == f"{head}-dirty", "unchanged without writing="


def test_the_rows_own_tracked_ledger_with_appended_rows_does_not_make_it_dirty(
    tmp_path: Path,
) -> None:
    repo, _ = _repo(tmp_path)
    ledger = repo / "ledger" / "x.jsonl"
    ledger.write_text("{}\n", encoding="utf-8")
    _git(repo, "add", "ledger/x.jsonl")
    _git(repo, "commit", "-q", "-m", "ledger")
    head = _git(repo, "rev-parse", "HEAD")
    ledger.write_text("{}\n{}\n", encoding="utf-8")
    assert _git_commit(repo, writing=ledger) == head


def test_any_other_change_still_marks_the_row_dirty(tmp_path: Path) -> None:
    repo, head = _repo(tmp_path)
    ledger = repo / "ledger" / "x.jsonl"
    ledger.write_text("{}\n", encoding="utf-8")
    (repo / "ledger" / "y.jsonl").write_text("{}\n", encoding="utf-8")
    assert _git_commit(repo, writing=ledger) == f"{head}-dirty"
    (repo / "ledger" / "y.jsonl").unlink()
    assert _git_commit(repo, writing=ledger) == head
    (repo / "code.txt").write_text("changed\n", encoding="utf-8")
    assert _git_commit(repo, writing=ledger) == f"{head}-dirty"


def test_a_ledger_outside_the_repository_excludes_nothing(tmp_path: Path) -> None:
    repo, head = _repo(tmp_path)
    (repo / "ledger" / "x.jsonl").write_text("{}\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere" / "ledger" / "x.jsonl"
    elsewhere.parent.mkdir(parents=True)
    elsewhere.write_text("{}\n", encoding="utf-8")
    assert _git_commit(repo, writing=elsewhere) == f"{head}-dirty"


def test_a_recorder_writing_a_new_ledger_in_a_clean_repo_records_both_rows_clean(
    tmp_path: Path,
) -> None:
    """The case the gap is about, end to end: started row, then completed row, same new file."""
    repo, head = _repo(tmp_path)
    protocol = Protocol(data_snapshot_hash="d" * 64, tokenizer_hash="t" * 64,
                        backbone_commit="standin", recipe_hash="r" * 64, seed=0)
    ledger = Ledger(repo / "ledger" / "runs-x.jsonl")
    with RunRecorder(
        ledger, protocol=protocol, run_kind="eval", repo=repo,
        env=Environment.detect(device="cpu"), wall_clock_s=1.0, cost=None, quick=True,
        quick_reason="test fixture",
    ):
        pass
    rows = ledger.rows(include_started=True)
    assert [r.status for r in rows] == ["started", "completed"]
    assert [r.code_commit for r in rows] == [head, head]
