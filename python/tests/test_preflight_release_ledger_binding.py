"""`make preflight-release` reaches the `ledger_binding` check
(GAP-W7A-LEDGER-BINDING-CHECK-NOT-WIRED-INTO-PREFLIGHT-RELEASE-2026-10-18).

The check is a line of `qd-release-check check` (crates/qd-preflight/tests/release_check_binding.rs
pins its verdicts), so the wiring is that the target's release-check step runs the `check`
subcommand over the release and the replay results. This pins that, and that an unset RELEASE_DIR
is NotRun rather than a pass, so no path through the target skips the line.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _make(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["make", "-n", "-f", str(REPO / "Makefile"), "preflight-release", *args],
        cwd=REPO, capture_output=True, text=True, check=False,
    )


def test_the_release_check_step_runs_check_over_the_release_and_results() -> None:
    proc = _make(
        "RELEASE_DIR=/rel", "REPLAY_RESULTS=/results.jsonl", "MIN_ANSWERED=3",
        "GATES_VIA_MAKE_CMD=true", "FT_LEDGER=/ft-ledger.jsonl",
    )
    assert proc.returncode == 0, proc.stderr
    expected = '--bin qd-release-check -- check --release "/rel" --results "/results.jsonl"'
    assert expected in proc.stdout
    assert "--min-answered \"3\"" in proc.stdout


def test_an_unset_release_dir_is_notrun_not_a_skipped_check() -> None:
    proc = _make("GATES_VIA_MAKE_CMD=true", "MIN_ANSWERED=3", "REPLAY_RESULTS=/r")
    assert "RELEASE_DIR is not set" in proc.stdout, proc.stdout


def test_the_release_check_step_passes_the_ft_ledger_and_an_optional_train_manifest() -> None:
    """The `train_manifest_file` check (card ft-c5ea3e71, item 6's caller) needs the ledger the
    release was exported with: FT_LEDGER is required (unset is NotRun), TRAIN_MANIFEST is an
    optional override of the path the release records."""
    base = [
        "RELEASE_DIR=/rel", "REPLAY_RESULTS=/results.jsonl", "MIN_ANSWERED=3",
        "GATES_VIA_MAKE_CMD=true",
    ]
    proc = _make(*base, "FT_LEDGER=/ft-ledger.jsonl")
    assert proc.returncode == 0, proc.stderr
    assert '--ft-ledger "/ft-ledger.jsonl"' in proc.stdout
    assert "--train-manifest" not in proc.stdout
    proc = _make(*base, "FT_LEDGER=/ft-ledger.jsonl", "TRAIN_MANIFEST=/tm.json")
    assert '--train-manifest "/tm.json"' in proc.stdout


def test_an_unset_ft_ledger_is_notrun_and_a_notrun_fails_the_whole_target() -> None:
    proc = _make(
        "RELEASE_DIR=/rel", "REPLAY_RESULTS=/r", "MIN_ANSWERED=3", "GATES_VIA_MAKE_CMD=true"
    )
    assert "FT_LEDGER is not set" in proc.stdout, proc.stdout
    # The tally: a step that exits NOT_RUN (3) sets notrun, and the target then exits NOT_RUN
    # (non-zero) with a RESULT line that says it is not a pass.
    assert "RESULT: NotRun" in proc.stdout
    assert "This is not a pass" in proc.stdout
    assert "exit 3; fi" in proc.stdout
