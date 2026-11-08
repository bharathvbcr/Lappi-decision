"""`--ft-ledger` and `--train-manifest` reach `qd-release-check check` from `make preflight-release`
and `tools/release_replay.sh`.

Lane wB's `train_manifest_file` check (`qd_export::verify_release_train_manifest`) reads both flags
of `check`. FT_LEDGER is required with no default: unset is NotRun (exit 3) before anything runs,
never a flag silently left off. TRAIN_MANIFEST is an optional override (the release records the
path), passed as `--train-manifest` only when set. Set values are passed verbatim.

Observed, not read off the text: make expands the real `RELEASE_CHECK_CMD` and it runs with a
stand-in `cargo` that records the argv it was given; the script is run end to end behind a wrapper
that logs the argv of `check` (see ``_check_wrapper`` in test_release_replay_flow).
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest
from test_release_replay_flow import _run, _val_rows

REPO = Path(__file__).resolve().parents[2]
MAKEFILE = REPO / "Makefile"

SHOW = """\
sq := '
sqesc := '\\''
show:
\t@printf '%s\\n' '$(subst $(sq),$(sqesc),$(RELEASE_CHECK_CMD))'
"""

BASE = ("RELEASE_DIR=/rel", "REPLAY_RESULTS=/r.jsonl", "MIN_ANSWERED=3")


def _cmd(tmp_path: Path, *make_args: str) -> str:
    show = tmp_path / "show.mk"
    show.write_text(SHOW, encoding="utf-8")
    done = subprocess.run(
        ["make", "-f", str(MAKEFILE), "-f", str(show), "--no-print-directory", "-s",
         *BASE, *make_args, "show"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _run_cmd(tmp_path: Path, cmd: str) -> tuple[subprocess.CompletedProcess[str], Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    log = tmp_path / "cargo-argv.log"
    cargo = bindir / "cargo"
    # one argument per line, so a value with a space stays one argument
    cargo.write_text(f'#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a" >> {log}; done\n',
                     encoding="utf-8")
    cargo.chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    done = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, timeout=60,
                          check=False, env=env)
    return done, log


@pytest.mark.parametrize("given", [("TRAIN_MANIFEST=/t.json",), ()])
def test_an_unset_ft_ledger_is_notrun_and_cargo_is_never_run(
    tmp_path: Path, given: tuple[str, ...]
) -> None:
    done, log = _run_cmd(tmp_path, _cmd(tmp_path, *given))
    assert done.returncode == 3, (done.stdout, done.stderr)
    assert "FT_LEDGER is not set" in done.stdout
    assert not log.exists(), "the check must not run with a flag left off"


def test_an_unset_train_manifest_is_not_an_error_and_the_flag_is_left_off(tmp_path: Path) -> None:
    done, log = _run_cmd(tmp_path, _cmd(tmp_path, "FT_LEDGER=/l.jsonl"))
    assert done.returncode == 0, (done.stdout, done.stderr)
    argv = log.read_text("utf-8").splitlines()
    assert argv[argv.index("--ft-ledger") + 1] == "/l.jsonl"
    assert "--train-manifest" not in argv


def test_both_set_are_passed_to_check_verbatim(tmp_path: Path) -> None:
    done, log = _run_cmd(
        tmp_path, _cmd(tmp_path, "FT_LEDGER=/led ger.jsonl", "TRAIN_MANIFEST=/t.json")
    )
    assert done.returncode == 0, (done.stdout, done.stderr)
    argv = log.read_text("utf-8").splitlines()
    assert argv[argv.index("--ft-ledger") + 1] == "/led ger.jsonl"
    assert argv[argv.index("--train-manifest") + 1] == "/t.json"
    assert argv[argv.index("check") - 1] == "--"


def test_release_replay_passes_both_flags_to_check(
    tmp_path: Path, release_check_bin: Path
) -> None:
    done = _run(tmp_path, release_check_bin, _val_rows(4), "3")
    logged = (tmp_path / "check-argv.log").read_text("utf-8").splitlines()
    checks = [ln for ln in logged if ln.startswith("check ")]
    assert len(checks) == 1, (logged, done.stdout, done.stderr)
    argv = shlex.split(checks[0])
    assert argv[argv.index("--ft-ledger") + 1] == str(tmp_path / "ft-ledger.jsonl")
    assert argv[argv.index("--train-manifest") + 1] == str(tmp_path / "rel" / "train-manifest.json")


def test_release_replay_without_ft_ledger_is_notrun_and_runs_nothing(
    tmp_path: Path, release_check_bin: Path
) -> None:
    done = _run(tmp_path, release_check_bin, _val_rows(4), "3", drop="FT_LEDGER")
    assert done.returncode == 3, (done.stdout, done.stderr)
    assert "FT_LEDGER is not set" in done.stdout
    assert not (tmp_path / "check-argv.log").exists()


def test_release_replay_without_train_manifest_runs_and_leaves_the_flag_off(
    tmp_path: Path, release_check_bin: Path
) -> None:
    done = _run(tmp_path, release_check_bin, _val_rows(4), "3", drop="TRAIN_MANIFEST")
    checks = [ln for ln in (tmp_path / "check-argv.log").read_text("utf-8").splitlines()
              if ln.startswith("check ")]
    assert len(checks) == 1, (done.stdout, done.stderr)
    argv = shlex.split(checks[0])
    assert argv[argv.index("--ft-ledger") + 1] == str(tmp_path / "ft-ledger.jsonl")
    assert "--train-manifest" not in argv


@pytest.mark.parametrize("name", ["RELEASE_DIR", "VAL_ROWS", "MIN_ANSWERED", "REPLAY_RESULTS",
                                  "SOCKET", "FT_LEDGER"])
@pytest.mark.parametrize("blank", [" ", "\t", "  \t "])
def test_release_replay_reads_a_whitespace_only_required_value_as_unset(
    tmp_path: Path, name: str, blank: str
) -> None:
    # Before the fix a blank FT_LEDGER passed `need` and failed after steps 1-3 had run.
    env = {**os.environ, "RELEASE_DIR": "/rel", "VAL_ROWS": "/v", "MIN_ANSWERED": "3",
           "REPLAY_RESULTS": "/r", "SOCKET": "/s", "FT_LEDGER": "/l", name: blank}
    done = subprocess.run(["bash", str(REPO / "tools" / "release_replay.sh")], env=env,
                          capture_output=True, text=True, timeout=60, check=False, cwd=tmp_path)
    assert done.returncode == 3, (done.stdout, done.stderr)
    assert f"{name} is not set" in done.stdout


def test_release_replay_leaves_the_flag_off_for_a_whitespace_only_train_manifest(
    tmp_path: Path, release_check_bin: Path
) -> None:
    done = _run(tmp_path, release_check_bin, _val_rows(4), "3", set_env={"TRAIN_MANIFEST": "  "})
    checks = [ln for ln in (tmp_path / "check-argv.log").read_text("utf-8").splitlines()
              if ln.startswith("check ")]
    assert len(checks) == 1, (done.stdout, done.stderr)
    assert "--train-manifest" not in shlex.split(checks[0])
