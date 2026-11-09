"""Every training launcher that runs under ``tools/mac_heavy.sh`` marks its training jobs.

W3b's serving guard (``mac_heavy.sh``: a job with ``MAC_HEAVY_TRAINING=1`` exits 77 while the qd
daemon's socket answers, 78 when that cannot be determined) guards nothing unless a launcher sets
the marker. Classification of every launcher in ``tools/`` (decided from what each runs):

* ``span_refit_b.sh``  MIXED, per step. ``span-refit-b-fit-c`` / ``-fit-e`` run
  ``span_refit_fit.py``, an LBFGS fit of a head: TRAINING, marked. The two extraction steps
  run a tower forward and the gate step scores: not training, left alone (a caller's own
  exported marker still reaches them).
* ``stress_runner.sh``  not training (it runs the stress suite's cargo tests).
* ``launch_*.sh`` (nine)  not Mac launchers: they start ``rung0_real_run.py --device cuda`` on the
  GH200 box under ``require_driver.sh`` and never invoke ``mac_heavy.sh``, so there is nothing to
  mark; the marker is a ``mac_heavy.sh`` input and means nothing on that box.

The tests observe the environment each job actually receives (a fake python under the real
``mac_heavy.sh``), not the script text.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_qd_serve_launchd import StubDaemon

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools"
SCRIPT = TOOLS / "span_refit_b.sh"
MAIN = "/Users/bharath/Code/research/Lappi-decision"
CODE_REPO = "/Users/bharath/qd-campaign/worktrees/span-pin-8a531e8"

#: Launcher -> classification. A script that invokes mac_heavy.sh and is not here fails the
#: registry test: a new launcher must be classified before it lands.
INVOKES_MAC_HEAVY = {
    "span_refit_b.sh": "mixed: the two fit steps train, the extractions and the gate do not",
    "stress_runner.sh": "not training: the stress suite's cargo tests",
}
TRAINING_STEPS = {"span-refit-b-fit-c", "span-refit-b-fit-e"}
OTHER_STEPS = {"span-refit-b-extract-seed1-val"}

AVG_TRAIN_ROWS = 12000
HIDDEN = 2048


def test_every_launcher_that_invokes_mac_heavy_is_classified() -> None:
    invokes = re.compile(r"mac_heavy\.sh|\$MAC_HEAVY\b")
    found = {
        p.name
        for p in TOOLS.glob("*.sh")
        if p.name != "mac_heavy.sh" and invokes.search(p.read_text("utf-8"))
    }
    assert found == set(INVOKES_MAC_HEAVY), (
        "a launcher now invokes (or no longer invokes) tools/mac_heavy.sh: classify it as "
        f"training or not in INVOKES_MAC_HEAVY. found={sorted(found)}"
    )


def test_the_gh200_launchers_never_reach_mac_heavy() -> None:
    launchers = sorted(TOOLS.glob("launch_*.sh"))
    assert len(launchers) == 9
    for path in launchers:
        text = path.read_text("utf-8")
        assert "mac_heavy" not in text and "MAC_HEAVY" not in text, path.name
        assert "--device cuda" in text and "require_driver.sh" in text, path.name


def test_the_campaign_queue_scripts_never_reach_mac_heavy() -> None:
    # campaign/post-f-queue/box_*.sh are the GH200 box's waiters: they start no Mac job.
    queue = sorted((REPO / "campaign").rglob("*.sh"))
    assert queue, "the campaign queue scripts moved: reclassify them"
    for path in queue:
        assert "mac_heavy" not in path.read_text("utf-8"), path


# -- span_refit_b.sh -----------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", "commit.gpgsign=false", *args],
        capture_output=True, text=True, check=True, env=env,
    ).stdout.strip()


@pytest.fixture
def pin(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "pin"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "tracked.txt").write_text("one\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "one")
    return repo, _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def campaign(tmp_path: Path) -> Path:
    """A campaign root whose avg-train cache passes the launcher's verification (sparse hq.f32)."""
    cache = tmp_path / "campaign" / "cache" / "avg-train"
    cache.mkdir(parents=True)
    (cache / "layout.json").write_text("{}", encoding="utf-8")
    (cache / "rows.jsonl").write_text("{}\n" * AVG_TRAIN_ROWS, encoding="utf-8")
    with (cache / "hq.f32").open("wb") as f:
        f.truncate(AVG_TRAIN_ROWS * HIDDEN * 4)
    return tmp_path / "campaign"


def _fake_python(tmp_path: Path) -> tuple[Path, Path]:
    """A python that logs ``label<TAB>MAC_HEAVY_TRAINING-or-unset`` for every step it is given."""
    calls = tmp_path / "jobs.log"
    fake = tmp_path / "fakepy"
    fake.write_text(
        "#!/bin/bash\n"
        f'if [ "$1" = "-I" ]; then exec {sys.executable} "$@"; fi\n'
        f'printf "%s\\t%s\\n" "$MAC_HEAVY_LABEL" "${{MAC_HEAVY_TRAINING-unset}}" >> {calls}\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    return fake, calls


def _run(
    tmp_path: Path, pin: tuple[Path, str], campaign: Path, fake: Path, sock: Path,
    *args: str, **extra: str,
) -> subprocess.CompletedProcess[str]:
    repo, head = pin
    env = {k: v for k, v in os.environ.items() if k != "MAC_HEAVY_TRAINING"}
    env.update({
        "SPAN_REFIT_B_PY": str(fake), "SPAN_CODE_REPO": str(repo), "SPAN_CODE_PIN": head,
        "SPAN_REFIT_ROOT": str(campaign), "MAC_HEAVY_LOCK": str(tmp_path / "lock.d"),
        "MAC_HEAVY_MAX_LOAD": "999999", "MAC_HEAVY_MAX_PROCS": "999999",
        "MAC_HEAVY_MIN_FREE_GB": "0", "MAC_HEAVY_MAX_WAIT_S": "60",
        "MAC_HEAVY_QD_SOCKET": str(sock),
        # no machine-wide cargo slot gate: an absent directory is not busy, so a busy host (exit 76,
        # seen in the second batch) cannot fail what these tests observe
        "MAC_HEAVY_CARGO_SLOTS_DIR": str(tmp_path / "no-cargo-slots"),
    })
    env.update(extra)
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True,
                          env=env, check=False, timeout=180)


@pytest.fixture
def sockdir() -> Iterator[Path]:
    # AF_UNIX paths are capped near 104 bytes on macOS, which pytest's tmp_path can exceed.
    path = Path(tempfile.mkdtemp(prefix="qd", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _jobs(calls: Path) -> dict[str, str]:
    return dict(line.split("\t") for line in calls.read_text("utf-8").splitlines())


def test_only_the_fit_steps_receive_the_marker(
    tmp_path: Path, pin: tuple[Path, str], campaign: Path, sockdir: Path
) -> None:
    fake, calls = _fake_python(tmp_path)
    done = _run(tmp_path, pin, campaign, fake, sockdir / "none.sock")  # no daemon: socket absent
    assert done.returncode == 0, (done.stdout, done.stderr)
    seen = _jobs(calls)
    assert set(seen) == TRAINING_STEPS | OTHER_STEPS
    for label in TRAINING_STEPS:
        assert seen[label] == "1", (label, seen)
    for label in OTHER_STEPS:
        assert seen[label] == "unset", (label, seen)


def test_no_extraction_or_gate_step_is_marked_under_redo(
    tmp_path: Path, pin: tuple[Path, str], campaign: Path, sockdir: Path
) -> None:
    fake, calls = _fake_python(tmp_path)
    # --redo re-extracts avg-train, and the fake writes no cache, so the chain stops at the cache
    # verification (66) before any fit: what is observed is that no earlier step is marked.
    done = _run(tmp_path, pin, tmp_path / "empty", fake, sockdir / "none.sock", "--redo")
    assert done.returncode == 66, (done.stdout, done.stderr)
    assert set(_jobs(calls).values()) == {"unset"}


def test_a_callers_own_marker_still_reaches_every_step(
    tmp_path: Path, pin: tuple[Path, str], campaign: Path, sockdir: Path
) -> None:
    fake, calls = _fake_python(tmp_path)
    done = _run(tmp_path, pin, campaign, fake, sockdir / "none.sock", MAC_HEAVY_TRAINING="1")
    assert done.returncode == 0, (done.stdout, done.stderr)
    assert set(_jobs(calls).values()) == {"1"}


def test_print_mode_names_the_marked_steps_and_only_those(
    tmp_path: Path, campaign: Path
) -> None:
    done = subprocess.run(
        ["bash", str(SCRIPT), "--print"], capture_output=True, text=True, check=False,
        env={**os.environ, "SPAN_REFIT_B_PY": sys.executable, "SPAN_CODE_REPO": CODE_REPO,
             "SPAN_REFIT_ROOT": str(campaign)},
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    marked = {
        m.group(1) for line in done.stdout.splitlines()
        if (m := re.fullmatch(r"TRAINING (\S+) MAC_HEAVY_TRAINING=1", line))
    }
    assert marked == TRAINING_STEPS


def test_a_training_step_exits_77_while_a_daemon_answers_and_never_runs(
    tmp_path: Path, pin: tuple[Path, str], campaign: Path, sockdir: Path
) -> None:
    fake, calls = _fake_python(tmp_path)
    sock = sockdir / "qd.sock"
    daemon = StubDaemon(sock, warm=True)
    try:
        done = _run(tmp_path, pin, campaign, fake, sock)
    finally:
        daemon.close()
    assert done.returncode == 77, (done.returncode, done.stdout, done.stderr)
    # The extraction is not a training job and ran; the first fit was refused and nothing after it.
    assert set(_jobs(calls)) == OTHER_STEPS
    log = (campaign / "logs" / "2026-10-14" / "fit-c.log").read_text("utf-8")
    assert "did NOT run" in log and "refused" in log
    assert not (campaign / "logs" / "2026-10-14" / "fit-e.log").exists()


def test_a_socket_that_cannot_be_read_exits_78_for_the_training_step(
    tmp_path: Path, pin: tuple[Path, str], campaign: Path, sockdir: Path
) -> None:
    fake, calls = _fake_python(tmp_path)
    sock = sockdir / "qd.sock"
    sock.write_text("", encoding="utf-8")  # a file that is not a socket: undeterminable
    done = _run(tmp_path, pin, campaign, fake, sock)
    assert done.returncode == 78, (done.returncode, done.stdout, done.stderr)
    assert set(_jobs(calls)) == OTHER_STEPS
