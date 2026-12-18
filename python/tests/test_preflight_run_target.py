"""``make preflight-train`` passes the run's declared target to ``qd-train-data --run-target``.

W2a gate 5 (owner ruling 12: real Vani rows never leave the Mac): ``qd-train-data`` refuses
``vani-agreed`` rows unless the run states ``--run-target mac``. The Makefile's train-data check
never passed the flag, so no run could state it. A run declares its target with ``RUN_TARGET``,
which has NO default: an unstated target is passed as unstated (the flag is left off) and the
binary refuses, because defaulting to ``mac`` would be the Makefile claiming where a run trains.

Driven for real: ``make`` expands the exact ``TRAIN_DATA_CMD`` the recipe runs, and that command
runs with a stand-in ``cargo`` that execs the built ``qd-train-data`` with the arguments make gave
``cargo run``, so the test sees the argv the recipe produces and the binary's own verdict.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from conftest import cargo_binary

REPO = Path(__file__).resolve().parents[2]
MAKEFILE = REPO / "Makefile"

SHOW = """\
sq := '
sqesc := '\\''
show:
\t@printf '%s\\n' '$(subst $(sq),$(sqesc),$(TRAIN_DATA_CMD))'
"""


@pytest.fixture(scope="session")
def train_data_bin() -> Path:
    """``qd-train-data`` (debug), or the one ``QD_TRAIN_DATA_BIN`` names."""
    return cargo_binary("QD_TRAIN_DATA_BIN", "qd-preflight", "qd-train-data", release=False)


@pytest.fixture
def train_set(tmp_path: Path) -> tuple[Path, Path]:
    """One ``vani-agreed`` row and one synthetic row, and a target no row holds."""
    rows = [
        {"id": "v0", "source_id": "vani-agreed", "family_id": "career.jd_seniority",
         "context": "a posting about a senior platform role", "options": ["senior", "mid"]},
        {"id": "s0", "source_id": "lappi/synth-career", "family_id": "career.jd_seniority",
         "context": "a synthetic posting about an intern role", "options": ["senior", "mid"]},
    ]
    examples = tmp_path / "examples.jsonl"
    examples.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    targets = tmp_path / "targets.jsonl"
    targets.write_text(json.dumps({
        "id": "t0",
        "text": ("lighthouse keepers counting migrating cranes over a frozen northern "
                 "estuary at dawn"),
    }) + "\n", encoding="utf-8")
    return examples, targets


@pytest.fixture
def fake_cargo(tmp_path: Path, train_data_bin: Path) -> Path:
    """A ``cargo`` whose ``run ... -- ARGS`` execs the built binary with ARGS."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(
        "#!/bin/sh\n"
        'case "$1" in run) ;; *) echo "fake cargo: only run" >&2; exit 99 ;; esac\n'
        'while [ "$1" != "--" ]; do shift; done; shift\n'
        f'exec "{train_data_bin}" "$@"\n',
        encoding="utf-8",
    )
    cargo.chmod(0o755)
    return bindir


def _train_data_cmd(tmp_path: Path, train_set: tuple[Path, Path], *make_args: str) -> str:
    examples, targets = train_set
    show = tmp_path / "show.mk"
    show.write_text(SHOW, encoding="utf-8")
    done = subprocess.run(
        ["make", "-f", str(MAKEFILE), "-f", str(show), "--no-print-directory", "-s",
         f"TRAIN_SHARDS={examples}", f"TRAIN_EXAMPLES={examples}",
         f"BENCHMARK_TARGETS=t={targets}", *make_args, "show"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _run(tmp_path: Path, train_set: tuple[Path, Path], fake_cargo: Path, *make_args: str):
    cmd = _train_data_cmd(tmp_path, train_set, *make_args)
    env = {**os.environ, "PATH": f"{fake_cargo}:{os.environ['PATH']}"}
    done = subprocess.run(
        ["sh", "-c", cmd], capture_output=True, text=True, timeout=300, check=False, env=env
    )
    tier = [ln for ln in done.stdout.splitlines() if ln.startswith("tier mac_only")]
    assert len(tier) == 1, (done.returncode, done.stdout, done.stderr)
    return cmd, tier[0]


def test_an_unstated_target_is_not_passed_and_the_binary_refuses_vani_agreed_rows(
    tmp_path: Path, train_set: tuple[Path, Path], fake_cargo: Path
) -> None:
    cmd, tier = _run(tmp_path, train_set, fake_cargo)
    assert "--run-target" not in cmd  # never defaulted to mac
    assert tier.startswith("tier mac_only: FAILED hits=1"), tier


def test_a_mac_run_passes_the_flag_and_admits_vani_agreed_rows(
    tmp_path: Path, train_set: tuple[Path, Path], fake_cargo: Path
) -> None:
    cmd, tier = _run(tmp_path, train_set, fake_cargo, "RUN_TARGET=mac")
    assert '--run-target "mac"' in cmd
    assert tier.startswith("tier mac_only: PASS hits=0"), tier


def test_a_cloud_run_passes_the_flag_and_is_refused(
    tmp_path: Path, train_set: tuple[Path, Path], fake_cargo: Path
) -> None:
    cmd, tier = _run(tmp_path, train_set, fake_cargo, "RUN_TARGET=cloud")
    assert '--run-target "cloud"' in cmd
    assert tier.startswith("tier mac_only: FAILED hits=1"), tier


def test_a_target_that_is_neither_is_a_usage_error_not_a_silent_default(
    tmp_path: Path, train_set: tuple[Path, Path], fake_cargo: Path
) -> None:
    cmd = _train_data_cmd(tmp_path, train_set, "RUN_TARGET=laptop")
    env = {**os.environ, "PATH": f"{fake_cargo}:{os.environ['PATH']}"}
    done = subprocess.run(
        ["sh", "-c", cmd], capture_output=True, text=True, timeout=300, check=False, env=env
    )
    assert done.returncode == 2, (done.stdout, done.stderr)
    assert "laptop" in done.stderr


def test_the_variable_has_no_default() -> None:
    done = subprocess.run(
        ["make", "-f", str(MAKEFILE), "-pn", "--no-print-directory"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    declared = [ln for ln in done.stdout.splitlines() if ln.startswith("RUN_TARGET")]
    assert declared and all(ln.replace(" ", "").endswith("=") for ln in declared), declared


def test_missing_train_examples_is_refused_by_train_data_cmd(
    tmp_path: Path, train_set: tuple[Path, Path], fake_cargo: Path
) -> None:
    examples, targets = train_set
    show = tmp_path / "show.mk"
    show.write_text(SHOW, encoding="utf-8")
    done = subprocess.run(
        ["make", "-f", str(MAKEFILE), "-f", str(show), "--no-print-directory", "-s",
         f"TRAIN_SHARDS={examples}", f"BENCHMARK_TARGETS=t={targets}", "show"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert done.returncode == 0, done.stderr
    cmd = done.stdout.strip()
    env = {**os.environ, "PATH": f"{fake_cargo}:{os.environ['PATH']}"}
    res = subprocess.run(
        ["sh", "-c", cmd], capture_output=True, text=True, timeout=60, check=False, env=env
    )
    assert res.returncode == 3, (res.returncode, res.stdout, res.stderr)
    assert "TRAIN_EXAMPLES" in res.stdout
