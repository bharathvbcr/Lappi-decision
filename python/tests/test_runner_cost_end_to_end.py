"""A cost and a clock reach a ledger row from a runner that was actually run.

Every other cost test in this suite stops one step short of the thing being claimed.
``test_row_cost.py`` and ``test_wall_clock.py`` build a ``RunRecorder`` directly and
assert it writes what it is handed; ``test_tool_call_sites.py`` reads the tools' *source
text* for a ``cost=`` keyword. All three are in-process, and none of them runs a tool.

The distance between "the recorder writes what it is handed" and "the tool hands it the
right thing" is exactly one defect wide, and the defect went through. ``164eb72`` carried
the estimate to the recorder inside each runner's run dict; 1,758 tests passed over it;
the first end-to-end invocation of ``tools/rung0_toy_run.py`` afterwards died with

    TypeError: Object of type CostEstimate is not JSON serializable
    when serializing dict item 'cost' ... when serializing dict item 'runs'

because that dict is also the report the tool prints with ``json.dumps``. ``ea6522a``
fixed it by keeping the run dict JSON-clean and rebuilding the estimate from a factory at
both call sites. Nothing pinned that, so nothing stopped the next author putting an object
back in the dict -- or, in ``tools/rung0_real_run.py``, where the run dict is *not*
serialised today, nothing would have caught it until the first ``json.dumps`` landed in a
sweep that costs GPU hours.

These tests run the runners. Two of them are a CPU-only smoke path deliberately sized in
single-digit seconds; the third prices a run at a real rate, because a cost assertion on a
local device is ``0.0 == 0.0`` and would pass against a runner that recorded nothing at
all.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))

import rung0_real_run as real_run  # noqa: E402

from qd_train.ledger import Ledger  # noqa: E402
from qd_train.mutate_adapter import parse_example, to_decision  # noqa: E402

#: Rule 4's single-GPU threshold is ``projected_usd >= 20``, and ``projected_usd`` is the
#: rate times ``RUN_CAP_S`` -- one hour. A rate at or above $20/h would make this run need
#: a human yes, which is the rule working, not a reason to move it: the test states a rate
#: below the threshold instead. $18/h is also a rate no local device has, so a row carrying
#: it cannot have come from the zero-priced local branch by accident.
TEST_RATE_USD_PER_HOUR = 18.0

_CLASSES = ("stub", "logic", "cosmetic", "clean")


def _corpus(tmp_path: Path, *, n_files: int = 8, per_file: int = 3) -> tuple[Path, Path]:
    """A qd-mutate corpus small enough to train on in seconds, valid enough to survive.

    Eight files so ``--val-share 0.25`` has something to put on both sides of a split that
    is by file; a body short enough that no span is truncated out of the window, since a
    corpus that refused every example would reach the gates with nothing measured and this
    test would then be asserting about an empty run.

    ``clean`` carries no span, and that is not a detail of this fixture: ``to_decision``
    refuses a clean example that has one -- *"a clean example points at nothing, but
    carries a span"*. The first draft here gave every row a span and quietly lost a quarter
    of the corpus to ``MalformedExample``, which the tool reported and the test did not
    read. A fixture that is 25% invalid still trains; it just is not the corpus its author
    thinks it is.
    """
    body = "".join(f"line {i} of the function body\n" for i in range(12))
    rows = []
    for f in range(n_files):
        for k in range(per_file):
            mutation_class = _CLASSES[(f + k) % len(_CLASSES)]
            rows.append({
                "id": f"f{f}-{k}",
                "function": {
                    "repo": "qwen-decision",
                    "path": f"src/module_{f}.py",
                    "symbol": f"fn_{k}",
                    "arity": 1,
                },
                "language": "python",
                "class": mutation_class,
                "after": body,
                "span": None if mutation_class == "clean" else {"start_line": 2, "end_line": 3},
                "silent": False,
                "hunk_constrained": False,
                "seed": f * 10 + k,
            })
    # Self-checked rather than trusted. The tool counts refusals by kind and trains on what
    # survives, so a fixture that drifts out of the schema degrades silently into a smaller
    # corpus instead of failing -- which is how the clean/span rule went unnoticed above.
    for row in rows:
        to_decision(parse_example(row), max_context_bytes=512)

    examples = tmp_path / "examples.jsonl"
    examples.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    # The reader hashes the examples against the manifest's examples_sha256 (M18), so the
    # manifest records the real hash of the file it describes.
    manifest.write_text(
        json.dumps({
            "corpus_sha256": "0" * 64, "n_examples": len(rows),
            "examples_sha256": hashlib.sha256(examples.read_bytes()).hexdigest(),
        }),
        encoding="utf-8",
    )
    return examples, manifest


def _toy_run(tmp_path: Path) -> tuple[subprocess.CompletedProcess[str], Ledger]:
    """``tools/rung0_toy_run.py`` at its smallest, against a ledger of its own."""
    ledger_path = tmp_path / "toy-ledger.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "tools" / "rung0_toy_run.py"),
            "--steps", "2",
            "--rows", "4",
            "--seeds", "0",
            "--ledger", str(ledger_path),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    return proc, Ledger(ledger_path)


def test_the_toy_runner_finishes_and_its_report_is_json(tmp_path: Path) -> None:
    """The defect ``ea6522a`` fixed, pinned by running the thing.

    Against the pre-fix tool this raises ``TypeError: Object of type CostEstimate is not
    JSON serializable`` and the process exits non-zero after having written its rows --
    so the failure is at report time, on a run that already spent whatever it spent.
    """
    proc, _ = _toy_run(tmp_path)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr[-4000:]}"
    match = re.search(r"^\{$", proc.stdout, re.MULTILINE)
    assert match is not None, f"no JSON report in stdout:\n{proc.stdout[-2000:]}"
    report = json.loads(proc.stdout[match.start() :])
    assert report["runs"], "the report carries no runs"
    for run in report["runs"]:
        assert "cost" not in run, (
            "the run dict is the printed report; an estimate object in it is the defect "
            "this test exists for, and it is only a TypeError because json.dumps is the "
            "next statement"
        )


def test_the_toy_runners_rows_carry_the_runners_own_clock(tmp_path: Path) -> None:
    """``wall_clock_source`` distinguishes a measured run from a timed recorder.

    Before ``a409895`` the recorder timed its own ``__enter__``-to-``__exit__`` lifetime,
    which for every runner in ``tools/`` is the time to write metrics -- microseconds
    against a run of minutes. The field is what makes the two distinguishable in a row
    rather than only in the log, and this is the only test that reads it off a row a tool
    wrote.
    """
    proc, ledger = _toy_run(tmp_path)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr[-4000:]}"
    rows = ledger.rows()
    assert rows, "the tool wrote no ledger rows"
    for row in rows:
        assert row.wall_clock_source == "caller", (
            f"row {row.row_id} says its duration came from {row.wall_clock_source!r}; the "
            "tool measures the training loop and hands the figure over"
        )
        assert row.wall_clock_s > 0.0, f"row {row.row_id} reports a zero-length run"


def test_a_priced_run_records_the_rate_against_its_own_clock(
    tmp_path: Path, passing_preflight
) -> None:
    """The end-to-end claim, on a run whose cost is not zero.

    ``tools/rung0_real_run.py`` builds the estimate twice -- once for the ``RunControl``
    that gates the run, once for the row that records it -- from one factory, so the two
    cannot disagree. This drives ``main()`` on a corpus of eight synthetic files and then
    asserts the row's own two fields against each other: ``cost_usd`` is the stated rate
    applied to ``wall_clock_s``, and neither is zero.

    ``--device cpu`` with an explicit rate is the only way to make that assertion bite
    without a rented GPU: ``CostEstimate.for_device`` prices a local device at zero when
    no rate is given, and ``0.0 == 0.0`` would also pass for a row that recorded nothing.
    """
    examples, manifest = _corpus(tmp_path)
    ledger_path = tmp_path / "real-ledger.jsonl"
    out = tmp_path / "scratch"
    out.mkdir()
    argv = [
        *passing_preflight.argv,
        "--out", str(out),
        "--rev", "HEAD",
        "--examples", str(examples),
        "--manifest-in", str(manifest),
        "--device", "cpu",
        "--instance", "rung0-cost-end-to-end",
        "--usd-per-hour", str(TEST_RATE_USD_PER_HOUR),
        "--seeds", "1",
        "--epochs", "1",
        "--width", "16",
        "--layers", "1",
        "--heads", "1",
        "--context-bytes", "512",
        "--batch-size", "2",
        "--ledger", str(ledger_path),
    ]
    # The gates decide whether rung 0 learned anything; on eight synthetic files it plainly
    # did not, and `main` says so with a non-zero exit. That is not what is under test here
    # -- the row is written before the verdict is reached, and "a failed run still cost what
    # it cost" is the property being checked.
    with contextlib.suppress(SystemExit):
        real_run.main(argv)

    rows = Ledger(ledger_path).rows()
    assert rows, "the tool wrote no ledger row"
    row = rows[0]
    assert row.wall_clock_source == "caller"
    assert row.wall_clock_s > 0.0
    assert row.cost_usd > 0.0, (
        "a run priced at $18/h that cost nothing is the zero this test exists to rule out"
    )
    assert row.cost_usd == pytest.approx(
        TEST_RATE_USD_PER_HOUR * row.wall_clock_s / 3600.0, rel=1e-9
    ), "the row's cost is not the stated rate applied to the row's own duration"


# -- a run that is killed before its training finishes -------------------------------------
#
# GAP-A-KILLED-RUNG0-RUN-LEAVES-NO-ROW-AND-NO-COST. `RunRecorder` guarantees "a row on
# every exit path" -- a guarantee about its BLOCK -- and `rung0_real_run.py` entered the
# block after `train_once` had already returned. Every second of training happened outside
# the thing keeping the promise, which is why a killed seed left the ledger silent.
#
# Rule 5 makes a killed seed a rerun, so the missing row costs no science. The missing COST
# is the reason this is not bookkeeping: spend summed from the ledger was short by exactly
# the runs that were killed, which are the ones that ran longest.


def _real_argv(
    tmp_path: Path, *, epochs: int, seeds: int, ledger: Path, n_files: int = 8
) -> list[str]:
    """`tools/rung0_real_run.py` at the same size the priced test above uses."""
    examples, manifest = _corpus(tmp_path, n_files=n_files)
    out = tmp_path / "scratch"
    out.mkdir(exist_ok=True)
    return [
        "--out", str(out),
        "--rev", "HEAD",
        "--examples", str(examples),
        "--manifest-in", str(manifest),
        "--device", "cpu",
        "--instance", "rung0-killed-mid-run",
        "--usd-per-hour", str(TEST_RATE_USD_PER_HOUR),
        "--seeds", str(seeds),
        "--epochs", str(epochs),
        "--width", "16",
        "--layers", "1",
        "--heads", "1",
        "--context-bytes", "512",
        "--batch-size", "2",
        "--ledger", str(ledger),
    ]


def test_a_run_killed_before_training_finishes_still_writes_a_priced_row(
    tmp_path: Path, passing_preflight
) -> None:
    """The gap. Against the pre-fix tool this leaves an empty ledger.

    A subprocess, because the signal has to be real: the recorder installs SIGTERM and
    SIGINT handlers in `__enter__` and the whole question is whether the process is inside
    that block when the signal lands.

    The signal is sent once the tool has printed its batch counts, which it does
    immediately before the seed loop, and then 1.5s later.

    **That adjacency is load-bearing, and it is a property of the tool this test pins.**
    Anything inserted between the `batches:` line and the seed loop is unrecorded setup
    that the signal will land in instead, and the run then dies without a row -- which is
    what this test reports, correctly, as "the recorder is not wrapping the training". It
    fired on 2026-09-21 when the linear control's fit was added on the wrong side of that
    line; the fit measures 109.6s on 727 documents, so the window it opened was wider than
    the one seed of work the signal is aimed at. The fit now runs before the line. If you
    are here because this test failed after you added setup, that is the reason: put it
    before the `batches:` print, or give the seed loop its own trigger.

    The window it has to land in is
    the one seed's work -- model construction, the "before" evaluation and the training
    loop -- all of which is inside the block after this fix and outside it before, since
    the recorder used to be entered only once `train_once` had returned. The sizing is
    measured rather than assumed: `--epochs 40` on the default eight-file corpus trains for
    0.85s, so this corpus (three times the files) at `--epochs 200` (the tool's ceiling)
    trains for about twelve seconds. 1.5s is an eighth of the way in.

    `cost_usd > 0` is asserted and is not decoration. A killed row carrying
    `wall_clock_source="recorder"` and a cost of $0.00 satisfies every other assertion here
    while recording nothing about the money, which is the whole of what the gap costs.
    """
    ledger_path = tmp_path / "killed-ledger.jsonl"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(REPO / "tools" / "rung0_real_run.py"),
            *_real_argv(tmp_path, epochs=200, seeds=1, ledger=ledger_path, n_files=24),
            # The preflight's stand-ins reach the child through the environment it inherits.
            *passing_preflight.argv,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # Not optional, and the reason is the test rather than the tool. Python
        # block-buffers a pipe, so without this the batches line does not leave the child
        # until it exits: the wait below returns at t+14.4s on a run that takes 14.4s, the
        # signal goes to a corpse, and the test passes against the pre-fix tool by reading
        # the row a completed run wrote. Measured both ways before this line was added.
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        seen = _read_until(proc, "  batches:", timeout=300.0)
        time.sleep(1.5)
        proc.send_signal(signal.SIGTERM)
        out = seen + (proc.communicate(timeout=300)[0] or "")
    finally:
        if proc.poll() is None:  # pragma: no cover - only if the child ignores SIGTERM
            proc.kill()
            proc.wait(timeout=60)

    assert proc.returncode == -signal.SIGTERM, (
        f"the tool exited {proc.returncode} rather than dying of the signal: it finished "
        f"before the kill landed, so this run does not test what it says it does.\n"
        f"{out[-2000:]}"
    )
    rows = Ledger(ledger_path).rows()
    assert rows, (
        "a run killed before its training finished wrote no ledger row at all: the "
        f"recorder is not wrapping the training.\n{out[-2000:]}"
    )
    row = rows[-1]
    assert row.status == "killed", f"row {row.row_id} says {row.status!r}"
    assert row.wall_clock_source == "recorder", (
        "the killed row claims a caller-measured duration, but the caller never reached "
        "the line that states one"
    )
    assert row.wall_clock_s > 0.0
    assert row.cost_usd > 0.0, (
        "the killed row records no cost. Its spend is real whether or not its science is, "
        "and a ledger summed for spend would be short by exactly the longest runs"
    )
    assert row.cost_usd == pytest.approx(
        TEST_RATE_USD_PER_HOUR * row.wall_clock_s / 3600.0, rel=1e-9
    )


def _read_until(proc: subprocess.Popen[str], prefix: str, *, timeout: float) -> str:
    """Block until the child prints a line starting with `prefix`, and return all of it.

    Sleeping a fixed interval instead would race on a loaded machine and land the signal
    before the recorder was entered -- a test that passes for the wrong reason, and passes
    against the pre-fix tool too.
    """
    assert proc.stdout is not None
    deadline = time.monotonic() + timeout
    seen: list[str] = []
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            # End of output: the child exited, so waiting out the timeout would add nothing.
            # (This used to raise "never printed within 300s" at once, and that message read
            # as a timeout in the failure list of a run in which nothing had waited at all.)
            raise AssertionError(
                f"{prefix!r} never printed: the child closed its output (exit "
                f"{proc.poll()}) first:\n{''.join(seen)}"
            )
        seen.append(line)
        if line.startswith(prefix):
            return "".join(seen)
    raise AssertionError(f"{prefix!r} never printed within {timeout}s:\n{''.join(seen)}")


def test_the_row_carries_the_training_loop_and_not_the_block(
    tmp_path: Path, capsys, passing_preflight
) -> None:
    """Characterisation: the fix must not change what a successful row means.

    Passes before and after, and that is its job -- 53 rows were written by this tool
    against the old arrangement, and they stay comparable only if the number keeps meaning
    the training loop. `wall_clock_source == "caller"` is already asserted above and is not
    enough on its own: it only shows `measured()` was reached, not that it was handed the
    right quantity. The block now spans model construction, three evaluations and the
    metric recording as well as the loop, so "the loop" and "the block" are different
    numbers and the row has to carry the smaller one.

    `train_once` times lines 613-617 only and the tool prints that figure per seed, so the
    printed value IS the loop by construction. The tolerance is the width of its `.1f`
    rounding.
    """
    ledger_path = tmp_path / "loop-ledger.jsonl"
    argv = [*_real_argv(tmp_path, epochs=40, seeds=1, ledger=ledger_path), *passing_preflight.argv]
    t0 = time.monotonic()
    # The gates decide whether rung 0 learned anything; on eight synthetic files it plainly
    # did not, and `main` says so with a non-zero exit after the row is already written.
    with contextlib.suppress(SystemExit):
        real_run.main(argv)
    block_and_more = time.monotonic() - t0

    rows = Ledger(ledger_path).rows()
    assert rows, "the tool wrote no ledger row"
    row = rows[0]
    assert row.wall_clock_source == "caller"

    printed = re.search(r"\s(\d+\.\d+)s\s+\d+ steps", capsys.readouterr().out)
    assert printed is not None, "the tool printed no per-seed training duration"
    loop_s = float(printed.group(1))
    assert abs(row.wall_clock_s - loop_s) <= 0.0501, (
        f"row wall_clock_s={row.wall_clock_s:.4f} against a printed training duration of "
        f"{loop_s:.1f}s: the row is not carrying the loop"
    )
    assert row.wall_clock_s < block_and_more, (
        "the row's duration is not shorter than the call that contains it, so it cannot be "
        "the training loop alone"
    )
