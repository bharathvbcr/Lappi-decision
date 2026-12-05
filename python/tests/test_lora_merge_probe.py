"""tools/lora_merge_probe.py's pure pieces: bound, readout, per-slot report, verdict."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import lora_merge_probe as p  # noqa: E402


def test_the_bound_is_the_registered_floor_of_half_a_percent():
    assert [p.flip_bound(n) for n in (0, 91, 199, 200, 779, 931, 1035, 1099)] == [
        0,
        0,
        0,
        1,
        3,
        4,
        5,
        5,
    ]
    with pytest.raises(p.ProbeRefusal):
        p.flip_bound(-1)


def test_the_bound_matches_the_registration_text():
    reg = json.loads((REPO / "campaign/lora-merge-probe-2026-11-29-preregistered.json").read_text())
    gate = reg["sets"]["gate"]["n_by_slot"]
    bounds = {s.split("jd_")[1]: p.flip_bound(n) for s, n in gate.items()}
    assert bounds == {"role_fit": 5, "seniority": 5, "sponsorship": 4, "work_mode": 3}
    assert all(p.flip_bound(n) == 0 for n in reg["sets"]["val"]["n_by_slot"].values())


def test_argmax_reads_only_the_first_k_and_ties_go_low():
    logits = [[0.1, 0.9, 5.0], [2.0, 2.0, -math.inf]]
    assert p.argmax_first_k(logits, [2, 2]) == [1, 0]
    with pytest.raises(p.ProbeRefusal):
        p.argmax_first_k([[1.0]], [1])


def test_slot_reports_count_flips_and_logprob_gaps():
    u = [[1.0, 0.0], [0.0, 1.0], [3.0, 0.0, 0.0]]
    m = [[1.0, 0.0], [1.0, 0.0], [3.0, 0.0, 0.0]]
    rep = p.slot_reports(u, m, [2, 2, 3], ["a", "a", "b"])
    assert rep["a"]["flips"] == 1 and rep["a"]["n"] == 2 and rep["a"]["bound"] == 0
    assert rep["a"]["within"] is False
    assert rep["b"] == {
        "n": 1,
        "flips": 0,
        "bound": 0,
        "within": True,
        "max_abs_dlogp": 0.0,
        "mean_abs_dlogp": 0.0,
    }
    # Row 2: U [0, 1] against M [1, 0]: each letter's log-probability moves by exactly 1.
    assert rep["a"]["max_abs_dlogp"] == pytest.approx(1.0)
    assert rep["a"]["mean_abs_dlogp"] == pytest.approx(0.5)


def test_a_non_finite_logit_stops_the_probe():
    with pytest.raises(p.ProbeRefusal, match="non-finite"):
        p.slot_reports([[float("nan"), 0.0]], [[0.0, 0.0]], [2], ["a"])


def test_mismatched_lengths_stop_the_probe():
    with pytest.raises(p.ProbeRefusal):
        p.slot_reports([[0.0, 1.0]], [], [2], ["a"])


def test_the_verdict_needs_every_set_and_every_slot():
    ok = {"n": 10, "flips": 0, "bound": 0, "within": True}
    bad = {"n": 10, "flips": 1, "bound": 0, "within": False}
    assert p.verdict({"val": {"a": ok}, "gate": {"a": ok}}, ["val", "gate"]) == "pass"
    assert p.verdict({"val": {"a": ok}, "gate": {"a": bad}}, ["val", "gate"]) == "fail"
    with pytest.raises(p.ProbeRefusal):
        p.verdict({"val": {"a": ok}}, ["val", "gate"])


def test_counts_must_equal_the_registration():
    p.check_expected_counts(["a", "a", "b"], {"a": 2, "b": 1}, "x")
    with pytest.raises(p.ProbeRefusal):
        p.check_expected_counts(["a", "b"], {"a": 2, "b": 1}, "x")


def test_the_ledger_append_is_one_line_per_call(tmp_path):
    led = tmp_path / "l.jsonl"
    p.append_ledger({"a": 1}, led)
    p.append_ledger({"b": 2}, led)
    assert [json.loads(x) for x in led.read_text().splitlines()] == [{"a": 1}, {"b": 2}]


def test_logits_are_never_overwritten(tmp_path):
    np = pytest.importorskip("numpy")
    arr = np.zeros((1, 2), dtype=np.float32)
    p.write_logits(tmp_path, "U", arr, {"n": 1})
    with pytest.raises(p.ProbeRefusal, match="exists"):
        p.write_logits(tmp_path, "U", arr, {"n": 1})
