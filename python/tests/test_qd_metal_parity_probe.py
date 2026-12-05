"""tools/qd_metal_parity_probe.py's pure pieces: arm reading, layout check, pooling, outcome."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import qd_metal_parity_probe as q  # noqa: E402


def write_arm(d: Path, arm: str, rows: list[list[float]], **index: object) -> str:
    kmax = max(len(r) for r in rows)
    flat = [v for r in rows for v in r + [float("-inf")] * (kmax - len(r))]
    (d / f"{arm}.logits.f32").write_bytes(struct.pack(f"<{len(flat)}f", *flat))
    idx = {"n": len(rows), "kmax": kmax, "k": [len(r) for r in rows], **index}
    (d / f"{arm}.index.json").write_text(json.dumps(idx), encoding="utf-8")
    return q.lmp.sha256_file(d / f"{arm}.logits.f32")


def test_an_arm_reads_back_n_by_kmax_and_is_refused_off_its_pin(tmp_path):
    sha = write_arm(tmp_path, "Q", [[1.0, 2.0, 3.0], [4.0, 5.0]])
    rows, index = q.read_arm(tmp_path, "Q", sha)
    assert rows[0] == [1.0, 2.0, 3.0]
    assert rows[1][:2] == [4.0, 5.0] and rows[1][2] == float("-inf")
    assert index["k"] == [3, 2]
    with pytest.raises(q.ProbeRefusal, match="sha256"):
        q.read_arm(tmp_path, "Q", "0" * 64)


def test_an_arm_whose_size_is_not_its_index_is_refused(tmp_path):
    write_arm(tmp_path, "Q", [[1.0, 2.0]])
    (tmp_path / "Q.index.json").write_text(json.dumps({"n": 2, "kmax": 2}), encoding="utf-8")
    with pytest.raises(q.ProbeRefusal, match="bytes"):
        q.read_arm(tmp_path, "Q", q.lmp.sha256_file(tmp_path / "Q.logits.f32"))


def test_arms_must_name_the_same_rows():
    a = {"n": 2, "k": [5, 4], "slots": ["x", "y"], "ordinals": [0, 1]}
    q.check_same_layout(a, dict(a, kmax=9, arm="T"), "t")
    for key, bad in (("n", 3), ("k", [5, 5]), ("slots", ["y", "x"]), ("ordinals", [1, 0])):
        with pytest.raises(q.ProbeRefusal, match=key):
            q.check_same_layout(a, dict(a, **{key: bad}), "t")


def test_the_pooled_mean_reproduces_the_registered_constant():
    rows = [
        json.loads(line)
        for line in (REPO / "ledger/lora-merge-probe-2026-11-29.jsonl").read_text().splitlines()
    ]
    gate = next(r for r in rows if r["kind"] == "lora-merge-probe-set" and r["set"] == "gate")
    assert round(q.pooled_mean(gate["per_slot"]), 6) == 0.020462
    with pytest.raises(q.ProbeRefusal):
        q.pooled_mean({})


def test_the_outcome_is_c1_first_then_the_gap():
    ok = {"a": {"within": True}, "b": {"within": True}}
    bad = {"a": {"within": True}, "b": {"within": False}}
    assert q.outcome(bad, 0.0, 0.02) == "c1_fail"
    assert q.outcome(ok, 0.02, 0.02) == "gap_at_or_above"
    assert q.outcome(ok, 0.0199, 0.02) == "gap_below"
    with pytest.raises(q.ProbeRefusal):
        q.outcome({}, 0.0, 0.02)


def test_unbounded_reports_carry_no_bound():
    rep = {"a": {"n": 91, "flips": 1, "bound": 0, "within": False, "mean_abs_dlogp": 0.1}}
    assert q.unbounded(rep) == {
        "a": {"n": 91, "flips": 1, "bound": None, "within": None, "mean_abs_dlogp": 0.1}
    }


def test_a_registration_must_name_every_outcome(tmp_path):
    p = tmp_path / "r.json"
    base = {"name": q.NAME, "format": "lappi-probe-preregistration.v1"}
    p.write_text(json.dumps({**base, "meaning": {"gap_below": "x"}}), encoding="utf-8")
    with pytest.raises(q.ProbeRefusal, match="meaning"):
        q.load_registration(p)
    p.write_text(json.dumps({**base, "meaning": dict.fromkeys(q.OUTCOMES, "x")}), encoding="utf-8")
    assert q.load_registration(p)[0]["name"] == q.NAME
