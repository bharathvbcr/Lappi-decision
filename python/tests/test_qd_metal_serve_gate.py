"""Pure pieces of tools/qd_metal_serve_gate.py (no GPU, no torch, no binary)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

import qd_metal_serve_gate as sg  # noqa: E402


def _slot(n: int, flips: int, mean: float = 0.01) -> dict:
    return {"n": n, "flips": flips, "max_abs_dlogp": 0.1, "mean_abs_dlogp": mean}


def test_the_gate_is_bounded_and_val_is_reported_only():
    import lora_merge_probe as lmp

    q = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    u = [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
    ks, slots = [2, 2, 2], ["a", "a", "a"]
    gate = sg.compare("gate", q, u, ks, slots)
    val = sg.compare("val", q, u, ks, slots)
    assert gate["a"]["flips"] == 1 and gate["a"]["bound"] == lmp.flip_bound(3) == 0
    assert gate["a"]["within"] is False
    assert val["a"]["flips"] == 1 and val["a"]["bound"] is None and val["a"]["within"] is None


def test_an_adapter_passes_only_when_every_gate_slot_holds():
    ok = {"s1": {**_slot(1099, 5), "bound": 5, "within": True}}
    bad = {"s1": {**_slot(1099, 6), "bound": 5, "within": False}}
    assert sg.adapter_verdict(ok) == "pass"
    assert sg.adapter_verdict(bad) == "fail"
    with pytest.raises(sg.ProbeRefusal):
        sg.adapter_verdict({})


def test_the_gate_passes_only_when_every_registered_adapter_passes():
    assert sg.overall_verdict({"seed1": "pass", "seed2": "pass"}, ["seed1", "seed2"]) == "pass"
    assert sg.overall_verdict({"seed1": "pass", "seed2": "fail"}, ["seed1", "seed2"]) == "fail"
    with pytest.raises(sg.ProbeRefusal):
        sg.overall_verdict({"seed1": "pass"}, ["seed1", "seed2"])


def _merge_record(adapter: str = "a" * 64, base: str = "b" * 64, alpha: int = 16) -> dict:
    return {
        "format": "qd-lora-merge.v1",
        "adapter": {"sha256": adapter},
        "base": {"safetensors_sha256": base},
        "alpha": alpha,
        "output": {"model_sha256": "c" * 64},
    }


def test_the_merge_record_must_name_the_registered_adapter_base_and_alpha():
    assert sg.check_merge_record(_merge_record(), "a" * 64, "b" * 64, 16) == "c" * 64
    for bad in (
        _merge_record(adapter="d" * 64),
        _merge_record(base="d" * 64),
        _merge_record(alpha=32),
        {**_merge_record(), "format": "other"},
    ):
        with pytest.raises(sg.ProbeRefusal):
            sg.check_merge_record(bad, "a" * 64, "b" * 64, 16)


def _registration(tmp_path: Path, **over) -> Path:
    reg = {
        "format": "lappi-probe-preregistration.v1",
        "name": sg.NAME,
        "meaning": {"pass": "p", "fail": "f"},
        "adapters": {"seed1": {}, "seed2": {}},
    }
    reg.update(over)
    path = tmp_path / "reg.json"
    path.write_text(json.dumps(reg), encoding="utf-8")
    return path


def test_the_registration_must_be_this_gate_with_exactly_pass_and_fail(tmp_path):
    reg, sha = sg.load_registration(_registration(tmp_path))
    assert reg["name"] == sg.NAME and len(sha) == 64
    with pytest.raises(sg.ProbeRefusal):
        sg.load_registration(_registration(tmp_path, name="other"))
    with pytest.raises(sg.ProbeRefusal):
        sg.load_registration(_registration(tmp_path, meaning={"pass": "p"}))
    with pytest.raises(sg.ProbeRefusal):
        sg.load_registration(_registration(tmp_path, adapters={}))


def test_an_existing_merged_snapshot_is_refused(tmp_path):
    out = tmp_path / "seed1-epoch3"
    sg.check_fresh_dir(out)
    out.mkdir()
    with pytest.raises(sg.ProbeRefusal):
        sg.check_fresh_dir(out)
