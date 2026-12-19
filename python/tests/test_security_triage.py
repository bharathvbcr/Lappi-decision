"""Tests for the dedicated security.triage choice family and held-out shift benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qd_data.security_triage import (
    CODE_SCREEN_ORACLE_VERDICTS,
    SECURITY_TRIAGE_FAMILY_ID,
    SECURITY_TRIAGE_OPTIONS,
    SECURITY_TRIAGE_SOURCE_ID,
    build_security_triage_rows,
    check_heldout_path,
    evaluate_shift_calibration,
    write_heldout_shift_benchmark,
)
from qd_data.sources import SOURCES, TASK_FAMILIES, SlotKind


def test_security_triage_registered_and_distinct_from_code_screen_oracle() -> None:
    assert SECURITY_TRIAGE_SOURCE_ID in SOURCES
    assert SECURITY_TRIAGE_FAMILY_ID in TASK_FAMILIES
    fam = TASK_FAMILIES[SECURITY_TRIAGE_FAMILY_ID]
    assert fam.slot_kind == SlotKind.CHOICE
    assert fam.source_id == SECURITY_TRIAGE_SOURCE_ID

    # Explicitly disjoint from fixtures/caller/code-screen-cases.json regex oracle verdicts.
    oracle_path = (
        Path(__file__).resolve().parents[2] / "fixtures" / "caller" / "code-screen-cases.json"
    )
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    oracle_verdicts = {case["expect"] for case in oracle["cases"]}
    assert oracle_verdicts == CODE_SCREEN_ORACLE_VERDICTS
    assert set(SECURITY_TRIAGE_OPTIONS).isdisjoint(oracle_verdicts)


def test_heldout_path_enforcement_and_benchmark_write(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="heldout"):
        check_heldout_path(tmp_path / "train" / "security-triage")
    with pytest.raises(ValueError, match=r"\.\."):
        check_heldout_path(tmp_path / "heldout" / ".." / "train")

    out_dir = tmp_path / "heldout" / "security-triage"
    manifest = write_heldout_shift_benchmark(out_dir)
    assert manifest["family_id"] == SECURITY_TRIAGE_FAMILY_ID
    assert manifest["count"] == len(build_security_triage_rows(split="heldout_shift"))
    assert (out_dir / "security-triage-shift-v1.jsonl").exists()
    assert (out_dir / "manifest.json").exists()

    cal_rows = build_security_triage_rows(split="calibration")
    shift_rows = build_security_triage_rows(split="heldout_shift")
    assert {r.domain for r in cal_rows} == {"web_api"}
    assert {r.domain for r in shift_rows} == {"cli_infra_cloud"}
    assert {r.context for r in cal_rows}.isdisjoint({r.context for r in shift_rows})


def test_evaluate_shift_calibration_metrics_and_weighting() -> None:
    probs = [
        [0.85, 0.05, 0.05, 0.03, 0.02],
        [0.10, 0.70, 0.10, 0.05, 0.05],
        [0.20, 0.35, 0.30, 0.10, 0.05],
        [0.05, 0.05, 0.10, 0.75, 0.05],
        [0.05, 0.05, 0.05, 0.05, 0.80],
    ]
    golds = [0, 1, 2, 3, 4]
    split_res = evaluate_shift_calibration(probs, golds, alpha=0.20, t_low=0.25, t_high=0.65)
    assert split_res["accuracy"] == pytest.approx(0.8)
    assert split_res["conformal_coverage"] >= 0.8
    assert split_res["abstain_rate"] == pytest.approx(0.2)
    assert split_res["selective_accuracy"] == pytest.approx(1.0)

    weighted_res = evaluate_shift_calibration(
        probs, golds, weights=[1.0, 1.0, 4.0, 1.0, 1.0], alpha=0.20
    )
    assert weighted_res["conformal_cutoff"] <= split_res["conformal_cutoff"] + 1e-12
    assert weighted_res["conformal_coverage"] >= 0.8

    # Equal weights: the Rust rule's test-point mass (sum + max) pushes q_hat to the largest score
    # (0.70), so the cutoff is 0.30; normalising by sum alone would stop at 0.30 (cutoff 0.70).
    equal = evaluate_shift_calibration(probs, golds, weights=[1.0] * 5, alpha=0.20)
    assert equal["conformal_cutoff"] == pytest.approx(0.30)

    # The runtime abstains on every p_cal under t_high, the band under t_low included.
    low_band = evaluate_shift_calibration(probs, golds, alpha=0.20, t_low=0.50, t_high=0.65)
    assert low_band["abstain_rate"] == pytest.approx(0.2)
    assert low_band["selective_accuracy"] == pytest.approx(1.0)


def test_preregistered_security_triage_protocol_exists() -> None:
    spec_path = (
        Path(__file__).resolve().parents[2]
        / "campaign"
        / "security-triage-heldout-preregistered.json"
    )
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec["family_id"] == SECURITY_TRIAGE_FAMILY_ID
    assert spec["source_id"] == SECURITY_TRIAGE_SOURCE_ID
    assert set(spec["separation_from_code_screen"]["security_triage_options"]).isdisjoint(
        CODE_SCREEN_ORACLE_VERDICTS
    )