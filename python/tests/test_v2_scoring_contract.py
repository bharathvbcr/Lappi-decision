"""Cross-language Rust <-> Python contract tests for v2 LoRA scoring, OOF calibration, and ECE.

Validates exact string parity across:
- ``tools/job_lora_v2_run.py``
- ``tools/job_lora_score.py``
- ``crates/qd-heads/src/quick2_score.rs``
- ``crates/qd-heads/src/calib_report.rs``
- ``campaign/job-model-lora-v2-preregistered.json``
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

import job_lora_run as frozen_drv  # noqa: E402
import job_lora_score as sc  # noqa: E402
import job_lora_v2_run as v2drv  # noqa: E402

from qd_train.v2_calibration import (  # noqa: E402
    MIN_POSITIVES,
    calibrate_slot,
    stratified_oof_folds,
    validate_decidability,
)

QUICK2_SCORE_RS = REPO / "crates" / "qd-heads" / "src" / "quick2_score.rs"
CALIB_REPORT_RS = REPO / "crates" / "qd-heads" / "src" / "calib_report.rs"
V2_PREREG = REPO / "campaign" / "job-model-lora-v2-preregistered.json"


def _rust_str_const(source: str, name: str) -> str:
    m = re.search(rf'pub const {re.escape(name)}: &str = "([^"]+)";', source)
    assert m is not None, f"Rust constant {name} not found"
    return m.group(1)


def _rust_f64_const(source: str, name: str) -> float:
    m = re.search(rf"pub const {re.escape(name)}: f64 = ([0-9.]+);", source)
    assert m is not None, f"Rust f64 constant {name} not found"
    return float(m.group(1))


def test_v2_and_quick2_row_kind_and_binding_parity_across_python_and_rust() -> None:
    rs = QUICK2_SCORE_RS.read_text(encoding="utf-8")

    # v2 family, train kind, registration name and relative path parity
    assert _rust_str_const(rs, "V2_FAMILY") == v2drv.V2_FAMILY == sc.V2_BINDING.family
    assert _rust_str_const(rs, "V2_TRAIN_KIND") == v2drv.V2_TRAIN_KIND
    assert _rust_str_const(rs, "V2_TRAIN_KIND") == f"{sc.V2_BINDING.kind_prefix}-train"
    assert _rust_str_const(rs, "V2_REGISTRATION_NAME") == v2drv.V2_REGISTRATION_NAME == sc.V2_NAME
    assert _rust_str_const(rs, "V2_REGISTRATION_REL") == v2drv.V2_REGISTRATION_REL == sc.V2_REL

    # All v2 lifecycle row kinds share the exact V2_BINDING.kind_prefix
    prefix = sc.V2_BINDING.kind_prefix
    expected_v2_kinds = {
        "V2_TRAIN_KIND": f"{prefix}-train",
        "V2_FROZEN_KIND": f"{prefix}-frozen",
        "V2_SUPPLEMENT_KIND": f"{prefix}-supplement",
        "V2_HELDOUT_KIND": f"{prefix}-heldout-logits",
        "V2_DEATH_KIND": f"{prefix}-death",
        "V2_SCORES_KIND": f"{prefix}-heldout-scores",
        "V2_REPORT_KIND": f"{prefix}-report",
        "V2_NOT_RUN_KIND": f"{prefix}-heldout-not-run",
    }
    for const_name, expected in expected_v2_kinds.items():
        assert _rust_str_const(rs, const_name) == expected

    # Quick2 parity preserved
    q_prefix = frozen_drv.QUICK2_BINDING.kind_prefix
    assert _rust_str_const(rs, "FAMILY") == frozen_drv.QUICK2_BINDING.family
    assert _rust_str_const(rs, "TRAIN_KIND") == f"{q_prefix}-train"
    assert _rust_str_const(rs, "FROZEN_KIND") == f"{q_prefix}-frozen"
    assert _rust_str_const(rs, "REPORT_KIND") == f"{q_prefix}-report"

    # ECE gate constant parity with preregistration
    calib_rs = CALIB_REPORT_RS.read_text(encoding="utf-8")
    prereg = json.loads(V2_PREREG.read_text(encoding="utf-8"))
    assert _rust_f64_const(calib_rs, "MAX_CALIBRATED_ECE_GATE") == 0.05
    assert prereg["split_and_validation"]["calibration_gate"]["max_calibrated_ece"] == 0.05
    gates = prereg["scoring_readings"]["stability_and_parity_gates"]
    assert gates["max_calibrated_ece_all_slots"] == 0.05


def test_v2_preregistration_prerequisites_remain_pending_owner_approval() -> None:
    prereg = json.loads(V2_PREREG.read_text(encoding="utf-8"))
    items = prereg["prerequisites_pending_owner_approval"]["items"]
    assert len(items) == 4
    assert all(item["status"] == "pending_owner_approval" for item in items)


def test_python_oof_calibration_eliminates_unattainable_thresholds_and_meets_ece_gate() -> None:
    # 500 synthetic train+val rows across 5 classes (100 positives per class = MIN_POSITIVES)
    n_options = 5
    labels = [i % n_options for i in range(500)]
    counts = validate_decidability(labels, n_options, min_positives=MIN_POSITIVES)
    assert counts == [100] * n_options

    folds = stratified_oof_folds(labels, n_options, k_folds=5, seed=20261111)
    assert len(folds) == len(labels)
    assert set(folds) == {0, 1, 2, 3, 4}

    # Well-separated logits yield 0 unattainable precision thresholds and ECE <= 0.05
    logits = np.full((len(labels), n_options), -3.0, dtype=np.float64)
    for i, y in enumerate(labels):
        logits[i, y] = 3.0
    cal = calibrate_slot(logits, labels, n_options)
    assert cal["precision_unattainable_on_val"] == 0
    assert cal["ece_cal"] is not None and cal["ece_cal"] <= 0.05
    assert len(cal["thresholds"]) == n_options * 2
