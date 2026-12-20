"""Pure-Python / NumPy unit tests for the v2 LoRA pre-registration, scoring binding,
versioned v2 training driver, stratified OOF validation recovery, and offline d1-ultra
comparator reporting.

Runs in the portable CI ``.venv`` without requiring ``torch``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

import job_lora_run as frozen_drv  # noqa: E402
import job_lora_score as sc  # noqa: E402
import job_lora_v2_run as v2drv  # noqa: E402

from qd_train.ledger import (  # noqa: E402
    LEGACY_UNCHAINED_LEDGERS,
    LedgerChainError,
    classify_ledger,
)
from qd_train.v2_calibration import (  # noqa: E402
    COMPARATOR_AGGREGATE_KIND,
    MIN_POSITIVES,
    TARGETS,
    calibrate_slot,
    report_d1_ultra_offline,
    stratified_oof_folds,
    validate_decidability,
)

V2_PREREG = REPO / "campaign" / "job-model-lora-v2-preregistered.json"


@dataclasses.dataclass(frozen=True)
class _DummyRow:
    slot: str
    label: int
    k: int


def test_v2_preregistration_structure_and_prerequisites() -> None:
    assert V2_PREREG.is_file()
    reg = v2drv.load_v2_registration(V2_PREREG)
    assert reg.data["format"] == v2drv.V2_REGISTRATION_FORMAT
    assert reg.data["name"] == v2drv.V2_REGISTRATION_NAME
    assert reg.seeds == (0, 1, 2)
    assert reg.text_mode == "redacted_v1"
    prereqs = reg.data["prerequisites_pending_owner_approval"]["items"]
    assert len(prereqs) == 4
    assert all(item["status"] == "pending_owner_approval" for item in prereqs)
    sharding = reg.data["scoring_readings"]["sharding"]
    assert sharding["default_shard_rows"] == 4000
    assert sharding["per_shard_cap_s"] == 14400
    assert sharding["test_sets"] == ["test_time", "test_employer"]
    assert sharding["checkpoint_dir_enabled"] is True


def test_job_lora_score_v2_binding_and_constants(tmp_path: Path) -> None:
    assert sc.DEFAULT_SHARD_ROWS == 4_000
    assert sc.PER_SHARD_CAP_S == 14_400.0
    assert sc.DEVICE == "mps"
    assert sc.DTYPE == "bf16"
    # Verify test_job_lora_score.py static invariants remain satisfied
    code = Path(sc.__file__).read_text(encoding="utf-8")
    assert "with_fp32_fallback(" not in code
    assert "optim" not in code.replace("optimizer", "")

    reg = sc.load_scoring_registration(V2_PREREG)
    assert reg.binding is sc.V2_BINDING
    assert reg.seeds == (0, 1, 2)
    assert reg.batch_tokens == 16_384
    assert reg.sha256 == hashlib.sha256(V2_PREREG.read_bytes()).hexdigest()

    # Refuses a v2 registration copied outside its bound path
    copied = tmp_path / "copied-v2.json"
    copied.write_bytes(V2_PREREG.read_bytes())
    with pytest.raises(sc.ScoreRefusal, match="not the bound v2 registration path"):
        sc.load_scoring_registration(copied)

    # Refuses unrelated v1 registrations via the frozen driver
    with pytest.raises(frozen_drv.JobLoraRefusal):
        sc.load_scoring_registration(REPO / "campaign" / "job-model-preregistered.json")


def test_v2_driver_class_weights_and_focal_loss() -> None:
    # Imbalanced sponsorship-like slot: class 0 has 100 rows, class 1 has 10, class 2 has 5
    rows = (
        [_DummyRow("career.jd_sponsorship", 0, 3)] * 100
        + [_DummyRow("career.jd_sponsorship", 1, 3)] * 10
        + [_DummyRow("career.jd_sponsorship", 2, 3)] * 5
    )
    w_inv = v2drv.compute_class_weights(rows, mode="inverse_freq")["career.jd_sponsorship"]
    w_eff = v2drv.compute_class_weights(rows, mode="effective_num", beta=0.999)[
        "career.jd_sponsorship"
    ]
    w_none = v2drv.compute_class_weights(rows, mode="none")["career.jd_sponsorship"]

    assert w_none == [1.0, 1.0, 1.0]
    assert math.isclose(sum(w_inv) / 3.0, 1.0, rel_tol=1e-9)
    assert math.isclose(sum(w_eff) / 3.0, 1.0, rel_tol=1e-9)
    # Minority class receives strictly higher weight than majority class
    assert w_inv[2] > w_inv[1] > w_inv[0]
    assert w_eff[2] > w_eff[1] > w_eff[0]

    logits = np.array([[2.0, -1.0, -2.0], [-1.0, 0.2, 0.1], [-2.0, -1.0, -0.5]], dtype=np.float64)
    labels = [0, 1, 2]
    ks = [3, 3, 3]
    slots = ["career.jd_sponsorship"] * 3

    ce = v2drv.v2_choice_loss_numpy(logits, labels, ks, slots, loss_mode="ce")
    cb = v2drv.v2_choice_loss_numpy(
        logits,
        labels,
        ks,
        slots,
        loss_mode="class_balanced",
        class_weights={"career.jd_sponsorship": w_eff},
    )
    focal = v2drv.v2_choice_loss_numpy(
        logits,
        labels,
        ks,
        slots,
        loss_mode="focal",
        class_weights={"career.jd_sponsorship": w_eff},
        focal_gamma=2.0,
        label_smoothing=0.02,
    )
    assert all(math.isfinite(x) and x > 0.0 for x in (ce, cb, focal))
    # Focal loss down-weights easy examples relative to unweighted CE on well-classified rows
    easy_logits = np.array([[5.0, -5.0, -5.0]], dtype=np.float64)
    easy_ce = v2drv.v2_choice_loss_numpy(
        easy_logits, [0], [3], ["career.jd_sponsorship"], loss_mode="ce"
    )
    easy_focal = v2drv.v2_choice_loss_numpy(
        easy_logits, [0], [3], ["career.jd_sponsorship"], loss_mode="focal", focal_gamma=2.0
    )
    assert easy_focal < easy_ce


def test_v2_driver_enforces_consistent_text_mode_and_refuses_legacy_ledger(tmp_path: Path) -> None:
    assert v2drv.check_consistent_text_rendering({"text_mode": "redacted_v1"}) == "redacted_v1"
    with pytest.raises(v2drv.JobLoraV2Refusal, match="text_mode"):
        v2drv.check_consistent_text_rendering({"text_mode": "raw"})
    with pytest.raises(v2drv.JobLoraV2Refusal, match="text_mode"):
        v2drv.check_consistent_text_rendering({})

    v2_ledger = tmp_path / "job-model-lora-v2-2026-12-19.jsonl"
    v2drv.append_v2_ledger_row(
        v2_ledger, {"kind": v2drv.V2_TRAIN_KIND, "family": v2drv.V2_FAMILY, "seed": 0}
    )
    assert classify_ledger(v2_ledger).kind == "verified"

    for legacy_name in sorted(LEGACY_UNCHAINED_LEDGERS):
        with pytest.raises(LedgerChainError):
            v2drv.append_v2_ledger_row(
                tmp_path / legacy_name, {"kind": v2drv.V2_TRAIN_KIND, "seed": 0}
            )


def test_stratified_oof_validation_achieves_zero_precision_unattainable_and_low_ece() -> None:
    # 4 slots (5 + 4 + 4 + 5 = 18 options) x 3 seeds x 2 targets = 108 thresholds
    slot_ks = {"role_fit": 5, "sponsorship": 4, "work_mode": 4, "seniority": 5}
    rng = np.random.default_rng(20261219)
    total_unattainable = 0
    total_thresholds = 0

    for seed in (0, 1, 2):
        for slot, k in slot_ks.items():
            # Recovered val / OOF pool has >= 120 positives per class (> MIN_POSITIVES = 100)
            labels = [c for c in range(k) for _ in range(120)]
            folds = stratified_oof_folds(labels, k, k_folds=5, seed=20261111 + seed)
            assert len(folds) == len(labels)
            # Every fold receives exact 120 / 5 = 24 rows per class
            for f in range(5):
                for c in range(k):
                    cnt = sum(1 for y, fd in zip(labels, folds, strict=True) if y == c and fd == f)
                    assert cnt == 24
            counts = validate_decidability(labels, k, min_positives=MIN_POSITIVES)
            assert all(c >= MIN_POSITIVES for c in counts)

            # Well-calibrated logits with realistic signal
            logits = rng.normal(0.0, 0.7, size=(len(labels), k))
            for i, y in enumerate(labels):
                logits[i, y] += 3.2
            cal = calibrate_slot(logits, labels, k, targets=TARGETS, min_positives=MIN_POSITIVES)
            total_unattainable += cal["precision_unattainable_on_val"]
            total_thresholds += len(cal["thresholds"])
            ece_val = cal["ece_cal"]
            assert ece_val is not None and ece_val <= 0.05, (slot, seed, ece_val)

    assert total_thresholds == 3 * 18 * 2 == 108
    assert total_unattainable == 0


def test_offline_d1_ultra_comparator_reporter_zero_spend_and_chain_verified(tmp_path: Path) -> None:
    comp_path = tmp_path / "test_employer.jsonl"
    records = [
        {
            "row": 0,
            "slot": "sponsorship",
            "cluster_id": "c0",
            "stratum": None,
            "in_b1": True,
            "reference": 0,
            "d1": 0,
            "haiku": 0,
            "d1_p": 0.92,
        },
        {
            "row": 1,
            "slot": "sponsorship",
            "cluster_id": "c1",
            "stratum": None,
            "in_b1": True,
            "reference": 1,
            "d1": 1,
            "haiku": 1,
            "d1_p": 0.88,
        },
        {
            "row": 2,
            "slot": "sponsorship",
            "cluster_id": "c2",
            "stratum": None,
            "in_b1": False,
            "reference": 1,
            "d1": 0,
            "haiku": 1,
            "d1_p": 0.60,
        },
        {
            "row": 3,
            "slot": "sponsorship",
            "cluster_id": "c3",
            "stratum": None,
            "in_b1": False,
            "reference": 0,
            "d1": "uncovered",
            "haiku": 0,
        },
    ]
    comp_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    out_ledger = tmp_path / "job-model-lora-v2-2026-12-19.jsonl"
    rows = report_d1_ultra_offline(
        {"test_employer": comp_path},
        {"sponsorship": 2},
        out_ledger=out_ledger,
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == COMPARATOR_AGGREGATE_KIND
    assert row["comparator"] == "d1-ultra"
    assert row["paid_api_calls"] == 0
    assert row["cost_usd"] == 0.0
    cell = row["cells"][0]
    assert cell["cell"] == "test_employer"
    assert cell["n"] == 4
    assert cell["covered"] == 3
    assert cell["uncovered"] == 1
    assert cell["macro_f1"] is not None and 0.0 < cell["macro_f1"] <= 1.0
    assert cell["ece"] is not None and 0.0 <= cell["ece"] <= 1.0
    assert cell["ece_status"] == "computed"
    assert classify_ledger(out_ledger).kind == "verified"
