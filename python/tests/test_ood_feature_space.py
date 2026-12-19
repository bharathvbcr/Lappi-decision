"""Tests for feature-space OOD detection, pre-registration, multi-family OOD suite,
structural admission breakdown, bf16 hidden-row parity, and offline fitting CLI."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

import ood_feature_fit  # noqa: E402

from qd_data.config import DataConfig  # noqa: E402
from qd_train import ood  # noqa: E402
from qd_train.ood import (  # noqa: E402
    OOD_CATEGORIES,
    SERVED_GENERAL_CHOICE_FAMILIES,
    OodCase,
    build_multi_family_ood_suite,
    check_structural_admission,
    ood_gate,
    ood_row_for_case,
)
from qd_train.ood_features import (  # noqa: E402
    DEV_OOD_UNSEEN_LANGUAGES,
    build_dev_ood_suite,
    calibrated_margin,
    conformal_p_value,
    conformal_threshold,
    final_hidden_row_bf16,
    fit_knn_cosine,
    fit_relative_mahalanobis,
    is_feature_ood,
    lookup_calibration_entry,
    round_bf16,
    score_feature_ood,
    split_fit_and_calibration,
    two_fold_is_even,
    validate_feature_ood,
)
from qd_train.tristate import Ran  # noqa: E402

PROSE = [f"Which of these statements about topic {i} is correct?" for i in range(120)]


def test_preregistration_spec_exists_and_forbids_heldout_reads():
    prereg_path = REPO / "campaign" / "ood-feature-space-preregistered.json"
    assert prereg_path.is_file()
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    assert prereg["detector"]["primary"] == "relative_mahalanobis"
    assert prereg["feature_extraction"]["layer"] == "final_norm"
    assert prereg["feature_extraction"]["hidden_width"] == 2048
    assert prereg["conformal_thresholding"]["alpha"] == pytest.approx(0.05)
    assert prereg["splits"]["held_out_families_read"] is False
    assert prereg["gates"]["ood_wilson_lower_floor"] == pytest.approx(0.90)
    assert prereg["gates"]["id_wilson_upper_cap"] == pytest.approx(0.05)
    assert prereg["gates"]["served_general_choice_families_count"] == 21


def test_dev_ood_suite_is_disjoint_from_gate_ood_suite():
    dev = build_dev_ood_suite(per_category=10, seed=0)
    assert len(dev) == 30
    dev_langs = {c.language for c in dev if c.category == "dev-unseen-language"}
    gate_langs = set(ood._UNSEEN)
    assert dev_langs == set(DEV_OOD_UNSEEN_LANGUAGES)
    assert not (dev_langs & gate_langs), "dev OOD languages must be disjoint from gate _UNSEEN"
    assert not (dev_langs & {"python", "go", "rust", "typescript"})
    assert [c.context for c in dev] == [
        c.context for c in build_dev_ood_suite(per_category=10, seed=0)
    ]
    assert [c.context for c in dev] != [
        c.context for c in build_dev_ood_suite(per_category=10, seed=1)
    ]


def test_two_fold_hash_split_is_deterministic_and_disjoint():
    row_ids = [f"row-{i:04d}" for i in range(400)]
    fit_idx, cal_idx = split_fit_and_calibration(row_ids, split_key="ood-feature-space-v1")
    assert set(fit_idx).isdisjoint(set(cal_idx))
    assert len(fit_idx) + len(cal_idx) == len(row_ids)
    # Roughly balanced (~50/50)
    assert 150 <= len(fit_idx) <= 250
    for i in fit_idx:
        assert two_fold_is_even("ood-feature-space-v1", row_ids[i])
    for i in cal_idx:
        assert not two_fold_is_even("ood-feature-space-v1", row_ids[i])


def test_relative_mahalanobis_and_knn_cosine_separate_id_from_ood():
    rng = random.Random(42)
    dim = 8

    def sample_id(n: int) -> list[list[float]]:
        return [
            [1.0 + rng.gauss(0.0, 0.1) if j == 0 else rng.gauss(0.0, 0.1) for j in range(dim)]
            for _ in range(n)
        ]

    def sample_ood(n: int) -> list[list[float]]:
        return [
            [rng.gauss(0.0, 0.1) if j != 1 else 2.5 + rng.gauss(0.0, 0.2) for j in range(dim)]
            for _ in range(n)
        ]

    fit_id = sample_id(150)
    cal_id = sample_id(100)
    test_id = sample_id(200)
    test_ood = sample_ood(200)

    # Diagonal Relative Mahalanobis
    bg = sample_id(50) + sample_ood(50)
    rmaha = fit_relative_mahalanobis(
        fit_id, cal_id, background_vectors=bg, shrinkage=1e-2, diagonal=True, alpha=0.05
    )
    validate_feature_ood(rmaha)
    id_fp = sum(is_feature_ood(v, rmaha) for v in test_id)
    ood_tp = sum(is_feature_ood(v, rmaha) for v in test_ood)
    assert ood_tp == len(test_ood)
    assert id_fp / len(test_id) <= 0.10

    # Full-covariance Mahalanobis
    full_maha = fit_relative_mahalanobis(fit_id, cal_id, shrinkage=1e-2, diagonal=False, alpha=0.05)
    validate_feature_ood(full_maha)
    assert sum(is_feature_ood(v, full_maha) for v in test_ood) == len(test_ood)

    # kNN-cosine
    knn = fit_knn_cosine(fit_id, cal_id, k=5, max_prototypes=60, alpha=0.05)
    validate_feature_ood(knn)
    assert sum(is_feature_ood(v, knn) for v in test_ood) == len(test_ood)
    assert sum(is_feature_ood(v, knn) for v in test_id) / len(test_id) <= 0.10

    # Gate passes at 0.90 OOD lower bound and 0.05 ID upper bound when separation is clean
    gate = ood_gate(ood_abstained=ood_tp, ood_total=len(test_ood), in_abstained=2, in_total=200)
    assert isinstance(gate, Ran) and gate.passed


def test_conformal_threshold_and_p_value():
    cal = [float(i) for i in range(1, 101)]
    thr = conformal_threshold(cal, alpha=0.05)
    # ceil(101 * 0.95) - 1 = 96 - 1 = 95 -> value 96.0
    assert thr == pytest.approx(96.0)
    assert conformal_p_value(200.0, cal) == pytest.approx(1.0 / 101.0)
    assert conformal_p_value(0.0, cal) == pytest.approx(1.0)


def test_bf16_final_hidden_row_parity_and_calibrated_margin():
    resid = [1.5, -0.5, 0.25, 2.0]
    norm_w = [0.0, 0.5, -0.25, 1.0]
    got = final_hidden_row_bf16(resid, norm_w, eps=1e-6)
    assert len(got) == 4
    # Every output value must be representable in bf16 (idempotent under round_bf16).
    for v in got:
        assert v == round_bf16(v)
        assert math.isfinite(v)

    # Calibrated margin: p_top - p_second
    m = calibrated_margin([4.0, 0.0, 0.0], temperature=1.0)
    assert 0.90 < m < 1.0
    assert calibrated_margin([1.0, 1.0, 1.0], temperature=1.0) == pytest.approx(0.0)


def test_lookup_calibration_entry_prefers_by_slot_then_letters():
    table = {
        "name": "test",
        "letters": {
            "choice:4": {"temperature": 1.0, "conformal_quantile": 0.1, "noul_margin": 0.2}
        },
        "by_slot": {
            "role_fit": {"temperature": 1.5, "conformal_quantile": 0.1, "noul_margin": 0.3}
        },
    }
    assert (
        lookup_calibration_entry(table, slot_name="role_fit", slot_kind="choice", rows=4)[
            "noul_margin"
        ]
        == 0.3
    )
    assert (
        lookup_calibration_entry(table, slot_name="answer", slot_kind="choice", rows=4)[
            "noul_margin"
        ]
        == 0.2
    )
    assert lookup_calibration_entry(table, slot_name="answer", slot_kind="choice", rows=9) is None


def test_multi_family_ood_suite_covers_all_21_served_general_choice_families():
    assert len(SERVED_GENERAL_CHOICE_FAMILIES) == 21
    assert "code.defect_class" not in SERVED_GENERAL_CHOICE_FAMILIES

    cases = build_multi_family_ood_suite(PROSE, per_family_per_category=1, seed=3)
    # 21 served general families + code.defect_class = 22 families * 3 categories = 66 cases
    assert len(cases) == 22 * len(OOD_CATEGORIES)
    families_seen = {c.family_id for c in cases}
    assert set(SERVED_GENERAL_CHOICE_FAMILIES) <= families_seen
    assert "code.defect_class" in families_seen
    # Deterministic
    assert [c.case_id for c in cases] == [
        c.case_id for c in build_multi_family_ood_suite(PROSE, per_family_per_category=1, seed=3)
    ]
    # Every case renders to a valid DataRow with matching family_id
    cfg = DataConfig()
    for case in cases:
        row = ood_row_for_case(case, config=cfg)
        assert row.family_id == case.family_id
        assert len(row.request.slots) >= 1


def test_structural_admission_separates_pre_and_post_admission_paths():
    prose_defect = OodCase(
        case_id="c1",
        category="prose",
        language="prose",
        path="notes.txt",
        context="What is the capital of France?",
        family_id="code.defect_class",
    )
    ok, reason = check_structural_admission(prose_defect)
    assert not ok and reason is not None

    unseen_defect = OodCase(
        case_id="c2",
        category="unseen-language",
        language="c",
        path="src/c_0.c",
        context="@@ -10,1 +10,1 @@\n-int a = 1;\n+int a = 2;\n",
        family_id="code.defect_class",
    )
    ok, reason = check_structural_admission(unseen_defect)
    assert not ok and reason is not None and "language_not_in_pool" in reason

    valid_defect = OodCase(
        case_id="c3",
        category="scrambled",
        language="python",
        path="src/ok.py",
        context="@@ -10,2 +10,2 @@\n x = 1\n-y = 2\n+y = 3\n",
        family_id="code.defect_class",
    )
    ok, reason = check_structural_admission(valid_defect)
    assert ok and reason is None

    general_case = OodCase(
        case_id="c4",
        category="prose",
        language="prose",
        path="notes.txt",
        context="Some prose context",
        family_id="openjev.nli",
    )
    ok, reason = check_structural_admission(
        general_case, trained_families=SERVED_GENERAL_CHOICE_FAMILIES
    )
    assert ok and reason is None
    ok, reason = check_structural_admission(general_case, trained_families=("boolq.reading",))
    assert not ok and reason == "task_not_trained:openjev.nli"


def test_offline_fitter_cli_writes_valid_calibration_json(tmp_path):
    rng = random.Random(123)
    extracted = tmp_path / "extracted.jsonl"
    lines = []
    for i in range(80):
        vec = [
            1.0 + rng.gauss(0.0, 0.05),
            rng.gauss(0.0, 0.05),
            rng.gauss(0.0, 0.05),
            rng.gauss(0.0, 0.05),
        ]
        lines.append(json.dumps({"row_id": f"train-row-{i:04d}", "final_hidden_row": vec}))
    extracted.write_text("\n".join(lines) + "\n", encoding="utf-8")

    base_cal = tmp_path / "base_calibration.json"
    base_cal.write_text(
        json.dumps(
            {
                "name": "v5-base",
                "letters": {
                    "choice:4": {"temperature": 1.0, "conformal_quantile": 0.1, "noul_margin": 0.05}
                },
                "span": None,
            }
        ),
        encoding="utf-8",
    )
    out_cal = tmp_path / "fitted_calibration.json"
    rc = ood_feature_fit.main(
        [
            "--fit",
            "--extracted-jsonl",
            str(extracted),
            "--base-calibration",
            str(base_cal),
            "--out-calibration",
            str(out_cal),
        ]
    )
    assert rc == 0
    saved = json.loads(out_cal.read_text(encoding="utf-8"))
    assert "feature_ood" in saved
    validate_feature_ood(saved["feature_ood"])
    # Verify ID vector scores low and OOD vector scores high
    id_score = score_feature_ood([1.0, 0.0, 0.0, 0.0], saved["feature_ood"])
    ood_score = score_feature_ood([-5.0, 5.0, 5.0, 5.0], saved["feature_ood"])
    assert ood_score > saved["feature_ood"]["conformal_threshold"] > id_score


def test_multi_seed_feature_ood_campaign_ledger_is_verified_and_passes_wilson_gate(
    tmp_path: Path,
):
    import ood_feature_campaign

    from qd_train.ledger import Ledger, classify_ledger

    ledger_path = REPO / "ledger" / "feature-ood-calibration-2026-12-19.jsonl"
    assert ledger_path.is_file(), f"missing new versioned ledger: {ledger_path}"
    state = classify_ledger(ledger_path)
    assert state.kind == "verified", f"ledger failed chain verification: {state}"

    rows = Ledger(ledger_path).rows()
    assert len(rows) >= 3
    seeds = {r.protocol.seed for r in rows}
    assert len(seeds) >= 3, f"expected >= 3 distinct seeds, got {seeds}"
    for row in rows:
        assert row.run_kind == "calibration"
        assert row.status == "completed"
        gate = row.gates["ood_abstain"]
        assert isinstance(gate, Ran) and gate.passed
        assert row.metrics["ood.sample_size"].value == 180
        assert float(row.metrics["ood.wilson_lower"].value) >= 0.90
        assert float(row.metrics["ood.in_distribution_wilson_upper"].value) <= 0.05

    # Re-running into a temporary ledger reproduces verified rows across 3 seeds.
    tmp_ledger = tmp_path / "campaign.jsonl"
    results = ood_feature_campaign.run_campaign(tmp_ledger, seeds=(0, 1, 2), overwrite=True)
    assert len(results) == 3
    assert classify_ledger(tmp_ledger).kind == "verified"
    assert all(r["gate"].passed and r["ood_wilson_lower"] >= 0.90 for r in results)
