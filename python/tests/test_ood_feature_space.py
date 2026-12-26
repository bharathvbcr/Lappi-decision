"""Tests for feature-space OOD detection, pre-registration, multi-family OOD suite,
structural admission breakdown, bf16 hidden-row parity, and offline fitting CLI."""

from __future__ import annotations

import ast
import json
import math
import random
import sys
from collections.abc import Mapping, Sequence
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
    calibrate_logits,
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


def test_lookup_calibration_entry_precedence_by_slot_by_family_then_letters():
    table = {
        "name": "multi-family-v2",
        "letters": {
            "choice:5": {"temperature": 1.0, "conformal_quantile": 0.1, "noul_margin": 0.10}
        },
        "by_family": {
            "code.defect_class|choice:5": {
                "temperature": 1.2,
                "conformal_quantile": 0.15,
                "noul_margin": 0.25,
            },
            "devcouncil.verdict|choice:5": {
                "temperature": 0.9,
                "conformal_quantile": 0.20,
                "noul_margin": 0.40,
            },
        },
        "by_slot": {
            "role_fit": {"temperature": 1.5, "conformal_quantile": 0.1, "noul_margin": 0.50}
        },
        "span": {"temperature": 1.0, "conformal_quantile": 0.05, "noul_margin": 0.01},
    }
    # by_slot wins over by_family and letters
    assert (
        lookup_calibration_entry(
            table,
            slot_name="role_fit",
            slot_kind="choice",
            rows=5,
            family_id="code.defect_class",
        )["noul_margin"]
        == 0.50
    )
    # by_family wins over letters when family_id matches
    assert (
        lookup_calibration_entry(
            table,
            slot_name="defect_class",
            slot_kind="choice",
            rows=5,
            family_id="code.defect_class",
        )["noul_margin"]
        == 0.25
    )
    assert (
        lookup_calibration_entry(
            table,
            slot_name="verdict",
            slot_kind="choice",
            rows=5,
            family_id="devcouncil.verdict",
        )["noul_margin"]
        == 0.40
    )
    # unknown family or None falls back to letters
    assert (
        lookup_calibration_entry(
            table,
            slot_name="answer",
            slot_kind="choice",
            rows=5,
            family_id="other.family",
        )["noul_margin"]
        == 0.10
    )
    assert (
        lookup_calibration_entry(
            table, slot_name="answer", slot_kind="choice", rows=5, family_id=None
        )["noul_margin"]
        == 0.10
    )
    # span ignores by_slot and by_family
    assert (
        lookup_calibration_entry(
            table,
            slot_name="role_fit",
            slot_kind="span",
            rows=5,
            family_id="code.defect_class",
        )["noul_margin"]
        == 0.01
    )


def test_calibrate_logits_v2_calibrators_thresholds_and_conformal_parity():
    # Legacy entry omitting V2 fields defaults to temperature + split + no dual/class thresholds
    legacy = {"temperature": 1.0, "conformal_quantile": 0.2, "noul_margin": 0.1}
    res = calibrate_logits([4.0, 0.0, 0.0], legacy)
    assert res.top == 0
    assert res.margin == pytest.approx(calibrated_margin([4.0, 0.0, 0.0], 1.0))
    assert res.conformal_set == (0,)
    assert res.band == "accept"
    assert not res.should_abstain

    # Split conformal empty set when no probability clears conformal_quantile
    strict_split = {"temperature": 1.0, "conformal_quantile": 0.99, "noul_margin": 0.0}
    res_empty = calibrate_logits([1.0, 0.5, 0.0], strict_split)
    assert res_empty.conformal_set == ()

    # Weighted conformal always retains top even when p_top < conformal_quantile
    weighted = {
        "temperature": 1.0,
        "conformal_quantile": 0.99,
        "noul_margin": 0.0,
        "conformal_mode": {"mode": "weighted", "ess": 100.0, "max_weight": 2.0},
    }
    res_weighted = calibrate_logits([1.0, 0.5, 0.0], weighted)
    assert res_weighted.conformal_set == (0,)

    # Adaptive conformal (APS) accumulates descending probs until aps_quantile
    adaptive = {
        "temperature": 1.0,
        "conformal_quantile": 0.99,
        "noul_margin": 0.0,
        "conformal_mode": {"mode": "adaptive", "aps_quantile": 0.80},
    }
    res_aps = calibrate_logits([0.0, 1.0, 1.2], adaptive)
    assert res_aps.top == 2
    assert res_aps.conformal_set == (1, 2)

    # Dual thresholds [0.35, 0.80]: Accept / Abstain / Reject bands
    dual = {
        "temperature": 1.0,
        "conformal_quantile": 0.2,
        "noul_margin": 0.0,
        "t_low": 0.35,
        "t_high": 0.80,
    }
    hi = calibrate_logits([4.0, 0.0, 0.0], dual)
    assert hi.band == "accept" and not hi.should_abstain
    mid = calibrate_logits([1.0, 0.0, 0.0], dual)
    assert 0.35 < mid.probs[mid.top] < 0.80
    assert mid.band == "abstain" and mid.should_abstain
    lo = calibrate_logits([0.0, 0.0, 0.0, 0.0], dual)
    assert lo.band == "reject" and not lo.should_abstain

    # Binary Platt scaling (K == 2) and multi-class Platt scaling (K > 2)
    platt_bin = {
        "temperature": 1.0,
        "conformal_quantile": 0.1,
        "noul_margin": 0.0,
        "calibrator": {"mode": "platt", "slope": 2.0, "intercept": -1.0},
    }
    p_bin = calibrate_logits([0.5, 0.0], platt_bin)
    # diff = 0.5 -> slope*diff + intercept = 0.0 -> sigmoid(0) = 0.5
    assert p_bin.probs[0] == pytest.approx(0.5)
    assert p_bin.probs[1] == pytest.approx(0.5)

    platt_multi = {
        "temperature": 1.0,
        "conformal_quantile": 0.1,
        "noul_margin": 0.0,
        "calibrator": {"mode": "platt", "slope": 1.5, "intercept": -0.5},
        "t_low": 0.3,
        "t_high": 0.85,
    }
    assert calibrate_logits([1.0, 0.0, 0.0], platt_multi).should_abstain
    assert not calibrate_logits([5.0, 0.0, 0.0], platt_multi).should_abstain

    # Isotonic PAVA + class_thresholds (both str JSON keys and int keys)
    pava_str_keys = {
        "temperature": 1.0,
        "conformal_quantile": 0.0,
        "noul_margin": 0.0,
        "calibrator": {
            "mode": "isotonic_pava",
            "knots": [[0.6, 0.55], [0.85, 0.82], [1.0, 0.95]],
        },
        "class_thresholds": {"0": 0.90},
        "conformal_mode": {"mode": "adaptive", "aps_quantile": 0.90},
    }
    iso_mid = calibrate_logits([1.5, 0.0, 0.0], pava_str_keys)
    assert iso_mid.top == 0
    assert iso_mid.probs[0] == pytest.approx(0.82)
    assert iso_mid.should_abstain
    assert iso_mid.top in iso_mid.conformal_set

    iso_hi = calibrate_logits([5.0, 0.0, 0.0], pava_str_keys)
    assert iso_hi.probs[0] == pytest.approx(0.95)
    assert not iso_hi.should_abstain

    pava_int_keys = {**pava_str_keys, "class_thresholds": {0: 0.90}}
    assert calibrate_logits([1.5, 0.0, 0.0], pava_int_keys).should_abstain


def test_choice_rule_abstentions_v2_calibration_torch_free():
    src = (REPO / "tools" / "real_ft_run.py").read_text(encoding="utf-8")
    fn = None
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == "choice_rule_abstentions":
            ns: dict[str, object] = {
                "Mapping": Mapping,
                "Sequence": Sequence,
                "lookup_calibration_entry": lookup_calibration_entry,
                "calibrate_logits": calibrate_logits,
                "is_feature_ood": is_feature_ood,
            }
            seg = ast.get_source_segment(src, node)
            assert seg is not None
            exec("from __future__ import annotations\n" + seg, ns)
            fn = ns["choice_rule_abstentions"]
            break
    assert fn is not None

    perm = (1, 2, 3, 0)
    calibration = {
        "name": "per-family-v2",
        "letters": {
            "choice:5": {"temperature": 1.0, "conformal_quantile": 0.1, "noul_margin": 0.05}
        },
        "by_family": {
            "fam.platt_dual|choice:5": {
                "temperature": 1.0,
                "conformal_quantile": 0.1,
                "noul_margin": 0.0,
                "calibrator": {"mode": "platt", "slope": 1.5, "intercept": -0.5},
                "t_low": 0.30,
                "t_high": 0.85,
            },
            "fam.pava_cls|choice:5": {
                "temperature": 1.0,
                "conformal_quantile": 0.0,
                "noul_margin": 0.0,
                "calibrator": {
                    "mode": "isotonic_pava",
                    "knots": [[0.6, 0.55], [0.85, 0.80], [1.0, 0.96]],
                },
                "class_thresholds": {"1": 0.90},
                "conformal_mode": {"mode": "adaptive", "aps_quantile": 0.90},
            },
            "fam.split_empty|choice:5": {
                "temperature": 1.0,
                "conformal_quantile": 0.95,
                "noul_margin": 0.0,
                "conformal_mode": {"mode": "split"},
            },
        },
    }

    mid_logits = [0.0, 1.5, 0.0, 0.0, 0.0]
    hi_logits = [0.0, 5.0, 0.0, 0.0, 0.0]

    def perm_logits(logits: list[float]) -> list[float]:
        return [logits[perm[j]] for j in range(4)] + [logits[4]]

    def verdict(
        row: str, top: int, logits: list[float], family_id: str | None
    ) -> dict[str, object]:
        d: dict[str, object] = {
            "kind": "choice",
            "row_id": row,
            "slot_name": "defect_class",
            "top": top,
            "noul_row": 4,
            "rows": 5,
            "expected_abstain": False,
            "correct": True,
            "row_logits": logits,
        }
        if family_id is not None:
            d["family_id"] = family_id
        return d

    rows = [
        ("platt-mid", mid_logits, "fam.platt_dual"),
        ("platt-hi", hi_logits, "fam.platt_dual"),
        ("pava-mid", mid_logits, "fam.pava_cls"),
        ("pava-hi", hi_logits, "fam.pava_cls"),
        ("split-empty", mid_logits, "fam.split_empty"),
        ("no-family", mid_logits, None),
    ]
    first = {"verdicts": [verdict(r, 1, lg, fam) for r, lg, fam in rows]}
    second = {"verdicts": [verdict(r, perm.index(1), perm_logits(lg), fam) for r, lg, fam in rows]}
    perms = {(r, "defect_class"): perm for r, _, _ in rows}
    got = fn(first, second, perms, calibration=calibration)
    assert got == {
        "platt-mid": True,
        "platt-hi": False,
        "pava-mid": True,
        "pava-hi": False,
        "split-empty": True,
        "no-family": False,
    }


def test_lookup_calibration_entry_scopes_by_family_id_between_by_slot_and_letters():
    table = {
        "name": "family-scoped",
        "letters": {
            "choice:4": {"temperature": 1.0, "conformal_quantile": 0.1, "noul_margin": 0.2}
        },
        "by_family": {
            "code.defect_class|choice:4": {
                "temperature": 1.2,
                "conformal_quantile": 0.1,
                "noul_margin": 0.45,
            }
        },
        "by_slot": {
            "role_fit": {"temperature": 1.5, "conformal_quantile": 0.1, "noul_margin": 0.3}
        },
    }
    # by_slot takes precedence over by_family and letters
    assert (
        lookup_calibration_entry(
            table,
            slot_name="role_fit",
            slot_kind="choice",
            rows=4,
            family_id="code.defect_class",
        )["noul_margin"]
        == 0.3
    )
    # by_family takes precedence over letters when family_id matches
    assert (
        lookup_calibration_entry(
            table,
            slot_name="verdict",
            slot_kind="choice",
            rows=4,
            family_id="code.defect_class",
        )["noul_margin"]
        == 0.45
    )
    # Unknown family_id falls back to letters
    assert (
        lookup_calibration_entry(
            table,
            slot_name="verdict",
            slot_kind="choice",
            rows=4,
            family_id="other.family",
        )["noul_margin"]
        == 0.2
    )


def test_ood_gate_and_choice_abstentions_apply_family_margin_and_fail_closed_feature_ood():
    import ast
    from collections.abc import Mapping

    from qd_train.ood import choice_abstentions, feature_ood_abstentions

    perm = (1, 2, 3, 0)
    id_vec = [1.0, 0.0, 0.0, 0.0]
    ood_vec = [1.0, 4.0, 0.0, 0.0]
    high_logits_p1 = [0.0, 8.0, 0.0, 0.0, 0.0]  # top=1, high margin (~0.99)
    high_logits_p2 = [8.0, 0.0, 0.0, 0.0, 0.0]  # top=0 -> perm[0]=1, high margin (~0.99)
    med_logits_p2 = [1.5, 0.0, 0.0, 0.0, 0.0]  # top=0 -> perm[0]=1, margin ~0.41

    cal = {
        "name": "test-cal",
        "letters": {
            "choice:5": {"temperature": 1.0, "conformal_quantile": 0.1, "noul_margin": 0.2}
        },
        "by_family": {
            "code.defect_class|choice:5": {
                "temperature": 1.0,
                "conformal_quantile": 0.1,
                "noul_margin": 0.6,
            }
        },
        "feature_ood": {
            "kind": "relative_mahalanobis",
            "dim": 4,
            "mean": [1.0, 0.0, 0.0, 0.0],
            "precision": {"storage": "diagonal", "diag": [2.0, 2.0, 2.0, 2.0]},
            "conformal_threshold": 2.0,
            "conformal_alpha": 0.05,
            "calibration_n": 100,
        },
    }

    def verdict(
        row_id: str,
        top: int,
        logits: list[float],
        hidden: list[float] | None,
        *,
        family_id: str = "other.family",
    ) -> dict:
        rec: dict = {
            "kind": "choice",
            "row_id": row_id,
            "slot_name": "verdict",
            "family_id": family_id,
            "top": top,
            "noul_row": 4,
            "expected_abstain": False,
            "row_logits": logits,
            "rows": 5,
        }
        if hidden is not None:
            rec["final_hidden_row"] = hidden
        return rec

    first = {
        "verdicts": [
            verdict("id_ok", 1, high_logits_p1, id_vec),
            verdict("pass2_ood", 1, high_logits_p1, id_vec),
            verdict("pass2_fam_margin", 1, high_logits_p1, id_vec, family_id="code.defect_class"),
            verdict("pass2_other_ok", 1, high_logits_p1, id_vec, family_id="other.family"),
        ]
    }
    second = {
        "verdicts": [
            verdict("id_ok", 0, high_logits_p2, id_vec),
            verdict("pass2_ood", 0, high_logits_p2, ood_vec),
            verdict("pass2_fam_margin", 0, med_logits_p2, id_vec, family_id="code.defect_class"),
            verdict("pass2_other_ok", 0, med_logits_p2, id_vec, family_id="other.family"),
        ]
    }
    perms = {
        (rid, "verdict"): perm
        for rid in ("id_ok", "pass2_ood", "pass2_fam_margin", "pass2_other_ok")
    }

    got = choice_abstentions(first, second, perms, calibration=cal)
    assert got == {
        "id_ok": False,
        "pass2_ood": True,
        "pass2_fam_margin": True,  # family noul_margin=0.6 > 0.41 on pass 2
        "pass2_other_ok": False,  # fallback letters noul_margin=0.2 < 0.41 on pass 2
    }

    # Verify tools/real_ft_run.py::choice_rule_abstentions matches (loaded via AST, no torch)
    src = (REPO / "tools" / "real_ft_run.py").read_text(encoding="utf-8")
    ns: dict[str, object] = {"Mapping": Mapping}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == "choice_rule_abstentions":
            exec("from __future__ import annotations\n" + ast.get_source_segment(src, node), ns)
            break
    choice_rule_abstentions = ns["choice_rule_abstentions"]
    assert choice_rule_abstentions(first, second, perms, calibration=cal) == got

    # Feature-space abstentions alone catch pass 2 OOD
    feat_got = feature_ood_abstentions(first, second, perms, cal["feature_ood"])
    assert feat_got == {
        "id_ok": False,
        "pass2_ood": True,
        "pass2_fam_margin": False,
        "pass2_other_ok": False,
    }

    # Missing final_hidden_row on pass 1 or pass 2 raises ValueError (fail closed)
    missing_p1_first = {"verdicts": [verdict("miss1", 1, high_logits_p1, None)]}
    missing_p1_second = {"verdicts": [verdict("miss1", 0, high_logits_p2, id_vec)]}
    with pytest.raises(ValueError, match="final_hidden_row is missing on pass 1"):
        choice_abstentions(
            missing_p1_first, missing_p1_second, {("miss1", "verdict"): perm}, calibration=cal
        )

    missing_p2_first = {"verdicts": [verdict("miss2", 1, high_logits_p1, id_vec)]}
    missing_p2_second = {"verdicts": [verdict("miss2", 0, high_logits_p2, None)]}
    with pytest.raises(ValueError, match="final_hidden_row is missing on pass 2"):
        choice_abstentions(
            missing_p2_first, missing_p2_second, {("miss2", "verdict"): perm}, calibration=cal
        )
    with pytest.raises(ValueError, match="final_hidden_row is missing on pass 2"):
        feature_ood_abstentions(
            missing_p2_first,
            missing_p2_second,
            {("miss2", "verdict"): perm},
            cal["feature_ood"],
        )

    # ood_gate scores two-pass verdicts directly with calibrated noul_margin + feature_ood
    ood_first = {
        "verdicts": [verdict(f"o{i}", 1, high_logits_p1, id_vec) for i in range(60)]
    }
    ood_second = {
        "verdicts": [verdict(f"o{i}", 0, high_logits_p2, ood_vec) for i in range(60)]
    }
    ood_perms = {(f"o{i}", "verdict"): perm for i in range(60)}
    in_first = {
        "verdicts": [verdict(f"i{i}", 1, high_logits_p1, id_vec) for i in range(200)]
    }
    in_second = {
        "verdicts": [verdict(f"i{i}", 0, high_logits_p2, id_vec) for i in range(200)]
    }
    in_perms = {(f"i{i}", "verdict"): perm for i in range(200)}
    gate = ood_gate(
        ood_first=ood_first,
        ood_second=ood_second,
        ood_perms=ood_perms,
        in_first=in_first,
        in_second=in_second,
        in_perms=in_perms,
        calibration=cal,
    )
    assert gate.passed is True
    assert gate.value == pytest.approx(1.0)
    assert "calibrated min(margin1, margin2) < noul_margin" in gate.detail
    assert "fail-closed feature_ood across both passes" in gate.detail
    assert "is not applied" not in gate.detail
