"""Tests for shared AURC, E-AURC, risk-coverage curve, and hard-PR abstention concentration.

Verifies:
1. ``qd_train.eval_harness.evaluate`` emits ``aurc``, ``e_aurc``, ``risk_coverage_curve``,
   and ``hard_pr_abstention_concentration`` (and withholds them as ``NotRun`` on degenerate heads).
2. Cross-language golden fixture parity between Python and Rust (``qd-gate-report``) within 1e-6.
3. Backward compatibility of ``SELECTIVE_RISK_GRID`` cutoffs in ``qd-gate-report``.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from qd_train.eval_harness import evaluate  # noqa: E402
from qd_train.ledger import (  # noqa: E402
    DEFAULT_DECISIONS_PATH,
    Environment,
    Ledger,
    Protocol,
    RunRecorder,
)
from qd_train.tristate import NotRun, Ran  # noqa: E402

GOLDEN_PATH = REPO / "fixtures" / "selective_prediction_golden.json"


def _healthy_probs_with_abstentions(
    n: int = 200, k: int = 4, seed: int = 19
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, size=n)
    logits = rng.normal(0.0, 1.2, size=(n, k))
    is_hard = np.zeros(n, dtype=bool)
    is_hard[: n // 4] = True
    # Easy rows get a strong signal; hard rows get a weak signal so abstentions concentrate there.
    logits[~is_hard, y[~is_hard]] += 2.6
    logits[is_hard, y[is_hard]] += 0.3
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)
    return probs, y, is_hard


def test_eval_harness_emits_aurc_e_aurc_curve_and_hard_pr_concentration():
    probs, y, is_hard = _healthy_probs_with_abstentions()
    report = evaluate(probs, y, hard_mask=is_hard)
    assert report.usable is True
    for key in ("aurc", "e_aurc", "risk_coverage_curve", "hard_pr_abstention_concentration"):
        assert key in report.metrics, f"eval_harness.evaluate must emit {key!r}"
        assert isinstance(report.metrics[key], Ran), f"{key} should be Ran on a healthy head"

    aurc = report.metrics["aurc"].value
    e_aurc = report.metrics["e_aurc"].value
    curve = report.metrics["risk_coverage_curve"].value
    conc = report.metrics["hard_pr_abstention_concentration"].value

    assert 0.0 <= aurc <= 1.0
    assert -1e-12 <= e_aurc <= aurc + 1e-12
    assert isinstance(curve, list) and len(curve) > 0
    assert {"threshold", "coverage", "abstention_rate", "selective_risk"}.issubset(curve[0].keys())
    assert conc > 1.0, "abstentions should concentrate on hard PRs"


def test_eval_harness_withholds_selective_metrics_on_degenerate_head():
    n, k = 120, 4
    probs = np.full((n, k), 0.001)
    probs[:, 0] = 0.997
    y = np.random.default_rng(5).integers(0, k, size=n)
    report = evaluate(probs, y)
    assert report.usable is False
    for key in ("aurc", "e_aurc", "risk_coverage_curve", "hard_pr_abstention_concentration"):
        assert key in report.metrics
        assert isinstance(report.metrics[key], NotRun)


def test_python_matches_golden_fixture():
    from qd_train.eval_harness import (
        compute_aurc_and_e_aurc,
        compute_hard_pr_abstention_concentration,
    )
    from qd_train.eval_metrics import aurc as canonical_aurc
    from qd_train.eval_metrics import e_aurc as canonical_e_aurc

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    tol = float(golden["tolerance"])
    aurc_tol = 1e-12
    for case in golden["cases"]:
        summary = compute_aurc_and_e_aurc(case["confidences"], case["correct"])
        exp = case["expected"]
        assert abs(summary["aurc"] - exp["aurc"]) <= aurc_tol, case["name"]
        assert abs(summary["oracle_aurc"] - exp["oracle_aurc"]) <= aurc_tol, case["name"]
        assert abs(summary["e_aurc"] - exp["e_aurc"]) <= aurc_tol, case["name"]
        assert (
            abs(summary["aurc"] - canonical_aurc(case["confidences"], case["correct"])) <= aurc_tol
        )
        assert (
            abs(summary["e_aurc"] - canonical_e_aurc(case["confidences"], case["correct"]))
            <= aurc_tol
        )
        assert len(summary["risk_coverage_curve"]) == exp["curve_len"], case["name"]

        strat = compute_hard_pr_abstention_concentration(
            case["margins"], case["abstained"], explicit_hard=case["is_hard"]
        )
        assert abs(strat["concentration"] - exp["hard_pr_abstention_concentration"]) <= tol
        assert abs(strat["hard_abstention_share"] - exp["hard_abstention_share"]) <= tol
        assert abs(strat["hard_base_rate"] - exp["hard_base_rate"]) <= tol


def test_optimal_tied_ranker_and_isotonic_pava_plateaus():
    from qd_train.eval_harness import compute_aurc_and_e_aurc
    from qd_train.eval_metrics import aurc as canonical_aurc
    from qd_train.eval_metrics import e_aurc as canonical_e_aurc

    # Optimal tied ranker must achieve exact e_aurc == 0.0 (never negative or -0.0).
    opt_confs = [0.9, 0.9, 0.2, 0.2]
    opt_ok = [True, True, False, False]
    opt_summary = compute_aurc_and_e_aurc(opt_confs, opt_ok)
    assert opt_summary["e_aurc"] == 0.0
    assert not math.copysign(1.0, opt_summary["e_aurc"]) < 0.0
    assert abs(opt_summary["aurc"] - opt_summary["oracle_aurc"]) <= 1e-12
    assert len(opt_summary["risk_coverage_curve"]) == 2

    # IsotonicPava-style 5-plateau distribution: permutation-invariant and matches eval_metrics.
    pava_confs = np.array(
        [0.95] * 40 + [0.80] * 40 + [0.60] * 40 + [0.40] * 40 + [0.15] * 40,
        dtype=np.float64,
    )
    pava_ok = np.array(
        ([True] * 38 + [False] * 2)
        + ([True] * 32 + [False] * 8)
        + ([True] * 24 + [False] * 16)
        + ([True] * 16 + [False] * 24)
        + ([True] * 6 + [False] * 34),
        dtype=bool,
    )
    sp = compute_aurc_and_e_aurc(pava_confs, pava_ok)
    assert abs(sp["aurc"] - canonical_aurc(pava_confs, pava_ok)) <= 1e-12
    assert abs(sp["e_aurc"] - canonical_e_aurc(pava_confs, pava_ok)) <= 1e-12
    assert len(sp["risk_coverage_curve"]) == 5

    # Permutation invariance under reversed input order.
    sp_rev = compute_aurc_and_e_aurc(pava_confs[::-1], pava_ok[::-1])
    assert abs(sp["aurc"] - sp_rev["aurc"]) <= 1e-12
    assert abs(sp["e_aurc"] - sp_rev["e_aurc"]) <= 1e-12
    assert sp["risk_coverage_curve"] == sp_rev["risk_coverage_curve"]


def test_compute_aurc_edge_cases_and_signed_zero():
    from qd_train.eval_harness import compute_aurc_and_e_aurc

    # -0.0 and +0.0 must be grouped together as a single tie group.
    sp_signed = compute_aurc_and_e_aurc([0.5, -0.0, 0.0], [True, True, False])
    sp_canon = compute_aurc_and_e_aurc([0.5, 0.0, 0.0], [True, True, False])
    assert len(sp_signed["risk_coverage_curve"]) == 2
    assert abs(sp_signed["aurc"] - sp_canon["aurc"]) <= 1e-12
    assert abs(sp_signed["e_aurc"] - sp_canon["e_aurc"]) <= 1e-12

    with pytest.raises(ValueError, match="non-empty"):
        compute_aurc_and_e_aurc([], [])
    with pytest.raises(ValueError, match="length"):
        compute_aurc_and_e_aurc([0.5, 0.4], [True])
    with pytest.raises(ValueError, match="finite"):
        compute_aurc_and_e_aurc([0.5, float("nan")], [True, False])
    with pytest.raises(ValueError, match="finite"):
        compute_aurc_and_e_aurc([0.5, float("inf")], [True, False])


@pytest.mark.parametrize(
    "case_name",
    ["held_out_pr_subset", "optimal_tied_plateau", "isotonic_pava_plateaus"],
)
def test_qd_gate_report_emits_aurc_and_matches_python_parity(
    tmp_path: Path, case_name: str
):
    from qd_train.eval_harness import (
        compute_aurc_and_e_aurc,
        compute_hard_pr_abstention_concentration,
    )

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    case = next(c for c in golden["cases"] if c["name"] == case_name)

    # Build a minimal valid verdicts JSONL + eval ledger row for qd-gate-report.
    ledger_path = tmp_path / "eval.jsonl"
    env = Environment(
        torch="2.12.1",
        transformers_sha="abc123",
        device="cpu",
        host="test",
        fla_present=NotRun(reason="test"),
        causal_conv1d_present=NotRun(reason="test"),
    )
    n = len(case["confidences"])
    n_correct = sum(1 for c in case["correct"] if c)
    n_abstained = sum(1 for a in case["abstained"] if a)

    with RunRecorder(
        Ledger(ledger_path),
        protocol=Protocol("d" * 64, "t" * 64, "b" * 40, "r" * 64, 7),
        run_kind="eval",
        repo=REPO,
        env=env,
        wall_clock_s=None,
        cost=None,
        recipe={"tool": "test_selective_prediction_aurc.py"},
    ) as rec:
        rec.metric("val_rows_decoded", Ran(passed=True, value=n, n=n, n_total=n))
        rec.metric("val_top1.choice", Ran(passed=True, value=n_correct / n, n=n_correct, n_total=n))
        rec.metric(
            "ood_abstain.in_distribution",
            Ran(passed=True, value=n_abstained / n, n=n_abstained, n_total=n),
        )
    eval_row_id = Ledger(ledger_path).rows()[-1].row_id

    # Construct 3-row (2 options + 1 noul) logits that yield exact target confidences & margins.
    verdicts_path = tmp_path / "verdicts.jsonl"
    lines = []
    for i, (conf, ok, abst, hard) in enumerate(
        zip(case["confidences"], case["correct"], case["abstained"], case["is_hard"], strict=True)
    ):
        # Softmax([ln(conf), ln((1-conf)*0.9), ln((1-conf)*0.1)]) -> probs[0] == conf
        p0 = float(conf)
        p1 = float((1.0 - p0) * 0.9)
        p2 = float((1.0 - p0) * 0.1)
        logits = [float(np.log(p0)), float(np.log(p1)), float(np.log(p2))]
        top = 0
        gold = 0 if ok else 1
        # Perm swaps option 0 and 1: perm = [1, 0]. Agree when top_permuted == 1, abstain when == 0.
        perm = [1, 0]
        top_permuted = 0 if abst else 1
        lines.append(
            json.dumps(
                {
                    "eval_row_id": eval_row_id,
                    "seed": 7,
                    "kind": "choice",
                    "row_id": f"pr_row_{i}",
                    "slot_name": "answer",
                    "family_id": "code.defect_class",
                    "language": "python",
                    "rows": 3,
                    "noul_row": 2,
                    "gold_row": gold,
                    "top": top,
                    "row_logits": logits,
                    "correct": ok,
                    "expected_abstain": False,
                    "difficulty": "hard" if hard else "easy",
                    "perm": perm,
                    "top_permuted": top_permuted,
                    "permutation_agreed": not abst,
                },
                sort_keys=True,
            )
        )
    verdicts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build and run qd-gate-report.
    build = subprocess.run(
        ["cargo", "build", "-p", "qd-runtime", "--bin", "qd-gate-report"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stderr
    binary = REPO / "target" / "debug" / "qd-gate-report"
    out_json = tmp_path / "gate_report.json"
    proc = subprocess.run(
        [
            str(binary),
            "--verdicts",
            str(verdicts_path),
            "--eval-ledger",
            str(ledger_path),
            "--decisions",
            str(DEFAULT_DECISIONS_PATH),
            "--out-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    row_rep = report["eval_rows"][0]
    assert "selective_prediction" in row_rep
    sp = row_rep["selective_prediction"]
    for key in ("aurc", "e_aurc", "risk_coverage_curve", "hard_pr_abstention_concentration"):
        assert key in sp, f"qd-gate-report must emit selective_prediction.{key}"
        assert sp[key]["state"] == "ran", f"{key} should be ran"

    # Cross-language parity within 1e-6.
    py_summary = compute_aurc_and_e_aurc(case["confidences"], case["correct"])
    py_strat = compute_hard_pr_abstention_concentration(
        case["margins"], case["abstained"], explicit_hard=case["is_hard"]
    )
    assert abs(sp["aurc"]["value"] - py_summary["aurc"]) <= 1e-6
    assert abs(sp["e_aurc"]["value"] - py_summary["e_aurc"]) <= 1e-6
    if case_name == "optimal_tied_plateau":
        assert sp["e_aurc"]["value"] == 0.0
    assert abs(sp["hard_pr_abstention_concentration"]["value"] - py_strat["concentration"]) <= 1e-6
    assert len(sp["risk_coverage_curve"]["value"]) == len(py_summary["risk_coverage_curve"])
    # Backward-compatible 4-cutoff grid is preserved alongside the full curve.
    assert "selective_risk_grid" in sp
    assert len(sp["selective_risk_grid"]["cutoffs"]) == 4
