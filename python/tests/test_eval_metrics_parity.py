"""Cross-language golden fixture and edge-case tests for ``qd_train.eval_metrics``.

Mirrored in Rust by ``crates/qd-runtime/tests/eval_metrics_parity.rs`` over the exact same
``fixtures/eval_metrics_golden.json`` file, pinning both implementations within ``1e-12``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from qd_train.eval_metrics import (
    DEFAULT_ECE_BINS,
    SELECTIVE_RISK_TARGETS,
    aurc,
    brier_score,
    classwise_ece,
    coverage_at_risk,
    e_aurc,
    ece_em,
    ece_ew,
    maximum_calibration_error,
)

REPO = Path(__file__).resolve().parents[2]
GOLDEN_PATH = REPO / "fixtures" / "eval_metrics_golden.json"
TOL = 1e-12


def _load_golden() -> dict[str, object]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case",
    _load_golden()["cases"],  # type: ignore[index]
    ids=lambda c: c["name"],
)
def test_golden_parity(case: dict[str, object]) -> None:
    probs = np.asarray(case["probs"], dtype=np.float64)
    labels = np.asarray(case["labels"], dtype=int)
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    expected: dict[str, object] = case["expected"]  # type: ignore[assignment]

    ew, ew_bins = ece_ew(probs, labels, n_bins=DEFAULT_ECE_BINS)
    assert math.isclose(ew, float(expected["ece_ew15"]), abs_tol=TOL, rel_tol=0.0)  # type: ignore[arg-type]
    assert ew_bins == expected["ece_ew15_populated_bins"]

    em, em_bins = ece_em(probs, labels, n_bins=DEFAULT_ECE_BINS)
    assert math.isclose(em, float(expected["ece_em15"]), abs_tol=TOL, rel_tol=0.0)  # type: ignore[arg-type]
    assert em_bins == expected["ece_em15_populated_bins"]

    mce_val, mce_bins = maximum_calibration_error(probs, labels, n_bins=DEFAULT_ECE_BINS)
    assert math.isclose(mce_val, float(expected["mce"]), abs_tol=TOL, rel_tol=0.0)  # type: ignore[arg-type]
    assert mce_bins == expected["mce_populated_bins"]

    brier_val = brier_score(probs, labels)
    assert math.isclose(brier_val, float(expected["brier"]), abs_tol=TOL, rel_tol=0.0)  # type: ignore[arg-type]

    cw_val = classwise_ece(probs, labels, n_bins=DEFAULT_ECE_BINS)
    assert math.isclose(cw_val, float(expected["classwise_ece"]), abs_tol=TOL, rel_tol=0.0)  # type: ignore[arg-type]

    aurc_val = aurc(conf, correct)
    assert math.isclose(aurc_val, float(expected["aurc"]), abs_tol=TOL, rel_tol=0.0)  # type: ignore[arg-type]

    e_aurc_val = e_aurc(conf, correct)
    assert math.isclose(e_aurc_val, float(expected["e_aurc"]), abs_tol=TOL, rel_tol=0.0)  # type: ignore[arg-type]
    assert e_aurc_val >= 0.0

    cov_expected: dict[str, float] = expected["coverage_at_risk"]  # type: ignore[assignment]
    for target in SELECTIVE_RISK_TARGETS:
        got_cov = coverage_at_risk(conf, correct, target)
        assert math.isclose(got_cov, cov_expected[f"{target:.2f}"], abs_tol=TOL, rel_tol=0.0)


def test_selective_risk_is_permutation_invariant_under_ties() -> None:
    conf = np.array([0.8, 0.8, 0.8, 0.5, 0.5, 0.5], dtype=np.float64)
    correct = np.array([True, False, True, False, True, False], dtype=bool)
    rev_conf = conf[::-1]
    rev_correct = correct[::-1]

    assert math.isclose(aurc(conf, correct), aurc(rev_conf, rev_correct), abs_tol=TOL)
    assert math.isclose(e_aurc(conf, correct), e_aurc(rev_conf, rev_correct), abs_tol=TOL)
    for target in SELECTIVE_RISK_TARGETS:
        assert math.isclose(
            coverage_at_risk(conf, correct, target),
            coverage_at_risk(rev_conf, rev_correct, target),
            abs_tol=TOL,
        )


def test_perfect_and_all_wrong_analytical_bounds() -> None:
    p_perf = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    y_perf = np.array([0, 1, 0])
    assert brier_score(p_perf, y_perf) == 0.0
    assert classwise_ece(p_perf, y_perf) == 0.0
    assert ece_ew(p_perf, y_perf)[0] == 0.0
    assert ece_em(p_perf, y_perf)[0] == 0.0
    assert maximum_calibration_error(p_perf, y_perf)[0] == 0.0
    assert aurc([1.0, 1.0, 1.0], [True, True, True]) == 0.0
    assert e_aurc([1.0, 1.0, 1.0], [True, True, True]) == 0.0
    assert coverage_at_risk([1.0, 1.0, 1.0], [True, True, True], 0.01) == 1.0

    assert math.isclose(aurc([0.9, 0.8, 0.7], [False, False, False]), 1.0, abs_tol=TOL)
    assert math.isclose(e_aurc([0.9, 0.8, 0.7], [False, False, False]), 0.0, abs_tol=TOL)
    assert coverage_at_risk([0.9, 0.8, 0.7], [False, False, False], 0.10) == 0.0


def test_qd_gate_report_recomputes_and_verifies_all_new_metrics(tmp_path: Path) -> None:
    """End-to-end Python -> Rust ``qd-gate-report`` verification of ``ece_ew15``, ``ece_em15``,
    ``brier``, ``mce``, ``classwise_ece``, ``aurc``, ``e_aurc``, and ``coverage_at_risk_*``."""
    import subprocess

    from qd_train.calibration_fit import (
        brier_state,
        classwise_ece_state,
        ece_em_state,
        ece_gate,
        mce_state,
    )
    from qd_train.ledger import (
        DEFAULT_DECISIONS_PATH,
        Environment,
        Ledger,
        Protocol,
        RunRecorder,
    )
    from qd_train.tristate import NotRun, Ran

    binary = REPO / "target" / "debug" / "qd-gate-report"
    if not binary.exists():
        pytest.skip("qd-gate-report binary not built")

    rng = np.random.default_rng(77)
    n_rows = 120
    logits = rng.normal(0.0, 1.5, size=(n_rows, 3))
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = z / z.sum(axis=1, keepdims=True)
    gold = np.array([int(rng.integers(0, 2)) for _ in range(n_rows)], dtype=int)
    top = probs.argmax(axis=1)
    correct = top == gold

    metrics: dict[str, Ran | NotRun] = {}
    ew = ece_gate(probs, gold)
    metrics["ece.choice.k2"] = ew
    assert isinstance(ew, Ran)
    metrics["ece_ew15.choice.k2"] = Ran(
        passed=True, value=ew.value, n=ew.n, n_total=ew.n_total, detail="ew15"
    )
    metrics["ece_em15.choice.k2"] = ece_em_state(probs, gold)
    metrics["brier.choice.k2"] = brier_state(probs, gold)
    metrics["mce.choice.k2"] = mce_state(probs, gold)
    metrics["classwise_ece.choice.k2"] = classwise_ece_state(probs, gold)
    metrics["ece.report.pooled"] = Ran(
        passed=True, value=ew.value, n=ew.n, n_total=ew.n_total, detail="pooled"
    )
    metrics["ece_ew15.report.pooled"] = metrics["ece_ew15.choice.k2"]
    metrics["ece_em15.report.pooled"] = metrics["ece_em15.choice.k2"]
    metrics["mce.report.pooled"] = metrics["mce.choice.k2"]
    metrics["val_rows_decoded"] = Ran(passed=True, value=n_rows, n=n_rows, n_total=n_rows)
    n_ok = int(correct.sum())
    metrics["val_top1.choice"] = Ran(passed=True, value=n_ok / n_rows, n=n_ok, n_total=n_rows)

    # All non-noul answered rows (abstained = top == 2)
    ans_confs = [float(probs[i, top[i]]) for i in range(n_rows) if top[i] != 2]
    ans_ok = [bool(correct[i]) for i in range(n_rows) if top[i] != 2]
    n_ans = len(ans_confs)
    for prefix in ("selective_risk.family.fa", "selective_risk.pooled"):
        metrics[f"{prefix}.aurc"] = Ran(
            passed=True, value=aurc(ans_confs, ans_ok), n=n_ans, n_total=n_ans
        )
        metrics[f"{prefix}.e_aurc"] = Ran(
            passed=True, value=e_aurc(ans_confs, ans_ok), n=n_ans, n_total=n_ans
        )
        for target_r in SELECTIVE_RISK_TARGETS:
            metrics[f"{prefix}.coverage_at_risk_{target_r:.2f}"] = Ran(
                passed=True,
                value=coverage_at_risk(ans_confs, ans_ok, target_r),
                n=n_ans,
                n_total=n_ans,
            )

    ledger_path = tmp_path / "eval.jsonl"
    ledger = Ledger(ledger_path)
    env = Environment(
        torch="none", transformers_sha="abc", device="cpu", host="test",
        fla_present=NotRun(reason="test"), causal_conv1d_present=NotRun(reason="test"),
    )
    with RunRecorder(
        ledger, protocol=Protocol("d" * 64, "t" * 64, "b" * 40, "r" * 64, 7),
        run_kind="eval", repo=REPO, env=env, wall_clock_s=None, cost=None,
        recipe={"tool": "test"},
    ) as rec:
        for k, v in metrics.items():
            rec.metric(k, v)
    row_id = ledger.rows()[-1].row_id

    verdicts_path = tmp_path / "verdicts.jsonl"
    lines = []
    for i in range(n_rows):
        t = int(top[i])
        perm = [1, 0]
        top_perm = 2 if t == 2 else perm.index(t)
        lines.append(json.dumps({
            "eval_row_id": row_id, "seed": 7, "kind": "choice", "row_id": f"r:{i}",
            "slot_name": "s", "family_id": "fa", "language": "python", "rows": 3,
            "noul_row": 2, "gold_row": int(gold[i]), "top": t,
            "correct": bool(correct[i]), "expected_abstain": False,
            "row_logits": logits[i].tolist(), "perm": perm,
            "top_permuted": top_perm, "permutation_agreed": True,
        }))
    verdicts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_path = tmp_path / "report.json"
    res = subprocess.run(
        [
            str(binary),
            "--eval-ledger",
            str(ledger_path),
            "--verdicts",
            str(verdicts_path),
            "--decisions",
            str(DEFAULT_DECISIONS_PATH),
            "--out-json",
            str(out_path),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, f"qd-gate-report failed: {res.stderr}"
    report = json.loads(out_path.read_text(encoding="utf-8"))
    checked = set(report["eval_rows"][0]["cross_check"]["names"])
    for key in (
        "metrics.ece_ew15.choice.k2",
        "metrics.ece_em15.choice.k2",
        "metrics.brier.choice.k2",
        "metrics.mce.choice.k2",
        "metrics.classwise_ece.choice.k2",
        "metrics.ece_ew15.report.pooled",
        "metrics.ece_em15.report.pooled",
        "metrics.mce.report.pooled",
        "metrics.selective_risk.family.fa.aurc",
        "metrics.selective_risk.family.fa.e_aurc",
        "metrics.selective_risk.family.fa.coverage_at_risk_0.05",
        "metrics.selective_risk.pooled.aurc",
        "metrics.selective_risk.pooled.e_aurc",
        "metrics.selective_risk.pooled.coverage_at_risk_0.05",
    ):
        assert key in checked, f"{key} missing from checked: {sorted(checked)}"
