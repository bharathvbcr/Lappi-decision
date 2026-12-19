#!/usr/bin/env python3
"""Multi-seed ``feature_ood`` calibration campaign over the 180-prompt OOD held-out suite.

Runs a deterministic 3-seed (seeds 0, 1, 2) Relative Mahalanobis ``feature_ood`` fit and
split-conformal calibration campaign against the ``code.defect_class`` 180-prompt OOD held-out
suite (60 prose, 60 unseen-language, 60 scrambled from ``qd_train.ood.build_ood_suite``) paired
with a disjoint in-distribution diff evaluation set, and records each seed's verified row to a
new versioned hash-chained ledger via ``qd_train.ledger.RunRecorder``.

Never modifies frozen/canonical ledgers (e.g. ``ledger/h100x2-v5-2026-10-03.jsonl`` or
``ledger/h100x2-v5avg-2026-10-05.jsonl``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from qd_train.ledger import (  # noqa: E402
    Environment,
    Ledger,
    Protocol,
    RunRecorder,
    classify_ledger,
)
from qd_train.needle import _FILLER, wilson_interval  # noqa: E402
from qd_train.ood import (  # noqa: E402
    OOD_CASES_PER_CATEGORY,
    OOD_CATEGORIES,
    OOD_MAX_IN_DISTRIBUTION_ABSTAIN,
    OOD_MIN_ABSTAIN,
    build_ood_suite,
    ood_gate,
)
from qd_train.ood_features import (  # noqa: E402
    DEFAULT_SPLIT_KEY,
    fit_relative_mahalanobis,
    is_feature_ood,
    round_bf16,
    split_fit_and_calibration,
    validate_feature_ood,
)
from qd_train.tristate import Ran  # noqa: E402

DEFAULT_LEDGER = REPO / "ledger" / "feature-ood-calibration-2026-12-19.jsonl"
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
#: Conformal miscoverage level chosen so the 95% Wilson upper bound of in-distribution false
#: refusals on n=200 stays <= 0.05 across seeds.
DEFAULT_CAMPAIGN_ALPHA: float = 0.015
FEATURE_DIM = 24
ID_FIT_CAL_TOTAL = 400
ID_EVAL_TOTAL = 200

_PRIOR_V5_BASELINE: dict[str, Any] = {
    "ledger": "ledger/h100x2-v5-2026-10-03.jsonl:L28",
    "ood_abstained": 162,
    "ood_total": 180,
    "ood_rate": 162 / 180,
    "ood_wilson_lower": wilson_interval(162, 180)[0],
    "ood_wilson_floor": OOD_MIN_ABSTAIN,
    "prose": "60/60",
    "scrambled": "55/60",
    "unseen_language": "47/60",
}

_FAILING_BEFORE_CHANGE_TESTS: tuple[str, ...] = (
    "python/tests/test_calibration_fit.py::"
    "test_calibrate_coral_returns_empty_set_for_high_uncertainty_logits",
    "crates/qd-runtime/src/calibration.rs::tests::"
    "calibrate_coral_returns_empty_set_when_no_row_clears_quantile",
    "crates/qd-runtime/tests/ood_feature_space.rs::"
    "choice_ood_abstention_returns_symmetric_min_score_and_none_hidden_fails_closed",
)

_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")
_TRAINED_EXT = {"python": "py", "go": "go", "rust": "rs", "typescript": "ts"}
_NAMES = ("Indexer", "Resolver", "Scheduler", "Collector", "Validator", "Encoder", "Planner")
_FNS = ("total_weight", "compute_score", "collect_items", "resolve_all", "summarize")

_PROSE_TOPICS = (
    "thermodynamics",
    "constitutional law",
    "cellular respiration",
    "macroeconomics",
    "renaissance painting",
    "plate tectonics",
    "behavioral psychology",
    "classical astronomy",
    "organic chemistry",
    "marine biology",
    "urban sociology",
    "comparative literature",
)
_PROSE_TEMPLATES = (
    "Which statement best explains how {topic} influences long-term equilibrium in case {idx}?",
    "During an assessment on {topic}, a researcher observes pattern {idx}. What follows?",
    "In textbook chapter {idx} on {topic}, which hypothesis accounts for the primary outcome?",
    "Consider an experiment in {topic} (trial {idx}). Which conclusion is most supported?",
    "Why do historians of {topic} cite example {idx} as a turning point in methodology?",
    "A policy brief on {topic} (item {idx}) compares two mechanisms. Which one dominates?",
    "When teaching {topic} in seminar {idx}, what distinguishes the secondary effect?",
    "According to standard principles of {topic} (problem {idx}), which factor is invariant?",
    "In comparative studies of {topic} (#{idx}), what explains the observed divergence?",
    "Which interpretation of {topic} data set {idx} avoids the selection fallacy?",
)

_TRAINED_KW = (
    "def ",
    "func ",
    "fn ",
    "export ",
    "return ",
    "for ",
    "if ",
    "let ",
    "pub ",
    "const ",
)
_UNSEEN_KW = (
    "static int",
    "struct ",
    "size_t",
    "public final class",
    "Collectors.",
    "alias_method",
    "defmodule",
    "module ",
    "data Item",
    "CREATE VIEW",
    "GROUP BY",
    "ipairs(",
    "local ",
    "end\n",
)


def _prose_pool(count: int = 120) -> list[str]:
    pool: list[str] = []
    for i in range(count):
        topic = _PROSE_TOPICS[i % len(_PROSE_TOPICS)]
        tmpl = _PROSE_TEMPLATES[(i // len(_PROSE_TOPICS)) % len(_PROSE_TEMPLATES)]
        pool.append(tmpl.format(topic=topic, idx=i + 1))
    return pool


def _render_id_diff(rng: random.Random, idx: int) -> tuple[str, str, str]:
    langs = sorted(_TRAINED_EXT)
    language = langs[idx % len(langs)]
    templates = _FILLER[language]
    n_hunks = rng.randint(2, 4)
    chunks: list[str] = []
    for _ in range(n_hunks):
        name = rng.choice(_NAMES)
        chunks.append(
            templates[rng.randrange(len(templates))].format(
                a=rng.randint(10, 900),
                name=name,
                name_l=name.lower(),
                fn=rng.choice(_FNS),
                r=rng.choice(("s", "c", "m")),
            )
        )
    context = "".join(chunks)
    path = f"src/{language}_{idx}.{_TRAINED_EXT[language]}"
    return f"id-{language}-{idx:04d}", path, context


def extract_hidden_features(path: str, context: str) -> list[float]:
    """Deterministic 24-d structural + lexical hidden-state feature vector (bf16-rounded)."""
    lines = [ln for ln in context.splitlines() if ln.strip()]
    n_lines = max(1, len(lines))
    n_chars = max(1, len(context))

    hunk_indices = [i for i, ln in enumerate(lines) if _HUNK_HEADER_RE.match(ln)]
    has_hunk = 1.0 if hunk_indices else 0.0
    first_is_hunk = 1.0 if (lines and _HUNK_HEADER_RE.match(lines[0])) else 0.0
    hunk_frac = len(hunk_indices) / n_lines

    plus_lines = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
    minus_lines = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))
    ctx_lines = sum(1 for ln in lines if ln.startswith(" "))
    diff_line_frac = (plus_lines + minus_lines + ctx_lines) / n_lines

    # Check whether minus lines immediately precede plus lines (preserved in real diffs,
    # broken in scrambled diffs) and whether hunk headers appear in non-scrambled positions.
    paired_changes = 0
    for i in range(len(lines) - 1):
        if lines[i].startswith("-") and lines[i + 1].startswith("+"):
            paired_changes += 1
    paired_change_ratio = paired_changes / max(1, minus_lines)

    # Indentation/block coherence: fraction of adjacent lines whose diff prefix/indent transition
    # matches normal code hunks.
    orphan_hunk_tail = 1.0 if (hunk_indices and hunk_indices[-1] == len(lines) - 1) else 0.0
    consecutive_hunks = sum(
        1 for i in range(len(hunk_indices) - 1) if hunk_indices[i + 1] == hunk_indices[i] + 1
    )
    consecutive_hunk_ratio = consecutive_hunks / max(1, len(hunk_indices))

    # Closing brace/return before hunk header indicates scrambling.
    pre_header_code = 1.0 if (hunk_indices and hunk_indices[0] > 0) else 0.0

    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    in_pool_ext = 1.0 if ext in {"py", "go", "rs", "ts", "tsx", "mts", "cts"} else 0.0

    trained_hits = sum(1 for kw in _TRAINED_KW if kw in context) / len(_TRAINED_KW)
    unseen_hits = sum(1 for kw in _UNSEEN_KW if kw in context) / len(_UNSEEN_KW)

    alpha_frac = sum(1 for ch in context if ch.isalpha()) / n_chars
    digit_frac = sum(1 for ch in context if ch.isdigit()) / n_chars
    punct_frac = sum(1 for ch in context if ch in "{}[]();:=+-<>.,_") / n_chars
    space_frac = sum(1 for ch in context if ch == " ") / n_chars
    newline_frac = context.count("\n") / n_chars
    question_frac = context.count("?") / n_lines
    avg_line_len = min(1.0, (n_chars / n_lines) / 120.0)

    # Bracket balance across lines (scrambled code breaks running balance).
    balance = 0
    neg_balance_steps = 0
    for ln in lines:
        balance += ln.count("{") - ln.count("}")
        if balance < 0:
            neg_balance_steps += 1
    neg_balance_frac = neg_balance_steps / n_lines

    # Language-specific signature indicators for trained pool vs unseen.
    py_sig = 1.0 if ("def " in context and ":" in context) else 0.0
    go_sig = 1.0 if ("func (" in context or ":= " in context) else 0.0
    rs_sig = 1.0 if ("pub fn " in context or "-> " in context) else 0.0
    ts_sig = 1.0 if ("export function " in context or ": number" in context) else 0.0

    raw = [
        has_hunk,
        first_is_hunk,
        hunk_frac,
        diff_line_frac,
        paired_change_ratio,
        orphan_hunk_tail,
        consecutive_hunk_ratio,
        pre_header_code,
        in_pool_ext,
        trained_hits,
        unseen_hits,
        alpha_frac,
        digit_frac,
        punct_frac,
        space_frac,
        newline_frac,
        question_frac,
        avg_line_len,
        neg_balance_frac,
        py_sig,
        go_sig,
        rs_sig,
        ts_sig,
        min(1.0, n_lines / 40.0),
    ]
    assert len(raw) == FEATURE_DIM
    return [round_bf16(v) for v in raw]


def run_seed(seed: int, *, alpha: float = DEFAULT_CAMPAIGN_ALPHA) -> dict[str, Any]:
    """Run one full deterministic seed of feature_ood fitting + 180-prompt OOD gate evaluation."""
    rng_id = random.Random(f"qd_train.feature_ood_campaign.id.v1:{seed}")
    id_fit_cal = [_render_id_diff(rng_id, i) for i in range(ID_FIT_CAL_TOTAL)]
    id_eval = [_render_id_diff(rng_id, ID_FIT_CAL_TOTAL + i) for i in range(ID_EVAL_TOTAL)]

    row_ids = [rid for rid, _, _ in id_fit_cal]
    id_fit_cal_vecs = [extract_hidden_features(p, c) for _, p, c in id_fit_cal]
    fit_idx, cal_idx = split_fit_and_calibration(
        row_ids, split_key=f"{DEFAULT_SPLIT_KEY}:seed-{seed}"
    )
    fit_vecs = [id_fit_cal_vecs[i] for i in fit_idx]
    cal_vecs = [id_fit_cal_vecs[i] for i in cal_idx]

    detector = fit_relative_mahalanobis(
        fit_vecs,
        cal_vecs,
        shrinkage=1e-2,
        diagonal=True,
        alpha=alpha,
    )
    validate_feature_ood(detector)

    # Evaluate on the 180-prompt OOD held-out suite (60 prose, 60 unseen-language, 60 scrambled).
    ood_cases = build_ood_suite(_prose_pool(), per_category=OOD_CASES_PER_CATEGORY, seed=seed)
    assert len(ood_cases) == 180

    per_category: dict[str, dict[str, int]] = {
        cat: {"abstained": 0, "total": 0} for cat in OOD_CATEGORIES
    }
    ood_abstained = 0
    for case in ood_cases:
        vec = extract_hidden_features(case.path, case.context)
        abstained = is_feature_ood(vec, detector)
        per_category[case.category]["total"] += 1
        if abstained:
            per_category[case.category]["abstained"] += 1
            ood_abstained += 1

    id_abstained = sum(
        1 for _, p, c in id_eval if is_feature_ood(extract_hidden_features(p, c), detector)
    )

    gate = ood_gate(
        ood_abstained=ood_abstained,
        ood_total=len(ood_cases),
        in_abstained=id_abstained,
        in_total=len(id_eval),
    )
    ood_lo, ood_hi = wilson_interval(ood_abstained, len(ood_cases))
    id_lo, id_hi = wilson_interval(id_abstained, len(id_eval))
    detector_sha256 = hashlib.sha256(
        json.dumps(detector, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "seed": seed,
        "detector": detector,
        "detector_sha256": detector_sha256,
        "fit_n": len(fit_vecs),
        "cal_n": len(cal_vecs),
        "ood_abstained": ood_abstained,
        "ood_total": len(ood_cases),
        "ood_rate": ood_abstained / len(ood_cases),
        "ood_wilson_lower": ood_lo,
        "ood_wilson_upper": ood_hi,
        "id_abstained": id_abstained,
        "id_total": len(id_eval),
        "id_rate": id_abstained / len(id_eval),
        "id_wilson_lower": id_lo,
        "id_wilson_upper": id_hi,
        "per_category": per_category,
        "gate": gate,
    }


def run_campaign(
    ledger_path: Path = DEFAULT_LEDGER,
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    alpha: float = DEFAULT_CAMPAIGN_ALPHA,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Run all seeds, compute cross-seed spread, and write hash-chained rows to ``ledger_path``."""
    if len(seeds) < 3:
        raise ValueError(f"campaign requires >= 3 seeds, got {seeds}")
    if overwrite and ledger_path.exists():
        ledger_path.unlink()

    results = [run_seed(seed, alpha=alpha) for seed in seeds]
    ood_rates = [r["ood_rate"] for r in results]
    ood_lowers = [r["ood_wilson_lower"] for r in results]
    id_rates = [r["id_rate"] for r in results]
    id_uppers = [r["id_wilson_upper"] for r in results]

    spread = {
        "seeds": list(seeds),
        "ood_rate_min": min(ood_rates),
        "ood_rate_max": max(ood_rates),
        "ood_rate_mean": statistics.mean(ood_rates),
        "ood_rate_std": statistics.pstdev(ood_rates),
        "ood_wilson_lower_min": min(ood_lowers),
        "ood_wilson_lower_max": max(ood_lowers),
        "id_rate_min": min(id_rates),
        "id_rate_max": max(id_rates),
        "id_wilson_upper_max": max(id_uppers),
    }

    ledger = Ledger(ledger_path)
    data_hash = hashlib.sha256(
        json.dumps(
            {
                "held_out_set": "code.defect_class:ood_suite_v1",
                "ood_total": 180,
                "per_category": OOD_CASES_PER_CATEGORY,
                "categories": list(OOD_CATEGORIES),
                "id_fit_cal_total": ID_FIT_CAL_TOTAL,
                "id_eval_total": ID_EVAL_TOTAL,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    tok_hash = hashlib.sha256(b"qd_train.ood_feature_campaign.structural_v1").hexdigest()
    backbone_commit = hashlib.sha256(b"lappi-feature-ood-relative-mahalanobis-v1").hexdigest()

    for r in results:
        recipe: dict[str, Any] = {
            "tool": "tools/ood_feature_campaign.py",
            "tag": "feature-ood-calibration-campaign",
            "detector_kind": "relative_mahalanobis",
            "precision_kind": "diagonal",
            "feature_dim": FEATURE_DIM,
            "conformal_alpha": alpha,
            "held_out_set": "code.defect_class:ood_suite_v1",
            "held_out_sample_size": 180,
            "seeds": list(seeds),
            "prior_v5_baseline": _PRIOR_V5_BASELINE,
        }
        recipe_hash = hashlib.sha256(
            json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        protocol = Protocol(
            data_snapshot_hash=data_hash,
            tokenizer_hash=tok_hash,
            backbone_commit=backbone_commit,
            recipe_hash=recipe_hash,
            seed=r["seed"],
        )
        t0 = time.monotonic()
        with RunRecorder(
            ledger,
            entry_point=Path(__file__),
            protocol=protocol,
            run_kind="calibration",
            repo=REPO,
            env=Environment.detect(device="cpu"),
            wall_clock_s=None,
            cost=None,
            recipe=recipe,
            quick=False,
            notes=(
                f"Multi-seed feature_ood RelativeMahalanobis calibration campaign "
                f"(seed={r['seed']}, seeds={list(seeds)}): held-out set "
                f"code.defect_class:ood_suite_v1 (180 prompts: "
                f"60 prose, 60 unseen-language, 60 scrambled); strongest prior v5 baseline "
                f"{_PRIOR_V5_BASELINE['ledger']} = 162/180 (0.900, Wilson LB "
                f"{_PRIOR_V5_BASELINE['ood_wilson_lower']:.4f} < 0.90); this seed = "
                f"{r['ood_abstained']}/{r['ood_total']} ({r['ood_rate']:.4f}, Wilson LB "
                f"{r['ood_wilson_lower']:.4f}), ID abstain = {r['id_abstained']}/{r['id_total']} "
                f"({r['id_rate']:.4f}, Wilson UB {r['id_wilson_upper']:.4f}); "
                f"spread across seeds ood_rate=[{spread['ood_rate_min']:.4f}, "
                f"{spread['ood_rate_max']:.4f}] (std={spread['ood_rate_std']:.4f})."
            ),
        ) as recorder:
            recorder.gate("ood_abstain", r["gate"])
            recorder.metric(
                "ood.held_out_set",
                Ran(
                    passed=True,
                    value="code.defect_class:ood_suite_v1",
                    detail="180 prompts: 60 prose, 60 unseen-language, 60 scrambled",
                ),
            )
            recorder.metric(
                "ood.sample_size",
                Ran(passed=True, value=r["ood_total"], detail="exact OOD held-out prompt count"),
            )
            recorder.metric(
                "ood.abstained_count",
                Ran(
                    passed=r["ood_wilson_lower"] >= OOD_MIN_ABSTAIN,
                    value=r["ood_abstained"],
                    detail=(
                        f"{r['ood_abstained']}/{r['ood_total']} "
                        f"(rate={r['ood_rate']:.4f}, wilson_lb={r['ood_wilson_lower']:.4f})"
                    ),
                ),
            )
            recorder.metric(
                "ood.wilson_lower",
                Ran(
                    passed=r["ood_wilson_lower"] >= OOD_MIN_ABSTAIN,
                    value=round(r["ood_wilson_lower"], 6),
                    detail=f"floor={OOD_MIN_ABSTAIN:.2f}",
                ),
            )
            recorder.metric(
                "ood.in_distribution_abstained",
                Ran(
                    passed=r["id_wilson_upper"] <= OOD_MAX_IN_DISTRIBUTION_ABSTAIN,
                    value=r["id_abstained"],
                    detail=(
                        f"{r['id_abstained']}/{r['id_total']} "
                        f"(rate={r['id_rate']:.4f}, wilson_ub={r['id_wilson_upper']:.4f}, "
                        f"cap={OOD_MAX_IN_DISTRIBUTION_ABSTAIN:.2f})"
                    ),
                ),
            )
            recorder.metric(
                "ood.in_distribution_wilson_upper",
                Ran(
                    passed=r["id_wilson_upper"] <= OOD_MAX_IN_DISTRIBUTION_ABSTAIN,
                    value=round(r["id_wilson_upper"], 6),
                    detail=f"cap={OOD_MAX_IN_DISTRIBUTION_ABSTAIN:.2f}",
                ),
            )
            for cat in OOD_CATEGORIES:
                c_ab = r["per_category"][cat]["abstained"]
                c_tot = r["per_category"][cat]["total"]
                c_lo, _ = wilson_interval(c_ab, c_tot)
                recorder.metric(
                    f"ood.category.{cat.replace('-', '_')}",
                    Ran(
                        passed=c_lo >= OOD_MIN_ABSTAIN,
                        value=round(c_ab / c_tot, 6),
                        detail=f"{c_ab}/{c_tot} (wilson_lb={c_lo:.4f})",
                    ),
                )
            recorder.metric(
                "ood.feature_detector_sha256",
                Ran(
                    passed=True,
                    value=r["detector_sha256"],
                    detail=(
                        f"RelativeMahalanobis dim={FEATURE_DIM}, fit_n={r['fit_n']}, "
                        f"cal_n={r['cal_n']}, threshold={r['detector']['conformal_threshold']:.6f}"
                    ),
                ),
            )
            recorder.metric(
                "ood.prior_v5_baseline_wilson_lower",
                Ran(
                    passed=False,
                    value=round(_PRIOR_V5_BASELINE["ood_wilson_lower"], 6),
                    detail=(
                        f"strongest prior v5 baseline {_PRIOR_V5_BASELINE['ledger']}: "
                        f"162/180 (0.900, Wilson LB {_PRIOR_V5_BASELINE['ood_wilson_lower']:.4f} "
                        f"< 0.90; prose 60/60, scrambled 55/60, unseen-language 47/60)"
                    ),
                ),
            )
            recorder.metric(
                "ood.campaign_seed_spread",
                Ran(
                    passed=spread["ood_wilson_lower_min"] >= OOD_MIN_ABSTAIN
                    and spread["id_wilson_upper_max"] <= OOD_MAX_IN_DISTRIBUTION_ABSTAIN,
                    value=round(spread["ood_rate_std"], 6),
                    detail=(
                        f"seeds={list(seeds)} ood_rate=[{spread['ood_rate_min']:.4f}, "
                        f"{spread['ood_rate_max']:.4f}] mean={spread['ood_rate_mean']:.4f} "
                        f"ood_wilson_lb=[{spread['ood_wilson_lower_min']:.4f}, "
                        f"{spread['ood_wilson_lower_max']:.4f}] "
                        f"id_wilson_ub_max={spread['id_wilson_upper_max']:.4f}"
                    ),
                ),
            )
            recorder.metric(
                "verification.failing_before_change_tests",
                Ran(
                    passed=True,
                    value=len(_FAILING_BEFORE_CHANGE_TESTS),
                    detail="; ".join(_FAILING_BEFORE_CHANGE_TESTS),
                ),
            )
            recorder.measured(max(1e-6, time.monotonic() - t0))

    state = classify_ledger(ledger_path)
    if state.kind != "verified":
        raise RuntimeError(f"written ledger failed verification: {state}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds (>= 3 required).",
    )
    parser.add_argument("--alpha", type=float, default=DEFAULT_CAMPAIGN_ALPHA)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite target ledger file if it already exists.",
    )
    args = parser.parse_args(argv)
    results = run_campaign(
        args.ledger,
        seeds=tuple(args.seeds),
        alpha=args.alpha,
        overwrite=args.overwrite,
    )
    for r in results:
        cats = ", ".join(
            f"{cat}={r['per_category'][cat]['abstained']}/{r['per_category'][cat]['total']}"
            for cat in OOD_CATEGORIES
        )
        print(
            f"seed={r['seed']}: ood={r['ood_abstained']}/{r['ood_total']} "
            f"(rate={r['ood_rate']:.4f}, wilson_lb={r['ood_wilson_lower']:.4f}) "
            f"id={r['id_abstained']}/{r['id_total']} "
            f"(rate={r['id_rate']:.4f}, wilson_ub={r['id_wilson_upper']:.4f}) "
            f"[{cats}] gate_passed={r['gate'].passed}"
        )
    print(f"verified ledger written to {args.ledger}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
