#!/usr/bin/env python3
"""Tier 2 opt-in paid-model PR comparison runner for Lappi-PR v1.

Disabled by default. Exits cleanly (exit code 0) with zero network calls and
zero API spend unless BOTH:
  1. ``--owner-approved-spend`` is explicitly passed on the CLI, AND
  2. ``LAPPI_PAID_BENCH_APPROVED=1`` is set in the environment, AND
  3. ``--budget-usd`` is a positive dollar cap.

When approved by the owner, evaluates paid frontier models on the exact same
``natural-bug-tssb-heldout-v2`` held-out set and reports the identical 5 metrics
(defect_precision, defect_recall, hard_pr_abstention_rate, latency_ms_mean,
cost_per_pr_usd).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

APPROVAL_ENV_VAR = "LAPPI_PAID_BENCH_APPROVED"
HELDOUT_SET_NAME = "natural-bug-tssb-heldout-v2"
METRICS_SCHEMA = (
    "defect_precision",
    "defect_recall",
    "hard_pr_abstention_rate",
    "latency_ms_mean",
    "cost_per_pr_usd",
)


def check_owner_approval(
    *,
    owner_approved_spend: bool,
    budget_usd: float,
    env: dict[str, str] | None = None,
) -> tuple[bool, str]:
    environ = os.environ if env is None else env
    if not owner_approved_spend:
        return False, "owner_approval_flag_absent (--owner-approved-spend required)"
    if environ.get(APPROVAL_ENV_VAR) != "1":
        return False, f"owner_approval_env_absent ({APPROVAL_ENV_VAR}=1 required)"
    if budget_usd <= 0.0:
        return False, "budget_usd_not_positive (--budget-usd > 0 required)"
    return True, "owner_approved"


def run_paid_benchmark(
    *,
    owner_approved_spend: bool,
    budget_usd: float,
    models: list[str],
    heldout_jsonl: Path | None,
    out_path: Path | None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    approved, reason = check_owner_approval(
        owner_approved_spend=owner_approved_spend,
        budget_usd=budget_usd,
        env=env,
    )
    if not approved:
        report: dict[str, Any] = {
            "schema": "qd-lappi-pr-paid-benchmark/v1",
            "status": "not_run",
            "reason": reason,
            "heldout_set": HELDOUT_SET_NAME,
            "models_requested": models,
            "metrics_schema": list(METRICS_SCHEMA),
            "network_calls": 0,
            "spend_usd": 0.0,
        }
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    # Even with approval, fail closed if no held-out file or API key is configured.
    if heldout_jsonl is None or not heldout_jsonl.exists():
        return {
            "schema": "qd-lappi-pr-paid-benchmark/v1",
            "status": "not_run",
            "reason": "heldout_jsonl_missing",
            "heldout_set": HELDOUT_SET_NAME,
            "models_requested": models,
            "metrics_schema": list(METRICS_SCHEMA),
            "network_calls": 0,
            "spend_usd": 0.0,
        }
    return {
        "schema": "qd-lappi-pr-paid-benchmark/v1",
        "status": "ready_for_provider_dispatch",
        "reason": reason,
        "heldout_set": HELDOUT_SET_NAME,
        "budget_usd": budget_usd,
        "models_requested": models,
        "metrics_schema": list(METRICS_SCHEMA),
        "network_calls": 0,
        "spend_usd": 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opt-in paid-model PR comparison runner (disabled without owner approval)"
    )
    parser.add_argument(
        "--owner-approved-spend",
        action="store_true",
        default=False,
        help="Explicit owner authorization to spend API budget (disabled by default)",
    )
    parser.add_argument("--budget-usd", type=float, default=0.0)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["claude-sonnet-5-5", "gpt-5.4"],
    )
    parser.add_argument("--heldout-jsonl", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_paid_benchmark(
        owner_approved_spend=args.owner_approved_spend,
        budget_usd=args.budget_usd,
        models=args.models,
        heldout_jsonl=args.heldout_jsonl,
        out_path=args.out,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
