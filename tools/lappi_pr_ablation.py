#!/usr/bin/env python3
"""CLI driver for the Lappi-PR offline multi-seed dual-backbone ablation suite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from qd_train.lappi_pr_ablation import (  # noqa: E402
    DEFAULT_PREREG_PATH,
    PaidBaselineConfig,
    run_ablation,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the offline multi-seed dual-backbone ablation comparing Qwen3.5-2B-Base, "
            "Qwen3-8B, Manvi, and Waylode on a pinned TSSB-3M held-out slice."
        )
    )
    parser.add_argument(
        "--heldout-dir",
        type=Path,
        default=REPO_ROOT / "fixtures" / "heldout" / "tssb-3m-v1",
        help="Directory written by `qd-prep tssb-heldout`.",
    )
    parser.add_argument(
        "--prereg",
        type=Path,
        default=DEFAULT_PREREG_PATH,
        help="Path to versioned ablation pre-registration JSON.",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=REPO_ROOT / "ledger" / "lappi-pr-backbone-ablation-v1.jsonl",
        help="Output hash-chained ledger path.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit list of >= 3 distinct integer seeds (defaults to pre-registration seeds).",
    )
    parser.add_argument(
        "--allow-paid-baselines",
        action="store_true",
        default=False,
        help="Opt-in flag for paid external API baselines (requires --owner-approval-ref).",
    )
    parser.add_argument(
        "--owner-approval-ref",
        type=str,
        default=None,
        help="Owner approval reference required when --allow-paid-baselines is set.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON summary report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_ablation(
        heldout_dir=args.heldout_dir,
        ledger_path=args.ledger,
        prereg_path=args.prereg,
        seeds=args.seeds,
        paid_config=PaidBaselineConfig(
            allow_paid_baselines=args.allow_paid_baselines,
            owner_approval_ref=args.owner_approval_ref,
        ),
        repo_root=REPO_ROOT,
    )
    rendered = json.dumps(report.to_json(), indent=2, sort_keys=True) + "\n"
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
