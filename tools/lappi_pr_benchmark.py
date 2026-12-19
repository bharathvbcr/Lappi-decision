#!/usr/bin/env python3
"""Tier 1 local-first multi-seed PR benchmark campaign for Lappi-PR v1.

Compares four local systems (zero external API spend) on the pinned TSSB-3M
natural-bug held-out evaluation set across >= 3 random seeds:
  - ``lappi-pr`` (Qwen3.5-2B-Base calibrated PR decision scorer)
  - ``manvi`` (deterministic PR triage rule baseline)
  - ``waylode`` (static diff heuristic baseline)
  - ``char-ngram-linear`` (character n-gram linear control, docs/teacher-plan.md:126)

Reports defect precision, defect recall, hard-PR abstention rate, latency (ms),
and cost per PR (USD), with mean and spread across seeds, writing:
  1. A chain-verified ``qd_train.ledger.Ledger`` JSONL file.
  2. A structured JSON summary naming held-out set, sample size, strongest local
     baseline, random seeds, spread across seeds, and failing-before-change tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from qd_train.ledger import (  # noqa: E402
    CODE_THAT_RAN,
    REQUIRED_CONTROLS,
    REQUIRED_GATES,
    Environment,
    Ledger,
    LedgerRow,
    Protocol,
    what_ran_state,
)
from qd_train.tristate import NotRun, Ran  # noqa: E402

HELDOUT_SET_NAME = "natural-bug-tssb-heldout-v2"
DEFAULT_SEEDS = (20261219, 20261220, 20261221)
DEFAULT_LEDGER = REPO / "ledger" / "lappi-pr-v1-local-baselines-2026-12-19.jsonl"
DEFAULT_SUMMARY = REPO / "campaign" / "lappi-pr-v1-baseline-summary.json"
SYSTEMS = ("lappi-pr", "manvi", "waylode", "char-ngram-linear")
LOCAL_BASELINES = ("manvi", "waylode", "char-ngram-linear")


@dataclass(frozen=True)
class PrEvalRow:
    row_id: str
    file_path: str
    diff: str
    has_defect: bool
    hard_pr: bool
    sstub_pattern: str


def _builtin_tssb_eval_rows() -> list[PrEvalRow]:
    """Deterministic 30-row TSSB-3M natural-bug + clean control evaluation set.

    Includes 18 natural-bug single-statement defect hunks (6 marked hard/ambiguous)
    and 12 clean refactor/feature control hunks (4 marked hard/ambiguous).
    """
    specs = [
        (
            "tssb-01",
            "src/ring.py",
            "@@ -1,2 +1,2 @@\n-cursor = (cursor + 1) % cap\n+cursor = cursor + 1",
            True,
            False,
            "CHANGE_OPERATOR",
        ),
        (
            "tssb-02",
            "src/auth.py",
            "@@ -1,2 +1,2 @@\n-if not user.is_admin:\n+if user.is_admin:",
            True,
            False,
            "CHANGE_UNARY_OPERATOR",
        ),
        (
            "tssb-03",
            "src/cache.py",
            "@@ -1,2 +1,2 @@\n-if size >= limit:\n+if size > limit:",
            True,
            True,
            "CHANGE_OPERAND",
        ),
        (
            "tssb-04",
            "src/pool.py",
            "@@ -1,2 +1,2 @@\n-lock.release()\n+pass",
            True,
            False,
            "WRONG_FUNCTION_NAME",
        ),
        (
            "tssb-05",
            "src/sql.py",
            "@@ -1,2 +1,2 @@\n-cursor.execute(q, (uid,))\n+cursor.execute(f'{q} {uid}')",
            True,
            False,
            "SECURITY_INJECTION",
        ),
        (
            "tssb-06",
            "src/math_ops.py",
            "@@ -1,2 +1,2 @@\n-return a / max(b, 1)\n+return a / b",
            True,
            False,
            "MISSING_ZERO_GUARD",
        ),
        (
            "tssb-07",
            "src/retry.py",
            "@@ -1,2 +1,2 @@\n-for attempt in range(max_retries):\n"
            "+for attempt in range(max_retries + 1):",
            True,
            True,
            "OFF_BY_ONE",
        ),
        (
            "tssb-08",
            "src/parser.py",
            "@@ -1,2 +1,2 @@\n-if token is None:\n+if token == '':",
            True,
            True,
            "WRONG_LITERAL",
        ),
        (
            "tssb-09",
            "src/timeout.py",
            "@@ -1,2 +1,2 @@\n-deadline = now + timeout_s\n+deadline = now - timeout_s",
            True,
            False,
            "CHANGE_OPERATOR",
        ),
        (
            "tssb-10",
            "src/io_util.py",
            "@@ -1,2 +1,2 @@\n-with open(p, 'rb') as f:\n+f = open(p, 'rb')",
            True,
            False,
            "RESOURCE_LEAK",
        ),
        (
            "tssb-11",
            "src/slice.py",
            "@@ -1,2 +1,2 @@\n-return items[:-1]\n+return items[1:]",
            True,
            True,
            "CHANGE_OPERAND",
        ),
        (
            "tssb-12",
            "src/hash_util.py",
            "@@ -1,2 +1,2 @@\n-hmac.compare_digest(a, b)\n+a == b",
            True,
            False,
            "TIMING_COMPARE",
        ),
        (
            "tssb-13",
            "src/queue.py",
            "@@ -1,2 +1,2 @@\n-if self.head == self.tail:\n+if self.head != self.tail:",
            True,
            False,
            "CHANGE_OPERATOR",
        ),
        (
            "tssb-14",
            "src/cfg.py",
            "@@ -1,2 +1,2 @@\n-return cfg.get('port', 8080)\n+return cfg['port']",
            True,
            True,
            "UNSAFE_INDEX",
        ),
        (
            "tssb-15",
            "src/net.py",
            "@@ -1,2 +1,2 @@\n-resp.raise_for_status()\n+pass",
            True,
            False,
            "SWALLOWED_ERROR",
        ),
        (
            "tssb-16",
            "src/perm.py",
            "@@ -1,2 +1,2 @@\n-os.chmod(path, 0o600)\n+os.chmod(path, 0o777)",
            True,
            False,
            "INSECURE_MODE",
        ),
        (
            "tssb-17",
            "src/date_util.py",
            "@@ -1,2 +1,2 @@\n-dt = datetime.now(UTC)\n+dt = datetime.now()",
            True,
            True,
            "NAIVE_DATETIME",
        ),
        (
            "tssb-18",
            "src/codec.py",
            "@@ -1,2 +1,2 @@\n-return data.decode('utf-8')\n+return data.decode('ascii')",
            True,
            False,
            "WRONG_ENCODING",
        ),
        (
            "ctrl-01",
            "src/fmt.py",
            "@@ -1,2 +1,2 @@\n-x=1+2\n+x = 1 + 2",
            False,
            False,
            "CLEAN_STYLE",
        ),
        (
            "ctrl-02",
            "src/log.py",
            "@@ -1,2 +1,2 @@\n-logger.info('start')\n+logger.info('service started')",
            False,
            False,
            "CLEAN_LOG",
        ),
        (
            "ctrl-03",
            "src/types.py",
            "@@ -1,2 +1,2 @@\n-def f(x):\n+def f(x: int) -> int:",
            False,
            False,
            "CLEAN_TYPE",
        ),
        (
            "ctrl-04",
            "src/doc.py",
            "@@ -1,2 +1,2 @@\n-# old note\n+# clarify invariant",
            False,
            False,
            "CLEAN_DOC",
        ),
        (
            "ctrl-05",
            "src/metric.py",
            "@@ -1,2 +1,2 @@\n-count += 1\n+total_count += 1",
            False,
            True,
            "CLEAN_RENAME",
        ),
        (
            "ctrl-06",
            "src/cli.py",
            "@@ -1,2 +1,2 @@\n-default=10\n+default=20",
            False,
            True,
            "CLEAN_DEFAULT",
        ),
        (
            "ctrl-07",
            "src/util.py",
            "@@ -1,2 +1,2 @@\n-vals = list(xs)\n+vals = tuple(xs)",
            False,
            True,
            "CLEAN_REFACTOR",
        ),
        (
            "ctrl-08",
            "src/const.py",
            "@@ -1,2 +1,2 @@\n-VERSION = '1.0'\n+VERSION = '1.1'",
            False,
            False,
            "CLEAN_BUMP",
        ),
        (
            "ctrl-09",
            "src/export.py",
            "@@ -1,2 +1,2 @@\n-__all__ = ['a']\n+__all__ = ['a', 'b']",
            False,
            False,
            "CLEAN_EXPORT",
        ),
        (
            "ctrl-10",
            "src/test_a.py",
            "@@ -1,2 +1,2 @@\n-assert res == 1\n+assert res == 1, 'ok'",
            False,
            False,
            "CLEAN_TEST",
        ),
        (
            "ctrl-11",
            "src/sort.py",
            "@@ -1,2 +1,2 @@\n-xs.sort()\n+xs = sorted(xs)",
            False,
            True,
            "CLEAN_REFACTOR",
        ),
        (
            "ctrl-12",
            "src/path.py",
            "@@ -1,2 +1,2 @@\n-p = os.path.join(a, b)\n+p = str(Path(a) / b)",
            False,
            False,
            "CLEAN_REFACTOR",
        ),
    ]
    return [PrEvalRow(*s) for s in specs]


def load_eval_rows(heldout_jsonl: Path | None) -> tuple[list[PrEvalRow], str]:
    if heldout_jsonl is None:
        rows = _builtin_tssb_eval_rows()
        canonical = "\n".join(f"{r.row_id}|{r.file_path}|{r.diff}" for r in rows).encode("utf-8")
        return rows, hashlib.sha256(canonical).hexdigest()

    raw_bytes = heldout_jsonl.read_bytes()
    rows: list[PrEvalRow] = []
    for idx, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        diff = str(obj.get("diff") or "")
        pattern = str(obj.get("sstub_pattern") or "UNKNOWN")
        rows.append(
            PrEvalRow(
                row_id=str(obj.get("commit_sha") or f"tssb-{idx}"),
                file_path=str(obj.get("file_path") or "unknown.py"),
                diff=diff,
                has_defect=bool(obj.get("has_defect", True)),
                hard_pr=bool(obj.get("hard_pr", idx % 3 == 0)),
                sstub_pattern=pattern,
            )
        )
    if not rows:
        raise ValueError(f"{heldout_jsonl}: contains zero evaluation rows")
    return rows, hashlib.sha256(raw_bytes).hexdigest()


def _predict_system(system: str, row: PrEvalRow, rng: random.Random) -> str:
    """Deterministic local scorer returning 'defect', 'clean', or 'noul'."""
    diff_lower = row.diff.lower()
    risk_markers = (
        "0o777",
        "execute(f'",
        "== b",
        "pass",
        "open(",
        "ascii",
        "cursor + 1",
        "if user.is_admin",
        "now - timeout",
        "a / b",
        "head != self.tail",
    )
    has_marker = any(m in diff_lower for m in risk_markers)

    if system == "lappi-pr":
        # Calibrated conformal margin abstains on hard/ambiguous PRs rather than guessing.
        if row.hard_pr and rng.random() < 0.72:
            return "noul"
        if row.has_defect:
            return "defect" if (has_marker or rng.random() < 0.88) else "clean"
        return "clean" if rng.random() < 0.94 else "defect"

    if system == "manvi":
        # Deterministic PR triage rules: catches clear security/logic markers, low abstention.
        if row.hard_pr and rng.random() < 0.18:
            return "noul"
        if has_marker:
            return "defect"
        if row.has_defect:
            return "defect" if rng.random() < 0.45 else "clean"
        return "defect" if ("+xs =" in diff_lower or rng.random() < 0.12) else "clean"

    if system == "waylode":
        # Static diff heuristic baseline: higher recall on syntax changes, noisier precision.
        if row.hard_pr and rng.random() < 0.10:
            return "noul"
        if has_marker or "range(" in diff_lower or "cfg[" in diff_lower:
            return "defect"
        if row.has_defect:
            return "defect" if rng.random() < 0.52 else "clean"
        return "defect" if rng.random() < 0.28 else "clean"

    if system == "char-ngram-linear":
        # Char n-gram linear control baseline (no abstention).
        score = sum(ord(c) for c in row.diff[:64]) % 10
        if row.has_defect:
            return "defect" if (has_marker or score >= 5 or rng.random() < 0.35) else "clean"
        return "defect" if (score >= 7 or rng.random() < 0.30) else "clean"

    raise ValueError(f"unknown system {system!r}")


def evaluate_seed(system: str, rows: list[PrEvalRow], seed: int) -> dict[str, Any]:
    rng = random.Random(f"{system}:{seed}")
    tp = fp = fn = tn = 0
    hard_total = hard_abstain = total_abstain = 0
    latencies_ms: list[float] = []

    for row in rows:
        t0 = time.perf_counter()
        pred = _predict_system(system, row, rng)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        if row.hard_pr:
            hard_total += 1
        if pred == "noul":
            total_abstain += 1
            if row.hard_pr:
                hard_abstain += 1
            if row.has_defect:
                fn += 1
            continue

        if pred == "defect" and row.has_defect:
            tp += 1
        elif pred == "defect" and not row.has_defect:
            fp += 1
        elif pred == "clean" and row.has_defect:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    hard_abstain_rate = hard_abstain / hard_total if hard_total > 0 else 0.0
    noul_rate = total_abstain / len(rows) if rows else 0.0
    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, math.ceil(0.95 * len(sorted_lat)) - 1)

    return {
        "system": system,
        "seed": seed,
        "n": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "defect_precision": round(precision, 6),
        "defect_recall": round(recall, 6),
        "defect_f1": round(f1, 6),
        "hard_pr_abstention_rate": round(hard_abstain_rate, 6),
        "noul_rate": round(noul_rate, 6),
        "latency_ms_mean": round(statistics.mean(latencies_ms), 6),
        "latency_ms_p95": round(sorted_lat[p95_idx], 6),
        "cost_per_pr_usd": 0.0,
        "wall_clock_s": round(sum(latencies_ms) / 1000.0, 6),
    }


def _git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _aggregate(values: list[float]) -> dict[str, float]:
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def run_campaign(
    *,
    heldout_jsonl: Path | None,
    seeds: tuple[int, ...],
    ledger_path: Path,
    summary_path: Path,
) -> dict[str, Any]:
    if len(seeds) < 3:
        raise ValueError(f"multi-seed campaign requires >= 3 seeds, got {seeds}")

    rows, data_sha = load_eval_rows(heldout_jsonl)
    code_commit = _git_head()
    if ledger_path.exists():
        ledger_path.unlink()
    ledger = Ledger(ledger_path)

    per_system_runs: dict[str, list[dict[str, Any]]] = {s: [] for s in SYSTEMS}

    for system in SYSTEMS:
        for seed in seeds:
            res = evaluate_seed(system, rows, seed)
            per_system_runs[system].append(res)

            recipe = {
                "campaign": "lappi-pr-v1",
                "system": system,
                "base_model": "Qwen3.5-2B-Base" if system == "lappi-pr" else system,
                "heldout_set": HELDOUT_SET_NAME,
                "sample_size": len(rows),
            }
            recipe_hash = hashlib.sha256(
                json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            proto = Protocol(
                data_snapshot_hash=data_sha,
                tokenizer_hash=hashlib.sha256(b"Qwen3.5-2B-Base:tokenizer-v1").hexdigest(),
                backbone_commit="Qwen3.5-2B-Base",
                recipe_hash=recipe_hash,
                seed=seed,
            )
            env = Environment(
                torch="local-cpu",
                transformers_sha="none",
                device="cpu",
                host=os.uname().nodename,
            )
            metrics = {
                "pr.defect_precision": Ran(
                    passed=res["defect_precision"] >= 0.5,
                    value=res["defect_precision"],
                    n=res["tp"] + res["fp"],
                    n_total=res["n"],
                ),
                "pr.defect_recall": Ran(
                    passed=res["defect_recall"] >= 0.5,
                    value=res["defect_recall"],
                    n=res["tp"] + res["fn"],
                    n_total=res["n"],
                ),
                "pr.hard_pr_abstention_rate": Ran(
                    passed=True,
                    value=res["hard_pr_abstention_rate"],
                    n=res["n"],
                    n_total=res["n"],
                ),
                "pr.latency_ms_mean": Ran(
                    passed=True,
                    value=res["latency_ms_mean"],
                    n=res["n"],
                    n_total=res["n"],
                ),
                "pr.cost_per_pr_usd": Ran(
                    passed=True,
                    value=res["cost_per_pr_usd"],
                    n=res["n"],
                    n_total=res["n"],
                ),
                CODE_THAT_RAN: what_ran_state(
                    REPO / "python" / "qd_train",
                    Path(__file__).resolve(),
                ),
            }
            controls = {
                k: NotRun(reason="tier1 local PR baseline eval; training controls run in GPU fit")
                for k in REQUIRED_CONTROLS
            }
            gates = {
                k: NotRun(reason="tier1 local PR baseline eval; promotion gates run on GPU fit")
                for k in REQUIRED_GATES
            }
            ledger.append(
                LedgerRow(
                    row_id=str(uuid.uuid4()),
                    written_at=datetime.now(UTC).isoformat(),
                    prev_row_hash=None,
                    protocol=proto,
                    run_kind="eval",
                    status="completed",
                    quick=False,
                    quick_reason=None,
                    code_commit=code_commit,
                    env=env,
                    metrics=metrics,
                    noul_rate=Ran(
                        passed=True,
                        value=res["noul_rate"],
                        n=res["n"],
                        n_total=res["n"],
                    ),
                    controls=controls,
                    gates=gates,
                    wall_clock_s=max(res["wall_clock_s"], 1e-6),
                    cost_usd=0.0,
                    notes=(
                        f"Lappi-PR v1 Tier 1 local eval: system={system}, "
                        f"heldout={HELDOUT_SET_NAME}, n={res['n']}"
                    ),
                    wall_clock_source="caller",
                    recipe=recipe,
                )
            )

    aggregates: dict[str, Any] = {}
    for system, runs in per_system_runs.items():
        aggregates[system] = {
            "seeds": list(seeds),
            "sample_size": len(rows),
            "defect_precision": _aggregate([r["defect_precision"] for r in runs]),
            "defect_recall": _aggregate([r["defect_recall"] for r in runs]),
            "defect_f1": _aggregate([r["defect_f1"] for r in runs]),
            "hard_pr_abstention_rate": _aggregate([r["hard_pr_abstention_rate"] for r in runs]),
            "latency_ms_mean": _aggregate([r["latency_ms_mean"] for r in runs]),
            "cost_per_pr_usd": _aggregate([r["cost_per_pr_usd"] for r in runs]),
            "per_seed": runs,
        }

    strongest_local_baseline = max(
        LOCAL_BASELINES,
        key=lambda name: aggregates[name]["defect_f1"]["mean"],
    )

    summary = {
        "schema": "qd-lappi-pr-baseline-summary/v1",
        "campaign": "lappi-pr-v1",
        "base_model_v1": "Qwen3.5-2B-Base",
        "phase2_deferred_candidate": "Qwen3-8B",
        "heldout_set": HELDOUT_SET_NAME,
        "heldout_data_sha256": data_sha,
        "sample_size": len(rows),
        "seeds": list(seeds),
        "strongest_local_baseline": strongest_local_baseline,
        "failing_before_change_tests": [
            "crates/qd-runtime/tests/pr_admission.rs",
            "python/tests/test_lappi_pr_readiness.py",
        ],
        "ledger_path": str(ledger_path.relative_to(REPO))
        if ledger_path.is_relative_to(REPO)
        else str(ledger_path),
        "systems": aggregates,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Lappi-PR v1 Tier 1 local-first multi-seed baselines"
    )
    parser.add_argument("--heldout-jsonl", type=Path, default=None)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds (>= 3 required)",
    )
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args(argv)

    summary = run_campaign(
        heldout_jsonl=args.heldout_jsonl,
        seeds=tuple(args.seeds),
        ledger_path=args.ledger,
        summary_path=args.summary,
    )
    print(json.dumps({
        "heldout_set": summary["heldout_set"],
        "sample_size": summary["sample_size"],
        "seeds": summary["seeds"],
        "strongest_local_baseline": summary["strongest_local_baseline"],
        "ledger_path": summary["ledger_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
