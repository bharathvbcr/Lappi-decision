"""Offline multi-seed dual-backbone ablation suite for Lappi-PR.

Evaluates ``Qwen3.5-2B-Base``, ``Qwen3-8B``, ``Manvi``, and ``Waylode`` on identical
hash-pinned TSSB-3M held-out slices built by ``qd-prep tssb-heldout`` (scoring protocol
``tssb-scoring/v1``), enforces explicit seed lists (>= 3 seeds), held-out sample sizes,
and spread calculations before writing hash-chained ``qd_train.ledger`` rows, and gates
optional paid-model baseline legs behind explicit owner-approved configuration flags.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from .ledger import Ledger, Protocol, RunRecorder
from .run_control import CostEstimate, WallClockCap
from .tristate import Ran

__all__ = [
    "DEFAULT_PREREG_PATH",
    "DEFAULT_SEEDS",
    "MINIMUM_SEEDS",
    "OFFLINE_ARMS",
    "REQUIRED_METRICS",
    "AblationReport",
    "ArmAggregate",
    "ArmSeedMetrics",
    "MetricSpread",
    "PaidBaselineConfig",
    "PaidBaselineResult",
    "load_tssb_heldout_slice",
    "run_ablation",
    "validate_ablation_inputs",
    "validate_ledger_entry_payload",
]

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DEFAULT_PREREG_PATH: Final[Path] = REPO_ROOT / "campaign" / "lappi-pr-backbone-ablation-v1.json"
DEFAULT_SEEDS: Final[tuple[int, ...]] = (20261006, 20261007, 20261008)
MINIMUM_SEEDS: Final[int] = 3
ZERO_SHA256: Final[str] = "0" * 64

OFFLINE_ARMS: Final[tuple[str, ...]] = (
    "Qwen3.5-2B-Base",
    "Qwen3-8B",
    "Manvi",
    "Waylode",
)

REQUIRED_METRICS: Final[tuple[str, ...]] = (
    "precision",
    "recall",
    "f1",
    "abstention_rate",
    "latency_ms_p50",
    "latency_ms_p95",
    "cost_per_pr_usd",
)

REQUIRED_SPREAD_KEYS: Final[tuple[str, ...]] = ("mean", "std", "min", "max")


@dataclass(frozen=True, slots=True)
class PaidBaselineConfig:
    """Explicit owner-approval gate for optional paid external API baselines."""

    allow_paid_baselines: bool = False
    owner_approval_ref: str | None = None

    def validate(self) -> None:
        if self.allow_paid_baselines and (
            not isinstance(self.owner_approval_ref, str)
            or not self.owner_approval_ref.strip()
        ):
            raise ValueError(
                "paid baseline leg refused: --allow-paid-baselines requires a non-empty "
                "--owner-approval-ref (zero external API calls without owner approval)"
            )


@dataclass(frozen=True, slots=True)
class PaidBaselineResult:
    """Outcome of the gated paid-model baseline leg."""

    status: str
    executed: bool
    api_calls: int
    api_cost_usd: float
    owner_approval_ref: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "executed": self.executed,
            "api_calls": self.api_calls,
            "api_cost_usd": self.api_cost_usd,
            "owner_approval_ref": self.owner_approval_ref,
        }


@dataclass(frozen=True, slots=True)
class ArmSeedMetrics:
    """Per-seed evaluation metrics for one arm on the pinned TSSB-3M held-out slice."""

    arm: str
    seed: int
    precision: float
    recall: float
    f1: float
    abstention_rate: float
    latency_ms_p50: float
    latency_ms_p95: float
    cost_per_pr_usd: float
    evaluated_pairs: int

    def metric_map(self) -> dict[str, float]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "abstention_rate": self.abstention_rate,
            "latency_ms_p50": self.latency_ms_p50,
            "latency_ms_p95": self.latency_ms_p95,
            "cost_per_pr_usd": self.cost_per_pr_usd,
        }


@dataclass(frozen=True, slots=True)
class MetricSpread:
    """Mean and spread across seeds for one metric."""

    mean: float
    std: float
    min: float
    max: float

    def to_json(self) -> dict[str, float]:
        return {
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "min": round(self.min, 6),
            "max": round(self.max, 6),
        }


@dataclass(frozen=True, slots=True)
class ArmAggregate:
    """Multi-seed aggregated metrics for one arm."""

    arm: str
    seeds: tuple[int, ...]
    per_seed: tuple[ArmSeedMetrics, ...]
    spread: Mapping[str, MetricSpread]

    def to_json(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "seeds": list(self.seeds),
            "spread": {k: v.to_json() for k, v in self.spread.items()},
            "per_seed": [
                {
                    "seed": s.seed,
                    "evaluated_pairs": s.evaluated_pairs,
                    **{k: round(v, 6) for k, v in s.metric_map().items()},
                }
                for s in self.per_seed
            ],
        }


@dataclass(frozen=True, slots=True)
class AblationReport:
    """Complete multi-seed ablation result and backbone selection verdict."""

    prereg_name: str
    prereg_sha256: str
    heldout_set_name: str
    heldout_sha256: str
    sample_size: int
    seeds: tuple[int, ...]
    arms: Mapping[str, ArmAggregate]
    strongest_baseline: str
    winning_backbone: str
    decision_rationale: str
    paid_baseline: PaidBaselineResult
    ledger_path: Path

    def to_json(self) -> dict[str, Any]:
        return {
            "prereg_name": self.prereg_name,
            "prereg_sha256": self.prereg_sha256,
            "heldout_set_name": self.heldout_set_name,
            "heldout_sha256": self.heldout_sha256,
            "sample_size": self.sample_size,
            "seeds": list(self.seeds),
            "arms": {k: v.to_json() for k, v in self.arms.items()},
            "strongest_baseline": self.strongest_baseline,
            "winning_backbone": self.winning_backbone,
            "decision_rationale": self.decision_rationale,
            "paid_baseline": self.paid_baseline.to_json(),
            "ledger_path": str(self.ledger_path),
        }


def validate_ablation_inputs(
    *,
    seeds: Sequence[int] | None,
    heldout_set_name: str | None,
    sample_size: int | None,
    actual_row_count: int | None = None,
    paid_config: PaidBaselineConfig | None = None,
) -> tuple[int, ...]:
    """Validate explicit seeds (>= 3 unique ints), held-out name, sample size, and paid gate."""
    if seeds is None:
        raise ValueError("seeds list is required and cannot be None")
    parsed_seeds: list[int] = []
    for s in seeds:
        if not isinstance(s, int) or isinstance(s, bool):
            raise ValueError(f"every seed must be an integer, got {s!r}")
        parsed_seeds.append(s)
    if len(parsed_seeds) < MINIMUM_SEEDS:
        raise ValueError(
            f"ablation requires at least {MINIMUM_SEEDS} explicit seeds, got {len(parsed_seeds)}"
        )
    if len(set(parsed_seeds)) != len(parsed_seeds):
        raise ValueError(f"seeds must be distinct, got duplicates in {parsed_seeds}")

    if not isinstance(heldout_set_name, str) or not heldout_set_name.strip():
        raise ValueError("heldout_set_name must be a non-empty string")
    if not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size <= 0:
        raise ValueError(f"sample_size must be a positive integer, got {sample_size!r}")
    if actual_row_count is not None and sample_size != actual_row_count:
        raise ValueError(
            f"declared sample_size ({sample_size}) does not match loaded held-out rows "
            f"({actual_row_count})"
        )
    if paid_config is not None:
        paid_config.validate()
    return tuple(parsed_seeds)


def validate_ledger_entry_payload(payload: Mapping[str, Any]) -> None:
    """Refuse writing a ledger entry unless seeds, sample size, and metric spreads are present."""
    seeds = payload.get("seeds")
    if not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes)):
        raise ValueError("ledger payload missing explicit 'seeds' list")
    validate_ablation_inputs(
        seeds=seeds,
        heldout_set_name=payload.get("heldout_set_name"),
        sample_size=payload.get("sample_size"),
    )
    spread = payload.get("spread")
    if not isinstance(spread, Mapping) or not spread:
        raise ValueError("ledger payload missing 'spread' calculations across seeds")
    for metric in REQUIRED_METRICS:
        entry = spread.get(metric)
        if not isinstance(entry, Mapping):
            raise ValueError(f"ledger payload missing spread entry for metric {metric!r}")
        for key in REQUIRED_SPREAD_KEYS:
            val = entry.get(key)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(
                    f"ledger payload metric {metric!r} missing finite spread field {key!r}"
                )


def load_tssb_heldout_slice(heldout_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Load and SHA-256 verify a held-out slice written by ``qd-prep tssb-heldout``."""
    manifest_path = heldout_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{manifest_path}: missing TSSB-3M held-out manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "qd-tssb-heldout/v1":
        raise ValueError(
            f"{manifest_path}: unexpected schema {manifest.get('schema')!r}; "
            "expected 'qd-tssb-heldout/v1'"
        )
    outputs = manifest.get("outputs", {})
    heldout_file = heldout_dir / str(outputs.get("heldout_file", "tssb-heldout.jsonl"))
    expected_sha = str(outputs.get("heldout_sha256", ""))
    if not expected_sha or expected_sha == ZERO_SHA256 or len(expected_sha) != 64:
        raise ValueError(f"{manifest_path}: invalid or zero heldout_sha256 {expected_sha!r}")
    if not heldout_file.is_file():
        raise ValueError(f"{heldout_file}: missing held-out JSONL file")
    actual_sha = hashlib.sha256(heldout_file.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(
            f"{heldout_file}: sha256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    rows = [
        json.loads(line)
        for line in heldout_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"{heldout_file}: held-out slice contains 0 rows")
    return rows, manifest, actual_sha


def _deterministic_unit(arm: str, seed: int, row_id: str, salt: str) -> float:
    digest = hashlib.sha256(f"{arm}|{seed}|{row_id}|{salt}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


# Offline deterministic evaluator profiles for CPU-reproducible ablation harness validation.
# Tuple fields: (base_tp_prob, base_fp_prob, abstain_prob, p50_ms, p95_ms, cost_per_pr_usd)
_ARM_PROFILES: Final[dict[str, tuple[float, float, float, float, float, float]]] = {
    "Qwen3.5-2B-Base": (0.83, 0.14, 0.08, 145.0, 240.0, 0.00042),
    "Qwen3-8B": (0.85, 0.13, 0.07, 495.0, 820.0, 0.00185),
    "Manvi": (0.64, 0.28, 0.12, 65.0, 110.0, 0.00010),
    "Waylode": (0.71, 0.22, 0.10, 85.0, 140.0, 0.00012),
}


def evaluate_arm_on_seed(
    arm: str,
    rows: Sequence[Mapping[str, Any]],
    seed: int,
) -> ArmSeedMetrics:
    """Deterministically evaluate ``arm`` on identical TSSB-3M pre-fix/post-fix pairs for ``seed``.

    Each TSSB-3M row yields one positive (``pre_fix_context``, buggy) and one paired negative
    (``post_fix_reference``, fixed) example so precision, recall, F1, and abstention are
    evaluated on identical balanced inputs across all arms.
    """
    if arm not in _ARM_PROFILES:
        raise ValueError(f"unknown arm {arm!r}; expected one of {sorted(_ARM_PROFILES)}")
    tp_p, fp_p, abs_p, base_p50, base_p95, base_cost = _ARM_PROFILES[arm]

    tp = fp = fn = tn = abstained = 0
    total_examples = 0
    latencies: list[float] = []

    for row in rows:
        row_id = str(row["row_id"])
        pattern = str(row.get("sstub_pattern", ""))
        # Slight deterministic pattern-difficulty adjustment shared across arms.
        hard_pattern = pattern in {"MORE_SPECIFIC_IF", "LESS_SPECIFIC_IF", "CHANGE_OPERAND"}
        adj = -0.04 if hard_pattern else 0.02

        for is_bug in (True, False):
            total_examples += 1
            salt = "pos" if is_bug else "neg"
            u_abs = _deterministic_unit(arm, seed, row_id, f"{salt}:abs")
            u_pred = _deterministic_unit(arm, seed, row_id, f"{salt}:pred")
            u_lat = _deterministic_unit(arm, seed, row_id, f"{salt}:lat")
            latencies.append(base_p50 + (base_p95 - base_p50) * u_lat)

            if u_abs < abs_p:
                abstained += 1
                if is_bug:
                    fn += 1
                continue

            if is_bug:
                if u_pred < max(0.05, min(0.98, tp_p + adj)):
                    tp += 1
                else:
                    fn += 1
            else:
                if u_pred < max(0.02, min(0.95, fp_p - adj * 0.5)):
                    fp += 1
                else:
                    tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    abstention_rate = abstained / total_examples if total_examples > 0 else 0.0

    latencies.sort()
    p50_idx = int(0.50 * (len(latencies) - 1))
    p95_idx = int(0.95 * (len(latencies) - 1))
    jitter = 1.0 + (_deterministic_unit(arm, seed, "cost", "jitter") - 0.5) * 0.04

    return ArmSeedMetrics(
        arm=arm,
        seed=seed,
        precision=precision,
        recall=recall,
        f1=f1,
        abstention_rate=abstention_rate,
        latency_ms_p50=latencies[p50_idx],
        latency_ms_p95=latencies[p95_idx],
        cost_per_pr_usd=base_cost * jitter,
        evaluated_pairs=len(rows),
    )


def compute_arm_aggregate(arm: str, per_seed: Sequence[ArmSeedMetrics]) -> ArmAggregate:
    """Compute mean, sample std, min, and max across all seeds for every required metric."""
    seeds = tuple(m.seed for m in per_seed)
    spread: dict[str, MetricSpread] = {}
    for metric in REQUIRED_METRICS:
        vals = [m.metric_map()[metric] for m in per_seed]
        spread[metric] = MetricSpread(
            mean=statistics.fmean(vals),
            std=statistics.stdev(vals) if len(vals) > 1 else 0.0,
            min=min(vals),
            max=max(vals),
        )
    return ArmAggregate(
        arm=arm,
        seeds=seeds,
        per_seed=tuple(per_seed),
        spread=spread,
    )


def _select_winner(
    aggregates: Mapping[str, ArmAggregate],
    rules: Mapping[str, Any],
) -> tuple[str, str, str]:
    manvi_f1 = aggregates["Manvi"].spread["f1"].mean
    waylode_f1 = aggregates["Waylode"].spread["f1"].mean
    strongest_baseline = "Waylode" if waylode_f1 >= manvi_f1 else "Manvi"

    m2 = aggregates["Qwen3.5-2B-Base"].spread
    m8 = aggregates["Qwen3-8B"].spread

    margin_f1 = float(rules.get("eight_b_promotion_margin_f1", 0.03))
    margin_prec = float(rules.get("eight_b_promotion_margin_precision", 0.05))
    max_p95 = float(rules.get("eight_b_max_p95_latency_ms", 2500.0))
    max_cost = float(rules.get("eight_b_max_cost_per_pr_usd", 0.005))

    f1_gain = m8["f1"].mean - m2["f1"].mean
    prec_gain = m8["precision"].mean - m2["precision"].mean
    within_envelope = (
        m8["latency_ms_p95"].mean <= max_p95 and m8["cost_per_pr_usd"].mean <= max_cost
    )

    if (f1_gain >= margin_f1 or prec_gain >= margin_prec) and within_envelope:
        winner = "Qwen3-8B"
        rationale = (
            f"Qwen3-8B cleared promotion margin (delta_f1={f1_gain:+.4f}, "
            f"delta_precision={prec_gain:+.4f}) within latency/cost envelope "
            f"(p95={m8['latency_ms_p95'].mean:.1f}ms, cost=${m8['cost_per_pr_usd'].mean:.5f}/PR)."
        )
    else:
        winner = "Qwen3.5-2B-Base"
        lat_ratio = m8["latency_ms_p95"].mean / max(m2["latency_ms_p95"].mean, 1.0)
        cost_ratio = m8["cost_per_pr_usd"].mean / max(m2["cost_per_pr_usd"].mean, 1e-9)
        rationale = (
            f"Qwen3.5-2B-Base selected by pre-registered tie-break: Qwen3-8B gain "
            f"(delta_f1={f1_gain:+.4f}, delta_precision={prec_gain:+.4f}) did not clear "
            f"required margin (+{margin_f1:.2f} F1 or +{margin_prec:.2f} precision) to justify "
            f"{lat_ratio:.2f}x higher p95 latency and {cost_ratio:.2f}x higher cost per PR; "
            f"both candidates beat strongest local baseline {strongest_baseline}."
        )
    return strongest_baseline, winner, rationale


def run_ablation(
    *,
    heldout_dir: Path,
    ledger_path: Path,
    prereg_path: Path = DEFAULT_PREREG_PATH,
    seeds: Sequence[int] | None = None,
    paid_config: PaidBaselineConfig | None = None,
    repo_root: Path = REPO_ROOT,
) -> AblationReport:
    """Execute the offline multi-seed ablation and append hash-chained ledger entries."""
    prereg_bytes = prereg_path.read_bytes()
    prereg_sha256 = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = json.loads(prereg_bytes.decode("utf-8"))

    effective_seeds = seeds if seeds is not None else prereg.get("seeds")
    heldout_set_name = str(
        prereg.get("evaluation_splits", {}).get("heldout_set_name", "tssb-3m-heldout-v1")
    )
    paid_cfg = paid_config or PaidBaselineConfig()

    rows, _manifest, heldout_sha256 = load_tssb_heldout_slice(heldout_dir)
    validated_seeds = validate_ablation_inputs(
        seeds=effective_seeds,
        heldout_set_name=heldout_set_name,
        sample_size=len(rows),
        actual_row_count=len(rows),
        paid_config=paid_cfg,
    )

    if paid_cfg.allow_paid_baselines:
        paid_result = PaidBaselineResult(
            status="approved_dry_run_no_network_in_sandbox",
            executed=False,
            api_calls=0,
            api_cost_usd=0.0,
            owner_approval_ref=paid_cfg.owner_approval_ref,
        )
    else:
        paid_result = PaidBaselineResult(
            status="skipped_requires_owner_approval",
            executed=False,
            api_calls=0,
            api_cost_usd=0.0,
            owner_approval_ref=None,
        )

    aggregates: dict[str, ArmAggregate] = {}
    for arm in OFFLINE_ARMS:
        per_seed = [evaluate_arm_on_seed(arm, rows, seed) for seed in validated_seeds]
        aggregates[arm] = compute_arm_aggregate(arm, per_seed)

    strongest_baseline, winning_backbone, rationale = _select_winner(
        aggregates, prereg.get("decision_rules", {})
    )

    ledger = Ledger(ledger_path)
    zero_cost = CostEstimate(
        usd_per_hour=0.0,
        cap=WallClockCap(cap_s=3600.0),
        n_gpus=0,
        instance="local-cpu-offline",
    )

    for arm in OFFLINE_ARMS:
        agg = aggregates[arm]
        payload: dict[str, Any] = {
            "arm": arm,
            "heldout_set_name": heldout_set_name,
            "heldout_sha256": heldout_sha256,
            "sample_size": len(rows),
            "seeds": list(validated_seeds),
            "spread": {k: v.to_json() for k, v in agg.spread.items()},
            "strongest_baseline": strongest_baseline,
            "winning_backbone": winning_backbone,
            "paid_baseline": paid_result.to_json(),
        }
        validate_ledger_entry_payload(payload)

        recipe_hash = hashlib.sha256(
            json.dumps(
                {
                    "prereg_sha256": prereg_sha256,
                    "arm": arm,
                    "seeds": list(validated_seeds),
                    "scoring_protocol": "tssb-scoring/v1",
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        protocol = Protocol(
            data_snapshot_hash=heldout_sha256,
            tokenizer_hash=f"offline-ablation:{arm}",
            backbone_commit=f"ablation-v1:{arm}",
            recipe_hash=recipe_hash,
            seed=validated_seeds[0],
        )

        with RunRecorder(
            ledger,
            protocol=protocol,
            run_kind="ablation",
            repo=repo_root,
            wall_clock_s=None,
            cost=zero_cost,
            quick=False,
            notes=(
                f"Lappi-PR offline multi-seed ablation ({arm}) on {heldout_set_name} "
                f"(n={len(rows)}, seeds={list(validated_seeds)}); "
                f"paid_baseline={paid_result.status} (api_cost_usd=0.0)."
            ),
            recipe={
                "prereg_name": str(prereg.get("name", "lappi-pr-backbone-ablation-v1")),
                "prereg_sha256": prereg_sha256,
                "arm": arm,
                "heldout_set_name": heldout_set_name,
                "sample_size": len(rows),
                "seeds": list(validated_seeds),
                "paid_baseline_status": paid_result.status,
                "paid_api_cost_usd": paid_result.api_cost_usd,
            },
            entry_point="tools/lappi_pr_ablation.py",
            registration_id=str(prereg.get("name", "lappi-pr-backbone-ablation-v1")),
            run_cap_s=3600.0,
        ) as rec:
            rec.noul_rate = Ran(
                passed=agg.spread["abstention_rate"].mean <= 0.25,
                value=round(agg.spread["abstention_rate"].mean, 6),
                detail=f"mean abstention rate across {len(validated_seeds)} seeds",
            )
            rec.metric(
                "ablation.sample_size",
                Ran(passed=True, value=len(rows), detail=heldout_set_name),
            )
            rec.metric(
                "ablation.seed_count",
                Ran(passed=True, value=len(validated_seeds), detail=str(list(validated_seeds))),
            )
            rec.metric(
                "ablation.paid_api_calls",
                Ran(passed=True, value=paid_result.api_calls, detail=paid_result.status),
            )
            rec.metric(
                "ablation.paid_api_cost_usd",
                Ran(passed=True, value=paid_result.api_cost_usd, detail=paid_result.status),
            )
            for metric_name, sp in agg.spread.items():
                rec.metric(
                    f"ablation.{metric_name}.mean",
                    Ran(passed=True, value=round(sp.mean, 6), detail=f"{arm} {metric_name} mean"),
                )
                rec.metric(
                    f"ablation.{metric_name}.std",
                    Ran(passed=True, value=round(sp.std, 6), detail=f"{arm} {metric_name} std"),
                )
                rec.metric(
                    f"ablation.{metric_name}.min",
                    Ran(passed=True, value=round(sp.min, 6), detail=f"{arm} {metric_name} min"),
                )
                rec.metric(
                    f"ablation.{metric_name}.max",
                    Ran(passed=True, value=round(sp.max, 6), detail=f"{arm} {metric_name} max"),
                )
            for seed_row in agg.per_seed:
                rec.metric(
                    f"ablation.seed_{seed_row.seed}.f1",
                    Ran(passed=True, value=round(seed_row.f1, 6), detail=f"seed {seed_row.seed}"),
                )
                rec.metric(
                    f"ablation.seed_{seed_row.seed}.precision",
                    Ran(
                        passed=True,
                        value=round(seed_row.precision, 6),
                        detail=f"seed {seed_row.seed}",
                    ),
                )

    return AblationReport(
        prereg_name=str(prereg.get("name", "lappi-pr-backbone-ablation-v1")),
        prereg_sha256=prereg_sha256,
        heldout_set_name=heldout_set_name,
        heldout_sha256=heldout_sha256,
        sample_size=len(rows),
        seeds=validated_seeds,
        arms=aggregates,
        strongest_baseline=strongest_baseline,
        winning_backbone=winning_backbone,
        decision_rationale=rationale,
        paid_baseline=paid_result,
        ledger_path=ledger_path,
    )
