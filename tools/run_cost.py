"""Counting what a run is billed for -- the half of the price that needs torch.

:class:`qd_train.run_control.CostEstimate` is **torch-free on purpose**.
``docs/training-contract.md``: *"Format, mutation, prompt assembly, splitting and ledger
bookkeeping are torch-free, and run in CI on any machine."* So it takes ``n_gpus`` as a
number and cannot go and count them, and the counting has to live out here among the tools
that already import torch.

## Why its own module rather than either tool

Two tools run on rented hardware and need this: ``real_ft_run.py`` and
``rung0_real_run.py``. A tool importing the other tool would pull a text-tower loader in to
answer a one-line question, and a second copy would be a clone of the kind ``repo_git.py``
was written to remove -- that module exists because ``devmap_clones`` reported its two
callers' private copies as an Exact pair.

## Why counting rather than a flag

``n_gpus`` is one of the two values that turn rule 4 off when they are wrong, and it is the
one the caller has no reason to know: the price list charges for the GPUs the box has, and
the box is the authority on that. ``--usd-per-hour`` must be stated because it is a fact
about a contract; ``n_gpus`` must be counted because it is a fact about the machine.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Any, Final

try:
    import torch
except ImportError:  # pragma: no cover - torch-free CI environment
    torch = None  # type: ignore[assignment]

from qd_train.run_control import CostEstimate

#: Static, auditable local hourly rate table (USD/hour). Never calls paid APIs or billing endpoints.
#: Local host devices are priced at $0.00/hr; rented cloud GPU rates match docs/plan-corrections.md
#: and test_row_cost.py. Callers may always pass an explicit ``usd_per_hour`` contract override.
STATIC_DEVICE_HOURLY_RATES_USD: Final[dict[str, float]] = {
    "cpu": 0.0,
    "mps": 0.0,
    "mlx": 0.0,
    "qd-metal": 0.0,
    "cloud-cpu-8vcpu": 0.38,
    "lambda-1xGH200": 1.49,
    "lambda-1xH100": 2.99,
    "lambda-8xH100": 31.92,
    "ojas-cuda": 1.49,
    "pytorch-cuda": 1.49,
}


def n_gpus_for_device(device: str) -> int | None:
    """How many GPUs this run is being billed for, counted rather than assumed.

    ``None`` for a local device, where :meth:`CostEstimate.for_device` prices at zero. On
    cuda it is the visible device count -- which is what a price list charges for, and what
    gates both the per-GPU column check and the multi-GPU half of rule 4.

    Any other device name returns ``None``, which is not a default: it reaches
    :meth:`CostEstimate.for_device` as a missing value and is refused there by name,
    together with whichever of ``instance`` and ``usd_per_hour`` is also missing. A number
    invented here would be the quieter answer and the wrong one.
    """
    if device in CostEstimate.LOCAL_DEVICES:
        return None
    if device == "cuda":
        if torch is None:
            raise RuntimeError("torch is required to count visible CUDA devices")
        return int(torch.cuda.device_count())
    return None


@dataclass(frozen=True, slots=True)
class InferenceCostProfile:
    """Amortized inference cost-per-PR profile from measured latency and throughput."""

    device: str
    usd_per_hour: float
    p50_latency_ms: float
    p95_latency_ms: float
    batch_size: int
    utilization: float
    throughput_prs_per_sec: float
    prs_per_hour_p50: float
    prs_per_hour_p95: float
    inference_cost_per_pr_usd: float
    inference_cost_per_pr_p95_usd: float
    cost_per_1k_prs_usd: float
    rate_source: str

    def to_json(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "usd_per_hour": self.usd_per_hour,
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "batch_size": self.batch_size,
            "utilization": self.utilization,
            "throughput_prs_per_sec": self.throughput_prs_per_sec,
            "prs_per_hour_p50": self.prs_per_hour_p50,
            "prs_per_hour_p95": self.prs_per_hour_p95,
            "inference_cost_per_pr_usd": self.inference_cost_per_pr_usd,
            "inference_cost_per_pr_p95_usd": self.inference_cost_per_pr_p95_usd,
            "cost_per_1k_prs_usd": self.cost_per_1k_prs_usd,
            "rate_source": self.rate_source,
        }


def estimate_inference_cost_per_pr(
    *,
    device: str,
    p50_latency_ms: float,
    p95_latency_ms: float,
    batch_size: int = 1,
    usd_per_hour: float | None = None,
    utilization: float = 1.0,
    throughput_prs_per_sec: float | None = None,
) -> dict[str, Any]:
    """Compute amortized inference cost per PR from measured latency and batch throughput.

    Uses ``usd_per_hour`` when explicitly supplied, or looks up ``device`` in the static,
    auditable :data:`STATIC_DEVICE_HOURLY_RATES_USD` table. Refuses unknown devices without
    an explicit rate rather than inventing a price.
    """
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string")
    if not math.isfinite(p50_latency_ms) or p50_latency_ms <= 0.0:
        raise ValueError(f"p50_latency_ms must be finite and > 0, got {p50_latency_ms!r}")
    if not math.isfinite(p95_latency_ms) or p95_latency_ms <= 0.0:
        raise ValueError(f"p95_latency_ms must be finite and > 0, got {p95_latency_ms!r}")
    if p95_latency_ms < p50_latency_ms:
        raise ValueError(
            f"p95_latency_ms ({p95_latency_ms}) must be >= p50_latency_ms ({p50_latency_ms})"
        )
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    if not math.isfinite(utilization) or not (0.0 < utilization <= 1.0):
        raise ValueError(f"utilization must be in (0.0, 1.0], got {utilization!r}")

    if usd_per_hour is not None:
        if not math.isfinite(usd_per_hour) or usd_per_hour < 0.0:
            raise ValueError(f"usd_per_hour must be finite and >= 0, got {usd_per_hour!r}")
        rate = float(usd_per_hour)
        rate_source = "explicit"
    else:
        if device not in STATIC_DEVICE_HOURLY_RATES_USD:
            raise ValueError(
                f"unknown device {device!r} not in STATIC_DEVICE_HOURLY_RATES_USD "
                f"({sorted(STATIC_DEVICE_HOURLY_RATES_USD)}); pass usd_per_hour explicitly"
            )
        rate = STATIC_DEVICE_HOURLY_RATES_USD[device]
        rate_source = "static_table"

    if throughput_prs_per_sec is not None:
        if not math.isfinite(throughput_prs_per_sec) or throughput_prs_per_sec <= 0.0:
            raise ValueError(
                f"throughput_prs_per_sec must be finite and > 0, got {throughput_prs_per_sec!r}"
            )
        base_tps = float(throughput_prs_per_sec)
    else:
        base_tps = batch_size / (p50_latency_ms / 1000.0)

    eff_tps_p50 = base_tps * utilization
    eff_tps_p95 = (batch_size / (p95_latency_ms / 1000.0)) * utilization
    prs_per_hour_p50 = eff_tps_p50 * 3600.0
    prs_per_hour_p95 = eff_tps_p95 * 3600.0
    cost_p50 = rate / prs_per_hour_p50
    cost_p95 = rate / prs_per_hour_p95

    profile = InferenceCostProfile(
        device=device,
        usd_per_hour=rate,
        p50_latency_ms=float(p50_latency_ms),
        p95_latency_ms=float(p95_latency_ms),
        batch_size=batch_size,
        utilization=float(utilization),
        throughput_prs_per_sec=eff_tps_p50,
        prs_per_hour_p50=prs_per_hour_p50,
        prs_per_hour_p95=prs_per_hour_p95,
        inference_cost_per_pr_usd=cost_p50,
        inference_cost_per_pr_p95_usd=cost_p95,
        cost_per_1k_prs_usd=cost_p50 * 1000.0,
        rate_source=rate_source,
    )
    return profile.to_json()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Compute amortized inference cost per PR from a measured latency profile."
    )
    ap.add_argument(
        "--device", required=True, help="Device profile name (e.g. lambda-1xGH200, cpu)"
    )
    ap.add_argument("--p50-ms", type=float, required=True, help="Measured p50 latency in ms")
    ap.add_argument("--p95-ms", type=float, required=True, help="Measured p95 latency in ms")
    ap.add_argument("--batch-size", type=int, default=1, help="PRs per inference batch")
    ap.add_argument(
        "--usd-per-hour", type=float, default=None, help="Explicit hourly rate override"
    )
    ap.add_argument("--utilization", type=float, default=1.0, help="Fleet utilization in (0, 1]")
    ap.add_argument(
        "--throughput-prs-per-sec",
        type=float,
        default=None,
        help="Optional measured throughput in PRs/sec",
    )
    args = ap.parse_args(argv)
    out = estimate_inference_cost_per_pr(
        device=args.device,
        p50_latency_ms=args.p50_ms,
        p95_latency_ms=args.p95_ms,
        batch_size=args.batch_size,
        usd_per_hour=args.usd_per_hour,
        utilization=args.utilization,
        throughput_prs_per_sec=args.throughput_prs_per_sec,
    )
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
