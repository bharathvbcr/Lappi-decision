"""Unified cross-backend benchmark and numerical parity runner.

Scores identical deterministic typed-decision prompts across ``qd-metal``, ``ojas-cuda``,
``pytorch-cuda``, and ``mlx`` (or pre-recorded backend leg files for offline/CI parity checks),
computes latency dispersion (min, median, p95, IQR, 95% bootstrap CI) plus a measured host
noise floor, enforces the CUDA/PyTorch preflight gate (pinned ``torch`` + GDN fast-path
dispatch via ``stack/verify_fast_path.py``), evaluates numerical/calibration/abstention parity
gates against a reference leg, and appends one backward-compatible ``throughput`` ledger row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "python", REPO_ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from qd_train.bench_parity import (  # noqa: E402
    DEFAULT_BENCH_REPS,
    DEFAULT_BENCH_WARMUP,
    DEFAULT_PARITY_BUDGETS,
    PINNED_CUDA_TORCH_VERSION,
    ParityBudgets,
    compute_latency_stats,
    cuda_preflight_gate,
    evaluate_cross_backend_parity,
    load_prompt_suite,
    log_softmax,
    measure_noise_floor,
    metal_exact_numerics_metadata,
    prompt_suite_digest,
)
from qd_train.ledger import Environment, Ledger, Protocol, RunRecorder  # noqa: E402
from qd_train.tristate import Ran, TriState  # noqa: E402

SUPPORTED_BACKENDS = ("qd-metal", "ojas-cuda", "pytorch-cuda", "mlx")
CUDA_BACKENDS = ("ojas-cuda", "pytorch-cuda")


def _load_leg_file(path: Path) -> dict[str, Any]:
    """Load a pre-recorded backend leg JSON/JSONL file.

    Supports either:
    - a single JSON object with ``backend``, ``weight_digest``, ``items`` (list of per-item
      scoring records), and optional ``stage_samples_ms`` (``total_ms``, ``prefill_ms``,
      ``decode_ms``, ``digest_ms``), OR
    - a JSONL file of per-item letter records (``row_id``, ``letter_logits``/``letter_logsoftmax``).
    """
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"{path}: empty leg file")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if len(lines) == 1:
        obj = json.loads(lines[0])
        if isinstance(obj, dict) and "items" in obj:
            return obj
    items = [json.loads(ln) for ln in lines]
    return {
        "backend": path.stem,
        "weight_digest": hashlib.sha256(path.read_bytes()).hexdigest(),
        "items": items,
        "stage_samples_ms": None,
    }


def _items_by_row_id(items: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rec in items:
        rid = str(rec["row_id"])
        if rid in out:
            raise ValueError(f"duplicate row_id {rid!r} in backend leg")
        item = dict(rec)
        if "letter_logsoftmax" not in item and "letter_logits" in item:
            item["letter_logsoftmax"] = log_softmax(item["letter_logits"])
        out[rid] = item
    return out


def _score_live_mlx(
    model_path: Path, prompts: Sequence[Mapping[str, Any]], dtype: str
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    import mac_mlx_bench as mlx_bench  # type: ignore[import-not-found]

    model, _tok = mlx_bench._load(model_path, dtype)
    scored: dict[str, dict[str, Any]] = {}
    prefill_ms: list[float] = []
    decode_ms: list[float] = []
    total_ms: list[float] = []
    for it in prompts:
        t0 = time.perf_counter()
        z0 = mlx_bench.score(model, it["prompt_ids"], it["letter_ids"]).tolist()
        t_p0 = (time.perf_counter() - t0) * 1e3
        rec: dict[str, Any] = {
            "row_id": it["row_id"],
            "letter_logits": z0,
            "letter_logsoftmax": log_softmax(z0),
        }
        t_dec = 0.0
        if "pass1_prompt_ids" in it and "permutation" in it:
            t1 = time.perf_counter()
            z1 = mlx_bench.score(model, it["pass1_prompt_ids"], it["letter_ids"]).tolist()
            t_dec = (time.perf_counter() - t1) * 1e3
            rec["pass1_letter_logits"] = z1
            rec["permutation"] = it["permutation"]
        scored[str(it["row_id"])] = rec
        prefill_ms.append(t_p0)
        decode_ms.append(t_dec)
        total_ms.append(t_p0 + t_dec)
    return scored, {
        "total_ms": total_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "digest_ms": [0.0] * len(total_ms),
    }


def run_benchmark(
    *,
    prompts: Sequence[Mapping[str, Any]],
    backends: Sequence[str],
    leg_files: Mapping[str, Path],
    reference_name: str | None,
    reference_file: Path | None,
    ledger_path: Path,
    report_out: Path | None,
    header_path: Path | None,
    model_path: Path | None,
    weight_digest: str,
    tokenizer_hash: str,
    backbone_commit: str,
    warmup: int = DEFAULT_BENCH_WARMUP,
    reps: int = DEFAULT_BENCH_REPS,
    noul_margin: float = 0.10,
    temperature: float = 1.0,
    budgets: ParityBudgets = DEFAULT_PARITY_BUDGETS,
    expected_torch_version: str = PINNED_CUDA_TORCH_VERSION,
    model_id: str = "Qwen/Qwen3.5-2B",
    device_label: str = "cpu",
    torch_version_fn: Callable[[], str | None] | None = None,
    verify_fast_path_fn: Callable[..., TriState] | None = None,
    noise_floor_samples: int = 50,
) -> tuple[int, dict[str, Any]]:
    """Run the unified cross-backend benchmark and numerical parity suite.

    Returns ``(exit_code, report_dict)``.
    Exit codes:
      - ``0``: all backends ran and all executed parity/preflight gates passed.
      - ``1``: a parity or calibration/abstention gate failed or remained ``NotRun``.
      - ``2``: preflight refused (e.g. unpinned torch or missing GDN fast-path); NO ledger
               row is written.
    """
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if not backends:
        raise ValueError("at least one backend must be specified")

    # 1. Fail-closed CUDA/PyTorch preflight gate BEFORE any GPU benchmark or ledger write.
    preflight_checks: dict[str, TriState] = {}
    needs_cuda_preflight = any(b in CUDA_BACKENDS and b not in leg_files for b in backends)
    if needs_cuda_preflight:
        ok, pf_checks, err_msg = cuda_preflight_gate(
            model_id=model_id,
            expected_torch_version=expected_torch_version,
            torch_version_fn=torch_version_fn,
            verify_fast_path_fn=verify_fast_path_fn,
        )
        preflight_checks.update(pf_checks)
        if not ok:
            return 2, {
                "status": "preflight_refused",
                "error": err_msg,
                "preflight": {k: v.to_json() for k, v in pf_checks.items()},
                "ledger_written": False,
            }

    # 2. Measure host noise floor.
    noise_floor = measure_noise_floor(samples=noise_floor_samples)
    prompts_hash = prompt_suite_digest(prompts)
    if header_path is not None:
        hdr = json.loads(header_path.read_text(encoding="utf-8"))
        tokenizer_hash = str(hdr.get("tokenizer_hash", tokenizer_hash))

    # 3. Collect per-backend scored items and stage timing samples.
    backend_items: dict[str, dict[str, dict[str, Any]]] = {}
    backend_stats: dict[str, dict[str, dict[str, float | int]]] = {}
    backend_weight_digests: dict[str, str] = {}

    for b in backends:
        if b in leg_files:
            leg = _load_leg_file(leg_files[b])
            items_map = _items_by_row_id(leg["items"])
            # Verify every prompt in the fixed suite is present.
            missing = [it["row_id"] for it in prompts if str(it["row_id"]) not in items_map]
            if missing:
                raise ValueError(
                    f"backend leg {b!r} is missing {len(missing)} prompt(s), e.g. {missing[:3]}"
                )
            backend_items[b] = {str(it["row_id"]): items_map[str(it["row_id"])] for it in prompts}
            backend_weight_digests[b] = str(leg.get("weight_digest") or weight_digest)
            raw_stages = leg.get("stage_samples_ms")
            if isinstance(raw_stages, dict) and raw_stages.get("total_ms"):
                stage_dict = raw_stages
            else:
                # Deterministic synthetic timing fallback only when pre-recorded file lacks timings;
                # run reps timing over log_softmax replay to measure host replay timing.
                for _ in range(warmup):
                    for rec in backend_items[b].values():
                        _ = log_softmax(rec.get("letter_logits", rec["letter_logsoftmax"]))
                tot_s: list[float] = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    for rec in backend_items[b].values():
                        _ = log_softmax(rec.get("letter_logits", rec["letter_logsoftmax"]))
                    tot_s.append((time.perf_counter() - t0) * 1e3)
                stage_dict = {
                    "total_ms": tot_s,
                    "prefill_ms": tot_s,
                    "decode_ms": [0.0] * len(tot_s),
                    "digest_ms": [0.0] * len(tot_s),
                }
            backend_stats[b] = {
                stage: compute_latency_stats(vals)
                for stage, vals in stage_dict.items()
                if vals
            }
        elif b == "mlx":
            if model_path is None:
                raise ValueError("live mlx backend requires --model")
            for _ in range(warmup):
                _score_live_mlx(model_path, prompts[:1], "bfloat16")
            stage_acc: dict[str, list[float]] = {
                "total_ms": [],
                "prefill_ms": [],
                "decode_ms": [],
                "digest_ms": [],
            }
            scored_last: dict[str, dict[str, Any]] = {}
            for _ in range(reps):
                scored_last, st = _score_live_mlx(model_path, prompts, "bfloat16")
                for k, v in st.items():
                    stage_acc[k].append(sum(v))
            backend_items[b] = scored_last
            backend_weight_digests[b] = weight_digest
            backend_stats[b] = {
                stage: compute_latency_stats(vals) for stage, vals in stage_acc.items()
            }
        else:
            raise ValueError(
                f"backend {b!r} has no --leg file provided and cannot run live on this host"
            )

    # 4. Resolve reference leg.
    ref_items: dict[str, dict[str, Any]] | None = None
    ref_label = reference_name
    if reference_file is not None:
        ref_leg = _load_leg_file(reference_file)
        ref_items = _items_by_row_id(ref_leg["items"])
        ref_label = ref_label or reference_file.name
    elif reference_name is not None and reference_name in backend_items:
        ref_items = backend_items[reference_name]

    # 5. Evaluate numerical parity, two-pass permutation agreement, and noul_margin abstention.
    metal_meta = metal_exact_numerics_metadata()
    parity_by_backend: dict[str, dict[str, TriState]] = {}
    any_gate_failed_or_not_run = False

    for b in backends:
        metal_involved = b in ("qd-metal", "mlx") or ref_label in ("qd-metal", "mlx")
        gates = evaluate_cross_backend_parity(
            backend_items[b],
            ref_items,
            temperature=temperature,
            noul_margin=noul_margin,
            budgets=budgets,
            metal_exact_involved=metal_involved,
        )
        parity_by_backend[b] = gates
        for gname, gstate in gates.items():
            if gname in (
                "parity.max_abs_logsoftmax_diff",
                "parity.max_kl_nats",
                "parity.argmax_agreement",
                "parity.noul_margin_abstention_flip_rate",
            ) and not (isinstance(gstate, Ran) and gstate.passed):
                any_gate_failed_or_not_run = True

    # 6. Write unified backward-compatible ledger row.
    recipe = {
        "tool": "tools/cross_backend_bench.py",
        "mode": "cross-backend-parity",
        "backends": list(backends),
        "reference": ref_label,
        "n_prompts": len(prompts),
        "prompts_sha256": prompts_hash,
        "warmup": warmup,
        "reps": reps,
        "noul_margin": noul_margin,
        "temperature": temperature,
        "weight_digests": backend_weight_digests,
        "expected_torch_version": expected_torch_version,
        "metal_numerics_exact": metal_meta,
    }
    recipe_hash = hashlib.sha256(
        json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    proto = Protocol(
        data_snapshot_hash=prompts_hash,
        tokenizer_hash=tokenizer_hash,
        backbone_commit=backbone_commit,
        recipe_hash=recipe_hash,
        seed=0,
    )
    rec = RunRecorder(
        Ledger(ledger_path),
        entry_point=Path(__file__),
        protocol=proto,
        run_kind="throughput",
        repo=REPO_ROOT,
        env=Environment.detect(device=device_label),
        wall_clock_s=None,
        cost=None,
        quick=True,
        quick_reason=(
            "unified cross-backend latency and numerical parity benchmark; "
            "fixed deterministic prompt suite"
        ),
        recipe=recipe,
        notes=(
            f"Unified cross-backend bench across {list(backends)} "
            f"(ref={ref_label}, n={len(prompts)}, warmup={warmup}, reps={reps})."
        ),
    )

    with rec:
        rec.metric(
            "host.noise_floor_ms",
            Ran(
                passed=True,
                value=noise_floor,
                n=int(noise_floor["samples"]),
                n_total=int(noise_floor["samples"]),
                detail="measured host timer/scheduling noise floor (ms)",
            ),
        )
        rec.metric(
            "metal.numerics_exact",
            Ran(
                passed=True,
                value=metal_meta,
                detail="ojas-metal Numerics::Exact subnormal flush-to-zero and op scope",
            ),
        )
        for pk, pv in preflight_checks.items():
            rec.metric(pk, pv)

        for b in backends:
            for stage, stats in backend_stats[b].items():
                rec.metric(
                    f"backend.{b}.{stage}",
                    Ran(
                        passed=True,
                        value=stats,
                        n=int(stats["n"]),
                        n_total=int(stats["n"]),
                        detail=(
                            f"{b} {stage}: min/median/p95/iqr/ci95 over {stats['n']} reps "
                            f"(warmup={warmup})"
                        ),
                    ),
                )
            for gk, gv in parity_by_backend[b].items():
                rec.metric(f"backend.{b}.{gk}", gv)

        # Populate top-level noul_rate from primary candidate (first non-reference backend).
        primary = next((b for b in backends if b != ref_label), backends[0])
        rec.noul_rate = parity_by_backend[primary]["parity.noul_rate"]

    row = rec.row
    report: dict[str, Any] = {
        "status": "completed" if not any_gate_failed_or_not_run else "parity_failed_or_not_run",
        "ledger_written": True,
        "ledger_row_id": row.row_id if row is not None else None,
        "prompts_sha256": prompts_hash,
        "noise_floor_ms": noise_floor,
        "metal_numerics_exact": metal_meta,
        "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
        "backends": {
            b: {
                "weight_digest": backend_weight_digests[b],
                "latency_ms": backend_stats[b],
                "parity": {k: v.to_json() for k, v in parity_by_backend[b].items()},
            }
            for b in backends
        },
    }
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return (0 if not any_gate_failed_or_not_run else 1), report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prompts", type=Path, required=True, help="fixed prompt suite JSONL")
    ap.add_argument(
        "--backends",
        nargs="+",
        required=True,
        help=f"backends to score (e.g. {', '.join(SUPPORTED_BACKENDS)})",
    )
    ap.add_argument(
        "--leg",
        action="append",
        default=[],
        metavar="BACKEND=PATH",
        help="pre-recorded backend leg JSON/JSONL file for offline/CI cross-backend parity",
    )
    ap.add_argument("--reference", type=str, default=None, help="reference backend name")
    ap.add_argument("--reference-file", type=Path, default=None, help="reference leg file")
    ap.add_argument("--ledger", type=Path, required=True, help="output ledger JSONL")
    ap.add_argument("--report-out", type=Path, default=None, help="optional JSON report path")
    ap.add_argument("--header", type=Path, default=None, help="optional shard header.json")
    ap.add_argument("--model", type=Path, default=None, help="local model directory (for live MLX)")
    ap.add_argument("--weight-digest", type=str, default="unspecified")
    ap.add_argument("--tokenizer-hash", type=str, default="unspecified")
    ap.add_argument("--backbone-commit", type=str, default="unspecified")
    ap.add_argument("--warmup", type=int, default=DEFAULT_BENCH_WARMUP)
    ap.add_argument("--reps", type=int, default=DEFAULT_BENCH_REPS)
    ap.add_argument("--noul-margin", type=float, default=0.10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-logsoftmax-diff", type=float, default=0.05)
    ap.add_argument("--max-kl", type=float, default=0.01)
    ap.add_argument("--min-argmax-agreement", type=float, default=0.99)
    ap.add_argument("--min-permutation-agreement", type=float, default=0.99)
    ap.add_argument("--max-abstention-flip-rate", type=float, default=0.01)
    ap.add_argument("--expected-torch-version", type=str, default=PINNED_CUDA_TORCH_VERSION)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-2B")
    args = ap.parse_args(argv)

    leg_files: dict[str, Path] = {}
    for entry in args.leg:
        if "=" not in entry:
            raise SystemExit(f"--leg expects BACKEND=PATH, got {entry!r}")
        name, raw_path = entry.split("=", 1)
        leg_files[name.strip()] = Path(raw_path.strip())

    prompts = load_prompt_suite(args.prompts)
    budgets = ParityBudgets(
        max_abs_logsoftmax_diff=args.max_logsoftmax_diff,
        max_kl_nats=args.max_kl,
        min_argmax_agreement=args.min_argmax_agreement,
        min_permutation_agreement=args.min_permutation_agreement,
        max_abstention_flip_rate=args.max_abstention_flip_rate,
    )
    rc, report = run_benchmark(
        prompts=prompts,
        backends=args.backends,
        leg_files=leg_files,
        reference_name=args.reference,
        reference_file=args.reference_file,
        ledger_path=args.ledger,
        report_out=args.report_out,
        header_path=args.header,
        model_path=args.model,
        weight_digest=args.weight_digest,
        tokenizer_hash=args.tokenizer_hash,
        backbone_commit=args.backbone_commit,
        warmup=args.warmup,
        reps=args.reps,
        noul_margin=args.noul_margin,
        temperature=args.temperature,
        budgets=budgets,
        expected_torch_version=args.expected_torch_version,
        model_id=args.model_id,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
