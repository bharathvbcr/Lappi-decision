"""Unified cross-backend benchmark and numerical parity runner.

Scores identical deterministic typed-decision prompts across ``qd-metal``, ``ojas-cuda``,
``pytorch-cuda``, and ``mlx`` (or pre-recorded backend leg files for offline/CI parity checks),
computes latency dispersion (min, median, p95, IQR, 95% bootstrap CI) plus a measured host
noise floor, enforces the CUDA/PyTorch preflight gate (pinned ``torch`` + GDN fast-path
dispatch via ``stack/verify_fast_path.py``) on both live and ``--leg`` CUDA runs, evaluates
numerical/calibration/abstention parity gates against a reference leg, and appends one
backward-compatible ledger row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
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
    validate_cuda_leg_preflight,
)
from qd_train.ledger import Environment, Ledger, Protocol, RunRecorder  # noqa: E402
from qd_train.tristate import NotRun, Ran, TriState  # noqa: E402

SUPPORTED_BACKENDS = ("qd-metal", "ojas-cuda", "pytorch-cuda", "mlx")
CUDA_BACKENDS = ("ojas-cuda", "pytorch-cuda")
STAGE_NAMES = ("total_ms", "prefill_ms", "decode_ms", "digest_ms")


def _load_leg_file(path: Path) -> dict[str, Any]:
    """Load a pre-recorded backend leg JSON/JSONL file.

    Supports either:
    - a single JSON object with ``backend``, ``weight_digest``, ``items`` (list of per-item
      scoring records), optional ``preflight``, and optional ``stage_samples_ms``
      (``total_ms``, ``prefill_ms``, ``decode_ms``, ``digest_ms``), OR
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


def _align_items_to_prompts(
    backend: str,
    prompts: Sequence[Mapping[str, Any]],
    items_map: Mapping[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    missing = [it["row_id"] for it in prompts if str(it["row_id"]) not in items_map]
    if missing:
        raise ValueError(
            f"backend {backend!r} is missing {len(missing)} prompt(s), e.g. {missing[:3]}"
        )
    return {str(it["row_id"]): items_map[str(it["row_id"])] for it in prompts}


def _discover_cli_binary(explicit: Path | None, candidates: Sequence[str]) -> Path | None:
    """Resolve an explicit or auto-discovered scoring CLI executable."""
    if explicit is not None:
        return explicit
    search_dirs = (
        REPO_ROOT / "target" / "release",
        REPO_ROOT / "target" / "debug",
        REPO_ROOT.parent / "ojas-cuda" / "target" / "release",
        REPO_ROOT.parent / "ojas-cuda" / "target" / "debug",
    )
    for name in candidates:
        for d in search_dirs:
            cand = d / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
        found = shutil.which(name)
        if found is not None:
            return Path(found)
    return None


def _score_live_cli_backend(
    backend: str,
    cli_bin: Path,
    prompts: Sequence[Mapping[str, Any]],
    *,
    model_path: Path | None,
    warmup: int,
    reps: int,
    fallback_weight_digest: str,
    subprocess_run: Callable[..., Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]], str]:
    """Invoke a JSONL scoring CLI (``qd-metal-score`` or ``ojas-cuda-score`` / ``qd-cuda-score``).

    Writes the fixed prompt suite to a temporary JSONL file, runs the CLI with
    ``--prompts``, ``--warmup``, ``--reps`` (and ``--snapshot`` when ``model_path`` is set),
    and parses its JSON leg output containing ``items`` and real ``stage_samples_ms``.
    """
    runner = subprocess.run if subprocess_run is None else subprocess_run
    with tempfile.TemporaryDirectory(prefix=f"qd_bench_{backend}_") as tmpdir:
        tmp = Path(tmpdir)
        prompts_path = tmp / "prompts.jsonl"
        prompts_path.write_text(
            "\n".join(json.dumps(dict(p), sort_keys=True) for p in prompts) + "\n",
            encoding="utf-8",
        )
        cmd = [
            str(cli_bin),
            "--prompts",
            str(prompts_path),
            "--warmup",
            str(warmup),
            "--reps",
            str(reps),
        ]
        if model_path is not None:
            cmd.extend(["--snapshot", str(model_path)])
        proc = runner(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            raise RuntimeError(
                f"{backend} scoring CLI {cli_bin} failed (exit {proc.returncode}): {stderr}"
            )
        stdout = (proc.stdout or "").strip()
        if not stdout:
            raise RuntimeError(f"{backend} scoring CLI {cli_bin} produced empty stdout")
        payload = json.loads(stdout)
        if not isinstance(payload, dict) or "items" not in payload:
            raise RuntimeError(f"{backend} scoring CLI {cli_bin} output must be a leg JSON object")

    items_map = _items_by_row_id(payload["items"])
    scored = _align_items_to_prompts(backend, prompts, items_map)
    raw_stages = payload.get("stage_samples_ms")
    if not isinstance(raw_stages, Mapping) or not raw_stages.get("total_ms"):
        raise RuntimeError(
            f"{backend} scoring CLI {cli_bin} omitted required stage_samples_ms.total_ms"
        )
    stages: dict[str, list[float]] = {
        stage: [float(x) for x in raw_stages.get(stage, [])]
        for stage in STAGE_NAMES
        if raw_stages.get(stage)
    }
    weight_digest = str(payload.get("weight_digest") or fallback_weight_digest)
    return scored, stages, weight_digest


def _score_live_pytorch_cuda(
    model_source: Path | str,
    prompts: Sequence[Mapping[str, Any]],
    *,
    dtype: str = "bfloat16",
    warmup: int = DEFAULT_BENCH_WARMUP,
    reps: int = DEFAULT_BENCH_REPS,
    torch_module: Any | None = None,
    transformers_module: Any | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    """Score prompts live on PyTorch CUDA with ``logits_to_keep=1`` and explicit CUDA sync.

    Mirrors ``tools/teacher_torch_score.py:L117-L143``: loads ``AutoModelForImageTextToText``
    on ``cuda``, runs pass 0 and optional pass 1 with ``logits_to_keep=1``, synchronizes via
    ``torch.cuda.synchronize()``, and records per-stage latency samples across ``reps``.
    """
    if torch_module is None:
        import torch as torch_module  # type: ignore[import-not-found]
    if transformers_module is None:
        import transformers as transformers_module  # type: ignore[import-not-found]

    if not torch_module.cuda.is_available():
        raise RuntimeError("pytorch-cuda backend requested, but torch.cuda.is_available() is False")

    dtype_map = {
        "bfloat16": torch_module.bfloat16,
        "bf16": torch_module.bfloat16,
        "float32": torch_module.float32,
        "fp32": torch_module.float32,
        "float16": torch_module.float16,
        "fp16": torch_module.float16,
    }
    if dtype not in dtype_map:
        raise ValueError(f"unsupported pytorch-cuda dtype {dtype!r}")
    torch_dtype = dtype_map[dtype]

    model = transformers_module.AutoModelForImageTextToText.from_pretrained(
        model_source, dtype=torch_dtype, device_map="cuda"
    ).eval()

    def _score_one(ids: Sequence[int], letter_ids: Sequence[int]) -> tuple[list[float], float]:
        torch_module.cuda.synchronize()
        t0 = time.perf_counter()
        with torch_module.no_grad():
            x = torch_module.as_tensor([list(ids)], device="cuda")
            logits = model(input_ids=x, logits_to_keep=1).logits
            lids_t = torch_module.as_tensor(list(letter_ids), device="cuda")
            z = logits[0, -1, lids_t].float()
            torch_module.cuda.synchronize()
            vals = [float(v) for v in z.tolist()]
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return vals, elapsed_ms

    for _ in range(warmup):
        first = prompts[0]
        _score_one(first["prompt_ids"], first["letter_ids"])
        if "pass1_prompt_ids" in first and "permutation" in first:
            _score_one(first["pass1_prompt_ids"], first["letter_ids"])

    stage_acc: dict[str, list[float]] = {k: [] for k in STAGE_NAMES}
    scored_last: dict[str, dict[str, Any]] = {}
    for _ in range(reps):
        round_scored: dict[str, dict[str, Any]] = {}
        round_prefill = 0.0
        round_decode = 0.0
        for it in prompts:
            z0, t_p0 = _score_one(it["prompt_ids"], it["letter_ids"])
            rec: dict[str, Any] = {
                "row_id": it["row_id"],
                "letter_logits": z0,
                "letter_logsoftmax": log_softmax(z0),
            }
            t_dec = 0.0
            if "pass1_prompt_ids" in it and "permutation" in it:
                z1, t_dec = _score_one(it["pass1_prompt_ids"], it["letter_ids"])
                rec["pass1_letter_logits"] = z1
                rec["permutation"] = it["permutation"]
            round_scored[str(it["row_id"])] = rec
            round_prefill += t_p0
            round_decode += t_dec
        stage_acc["prefill_ms"].append(round_prefill)
        stage_acc["decode_ms"].append(round_decode)
        stage_acc["total_ms"].append(round_prefill + round_decode)
        stage_acc["digest_ms"].append(0.0)
        scored_last = round_scored

    return scored_last, stage_acc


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
    dtype: str = "bfloat16",
    parity_only: bool = False,
    qd_metal_bin: Path | None = None,
    ojas_cuda_bin: Path | None = None,
    torch_version_fn: Callable[[], str | None] | None = None,
    verify_fast_path_fn: Callable[..., TriState] | None = None,
    subprocess_run: Callable[..., Any] | None = None,
    torch_module: Any | None = None,
    transformers_module: Any | None = None,
    noise_floor_samples: int = 50,
) -> tuple[int, dict[str, Any]]:
    """Run the unified cross-backend benchmark and numerical parity suite.

    Returns ``(exit_code, report_dict)``.
    Exit codes:
      - ``0``: all backends ran and all executed parity/preflight gates passed.
      - ``1``: a parity or calibration/abstention gate failed or remained ``NotRun``.
      - ``2``: preflight refused (e.g. unpinned torch, missing GDN fast-path, missing CUDA
               leg provenance, missing live scoring CLI) OR timing absent for a throughput
               ledger emission; NO ledger row is written.
    """
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if not backends:
        raise ValueError("at least one backend must be specified")

    # 1. Fail-closed CUDA/PyTorch preflight gate (live AND --leg provenance) BEFORE any GPU
    #    work or ledger write.
    preflight_checks: dict[str, TriState] = {}
    preflight_errors: list[str] = []

    needs_live_cuda_preflight = any(b in CUDA_BACKENDS and b not in leg_files for b in backends)
    if needs_live_cuda_preflight:
        ok, pf_checks, err_msg = cuda_preflight_gate(
            model_id=model_id,
            expected_torch_version=expected_torch_version,
            torch_version_fn=torch_version_fn,
            verify_fast_path_fn=verify_fast_path_fn,
        )
        preflight_checks.update(pf_checks)
        if not ok:
            preflight_errors.append(err_msg)

    # Pre-load leg files once so CUDA leg provenance is validated fail-closed before any run.
    loaded_legs: dict[str, dict[str, Any]] = {}
    for b in backends:
        if b in leg_files:
            loaded_legs[b] = _load_leg_file(leg_files[b])
            if b in CUDA_BACKENDS:
                ok_leg, leg_pf, leg_err = validate_cuda_leg_preflight(
                    b,
                    loaded_legs[b],
                    expected_torch_version=expected_torch_version,
                )
                for pk, pv in leg_pf.items():
                    short = pk.removeprefix("preflight.")
                    preflight_checks[f"preflight.{b}.{short}"] = pv
                    preflight_checks.setdefault(pk, pv)
                if not ok_leg:
                    preflight_errors.append(leg_err)

    loaded_ref_leg: dict[str, Any] | None = None
    if reference_file is not None:
        loaded_ref_leg = _load_leg_file(reference_file)
        if reference_name in CUDA_BACKENDS:
            ok_ref, ref_pf, ref_err = validate_cuda_leg_preflight(
                reference_name,
                loaded_ref_leg,
                expected_torch_version=expected_torch_version,
            )
            for pk, pv in ref_pf.items():
                short = pk.removeprefix("preflight.")
                preflight_checks[f"preflight.{reference_name}.{short}"] = pv
                preflight_checks.setdefault(pk, pv)
            if not ok_ref:
                preflight_errors.append(ref_err)

    if preflight_errors:
        return 2, {
            "status": "preflight_refused",
            "error": "; ".join(preflight_errors),
            "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
            "ledger_written": False,
        }

    # Check live CLI binaries before running any backend or writing a ledger row.
    resolved_cli_bins: dict[str, Path] = {}
    for b in backends:
        if b in leg_files:
            continue
        if b == "qd-metal":
            cand = _discover_cli_binary(qd_metal_bin, ("qd-metal-score",))
            if cand is None or (
                subprocess_run is None and not (cand.is_file() and os.access(cand, os.X_OK))
            ):
                reason = (
                    "qd-metal scoring CLI not found or not executable "
                    "(pass --qd-metal-bin or build "
                    "`cargo build --release -p qd-metal --bin qd-metal-score`)"
                )
                preflight_checks["preflight.qd_metal_cli"] = NotRun(reason=reason)
                return 2, {
                    "status": "preflight_refused",
                    "error": reason,
                    "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
                    "ledger_written": False,
                }
            preflight_checks["preflight.qd_metal_cli"] = Ran(
                passed=True,
                value=str(cand),
                detail="qd-metal scoring CLI resolved",
            )
            resolved_cli_bins[b] = cand
        elif b == "ojas-cuda":
            cand = _discover_cli_binary(ojas_cuda_bin, ("qd-cuda-score", "ojas-cuda-score"))
            if cand is None or (
                subprocess_run is None and not (cand.is_file() and os.access(cand, os.X_OK))
            ):
                reason = (
                    "ojas-cuda scoring CLI not found or not executable "
                    "(pass --ojas-cuda-bin or build qd-cuda-score / ojas-cuda-score)"
                )
                preflight_checks["preflight.ojas_cuda_cli"] = NotRun(reason=reason)
                return 2, {
                    "status": "preflight_refused",
                    "error": reason,
                    "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
                    "ledger_written": False,
                }
            preflight_checks["preflight.ojas_cuda_cli"] = Ran(
                passed=True,
                value=str(cand),
                detail="ojas-cuda scoring CLI resolved",
            )
            resolved_cli_bins[b] = cand

    # 2. Measure host noise floor.
    noise_floor = measure_noise_floor(samples=noise_floor_samples)
    prompts_hash = prompt_suite_digest(prompts)
    if header_path is not None:
        hdr = json.loads(header_path.read_text(encoding="utf-8"))
        tokenizer_hash = str(hdr.get("tokenizer_hash", tokenizer_hash))

    # 3. Collect per-backend scored items and real stage timing samples (never synthetic).
    backend_items: dict[str, dict[str, dict[str, Any]]] = {}
    backend_stats: dict[str, dict[str, dict[str, float | int]]] = {}
    backend_latency_states: dict[str, dict[str, TriState]] = {}
    backend_timing_source: dict[str, str] = {}
    backend_weight_digests: dict[str, str] = {}

    for b in backends:
        if b in leg_files:
            leg = loaded_legs[b]
            items_map = _items_by_row_id(leg["items"])
            backend_items[b] = _align_items_to_prompts(b, prompts, items_map)
            backend_weight_digests[b] = str(leg.get("weight_digest") or weight_digest)
            raw_stages = leg.get("stage_samples_ms")
            if isinstance(raw_stages, Mapping) and raw_stages.get("total_ms"):
                backend_timing_source[b] = "recorded"
                stats_map = {
                    stage: compute_latency_stats(vals)
                    for stage, vals in raw_stages.items()
                    if vals
                }
                backend_stats[b] = stats_map
                backend_latency_states[b] = {
                    stage: Ran(
                        passed=True,
                        value=stats,
                        n=int(stats["n"]),
                        n_total=int(stats["n"]),
                        detail=(
                            f"{b} {stage}: min/median/p95/iqr/ci95 over {stats['n']} reps "
                            f"(timing_source=recorded)"
                        ),
                    )
                    for stage, stats in stats_map.items()
                }
            else:
                backend_timing_source[b] = "absent"
                backend_stats[b] = {}
                absent_reason = (
                    f"backend {b!r} leg omitted stage_samples_ms; timing_source=absent "
                    "(synthetic host CPU replay timing is disabled)"
                )
                backend_latency_states[b] = {
                    stage: NotRun(reason=absent_reason) for stage in STAGE_NAMES
                }
        elif b in ("qd-metal", "ojas-cuda"):
            scored, stage_acc, cli_digest = _score_live_cli_backend(
                b,
                resolved_cli_bins[b],
                prompts,
                model_path=model_path,
                warmup=warmup,
                reps=reps,
                fallback_weight_digest=weight_digest,
                subprocess_run=subprocess_run,
            )
            backend_items[b] = scored
            backend_weight_digests[b] = cli_digest
            backend_timing_source[b] = "live"
            stats_map = {
                stage: compute_latency_stats(vals) for stage, vals in stage_acc.items() if vals
            }
            backend_stats[b] = stats_map
            backend_latency_states[b] = {
                stage: Ran(
                    passed=True,
                    value=stats,
                    n=int(stats["n"]),
                    n_total=int(stats["n"]),
                    detail=(
                        f"{b} {stage}: min/median/p95/iqr/ci95 over {stats['n']} reps "
                        f"(warmup={warmup}, timing_source=live)"
                    ),
                )
                for stage, stats in stats_map.items()
            }
        elif b == "pytorch-cuda":
            model_source: Path | str = model_path if model_path is not None else model_id
            scored, stage_acc = _score_live_pytorch_cuda(
                model_source,
                prompts,
                dtype=dtype,
                warmup=warmup,
                reps=reps,
                torch_module=torch_module,
                transformers_module=transformers_module,
            )
            backend_items[b] = scored
            backend_weight_digests[b] = weight_digest
            backend_timing_source[b] = "live"
            stats_map = {
                stage: compute_latency_stats(vals) for stage, vals in stage_acc.items() if vals
            }
            backend_stats[b] = stats_map
            backend_latency_states[b] = {
                stage: Ran(
                    passed=True,
                    value=stats,
                    n=int(stats["n"]),
                    n_total=int(stats["n"]),
                    detail=(
                        f"{b} {stage}: min/median/p95/iqr/ci95 over {stats['n']} reps "
                        f"(warmup={warmup}, timing_source=live)"
                    ),
                )
                for stage, stats in stats_map.items()
            }
        elif b == "mlx":
            if model_path is None:
                raise ValueError("live mlx backend requires --model")
            for _ in range(warmup):
                _score_live_mlx(model_path, prompts[:1], dtype)
            stage_acc_mlx: dict[str, list[float]] = {k: [] for k in STAGE_NAMES}
            scored_last: dict[str, dict[str, Any]] = {}
            for _ in range(reps):
                scored_last, st = _score_live_mlx(model_path, prompts, dtype)
                for k, v in st.items():
                    stage_acc_mlx[k].append(sum(v))
            backend_items[b] = scored_last
            backend_weight_digests[b] = weight_digest
            backend_timing_source[b] = "live"
            stats_map = {
                stage: compute_latency_stats(vals)
                for stage, vals in stage_acc_mlx.items()
                if vals
            }
            backend_stats[b] = stats_map
            backend_latency_states[b] = {
                stage: Ran(
                    passed=True,
                    value=stats,
                    n=int(stats["n"]),
                    n_total=int(stats["n"]),
                    detail=(
                        f"{b} {stage}: min/median/p95/iqr/ci95 over {stats['n']} reps "
                        f"(warmup={warmup}, timing_source=live)"
                    ),
                )
                for stage, stats in stats_map.items()
            }
        else:
            raise ValueError(
                f"unsupported backend {b!r}; expected one of {', '.join(SUPPORTED_BACKENDS)}"
            )

    # 4. Resolve reference leg.
    ref_items: dict[str, dict[str, Any]] | None = None
    ref_label = reference_name
    if reference_file is not None and loaded_ref_leg is not None:
        ref_items = _items_by_row_id(loaded_ref_leg["items"])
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

    def _report_latency_block(backend_name: str) -> dict[str, Any]:
        if backend_timing_source[backend_name] == "absent":
            return {
                stage: state.to_json()
                for stage, state in backend_latency_states[backend_name].items()
            }
        return backend_stats[backend_name]

    # 5b. Fail closed on throughput ledger emission when any backend lacks real stage timings.
    absent_timing_backends = [b for b in backends if backend_timing_source[b] == "absent"]
    if absent_timing_backends and not parity_only:
        err_msg = (
            "refusing to emit a throughput ledger row because stage_samples_ms is absent for "
            f"backend(s) {absent_timing_backends}; pass --parity-only to record a parity-only "
            "eval row with NotRun latency metrics"
        )
        refused_report: dict[str, Any] = {
            "status": "timing_absent_refused",
            "error": err_msg,
            "ledger_written": False,
            "ledger_row_id": None,
            "prompts_sha256": prompts_hash,
            "noise_floor_ms": noise_floor,
            "metal_numerics_exact": metal_meta,
            "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
            "backends": {
                b: {
                    "weight_digest": backend_weight_digests[b],
                    "timing_source": backend_timing_source[b],
                    "latency_ms": _report_latency_block(b),
                    "parity": {k: v.to_json() for k, v in parity_by_backend[b].items()},
                }
                for b in backends
            },
        }
        if report_out is not None:
            report_out.parent.mkdir(parents=True, exist_ok=True)
            report_out.write_text(
                json.dumps(refused_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        return 2, refused_report

    # 6. Write unified backward-compatible ledger row.
    run_kind = "eval" if parity_only else "throughput"
    recipe = {
        "tool": "tools/cross_backend_bench.py",
        "mode": "cross-backend-parity",
        "parity_only": parity_only,
        "backends": list(backends),
        "reference": ref_label,
        "n_prompts": len(prompts),
        "prompts_sha256": prompts_hash,
        "warmup": warmup,
        "reps": reps,
        "noul_margin": noul_margin,
        "temperature": temperature,
        "weight_digests": backend_weight_digests,
        "timing_sources": backend_timing_source,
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
        run_kind=run_kind,
        repo=REPO_ROOT,
        env=Environment.detect(device=device_label),
        wall_clock_s=None,
        cost=None,
        quick=True,
        quick_reason=(
            "unified cross-backend parity-only evaluation (no throughput timings); "
            "fixed deterministic prompt suite"
            if parity_only
            else (
                "unified cross-backend latency and numerical parity benchmark; "
                "fixed deterministic prompt suite"
            )
        ),
        recipe=recipe,
        notes=(
            f"Unified cross-backend bench across {list(backends)} "
            f"(ref={ref_label}, n={len(prompts)}, warmup={warmup}, reps={reps}, "
            f"parity_only={parity_only})."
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
            rec.metric(
                f"backend.{b}.timing_source",
                Ran(
                    passed=backend_timing_source[b] != "absent",
                    value=backend_timing_source[b],
                    detail=f"{b} latency timing provenance ({backend_timing_source[b]})",
                ),
            )
            for stage, state in backend_latency_states[b].items():
                rec.metric(f"backend.{b}.{stage}", state)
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
        "run_kind": run_kind,
        "prompts_sha256": prompts_hash,
        "noise_floor_ms": noise_floor,
        "metal_numerics_exact": metal_meta,
        "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
        "backends": {
            b: {
                "weight_digest": backend_weight_digests[b],
                "timing_source": backend_timing_source[b],
                "latency_ms": _report_latency_block(b),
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
    ap.add_argument(
        "--model", type=Path, default=None, help="local model snapshot directory (for live scoring)"
    )
    ap.add_argument(
        "--qd-metal-bin",
        type=Path,
        default=None,
        help="path to qd-metal-score CLI executable for live qd-metal runs",
    )
    ap.add_argument(
        "--ojas-cuda-bin",
        type=Path,
        default=None,
        help="path to qd-cuda-score / ojas-cuda-score CLI executable for live ojas-cuda runs",
    )
    ap.add_argument("--dtype", type=str, default="bfloat16", help="live scoring dtype")
    ap.add_argument(
        "--parity-only",
        action="store_true",
        help="emit an eval ledger row even when legs omit stage_samples_ms (never throughput)",
    )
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
        dtype=args.dtype,
        parity_only=args.parity_only,
        qd_metal_bin=args.qd_metal_bin,
        ojas_cuda_bin=args.ojas_cuda_bin,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
