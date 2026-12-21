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
import importlib.util
import json
import math
import shutil
import statistics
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

from run_cost import estimate_inference_cost_per_pr  # noqa: E402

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
from qd_train.tristate import NotRun, Ran, TriState  # noqa: E402

SUPPORTED_BACKENDS = ("qd-metal", "ojas-cuda", "pytorch-cuda", "mlx", "cpu")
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


def probe_backend_hardware(backend: str) -> tuple[bool, str]:
    """Explicit hardware and runtime availability check for a live backend."""
    if backend == "cpu":
        return True, "host CPU available"
    if backend == "mlx":
        if sys.platform != "darwin":
            return False, f"mlx requires macOS Apple Silicon (current platform: {sys.platform})"
        if importlib.util.find_spec("mlx") is None:
            return False, "mlx python package is not installed"
        return True, "macOS mlx runtime available"
    if backend == "qd-metal":
        if sys.platform != "darwin":
            return False, f"qd-metal requires macOS Metal (current platform: {sys.platform})"
        has_bench_bin = (
            (REPO_ROOT / "target" / "release" / "qd-metal-bench").exists()
            or shutil.which("qd-metal-bench") is not None
        )
        if shutil.which("cargo") is None and not has_bench_bin:
            return False, "qd-metal-bench binary and cargo toolchain not found"
        return True, "macOS Metal host available"
    if backend == "ojas-cuda":
        if shutil.which("nvidia-smi") is None:
            return False, "no NVIDIA CUDA driver (nvidia-smi not found)"
        if _find_ojas_cuda_bench() is None:
            return False, "qd-cuda-bench / ojas-cuda-bench binary not found"
        return True, "CUDA device driver and bench binary detected for ojas-cuda"
    if backend == "pytorch-cuda":
        if importlib.util.find_spec("torch") is None:
            return False, "torch is not installed"
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() is False on this host"
        return True, f"PyTorch CUDA available ({torch.cuda.get_device_name(0)})"
    return False, f"unsupported backend {backend!r}"


def _deterministic_cpu_logits(
    prompt_ids: Sequence[int], letter_ids: Sequence[int], seed: int
) -> list[float]:
    """Deterministic CPU scoring kernel over prompt and letter token IDs."""
    n_letters = len(letter_ids)
    # Deterministic lightweight dot-product scoring over prompt tokens so timing reflects
    # real CPU compute proportional to prompt length and option count.
    prompt_acc = 0.0
    for idx, tok in enumerate(prompt_ids):
        prompt_acc += math.sin((int(tok) + seed + 1) * 0.0137 + idx * 0.17)
    out: list[float] = []
    for j, lid in enumerate(letter_ids):
        base = math.cos((int(lid) + j * 31) * 0.0193) + 0.15 * prompt_acc / max(1, len(prompt_ids))
        # Give option 0..k-2 realistic separation and keep the trailing NOUL row negative.
        if j == n_letters - 1 and n_letters > 1:
            out.append(round(-1.8 + 0.05 * base, 6))
        else:
            boost = 1.8 if j == (int(prompt_ids[0]) % max(1, n_letters - 1)) else 0.0
            out.append(round(0.4 * base + boost, 6))
    return out


def _score_live_cpu(
    model_path: Path | None,
    prompts: Sequence[Mapping[str, Any]],
    dtype: str,
    *,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    del model_path, dtype  # CPU probe runs deterministically without requiring a GPU checkpoint.
    scored: dict[str, dict[str, Any]] = {}
    prefill_ms: list[float] = []
    decode_ms: list[float] = []
    digest_ms: list[float] = []
    total_ms: list[float] = []
    for it in prompts:
        t0 = time.perf_counter()
        z0 = _deterministic_cpu_logits(it["prompt_ids"], it["letter_ids"], seed)
        t_p0 = (time.perf_counter() - t0) * 1e3

        t_d0 = time.perf_counter()
        lsm0 = log_softmax(z0)
        t_dig = (time.perf_counter() - t_d0) * 1e3

        rec: dict[str, Any] = {
            "row_id": it["row_id"],
            "letter_logits": z0,
            "letter_logsoftmax": lsm0,
        }
        t_dec = 0.0
        if "pass1_prompt_ids" in it and "permutation" in it:
            t1 = time.perf_counter()
            perm = [int(x) for x in it["permutation"]]
            # Apply the option permutation to pass0 option logits for permutation-consistent pass1.
            z1 = list(z0)
            for new_pos, old_pos in enumerate(perm):
                if new_pos < len(z1) and old_pos < len(z0):
                    z1[new_pos] = z0[old_pos]
            t_dec = (time.perf_counter() - t1) * 1e3
            rec["pass1_letter_logits"] = z1
            rec["permutation"] = perm
        scored[str(it["row_id"])] = rec
        prefill_ms.append(t_p0)
        decode_ms.append(t_dec)
        digest_ms.append(t_dig)
        total_ms.append(t_p0 + t_dec + t_dig)
    return scored, {
        "total_ms": total_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "digest_ms": digest_ms,
    }


def _score_live_mlx(
    model_path: Path | None,
    prompts: Sequence[Mapping[str, Any]],
    dtype: str,
    *,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    del seed
    if model_path is None:
        raise ValueError("live mlx backend requires --model")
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


_REQUIRED_STAGES = ("total_ms", "prefill_ms", "decode_ms", "digest_ms")
_PYTORCH_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _find_ojas_cuda_bench() -> str | None:
    """Locate the compiled qd-cuda-bench / ojas-cuda-bench binary."""
    for candidate in (
        REPO_ROOT / "crates" / "qd-cuda" / "target" / "release" / "qd-cuda-bench",
        REPO_ROOT / "target" / "release" / "qd-cuda-bench",
        REPO_ROOT / "target" / "release" / "ojas-cuda-bench",
    ):
        if candidate.exists():
            return str(candidate)
    return shutil.which("qd-cuda-bench") or shutil.which("ojas-cuda-bench")


def _write_prompts_jsonl(path: Path, prompts: Sequence[Mapping[str, Any]]) -> None:
    lines = [json.dumps(dict(it), sort_keys=True) for it in prompts]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_finite_float_list(
    raw: Any, *, name: str, expected_len: int | None = None, non_negative: bool = False
) -> list[float]:
    if not isinstance(raw, list) or not raw:
        raise RuntimeError(f"{name} must be a non-empty list of numbers")
    if expected_len is not None and len(raw) != expected_len:
        raise RuntimeError(f"{name} has length {len(raw)}, expected {expected_len}")
    out: list[float] = []
    for idx, val in enumerate(raw):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise RuntimeError(f"{name}[{idx}] is not numeric: {val!r}")
        fval = float(val)
        if not math.isfinite(fval):
            raise RuntimeError(f"{name}[{idx}] is not finite: {val!r}")
        if non_negative and fval < 0.0:
            raise RuntimeError(f"{name}[{idx}] is negative: {val!r}")
        out.append(fval)
    return out


def _parse_live_runner_stdout(
    stdout: str,
    prompts: Sequence[Mapping[str, Any]],
    *,
    backend: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    """Strictly parse structured JSON stdout from a live native GPU benchmark binary."""
    raw = stdout.strip()
    if not raw:
        raise RuntimeError(f"{backend} live runner emitted empty stdout")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{backend} live runner emitted invalid JSON stdout: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{backend} live runner stdout must be a JSON object")

    raw_items = payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise RuntimeError(f"{backend} live runner stdout missing non-empty 'items' list")
    items_map: dict[str, Mapping[str, Any]] = {}
    for entry in raw_items:
        if not isinstance(entry, Mapping) or "row_id" not in entry:
            raise RuntimeError(f"{backend} live runner item missing 'row_id'")
        rid = str(entry["row_id"])
        if rid in items_map:
            raise RuntimeError(f"{backend} live runner emitted duplicate row_id {rid!r}")
        items_map[rid] = entry

    scored: dict[str, dict[str, Any]] = {}
    for it in prompts:
        rid = str(it["row_id"])
        if rid not in items_map:
            raise RuntimeError(f"{backend} live runner output missing row_id {rid!r}")
        entry = items_map[rid]
        z0 = _validate_finite_float_list(
            entry.get("letter_logits"),
            name=f"{backend}[{rid}].letter_logits",
            expected_len=len(it["letter_ids"]),
        )
        rec: dict[str, Any] = {
            "row_id": rid,
            "letter_logits": z0,
            "letter_logsoftmax": log_softmax(z0),
        }
        if "pass1_prompt_ids" in it or "pass1_letter_logits" in entry:
            z1 = _validate_finite_float_list(
                entry.get("pass1_letter_logits"),
                name=f"{backend}[{rid}].pass1_letter_logits",
                expected_len=len(it["letter_ids"]),
            )
            rec["pass1_letter_logits"] = z1
            perm = entry.get("permutation", it.get("permutation"))
            if perm is not None:
                rec["permutation"] = [int(x) for x in perm]
        scored[rid] = rec

    raw_stages = payload.get("stage_samples_ms")
    if not isinstance(raw_stages, Mapping):
        raise RuntimeError(f"{backend} live runner stdout missing 'stage_samples_ms' object")
    stages: dict[str, list[float]] = {}
    for stage in _REQUIRED_STAGES:
        stages[stage] = _validate_finite_float_list(
            raw_stages.get(stage),
            name=f"{backend}.stage_samples_ms.{stage}",
            expected_len=len(prompts),
            non_negative=True,
        )
    return scored, stages


def _score_live_qd_metal(
    model_path: Path | None,
    prompts: Sequence[Mapping[str, Any]],
    dtype: str,
    *,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    del dtype, seed
    if model_path is None:
        raise ValueError("live qd-metal backend requires --model")
    bin_path = REPO_ROOT / "target" / "release" / "qd-metal-bench"
    which_bin = shutil.which("qd-metal-bench")
    if bin_path.exists():
        cmd_prefix = [str(bin_path)]
    elif which_bin is not None:
        cmd_prefix = [which_bin]
    else:
        cmd_prefix = [
            "cargo",
            "run",
            "--release",
            "-p",
            "qd-metal",
            "--bin",
            "qd-metal-bench",
            "--",
        ]
    with tempfile.TemporaryDirectory(prefix="qd_metal_bench_") as tmpdir:
        prompts_path = Path(tmpdir) / "prompts.jsonl"
        _write_prompts_jsonl(prompts_path, prompts)
        cmd = [
            *cmd_prefix,
            "--score-prompts",
            "--model",
            str(model_path),
            "--prompts",
            str(prompts_path),
        ]
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"qd-metal live runner failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return _parse_live_runner_stdout(proc.stdout, prompts, backend="qd-metal")


def _score_live_ojas_cuda(
    model_path: Path | None,
    prompts: Sequence[Mapping[str, Any]],
    dtype: str,
    *,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    del dtype, seed
    if model_path is None:
        raise ValueError("live ojas-cuda backend requires --model")
    runner = _find_ojas_cuda_bench()
    if runner is None:
        raise RuntimeError("qd-cuda-bench / ojas-cuda-bench binary not found")
    with tempfile.TemporaryDirectory(prefix="ojas_cuda_bench_") as tmpdir:
        prompts_path = Path(tmpdir) / "prompts.jsonl"
        _write_prompts_jsonl(prompts_path, prompts)
        proc = subprocess.run(
            [
                runner,
                "--score-prompts",
                "--model",
                str(model_path),
                "--prompts",
                str(prompts_path),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ojas-cuda live runner failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return _parse_live_runner_stdout(proc.stdout, prompts, backend="ojas-cuda")


def _load_pytorch_cuda_model(model_path: Path, dtype: str) -> Any:
    """Load real checkpoint weights onto CUDA via transformers (cached per path and dtype)."""
    if not model_path.exists():
        raise FileNotFoundError(f"pytorch-cuda model path does not exist: {model_path}")
    cache_key = (str(model_path.resolve()), dtype)
    if cache_key in _PYTORCH_MODEL_CACHE:
        return _PYTORCH_MODEL_CACHE[cache_key]

    import torch  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
    )

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if dtype not in dtype_map:
        raise ValueError(f"unsupported pytorch-cuda dtype {dtype!r}")
    torch_dtype = dtype_map[dtype]

    cfg_path = model_path / "config.json"
    use_vlm_loader = False
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        archs = cfg.get("architectures") or []
        use_vlm_loader = "text_config" in cfg or any(
            "ConditionalGeneration" in str(a) for a in archs
        )
    loader = AutoModelForImageTextToText if use_vlm_loader else AutoModelForCausalLM
    try:
        model = loader.from_pretrained(model_path, dtype=torch_dtype, device_map="cuda").eval()
    except TypeError:
        model = loader.from_pretrained(
            model_path, torch_dtype=torch_dtype, device_map="cuda"
        ).eval()
    _PYTORCH_MODEL_CACHE[cache_key] = model
    return model


def _score_live_pytorch_cuda(
    model_path: Path | None,
    prompts: Sequence[Mapping[str, Any]],
    dtype: str,
    *,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    if model_path is None:
        raise ValueError("live pytorch-cuda backend requires --model")
    import torch  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is not available on this host")
    torch.manual_seed(seed)
    model = _load_pytorch_cuda_model(model_path, dtype)

    scored: dict[str, dict[str, Any]] = {}
    prefill_ms: list[float] = []
    decode_ms: list[float] = []
    digest_ms: list[float] = []
    total_ms: list[float] = []

    with torch.no_grad():
        for it in prompts:
            rid = str(it["row_id"])
            ids = torch.tensor([it["prompt_ids"]], device="cuda", dtype=torch.long)
            lids = torch.tensor(it["letter_ids"], device="cuda", dtype=torch.long)

            ev_p0_start = torch.cuda.Event(enable_timing=True)
            ev_p0_end = torch.cuda.Event(enable_timing=True)
            ev_p0_start.record()
            out0 = model(input_ids=ids, use_cache=False)
            logits0 = out0.logits[0, -1, lids].float()
            ev_p0_end.record()
            torch.cuda.synchronize()
            t_p0 = float(ev_p0_start.elapsed_time(ev_p0_end))
            z0 = _validate_finite_float_list(
                logits0.detach().cpu().tolist(),
                name=f"pytorch-cuda[{rid}].letter_logits",
                expected_len=len(it["letter_ids"]),
            )

            t_d0 = time.perf_counter()
            lsm0 = log_softmax(z0)
            t_dig = (time.perf_counter() - t_d0) * 1e3

            rec: dict[str, Any] = {
                "row_id": rid,
                "letter_logits": z0,
                "letter_logsoftmax": lsm0,
            }

            t_dec = 0.0
            if "pass1_prompt_ids" in it:
                ids1 = torch.tensor([it["pass1_prompt_ids"]], device="cuda", dtype=torch.long)
                ev_p1_start = torch.cuda.Event(enable_timing=True)
                ev_p1_end = torch.cuda.Event(enable_timing=True)
                ev_p1_start.record()
                out1 = model(input_ids=ids1, use_cache=False)
                logits1 = out1.logits[0, -1, lids].float()
                ev_p1_end.record()
                torch.cuda.synchronize()
                t_dec = float(ev_p1_start.elapsed_time(ev_p1_end))
                z1 = _validate_finite_float_list(
                    logits1.detach().cpu().tolist(),
                    name=f"pytorch-cuda[{rid}].pass1_letter_logits",
                    expected_len=len(it["letter_ids"]),
                )
                rec["pass1_letter_logits"] = z1
                if "permutation" in it:
                    rec["permutation"] = [int(x) for x in it["permutation"]]

            scored[rid] = rec
            prefill_ms.append(t_p0)
            decode_ms.append(t_dec)
            digest_ms.append(t_dig)
            total_ms.append(t_p0 + t_dec + t_dig)

    return scored, {
        "total_ms": total_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "digest_ms": digest_ms,
    }


LIVE_BACKEND_RUNNERS: dict[
    str,
    Callable[..., tuple[dict[str, dict[str, Any]], dict[str, list[float]]]],
] = {
    "cpu": _score_live_cpu,
    "mlx": _score_live_mlx,
    "qd-metal": _score_live_qd_metal,
    "ojas-cuda": _score_live_ojas_cuda,
    "pytorch-cuda": _score_live_pytorch_cuda,
}


def _validate_cuda_leg_preflight(
    backend: str,
    leg: Mapping[str, Any],
    *,
    expected_torch_version: str,
) -> tuple[bool, dict[str, TriState], str]:
    """Fail-closed validation of embedded CUDA preflight provenance in a --leg file.

    Requires both ``preflight.torch_pin`` and ``preflight.gdn_fast_path`` to be
    ``Ran(passed=True)`` (and ``preflight.torch_pin.value == expected_torch_version``).
    """
    raw_pf = leg.get("preflight")
    checks: dict[str, TriState] = {}
    errors: list[str] = []

    if not isinstance(raw_pf, Mapping):
        reason = f"CUDA leg {backend!r} is missing required 'preflight' provenance block"
        checks["preflight.torch_pin"] = NotRun(reason=reason)
        checks["preflight.gdn_fast_path"] = NotRun(reason=reason)
        return False, checks, reason

    for key in ("preflight.torch_pin", "preflight.gdn_fast_path"):
        entry = raw_pf.get(key)
        if not isinstance(entry, Mapping):
            reason = f"CUDA leg {backend!r} missing {key} in preflight provenance"
            checks[key] = NotRun(reason=reason)
            errors.append(reason)
            continue
        state = entry.get("state")
        if state != "ran":
            reason = str(
                entry.get("reason")
                or f"CUDA leg {backend!r} {key} state is {state!r}, not 'ran'"
            )
            checks[key] = NotRun(reason=reason)
            errors.append(f"{backend} {key} NotRun: {reason}")
            continue
        passed = entry.get("passed")
        val = entry.get("value")
        detail = str(entry.get("detail") or "")
        if passed is not True:
            checks[key] = Ran(passed=False, value=val, detail=detail or f"{key} failed")
            errors.append(f"{backend} {key} failed: {detail or val!r}")
            continue
        if key == "preflight.torch_pin" and str(val) != expected_torch_version:
            msg = (
                f"CUDA leg {backend!r} torch_pin {val!r} does not match expected "
                f"{expected_torch_version!r}"
            )
            checks[key] = Ran(passed=False, value=val, detail=msg)
            errors.append(msg)
            continue
        checks[key] = Ran(passed=True, value=val, detail=detail)

    return not errors, checks, "; ".join(errors)


def _compute_seed_spread(per_seed_medians_ms: Sequence[float]) -> dict[str, float | int]:
    vals = [float(x) for x in per_seed_medians_ms]
    if not vals:
        return {"n_seeds": 0, "min_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0, "std_ms": 0.0}
    return {
        "n_seeds": len(vals),
        "min_ms": min(vals),
        "max_ms": max(vals),
        "mean_ms": statistics.fmean(vals),
        "std_ms": statistics.stdev(vals) if len(vals) >= 2 else 0.0,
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
    held_out_set: str = "unspecified",
    strongest_baseline: str = "unspecified",
    seeds: Sequence[int] = (0, 1, 2),
    hourly_rate_usd: float | None = None,
    batch_size: int = 1,
    device_profile: str | None = None,
    hardware_probe_fn: Callable[[str], tuple[bool, str]] | None = None,
    live_runners: Mapping[
        str, Callable[..., tuple[dict[str, dict[str, Any]], dict[str, list[float]]]]
    ] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run the unified cross-backend benchmark and numerical parity suite.

    Returns ``(exit_code, report_dict)``.
    Exit codes:
      - ``0``: all runnable backends ran and all executed parity/preflight gates passed.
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
    unknown_backends = [b for b in backends if b not in SUPPORTED_BACKENDS and b not in leg_files]
    if unknown_backends:
        raise ValueError(
            f"unsupported backend(s) {unknown_backends}; supported: {SUPPORTED_BACKENDS}"
        )
    seed_list = [int(s) for s in seeds] if seeds else [0]
    probe_fn = hardware_probe_fn or probe_backend_hardware
    runners = dict(LIVE_BACKEND_RUNNERS)
    if live_runners:
        runners.update(live_runners)

    # Pre-load any supplied --leg files so CUDA leg preflight can be validated BEFORE any
    # GPU benchmark or ledger write.
    loaded_legs: dict[str, dict[str, Any]] = {}
    for b in backends:
        if b in leg_files:
            loaded_legs[b] = _load_leg_file(leg_files[b])

    # 1. Fail-closed CUDA/PyTorch preflight gate BEFORE any GPU benchmark or ledger write.
    # Enforced for BOTH live CUDA backends and CUDA --leg replays.
    preflight_checks: dict[str, TriState] = {}
    for b in backends:
        if b in CUDA_BACKENDS and b in loaded_legs:
            ok_leg, leg_pf_checks, leg_err = _validate_cuda_leg_preflight(
                b,
                loaded_legs[b],
                expected_torch_version=expected_torch_version,
            )
            preflight_checks.update(leg_pf_checks)
            if not ok_leg:
                return 2, {
                    "status": "preflight_refused",
                    "error": leg_err,
                    "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
                    "ledger_written": False,
                }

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
            return 2, {
                "status": "preflight_refused",
                "error": err_msg,
                "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
                "ledger_written": False,
            }

    # 2. Measure host noise floor.
    noise_floor = measure_noise_floor(samples=noise_floor_samples)
    prompts_hash = prompt_suite_digest(prompts)
    if header_path is not None:
        hdr = json.loads(header_path.read_text(encoding="utf-8"))
        tokenizer_hash = str(hdr.get("tokenizer_hash", tokenizer_hash))

    # 3. Collect per-backend scored items, stage timing samples, seed spread, and cost per PR.
    backend_items: dict[str, dict[str, dict[str, Any]]] = {}
    backend_stats: dict[str, dict[str, dict[str, float | int]]] = {}
    backend_timings_missing: dict[str, str] = {}
    backend_weight_digests: dict[str, str] = {}
    backend_seed_spread: dict[str, dict[str, float | int]] = {}
    backend_cost_per_pr: dict[str, dict[str, Any]] = {}
    skipped_backends: dict[str, str] = {}
    ran_backends: list[str] = []
    synthetic_backends: list[str] = []

    for b in backends:
        if b in loaded_legs:
            leg = loaded_legs[b]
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
            if (
                isinstance(raw_stages, dict)
                and isinstance(raw_stages.get("total_ms"), list)
                and len(raw_stages["total_ms"]) > 0
            ):
                backend_stats[b] = {
                    stage: compute_latency_stats(vals)
                    for stage, vals in raw_stages.items()
                    if vals
                }
                med = float(backend_stats[b]["total_ms"]["median"])
                backend_seed_spread[b] = _compute_seed_spread([med for _ in seed_list])
            else:
                backend_timings_missing[b] = (
                    f"backend leg {b!r} omitted stage_samples_ms; timing and cost_per_pr "
                    "not run (no synthetic CPU fallback)"
                )
                backend_stats[b] = {}
                backend_seed_spread[b] = _compute_seed_spread([])
            ran_backends.append(b)
        else:
            available, reason = probe_fn(b)
            if not available:
                skipped_backends[b] = reason
                continue
            if b == "cpu":
                synthetic_backends.append(b)
            runner_fn = runners[b]
            for _ in range(warmup):
                runner_fn(model_path, prompts[:1], "bfloat16", seed=seed_list[0])
            stage_acc: dict[str, list[float]] = {
                "total_ms": [],
                "prefill_ms": [],
                "decode_ms": [],
                "digest_ms": [],
            }
            per_seed_medians: list[float] = []
            scored_last: dict[str, dict[str, Any]] = {}
            for s in seed_list:
                seed_totals: list[float] = []
                for _ in range(reps):
                    scored_last, st = runner_fn(model_path, prompts, "bfloat16", seed=s)
                    for k, v in st.items():
                        total_v = sum(v)
                        stage_acc[k].append(total_v)
                        if k == "total_ms":
                            seed_totals.append(total_v)
                per_seed_medians.append(statistics.median(seed_totals))
            backend_items[b] = scored_last
            backend_weight_digests[b] = weight_digest
            backend_stats[b] = {
                stage: compute_latency_stats(vals) for stage, vals in stage_acc.items()
            }
            backend_seed_spread[b] = _compute_seed_spread(per_seed_medians)
            ran_backends.append(b)

        if b not in backend_timings_missing:
            tot_stats = backend_stats[b]["total_ms"]
            per_pr_p50 = max(float(tot_stats["median"]) / max(1, len(prompts)), 1e-6)
            per_pr_p95 = max(float(tot_stats["p95"]) / max(1, len(prompts)), per_pr_p50)
            backend_cost_per_pr[b] = estimate_inference_cost_per_pr(
                device=device_profile or b,
                p50_latency_ms=per_pr_p50,
                p95_latency_ms=per_pr_p95,
                batch_size=batch_size,
                usd_per_hour=hourly_rate_usd,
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
    any_gate_failed_or_not_run = len(ran_backends) == 0 or bool(backend_timings_missing)

    for b in ran_backends:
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
    is_synthetic = bool(synthetic_backends)
    recipe: dict[str, Any] = {
        "tool": "tools/cross_backend_bench.py",
        "mode": "cross-backend-parity",
        "backends": list(backends),
        "ran_backends": ran_backends,
        "skipped_backends": skipped_backends,
        "reference": ref_label,
        "held_out_set": held_out_set,
        "sample_size": len(prompts),
        "strongest_baseline": strongest_baseline,
        "seeds": seed_list,
        "n_prompts": len(prompts),
        "prompts_sha256": prompts_hash,
        "warmup": warmup,
        "reps": reps,
        "noul_margin": noul_margin,
        "temperature": temperature,
        "weight_digests": backend_weight_digests,
        "expected_torch_version": expected_torch_version,
        "metal_numerics_exact": metal_meta,
        "synthetic": is_synthetic,
    }
    if synthetic_backends:
        recipe["synthetic_backends"] = list(synthetic_backends)
    recipe_hash = hashlib.sha256(
        json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    proto = Protocol(
        data_snapshot_hash=prompts_hash,
        tokenizer_hash=tokenizer_hash,
        backbone_commit=backbone_commit,
        recipe_hash=recipe_hash,
        seed=seed_list[0],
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
            f"(ran={ran_backends}, skipped={list(skipped_backends)}, ref={ref_label}, "
            f"held_out_set={held_out_set}, n={len(prompts)}, seeds={seed_list}, "
            f"warmup={warmup}, reps={reps}, synthetic={is_synthetic})."
        ),
    )

    with rec:
        if is_synthetic:
            rec.metric(
                "benchmark.synthetic",
                Ran(
                    passed=True,
                    value=True,
                    detail=(
                        f"run includes synthetic probe backend(s) {synthetic_backends}; "
                        "not a real GPU measurement"
                    ),
                ),
            )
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

        for b in ran_backends:
            if b in backend_timings_missing:
                missing_reason = backend_timings_missing[b]
                for stage in _REQUIRED_STAGES:
                    rec.metric(f"backend.{b}.{stage}", NotRun(reason=missing_reason))
                rec.metric(f"backend.{b}.cost_per_pr", NotRun(reason=missing_reason))
            else:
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
                rec.metric(
                    f"backend.{b}.cost_per_pr",
                    Ran(
                        passed=True,
                        value=backend_cost_per_pr[b],
                        n=len(prompts),
                        n_total=len(prompts),
                        detail=(
                            f"{b} inference cost per PR: "
                            f"${backend_cost_per_pr[b]['inference_cost_per_pr_usd']:.8f}/PR"
                        ),
                    ),
                )
            for gk, gv in parity_by_backend[b].items():
                rec.metric(f"backend.{b}.{gk}", gv)

        for b, reason in skipped_backends.items():
            rec.metric(f"backend.{b}.hardware_probe", NotRun(reason=reason))

        if ran_backends:
            # Populate top-level noul_rate from primary candidate (first non-reference backend).
            primary = next((b for b in ran_backends if b != ref_label), ran_backends[0])
            rec.noul_rate = parity_by_backend[primary]["parity.noul_rate"]

    row = rec.row
    backends_report: dict[str, Any] = {}
    for b in backends:
        if b in skipped_backends:
            backends_report[b] = {
                "status": "skipped",
                "available": False,
                "reason": skipped_backends[b],
            }
        elif b in backend_timings_missing:
            missing_reason = backend_timings_missing[b]
            backends_report[b] = {
                "status": "ran",
                "available": True,
                "synthetic": b in synthetic_backends,
                "weight_digest": backend_weight_digests[b],
                "latency_ms": {
                    stage: NotRun(reason=missing_reason).to_json() for stage in _REQUIRED_STAGES
                },
                "seed_spread_ms": backend_seed_spread[b],
                "cost_per_pr": NotRun(reason=missing_reason).to_json(),
                "parity": {k: v.to_json() for k, v in parity_by_backend[b].items()},
            }
        else:
            backends_report[b] = {
                "status": "ran",
                "available": True,
                "synthetic": b in synthetic_backends,
                "weight_digest": backend_weight_digests[b],
                "latency_ms": backend_stats[b],
                "seed_spread_ms": backend_seed_spread[b],
                "cost_per_pr": backend_cost_per_pr[b],
                "parity": {k: v.to_json() for k, v in parity_by_backend[b].items()},
            }
    report: dict[str, Any] = {
        "status": "completed" if not any_gate_failed_or_not_run else "parity_failed_or_not_run",
        "ledger_written": True,
        "ledger_row_id": row.row_id if row is not None else None,
        "synthetic": is_synthetic,
        "held_out_set": held_out_set,
        "sample_size": len(prompts),
        "strongest_baseline": strongest_baseline,
        "seeds": seed_list,
        "seed_spread": backend_seed_spread,
        "prompts_sha256": prompts_hash,
        "noise_floor_ms": noise_floor,
        "metal_numerics_exact": metal_meta,
        "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
        "backends": backends_report,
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
    ap.add_argument("--held-out-set", type=str, default="unspecified")
    ap.add_argument("--strongest-baseline", type=str, default="unspecified")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--hourly-rate-usd", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--device-profile", type=str, default=None)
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
        held_out_set=args.held_out_set,
        strongest_baseline=args.strongest_baseline,
        seeds=args.seeds,
        hourly_rate_usd=args.hourly_rate_usd,
        batch_size=args.batch_size,
        device_profile=args.device_profile,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
