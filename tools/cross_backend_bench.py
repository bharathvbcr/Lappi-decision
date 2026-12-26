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
import importlib.util
import json
import math
import os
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

from run_cost import (  # noqa: E402
    STATIC_DEVICE_HOURLY_RATES_USD,
    estimate_inference_cost_per_pr,
)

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

SUPPORTED_BACKENDS = ("qd-metal", "ojas-cuda", "pytorch-cuda", "mlx", "cpu")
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
    """Resolve an explicit or auto-discovered scoring CLI executable.

    Only release directories are searched: a debug build would be timed as if it were the
    real thing. Pass the path explicitly to run one anyway.
    """
    if explicit is not None:
        return explicit
    search_dirs = (
        REPO_ROOT / "target" / "release",
        # qd-cuda is excluded from the root workspace, so it builds into its own target.
        REPO_ROOT / "crates" / "qd-cuda" / "target" / "release",
        REPO_ROOT.parent / "ojas-cuda" / "target" / "release",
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
        has_cli = _discover_cli_binary(None, ("qd-metal-score",)) is not None
        if shutil.which("cargo") is None and not has_cli:
            return False, "qd-metal-score binary and cargo toolchain not found"
        return True, "macOS Metal host available"
    if backend == "ojas-cuda":
        if shutil.which("nvidia-smi") is None:
            return False, "no NVIDIA CUDA driver (nvidia-smi not found)"
        return True, "CUDA device driver detected for ojas-cuda"
    if backend == "pytorch-cuda":
        if importlib.util.find_spec("torch") is None:
            return False, "torch is not installed"
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() is False on this host"
        return True, f"PyTorch CUDA available ({torch.cuda.get_device_name(0)})"
    return False, f"unsupported backend {backend!r}"


def _validate_finite_float(val: Any, *, field: str, backend: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{backend} {field} must be numeric, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{backend} {field} is non-finite ({val!r})")
    return out


def _validate_finite_logits(
    vals: Any, *, expected_len: int, field: str, row_id: str, backend: str
) -> list[float]:
    if not isinstance(vals, list) or len(vals) != expected_len:
        raise ValueError(
            f"{backend} row {row_id!r}: {field} must be a list of length {expected_len}"
        )
    return [
        _validate_finite_float(v, field=f"row {row_id!r}: {field}[{i}]", backend=backend)
        for i, v in enumerate(vals)
    ]


def _validate_stage_samples(raw: Any, *, reps: int, backend: str) -> dict[str, list[float]]:
    """Every stage must carry exactly one finite, non-negative sample per rep."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{backend} scoring CLI output is missing stage_samples_ms")
    stages: dict[str, list[float]] = {}
    for stage in STAGE_NAMES:
        vals = raw.get(stage)
        if not isinstance(vals, list) or len(vals) != reps:
            raise ValueError(
                f"{backend} stage_samples_ms.{stage} must be a list of length {reps} (one per rep)"
            )
        stages[stage] = [
            _validate_finite_float(v, field=f"stage_samples_ms.{stage}[{i}]", backend=backend)
            for i, v in enumerate(vals)
        ]
        if min(stages[stage]) < 0.0:
            raise ValueError(f"{backend} stage_samples_ms.{stage} has a negative sample")
    return stages


def _score_live_cli_backend(
    backend: str,
    cli_bin: Path,
    prompts: Sequence[Mapping[str, Any]],
    *,
    model_path: Path | None,
    warmup: int,
    reps: int,
    subprocess_run: Callable[..., Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]], str]:
    """Invoke a JSONL scoring CLI (``qd-metal-score`` or ``qd-cuda-bench``).

    Writes the fixed prompt suite to a temporary JSONL file, runs the CLI with
    ``--prompts``, ``--warmup``, ``--reps`` (and ``--snapshot`` when ``model_path`` is set),
    and parses its JSON leg output containing ``items`` and real ``stage_samples_ms``.
    Output that is incomplete, non-finite or the wrong length is refused, never repaired.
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
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise RuntimeError(f"{backend} scoring CLI {cli_bin} output must be a leg JSON object")

    if payload.get("backend") != backend:
        raise ValueError(
            f"scoring CLI {cli_bin} reports backend {payload.get('backend')!r}, not {backend!r}"
        )
    weight_digest = payload.get("weight_digest")
    if not isinstance(weight_digest, str) or not weight_digest:
        raise ValueError(f"{backend} scoring CLI {cli_bin} output is missing weight_digest")

    raw_items: dict[str, Mapping[str, Any]] = {}
    for item in payload["items"]:
        if not isinstance(item, Mapping) or not isinstance(item.get("row_id"), str):
            raise ValueError(f"{backend} scoring CLI item is missing a row_id")
        if item["row_id"] in raw_items:
            raise ValueError(f"{backend} scoring CLI emitted duplicate row_id {item['row_id']!r}")
        raw_items[item["row_id"]] = item

    scored: dict[str, dict[str, Any]] = {}
    for it in prompts:
        rid = str(it["row_id"])
        if rid not in raw_items:
            raise ValueError(f"{backend} scoring CLI output is missing row_id {rid!r}")
        n_letters = len(it["letter_ids"])
        z0 = _validate_finite_logits(
            raw_items[rid].get("letter_logits"),
            expected_len=n_letters,
            field="letter_logits",
            row_id=rid,
            backend=backend,
        )
        rec: dict[str, Any] = {
            "row_id": rid,
            "letter_logits": z0,
            "letter_logsoftmax": log_softmax(z0),
        }
        if it.get("pass1_prompt_ids") is not None:
            rec["pass1_letter_logits"] = _validate_finite_logits(
                raw_items[rid].get("pass1_letter_logits"),
                expected_len=n_letters,
                field="pass1_letter_logits",
                row_id=rid,
                backend=backend,
            )
            if it.get("permutation") is not None:
                rec["permutation"] = it["permutation"]
        scored[rid] = rec

    stages = _validate_stage_samples(payload.get("stage_samples_ms"), reps=reps, backend=backend)
    return scored, stages, weight_digest


def _hf_auto_class_name(model_path: Path) -> str:
    """The transformers auto class for a snapshot: a dense text-only checkpoint has no VLM class.

    Defaults to ``AutoModelForImageTextToText`` when ``config.json`` is absent.
    """
    cfg_path = model_path / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        archs = cfg.get("architectures") or []
        if "text_config" not in cfg and not any("ConditionalGeneration" in str(a) for a in archs):
            return "AutoModelForCausalLM"
    return "AutoModelForImageTextToText"


def _score_live_pytorch_cuda(
    model_path: Path | None,
    prompts: Sequence[Mapping[str, Any]],
    *,
    dtype: str = "bfloat16",
    warmup: int = DEFAULT_BENCH_WARMUP,
    reps: int = DEFAULT_BENCH_REPS,
    torch_module: Any | None = None,
    transformers_module: Any | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    """Score prompts live on PyTorch CUDA with ``logits_to_keep=1`` and explicit CUDA sync.

    Mirrors ``tools/teacher_torch_score.py:L117-L143``: loads the checkpoint
    on ``cuda``, runs pass 0 and optional pass 1 with ``logits_to_keep=1``, synchronizes via
    ``torch.cuda.synchronize()``, and records per-stage latency samples across ``reps``.
    """
    if model_path is None:
        raise ValueError("live pytorch-cuda backend requires --model")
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

    auto_class = getattr(transformers_module, _hf_auto_class_name(model_path))
    model = auto_class.from_pretrained(
        model_path, dtype=torch_dtype, device_map="cuda"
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
            rid = str(it["row_id"])
            n_letters = len(it["letter_ids"])
            z0, t_p0 = _score_one(it["prompt_ids"], it["letter_ids"])
            _validate_finite_logits(
                z0,
                expected_len=n_letters,
                field="letter_logits",
                row_id=rid,
                backend="pytorch-cuda",
            )
            rec: dict[str, Any] = {
                "row_id": it["row_id"],
                "letter_logits": z0,
                "letter_logsoftmax": log_softmax(z0),
            }
            t_dec = 0.0
            if "pass1_prompt_ids" in it and "permutation" in it:
                z1, t_dec = _score_one(it["pass1_prompt_ids"], it["letter_ids"])
                _validate_finite_logits(
                    z1,
                    expected_len=n_letters,
                    field="pass1_letter_logits",
                    row_id=rid,
                    backend="pytorch-cuda",
                )
                rec["pass1_letter_logits"] = z1
                rec["permutation"] = it["permutation"]
            round_scored[rid] = rec
            round_prefill += t_p0
            round_decode += t_dec
        stage_acc["prefill_ms"].append(round_prefill)
        stage_acc["decode_ms"].append(round_decode)
        stage_acc["total_ms"].append(round_prefill + round_decode)
        stage_acc["digest_ms"].append(0.0)
        scored_last = round_scored

    return scored_last, stage_acc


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


LIVE_BACKEND_RUNNERS: dict[
    str,
    Callable[..., tuple[dict[str, dict[str, Any]], dict[str, list[float]]]],
] = {
    "cpu": _score_live_cpu,
    "mlx": _score_live_mlx,
}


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
      - ``2``: preflight refused (e.g. unpinned torch, missing GDN fast-path, missing CUDA
               leg provenance, missing live scoring CLI, live CUDA without
               a model path) OR timing absent for a throughput ledger emission; NO ledger row
               is written.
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

    # 1. Explicit hardware probe (when caller supplies hardware_probe_fn) for live backends,
    #    followed by fail-closed CUDA/PyTorch preflight gate (live AND --leg provenance)
    #    BEFORE any GPU work or ledger write.
    skipped_backends: dict[str, str] = {}
    if hardware_probe_fn is not None:
        for b in backends:
            if b in leg_files:
                continue
            available, reason = hardware_probe_fn(b)
            if not available:
                skipped_backends[b] = reason

    preflight_checks: dict[str, TriState] = {}
    preflight_errors: list[str] = []

    needs_live_cuda_preflight = any(
        b in CUDA_BACKENDS and b not in leg_files and b not in skipped_backends for b in backends
    )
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
        if b in leg_files or b in skipped_backends or (live_runners and b in live_runners):
            continue
        if b == "qd-metal":
            if hardware_probe_fn is None and qd_metal_bin is None:
                available, reason = probe_fn(b)
                if not available:
                    skipped_backends[b] = reason
                    continue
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
            cand = _discover_cli_binary(
                ojas_cuda_bin, ("qd-cuda-bench", "qd-cuda-score", "ojas-cuda-score")
            )
            if cand is None or (
                subprocess_run is None and not (cand.is_file() and os.access(cand, os.X_OK))
            ):
                reason = (
                    "ojas-cuda scoring CLI not found or not executable "
                    "(pass --ojas-cuda-bin, or run `cargo build --release --features cuda "
                    "--bin qd-cuda-bench` in crates/qd-cuda beside the ojas-cuda checkout)"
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
        if b in CUDA_BACKENDS and model_path is None:
            reason = (
                f"live {b} backend requires --model (a local snapshot directory); "
                "refusing to download or guess a checkpoint"
            )
            preflight_checks[f"preflight.{b.replace('-', '_')}_model"] = NotRun(reason=reason)
            return 2, {
                "status": "preflight_refused",
                "error": reason,
                "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
                "ledger_written": False,
            }

    # 2. Measure host noise floor.
    noise_floor = measure_noise_floor(samples=noise_floor_samples)
    prompts_hash = prompt_suite_digest(prompts)
    if header_path is not None:
        hdr = json.loads(header_path.read_text(encoding="utf-8"))
        tokenizer_hash = str(hdr.get("tokenizer_hash", tokenizer_hash))

    # 3. Collect per-backend scored items, real stage timing samples (never synthetic),
    #    seed spread, and cost per PR.
    backend_items: dict[str, dict[str, dict[str, Any]]] = {}
    backend_stats: dict[str, dict[str, dict[str, float | int]]] = {}
    backend_latency_states: dict[str, dict[str, TriState]] = {}
    backend_timing_source: dict[str, str] = {}
    backend_weight_digests: dict[str, str] = {}
    backend_seed_spread: dict[str, dict[str, float | int]] = {}
    backend_cost_states: dict[str, TriState] = {}
    ran_backends: list[str] = []

    for b in backends:
        if b in skipped_backends:
            continue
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
                # One recorded measurement, whatever seeds were requested.
                backend_seed_spread[b] = _compute_seed_spread(
                    [float(stats_map["total_ms"]["median"])]
                )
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
                backend_seed_spread[b] = _compute_seed_spread([])
            ran_backends.append(b)
        elif live_runners and b in live_runners:
            runner_fn = runners[b]
            for _ in range(warmup):
                runner_fn(model_path, prompts[:1], dtype, seed=seed_list[0])
            stage_acc_custom: dict[str, list[float]] = {k: [] for k in STAGE_NAMES}
            per_seed_medians: list[float] = []
            scored_last: dict[str, dict[str, Any]] = {}
            for s in seed_list:
                seed_totals: list[float] = []
                for _ in range(reps):
                    scored_last, st = runner_fn(model_path, prompts, dtype, seed=s)
                    for k, v in st.items():
                        total_v = sum(v)
                        stage_acc_custom[k].append(total_v)
                        if k == "total_ms":
                            seed_totals.append(total_v)
                per_seed_medians.append(statistics.median(seed_totals))
            backend_items[b] = scored_last
            backend_weight_digests[b] = weight_digest
            backend_timing_source[b] = "live"
            stats_map = {
                stage: compute_latency_stats(vals)
                for stage, vals in stage_acc_custom.items()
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
            backend_seed_spread[b] = _compute_seed_spread(per_seed_medians)
            ran_backends.append(b)
        elif b in ("qd-metal", "ojas-cuda"):
            scored, stage_acc, cli_digest = _score_live_cli_backend(
                b,
                resolved_cli_bins[b],
                prompts,
                model_path=model_path,
                warmup=warmup,
                reps=reps,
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
            # One process, one model load: a single measurement, not one per requested seed.
            backend_seed_spread[b] = _compute_seed_spread([float(stats_map["total_ms"]["median"])])
            ran_backends.append(b)
        elif b == "pytorch-cuda":
            scored, stage_acc = _score_live_pytorch_cuda(
                model_path,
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
            # One process, one model load: a single measurement, not one per requested seed.
            backend_seed_spread[b] = _compute_seed_spread([float(stats_map["total_ms"]["median"])])
            ran_backends.append(b)
        elif b in runners:
            if hardware_probe_fn is None:
                available, reason = probe_fn(b)
                if not available:
                    skipped_backends[b] = reason
                    continue
            runner_fn = runners[b]
            for _ in range(warmup):
                runner_fn(model_path, prompts[:1], dtype, seed=seed_list[0])
            stage_acc_live: dict[str, list[float]] = {k: [] for k in STAGE_NAMES}
            per_seed_medians = []
            scored_last = {}
            for s in seed_list:
                seed_totals = []
                for _ in range(reps):
                    scored_last, st = runner_fn(model_path, prompts, dtype, seed=s)
                    for k, v in st.items():
                        total_v = sum(v)
                        stage_acc_live[k].append(total_v)
                        if k == "total_ms":
                            seed_totals.append(total_v)
                per_seed_medians.append(statistics.median(seed_totals))
            backend_items[b] = scored_last
            backend_weight_digests[b] = weight_digest
            backend_timing_source[b] = "live"
            stats_map = {
                stage: compute_latency_stats(vals)
                for stage, vals in stage_acc_live.items()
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
            backend_seed_spread[b] = _compute_seed_spread(per_seed_medians)
            ran_backends.append(b)
        else:
            raise ValueError(
                f"unsupported backend {b!r}; expected one of {', '.join(SUPPORTED_BACKENDS)}"
            )

        cost_device = device_profile or b
        if backend_timing_source[b] == "absent":
            backend_cost_states[b] = NotRun(
                reason=f"backend {b!r} has no stage timings, so cost per PR cannot be computed"
            )
        elif hourly_rate_usd is None and cost_device not in STATIC_DEVICE_HOURLY_RATES_USD:
            backend_cost_states[b] = NotRun(
                reason=f"no hourly rate for device {cost_device!r}; pass --hourly-rate-usd"
            )
        else:
            tot_stats = backend_stats[b]["total_ms"]
            per_pr_p50 = max(float(tot_stats["median"]) / max(1, len(prompts)), 1e-6)
            per_pr_p95 = max(float(tot_stats["p95"]) / max(1, len(prompts)), per_pr_p50)
            cost = estimate_inference_cost_per_pr(
                device=cost_device,
                p50_latency_ms=per_pr_p50,
                p95_latency_ms=per_pr_p95,
                batch_size=batch_size,
                usd_per_hour=hourly_rate_usd,
            )
            backend_cost_states[b] = Ran(
                passed=True,
                value=cost,
                n=len(prompts),
                n_total=len(prompts),
                detail=(
                    f"{b} inference cost per PR: ${cost['inference_cost_per_pr_usd']:.8f}/PR"
                ),
            )

    # The live cpu backend scores with _deterministic_cpu_logits: no model is involved.
    synthetic_backends = [
        b for b in ran_backends if b not in leg_files and runners.get(b) is _score_live_cpu
    ]
    is_synthetic = bool(synthetic_backends)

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
    any_gate_failed_or_not_run = len(ran_backends) == 0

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

    def _report_latency_block(backend_name: str) -> dict[str, Any]:
        if backend_timing_source[backend_name] == "absent":
            return {
                stage: state.to_json()
                for stage, state in backend_latency_states[backend_name].items()
            }
        return backend_stats[backend_name]

    def _report_cost_block(backend_name: str) -> Any:
        state = backend_cost_states[backend_name]
        return state.value if isinstance(state, Ran) else state.to_json()

    # 5b. Fail closed on throughput ledger emission when any backend lacks real stage timings.
    absent_timing_backends = [b for b in ran_backends if backend_timing_source[b] == "absent"]
    if absent_timing_backends and not parity_only:
        err_msg = (
            "refusing to emit a throughput ledger row because stage_samples_ms is absent for "
            f"backend(s) {absent_timing_backends}; pass --parity-only to record a parity-only "
            "eval row with NotRun latency metrics"
        )
        refused_backends_report: dict[str, Any] = {}
        for b in backends:
            if b in skipped_backends:
                refused_backends_report[b] = {
                    "status": "skipped",
                    "available": False,
                    "reason": skipped_backends[b],
                }
            else:
                refused_backends_report[b] = {
                    "status": "ran",
                    "available": True,
                    "synthetic": b in synthetic_backends,
                    "weight_digest": backend_weight_digests[b],
                    "timing_source": backend_timing_source[b],
                    "latency_ms": _report_latency_block(b),
                    "cost_per_pr": _report_cost_block(b),
                    "parity": {k: v.to_json() for k, v in parity_by_backend[b].items()},
                }
        refused_report: dict[str, Any] = {
            "status": "timing_absent_refused",
            "error": err_msg,
            "ledger_written": False,
            "ledger_row_id": None,
            "synthetic": is_synthetic,
            "prompts_sha256": prompts_hash,
            "noise_floor_ms": noise_floor,
            "metal_numerics_exact": metal_meta,
            "preflight": {k: v.to_json() for k, v in preflight_checks.items()},
            "backends": refused_backends_report,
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
        "timing_sources": backend_timing_source,
        "expected_torch_version": expected_torch_version,
        "metal_numerics_exact": metal_meta,
        "synthetic": is_synthetic,
        "synthetic_backends": synthetic_backends,
    }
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
            f"(ran={ran_backends}, skipped={list(skipped_backends)}, ref={ref_label}, "
            f"held_out_set={held_out_set}, n={len(prompts)}, seeds={seed_list}, "
            f"warmup={warmup}, reps={reps}, parity_only={parity_only}, "
            f"synthetic={is_synthetic})."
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
                        f"backend(s) {synthetic_backends} score with a deterministic host-CPU "
                        "probe; their logits and timings do not measure a model"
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
            rec.metric(f"backend.{b}.cost_per_pr", backend_cost_states[b])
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
        else:
            entry: dict[str, Any] = {
                "status": "ran",
                "available": True,
                "synthetic": b in synthetic_backends,
                "weight_digest": backend_weight_digests[b],
                "timing_source": backend_timing_source[b],
                "latency_ms": _report_latency_block(b),
                "seed_spread_ms": backend_seed_spread[b],
                "cost_per_pr": _report_cost_block(b),
                "parity": {k: v.to_json() for k, v in parity_by_backend[b].items()},
            }
            backends_report[b] = entry
    report: dict[str, Any] = {
        "status": "completed" if not any_gate_failed_or_not_run else "parity_failed_or_not_run",
        "ledger_written": True,
        "ledger_row_id": row.row_id if row is not None else None,
        "run_kind": run_kind,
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
        help="path to the qd-cuda-bench CLI executable for live ojas-cuda runs",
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
        dtype=args.dtype,
        parity_only=args.parity_only,
        qd_metal_bin=args.qd_metal_bin,
        ojas_cuda_bin=args.ojas_cuda_bin,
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
