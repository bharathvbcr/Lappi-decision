"""Unified cross-backend benchmark statistics, numerical parity, and GPU preflight gates.

Provides deterministic latency dispersion and bootstrap confidence intervals, measured host
noise floors, exact ``qd-runtime`` calibration and ``noul_margin`` abstention parity checks,
Metal ``Numerics::Exact`` subnormal metadata, and fail-closed CUDA/PyTorch preflight gates.

Every parity and preflight check is tri-state (``Ran`` or ``NotRun``): a missing reference leg,
unexecuted probe, or drifted pin is never treated as a pass.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .tristate import NotRun, Ran, TriState, parse_tristate

# Repo-pinned PyTorch CUDA build required by GPU benchmarks (Requirement 8).
PINNED_CUDA_TORCH_VERSION = "2.11.0+cu128"

# Default repetition and warmup floors above the legacy 5-rep (mac_mlx_bench) and 7-rep
# (qd-metal bench.rs) defaults.
DEFAULT_BENCH_WARMUP = 3
DEFAULT_BENCH_REPS = 15

# IEEE-754 f32 minimum normal value; values with 0 < |x| < F32_MIN_NORMAL are subnormal.
F32_MIN_NORMAL = 1.1754943508222875e-38

# Mirrors `ojas-metal/src/backend.rs` (`METAL_EXACT_OPS` and `METAL_STRICT_EXACT_SUPPORTED_OPS`).
METAL_EXACT_OPS: tuple[str, ...] = (
    "linear_forward",
    "linear_backward",
    "linear_backward_input",
    "linear_backward_weight",
    "linear_bias_forward",
    "conv2d_forward",
)

METAL_STRICT_EXACT_SUPPORTED_OPS: tuple[str, ...] = (
    "upload",
    "download",
    "lend_host",
    "scan_f32_grads",
    "upload_from",
    "linear_forward",
    "linear_backward",
    "linear_backward_input",
    "linear_backward_weight",
    "conv2d_forward",
    "linear_bias_forward",
    "sync",
    "autocast_region",
)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile at ``q`` in ``[0.0, 1.0]`` over sorted values."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("cannot compute percentile of empty sample list")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def compute_latency_stats(
    samples_ms: Sequence[float],
    *,
    bootstrap_iters: int = 2000,
    seed: int = 0,
) -> dict[str, float | int]:
    """Compute ``min``, ``median``, ``p95``, ``iqr``, and 95% bootstrap CI of the median.

    Raises ``ValueError`` if ``samples_ms`` is empty or contains non-finite values.
    """
    vals = [float(x) for x in samples_ms]
    if not vals:
        raise ValueError("latency samples must be non-empty")
    if not all(math.isfinite(x) for x in vals):
        raise ValueError("latency samples must all be finite")
    if bootstrap_iters < 100:
        raise ValueError("bootstrap_iters must be >= 100")

    s = sorted(vals)
    n = len(s)
    med = _percentile(s, 0.50)
    q25 = _percentile(s, 0.25)
    q75 = _percentile(s, 0.75)
    p95 = _percentile(s, 0.95)
    iqr = q75 - q25

    if n == 1:
        ci_low, ci_high = med, med
    else:
        rng = random.Random(seed)
        boot_medians: list[float] = []
        for _ in range(bootstrap_iters):
            draw = sorted(s[rng.randrange(n)] for _ in range(n))
            boot_medians.append(_percentile(draw, 0.50))
        boot_medians.sort()
        ci_low = _percentile(boot_medians, 0.025)
        ci_high = _percentile(boot_medians, 0.975)

    return {
        "n": n,
        "min": round(s[0], 6),
        "median": round(med, 6),
        "p95": round(p95, 6),
        "iqr": round(iqr, 6),
        "ci95_low": round(ci_low, 6),
        "ci95_high": round(ci_high, 6),
    }


def measure_noise_floor(
    *,
    samples: int = 100,
    target_sleep_ms: float = 0.05,
) -> dict[str, float | int]:
    """Measure host timer/scheduling noise floor in milliseconds.

    Measures repeated short timer intervals (``target_sleep_ms``) and reports the
    excess jitter and dispersion so benchmark rows carry a measured host noise floor.
    """
    if samples < 5:
        raise ValueError("noise floor requires at least 5 samples")
    sleep_s = max(0.0, float(target_sleep_ms) / 1000.0)
    deltas_ms: list[float] = []
    for _ in range(samples):
        t0 = time.perf_counter()
        if sleep_s > 0.0:
            time.sleep(sleep_s)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        deltas_ms.append(max(0.0, elapsed_ms - target_sleep_ms))
    s = sorted(deltas_ms)
    return {
        "samples": samples,
        "target_sleep_ms": round(target_sleep_ms, 6),
        "min_ms": round(s[0], 6),
        "median_ms": round(_percentile(s, 0.50), 6),
        "p95_ms": round(_percentile(s, 0.95), 6),
        "iqr_ms": round(_percentile(s, 0.75) - _percentile(s, 0.25), 6),
    }


def log_softmax(logits: Sequence[float]) -> list[float]:
    """Numerically stable float64 log-softmax matching ``tools/mac_bench_common.py``."""
    z = [float(v) for v in logits]
    if not z or not all(math.isfinite(v) for v in z):
        raise ValueError("logits must be non-empty and finite")
    m = max(z)
    lse = m + math.log(sum(math.exp(v - m) for v in z))
    return [v - lse for v in z]


@dataclass(frozen=True, slots=True)
class CalibratedDecision:
    """Calibrated single-pass result matching ``crates/qd-runtime/src/calibration.rs``."""

    probs: list[float]
    top: int
    margin: float
    abstained: bool


def calibrate_logits(
    logits: Sequence[float],
    *,
    temperature: float = 1.0,
    noul_margin: float = 0.0,
    noul_row: int | None = None,
) -> CalibratedDecision:
    """Temperature-scale, softmax, compute ``p_top - p_second`` margin, and gate abstention.

    Matches ``crates/qd-runtime/src/calibration.rs`` and ``crates/qd-runtime/src/answer.rs``:
    abstains when ``top == noul_row`` or ``margin < noul_margin``.
    """
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    z = [float(v) / temperature for v in logits]
    if not z or not all(math.isfinite(v) for v in z):
        raise ValueError("logits must be non-empty and finite")
    m = max(z)
    exps = [math.exp(v - m) for v in z]
    denom = sum(exps)
    if not (math.isfinite(denom) and denom > 0.0):
        raise ValueError(f"invalid softmax denominator: {denom}")
    probs = [e / denom for e in exps]
    top = 0
    for i, p in enumerate(probs):
        if p > probs[top]:
            top = i
    second = max((p for i, p in enumerate(probs) if i != top), default=0.0)
    margin = probs[top] - second
    resolved_noul = (len(probs) - 1) if noul_row is None else noul_row
    abstained = (top == resolved_noul) or (margin < noul_margin)
    return CalibratedDecision(probs=probs, top=top, margin=margin, abstained=abstained)


def evaluate_two_pass_decision(
    pass0_logits: Sequence[float],
    pass1_logits: Sequence[float],
    permutation: Sequence[int],
    *,
    temperature: float = 1.0,
    noul_margin: float = 0.0,
) -> tuple[bool, bool, int | None]:
    """Evaluate two-pass permuted choice decision matching ``crates/qd-runtime/src/answer.rs``.

    Returns ``(passes_agree, abstained, chosen_option_index)``.
    ``permutation[row]`` is the original option index rendered at ``row`` in pass 1;
    the last row is the reserved NOUL/abstain row.
    """
    if len(pass0_logits) != len(pass1_logits):
        raise ValueError("pass0 and pass1 must have equal row counts")
    n_rows = len(pass0_logits)
    noul_row = n_rows - 1
    if len(permutation) != noul_row:
        raise ValueError(
            f"permutation length {len(permutation)} must match option count {noul_row}"
        )
    cal0 = calibrate_logits(
        pass0_logits, temperature=temperature, noul_margin=noul_margin, noul_row=noul_row
    )
    cal1 = calibrate_logits(
        pass1_logits, temperature=temperature, noul_margin=noul_margin, noul_row=noul_row
    )
    if cal0.top == noul_row or cal1.top == noul_row:
        return (cal0.top == cal1.top, True, None)
    first_opt = cal0.top
    second_opt = permutation[cal1.top]
    passes_agree = first_opt == second_opt
    abstained = (not passes_agree) or (cal0.margin < noul_margin)
    return (passes_agree, abstained, None if abstained else first_opt)


@dataclass(frozen=True, slots=True)
class ParityBudgets:
    """Acceptance thresholds for cross-backend numerical and abstention parity gates."""

    max_abs_logsoftmax_diff: float = 0.05
    max_kl_nats: float = 0.01
    min_argmax_agreement: float = 0.99
    min_permutation_agreement: float = 0.99
    max_abstention_flip_rate: float = 0.01


def metal_exact_numerics_metadata(*, numerics_mode: str = "exact") -> dict[str, Any]:
    """Return structured Metal ``Numerics::Exact`` subnormal FTZ and op-scope metadata.

    Mirrors ``tessl/ojas-metal/src/backend.rs`` (``MetalBackend::benchmark_numerics_metadata``)
    so cross-backend parity reports clearly flag Apple GPU subnormal flush-to-zero behavior.
    """
    return {
        "backend": "ojas-metal",
        "numerics_mode": numerics_mode,
        "subnormal_mode": "flush_to_zero",
        "subnormals_flushed_to_zero": True,
        "exact_ops": list(METAL_EXACT_OPS),
        "strict_exact_supported_ops": list(METAL_STRICT_EXACT_SUPPORTED_OPS),
        "caveat": (
            "Apple GPU fixed-order GEMMs flush subnormal values (operands, products, and "
            "results) to zero under Numerics::Exact and cover only linear_* plus "
            "non-depthwise conv2d_forward; subnormal-sensitive diffs against CPU Exact "
            "are expected."
        ),
    }


def _has_subnormal_magnitude(values: Sequence[float]) -> bool:
    return any(0.0 < abs(v) < F32_MIN_NORMAL for v in values)


DEFAULT_PARITY_BUDGETS = ParityBudgets()


def evaluate_cross_backend_parity(
    cand_items: Mapping[str, Mapping[str, Any]],
    ref_items: Mapping[str, Mapping[str, Any]] | None,
    *,
    temperature: float = 1.0,
    noul_margin: float = 0.10,
    budgets: ParityBudgets = DEFAULT_PARITY_BUDGETS,
    metal_exact_involved: bool = False,
) -> dict[str, TriState]:
    """Compute cross-backend numerical, permutation, and ``noul_margin`` abstention parity gates.

    Each item mapping must contain ``letter_logits`` (or ``letter_logsoftmax``) and may
    optionally contain ``pass1_letter_logits`` and ``permutation`` for two-pass permutation
    agreement checks.

    Fail-closed: when ``ref_items`` is ``None`` or shares no row IDs with ``cand_items``,
    every gate returns ``NotRun`` (never a pass).
    """
    gate_keys = (
        "parity.max_abs_logsoftmax_diff",
        "parity.median_abs_logsoftmax_diff",
        "parity.mean_kl_nats",
        "parity.max_kl_nats",
        "parity.argmax_agreement",
        "parity.two_pass_permutation_agreement",
        "parity.noul_margin_abstention_flip_rate",
        "parity.noul_rate",
        "parity.subnormal_sensitivity",
    )
    if ref_items is None:
        reason = "no reference leg supplied; parity gates not run (never treated as pass)"
        return {k: NotRun(reason=reason) for k in gate_keys}

    shared = sorted(set(cand_items) & set(ref_items))
    if not shared:
        reason = "candidate and reference legs share no row_id; parity gates not run"
        return {k: NotRun(reason=reason) for k in gate_keys}

    diffs: list[float] = []
    kls: list[float] = []
    argmax_agree = 0
    two_pass_total = 0
    two_pass_agree = 0
    cand_abstain_count = 0
    abstention_flips = 0
    subnormal_flagged_items = 0

    for rid in shared:
        c = cand_items[rid]
        r = ref_items[rid]

        c_logits = c.get("letter_logits")
        r_logits = r.get("letter_logits")
        c_ls = (
            log_softmax(c_logits)
            if c_logits is not None
            else [float(x) for x in c["letter_logsoftmax"]]
        )
        r_ls = (
            log_softmax(r_logits)
            if r_logits is not None
            else [float(x) for x in r["letter_logsoftmax"]]
        )
        if len(c_ls) != len(r_ls):
            raise ValueError(
                f"item {rid}: candidate has {len(c_ls)} option rows, reference has {len(r_ls)}"
            )

        item_max_diff = max(abs(x - y) for x, y in zip(c_ls, r_ls, strict=True))
        diffs.append(item_max_diff)
        # KL(reference || candidate) in nats.
        kl = sum(math.exp(y) * (y - x) for x, y in zip(c_ls, r_ls, strict=True))
        kls.append(max(0.0, kl))

        c_top = max(range(len(c_ls)), key=c_ls.__getitem__)
        r_top = max(range(len(r_ls)), key=r_ls.__getitem__)
        argmax_agree += int(c_top == r_top)

        # Calibrated margin & abstention check (two-pass when available, single-pass otherwise).
        c_p0 = c_logits if c_logits is not None else c_ls
        r_p0 = r_logits if r_logits is not None else r_ls
        c_p1 = c.get("pass1_letter_logits")
        r_p1 = r.get("pass1_letter_logits")
        perm = c.get("permutation") or r.get("permutation")

        if c_p1 is not None and r_p1 is not None and perm is not None:
            two_pass_total += 1
            c_agree, c_abstain, c_choice = evaluate_two_pass_decision(
                c_p0, c_p1, perm, temperature=temperature, noul_margin=noul_margin
            )
            r_agree, r_abstain, r_choice = evaluate_two_pass_decision(
                r_p0, r_p1, perm, temperature=temperature, noul_margin=noul_margin
            )
            two_pass_agree += int(c_agree == r_agree and c_choice == r_choice)
        else:
            c_abstain = calibrate_logits(
                c_p0, temperature=temperature, noul_margin=noul_margin
            ).abstained
            r_abstain = calibrate_logits(
                r_p0, temperature=temperature, noul_margin=noul_margin
            ).abstained

        cand_abstain_count += int(c_abstain)
        abstention_flips += int(c_abstain != r_abstain)

        c_probs = [math.exp(x) for x in c_ls]
        r_probs = [math.exp(y) for y in r_ls]
        if (
            _has_subnormal_magnitude(c_probs)
            or _has_subnormal_magnitude(r_probs)
            or (c_logits is not None and _has_subnormal_magnitude(c_logits))
            or (r_logits is not None and _has_subnormal_magnitude(r_logits))
        ):
            subnormal_flagged_items += 1

    n = len(shared)
    max_diff = max(diffs)
    med_diff = statistics.median(diffs)
    mean_kl = statistics.fmean(kls)
    max_kl = max(kls)
    argmax_rate = argmax_agree / n
    flip_rate = abstention_flips / n
    noul_rate = cand_abstain_count / n

    out: dict[str, TriState] = {
        "parity.max_abs_logsoftmax_diff": Ran(
            passed=max_diff <= budgets.max_abs_logsoftmax_diff,
            value=round(max_diff, 6),
            n=n,
            n_total=len(ref_items),
            detail=(
                f"max |cand - ref| log-softmax over {n} items "
                f"(budget <= {budgets.max_abs_logsoftmax_diff})"
            ),
        ),
        "parity.median_abs_logsoftmax_diff": Ran(
            passed=med_diff <= budgets.max_abs_logsoftmax_diff,
            value=round(med_diff, 6),
            n=n,
            n_total=len(ref_items),
            detail=f"median per-item max |cand - ref| log-softmax over {n} items",
        ),
        "parity.mean_kl_nats": Ran(
            passed=mean_kl <= budgets.max_kl_nats,
            value=round(mean_kl, 6),
            n=n,
            n_total=len(ref_items),
            detail=f"mean KL(ref || cand) in nats over {n} items",
        ),
        "parity.max_kl_nats": Ran(
            passed=max_kl <= budgets.max_kl_nats,
            value=round(max_kl, 6),
            n=n,
            n_total=len(ref_items),
            detail=(
                f"max KL(ref || cand) in nats over {n} items (budget <= {budgets.max_kl_nats})"
            ),
        ),
        "parity.argmax_agreement": Ran(
            passed=argmax_rate >= budgets.min_argmax_agreement,
            value=round(argmax_rate, 6),
            n=argmax_agree,
            n_total=n,
            detail=(
                f"{argmax_agree}/{n} items agree on argmax "
                f"(budget >= {budgets.min_argmax_agreement})"
            ),
        ),
        "parity.two_pass_permutation_agreement": (
            Ran(
                passed=(two_pass_agree / two_pass_total) >= budgets.min_permutation_agreement,
                value=round(two_pass_agree / two_pass_total, 6),
                n=two_pass_agree,
                n_total=two_pass_total,
                detail=(
                    f"{two_pass_agree}/{two_pass_total} two-pass permuted decisions agree "
                    f"(budget >= {budgets.min_permutation_agreement})"
                ),
            )
            if two_pass_total > 0
            else NotRun(
                reason="no two-pass permuted logits present in candidate/reference records"
            )
        ),
        "parity.noul_margin_abstention_flip_rate": Ran(
            passed=flip_rate <= budgets.max_abstention_flip_rate,
            value=round(flip_rate, 6),
            n=n - abstention_flips,
            n_total=n,
            detail=(
                f"{abstention_flips}/{n} items flipped abstention at "
                f"noul_margin={noul_margin}, T={temperature} "
                f"(budget <= {budgets.max_abstention_flip_rate})"
            ),
        ),
        "parity.noul_rate": Ran(
            passed=True,
            value=round(noul_rate, 6),
            n=cand_abstain_count,
            n_total=n,
            detail=(
                f"candidate abstention rate {cand_abstain_count}/{n} at "
                f"noul_margin={noul_margin}, T={temperature}"
            ),
        ),
        "parity.subnormal_sensitivity": Ran(
            passed=True,
            value={
                "metal_exact_involved": metal_exact_involved,
                "subnormal_flagged_items": subnormal_flagged_items,
                "subnormal_mode": "flush_to_zero" if metal_exact_involved else "ieee754",
            },
            n=subnormal_flagged_items,
            n_total=n,
            detail=(
                "Metal Numerics::Exact flushes subnormals to zero; "
                f"{subnormal_flagged_items}/{n} items had subnormal-magnitude values"
                if metal_exact_involved
                else f"{subnormal_flagged_items}/{n} items had subnormal-magnitude values"
            ),
        ),
    }
    return out


def _load_verify_fast_path_module() -> Any:
    script = Path(__file__).resolve().parents[2] / "stack" / "verify_fast_path.py"
    spec = importlib.util.spec_from_file_location("qd_stack_verify_fast_path", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["qd_stack_verify_fast_path"] = module
    spec.loader.exec_module(module)
    return module


def _detect_torch_version() -> str | None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return str(getattr(torch, "__version__", ""))


def cuda_preflight_gate(
    *,
    model_id: str = "Qwen/Qwen3.5-2B",
    seq_len: int = 128,
    expected_torch_version: str = PINNED_CUDA_TORCH_VERSION,
    torch_version_fn: Callable[[], str | None] | None = None,
    verify_fast_path_fn: Callable[..., TriState] | None = None,
) -> tuple[bool, dict[str, TriState], str]:
    """Fail-closed CUDA/PyTorch preflight gate.

    1. Verifies installed ``torch.__version__`` matches ``expected_torch_version``
       (default ``2.11.0+cu128``).
    2. Executes ``stack/verify_fast_path.py::verify(model_id=..., seq_len=..., device="cuda")``
       to confirm real GDN fast-path kernel dispatch.

    Returns ``(ok, checks, error_summary)``. ``ok`` is ``True`` ONLY when BOTH checks are
    ``Ran(passed=True)``; ``NotRun`` is always a preflight failure.
    """
    get_torch_ver = _detect_torch_version if torch_version_fn is None else torch_version_fn
    found_torch = get_torch_ver()
    checks: dict[str, TriState] = {}
    errors: list[str] = []

    if found_torch is None:
        checks["preflight.torch_pin"] = NotRun(
            reason=f"torch is not importable; cannot verify pin {expected_torch_version}"
        )
        errors.append(f"torch not installed (required {expected_torch_version})")
    elif found_torch != expected_torch_version:
        checks["preflight.torch_pin"] = Ran(
            passed=False,
            value=found_torch,
            detail=(
                f"unpinned torch build {found_torch!r}; expected repo pin "
                f"{expected_torch_version!r}"
            ),
        )
        errors.append(
            f"torch version mismatch: got {found_torch!r}, expected {expected_torch_version!r}"
        )
    else:
        checks["preflight.torch_pin"] = Ran(
            passed=True,
            value=found_torch,
            detail=f"torch version matches repo pin {expected_torch_version!r}",
        )

    if verify_fast_path_fn is None:
        vfp = _load_verify_fast_path_module()
        gdn_result = vfp.verify(model_id=model_id, seq_len=seq_len, device="cuda")
    else:
        gdn_result = verify_fast_path_fn(model_id=model_id, seq_len=seq_len, device="cuda")

    checks["preflight.gdn_fast_path"] = gdn_result
    if not (isinstance(gdn_result, Ran) and gdn_result.passed):
        if isinstance(gdn_result, NotRun):
            errors.append(f"GDN fast-path probe NotRun: {gdn_result.reason}")
        else:
            errors.append(f"GDN fast-path probe failed: {gdn_result.detail}")

    ok = not errors
    return ok, checks, "; ".join(errors)


def validate_cuda_leg_preflight(
    backend: str,
    leg: Mapping[str, Any],
    *,
    expected_torch_version: str = PINNED_CUDA_TORCH_VERSION,
) -> tuple[bool, dict[str, TriState], str]:
    """Fail-closed validation of CUDA preflight provenance inside a ``--leg`` file.

    Requires ``leg["preflight"]`` to contain both ``torch_pin`` (or ``preflight.torch_pin``)
    and ``gdn_fast_path`` (or ``preflight.gdn_fast_path``) as ``Ran(passed=True)`` with
    ``torch_pin.value == expected_torch_version``.
    """
    raw_pf = leg.get("preflight")
    checks: dict[str, TriState] = {}
    errors: list[str] = []

    if not isinstance(raw_pf, Mapping):
        reason = (
            f"CUDA leg {backend!r} is missing required 'preflight' provenance "
            "(preflight.torch_pin and preflight.gdn_fast_path)"
        )
        checks["preflight.torch_pin"] = NotRun(reason=reason)
        checks["preflight.gdn_fast_path"] = NotRun(reason=reason)
        return False, checks, reason

    def _extract(full_key: str, short_key: str) -> object | None:
        if full_key in raw_pf:
            return raw_pf[full_key]
        if short_key in raw_pf:
            return raw_pf[short_key]
        return None

    # 1. Validate preflight.torch_pin provenance.
    raw_torch = _extract("preflight.torch_pin", "torch_pin")
    if raw_torch is None:
        reason = f"CUDA leg {backend!r} is missing preflight.torch_pin provenance"
        checks["preflight.torch_pin"] = NotRun(reason=reason)
        errors.append(reason)
    else:
        try:
            torch_state = parse_tristate(raw_torch, field=f"{backend}.preflight.torch_pin")
        except (TypeError, ValueError) as exc:
            torch_state = Ran(
                passed=False,
                detail=f"malformed preflight.torch_pin in CUDA leg {backend!r}: {exc}",
            )
        if isinstance(torch_state, NotRun):
            checks["preflight.torch_pin"] = torch_state
            errors.append(
                f"CUDA leg {backend!r} preflight.torch_pin NotRun: {torch_state.reason}"
            )
        elif not torch_state.passed:
            checks["preflight.torch_pin"] = torch_state
            errors.append(
                f"CUDA leg {backend!r} preflight.torch_pin failed: {torch_state.detail}"
            )
        elif torch_state.value != expected_torch_version:
            mismatch = Ran(
                passed=False,
                value=torch_state.value,
                detail=(
                    f"CUDA leg {backend!r} recorded torch {torch_state.value!r}; "
                    f"expected repo pin {expected_torch_version!r}"
                ),
            )
            checks["preflight.torch_pin"] = mismatch
            errors.append(mismatch.detail)
        else:
            checks["preflight.torch_pin"] = torch_state

    # 2. Validate preflight.gdn_fast_path provenance.
    raw_gdn = _extract("preflight.gdn_fast_path", "gdn_fast_path")
    if raw_gdn is None:
        reason = f"CUDA leg {backend!r} is missing preflight.gdn_fast_path provenance"
        checks["preflight.gdn_fast_path"] = NotRun(reason=reason)
        errors.append(reason)
    else:
        try:
            gdn_state = parse_tristate(raw_gdn, field=f"{backend}.preflight.gdn_fast_path")
        except (TypeError, ValueError) as exc:
            gdn_state = Ran(
                passed=False,
                detail=f"malformed preflight.gdn_fast_path in CUDA leg {backend!r}: {exc}",
            )
        checks["preflight.gdn_fast_path"] = gdn_state
        if isinstance(gdn_state, NotRun):
            errors.append(
                f"CUDA leg {backend!r} preflight.gdn_fast_path NotRun: {gdn_state.reason}"
            )
        elif not gdn_state.passed:
            errors.append(
                f"CUDA leg {backend!r} preflight.gdn_fast_path failed: {gdn_state.detail}"
            )

    return (not errors), checks, "; ".join(errors)


def load_prompt_suite(path: Path) -> list[dict[str, Any]]:
    """Load a deterministic fixed typed-decision prompt suite (JSONL).

    Refuses empty suites, missing ``row_id``/``prompt_ids``/``letter_ids``, duplicate row IDs,
    or suites marked as random token streams.
    """
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("random_tokens"):
            raise ValueError(f"{path}:{lineno}: random token streams are refused")
        rid = rec.get("row_id")
        pids = rec.get("prompt_ids")
        lids = rec.get("letter_ids")
        if (
            not isinstance(rid, str)
            or not rid
            or not isinstance(pids, list)
            or not pids
            or not isinstance(lids, list)
            or len(lids) < 2
        ):
            raise ValueError(
                f"{path}:{lineno}: prompt item must have non-empty row_id, prompt_ids, "
                "and >=2 letter_ids"
            )
        if rid in seen:
            raise ValueError(f"{path}:{lineno}: duplicate row_id {rid!r}")
        seen.add(rid)
        items.append(rec)
    if not items:
        raise ValueError(f"{path}: prompt suite is empty")
    return items


def prompt_suite_digest(items: Sequence[Mapping[str, Any]]) -> str:
    """Deterministic SHA-256 over the fixed prompt suite's row IDs, prompt IDs, and letter IDs."""
    h = hashlib.sha256(b"qd.cross-backend-bench.prompts.v1\0")
    for it in items:
        canonical = json.dumps(
            {
                "row_id": it["row_id"],
                "prompt_ids": it["prompt_ids"],
                "letter_ids": it["letter_ids"],
                "permutation": it.get("permutation"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        h.update(canonical.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
