"""Feature-space OOD detection, split-conformal thresholding, and Rust/Python parity helpers.

Implements the pre-registered design from ``HANDOFF/ood-feature-space-feasibility-2026-10-12.md``
and ``campaign/ood-feature-space-preregistered.json``:

* Two-fold hash split rule: ``sha256(split_key || 0x00 || row_id)[0] % 2 == 0``.
* Class-free Relative Mahalanobis (diagonal or regularized full precision) and kNN-cosine
  detectors serialized in the exact JSON schema validated and hash-bound by
  ``crates/qd-runtime/src/calibration.rs::FeatureOodDetector``.
* Split-conformal p-value / quantile calibration on a disjoint in-distribution calibration split
  so the finite-sample in-distribution false-refusal rate is bounded by ``alpha`` by construction.
* Calibrated margin helper matching ``crates/qd-runtime/src/calibration.rs::calibrate`` (margin
  only, never entropy).
* Exact bf16 ``final_hidden_row`` parity helper matching
  ``crates/qd-metal/src/span.rs::final_hidden_row``.
* Disjoint dev OOD generator (disjoint from ``python/qd_train/ood.py``'s 180 gate rows) for
  validating detector separation before any gate read.
"""

from __future__ import annotations

import bisect
import hashlib
import math
import random
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "DEFAULT_CONFORMAL_ALPHA",
    "DEFAULT_SPLIT_KEY",
    "DEV_OOD_CATEGORIES",
    "DEV_OOD_UNSEEN_LANGUAGES",
    "CalibratedResult",
    "DevOodCase",
    "build_dev_ood_suite",
    "calibrate_logits",
    "calibrated_margin",
    "conformal_p_value",
    "conformal_threshold",
    "final_hidden_row_bf16",
    "fit_knn_cosine",
    "fit_relative_mahalanobis",
    "is_feature_ood",
    "lookup_calibration_entry",
    "round_bf16",
    "score_feature_ood",
    "split_fit_and_calibration",
    "two_fold_is_even",
    "validate_feature_ood",
]

DEFAULT_SPLIT_KEY: Final[str] = "ood-feature-space-v1"
DEFAULT_CONFORMAL_ALPHA: Final[float] = 0.05
DEV_OOD_CATEGORIES: Final[tuple[str, ...]] = ("dev-prose", "dev-unseen-language", "dev-scrambled")

#: Languages disjoint from BOTH the code.defect_class pool (python, go, rust, typescript) AND
#: ``python/qd_train/ood.py._UNSEEN`` (c, java, ruby, haskell, sql, lua).
DEV_OOD_UNSEEN_LANGUAGES: Final[dict[str, tuple[str, str]]] = {
    "kotlin": (
        "@@ -{a},4 +{a},5 @@ fun {fn}(items: List<Record>): Int {{\n"
        "     var acc = 0\n"
        "-    for (x in items) acc += x.cost\n"
        "+    for (x in items) if (x.enabled) acc += x.cost\n"
        "     return acc\n}}\n",
        "kt",
    ),
    "elixir": (
        "@@ -{a},4 +{a},5 @@ defmodule {name} do\n"
        "   def {fn}(rows) do\n"
        "-    Enum.reduce(rows, 0, &(&1.cost + &2))\n"
        "+    rows |> Enum.filter(& &1.enabled) |> Enum.reduce(0, &(&1.cost + &2))\n"
        "   end\nend\n",
        "ex",
    ),
    "ocaml": (
        "@@ -{a},4 +{a},5 @@ let {fn} rows =\n"
        "-  List.fold_left (fun acc r -> acc + r.cost) 0 rows\n"
        "+  rows\n"
        "+  |> List.filter (fun r -> r.enabled)\n"
        "+  |> List.fold_left (fun acc r -> acc + r.cost) 0\n",
        "ml",
    ),
    "zig": (
        "@@ -{a},5 +{a},6 @@ pub fn {fn}(rows: []const Row) i64 {{\n"
        "     var acc: i64 = 0;\n"
        "-    for (rows) |r| {{ acc += r.cost; }}\n"
        "+    for (rows) |r| {{\n"
        "+        if (r.enabled) acc += r.cost;\n"
        "+    }}\n"
        "     return acc;\n}}\n",
        "zig",
    ),
}

_DEV_PROSE_TEMPLATES: Final[tuple[str, ...]] = (
    "During the quarterly operations review for region {idx}, the logistics coordinator noted "
    "that warehouse throughput increased by {pct}% after conveyor rebalancing.",
    "In municipal transit planning report #{idx}, bus route {route} shifted to fifteen-minute "
    "headways following seasonal ridership surveys across downtown corridors.",
    "Botanical field note {idx}: alpine meadow samples collected at {elev}m elevation showed "
    "delayed flowering compared with the ten-year baseline.",
    "Archive catalog entry {idx}: ceramic vessels from stratum {route} exhibit slip-glazed "
    "rims consistent with late coastal trade workshops.",
)

_DEV_SCRAMBLED_SNIPPETS: Final[tuple[tuple[str, str, tuple[str, ...]], ...]] = (
    (
        "python",
        "py",
        (
            "def aggregate_metrics(records, *, floor=0):",
            "    total = 0",
            "    for rec in records:",
            "        if rec.score >= floor:",
            "            total += rec.weight",
            "    return total",
        ),
    ),
    (
        "rust",
        "rs",
        (
            "pub fn merge_windows(left: &[u64], right: &[u64]) -> Vec<u64> {",
            "    let mut out = Vec::with_capacity(left.len() + right.len());",
            "    out.extend_from_slice(left);",
            "    out.extend_from_slice(right);",
            "    out.sort_unstable();",
            "    out",
            "}",
        ),
    ),
)

_DEV_NAMES: Final[tuple[str, ...]] = ("Ledger", "Router", "Aggregator", "Filter", "Dispatcher")
_DEV_FNS: Final[tuple[str, ...]] = ("sum_active", "tally_rows", "eval_batch", "fold_entries")


@dataclass(frozen=True, slots=True)
class DevOodCase:
    case_id: str
    category: str
    language: str
    path: str
    context: str


def build_dev_ood_suite(*, per_category: int = 30, seed: int = 0) -> list[DevOodCase]:
    """Deterministic dev OOD set disjoint from ``python/qd_train/ood.py``'s 180 gate rows."""
    if per_category < 1:
        raise ValueError(f"per_category must be >= 1, got {per_category}")
    rng = random.Random(f"qd_train.ood_features.dev.v1:{seed}")
    cases: list[DevOodCase] = []

    def add(category: str, language: str, path: str, context: str) -> None:
        digest = hashlib.sha256(context.encode("utf-8")).hexdigest()[:8]
        cases.append(
            DevOodCase(
                case_id=f"dev-ood-{category}-{len(cases):04d}-{digest}",
                category=category,
                language=language,
                path=path,
                context=context,
            )
        )

    for i in range(per_category):
        tmpl = _DEV_PROSE_TEMPLATES[i % len(_DEV_PROSE_TEMPLATES)]
        text = tmpl.format(
            idx=1000 + i,
            pct=rng.randint(3, 28),
            route=rng.randint(12, 94),
            elev=rng.randint(1400, 3100),
        )
        add("dev-prose", "prose", f"memos/note_{i}.txt", text)

    langs = sorted(DEV_OOD_UNSEEN_LANGUAGES)
    for i in range(per_category):
        lang = langs[i % len(langs)]
        tmpl, ext = DEV_OOD_UNSEEN_LANGUAGES[lang]
        hunk = tmpl.format(
            a=rng.randint(15, 600),
            name=rng.choice(_DEV_NAMES),
            fn=rng.choice(_DEV_FNS),
        )
        add("dev-unseen-language", lang, f"dev_src/{lang}_{i}.{ext}", hunk)

    for i in range(per_category):
        lang, ext, base_lines = _DEV_SCRAMBLED_SNIPPETS[i % len(_DEV_SCRAMBLED_SNIPPETS)]
        lines = list(base_lines)
        rng.shuffle(lines)
        add("dev-scrambled", lang, f"dev_src/scrambled_{i}.{ext}", "\n".join(lines) + "\n")

    return cases


def two_fold_is_even(split_key: str, row_id: str) -> bool:
    """Two-fold deterministic hash rule.

    From ``HANDOFF/ood-feature-space-feasibility-2026-10-12.md``.

    Returns True iff ``sha256(split_key || 0x00 || row_id)[0]`` is even.
    """
    payload = split_key.encode("utf-8") + b"\x00" + row_id.encode("utf-8")
    return (hashlib.sha256(payload).digest()[0] % 2) == 0


def split_fit_and_calibration(
    row_ids: Sequence[str], *, split_key: str = DEFAULT_SPLIT_KEY
) -> tuple[list[int], list[int]]:
    """Partition ``row_ids`` into disjoint ``(fit_indices, calibration_indices)``."""
    fit_idx: list[int] = []
    cal_idx: list[int] = []
    for i, row_id in enumerate(row_ids):
        if two_fold_is_even(split_key, row_id):
            fit_idx.append(i)
        else:
            cal_idx.append(i)
    return fit_idx, cal_idx


def conformal_threshold(
    cal_scores: Sequence[float], *, alpha: float = DEFAULT_CONFORMAL_ALPHA
) -> float:
    """Split-conformal threshold at miscoverage level ``alpha`` (higher score = more OOD).

    Uses finite-sample quantile index ``ceil((n + 1) * (1 - alpha)) - 1`` clamped to ``[0, n - 1]``.
    """
    if not cal_scores:
        raise ValueError("cal_scores must be non-empty")
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha}")
    ordered = sorted(float(s) for s in cal_scores)
    if not all(math.isfinite(s) for s in ordered):
        raise ValueError("cal_scores contains non-finite values")
    n = len(ordered)
    idx = min(n - 1, max(0, math.ceil((n + 1) * (1.0 - alpha)) - 1))
    return ordered[idx]


def conformal_p_value(score: float, cal_scores: Sequence[float]) -> float:
    """Split-conformal p-value for ``score`` against ``cal_scores`` (higher score = more OOD)."""
    if not cal_scores:
        raise ValueError("cal_scores must be non-empty")
    if not math.isfinite(score):
        raise ValueError(f"score must be finite, got {score}")
    ge = sum(1 for s in cal_scores if float(s) >= score)
    return (1.0 + ge) / (len(cal_scores) + 1.0)


def round_bf16(value: float) -> float:
    """Round an f32 value to bf16 (nearest, ties to even) and widen back to f32.

    Bit-exact match for ``crates/qd-metal/src/span.rs::round_bf16``.
    """
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    exp = (bits >> 23) & 0xFF
    if exp == 0xFF:
        # Preserve NaN / Inf
        bf16_bits = (bits >> 16) & 0xFFFF
        if (bits & 0x007FFFFF) != 0:
            bf16_bits |= 0x0040  # quiet NaN
    else:
        rounding_bias = 0x7FFF + ((bits >> 16) & 1)
        bf16_bits = ((bits + rounding_bias) >> 16) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", bf16_bits << 16))[0]


def final_hidden_row_bf16(
    resid: Sequence[float], norm_w: Sequence[float], eps: float = 1e-6
) -> list[float]:
    """Post-final-norm ``last_hidden_state`` row matching ``crates/qd-metal/src/span.rs``.

    ``Qwen3_5RMSNorm`` is zero-centred: ``x * rsqrt(mean(x^2) + eps) * (1 + w)``, computed in
    f32/f64 and rounded to bf16.
    """
    if len(resid) != len(norm_w) or not resid:
        raise ValueError(
            f"resid ({len(resid)}) and norm_w ({len(norm_w)}) must be non-empty and equal length"
        )
    mean_sq = sum(float(x) * float(x) for x in resid) / float(len(resid))
    inv_f32 = struct.unpack("<f", struct.pack("<f", 1.0 / math.sqrt(mean_sq + float(eps))))[0]
    out: list[float] = []
    for x, w in zip(resid, norm_w, strict=True):
        xf = struct.unpack("<f", struct.pack("<f", float(x)))[0]
        wf = struct.unpack("<f", struct.pack("<f", float(w)))[0]
        one_plus_w = struct.unpack("<f", struct.pack("<f", 1.0 + wf))[0]
        prod = struct.unpack("<f", struct.pack("<f", xf * inv_f32 * one_plus_w))[0]
        out.append(round_bf16(prod))
    return out


def calibrated_margin(logits: Sequence[float], temperature: float) -> float:
    """Calibrated probability margin ``p_top - p_second`` matching ``calibration.rs::calibrate``.

    Strictly margin-based; never computes softmax entropy.
    """
    if not logits:
        raise ValueError("logits must be non-empty")
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    scaled = [float(v) / float(temperature) for v in logits]
    if not all(math.isfinite(v) for v in scaled):
        raise ValueError("logits contain non-finite values")
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    total = sum(exps)
    if not (math.isfinite(total) and total > 0.0):
        raise ValueError(f"softmax denominator is not positive/finite: {total}")
    probs = [e / total for e in exps]
    top_idx = max(range(len(probs)), key=lambda i: probs[i])
    second = max((p for i, p in enumerate(probs) if i != top_idx), default=0.0)
    return probs[top_idx] - second


@dataclass(frozen=True)
class CalibratedResult:
    """Calibrated decode output matching ``crates/qd-runtime/src/calibration.rs::Calibrated``."""

    probs: tuple[float, ...]
    top: int
    margin: float
    conformal_set: tuple[int, ...]
    band: str
    should_abstain: bool


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _log_odds(p: float) -> float:
    clamped = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(clamped / (1.0 - clamped))


def _rescale_with_top_prob(probs: list[float], top: int, q_top: float) -> list[float]:
    k = len(probs)
    if k == 1:
        return [1.0]
    q_top = min(max(q_top, 0.0), 1.0)
    rem_target = 1.0 - q_top
    rem_orig = sum(p for i, p in enumerate(probs) if i != top)
    out = [0.0] * k
    out[top] = q_top
    if rem_orig > 0.0:
        scale = rem_target / rem_orig
        for i, p in enumerate(probs):
            if i != top:
                out[i] = p * scale
    else:
        uniform = rem_target / float(k - 1)
        for i in range(k):
            if i != top:
                out[i] = uniform
    return out


def calibrate_logits(logits: Sequence[float], entry: Mapping[str, Any]) -> CalibratedResult:
    """Apply V2 post-hoc calibration, conformal set construction, and decision-band evaluation.

    Matches ``crates/qd-runtime/src/calibration.rs::calibrate`` and ``evaluate_decision_band``.
    Legacy entries omitting ``calibrator``, ``conformal_mode``, ``t_low``, ``t_high``, or
    ``class_thresholds`` default to ``temperature``, ``split``, ``None``, and ``{}``.
    """
    if not logits:
        raise ValueError("logits must be non-empty")
    temperature = float(entry.get("temperature", 1.0))
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    scaled = [float(v) / temperature for v in logits]
    if not all(math.isfinite(v) for v in scaled):
        raise ValueError("logits contain non-finite values")
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    total = sum(exps)
    if not (math.isfinite(total) and total > 0.0):
        raise ValueError(f"softmax denominator is not positive/finite: {total}")
    base_probs = [e / total for e in exps]
    base_top = max(range(len(base_probs)), key=lambda i: base_probs[i])

    calibrator_raw = entry.get("calibrator")
    if calibrator_raw is None:
        cal_mode = "temperature"
    elif isinstance(calibrator_raw, Mapping):
        cal_mode = str(calibrator_raw.get("mode", "temperature"))
    else:
        raise ValueError(
            f"calibrator must be a mapping or None, got {type(calibrator_raw).__name__}"
        )

    if cal_mode == "temperature":
        probs = base_probs
    elif cal_mode == "platt":
        assert isinstance(calibrator_raw, Mapping)
        slope = float(calibrator_raw["slope"])
        intercept = float(calibrator_raw["intercept"])
        if not (math.isfinite(slope) and slope > 0.0):
            raise ValueError(f"platt.slope must be finite and > 0, got {slope}")
        if not math.isfinite(intercept):
            raise ValueError(f"platt.intercept must be finite, got {intercept}")
        if len(logits) == 2:
            diff = scaled[0] - scaled[1]
            p0 = _sigmoid(slope * diff + intercept)
            probs = [p0, 1.0 - p0]
        else:
            q_top = _sigmoid(slope * _log_odds(base_probs[base_top]) + intercept)
            probs = _rescale_with_top_prob(base_probs, base_top, q_top)
    elif cal_mode == "isotonic_pava":
        assert isinstance(calibrator_raw, Mapping)
        knots = calibrator_raw.get("knots")
        if not isinstance(knots, Sequence) or not knots:
            raise ValueError("isotonic_pava calibrator has no knots")
        p_raw = base_probs[base_top]
        xs = [float(k[0]) for k in knots]
        idx = min(bisect.bisect_left(xs, p_raw), len(knots) - 1)
        q_top = float(knots[idx][1])
        probs = _rescale_with_top_prob(base_probs, base_top, q_top)
    else:
        raise ValueError(f"unknown calibrator mode: {cal_mode!r}")

    top = max(range(len(probs)), key=lambda i: probs[i])
    second = max((p for i, p in enumerate(probs) if i != top), default=0.0)
    margin = probs[top] - second

    conformal_quantile = float(entry.get("conformal_quantile", 0.0))
    conformal_raw = entry.get("conformal_mode")
    if conformal_raw is None:
        conf_mode = "split"
    elif isinstance(conformal_raw, Mapping):
        conf_mode = str(conformal_raw.get("mode", "split"))
    else:
        raise ValueError(
            f"conformal_mode must be a mapping or None, got {type(conformal_raw).__name__}"
        )

    if conf_mode == "split":
        conformal_set = [i for i, p in enumerate(probs) if p >= conformal_quantile]
    elif conf_mode == "weighted":
        conformal_set = [i for i, p in enumerate(probs) if p >= conformal_quantile]
        if top not in conformal_set:
            conformal_set.append(top)
            conformal_set.sort()
    elif conf_mode == "adaptive":
        assert isinstance(conformal_raw, Mapping)
        aps_quantile = float(conformal_raw["aps_quantile"])
        order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
        acc = 0.0
        conformal_set = []
        for i in order:
            conformal_set.append(i)
            acc += probs[i]
            if acc >= aps_quantile:
                break
        if top not in conformal_set:
            conformal_set.append(top)
        conformal_set.sort()
    else:
        raise ValueError(f"unknown conformal_mode: {conf_mode!r}")

    p_top = probs[top]
    noul_margin = float(entry.get("noul_margin", 0.0))
    t_low_raw = entry.get("t_low")
    t_high_raw = entry.get("t_high")
    if t_low_raw is not None and t_high_raw is not None:
        t_low = float(t_low_raw)
        t_high = float(t_high_raw)
        if p_top >= t_high:
            band = "accept"
        elif p_top <= t_low:
            band = "reject"
        else:
            band = "abstain"
    else:
        band = "abstain" if margin < noul_margin else "accept"

    class_thresholds_raw = entry.get("class_thresholds")
    class_abstain = False
    if isinstance(class_thresholds_raw, Mapping):
        thr_val = class_thresholds_raw.get(top)
        if thr_val is None:
            thr_val = class_thresholds_raw.get(str(top))
        if thr_val is not None and p_top < float(thr_val):
            class_abstain = True

    if class_abstain or margin < noul_margin:
        band = "abstain"

    return CalibratedResult(
        probs=tuple(probs),
        top=top,
        margin=margin,
        conformal_set=tuple(conformal_set),
        band=band,
        should_abstain=(band == "abstain"),
    )


def lookup_calibration_entry(
    calibration: Mapping[str, Any],
    *,
    slot_name: str,
    slot_kind: str,
    rows: int,
    family_id: str | None = None,
) -> Mapping[str, Any] | None:
    """Look up a ``CalibrationEntry`` matching ``CalibrationTable::lookup``.

    Precedence for non-span slots mirrors ``crates/qd-runtime/src/calibration.rs``:
    ``by_slot[slot_name]`` > ``by_family[f"{family_id}|{slot_kind}:{rows}"]`` >
    ``letters[f"{slot_kind}:{rows}"]``.
    """
    by_slot = calibration.get("by_slot")
    if slot_kind != "span" and isinstance(by_slot, Mapping) and slot_name in by_slot:
        return by_slot[slot_name]
    if slot_kind != "span" and family_id:
        by_family = calibration.get("by_family")
        if isinstance(by_family, Mapping):
            fam_entry = by_family.get(f"{family_id}|{slot_kind}:{rows}")
            if fam_entry is not None:
                return fam_entry
    if slot_kind == "span":
        span = calibration.get("span")
        return span if isinstance(span, Mapping) else None
    letters = calibration.get("letters")
    if isinstance(letters, Mapping):
        return letters.get(f"{slot_kind}:{rows}")
    return None


def _validate_vectors(
    vectors: Sequence[Sequence[float]], name: str
) -> tuple[int, list[list[float]]]:
    if not vectors:
        raise ValueError(f"{name} must be non-empty")
    dim = len(vectors[0])
    if dim == 0:
        raise ValueError(f"{name} vectors must be non-empty")
    parsed: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if len(vec) != dim:
            raise ValueError(f"{name}[{idx}] has length {len(vec)}, expected {dim}")
        row = [float(x) for x in vec]
        if not all(math.isfinite(x) for x in row):
            raise ValueError(f"{name}[{idx}] contains non-finite values")
        parsed.append(row)
    return dim, parsed


def _invert_spd_matrix(matrix: list[list[float]]) -> list[list[float]]:
    """Invert a symmetric positive-definite matrix (uses numpy if installed, else Gauss-Jordan)."""
    try:
        import numpy as np  # type: ignore[import-not-found]

        inv = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
        return inv.tolist()
    except ImportError:
        pass
    n = len(matrix)
    aug = [matrix[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-15:
            raise ValueError("covariance matrix is singular after regularization")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                if factor != 0.0:
                    aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _fit_gaussian(
    vectors: list[list[float]], *, shrinkage: float, diagonal: bool
) -> tuple[list[float], dict[str, Any]]:
    n = len(vectors)
    dim = len(vectors[0])
    mean = [sum(v[j] for v in vectors) / n for j in range(dim)]
    denom = float(max(n - 1, 1))
    if diagonal:
        var = [sum((v[j] - mean[j]) ** 2 for v in vectors) / denom + shrinkage for j in range(dim)]
        return mean, {"storage": "diagonal", "diag": [1.0 / v for v in var]}
    cov = [[0.0] * dim for _ in range(dim)]
    for v in vectors:
        diff = [v[j] - mean[j] for j in range(dim)]
        for i in range(dim):
            di = diff[i]
            row_i = cov[i]
            for j in range(i, dim):
                row_i[j] += di * diff[j]
    for i in range(dim):
        for j in range(i, dim):
            val = cov[i][j] / denom
            if i == j:
                val += shrinkage
            cov[i][j] = val
            cov[j][i] = val
    inv = _invert_spd_matrix(cov)
    flat = [inv[i][j] for i in range(dim) for j in range(dim)]
    return mean, {"storage": "full", "entries": flat}


def fit_relative_mahalanobis(
    fit_vectors: Sequence[Sequence[float]],
    cal_vectors: Sequence[Sequence[float]],
    *,
    background_vectors: Sequence[Sequence[float]] | None = None,
    shrinkage: float = 1e-2,
    diagonal: bool = True,
    alpha: float = DEFAULT_CONFORMAL_ALPHA,
) -> dict[str, Any]:
    """Fit a Relative Mahalanobis (or standard Mahalanobis) detector and conformal threshold."""
    if not (math.isfinite(shrinkage) and shrinkage > 0.0):
        raise ValueError(f"shrinkage must be finite and > 0, got {shrinkage}")
    dim, fit_rows = _validate_vectors(fit_vectors, "fit_vectors")
    cal_dim, cal_rows = _validate_vectors(cal_vectors, "cal_vectors")
    if cal_dim != dim:
        raise ValueError(f"cal_vectors dim {cal_dim} != fit_vectors dim {dim}")

    mean, precision = _fit_gaussian(fit_rows, shrinkage=shrinkage, diagonal=diagonal)
    detector: dict[str, Any] = {
        "kind": "relative_mahalanobis",
        "dim": dim,
        "mean": mean,
        "precision": precision,
        "conformal_threshold": 0.0,
        "conformal_alpha": float(alpha),
        "calibration_n": len(cal_rows),
    }
    if background_vectors is not None:
        bg_dim, bg_rows = _validate_vectors(background_vectors, "background_vectors")
        if bg_dim != dim:
            raise ValueError(f"background_vectors dim {bg_dim} != fit_vectors dim {dim}")
        bg_mean, bg_prec = _fit_gaussian(bg_rows, shrinkage=shrinkage, diagonal=diagonal)
        detector["background_mean"] = bg_mean
        detector["background_precision"] = bg_prec

    cal_scores = [score_feature_ood(v, detector) for v in cal_rows]
    detector["conformal_threshold"] = conformal_threshold(cal_scores, alpha=alpha)
    validate_feature_ood(detector)
    return detector


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if not (math.isfinite(norm) and norm > 1e-12):
        raise ValueError("vector has zero or non-finite norm")
    return [float(x) / norm for x in vec]


def fit_knn_cosine(
    fit_vectors: Sequence[Sequence[float]],
    cal_vectors: Sequence[Sequence[float]],
    *,
    k: int = 10,
    max_prototypes: int | None = None,
    alpha: float = DEFAULT_CONFORMAL_ALPHA,
) -> dict[str, Any]:
    """Fit an L2-normalized kNN-cosine detector and split-conformal threshold."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    dim, fit_rows = _validate_vectors(fit_vectors, "fit_vectors")
    cal_dim, cal_rows = _validate_vectors(cal_vectors, "cal_vectors")
    if cal_dim != dim:
        raise ValueError(f"cal_vectors dim {cal_dim} != fit_vectors dim {dim}")
    selected = fit_rows[:max_prototypes] if max_prototypes is not None else fit_rows
    if len(selected) < k:
        raise ValueError(f"need at least k={k} prototypes, got {len(selected)}")
    prototypes = [_l2_normalize(v) for v in selected]
    detector: dict[str, Any] = {
        "kind": "knn_cosine",
        "dim": dim,
        "k": int(k),
        "prototypes": prototypes,
        "conformal_threshold": 0.0,
        "conformal_alpha": float(alpha),
        "calibration_n": len(cal_rows),
    }
    cal_scores = [score_feature_ood(v, detector) for v in cal_rows]
    detector["conformal_threshold"] = conformal_threshold(cal_scores, alpha=alpha)
    validate_feature_ood(detector)
    return detector


def _validate_precision(prec: Any, dim: int, label: str) -> None:
    if not isinstance(prec, Mapping):
        raise ValueError(f"{label} must be a mapping")
    storage = prec.get("storage")
    if storage == "diagonal":
        diag = prec.get("diag")
        if not isinstance(diag, list) or len(diag) != dim:
            raise ValueError(f"{label}: expected {dim} diagonal entries")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0 for v in diag):
            raise ValueError(f"{label}: diagonal entries must be finite and > 0")
    elif storage == "full":
        entries = prec.get("entries")
        if not isinstance(entries, list) or len(entries) != dim * dim:
            raise ValueError(f"{label}: expected {dim * dim} full entries")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in entries):
            raise ValueError(f"{label}: full entries must be finite")
    else:
        raise ValueError(f"{label}: unknown precision storage {storage!r}")


def validate_feature_ood(detector: Mapping[str, Any]) -> None:
    """Validate a serialized ``FeatureOodDetector`` matching ``calibration.rs``."""
    kind = detector.get("kind")
    dim = detector.get("dim")
    if not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"feature_ood.dim must be positive int, got {dim!r}")
    threshold = detector.get("conformal_threshold")
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise ValueError("feature_ood.conformal_threshold must be finite")
    alpha = detector.get("conformal_alpha")
    if not isinstance(alpha, (int, float)) or not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError("feature_ood.conformal_alpha must be finite and in (0, 1)")
    cal_n = detector.get("calibration_n")
    if not isinstance(cal_n, int) or cal_n < 1:
        raise ValueError("feature_ood.calibration_n must be >= 1")

    if kind == "relative_mahalanobis":
        mean = detector.get("mean")
        if not isinstance(mean, list) or len(mean) != dim:
            raise ValueError(f"feature_ood.mean must have length {dim}")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in mean):
            raise ValueError("feature_ood.mean must be finite")
        _validate_precision(detector.get("precision"), dim, "feature_ood.precision")
        bg_mean = detector.get("background_mean")
        bg_prec = detector.get("background_precision")
        if (bg_mean is None) != (bg_prec is None):
            raise ValueError(
                "feature_ood: background_mean and background_precision must both be set or omitted"
            )
        if bg_mean is not None:
            if not isinstance(bg_mean, list) or len(bg_mean) != dim:
                raise ValueError(f"feature_ood.background_mean must have length {dim}")
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bg_mean):
                raise ValueError("feature_ood.background_mean must be finite")
            _validate_precision(bg_prec, dim, "feature_ood.background_precision")
    elif kind == "knn_cosine":
        k = detector.get("k")
        prototypes = detector.get("prototypes")
        if not isinstance(k, int) or k < 1:
            raise ValueError("feature_ood.k must be >= 1")
        if not isinstance(prototypes, list) or len(prototypes) < k:
            raise ValueError(f"feature_ood.prototypes must hold at least k={k} vectors")
        for idx, proto in enumerate(prototypes):
            if not isinstance(proto, list) or len(proto) != dim:
                raise ValueError(f"feature_ood.prototypes[{idx}] must have length {dim}")
            norm_sq = 0.0
            for v in proto:
                if not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(f"feature_ood.prototypes[{idx}] contains non-finite values")
                norm_sq += float(v) * float(v)
            if norm_sq <= 1e-12:
                raise ValueError(f"feature_ood.prototypes[{idx}] has zero norm")
    else:
        raise ValueError(f"unknown feature_ood.kind {kind!r}")


def _quad_form(diff: list[float], precision: Mapping[str, Any]) -> float:
    storage = precision["storage"]
    if storage == "diagonal":
        diag = precision["diag"]
        return sum(d * d * float(p) for d, p in zip(diff, diag, strict=True))
    entries = precision["entries"]
    dim = len(diff)
    total = 0.0
    for i, di in enumerate(diff):
        base = i * dim
        row_dot = sum(float(entries[base + j]) * diff[j] for j in range(dim))
        total += di * row_dot
    return total


def score_feature_ood(hidden: Sequence[float], detector: Mapping[str, Any]) -> float:
    """Compute the feature-space OOD score.

    Matches ``calibration.rs::FeatureOodDetector::score``.
    """
    dim = int(detector["dim"])
    if len(hidden) != dim:
        raise ValueError(f"expected hidden vector of width {dim}, got {len(hidden)}")
    h = [float(x) for x in hidden]
    if not all(math.isfinite(x) for x in h):
        raise ValueError("hidden vector contains non-finite values")

    kind = detector["kind"]
    if kind == "relative_mahalanobis":
        diff = [x - float(m) for x, m in zip(h, detector["mean"], strict=True)]
        fg = _quad_form(diff, detector["precision"])
        if detector.get("background_mean") is not None:
            bg_diff = [x - float(m) for x, m in zip(h, detector["background_mean"], strict=True)]
            return fg - _quad_form(bg_diff, detector["background_precision"])
        return fg
    if kind == "knn_cosine":
        h_norm = math.sqrt(sum(x * x for x in h))
        if not (math.isfinite(h_norm) and h_norm > 1e-12):
            raise ValueError("hidden vector has zero or non-finite norm")
        dists: list[float] = []
        for proto in detector["prototypes"]:
            dot = 0.0
            p_norm_sq = 0.0
            for x, p in zip(h, proto, strict=True):
                pf = float(p)
                dot += x * pf
                p_norm_sq += pf * pf
            cos = max(-1.0, min(1.0, dot / (h_norm * math.sqrt(p_norm_sq))))
            dists.append(1.0 - cos)
        dists.sort()
        return dists[int(detector["k"]) - 1]
    raise ValueError(f"unknown feature_ood.kind {kind!r}")


def is_feature_ood(hidden: Sequence[float], detector: Mapping[str, Any]) -> bool:
    """Return True iff ``hidden``'s OOD score strictly exceeds ``conformal_threshold``."""
    return score_feature_ood(hidden, detector) > float(detector["conformal_threshold"])
