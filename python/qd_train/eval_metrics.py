"""Shared selective-prediction and calibration metrics (Python reference).

Mirrored 1-for-1 in ``crates/qd-runtime/src/eval_metrics.rs`` and parity-pinned to ``1e-12``
against ``fixtures/eval_metrics_golden.json``.

Canonical ECE convention:
- ``ece_ew15`` (15 equal-width right-closed bins over ``[0, 1]``) is the single canonical
  gated ECE metric across Python training tools, ``qd-runtime``, and ``qd-heads``.
- ``ece_em15`` (15 equal-mass quantile bins, ties broken by original row index) is reported
  explicitly alongside ``ece_ew15`` so skewed-confidence divergences are visible rather than
  silent.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np

__all__ = [
    "DEFAULT_ECE_BINS",
    "SELECTIVE_RISK_TARGETS",
    "aurc",
    "brier_score",
    "classwise_ece",
    "coverage_at_risk",
    "e_aurc",
    "ece_em",
    "ece_em_from_conf",
    "ece_ew",
    "ece_ew_from_conf",
    "maximum_calibration_error",
    "mce_from_conf",
]

DEFAULT_ECE_BINS: Final[int] = 15
SELECTIVE_RISK_TARGETS: Final[tuple[float, ...]] = (0.01, 0.02, 0.05, 0.10)


def _check_probs_labels(
    probs: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] == 0:
        raise ValueError(f"probs must be 2-D and non-empty, got shape {p.shape}")
    if y.ndim != 1 or p.shape[0] != y.shape[0]:
        raise ValueError(f"probs/labels length mismatch: {p.shape[0]} vs {y.shape}")
    if not np.isfinite(p).all():
        raise ValueError("probs contain a non-finite value")
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError(f"labels out of range for {p.shape[1]} columns")
    return p, y


def _check_conf_correct(
    confidence: np.ndarray | list[float], correct: np.ndarray | list[bool]
) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(confidence, dtype=np.float64)
    ok = np.asarray(correct, dtype=bool)
    if c.ndim != 1 or c.shape[0] == 0:
        raise ValueError(f"confidence must be 1-D and non-empty, got shape {c.shape}")
    if ok.ndim != 1 or c.shape[0] != ok.shape[0]:
        raise ValueError(f"confidence/correct length mismatch: {c.shape[0]} vs {ok.shape}")
    if not np.isfinite(c).all():
        raise ValueError("confidence contains a non-finite value")
    return c, ok


def ece_ew_from_conf(
    confidence: np.ndarray | list[float],
    correct: np.ndarray | list[bool],
    *,
    n_bins: int = DEFAULT_ECE_BINS,
) -> tuple[float, int]:
    """Equal-width binned ECE (``ece_ew15`` at default ``n_bins=15``) and populated bin count."""
    conf, ok = _check_conf_correct(confidence, correct)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    # Right-closed bins so confidence == 1.0 lands in the last bin.
    step = 1.0 / n_bins
    interior = np.array([i * step for i in range(1, n_bins)], dtype=np.float64)
    idx = np.clip(np.digitize(conf, interior, right=True), 0, n_bins - 1)

    total = len(conf)
    ece = 0.0
    populated = 0
    for b in range(n_bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        populated += 1
        ece += (count / total) * abs(float(ok[mask].mean()) - float(conf[mask].mean()))
    return float(ece), populated


def ece_ew(
    probs: np.ndarray, labels: np.ndarray, *, n_bins: int = DEFAULT_ECE_BINS
) -> tuple[float, int]:
    """Equal-width binned ECE over top-class confidence (canonical gated ECE ``ece_ew15``)."""
    p, y = _check_probs_labels(probs, labels)
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    return ece_ew_from_conf(conf, correct, n_bins=n_bins)


def ece_em_from_conf(
    confidence: np.ndarray | list[float],
    correct: np.ndarray | list[bool],
    *,
    n_bins: int = DEFAULT_ECE_BINS,
) -> tuple[float, int]:
    """Equal-mass (quantile) binned ECE (``ece_em15`` at default ``n_bins=15``).

    Rows are sorted by ``(confidence ascending, original_index ascending)``; bin ``i`` takes
    sorted slice ``floor(i * n / n_bins) .. floor((i + 1) * n / n_bins)``. Empty bins are skipped.
    """
    conf, ok = _check_conf_correct(confidence, correct)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    n = len(conf)
    order = np.argsort(conf, kind="mergesort")
    sorted_conf = conf[order]
    sorted_ok = ok[order]

    ece = 0.0
    populated = 0
    for i in range(n_bins):
        lo = (i * n) // n_bins
        hi = ((i + 1) * n) // n_bins
        if hi <= lo:
            continue
        populated += 1
        count = hi - lo
        mean_conf = float(sorted_conf[lo:hi].mean())
        mean_acc = float(sorted_ok[lo:hi].mean())
        ece += (count / n) * abs(mean_acc - mean_conf)
    return float(ece), populated


def ece_em(
    probs: np.ndarray, labels: np.ndarray, *, n_bins: int = DEFAULT_ECE_BINS
) -> tuple[float, int]:
    """Equal-mass binned ECE over top-class confidence (``ece_em15`` at default ``n_bins=15``)."""
    p, y = _check_probs_labels(probs, labels)
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    return ece_em_from_conf(conf, correct, n_bins=n_bins)


def mce_from_conf(
    confidence: np.ndarray | list[float],
    correct: np.ndarray | list[bool],
    *,
    n_bins: int = DEFAULT_ECE_BINS,
) -> tuple[float, int]:
    """Maximum Calibration Error (MCE) over equal-width bins, and populated bin count."""
    conf, ok = _check_conf_correct(confidence, correct)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    step = 1.0 / n_bins
    interior = np.array([i * step for i in range(1, n_bins)], dtype=np.float64)
    idx = np.clip(np.digitize(conf, interior, right=True), 0, n_bins - 1)

    mce = 0.0
    populated = 0
    for b in range(n_bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        populated += 1
        gap = abs(float(ok[mask].mean()) - float(conf[mask].mean()))
        if gap > mce:
            mce = gap
    return float(mce), populated


def maximum_calibration_error(
    probs: np.ndarray, labels: np.ndarray, *, n_bins: int = DEFAULT_ECE_BINS
) -> tuple[float, int]:
    """Maximum Calibration Error (MCE) over top-class confidence (equal-width bins)."""
    p, y = _check_probs_labels(probs, labels)
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    return mce_from_conf(conf, correct, n_bins=n_bins)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multiclass Brier score: ``mean_i sum_c (p_{i,c} - 1[c == y_i])^2``."""
    p, y = _check_probs_labels(probs, labels)
    n, c = p.shape
    one_hot = np.zeros((n, c), dtype=np.float64)
    one_hot[np.arange(n), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def classwise_ece(
    probs: np.ndarray, labels: np.ndarray, *, n_bins: int = DEFAULT_ECE_BINS
) -> float:
    """Classwise ECE: mean over classes ``c`` of binary equal-width ECE on ``p[:, c]`` vs
    ``y == c``."""
    p, y = _check_probs_labels(probs, labels)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    n_classes = p.shape[1]
    total = 0.0
    for c in range(n_classes):
        ece_c, _ = ece_ew_from_conf(p[:, c], y == c, n_bins=n_bins)
        total += ece_c
    return float(total / n_classes)


def _descending_tie_groups(
    confidence: np.ndarray, correct: np.ndarray
) -> list[tuple[int, int]]:
    """Group ``(confidence, correct)`` by exact confidence value descending.

    Returns ``[(group_size, group_wrong), ...]`` in descending confidence order.
    """
    # Sort descending by confidence; tie-grouping makes the output permutation-invariant.
    order = np.argsort(-confidence, kind="mergesort")
    sorted_conf = confidence[order]
    sorted_ok = correct[order]
    n = len(sorted_conf)
    groups: list[tuple[int, int]] = []
    i = 0
    while i < n:
        c_val = sorted_conf[i]
        j = i + 1
        while j < n and sorted_conf[j] == c_val:
            j += 1
        size = j - i
        wrong = int(size - int(sorted_ok[i:j].sum()))
        groups.append((size, wrong))
        i = j
    return groups


def aurc(
    confidence: np.ndarray | list[float], correct: np.ndarray | list[bool]
) -> float:
    """Area Under the Risk-Coverage Curve (AURC), permutation-invariant under confidence ties.

    Examples are ranked by confidence descending. Tied confidences share their group error rate
    across every step in the tie group, so AURC does not depend on arbitrary input ordering.
    """
    conf, ok = _check_conf_correct(confidence, correct)
    n = len(conf)
    groups = _descending_tie_groups(conf, ok)
    cum_err = 0.0
    risk_sum = 0.0
    k = 0
    for size, wrong in groups:
        per_step_err = wrong / size
        for _ in range(size):
            k += 1
            cum_err += per_step_err
            risk_sum += cum_err / k
    return float(risk_sum / n)


def e_aurc(
    confidence: np.ndarray | list[float], correct: np.ndarray | list[bool]
) -> float:
    """Excess AURC: ``AURC - AURC_opt`` using the exact finite-sample optimal AURC.

    Exact discrete ``AURC_opt`` ranks all correct predictions before all wrong predictions,
    guaranteeing ``e_aurc >= 0.0`` even at small ``n`` and ``e_aurc == 0.0`` for optimal ranking.
    """
    conf, ok = _check_conf_correct(confidence, correct)
    n = len(conf)
    a = aurc(conf, ok)
    total_wrong = int(n - int(ok.sum()))
    n_right = n - total_wrong
    opt_sum = 0.0
    for k in range(n_right + 1, n + 1):
        opt_sum += (k - n_right) / k
    opt = opt_sum / n
    diff = a - opt
    return 0.0 if diff < 0.0 and abs(diff) < 1e-15 else float(diff)


def coverage_at_risk(
    confidence: np.ndarray | list[float],
    correct: np.ndarray | list[bool],
    target_risk: float,
) -> float:
    """Maximum achievable coverage at selective risk ``<= target_risk``.

    Operating points are evaluated at unique confidence thresholds ``conf >= tau`` (processing
    tie groups from highest confidence to lowest), so tied predictions cannot be arbitrarily split.
    Returns ``0.0`` if no threshold achieves ``risk <= target_risk``.
    """
    conf, ok = _check_conf_correct(confidence, correct)
    if not math.isfinite(target_risk) or not (0.0 <= target_risk <= 1.0):
        raise ValueError(f"target_risk must be finite and in [0, 1], got {target_risk}")
    n = len(conf)
    groups = _descending_tie_groups(conf, ok)
    answered = 0
    wrong = 0
    best_answered = 0
    for size, group_wrong in groups:
        answered += size
        wrong += group_wrong
        if (wrong / answered) <= target_risk:
            best_answered = answered
    return float(best_answered / n)
