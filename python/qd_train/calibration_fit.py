"""Fitting the calibration table that ``qd-runtime`` serves.

``GAP-RT-CALIBRATION-NOT-FITTED``: ``crates/qd-runtime/src/calibration.rs`` ships
``CalibrationTable::reference()``, named ``"reference-uncalibrated-v1"``, with
``temperature`` pinned at ``1.0``, ``conformal_quantile`` hand-set to ``0.5 / rows`` and
``noul_margin`` hand-set to ``0.02``. Those are placeholders, and the name says so. This
module fits them from held-out data and emits exactly the shape that table deserialises.

It also implements ``ece``, which ``qd_train.ledger`` has listed as a **gate** since the
schema was written while nothing in the repo computed it. A gate whose number no code
produces is a gate that gets filled in by hand.

Why this matters beyond housekeeping: the nearest comparable system
(``AUDIT/prior-art-jev-nimble-2026-09-19.md``) explicitly disclaims calibration — softmax,
temperature fixed at 1.0, and a README warning that 0.9 does not mean right 90% of the
time. Calibrated abstention is the differentiator, and right now ours is *also* unfitted.

## Three quantities, two names — read this before touching the conversion

This is the fifth instance in this repo of "one name, two quantities, both sides green"
(after ``GAP-RT-WIRE-CONTEXT-ENCODING``, ``GAP-SCHEMA-LABEL-SET-HASH-TWO-MEANINGS``, the S2
parity gate, and the span gold/candidate pair). It is latent rather than live only because
nothing fits the table yet — this module is what would have made it live.

Three distinct numbers are in play, and two of them are called a "threshold":

1. **Nonconformity quantile** ``q̂`` — what
   :func:`qd_train.eval_harness.split_conformal_threshold` returns. Its score is
   ``1 - p(true class)``, so ``q̂`` lives on the *nonconformity* scale and is **small** for
   a good model (around ``alpha``).
2. **Probability cutoff** ``1 - q̂`` — what ``CalibrationEntry.conformal_quantile`` means in
   Rust: *"rows at or above this calibrated probability enter the set"*, implemented as
   ``p >= entry.conformal_quantile``. It is **large** for a good model.
3. **Margin** ``p_top - p_second`` — the reported ``score``, and the basis for
   ``noul_margin``. Not either of the above, and not entropy.

``split_conformal_threshold``'s own docstring says it thresholds "on the *margin*", while
its body computes ``1 - p(true class)``. That is (1) described as (3).

The trap: ``conformal_quantile = split_conformal_threshold(...)`` is the obvious line to
write, and it is wrong by ``1 - x``. **Which way it breaks depends on the model**, measured
on synthetic data in ``test_calibration_fit.py`` at ``alpha = 0.1`` (target coverage 0.90):

=================  =====  ==========================================================
accuracy            ``q̂``  effect of using ``q̂`` as the cutoff
=================  =====  ==========================================================
0.618               0.86   sets collapse; coverage **0.093**
0.888               0.55   coverage 0.859, just under the target
0.927               0.37   sets widen; coverage 0.947, and far less informative
=================  =====  ==========================================================

``q̂`` is the quantile of ``1 - p(true class)``, so it is large exactly when the model is
weak. A strong model drives it below ``0.5`` and the error flips from under-covering to
over-covering.

**The worst case is neither end.** At ``q̂ = 0.5`` the two scales coincide and the bug has
*no effect at all*. A test fixture that happens to sit near that accuracy passes with the
bug fully present — which is why the regression test below pins both regimes rather than
picking one.

:func:`probability_cutoff_from_nonconformity` is the only supported conversion, and
:func:`fit_entry` takes the nonconformity quantile rather than a ready-made cutoff so that
a caller holding ``q̂`` cannot skip it.
"""

from __future__ import annotations

import functools
import math
import operator
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .eval_metrics import (
    DEFAULT_ECE_BINS,
    brier_score,
    classwise_ece,
    ece_em,
    ece_ew,
    maximum_calibration_error,
)
from .schema_mirror import CHOICE, MAX_OPTIONS, MIN_OPTIONS, RESERVED_NOUL_ROWS, SCORE, SPAN
from .tristate import NotRun, Ran, TriState

__all__ = [
    "ABSTAIN_ALL_NOUL_MARGIN",
    "CHOICE",
    "MAX_OPTIONS",
    "MIN_OPTIONS",
    "RESERVED_NOUL_ROWS",
    "SCORE",
    "SPAN",
    "WILSON_Z",
    "CalibrationEntryFit",
    "brier_state",
    "calibrate_coral",
    "classwise_ece_state",
    "coral_ordinal_loss_numpy",
    "disjoint_three_way_split",
    "ece_em_state",
    "ece_gate",
    "expected_calibration_error",
    "family_letters_key",
    "fit_entry",
    "fit_noul_margin",
    "fit_span_temperature",
    "fit_table",
    "fit_temperature",
    "fit_temperature_coral",
    "letters_key",
    "mce_state",
    "probability_cutoff_from_nonconformity",
    "wilson_lower_bound",
]

#: One-sided 95% normal quantile (``Phi^{-1}(0.95)``) for :func:`wilson_lower_bound`.
WILSON_Z: float = 1.6448536269514722
#: Abstain-all sentinel for ``noul_margin`` (``> 1.0``), returned when no threshold satisfies
#: the finite-sample precision lower bound.
ABSTAIN_ALL_NOUL_MARGIN: float = 2.0


def disjoint_three_way_split(n: int) -> tuple[list[int], list[int], list[int]]:
    """Partition ``0..n`` into three deterministic, order-preserving, disjoint subsets
    ``(temp_idx, margin_idx, conformal_idx)`` matching Rust's ``disjoint_three_way_split``."""
    if n < 3:
        raise ValueError(
            f"need at least 3 rows for disjoint temperature, margin, and conformal splits, got {n}"
        )
    temp: list[int] = []
    margin: list[int] = []
    conformal: list[int] = []
    for i in range(n):
        r = i % 3
        if r == 0:
            temp.append(i)
        elif r == 1:
            margin.append(i)
        else:
            conformal.append(i)
    return temp, margin, conformal


def wilson_lower_bound(successes: int, trials: int, z: float = WILSON_Z) -> float:
    """Finite-sample Wilson score lower confidence bound, bit-exact with Rust."""
    if trials == 0:
        return 0.0
    n = float(trials)
    p = float(successes) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - half) / denom)


def family_letters_key(family: str, kind: str, rows: int) -> str:
    """Canonical per-family table key ``"{family}|{kind}:{rows}"``, matching Rust."""
    if not family:
        raise ValueError("family must be non-empty")
    return f"{family}|{letters_key(kind, rows)}"


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def calibrate_coral(
    logits: Sequence[float], temperature: float, conformal_quantile: float = 1.0
) -> tuple[list[float], int, float, list[int]]:
    """Bit-exact Python mirror of Rust's ``calibration::calibrate_coral``."""
    if len(logits) < 3:
        raise ValueError(
            f"CORAL score slot needs at least 3 rows (2 bins + noul), got {len(logits)}"
        )
    noul_row = len(logits) - RESERVED_NOUL_ROWS
    scaled = [float(v) / temperature for v in logits]
    q: list[float] = []
    running = _sigmoid(scaled[0])
    q.append(running)
    for s in scaled[1:noul_row]:
        running = min(running, _sigmoid(s))
        q.append(running)
    p_raw: list[float] = [max(0.0, q[j] - q[j + 1]) for j in range(noul_row - 1)]
    p_raw.append(max(0.0, q[noul_row - 1]))
    p_raw.append(_sigmoid(scaled[noul_row]))
    total = functools.reduce(operator.add, p_raw)
    probs = [p / total for p in p_raw]
    top = 0
    for i, p in enumerate(probs):
        if p > probs[top]:
            top = i
    second = 0.0
    for i, p in enumerate(probs):
        if i != top and p > second:
            second = p
    members = [i for i, p in enumerate(probs) if p >= conformal_quantile]
    return probs, top, probs[top] - second, members


def coral_ordinal_loss_numpy(logits: np.ndarray, targets: np.ndarray) -> float:
    """Pure-NumPy cumulative CORAL binary cross-entropy loss over ``[N, K + 1]`` logits.

    Column ``K`` is the reserved ``noul`` row. For ordinal target ``y < K``, cumulative targets
    are ``t[j] = 1`` for ``j <= y`` and ``0`` for ``j > y``, with ``t[K] = 0``. For ``y == K``
    (abstain), ``t[0..K] = 0`` and ``t[K] = 1``.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] < 3:
        raise ValueError(f"logits must be [N, K+1] with N >= 1 and K >= 2, got {z.shape}")
    if y.shape != (z.shape[0],):
        raise ValueError(f"targets shape {y.shape} does not match {z.shape[0]} rows")
    noul_row = z.shape[1] - 1
    if int(y.min()) < 0 or int(y.max()) > noul_row:
        raise ValueError(f"targets out of range [0, {noul_row}]")
    cols = np.arange(noul_row, dtype=np.int64)[None, :]
    is_noul = y == noul_row
    ord_t = ((~is_noul)[:, None] & (cols <= y[:, None])).astype(np.float64)
    t = np.concatenate([ord_t, is_noul[:, None].astype(np.float64)], axis=1)
    # Numerically stable BCE with logits: max(z, 0) - z * t + log(1 + exp(-|z|))
    bce = np.maximum(z, 0.0) - z * t + np.log1p(np.exp(-np.abs(z)))
    return float(bce.mean())

# The schema constants are imported from `qd_train.schema_mirror` and re-exported through
# `__all__` above, so existing `from .calibration_fit import CHOICE` sites keep working.
# `test_schema_mirror.py` pins every one of them against schema.rs.


def letters_key(kind: str, rows: int) -> str:
    """The Rust table's key: ``letters_key`` in calibration.rs is ``"{kind}:{rows}"``.

    ``rows`` is the **total decode rows including the reserved noul row**
    (``schema.rs:114``: ``options.len() + RESERVED_NOUL_ROWS``), not the number of named
    options. Passing the named count silently fits the wrong entry, and every lookup for
    the real shape then refuses with ``CalibrationEntryMissing`` — which at least fails
    loudly, unlike the conformal-scale bug above.
    """
    if kind not in (CHOICE, SCORE):
        raise ValueError(f"letters_key is for choice/score only, got {kind!r}; span has one entry")
    if rows < MIN_OPTIONS + RESERVED_NOUL_ROWS:
        raise ValueError(f"rows={rows} is below the minimum {MIN_OPTIONS} options plus noul")
    return f"{kind}:{rows}"


def _check_probs(probs: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    if p.ndim != 2 or p.shape[0] == 0:
        raise ValueError(f"probs must be 2-D and non-empty, got shape {p.shape}")
    if p.shape[0] != y.shape[0]:
        raise ValueError(f"probs/labels length mismatch: {p.shape[0]} vs {y.shape[0]}")
    if not np.isfinite(p).all():
        raise ValueError("probs contain a non-finite value")
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError(f"labels out of range for {p.shape[1]} columns")
    return p, y


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, *, n_bins: int = DEFAULT_ECE_BINS
) -> tuple[float, int]:
    """Equal-width binned ECE (``ece_ew15``) over top-class confidence, and populated bins.

    Canonical gated ECE metric. Delegates to :func:`qd_train.eval_metrics.ece_ew`.
    """
    return ece_ew(probs, labels, n_bins=n_bins)


def ece_gate(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    threshold: float = 0.05,
    n_bins: int = DEFAULT_ECE_BINS,
    min_samples: int = 100,
) -> TriState:
    """The canonical gated ``ece`` (``ece_ew15``, 15 equal-width bins).

    Refuses rather than reports below ``min_samples``: an ECE over a handful of examples is
    dominated by binning noise, and a small-sample number that clears the bar is exactly
    the "approved means unexamined" failure the repo rules name.
    """
    p, y = _check_probs(probs, labels)
    n = len(y)
    if n < min_samples:
        return NotRun(
            reason=(
                f"ECE needs at least {min_samples} examples to be meaningful; got {n}. "
                "A binned calibration error over a small sample measures the binning."
            )
        )
    ece, populated = expected_calibration_error(p, y, n_bins=n_bins)
    return Ran(
        passed=ece <= threshold,
        value=ece,
        n=n,
        n_total=n,
        detail=(
            f"ECE {ece:.4f} against a {threshold:.4f} bar, {n_bins} bins of which "
            f"{populated} carried mass (ece_ew{n_bins}, equal-width canonical gated ECE)"
        ),
    )


def ece_em_state(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
    min_samples: int = 100,
) -> TriState:
    """Report-only equal-mass (quantile) binned ECE (``ece_em15``)."""
    p, y = _check_probs(probs, labels)
    n = len(y)
    if n < min_samples:
        return NotRun(
            reason=(
                f"ece_em{n_bins} needs at least {min_samples} examples to be meaningful; got {n}. "
                "A binned calibration error over a small sample measures the binning."
            )
        )
    value, populated = ece_em(p, y, n_bins=n_bins)
    return Ran(
        passed=True,
        value=value,
        n=n,
        n_total=n,
        detail=(
            f"ece_em{n_bins} {value:.4f}, {n_bins} equal-mass bins of which "
            f"{populated} carried mass (report-only; canonical gate uses ece_ew{n_bins})"
        ),
    )


def mce_state(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
    min_samples: int = 100,
) -> TriState:
    """Report-only Maximum Calibration Error (MCE) over equal-width bins."""
    p, y = _check_probs(probs, labels)
    n = len(y)
    if n < min_samples:
        return NotRun(
            reason=(
                f"MCE needs at least {min_samples} examples to be meaningful; got {n}. "
                "A binned calibration error over a small sample measures the binning."
            )
        )
    value, populated = maximum_calibration_error(p, y, n_bins=n_bins)
    return Ran(
        passed=True,
        value=value,
        n=n,
        n_total=n,
        detail=(
            f"MCE {value:.4f} over {n_bins} equal-width bins of which "
            f"{populated} carried mass (report-only)"
        ),
    )


def brier_state(probs: np.ndarray, labels: np.ndarray) -> TriState:
    """Report-only multiclass Brier score (proper scoring rule; no binning floor needed)."""
    p, y = _check_probs(probs, labels)
    n = len(y)
    value = brier_score(p, y)
    return Ran(
        passed=True,
        value=value,
        n=n,
        n_total=n,
        detail=f"multiclass Brier score {value:.4f} over {n} examples (report-only)",
    )


def classwise_ece_state(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
    min_samples: int = 100,
) -> TriState:
    """Report-only classwise ECE over equal-width bins."""
    p, y = _check_probs(probs, labels)
    n = len(y)
    if n < min_samples:
        return NotRun(
            reason=(
                f"classwise ECE needs at least {min_samples} examples to be meaningful; got {n}. "
                "A binned calibration error over a small sample measures the binning."
            )
        )
    value = classwise_ece(p, y, n_bins=n_bins)
    return Ran(
        passed=True,
        value=value,
        n=n,
        n_total=n,
        detail=(
            f"classwise ECE {value:.4f} across {p.shape[1]} classes, "
            f"{n_bins} equal-width bins (report-only)"
        ),
    )


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    lo: float = 0.05,
    hi: float = 20.0,
    iters: int = 200,
) -> float:
    """Temperature that minimises held-out NLL, by ternary search on ``log T``.

    Dependency-free on purpose: scipy is present in this venv but is not a declared
    dependency of the package, and a one-dimensional bounded search is 20 lines.

    The search is on ``log T`` because the NLL is far closer to symmetric there — halving
    and doubling the temperature are the comparable perturbations, not ``+-0.5``.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    if z.ndim != 2 or z.shape[0] == 0:
        raise ValueError(f"logits must be 2-D and non-empty, got shape {z.shape}")
    if z.shape[0] != y.shape[0]:
        raise ValueError(f"logits/labels length mismatch: {z.shape[0]} vs {y.shape[0]}")
    if not np.isfinite(z).all():
        raise ValueError("logits contain a non-finite value")
    if not 0.0 < lo < hi:
        raise ValueError(f"need 0 < lo < hi, got lo={lo} hi={hi}")

    rows = np.arange(len(y))

    def nll(t: float) -> float:
        s = z / t
        s = s - s.max(axis=1, keepdims=True)
        return float(-(s[rows, y] - np.log(np.exp(s).sum(axis=1))).mean())

    a, b = math.log(lo), math.log(hi)
    for _ in range(iters):
        m1, m2 = a + (b - a) / 3.0, b - (b - a) / 3.0
        if nll(math.exp(m1)) < nll(math.exp(m2)):
            b = m2
        else:
            a = m1
    return float(math.exp((a + b) / 2.0))


def fit_temperature_coral(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    lo: float = 0.05,
    hi: float = 20.0,
    iters: int = 200,
) -> float:
    """Temperature that minimises held-out CORAL NLL, by ternary search on ``log T``.

    Bit-exact parity oracle for Rust's ``calibration_fit::fit_temperature_coral``. Uses
    :func:`calibrate_coral` probabilities and clamps gold probabilities with
    ``sys.float_info.min`` (matching Rust ``f64::MIN_POSITIVE``) so zero-mass bins from
    monotone projection never produce ``-inf`` or ``NaN``.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    if z.ndim != 2 or z.shape[0] == 0:
        raise ValueError(f"logits must be 2-D and non-empty, got shape {z.shape}")
    if z.shape[1] < 3:
        raise ValueError(
            f"CORAL score slot needs at least 3 rows (2 bins + noul), got {z.shape[1]}"
        )
    if z.shape[0] != y.shape[0]:
        raise ValueError(f"logits/labels length mismatch: {z.shape[0]} vs {y.shape[0]}")
    if not np.isfinite(z).all():
        raise ValueError("logits contain a non-finite value")
    if int(y.min()) < 0 or int(y.max()) >= z.shape[1]:
        raise ValueError(f"labels out of range for {z.shape[1]} columns")
    if not 0.0 < lo < hi:
        raise ValueError(f"need 0 < lo < hi, got lo={lo} hi={hi}")

    min_positive = sys.float_info.min

    def nll(t: float) -> float:
        per_row = np.empty(len(y), dtype=np.float64)
        for i in range(len(y)):
            probs, _, _, _ = calibrate_coral(z[i], t)
            per_row[i] = math.log(max(probs[int(y[i])], min_positive))
        return float(-per_row.mean())

    a, b = math.log(lo), math.log(hi)
    for _ in range(iters):
        m1, m2 = a + (b - a) / 3.0, b - (b - a) / 3.0
        if nll(math.exp(m1)) < nll(math.exp(m2)):
            b = m2
        else:
            a = m1
    return float(math.exp((a + b) / 2.0))


def fit_span_temperature(
    start: list[np.ndarray],
    end: list[np.ndarray],
    gold_start: list[int],
    gold_end: list[int],
    *,
    lo: float = 0.05,
    hi: float = 20.0,
    iters: int = 200,
) -> float:
    """The span entry's temperature: :func:`fit_temperature`'s search over ragged rows.

    A span slot's rows are one per line start plus the abstention, so each row is as wide as
    its context has lines and no 2-D array holds them. One temperature serves both pointers
    (``answer.rs`` reads both through the table's one span entry), so the NLL is the mean over
    ``2n`` pointer rows interleaved ``start_0, end_0, start_1, ...``, each at its own gold --
    the same per-row arithmetic as :func:`fit_temperature`'s ``nll``, row by row. Written for
    ``GAP-CALIB-SPAN-NOT-FITTABLE-FROM-VERDICTS``; ``qd-calib-fit``'s ``fit_span_temperature``
    is the Rust owner this pins.
    """
    if not (len(start) == len(end) == len(gold_start) == len(gold_end)) or not start:
        raise ValueError("start/end/gold_start/gold_end must be equal-length and non-empty")
    pairs: list[tuple[np.ndarray, int, np.ndarray, int]] = []
    for s, e, gs, ge in zip(start, end, gold_start, gold_end, strict=True):
        zs = np.asarray(s, dtype=np.float64)
        ze = np.asarray(e, dtype=np.float64)
        for z, g in ((zs, gs), (ze, ge)):
            if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all():
                raise ValueError("each pointer row must be 1-D, finite, with at least 2 rows")
            if not 0 <= int(g) < len(z):
                raise ValueError(f"gold row {g} is outside {len(z)} pointer rows")
        pairs.append((zs, int(gs), ze, int(ge)))
    if not 0.0 < lo < hi:
        raise ValueError(f"need 0 < lo < hi, got lo={lo} hi={hi}")

    def nll(t: float) -> float:
        per_example = np.empty(len(pairs), dtype=np.float64)
        for i, (zs, gs, ze, ge) in enumerate(pairs):
            ss = zs / t
            ss = ss - ss.max()
            ll_s = ss[gs] - np.log(np.exp(ss).sum())
            se = ze / t
            se = se - se.max()
            ll_e = se[ge] - np.log(np.exp(se).sum())
            per_example[i] = ll_s + ll_e
        return float(-per_example.mean())

    a, b = math.log(lo), math.log(hi)
    for _ in range(iters):
        m1, m2 = a + (b - a) / 3.0, b - (b - a) / 3.0
        if nll(math.exp(m1)) < nll(math.exp(m2)):
            b = m2
        else:
            a = m1
    return float(math.exp((a + b) / 2.0))


def probability_cutoff_from_nonconformity(q_hat: float) -> float:
    """Convert a nonconformity quantile to the probability cutoff Rust expects.

    The **only** supported bridge between
    :func:`qd_train.eval_harness.split_conformal_threshold` and
    ``CalibrationEntry.conformal_quantile``. See this module's docstring for why writing
    ``conformal_quantile = split_conformal_threshold(...)`` is both the obvious line and a
    silent over-coverage bug.
    """
    if not (isinstance(q_hat, (int, float)) and math.isfinite(q_hat)):
        raise ValueError(f"nonconformity quantile must be a finite number, got {q_hat!r}")
    if not 0.0 <= q_hat <= 1.0:
        raise ValueError(f"nonconformity quantile must be in [0, 1], got {q_hat}")
    return 1.0 - float(q_hat)


def fit_noul_margin(
    margins: np.ndarray, correct: np.ndarray, *, target_precision: float = 0.95
) -> float:
    """Smallest margin at which the retained set's Wilson lower bound reaches ``target_precision``.

    When no threshold satisfies the finite-sample Wilson score lower confidence bound at
    :data:`WILSON_Z`, returns :data:`ABSTAIN_ALL_NOUL_MARGIN` (``> 1.0``) so the runtime abstains
    on every row instead of retaining a single noisy maximum-margin row.
    """
    m = np.asarray(margins, dtype=np.float64)
    c = np.asarray(correct, dtype=bool)
    if m.ndim != 1 or len(m) == 0:
        raise ValueError(f"margins must be 1-D and non-empty, got shape {m.shape}")
    if len(m) != len(c):
        raise ValueError(f"margins/correct length mismatch: {len(m)} vs {len(c)}")
    if not np.isfinite(m).all():
        raise ValueError("margins contain a non-finite value")
    if not 0.0 < target_precision <= 1.0:
        raise ValueError(f"target_precision must be in (0, 1], got {target_precision}")

    for thr in np.unique(m):
        keep = m >= thr
        kept = int(keep.sum())
        if kept > 0 and wilson_lower_bound(int(c[keep].sum()), kept, WILSON_Z) >= target_precision:
            return float(thr)
    return ABSTAIN_ALL_NOUL_MARGIN


@dataclass(frozen=True, slots=True)
class CalibrationEntryFit:
    """One fitted entry, field-for-field with Rust's ``CalibrationEntry``.

    Field names and ranges match ``calibration.rs`` so that :meth:`to_json` deserialises
    there directly. ``CalibrationEntry::validate`` rejects a non-finite or non-positive
    temperature, ``conformal_quantile`` outside ``[0, 1]``, and negative or non-finite
    ``noul_margin`` (accepting ``> 1.0`` abstain-all sentinels).
    """

    temperature: float
    conformal_quantile: float
    noul_margin: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.temperature) and self.temperature > 0.0):
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")
        if not (math.isfinite(self.conformal_quantile) and 0.0 <= self.conformal_quantile <= 1.0):
            raise ValueError(
                f"conformal_quantile must be finite and in [0, 1], got {self.conformal_quantile}"
            )
        if not (math.isfinite(self.noul_margin) and self.noul_margin >= 0.0):
            raise ValueError(f"noul_margin must be finite and >= 0, got {self.noul_margin}")

    def to_json(self) -> dict[str, float]:
        return {
            "temperature": self.temperature,
            "conformal_quantile": self.conformal_quantile,
            "noul_margin": self.noul_margin,
        }


def fit_entry(
    *,
    temperature: float,
    nonconformity_quantile: float,
    noul_margin: float,
) -> CalibrationEntryFit:
    """Build one entry, converting the conformal threshold to Rust's scale on the way in.

    Takes ``nonconformity_quantile`` rather than a ready-made ``conformal_quantile``
    precisely so the conversion cannot be skipped by a caller who has ``q̂`` in hand and
    assumes the names line up.
    """
    return CalibrationEntryFit(
        temperature=temperature,
        conformal_quantile=probability_cutoff_from_nonconformity(nonconformity_quantile),
        noul_margin=noul_margin,
    )


def fit_table(
    name: str,
    letters: dict[tuple[str, int], CalibrationEntryFit],
    span: CalibrationEntryFit | None = None,
    by_family: dict[tuple[str, str, int], CalibrationEntryFit] | None = None,
    by_slot: dict[str, CalibrationEntryFit] | None = None,
) -> dict[str, object]:
    """Assemble the JSON ``CalibrationTable`` deserialises from.

    ``span`` is a single entry, not one per row count: a span slot's row count is the
    context's line count and cannot be enumerated (``calibration.rs``). Leaving it ``None``
    means a span request refuses with ``CalibrationEntryMissing``, which is the correct
    outcome for a table that was never fitted for spans — not a default.
    """
    if not name:
        raise ValueError("a calibration table must be named; the name is what a hash pins")
    out: dict[str, dict[str, float]] = {}
    for (kind, rows), entry in letters.items():
        out[letters_key(kind, rows)] = entry.to_json()
    table: dict[str, object] = {
        "name": name,
        "letters": dict(sorted(out.items())),
        "span": None if span is None else span.to_json(),
    }
    if by_family:
        fam_out: dict[str, dict[str, float]] = {}
        for (family, kind, rows), entry in by_family.items():
            fam_out[family_letters_key(family, kind, rows)] = entry.to_json()
        table["by_family"] = dict(sorted(fam_out.items()))
    if by_slot:
        table["by_slot"] = dict(sorted((slot, entry.to_json()) for slot, entry in by_slot.items()))
    return table
