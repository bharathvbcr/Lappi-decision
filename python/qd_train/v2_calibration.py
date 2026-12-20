"""v2 validation recovery, calibration, and offline d1-ultra comparator reporting utilities.

Pure-Python / NumPy implementations mirroring the Rust contracts in
``crates/qd-heads/src/{metrics.rs, run.rs, decisions.rs}``:

* Stratified K-fold cross-fitted out-of-fold (OOF) splitter over train+val so every headline
  class reaches ``MIN_POSITIVES = 100`` for fixed-precision threshold fitting without touching
  held-out splits.
* Temperature scaling (NLL minimization), fixed-precision threshold fitting at ``[0.90, 0.80]``,
  and 15-equal-mass-bin ECE.
* Offline aggregate ``d1-ultra`` comparator reporting from local mode-0400 comparator JSONL
  records with zero paid API calls, written to a chain-verified ledger via
  ``qd_train.ledger.Ledger.append_flat``.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from qd_train.ledger import Ledger

MIN_POSITIVES: Final[int] = 100
TARGETS: Final[tuple[float, ...]] = (0.90, 0.80)
ECE_BINS: Final[int] = 15
COMPARATOR_AGGREGATE_KIND: Final[str] = "job-model-v2-d1-ultra-comparator-metrics"

CELLS: Final[tuple[tuple[str, str, str | None], ...]] = (
    ("test_time", "test_time", None),
    ("test_time/known_employer", "test_time", "known_employer"),
    ("test_time/new_employer", "test_time", "new_employer"),
    ("test_employer", "test_employer", None),
)


def stratified_oof_folds(
    labels: Sequence[int],
    n_options: int,
    *,
    k_folds: int = 5,
    seed: int = 20261111,
) -> list[int]:
    """Deterministically assign each row to a stratified fold in ``0..k_folds``.

    Preserves class proportions across folds so out-of-fold validation logits cover all
    train+val rows without leakage.
    """
    if k_folds < 2:
        raise ValueError(f"k_folds must be >= 2, got {k_folds}")
    if n_options < 2:
        raise ValueError(f"n_options must be >= 2, got {n_options}")
    if len(labels) < k_folds:
        raise ValueError(f"need at least {k_folds} rows for {k_folds}-fold OOF, got {len(labels)}")

    by_class: list[list[int]] = [[] for _ in range(n_options)]
    for idx, y in enumerate(labels):
        if not 0 <= y < n_options:
            raise ValueError(f"row {idx}: label {y} outside 0..{n_options}")
        by_class[y].append(idx)

    rng = random.Random(seed)
    folds = [-1] * len(labels)
    for cls_indices in by_class:
        shuffled = list(cls_indices)
        rng.shuffle(shuffled)
        for pos, row_idx in enumerate(shuffled):
            folds[row_idx] = pos % k_folds
    return folds


def validate_decidability(
    labels: Sequence[int],
    n_options: int,
    *,
    min_positives: int = MIN_POSITIVES,
) -> list[int]:
    """Return per-class positive counts and raise ValueError if any class is below min_positives."""
    counts = [0] * n_options
    for idx, y in enumerate(labels):
        if not 0 <= y < n_options:
            raise ValueError(f"row {idx}: label {y} outside 0..{n_options}")
        counts[y] += 1
    short = [(c, cnt) for c, cnt in enumerate(counts) if cnt < min_positives]
    if short:
        raise ValueError(
            f"validation classes below MIN_POSITIVES={min_positives}: {short}"
        )
    return counts


def _softmax(logits: np.ndarray, beta: float = 1.0) -> np.ndarray:
    scaled = logits * beta
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: Sequence[int]) -> tuple[float, float]:
    """Fit scalar temperature T (beta = 1/T) minimizing NLL on validation logits."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if z.ndim != 2 or len(z) == 0 or len(z) != len(y):
        raise ValueError("logits must be non-empty 2D array matching labels length")

    def nll(log_t: float) -> float:
        beta = math.exp(-log_t)
        scaled = z * beta
        m = np.max(scaled, axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.sum(np.exp(scaled - m), axis=1))
        chosen = scaled[np.arange(len(y)), y]
        return float(np.mean(lse - chosen))

    # Golden-section search over log(T) in [-3, 3] (T in ~[0.05, 20.09])
    lo, hi = -3.0, 3.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(80):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = nll(d)
    best_log_t = 0.5 * (lo + hi)
    t = math.exp(best_log_t)
    return t, 1.0 / t


def compute_ece(
    probs: Sequence[float],
    row_ids: Sequence[int],
    correct: Sequence[bool],
    *,
    n_bins: int = ECE_BINS,
) -> float | None:
    """15 equal-mass-bin ECE, tie-broken by row_id (matches crates/qd-heads/src/metrics.rs)."""
    n = len(probs)
    if n == 0:
        return None
    if len(row_ids) != n or len(correct) != n:
        raise ValueError("probs, row_ids, and correct must have equal length")
    order = sorted(range(n), key=lambda i: (probs[i], row_ids[i]))
    total = 0.0
    for b in range(n_bins):
        lo = (b * n) // n_bins
        hi = ((b + 1) * n) // n_bins
        if hi <= lo:
            continue
        idxs = order[lo:hi]
        conf = sum(probs[i] for i in idxs) / len(idxs)
        acc = sum(1.0 for i in idxs if correct[i]) / len(idxs)
        total += (len(idxs) / n) * abs(acc - conf)
    return total


def macro_f1(preds: Sequence[int], refs: Sequence[int], n_options: int) -> float:
    """Macro-averaged F1 over classes present in refs or preds."""
    if not preds:
        return float("nan")
    f1s: list[float] = []
    for c in range(n_options):
        tp = sum(1 for p, r in zip(preds, refs, strict=True) if p == c and r == c)
        fp = sum(1 for p, r in zip(preds, refs, strict=True) if p == c and r != c)
        fn = sum(1 for p, r in zip(preds, refs, strict=True) if p != c and r == c)
        if tp + fp + fn == 0:
            continue
        f1s.append((2.0 * tp) / (2.0 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else float("nan")


@dataclass(frozen=True)
class ThresholdEntry:
    option: int
    target: float
    val_positives: int
    threshold: float | None
    precision: float | None
    recall: float | None
    precision_unattainable_on_val: bool


def fit_class_thresholds(
    probs: np.ndarray,
    labels: Sequence[int],
    n_options: int,
    *,
    targets: Sequence[float] = TARGETS,
    min_positives: int = MIN_POSITIVES,
) -> list[ThresholdEntry]:
    """Fit fixed-precision thresholds on top-1 predictions for every (option, target).

    Matches ``qd_train::posting_head::metrics::class_threshold`` semantics:
    a class needs ``>= min_positives`` validation positives to fit a threshold,
    otherwise ``precision_unattainable_on_val`` is True.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    top1 = np.argmax(p, axis=1)
    top1_prob = p[np.arange(len(y)), top1]

    entries: list[ThresholdEntry] = []
    for opt in range(n_options):
        val_pos = int(np.sum(y == opt))
        # Candidate rows where top-1 is `opt`, sorted by calibrated prob descending
        mask = top1 == opt
        cand_probs = top1_prob[mask]
        cand_hits = (y[mask] == opt).astype(np.int64)
        order = np.argsort(-cand_probs, kind="mergesort")
        s_probs = cand_probs[order]
        s_hits = cand_hits[order]

        for target in targets:
            if val_pos < min_positives or len(s_probs) == 0:
                entries.append(
                    ThresholdEntry(
                        option=opt,
                        target=float(target),
                        val_positives=val_pos,
                        threshold=None,
                        precision=None,
                        recall=None,
                        precision_unattainable_on_val=True,
                    )
                )
                continue

            best_recall = -1.0
            best_th: float | None = None
            best_prec: float | None = None
            cum_correct = 0
            n_cand = len(s_probs)
            i = 0
            while i < n_cand:
                th = float(s_probs[i])
                # Include all ties at threshold `th`
                while i < n_cand and float(s_probs[i]) == th:
                    cum_correct += int(s_hits[i])
                    i += 1
                answered = i
                prec = cum_correct / answered
                rec = cum_correct / val_pos
                if prec >= target and rec >= best_recall:
                    best_recall = rec
                    best_th = th
                    best_prec = prec

            entries.append(
                ThresholdEntry(
                    option=opt,
                    target=float(target),
                    val_positives=val_pos,
                    threshold=best_th,
                    precision=best_prec,
                    recall=best_recall if best_th is not None else None,
                    precision_unattainable_on_val=best_th is None,
                )
            )
    return entries


def calibrate_slot(
    logits: np.ndarray,
    labels: Sequence[int],
    n_options: int,
    *,
    targets: Sequence[float] = TARGETS,
    min_positives: int = MIN_POSITIVES,
) -> dict[str, Any]:
    """Calibrate one slot's logits: temperature, calibrated ECE, macro-F1, and thresholds."""
    t, beta = fit_temperature(logits, labels)
    probs = _softmax(np.asarray(logits, dtype=np.float64), beta=beta)
    preds = [int(x) for x in np.argmax(probs, axis=1)]
    top1_p = [float(probs[i, preds[i]]) for i in range(len(preds))]
    correct = [preds[i] == labels[i] for i in range(len(preds))]
    ece_cal = compute_ece(top1_p, list(range(len(preds))), correct)
    mf1 = macro_f1(preds, labels, n_options)
    thresholds = fit_class_thresholds(
        probs, labels, n_options, targets=targets, min_positives=min_positives
    )
    unattainable = sum(1 for entry in thresholds if entry.precision_unattainable_on_val)
    return {
        "temperature": t,
        "beta": beta,
        "ece_cal": ece_cal,
        "macro_f1": mf1,
        "precision_unattainable_on_val": unattainable,
        "thresholds": [
            {
                "option": e.option,
                "target": e.target,
                "val_positives": e.val_positives,
                "threshold": e.threshold,
                "precision": e.precision,
                "recall": e.recall,
                "precision_unattainable_on_val": e.precision_unattainable_on_val,
            }
            for e in thresholds
        ],
    }


def _parse_d1_reading(raw: Any) -> int | str:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    if raw in ("uncovered", "ambiguous"):
        return str(raw)
    raise ValueError(f"unknown d1 reading: {raw!r}")


def _parse_d1_confidence(obj: Mapping[str, Any]) -> float | None:
    for key in ("d1_p", "d1_confidence"):
        if key in obj and obj[key] is not None:
            val = obj[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"invalid {key}: {val!r}")
            fval = float(val)
            if not math.isfinite(fval) or not 0.0 <= fval <= 1.0:
                raise ValueError(f"{key} out of [0, 1]: {fval}")
            return fval
    return None


def report_d1_ultra_offline(
    comparator_files: Mapping[str, Path],
    slot_options: Mapping[str, int],
    *,
    out_ledger: Path | None = None,
) -> list[dict[str, Any]]:
    """Compute aggregate d1-ultra macro-F1 and ECE from local mode-0400 comparator records.

    Makes zero network or paid API calls. Emits aggregate-only rows (never per-row keys, texts,
    or predictions) and optionally appends them to a chain-verified ledger file.
    """
    parsed_sets: dict[str, list[dict[str, Any]]] = {}
    for set_name, path in sorted(comparator_files.items()):
        records: list[dict[str, Any]] = []
        for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            records.append(
                {
                    "row": int(obj["row"]),
                    "slot": str(obj["slot"]),
                    "stratum": obj.get("stratum"),
                    "reference": int(obj["reference"]),
                    "d1": _parse_d1_reading(obj["d1"]),
                    "d1_p": _parse_d1_confidence(obj),
                }
            )
            if records[-1]["row"] < 0:
                raise ValueError(f"{path}:{lineno}: negative row index")
        parsed_sets[set_name] = records

    rows_out: list[dict[str, Any]] = []
    for slot, n_options in slot_options.items():
        cells_out: list[dict[str, Any]] = []
        for cell_name, set_name, stratum_filter in CELLS:
            if set_name not in parsed_sets:
                continue
            recs = [
                r
                for r in parsed_sets[set_name]
                if r["slot"] == slot
                and (stratum_filter is None or r["stratum"] == stratum_filter)
            ]
            preds: list[int] = []
            refs: list[int] = []
            uncovered = 0
            ambiguous = 0
            ece_probs: list[float] = []
            ece_ids: list[int] = []
            ece_hits: list[bool] = []
            for r in recs:
                d1 = r["d1"]
                if isinstance(d1, int):
                    preds.append(d1)
                    refs.append(r["reference"])
                    if r["d1_p"] is not None:
                        ece_probs.append(r["d1_p"])
                        ece_ids.append(r["row"])
                        ece_hits.append(d1 == r["reference"])
                elif d1 == "uncovered":
                    uncovered += 1
                else:
                    ambiguous += 1
            mf1 = macro_f1(preds, refs, n_options) if preds else None
            ece_val = compute_ece(ece_probs, ece_ids, ece_hits) if ece_probs else None
            cells_out.append(
                {
                    "cell": cell_name,
                    "n": len(recs),
                    "covered": len(preds),
                    "uncovered": uncovered,
                    "ambiguous": ambiguous,
                    "coverage": (len(preds) / len(recs)) if recs else None,
                    "macro_f1": mf1 if (mf1 is not None and math.isfinite(mf1)) else None,
                    "ece": ece_val,
                    "ece_rows": len(ece_probs),
                    "ece_status": (
                        "computed" if ece_val is not None else "unavailable_no_probabilities"
                    ),
                }
            )
        row = {
            "kind": COMPARATOR_AGGREGATE_KIND,
            "family": f"career.jd_{slot}",
            "comparator": "d1-ultra",
            "slot": slot,
            "paid_api_calls": 0,
            "cost_usd": 0.0,
            "cells": cells_out,
            "note": (
                "offline aggregate d1-ultra comparator metrics from local mode-0400 records; "
                "zero paid API spend"
            ),
        }
        rows_out.append(row)

    if out_ledger is not None:
        led = Ledger(out_ledger)
        for row in rows_out:
            led.append_flat(row)

    return rows_out
