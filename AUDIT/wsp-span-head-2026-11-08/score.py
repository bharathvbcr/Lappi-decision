"""Score every arm of campaign/wsp-span-head-preregistered.json offline, from the feature cache.

Throwaway analysis (house Python policy, category 3): it never ships.

The tower is untouched by every arm, so each arm's verdict on a row is a function of the cached
query state q and candidate states C alone:  start/end scores = C @ (W q), abstention =
(W q) . a, the abstention appended last (serving_scores' layout), argmax first-max. The verdict
rule is tools/real_ft_run.py ``_decode``'s: abstained iff either pointer picks the abstention;
correct iff abstained == expected and (expected or both pointers exact).

Validity gate (pre-registered): offline A0 and A1 must reproduce the live tops the extraction
decoded on device on >= 99.9% of val rows, or every result is void.

Usage:  score.py --val CACHE_DIR [--dose CACHE_DIR] --out RESULT.json
Without --dose, A4 is reported not_run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

REPO = Path("/Users/bharath/Code/research/Lappi-decision")
PREREG = REPO / "campaign" / "wsp-span-head-preregistered.json"
AVG = "/Users/bharath/qd-campaign/preview-2026-10-05/v5-avg/v5-avg-s0-4.safetensors"
S1 = ("/Users/bharath/qd-campaign/weights-2026-10-05/v5-seed1/"
      "epoch-seed1-cuda-step12176.259933b9cac3ad67.safetensors")
SEED = 20261108
ALPHAS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
N_BOOT = 10_000
CELL_DROP_LIMIT = 0.02
VALIDITY_MIN = 0.999
SIDES = ("start", "end")


def load_head(path: str, fmt: str) -> dict[str, torch.Tensor]:
    out = {}
    with safe_open(path, "pt") as f:
        for side in SIDES:
            out[f"W_{side}"] = f.get_tensor(fmt.format(f"{side}_proj.weight")).double()
            out[f"a_{side}"] = f.get_tensor(fmt.format(f"abstain_{side}")).double()
    return out


def build_arms() -> dict[str, dict[str, torch.Tensor]]:
    avg = load_head(AVG, "span_head.{}")
    s1 = load_head(S1, "model_state['span_head']['{}']")
    gen = torch.Generator().manual_seed(SEED)
    arms: dict[str, dict[str, torch.Tensor]] = {
        "A0_shipped": dict(avg), "A1_transplant": dict(s1),
    }
    a2, a3, c1 = dict(avg), dict(avg), dict(avg)
    for side in SIDES:
        W_bar, a_bar = avg[f"W_{side}"], avg[f"a_{side}"]
        a2[f"a_{side}"] = 5.0 * a_bar
        u1 = s1[f"W_{side}"].T @ s1[f"a_{side}"]
        a3[f"a_{side}"] = torch.linalg.solve(W_bar.T, u1)
        r = torch.randn(a_bar.shape[0], generator=gen, dtype=torch.float64)
        c1[f"a_{side}"] = a_bar + 4.0 * a_bar.norm() * (r / r.norm())
    arms["A2_theory"], arms["A3_readout_restore"], arms["C1_random_control"] = a2, a3, c1
    # The stored dtype is float32, as a head file would carry; score with what would ship.
    return {k: {n: t.float() for n, t in v.items()} for k, v in arms.items()}


def with_alpha(avg: dict[str, torch.Tensor], alpha: float) -> dict[str, torch.Tensor]:
    out = dict(avg)
    for side in SIDES:
        out[f"a_{side}"] = (alpha * avg[f"a_{side}"].double()).float()
    return out


class Cache:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.layout = json.loads((root / "layout.json").read_text(encoding="utf-8"))
        text = (root / "rows.jsonl").read_text(encoding="utf-8")
        rows = [json.loads(x) for x in text.splitlines() if x]
        by_slot = {int(r["slot"]): r for r in rows}
        n = len(self.layout["order"])
        if len(by_slot) != len(rows) or sorted(by_slot) != list(range(n)):
            raise SystemExit(f"{root}: rows.jsonl incomplete or repeats a slot ({len(rows)}/{n})")
        self.rows = [by_slot[s] for s in range(n)]
        self.offsets = np.asarray(self.layout["cand_offsets"], dtype=np.int64)
        self.hq = np.memmap(root / "hq.f32", dtype=np.float32, mode="r", shape=(n, 2048))
        self.cand = np.memmap(root / "cand.f32", dtype=np.float32, mode="r",
                              shape=(int(self.offsets[-1]), 2048))


def tops(cache: Cache, head: dict[str, torch.Tensor], chunk: int = 256) -> np.ndarray:
    """``[N, 2]`` (top_start, top_end); the abstention is column n_candidates."""
    n = len(cache.rows)
    out = np.zeros((n, 2), dtype=np.int64)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        hq = torch.from_numpy(np.array(cache.hq[lo:hi]))
        c_lo, c_hi = int(cache.offsets[lo]), int(cache.offsets[hi])
        cand = torch.from_numpy(np.array(cache.cand[c_lo:c_hi]))
        counts = torch.as_tensor(np.diff(cache.offsets[lo:hi + 1]))
        row_of = torch.repeat_interleave(torch.arange(hi - lo), counts)
        for j, side in enumerate(SIDES):
            q = hq @ head[f"W_{side}"].T                     # [R, H]
            cs = (cand * q[row_of]).sum(dim=1)               # [M]
            ab = q @ head[f"a_{side}"]                       # [R]
            start = 0
            for r in range(hi - lo):
                k = int(counts[r])
                scores = torch.cat([cs[start:start + k], ab[r:r + 1]])
                out[lo + r, j] = int(torch.argmax(scores))
                start += k
    return out


def verdicts(cache: Cache, t: np.ndarray) -> dict[str, np.ndarray]:
    nk = np.asarray([r["n_candidates"] for r in cache.rows])
    expected = np.asarray([r["abstaining"] for r in cache.rows])
    gs = np.asarray([r["gold_start"] for r in cache.rows])
    ge = np.asarray([r["gold_end"] for r in cache.rows])
    abstained = (t[:, 0] == nk) | (t[:, 1] == nk)
    exact = (t[:, 0] == gs) & (t[:, 1] == ge)
    correct = (abstained == expected) & (expected | exact)
    return {"correct": correct, "abstained": abstained, "expected": expected, "exact": exact}


def cells(cache: Cache) -> dict[str, np.ndarray]:
    fam = np.asarray([r["family"] for r in cache.rows])
    ab = np.asarray([r["abstaining"] for r in cache.rows])
    out = {}
    for f in ("qa.answer_span", "code.defect_class"):
        for k, mask in (("pointing", ~ab), ("abstain", ab)):
            out[f"{f}/{k}"] = (fam == f) & mask
    return out


def boot_ci(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    d = x.astype(np.float64) - y.astype(np.float64)
    rng = np.random.default_rng(SEED)
    n = d.size
    means = np.empty(N_BOOT)
    for b in range(0, N_BOOT, 500):
        idx = rng.integers(0, n, size=(min(500, N_BOOT - b), n))
        means[b:b + idx.shape[0]] = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"diff": float(d.mean()), "ci95": [float(lo), float(hi)],
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}


def cell_drops(base: np.ndarray, x: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, object]:
    """Per-cell top-1 drop (base minus x) over the cells that hold rows.

    An empty cell has no drop to measure. It is listed under ``empty`` and kept out of
    ``worst``, never folded in as NaN: ``max`` over a NaN is order-dependent and ``NaN > limit``
    is False, so a NaN would pass the no-cell-drops rule without examining anything. With no
    populated cell at all the rule cannot be checked, and ``worst`` is +inf so it fails closed.
    """
    drops = {c: float(base[m].mean() - x[m].mean()) for c, m in masks.items() if m.any()}
    return {"drops": drops, "empty": sorted(c for c, m in masks.items() if not m.any()),
            "worst": max(drops.values()) if drops else float("inf")}


def summarise(v: dict[str, np.ndarray], masks: dict[str, np.ndarray]) -> dict[str, object]:
    c, ab, exp, ex = v["correct"], v["abstained"], v["expected"], v["exact"]
    pointing = ~exp
    return {
        "top1": float(c.mean()), "correct": int(c.sum()), "n": int(c.size),
        "cells": {k: {"top1": float(c[m].mean()) if m.any() else None, "n": int(m.sum())}
                  for k, m in masks.items()},
        "pointing_false_abstain_rate": float(ab[pointing].mean()),
        "pointing_exact_rate": float((ex & ~ab)[pointing].mean()),
        "abstain_recall": float(ab[exp].mean()),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--dose", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    arms = build_arms()
    result: dict[str, object] = {"prereg": str(PREREG)}
    alpha = None
    if args.dose is not None:
        dose = Cache(args.dose)
        if dose.layout["split"] != "train":
            raise SystemExit("--dose must be the train dose-set cache")
        curve = {}
        for a in ALPHAS:
            t = tops(dose, with_alpha(arms["A0_shipped"], a))
            curve[str(a)] = float(verdicts(dose, t)["correct"].mean())
        best = max(curve.values())
        alpha = min(float(a) for a, v in curve.items() if v == best)
        result["A4_dose_curve_on_train"] = curve
        result["A4_alpha"] = alpha
        arms["A4_dose"] = with_alpha(arms["A0_shipped"], alpha)
    else:
        result["A4_dose"] = {"state": "not_run", "reason": "no dose-set cache given"}

    val = Cache(args.val)
    if val.layout["split"] != "val":
        raise SystemExit("--val must be the val cache")
    masks = cells(val)
    t_by = {k: tops(val, h) for k, h in arms.items()}
    live_a0 = np.asarray([r["live_top_a0"] for r in val.rows])
    live_a1 = np.asarray([r["live_top_a1"] for r in val.rows])
    agree_a0 = float((t_by["A0_shipped"] == live_a0).all(axis=1).mean())
    agree_a1 = float((t_by["A1_transplant"] == live_a1).all(axis=1).mean())
    valid = agree_a0 >= VALIDITY_MIN and agree_a1 >= VALIDITY_MIN
    result["validity_gate"] = {"a0_live_agreement": agree_a0, "a1_live_agreement": agree_a1,
                               "min": VALIDITY_MIN, "passed": valid}
    # The live verdicts themselves: what the on-device decode scored, by the same rule.
    result["live"] = {"A0_shipped": summarise(verdicts(val, live_a0), masks),
                      "A1_transplant": summarise(verdicts(val, live_a1), masks)}
    v_by = {k: verdicts(val, t) for k, t in t_by.items()}
    result["arms"] = {k: summarise(v, masks) for k, v in v_by.items()}
    base, trans = v_by["A0_shipped"]["correct"], v_by["A1_transplant"]["correct"]
    rules: dict[str, object] = {}
    for k, v in v_by.items():
        if k == "A0_shipped":
            continue
        vs0 = boot_ci(v["correct"], base)
        drops = cell_drops(base, v["correct"], masks)
        rules[k] = {
            "vs_A0": vs0, "cell_drops_vs_A0": drops,
            "improves_on_shipped": bool(
                valid and vs0["ci95"][0] > 0 and drops["worst"] <= CELL_DROP_LIMIT),
        }
        if k != "A1_transplant":
            vs1 = boot_ci(v["correct"], trans)
            drops1 = cell_drops(trans, v["correct"], masks)
            rules[k]["vs_A1"] = vs1
            rules[k]["cell_drops_vs_A1"] = drops1
            rules[k]["beats_transplant"] = bool(
                valid and vs1["ci95"][0] > 0 and drops1["worst"] <= CELL_DROP_LIMIT)
    a2 = rules["A2_theory"]["vs_A0"]
    c1_top = result["arms"]["C1_random_control"]["top1"] - result["arms"]["A0_shipped"]["top1"]
    rules["theory_refuted"] = bool(
        not rules["A2_theory"]["improves_on_shipped"] or a2["ci95"][0] <= c1_top <= a2["ci95"][1])
    result["decision_rules"] = rules
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("validity_gate",)}, indent=1))
    for k, s in result["arms"].items():
        parts = [f"{c.split('.')[0][:4]}/{c.split('/')[1][:5]} "
                 + (f"{x['top1']:.3f}" if x["top1"] is not None else "empty")
                 for c, x in s["cells"].items()]
        print(f"{k:22s} top1 {s['top1']:.4f}  " + "  ".join(parts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
