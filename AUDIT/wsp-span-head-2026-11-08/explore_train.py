"""EXPLORATORY diagnostic on the TRAIN dose set: why the abstain readout does not matter.

Throwaway analysis (house Python policy, category 3): it never ships. NOT pre-registered.
The dose set's pre-registered purpose was only to choose A4's alpha; this uses it beyond that,
so its output is a diagnostic for a future pre-registration, never a result. Val is not read.

Measures, for the shipped head A0 (and A1 for comparison):
  - the alpha curve below the pre-registered grid, negatives included (alpha * a_bar);
  - how large the abstain score |q . a| is next to the candidate-score margin;
  - whether A0's decode is "abstain iff every candidate score is below 0", checked directly;
  - a constant threshold c on the candidate scores (abstain iff max_c s_c < c), which the head
    cannot express as a weight edit without a bias; it says how much a threshold could buy.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("wsp_score", HERE / "score.py")
if _spec is None or _spec.loader is None:
    raise SystemExit("cannot load score.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

ALPHAS = (-10.0, -5.0, -2.0, -1.0, 0.0, 0.5, 1.0)
THRESHOLDS = (-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0)


def raw_scores(cache, head) -> dict[str, dict[str, np.ndarray]]:
    """Per side: max candidate score, its argmax, and the abstain score, per row."""
    n = len(cache.rows)
    out = {s: {"max": np.zeros(n), "arg": np.zeros(n, dtype=np.int64), "ab": np.zeros(n)}
           for s in sc.SIDES}
    for i in range(n):
        lo, hi = int(cache.offsets[i]), int(cache.offsets[i + 1])
        hq = torch.from_numpy(np.array(cache.hq[i]))
        cand = torch.from_numpy(np.array(cache.cand[lo:hi]))
        for side in sc.SIDES:
            q = head[f"W_{side}"] @ hq
            cs = cand @ q
            out[side]["max"][i] = float(cs.max())
            out[side]["arg"][i] = int(cs.argmax())
            out[side]["ab"][i] = float(q @ head[f"a_{side}"])
    return out


def stats(v: dict[str, np.ndarray]) -> dict[str, float]:
    p = ~v["expected"]
    return {"top1": float(v["correct"].mean()),
            "false_abstain": float(v["abstained"][p].mean()),
            "abstain_recall": float(v["abstained"][v["expected"]].mean())}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dose", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    dose = sc.Cache(args.dose)
    if dose.layout["split"] != "train":
        raise SystemExit("--dose must be the train dose-set cache")
    arms = sc.build_arms()
    a0 = arms["A0_shipped"]
    res: dict[str, object] = {
        "note": "EXPLORATORY, not pre-registered; train dose set only (1,500 rows); val not read",
        "n": len(dose.rows),
        "alpha_curve": {str(a): stats(sc.verdicts(dose, sc.tops(dose, sc.with_alpha(a0, a))))
                        for a in ALPHAS},
        "A1_transplant": stats(sc.verdicts(dose, sc.tops(dose, arms["A1_transplant"]))),
    }
    raw = raw_scores(dose, a0)
    v0 = sc.verdicts(dose, sc.tops(dose, a0))
    below0 = (raw["start"]["max"] < 0) | (raw["end"]["max"] < 0)
    below_ab = (raw["start"]["max"] < raw["start"]["ab"]) | (raw["end"]["max"] < raw["end"]["ab"])
    res["mechanism"] = {
        "abstained_equals_any_side_max_below_0": float((below0 == v0["abstained"]).mean()),
        "abstained_equals_any_side_max_below_abstain_score":
            float((below_ab == v0["abstained"]).mean()),
        "median_abs_abstain_score": {s: float(np.median(np.abs(raw[s]["ab"]))) for s in sc.SIDES},
        "median_abs_max_candidate_score":
            {s: float(np.median(np.abs(raw[s]["max"]))) for s in sc.SIDES},
    }
    nk = np.asarray([r["n_candidates"] for r in dose.rows])
    thr = {}
    for c in THRESHOLDS:
        t = np.stack([np.where(raw[s]["max"] < c, nk, raw[s]["arg"]) for s in sc.SIDES], axis=1)
        thr[str(c)] = stats(sc.verdicts(dose, t))
    res["constant_threshold_curve"] = thr
    # Can the threshold be a pure WEIGHT edit? The head has no bias, but if q = W_bar h_q has a
    # direction mu with q . mu nearly constant across rows, a' = -c mu / |mu|^2 gives an abstain
    # score of about -c on every row. mu is fit on these same rows (diagnostic, not a result).
    hq_all = torch.from_numpy(np.array(dose.hq[:]))
    cv: dict[str, float] = {}
    mus: dict[str, torch.Tensor] = {}
    for side in sc.SIDES:
        qs = hq_all @ a0[f"W_{side}"].T
        mu = qs.mean(dim=0)
        proj = (qs @ mu) / (mu @ mu)
        cv[side] = float(proj.std() / proj.mean())
        mus[side] = mu
    weight_edit = {}
    for c in (0.25, 0.5, 0.75, 1.0):
        head = dict(a0)
        for side in sc.SIDES:
            head[f"a_{side}"] = (-c * mus[side] / (mus[side] @ mus[side])).float()
        weight_edit[str(c)] = stats(sc.verdicts(dose, sc.tops(dose, head)))
    res["mean_direction_weight_edit"] = {
        "projection_coefficient_of_variation": cv, "curve": weight_edit}
    args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
