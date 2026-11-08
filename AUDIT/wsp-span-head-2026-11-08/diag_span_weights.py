"""Weights-only diagnosis of the v0.1 averaged span head against v5 seed 1's head.

Throwaway analysis (never ships). No forward pass, no data: only the two heads' tensors.

The head scores candidate c of a row with query state q as  s_c = (W q) . h_c  and the
abstention as  s_noul = (W q) . a  =  q . (W^T a).  So the abstention is a LINEAR readout of
q through the vector u = W^T a.  Averaging W and a separately gives
    W_bar^T a_bar = (1/25) sum_{j,k} W_j^T a_k,
whose matched (j == k) part is only 1/5 of the true ensemble readout mean_k(W_k^T a_k);
the 20 cross terms are whatever seed j's projection does to seed k's abstain vector.
This script measures how much of that is visible from the weights alone.
"""

from __future__ import annotations

import json
import sys

import torch
from safetensors import safe_open

AVG = "/Users/bharath/qd-campaign/preview-2026-10-05/v5-avg/v5-avg-s0-4.safetensors"
REL = ("/Users/bharath/qd-campaign/preview-2026-10-05/release-lappi-v0.1-preview/"
       "span_head.safetensors")
S1 = ("/Users/bharath/qd-campaign/weights-2026-10-05/v5-seed1/"
      "epoch-seed1-cuda-step12176.259933b9cac3ad67.safetensors")


def load(path: str, prefix: str) -> dict[str, torch.Tensor]:
    out = {}
    with safe_open(path, "pt") as f:
        for name in ("abstain_start", "abstain_end", "start_proj.weight", "end_proj.weight"):
            key = prefix.format(name)
            out[name] = f.get_tensor(key).double()
    return out


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.flatten() @ b.flatten()) / (a.norm() * b.norm()))


def main() -> int:
    avg = load(AVG, "span_head.{}")
    rel = load(REL, "{}")
    s1 = load(S1, "model_state['span_head']['{}']")
    report: dict[str, object] = {}
    report["release_equals_avg"] = all(
        torch.equal(avg[k].float(), rel[k].float()) for k in avg
    )
    for side in ("start", "end"):
        W_bar, a_bar = avg[f"{side}_proj.weight"], avg[f"abstain_{side}"]
        W_1, a_1 = s1[f"{side}_proj.weight"], s1[f"abstain_{side}"]
        u_bar = W_bar.T @ a_bar          # the shipped abstention readout
        u_1 = W_1.T @ a_1                # seed 1's abstention readout
        sv_bar = torch.linalg.svdvals(W_bar)
        sv_1 = torch.linalg.svdvals(W_1)
        # how much of each W is "shared" with the other: projection of W_1 on W_bar
        r = {
            "W_norm_ratio_avg_over_s1": float(W_bar.norm() / W_1.norm()),
            "W_cos": cos(W_bar, W_1),
            "a_norm_ratio": float(a_bar.norm() / a_1.norm()),
            "a_cos": cos(a_bar, a_1),
            "u_norm_ratio_avg_over_s1": float(u_bar.norm() / u_1.norm()),
            "u_cos": cos(u_bar, u_1),
            # the matched-seed readout seen through the averaged projection
            "WbarT_a1_cos_u1": cos(W_bar.T @ a_1, u_1),
            "W1T_abar_cos_u1": cos(W_1.T @ a_bar, u_1),
            "W_bar_top8_sv": [round(float(x), 3) for x in sv_bar[:8]],
            "W_1_top8_sv": [round(float(x), 3) for x in sv_1[:8]],
            "W_bar_sv_median": float(sv_bar.median()),
            "W_1_sv_median": float(sv_1.median()),
            "W_bar_cond": float(sv_bar[0] / sv_bar[-1]),
            # symmetric part: the bilinear form q^T W^T h only sees W; how much of W_1's
            # energy lies in W_bar's top singular subspace
        }
        U, _, Vh = torch.linalg.svd(W_bar)
        for k in (8, 32, 128):
            P_out = U[:, :k]
            P_in = Vh[:k].T
            proj = P_out @ (P_out.T @ W_1 @ P_in) @ P_in.T
            r[f"frac_W1_energy_in_Wbar_top{k}"] = float(proj.norm() ** 2 / W_1.norm() ** 2)
            proj_bar = P_out @ (P_out.T @ W_bar @ P_in) @ P_in.T
            r[f"frac_Wbar_energy_in_own_top{k}"] = float(proj_bar.norm() ** 2 / W_bar.norm() ** 2)
        report[side] = r
    json.dump(report, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
