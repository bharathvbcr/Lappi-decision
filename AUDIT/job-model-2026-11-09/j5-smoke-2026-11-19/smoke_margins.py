import sys, json
import numpy as np
sys.path.insert(0, "/Users/bharath/Code/research/Lappi-decision/build/wt-j5/tools")
import job_lora_run as d
O = "/private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision/a613d58d-226d-4122-860f-ca8d21e2465e/scratchpad/smoke-out/out"
ref = d.read_f32_matrix("/Users/bharath/Code/research/Lappi-decision/build/job-model-2026-11-09/features/2b/floor/vec.f32", 2048).astype(np.float64)
def scores(v):
    out = []
    for s, rows in enumerate(d.PROBE_SLOT_ROWS):
        w, b = d.probe_weights(s, rows, 2048)
        out.append(v @ w.astype(np.float64).T + b.astype(np.float64)[None, :])
    return out
sr = scores(ref)
res = {}
# reference margin distribution (top1 - top2), relative to score scale
allm = []
for s, sc in enumerate(sr):
    srt = np.sort(sc, axis=1); m = srt[:, -1] - srt[:, -2]; allm.append(m)
for name in ["parity-fp32", "parity-bf16"]:
    v = d.read_f32_matrix(f"{O}/{name}/vec.f32", 2048).astype(np.float64)
    sv = scores(v)
    flips = []
    for s in range(len(sr)):
        ta = sr[s].argmax(1); tb = sv[s].argmax(1)
        for n in np.nonzero(ta != tb)[0]:
            # margin percentile among all reference margins of that slot
            pct = float((allm[s] < allm[s][n]).mean())
            flips.append({"row": int(n), "slot": d.PROBE_SLOTS[s], "ref_margin": float(allm[s][n]), "margin_pct": round(pct, 4), "score_shift": float(np.abs(sv[s][n] - sr[s][n]).max())})
    res[name] = {"n": len(flips), "max_margin_pct": max(f["margin_pct"] for f in flips) if flips else None, "worst": sorted(flips, key=lambda f: -f["margin_pct"])[:5] if name.endswith("bf16") else flips}
res["ref_margin_median_by_slot"] = {d.PROBE_SLOTS[s]: float(np.median(m)) for s, m in enumerate(allm)}
print(json.dumps(res, indent=1))
