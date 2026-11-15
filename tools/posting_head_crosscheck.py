"""Quick scipy cross-check of one real-feature linear head
(`amendment_2026_11_14_j4_head_trainer.oracle.quick_real_crosscheck`).

A reference oracle (CLAUDE.md language policy, category 1). It reads only the export
`qd-heads crosscheck-export` wrote (standardised train matrix, output indices, the Rust fit's W and
b, meta.json), holds every file to meta.json's sha256, and prints one JSON object of aggregates:
  - the objective recomputed in numpy at Rust's W and b, against Rust's own value (agreement
    within 1e-10 relative is expected; a miss is an implementation bug fixed before step 7);
  - scipy L-BFGS-B from zero, and its gap to Rust's objective (reported only).
No row, label or per-class number is printed. The result is `quick` and enters no decision.

  /Users/bharath/.venvs/ml/bin/python -I tools/posting_head_crosscheck.py --export <dir>
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import scipy
import scipy.optimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from posting_head_oracle import linear_objective  # noqa: E402

RECOMPUTE_REL = 1e-10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    a = ap.parse_args()
    with open(os.path.join(a.export, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != "qd-j4-head-crosscheck-export.v1":
        sys.exit("refused: not a cross-check export")
    raw = {}
    for name, want in meta["files"].items():
        with open(os.path.join(a.export, name), "rb") as f:
            b = f.read()
        if hashlib.sha256(b).hexdigest() != want:
            sys.exit(f"refused: {name} does not hash to meta.json's sha256")
        raw[name] = b
    n, d, k, l2 = meta["n"], meta["d"], meta["k"], meta["l2"]
    X = np.frombuffer(raw["x.f64"], dtype="<f8").reshape(n, d)
    y = np.frombuffer(raw["y.u32"], dtype="<u4").astype(np.int64)
    W = np.frombuffer(raw["w.f64"], dtype="<f8")
    b = np.frombuffer(raw["b.f64"], dtype="<f8")
    w_row = np.ones(n)
    theta = np.concatenate([W, b])
    f_np, g_np, _ = linear_objective(theta, X, y, w_row, l2, k)
    f_rust = meta["objective"]
    rel = abs(f_np - f_rust) / max(1.0, abs(f_rust))
    res = scipy.optimize.minimize(
        lambda t: linear_objective(t, X, y, w_row, l2, k)[:2],
        np.zeros(k * d + k),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 20000, "maxcor": 20, "ftol": 1e-16, "gtol": 1e-10},
    )
    out = {
        "format": "qd-j4-head-crosscheck.v1",
        "quick": True,
        "n": n,
        "d": d,
        "k": k,
        "l2": l2,
        "rust_objective": f_rust,
        "rust_stop_reason": meta["stop_reason"],
        "rust_iterations": meta["iterations"],
        "rust_final_max_abs_gradient": meta["final_max_abs_gradient"],
        "numpy_objective_at_rust_params": float(f_np),
        "numpy_max_abs_gradient_at_rust_params": float(np.abs(g_np).max()),
        "recompute_rel_diff": rel,
        "recompute_bound": RECOMPUTE_REL,
        "recompute_within_bound": bool(rel <= RECOMPUTE_REL),
        "scipy_objective_from_zero": float(res.fun),
        "scipy_message": str(res.message),
        "scipy_iterations": int(res.nit),
        "optimum_gap_rust_minus_scipy": float(f_rust - res.fun),
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "export_meta_sha256": hashlib.sha256(
            open(os.path.join(a.export, "meta.json"), "rb").read()
        ).hexdigest(),
    }
    print(json.dumps(out, sort_keys=True))
    return 0 if out["recompute_within_bound"] else 1


if __name__ == "__main__":
    sys.exit(main())
