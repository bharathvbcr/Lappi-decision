"""Reference oracle for J4's posting heads (`amendment_2026_11_14_j4_head_trainer.oracle`).

A fixture generator only (CLAUDE.md language policy, category 1): it writes the committed
fixtures under crates/qd-train/tests/fixtures/posting-head/ that `crates/qd-train/tests/
posting_head.rs` compares the Rust trainer against. Every input is synthetic and drawn here from
a fixed seed; no cache, pool, label or held-out file is read.

Subcommands:
  linear   oracle item (1): the multinomial logistic optimum on a non-separable toy, from scipy
           L-BFGS-B polished by Newton steps on the sum(b) = 0 subspace, with lambda_min.
  mlp      oracle items (5) and (5b): torch's weighted cross-entropy and its gradients at a fixed
           init (f64 and f32), and five torch.optim.AdamW steps with decay on weights only.
  dcsrch   scipy's DCSRCH trial steps on fixed one-dimensional functions, for the line-search
           port.
  all      the three, then manifest.json.

Floats are stored as their IEEE bit patterns (u64 for f64, u32 for f32), so the Rust side reads
the exact values. Run with:
  /Users/bharath/.venvs/ml/bin/python -I tools/posting_head_oracle.py all --out \
      crates/qd-train/tests/fixtures/posting-head
"""

import argparse
import hashlib
import json
import os
import platform
import sys

import numpy as np
import scipy
import scipy.linalg
import scipy.optimize
import torch
from scipy.optimize._dcsrch import DCSRCH

SEED = 20261114


def bits64(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64).ravel().tolist()


def bits32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32)).view(np.uint32).ravel().tolist()


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")


# ---------------------------------------------------------------- linear (oracle item 1) ---


def linear_objective(theta, X, y, w_row, l2, k):
    n, d = X.shape
    W = theta[: k * d].reshape(k, d)
    b = theta[k * d :]
    z = X @ W.T + b
    m = z.max(axis=1, keepdims=True)
    e = np.exp(z - m)
    s = e.sum(axis=1, keepdims=True)
    lse = (m + np.log(s)).ravel()
    p = e / s
    ce = lse - z[np.arange(n), y]
    wsum = w_row.sum()
    f = float((w_row * ce).sum() / wsum + 0.5 * l2 * (W * W).sum())
    r = p.copy()
    r[np.arange(n), y] -= 1.0
    r *= w_row[:, None] / wsum
    gW = r.T @ X + l2 * W
    gb = r.sum(axis=0)
    return f, np.concatenate([gW.ravel(), gb]), p


def linear_hessian(theta, X, y, w_row, l2, k):
    n, d = X.shape
    _, _, p = linear_objective(theta, X, y, w_row, l2, k)
    wsum = w_row.sum()
    P = k * d + k
    H = np.zeros((P, P))
    for i in range(n):
        S = (np.diag(p[i]) - np.outer(p[i], p[i])) * (w_row[i] / wsum)
        xa = np.concatenate([X[i], [1.0]])
        block = np.kron(S, np.outer(xa, xa))  # class-major, each class [x; 1]
        idx = np.concatenate(
            [np.concatenate([np.arange(c * d, (c + 1) * d), [k * d + c]]) for c in range(k)]
        )
        H[np.ix_(idx, idx)] += block
    H[np.arange(k * d), np.arange(k * d)] += l2
    return H


def make_linear_toy():
    rng = np.random.default_rng(SEED)
    n, d, k = 240, 6, 4
    counts = [120, 60, 40, 20]
    y = np.concatenate([np.full(c, cls) for cls, c in enumerate(counts)])
    means = rng.normal(0.0, 0.6, size=(k, d))
    X = means[y] + rng.normal(0.0, 1.0, size=(n, d))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    perm = rng.permutation(n)
    return X[perm], y[perm], d, k


def class_weights(y, k, weighting):
    if weighting == "none":
        return np.ones(k)
    counts = np.bincount(y, minlength=k).astype(np.float64)
    return len(y) / (k * counts)


def linear_cases():
    X, y, d, k = make_linear_toy()
    n = len(y)
    cases = []
    for l2 in (1e-2, 1e-1):
        for weighting in ("none", "inverse_frequency"):
            cw = class_weights(y, k, weighting)
            w_row = cw[y]
            theta0 = np.zeros(k * d + k)
            fun = lambda t: linear_objective(t, X, y, w_row, l2, k)[:2]
            res = scipy.optimize.minimize(
                fun,
                theta0,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 20000, "maxcor": 20, "ftol": 1e-16, "gtol": 1e-12},
            )
            theta = res.x
            v0 = np.zeros(k * d + k)
            v0[k * d :] = 1.0 / np.sqrt(k)
            Q = scipy.linalg.null_space(v0[None, :])
            gmax = None
            for _ in range(60):
                f, g, _ = linear_objective(theta, X, y, w_row, l2, k)
                gmax = float(np.abs(g).max())
                if gmax <= 1e-13:
                    break
                H = linear_hessian(theta, X, y, w_row, l2, k)
                Hq = Q.T @ H @ Q
                theta = theta + Q @ np.linalg.solve(Hq, -(Q.T @ g))
            if gmax is None or gmax > 1e-13:
                sys.exit(f"refused: Newton polish stopped at max-abs gradient {gmax}")
            H = linear_hessian(theta, X, y, w_row, l2, k)
            lam = float(np.linalg.eigvalsh(Q.T @ H @ Q).min())
            # amendment_2026_11_14_j4_oracle_lambda_floor: the floor 1e-2 with a 1e-9 relative
            # slack, because lambda_min <= L2 on this subspace for any data.
            if lam < 1e-2 * (1 - 1e-9):
                sys.exit(f"refused: lambda_min {lam} < 1e-2 * (1 - 1e-9) (L2 {l2})")
            W = theta[: k * d].reshape(k, d)
            b = theta[k * d :]
            bc = b - b.mean()
            f, g, _ = linear_objective(np.concatenate([W.ravel(), bc]), X, y, w_row, l2, k)
            cases.append(
                {
                    "l2": l2,
                    "weighting": weighting,
                    "class_weights_bits": bits64(cw),
                    "w_bits": bits64(W),
                    "b_centred_bits": bits64(bc),
                    "f_bits": bits64([f])[0],
                    "f": f,
                    "polish_max_abs_grad": float(np.abs(g).max()),
                    "lambda_min": lam,
                    "lambda_min_over_l2": lam / l2,
                }
            )
    return {
        "what": "oracle item (1): multinomial logistic optimum on a non-separable toy",
        "n": n,
        "d": d,
        "k": k,
        "x_bits": bits64(X),
        "y": y.tolist(),
        "cases": cases,
    }


# ------------------------------------------------------------- mlp (oracle items 5, 5b) ---


def make_mlp_toy():
    rng = np.random.default_rng(SEED + 1)
    n, d, h, k = 32, 8, 16, 3
    y = np.array([0] * 16 + [1] * 10 + [2] * 6)
    X = rng.normal(0.0, 1.0, size=(n, d)) + rng.normal(0.0, 0.5, size=(k, d))[y]
    perm = rng.permutation(n)
    X, y = X[perm], y[perm]

    def uni(shape, fan_in):
        bound = 1.0 / np.sqrt(fan_in)
        return rng.uniform(-bound, bound, size=shape)

    params = {
        "w1": uni((h, d), d),
        "b1": uni((h,), d),
        "w2": uni((k, h), h),
        "b2": uni((k,), h),
    }
    # f32-exact values, so the f32 and f64 cases start from the same numbers.
    params = {k_: v.astype(np.float32).astype(np.float64) for k_, v in params.items()}
    return X, y, d, h, k, params


def torch_loss_grads(X, y, params, cw, dtype):
    torch.set_num_threads(1)
    xt = torch.tensor(X, dtype=dtype)
    yt = torch.tensor(y, dtype=torch.long)
    t = {k_: torch.tensor(v, dtype=dtype, requires_grad=True) for k_, v in params.items()}
    a1 = xt @ t["w1"].T + t["b1"]
    z = torch.relu(a1) @ t["w2"].T + t["b2"]
    loss = torch.nn.functional.cross_entropy(
        z, yt, weight=torch.tensor(cw, dtype=dtype), reduction="mean"
    )
    loss.backward()
    return loss.detach().numpy(), {k_: v.grad.detach().numpy() for k_, v in t.items()}


def adamw_steps(X, y, params, batches, lr, l2):
    torch.set_num_threads(1)
    t = {k_: torch.tensor(v, dtype=torch.float32, requires_grad=True) for k_, v in params.items()}
    opt = torch.optim.AdamW(
        [
            {"params": [t["w1"], t["w2"]], "weight_decay": l2},
            {"params": [t["b1"], t["b2"]], "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
        fused=False,
    )
    xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    for rows in batches:
        opt.zero_grad(set_to_none=True)
        idx = torch.tensor(rows, dtype=torch.long)
        a1 = xt[idx] @ t["w1"].T + t["b1"]
        z = torch.relu(a1) @ t["w2"].T + t["b2"]
        loss = torch.nn.functional.cross_entropy(z, yt[idx], reduction="mean")
        loss.backward()
        opt.step()
    return {k_: v.detach().numpy() for k_, v in t.items()}


def mlp_fixture():
    X, y, d, h, k, params = make_mlp_toy()
    cases = []
    for weighting in ("none", "inverse_frequency"):
        cw = class_weights(y, k, weighting)
        l64, g64 = torch_loss_grads(X, y, params, cw, torch.float64)
        l32, g32 = torch_loss_grads(X, y, params, cw, torch.float32)
        cases.append(
            {
                "weighting": weighting,
                "class_weights_bits": bits64(cw),
                "loss_f64_bits": bits64([l64])[0],
                "loss_f32_bits": bits32([l32])[0],
                "grads_f64_bits": {k_: bits64(v) for k_, v in g64.items()},
                "grads_f32_bits": {k_: bits32(v) for k_, v in g32.items()},
            }
        )
    rng = np.random.default_rng(SEED + 2)
    batches = [sorted(rng.choice(len(y), size=8, replace=False).tolist()) for _ in range(5)]
    final = adamw_steps(X, y, params, batches, 1e-3, 1e-1)
    return {
        "what": "oracle items (5) and (5b): torch weighted cross_entropy (reduction mean) and five AdamW steps",
        "n": len(y),
        "d": d,
        "h": h,
        "k": k,
        "x_bits": bits64(X),
        "y": y.tolist(),
        "init_f64_bits": {k_: bits64(v) for k_, v in params.items()},
        "cases": cases,
        "adamw": {
            "lr": 1e-3,
            "l2": 1e-1,
            "weighting": "none",
            "batches": batches,
            "final_f32_bits": {k_: bits32(v) for k_, v in final.items()},
        },
    }


# ---------------------------------------------------------------------- dcsrch (extra) ---

# More and Thuente (1994) test functions 1-3, written with explicit products so the Rust side
# computes the same operations.
PHIS = {
    "mt1": (
        lambda a, beta: -a / (a * a + beta),
        lambda a, beta: (a * a - beta) / ((a * a + beta) * (a * a + beta)),
        2.0,
    ),
    "mt2": (
        lambda a, beta: (a + beta) ** 5 - 2.0 * (a + beta) ** 4,
        lambda a, beta: 5.0 * (a + beta) ** 4 - 8.0 * (a + beta) ** 3,
        0.004,
    ),
    "quad": (
        lambda a, beta: (a - beta) * (a - beta),
        lambda a, beta: 2.0 * (a - beta),
        3.7,
    ),
}


def dcsrch_fixture():
    cases = []
    for name, (phi, dphi, beta) in PHIS.items():
        for gtol in (0.9, 0.1):
            for stp0 in (1e-3, 1.0, 10.0):
                trials = []

                def f(a):
                    trials.append(float(a))
                    return phi(a, beta)

                ls = DCSRCH(f, lambda a: dphi(a, beta), 1e-4, gtol, 1e-14, 0.0, 1e10)
                stp, _, _, task = ls(stp0, phi0=phi(0.0, beta), derphi0=dphi(0.0, beta), maxiter=100)
                cases.append(
                    {
                        "phi": name,
                        "beta": beta,
                        "gtol": gtol,
                        "stp0": stp0,
                        "trials": trials,
                        "task": task.decode(),
                        "stp": stp,
                    }
                )
    return {"what": "scipy DCSRCH trial steps (ftol 1e-4, xtol 1e-14, stpmin 0, stpmax 1e10)", "cases": cases}


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["linear", "mlp", "dcsrch", "all"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    made = {}
    if a.what in ("linear", "all"):
        write_json(os.path.join(a.out, "linear.json"), linear_cases())
        made["linear.json"] = None
    if a.what in ("mlp", "all"):
        write_json(os.path.join(a.out, "mlp.json"), mlp_fixture())
        made["mlp.json"] = None
    if a.what in ("dcsrch", "all"):
        write_json(os.path.join(a.out, "dcsrch.json"), dcsrch_fixture())
        made["dcsrch.json"] = None
    if a.what == "all":
        script = os.path.abspath(__file__)
        manifest = {
            "what": "J4 posting-head oracle fixtures (amendment_2026_11_14_j4_head_trainer.oracle)",
            "generator": {
                "script": "tools/posting_head_oracle.py",
                "script_sha256": sha256_file(script),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "torch": torch.__version__,
                "torch_threads": 1,
                "seed": SEED,
            },
            "files": {name: sha256_file(os.path.join(a.out, name)) for name in made},
            "preregistration": {
                "file": "preregistration.json",
                "sha256": sha256_file(os.path.join(a.out, "preregistration.json")),
            },
        }
        write_json(os.path.join(a.out, "manifest.json"), manifest)


if __name__ == "__main__":
    main()
