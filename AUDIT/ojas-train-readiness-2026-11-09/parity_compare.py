"""Judge the three legs' loss logs against bound d', as parity-preregistered.json fixes its reading.

    parity_compare.py OJAS_LOG TORCH_MPS_LOG TORCH_CPU_LOG OUT_JSON

Lines are aligned by order: line t-1 is step t, t = 1..60. Each log must hold exactly 60 lines
with a finite loss_total, or the verdict is not_run. Steps 1-50: every |delta_t| <= 0.02.
EMA: e_1 = |delta_1|, e_t = 0.9 e_(t-1) + 0.1 |delta_t|; every e_t for t = 51..60 <= 0.05.
Judged pairs: ojas vs torch MPS and ojas vs torch CPU. MPS vs CPU is reported, not judged.
The lr column is compared and reported as a diagnostic only: the pre-registration does not
judge it.
"""

import json
import math
import sys
from pathlib import Path

STEPS = 60
EARLY = 50
ABS_BOUND = 0.02
EMA_BOUND = 0.05
DECAY = 0.9


def load(path: Path) -> tuple[list[dict] | None, str | None]:
    if not path.is_file():
        return None, f"{path}: no file (a leg that did not finish writes none)"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(rows) != STEPS:
        return None, f"{path}: {len(rows)} lines, not {STEPS}"
    for i, r in enumerate(rows):
        v = r.get("loss_total")
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return None, f"{path}: line {i + 1} loss_total {v!r} is not a finite number"
    return rows, None


def judge(a: list[dict], b: list[dict]) -> dict:
    deltas = [float(x["loss_total"]) - float(y["loss_total"]) for x, y in zip(a, b, strict=True)]
    absd = [abs(d) for d in deltas]
    ema: list[float] = []
    for t, d in enumerate(absd):
        ema.append(d if t == 0 else DECAY * ema[-1] + (1 - DECAY) * d)
    early = absd[:EARLY]
    late = ema[EARLY:]
    worst_early = max(range(EARLY), key=lambda i: early[i])
    worst_late = max(range(len(late)), key=lambda i: late[i])
    lr_rel = [
        abs(float(x["lr"]) - float(y["lr"])) / max(abs(float(y["lr"])), 1e-300)
        for x, y in zip(a, b, strict=True)
    ]
    early_ok = all(d <= ABS_BOUND for d in early)
    late_ok = all(e <= EMA_BOUND for e in late)
    return {
        "steps_1_50": {
            "max_abs_delta": early[worst_early],
            "at_step": worst_early + 1,
            "over_bound_steps": [i + 1 for i, d in enumerate(early) if d > ABS_BOUND],
            "pass": early_ok,
        },
        "steps_51_60": {
            "max_ema": late[worst_late],
            "at_step": EARLY + worst_late + 1,
            "over_bound_steps": [EARLY + i + 1 for i, e in enumerate(late) if e > EMA_BOUND],
            "pass": late_ok,
        },
        "pass": early_ok and late_ok,
        "mean_delta": sum(deltas) / len(deltas),
        "deltas": deltas,
        "ema": ema,
        "lr_max_rel_diff": max(lr_rel),
        "step_fields": [[x.get("step"), y.get("step")] for x, y in ((a[0], b[0]), (a[-1], b[-1]))],
    }


def main() -> int:
    ojas_p, mps_p, cpu_p, out_p = (Path(x) for x in sys.argv[1:5])
    logs, missing = {}, []
    for name, p in (("ojas", ojas_p), ("torch_mps", mps_p), ("torch_cpu", cpu_p)):
        rows, why = load(p)
        if rows is None:
            missing.append(why)
        logs[name] = rows
    result: dict = {
        "bound": "|delta loss| <= 0.02 nats steps 1-50, EMA(0.9) <= 0.05 after",
        "logs": {"ojas": str(ojas_p), "torch_mps": str(mps_p), "torch_cpu": str(cpu_p)},
    }
    if missing:
        result["verdict"] = "not_run"
        result["reason"] = missing
    else:
        pairs = {
            "ojas_vs_torch_mps": judge(logs["ojas"], logs["torch_mps"]),
            "ojas_vs_torch_cpu": judge(logs["ojas"], logs["torch_cpu"]),
            "torch_mps_vs_torch_cpu": judge(logs["torch_mps"], logs["torch_cpu"]),
        }
        pairs["torch_mps_vs_torch_cpu"]["judged"] = False
        result["pairs"] = pairs
        judged = [pairs["ojas_vs_torch_mps"]["pass"], pairs["ojas_vs_torch_cpu"]["pass"]]
        result["verdict"] = "pass" if all(judged) else "fail"
    Path(out_p).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    brief = {k: v for k, v in result.items() if k != "pairs"}
    for name, p in result.get("pairs", {}).items():
        brief[name] = {
            "pass": p["pass"],
            "max_abs_delta_1_50": p["steps_1_50"]["max_abs_delta"],
            "at": p["steps_1_50"]["at_step"],
            "max_ema_51_60": p["steps_51_60"]["max_ema"],
            "mean_delta": p["mean_delta"],
            "lr_max_rel_diff": p["lr_max_rel_diff"],
        }
    print(json.dumps(brief, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
