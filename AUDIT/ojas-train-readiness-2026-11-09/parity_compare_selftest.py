"""Self-test of parity_compare.py on synthetic logs.

A pass, a step 1-50 fail, an EMA fail, an EMA pass with single steps over 0.02, and three
not_run logs (short, NaN, missing)."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).parent
work = Path(tempfile.mkdtemp(prefix="parity-compare-selftest-"))


def write(name: str, losses: list[float]) -> Path:
    p = work / name
    p.write_text(
        "".join(
            json.dumps({"step": i, "lr": 1e-4, "loss_total": v}) + "\n"
            for i, v in enumerate(losses)
        ),
        encoding="utf-8",
    )
    return p


def run(a: Path, b: Path, c: Path) -> dict:
    out = work / "out.json"
    argv = [sys.executable, str(here / "parity_compare.py"), str(a), str(b), str(c), str(out)]
    subprocess.run(argv, check=True, capture_output=True)
    return json.loads(out.read_text(encoding="utf-8"))


base = [3.0 - 0.01 * i for i in range(60)]
ok = write("ok.jsonl", [x + 0.019 for x in base])
ref = write("ref.jsonl", base)
r = run(ok, ref, ref)
assert r["verdict"] == "pass", r["verdict"]

early = write("early.jsonl", [x + (0.021 if i == 10 else 0.0) for i, x in enumerate(base)])
r = run(early, ref, ref)
assert r["verdict"] == "fail"
assert r["pairs"]["ojas_vs_torch_mps"]["steps_1_50"]["over_bound_steps"] == [11]

# Steps 1-50 equal; 0.2 off on steps 51-60 drives the EMA past 0.05.
late = write("late.jsonl", [x + (0.2 if i >= 50 else 0.0) for i, x in enumerate(base)])
r = run(late, ref, ref)
p = r["pairs"]["ojas_vs_torch_cpu"]
assert p["steps_1_50"]["pass"] and not p["steps_51_60"]["pass"] and r["verdict"] == "fail"

# An EMA that stays at or under 0.05 passes after step 50 even with single steps over 0.02.
spiky = write("spiky.jsonl", [x + (0.04 if i >= 50 else 0.0) for i, x in enumerate(base)])
r = run(spiky, ref, ref)
assert r["verdict"] == "pass", r["pairs"]["ojas_vs_torch_mps"]["steps_51_60"]

short = write("short.jsonl", base[:59])
r = run(short, ref, ref)
assert r["verdict"] == "not_run" and "59 lines" in r["reason"][0]

nan = write("nan.jsonl", [float("nan"), *base[1:]])
r = run(ref, nan, ref)
assert r["verdict"] == "not_run"
r = run(ref, work / "missing.jsonl", ref)
assert r["verdict"] == "not_run"
print("selftest ok")
