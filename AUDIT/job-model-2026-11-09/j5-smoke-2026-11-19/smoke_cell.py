import json, subprocess, time
from pathlib import Path
PY = "/content/j5-venv/bin/python"
REPO = Path("/content/repo")
REG = str(REPO / "campaign/job-model-j5-lora-quick-preregistered.json")
BASE = Path("/content/base_path.txt").read_text().strip()
OUT = Path("/content/out"); OUT.mkdir(exist_ok=True)
steps = {}
def drv(name, *args):
    t0 = time.time()
    cmd = [PY, str(REPO / "tools/job_lora_run.py"), "--registration", REG, "--base", BASE, "--seed", "0", "--wall-clock-cap-s", "3000", "--out", str(OUT / name), *args]
    with open(OUT / f"{name}.log", "w") as log:
        rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, timeout=3300).returncode
    steps[name] = {"rc": rc, "wall_s": round(time.time() - t0, 1), "argv": cmd[2:]}
    print(name, "RC", rc, "wall", steps[name]["wall_s"], flush=True)
    (OUT / "steps.json").write_text(json.dumps(steps, indent=1))
    return rc
drv("parity-bf16", "--mode", "smoke-parity", "--rows-dir", "/content/rows/parity-floor", "--device", "cuda", "--dtype", "bf16")
drv("parity-fp32", "--mode", "smoke-parity", "--rows-dir", "/content/rows/parity-floor", "--device", "cuda", "--dtype", "fp32")
if drv("train50", "--mode", "train", "--rows-dir", "/content/rows/synthetic-only", "--device", "cuda", "--dtype", "bf16", "--max-steps", "50") == 0:
    rows = [json.loads(l) for l in (OUT / "train50" / "ledger.jsonl").read_text().splitlines()]
    term = rows[-1]
    ad = term["adapters"][-1]
    print("adapter", ad, flush=True)
    drv("logits-cuda", "--mode", "smoke-logits", "--rows-dir", "/content/rows/synthetic-only", "--device", "cuda", "--dtype", "bf16", "--adapter", str(OUT / "train50" / ad["file"]), "--adapter-sha256", ad["sha256"])
subprocess.run(["tar", "-cf", "/content/smoke-out.tar", "-C", "/content", "out"], check=True)
print(subprocess.run(["sha256sum", "/content/smoke-out.tar"], capture_output=True, text=True).stdout)
print(json.dumps(steps))
