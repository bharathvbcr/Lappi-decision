import json, subprocess, time
from pathlib import Path
PY = "/content/j5-venv/bin/python"
REPO = Path("/content/repo")
REG = str(REPO / "campaign/job-model-lora-quick2-preregistered.json")
BASE = Path("/content/base_path.txt").read_text().strip()
OUT = Path("/content/q2-out"); OUT.mkdir(exist_ok=True)
steps = {}
def drv(name, *args):
    t0 = time.time()
    cmd = [PY, str(REPO / "tools/job_lora_run.py"), "--registration", REG, "--base", BASE, "--seed", "0", "--wall-clock-cap-s", "1500", "--out", str(OUT / name), *args]
    with open(OUT / f"{name}.log", "w") as log:
        rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, timeout=1800).returncode
    steps[name] = {"rc": rc, "wall_s": round(time.time() - t0, 1), "argv": cmd[2:]}
    print(name, "RC", rc, "wall", steps[name]["wall_s"], flush=True)
    (OUT / "steps.json").write_text(json.dumps(steps, indent=1))
    return rc
if drv("train50", "--mode", "train", "--rows-dir", "/content/rows/synthetic-only", "--device", "cuda", "--dtype", "bf16", "--max-steps", "50") == 0:
    term = [json.loads(l) for l in (OUT / "train50" / "ledger.jsonl").read_text().splitlines()][-1]
    ad = term["adapters"][-1]
    print("adapter", ad, "tf32", term.get("tf32"), flush=True)
    drv("logits-cuda", "--mode", "smoke-logits", "--rows-dir", "/content/rows/gate-rows", "--device", "cuda", "--dtype", "bf16", "--adapter", str(OUT / "train50" / ad["file"]), "--adapter-sha256", ad["sha256"])
    for line in (OUT / "logits-cuda" / "ledger.jsonl").read_text().splitlines():
        r = json.loads(line); print("logits row", r["status"], r.get("logits_sha256"), r.get("tf32"), (r.get("error") or "")[:300], flush=True)
subprocess.run(["tar", "-cf", "/content/q2-out.tar", "-C", "/content", "q2-out"], check=True)
print(subprocess.run(["sha256sum", "/content/q2-out.tar"], capture_output=True, text=True).stdout)
print(json.dumps(steps))
