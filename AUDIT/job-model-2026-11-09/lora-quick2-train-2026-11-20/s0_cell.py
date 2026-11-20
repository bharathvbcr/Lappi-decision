import json, subprocess, time
from pathlib import Path
PY = "/content/j5-venv/bin/python"
REPO = Path("/content/repo")
REG = str(REPO / "campaign/job-model-lora-quick2-preregistered.json")
BASE = Path("/content/base_path.txt").read_text().strip()
OUT = Path("/content/s0-out")
cmd = [PY, str(REPO / "tools/job_lora_run.py"), "--mode", "train", "--registration", REG, "--rows-dir", "/content/rows/train",
       "--base", BASE, "--device", "cuda", "--dtype", "bf16", "--seed", "0", "--wall-clock-cap-s", "32400", "--out", str(OUT)]
t0 = time.time()
OUT.mkdir(exist_ok=True)
with open("/content/s0-run.log", "w") as log:
    rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, timeout=33600).returncode
subprocess.run(["cp", "/content/s0-run.log", str(OUT / "run.log")], check=False)
print("S0_RC", rc, "wall", round(time.time() - t0, 1), flush=True)
rows = [json.loads(l) for l in (OUT / "ledger.jsonl").read_text().splitlines()]
t = rows[-1]
print("status", t["status"], "steps", t.get("optimizer_steps"), "train_wall_s", t.get("train_wall_s"), "real_tokens", t.get("real_tokens"),
      "tok/s", t.get("tokens_per_s"), "final_loss", t.get("final_loss"), "tf32", t.get("tf32"), (t.get("error") or "")[:300], flush=True)
for a in t.get("adapters") or []:
    print("adapter", a, flush=True)
subprocess.run(["tar", "-cf", "/content/s0-out.tar", "-C", "/content", "s0-out"], check=True)
print(subprocess.run(["sha256sum", "/content/s0-out.tar"], capture_output=True, text=True).stdout, flush=True)
