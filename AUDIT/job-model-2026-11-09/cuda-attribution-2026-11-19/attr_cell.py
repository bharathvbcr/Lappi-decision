import json, subprocess, time
from pathlib import Path
PY = "/content/j5-venv/bin/python"
REPO = Path("/content/repo")
REG = str(REPO / "campaign/cuda-fla-attribution-quick-preregistered.json")
BASE = Path("/content/base_path.txt").read_text().strip()
OUT = Path("/content/attr-out")
cmd = [PY, str(REPO / "tools/cuda_attribution_run.py"), "--mode", "run", "--registration", REG,
       "--rows-dir", "/content/rows/parity-floor", "--base", BASE, "--device", "cuda",
       "--out", str(OUT), "--wall-clock-cap-s", "2930"]
t0 = time.time()
with open("/content/attr-run.log", "w") as log:
    rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, timeout=2930 + 300).returncode
print("ATTR_RC", rc, "wall", round(time.time() - t0, 1), flush=True)
subprocess.run(["cp", "/content/attr-run.log", str(OUT / "attr-run.log")], check=False)
subprocess.run(["tar", "-cf", "/content/attr-out.tar", "-C", "/content", "attr-out"], check=True)
print(subprocess.run(["sha256sum", "/content/attr-out.tar"], capture_output=True, text=True).stdout)
for line in (OUT / "ledger.jsonl").read_text().splitlines():
    r = json.loads(line)
    print(r["kind"], r.get("arm"), r["status"], r.get("forward_wall_s"), (r.get("reason") or "")[:300], flush=True)
