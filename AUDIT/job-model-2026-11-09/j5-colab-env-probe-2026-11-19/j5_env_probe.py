import hashlib, json, sys, time
from pathlib import Path
sys.path[:0] = ["/content/repo/tools", "/content/repo/python"]
import job_lora_run as j
from huggingface_hub import snapshot_download
REV = "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"
PIN = "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d"
out = {"t0": time.time()}
snap = Path(snapshot_download("Qwen/Qwen3.5-2B-Base", revision=REV, token=False))
w = next(snap.glob("*.safetensors"))
h = hashlib.sha256()
with open(w, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
out["safetensors_sha256"] = h.hexdigest(); out["pin_ok"] = out["safetensors_sha256"] == PIN
out["environment"] = j.environment("cuda")
j.check_device_dtype("cuda", "bf16")
try:
    loaded = j.load_base(snap, device="cuda", dtype="bf16", width=4096)
    out["linear_attention_kernels_checked"] = loaded.kernels if hasattr(loaded, "kernels") else str(loaded[2])
    import torch
    from qd_train.backbone import linear_attention_kernels
    model = loaded.tower.model if hasattr(loaded.tower, "model") else loaded[0].model
    out["linear_attention_kernels_bound"] = linear_attention_kernels(model)
    ids = torch.randint(0, 200000, (1, 2048), device="cuda")
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        hs = model(input_ids=ids).last_hidden_state
    torch.cuda.synchronize()
    out["forward_2048_s"] = time.time() - t
    out["hidden_finite"] = bool(torch.isfinite(hs.float()).all())
    out["refused"] = None
except Exception as e:
    out["refused"] = f"{type(e).__name__}: {e}"
print("PROBE_JSON " + json.dumps(out, default=str))
