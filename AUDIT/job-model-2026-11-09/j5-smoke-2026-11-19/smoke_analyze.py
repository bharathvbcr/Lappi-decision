import sys, json, hashlib
from pathlib import Path
sys.path.insert(0, "/Users/bharath/Code/research/Lappi-decision/build/wt-j5/tools")
import job_lora_run as d
O = Path("/private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision/a613d58d-226d-4122-860f-ca8d21e2465e/scratchpad/smoke-out/out")
ref = Path("/Users/bharath/Code/research/Lappi-decision/build/job-model-2026-11-09/features/2b/floor/vec.f32")
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
res = {"reference_vec_sha256": sha(ref)}
for name in ["parity-bf16", "parity-fp32", "train50", "logits-cuda"]:
    rows = [json.loads(l) for l in (O/name/"ledger.jsonl").read_text().splitlines()]
    term = rows[-1]
    files = sorted(p.name for p in (O/name).iterdir())
    res[name] = {"ledger_rows": len(rows), "kinds": [r.get("kind") for r in rows], "status": term.get("status"), "termination": term.get("termination"), "files": files,
                 "kernels": term.get("train.linear_attention_kernels"), "attn": term.get("attn_implementation")}
    if name.startswith("parity"):
        idx = json.loads((O/name/"index.json").read_text())
        assert idx["ordinals"] == list(range(4041)), "ordinals"
        res[name]["vec_sha_matches_row"] = sha(O/name/"vec.f32") == term["vec_sha256"]
        a = d.read_f32_matrix(O/name/"vec.f32", idx["hidden"]); b = d.read_f32_matrix(ref, idx["hidden"])
        res[name]["compare_to_J4_floor"] = d.compare_vectors(a, b)
        res[name]["forward_wall_s"] = term.get("forward_wall_s")
    if name == "train50":
        res[name]["adapters"] = term.get("adapters")
        res[name]["adapter_sha_ok"] = [sha(O/name/a["file"]) == a["sha256"] for a in term["adapters"]]
        res[name]["keys"] = sorted(term)
        for k in ("steps", "loss_first", "loss_last", "losses", "train_wall_s", "tokens_per_s", "step_time_s"):
            if k in term: res[name][k] = term[k]
    if name == "logits-cuda":
        res[name]["keys"] = sorted(term)
a = d.read_f32_matrix(O/"parity-bf16"/"vec.f32", 2048); b = d.read_f32_matrix(O/"parity-fp32"/"vec.f32", 2048)
res["bf16_vs_fp32"] = d.compare_vectors(a, b)
print(json.dumps(res, indent=1, default=str))
