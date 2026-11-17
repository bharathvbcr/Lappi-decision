"""Throughput bench for the registered LoRA-2B recipe shape on one CUDA GPU (Colab).

THROWAWAY ANALYSIS. It is not a campaign run: it reads no repo data, no shard, no held-out row and
no Vani row, writes no ledger row, and its output is a bench file to be read by a human and cited
only as "bench, not a ledger row". Inputs are random token ids.

What it measures: seconds per optimizer step and tokens/sec for forward + backward + AdamW over a
frozen Qwen3.5-2B-Base in bf16 with LoRA r=16, alpha=16, dropout 0 on the ten registered linear
suffixes (python/qd_train/lora.py D6), gradient checkpointing on, at ~35k tokens per step (the
registered token budget is 35,403). The head is a 17-row readout on the last position plus a
1-row score per position, so the full-vocabulary lm_head (which the registered recipe does not use)
is NOT computed. That is an approximation of the registered objective's cost; the backbone dominates.

What it records so the number is not over-read: package versions, device, whether the GatedDeltaNet
fast path (fla Triton kernel + causal-conv1d) or the torch fallback dispatched, the base's
safetensors sha256 against the registered one, peak memory, and every step's time.

Usage on the VM:  python colab_bench.py --label fla --out /content/bench_fla.json
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib import metadata

REGISTERED = {
    "repo": "Qwen/Qwen3.5-2B-Base",
    "revision": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
    "safetensors_sha256": "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d",
    "lora_r": 16,
    "lora_alpha": 16,
    "token_budget": 35403,
}
LORA_REGEX = (
    r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"
)


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def smi():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
    except Exception as exc:  # recorded, never fatal
        return f"nvidia-smi failed: {exc}"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--max-seconds", type=float, default=1500.0,
                    help="hard wall-clock cap for the measured steps; a capped run says so")
    args = ap.parse_args()

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    result = {
        "label": args.label,
        "kind": "bench, not a ledger row; random token ids; no repo data",
        "registered": REGISTERED,
        "versions": {k: version(k) for k in (
            "torch", "transformers", "peft", "flash-linear-attention", "causal-conv1d",
            "triton", "safetensors", "huggingface_hub")},
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "nvidia_smi": smi(),
        "shape": {"batch": args.batch, "seq": args.seq, "tokens_per_step": args.batch * args.seq},
        "steps": [],
    }

    def save():
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)

    if not torch.cuda.is_available():
        result["error"] = "no CUDA device"
        save()
        sys.exit(2)
    result["device_name"] = torch.cuda.get_device_name(0)

    t0 = time.time()
    path = snapshot_download(REGISTERED["repo"], revision=REGISTERED["revision"])
    result["download_s"] = round(time.time() - t0, 1)
    st = [f for f in os.listdir(path) if f.endswith(".safetensors")]
    result["safetensors_files"] = sorted(st)
    if len(st) == 1:
        got = sha256_file(os.path.join(path, st[0]))
        result["safetensors_sha256"] = got
        result["safetensors_sha256_matches_registered"] = got == REGISTERED["safetensors_sha256"]
    else:
        result["safetensors_sha256_matches_registered"] = None  # sharded: not comparable to one hash

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda()
    model.config.use_cache = False

    # Which GatedDeltaNet kernels will dispatch: read it off a layer, do not assume it.
    gdn = next((m for m in model.modules() if "GatedDeltaNet" in type(m).__name__), None)
    if gdn is not None:
        import importlib

        mod = importlib.import_module(type(gdn).__module__)

        def describe(obj):
            if obj is None or isinstance(obj, (bool, int, str)):
                return repr(obj)
            return f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', type(obj).__name__)}"

        names = ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule", "causal_conv1d_fn",
                 "causal_conv1d_update", "is_fast_path_available", "FusedRMSNormGated")
        inst = {n: describe(getattr(gdn, n)) for n in dir(gdn)
                if any(k in n for k in ("chunk", "recurrent", "conv1d", "fast_path", "norm"))
                and not n.startswith("__") and not callable(getattr(type(gdn), n, None))
                or n in names}
        result["gdn"] = {
            "class": type(gdn).__name__,
            "defined_in": type(gdn).__module__,
            "module_level": {n: describe(getattr(mod, n, "MISSING")) for n in names},
            "instance": inst,
        }
    else:
        result["gdn"] = {"class": None, "note": "no GatedDeltaNet module found"}

    cfg = LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, target_modules=LORA_REGEX, bias="none")
    model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    # HF applies gradient checkpointing only in train mode; from_pretrained leaves eval mode, so
    # without this the run silently skips checkpointing (found by the first bench: OOM at step 2).
    model.train()
    result["train_mode"] = model.training
    result["gradient_checkpointing_active"] = bool(
        getattr(model.base_model.model, "is_gradient_checkpointing", False))
    trainable = [p for p in model.parameters() if p.requires_grad]
    result["lora_trainable_params"] = sum(p.numel() for p in trainable)

    hidden = model.config.hidden_size if hasattr(model.config, "hidden_size") else \
        model.config.text_config.hidden_size
    head17 = torch.nn.Linear(hidden, 17).cuda().float()
    span = torch.nn.Linear(hidden, 1).cuda().float()
    params = trainable + list(head17.parameters()) + list(span.parameters())
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01, fused=True)

    backbone = model.base_model.model.model  # the transformer body; the lm_head is never called
    vocab = model.config.vocab_size if hasattr(model.config, "vocab_size") else \
        model.config.text_config.vocab_size
    gen = torch.Generator(device="cuda").manual_seed(0)

    def one_step():
        ids = torch.randint(0, vocab, (args.batch, args.seq), device="cuda", generator=gen)
        labels = torch.randint(0, 17, (args.batch,), device="cuda", generator=gen)
        h = backbone(input_ids=ids).last_hidden_state
        loss = torch.nn.functional.cross_entropy(head17(h[:, -1].float()), labels) \
            + span(h.float()).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return float(loss.detach())

    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    for i in range(args.warmup + args.steps):
        torch.cuda.synchronize()
        s = time.time()
        try:
            loss = one_step()
        except torch.cuda.OutOfMemoryError as exc:
            result["error"] = f"OOM at step {i}: {str(exc)[:200]}"
            break
        torch.cuda.synchronize()
        dt = time.time() - s
        result["steps"].append({"i": i, "warmup": i < args.warmup, "seconds": round(dt, 4),
                                "loss": round(loss, 4)})
        save()
        if i >= args.warmup and time.time() - started > args.max_seconds:
            result["capped"] = f"stopped after {i + 1} steps at the {args.max_seconds}s cap"
            break

    # Proof of which kernels actually ran: modules imported by the time the steps finished.
    result["kernel_modules_loaded"] = sorted(
        m for m in sys.modules if m.startswith(("fla.ops", "causal_conv1d")))[:12]
    result["peak_mem_gib_all_steps"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    measured = [s["seconds"] for s in result["steps"] if not s["warmup"]]
    if measured:
        measured.sort()
        med = measured[len(measured) // 2]
        tps = args.batch * args.seq / med
        result["summary"] = {
            "measured_steps": len(measured),
            "median_step_s": med,
            "median_tokens_per_s": round(tps),
            "tokens_per_s_range": [round(args.batch * args.seq / measured[-1]),
                                   round(args.batch * args.seq / measured[0])],
            "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "seconds_per_registered_step": round(REGISTERED["token_budget"] / tps, 3),
            "one_registered_epoch_12176_steps_hours": round(
                12176 * REGISTERED["token_budget"] / tps / 3600, 2),
            "needed_tokens_per_s_for_3_seeds_in_110h": 3300,
        }
    save()
    print(json.dumps(result.get("summary", result), indent=2))


if __name__ == "__main__":
    main()
