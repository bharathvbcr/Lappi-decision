# Colab A100 throughput bench, 2026-11-17

**This is a bench, not a ledger row, and it cannot promote anything.** Random token ids; no shard, no
held-out row, no Vani row, no repo data left the Mac except the bench script itself. Run through the
Colab CLI (googlecolab/google-colab-cli 0.7.5) on one A100-SXM4-40GB.

Files: `colab_bench.py` (the bench), `bench_fla_b2.json`, `bench_fla_b4.json` (raw results, every step).

## What was measured

Forward + backward + fused AdamW over the frozen Qwen3.5-2B-Base in bf16, LoRA r=16 alpha=16 dropout 0 on
the ten registered linear suffixes (`python/qd_train/lora.py`, D6), gradient checkpointing on (verified
active: `train_mode: true`, `gradient_checkpointing_active: true`), 4096-token sequences.

| micro-batch | tokens/step | median step | tokens/s | peak memory | measured steps |
| --- | --- | --- | --- | --- | --- |
| 2 x 4096 | 8,192 | 1.0791 s | 7,592 | 6.16 GiB | 10 (range 7,586-7,593) |
| 4 x 4096 | 16,384 | 2.0658 s | 7,931 | 8.62 GiB | 8 (range 7,930-7,932) |

Step 0 was 3.6 s (b2) and 28.9 s (b4): kernel compile/autotune, excluded as warmup.

Base weights: safetensors sha256 `928acbf1...` **matches the registered one** (verified in both runs).
Kernels: `fla 0.5.2` (Triton) and `causal-conv1d 1.7.0` were installed and **imported**
(`kernel_modules_loaded` lists `fla.ops.*` and `causal_conv1d_cuda`; the list is capped at 12 entries).
**Which GatedDeltaNet operator dispatched is not established**: an import is a side effect, not a dispatch,
and the bench's module-level probe of `transformers.models.qwen3_5.modeling_qwen3_5` read
`chunk_gated_delta_rule: MISSING`. The planned torch-fallback comparison run (kernels uninstalled) was not
run, so the cost of not having the kernels is also unmeasured. `transformers 5.17.0` (the repo pin). `torch 2.14.1+cu130`, which is
**not** the repo pin (`2.11.0+cu128`); Python 3.13.

## What it implies (inferred from the bench, not measured end to end)

- One registered epoch is 12,176 steps x 35,403 tokens = 431 M tokens: **15.1-15.8 h** at the rates above.
- Colab's own meter read **6.73 units/h** for the A100 while it ran (`colab usage`), so one epoch is about
  **102-106 units**. Three full-recipe seeds are about 305-318 units. The pre-registration also lists a
  3-seed shuffled-label control; if it costs the same, seeds plus controls are about 610-640 units. (The
  control's cost is an assumption.)
- The earlier go/no-go figure of 3,300 tok/s (3 seeds in ~110 h at an unverified 5.4 units/h) is cleared by
  about 2.4x at the measured throughput.

## Rates read from `colab usage` on 2026-11-17

| runtime | units/hour |
| --- | --- |
| A100 (40GB) | 6.73 |
| TPU v6e1 | 5.09 |

The third-party snapshot of 5.4 units/h for the A100 (March 2026) was low by ~25%.

## Caveats that bound the numbers

1. **Random, uniform 4096-token rows**, not real variable-length packed batches. Real batches pad, and the
   widest registered batch is ~34.5k positions.
2. **The objective is approximated**: a 17-row readout on the last position plus a 1-row score per position.
   The registered recipe's D17 head and span head are not run, and the full-vocabulary lm_head (which the
   registered recipe does not use) is not computed.
3. **No data loading, no eval, no checkpoint writing** in the loop.
4. **The operator that ran is not established** (see Kernels above); if it was fla's Triton kernel, that is
   not the repo's reference operator. A training arm must record dispatch the way `python/qd_train/backbone.py`
   does, not infer it from imports. Rule 9 requires a
   parity target to name its rule; a parity check against the CPU fp32 leg (row `d81e58bf`) is owed before any
   CUDA training claim. Numerical parity was **not** tested.
5. **The reference arm does not support CUDA** (`tools/lora_reference_run.py:107` allows only mps/bf16 and
   cpu/fp32). This bench used its own loop, so it says nothing about that code path.
6. One GPU, one VM, one day; torch is not the pinned version.
7. The first attempt's step-1 figure (~9.4k tok/s) had checkpointing silently off (`.train()` was never
   called) and is discarded; it is the reason `colab_bench.py` now sets and records train mode.

## TPU

v6e1 burns 5.09 units/h (24% below the A100). The CLI could not reach the TPU runtime (TLS
`WRONG_VERSION_NUMBER` on the kernel endpoint, twice, and on the file API once), so PyTorch support on it was
**not tested**. fla's Triton kernels are GPU-only, so GatedDeltaNet would run unfused under XLA. To beat the
A100 per token, the TPU would need at least ~0.76x of its throughput (5.09/6.73), about 6.0k tok/s on this
model, which is unmeasured.
