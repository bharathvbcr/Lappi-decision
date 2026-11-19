# J5 quick arm: CUDA smoke before any Vani row, 2026-11-19 — STOPPED at step 2

**Verdict: the arm stops.** The registration's step 2 stop condition, any fixed-probe top-1 flip
against `features/2b/floor/vec.f32`, is met on the registered dtype (bf16, 89 flips). Per
`kill_and_stop.stop` this is reported, not worked around (rule 2). No Vani row was exported or
uploaded. All rows are quick (rule 8); the ledger is `ledger/job-model-j5-quick-2026-11-19.jsonl`
(4 driver runs, each a started + terminal row, and one Mac-side verdict row
`job-model-j5-quick-smoke-verdict`).

## What ran
- Code: j5/integrate at f177052ec0b7ab9bd2ad414151fb6fe9deab9b75 (git archive tar sha256 4d92f466...); Colab A100-SXM4-40GB
  session `j5-smoke3-0`, pinned env (PIN CHECK OK: torch 2.10.0+cu128, transformers 5.17.0,
  fla 0.5.2, causal-conv1d 1.7.0), base Qwen/Qwen3.5-2B-Base b1485b2f downloaded with no token.
- Uploaded: exactly four files, the two synthetic exports (`qd-heads j5-export --parity-floor`,
  rows sha256 84952b06...; `--synthetic-only`, rows sha256 a4a0302d...), both written from the
  restored floor rows (pin 8c8a8472), plus code. The `.mac-index.jsonl` files and the reference
  vectors stayed on the Mac. Rows were deleted from the VM before `colab stop`.
- The parity export matches the floor record before upload: 4,041 rows; by slot 1122 / 964 / 855 /
  1100; longest 100 / 109 / 87 / 93 tokens (role_fit / sponsorship / work_mode / seniority), exactly
  `floor-lengths.json`; ordinals 0..4040 = `layout.json` order (identity).

| step | run (terminal row id) | result |
|---|---|---|
| 1 kernels | every run | chunk_gated_delta_rule -> fla.ops.gated_delta_rule.chunk; recurrent -> fla fused_recurrent; causal_conv1d_fn/update -> causal_conv1d_interface; attn sdpa |
| 2 parity, bf16 (registered) | f553a0b6 | vs J4 floor: max row rel-L2 1.313e-2, mean 7.994e-3, **89 probe top-1 flips** on 84 rows (role_fit 22, sponsorship 29, work_mode 28, seniority 10); forward 68.0 s |
| 2 parity, fp32 (diagnostic, not registered) | 701b8629 | vs J4 floor: max row rel-L2 1.417e-3 (over the 1e-3 bound), mean 6.131e-4, **4 flips** on 4 rows; forward 124.5 s |
| (same session) bf16 vs fp32 | both | max 1.302e-2, 91 flips: the bf16 gap to J4 is the bf16 gap to CUDA fp32 |
| 3 50 LoRA steps, synthetic-only, bf16 | 01430a82 | completed, termination max_steps, 50 optimizer steps (of 3 epochs' plan), loss 1.215 at step 0 to 0.186 at step 49 (min 5.05e-5 at step 47), adapter-step50.safetensors sha256 6058d628...; 714,940 real tokens in 252 s (2,835 tok/s on rows of at most 273 tokens, not a cap-length throughput) |
| 3b CUDA letter logits with that adapter | 4a8405f5 | completed (logits.f32 kept on the Mac) |
| 4 MPS logits vs CUDA | — | **not run**: the arm stopped at step 2 |

## Reading the flips (margins.json)
The probe flips concentrate on near-ties of the J4 reference. Every fp32 flip is a (row, slot) whose
reference top1-top2 margin is in the bottom 0.15% of
that slot's 4,041 margins; the bf16 flips reach the bottom 7.4%.
That is the shape of numeric disagreement between two correct towers (ojas da2e81e on the Mac vs
fla on CUDA), not of misaligned inputs (misaligned inputs would flip high-margin rows and give
rel-L2 near 1). This is an inference from the margins, not a test that rules a mismatch out, and it
does not change the verdict: the registered condition does not condition on margin.

The reference `vec.f32` (sha256 3ee7c76f23a97de6...) has no recorded sha256
in any ledger or AUDIT file; its layout.json names its writer, inputs and tokenizer.

## Files
`compare.json` and `margins.json` (Mac-side, from `smoke_analyze.py` / `smoke_margins.py` here, which
call the driver's own `compare_vectors` and `probe_weights`), `out/` (steps.json, the loss log,
index files), the three Colab cells. Binaries (vec.f32, logits.f32, the adapter, the downloaded
tar sha256 7d9c203b...) are under `build/job-model-2026-11-09/j5/smoke-2026-11-19/` (gitignored).

## Costs and incidents
- Colab: three earlier attempts produced no measurement: (1) the driver refused a rows dir holding
  macOS AppleDouble `._*` files from `tar` (fixed with --no-mac-metadata/COPYFILE_DISABLE and an
  exact-listing check on the VM); (2) two A100 requests returned Service Unavailable; (3) a session's
  kernel produced no output for 600 s on a one-second cell and was stopped. Every session was stopped.
- The meter is shared with another agent's three sessions, so this smoke's units are not separable.
