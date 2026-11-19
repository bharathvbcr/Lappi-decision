# CUDA attribution diagnostic, 2026-11-19 (quick, no pass bar)

Registration: campaign/cuda-fla-attribution-quick-preregistered.json (committed ae2982ec, after the successor's gate 8e7157b6
and before any number of its own). Owner ruling "Run it" (owner-ruling-2026-11-19-next-wave.md). Ledger:
ledger/cuda-fla-attribution-quick-2026-11-19.jsonl (started c8a8b86e, seven arm rows, ended
5bb682cb, Mac compare row). Tool: tools/cuda_attribution_run.py at f8a34841 (sha256 f8ec265c8a3b…).

**Label on every number: quick; diagnostic; no pass bar; designed after the J5 smoke's parity numbers were read; cannot promote.**
No cause is named (registration `pass_bar`); the table says what each binding measured.

## What ran

- One Colab A100-SXM4-40GB session (attr-1), stack/train.lock env (torch 2.10.0+cu128, transformers 5.17.0, fla 0.5.2,
  causal-conv1d 1.7.0; pin check OK). Anonymous base download (no HF token on the VM).
- The attribution tests ran on the VM first: 7 passed (the Mac ran the same 7 with the fla arms unreachable).
- Rows: the 4,041 J5 parity-floor rows, admitted by sha256 84952b06… (verified on the VM). No Vani row, no slot prompt.
- One fp32 load; seven arms in the registered order; every arm completed (cap 2,930 s; whole run 443 s).
- TF32 as found on the VM: cuda matmul allow_tf32 **False**, cudnn allow_tf32 True, float32_matmul_precision "highest".
- Kernel read-back per arm matched its registered binding (fla / causal-conv1d, or transformers' torch reference).

## Against features/2b/floor/vec.f32 (ojas da2e81e, sha256 3ee7c76f…)

| Arm | Run | Max row rel-L2 | Mean row rel-L2 | Fixed-probe flips (of 16,164) |
|---|---|---|---|---|
| a1-as-found-fla | 9c7d89ae | 1.42e-3 | 6.13e-4 | 4 |
| a2-fla-tf32-off | 20ef65b6 | 1.42e-3 | 6.13e-4 | 4 |
| a3-fla-tf32-off-repeat | 3078d810 | 1.42e-3 | 6.13e-4 | 4 |
| a4-fla-tf32-on | 1c4ac25c | 1.52e-3 | 6.91e-4 | 4 |
| a5-reference-all-tf32-off | b57885e3 | 2.71e-6 | 1.68e-6 | 0 |
| a6-reference-chunk-tf32-off | c2f2ae59 | 3.13e-6 | 1.68e-6 | 0 |
| a7-reference-conv-tf32-off | cdf905b4 | 1.40e-3 | 6.14e-4 | 4 |

## Between arms (selected; all 21 pairs in compare.json)

| Pair | Max row rel-L2 | Flips |
|---|---|---|
| a1-as-found-fla vs a2-fla-tf32-off | 0.00e+0 | 0 |
| a2-fla-tf32-off vs a3-fla-tf32-off-repeat | 0.00e+0 | 0 |
| a2-fla-tf32-off vs a4-fla-tf32-on | 9.21e-4 | 2 |
| a2-fla-tf32-off vs a6-reference-chunk-tf32-off | 1.42e-3 | 4 |
| a2-fla-tf32-off vs a7-reference-conv-tf32-off | 3.58e-4 | 2 |
| a5-reference-all-tf32-off vs a6-reference-chunk-tf32-off | 2.59e-6 | 0 |

## Reading (numbers only)

- **a1 reproduces J5 run 701b8629 bit for bit** (vec sha256 5d5627b0…), and a1 = a2 = a3 bitwise: with TF32 matmul already
  off as found, the same-session noise floor on these rows is zero. J5's fp32 diagnostic therefore ran with TF32 matmul off.
- **TF32 on** moves the vectors a further 9.2e-4 (2 flips) from TF32 off.
- **Only `chunk_gated_delta_rule` on the torch reference** (a6) brings CUDA to 3.1e-6 max rel-L2 from ojas with 0 flips, the
  scale of ojas vs the torch-CPU oracle in J4 (4.36e-6, ledger/job-model-j4-2026-11-13.jsonl:85). **Only the conv on the
  reference** (a7) leaves 1.40e-3 and 4 flips. All four on the reference (a5): 2.7e-6, 0 flips.
- So, measured: the 1.42e-3 fp32 gap goes away when only the fla chunk kernel is replaced, and stays when only the conv
  is. Whether that is fla's chunked algorithm, its precision choices or something else is not examined here.

## What this does and does not change

- It cannot reopen J5 and is not gate evidence for job-model-lora-quick2 (registration `attribution_relation`). The
  successor's gate, bound and dtype were committed before these numbers existed and are not changed by them.
- It bears on the successor's gate, which compares CUDA with fla against the Mac's torch reference: see the forecast facts
  below. The owner may end the arm on reading this; any change to the gate would be a third registration with a new owner yes.

## Forecast facts for the successor's gate (put side by side, none decides it)

- fla vs torch reference on CUDA, fp32, TF32 off (a2 vs a6): max row rel-L2 1.42e-3, 4 fixed-probe flips in
  16,164 (agreement 0.99975; per slot {"role_fit":1,"seniority":0,"sponsorship":1,"work_mode":2}), above the gate's 0.995 on this probe.
- J5's CUDA bf16 vs CUDA fp32 on the same rows: 91 flips in 16,164 (0.9944), below 0.995.
- The gate itself (bf16 on both sides, CUDA fla vs Mac torch-MPS, letter argmax over K on fresh rows, after 50 LoRA steps) is
  unmeasured. The probe is a random projection, not the letter readout.

## Cost

Colab balance 2,193.50 before and 2,187.78 after (about 13 min of one A100). The meter is shared with another agent's three
G4 sessions, so this run's units are not separable.
