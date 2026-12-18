# Plan: a runtime LoRA path in qd-metal (2026-11-29, scoping only; no code written)

Why: the bf16 merge failed its registered probe (lora-merge-probe-2026-11-29, 1 val flip against a bound of 0), so a v2
LoRA candidate can be served only with the adapter applied at run time. That also fits the v2 plan's "one resident base,
adapters per request".

## What the code does today (read, not run)
- Every adapted linear is a tessl `gemm` of a bf16 activation against a packed bf16 `[in, out]` weight, f32 out:
  - GDN in-proj: `fused_projection(xb, w_in = [qkv | z | b | a])` into `g_proj` (crates/qd-metal/src/model.rs:893).
  - attention in-proj: `fused_projection(xb, w_in = [q | k | v])` into `a_proj` (:988).
  - GDN out-proj: `project_residual(g_y, w_out, resid)`, i.e. a beta-1 epilogue into `resid`.
  - attention o-proj: `gemm_epilogue(a_y, w_out, resid, residual_add())` (:1093).
  - MLP: `gemm(xb, w_gate, m_gate)`, `gemm(xb, w_up, m_up)`, `gemm_epilogue(m_midb, w_down, resid)` (:1133-1140).
- Packing: `weights::pack_gdn_in` / `pack_attn_in` / `transpose_linear` (weights.rs:100-130) over tessl's generic
  `pack_linear_weights<T>`, of which only the bf16 wrapper is public (tessl/src/qwen35.rs:399-411).
- tessl already has what the LoRA terms need: f32xf32 `gemm`, the beta-1 f32 epilogue, and `cast_bf16_to_f32_into`
  (tessl/src/gemm.rs:339).

## The change
For each adapted linear, `out += (alpha/r) * (x A^T) B^T`, computed in f32 as `qd_train.lora.LoRALinear` does
(x cast to f32, which is exact from bf16):
1. `cast_bf16_to_f32_into(x, x32)`, once per input tensor (xb is shared by the in-proj and gate/up).
2. `t = gemm(x32, A_cat^T)`: one GEMM per input tensor, with the A factors of every linear that reads it stacked
   (GDN in-proj: qkv+z, so r=32; attention in-proj: q+k+v, r=48; MLP: gate+up, r=32).
3. `gemm_epilogue(t, B_pad, out, beta=1)`, where `B_pad` is `[r_cat, width]` with each B's rows placed in its linear's
  output columns *through the same packing function the base weight uses* (so a permuted layout cannot misplace them),
  zero elsewhere (the b/a columns of GDN in-proj stay untouched). The scale is folded into B_pad at load.
4. Out-projections and down_proj: x is `g_y` / `a_y` / `m_midb` (bf16), so the same three steps with r=16.

That is about 5 casts and 10 small GEMMs per layer (rank 16-48 against 2048-6144), around 3% of the base FLOPs but
about 240 more dispatches per forward. The latency cost is unmeasured and is measured before adoption.

## Pieces, in order (each with tests that fail first)
1. **One adapter reader.** Move the pairing, target-table, rank and shape checks out of `qd_export::lora_merge::plan` into
   a shared `read_adapter` that both qd-merge-lora and qd-metal call (qd-metal already depends on qd-export).
2. **tessl:** make the f32 packing public (a one-line `pack_linear_weights_f32` wrapper in canonical tessl, rule 6),
   with a test that f32 and bf16 packing place every element identically.
3. **qd-metal load:** `Model::load(snapshot, adapter)`; pinned adapter sha256 and alpha; upload `A_cat^T` and `B_pad` per
   layer; refuse an adapter whose targets do not cover exactly the 150 linears. No adapter means the forward is
   byte-identical to today's (a test pins this).
4. **qd-metal forward:** the extra dispatches at the six sites, behind `Option<LayerLora>`.
5. **A letter-logits harness:** a qd-metal bin that reads `qd-quick2-eval-rows.v1` / the gate rows (token ids, letters,
  k) and writes letter logits in the probe's format, so the comparison is against the same rows.
6. **Parity, registered before it runs:**
   - (a) qd-metal base vs torch base on the same rows, to measure the kernel gap with no adapter;
   - (b) qd-metal base+adapter vs the pinned torch arm-U logits already on disk (val d2aee7d6, gate);
   - the per-slot flip bound as in the merge probe.
7. **Latency:** an interleaved A/B, min-of-N, adapter against no adapter, at the serving shapes.

## Hardest open question
Whether qd-metal *without* an adapter already agrees with torch on J-track rows. No ledger row measures it:
mac-qd-metal-2026-10-0* are v1 parity rows, on other rows. If the base kernel gap already flips more than the bound,
no LoRA path can pass (b). So (a) runs first, and it needs only pieces 5 and 6a, not the LoRA code.

## Not in this plan
- The J-track release step (qd-export needs a span head and v1 ft rows the J-track lacks).
- Per-request adapter switching (one adapter at load first).

## Amendment, 2026-11-29 (Fable's ruling on the kernel-parity bounds)
Recorded in AUDIT/job-model-2026-11-09/qd-metal-letter-logits-2026-11-29/fable-ruling-2026-11-29-parity-bounds.md.
- Step 6b takes the kernel-parity probe's bound, not the merge probe's: gate per slot flips <= floor(0.005 n), val reported and unbounded. Otherwise a "go" from 6a would send runtime LoRA into a gate with val 0.
- Step 6a is replaced: qd-metal on the merged snapshot against the torch arm-M logits already on disk (same weights, other kernels), not qd-metal base against a new torch base run. It needs pieces 5 and 6 only.
- Pieces 1-4 proceed only on the outcome "gap_below" (C1 within the bound and the gate's pooled mean abs dlogp of Q vs T under 0.020462, the merge's own). "gap_at_or_above" puts the serve requirement to the owner; "c1_fail" stops the qd-metal serve path for these rows.
- The "LoRA compose code" Fable cited in weights.rs on 2026-11-28 is D17 (qd_train.lora.AnswerRowDelta), a readout delta, not a linear-layer LoRA.
