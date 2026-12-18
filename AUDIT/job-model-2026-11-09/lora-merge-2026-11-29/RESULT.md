# qd-merge-lora: the LoRA merge converter (2026-11-29)

Lane: v2 promotable Colab arm, step "serve path" (owner: "yes, start the converter"; plan in
AUDIT/job-model-2026-11-09/owner-ruling-2026-11-28-v2-colab.md). Branch v2/lora-merge, worktree build/wt-v2-merge.

## What it is
`crates/qd-export/src/lora_merge.rs` and the bin `qd-merge-lora`: a base snapshot plus one adapter-only safetensors
(`tools/job_lora_run.py` format) -> a snapshot whose 150 target linears hold
`round_bf16_rne(round_f32(W + (alpha/r) * B @ A))` (sum in f64), every other base tensor copied byte for byte,
side files copied and hash-checked, and `lora-merge.json` with every input and output hash and, per merged tensor,
how much of the update bf16 kept. Rust, no new dependency. New refusal kind `Adapter`.

## Verified
- Fail-first: `tests/lora_merge.rs` written before the module; it failed to compile (no module, no
  `RefusalKind::Adapter`): failfirst.txt. That log predates three edits to the committed test file (the overflow case's
  alpha, `as_chunks` in two readers, rustfmt); the committed file (95d3236a) still cannot compile without the module.
- 19/19 lora_merge tests pass; every qd-export test binary passes; clippy -p qd-export --all-targets --no-deps
  -D warnings clean (`--no-deps`, qd-export only): gates.txt. One test input was corrected after the first run (the overflow case did not overflow at
  alpha 2; alpha 64 now does); the assertion is unchanged.
- The target table equals `qd_train.lora.LORA_TARGET_SUFFIXES` (a test parses python/qd_train/lora.py).
- Real merge, quick2 seed 0 epoch 3 (adapter sha256 9ba9950c..., ledger/job-model-lora-quick2-2026-11-19.jsonl seed-0
  train row) into Qwen3.5-2B-Base (928acbf1..., the registration's pin), alpha 16: 150 merged, 482 copied, output
  model.safetensors c7a3c4f5... (real-merge-seed0-epoch3.txt, seed0-epoch3.lora-merge.json). Output at
  build/job-model-2026-11-09/lora-merge/seed0-epoch3 (gitignored, 4.3 GB).
- An independent numpy float64 oracle gives **0 bit mismatches on all 150 merged tensors (1,371,537,408 elements,
  all 10 module kinds)** (oracle_full.py; the first pass, oracle.py, covered 3).

## Finding: bf16 keeps most, not all, of the update
A weight-space diagnostic, not a decision measure. Aggregate over all 150 tensors (sqrt of summed squared loss over
sqrt of summed squared update): **0.095**. Per tensor, relative L2 of the update lost to bf16, over the 150 merged tensors: p10 0.064, median 0.097, p90 0.176, max 0.664
(layers.23.mlp.down_proj); 2 tensors over 0.3, 1 over 0.5. By module, mean: self_attn.o_proj 0.172, v_proj 0.163,
mlp.down_proj 0.155, the rest 0.085-0.117. Whether that moves served decisions is not known; it is what the
parity probe measures.

## Not verified / open
- qd-metal has not loaded the merged snapshot; no decision has been compared (the parity probe is the next step).
- **A merged snapshot is not a servable release.** qd_runtime refuses a release without `calibration.json` and
  `release_manifest.json` (qd-export lib.rs table), and `qd-export` takes a `tower.*` checkpoint, not a snapshot. A
  merged snapshot -> release step is owed before Vani can shadow a candidate.
- `--alpha` is typed by hand and not bound to the adapter's train row; bind it before any promotable use.
- Parity probe design (owed before it runs): commit a per-slot flip bound first (quick2 gate precedent); split it into
  torch-on-merged vs the pinned quick2 val forwards (merge rounding) and qd-metal vs torch on the merged snapshot
  (kernels); identical token ids and letter readout on both sides.
- If bf16 loss flips decisions, the options are F32 storage of the 150 adapted linears or a runtime LoRA path in
  qd-metal. Neither is built. That F32 storage alone would not help is inferred from one call site
  (crates/qd-metal/src/weights.rs:150 reads the projections with `r.bf16(...)`), not verified.
- Navigation: DevMap search "lora" truncated (24 of 819 shown); qd-metal's lack of a LoRA path is rg -uu derived
  (GAP-V2-COLAB-ARM-QD-METAL-NO-LORA-SERVE-PATH-2026-11-29).

## Finding after commit: a second merge owner exists (2026-11-29)
`tools/ckpt_average.py --from lora-merged` (Python, v1 release path; python/tests/test_ckpt_average_lora_merged.py)
already merges LoRA: `W' = W + (alpha/r) * (B @ A)`, B @ A in float32, the inputs' W' accumulated in float64 and cast to
the tower dtype once (LORA_MERGE_FORMULA, tools/ckpt_average.py:938-941). It reads the v1 reference arm's checkpoint
layout (model_state tower / lora_A / lora_B / lora_r / lora_alpha), averages merged weights over seeds, and writes the
`tower.*` checkpoint qd-export turns into a servable release. It does not read the J-track's adapter-only safetensors.
This was missed before qd-merge-lora was written (a navigation miss: the search was for a qd-metal LoRA path, not
for an existing merge).
- qd-merge-lora's f64 accumulation differs from a B @ A-in-float32 merge on 3,165 of 1,371,537,408 elements (one bf16
  ulp each; oracle_f32_canonical.py, numpy emulation of the formula, not ckpt_average itself).
- Two owners of one formula is the drift the engineering rules forbid. Converging on one is an owner decision, raised
  before the parity probe is registered.

## Owner decision and the revised recommendation (2026-11-29)
The lead recommended folding the J-track into ckpt_average (option 1); the owner said "Next", read as "take the
recommendation". Checking option 1 before acting showed its premise was wrong: qd-export's release path needs a span head
(crates/qd-export/src/export.rs:1349) and completed v1 ft ledger rows carrying train_manifest_sha256 with a v1 train
manifest (export.rs:486-556, 1306-1325), none of which the J-track has. Extending ckpt_average would not deliver a release
and would bypass most of its checks for adapter-only inputs. So qd-merge-lora is kept for the J-track's adapter format; the
relation is recorded in its module docs; the J-track release step remains owed either way. Nothing was deleted.
