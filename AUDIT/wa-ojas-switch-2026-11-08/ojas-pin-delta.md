# ojas pin delta, 4123dfb to dd41efd (lane wA, 2026-11-08)

Scope: `ojas-train/ ojas-core/ ojas-io/ ojas-qwen35/`. `make pin` was NOT run and
`upstream.lock.json` was NOT edited: both are the owner's.

## Where the pin stands (verified)

* `upstream.lock.json` already pins ojas at `4123dfbe570794d9b498c2bb0614990dee285ec0`
  (`jq .ojas.revision`; line 5 of the file). The card's AC1 "pins ojas 4123dfb" is therefore
  already true; what is missing is the `make pin` PASS record and the owner's words in Lappi.
* The owner's 2026-10-19 decision, as the card quotes it: **"Owner decision 2026-10-19 ('choose the
  best'): pin bump YES."** (card ft-d066187fdc2e8fab5ada677e516113c8, description). The card's
  title names the target: 4123dfb.
* **A pin to dd41efd, or to any revision past 4123dfb, is a new ask, not covered by that
  decision.** The 4123dfb pin cannot carry the switch either: `ojas-train` at 4123dfb has no
  `canonical_draw_order` (the 2026-10-20 blocker, GAP-L1-OJAS-TRAIN-RECIPE-LACKS-CANONICAL-LORA-A-DRAW-ORDER-2026-10-20).
* `git merge-base --is-ancestor 4123dfb dd41efd` is 0; `git rev-list --count 4123dfb..dd41efd` is
  606 (all repo-wide). The commits touching the four scoped crates are listed at the end.

## Public-API changes Lappi relies on or trips over (read from the ojas source at dd41efd)

| Change | Where | Effect on Lappi |
| --- | --- | --- |
| `canonical_draw_order`, `draw_position` added; `lora_adapter_layout` orders LoRA-A by it (recipe.rs:307, used at :408) | ojas-train `lappi::recipe` | The blocker is gone. `crates/qd-train/src/lora_init.rs` now parses names with ojas's `draw_position`; a unit test holds Lappi's typed-error order equal to ojas's `canonical_draw_order`. ojas ec44fae / c8e43e7 (ft-30dd709e). |
| `LoraHostNames { d17_entry, span_head }` is a parameter of `lora_param_groups(entries, host, names)` and of `lora_optimizer_table(entries, host, recipe, names)` | recipe.rs:418-499 | **Argument order differs from the card text**: `names` is last in `lora_optimizer_table`. Followed the code. |
| StepProvider contract moved to `ojas-core::step`; `ojas_train::lappi::step` re-exports it (29ae56a) | ojas-core | Same paths work. |
| `ParamSpec` gains pub fields `trainable: bool`, `storage: StorageDtype` (`#[non_exhaustive]`), constructor `ParamSpec::frozen`; `ParamSpec::new` gives `trainable: true, F32` | ojas-core `step.rs` | No Lappi struct literal of `ParamSpec` exists (rg -uu `ParamSpec \{` finds only the definition); `::new` sites unchanged. |
| `StepProvider::save_state_with` / `load_state_with` with a `CheckpointContext`, default-delegating to `save_state` / `load_state` | ojas-core | Lappi providers inherit the defaults. |
| `SequenceJob::validate` refuses a repeated row position at any scale (437adc0, 328ce51) | ojas-core | Behaviour change: Lappi's own `validate` did not. Not hit by any Lappi objective in the tests run (see HANDOFF). |
| Trainer treats only trainable entries as optimizer state; `LrSchedule::with_decay` and `Decay` (constant, linear, step) added; cosine stays the default and `to_json` writes exactly the four Python keys for cosine | ojas-train `lappi::{trainer,schedule}` | Cosine paths unchanged; checkpoint `decay` key is absent for cosine. |
| Host AdamW refuses a non-finite stored moment or parameter before any write (508e4ec, 1d83b90) | ojas-train `lappi::adamw` | Stricter than Lappi's copy. |
| `grad_clip 0` refused (5aa04db) | ojas-train trainer | Stricter. |
| **`ojas-qwen35` retired `Qwen35Step`, its gradient bank and host AdamW** (f678ba7, d12734a; "decision D5: ojas owns Metal training, through the Tape") | ojas-qwen35 | **`crates/qd-train-metal` (provider.rs, run.rs) names `Qwen35Step`, `BankState`, `ExternalGrad`, `Numerics`, `Precision`, `Which` and does not build against dd41efd on macOS.** The replacement is `ojas_model::qwen35::TapeStepProvider` through `Qwen35TextConfig::tape_spec`. Present at 4123dfb (`ojas-qwen35/src/step.rs`), gone at f678ba7. |
| JSON through `ojas_io::json::JsonValue`, digests through `ojas_io::sha256` | ojas-train `lappi::{pyjson,run_control,trainer}` | `pyjson::{dumps,obj,float}` take `JsonValue`, not `serde_json::Value`; see the HANDOFF for the adapter. |

## A revision that would carry the whole card

`c8e43e7` (ojas, "un-nest the draw_position digit check", ft-30dd709e) has `canonical_draw_order`
(recipe.rs:307/408, `LoraHostNames`) **and** still has `ojas-qwen35/src/step.rs`
(`git cat-file -e c8e43e7:ojas-qwen35/src/step.rs` succeeds; at f678ba7 it does not).
`ec44fae` and `9fb9f82` also qualify. This lane verified the Lappi switch against a read-only
`git archive` of c8e43e7 as well as against the live dd41efd; results are in the HANDOFF. Pinning
to it is the owner's call and a new ask.

## Commits in 4123dfb..dd41efd touching ojas-train/ ojas-core/ ojas-io/ ojas-qwen35/

Command: `git -C /Users/bharath/Code/research/ojas log --oneline 4123dfb..dd41efd -- ojas-train/ ojas-core/ ojas-io/ ojas-qwen35/`

```
c48bb59 Merge d9/snap: snapshot review follow-ups: emit_in_group! refuses unknown groups, Metal Exact docs cover linear GEMMs only and name the subnormal flush, FixedOrder and bf16 GEMM lanes refuse what Fast refuses (ft-742e1948)
870e3a0 ojas-core, ojas-metal: document and pin that Metal's fixed-order GEMMs flush every subnormal
171b1fb Merge d9/mapped: mapped to_host is a fenced snapshot, host_view_window for the windowed lease, Metal refuses to upload a partial mapped view (ft-1d30fbcd)
31ec30c Merge d9/deadlock: the Nov 5 snapshot (gp/snapshot-main-dirty-nov5) plus Metal device-thread reentrancy refusal and poison-tolerant trim handlers (ft-742e1948 base, ft-44871303)
33f5fdc Merge d9/adamw: host AdamW refuses a non-finite stored moment or parameter and writes nothing (ft-9168a8e8)
f2a4837 ojas-core: host_view keeps its whole-allocation lease; add host_view_window for the windowed one (ft-1d30fbcd)
552b45e ojas-core, ojas-metal: one poison policy for the trim-handler list (ft-44871303)
ad4074f ojas-core, ojas-metal: Metal's Numerics::Exact docs say it covers the linear GEMMs only
74b3bb3 ojas-core: emit_in_group! refuses an unknown group; every listed method must have a row
dca6775 ojas-core: the method-list doc names the test that exists
7e6a2ef ojas-core: mapped to_host is a fenced host snapshot, host_view leases the view window (ft-1d30fbcd)
5c2555d ojas-metal, ojas-core: with_runtime re-entry and budget trim no longer deadlock (ft-44871303)
1d83b90 ojas-train: host AdamW checks the stored quantities, branch-free, before any write
437adc0 ojas-core: say that a repeated row position is refused at any scale
61c5bde tests: import the capability trait that defines each method ojas-oracle and ojas-qwen35 call
328ce51 ojas-model: Tape sequence path refuses reserved ids, over-long sequences and repeated row positions
9fcc429 ojas-io: bounded regular-file text reader; config.json and the index read through it
508e4ec ojas-train: host AdamW refuses a non-finite moment before any write
aa892f0 snapshot: main checkout's uncommitted Nov 4-5 work (380 files, no owning session), preserved by ojas-d9 2026-11-06 without touching main's tree or index. Pairs with tessl gp/snapshot-main-dirty-nov5 @5871640. Unreviewed, untested.
96c8412 test(core): zero-copy unified-memory payloads across host and device
12d4208 feat(io): stream and validate .npy headers, and give tessl the reader surface it re-exports
777542b fix(core): recompute the f32 attention output instead of reading the rounded one under autocast
0300578 style(core): run the formatter over the test added in 7087da0
7087da0 fix(core): make to_host on a mapped buffer actually wait for the device
90c58dc style(io): run the repo's own formatter over the files this work added
df788b9 fix(io): let the header profile's second limit be its own paragraph
4bb16e0 fix(io): give the safetensors header its own JSON profile, and measure what its budget refuses
f486537 refactor(qwen35): open checkpoints through ojas-io, not through tessl's reader
8776c41 fix(io): name the index in its own refusals, and keep the widen test with the code it covers
ea2376c fix(io): refuse a checkpoint that names a FIFO instead of hanging on it
cb8dbe5 fix(io): accept an empty tensor however its dimensions are ordered
3e45c70 feat(io): own the bytes, read the integer dtypes, and bound the index before reading it
db934da fix(io): hold every read to the payload budget, and to the file the header was read from
9c5e784 fix(io): hold a single-file checkpoint to the payload budget it was given
6baaf85 feat(gemma): backward for seq_mean, l2_normalize and rms_qkv_norm, and fix the oracle divisor
74c31dd docs: update crate READMEs, status, test-runs.json, and regenerate site
51825fd chore: remove retired whole-step ab harness and clean up unused imports
f37de18 refactor(geometry): deduplicate shape products and launch geometry
d12734a refactor(qwen35): retire tessl whole-step shell in ojas-qwen35
21db079 bench(qwen35): integrate paired A/B provider harness
15ffe43 feat(sam,gemma): implement SAM and Gemma embedding kernels with PyTorch parity and tier-5 adversarial tests
e23ab3a docs: escape bracket characters in group_norm_backward docstring
7b22ed6 style: rustfmt and AttentionOpts updates across ojas-oracle and ojas-metal
eba1e29 feat(autograd): wire relu, slice, concat, rope_interleaved tape ops and backwards
5f34923 Merge gp/ug-cpu-sam: GroupNorm & Bilinear backward with Tape records (M3: Features 19 & 20)
a969213 feat(metal,core): wire BudgetTrimHandler, SlabSink, and pool ledger (M2)
3ac4428 style: apply rustfmt and update sitegen documentation
900dd05 Merge branch 'gp/ug-io-sink' into main (M2)
2ed3a67 Merge branch 'gp/ug-readback-clean' into main (M2)
296c369 Merge branch 'gp/ug-adamw-scalars' into main (M2)
0e1c6bc feat(core,io): HAL traits, zero-copy mapped tensor, budget trim ladder, and unified readers (M2)
4fa6986 fix(core): the step module's declaration comment is a plain comment, so rustdoc resolves step.rs's links
4db0add Merge gp/ug-cuda-formats into main (ug sprint wave 2, Fable-cleared)
9fb9f82 Merge gp/ug-step-provider into main (ug sprint wave 2, Fable-cleared)
f678ba7 refactor(qwen35): retire the tessl whole-step shell (Qwen35Step, bank, host AdamW); keep config, names, groups, state format
91e2524 refactor(io): ojas-io's json round-trip tests use the crate's own writer; ojas-cuda docs rewrapped
b5abe74 feat(core): six EmbeddingGemma 2 and SAM-training Backend methods, AttentionOpts scale and radius
fefe15e test(io): tighten hostile-header assertions, add cut-after-open test; document the slab sink in the crate README
a5db7f4 bench(qwen35): A/B harness tiny check uses tessl's fixture; explicit collect type
32abb3a docs(core): wrap the to_host readback doc comment
b00caa6 style(core): rustfmt the hal re-export
925ddf7 feat(io): per-entry exact read and read-into-slab sink for safetensors
b621b50 refactor(io): ojas-cuda's json writer, npy reader and bf16 shim move to ojas-io and ojas-core
6a15bf5 bench(qwen35): paired A/B harness for TapeStepProvider vs the tessl provider, with a gradient-parity row
29ae56a refactor(core): one StepProvider contract in ojas-core; ojas-train re-exports it, ojas-cuda drops its same-named proposal trait
c9bb1d7 perf(core): to_host and from_le_reader append decoded pieces to unzeroed storage; readback bench; typed-storage status
e74f1e0 feat(core): HAL traits for mapped device memory (AllocError, MappedBuffer, HostLease, Timeline, Provenance)
915f103 refactor(wgpu): affine_f32 folds its grid with ojas_kernels::fold_grid; delete workgroup_grid and its duplicate test
fc1495f refactor(core): AdamWScalars is the one owner of the host AdamW scalar formation
096a799 refactor(geometry): one owner for the cached-attention window origin, split scratch and op-named shape product
a1e1a47 docs: waves 6-8 in status, crate READMEs and the parity plan; site regenerated
667c89b Merge gp/78-encoder-bwd: CPU backward and Tape ops for LayerNorm, LayerNorm2d, exact GELU, linear bias, broadcast add/mul and softmax (wave 8 Lane 2)
6999e94 docs: readbacks are counted per budget tree; autograd runs G6 on Metal
0b0df79 Merge gp/78-ci-parity: CI drops its no-op tessl steps, ignores say why, readbacks count per budget, autograd runs G6 on Metal (wave 8 Lane 4)
b9f6440 refactor(core): remove the process-wide device_readbacks counter
b28f657 docs(core): two validator doc lines no longer parse as a markdown reference definition
a0e1a95 test: every bare #[ignore] in the slice states why it is ignored
8ad430d feat(core,cpu,autograd): CPU backward for LayerNorm, channel LayerNorm, GELU, linear bias, broadcast add/mul and softmax, with Tape ops
e224419 docs: status, crate READMEs and shape contract describe the vision, spatial and SAM 3.1 stack (Oct 25-27)
e93fc5c fix: the bf16 tied-table budget test counts four LCE stats a row; log1p_exact's doc names ln_wide without a private link
7f9f7a1 refactor(core,cpu): log1p_exact moves into ojas-core beside ln_wide (ft-f40eeed8)
74aa2b2 Merge gp/f9-spatial-backward: CPU backward for conv2d, conv_transpose2d and max_pool2d, with Tape ops (ojas-f9)
f8549e7 Merge gp/78-winpad: window_partition pads and window_merge crops sizes the window does not divide (Lane P, ft-8d3aa337 criterion 2)
c7ff501 feat(core): window_partition pads and window_merge crops a height or width the window does not divide (ft-8d3aa337)
f2640fb docs: make the workspace rustdoc pass with -D warnings (ft-94bc9147)
eb47977 feat(core,cpu,autograd): CPU backward for conv2d, conv_transpose2d and max_pool2d, with Tape ops
7fd9fc3 style(core): order the SAM policy re-export where rustfmt puts it
b4a92af Merge gp/78-samdedup: one rank4 helper, one refusal helper, one softmax row kernel, and the SAM ops' Autocast policy in one test (Lane D, ft-8d3aa337)
cbffba9 Revert "Merge gitpulse/repair-softmax-collapse-in-the-logit-los-4c0e0a2a (8638447): target-excluded cross-entropy"
c8e43e7 fix(train): un-nest the draw_position digit check so clippy -D warnings passes (ft-30dd709ee6b761de3bb096e6f02fc561)
8cadcc7 docs(core): the policy table is a specification checked by a test, not a runtime source
5c0146b docs(core): AutocastClass::Source keeps the backend's tag, as fill passes it through
3a36c57 Merge gitpulse/repair-softmax-collapse-in-the-logit-los-4c0e0a2a (8638447): target-excluded cross-entropy
8bd1ef0 test(core,cpu): state the SAM ops' Autocast policy once and enforce it in one test
cf2809a refactor(core): one refusal helper and one rank4 helper
ec44fae Merge gp/w18-lora-draw: lora_adapter_layout returns adapters in the canonical LoRA-A draw order
8638447 WIP: uncommitted work from the stale worktree repair-softmax-collapse-in-the-logit-los-4c0e0a2a, preserved before its removal (2026-10-27)
dea110a WIP: uncommitted work from the stale worktree ojas-w18, preserved before its removal (2026-10-27)
617bc6d fix(core): attention_layout refuses zero head counts before it divides
ff1c4ea fix(core): fill_dims refuses a zero extent before the dtype, as documented
0817cf9 feat(core,cpu): fill, a device constant (torch.full)
32448ac feat(core,cpu): concat and slice along an axis (SpikeTrack memory assembly)
2086e46 feat(core,cpu): group_norm_forward (SpikeTrack pixel decoder)
ceb1f84 feat(core,cpu): relu_forward (DETR and memory-attention FFNs)
cf2ac57 fix(core): pointwise encoder ops follow the bf16 autocast policy of SiLU and mul
54af0c9 fix(core): axial_rope_2d_tables checks its size and theta before allocating
75880b7 fix(cpu): LayerNorm mean and variance by two-pass f64 sums
43ce3c2 fix(core): the default attention_forward refuses under its own name
d2922fb Merge general attention (PR #3, claude/project-thread-ytaws6) into main with the encoder ops
85ffe0d Merge main (spatial ops) into the encoder forward ops branch
3dabf95 test(ojas-io): size the oversized sparse tensor per host so each allocator refuses it
3e211cd test(ojas-io): size the oversized sparse tensor per host so each allocator refuses it
feba837 test(ojas-io): size the oversized sparse tensor per host so each allocator refuses it
7df5d15 test(ojas-io): keep the oversized sparse file under ext4's file-size limit
a5d603d Revert "ojas-io: skip the 128 TiB sparse-file test where the filesystem cannot size the file"
c0b37cd ojas-io: skip the 128 TiB sparse-file test where the filesystem cannot size the file
629dd36 test(ojas-io): match the sibling thread's wording of the sparse-file size comment
7eb006e ci: make the Linux test step pass
0e62284 test(ojas-io): keep the oversized sparse file under ext4's file-size limit
c766385 test(ojas-io): size the oversized sparse tensor to fit ext4's file-size limit
458c7a1 ci: make the Linux test step pass
75a3054 ci: make the Linux test step pass
9bd2e03 ci: fix rustfmt, the Metal 4 should_panic tests and the macOS Go link
2fb5a5d ci: fix rustfmt, the Metal 4 should_panic tests and the macOS Go link
0d6a6a1 ci: fix rustfmt, the Metal 4 should_panic tests and the macOS Go link
982b206 feat(attention): bidirectional and cross attention with bias and key-length mask
247d1c2 fix(spatial): refuse axial RoPE tables whose angle overflows f32
dd94824 ojas-core, ojas-cpu: forward LayerNorm, channel LayerNorm, exact GELU, linear bias, broadcast add/mul, scale and softmax
9d22a4f feat(spatial): conv2d, transposed conv, max pool, bilinear, interleaved RoPE, window and pixel-shuffle ops for SAM
8ae6014 Merge ft-2c183b71: wgpu one-dispatch residual_add_backward and in-place scale_grad, Metal upload waits and spare binds
def246a wgpu: one-dispatch residual_add_backward, in-place scale_grad, shared multi-tensor scale
bc19d9a perf(metal): run Autocast's bf16-exact linear GEMMs on tessl's bf16 cooperative lane (ft-e15ee76a crit 1)
5aa04db fix(trainer): refuse grad_clip 0 and pin the no-gradient refusal (ft-e15ee76a crit 3)
ca42bfd bench: TapeStepProvider memory per step, tiny and 0.8B-Base, checkpointing on/off (ft-b5e64557 crit 6)
4affd09 ojas-qwen35: adversarial tests for sharded checkpoint loading (ft-02256073)
713fc2e ojas-train: constant, linear and step decay on LrSchedule; name-keyed groups test (ft-b5e64557 crit 13)
```
