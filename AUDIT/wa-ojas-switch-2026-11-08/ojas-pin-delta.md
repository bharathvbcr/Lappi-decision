# ojas pin delta, 4123dfb to c8e43e7 (lane wA, 2026-11-08)

Recommendation to the owner: **pin ojas `c8e43e7`** (ojas ft-30dd709e, "un-nest the draw_position digit
check"), not dd41efd. Scope of the delta: `ojas-train/ ojas-core/ ojas-io/ ojas-qwen35/`.
`make pin` was NOT run and `upstream.lock.json` was NOT edited: both are the owner's.

## Where the pin stands (verified)

* `upstream.lock.json` already pins ojas at `4123dfbe570794d9b498c2bb0614990dee285ec0`
  (`ojas.revision`, line 5). The card's AC1 "pins ojas 4123dfb" is already true; what is missing is the
  `make pin` PASS record and the owner's words in Lappi.
* The owner's 2026-10-19 decision, as the card quotes it: **"Owner decision 2026-10-19 ('choose the
  best'): pin bump YES."** (card ft-d066187fdc2e8fab5ada677e516113c8, description). The card's title
  names the target: 4123dfb.
* **A pin to c8e43e7 (or any revision past 4123dfb) is a new ask, not covered by that decision.** 4123dfb
  itself cannot carry the switch: its `ojas-train` has no `canonical_draw_order`
  (GAP-L1-OJAS-TRAIN-RECIPE-LACKS-CANONICAL-LORA-A-DRAW-ORDER-2026-10-20).
* `git merge-base --is-ancestor 4123dfb c8e43e7` is 0; `git rev-list --count 4123dfb..c8e43e7` is 271
  repo-wide, 43 of them touch the four scoped crates (list at the end).

## Why c8e43e7 and not dd41efd

c8e43e7 has the LoRA-A draw order (`canonical_draw_order`, recipe.rs:307, used at :408, and `LoraHostNames`)
AND still has `ojas-qwen35/src/step.rs` (`Qwen35Step`), which `crates/qd-train-metal` needs
(`git cat-file -e c8e43e7:ojas-qwen35/src/step.rs` succeeds). Both ec44fae and 9fb9f82 qualify too.

**What c8e43e7..dd41efd breaks.** ojas f678ba7 / d12734a retired `Qwen35Step`, its gradient bank and host AdamW
(decision D5, "ojas owns Metal training, through the Tape"; `ojas-qwen35/src/step.rs` does not exist at f678ba7).
`crates/qd-train-metal/src/provider.rs` and `run.rs` name `Qwen35Step`, `BankState`, `ExternalGrad`,
`Numerics`, `Precision`, `Which` and do not build against dd41efd on macOS (and so the main checkout already
fails against the live `../ojas`, independent of this lane). The replacement is
`ojas_model::qwen35::TapeStepProvider` built from `Qwen35TextConfig::tape_spec`. Porting qd-train-metal to it is
proposed as the next pin step on its own card; it is a new `ojas-model` dependency tree and GPU-only tests, and
not part of this card. The same dd41efd also moves the StepProvider contract into ojas-core (29ae56a), makes
`SequenceJob::validate` refuse a repeated row position at any scale, and makes host AdamW refuse a non-finite
stored moment before any write (508e4ec, 1d83b90): none of these is a Lappi break, all are stricter.

## Public-API facts Lappi relies on (read from the ojas source at c8e43e7 unless marked)

| Fact | Where | Effect on Lappi |
| --- | --- | --- |
| `canonical_draw_order`, `draw_position` exist; `lora_adapter_layout` orders LoRA-A by it | ojas-train `lappi::recipe` (:307/:408) | The 2026-10-20 blocker is gone. Lappi's `lora_init` parses names with ojas's `draw_position`; a unit test holds Lappi's typed-error order equal to ojas's `canonical_draw_order`. |
| `LoraHostNames { d17_entry, span_head }` is a parameter: `lora_param_groups(entries, host, names)`, `lora_optimizer_table(entries, host, recipe, names)` | recipe.rs | **Argument order differs from the card text**: `names` is last in `lora_optimizer_table`. Followed the code. |
| `ParamSpec` has pub `trainable`, `storage` (`StorageDtype`, `#[non_exhaustive]`), `ParamSpec::frozen`; `::new` gives trainable F32 | `lappi::step` (in ojas-train at c8e43e7; in ojas-core from 29ae56a, re-exported) | No Lappi `ParamSpec { .. }` literal exists (rg -uu); `::new` sites unchanged. |
| `CheckpointContext`, `save_state_with` / `load_state_with` default-delegating to `save_state` / `load_state` | `lappi::step` | Lappi providers inherit the defaults. |
| `Decay`, `LrSchedule::with_decay`; cosine stays the default and `to_json` for cosine writes the four Python keys | `lappi::schedule` | Cosine paths unchanged. |
| Trainer uses trainable entries only | `lappi::trainer` | No frozen entries in Lappi. |
| `pyjson::{dumps,obj,float}` typed on `ojas_io::json::JsonValue` | `lappi::pyjson` | Lappi keeps `serde_json::Value`; `crates/qd-train/src/pyjson.rs` is a conversion-only adapter (see HANDOFF). |
| `ojas-core`, `ojas-io`, `ojas-train` have no `[dependencies]` beyond each other | their Cargo.toml at c8e43e7 (ojas-core: none; ojas-io: ojas-core; ojas-train: ojas-core, ojas-io), read from a `git archive` | No registry crate is added to Lappi's graph. |

## Commits in 4123dfb..c8e43e7 touching ojas-train/ ojas-core/ ojas-io/ ojas-qwen35/

Command: `git -C /Users/bharath/Code/research/ojas log --oneline 4123dfb..c8e43e7 -- ojas-train/ ojas-core/ ojas-io/ ojas-qwen35/`

```
c8e43e7 fix(train): un-nest the draw_position digit check so clippy -D warnings passes (ft-30dd709ee6b761de3bb096e6f02fc561)
3a36c57 Merge gitpulse/repair-softmax-collapse-in-the-logit-los-4c0e0a2a (8638447): target-excluded cross-entropy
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
