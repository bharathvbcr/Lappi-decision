# Delta report: ojas pin a3a78e7 -> e3fe2d0 (2026-12-19)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`e3fe2d08a1b69da48db555caf987cee54248a55b` [V `git -C ../ojas rev-parse HEAD`], on `ojas` branch
`stitch/non-exhaustive-config-builders-pin-bump-jm0-0ca6d6f7-41d0-428b-9e90-7176d6899217` (based on
`ojas/main` `9175ea96`). It is the revision `ojas-cuda/OJAS_PIN` and `ojas-cuda/qd-train-cuda/OJAS_PIN`
are aligned to in the same coordinated rollout.

## 2. The delta

* Advances across 140 commits from `a3a78e72` through `9175ea96` and `e3fe2d08`.
* `ojas-train`: `OptimizerRecipe` and `TrainConfig` (`LappiTrainConfig`) gained optional fields
  (`matrix_lr`, `on_nonfinite`, `tokenizer_hash`, `git_sha`) and are now marked `#[non_exhaustive]`
  with fluent `with_*` builder methods (`OptimizerRecipe::adamw/hybrid` + `with_beta2`,
  `with_lower_layers`, `with_matrix_lr`; `TrainConfig::new/gpt` + `with_grad_accum`,
  `with_max_grad_norm`, `with_epoch`, `with_epochs`, `with_seed`, `with_checkpoint`, `with_eta`,
  `with_on_nonfinite`, `with_tokenizer_hash`, `with_git_sha`).

**Lappi-decision updates.** Migrated all external struct-literal initializers of `OptimizerRecipe`
and `LappiTrainConfig` in `crates/qd-train/tests/{lora_plan,optimizer_table,trainer_loop,ft_data,shard_digest_resume}.rs`,
`crates/qd-train-metal/src/run.rs`, and `crates/qd-train-metal/tests/gpu_rung_b.rs` to the builder API.
Regenerated `Cargo.lock` and added scheduled pin-bump workflow `.github/workflows/ojas-pin-bump.yml`.

## 3. How it was checked

On a Linux sandbox against the sibling `../ojas` checkout at `e3fe2d08` [V]: `cargo fmt --check`,
`cargo check --workspace --all-targets --locked`, `cargo clippy --all-targets -D warnings`,
`cargo test -p qd-train --locked`, and `pytest python/tests/test_pin_gate.py`.
