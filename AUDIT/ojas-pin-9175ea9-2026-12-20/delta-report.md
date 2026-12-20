# Delta report: ojas pin a3a78e7 -> 9175ea9 (2026-12-20)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`9175ea96448ccfb7954fc3eb1ca2a93bed62e780` [V `git rev-parse HEAD`], on `ojas` `main`
(`Merge pull request #350 from bharathvbcr/train/1219-o2h7`) [V `git log -1`]. It is the rev
`ojas-cuda`'s `OJAS_PIN` and `qd-train-cuda/OJAS_PIN` are set to in lockstep in the same campaign.

## 2. The delta

Five first-parent merges on `ojas` `main` since `a3a78e72` [V `git log --first-parent`]:

* `b1f49245` (#336, `train/1219-o2h5`): ABI v2 (#325) + crates.io prep and CI config
  (#240 #202 #178 #204 #201).
* `fe628920` (#346, `train/1219-o2h6`): Metal BF16 attention (#80), native dequant (#313),
  native KV/paged (#278), `CpuGpt` scoring (#310), shard-name validation (#335).
* `314679b9` (#348, `train/1219-o2t4`): shard index paths (#338), card-capped preflight
  (#339 #340: `8843b916`, `be297f4f`), f32 D17 gradient injection (#341: `f692835d`),
  doc parity (#342).
* `5e3b2b61` (#349, `train/1219-o2t5`): exact strided GPU kernels + fault checks (#345, #343),
  typed `OutOfRange` fault channels (#347: `7bc4ad68`), umbrella crate publishes as `ojas-ml` (#206).
* `9175ea96` (#350, `train/1219-o2h7`): unified `Trainer<P>` (#161) on the shared `StepDriver`
  loop, with `ojas_train::lappi::*` compatibility paths preserved.

**Lappi-decision updates.** `upstream.lock.json` updated to `9175ea96448ccfb7954fc3eb1ca2a93bed62e780`;
`ojas_train::lappi::*` compatibility re-exports remain intact. Struct literals for
`LappiTrainConfig` (`on_nonfinite`, `tokenizer_hash`, `git_sha`) and `OptimizerRecipe`
(`matrix_lr: None`) in `qd-train` tests and `qd-train-metal` were updated with default values
for the fields added by `ojas` PR #350. `Cargo.lock` updated minimally (1 line: `ojas-model`
dropped its direct `ojas-cpu` dependency).

## 3. How it was checked

On Linux against a clean sibling `ojas` checkout at `9175ea96448ccfb7954fc3eb1ca2a93bed62e780` [V]:
`qd-pin` (`make pin`), `python/tests/test_pin_gate.py`, and portable Rust workspace checks.
