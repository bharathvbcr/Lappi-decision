# Delta report: ojas pin 4123dfb -> 2c1436a (2026-11-09)

**Approval.** The owner wrote "bump if needed, leave no gaps" in this lane's session on 2026-11-09, in reply to the
lane's pin proposal (4123dfb -> da2e81e, plus the one ojas commit a LoRA run needs). That proposal is
`HANDOFF/ojas-train-readiness-2026-11-09.md` "The ojas sha". The bump is needed for two reasons:

* `crates/qd-train-metal` refuses a run whose `../ojas` checkout is not at the locked commit, unless `--unpinned-ojas`
  marks the row (`crates/qd-train-metal/src/pin.rs`).
* At 4123dfb the port does not build at all: `Qwen35Step` and `TapeStepProvider` are on opposite sides of the
  4123dfb..dd41efd range.

The gate that requires this file is `crates/qd-preflight/src/pin.rs` `find_delta_report`. It checks the path only.

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`2c1436a8f1890b921b21df7bf36a2d9abb34d410` [V `git rev-parse`].

* It is one commit on ojas `da2e81e43fa2160330bcbf3ab8db12ec4ed873d0`, on ojas branch
  `lappi/train-lora-table-1109`. That branch is the only ref containing it [V `git branch --contains`].
* **Not on ojas `main`, and not pushed.** `origin/main` is `9aafcdc`, an ancestor of da2e81e, 90 commits behind it
  [V]. So the lock's `url` serves neither da2e81e nor 2c1436a until the owner pushes them; this is the same caveat
  4123dfb's report carried. The commit stays reachable locally while the branch exists.
* Why not da2e81e: at da2e81e, `ojas_train::lappi::trainer::train` steps D17 and the span head at 1.0x the schedule.
  The LoRA recipe trains them at `HEAD_LR_SCALE` 0.5x.
  * 2c1436a adds `TableRule`, `train_with_table` and `train_epochs_with_table`, and makes `train` refuse LoRA adapter
    leaves next to host heads.
  * Test: `ojas-train/tests/lora_table_rule.rs`.
  * Gap: `GAP-OJAS-TRAIN-LOOP-USED-FULL-OPTIMIZER-TABLE-FOR-LORA-2026-11-09`.
  * Lappi's `run.rs` calls `train_epochs_with_table`, so da2e81e alone does not build the port.

## 2. The range

`4123dfb` is an ancestor of `2c1436a` [V `git merge-base --is-ancestor`, exit 0]. Commit counts [V `git rev-list --count`]:

| Range | Commits | First-parent | Covered by |
|---|---:|---:|---|
| 4123dfb..dd41efd | 606 | 252 | lane wA's `AUDIT/wa-ojas-switch-2026-11-08/ojas-pin-delta.md` (scope ojas-train, ojas-core, ojas-io, ojas-qwen35; 136 commits touch them) |
| dd41efd..da2e81e | 38 | 6 | ojas `BUILD_REPORT-b3.md`: five b3 wave-1 merges plus one doc fix |
| da2e81e..2c1436a | 1 | 1 | section 1 |
| **4123dfb..2c1436a** | **645** | **259** | |

The five b3 merges, first-parent, oldest first [V `git log --first-parent`]:

* `8008fa7`, b3/mainfix: intra-doc links.
* `1d99a38`, b3/hadamw: the host AdamW check returns a token holding its borrows; one snapshot in the trainer.
* `4a4c22a`, b3/757m: Metal `conv2d_forward` bounds its route before widening; GEMM i32 host bound.
* `67c46bf`, b3/tsp: `TapeStepProvider` skips the prior norm when unneeded; a clip-scale refusal leaves the bank.
* `70b78e6`, b3/757w: wgpu half.

Then `da2e81e`, a doc fix.

Over the seven crates Lappi reaches (`ojas-core ojas-model ojas-train ojas-metal ojas-io ojas-qwen35 ojas-autograd`),
`git diff --stat 4123dfb 2c1436a` reports 294 files changed, +80,411 / -13,834 [V].

## 3. What Lappi builds against at this pin

Path dependencies, all `../../../ojas/<crate>` [V, Cargo manifests at this branch]:

* `crates/qd-train` depends on `ojas-train` and `ojas-io`. It came from lane wA (merge `10cae69d`); `qd_train::{adamw,
  mock, recipe, run_control, schedule, step, trainer}` re-export `ojas_train::lappi::*`.
* `crates/qd-train-metal` (macOS) depends on `ojas-core`, `ojas-io`, `ojas-model`, `ojas-metal` and `ojas-qwen35`,
  and reaches `ojas-train` through qd-train and tessl through ojas-metal.
* `crates/qd-span-extract` depends on `ojas-core`, `ojas-io`, `ojas-metal`, `ojas-model` and `ojas-qwen35`.
* `crates/qd-export` and `crates/qd-metal` depend on tessl only.

**The tessl pair.** ojas da2e81e's b3 gate (`ci_local`, every step) is green against tessl `e5b4f4b` (test-ws 3,814
passed / 0 failed) [V, ojas `BUILD_REPORT-b3.md`]. tessl e5b4f4b is tessl's clean HEAD.

* `upstream.lock.json` has no tessl key and its gate checks only ojas, so the tessl commit is not locked.
* Every qd-train-metal row records the tessl commit it ran on (`run.rs`, the provider text from
  `ledger::git_commit(TESSL_DIR)`).
* This lane builds at tessl e5b4f4b.

## 4. How it was checked

This lane's batch 1 builds and tests this exact pair from git archives, never from the live checkouts:

* ojas-train test, clippy and fmt at 2c1436a;
* a fail-first run of the new test at pristine da2e81e;
* Lappi qd-train and qd-train-metal tests, clippy, and a release build against the 2c1436a worktree;
* `cargo build --all-targets` of qd-span-extract, qd-export and qd-metal: every other crate that reaches ojas or
  tessl.

Results are recorded in the HANDOFF's Verification section.

**The live `../ojas` main checkout is at da2e81e with 21 dirty tracked files** from an editor no session could
reach. So `make pin` in a checkout whose `../ojas` is that directory reports a mismatch (da2e81e is not 2c1436a), and
would report Dirty if it matched. That is a true reading: that checkout is not what builds.

Every build and run in this lane uses an ojas worktree at 2c1436a (clean), which `qd-train-metal`'s `OJAS_DIR`
(`../../../ojas` from the crate) reaches inside the archive tree.
