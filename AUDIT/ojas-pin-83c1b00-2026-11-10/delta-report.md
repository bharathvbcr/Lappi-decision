# Delta report: ojas pin 2c1436a -> 83c1b00 (2026-11-10)

**Approval.** The owner's "bump if needed, leave no gaps" (2026-11-09). That approval is recorded in
`AUDIT/ojas-pin-2c1436a-2026-11-09/delta-report.md`. This bump is needed because the pinned commit failed its own
test.

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`83c1b003a19121703cdadda41a2ae6b6d6b6d400` [V `git rev-parse`].

* One commit on `2c1436a`, on ojas branch `lappi/train-lora-table-1109` [V `git merge-base --is-ancestor`, exit 0;
  `git branch --contains`].
* Not on ojas `main` and not pushed: the same caveat as 2c1436a.

## 2. The delta

`git diff --stat 2c1436a 83c1b00`: one file, `ojas-train/tests/lora_table_rule.rs`, +3 / -1 [V]. **No library
code changed**, so a LoRA run built at 83c1b00 trains exactly as one built at 2c1436a.

**Why.** The test file's shared `config()` built `LrSchedule::new(LR, 1, 1, 0.0)`, a 1-step run with a 1-step
warmup.

* `LrSchedule::with_decay` refuses `warmup_steps >= total_steps`. So four of its tests panicked in `config()`
  before reaching what they test [V, batch 1 2026-11-10 `ojas-train-test`: 4 failed at `lora_table_rule.rs:234`].
* 2c1436a was committed before any heavy job could run, because the machine was over mac_heavy's load cap for 10
  hours.

**The fix.** The schedule is now `(LR, 2, 1, 0.0)`, the shape `frozen_entries.rs` and this file's own line 352
already use. Two things keep the tests asserting what they did before:

* Step 0's rate is `peak * 1/1` under both schedules.
* The one-batch runs end on `DataExhausted`.

## 3. How it was checked

`tools/mac_heavy.sh lane-fixcheck-1110`, in the ojas worktree at 83c1b00's tree [V]:

* `cargo test -p ojas-train --test lora_table_rule`: 4 passed;
* `cargo clippy -p ojas-train --all-targets -- -D warnings`: exit 0;
* `cargo fmt -p ojas-train -- --check`: exit 0.

The full batch 1, including the fail-first run at pristine da2e81e, re-runs at this pin. Its results go in the
HANDOFF's Verification section.
