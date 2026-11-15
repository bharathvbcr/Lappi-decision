# Handoff: ojas training readiness for Lappi, 2026-11-09

Lane: `claude/exciting-mccarthy-46bdc5` (Lappi worktree `exciting-mccarthy-46bdc5`), started from the Lappi v2
job-plan session. Task: `docs/lappi-v2-job-plan-2026-11-09.md` §3 "training readiness" (that file is uncommitted
in the main checkout at the time of writing): port `qd-train-metal` to `TapeStepProvider`, build it at a committed
ojas sha, and run runbook §1.2 (`ojas/docs/lappi-lora-mac-runbook.md`), the 60-step Qwen3.5-0.8B bf16 LoRA smoke
against the torch MPS and CPU legs of `tools/lora_reference_run.py`.

## Verdict

**ojas is not yet ready to train Lappi, and the smoke was not run.**

* The port is written and committed (below). Whether it builds and its CPU tests pass is in "Verification".
* **Runbook §1.2 is BLOCKED on data, on both legs.** No ledger row was written for the ojas leg or either torch
  leg, because none ran (rule 5). Bound d' (|Δloss| ≤ 0.02 nats for steps 1-50, then EMA(0.9) ≤ 0.05) is untouched
  and has no verdict.
* Two more things stood between ojas and a Lappi LoRA run, and both are fixed on branches, not on main:
  the loop's optimizer table (ojas) and the provider port (Lappi).

## Ledger rows

None. Rule 5: nothing ran that could write one. Not run: the ojas leg, the torch MPS bf16 leg, the torch CPU fp32 leg.

## What blocks the smoke (re-check of the runbook's data assumptions)

`GAP-OJAS-SMOKE-V6-POOL-MANIFEST-MISSING-AND-NOT-RUN-2026-11-09`.

* v5r: withdrawn (amendment 3), and `lora_reference_run.py` refuses v5 data rules. Confirmed, not used.
* v6: the registered train shards exist at `Lappi-decision/build/shards-v6-lora2b-6bf4abfc/train`. Their header's
  `shard_hash` is `94bef49a…`, which equals amendment 5's. But the pool manifest that produced them
  (`data_snapshot_hash 1d33e7da…`) is on no disk searched (`rg -uu -g train.json` over Lappi `build/`, `data/`, `~/qd-campaign`).
  Amendment 5's paths point into the deleted worktree `agent-a1f396e62c7c2c48d`.
* The only v6-family manifest left is `build/w2d-out-chain11-eaac82e0/data/pool/train.json`. It is status
  **`not_run`** (the composed-file near-duplicate search hit its bound of 12,500,000 candidate pairs), and it is
  another snapshot (`7f85d898…`).
* So:
  * The **ojas leg** refuses. `qd_train::shards::ShardReader::open` runs `open_training_manifest`, which refuses a
    `not_run` snapshot, and `qd-train-metal` refuses the `allow_not_run_snapshot` hatch by design.
  * The **torch legs** cannot run honestly either. `--manifest` is required and its sha256 is written to the row as
    `train_manifest_sha256`, and the only manifest on disk did not produce these shards.
* Found on the way: the two doors differ (`GAP-SHARD-DOOR-RUST-NEEDS-RAN-MANIFEST-PYTHON-READER-DOES-NOT-2026-11-09`).
  The Python `ShardReader` never reads the pool manifest; the Rust one requires it, status `ran`.
* Also missing then: a span-head init at the 0.8B's width, hidden 1024 (`GAP-OJAS-SMOKE-0P8B-SPAN-HEAD-INIT-MISSING-2026-11-09`).
  Now generated and matching its registered pins (see Ruling (d)).

The question went to the job-plan session: regenerate the v6 pool and manifest (a data lane; likely `not_run` again
unless someone rules on the near-dup bound), or rule that a quick parity smoke may use `allow_not_run_snapshot`
on both legs with the reason recorded, or wait for J2's job-row pool.

**Found later: the registered snapshot was itself `not_run`** (`GAP-V6-TRAIN-MANIFEST-1D33E7DA-MISSING-2026-11-09`).
The registered shards' own build row (6bf4abfc, `ledger/mac-v6-lora2b-shards-2026-10-18.jsonl`) ends
`snapshot status=not_run`. So even a recovered manifest would not get those shards through the Rust door; only an
owner ruling on the hatch, or a rebuild that comes out `ran`, opens them. Amendment 5 calls the build "quick,
completed" and does not mention this. The row states no cause. [Inferred] it is the composed-file near-dup bound
that the chain11 build of nearly the same inputs records.

Correction: the decisions pool did not live only in the deleted worktree. `build/pools/pool-v6-decisions-v1` is on
disk at amendment 5's examples sha256 (25a88f6e…), and `load_decision_pool` admits it.

## Ruling (d): a purpose-built parity set

Fable ruled (relayed by the job-plan session): run the parity check on a purpose-built shard set whose own manifest
is `ran`; `smoke-0.8b-60step` stays owed on the registered shards. Done so far, each committed:

* `823cc801`: `AUDIT/ojas-train-readiness-2026-11-09/parity-preregistered.json`, written before the set was built
  and before any leg ran. It is quick and does not promote. It quotes bound d' verbatim and fixes how it is read
  (which loss, the EMA's start, steps 51-60). The shard hash is `pending_before_step_0`. The pre-registered failure
  rule: a `not_run` set is not used, and no leg runs on it.
  * **Deviation from the ruling, stated in the file:** the set uses the whole pool, not a small slice. The door
    refuses a hand-cut slice (examples sha256 and row count). `qd-prep allocate`, the tool that may cut a pool,
    cannot re-run because its upstream inputs are on no disk searched. The pipeline has no partial-pool flag.
  * Shape: decisions only, `--max-seq-len 2048`, batch_tokens 4,096, 60 steps, seed 0, the registered default
    objective only.
  * The weaknesses Fable listed are written into the file: narrower width, fewer tokens per step, a different class
    mix and loss scale, reader parity at 525k sequences untested, amendment 3's step-0 preconditions not discharged.
* `ce9e7c1e`, `d65b7ac6`: gaps (the missing 1d33e7da manifest and its `not_run` snapshot; corrected records for the
  pool and for the span-head-init command).
* `619ba872`: `tools/lora_reference_run.py --prereg`.
  * The default is unchanged (`campaign/lora-2b-preregistered.json`), and a test pins it.
  * The row's recipe records `preregistration`, and a non-default file adds a quick reason ("not a LoRA-2B
    registered row").
  * Tests: `python/tests/test_lora_reference_driver.py` plus `..._adversarial.py`, 75 passed / 1 skipped (via
    `uv run --no-project` over the ml venv, single process). ruff check is clean on both files. `ruff format --check`
    flags both files, but HEAD's copies already fail it, so I did not reformat them.
* `84cdce82`: the 0.8B span-head init, generated by the command `init.span_head.h1024` registers (no `--shared`).
  Its sha256 (63088ca9…) and content digest (8005f2c3…) equal the registered pins. The manifest fixture is
  committed; the file sits in the main checkout's gitignored `data/checkpoints/span-head-init/`.

Still to do, in order: build the set under `mac_heavy` (queued behind batch 1); amend the pre-registration with the
built shard hash and commit; `qd-prereg-bind`; run the three legs; judge against the bound.

## The ojas sha

* No ojas coordinator session was reachable (`GAP-OJAS-TRAIN-READINESS-NO-OJAS-COORDINATOR-REACHABLE-2026-11-09`).
  The sha comes from ojas `BUILD_REPORT-b3.md`.
* **Pin proposal, not applied** (`upstream.lock.json` is unchanged and still names `4123dfb`). Bump ojas
  `4123dfb → da2e81e43fa2160330bcbf3ab8db12ec4ed873d0` with tessl `e5b4f4b`. This needs the owner's yes.
  * da2e81e is ojas main, fast-forwarded from dd41efd on 2026-11-09 18:46Z (local, not pushed). Its b3 gate
    (`ci_local`, every step) is GREEN against tessl `e5b4f4b`: test-ws 3,814 passed / 0 failed / 94 ignored.
  * tessl `e5b4f4b` is the clean tessl HEAD.
  * Delta 4123dfb..dd41efd: wA's `AUDIT/wa-ojas-switch-2026-11-08/ojas-pin-delta.md`.
  * Delta dd41efd..da2e81e: the five b3 wave-1 merges (`hadamw` host AdamW atomic across entries, `tsp`
    TapeStepProvider follow-ups, `757m`/`757w` Metal/wgpu bounds, `mainfix` docs). No pub-signature change
    in `ojas-train/src/lappi/{trainer,mock}.rs` (by `git diff`).
* **A LoRA run also needs one ojas commit beyond da2e81e:** `2c1436a` on ojas branch `lappi/train-lora-table-1109`
  (below). Until ojas main carries it, the pin cannot move to a sha that trains Lappi LoRA.
* ojas main's working tree holds 21 dirty files from an editor nobody could reach, `step_provider.rs` and
  `ojas-core/src/step.rs` among them. Nothing here built from that checkout: every build used `git archive` or a
  separate worktree.

## What changed (commits)

ojas, branch `lappi/train-lora-table-1109`, one commit on `da2e81e`:

* `2c1436a` ojas-train: a LoRA run's optimizer table is `lora_optimizer_table` (`TableRule`).
  * The problem: at da2e81e, `train` (trainer.rs:515) always ran `recipe::optimizer_table`, which puts D17 and
    the span head at 1.0x. The LoRA recipe trains them at `HEAD_LR_SCALE` 0.5x.
  * Additive change: `train_with_table` and `train_epochs_with_table`. `train` now refuses LoRA adapter leaves
    next to host heads.
  * Test: `ojas-train/tests/lora_table_rule.rs`.
  * Tracked as `GAP-OJAS-TRAIN-LOOP-USED-FULL-OPTIMIZER-TABLE-FOR-LORA-2026-11-09`.
  * Not merged to ojas main; that is the owner's call.
  * Its worktree is in this session's scratchpad. The commit is durable in ojas's object store; the directory is
    not, and `git worktree prune` in ojas is safe afterwards.

Lappi, branch `claude/exciting-mccarthy-46bdc5`:

* `10cae69d`: merge of lane wA (`lane/ft-d066187f-1108`, unmerged on main). This makes qd-train's `StepProvider` be
  ojas-core's, which `TapeStepProvider` implements. One conflict, in `qd-train/src/lib.rs`, resolved by keeping
  main's `remap` and wA's re-exports. **This branch therefore carries wA**; merging it merges wA.
* `30513ce7`: the port.
  * `provider.rs` opens `TapeStepProvider` on `MetalBackend`:
    * `open_lora`: bf16 or f32 frozen base; A drawn by `lora_init::recompute_lora_a`, the torch arm's rule;
      B zero; r 16, alpha 16, dropout 0.
    * `open_full`: f32 base only.
    * Both pass the device pre-flight from measured step peaks, given by the new `--preflight-*` flags.
  * `--optimizer-recipe lora` is accepted with `--answer-ids` (the 17 D17 rows). It refuses the lower-layer split,
    `--resume` and `--checkpoint-every`.
  * `run.rs` adds the D17 readout and trains through `train_epochs_with_table(TableRule::Lora)`. It writes
    `loss_log.jsonl` and `plan.jsonl`, exports only a full fine-tune, and writes a LoRA row through `lora_ft_row`.
    That row includes the new `dtype_map` module's digest (Python's `stored_dtypes` formula).
  * Removed: `tests/gpu_tiny.rs`, `tests/gpu_rung_b.rs` and `tests/plan_groups.rs`. They named `Qwen35Step` and its
    `OptimizerPlan`, which ojas-qwen35 no longer exports (`GAP-QD-TRAIN-METAL-TAPE-FULL-FT-AND-RUNG-AB-GPU-TESTS-2026-11-09`).
  * `tests/lora_refusal.rs` is now the LoRA acceptance tests. On the pre-port code `lora` was refused, so they fail
    there.
  * New test: `tests/dtype_map.rs`, against a digest Python computed.
* `67b9733e`: a LoRA row gets `train.span_head_init_digest` from `lora_ft_row` alone. `run.rs` used to insert it
  too, and `lora_ft_row` refuses a row that already carries it.
* `f531b20b`: gaps.

Draw order: the "missing canonical LoRA draw-order change in `ojas-train/src/lappi/recipe.rs`" is **not missing at
da2e81e**. `recipe.rs:274` `draw_position` and `:307` `canonical_draw_order` exist, and `lora_adapter_layout` uses
them. `GAP-L1-OJAS-TRAIN-RECIPE-LACKS-CANONICAL-LORA-A-DRAW-ORDER-2026-10-20` is closed `resolved`.

## Verification

Batch 1 runs CPU-only under `tools/mac_heavy.sh` (label `ojas-train-readiness-batch1`). Its script is in this
session's scratchpad, as `batch1.sh`. Results: see the section appended below when it finishes. Until that section
exists, **nothing in this lane is built or tested**.

## Open

Gaps opened or answered by this lane:

* `GAP-OJAS-SMOKE-V6-POOL-MANIFEST-MISSING-AND-NOT-RUN-2026-11-09` (blocks §1.2)
* `GAP-SHARD-DOOR-RUST-NEEDS-RAN-MANIFEST-PYTHON-READER-DOES-NOT-2026-11-09`
* `GAP-OJAS-TRAIN-READINESS-NO-OJAS-COORDINATOR-REACHABLE-2026-11-09`
* `GAP-LORA-A-DIGEST-NAMES-DIFFER-OJAS-VS-TORCH-2026-11-09`: compare A by value or by prefix-normalised names.
* `GAP-OJAS-TRAIN-LOOP-USED-FULL-OPTIMIZER-TABLE-FOR-LORA-2026-11-09`
* `GAP-QD-TRAIN-METAL-TAPE-FULL-FT-AND-RUNG-AB-GPU-TESTS-2026-11-09`
* `GAP-OJAS-SMOKE-0P8B-SPAN-HEAD-INIT-MISSING-2026-11-09`
* `GAP-L1-OJAS-TRAIN-RECIPE-LACKS-CANONICAL-LORA-A-DRAW-ORDER-2026-10-20` (resolved)

Still open from before: `GAP-L3-LORA-DRIVER-BUILT-2026-10-17` (the torch driver has never run on a real model),
`GAP-BACKLOG-1108-QD-TRAIN-METAL-UNBUILDABLE-AGAINST-LIVE-OJAS-2026-11-08`, closed only when the batch shows the
build green. CUDA training is out of this lane's scope and unchanged: ojas cannot train on a GH200.

Owner decisions:

1. The data ruling above.
2. Merge ojas `2c1436a` to ojas main.
3. The pin bump `4123dfb → da2e81e`, or to the merge sha of (2).
4. Merge this branch, which carries wA.

## First command for the next lane

The span-head init is done. (The earlier draft of this line carried `--shared`, which the registered command does
not have.) Next is the parity-set build. Its script is in this session's scratchpad as `parity_build.sh`; it refuses
a dirty worktree. The core command is the one in the pre-registration's `data.build.command`.
