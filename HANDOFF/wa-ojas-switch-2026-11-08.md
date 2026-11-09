# wA: switch qd-train onto ojas-train (card ft-d066187fdc2e8fab5ada677e516113c8), 2026-11-08

Branch `lane/ft-d066187f-1108` off main 09bab9f. ojas is read only. Live checkout HEAD
`dd41efd72436892d45a82ac90249dfd3a436dd50`, 0 dirty files at start and at the last check before this file was
written. **Verification builds against named `git archive` commits of ojas, never the live checkout.**

## Read this first

1. **AC2/AC4 deviation: 7 of 8 modules deleted.** `crates/qd-train/src/pyjson.rs` stays
   (GAP-WA-PYJSON-SERDE-SEAM-ADAPTER-KEPT-2026-11-08). ojas's `pyjson::{dumps,obj,float}` take
   `ojas_io::json::JsonValue`; Lappi holds `serde_json::Value` in held_out.rs (lane wB), shards.rs, tristate.rs,
   export.rs, ledger.rs and qd-metal. AC4's "Lappi's own remaining uses are unaffected" holds only because of the adapter.
   **Fable's condition (conversion-only) holds, by reading the file:** `pyjson.rs` has no formatting, escaping, float
   `repr`/`hex` or sorting code. It re-exports `CANONICAL*`, `DumpOptions`, `PyJsonError`, `float_repr`, `float_hex`,
   `float_fromhex` from ojas. `dumps` converts serde to `JsonValue` (`to_ojas`: `as_i64`, then `as_u64`, then finite `as_f64`)
   and calls ojas's `dumps`. `obj` and `float` run ojas's `obj` (over the keys) and `float` for the refusal and then build the
   serde value. `tests/pyjson_oracle.rs` (kept) therefore exercises ojas's implementation through the adapter.
   Whether to migrate the crate family off `serde_json` is the orchestrator's decision.
2. **Pin recommendation to the owner (Fable, revised): ojas `dd41efd` + tessl at its live HEAD `bdbfd34dfb55984c9dd539c59e1ecb7dfb0b2d12` + the `TapeStepProvider` port of `qd-train-metal` as its own P0 card.** `qd-train-metal` cannot build against dd41efd, with or without this switch (GAP-WA-QD-TRAIN-METAL-QWEN35STEP-RETIRED-AT-DD41EFD-2026-11-08): ojas f678ba7 retired `Qwen35Step`. ojas c8e43e7 + an older tessl is rejected; the live tessl builds against neither 4123dfb nor c8e43e7. Delta report (4123dfb..dd41efd): `AUDIT/wa-ojas-switch-2026-11-08/ojas-pin-delta.md`. `upstream.lock.json` not edited; `make pin` owner-run. Results obtained at ojas c8e43e7 are "evidence at a pair not recommended".
3. **Nothing in this file is green unless listed with an exit code under "Verification status".**

## Archive recipe (for wB / wC; they use 4123dfb)

Build from a scratch tree OUTSIDE the repo so Lappi's workspace root is not inherited and the live ojas is untouched:

```
SC=<scratch dir outside the repo>/arm
mkdir -p $SC/tree $SC/ojas
git -C <lappi worktree> archive <lappi-sha> | tar -x -C $SC/tree
git -C /Users/bharath/Code/research/ojas archive <ojas-sha> | tar -x -C $SC/ojas
ln -sfn /Users/bharath/Code/research/tessl $SC/tessl
CARGO_TARGET_DIR=$SC/target cargo test --manifest-path $SC/tree/Cargo.toml -p <crates> --offline   # under mac_heavy
```
`crates/*/../../../ojas` then resolves to `$SC/ojas`. Never repoint the shared `.claude/worktrees/ojas` symlink. The batch
script that does this for four arms is `build/wA-batch.sh` (gitignored; copy of its logic above).

## What changed (commits 799a163, 1fbadff, and later)

* `crates/qd-train/Cargo.toml`: path deps `ojas-train`, `ojas-io` (`../../../ojas/...`). ojas-core has no dependencies, ojas-io
  depends on ojas-core, ojas-train on both (read at c8e43e7 and dd41efd): no registry crate is added. `sha2` and `serde_json` stay (held_out.rs, tests).
* `lib.rs`: `pub use ojas_train::lappi::{adamw, mock, recipe, run_control, schedule, step, trainer};` so every `crate::step::...`
  and `qd_train::trainer::...` path in untouched files and tests still resolves.
* Deleted: `src/{adamw,mock,recipe,run_control,schedule,step,trainer}.rs` (their unit tests went with them; ojas carries them) and
  `tests/{adamw_decay_sensitive,adamw_oracle,schedule_oracle}.rs` (ojas has them in `ojas-train/tests/lappi/`).
  **Kept: `tests/pyjson_oracle.rs`**, because it also checks Lappi's own `ledger::isoformat_utc`, which ojas's copy inlines.
* `pyjson.rs`: the adapter above; its four serde `dumps` unit tests stay, plus one on the conversion. The float_repr/float_hex
  tests are ojas's (the same tests live in ojas-train).
* `d17.rs`, `ledger.rs`, `lora_init.rs` import from `ojas_train::lappi::...`. (The card's `trainer_loop.rs` is `tests/trainer_loop.rs`;
  it only uses `qd_train::` paths the re-export keeps, so it is unchanged.)
* `ledger.rs::lora_ft_row` calls `lora_param_groups(entries, host, &LoraHostNames { d17_entry: d17::D17_ENTRY, span_head: &span_head::PARAMETER_NAMES })`;
  `tests/lora_plan.rs` does the same. **Argument order differs from the card**: `lora_optimizer_table(entries, host, recipe, names)` takes `names` last.
* `lora_init::canonical_draw_order` kept, private, and no longer a second parser: ojas's `draw_position` does the parse; this adds the sort and the
  typed `LoraInitError::{NoDrawPosition, AmbiguousDrawPosition}` that `tests/lora_init.rs:230-254` asserts and ojas's stringly `StepError` cannot carry.
  A unit test holds it equal to `ojas_train::lappi::recipe::canonical_draw_order`. The pub `lora_init::draw_position` was removed (only caller: `canonical_draw_order`, by `rg -uu`).
* `qd-metal/src/ledger.rs`: calls on `qd_train::pyjson` unchanged; added `recipe_hash_is_the_sha256_of_pythons_dumps` pinned to the digest Python computes
  (`2a6e99df...cdaaf9`). The batch runs it in the baseline arm (old pyjson, ojas 4123dfb) and the switched arm.
* `python/tests/test_wall_clock_cap_required.py` (one-file scope extension, Fable ruling 4): rule 4 stays asserted, nothing skipped or deleted. It now reads
  ojas's `run_control.rs` through `<repo>/../ojas` and raises `AssertionError` if absent; a new test asserts `qd-train/src/run_control.rs` does not exist and
  `lib.rs` re-exports `run_control` from `ojas_train::lappi`. `crates/qd-train/tests/wall_clock_cap_boundary.rs` asserts the same rule at Lappi's boundary.
  Fails-before: the old test reads `crates/qd-train/src/run_control.rs` at import, which the switch deleted; the batch runs it on commit 8f8442c (step P0, expected red).

## Adversary follow-ups (lock-free, 2026-11-08)

* **Cap enforcement at Lappi's boundary.** `tests/trainer_loop.rs::the_cap_stops_the_loop_between_groups_only` already runs a cap through `qd_train::trainer::train` with an injected clock and asserts `Termination::WallClockCap` (it was never in a moved module, so it was not deleted). Added to `tests/wall_clock_cap_boundary.rs`: a hand-driven clock shows `expired` is false before the cap, true at and after it, and a backwards clock is refused. No real waiting. Neither has been compiled or run yet (batch step A).
* **Which ojas the python test reads.** Steps P and P0 run pytest from the scratch trees `<scratch>/a/tree` and `<scratch>/f/tree`, so `<repo>/../ojas` is the c8e43e7 archive; each step's log prints the resolved path before running.
* **Checkpoint size under `ojas_io::parse_json` (100,000,000-byte input cap, depth 64).** Estimated from the writer's field layout in `ojas-train/src/lappi/trainer.rs` (not measured, [I]): a `loss_log` point is about 73 bytes (`step`, `epoch`, `index`, `loss_hex`), a `steps` record about 155 bytes (five keys, four 20-character hex floats), and `channel_log` adds about 25 bytes per channel per step; call it 250 to 330 bytes per optimizer step. The full recipe is 12,176 steps per seed (campaign/lora-2b-preregistered.json "steps.full_recipe"), so about 3 to 4 MB, roughly 25 to 30 times under the cap; the cap is reached at about 300,000 to 400,000 steps, and `MAX_LOSS_POINTS` (5,000,000 steps) would write about 1.3 to 1.6 GB. Nesting depth of a checkpoint is about 4, far under 64. A real run is nowhere near the limit; only a schedule past roughly 300k steps is written but not resumable. Whether to cap `MAX_LOSS_POINTS` to what the reader accepts is an ojas-side question.

## Rework 2026-11-09 (adversary run 3 at the recommended pair)

* **Checkpoint size limit: BLOCKED, not fixed (GAP-WA-CHECKPOINT-READ-LIMIT-IS-INSIDE-OJAS-TRAIN-2026-11-09).** The checkpoint reader is ojas's `ResumeState::read(ckpt_dir)` (`ojas-train/src/lappi/trainer.rs:1506`), which calls `parse_json(&text)` at :1509 with the default 100,000,000-byte limit. `ojas_io::json::parse_json_with(text, &JsonLimits)` exists, but `ResumeState::read` takes no limits and Lappi has no checkpoint-reading call site, so a Lappi-side bound cannot be passed without editing ojas or re-implementing the reader. Per the brief, stopped; no ojas edit, no loosened limit, no test that passes only after an ojas change. The regression stands: a body of 111,088,910 bytes (the adversary's `adv_switch_moved.rs:177`) is refused where serde_json read it. Needs an ojas card (cap `MAX_LOSS_POINTS` to what the reader accepts, about 300,000 to 400,000 steps at 100 MB, or add `ResumeState::read_with(ckpt_dir, &JsonLimits)` with the bound derived as `MAX_LOSS_POINTS x bytes_per_step_max + slack`; 5,000,000 steps is 1.25 to 1.65 GB by my estimate).
* **Known limit at the recommended pair, stated for the pin ask (Fable ruled the fix is ojas's; the card is the orchestrator's).** `ResumeState::read` refuses a `trainer.json` body above **100,000,000 bytes** (`ojas_io::json::DEFAULT_MAX_INPUT_BYTES`, ojas `ojas-io/src/json.rs:38`; confirmed by the adversary's run at Lappi 82357456 / ojas dd41efd / tessl bdbfd34, `adv_switch_moved.rs:177`, which refused a 111,088,910-byte body with "JSON: input of 111088910 bytes exceeds the 100000000-byte limit"). The registered full recipe is **12,176 steps per seed** (`campaign/lora-2b-preregistered.json`, `steps.full_recipe`: "1 epoch (v5's 12,176 steps per seed)"). The size of a real checkpoint, **about 3 to 4 MB at 12,176 steps, is an estimate**: it is 12,176 x the per-step figure below, and no old-writer checkpoint exists on disk to measure it against (see the compat read). **250 to 330 bytes per step is an estimate, by reading** the writer's field layout (`trainer.rs` ~1330-1390). **No run above the bound** (about 300,000 to 400,000 steps by that estimate) **until the ojas fix lands and the pin moves past it.**
* **Compat read: not run (no old-writer checkpoint found).** Searched for `trainer.json` and `ckpt-*` directories under `/Users/bharath/qd-campaign`, `/Users/bharath/Code` (including `Lappi-decision/{data,build,ledger}`) and `/Users/bharath/.cache` (`find`, depth-unbounded for the first and 8 levels for `ckpt-*`; `mdfind -name trainer.json` also empty). Nothing was read, so no path, sha256 or size; the compatibility of the old writer's `qd-train-checkpoint-v2` bodies with the switched reader is **unverified**. (The format string is unchanged: `CHECKPOINT_FORMAT = "qd-train-checkpoint-v2"`, ojas `trainer.rs:58`.) No scratch tree or target was created for this, so nothing to delete.
* **Intentional stricter behaviour from `ojas_io::parse_json`, recorded, not loosened:** (1) nesting depth: ojas's default limit is 64 (`DEFAULT_MAX_DEPTH`, ceiling 512), serde_json's was 128; a depth-100 document is now refused. (2) duplicate object keys are refused (serde_json: last wins). (3) integers beyond `u64` are refused (serde_json without `arbitrary_precision` read them as floats). Depth actually written, from the writer (`trainer.rs` ~1330-1390): root object (1) holding `loss_log`/`steps`/`host_entries` arrays (2) of objects (3), and `host_entries[i].shape` arrays (4): **maximum depth 4**, so 64 is not a constraint. Ledger rows and the sidecars Lappi writes go through Lappi's serde path (`pyjson`/`tristate`) and are not parsed by `ojas_io::parse_json` anywhere in Lappi (rg); their nesting is a few levels. Duplicate keys and out-of-range integers cannot be produced by the writers (`obj` refuses a repeated key; step counters are `u64`).
* **Python rule-4 test checks the symlink, not the pin** (GAP-WA-WALL-CLOCK-TEST-CHECKS-THE-SYMLINK-NOT-THE-PIN-2026-11-09), no code change.
* **No batch was submitted:** there is no code change to verify. Disk cleanup after the last result: removed the scratch trees `wA-batch-scratch` 1.95 GiB, `-2` 7.23 GiB, `-3` 0.88 GiB, `-4` 0.88 GiB, `target-ojas/` 0.15 GiB, and my early `alt`, `base`, `base2` 0.35 GiB: about 11.4 GiB. The logs under `build/` and the trimmed copies in `AUDIT/` are kept.

## Behavioural delta table (Lappi copy vs ojas-train; `diff` of the files at dd41efd, read in full for step/recipe/run_control/mock/pyjson/schedule and by hunk for trainer/adamw)

| Module | Delta | Lappi behaviour lost? |
| --- | --- | --- |
| step | `ParamSpec` + `trainable`, `storage`; `StorageDtype`; `CheckpointContext`; `save_state_with/load_state_with` (defaults delegate); at dd41efd the contract moved to ojas-core and `validate` refuses repeated row positions | No loss; one stricter refusal (dd41efd only) |
| recipe | + `draw_position`, `canonical_draw_order` (the 2026-10-20 blocker), `LoraHostNames`; error type `StepError` | No: same order, same refusals (unit test) |
| schedule | + `Decay`, `with_decay`; cosine default and cosine `to_json` unchanged | No |
| trainer | trainable-only entries/digest, `CheckpointContext`, decay in checkpoints; `sha256`/`JsonValue` from ojas_io | No (Lappi has no frozen entries) |
| run_control | `sha256`, `hex`, `JsonValue` from ojas_io | No |
| mock | + `with_frozen_entry`, `with_trainable_entry` | No |
| adamw | non-finite stored moment/parameter refused before any write (dd41efd only; ojas 508e4ec, 1d83b90) | No; stricter |
| pyjson | `JsonValue` for `serde_json::Value`; objects keep insertion order and `dumps` sorts | No (adapter converts) |

`git log fecfd5d..HEAD` in Lappi over the 8 modules: 200a2d2 (draw order, carried by ojas ec44fae/c8e43e7) and ffee022 (fmt only). Both accounted for.

## Callers (`rg -uu`, NOT graph-confirmed; GAP-WA-DEVMAP-GITPULSE-FACETS-2026-11-08)

qd-train src: objective, ft_data, export, held_out, shards, tristate, d17, lora_init, ledger. Tests: lora_plan, lora_row, optimizer_table, parity, d17_objective,
trainer_loop, ledger_oracle, pyjson_oracle, export, common. qd-metal: `ledger.rs:392,399` (stay on the adapter). qd-train-metal: `args.rs`, `provider.rs`, `run.rs`.
No `ParamSpec { .. }` struct literal exists outside the definition.

## Open

* Gaps: GAP-WA-QD-TRAIN-METAL-QWEN35STEP-RETIRED-AT-DD41EFD-2026-11-08, GAP-WA-PYJSON-SERDE-SEAM-ADAPTER-KEPT-2026-11-08,
  GAP-WA-DEVMAP-GITPULSE-FACETS-2026-11-08, GAP-WA-PYTHON-TEST-READS-DELETED-RUN-CONTROL-RS-2026-11-08 (addressed by the python fix; stays open until the batch shows it green).
* AC1 (`make pin`, pin bump to c8e43e7) is the owner's.
* Stale prose left alone: `tests/fixture_pins.rs` docs name the deleted tests; `tests/fixtures/adamw-decay-sensitive` is now read only by the pin check.
* Write-gate note: the harness flagged writes under `.claude/worktrees/...` and `AUDIT/` as "protected repository paths"; the session is in bypass mode and the brief assigned them.

## Verification status

**The recommended pair: ojas `dd41efd72436892d45a82ac90249dfd3a436dd50` (read-only `git archive`) + live tessl `bdbfd34dfb55984c9dd539c59e1ecb7dfb0b2d12` (clean), Lappi `82357456`.** Logs: `build/wA-batch-out4/` (run 4), `build/wA-batch-out3/`, `build/wA-batch-out4/`; trimmed copies and the named-test diff are in `AUDIT/wa-ojas-switch-2026-11-08/` (`batch-run1-summary.txt`, `batch-runs2-4-summary.txt`, `named-test-diff.txt`). It took four runs because each found a real defect; the defects and their fixes:

| Defect found by a run | Fix |
| --- | --- |
| run 1: ojas's `run_control::hex` is `pub(crate)` (E0603, 3 sites) | `ojas_io::sha256::to_hex`, `tests/digest_hex.rs` (5f293a8d) |
| run 2: `tests/pyjson_oracle.rs:114` passed ojas's `JsonValue` to the serde adapter (E0308) | dump it with ojas's own `dumps` |
| run 3: my new adapter unit test had the wrong key order in its expected string (`neg` sorts before `nested`); the code was right | fixed the expectation |

**At the recommended pair (run 4, exit 0 each):**
* `cargo test -p qd-train`: **270 passed, 0 failed, 5 ignored** (door tests included: `door`, `caller_records_are_held_out`, and the rest of the crate). Baseline for the named-test diff = pre-switch qd-train at Lappi 09bab9f (no ojas dependency; run 2 step B1, exit 0): 293 ok + 5 ignored.
* **Named-test diff** (`named-test-diff.txt`): 298 baseline tests, 275 after. 29 baseline tests are absent from qd-train and **all 29 are listed as moved and passing in ojas-train** (run 4 D2, `--lib` plus the four `tests/lappi` oracles: 39 passed, 0 failed). 6 tests are new here (digest_hex, the draw-order agreement, the pyjson conversion, three in wall_clock_cap_boundary), all ok. Nothing else disappeared; `tests/pyjson_oracle.rs` is kept and passes through the adapter.
* `ojas_io::sha256::to_hex` resolves at dd41efd (D3: `pub fn to_hex` found, the three imports present).
* `Cargo.lock` committed from the dd41efd build (82357456): qd-train gains ojas-io and ojas-train; ojas-train gains ojas-core and ojas-io; no registry crate.
* qd-metal at ojas dd41efd + tessl bdbfd34 (run 2 B2 baseline vs E2 switched, same ojas and tessl): **identical**: 44 unit tests pass in both including `recipe_hash_is_the_sha256_of_pythons_dumps` (run on the OLD pyjson in B2, so it is a real characterization); the same 3 `tests/ledger_rows.rs` tests fail in both because the scratch tree has no `.venv` python that can import `qd_train.ledger` (environment, not the switch).
* `qd-train-metal --no-run` at dd41efd (run 2 E4): **expected red, captured**: `error[E0432]: unresolved imports ojas_qwen35::{AdamWHyper, BankState, ExternalGrad, Numerics, Precision, Qwen35Step, ...}` at `provider.rs:54`, plus `error[E0308]` at `run.rs:477`. This is the port card's starting point.
* ojas-train's own full test target at dd41efd does not compile in ojas itself: `ojas-train/tests/step_contract_home.rs:7: unresolved import ojas_core::step` (run 3 D2). That is an ojas-side defect, not Lappi's (the moved tests above are run per target and pass). GAP-WA-OJAS-STEP-CONTRACT-HOME-TEST-DOES-NOT-COMPILE-2026-11-08.

**Evidence at a pair not recommended (ojas c8e43e7 + live tessl):** run 2 A1: qd-train lib compiles; the remaining compile error was the pyjson_oracle one (since fixed); A3 `qd-train-metal` and A4 `--workspace --no-run`: red, the live tessl does not compile against c8e43e7 (`ojas_core::FenceError`, `Timeline`, `HostLease`, `AdamWScalars` missing); O ojas-train own tests at c8e43e7: 94 passed, 0 failed. Run 1 at 4123dfb: the live tessl fails (16 errors), so no baseline there.

**Python** (run 2 P, ojas c8e43e7 archive; the test reads `<scratch>/a/ojas`): 6 passed, 1 failed. The failure is `test_quick_gets_the_quick_cap_and_a_named_cap_needs_no_quick`, which runs `git rev-parse` on a pinned commit and the scratch tree has no `.git`; the rule-4 tests pass. Fails-before (run 1 P0, commit 8f8442c): collection error reading the deleted `crates/qd-train/src/run_control.rs`, exit 2. The python result was not re-run at dd41efd; `run_control.rs` is the same there.

**`dev verify`: not run.** `{"error": "DevCouncil state is unavailable in this directory.", "ok": false}` from the worktree in runs 1 and 2 (GAP-WA-DEV-VERIFY-NO-DEVCOUNCIL-STATE-2026-11-08); the orchestrator should run it from a checkout that has DevCouncil state.

**Not run:** `qd-train-metal` tests (cannot build at the recommended pair), qd-metal GPU tests, qd-train-metal at c8e43e7 with a matching tessl, python at dd41efd, `--workspace --no-run` at dd41efd (qd-train-metal is known red, so it would fail by construction).

## First command for the next lane

`MAC_HEAVY_MAX_LOAD=48 MAC_HEAVY_MAX_WAIT_S=28800 bash /Users/bharath/Code/research/Lappi-decision/.claude/worktrees/wA-ojas-switch/tools/mac_heavy.sh wA-batch4 bash /Users/bharath/Code/research/Lappi-decision/.claude/worktrees/wA-ojas-switch/build/wA-batch4.sh`
(per-step logs, each naming its ojas commit, in `build/wA-batch-out4/`; after it runs, `Cargo.lock` is already committed from the dd41efd build).
