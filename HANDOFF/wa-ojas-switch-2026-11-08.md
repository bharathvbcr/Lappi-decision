# wA: switch qd-train onto ojas-train (card ft-d066187fdc2e8fab5ada677e516113c8), 2026-11-08

Branch `lane/ft-d066187f-1108` off main 09bab9f. ojas read only: HEAD `dd41efd72436892d45a82ac90249dfd3a436dd50`,
0 dirty files at start, same at last check (re-checked before this file was written).

## Read this first

1. **AC2 is 7 of 8 modules.** `pyjson.rs` stays as a thin adapter (GAP-WA-PYJSON-SERDE-SEAM-ADAPTER-KEPT-2026-11-08).
   ojas's `pyjson::{dumps,obj,float}` take `ojas_io::json::JsonValue`; Lappi holds `serde_json::Value` everywhere
   (held_out.rs, shards.rs, tristate.rs, export.rs, ledger.rs, qd-metal decision/parity_row). The adapter re-exports
   everything value-free from ojas and converts then delegates `dumps`. A full JsonValue migration is the orchestrator's call.
2. **`qd-train-metal` cannot build against ojas dd41efd, with or without this switch**
   (GAP-WA-QD-TRAIN-METAL-QWEN35STEP-RETIRED-AT-DD41EFD-2026-11-08): ojas retired `Qwen35Step` (f678ba7); the replacement
   is `ojas_model::qwen35::TapeStepProvider`, a port outside this card. ojas `c8e43e7` has both the draw-order fix and
   `Qwen35Step`; a pin there would carry the whole card. See AUDIT/wa-ojas-switch-2026-11-08/ojas-pin-delta.md.
3. **Heavy verification: see the "Verification status" table.** Nothing is claimed green that is not listed as run.

## What changed (commit 799a163 and later)

* `crates/qd-train/Cargo.toml`: path deps `ojas-train`, `ojas-io` (`../../../ojas/...`). Neither adds a registry crate:
  ojas-train depends on ojas-core + ojas-io, which have no dependencies (read from their Cargo.toml).
* `lib.rs`: `pub use ojas_train::lappi::{adamw, mock, recipe, run_control, schedule, step, trainer};` so every
  `crate::step::...` / `qd_train::trainer::...` path in untouched files (held_out.rs, shards.rs, objective.rs, tests) still resolves.
* Deleted: `src/{adamw,mock,recipe,run_control,schedule,step,trainer}.rs` (their unit tests went with them, now ojas's)
  and `tests/{adamw_decay_sensitive,adamw_oracle,schedule_oracle}.rs` (ojas has them at `ojas-train/tests/lappi/`).
  **`tests/pyjson_oracle.rs` is kept**: Lappi's copy also checks Lappi's own `ledger::isoformat_utc`, which ojas's copy
  inlines, and it now pins the adapter's bytes against Python.
* `pyjson.rs` rewritten as the adapter; its four dumps unit tests stay, plus one on the conversion (u64 past i64::MAX, integral float stays float);
  the float_repr/float_hex tests were ojas's to keep (identical tests live in ojas-train).
* `d17.rs`, `ledger.rs`, `lora_init.rs` import from `ojas_train::lappi::...`. (The card's `trainer_loop.rs` is `tests/trainer_loop.rs`;
  it only uses `qd_train::` paths that the re-export keeps, so it is unchanged.)
* `ledger.rs::lora_ft_row` calls `lora_param_groups(entries, host, &LoraHostNames { d17_entry: d17::D17_ENTRY, span_head: &span_head::PARAMETER_NAMES })`.
  `tests/lora_plan.rs` does the same. **Argument order differs from the card**: `lora_optimizer_table(entries, host, recipe, names)` takes `names` last (ojas recipe.rs:485-490); followed the code.
* `lora_init::canonical_draw_order` kept but private and no longer a second parser: it calls ojas's `draw_position` and only adds the
  sort and the typed `LoraInitError::{NoDrawPosition, AmbiguousDrawPosition}` that `tests/lora_init.rs:230-254` asserts and ojas's
  stringly `StepError` cannot carry. A unit test holds it equal to `ojas_train::lappi::recipe::canonical_draw_order`.
  `lora_init::draw_position` (pub) was removed: its only caller was `canonical_draw_order` (rg -uu).
* `qd-metal/src/ledger.rs`: `qd_train::pyjson::{dumps,float}` calls are unchanged (the adapter keeps the path); added
  `recipe_hash_is_the_sha256_of_pythons_dumps`, pinned to the digest Python computes (`2a6e99df...cdaaf9`).
* `sha2` and `serde_json` stay in qd-train: held_out.rs and the tests still use them.

## Behavioural delta table (Lappi copy vs ojas-train at dd41efd, per module; `diff` of the files, read in full for recipe/step/run_control/mock/pyjson/schedule, trainer, adamw by diff hunks)

| Module | Delta | Lappi behaviour lost? |
| --- | --- | --- |
| step | contract now in ojas-core; `ParamSpec` + `trainable`, `storage`; `StorageDtype`; `CheckpointContext`; `save_state_with/load_state_with` (defaults delegate); `validate` refuses repeated row positions | No loss; one stricter refusal (repeated row positions, any scale) |
| recipe | + `draw_position`, `canonical_draw_order` (the 2026-10-20 blocker), `LoraHostNames` parameter on the LoRA functions; error path now `StepError` instead of mapping `LoraInitError` to a string | No: same order, same refusals (unit test) |
| schedule | + `Decay` and `with_decay`; cosine default and `to_json` for cosine unchanged | No |
| trainer | trainable-only entries/digest, `CheckpointContext`, decay in checkpoints, `sha256`/`JsonValue` from ojas_io | No (frozen entries do not occur in Lappi) |
| run_control | sha256 and JsonValue from ojas_io; `hex` via `ojas_io::sha256::to_hex` | No |
| mock | + `with_frozen_entry`, `with_trainable_entry` | No |
| adamw | non-finite stored moment/parameter refused before any write (ojas 508e4ec, 1d83b90) | No; stricter |
| pyjson | `JsonValue` in place of `serde_json::Value`; objects keep insertion order and `dumps` sorts | No (adapter converts) |

`git log fecfd5d..HEAD` in Lappi over the 8 modules: 200a2d2 (draw order, carried by ojas ec44fae/c8e43e7) and ffee022 (fmt only). Both accounted for.

## Callers (rg -uu, NOT graph-confirmed; see GAP-WA-DEVMAP-GITPULSE-FACETS-2026-11-08)

qd-train src: objective, ft_data, export, held_out, shards, tristate, d17, lora_init, ledger. Tests: lora_plan, lora_row, optimizer_table, parity, d17_objective,
trainer_loop, ledger_oracle, pyjson_oracle, export, common. qd-metal: `ledger.rs:392,399` (kept on the adapter). qd-train-metal: `args.rs`, `provider.rs`, `run.rs` (via `qd_train::step/recipe/...`).
No `ParamSpec { .. }` struct literal exists outside the definition.

## Open

* GAP-WA-QD-TRAIN-METAL-QWEN35STEP-RETIRED-AT-DD41EFD-2026-11-08, GAP-WA-PYJSON-SERDE-SEAM-ADAPTER-KEPT-2026-11-08,
  GAP-WA-PYTHON-TEST-READS-DELETED-RUN-CONTROL-RS-2026-11-08, GAP-WA-DEVMAP-GITPULSE-FACETS-2026-11-08 (+ the lock gap below).
* AC1 (`make pin`, pin bump) is the owner's; `upstream.lock.json` not edited; already pins 4123dfb.
* Stale prose: `tests/fixture_pins.rs` docs name the deleted tests; `tests/fixtures/adamw-decay-sensitive` is now read only by the pin check.
* Write-gate note: the harness context flagged writes under `.claude/worktrees/...` and `AUDIT/` as "protected repository paths"; the session is in bypass mode and the brief assigned them, so they went through. Flagging in case that policy is meant to bind.

## Verification status

(filled in below from the batch job; anything not listed with an exit code is NOT RUN)

## First command for the next lane

`MAC_HEAVY_MAX_LOAD=48 MAC_HEAVY_MAX_WAIT_S=28800 bash /Users/bharath/Code/research/Lappi-decision/.claude/worktrees/wA-ojas-switch/tools/mac_heavy.sh wA-batch bash /Users/bharath/Code/research/Lappi-decision/.claude/worktrees/wA-ojas-switch/build/wA-batch.sh`
(per-step logs in the scratchpad `out/`, summarised below once it has run).
