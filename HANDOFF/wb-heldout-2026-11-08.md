# HANDOFF: wB-heldout-2026-11-08 (rule 10)

Lane wB of the 2026-11-08 backlog run, card ft-c5ea3e71d03046023cfc3be19c93bc89 ("Hardening
follow-ups an agent can do"), branch `lane/ft-c5ea3e71-1108` from main 09bab9f. Scope this wave
(Fable's ruling): item 4, item 8, the caller of item 6; item 7 is an ask for the ojas side.
No merge, no push, no `gitpulse_complete_task`.

## Status in one line

**Code and tests are written and committed; none of it has been run.** The one batched job
`wB-batch` is queued as ticket 30 behind tickets 2, 7, 8, 9, 10, 15 and 29 (held by
`tessl-w4-int-verify4` since 2026-11-08T19:09Z). Every test and `dev verify` item below is
"not run, ticket 30", never green. Fails-before is therefore also not yet run (see the next
section for how it will be).

## What was measured (read-only, run)

Script: `AUDIT/wb-heldout-2026-11-08/measure_nlink_and_lines.py` (lstat only, bounded 1 MiB reads,
never relinks). Outputs next to it.

| Root | Regular files | `st_nlink > 1` | Lines over 1 MiB |
|---|---|---|---|
| repo checkout `data/` | 124 | 0 | `pool/defect-noul-v1/allowlist.json` 4,542,169 B; `pool/own-swift-corpus-v2/examples.jsonl` 1,037,651 B (11 KB over) |
| repo `campaign/`, `fixtures/` | 57, 66 | 0, 0 | none |
| repo `build/` (incl. `build/heldout`, empty) | 12,025 | 0 | not measured |
| `~/qd-campaign` (all) | 30,402 | **6** | not measured outside the next row |
| `~/qd-campaign/v6-data-2026-10-06` | 261 | **4** | `pool/convert-swe-rebench-filter-v1/rows.jsonl` 7,085,024 B |

The six hardlinked files (all `examples.jsonl`, nlink 2, twins inside one campaign tree, never into
held-out data): `v6-data-2026-10-06/pool-runner6/convert-mnli-v1`, `.../convert-tools-v1` and their
twins under `v6-data-2026-10-06/pool/`; `prep2-2026-10-02/sub-p05` and `prep3-2026-10-02/sub-p05`
`commitpackft-composed-v1`. No held-out root exists on this disk (`data/heldout` absent).

**This trips the brief's stop condition.** The nlink refusal is coded on the branch anyway (it is
not merged) and would refuse the four v6 pool files. Owner/Fable decision needed before it merges:
copy the two v6 pool files so each name has its own inode (the lane did not touch them), or rule
that same-tree twins are admitted. Gap: GAP-WB-HARDLINKED-LIVE-TRAINING-INPUTS-2026-11-08.

Likewise the ruling "refuse an over-long line" with the old 1 MiB bound would refuse real v6 input
(the 7.08 MB row above, the 4.5 MB allowlist). The lane set the guard's line bound to **8 MiB** in all
three guards (the readers' own per-line bound, `qd_prep::decisions::MAX_LINE_BYTES`); the 7.08 MB row
passes with 1.3 MB of margin. That number is the lane's, not the ruling's: GAP-WB-GUARD-LINE-BOUND-V6-ROW-7MB-2026-11-08.

## What changed (commits on `lane/ft-c5ea3e71-1108`: a5e9331, d41d115, then two lint commits)

Re-verification first: each gap was re-read on 09bab9f and still held (item 4: the skip existed in
Python and in BOTH Rust guards, qd-prep and qd-train's in-memory copy; item 8: no nlink check
anywhere, Rust `files.rs::open_regular` compares the handle with `symlink_metadata` at open only;
item 6: no caller; item 7: still ojas-only).

- **Item 4** (`python/qd_data/caller_records.py`, `crates/qd-prep/src/heldout.rs`,
  `crates/qd-train/src/held_out.rs`, `fixtures/caller/guard-cases.json`): a line whose content
  (terminator and one trailing CR removed) is longer than the bound IN BYTES is refused as
  `unscannable` with `<file>: line N is longer than the B-byte line bound ...`, in all three guards.
  One shared oracle: the over-long cases were flipped from clean/record to unscannable and 13 boundary
  cases added (exactly at the bound, +1, CRLF, final line with no newline, multi-byte at the cap by
  bytes not chars, empty lines, line number past clean lines); cases carry `expect_line` and
  `expect_reason: overlong` and all three implementations check the same words. Refusing reads at
  most bound + 2 bytes of a line (tests: an endless line in Python and Rust). Deleted: the drain loops
  and the cross-chunk state in qd-prep and Python, `is_caller_record_line`'s silent skip in all three.
- **Item 8** (`caller_records.py`, `python/qd_train/data_access.py`, `python/qd_train/shards.py`,
  `crates/qd-prep/src/heldout.rs`, `crates/qd-train/src/held_out.rs`): `st_nlink > 1` on a regular
  training member is refused (`st_nlink = N` in the message, nothing relinked). Python: on the opened
  descriptor in `assert_no_caller_records` (every pool/source row open), in `open_shard_member`
  (a name added after the sweep), per entry in the shard sweep, and on manifests in
  `open_training_data`. qd-prep: on the opened file in `scan_path`. qd-train: inside
  `assert_path_not_held_out` (the shards sweep already calls it per entry), plus the new primitives
  `refuse_multiply_linked`, `MemberIdentity::{swept, assert_opened}` and layers `MultiplyLinked`,
  `MemberReplaced`. Symlink to a hardlinked file: refused (target stat). Directory members: skipped.
  **Not done (outside this lane's files): the Rust shard-member swap.** Wiring `MemberIdentity` needs
  `shards.rs` (sweep returns identities) and `files.rs`/`ShardFiles` (open with the identity). Until
  then the Rust reader still does not detect one regular file swapped for another, and the fd-level
  hardlink race is closed only in Python and qd-prep: GAP-WB-RUST-MEMBER-SWAP-NEEDS-SHARDS-AND-FILES-RS-WIRING-2026-11-08.
  Other-device file: not tested (identity includes `st_dev`; no second device available).
- **Item 6's caller** (`crates/qd-preflight`): `qd-release-check check` gains `--ft-ledger` and
  `--train-manifest` and a `train_manifest_file` check, `release_check::train_manifest_check`, which
  calls `qd_export::verify_release_train_manifest(release, ft_ledger, override)` at its signature on
  09bab9f (qd-export not edited; coded against main 09bab9f). Pass only on `Ok(sha)`; every `Err` is
  Fail with the refusal's words (no `--ft-ledger` reads `no ft ledger given`; an unreadable ledger has
  a different message). There is deliberately no not-run branch. **New dependency edge:
  `qd-preflight -> qd-export`** (path, intra-workspace). Cycle check by reading manifests: qd-export
  depends on qd-runtime only (dev: qd-metal, tessl); the only crate that depends on qd-preflight is
  qd-train-metal. `cargo tree` confirmation is in the batch (not run). `Cargo.lock` needs one line
  (`"qd-export"` in qd-preflight's dependencies); not committed, lane wA owns the lock.
  **Residual for the orchestrator:** `Makefile` `RELEASE_CHECK_CMD` and `tools/release_replay.sh` do
  not pass `--ft-ledger`, so `make preflight-release` fails this check until they do;
  `python/tests/test_preflight_release_ledger_binding.py` pins that command.
- **Side effect to know:** `caller_records.py` is in `SHARD_CONTENT_MODULES`, so editing it changes the
  shard code fingerprint; shard sets on disk read as drifted: GAP-WB-CALLER-RECORDS-EDIT-DRIFTS-SHARD-CODE-FINGERPRINT-2026-11-08.

## Item 7: what the ojas side must do (ask only, no code here)

Gap: GAP-MEMORY-HOST-CEILING-CHECK-COVERS-ONLY-TORCH-MPS-ADMISSION-2026-10-17, re-verified open
(`tools/real_ft_run.py device_budget` and `tools/memory_budget.py --mac-host` are the only Mac
admission paths; the ojas Tape/LoRA path has none). From a session rooted in `~/Code/research/ojas`:

1. Predict before the first step: from `gpu_memory_rows.rs` (28 GiB Metal budget today) compute the
   predicted peak `phys_footprint` of the run (model, T, LoRA rank, batch) before any Metal
   allocation, as `memory.py` does for torch-MPS.
2. Read the ceiling, do not hardcode it: `bash tools/mac_heavy.sh --print-limits` (verified on this
   base: `memguard_threshold_mib=32768`, `default_footprint_cap_mib=28672`). Refuse at or above
   `memguard_threshold_mib` (memguard SIGTERMs a process over it; the footprint counts Metal bytes);
   treat `default_footprint_cap_mib` as the cap `mac_heavy.sh` enforces on the job tree.
3. Refuse loudly and typed, naming the prediction, the ceiling, the source of each and the run shape;
   never shrink the run to fit. A prediction that cannot be computed, or limits that cannot be read,
   is `not_run`, not a pass.
4. Tests that fail before: the recorded 2B T=9638 LoRA first-step max of 14.31 GB (ojas bench
   `rows.jsonl` line 4) is admitted; a shape predicted at the ceiling is refused and one just under
   is admitted; unreadable `--print-limits` is `not_run`.
5. Record the closure in ojas's gap ledger and append a resolution here citing the ojas commit and run.

## Verification: NOT RUN (ticket 30)

Job: pid 91719 (`mac_heavy.sh`), ticket 30, label `wB-batch`, log `build/wB-batch.log`, per-step logs
`build/wB-<step>.log`. Command:

```
MAC_HEAVY_MAX_LOAD=48 MAC_HEAVY_MAX_WAIT_S=28800 bash .claude/worktrees/wB-heldout/tools/mac_heavy.sh wB-batch bash .claude/worktrees/wB-heldout/build/wB-batch.sh
```

Steps (each logs its own exit code; none stops the next): `red-cargo` and `red-pytest` run the new
tests against the PRE-FIX source in a scratch copy (fails-before), `green-cargo`
(`-p qd-prep -p qd-train -p qd-preflight --offline --no-fail-fast`), `green-pytest` (the guard,
overlong, hardlink, tools-door, data_access, shards, symlink, line-split, w11a-readers, parity,
fingerprint, adv-shard-root files plus `test_gaps_ledger.py` and `test_lint_gate.py`), `metal-door`
(`-p qd-train-metal --test run_door --test remap`, named by `devmap_affected_tests`), `dev-verify`.

- cargo tests, pytest, fails-before runs: not run, ticket 30, 7 ahead, held by tessl-w4-int-verify4 since 2026-11-08T19:09Z.
- test_gaps_ledger, test_lint_gate (card AC3): not run, same ticket. `ruff check` over `python/qd_data`,
  `python/qd_train` and the two new test files: run, clean. `rustfmt --check` on the touched Rust: clean.
- dev verify: not run, ticket 30 (JSON to be pasted here from `build/wB-dev-verify.log`).

Tests written to fail before the fix (compile-red for the ones that need new API):
`python/tests/test_caller_records_overlong.py`, `python/tests/test_hardlink_refusal.py`,
`crates/qd-train/tests/overlong_line_refusal.rs`, `hardlink_refusal.rs`, `hardlink_primitives.rs`
(does not compile without the new API), the new inline tests in `crates/qd-prep/src/heldout.rs`,
`crates/qd-preflight/tests/release_check_train_manifest.rs` (needs `--ft-ledger`).

## Open (gap ids)

GAP-POOL-GUARD-OVERLONG-LINE-UNSCANNED-PYTHON-AND-RUST-2026-10-17 (open until the batch runs),
GAP-QD-EXPORT-TRAIN-MANIFEST-FILE-SHA-NOT-IN-ANY-TAMPER-EVIDENT-RECORD-2026-10-18,
GAP-WB-GUARD-LINE-BOUND-V6-ROW-7MB-2026-11-08, GAP-WB-HARDLINKED-LIVE-TRAINING-INPUTS-2026-11-08,
GAP-WB-RUST-MEMBER-SWAP-NEEDS-SHARDS-AND-FILES-RS-WIRING-2026-11-08,
GAP-WB-CALLER-RECORDS-EDIT-DRIFTS-SHARD-CODE-FINGERPRINT-2026-11-08,
GAP-WB-BATCH-NOT-RUN-LOCK-QUEUE-2026-11-08,
GAP-MEMORY-HOST-CEILING-CHECK-COVERS-ONLY-TORCH-MPS-ADMISSION-2026-10-17 (ojas side).
DevMap: `devmap_affected_tests` / `devmap_impact` answered with `walk_incomplete` (depth 3, 53
call sites unbound) and `partial_parse` blinds `held_out.rs` and `shards.rs`; Rust callers of private
functions were found by reading, not graph-confirmed.

## First command for the next lane

```
cat .claude/worktrees/wB-heldout/build/wB-batch.log; tail -n 3 .claude/worktrees/wB-heldout/build/wB-*.log
```

then, before any merge: decide the two owner gaps (hardlinked v6 pool files, the 8 MiB bound), wire
`MemberIdentity` into `shards.rs`/`files.rs`, add the Cargo.lock edge, and add `--ft-ledger` to the
Makefile target and `tools/release_replay.sh`.
