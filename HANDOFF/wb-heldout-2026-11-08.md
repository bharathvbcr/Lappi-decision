# HANDOFF: wB-heldout-2026-11-08 (rule 10)

Lane wB of the 2026-11-08 backlog run, card ft-c5ea3e71d03046023cfc3be19c93bc89 ("Hardening
follow-ups an agent can do"), branch `lane/ft-c5ea3e71-1108` from main 09bab9f. Scope this wave:
item 4, item 8, item 6's caller; item 7 is an ask for the ojas side. Fable's rulings of 2026-11-08
are implemented below. No merge, no push, no `gitpulse_complete_task`.

**Merge order: B (this lane) then C (lane wC).** `python/tests/test_preflight_release_ledger_binding.py`
pins wC's Makefile wiring, so it is red on B alone until C lands.

## Status in one line

**Code and tests are written and committed; none of it has been run.** The one batched job
`wB-batch` is queued as ticket 30 (pid 91719). Every test, the fails-before runs and `dev verify`
are "not run, ticket 30", never green.

## What was measured (read-only, run)

Script `AUDIT/wb-heldout-2026-11-08/measure_nlink_and_lines.py` (lstat only, bounded reads, never
relinks); outputs `measure-*.json` beside it.

| Root | Regular files | `st_nlink > 1` | Longest line |
|---|---|---|---|
| repo `data/` | 124 | 0 | `pool/defect-noul-v1/allowlist.json` 4,542,169 B; `own-swift-corpus-v2/examples.jsonl` 1,037,651 B |
| repo `campaign/`, `fixtures/` | 57, 66 | 0, 0 | under 8 KB |
| repo `build/` (`build/heldout` empty) | 12,025 | 0 | not measured |
| `~/qd-campaign` (all) | 30,402 | 6 | not measured outside the next row |
| `~/qd-campaign/v6-data-2026-10-06` | 261 | 4 | **7,085,024 B**, `pool/convert-swe-rebench-filter-v1/rows.jsonl` (the measured maximum) |

The six nlink-2 files are all `examples.jsonl` twins inside one campaign tree (v6
`pool-runner6/convert-mnli-v1`, `.../convert-tools-v1` and their `pool/` twins; `prep2`/`prep3`
`sub-p05/commitpackft-composed-v1`). None is a link into held-out data; no held-out root exists on
this disk (`data/heldout` absent, `build/heldout` empty). Under ruling 1 they are ADMITTED and counted.

## What changed (commits on `lane/ft-c5ea3e71-1108`; the last commit carries the ruling rework)

Re-verification first: each gap was re-read on 09bab9f and held (item 4: the skip was in Python and in
BOTH Rust guards, qd-prep and qd-train's in-memory copy; item 8: no hardlink check anywhere; item 6:
no caller; item 7: ojas-only).

- **Item 4** (`python/qd_data/caller_records.py`, `crates/qd-prep/src/heldout.rs`,
  `crates/qd-train/src/held_out.rs`, `fixtures/caller/guard-cases.json`): a line whose content
  (terminator and one trailing CR removed) is longer than the bound IN BYTES is refused as
  `unscannable`: `<file>: line N is longer than the B-byte line bound ...`. One shared oracle, 13
  boundary cases added (at the bound, +1, CRLF, final line without newline, multi-byte at the cap,
  line number past clean lines); cases carry `expect_line` and `expect_reason: overlong` and all
  three implementations check the same words. Refusing reads at most bound + 2 bytes of a line
  (endless-line tests in Python and Rust). Deleted: the drain loops and cross-chunk state, and the
  silent skip in all three. **Ruling 2:** the bound is ONE number, 8 MiB (`8 << 20`), equal to the
  readers' own `qd_prep::decisions::MAX_LINE_BYTES`; the measured maximum is 7,085,024 bytes (1.3 MB
  of margin). `python/tests/test_caller_records_overlong.py` asserts the four constants are equal by
  parsing the Rust sources; tests ship a line one byte over 8 MiB at the production bound in Python,
  qd-prep (`crates/qd-prep/tests/overlong_line_refusal.rs`) and qd-train (fail against the pre-fix skip).
- **Item 8, ruling 1 (option c)** (`python/qd_train/data_access.py`, `crates/qd-train/src/held_out.rs`):
  the door builds the `(st_dev, st_ino)` set of every regular file under the configured held-out roots
  (symlinks not followed; bounded at 1,000,000 files, failing closed) and refuses a training member
  in it (symlink to a hardlinked file included); it refuses outright a held-out file that itself has
  `st_nlink > 1`, and a walk that fails or exceeds the cap. The walk runs only when a member has
  `st_nlink > 1` (the common path costs one stat). A training member with `st_nlink > 1` that shares
  no inode with held-out data is ADMITTED and counted: Python `held_out_check_report` and
  `open_training_data`'s `path_not_held_out` check detail ("... admitted, counted"), Rust
  `check_training_path` returns the count. The plain nlink>1 refusal was RETIRED everywhere (nothing
  left in `caller_records.py`, `shards.py` or `heldout.rs`; qd-prep has no held-out-root config, so it
  carries no hardlink check, a residual). Layer `HeldOutLayer::HardlinkedHeldOut` is new. Residual: the
  check is path-level, so a link made after the check and before the open is not seen in either language.
  Directory members are skipped. A file on another device was not tested (no second device).
- **Ruling 3 (Rust swap detection): open, wave 2 after wA.** The helpers I had added
  (`MemberIdentity`, `refuse_multiply_linked`, layer `MemberReplaced`, `hardlink_primitives.rs`) had no
  production caller and were DELETED. GAP-WB-RUST-MEMBER-SWAP-NEEDS-SHARDS-AND-FILES-RS-WIRING-2026-11-08
  stays open: when wA's `shards.rs`/`files.rs` land, the sweep records `(st_dev, st_ino)` per member and
  `OsFiles` compares the opened handle, with an end-to-end test that renames a decoy over a member on
  the first open (red on 09bab9f).
- **Item 6's caller, ruling 4** (`crates/qd-preflight`): `qd-release-check check` has a
  `train_manifest_file` check, `release_check::train_manifest_check`, tri-state: no `--ft-ledger` is
  NotRun (own reason); `--train-manifest` is an optional override (absent: the path the release
  records; recorded path missing and no override: Fail from the verifier); verifier `Err` is Fail; `Ok`
  is Pass. Coded against `qd_export::verify_release_train_manifest(release, ft_ledger, override)` at
  main 09bab9f (qd-export not edited). **New edge `qd-preflight -> qd-export`**, path, intra-workspace;
  no cycle by reading manifests (qd-export depends on qd-runtime only; dev: qd-metal, tessl; only
  qd-train-metal depends on qd-preflight); `cargo tree` confirmation is in the batch. `Cargo.lock`:
  the one-hunk edge (`"qd-export"` in qd-preflight's dependencies) is committed, every ojas path-drift
  hunk reverted; wA's lock supersedes at merge.
  **Preflight tally (read, asserted):** in the `preflight-release` recipe a step that exits 3 sets
  `notrun`, and `preflight_summary` then prints `RESULT: NotRun - nothing failed, but a check could not
  run. This is not a pass.` and exits `$(NOT_RUN)` (3), so a NotRun fails the whole target (a Fail
  exits 1 first). `test_an_unset_ft_ledger_is_notrun_and_a_notrun_fails_the_whole_target` pins it.
  **Flag text and variables for lane wC** (Makefile `preflight-release`, `tools/release_replay.sh`):
  flags `--ft-ledger <path>` and `--train-manifest <path>`; variable `FT_LEDGER` required
  (`$(call need,qd-release-check,$(FT_LEDGER),FT_LEDGER)`, unset is NotRun) and `TRAIN_MANIFEST`
  optional; command text `... check --release "$(RELEASE_DIR)" --results "$(REPLAY_RESULTS)"
  --min-answered "$(MIN_ANSWERED)" --repo "$(REPO)" --ft-ledger "$(FT_LEDGER)"
  $(if $(strip $(TRAIN_MANIFEST)),--train-manifest "$(TRAIN_MANIFEST)")`.
- **Ruling 5: fingerprint drift accepted, the guard is not moved.** `caller_records.py` is in
  `SHARD_CONTENT_MODULES`, so shard sets on disk read as drifted. The pinned v6 LoRA-2B sets (train
  94bef49a / val 58bd753f) re-pin through ft-cacd1b71's rule-3 byte-identity rebuild, which also
  measures whether scanning the 1-8 MiB rows changes content. Owner informed via the report.

## Item 7: what the ojas side must do (ask only, no code here)

Gap GAP-MEMORY-HOST-CEILING-CHECK-COVERS-ONLY-TORCH-MPS-ADMISSION-2026-10-17, re-verified open
(`tools/real_ft_run.py device_budget` and `tools/memory_budget.py --mac-host` are the only Mac
admission paths; the ojas Tape/LoRA path has none). From a session rooted in `~/Code/research/ojas`:

1. Predict before the first step: from `gpu_memory_rows.rs` (28 GiB Metal budget today) compute the
   predicted peak `phys_footprint` (model, T, LoRA rank, batch) before any Metal allocation, as
   `memory.py` does for torch-MPS.
2. Read the ceiling, do not hardcode it: `bash tools/mac_heavy.sh --print-limits` (verified here:
   `memguard_threshold_mib=32768`, `default_footprint_cap_mib=28672`). Refuse at or above
   `memguard_threshold_mib` (memguard SIGTERMs a process over it; the footprint counts Metal bytes);
   `default_footprint_cap_mib` is the cap `mac_heavy.sh` enforces on the job tree.
3. Refuse loudly and typed, naming prediction, ceiling, the source of each and the run shape; never
   shrink the run to fit. A prediction that cannot be computed, or limits that cannot be read, is
   `not_run`, not a pass.
4. Tests that fail before: the recorded 2B T=9638 LoRA first-step max of 14.31 GB (ojas bench
   `rows.jsonl` line 4) is admitted; a shape predicted at the ceiling is refused and one just under is
   admitted; unreadable `--print-limits` is `not_run`.
5. Record the closure in ojas's gap ledger and append a resolution here citing the ojas commit and run.

## Verification: NOT RUN (ticket 30)

Job pid 91719 (`mac_heavy.sh`), ticket 30, label `wB-batch`, log `build/wB-batch.log`, per-step logs
`build/wB-<step>.log`. Command (from the main checkout):

```
MAC_HEAVY_MAX_LOAD=48 MAC_HEAVY_MAX_WAIT_S=28800 bash .claude/worktrees/wB-heldout/tools/mac_heavy.sh wB-batch bash .claude/worktrees/wB-heldout/build/wB-batch.sh
```

The script reads the worktree at run time. Its fails-before steps rebuild a scratch copy of the PRE-FIX
base 09bab9f and overlay only the new tests and the shared fixture (`red-cargo`, `red-pytest`); then
`green-cargo` (`-p qd-prep -p qd-train -p qd-preflight --offline --no-fail-fast`), `green-pytest` (guard,
overlong, hardlink, tools-door, data_access, shards, symlink, line-split, w11a-readers, parity,
fingerprint, adv-shard-root, `test_gaps_ledger.py`, `test_lint_gate.py`), `metal-door`
(`-p qd-train-metal --test run_door --test remap`), `dev-verify`.

- cargo tests, pytest, fails-before runs, `cargo tree`: not run, ticket 30.
- `test_gaps_ledger`, `test_lint_gate` (card AC3): not run, ticket 30.
  `ruff check python/tests python/qd_data python/qd_train`: run, clean. `rustfmt` on the touched Rust: clean.
- `test_preflight_release_ledger_binding.py`: not run by the batch on purpose (pins wC's Makefile).
- dev verify: not run, ticket 30 (JSON from `build/wB-dev-verify.log`).
- Not compiled either: the Rust edits were only parsed by rustfmt. Treat a compile error in the first
  green-cargo run as likely.

Tests written to fail before: `python/tests/test_caller_records_overlong.py`,
`python/tests/test_hardlink_refusal.py`, `crates/qd-train/tests/{overlong_line_refusal,hardlink_door,
hardlink_refusal}.rs` (`hardlink_refusal.rs` needs the new API, so it is compile-red on the base),
`crates/qd-prep/tests/overlong_line_refusal.rs`, `crates/qd-preflight/tests/release_check_train_manifest.rs`
(needs `--ft-ledger`), and the flipped oracle cases that the existing oracle tests now fail on the base.

## Open (gap ids)

GAP-POOL-GUARD-OVERLONG-LINE-UNSCANNED-PYTHON-AND-RUST-2026-10-17,
GAP-QD-EXPORT-TRAIN-MANIFEST-FILE-SHA-NOT-IN-ANY-TAMPER-EVIDENT-RECORD-2026-10-18,
GAP-WB-GUARD-LINE-BOUND-V6-ROW-7MB-2026-11-08, GAP-WB-HARDLINKED-LIVE-TRAINING-INPUTS-2026-11-08,
GAP-WB-RUST-MEMBER-SWAP-NEEDS-SHARDS-AND-FILES-RS-WIRING-2026-11-08 (wave 2),
GAP-WB-CALLER-RECORDS-EDIT-DRIFTS-SHARD-CODE-FINGERPRINT-2026-11-08,
GAP-WB-BATCH-NOT-RUN-LOCK-QUEUE-2026-11-08,
GAP-MEMORY-HOST-CEILING-CHECK-COVERS-ONLY-TORCH-MPS-ADMISSION-2026-10-17 (ojas side).
DevMap: `devmap_affected_tests` / `devmap_impact` answered with `walk_incomplete` (depth 3, 53 call
sites unbound) and `partial_parse` blinds `held_out.rs` and `shards.rs`; private Rust callers were found
by reading, not graph-confirmed.

## First command for the next lane

```
tail -n 3 .claude/worktrees/wB-heldout/build/wB-*.log
```

then fix whatever the first compile/test run shows, close the gap records with the run results, and
merge B before C.
