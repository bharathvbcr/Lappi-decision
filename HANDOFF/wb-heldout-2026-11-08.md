# HANDOFF: wB-heldout-2026-11-08 (rule 10)

Lane wB of the 2026-11-08 backlog run, card ft-c5ea3e71d03046023cfc3be19c93bc89 ("Hardening
follow-ups an agent can do"), branch `lane/ft-c5ea3e71-1108` from main 09bab9f. Scope this wave:
item 4, item 8, item 6's caller; item 7 is an ask for the ojas side. Fable's rulings and the
adversary's findings of 2026-11-08 are implemented below. No merge, no push, no
`gitpulse_complete_task`. **Merge order: B (this lane) then C (lane wC).**
`python/tests/test_preflight_release_ledger_binding.py` pins wC's Makefile wiring, so it is red on B
alone until C lands.

## Status

Ticket 30 (`wB-batch`) ran once, 2026-11-08T22:25:52Z to 23:02:46Z, on the worktree as it stood then
(UNCOMMITTED mid-rework code), so its results describe that tree, not a commit:

| Step | Result | What it was |
|---|---|---|
| green-cargo | exit 101 (compiled) | qd-preflight `release_check` x3 (expected exit 0, the new NotRun check gives 3: tests updated); qd-prep `stress_v6` s5 (see gap) and s8 (1800 s timeout, the known S8 card ft-b5110a5c); qd-train `caller_records_are_held_out` (a test that encoded the retired skip: updated) and `overlong_line_refusal` (test bug: fixed) |
| green-pytest | 4 failed, 506 passed | two lane test bugs (fixed), two truncated gap-id citations (fixed), `test_lint_gate` (309 findings in tracked files the lane did not touch; the lane's own two fixed) |
| red-cargo, red-pytest | exit 101, exit 2 | the compile-red `hardlink_refusal` target stopped every target; a collection error on the new API: the script is restructured (own `--no-run` step, `--continue-on-collection-errors`) |
| metal-door | exit 101 | sibling drift: the live tessl does not compile against ojas 4123dfb (`ojas_io::npy`, `ojas_core::{FenceError,HostLease,MappedBuffer,Timeline}`, `AdamWScalars`) |
| dev-verify | exit 1 | `DevCouncil state is unavailable in this directory.` (not run) |

Every lane-caused failure was fixed in the commit after the run; **none of those fixes has run.** A
second batch (`build/wB-batch.sh`, same command as below) is needed to verify the commit; until it
runs, nothing here is green. Gaps: GAP-WB-BATCH-NOT-RUN-LOCK-QUEUE-2026-11-08 and the ones named above.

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
`sub-p05/commitpackft-composed-v1`); none is a link into held-out data; no held-out root exists on
this disk. They are ADMITTED and counted.

## What changed (commits on `lane/ft-c5ea3e71-1108`)

Re-verification first: each gap was re-read on 09bab9f and held.

- **Item 4** (`python/qd_data/caller_records.py`, `crates/qd-prep/src/heldout.rs`,
  `crates/qd-train/src/held_out.rs`, `fixtures/caller/guard-cases.json`): a line whose content
  (terminator and one trailing CR removed) is longer than the bound IN BYTES is refused as
  `unscannable`: `<file>: line N is longer than the B-byte line bound ...`, in all three guards. One
  shared oracle: 16 cases added or flipped (at the bound, +1, CRLF, final line without newline,
  multi-byte at the cap by bytes not chars, line number past clean lines, and the REASON for a bare CR
  versus an over-long line); cases carry `expect_line` and `expect_reason` and all three
  implementations check the same words. qd-train now runs the same check order as the streaming
  guards on the same first read of a line (bare CR, foreign separator, over-long, lone CR at the end,
  line bound), so the reason agrees, not only the verdict. **Bound = one number, 8 MiB (`8 << 20`)**,
  equal to qd-prep's `MAX_LINE_BYTES`; a Python test parses the Rust sources to assert the four
  constants are equal; the measured maximum is 7,085,024 bytes. Tests ship a line one byte over 8 MiB
  at the production bound in all three guards. **Memory: only Python and qd-prep read at most bound + 2
  bytes of a line; qd-train's file guard still reads the whole file first**
  (GAP-WB-QD-TRAIN-FILE-GUARD-BUFFERS-WHOLE-FILE-2026-11-08, wave 2: needs files.rs).
- **Item 8, Fable's ruling 1, reduced by construction** (`python/qd_train/data_access.py`,
  `python/qd_train/shards.py`, `crates/qd-train/src/held_out.rs`): the first design built the
  `(st_dev, st_ino)` set of every held-out file and refused a training member in it. The adversary
  showed that branch is unreachable: any training path sharing a held-out inode raises that held-out
  file's `st_nlink` to at least two, and the walk refuses on that first. So the inode set was
  REMOVED (no dead code) and the guard is: **a regular training member with `st_nlink > 1` triggers a
  walk of the configured held-out roots, and any held-out file with `st_nlink > 1` refuses**
  (`st_nlink = N: <held-out path>`). A training twin pair with no held-out link is admitted and
  counted (Python `held_out_check_report` / `open_training_data` check detail "admitted, counted";
  Rust `check_training_path` returns `MemberLinks { count, absent_roots }`). A held-out root that
  cannot be examined (anything but "does not exist": EACCES, ELOOP, ENOTDIR, I/O) or is not a
  directory is REFUSED; the adversary's case (the root's parent at mode 000 read as "absent" through
  `is_dir()`, so a hardlinked member was admitted) is a committed test in both languages. An absent
  root is admitted and reported ("held-out root absent: <path>"). The walk is bounded at 1,000,000
  files, failing closed. **Cost:** the walk runs once per sweep or report (Python `HeldOutLinkScan`,
  used by `held_out_check_report` and the shard sweep; Rust `HeldOutScan` with
  `check_training_path_scanned`; tests pin "N twins, one walk"); qd-train's own `shards.rs` sweep does
  not yet pass a scan (wave 2, after wA). The plain nlink>1 refusal is retired; qd-prep has no
  held-out-root config, so it carries no hardlink check (residual). Residual: the check is
  path-level, so a hardlink swapped in after it is not seen
  (GAP-WB-HARDLINK-CHECK-IS-PATH-LEVEL-POST-CHECK-SWAP-2026-11-08). Directory members are skipped; a
  file on another device was not tested.
- **Ruling 3 (Rust swap detection): open, wave 2 after wA** (GAP-WB-RUST-MEMBER-SWAP-NEEDS-SHARDS-AND-FILES-RS-WIRING-2026-11-08).
  The unused `MemberIdentity` helpers were deleted.
- **Item 6's caller, ruling 4** (`crates/qd-preflight`): `qd-release-check check` has a
  `train_manifest_file` check, `release_check::train_manifest_check`, tri-state: no `--ft-ledger` is
  NotRun; `--train-manifest` is an optional override (absent: the recorded path; recorded path missing
  and no override: Fail from the verifier); verifier `Err` is Fail; `Ok` is Pass. Coded against
  `qd_export::verify_release_train_manifest(release, ft_ledger, override)` at main 09bab9f. **The
  verifier checks the manifest file's sha256 against the release record and the ledger rows the caller
  supplies; it does NOT verify the ledger's row chain (`prev_hash`/`row_hash`) and silently drops
  non-string `ft_row_ids`** (GAP-WB-QD-EXPORT-LEDGER-ROW-CHAIN-NOT-VERIFIED-2026-11-08, wave 2 in
  qd-export), so this lane does not call the binding hash-chained or tamper-evident. The three existing
  `release_check.rs` tests that expected overall PASS now expect NOT_RUN with only this check not run.
  New edge `qd-preflight -> qd-export` (path, intra-workspace; no cycle by reading manifests; `cargo
  tree` is in the batch). `Cargo.lock`: only the one-hunk edge is committed (ojas drift reverted).
  **Preflight tally (read, asserted):** a step exiting 3 sets `notrun`; the target then prints `RESULT:
  NotRun ... This is not a pass.` and exits 3, so a NotRun fails the whole target.
  **For lane wC:** flags `--ft-ledger <path>`, `--train-manifest <path>`; `FT_LEDGER` required
  (`$(call need,qd-release-check,$(FT_LEDGER),FT_LEDGER)`), `TRAIN_MANIFEST` optional:
  `... --repo "$(REPO)" --ft-ledger "$(FT_LEDGER)" $(if $(strip $(TRAIN_MANIFEST)),--train-manifest "$(TRAIN_MANIFEST)")`.
- **Fingerprint drift accepted (ruling 5), guard not moved.** `caller_records.py` is in
  `SHARD_CONTENT_MODULES`, so shard sets on disk read as drifted; the pinned v6 LoRA-2B sets (train
  94bef49a / val 58bd753f) re-pin through ft-cacd1b71's rule-3 byte-identity rebuild, which also
  measures whether scanning the 1-8 MiB rows changes content.

## Security-impact statement

Every change only narrows access; nothing widens it and nothing touches auth, billing, crypto or
secrets. Over-long lines are refused instead of skipped (a place to hide a caller record). A held-out
file with more than one name, a held-out root that cannot be examined, and a walk that cannot finish
are refused. **The fail-open the adversary found is removed:** an unreadable held-out root is no
longer read as absent, so a hardlinked training member is no longer admitted under it. An absent root
is admitted (nothing on disk to alias) and reported. Known limits, filed as gaps: the check is
path-level (a link swapped in after it), qd-train's file guard buffers the file, qd-prep has no
hardlink check, and the ledger row chain is not verified by qd-export.

## Item 7: what the ojas side must do (ask only, no code here)

Gap GAP-MEMORY-HOST-CEILING-CHECK-COVERS-ONLY-TORCH-MPS-ADMISSION-2026-10-17, re-verified open. From a
session rooted in `~/Code/research/ojas`: (1) predict the peak `phys_footprint` before the first step
from `gpu_memory_rows.rs` (28 GiB Metal budget today); (2) read the ceiling from `bash
tools/mac_heavy.sh --print-limits` (verified: `memguard_threshold_mib=32768`,
`default_footprint_cap_mib=28672`), refuse at or above the memguard threshold; (3) refuse loudly and
typed naming prediction, ceiling and run shape, never shrink the run; an unreadable limit or
prediction is `not_run`; (4) tests that fail before: the recorded 2B T=9638 LoRA first-step max of
14.31 GB (ojas bench `rows.jsonl` line 4) is admitted, a shape at the ceiling is refused, one just
under is admitted, unreadable `--print-limits` is `not_run`; (5) record the closure in ojas's ledger
and append a resolution here.

## Verification: the second batch

Command (from the main checkout; the script reads the worktree at run time):

```
MAC_HEAVY_MAX_LOAD=48 MAC_HEAVY_MAX_WAIT_S=28800 bash .claude/worktrees/wB-heldout/tools/mac_heavy.sh wB-batch2 bash .claude/worktrees/wB-heldout/build/wB-batch.sh
```

Steps: `red-cargo` / `red-newapi` / `red-pytest` against a scratch copy of the PRE-FIX base 09bab9f plus
only the new tests and fixture; `green-cargo` (`-p qd-prep -p qd-train -p qd-preflight`);
`green-pytest` (guard, overlong, hardlink, tools-door, data_access, shards, symlink, line-split,
w11a-readers, parity, fingerprint, adv-shard-root, `test_gaps_ledger`, `test_lint_gate`);
`metal-door` (reports `not run - sibling drift` with the first compiler error when the live tessl does
not build against ojas 4123dfb); `dev-verify` (from the worktree root).
`test_preflight_release_ledger_binding.py` is excluded on purpose (pins wC's Makefile).
`test_lint_gate` stays red for the 309 findings in files the lane did not touch
(GAP-WB-LINT-GATE-FINDINGS-ON-MAIN-2026-11-08).

## Open (gap ids)

GAP-POOL-GUARD-OVERLONG-LINE-UNSCANNED-PYTHON-AND-RUST-2026-10-17,
GAP-QD-EXPORT-TRAIN-MANIFEST-FILE-SHA-NOT-IN-ANY-TAMPER-EVIDENT-RECORD-2026-10-18,
GAP-WB-QD-EXPORT-LEDGER-ROW-CHAIN-NOT-VERIFIED-2026-11-08,
GAP-WB-QD-TRAIN-FILE-GUARD-BUFFERS-WHOLE-FILE-2026-11-08,
GAP-WB-HARDLINK-CHECK-IS-PATH-LEVEL-POST-CHECK-SWAP-2026-11-08,
GAP-WB-RUST-MEMBER-SWAP-NEEDS-SHARDS-AND-FILES-RS-WIRING-2026-11-08 (wave 2),
GAP-WB-GUARD-LINE-BOUND-V6-ROW-7MB-2026-11-08, GAP-WB-HARDLINKED-LIVE-TRAINING-INPUTS-2026-11-08,
GAP-WB-STRESS-V6-S5-SPARSE-CATALOG-NOW-REFUSED-BY-LINE-BOUND-2026-11-08,
GAP-WB-METAL-DOOR-SIBLING-DRIFT-TESSL-VS-OJAS-4123DFB-2026-11-08,
GAP-WB-LINT-GATE-FINDINGS-ON-MAIN-2026-11-08, GAP-WB-DEV-VERIFY-STATE-UNAVAILABLE-2026-11-08,
GAP-WB-CALLER-RECORDS-EDIT-DRIFTS-SHARD-CODE-FINGERPRINT-2026-11-08,
GAP-WB-BATCH-NOT-RUN-LOCK-QUEUE-2026-11-08,
GAP-MEMORY-HOST-CEILING-CHECK-COVERS-ONLY-TORCH-MPS-ADMISSION-2026-10-17 (ojas side).

## First command for the next lane

```
tail -n 3 .claude/worktrees/wB-heldout/build/wB-*.log
```
