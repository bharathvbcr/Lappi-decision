# v6 rebuild rerun at the owner-approved fix, 2026-11-17

**The rerun reproduced the registered LoRA-2B shard sets byte for byte, from snapshots that are now
`ran, passed=true`.** This closes the failure recorded in
`AUDIT/ojas-train-readiness-2026-11-09/rebuild/verdict-2026-11-10.md` (68 composed-file near-duplicate
offenders, `ran, passed=false`, no shards).

## The run

- `tools/mac_heavy.sh v6-rerun-2026-11-17`, chain start 2026-11-17T22:38:50Z, end 23:36:49Z (about 58 min; the
  2026-11-10 run took about 21 min, this one ran under a loaded machine). Peak footprint 21.4 GB
  (`/usr/bin/time -l`, `logs/pipeline.log`).
- Tree: a detached worktree at `a6ce5f95` (c172ab7e + the qd-prep crossing seam + the fix: split's
  post-conditions re-derived over the rows the manifests hold, after the exclusions; Fable ruling 4, owner
  2026-11-10 "Approve fix + rerun"). Tracked-dirty 0 before and after the build.
- Inputs, all four hashed at stage 0 and equal to the pins: fetch record `a0841f0d`, L3 exclusions
  `37b84644` (9,141 train rows under 6,332 identity keys), decisions pool `25a88f6e`, composed-v2 `6cad5948`.
- qd-prep release build, its 15 lsh unit tests, and the Python crossing parity test (23 passed, 1 skipped)
  all passed in the same job.
- The pipeline command is the 2026-11-10 chain's, unchanged (`rerun_chain.sh` differs only in paths, the
  output and ledger names, and stage 5).

## What it produced

| | train | val |
| --- | --- | --- |
| snapshot status | `ran, passed=true` | `ran, passed=true` |
| data_snapshot_hash | `1d33e7da82e2...` (= registered) | `3743996d2aee...` (= registered) |
| shard_hash | `94bef49aa2c1...a0ac` (= registered) | `58bd753fc933...2435b` (= registered) |
| slot sequences written | 525,274 of 525,326 (453,987 rows, 378,382,626 tokens) | 23,109 of 23,315 (21,005 rows) |

Shards: `build/v6-rebuild-rerun-2026-11-17/out/shards/{train,train-no-decode,val}` (1.5 GB, 1.5 GB, 36 MB;
gitignored). Ledger rows: `ledger/mac-v6-rebuild-rerun-2026-11-17.jsonl` (a `started` and a `completed` row).

Against the registered build row `6bf4abfc` (`compare-with-6bf4abfc.txt`): 32 of 34 shared metrics are
identical in detail and in `passed`. The 2 that differ are the source-digest list (`code_that_ran`) and the
exclusions-file path in `decontam_exclusion` (same 9,141 rows, same 6,332 keys). One metric is new:
`split_rederived_after_exclusions`, the fix's own evidence.

## What this does NOT establish

1. **The build is `quick` and `run_kind: smoke`**, by the row's own reason: one seed and `--no-repo-history`
   (no rows from this repository's git history). Repo rule 8 excludes such a row from decisions. The registered
   build had the same flags (amendment 5 calls it "quick, completed"), so this is the registered recipe, not a
   new weakness; it also means a promotion-grade campaign still needs its own registration.
2. **Three metrics read `passed: false`**, identically in the registered row: `shard_slots_written` (52 train
   slots excluded: gold line collapses under BPE, or unencodable gold), `val_shard_slots_written` (206 val
   slots), and `span_sequences_written`. The fix did not cause them and did not change them. The span head's
   slice of the data is therefore thinner than the row counts suggest.
3. **The `code_commit` carries `-dirty`** although the tree had no tracked changes. [Inferred] it is the row's
   own untracked ledger file: `c121d5ca` (on the integration branch, not in this tree) fixes that.
4. **Report-only is not lifted.** `ft-cacd1b71` asks for a rebuild under fingerprint rule 3 on current code,
   compared byte for byte with `94bef49a` / `58bd753f`. This rerun used the c172ab7e-lineage code, so it shows
   the sets are reproducible; it does not discharge that card.
5. **No compare against the pinned shard directory** (`build/shards-v6-lora2b-6bf4abfc` is gone). Equal shard
   hashes are the stronger statement.
6. **Not run:** the Rust door (`qd-preflight` with `--run-target cloud`) on these manifests, any training, any
   eval. The pre-registration's shard paths still point at a deleted worktree; it binds by hash, so the paths
   need an amendment but the hashes do not change.
