# Branch consolidation, pass 10: handoff (2026-11-18)

Lane: "commit and merge all branches". **Landed 2026-11-18: `main` fast-forwarded from `480e72c6` to
`a2dfa2ca`** (`integrate/pass10-tape-port`, every mergeable branch), after the owed checks below. Not pushed:
main is 139 commits ahead of `origin/main`. (`BRANCH_REPORT.md`, which held the owed list before, is
gitignored since `ca455ff9`, so this file is the record.)

Then, on the owner's word ("merge others", 2026-11-18), every remaining branch:
- `lora-cuda-leg`: rebased onto main and fast-forwarded (`85e90752..3015c642`): the CUDA leg of the LoRA
  reference arm and `campaign/lora-2b-box-2026-11-18.draft.json` (10 open rulings).
- `rebuild/v6-1d33e7da-ran-1109b` (`1e60d9d7`) and `span-pin-8a531e8-verdicts` (`39ae76dc`): merged with
  strategy `ours`, tree unchanged; their content was already on main (ports `47f1f118`, `9f1ee1fc`,
  `31f1022e`, `fd8a06c0`; `git cherry` equivalence). The branches and their worktrees are kept: row `7e09559d`
  records `a6ce5f95` as its code.
`git branch --no-merged main` is empty.

## What the branch holds

- The Tape-port branch and the job-dedupe-audit branch (pass 10, waves 1-2), main through `480e72c6`.
- `5ad84af2`: `crates/qd-prep/src/job_dedupe_audit.rs:639` did not compile under edition 2024 / rustc 1.100
  (`|(g, &m)|` inside an implicitly borrowing pattern); fixed to `|&(g, &m)|`. The file came from
  `data/job-dedupe-audit-2026-11-12`, whose own test had never run.
- `31e1290e`, `ffa76737`: `AUDIT/colab-bench-2026-11-17/`, an A100 throughput bench (bench, not a ledger row).
- `93118283`: `AUDIT/v6-rebuild-rerun-2026-11-17/`, `ledger/mac-v6-rebuild-rerun-2026-11-17.jsonl` (row
  `7e09559d`) and an evidence record for `GAP-V6-TRAIN-MANIFEST-1D33E7DA-MISSING-2026-11-09` (left open).

## Measured

- Pinned layout (ojas `83c1b003`, tessl `31f81446` from `git archive`; the tessl pairing is inferred from the
  ojas delta touching only `ojas-train`), tip `5ad84af2`: `cargo check --workspace --all-targets` passed;
  `qd-train`, `qd-span-extract`, `qd-heads` tests passed; 928 passed in total across those and `qd-prep`.
- v6 rebuild rerun (row `7e09559d`): snapshots `ran, passed=true`, `data_snapshot_hash` and `shard_hash`
  equal to the registered ones (train `94bef49a`, val `58bd753f`). `quick`/`smoke`; `code_fingerprint_version`
  2, so report-only (`ft-cacd1b718acf5eec8c6f113f679fdd49`) is NOT lifted.
- Colab A100 bench: 7,592 / 7,931 tok/s at 8,192 / 16,384 tokens per step; 6.73 units/h (live meter);
  TPU v6e1 5.09 units/h, runtime unreachable. Operator dispatch not established.

## Owed before landing (run 2026-11-18; results below the list)

1. Non-GPU tests of `qd-preflight` and `qd-train-metal` (the crates the Tape-port rewrote; only compiled so far).
2. `qd-prep` `job_split::tests::vani_export_loads_through_the_posting_door`: not run (needs the Vani checkout at
   `crates/qd-prep/../../../../apps/Vani`; two retries were refused by `mac_heavy`, exit 76).
3. The Python files the `real_tokenizer_pipeline.py` conflict reaches, plus `test_gaps_ledger.py`, compared
   against main's tree (main already has reds: `ft-cc9fac73`).
4. `make pin` (qd-pin against the lock).
5. Not owed for landing, recorded: `s8_synth_email_is_byte_identical_at_one_and_eight_threads` timed out at
   1800 s (card `ft-b5110a5c`). [Inferred, by grep, one import level] `synth` and its direct dependencies do
   not import `dedupe` or `lsh`, the qd-prep modules the merges changed, and the `main.rs` change touches no
   synth line; DevMap's trace could not answer (stopped at depth 8). GPU/Metal suites: not run.

### Result of the owed checks (2026-11-18, `mac_heavy` `pass10-owed-try1`, tip `ffa76737`, pinned layout)

| step | RC | reading |
| --- | --- | --- |
| `cargo check --workspace --all-targets` | 0 | |
| `cargo test -p qd-preflight` | 101 | 145 passed, 4 failed, all in `tests/schema_compat.rs`: "no usable Python (>= 3.11)" (`/usr/bin/python3` is 3.9.6), an environment refusal. Rerun with `QD_PYTHON` = the ml venv: **6 passed, 0 failed**. |
| `cargo test -p qd-train-metal` | 0 | 60 passed, 3 ignored |
| `cargo test -p qd-prep --lib` | 0 | 355 passed, including `vani_export_loads_through_the_posting_door ... ok` |
| `qd-pin` (`make pin`'s command) | 1 | "ojas is at e97125a9 but upstream.lock.json pins 83c1b003". Fails identically with main's lock ("... pins da2e81e"): the live ojas checkout has moved past both; not a property of this branch. |
| pytest, 9 files, integration vs main tree | 1 / 1 | 9 failed on both, same tests. 6 of them are **not run** in an archive tree (`git ls-files` / `git rev-parse` exit 128: no `.git`). The 4 `test_gaps_ledger` reds were rerun in the real worktrees: before `1c54de6f` the branch added 14 current records without `question` (28 offenders vs 14); after it, the same 4 tests fail on both trees for main's own reasons (main's 14 missing `question`, `GAP-J4-PIN-TARGET-REMOVED-2026-11-14` status `partly_resolved`, the 1-record partition gap, 4 cited ids absent from the ledger). The branch adds one test, which passes. |

The ojas lock moves from `da2e81e` (main) to `83c1b003` (this branch, owner-approved). The J4 lane's pinned
tree (`lappi-j4-pin`, ojas at `da2e81e`) reads the new lock on its next sync with main.

## Open decisions (owner / Fable)

- Which trainer may write a non-quick LoRA-2B row on a box: `tools/lora_reference_run.py` admits only
  mps/bf16 and cpu/fp32 and marks every row quick; `tools/real_ft_run.py` labels `lora` but does not build
  it; ojas cannot train on CUDA. A box pre-registration is not written.
- Close `GAP-V6-TRAIN-MANIFEST-1D33E7DA-MISSING-2026-11-09` and
  `GAP-PIPELINE-SPLIT-STATUS-COMPUTED-BEFORE-EXCLUSIONS-2026-11-10` on the rerun's evidence.

## Worktrees and outputs kept

- `build/wt-integrate-pass10` (this branch), `build/wt-v6-rerun` (detached at `a6ce5f95`, its `target/`),
  `build/v6-rebuild-rerun-2026-11-17/` (gitignored, about 3 GB of shards).

## First command for the next session

```bash
git -C /Users/bharath/Code/research/Lappi-decision log --oneline -1 main && git -C /Users/bharath/Code/research/Lappi-decision branch --no-merged main
```

Expected: main at this handoff's commit or later; no unmerged branch. Pushing main is the owner's decision.
