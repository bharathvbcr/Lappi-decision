# Branch consolidation, pass 10: handoff (2026-11-18)

Lane: "commit and merge all branches". `integrate/pass10-tape-port` holds every mergeable branch, merged OFF
main; **main has not been moved**. Landing is a fast-forward of `main` to this branch once the owed checks
below show real `test result` lines. (`BRANCH_REPORT.md`, which held this list before, is gitignored since
`ca455ff9`, so this file is the record.)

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

## Owed before landing (none of these is green)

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

Items 1-4 are queued as one `mac_heavy` job (label `pass10-owed-tryN`, bounded retries on exit 75/76),
script and log in the session scratchpad; its result goes into the next commit on this branch.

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
git -C /Users/bharath/Code/research/Lappi-decision merge-base --is-ancestor main integrate/pass10-tape-port && echo ff-ok
```

Then read the owed job's log (`RC` lines and `test result` lines); land only if every red also exists on main.
