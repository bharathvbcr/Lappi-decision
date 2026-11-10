# K1 / K2: kb_match teacher readings on B1's keys (pre-registration, written 2026-11-10 before any K run)

## Why

Fable's ruling of 2026-11-10b (`AUDIT/job-model-2026-11-09/fable-ruling-2026-11-10b-kb-ranking.md`,
Q3) after the owner asked that Lappi "closely work with the knowledge base": zero `career.kb_match`
readings exist by any model (`GAP-JOB-KBMATCH-STORE-ABSENT-ZERO-READINGS-2026-11-10`), so the first
spend measures the slot: class balance, the Claude-tier ceiling (Sonnet vs Haiku) and whether
kb_match is decidable at all. K1/K2 are kb_match's B1/B2.

## Design

- Keys: B1's 1,000 (seed 20261109), rebuilt from `teacher_readings.jsonl` as the Sonnet jd_triage
  rows written between B1's start (`B1-started-utc.txt`, 2026-11-09T21:10:19Z) and B2's start
  (21:16:10Z): exactly 1,000 keys, and all 1,000 have a Haiku reading (B2). File:
  `build/job-model-2026-11-09/b1-keys.txt` (gitignored; keys stay on the Mac).
- Binary: built from Vani commit `f1906c0` (branch `claude/teacher-kbmatch-keys-746931`, not merged,
  not installed), `go build -p 2 ./cmd/vani`, sha256 prefix `6a5833b118448294`, in the session
  scratchpad. It adds `vani teacher --task kb_match` and `--keys`.
- K1: `vani teacher --task kb_match --model claude-sonnet-5-5 --keys b1-keys.txt --budget-usd 20`.
  Full KB digest (5,053 bytes at the dry run), no embedding-picked lines. Every reading records the
  KB digest sha, the kbmatch fixture sha and the prompt hash.
- K2: `vani teacher --task kb_match --model claude-haiku-5-5 --keys b1-keys.txt --with-readings-of
  claude-sonnet-5-5 --budget-usd 3`, after K1 exits.
- Dry run (`K1-dryrun.json`, `K1-dryrun.stderr.txt`): 1,000 to ask, mean 3,316 input tokens,
  typical $8.13, worst case $46.93; drawn-key list sha256 `f4f493d5…`. B-runs settled about 1.3×
  their typical figure, so K1 is expected near $10.7.
- Runs only after B6 exits, never concurrently on one store, and only on the owner's yes.
- If the KB digest sha at run time differs from the dry run's, stop and record it: K1 and K2 must
  share one digest.

## Amendment (2026-11-10, before any K run): K1 and K2 run today, cap raised again

The owner chose "Run today instead" over waiting for the 2026-11-11 UTC reset. After B6, today's
LLM ledger is at about $82 of the $90 scratch cap, and K1 needs about $21 of headroom (about $10.7
settled plus the ~$10 the spend gate holds while requests are in flight). So K1 and K2 run on a
second one-off build: Vani `f1906c0` built with `go build -overlay` replacing only
`internal/config/config.go`'s `MaxDailyUSD = 50.0` with `150.0` (that file is unchanged between
`7060b74` and `f1906c0`), sha256 prefix `8297a3548d7d504c`, plus a scratch copy of the live config
with `decide.daily_usd.llm = 120` passed through `VANI_CONFIG`. The scratch config differs from the
live one only in `llm` and in the JSON encoding of one string value. The installed `vani`, Vani's
source, the f1906c0 worktree and the live config are unchanged; the state dir (teacher store,
budget ledger) is the live one. Budgets stay as above: K1 `--budget-usd 20`, K2 `--budget-usd 3`.

## Run notes (after the runs; no reading was analysed)

K1 and K2 ran on 2026-11-10 after B6 exited (03:05:16Z). Both asked and stored 1,000 under one KB
digest (`211ca31a0fee…`). K1: 8 with an unusable slot, settled $11.8611. K2: 0 unusable, settled
$0.6381. The runs saved their drawn key lists into this folder (`K1-draw.keys`, `K2-draw.keys`);
they were moved to the gitignored `build/job-model-2026-11-09/` because posting keys stay out of
the public repo. Both lists hash to the dry run's `f4f493d5…` prefix.

## Not computed here

Agreement and class balance are not read until the J1 pre-registration's kb_match section is
committed. Every kb_match figure is stratified by whether the key is in production's eligible
subset (non-mismatch, at least 30 words).
