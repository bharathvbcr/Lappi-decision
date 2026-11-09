# B4 stage 2: pre-registration (written 2026-11-09, before the stage-2 run and before any reading is analysed)

## Why a stage 2

B4 day 1 (`B4-day1-run.json`) drew `--sample 10000 --seed 20261109` over 40,081 candidates and
stopped at the $50 daily LLM cap after asking 5,367 (6,367 Sonnet readings stored with B1).
Before the remainder ran, the live ledger gained d1 readings: the dry run with the same seed
(`B4-day1b-dryrun.stderr.txt`) drew from 40,161 candidates and found only 1,642 of the 6,367 stored
keys in its 10,000. `SampleCandidates` (Vani `internal/eval/teacher.go`) is a partial Fisher-Yates
over the key-sorted list, so a longer list is a different draw. The campaign freeze predicted this
("B1 is B4's prefix only over an identical candidate list"). `vani teacher` has no `--keys` filter,
and day 1's 10,000-key draw was not saved, so day 1 cannot be resumed as the same sample.

## Design

Stage 2 is a fresh seeded draw over the current candidate list. `vani teacher` skips keys already
stored for this model, fixture and prompt, so the keys it asks are a uniform draw from
(current list minus the keys already read). Sampling without replacement composes across stages:
for any population P contained in both lists, (day-1 asked ∩ P) ∪ (stage-2 asked ∩ P) is a uniform
sample of P. The analysis population is fixed by `campaign/job-model-split-2026-11-09.json`:
snapshot keys only.

- Model: `claude-sonnet-5-5`
- Seed: **20261110** (chosen now, before any reading is read)
- `--sample`: set from the dry run so that `to_ask` is about 3,633 (the day-1 shortfall); the dry
  run's output is saved beside this file.
- Budget: `--budget-usd 35`

## Known limits

- Day 1 stopped on a spend gate, so its asked set may be weakly biased toward shorter postings
  near the stop; B1 (not capped) is not. Stage 2 is not stopped by the cap if it fits the budget.
- Fable has not ratified this stage-2 design: the owner said to force the run. It goes to Fable
  with the next technical question.
- The owed fix is a `--keys` filter and a saved draw-key list in `vani teacher`
  (`GAP-JOB-TEACHER-NO-KEYS-FILTER-DRAW-MOVED-2026-11-09`).

## Spend cap override (billing safeguard bypassed on the owner's instruction)

The owner said "force run the remaining, ignore the $50 dollar limit". Vani validates
`decide.daily_usd.llm` against `MaxDailyUSD = 50.0` (`internal/config/config.go:39`). Stage 2 runs a
one-off binary built from Vani HEAD `7060b7429bf65063224eaafd262bbd0ced338b46` with
`go build -overlay` replacing only that constant (`MaxDailyUSD = 100.0`), and a scratch copy of the
config with `decide.daily_usd.llm = 90` passed through `VANI_CONFIG`. The installed `vani`, Vani's
source tree and the live config are unchanged. The state dir (teacher store, budget ledger) is the
live one, so the spend is metered in the same `llm-2026-11-09.json` ledger. The binary and the
scratch config live only in the session scratchpad.
