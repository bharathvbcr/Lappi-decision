# B5: a second 10,000 Sonnet readings (pre-registration, written 2026-11-10 before any B5 run)

## Why

The owner asked for another 10,000 Sonnet readings on 2026-11-10 ("Let's do an other 10K jobs as
I have $200 that expire in 5 days"). B4 stored 10,007 Sonnet readings (with B1). B5 adds
10,000 more postings, none of them already read by Sonnet under this fixture and prompt.

## Design

B5 continues the B4 stage-2 design (`B4-stage2-prereg.md`): each slice is a fresh seeded draw over
the current candidate list, and `vani teacher` skips keys already stored for this model, fixture
and prompt, so what each slice asks is a uniform draw over the keys not yet read. The analysis
population stays the one fixed by `campaign/job-model-split-2026-11-09.json` (snapshot keys only).

- Model: `claude-sonnet-5-5`; fixture and prompt unchanged (readings must carry prompt_hash
  `b0c029e66b55` and fixture `0cf04ad791d6`, as B4's do).
- Slices: one per UTC day, inside Vani's normal $50 daily LLM cap. No cap override.
  - Slice 1 (2026-11-10 UTC): seed **20261111**, target about 5,000 asked.
  - Slice 2 (2026-11-11 UTC): seed **20261112**, the rest of the 10,000.
  - If a slice falls short, the next slice takes the shortfall. Seeds for any further slice are
    20261113, 20261114, in order.
- `--sample` per slice is set from that slice's dry run so `to_ask` is the slice target, and is
  sized so the slice ends on its plan, not on the spend gate. Each dry run is saved beside this file.
- `--budget-usd 50` per slice (the daily cap; the run's limit is the lesser of this and the cap's
  headroom). B4 day 1 stopped with $39.36 settled under a $50 limit and B4 stage 2 with $26.10
  under $35, so the gate stops about $9-11 below its limit while requests are in flight. Slice 1's
  `--sample` is therefore 6,400 (about 4,800 asked, about $35 at B4's $7.3 per 1,000), not the
  6,700 of its first dry run (5,059 asked), which would have ended on the gate. Revised after that
  dry run and before any B5 question was asked.
- Binary: `/Users/bharath/Code/apps/Vani/vani`, the one B4 day 1 used (built 2026-11-07 15:55
  local, sha256 prefix `54b8390c325d71dc`). The installed binary predates Vani HEAD `7060b74`;
  `B1-vani-source-head.txt` records the source head, not the binary's build commit. B4 stage 2's
  overlay binary was built from the clean HEAD Go sources (the Vani tree's dirty Go files were
  all modified after that build, from 2026-11-09 16:14 local).
- Credentials: `anthropic-account exec --repo /Users/bharath/Code/apps/Vani --no-fallback`.

## Amendment (2026-11-10, while slice 1 ran, before slice 2): slice 2 runs today, cap lifted

The owner said "lift the $50 limit again". Slice 2 runs on 2026-11-10 UTC after slice 1 exits
(never concurrently: two runs on one store could ask the same key twice), with seed **20261112**
and `--sample` set from its dry run so slice 1 + slice 2 asked = 10,000.

It uses the B4 stage-2 override unchanged (`B4-stage2-prereg.md`, "Spend cap override"): the
one-off binary built with `go build -overlay` from Vani HEAD `7060b74` setting
`MaxDailyUSD = 100.0`, and the scratch config with `decide.daily_usd.llm = 90` passed through
`VANI_CONFIG`. Checked before the run: the live config is unmodified since 2026-11-07 15:43 local,
and the scratch copy differs from it only in `llm` (50 → 90) and in the encoding of two string
values. The installed `vani`, Vani's source and the live config stay unchanged. Stage 2's
readings from that binary carried the same prompt hash as the installed binary's.
`--budget-usd 55` (the $90 cap less slice 1's spend leaves about $55).

## Not computed here

Agreement (Sonnet vs Haiku, Sonnet vs d1) is not read until the J1 pre-registration exists,
because held-out and test rows are in the sample. Fable has not ratified the staged design.
