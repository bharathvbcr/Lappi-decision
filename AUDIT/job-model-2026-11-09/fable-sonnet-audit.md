# Fable second opinion: Sonnet audit with expiring credits (2026-11-09)

Recorded verbatim from the Fable advisor lane (read-only). The owner asked: "I had some job listings
doing a second audit of a few postings using Sonnet, so not just D1-Ultra. I can audit more jobs
with Sonnet, I have credits that are expiring too. So ask Fable for a second opinion." The lead
spot-checked the cited `vani teacher` flags (`--sample`, `--seed`, `--budget-usd`, `--dry-run`,
`--with-readings-of`, `teacherMaxBudgetUSD = 600.0` at `cmd/vani/teachercmd.go:45,107-115`) and
`manualtriage.MaxEntries = 5000` (`internal/manualtriage/manualtriage.go:63`): present as cited.

---

Read-only. Checked: `fable-ruling.md`, `lappi-v2-job-plan-2026-11-09.md`, `data-inventory-provenance.md`; Vani `cmd/vani/{jobsretriage,jobsretriagebatch,retriagecmd,teachercmd}.go`, `internal/manualtriage/manualtriage.go`, `internal/eval/{teacher,heldout,queue}.go`, `internal/pipeline/runner.go:392-406`, `macos/Sources/VaniApplyKit/RetriageBatch.swift:462`; Lappi `vani_pool.rs`, `campaign/d1-vani-jdtriage-eval-preregistered.json`. Vani DevMap is fresh (gen 3028); its phrase queries return empty by construction (name-only matcher), so only `PromptSHA256` and the `retriage*` structs are graph-confirmed; every other Vani claim is read. Counts below marked [V-script] were recomputed by a Python stream in my scratchpad (counts and field names only, no content); the scratchpad is not evidence, so the committed re-derivation (qd-prep, Rust) is still owed before `GAP-JOB-TEACHER-AGREEMENT-COUNTS-UNREPRODUCIBLE-2026-11-09` [ed.: full id substituted] closes.

## What the existing 3.5k Sonnet readings are (decides their bias)

- `vani jobs retriage KEY` / `--batch KEY...` is the Mac app's manual Sonnet button (`jobsretriage.go:26-37`). Keys are the owner's selected rows or "Top N" = prefix of the shown, ranked list (`RetriageBatch.swift:462-465`, cap 1000, `jobsretriagebatch.go:43`). No sampling, no disagreement rule. [V]
- Same question as the run: built by the run's own `jdtriage.Triager` + `llmbackend.Messages` (`jobsretriage.go:483-494`). Record: `key, slots, model, at, text=TextSHA256(posting), prompt=PromptSHA256(system, summary)+FixtureJSON` (`:569-572`, `manualtriage.go:95-146`). No p, no reasons. A reading is stored only if all four slots are answered with listed options (`readingSlots`, `:585-613`), so abstentions vanish. Store cap `MaxEntries = 5000`, 4 MiB (`manualtriage.go:61-63`); 3,508 already in it. The manual reading outranks the primary in ranking (`:31-33`). [V]
- Bias, against d1's own labels [V-script]: d1 role_fit `strong_fit` 19% in the Sonnet set vs 4% population, `mismatch_domain` 19% vs 47%; sponsorship `sponsors_visa` 18% vs 5%; work_mode `remote` 6% vs 19%; hosts ashbyhq 29% vs 18%, lifeattiktok 6%. It is the owner's queue top, not the population.
- Haiku's 3,668 (`teacher_readings.jsonl`) were all taken on 2026-10-22, one day, covering week-3 postings only; amd.com 23%, databricks 12%; d1 `senior` 64% vs 56%. A one-day census, not a sample. [V-script]
- Prompt stability: one `prompt` hash across all 3,508 Sonnet rows (10-25..11-09) and one `prompt_hash`/one `fixture_sha` across all Haiku rows; the summary is inside both hashes (`manualtriage.go:138-146`, `teacher.go:90-100`). Fixture sha `0cf04ad791d6…` = Lappi `fixtures/caller/career-jd-triage-fixture.json` = `synth_career.rs:77`. So the rubric is byte-identical across d1, Haiku, Sonnet, Lappi, and the target summary was constant from 10-22 on. Primary d1 events carry `triage.<slot>.p` (31,180/31,241), `shadow*`, `disagree`, but no prompt or summary hash [V-script]; 10-18..10-22 stays unverified. `trackcmd.go:253-254` (`PreviousTargetSummary` on replacement) is the lead to close it.
- Recomputed agreement [V-script]: d1-Sonnet role_fit 1,994/3,460 (58%), seniority 2,848/3,460, sponsorship 3,246/3,460, work_mode 2,865/3,460. d1-Haiku: 1,849/3,045 (61%), 2,060/3,031, 2,763/3,046, 2,113/3,046. Sonnet-Haiku (892): 697/892 (78%), 685/883, 882/892 (99%), 804/892. All three agree, role_fit: 472/888 (53%).

## Q1. Does cheap Sonnet change the ruling?

No to the structure, yes to one definition. The pair-dependence above is the point: a d1-involving pair measures the model being retired. **Restate the refuter's ceiling as Claude-tier vs Claude-tier agreement on a uniform sample**, per slot with a CI; d1 is never in the ceiling pair. Teacher of record stays "agreed pair meeting the tier rule": for the extractive slots Sonnet-Haiku are near-unanimous (99% sponsorship), so the pair filter costs almost no yield and keeps a check; for role_fit no teacher is of record (53% three-way), owner labels gate it. "Sonnet single teacher, d1 second reader" is an arm to measure after batch 1, not a ruling to make now. Ruling 1a, metrics, tier rule unchanged. Add: every reported number stratified by teacher pair.

## Q2. Audit design

**Tool: `vani teacher`, never `jobs retriage`.** `vani teacher --model claude-sonnet-5-5 --of <d1 backend> --sample N --seed S --budget-usd B --json` (`teachercmd.go:105-159`): seeded uniform draw with the prefix property (a draw of m is the first m of a draw of n, `teacher.go:414-421`, so batches extend as credits allow); rows keyed by `text_sha256, model, fixture_sha, prompt_hash`, per-slot `reading` state so abstentions are recorded (`teacher.go:64-73`); idempotent re-runs (`store.Has`, `teachercmd.go:305`); `--with-readings-of` for pairing; written to `teacher_readings.jsonl`, which only `evalcmd.go:167` and `teachercmd.go:273` open, so no ranking side effect; no size cap (rg over `eval/teacher.go`). Caps: `teacherMaxBudgetUSD = 600`/run, `cfg.Decide.DailyUSD.LLM`/day. Trap: without `--sample`, `--max` takes the first N in key order (`:310-312`); never run it that way.

Batches, priority order (candidate set frozen first, Q3):
1. **B1 uniform 1,000**, one pre-registered seed. Unbiased d1-vs-Sonnet per slot and class, d1 `p` calibration, population class rates. Every number on disk is biased without it.
2. **B2 Haiku onto B1's keys** (`--model claude-haiku-5-5 --with-readings-of claude-sonnet-5-5`), cheaper, gives an unbiased triple-read set = the ceiling set. Better than extending Sonnet onto Haiku's week-3 census.
3. **B3 disagreement-first**: the ~4,500 role_fit `.disagree` postings (primary vs Opus shadow both answered and differ, `runner.go:400-403`; 5,127 flagged minus 629 Sonnet-read) without a Sonnet reading. Needs a `--keys FILE` or `--disagree` filter on `vani teacher` (owner's Vani change). Highest training value: rows where d1 is most likely wrong, resolved by a third reader.
4. **B4 extend B1** (same seed, n=3,000-5,000) for minority-class recall; stratified oversample of d1 minority classes and low-p rows also needs `--keys`.
Held-out weeks are covered proportionally by the uniform draw; do not oversample them.

Recording: the row identity is already complete; save each batch's `--json` plan/run output and `vani` version into `AUDIT/job-model-2026-11-09/sonnet-audit/`, plus the ledger snapshot (line count + file sha) and seed. Reasons text is not captured by either store (`TeacherSlot.Detail` is the abstain/fail detail); do not add it.

## Q3. Held-out hygiene

Sonnet readings on held-out rows are comparator data: rule 3 governs training processes, `vani teacher` is not one, and `PostingDoor` refuses them at `vani_pool`. What leaks is choosing the tier rule, pair precedence or thresholds after seeing held-out agreement. Order: (1) register the split before any draw, reusing Vani's mechanism (`eval.Splits`, named + salted, `heldout.go:14-33`; `vani export heldout`, `main.go:110`) but with the plan's rule (last week by `seen_at`, employer/ATS bucket, MinHash closure) as a new named entry, recorded in `campaign/` too; (2) snapshot the ledger (lines + sha), derive assignments once, export `signatures.json`; (3) only then run B1. Lappi has no time/employer split code today (rg over `qd-prep/src`): a gap.

## Q4. Other changes; what must not happen

Worth it: arm (c') heads on d1 rows with Sonnet-resolved disagreements (B3); a Sonnet-only arm only if the audit passes ~10k rows, else it is small-data vs 30k. Not worth it: reasons text. Must not: Sonnet via `jobs retriage` (queue bias, ranking side effect, 5,000 cap); Sonnet standing in for owner labels at `Verdict()` (rule 2/7); thresholds or admission rules set after held-out agreement is read; `--max` without `--sample`.

## Q5. Owner must do/decide

1. Yes/no to the freeze order in Q3 before any spend. 2. Vani change: `--keys FILE`/`--disagree` on `vani teacher`; new `eval.Splits` entry. 3. Run `vani teacher --dry-run --sample 1000 --seed S --json`: it measures the real prompts at the configured prices (`teacherMeasure`, `:316-321`); do not map credits from my arithmetic. Rough shape only: description median ~1.4k tokens (p90 2.2k, p99 3k) + fixed prompt overhead the dry run prints; output ~150 tokens with thinking (`kbMatchTypicalOut`). 4. Pick and pre-register the seed. 5. Raise `decide.daily_usd.llm` for audit days or split runs under the $600/run cap. 6. Whether to buy an Opus slice on B1 keys for a second ceiling (cost).

## Changes to the plan (`docs/lappi-v2-job-plan-2026-11-09.md`)

- §1 table "≥2 teachers": replace [U] figures with the recomputed ones above, labelled [V-script, re-derive in qd-prep]; add sampling provenance (Sonnet = owner top-N; Haiku = 10-22 census).
- §2.3 Comparators: Sonnet uniform B1 is the reference comparator; Haiku on B1 keys is the ceiling pair.
- §2.4 Refuter: ceiling = Claude-tier vs Claude-tier on the uniform sample, CI, d1 excluded.
- §2.7 Splits: add "registered in Vani `eval.Splits` and `campaign/` with ledger snapshot before any audit draw".
- §4 add decision 6: audit batches B1-B4, seed, `vani teacher --keys`; reword decision 3 to the dry-run command.
- §5 J0: add split registration, `--keys`, B1 before B3; J2: pairs exporter does not exist in either repo, and `vani_pool::agree` takes exactly two readings (`vani_pool.rs:120,165`), so three-reader rows need a pair-precedence or n-reading rule, pre-registered.
- §7: `GAP-JOB-ROLE-FIT-TARGET-SUMMARY-HASH-UNKNOWN-2026-11-09` [ed.: full id substituted] narrowed (constant 10-22..11-09; 10-18..10-22 open; d1 events record no hash). New gaps: no pairs exporter; no time/employer split code in Lappi; DevMap phrase queries unanswerable by construction.
