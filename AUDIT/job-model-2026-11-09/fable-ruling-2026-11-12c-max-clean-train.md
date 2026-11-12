# Fable ruling 2026-11-12c: maximum clean train data

The owner said, while ruling 12b was being carried out: "Try to have maximum training data and cleaned as much as
possible". The lead brought new counts (presence and backend names only) and asked Fable four follow-up questions:
census scope, the $180 split, train-only cleaning, and the audit and successor prereg. Fable ran read-only, in the
same lane as 12b. The text below is its ruling, verbatim.

Lead's note on q5, added after the ruling: Vani documents that the title rule drops a posting **before** triage.
`internal/jobview/job.go:319-322` says: "PrefilterDrop says the next run's prefilter would drop this untriaged
posting before triage: ... "title" (a title_signals.read reading a drop rule names)". And
`internal/config/legacy.go:42` says: ""title" is the deterministic title reader (title_signals.read)". These are
doc comments, read directly; the code path was not traced, and DevMap has no Vani index. So q5's premise is
**[V] for the documentation only**, not for the code.

---

## Fable ruling: job data v2, maximum clean train data (2026-11-12c)

Read-only; nothing written or run. I read no slot value, agreement or class count. DevMap is still stale and I did not call GitPulse [U]; code claims come from direct reads. I did not recheck the lead's new counts [U]. The candidate rule and the `vani teacher` flags (`--model`, `--of`, `--keys`, `--sample`, `--seed`, `--dry-run`, `--json`) are confirmed from `internal/eval/teacher.go:417-446` and `cmd/vani/teachercmd.go:126-136` [V].

The owner's words change how train is built and where the money goes. They do not change any held-out rule, bar or order from ruling 2026-11-12b.

### A. Census scope and Haiku+d1 rows

- **Census: the 23,157 d1-read, non-inherited postings only (~$14).** This replaces "all 47k unread" in 12b step 2, which the tool cannot do. It includes the 4,587 post-cutoff keys, which need Haiku anyway as the comparator and ceiling reader.
- **Title-only postings (21,767): no spend now, not in train by default.**
  - The model replaces d1, so its production population is what d1 reads [I].
  - They have no admissible second reader: J2 admits d1 only from the ledger [V, handoff], and the title rule is not a reader under the pair rule.
  - They stay in the split, flagged `title_rule_primary`, as a report-only stratum.
  - Headline metrics and uniform reference draws cover the d1-read population only. This amends my 12b line that draws cover every flagged posting: text-quality flags are still drawn, backend strata are not. It is a population definition in a new pre-registration, fixed before any label is read, so it shrinks nothing.
  - Condition: the lead cites the Vani `file:line` showing title-rule postings never reach the model. Until then this is [U] and is owner question q5.
- **Untriaged (2,104) and inherited (250):** flagged, with no spend and no train rows.
- **Haiku+d1 agreed rows are full arm-c rows.** The pair rule says so and the owner accepted ruling 9 [V]. They carry weight 1.0. I add two report-only items, read after decidability:
  - **`c_sonnet_pairs`:** arm c refit on Sonnet-containing pairs only, with the same grid, seeds and test rows. It shows whether the cheap rows helped or hurt.
  - **Label-noise check:** on train keys that have all three readers, the share of Haiku+d1 agreed rows that Sonnet contradicts, per slot. Those keys were not drawn uniformly, and the report says so.
- **Stratify every arm-c number by teacher pair,** as J1 already requires. Haiku+d1 agreement selects easier postings [I]; print row counts per pair beside each number.

### B. Re-split of the $180

| Step | What | Cap |
| --- | --- | --- |
| 1 | Key and binding pilot (12b step 1) | $5 |
| 2 | Haiku census on d1-read keys, before the freeze, values stored unread | ~$14 |
| 3 | Uniform Sonnet reference on val and post-cutoff test (12b step 4, unchanged) | $80 |
| 4 | Targeted Sonnet on train keys | the remainder, at least ~$81 |

- **Step 3 will likely underspend.** Sonnet on every post-cutoff d1-read key costs about $33. Unspent money moves to step 4.
- **Step 4 targets train keys where Haiku and d1 disagree on any slot.** Uniform Sonnet on train is refused as a use of this money. On a key that already agrees, Sonnet replaces d1 in the pair and can only keep or lose the row. On a disagreeing key it can add one.
- **Ordering.** The disagreement list is train agreement. It is built only after the successor is committed, the split is frozen and the decidability row is written.
- **Draw order.** Keys where either reader gives a headline minority class come first, then seeded order. Each key carries `targeted`, its batch and its seed.
- **The pair rule is not bent.** A Sonnet/Haiku disagreement is not rescued by d1. Report rows gained and rows lost.
- **Opus** stays dry-run only. A $10 pilot comes out of step 4 and needs its own owner yes.

### C. Cleaning

**Train-only drops are allowed.** Rule 2 protects held-out sets; what train contains is a design choice. Three conditions:
- Every rule is text-only and committed before any reading is joined.
- Every drop is counted by kind.
- Held-out keeps the same postings, flagged, so the cost of dropping shows up there.

**Primary arm c trains on the cleaned pool**, by the owner's direction. A report-only `c_all` trains on the unfiltered pool with the same grid. Cleaning that hurts on stubs must be visible.

**Dropped from cleaned train:**
- Texts under 8 words (already refused).
- Stubs under 300 characters.
- Postings with HTML remnants. Never strip instead.
- Identical rendered texts beyond the lowest key.
- Postings with no non-boilerplate 8-gram at T = 5.
- Likely non-English postings, only if the flag passes the check below.

**Language check.** The stopword rule is unvalidated. Before it drops anything, a fresh agent reads 50 flagged and 50 unflagged texts drawn by seed, blind to the flag. Drop only if at least 45 of the 50 flagged are non-English and at most 2 of the 50 unflagged are. Otherwise flag only. I suggest no new dependency; a language-identification library needs the owner's yes.

**Near-duplicate clusters inside train: keep whole, weight 1.0.** Ruling 1a's wording is "loss weight 1.0", which the owner accepted, and the owner wants maximum data. Down-weighting or a per-cluster cap is owner question q6, default none. Report train rows and distinct clusters side by side, always both.

**One label-side clean, train only, read after decidability.** Drop a slot row where an admitted same-model reread of that key and version gives a different option. Count them. J1 counts these and does not resolve them; this resolves nothing, it removes the row.

**Unchanged:** redaction default (owner q1), title and location screens, tier check, input pins.

### D. Audit and successor prereg

- **Audit: no change.** Returned-to-train stays out of the choice rule. The owner's words do not make volume a criterion for which edges are real.
- **Employer hold-out stays one bucket (10%) and val one bucket.** Neither is shrunk for volume. Val already cannot be sized from counts nobody may read, and unseen-employer test is the only clean check on employer-level leakage.
- **The largest levers are the audit's rule and the later cutoff.** Both are already in 12b.
- **Add to the successor prereg:** the d1-read headline population, `c_sonnet_pairs`, `c_all`, the language check, and q5 and q6.

### Gaps for the lead to record

- `GAP-JOB-V2-TEACHER-CANDIDATES-D1-READ-ONLY-NOT-A-CENSUS-2026-11-12`
- `GAP-JOB-V2-TITLE-RULE-POSTINGS-PRODUCTION-POPULATION-UNVERIFIED-2026-11-12` (q5)
- `GAP-JOB-V2-HAIKU-D1-AGREED-ROWS-EASY-SUBSET-LABEL-NOISE-UNMEASURED-2026-11-12`
- `GAP-JOB-V2-TRAIN-NEAR-DUP-CLUSTERS-UNWEIGHTED-2026-11-12` (q6)
- `GAP-JOB-V2-LANGUAGE-FLAG-UNVALIDATED-NO-IDENTIFIER-2026-11-12`
- `GAP-JOB-V2-UNTRIAGED-AND-INHERITED-POSTINGS-NO-READER-2026-11-12`
- `GAP-JOB-V2-TRAIN-CLEANING-MAY-HURT-STUB-STRATUM-2026-11-12`

### Next command

Run this in the owner's shell with the new key exported. It asks nothing and spends nothing:

```
/Users/bharath/Code/apps/Vani/build/vani teacher --model claude-haiku-5-5 --dry-run --json
```

- **Model id:** from J1's tier order [V].
- **Defaults:** the task defaults to the jd question and `--of` to the decision model's backend [V from flag help]. That this backend resolves to d1-ultra is [U]; check it in the output.
- **Go only if** the candidate count is near 23,157 and the prompt hash and fixture sha equal J1's bindings. Otherwise stop and report.
