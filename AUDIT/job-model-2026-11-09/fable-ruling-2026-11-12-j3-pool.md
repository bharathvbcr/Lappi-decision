# Fable ruling 2026-11-12: J3 pool

Asked by the lead after the owner said "Start J3: the vani-pool adapter" and "Build all". Fable ran read-only. The text below is its ruling, verbatim.

---

## Fable ruling: J3 pool (2026-11-12 UTC)

Read-only; nothing written or run. The JSON fragment alone is about 1,100 words, so this runs over the 1,200 budget.

### 1. Rulings

**1. Train agreement: decidability first.**
- The pool's agreed and disagreed counts are agreement between two readers, which J1's `not_read` names. Treat them as a metric under J1's order. [I]
- J2's exporter withholds agreed counts from every report (`job_pairs.rs:41-42`, report `note`). [V]
- The decidability step reads Sonnet-reference per-class counts for `career.jd_triage` keys only. The `career.kb_match` keys in the same block belong to the other lane.
- `sonnet_reference_class_counts` covers pooled `test_time` and `test_employer` only, on uniform-sample keys (`job_pairs.rs:1649-1660`). [V] It has no known/new-employer strata, no B1-alone cells and no val counts.
- So a counts-only pass over the held-out jd lines is owed for the strata and B1 cells. The pool build waits on it.
- The lead may read the jd counts once this amendment is committed. I did not read them.
- Val needs no class read: 91 of 193 val lines carry a Sonnet reading, and every val pair key in the report includes Sonnet. [V counts] No class can reach 100 val positives, so every headline class is `precision_unattainable_on_val`. [I] This is a consequence to state, not a bar to move.

**2. Redaction: sign (a) as the standing default; refuse (b); (c) is the owner's.**
- (b) redacts or refuses held-out rows, which shrinks a held-out set (rule 2). It also scores text that no teacher, comparator or serving path read.
- (c) is the better design. Raw text already sits in `pairs/train.jsonl` under J2's "never off the Mac", and frozen-feature heads cannot emit PII. [I]
- But the redactor is a term of the owner's Vani exception (`caller-contract.md:160-168`; v2 plan §6 gate 2). [V] I cannot waive it.
- (a)'s skew can only handicap the heads against arm d and the comparators. [I] It is pre-stated with count-only skew measures.
- (c) is pre-registered as a branch on owner question q1, to be answered before any feature is computed.

**3. Title and location: screen only, never rewrite.**
- A placeholder in a five-token title is text no teacher read, in the most label-bearing field for role_fit and seniority.
- Refuse the row on email, phone, name-rule hit or secret, counted by field and kind. `MIN_WORDS_AFTER` does not apply to these fields.
- Whether the name rule fires on one-line titles is [I], from the doc comment (`Hiring manager -`); I did not read the body of `redact_names`.
- Refusing can drop recruiter-type titles from train, so the fragment sets a 1% stop.
- `job_pool.rs:174-184` (`render_field`) currently calls `redact` on both fields. It must change.

**4. Design changes.**
- **Single-reader rows sit outside the exception's wording** ("only where two teachers … agree"); ruling 1a covers "agreed real rows". The only basis for c′/c″ I found is Fable's 11-10 ruling, line 40. Owner approval is [U]. J3 may write the files; no head trains on them before q2 is answered.
- **Source names:** keep them. `is_vani_agreed` fences the `vani-agreed/` prefix (`pool_policy.rs:97-101`). [V] No test names the exact strings; `rg` finds them only in `job_pool.rs` and `main.rs`. Add one in `pool_policy_gates.rs`.
- **Tier check:** `job_pool.rs` trusts J2's pair and never checks for a Claude-tier reader. `agree` does not check it either. Add the check.
- **Pins:** `train_file_record` checks `train.jsonl` against the report beside it. Nothing ties that report to ledger row `job-model-j2-pairs`, or the signatures file to the split report. Pin both.
- **c′ reader:** it is picked by tier alone (`job_pool.rs:274-277`). Require the teacher-store source.
- **Val:** needs no pool rows. Agreed.
- **Agreed-flag cross-check:** keep it.
- **Weight:** 1.0 for all three pools.
- **c″ and the title rule:** d1's role_fit and seniority labels are a selected subset. I added a report-only matched-rows control.
- **Report note:** it says "no agreement rate", but admitted plus `disagree` is one. Reword it.

### 2. Fragment (append verbatim as a new top-level section)

Parses with `json.loads`; the key does not collide with an existing one.

```json
"amendment_2026_11_11_j3_pool": {
 "dated_utc": "2026-11-12",
 "reason": "J3 turns J2 train lines into training rows. Building the agreed pool reveals train agreement, J1 left the val label and the pool text unstated, and the single-reader pools sit outside the wording of the owner Vani exception. Each is fixed here before any class count, agreement or feature is read.",
 "read_before_writing": "Line counts only: val 193 lines, 91 with a Sonnet reader, 91 uniform_sample, 9 in_b1; train 4,703 lines, 2,352 uniform_sample, 120 in_b1. Field and key names of both pairs reports, which include option names; no count under sonnet_reference_class_counts was read. No slot value, agreed flag, agreement or class count.",
 "order_of_operations": "1 this section is committed alone. 2 decidability_step is run and its ledger row written. 3 only then does job-pool run and its report get read. 4 features (J4) are computed only after owner_questions.q1 is answered or its default is recorded as standing.",
 "train_agreement": "The agreed and disagreed counts of the train pool are agreement between two readers, which J1 lists as not read; they are a metric under the J1 order. job-pool does not run before step 2. After its report is read, no amendment may change the ceiling, the pair rule or any agreement-based comparison.",
 "decidability_step": "Reads Sonnet-reference per-class counts on held-out uniform-sample keys for career.jd_triage only (the career.kb_match keys of the same report belong to the kb_match ruling and are not read here): the pooled test_time and test_employer counts already in heldout/pairs/report.json, plus a counts-only pass over the held-out jd lines for test_time by stratum (known_employer, new_employer) and for B1 keys alone in every test set and stratum. One ledger row declares each headline class decidable or undecidable per cell with its n. The pass prints counts by cell, slot and option and nothing else; it is not a training process and writes under the held-out path.",
 "val": "Model selection, thresholds and the temperature map use Sonnet reading on uniform-sample val keys as the label, read from the raw val line (J1 named the reference only for held-out keys; this fills that hole). Val has no pool row and job-pool refuses val lines. At most 91 val lines carry a Sonnet reading and every val pair includes Sonnet, so no headline class can have 100 val positives: every headline class in every arm is precision_unattainable_on_val, recall at precision 0.90 is reported as 0 with that flag and the highest val precision reached, as J1 already orders. Nothing is moved.",
 "pool_inputs": "job-pool reads pairs/train.jsonl only. It refuses unless the pairs report beside it hashes to 1fefb1b4f840ab45847530a2327591c51cf25fd86cf7e198a23dc13a734807fb (ledger row job-model-j2-pairs), train.jsonl hashes to the value that report records, and the door file is the signatures.json written by the split whose report hashes to fd3e9d92d6e15f78ea0d20df98e2416e254b8eb5ebb6e3ab0827e934cc6b7807. A line whose split is not train or whose task is not career.jd_triage refuses the whole run. Expected near-held-out door refusals: 0, because J2 closure and the version door already removed them [I]; any other count is reported and the run is not used until ruled on.",
 "agreed_pool": "Arm c. Per line and slot with a pair: the two readings J2 named, never re-picked. The run refuses if the pair has not exactly two distinct models, if neither is Claude-tier (ruling 9), or if the agreement verdict differs from the line agreed flag. Source vani-agreed. Loss weight 1.0 (ruling 1a).",
 "single_reader_pools": "Arm c_prime: the Sonnet teacher-store reading of the slot. Arm c_double_prime: the d1 ledger reading of the slot. Same door, redaction and screens, no agreement step. Sources vani-agreed/sonnet-single and vani-agreed/d1-single, each in its own directory, row ids unique across the three pools, loss weight 1.0. These rows are never merged into arm c, never promote and never serve; the arms are report-only (label_source_report). J3 may write the files. No head trains on them until owner_questions.q2 is answered yes; if the answer is no, c_prime and c_double_prime are reported not_run. d1 answered role_fit and seniority only where the title rule did not, so c_double_prime trains on that selected subset for those slots; per-slot row counts are printed beside every c_double_prime number.",
 "matched_rows_control": "Report-only addition to label_source_report: c_prime refit, per slot, on exactly the keys that have a d1-single row for that slot (same grid, seeds 0, 1, 2, both bases, same test rows). It separates label source from row coverage. It enters no refuter, size pick or promotion, and falls with c_prime under q2.",
 "text": "Default, standing unless q1 is answered yes before any feature is computed: train rows carry the redacted description (v2 plan section 6 gate 2); val and test lines stay raw and no held-out row is redacted, refused or dropped. Train standardization statistics come from redacted train features and are applied to raw val and test. Readiness rows use the text the pool row carries. This skew can only handicap the head arms against arm d and the reader comparators, which see raw text. It is reported: per pool and slot, rows redaction changed and rows it refused, and by a counts-only pass, held-out lines redaction would have changed. A head arm reported as having learned nothing, or a LoRA refuter that fires, is printed with those counts beside it. If q1 is yes, the pools are rebuilt once with the description unredacted for head arms only (arm e stays redacted), secret refusal kept, before any feature is computed; this branch is pre-stated and needs no further amendment.",
 "title_location": "Title and location are never rewritten. A row is refused if either carries an email, a phone number, a name-rule hit or a credential-shaped string; counted by field and kind. MIN_WORDS_AFTER applies to the description only. An empty location stays empty. If these refusals exceed 1 percent of train lines the run is reported and not used until ruled on.",
 "rows_and_report": "Row: id, source, source_id, family_id career.jd_<slot>, posting_key, slot, label, teachers, readings, context, redaction counts, title, location, split, stratum, teacher_pair, uniform_sample, in_b1, row_version_sha256. Report: lines read, and per pool and slot rows admitted and refused by kind, by teacher pair; no key, text, value, option or per-class count. Its admitted and disagree counts are the train agreement of train_agreement and are read only in step 3.",
 "owner_questions": {
  "q1": "May job-model head arms train on unredacted posting text on the Mac (rows mode 0444 under build/, never off the Mac, adapters private)? Default no.",
  "q2": "May the report-only arms c_prime and c_double_prime train on single-reader real rows on the Mac, outside the two-teacher wording of the Vani exception? Default not trained."
 },
 "consequences_stated_now": "Recall at precision 0.90 carries the precision_unattainable_on_val flag for every class in this campaign. Val selection runs on at most 91 lines. Under the default text rule every head number is a redacted-train, raw-eval number and says so."
}
```

The section name is as you asked; the true UTC date is 2026-11-12, so `dated_utc` says that.

### 3. Gaps

- **Close** when `job-pool` is committed and run: `GAP-JOB-PAIRS-LINES-NEED-A-VANI-POOL-ADAPTER-2026-11-11`.
- **Open** (check the lead's uncommitted `gaps.jsonl` lines first; I could not list their ids [U]):
  - `GAP-JOB-VAL-SONNET-REFERENCE-UNDER-100-ALL-CLASSES-2026-11-12`
  - `GAP-JOB-DECIDABILITY-COUNTS-MISSING-STRATA-AND-B1-2026-11-12`
  - `GAP-JOB-POOL-REDACTED-TRAIN-RAW-EVAL-SKEW-2026-11-12` (owner q1)
  - `GAP-JOB-SINGLE-READER-ROWS-OUTSIDE-VANI-EXCEPTION-2026-11-12` (owner q2)
  - `GAP-JOB-POOL-ADAPTER-NO-TIER-CHECK-NO-LEDGER-PIN-2026-11-12`
  - `GAP-DEVMAP-STALE-ON-QD-PREP-J3-2026-11-12`: DevMap is not fresh (`is_fresh=false`, two changed files) and `walk_incomplete` on `vani_pool.rs`. My caller claims are from `rg` and direct reads, not graph-confirmed.

### 4. Wrong or missing in the lead's account

- **"Not yet built" is not the tree's state.** The brief's git status said clean, but there is an untracked `crates/qd-prep/src/job_pool.rs` (432 lines) and uncommitted edits to `vani_pool.rs` (adds `gate`, `row`, `row_id_in`) and `job_pairs.rs` (one visibility change, not behavioural). [V] `vani_pool.rs` changed while I was reading it. No pool output directory existed under `build/job-model-2026-11-09/` when I listed it. [V]
- **The J2 handoff says val selection "will run on 193 lines".** Against the Sonnet reference it is at most 91. [V count]
- **Headline metric 1 is flagged for every class** before any class count is read. The owner should hear this alongside q1 and q2.
- **The design redacts title and location;** I rule screen-only.
- **`heldout/pairs/report.json` does not hold everything decidability needs** (no strata, B1-alone or val cells).
- **The fence holds by prefix, but is untested on the two new source strings.**
- **I did not confirm J1's review is silent on the val label** beyond the pre-registration text itself. [U]
