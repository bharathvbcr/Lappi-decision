# Fable ruling: J2 admission details, as a J1 amendment (2026-11-11b)

Recorded verbatim from the Fable advisory agent's final report (agent acb6a3c6475d1215f, 2026-11-11).
The amendment JSON in section (a) is applied as `amendment_2026_11_11_j2_admission` in
`campaign/job-model-preregistered.json`; the gap ids in section (b) are appended to `gaps.jsonl`.

---

Read-only. Nothing edited, written, built, run or started. No posting text, key, KB content, slot value, label, option, agreement or class balance was read or printed. Labels: **[V]** read in a file or counted by a command I ran, **[G]** graph-confirmed by DevMap, **[I]** inferred, **[U]** unverified.

**Verdict.** Decisions 3, 4, 5, 6, 8 and 9 are signed with tightening. Decision 1 is signed in the lead's form (bind to the version read) with four additions. Decision 2 must change: the `llm=` component is not the escalate model, so no escalate reading can be tiered and none is admitted. Decision 7 changes in two places. Decision 10 adds nine gaps the lead's list does not have.

**Commands I ran beyond Read/rg/git log/show.** `sed`, `cat`, `ls`, `wc`, `git check-ignore`, `git -C <Vani> log/show` (read-only), DevMap `status` and `neighbors`, and four `python3 -I` passes printing counts and field names only. I read Vani source, the `llm` and `decide.escalate` lines of Vani's live `config.json` and the `triage_model` line of its two backups (model ids and two daily-cap numbers only), one day's budget file header (spend counters), and the owner export's field names and row count. One heredoc command was blocked by the harness and re-run as `python3 -I -c`.

**Navigation.** DevMap gen 4161, fresh, degraded "partial" (18 partial-parse files) [V]. `admit_train` has only its two tests as callers; `assign` is called by `admit_train` and one test; `either_way_hit` is called only by `assign` [G, depth 2, `walk_incomplete`, lower bound]. The generation moved to 4162 during my session, so another writer is live in this worktree. I did not run GitPulse (no edit made) and I have no `ListAgents`; the lead must run both before editing the pre-registration.

---

## New facts that change the rulings

1. **`llm=` is not the escalate model [V].** `cmd/vani/funnelwire.go:49` builds `triage.model` as `llm=<provider>/<cfg.LLM.Model>`. The escalate backend uses `cfg.LLM.EffectiveTriageModel()` (`escalate.go:37`, `config.go:532-537`). Vani commit 084981c (2026-10-19 21:09 -0500) makes `decide.escalate.enabled` require `llm.triage_model` to be set and different from `llm.model`. So inside the J1 window the `llm=` id is, by construction, never the escalate reader.
   - Live config: `llm.model` is an Opus id, `llm.triage_model` is `claude-sonnet-5-5` (file dated Nov 7). Backups dated Oct 20 and Oct 23: `triage_model` is `claude-haiku-5-5` [V].
   - The escalate reader therefore changed from Haiku to Sonnet at an unrecorded time between Oct 23 and Nov 7. `rg -uu` over Vani's `state/runs`, `budget`, `logs` and `eval` finds no dated record of either id [V, zero matches].
   - Of 25,521 events with an escalate shadow, 21,316 carry `llm=` (all Opus-family) and 4,205 carry none [V]. Reading those as Opus would mis-tier every one and could pair teacher-store Sonnet with escalate Sonnet, a model agreeing with itself.
2. **d1's context is one hash over the window [V].** All 38,417 in-window events with a d1-answered slot carry `triage.model`, with `or=` ending `d1-ultra`, `lappi=off` and exactly one distinct `ctx=` value. `ctx` hashes the fixture bytes, the target summary and the category slot (`funnelwire.go:26-35`). This upgrades J1's "same render for d1 [I]" to [V] at the fixture and summary level.
3. **No d1 event carries its own posting [V].** 0 of 42,033 d1-answered events have a `posting`. The description a d1 reading read is bound by file order only [I]. Timestamps are non-monotone in file order at 419 places in the stream I filtered [V].
4. **The row text is more than the description [V].** `render_posting(title, location, description)` (`qd-span-extract/src/posting_arm.rs:38`). The teacher's `text_sha256` hashes the description alone (`teacher.go:693`, `store.go:433`). 327 of 70,323 description versions appear with more than one (title, location) pair; 1,307 keys have more than one pair overall [V].
5. **789 teacher-store (model, task, key) groups hold two or more rows, every one with a different `text_sha256` [V].** Vani's own rule is the newest matching row, record level, answered slots with a non-empty value (`teacher.go:261-281`) [V].
6. **The posting-door signature file does not exist [V].** `data/heldout/vani-postings/` is absent and `rg --files -uu` finds no posting signature file in the repo. `admit_train` fails closed on it today.
7. **The owner export has 32 rows, 32 distinct keys, fields `key`, `text_sha256`, `v`, and no timestamp [V].** The freeze names 28 keys "at snapshot time" and records only the count.
8. **Arms c′ and c″ train on single-reader labels** (`arms.c_prime`, `arms.c_double_prime`) [V]. A pairs-only export leaves those pools undefined.
9. **`PostingDoor::check` refuses a text under 8 words as `Unscannable`** (`posting_door.rs:188-196, 361-367`) [V], so `admit_train` already drops such postings from train. `assign` aborts the whole run on the first `sign` error (`job_split.rs:181`) [V].
10. No description version exceeds 1 MiB [V]. Unassigned code points: not counted by me [U].
11. Output paths under `build/` are gitignored (`.gitignore:17`) [V].

---

## Rulings

**1. Text version binding: accept the lead's form, with four additions.**
- I sign "bind every reading to the version it read" over "always first" or "always latest". Always-first drops 5,483 teacher readings and removes edited postings from the uniform reference sample non-uniformly. Always-latest mislabels: the label would be of a text the row does not show.
- It respects "third reader never consulted". The inputs to the pair are tier, text hash, store order and answered status. No option value is compared before the pair is fixed. A lower reader enters only when a higher one has no reading of that text or is absent for that slot.
- Addition a: **one version per key**, chosen without reading a slot status: the version of the current reading of the highest-tier reader that has any admitted reading for the key. Every slot's pair uses readings of that version only. Per-slot version choice would give one key two texts.
- Addition b: **current reading** for a teacher-store reader is its last admitted row in store file order (Vani's own rule). Another reader's reading of the row is its last admitted reading of that version.
- Addition c: **render fields**. Title and location come from the first snapshot event carrying that (key, description sha). The 327 versions with more than one (title, location) carry no row, counted.
- Addition d: **version door**. The freeze clusters on the first description, so a later version was never checked. A train row must pass the door on every version of its key, and no version of its key may hit any version of a key placed outside train. This excludes train rows; it never reassigns a split and never drops a test row.

**2. Hashless ledger readings: accept for d1, change for escalate.**
- d1 primary: admitted as proposed, plus the event must carry `triage.model` with `or=` ending `d1-ultra` and the window's single `ctx` value. This costs nothing today (38,417 of 38,417 pass) and fails closed on a different context.
- Escalate shadow: **not admitted, all counted.** J1 says "tier by id, not role"; no id is recorded per reading. The Opus tier is empty. Admitted readers are Sonnet and Haiku (teacher store) and d1 (ledger); pairs are (Sonnet, Haiku), (Sonnet, d1), (Haiku, d1).
- This is the owner's to know: J1 expected an Opus tier in training labels, and there is none. Recording the model id per shadow reading in Vani would admit future readings under a later amendment; it cannot rescue these.
- title, jev, llm, empty, local-vllm and local backends: not admitted, counted, as proposed.

**3. Inherited and kept events: accept.** `inherited_from` is a copy by Vani's own definition (`annotations.go:52-55`; `teacher.go:348`) [V]. Kept events carry no slot reading (0 d1 readings, lead's count). Add the binding check: on each kept event, `triage.basis_hash` must equal the `desc_hash` of the version bound to that key's last triage event before it. Count matches and mismatches; a key with a mismatch has no admitted ledger reading.

**4. Retriage store: accept the exclusion; do not investigate for admission.** J1 admits by hash equality. The plan's section 1 agreement figures came from this biased sample before the freeze (J1 `what_was_read_before_writing`), so an equivalence argument now would admit readings after a related value was read. J1's amendment clause refuses that. Why the hash differs may be recorded as provenance; it cannot change admission.

**5. Status: accept, with a value check.** A slot is present only when its status is `answered`, its value is non-empty and the value is one of the bound fixture's options for that slot. Everything else is absent and counted by status. `not_stated` stays a valid answer (J1).

**6. "Latest": accept, defined by file order and by version.** File order is the ledger's fold order; timestamps are not monotone. The window test uses the UTC calendar day of `at`, both ends inclusive. For d1, "latest" is taken among admitted events bound to the row's version with that slot answered by d1. This refines J1's sentence; it edits no committed value. The escalate half is moot under ruling 2.

**7. Unsignable and short postings: change.**
- Under 8 words: no MinHash edge; sha and URL edges still apply. It keeps its split in val and test. It is never a train row, because the door refuses it. The lead's "keeps its initial split" is true only outside train.
- `sign` error (over 1 MiB, unassigned code point): the posting stays a node for sha and URL edges, so its cluster still takes the highest split. It is then excluded from every exported set and analysis, counted per initial split and cause.
- Excluding from test shrinks a held-out set on a text property. Pre-stated guard: if the excluded count exceeds 0.5% of any held-out split's postings, stop and ask the owner before any reading is joined.

**8. Closure scale: sound, with conditions.**
- 61,180 postings is 1.87e9 pairs; 70,323 versions (needed for the version door) is 2.47e9 [V arithmetic]. Signatures are about 72 MB. "Minutes" is [I], not benchmarked.
- Exact all-pairs is the right choice: the single-equal-slot containment case means an LSH band scheme would not be exact [I].
- `MAX_PAIRWISE` is a code constant; the freeze does not name it [V]. Raising it to 131,072 moves no frozen value. Above the bound the run still refuses.
- Conditions: the output is identical for 1 and N threads; on pools of at most 1,024 the new path equals today's `assign` exactly (parity test); run under `tools/mac_heavy.sh`, one heavy job.
- Percolation risk: single-link closure with either-way containment can chain through shared boilerplate, and the frozen rule promotes a whole component to its highest split. The rule stands and no edge is pruned. The component-size histogram and per-split counts before and after closure are reported before any reading is joined. If closure moves more than 10% of initially-train postings out of train, stop and tell the owner; the owner's options are proceed or stop.

**9. Output layout: accept, widened.**
- Train under `pairs/train.jsonl`, val under `pairs/val.jsonl`, test and owner sets under a `heldout` path segment (the marker `qd-train` refuses: `heldout`, `held_out`, `held-out`, `heldout.rs:29`) [V]. A test must show the trainer refuses the held-out path.
- One line per key, not per pair. It carries every admitted reading of the row's version by reader, so the c′ and c″ single-reader pools and the Sonnet reference come from the same file.
- Batch per teacher reading comes from `sonnet-audit/batches.json` (latest batch start at or before the reading's `at`) [V file]; B1-alone membership comes from `b1-keys.txt`.
- The J2 report prints counts only. For `test_time` and `test_employer` it prints pair presence and Sonnet-reference per-class counts (J1's decidability step) and no agreed or disagreed count: held-out agreement is the ceiling, a J4 metric.
- kb_match: same mechanism now, own files. The data sits in the same store and the binding logic is identical, so leaving it out would be a gap of its own.

**10. Other gaps: listed at the end, each with an amendment clause or a gap id.**

---

## (a) J1 amendment text

Add as a new top-level section of `campaign/job-model-preregistered.json`. It edits no committed value.

```json
"amendment_2026_11_11_j2_admission": {
  "dated_utc": "2026-11-11",
  "reason": "Building the J2 pairs exporter surfaced admission details J1 does not fix. Written and committed before any slot value, agreement, class count or held-out metric is read. Reviewed by Fable (AUDIT/job-model-2026-11-09/fable-ruling-2026-11-11b-j2-admission.md). It refines J1; it edits no committed value, threshold, seed, bar or held-out set.",
  "read_before_writing": "event, row and version counts; status and backend names; model ids; prompt, fixture and ctx hashes; file and field names. No slot value, option, agreement or class count.",
  "order_of_operations": "1 this section is committed. 2 the teacher store, the retriage store and the owner export are copied read-only beside the ledger snapshot and their sha256 recorded; the exporter reads only the copies. 3 the split assignment is computed from the freeze, the snapshot and the 28 freeze-time owner keys; its sha256, the closure report and the unsignable counts are written to a ledger row. 4 only then are readings joined and pairs exported. 5 J2 counts, then decidability, then any metric (J1 order).",
  "text_version": {
    "version": "a (key, sha256 of the raw UTF-8 description bytes) pair for a description carried by a snapshot event of that key",
    "render_fields": "title and location come from the first snapshot event, in file order, that carries that key and description sha. A version whose carrying events show more than one (title, location) pair is ambiguous_render and carries no row; counted per split.",
    "teacher_binding": "a teacher-store row reads the version whose sha equals its text_sha256. A row whose key is not in the snapshot, or whose text_sha256 is not a snapshot version of its key, is not admitted; counted.",
    "ledger_binding": "a ledger event reads the description current for its key at that event in snapshot file order [I: no d1 event carries its posting]. Check: for every event carrying triage.kept_across_edit, triage.basis_hash must equal the desc_hash annotation of the version bound to that key's last triage event before it; matches and mismatches are counted; a key with a mismatch has no admitted ledger reading.",
    "row_version": "one per key: the version of the current reading of the highest-tier reader (tier_order) that has any admitted reading for that key, chosen without regard to any slot status or value. Every slot of that key uses readings of that version only. Readings of other versions are not in that key's row; counted as text_version_mismatch per reader.",
    "current_reading": "teacher-store reader: its last admitted row in store file order, at record level. d1: its last admitted event in snapshot file order with at least one d1-answered slot. A reader that is not the top tier contributes its last admitted reading of the row version; for d1, per slot, its last admitted event bound to the row version with that slot answered by d1 (this is J1's 'latest event with a usable slot', taken among events of the row's text).",
    "metric_rows": "the row version of a metric row is the version of the Sonnet reference reading. The ceiling uses Haiku's reading of that same version; a key with none is absent from the ceiling and counted."
  },
  "pair_rule_refinement": "The pair for a key and slot is the two highest-tier distinct models whose reading of the row version has that slot present. No option value is compared before the pair is fixed. A lower-tier reader enters the pair only when a higher one has no admitted reading of the row version or is absent for that slot.",
  "slot_present": "status equal to answered, a non-empty value, and the value one of the bound fixture's options for that slot. Teacher statuses abstained and failed, ledger readings that are empty or anything other than answered, and values outside the options are absent for that slot; counted by status.",
  "ledger_admission": {
    "d1": "a slot reading is admitted iff, on the same event: triage.<slot>.backend is d1-ultra; triage.<slot>.reading is answered; the UTC calendar day of the event's at is in [2026-10-22, 2026-11-09], both inclusive; triage.model is present, its or= component ends in d1-ultra, and its ctx= component equals the single ctx value shared by all 38,417 in-window d1-answered events (the exporter records that value and refuses if it finds more than one); the event carries no triage.inherited_from and no triage.kept_across_edit. Latest means latest in snapshot file order.",
    "escalate_shadow": "not admitted; every one is counted. The llm= component of triage.model is cfg.LLM.Model (Vani cmd/vani/funnelwire.go:49); the escalate backend is llm.triage_model, which Vani 084981c (2026-10-19) requires to be set and different from llm.model. The model id of an escalate reading is therefore not recorded, it changed inside the window (config backups name one Claude tier, the live config another), and J1 tiers by id. The claude-opus-* tier holds no reading.",
    "other_backends": "primary backends title, jev, llm and empty, and shadow backends local-vllm-d3-mini-q8_0-combined, local and empty, are not admitted; counted by backend."
  },
  "retriage_store": "no reading in it equals the bound prompt hash and fixture sha, so none is admitted and all are counted. J1's manual-retriage precedence clause has no effect in this campaign. No equivalence argument is accepted: agreement figures from this sample were read before the freeze.",
  "teacher_store": "a row with no task field is career.jd_triage. A row is admitted iff its prompt hash and fixture sha equal the bindings for its task (and its digest sha for career.kb_match) and its text binds under text_version. Two rows of one model and key at different versions are two readings of two texts; their values are not compared.",
  "split_and_closure": {
    "unit": "as frozen: the key's first description event supplies text, company, seen_at and URL. description_sha256 is the sha256 of the raw description bytes.",
    "owner_keys": "the 28 keys owner-labelled at snapshot time form heldout_owner. The posting door is built from every owner-labelled posting in the copied export (32 at this writing), so a posting labelled after the freeze keeps its split and is never a train row. If the 28 cannot be identified exactly from a dated record, the assignment is not computed and the owner is asked.",
    "scale": "exact all-pairs over signatures with the frozen rule unchanged, threaded, refused above 131,072 texts, never sampled. The result is identical for any thread count and equals the 1,024-bound implementation on every pool that one accepts.",
    "closure_report": "component-size histogram, edges by cause (sha, URL, Jaccard, containment only) and per-split counts before and after closure, written before any reading is joined. No edge is pruned and no threshold changes. If closure moves more than 10% of initially-train postings out of train, the lead stops and tells the owner; the options are proceed or stop.",
    "short_text": "a text under 8 words has no MinHash edge; sha and URL edges apply. It keeps its split in val and test. It is never a train row (the door refuses it as unscannable).",
    "unsignable": "a posting whose first description cannot be signed (over 1 MiB, or an unassigned code point) stays a node for sha and URL edges, then is excluded from every exported set and analysis; counted per initial split and cause. If the count exceeds 0.5% of the postings of any held-out split, the lead stops and asks the owner before any reading is joined.",
    "version_door": "a train row is exported only if its key is placed in train, every snapshot description version of its key passes the posting door, and no version of its key is a sha match or an either-way near-duplicate of any version of a key placed in val, test_time, test_employer or heldout_owner. A val row is exported to val only if no version of its key so matches a version of a key in test_time, test_employer or heldout_owner. Failures are excluded and counted; no posting is reassigned and no test row is dropped by this rule."
  },
  "export": {
    "paths": "build/job-model-2026-11-09/pairs/train.jsonl and pairs/val.jsonl; build/job-model-2026-11-09/heldout/pairs/{test_time,test_employer,heldout_owner}.jsonl; career.kb_match under kb_match/ with the same split layout. All gitignored, mode 0444, never off the Mac; each file's sha256 and row count go in a ledger row.",
    "line": "one line per key: split, stratum, row version sha, every admitted reading of the row version by reader (model id, tier, source store, batch and seed from sonnet-audit/batches.json for teacher rows), the pair per slot, the agreed flag per slot, uniform_sample and in_b1 flags.",
    "single_reader_pools": "arm c' reads the Sonnet reading and arm c'' the d1 reading from the same lines; a key with only d1 readings is exported with no pair.",
    "kb_match": "same mechanism with the kbmatch bindings; readers are Sonnet (K1) and Haiku (K2). The production-eligible flag uses the Sonnet jd_triage role_fit reading of the same version; if that reading is of another version the flag is unknown; counted.",
    "report": "counts only; never a key, text, value or option. For test_time and test_employer the J2 report prints pair presence and Sonnet-reference per-class counts and no agreed or disagreed count."
  },
  "consequences_stated_now": "No Opus-tier training label exists. Pairs are (Sonnet, Haiku), (Sonnet, d1) and (Haiku, d1). d1 answers role_fit and seniority only where the title rule did not; that selection is carried by the teacher-pair stratum."
}
```

## (b) Gaps to record

- `GAP-JOB-ESCALATE-SHADOW-MODEL-ID-NOT-RECORDED-2026-11-11`: which model made each escalate shadow reading? Unknown; `llm=` is `llm.model`, the backend is `llm.triage_model` (required to differ since 084981c), which changed from Haiku to Sonnet between Oct 23 and Nov 7 with no dated record; all escalate readings excluded; Opus tier empty.
- `GAP-JOB-LEDGER-READING-TEXT-BOUND-BY-FILE-ORDER-ONLY-2026-11-11`: which description did a d1 event read? Inferred from file order (0 of 42,033 d1 events carry a posting); checked only on kept events via `basis_hash` vs `desc_hash`; a race between two Vani processes is [U].
- `GAP-JOB-TEACHER-HASH-COVERS-DESCRIPTION-NOT-TITLE-LOCATION-2026-11-11`: did both readers see the rendered title and location? `text_sha256` covers the description only; 327 versions with more than one (title, location) are excluded; a title change after the snapshot with the same description is undetectable [U].
- `GAP-JOB-SPLIT-FROZEN-ON-FIRST-VERSION-ROWS-USE-LATER-2026-11-11`: can a later description version leak across splits? Not measured by the freeze's closure; closed by the version door; its exclusion counts are owed.
- `GAP-JOB-POSTING-DOOR-SIGNATURES-FILE-ABSENT-2026-11-11`: where is the held-out posting signature file? Not in the repo (`rg --files -uu`); `admit_train` admits nothing until it is built from the copied owner export under a held-out path.
- `GAP-JOB-FREEZE-OWNER-KEYS-28-NOT-RECORDED-2026-11-11`: which 28 keys were owner-labelled at snapshot time? The freeze records the count only; the export now has 32 keys and no timestamp; a dated source is owed, else ask the owner.
- `GAP-JOB-CLOSURE-PERCOLATION-UNMEASURED-2026-11-11`: does exact closure at 61,180 chain into a giant component? Unmeasured (the 1,024 bound refused); histogram and before/after counts owed before readings are joined; rule stands, no pruning.
- `GAP-JOB-UNSIGNABLE-POSTINGS-COUNT-UNKNOWN-2026-11-11`: how many postings fail `sign`? 0 versions over 1 MiB [V]; unassigned code points not counted [U]; excluded and counted, with the 0.5% owner stop.
- `GAP-JOB-TEACHER-STORE-LIVE-NOT-SNAPSHOTTED-2026-11-11`: is the teacher store frozen? No; 44,699 rows today, equal to J1's counts; a read-only copy with sha256 is owed before export, likewise the retriage store and owner export.
- `GAP-JOB-SAME-MODEL-REREADS-ACROSS-VERSIONS-2026-11-11`: 789 (model, task, key) groups hold rows at different text versions; resolved by "last admitted row in store order" (Vani's own rule); values not compared.
- `GAP-JOB-RETRIAGE-PROMPT-HASH-UNEXPLAINED-2026-11-11`: why does the retriage store carry prompt hash c55fc170… and no fixture sha? Not investigated; all 3,907 rows excluded; provenance only, cannot change admission.
- `GAP-JOB-SINGLE-READER-POOLS-NOT-IN-PAIRS-EXPORT-2026-11-11`: where do arms c′ and c″ get labels? From the same per-key lines (amendment `export.single_reader_pools`); closed when the exporter emits them.
- `GAP-JOB-ADMIT-TRAIN-NO-PRODUCTION-CALLER-2026-11-11`: callers of `admit_train` are its two tests only [G lower bound]; closed when the exporter calls it and a test shows a held-out key cannot reach `train.jsonl` and the trainer refuses the held-out path.
- `GAP-JOB-CLOSURE-RUNTIME-NOT-BENCHMARKED-2026-11-11`: is threaded all-pairs "minutes"? [I]; thread-count invariance and parity with the 1,024 path owed as tests.
- `GAP-JOB-GITPULSE-AND-LISTAGENTS-NOT-RUN-BY-ADVISOR-2026-11-11`: collision state before editing the pre-registration? Not measured by this lane; the DevMap generation moved during the session, so a writer is live; the lead runs both first.

Nothing in this ruling moves a committed threshold, seed count, bar or held-out set (rule 2). The two stop conditions (unsignable over 0.5%, closure moving over 10% of train) are new, label-free and checked before any reading is joined.
