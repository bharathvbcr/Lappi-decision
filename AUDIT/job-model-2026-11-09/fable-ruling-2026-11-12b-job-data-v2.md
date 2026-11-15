# Fable ruling 2026-11-12b: job data v2

The owner asked on 2026-11-12: "Improve the training data and pipeline first, I have sonnet labels and more and I
can give an other API key with org ID which have 200 dollars, so I can relabel more if needed. Data first." Later
the owner asked: "For decisions ask fable." The lead (session lappi-decision-ac) sent Fable four questions: the
heavy-job lock, a successor campaign, data cleaning, and the $200 relabel plan. Fable ran read-only. The text
below is its ruling, verbatim.

---

## Fable ruling: job data v2 (2026-11-12)

Read-only; nothing written, built or run. I read no slot value, agreement or class count. DevMap is degraded (`is_fresh=false`, one changed file) [V]; I did not call GitPulse [U]. Every code claim is from direct reads and `rg`, not graph-confirmed. I did not recheck the lead's measured counts [U].

### Q1. Wait. No raised load bound.

- **The load is falling.** I read 15.6 at 12:11 and 18.4 at 12:15, with a 15-minute average of 36.6 [V]. The brief's 47-55 is stale.
- **The second panic was at load ~30** with one job under the lock (`mac_heavy.sh` header) [V]. A bound that would have helped at 47-55 sits above that.
- **A raised bound jumps the queue.** `ticket_ahead` skips lower tickets that are load-blocked, and six tickets are waiting, numbers 24 to 31 [V]. Yours would pass the J3 session's clippy.
- **The cap is the owner's post-panic choice**, so it is not mine to move. If the load stays between 12 and 20 for another hour, ask the owner for a one-job `MAC_HEAVY_MAX_LOAD=20`. Never ask for more.
- **Do:** queue at the default with `CARGO_BUILD_JOBS=2`, and commit `job_dedupe_audit.rs` before the run so the report cites a commit.
- **Frozen rule intact:** the worktree's edits to `job_split.rs` and `job_pairs.rs` only change visibility [V].

### Q2. The successor may proceed, as a new campaign, on the owner's explicit yes.

**Why this is not the closed route.** `amendment_2026_11_11_j2_closure_proceed` says the alternative routes "close once readings are joined" [V]. That closes changing the closure rule inside J1's campaign. The successor is a new pre-registration, and it is allowed only because all of these hold:
- No held-out label, agreement, class count or metric has been read. No decidability output or ledger row exists [V: listed `build/job-model-2026-11-09/`; `rg -l decidab ledger/` is empty].
- No head has been trained.
- No J1 threshold is moved.

If any J2 class count or agreement is read first, I withdraw this.

**Close J2/J3; do not keep it as a baseline.** Mark it "superseded before any label was read; arms not_run". Its test keys become successor train and val keys, so its held-out counts would be information about them. Its recorded results stand as recorded:
- the split and pairs ledger rows;
- the closure stop;
- kb_match rebind floor FAILED.

**Inherit unchanged from J1:**
- metrics, precision 0.90 and the 100-positive decidability bar;
- arms, grid and seeds;
- noise floor and caps, the ceiling, refuters and size pick;
- tier order, pair rule, and the prompt, fixture and digest bindings;
- reading admission;
- the J3 amendment's text, title and location rules, q1 and q2, the tier check and input pins;
- the kb_match floor of 300, measured afresh. Never report it as J2's floor passing.

**New in the successor:**
- **Snapshot.** A new frozen copy with its sha. The audit prereg says 7,584 post-snapshot postings and the brief says 8,063, so the ledger is moving.
- **Dedupe rule.** Whatever the audit's choice rule proposes.
- **Time cutoff.** Set it at the J1 snapshot instant, 2026-11-09T20:53:47Z. That boundary already exists and no teacher has read anything after it. Report the strictly post-cutoff keys as the primary test_time stratum, and closure-pulled earlier keys separately.
- **Employer rule.** Keep the same salt and buckets, so held-out employers stay held out and val stays employer-disjoint.
- **Val size.** By the staged rule in Q4.
- **Leak check, report-only.** Report every test metric also on test keys with no V0 edge to train. The audit's 36-of-40 bar still allows about a fifth of removed edges to be real reposts [I].
- **Reference sample.** B1/B4/B5 were uniform over the old held-out sets only. In each new cell, draw a seeded uniform sample over the whole cell, and pay only for drawn keys that lack a Sonnet reading. Older readings outside the draw train on train keys and never enter a metric.

**Owner labels.** Every key owner-labelled at the new freeze goes to heldout_owner by the door. It never enters train or val.

**The idle session.** Its J3 decidability code is uncommitted and it cannot be messaged. If it runs before the successor is committed, the premise above breaks. Do not run its code. Ask the owner to stop that session or tell it.

**Audit choice rule: sound.** I checked these [V]:
- V1 and V2 can only remove V0 edges.
- The run is void unless V0 reproduces the frozen report.
- Returned-to-train is not a criterion.
- The blind file carries only titles and texts, sorted by a hash id, with the set held in a separate key file.

One weakness: "same job" needs the employer, which is in the text, so "stratum hidden" is weak. The blinding that matters is removed versus control.

**Judge.** An agent may judge. It must not be the lead, and it must not be me, because I ruled on the rule. Conditions:
- Two fresh-context agents, each given only `audit_*_pairs.jsonl` and the prereg's definition.
- Neither sees the key file, the report, or any count.
- A pair the two disagree on counts against the variant: a removed pair as "same job", a control pair as "different job".
- The owner may overrule any pair. The record names the judges.

**Owner questions:**
- q3: adopt the successor and close J2/J3? Default no.
- q4: cutoff at the snapshot instant? Default yes if q3 is yes.

### Q3. Flag, do not drop. Never rewrite text.

- **Fix first.** Every filter is text-only, applied the same way to every split, and committed in the successor prereg before any reading is joined.
- **Uniform draws cover flagged postings.** Otherwise the reference is biased.
- **Stubs (923 under 300 chars).** Keep them and flag them; report metrics with and without. The existing under-8-words refusal stays as it is.
- **Likely non-English (1,787).** Flag only. The stopword rule is unvalidated.
- **Over-length (28).** Keep them. J1 truncates at 4,096 tokens and counts it.
- **HTML remnants (28).** Keep and flag. Stripping would make text no teacher read.
- **Identical descriptions (12,610 keys).** Sha links already put them in one cluster. Held-out keeps every key. Train keeps one row per identical rendered text, the lowest key, chosen without looking at labels.
- **Multi-version keys.** Inherit J2's rule: one row version per key, plus the version door. Check which version `vani teacher` reads [U].

### Q4. Relabel plan: approved in this order, capped at $180 of the $200.

1. **Before any spend.**
   - Run `--dry-run` and confirm the prompt hash and fixture sha equal J1's bindings. A mismatch means no spend.
   - Run one batch of at most $5 to prove the key works and the paying org is recorded.
   - Record the teacher store's sha and row counts before and after every batch.
2. **Haiku census (~$28), before the freeze.** Allowed because it selects nothing: it covers every unread posting. Its values are stored and not read, and no Haiku value may inform the cutoff, the split or a filter.
3. **Audit, owner yes, successor prereg and split committed.**
4. **Uniform Sonnet on val and post-cutoff test (at most $80).**
   - Seeded batches of 2,000 keys, about $15 each.
   - After each batch, a counts-only read of Sonnet-reference positives per headline class in that cell.
   - Stop a cell at 100 positives of each class, or at the cap. A cell that stops short is reported undecidable. Nothing moves.
   - Every key carries its batch and seed.
5. **Targeted Sonnet on train keys only (the remainder).**
   - Selection reads Haiku values on train keys only and prints no count.
   - Rows are flagged `targeted`.
   - Never target held-out or val.
   - Selecting on Sonnet/Haiku disagreement reads train agreement, so it comes after the successor's decidability row.
6. **Opus.**
   - Dry-run only for now.
   - I give no price or model id; neither is recorded.
   - A teacher-store Opus reader is new: J1 names Opus only as the ledger's escalate shadow [V]. The successor must state it: train labels only, never the reference or ceiling.
   - A paid pilot of at most 200 train keys and $10 needs its own owner yes.

**Gates per batch.**
- A dry-run estimate first.
- Stop if the settled cost exceeds the estimate by 15%, or unusable readings exceed 2%.
- Check the new org's daily cap in its console [U].

**Key hygiene.**
- The owner exports the key in their own shell.
- No agent echoes, prints or logs it, runs `env`, or uses `set -x`.
- It never enters the repo, a `.env`, chat or a run record.
- Each run record carries the org ID as the owner states it. Whether `vani teacher` records the paying org is [U].

### Gaps for the lead to record

- `GAP-JOB-V2-SUCCESSOR-NEEDS-OWNER-YES-2026-11-12` (q3, q4)
- `GAP-JOB-IDLE-J3-SESSION-CAN-READ-J2-COUNTS-UNMESSAGEABLE-2026-11-12`
- `GAP-JOB-V2-POST-SNAPSHOT-COUNT-7584-VS-8063-2026-11-12`
- `GAP-JOB-V2-UNIFORM-SAMPLE-DOES-NOT-CARRY-TO-NEW-CELLS-2026-11-12`
- `GAP-JOB-V2-AUDIT-BAR-ALLOWS-RESIDUAL-REPOSTS-2026-11-12`
- `GAP-JOB-V2-TEACHER-VERSION-READ-AND-PAYING-ORG-UNVERIFIED-2026-11-12`
- `GAP-JOB-V2-OPUS-TEACHER-STORE-READER-UNDEFINED-NO-PRICE-2026-11-12`
- `GAP-JOB-V2-NON-ENGLISH-AND-STUB-FLAGS-UNVALIDATED-2026-11-12`
- `GAP-MAC-HEAVY-RAISED-LOAD-JUMPS-LOAD-BLOCKED-TICKETS-2026-11-12`
- `GAP-DEVMAP-STALE-GITPULSE-NOT-CALLED-FABLE-V2-RULING-2026-11-12`

### First command

```
CARGO_BUILD_JOBS=2 bash /Users/bharath/Code/research/Lappi-decision/tools/mac_heavy.sh job-dedupe-audit-test cargo test --manifest-path /Users/bharath/Code/research/Lappi-decision/build/wt-job-dedupe-audit/Cargo.toml -p qd-prep job_dedupe_audit
```

The manifest exists and the file holds 9 tests [V]; whether the filter matches their names is [U], because the code has never compiled. When it is green, commit the code. Then run `qd-prep job-dedupe-audit --snapshot S --freeze F --split-dir HDIR --out-dir HDIR2` under the same lock.
