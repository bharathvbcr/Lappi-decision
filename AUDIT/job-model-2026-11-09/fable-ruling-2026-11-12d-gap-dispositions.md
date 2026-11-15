# Fable ruling 2026-11-12d: dispositions for every open job gap

The owner said: "leave no gaps ask fable if needed". The lead sent Fable the full latest records of the 57 open
job, Vani, kb_match, ready, ojas-pin and mac-heavy gaps, plus new facts:
- q5 evidence from Vani `internal/pipeline/run.go:38-52`;
- the failed language check;
- the `anthropic-account` key route;
- the Opus price and dry run;
- the Vani recording gaps;
- DevMap staleness.

Fable ran read-only, in the same lane as 12b and 12c. The text below is its ruling, verbatim. Row numbers follow
the order of `open-job-gaps.jsonl`. The lead maps them to full ids in `gaps.jsonl`, appending one record per id.

Lead's notes, added after the ruling:
- **Row 3.** `MAC_HEAVY_MAX_WAIT_S=5400` with a requeue on exit 75/76 applies to launches that run inside a
  harness background cap. This session's background jobs have no fixed cap; the default 4 h wait stands, and a 75
  or 76 is requeued.
- **Row 18.** The §2.9 correction already exists in `docs/lappi-v2-job-plan-2026-11-09.md` (the "Correction
  (2026-11-11)" paragraph), so the record closes on that.
- **Next command 3.** `vani teacher` refuses a real run without `--budget-usd`, so the pilot carries
  `--budget-usd 5`.

---

## Fable ruling: gap dispositions and open decisions (2026-11-12d)

Read-only; nothing written or run. I read no slot value, agreement or class count. DevMap is stale (generation 4230) and I did not call GitPulse [U]; code claims come from direct reads. I did not recheck the lead's new counts or the language-check record [U].

### Dispositions

| # | Id (short) | Disposition | Reason or action | Who | When |
| --- | --- | --- | --- | --- | --- |
| 1 | JOB2-DELEGATED | CLOSE-NOW | Standing provenance disclosure; no action can resolve it | lead | now |
| 2 | JOB2-NOTRUN | CLOSE-NOW | Same | lead | now |
| 3 | MAC-HEAVY-WAIT-EXCEEDS-BASH-BACKGROUND-CAP | CLOSE-BY | Launch with `MAC_HEAVY_MAX_WAIT_S=5400` and requeue on exit 75/76; write that in the header | lead | before the next heavy launch |
| 4 | MAC-WATCHDOG-PANIC-UNDER-A-LOCKED-JOB | OWNER | Recommend close as "cause undetermined; footprint cap, load gate and memguard in place; reopen on a panic". Default: open | owner | any time |
| 5 | MAC-HEAVY-LOCK-AND-LOAD-GATE-BIND-LAPPI-ONLY | OWNER | Today's load came from non-Lappi jobs. Recommend a machine-wide gate. Default: unchanged | owner | any time |
| 6 | MAC-HEAVY-HOLDER-WAITS-ON-CARGO-SLOT-GATE | CLOSE-NOW | `slots_busy` is in the wait predicate, so a holder no longer waits there [V, header and `mac_heavy.sh:386-401`; not exercised] | lead | now |
| 7 | MAC-HEAVY-LOCK-IS-NOT-FIFO | CLOSE-NOW | Tickets exist (`take_ticket`) [V]; the remainder is row 50 | lead | now |
| 8 | OJAS-PIN-4123DFB | OWNER | Pin bump. Decide together with row 16 | owner | before J4 |
| 9 | JOB-PLAN-SURVEY-NOT-GRAPH-CONFIRMED | CLOSE-NOW | Dated disclosure; the successor prereg cites its own `file:line` | lead | now |
| 10 | JOB-ROLE-FIT-TARGET-SUMMARY-HASH-UNKNOWN | CLOSE-BY | Record the prompt hash on every triaged ledger event | Vani | before J6 |
| 11 | JOB-TEACHER-AGREEMENT-COUNTS-UNREPRODUCIBLE | SCHEDULED | Successor pool report (train agreement); plan §1 figures stay [U] and uncited | lead | after decidability |
| 12 | JOB-TEACHER-NO-KEYS-FILTER | CLOSE-NOW | `--keys` exists (`teachercmd.go:136`) [V] | lead | now |
| 13 | JOB-QDMETAL-LATENCY-FIGURES-UNSOURCED | CLOSE-BY | Mark the two figures unsourced in the plan | lead | before successor freeze |
| 14 | JOB-STAGED-DRAW-RATIFIED-WITH-CONDITIONS | CLOSE-NOW | Superseded; batch and seed per key carry into the successor (12b) | lead | now |
| 15 | JOB-ROLE-FIT-HEAD-PROMPT-HASH-BINDING | CLOSE-BY | Head code refuses on a hash mismatch, with a test | lead | before J6 |
| 16 | OJAS-PIN-THREE-CANDIDATES | OWNER | Pin bump. Recommend da2e81e, which the readiness check measured, if the pin gate passes [I]. Default: no bump, no J4 feature | owner | before J4 |
| 17 | JOB-KBMATCH-STORE-ABSENT-ZERO-READINGS | CLOSE-NOW | 1,000 Sonnet and 1,000 Haiku readings exist (J1 `what_was_read`) [V] | lead | now |
| 18 | JOB-PLAN-RULING-15-MISCITED | CLOSE-BY | Correct the §2.9 citation | lead | before successor freeze |
| 19 | VANI-TEACHER-CANNOT-ASK-KBMATCH | CLOSE-NOW | `--task` exists (`teachercmd.go:135`) [V] | lead | now |
| 20 | VANI-KBMATCH-NO-LABEL-SHADOW-VERDICT | CLOSE-BY | Label mode, shadow and verdict path for kb_match | Vani | before J6 |
| 21 | VANI-GITPULSE-COLLISIONS-TIMED-OUT (11-10) | CLOSE-NOW | Point-in-time; cannot be measured afterwards | lead | now |
| 22 | JOB-KBMATCH-CONTEXT-EXCEEDS-4K | CLOSE-BY | Count tokens of kb_match contexts on train and val; lengths only | lead | before J4 |
| 23 | JOB-RANKFIT-BELOW-MINJUDGED | OWNER | Needs 122 more owner labels. Recommend out of scope. Default: not run | owner | any time |
| 24 | JOB-KB-DIGEST-CHANGE-FREQUENCY-UNKNOWN | CLOSE-BY | Count distinct digest shas by date | Vani | before J6 |
| 25 | JOB-CALLER-CONTRACT-KBMATCH-ROW-OWED | CLOSE-BY | Write the row | lead | before J4 |
| 26 | JOB-READY-CHECK-ROWS-NOT-SPLIT-RESTRICTED | CLOSE-BY | Regenerate the stride's row ids; record their sha and per-split counts on the successor split | lead | before J4 |
| 27 | JOB-READY-CHECK-CACHES-NOT-LOCATED | CLOSE-BY | Same run; declare the caches absent and never used | lead | before J4 |
| 28 | JOB-READY-ROW-0-8B-ONLY | SCHEDULED | 2B readiness row on at least 500 train-or-val rows | lead | before J4 |
| 29 | JOB-READY-BOUND-BORROWED | CLOSE-BY | Successor prereg states the posting-vector bound | lead | before successor freeze |
| 30 | JOB-READY-FLIPS-ARE-FIXED-PROBE | CLOSE-NOW | Disclosed in J1's `peer_lane_note` [V] | lead | now |
| 31 | JOB-CEILING-UNDEFINED-FOR-RECALL-AT-P | CLOSE-NOW | Resolved by J1's definition [V]; inherited | lead | now |
| 32 | JOB-READY-ROW-IN-AUDIT-NOT-LEDGER | CLOSE-BY | Write the ledger row citing the file | lead | before J4 |
| 33 | JOB-GITPULSE-COLLISIONS-TIMED-OUT (11-11) | CLOSE-NOW | Point-in-time | lead | now |
| 34 | JOB-ESCALATE-SHADOW-MODEL-ID | CLOSE-BY | Record the model id per escalate reading; never admitted meanwhile | Vani | before J6 |
| 35 | JOB-LEDGER-READING-TEXT-BOUND-BY-FILE-ORDER | CLOSE-BY | d1 events carry the text sha; the kept-basis check stays meanwhile | Vani | before J6 |
| 36 | JOB-TEACHER-HASH-COVERS-DESCRIPTION-ONLY | CLOSE-BY | Render hash on teacher rows (decision 5) | Vani | before census |
| 37 | JOB-RETRIAGE-PROMPT-HASH-UNEXPLAINED | CLOSE-NOW | Rows are excluded and counted for good; provenance admits nothing | lead | now |
| 38 | JOB-PAIRS-LINES-NEED-A-VANI-POOL-ADAPTER | CLOSE-BY | Commit `job_pool.rs` once row 43 is settled; pin it to the successor reports | lead | before decidability |
| 39 | JOB-KBMATCH-HEAD-NOT-RUN | OWNER | Recommend re-entry in the successor at the unchanged floor of 300, measured afresh. Default: not_run | owner | before successor freeze |
| 40 | JOB-KBMATCH-PRODUCTION-ELIGIBLE-UNDECIDABLE | SCHEDULED | Successor decidability step, kb_match cells | lead | decidability |
| 41 | JOB-J2-LEDGER-ROW-OMITS-HELDOUT-PAIR-PRESENCE | CLOSE-NOW | J2 superseded; the successor's pairs row must carry these counts | lead | now |
| 42 | DEVMAP-JOB-PAIRS-WALK-INCOMPLETE | CLOSE-BY | Rebuild (decision 6) | lead | after the audit run |
| 43 | JOB-IDLE-J3-SESSION | OWNER | Recommend: the owner saves its files by explicit path, then quits it. Default: the lead re-lists `build/` and `ledger/` before the freeze | owner | before successor freeze |
| 44 | JOB-V2-POST-SNAPSHOT-COUNT | CLOSE-BY | Counts from the frozen copy, with its sha | lead | at successor freeze |
| 45 | JOB-V2-UNIFORM-SAMPLE | CLOSE-BY | Per-cell seeded draws written into the prereg | lead | at successor freeze |
| 46 | JOB-V2-AUDIT-BAR-RESIDUAL-REPOSTS | SCHEDULED | V0-clean stratum beside every test metric | lead | first test read |
| 47 | JOB-V2-TEACHER-VERSION-AND-PAYING-ORG | CLOSE-BY | Version half answered (`TextSHA256`, lead's read). Org half closes when the pilot record carries `which --json` | lead | before census |
| 48 | JOB-V2-OPUS-READER-UNDEFINED | CLOSE-BY | Prereg states the reader and the recorded price (decision 4) | lead | at successor freeze |
| 49 | JOB-V2-NON-ENGLISH-AND-STUB-FLAGS | CLOSE-NOW | Language check ran and failed, so flag only; the stub rule is a length definition | lead | now |
| 50 | MAC-HEAVY-RAISED-LOAD-JUMPS-TICKETS | OWNER | Recommend never raising per job. Default: no raise | owner | any time |
| 51 | JOB-V2-TEACHER-CANDIDATES-NOT-A-CENSUS | CLOSE-NOW | Scope ruled in 12c; H1 dry-run recorded | lead | now |
| 52 | JOB-V2-TITLE-RULE-POPULATION (q5) | CLOSE-NOW | Decision 1 | lead | now |
| 53 | JOB-V2-HAIKU-D1-AGREED-ROWS | SCHEDULED | `c_sonnet_pairs` and the three-reader noise check | lead | after decidability |
| 54 | JOB-V2-TRAIN-NEAR-DUP-CLUSTERS (q6) | CLOSE-NOW | Decision 2 | lead | now |
| 55 | JOB-V2-LANGUAGE-FLAG | CLOSE-NOW | Decision 3 | lead | now |
| 56 | JOB-V2-UNTRIAGED-AND-INHERITED | CLOSE-NOW | Ruled in 12c: flagged strata, no spend, no train rows | lead | now |
| 57 | JOB-V2-TRAIN-CLEANING-MAY-HURT | SCHEDULED | `c_all` against `c` on the flagged strata | lead | first test read |

Totals: 23 CLOSE-NOW, 20 CLOSE-BY, 6 SCHEDULED, 8 OWNER.

### Decisions

1. **q5 closes.** `PrefilterDropper` drops a live posting before any backend is asked, and it is wired as `TitleDrop` [V: `run.go:38-52`, `runwire.go:105`]. The prereg defines the title stratum by the primary backend in the frozen snapshot. It also says that a Vani policy change alters the production population, so the head's claim is bound to the policy at the freeze.
2. **q6: no down-weighting and no cap.** Clusters stay whole at weight 1.0. That matches ruling 1a's wording and the owner's "maximum training data". Rows and distinct clusters are always reported together. The owner may overrule.
3. **Language: flag-only stands for this campaign.** The check ran once and missed the bar, 44 against 45. A refined rule would be written after seeing why the first failed, and then redrawn until it passed. The stake is small: 884 of 45,237 postings. They stay in train, flagged. Held-out reports the stratum.
4. **Opus pilot: approved in shape, scheduled, needs the owner's yes.**
   - It reads train keys where Sonnet and Haiku disagree, so it comes after decidability.
   - `--sample 150 --seed 20261112`. That scales the dry run's worst case to about $8.85, under my $10 cap [I]. 200 keys could reach $11.80.
   - Run it only if step 4 has at least $25 left.
   - Opus rows are train labels only, never the reference or ceiling.
   - Default: not run.
5. **Vani before the census.** Ask the Vani session, in this order:
   1. An additive `render_sha256` over title, location and description on each teacher row. The prompt hash and fixture sha must not change; a dry run confirms that.
   2. The text sha on d1 triage events.
   3. The prompt hash on triaged events.
   4. The model id on escalate readings.
   5. The kb_match label and verdict path, and the digest history.

   The census waits for item 1 until the successor freeze commit. If it has not landed by then, the census runs and J2's `ambiguous_render` rule carries; row 36 then moves to "before J6". The $5 pilot does not wait.
6. **DevMap: rebuild, but queued.** It goes under `mac_heavy` at the default load, behind ticket 31. It does not run now. Until `is_fresh` is true, every code claim stays "not graph-confirmed".
7. **Heavy lock: unchanged.** Wait at the default.
8. **Key route: approved.**
   - Every spend runs as `anthropic-account exec --account NAME --no-fallback -- vani teacher …`. `--no-fallback` is mandatory.
   - Each run record carries `anthropic-account which --json` and vani's `--json`.
   - An agent may launch spends once the owner names the account in their own words and that is recorded. The 12b caps and stop rules still apply.
   - If `exec` cannot read the Keychain from an agent shell, the owner runs the command. No agent works around it.
   - After the pilot, the owner confirms the charge in that workspace's console.

### Next commands, in order

1. Wait for ticket 31 (the audit test). Then commit the audit code and run the audit, as in 12b.
2. Record the account, with no key:
   ```
   anthropic-account which --json
   ```
3. After the owner names the account, run the pilot (about $0.30 at B2's rate):
   ```
   anthropic-account exec --account NAME --no-fallback -- /Users/bharath/Code/apps/Vani/build/vani teacher --model claude-haiku-5-5 --sample 500 --seed 20261112 --json
   ```
   Go on only if the prompt hash and fixture sha equal J1's bindings.
4. Send the Vani session the five asks above.
5. Queue the DevMap rebuild under `tools/mac_heavy.sh`, using the repo's own rebuild command. I did not look it up [U].
