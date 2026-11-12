# Fable ruling 2026-11-11c: the kb_match rebind floor

Asked by the lead at the owner's request. The owner's words (2026-11-12, this lane's conversation): "kb_match floor: Fable rules whether the rule's own 'refit when underpowered' clause covers this case, or whether kb_match drops out of the campaign. This has to happen before any kb_match result is read." Fable ran read-only. The text below is its ruling, verbatim.

---

## (1) Ruling

**The gate stays FAILED, the consequence is refit, and the kb_match head leaves this campaign.** kb_match's measurement work (counts, decidability, ceiling, floors) stays.

- **The rule's own default covers this case.** Re-bind without refit needs a passing CI on N drawn keys. No N can be drawn, so that condition can never be met and the outcome is refit. [V: `kb_match.rebind_rule` text; my J1 ruling item 8 calls refit "the conservative default"]
  - "Underpowered" is a defined term in the file (noise floor above the cap), so this is not literally that case. It follows a fortiori: a check that could not run must not report as passed. [I]
- **K1 class rates are not needed, and I did not read them.** The floor makes N at least 300 whatever the rates are, and 91 < 300. [V, arithmetic]
  - Reading them is allowed by J1's order (file committed, then J2 counts, then decidability). Commit this amendment first, then read. [V: `metrics.decidability`]
- **Always-refit is moot here, because no head can be fit honestly.** Val has 9 kb_match lines. [V: pairs report]
  - Thresholds: 9 is under the 100 val positives a class needs, so every class would be `precision_unattainable_on_val`. [V, arithmetic]
  - Grid selection and temperature scaling on 9 lines select nothing. The file sets no floor for them. [I]
  - So I rule the kb_match head arms and arm d `not_run`. This is a tightening made before any kb_match number is read, which the amendments clause permits. [V: `kill_and_stop.amendments`]
- **Held-out metrics are mostly undecidable by count alone.**
  - `test_employer` has 91 lines, so every cell is undecidable. [V]
  - The production-eligible stratum is 70 and 24 lines, so it is undecidable in every test set. That is the stratum where Vani asks the question. [V]
  - Pooled and not-eligible `test_time` (577 and 507 lines) are declared from the per-class counts after the commit. [U until read]
  - The 187 `heldout_owner` lines are not a teacher-referenced metric set. [V: `splits_and_reporting.test_sets`]
  - The Haiku-against-Sonnet ceiling needs no val and still runs.
- **No "draw elsewhere" option is signable today.**
  - Test and `heldout_owner` keys: refused by my J1 item 8.
  - Train keys: in-sample for the head, so the paired difference is biased.
  - Fewer than 300 val keys: refused by rule 2.
  - Post-snapshot postings: the only clean route, but it needs its own pre-registration, a measured digest-change frequency and new Sonnet spend. That cost is the owner's call.
- **`c_kb_one_pass_test` is unaffected.** It fits jd heads on KB-prefixed features and depends on jd labels only. [V: rule text]

## (2) Amendment (append verbatim as a new top-level key; parse-checked)

```json
"amendment_2026_11_11_j2_kbmatch_floor": {
  "kind": "failed_gate_consequence",
  "ruled_by": "Fable (advisor lane), at the owner request; the owner has not yet accepted it",
  "reason": "kb_match.rebind_rule cannot draw its N on the J2 split, and kb_match val holds 9 lines. This section records what the committed rules already imply and removes kb_match head arms from this campaign. It edits no committed value, threshold, floor, seed, bar, split or held-out set. It must be committed before any kb_match per-class count, agreement, label or metric is read.",
  "read_before_writing": "line, pair-presence, reader and production_eligible counts from the J2 pairs reports (ledger row job-model-j2-pairs); the key names, not the values, of the held-out report sonnet_reference_class_counts cells for career.kb_match. No kb_match slot value, class count, class rate or agreement.",
  "gate_result": "kb_match.rebind_rule: FAILED as pre-registered on this split and recorded as failed. N is at least the floor of 300 whatever K1 class rates are, and Sonnet has a jd reading of the row version on 91 val keys, so N cannot be drawn. The floor, the eligibility rule, the seed and the split stand.",
  "class_rates_not_needed": "The failure is decided by the floor alone. K1 class rates are not read to decide it. The J2 kb_match per-class counts are first read after this section is committed, for the decidability declaration only.",
  "rebind_consequence": "Re-bind without refit requires a passing CI on N drawn keys. No N can be drawn, so that condition cannot be met and the rule default holds: refit. A check that could not run is never reported as a check that passed. For every kb_match head bound to this split, any digest other than the one it was fit under is refused with kb_digest_stale until the head is refit on readings made under the new digest. This is the committed default, not a new rule, and the gate stays FAILED.",
  "rebind_population_alternatives_refused": {
   "test_or_heldout_owner_keys": "refused: test is read once per arm (J1 ruling item 8); heldout_owner is owner-label ground truth only",
   "train_keys": "refused: in-sample for the head under the validated digest, so the paired difference is biased",
   "val_keys_below_300": "refused: lowers a committed floor (rule 2)",
   "more_sonnet_jd_reads_on_val": "not signed: val exports 325 keys, so the floor needs at least 300 of them production-eligible; a cost question for the owner with no expectation of success",
   "post_snapshot_postings": "not signed here: a pool of postings first seen after the snapshot, passed through the posting door against every split, read by Sonnet under both digests, is the only route that neither reuses val nor touches held-out data; it needs its own pre-registration, a measured digest-change frequency and owner-approved spend"
  },
  "kb_match_in_this_campaign": {
   "head_arms": "No kb_match head (arms b, c at 0.8B and 2B, e) and no kb_match arm d is fit, selected, calibrated or scored in this campaign. Each is recorded not_run with reason kb_match_val_below_floor. Cause: 9 val lines against the 100 val positives per class that metrics.decidability requires for a threshold, and against any honest grid selection or temperature fit. No model arm reads a held-out kb_match line in this campaign.",
   "what_still_runs": "J2 Sonnet-reference per-class counts for test_time and test_employer; the decidability declaration per cell; arm a floors; the Haiku-against-Sonnet ceiling (agreement, macro-F1, per-class F1 of core and unrelated, 95% paired bootstrap) on test_time and test_employer, pooled and by production-eligible stratum. A cell with fewer than 100 Sonnet-reference positives is printed with its n as undecidable.",
   "decided_by_counts_already": "test_employer (91 lines) and the production-eligible stratum of every test set (70 and 24 lines) are undecidable for every kb_match headline class. The pooled and not-eligible test_time cells are declared from the per-class counts.",
   "heldout_owner": "its 187 kb_match lines are not a teacher-referenced metric set (splits_and_reporting.test_sets); no kb_match number is computed on them",
   "descriptive_only": "every kb_match number of this campaign is descriptive: it enters no refuter, size pick, promotion or ranking decision",
   "unaffected": "the four jd_* heads; c_kb_one_pass_test, which fits jd_* heads on KB-prefixed features and depends on jd labels only, still under gates_before_features, default two passes"
  },
  "reentry": "A kb_match head needs a later pre-registration with a split whose val can hold the rebind N and at least 100 val positives per headline class, and more K readings. The J2 held-out kb_match lines stay unread by any model arm so that campaign can use them. New teacher reads are a cost question for the owner.",
  "order_of_operations": "1 this section is committed alone. 2 the kb_match per-class counts are read and decidability declared in a ledger row. 3 floors and the ceiling are computed. No step fits or scores a kb_match head."
}
```

## (3) Gaps

- **Close after the commit:** `GAP-JOB-KB-MATCH-REBIND-FLOOR-UNMET-AT-J2-2026-11-11`, as failed with the consequence ruled.
- **Open:**
  - `GAP-JOB-KBMATCH-HEAD-NOT-RUN-VAL-9-LINES-2026-11-11`: re-entry needs a new split and more K readings; the cost goes to the owner.
  - `GAP-JOB-KBMATCH-PRODUCTION-ELIGIBLE-STRATUM-UNDECIDABLE-2026-11-11`: 70 and 24 lines against 100.
  - `GAP-JOB-J2-LEDGER-ROW-OMITS-HELDOUT-PAIR-PRESENCE-2026-11-11`: see (4).
  - `GAP-DEVMAP-JOB-PAIRS-WALK-INCOMPLETE-STALE-FRESHNESS-2026-11-11`: see the last line.

## (4) What I found wrong or incomplete

- **kb_match class counts are already on disk.** `build/job-model-2026-11-09/heldout/pairs/report.json` holds `sonnet_reference_class_counts` cells for kb_match on `test_time` and `test_employer`. [V; I listed key names only]
  - They are not in the ledger row, handoff, gaps or audit files. [V: `rg` literal, plus `-uu`]
  - The K1/K2 run records carry no class tallies. [V: key names]
  - Whether anyone opened the report, and what the K1/K2 stderr files contain, I did not check. [U]
- **"At most 91" depends on today's readings.** The structural cap is the 325 exported val keys.
- **The ledger row's held-out block is not the report's.** It omits every `pair:*` count (1 key per kb split, 7 to 12 per jd split); the shared keys match. The main block matches exactly. [V]
- **No `unknown` eligibility bucket appears for kb_match.** Yes plus no equals lines in every split, so unknown is 0. The code would print it otherwise. [V: `job_pairs.rs:1685-1692`, read directly]
- **J1's `decidability_note` estimate is off.** It put about 430 B1 keys in held-out; the reports show 855 of 984 lines. [V]
- **The section name's date may lag.** The closure ruling's `ruled_utc` is 2026-11-12, so the commit timestamp is the record.

DevMap located `sonnet_role_fit` in `crates/qd-prep/src/job_pairs.rs:1387`, but the answer came back `walk_incomplete` with stale freshness, so the code claims above rest on a direct read, not the graph.
