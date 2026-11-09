# Handoff: Lappi v2 job model plan (2026-11-09)

Lane: "Lappi V2 job model training plan" [8401d4]. A planning lane: read-only surveys, a Fable ruling, and
a plan. Nothing was built, trained or run on a GPU.

## Measured

Nothing. **No ledger row** was written. The data counts are a one-off read of the Vani ledger; their
provenance and reproducibility are in `AUDIT/job-model-2026-11-09/data-inventory-provenance.md`.

## Changed

**Uncommitted:** the owner did not ask for a commit. These files are in the working tree:

- `docs/lappi-v2-job-plan-2026-11-09.md`: the plan (base, architecture, where it trains, ojas
  readiness criteria, owner decisions, phases J0-J6).
- `AUDIT/job-model-2026-11-09/fable-ruling.md`: Fable's ruling, verbatim.
- `AUDIT/job-model-2026-11-09/data-inventory-provenance.md`: which data numbers have a recorded command.
- `gaps.jsonl`: five appended records (below).
- `AUDIT/job-model-2026-11-09/fable-sonnet-audit.md`: Fable's second opinion on the Sonnet audit.
- `campaign/job-model-split-2026-11-09.json`: the split freeze, approved by the owner ("Yes, freeze first"). Snapshot `build/job-model-2026-11-09/events-snapshot.jsonl` (gitignored, 259,958 lines, sha256 `c90e875975c98ad56cd15d0b130313bd40e06ae0f5e42ac923c7e2d8309dd8c1`).

## Open

- `GAP-JOB-PLAN-SURVEY-NOT-GRAPH-CONFIRMED-2026-11-09`
- `GAP-JOB-ROLE-FIT-TARGET-SUMMARY-HASH-UNKNOWN-2026-11-09` (blocks the role_fit pool)
- `GAP-JOB-TEACHER-AGREEMENT-COUNTS-UNREPRODUCIBLE-2026-11-09`
- `GAP-JOB-NO-PAIRS-EXPORTER-OR-SPLIT-CODE-2026-11-09`: the split assignment is specified but not yet computed; Rust in qd-prep is owed.
- B4 and B3 wait for a `--keys` filter on `vani teacher`, which is a Vani change.
- Depends on: `GAP-BACKLOG-1108-QD-TRAIN-METAL-UNBUILDABLE-AGAINST-LIVE-OJAS-2026-11-08`,
  `GAP-L3-LORA-DRIVER-BUILT-2026-10-17`, `GAP-DEVMAP-OJAS-INDEX-MALFORMED-2026-11-08`.
- Owner decisions, plan §4:
  - ruling 1a (real rows uncapped, weight 1.0, career.jd_* only);
  - the ruling-9 teacher tier;
  - the relabel spend;
  - the `Verdict()` discordant-count hazard;
  - GH200 ($0 recommended).

## First command for the next lane

J0 runs in the Vani repo (per-slot owner-label mode plus a `qd-posting-heldout.v1` MinHash export),
and J1 (the pre-registration) needs the §4 answers first. Once the owner has answered §4, the first
Lappi step is to draft the pre-registration from the plan:

```bash
cat /Users/bharath/Code/research/Lappi-decision/docs/lappi-v2-job-plan-2026-11-09.md
```

The pre-registration goes in `campaign/job-model-preregistered.json`, before any held-out feature is read.
