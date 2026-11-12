# Handoff: Lappi v2 job model, teacher audit and KB rulings (2026-11-09 to 2026-11-11)

Lane: "Lappi V2 job model training plan" [61ae80]. This handoff supersedes the "Changed" and "Open" sections of
`HANDOFF/job-model-plan-2026-11-09.md`; the files listed there are now committed (984bacee).

## Measured

- **No ledger row** was written by this lane, and no agreement, class balance or ceiling has been
  computed from any teacher reading. Agreement waits for the J1 pre-registration.
- Teacher readings were stored in Vani's teacher store. Each batch's `--json` output, its pre-registration and
  its start time are under `AUDIT/job-model-2026-11-09/sonnet-audit/`. The settled spend of each batch is in its `*-run.json`:
  - B1 (Sonnet, uniform 1,000, seed 20261109) and B2 (Haiku on B1's keys): f02044c6.
  - B4 day 1 and stage 2 (Sonnet, ~10,007): c65c79e3.
  - B5 slices 1 and 2 (Sonnet, ~10,010, seeds 20261111/20261112), B6 (Haiku on 18,068 Sonnet-read
    postings), and K1/K2 (`career.kb_match`, Sonnet and Haiku on B1's 1,000 keys, KB digest
    `211ca31a0fee…`): 90a147cf.
- The draw is a staged uniform sample. Fable ratified it with four conditions in
  `GAP-JOB-STAGED-DRAW-RATIFIED-WITH-CONDITIONS-2026-11-10`. B1 is reported on its own as the clean reference.
  B4 day 1's spend-gate stop is recorded and not reweighted.
- From another lane, not this one: ojas inference readiness passed. cf5f6223 compared 500 Qwen3.5-0.8B posting vectors
  at ojas `da2e81e`, with a worst relative L2 of 4.81e-6 against a 0.001 bound and 0 top-1 flips
  (`AUDIT/job-model-2026-11-09/ojas-ready-ledger.json`). The four heads are served in qd-metal (553fac5b).

## Changed

- 984bacee, f02044c6, c65c79e3, 90a147cf: the split freeze, the plan, the Fable rulings, the run records and the gaps.
- The Fable rulings in this lane are:
  - `fable-ruling.md`;
  - `fable-sonnet-audit.md`;
  - `fable-ruling-2026-11-10.md`: size and ojas. It serves 2B-Base frozen with per-slot heads, has 0.8B as the
    runner-up, refuses 4B and keeps GH200 at $0;
  - `fable-ruling-2026-11-10b-kb-ranking.md`: kb_match becomes a fifth head in its own lane, with no Lappi rank
    head, and Lappi feeds calibrated probabilities to Vani's `ScoreWith`.
- 2026-11-11: plan §2.9 corrected. kb_match was miscited under ruling 15.
- Vani (another repo, **not merged, not installed**): `f1906c0` on `claude/teacher-kbmatch-keys-746931`. It adds
  `vani teacher --task kb_match` and `--keys`. K1/K2 ran on scratch builds of it. Those builds and their
  scratch configs were never installed, and they raised the daily cap to $100/$150 on the owner's instruction.
- Posting key lists stay in gitignored `build/job-model-2026-11-09/`. The repo is public.

- 2026-11-11, **J1 committed**: `campaign/job-model-preregistered.json`. The owner said "Yes to both" to rulings
  1a and 9. Fable reviewed the draft and its 19 field edits are applied
  (`AUDIT/job-model-2026-11-09/fable-ruling-2026-11-11-j1.md`). Nine `GAP-JOB-…-2026-11-11` records are appended.
  Two readiness-lane gap records, `GAP-QD-TRAIN-METAL-TAPE-FULL-FT-AND-RUNG-AB-GPU-TESTS-2026-11-09` and
  `GAP-V6-TRAIN-MANIFEST-1D33E7DA-MISSING-2026-11-09`, are copied verbatim from `claude/exciting-mccarthy-46bdc5`.
  The 11-10 ruling cites them, and without them `test_gaps_ledger.py` failed.
- The ojas readiness row is weaker than it reads. cf5f6223's 500 rows were an even stride over the whole snapshot,
  so held-out postings were among them; no label was read. Its "0 flips" are of a fixed pseudo-random probe, not
  of trained heads. It covered 0.8B only. J1 quarantines those caches, makes every later readiness row draw from
  train and val only, and owes a 2B row before J4.

## Open

- `test_gaps_ledger.py` still fails on one id: the WSP MPS footprint-creep short form, which another lane cites in
  `HANDOFF/wc-writers-2026-11-08.md` and `tools/span_refit_extract.py` with no record behind it. It was not
  introduced here, and this lane left it alone.
- **J2 is next.** It runs the pool build and reads the per-class counts after J1's commit and before any metric.
  It needs the Vani `qd-posting-heldout.v1` MinHash export, the pairs exporter and a production caller of
  `admit_train`. The J1 gaps owed before J4 are the ready-check row-id list and the 2B readiness row.
- Owner decisions (cost or merge):
  - merge Vani `f1906c0`;
  - B3: Sonnet on the d1-vs-Opus role_fit disagreement keys. It is possible now with `--keys`, and about $35
    of the expiring credit is left;
  - Vani's kb_match label mode, shadow and Lappi backend (`GAP-VANI-KBMATCH-NO-LABEL-SHADOW-VERDICT-OR-LAPPI-BACKEND-2026-11-10`).
- Gaps opened by this lane: the 16 `GAP-…-2026-11-10` records in 90a147cf, plus the five
  `GAP-JOB-…-2026-11-09` records in 984bacee (four ids; the target-summary gap has a second, narrowing record). `GAP-JOB-PLAN-RULING-15-MISCITED-FOR-KBMATCH-2026-11-10` is
  answered by the §2.9 correction.
## First command for the next lane

J2 (the pool build) reads J1 first. No agreement, class count or metric is read before J2's per-class counts:

```bash
cat /Users/bharath/Code/research/Lappi-decision/campaign/job-model-preregistered.json
```
