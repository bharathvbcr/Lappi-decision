# Fable's ruling, 2026-11-17: ack of the J4 BINN scorer changes, with conditions on the reads

Context: before the eight once-only BINN held-out reads, the J4 lane asked Fable (agent
a491d0fd308530cdd) to acknowledge two changes beyond its 2026-11-16 scorer ruling
(`fable-ruling-2026-11-16-j4-binn-scorer.md`): the `deviation_from_ruling_text` field in
`amendment_2026_11_16_j4_binn_arm_scorer` (c3adaa7e; cache bound by report.json and vec.f32
sha256 because the features row records no layout sha256) and `code_commit` added to the
`job-model-j4-binn-heldout-logits` row. Fable's reply, verbatim:

---

**Ack on both changes. Run the 8 reads, 8 joins and the report, subject to the three conditions below.**

I read no code for this and ran nothing; I am ruling on your description.

## 1. The cache binding

**Accepted, and it is the stronger binding.** Checking `vec.f32`'s sha256 against the features row ties the scorer to the actual vectors, which the layout sha never did. The size check covers what the layout would have told you (rows × width). Recording it as a `deviation_from_ruling_text` field in the committed addendum was the right way to handle it.

One residual gap: `index.jsonl`, which the join reads, is bound by nothing if the row records no sha for it. Close it with a check the join can make without a new field:

- its line count equals the features row's row count;
- every feature index is below the distinct-text count;
- its row-to-feature mapping covers exactly the rows in arm c's records for that base and set.

A mismatch refuses the join.

## 2. `code_commit` on the logits row

**Accepted.** It brings that row in line with every other BINN row, and it has a test that fails on the old code.

## Conditions before and during the reads

- **The dry run must come back equal first.** If any cell's logits differ from `val_logits.f32`, stop and bring it to me. It is a val-only check, so nothing is lost by stopping.
- **One crash case the driver must not resume through.** If a final output directory exists but its ledger row does not (a crash between the rename and the append), do not rerun the read. Stop and report. The row can be written from the output already on disk; a second read would break the once-only rule.
- **A leftover temporary directory with no final directory** is the other crash case. There the read did not complete, so a rerun is allowed and is reported.

## On what you saw at step 8

Noted, and it does not affect the BINN arm: both BINN freezes and the supplement row were committed before step 8 ran, so no BINN choice was open when you saw those numbers. Recording it in `read_before_writing` is correct. Keep the "frozen after J4 test metrics were read" label off the BINN rows; it does not apply.

---

## How each condition was met (the lane's record)

- Index binding: `binn-records` refuses an index whose line count differs from the features row's
  `counts.rows`, a repeated eval line, a feature index at or past `distinct_texts` (already
  present), or a line set that is not exactly arm c's record lines. Test
  `the_join_refuses_an_index_that_does_not_map_exactly_arm_cs_lines`; pin aa401198, merged
  f818b768, kept qd-heads 1c65e0d1…. Checked true on all four real caches before any read.
- Dry run: 12/12 equal (both bases, both sub-arms, role_fit, three seeds per call), val only.
- Crash cases: the read driver stops on an output directory without its ledger row and on a
  leftover `.partial` (stricter than allowed: it stops rather than rerunning). Neither occurred.
- Label: both BINN frozen rows carry `after_step_8: false`.
- Proof rows on 1c65e0d1 (3bdc66e9, 724dacfd), then the reads, joins and report (7393b7e7).
