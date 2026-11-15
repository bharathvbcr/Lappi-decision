# Fable's ruling, 2026-11-15: J4 step 11 scorer (Q1 to Q5)

Asked by the J4 lane before the record schema was written (order step 3), before arm d's val ran on
the step-3 build, and before any held-out line, held-out class count or test number was read. Fable
ran nothing for this; it relied on `job_pairs.rs`'s reader fields (`batch`, `seed`,
`uniform_batch`), read earlier. All five proposals were accepted with conditions. No new amendment is
owed: none decides a number, and each implements text already in
`amendment_2026_11_15_j4_step_11`.

## Q1. Comparator records: accepted

One pass per test set, kind `job-model-j4-heldout-scores-comparators`, with the arms' 0400 and
write-whole rules, read once.

- **Same rows as the arms.** Each record carries the same row index, cluster id, stratum, `in_b1`,
  reference option and batch as the arm records. The (row, slot) list of every record file of a set
  must hash equal (`row_index_sha256`), or the metrics refuse.
- **Values are fixture option indices, `uncovered` or `ambiguous`.** A comparator value outside the
  fixture's options refuses the pass.
- **It needs the manifest**, like every held-out command.

## Q2. The line's batch: accepted, with one count

- The batch is the reference reader's: the first Sonnet `teacher_store` reader, the one
  `sonnet_slots` returns.
- **Record its seed beside the batch**, per `teacher_sample_restriction` (i).
- **Count one edge and print it.** `uniform_sample` is true when any Sonnet teacher reader is in a
  uniform batch, but the reference is the first such reader. Count rows where that reader's own
  `uniform_batch` is false (`reference_reader_not_uniform_batch`). The reference rule is not changed.

## Q3. Arm a freeze: accepted

- Arm a is frozen with the kept 4cbb35ea binary, which wrote its val rows. That is a val-side step.
- The step-3 build scores test from the frozen row's pinned report. It recomputes the majority from
  the pinned agreed pool and refuses on any difference.
- **Prove it on val first.** Before any test row, the step-3 build recomputes arm a's val macro-F1
  from the pinned pool and val lines and requires it bit-equal to each val row's. It uses the frozen
  temperature and does not refit it. It writes no row and prints only `equal` or `unequal`.

## Q4. Metrics from records, on a later build: accepted

Only extraction, zero-shot and the record-writing scorer are bound to the step-3 build. Conditions:

- **Committed first.** The metrics, bootstrap and decisions code is committed, with tests on
  synthetic records, before the first scoring pass.
- **Reads records only.** It opens the records, the frozen rows and the pinned reports. It never
  opens a held-out line, a feature cache or a pairs file.
- **Reruns are for defects only.** A rerun names the defect and ships a test that fails against the
  old code. It appends a new row citing the row it supersedes, and the old row stays. If a decision
  changes, the new row says so.
- **No definition changes.** A rerun that changes a registered metric definition is refused.

## Q5. Head-freeze proof: accepted, with exact equality

- Each selected seed head is re-read and applied to the base's val cache through the scorer's own
  path (`head_apply::Head`: the file's mean and std, `linear::logits` in f64, `mlp::forward` in
  f32). This is the trainer's own forward, not a second implementation.
- **The checks.** The file sha256 must equal the selection and fits rows' `head_sha256`, and the
  recomputed per-seed val macro-F1 must equal the fits row's value **exactly**, for linear and MLP
  alike. Val macro-F1 comes from integer counts, so two runs either agree exactly or differ by a
  whole prediction; a tolerance band could not distinguish anything.
- **On a mismatch:** refuse, naming the arm, base, slot and seed, and stop. Loosening it needs a
  ruling.
- **It runs on the step-3 build.** The frozen row names both the trainer binary and the proving
  binary.

## Consequence for the schema

The arm record carries `seed` beside `batch`. The comparator file is a second record kind with the
shared row fields. Both are fixed before arm d's val runs on the step-3 build.
