# Fable ruling, 2026-11-16: the J4 BINN arm's held-out scorer

Inline ruling to the J4 lane (Fable, agent a491d0fd308530cdd), answering three questions asked
after `amendment_2026_11_16_j4_binn_arm` was committed alone (9be38818) and the pin branch was
merged into main (1719fe18). Recorded by the J4 lane. Fable ran nothing and did not read the BINN
or qd-heads code; the facts about BINN's dependencies and `head_values` were the lane's.

## The questions

The amendment's `heldout.reader` has BINN `dense-readout score` refuse without the supplementary
manifest row and the base's BINN frozen row "naming its binary". Adding `score` changes the
dense-readout sha, and the frozen row can only name the trainer build (65c80f80), which has no
`score`. BINN has no JSON parser and no sha256 crate, so reading Lappi's ledger from BINN would
be a new dependency.

- Q1: may the ledger refusal live in a Lappi wrapper (`qd-heads binn-score`) with a thin
  `dense-readout score`/`prove`?
- Q2: is a prereg addendum committed alone before any BINN test read the right place to bind the
  scorer build, or should the frozen row carry a field?
- Q3: may the BINN join, on a later qd-heads build, check the held-out features report against
  its row instead of requiring the running build to be the step-3 build (3320bdaa)?

## Rulings (summary)

**Q1 yes, with two guards.** `dense-readout score` refuses any input path with a held-out segment
unless given an explicit flag carrying the supplement row's line sha256, which it records in
`score.json` (with a test). The wrapper hashes the dense-readout binary before running it and
refuses unless a proof row names that sha. `cell` keeps its unconditional held-out refusal.
Running `score` on held-out vectors outside the wrapper is a rule breach to be reported.

**Q2 yes to an addendum, binding by rule and proof row, not by a sha in the pre-registration.**
A row of kind `job-model-j4-binn-scorer-proof-<base>` names the scorer dense-readout sha256, the
BINN commit, the wrapper's qd-heads sha256 and, per selected seed, whether the scorer reproduces
`val_logits.f32` byte for byte from `val.raw.f32` (standardising as `((f64(v) - mean) / std) as
f32`). A test read is refused unless a proof row matches the running wrapper and binary and reads
equal for every selected seed of the base. A scorer fix needs a new build and a new proof row
before any test read, and no amendment. The frozen row keeps its registered fields and names the
trainer build, so the freeze and the supplement row do not wait on the addendum.

**Q3 yes, as a separate path for the BINN arms only.** The BINN join gets its own function;
`head_values` is unchanged, with a test that the head path still refuses a foreign binary. The
join checks the held-out cache's `report.json` and `layout.json` sha256 against the features row
and that the row names the step-3 build as its extractor. The wrapper checks the same before it
hands `vec.f32` to `score`, plus the file size against rows x width.

**Once-only key (correction).** One pass per sub-arm, base and test set: the wrapper runs all
four slots in one invocation, writes into a temporary directory and renames the sub-arm directory
into place once, refusing if it exists. Keying per slot would let one slot be rerun alone.

## Order

1 the BINN frozen rows and the supplement row. 2 J4 step 8, unchanged. 3 the addendum
`amendment_2026_11_16_j4_binn_arm_scorer` committed alone (Fable gave its text; the lane fills
`read_before_writing` truthfully at commit time). 4 the score, prove, wrapper and join code with
tests, including the refusals above. 5 the proof row per base. 6 one read per sub-arm, base and
test set. 7 the BINN report rows.
