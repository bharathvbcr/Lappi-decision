# Fable ruling 2026-11-15: a BINN readout arm in J4

Asked by the J4 lane after the owner chose (in chat, 2026-11-15) to try BINN's attention readout on
the frozen Qwen job features as an experiment, on the Mac, instead of a cloud run. At the time of
asking: step 5 frozen (manifest 3665eeee), step 6 partly done (clusters 693f2a9c, features 0.8b
test_time 3fd1b567), step 7 queued, step 8 held. No J4 test metric had been read by anyone.
Fable ran nothing and had not read BINN's code or ruling 12's exact text.

## 1. Where

A J4 amendment in `campaign/job-model-preregistered.json`, not a BINN-side document alone:
the manifest is written once and held-out commands refuse unlisted arms, so a new arm needs a
supplementary manifest row; it reads J4's private caches and held-out features; a paired
comparison needs J4's records (same eval rows, clusters, draw). Marked secondary: it enters no
refuter, size pick, trained_vs_zero_shot or promotion clause, and the decisions row does not read
it. The BINN repository carries a pointer to the amendment only.

## 2. When

- Before step 8: required (`kill_and_stop.amendments` refuses a change to a comparison after a
  related metric is read).
- Before any BINN fit on real train or val features: required.
- Before step 7's scoring passes: not required.
- BINN's freeze before step 8: preferred, not required. If later, every BINN row says "frozen
  after J4 test metrics were read; configuration fixed by the amendment and val only".
- Alternative, the owner's choice: release step 8 and label the BINN arm exploratory and post hoc.

## 3. Seeds, base, grid

- Seeds 0, 1, 2, full schedule; fewer is `quick` and excluded.
- Both bases; if the cost estimate written into the amendment before any fit is more than the
  owner accepts, 2B only, decided in the amendment, never after a number.
- Train rows: arm c's rows only (agreed pool plus synthetic floor), all four slots.
- Grid declared in full, selected on val macro-F1, at most 24 configurations per slot; edge rule
  as the heads' (at most two extension steps, each a ledger row).
- Fixed before any fit: spike encoding, readout, standardization, early stopping, generator and
  draw order, temperature (the registered procedure).
- Comparisons: against the selected arm c head at the same base and arm d at 2B, macro-F1 and
  ECE, registered floor and caps, printed within / above / below. No verdict.
- Development on the synthetic floor cache or a toy only until the amendment is committed.
- A known-answer test and a gradient check on a toy in the BINN repository before any real fit.
- Claim scope: "BINN attention readout trained by backprop on frozen Qwen features"; nothing about
  BINN's local rules.

## 4. Data access (ruling 12)

Allowed on the Mac, with conditions (basis: the q1 conditions in
`amendment_2026_11_13_j4_answers_and_pins` and the pool code's note; ruling 12 itself not read,
unverified):

- Train and val through the gate: a `qd-heads` export subcommand writes matrices and label
  indices to a mode-0444 directory under `build/` (as `crosscheck-export` does); BINN reads only
  that. Not a held-out command, so a later qd-heads build may provide it.
- BINN's trainer refuses any path with a held-out marker, with its own check and a test.
- Test features are a new held-out reader: the amendment names BINN's scoring binary as permitted
  for this arm only; it reads vectors from `heldout/features/`, never a held-out line or label,
  writes predictions keyed by row index, refuses without the supplementary manifest row and BINN's
  frozen row, and runs once.
- Records are built by joining BINN's predictions to an existing arm's records for row identity,
  cluster and reference, without re-reading held-out lines.
- Weights, exports and predictions stay under Lappi's `build/`; the BINN repository gets counts
  and report sha256 values only. No cloud run.

## The amendment draft must contain

Scope and what was read before writing; arm name, rows, slots, bases; encoding, readout, grid,
seeds, selection, edge rule; cost estimate; the export and the trainer's and scorer's refusals;
the supplementary manifest row and BINN's frozen row; the comparisons, report-only; the labels;
the order.

## Design ruling (second message, same day)

Fable read binn-lab/src/instrument_status.rs and binn-data/src/encoder.rs; nothing else verified, nothing run.

- **BINN gate binds.** SHD_INSTRUMENT_STATE is Uncalibrated and authorize_campaign refuses Transfer [V]. A
  readout trained on a new dataset is a transfer campaign in substance. Only the owner can grant an exception:
  dense-cell calls authorize_campaign(Transfer), and a named, recorded exception made from a BINN-rooted session
  lets it proceed (never a flipped constant or a skipped call). The amendment records the owner's words and date,
  the BINN commit and the instrument state. Every BINN row says "BINN SHD instrument UNCALIBRATED; run under the
  owner's exception". The result reads one way only: above the heads beyond the floor on held-out data stands;
  within or below reads "not shown", never "worse".
- **Encoding.** Latency code accepted: frame = floor((1 - x)(T - 1) + 0.5), T = 16, one event per feature.
  Constant presentation is a separate control sub-arm, not a grid level: binn_latency (primary, compared with the
  heads and arm d) and binn_constant (control: x in [0, 1] on all 16 frames). Each selects on val, freezes, and gets
  one read-once test pass; the difference is printed with its interval, report-only. Declare the 16-level
  quantization and the untuned membrane time constant; check on the floor cache that the layer spikes at all.
- **Readout and loss.** ff+fixed+attn, attention width 32, BINN's fixed schedule. Class weighting {none,
  inverse-frequency} is a grid axis using head_recipe.class_weights' formula and the MLP's batch normalisation of
  the weighted loss; the gradient check covers the weighted case.
- **Grid.** 150 epochs, one-cycle, val after each epoch, keep the first best epoch. Axes hidden {64, 128} x
  weighting {none, inverse}: 4 configs per sub-arm, 8 per slot. Select on mean val macro-F1 over seeds 0, 1, 2; ties
  go to smaller hidden, then no weights. Edge rule on hidden only (to 32 or 256), at most two steps, each a ledger
  row. A kept epoch of 150 is flagged, not extended. Fallback if best-epoch keeping is impossible: latency hidden x
  weighting x epochs {50, 150}, control hidden x weighting at 150 (12 configs); tell Fable before drafting.
  Temperature per seed by the registered procedure.
- **Cost.** Measure the largest config (hidden 128, latency, 150 epochs) once per base on the floor cache, scale by
  rows x epochs to all 192 cells, write measured seconds and total into the amendment; over the owner's cap means
  2B only. The 24 h cap must be confirmed by the owner.
- **Code.** binn-export goes through the gate and uses the heads' standardization code; writes standardized train
  and val matrices, label indices and class weights, rows by index only. dense-cell emits no CELL_PASS/CELL_FAIL,
  writes per-row logits and the trained readout under Lappi's build/. dense-score reads held-out vectors and the
  frozen readout's own mean and sd, writes predictions per feature row; the join to arm c's records is Lappi
  metrics-side code. Rerun one cell at the same seed and report whether it is bit-equal; if not, report the spread
  beside every difference.
- **Order.** 1 owner's gate exception and cost cap; 2 one measured cell per base on the floor cache; 3 amendment
  committed alone (draft to Fable); 4 export, dense-cell, toy tests; 5 val fits and both freezes; 6 supplementary
  manifest row; 7 J4 step 8; 8 BINN test reads, once per sub-arm.

## Owner's answers (in chat, 2026-11-15)

Asked: grant a recorded one-time exception to BINN's uncalibrated-instrument gate for this arm (Transfer
campaign), knowing a tie or loss reads "not shown"? Owner chose: "Grant exception".
Asked: Mac CPU cap for the BINN arm? Owner chose: "24 hours (Recommended)" (both bases if the measured total
fits under 24 h, otherwise 2B only).
