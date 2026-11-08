# Handoff: wsp-span-head, 2026-11-08

## What was asked

The owner asked us to apply weight-space programming (<https://rikiyat.github.io/blog/weight-space-programming/>) to Lappi's weights and improve its accuracy and performance. Weight edits cannot change latency, because the architecture is unchanged, so accuracy was the target. The edits were made to the span head of v0.1, and the campaign was pre-registered in `campaign/wsp-span-head-preregistered.json`. It is report-only and `quick` (rule 8), and nothing in it promotes a head.

## Ledger

Ledger file: `ledger/mac-wsp-span-head-2026-11-08.jsonl`.

- **`9f7b2fdc-9842-4182-8d0e-8cd5cc2f368e`**: the pre-registered result. It carries top-1 per arm and per cell, the paired diffs against A0, the validity gate, and needle as NotRun.
- **`4049d7bc-4844-4726-8a52-a67b06539580`**: same `result_sha256`. It adds what 9f7b2fdc did not carry: the pre-registered secondaries, the A4 dose curve, the worst cell drop per arm, `theory_refuted`, and an exploratory train-only diagnostic (`wsp.explore_train.*`).
- `6adcf40a` / `7bb874a0`: an earlier write that crashed in the row writer. `684d1872` and `846bada0` are the `started` rows of the two completed writes. All of them are kept, because the ledger is append-only.

The population is the v6 val set: all 7,243 span rows, scored paired. The absolute levels carry the pre-registration's caveat: whether v6 val rows were in the v5r train set is unmeasured (`GAP-X5-SPAN-REFIT-V6-POPULATION-GATE-AND-OVERLAP-PENDING-2026-10-22`). The paired deltas stand regardless.

## Result: the pre-registered theory is refuted and no edit clears the rule

- **Validity gate: passed.** Offline scoring reproduced the live on-device (top_start, top_end) for A0 and A1 on 1.00000 of rows (9f7b2fdc `wsp.validity_gate`).
- **A0, the shipped v0.1 head:** top-1 0.7733 (5601/7243). This coincides with v0.1's 0.773 in row 6af73bef. That row was measured on the retired v5r val, a different population, so this is not a reproduction.

| arm | edit | val top-1 | paired diff vs A0 [95% CI] | W/L | worst cell drop | verdict |
|---|---|---|---|---|---|---|
| A1 transplant | seed 1's whole head | 0.8786 | +0.1053 [+0.0975, +0.1134] | 850/87 | 0.0304 (qa.answer_span/abstain) | **fails** the 0.02 cell limit |
| A2 theory | 5·ā | 0.7687 | −0.0046 [−0.0062, −0.0030] | 1/34 | 0.0091 | fails: worse than A0 |
| A3 readout restore | a′ with W̄ᵀa′ = W₁ᵀa₁ | 0.7693 | −0.0040 [−0.0055, −0.0026] | 1/30 | 0.0083 | fails: worse than A0 |
| A4 dose | α·ā, α chosen on train | 0.7733 | 0.0000 | 0/0 | 0 | α = 1 chosen, so A4 is A0 |
| C1 random control | ā + 4‖ā‖r̂ | 0.7736 | +0.0003 [0.0000, +0.0007] | 2/0 | 0 | fails |

Sources: top-1 and diffs from 9f7b2fdc; worst cell drop from 4049d7bc `wsp.cell_drop_worst_vs_A0.*`. The decision rules: `theory_refuted = true` (4049d7bc), and no arm has `improves_on_shipped`.

Pre-registered secondaries (4049d7bc):

- False-abstain rate on pointing rows: A0 0.2821, A1 0.1213.
- Abstain recall: A0 0.9825, A1 0.9575.

A1's gain is fewer false abstains on pointing rows. Its cost is abstain recall.

## Why the theory failed: measured on train, exploratory

These are 4049d7bc `wsp.explore_train.*`, from `AUDIT/wsp-span-head-2026-11-08/explore_train.py` over the 1,500-row **train** dose set. Val was not read. The pre-registration says the dose set is "used ONLY to choose A4's alpha", so this goes beyond its registered purpose. It is a diagnostic for the next pre-registration, never a result.

- **The abstain readout is irrelevant at its current size.**
  - The median |q·a| is 0.0042 (start) and 0.0028 (end). The median best-candidate score is 1.28 and 0.87.
  - A0 abstains exactly when either side's best candidate score is below its abstain score: 1.0 of rows.
  - That matches "best candidate score below 0" on 0.9993 of rows.
  - So scaling ā by any α from 0 to 1 changes nothing: train top-1 0.844 at α = 0, 0.8433 at α = 1. The ~5× shrinkage the weights-only diagnosis measured is real but does not matter. The effective abstain threshold is 0.
- **A threshold below 0 is what helps.**
  - On the candidate scores ("abstain iff best < c"), c = −0.5 gives train top-1 0.9507 against A0's 0.8433 and A1's 0.9193.
  - The head has no bias term to hold c.
- **The threshold can be a pure weight edit.**
  - Let μ be the mean query projection W̄h_q. The projection q·μ/‖μ‖² varies little across rows: coefficient of variation 0.19 (start) and 0.17 (end).
  - So a′ = −c·μ/‖μ‖² acts almost like a bias. It keeps W̄, replaces ā, and adds no parameter and no gradient.
  - At c = 0.5, train top-1 is 0.9527, false abstain 0.0391, abstain recall 0.9753.
  - μ and c were both fit on these same 1,500 rows, so this number is optimistic.

## Proposed next step (not done)

Pre-register the mean-direction edit A5 (W̄, a′ = −c·μ/‖μ‖²):

- μ and c fit on the train dose set only.
- Compared with A0 and A1, with a norm-matched random-direction control, under the same rules.
- Scored on a population this campaign has **not** read.

v6 val is spent for these arms, because the pre-registration forbids adding arms after reading it. Which population to use instead is the owner's call: a disjoint v6 train slice, or another set the rules allow. The needle suite must run on any head before it nears a release.

## What changed (committed together with this handoff; nothing pushed)

The campaign files below are in the one commit that carries this handoff:

- `campaign/wsp-span-head-preregistered.json` (written before any result).
- `AUDIT/wsp-span-head-2026-11-08/`: `diag_span_weights.py` and `.json`, `extract.py`, `score.py`, `ledger_row.py`, `explore_train.py`.
  - `extract.py` loads `qd_data` from `build/wsp-span-head-2026-11-08/qd_data-pin`: HEAD 189e798's `qd_data` with `licences.py` from 61ae119. All 16 content-module digests in the v6 header match 61ae119, and only `licences.py` drifted, by 83 additive lines. The shard guard therefore passes on its own terms, **without** `allow_stale_code`, which is still the owner's call under the open gap at gaps.jsonl:1876.
  - `extract.py` builds the step before reading the 3.8 GB average, to stay under mac_heavy's cap.
  - `extract.py` counts candidates as distinct positions, the same rule as `ft_supervision`.
  - `score.py` keeps empty cells out of the cell-drop rule instead of folding NaN into an order-dependent `max`.
- `ledger/mac-wsp-span-head-2026-11-08.jsonl` (6 rows).
- 4 lines appended to `gaps.jsonl`.
- Caches, gitignored, in `build/wsp-span-head-2026-11-08/`:
  - `val/` (complete).
  - `dose-train2/` (complete).
  - `smoke-val40b/`.
  - `result.json` and `explore-train.json`.
  - Leftovers to delete by hand: `smoke-val40/`, `dose-train/` (partial, pre-dedupe), `qd_data-61ae119/` (unused) and `explore-alpha-below-1-train.json` (superseded by `explore-train.json`). The blast-radius hook blocked `rm -r` and was not overridden.

## What is open

- `GAP-WSP-NEEDLE-NOT-RUN-2026-11-08`: no head from this campaign may enter a release before the needle suite runs on it.
- `GAP-WSP-MPS-FOOTPRINT-CREEP-UNDER-MAC-HEAVY-2026-11-08`: long MPS passes cross the 28,672 MiB cap after 10–25 min while RSS stays flat. The resumable extraction was the workaround.
- `GAP-WSP-V6-TRAIN-COLLAPSED-LINE-STARTS-2026-11-08`: 56/1,500 dose rows have collapsed line starts. This is a train/serve candidate-count mismatch (see `GAP-S4-LINE-STARTS-COLLAPSE-UNDER-BPE`).
- `GAP-WSP-DEVMAP-ASK-EVIDENCE-WALK-INCOMPLETE-2026-11-08`: the span-path reading is not graph-confirmed.
- The A1 transplant is the v6 plan's proposal (`HANDOFF/v6-plan-proposal-2026-10-06.md`), and it fails this campaign's no-cell-drop rule by 0.0104. Whether that rule should bind the v6 decision belongs to the owner, and it was not moved here (rule 2).

## First command for the next lane

Re-score from the caches (no GPU; reproduces `result.json`):

```bash
/Users/bharath/.venvs/ml/bin/python -I AUDIT/wsp-span-head-2026-11-08/score.py --val build/wsp-span-head-2026-11-08/val --dose build/wsp-span-head-2026-11-08/dose-train2 --out build/wsp-span-head-2026-11-08/result-rescore.json
```
