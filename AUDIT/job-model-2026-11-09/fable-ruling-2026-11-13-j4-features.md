# Fable ruling: J4 features, heads and order of work (2026-11-13)

Recorded as returned by the Fable advisor lane (read-only, model fable, run as a code-reader
subagent). Asked by the session "Lappi V2 job model training plan" [08873c] on 2026-11-13, after
the owner said "Accept, start J4" and while the held-out redaction count (`qd-prep
job-heldout-redaction`, commit 7339f6c2) waited for the heavy-job lock. Fable opened nothing
under `build/`. DevMap answered `binary_replaced`, so every code claim is a direct read or grep,
not graph-confirmed (recorded as GAP-DEVMAP-MCP-BINARY-REPLACED-J4-RULING-2026-11-13).

The six questions put to Fable: Q1 truncation at 4,096 vs `posting_arm.rs`'s refusal; Q2 the
render for each slot; Q3 cache layout under rule 3; Q4 the head trainer, its home and its oracle;
Q5 which rows each arm reads; Q6 the order of work.

Labels: [V] read directly, [I] inferred, [U] not verified. `P:n` is line n of
`campaign/job-model-preregistered.json` at the time of the ruling.

---

**Short version.** The plan is mostly sound, but three things in it are wrong or missing, and four
record-only amendment items are owed before features or head fits.

- **Arm c is not "agreed rows" alone.** It is agreed rows plus the synthetic floor, and no sign
  was found that the floor has been built.
- **The refusal in `posting_arm.rs` loses to the prereg.** Cut rows are truncated and counted, not
  dropped.
- **The proposed order omits several owed steps.** Pin verification, two open readiness gaps, the
  floor pool, and arm a, the comparators and the ceiling are all missing.

## Q1 Truncation

**Ruling:** follow the prereg. Keep the first 4,096 tokens of the render, take the feature at the
last kept token, and count cut rows per split and per pool. The feature path must not use
`keep_token_length` as a row filter.

**Reason:** dropping over-cap rows would shrink the metric sets that the comparators and the
Sonnet reference are scored on, which rule 2 forbids.

- The prereg says truncation with a per-split count (P:91) and "all postings in the pool" (P:90). [V]
- The refusal is a code comment from the readiness lane (`posting_arm.rs:5-6,21-22`), not a
  registered rule. [V]
- The prereg does not say which tokens are kept. Head-first matches the fixture's own cut
  (`synth_career.rs:199-203`, fixture line 12). [V]
- `render_posting` drops render's byte-cut flag (`posting_arm.rs:39`). Count rows cut at 24,576
  bytes separately. [V]

**Readiness for cut rows:** valid. A cut row is a 4,096-token input, inside the compared range of
1..=4,096 (`posting_forward.rs:101`). [I] Whether the 500 compared rows included any near the cap
is [U], because the caches are not located (`gaps.jsonl:2107`). The owed 2B row should report how
many compared rows sit at exactly 4,096; if zero, say "cap length not exercised".

**Amendment:** yes, record-only, before any feature. State head-first, last kept token, and the
two counts.

## Q2 Render

**Ruling:** the empty summary is right for all four slots on real rows. Two adjacent cases are
unstated and need an amendment.

**Reason:** the owner's target summary is baked into the role_fit head through its labels and
enforced by the prompt-hash binding, not carried in the text.

- Evidence: P:50, P:81, P:122; `fable-ruling-2026-11-10.md:46`; `choice_head.rs:74-81`;
  `posting_arm.rs:38-40`. [V]
- The pool row's `context` is the redacted description only (`vani_pool.rs:296`), and title and
  location are separate fields (`job_pool.rs:307-308`). So
  `render_posting(row.title, row.location, row.context)` is correct. [V]
- Val and test use the line's own `description`, which is the row version
  (`job_pairs.rs:1673-1677`, P:159). [V]
- Do not reuse `read_postings`: it keeps the snapshot's last text per key
  (`posting_arm.rs:129-131`), which can be a different version. [V]

**Synthetic rows:** their context already carries a `Target roles:` header on many rows, and
role_fit labels are drawn under varying profiles (`synth_career.rs:20-28,1346-1353`). [V] Compute
features on the generator's context byte for byte. Stripping the header would make role_fit labels
false by construction. Record the header share beside every c and c_synth role_fit number.

**Arm d:** "the current Lappi read" (P:85) does not say whether role_fit gets the summary header.
A strongest baseline should see what Vani sends. State it before arm d runs. Whether the summary
text can be recovered to match hash `b0c029e6` is [U].

**Amendment:** none for real rows. Yes for the synthetic render (before any synthetic feature) and
the arm d context (before arm d).

## Q3 Cache layout and rule 3

**Ruling:** the layout is acceptable and separate invocations are required. The path check alone
is not sufficient; add the items below.

**Reason:** the door is path-only for a feature cache, so a copied cache with no marker would pass
it.

- The `heldout` segment is refused by the trainer's marker layer (`held_out.rs:983-1006`), and
  train and val are the trainable splits (`held_out.rs:71`). [V]
- **Content marker:** `layout.json` records split, source file sha256, pool pins, weights,
  tokenizer and ojas sha, and cut counts. The trainer refuses any split other than train or val.
  This also refuses the quarantined readiness caches of P:22, which carry no split.
- **Train-side inputs:** pass them through `refuse_training_input` (`qd-prep/src/heldout.rs:436`);
  held-out outputs through `check_held_out_path` (`:47`). [V]
- **Scorer:** refuses unless the arm's frozen-config ledger row exists and the head sha matches,
  and it reads test once (P:55).
- **Redaction row:** the trainer prints no head number, val included, until the held-out
  redaction row exists (P:289, P:292).
- **Key leaks:** existing error strings print posting ids (`posting_arm.rs:217-224,253-259`). That
  breaks P:272, so use a row index. [V]
- **What to extract:** only test rows that enter a metric, meaning uniform-sample keys with a
  Sonnet reading (P:57). Skip `heldout_owner` entirely; no J4 metric uses it (P:56).

**Amendment:** none.

## Q4 Head trainer

**Ruling:** put the maths and the door in `qd-train` (a new `posting_head.rs`) and the `fit` and
`score` subcommands in `qd-span-extract`. A Python oracle on a toy is acceptable.

**Reason:** `qd-train` owns the rule-3 door and builds on any host; `qd-span-extract` already
depends on it.

- Dependencies: `qd-train/Cargo.toml:10-13`, `qd-span-extract/Cargo.toml:27-30`. [V]
- No L-BFGS exists in `crates/` (grep). `linfit.rs` is Adam on sparse rows (`linfit.rs:1-6`), so
  it is not reusable for the fit. [V]
- numpy, scipy and sklearn are present in the venv (file check only; not imported). [V]

**Oracle accepted:**
1. A committed fixture from a scipy script on a small non-separable toy with L2 above zero, so the
   optimum is unique. Compare the optimum and objective value, not iterates. Write the objective
   out explicitly; do not rely on sklearn's conventions.
2. A central finite-difference gradient check in Rust for the linear and MLP losses, class weights
   included.
3. A closed-form case: an intercept-only fit gives class frequencies, and uniform under
   inverse-frequency weights.
4. Bit-identical linear fits across seeds (P:89), and a `converged` flag when the 1,000-iteration
   cap stops the fit.
5. MLP gradient parity against torch at a fixed init.

Toy parity does not show the solver reaches the optimum at real width. One `quick` cross-check of
the final objective on train features only is worth doing.

**Unstated recipe choices** (each is a knob, per `fable-ruling-2026-11-11-j1.md:46`):
- objective scaling, and whether the bias is penalised
- what the 1e-6 tolerance measures
- L-BFGS history and line search
- the inverse-frequency formula, and classes absent from train
- which rows give the standardization statistics, and the std floor
- MLP activation and init, and whether L2 is decoupled decay
- tie-breaks, and which classes enter val macro-F1

`ChoiceHead` is linear and reads the raw vector (`choice_head.rs:86-109`), so standardization must
be folded into W and b. An MLP winner has no serving format yet. [V]

**Amendment:** yes, record-only, before any head fit.

## Q5 Train rows per arm

**Ruling:**

| Arm | Reads | Rows (ledger pool-v2) |
| --- | --- | --- |
| c | `agreed` plus the synthetic floor | 8,036 real |
| c′ | `sonnet_single` plus the floor | 9,308 (4 × 2,327) |
| c″ | `d1_single` plus the floor | 17,584 (4 × 4,396) |
| c_synth | the floor only | not built |
| matched_rows_control | c′ refit on keys with a d1-single row, per slot | — |

**Reason:** P:76 says arm c trains on agreed rows plus the floor, and "as c" (P:82-83) should
change only the real-label source.

- Row counts are from `ledger/job-model-j3-2026-11-12.jsonl` row 3. [V]
- **Floor not built:** no ledger row, crate code or gap names seed 20261111. [V by grep; `build/`
  not opened]. It needs the stop rule of P:76 and a ledger row before any c or c_synth fit.
- **c′ and c″ including the floor** is Fable's reading; the prereg is silent, so it goes in the
  amendment. Otherwise the label-source report (P:112) confounds source with floor.
- **c″ is unblocked.** `gaps.jsonl:2195` resolves it: the selection is posting-level in all four
  slots. [V for the record; commit 74762fa4 itself not inspected, U]. The reconciliation is not in
  the prereg, so record it there. Per-slot counts stay beside every c″ number (P:290).
- q2 is yes (P:275-277). The matched-rows control (P:240) was omitted from the question.

**Amendment:** yes, record-only, before any head fit.

## Q6 Order

**Ruling:** nothing in the proposed sequence violates a registered order, but it is incomplete
and arm e is not J4.

**Reason:** P:292 and P:22 fix steps that come before features, and several are still open.

Required order:
1. Commit the amendment items alone (Q1, Q2, Q4, Q5); one section is fine.
2. Verify the five pins (P:287, P:292 step 2).
3. Close `gaps.jsonl:2107`: record the readiness row-id list's sha and per-split counts, owed
   "before J4" (P:22). [V open]
4. Write the 0.8B readiness ledger row (`gaps.jsonl:2113`, P:140). [V open]
5. Write the split-aware extraction (`gaps.jsonl:2106`), then 0.8B train and val features.
6. Build the synthetic floor, its ledger row and its features.
7. Head trainer with oracle tests.
8. Confirm the redaction row exists, then 0.8B heads on val.
9. 2B readiness on train and val rows using pool text (P:140, P:241), then 2B features and heads.
10. Arm a floors, the d1 and Haiku comparators, the ceiling, and arm d with the val-fit
    temperature.
11. Record arm b and `encoder_signal` as `not_run` (P:80).
12. Freeze every arm's config in ledger rows, then extract and score test once.

Recommended: one scoring pass after all configs at both bases are frozen. The prereg only requires
per-arm freezing (P:55), so this is advice, not a gate.

Arm e is J5 (`docs/lappi-v2-job-plan-2026-11-09.md:145`). It needs the refuter verdict, and no
promotable Mac LoRA trainer exists (same file, `:155`).

**Amendment:** none.

## Review of the amendment draft (same day)

The lead drafted `amendment_2026_11_13_j4_features_and_heads` filling every Q4 knob and sent it
back. Fable's verdict: "do not commit as is". None of the nine checked choices (objective
normalisation and unpenalised bias, absent options, inverse-frequency N/(K·n_c), standardization
over real plus floor rows, the L-BFGS stop, the MLP recipe, val macro-F1 support, tie order, the
floor in c′, c″ and the matched-rows control) moves a committed value, threshold, grid value or
bar. But one sentence was false (the reason said no agreement had been read; the J4 amendment
records that train agreement was), three knobs were open (MLP schedule, RNG and seed collapse;
line-search bounds and what a non-converged fit does; what a grid-edge step is) and six passages
read two ways. Twelve exact edits were given. All were applied, and the result was committed
alone as 910733f8.

Fable's one check owed before any fit: the floor's ledger row must show every fixture option of
every slot with rows. An option the generator has no template for leaves the absent-option rule
live for that cell in every arm.

## Readiness supplement (same day, after order steps 2 and 3)

The lead reported:
- **Pins:** all five match.
- **Regenerated rows:** the 0.8B ready check's 500 rows were regenerated (ledger
  `job-model-j4-ready-0.8b`, code 4572c84d). They split as train 58, val 2, held-out 439 and
  excluded 1. The longest is 2,681 tokens and none is at 4,096.

It then asked whether a 0.8B readiness supplement is owed.

**Ruling:** a 0.8B supplement is owed before any 0.8B head is fit, not before extraction. The
ratified row stands and is not re-judged; it just does not cover what J4 now reads.

**Reason:** the ratified row compared at most 2,681 tokens through `posting_forward::run` on
snapshot text. J4 features come from a new extraction path (pool reader, truncation) at lengths
up to 4,096. A pass on the old path and shorter rows must not be reported as a pass on the new one.

**Amendment:** yes, record-only, committed alone before any 0.8B feature is computed. It adds a
gate under the same bound and moves nothing. It was committed as
`amendment_2026_11_13_j4_ready_supplement` (92549d8f), with Fable's text and the bound's file
named. It covers five things:
- **The draw:** train pool postings, deduped by rendered-text sha256 and sorted by it. Every
  posting over 2,681 tokens is taken (stride down to 250 if more), then an even stride over the
  rest to at least 500.
- **The vectors compared:** the J4 train extraction's own output.
- **The judge:** `ready.rs`, unchanged.
- **The report:** counts only.
- **The gate:** on fail, no head of that base is fit, its features are discarded and nothing is
  moved.

The same row at 2B is the owed 2B readiness row. This draw closes ROWS-NOT-SPLIT-RESTRICTED for
the J4 path. One optional check is allowed outside the gate: a single non-posting text of exactly
4,096 tokens, marked `quick`. Fable took the lead's counts as reported, without verifying them.

## Not verified by Fable

- `held_out.rs` from line 1348 on, and `job_heldout_redaction.rs`.
- Anything in ojas, including whether its AdamW can be reused.
- The contents of commit 74762fa4.
- Venv package versions.
