# Fable ruling: J4 step 6, head trainer design (2026-11-14)

Asked by the J4 lane on the user's "Yes, ask Fable" (2026-11-14). Fable read main at `c89ade68`,
read-only; nothing was edited, built or run, and no rows, index, vector, pool, KB or held-out file
was opened. Labels: [V] read directly, [I] inferred, [U] not verified. Recorded as returned, lightly
reformatted.

**Short version.** One record-only amendment is owed, committed alone before trainer code. The
trainer is hand-written Rust in two places: maths in `qd-train`, gate and CLI in a new `qd-heads`
binary. It reuses the existing AdamW. The arm d amendment is owed before step 7, not before code.
The "cap length not exercised" label stays.

## 1. Placement and shape

**Ruling: maths in `crates/qd-train/src/posting_head/`; gate and CLI in a new crate
`crates/qd-heads` (binary `qd-heads`, subcommand `fit`; `score` arrives at step 11).** This
overrules both halves of Fable's 2026-11-13 Q4 by name:

- **CLI not in `qd-span-extract`.** Its sha is now evidence (cb35302e, B2, refusals iv and v). A
  `fit` subcommand would make every rebuild a third extraction-capable binary.
- **Door not in `qd-train`.** The gate needs `PostingCache`, `read_sources` and `read_floor` from
  `qd-span-extract`, which already depends on `qd-train`, so that would be circular. [V]

Consequences:

- **Dependencies:** `qd-heads` depends on `qd-train`, `qd-prep` and `qd-span-extract` (as a
  library), plus clap and serde_json. No third-party crate is added. It links ojas and tessl, which
  is acceptable because the trainer is Mac-only by the privacy rule.
- **Extractor source frozen:** `git diff 1cf80684 -- crates/qd-span-extract` stays empty through
  step 11. `PostingCache`, `read_sources`, `read_floor` and `IndexLine` are already `pub`. [V]
- **Index reader:** no `index.jsonl` reader exists outside tests (grep, not graph), so `qd-heads`
  writes the one reader, into `IndexLine`.
- **One `qd-prep` change:** `job_decidability::sonnet_slots` becomes `pub`. It is the existing
  Sonnet reference reader (`tier == "sonnet" && source == "teacher_store"`,
  `job_decidability.rs:73-79`). No second reader.
- **Build:** in the pin layout (ojas da2e81e, tessl 31f81446), with its own target dir. `ojas-core`
  differs between pin and live, though `adamw.rs` itself is byte-identical. [V] Keep a copy at
  `build/job-model-2026-11-09/bin/qd-heads-<sha256>` and name that sha in every head row.
- **Extraction:** 2B and step-11 extraction run from the kept B2 copy by sha, never a rebuilt
  target.

**L-BFGS:** hand-written Rust, f64, no crate. None exists in `crates/`; `rg -uu` over `crates`,
`python` and `tools` hits only three Python files. [V]

**MLP AdamW:** reuse `qd_train::adamw::adamw_entry_step`, which is ojas-train's port of
`torch.optim.AdamW` in f32, pinned against torch 2.12.1 (`ojas-train/src/lappi/adamw.rs:11-26`).
[V] Weight matrices get `weight_decay` = L2 and biases get 0. `grad_scale` is 1.0 and `lr_scale` is
1.0. A second AdamW would owe a step-parity oracle the registered list does not include.

**MLP float type:** forward and backward are generic over f32 and f64 through a private trait.
Production is f32; the f64 instantiation exists for the gradient checks.

**Serving fold: not step 6.** It lands at J6 with its caller, the reserved row, the f32 cast and a
parity row. Step 6 stores W, b, mean and std in the head file so the fold is a pure function of the
frozen file. Val and test scoring use the trained standardized form, never the folded f32 head.

**CLI flags:** `--base`, `--arm`, `--build-root`, `--ledger`, `--prereg`, `--out` only. No
per-cache path flag, and no tolerance, cap, history, batch or seed flag.

## 2. Allowlist and refusals

**Files the trainer may open, all derived from `--build-root`:**

| Path | Files |
| --- | --- |
| `features/<base>/train`, `/val`, `/floor` | `layout.json`, `report.json`, `index.jsonl`, `rows.jsonl`, `vec.f32` |
| `pool-v2/` | `report.json`, the arm's `rows.jsonl` (labels), `d1_single/rows.jsonl` keys for the control |
| `floor/` | `report.json`, `rows.jsonl` |
| `pairs/` | `report.json`, `val.jsonl` only (never `train.jsonl` or `kb_match/`) |
| repo | the prereg, `ledger/job-model-j4-2026-11-13.jsonl`, `ledger/job-model-j2-2026-11-11.jsonl` |

It never opens `cap-parity`, `cap-parity-oracle`, `supplement-oracle`, `bridge-b2/` or anything
under `heldout/`. `pairs/val.jsonl` carries no held-out marker; the test files sit in
`heldout/pairs/`. [V, names only]

**Matching a cache to its ledger row.** Exactly one row must match on all of these; zero or two
refuses:

- kind `job-model-j4-features-<base>` (real) or `job-model-j4-features-floor-<base>`, with the same
  `split` and `identity.source`;
- `report_path` equal to the cache's canonical `report.json` path;
- `report_sha256` and `layout_sha256` equal to the files on disk;
- a 64-hex `build.binary_sha256`.

A sha alone is not enough: `bridge-b2/val` is byte-identical to `val`, and only the path excludes
it.

**Refusals, all checked before any vector or label byte is read:**

- **Cap-rows fixture:** refuse any cache whose `layout.j4.report_sha256` equals the prereg's
  `amendment_2026_11_14_j4_cap_parity.rows.pins.report_json_sha256` (4d5ca6c1…). This covers
  `cap-parity/` and `bridge-b2/cap-parity/`.
- **(i)** A `source: synthetic` cache must carry the `job-model-j4-synthetic-floor` row's
  `report_sha256` (bce2efd7…), and `inputs["rows.jsonl"]` must equal that row's
  `rows_jsonl_sha256`.
- **(ii)** Roles are positional. The val role requires `split: val, source: real`; the floor role
  requires `split: train, source: synthetic`.
- **(iii)** Floor `n_postings` must equal the floor row's `rows` (4,041, not `generated_rows`
  4,140). The floor rows used across the four slots must also sum to 4,041.
- **(iv)** Collect `build.binary_sha256` over the fit's caches. One binary passes. Two pass only if
  the `job-model-j4-binary-bridge-<base>` row reads `verdict: equal` with 11 of 11 files and its
  `binaries` are exactly those two. Arm c at 0.8B (train and val on cb35302e, floor on B2) passes
  through the bridge row. No bridge row exists for 2B, so 2B must be single-binary.
- **(v)** The floor cache's binary must equal both `bridge.binaries.b2` and the floor row's
  `build.qd_span_extract_sha256`.
- **Pins:** the train layout's report and three input shas must equal
  `amendment_2026_11_13_j4_answers_and_pins.pins`. The val layout's report sha must equal the
  `job-model-j2-pairs` row's (1fefb1b4…, which matches the file on disk [V]).
- **Gate (a):** if any cache has `distinct_token_cut > 0`, or `longest_full_tokens` above the
  supplement row's `longest_selected`, require a `job-model-j4-cap-parity-<base>` row with
  `cap_parity: pass`. Otherwise refuse the whole fit, with no subset. At 0.8B it does not bind:
  3,984, 2,020 and 109 tokens, zero cuts. [V from layouts]

**rule_3 checks:**

- **Held-out markers:** every argument and derived path goes through
  `qd_prep::heldout::refuse_training_input`, which checks the given and canonical forms.
- **Splits:** `layout.j4.split` must be train or val. A layout with no `j4` block (the quarantined
  readiness caches) is refused.
- **Redaction row:** the trainer refuses to start any fit unless exactly one row of kind
  `job-model-j4-heldout-redaction` exists with `report_sha256` beginning c43f92aa. It checks the
  ledger row only; the report sits under `heldout/` and is never opened. 5a64e886 is a commit, not
  a row field.
- **Errors and logs:** source file name and line number only.

**Label join.** `index.jsonl` gives (source, line) to feature. Labels then come from:

- pool rows: `slot` and `label`, an option-name string (`vani_pool.rs:281-293` [V]) mapped to the
  fixture's option order;
- floor rows: `slot` and `class_index`, with `class` cross-checked;
- val lines: `uniform_sample == true` and `sonnet_slots(line)[slot]` present.

## 3. Arm d amendment timing

**Ruling: before step 7, not before trainer code.** Both registered texts say so: "committed before
step 7" and "before any head number, val included, is read". The trainer code and toy oracle tests
produce no real number.

One edge: the quick scipy cross-check is the first fit on real rows. It runs after the arm d
amendment is committed. The order is: this amendment, trainer and oracle tests, arm d amendment,
cross-check, step 7.

One item for the arm d amendment to settle: whether "the same val-fit temperature" means arm d's
own fit by the same procedure or a head's value.

## 4. "Cap length not exercised"

**Ruling: it stays on every 0.8B number.** The cap-parity amendment's scope ties it to "a base whose
supplement had no 4,096-token row", not to cap parity. The supplement row has
`at_4096_selected: 0`. [V] Dropping it would need an amendment.

Where it is printed, derived from ledger rows at run time and never hardcoded:

- **Ledger:** every head row carries a `caveats` object.
  - `cap_length`: "cap length not exercised (supplement at_4096_selected 0); cap parity pass, 32
    compared, job-model-j4-cap-parity-0.8b".
  - `floor`: "floor not scanned against val/test", on arms c, c_prime, c_double_prime, c_synth and
    the control.
  - `text`: "redacted-train, raw-eval".
- **Report and stdout:** a caveats column on every line that carries a number.

Other registered beside-number items the same rows must carry [V in the prereg]:

- the pool's per-slot `redaction_changed` and refused counts;
- byte-cut and token-cut counts per split and pool;
- the Target-roles header share beside floor-arm role_fit numbers;
- per-slot row counts beside c_double_prime numbers;
- val-cache parity marked [I].

## 5. Holes

**Not holes; cite, do not re-register:**

- **MLP batch:** 256 (`arms.grid`).
- **Seeds:** 0, 1, 2 (`arms.seeds`).
- **Val macro-F1:** `head_recipe.val_macro_f1`.
- **Step-7 scope:** the full grid for c, c_prime, c_double_prime, c_synth and matched_rows_control.
  That is 8 linear configs and 16 MLP configs, each at three seeds: 72 fits per slot and 1,440 per
  base. Anything less is `quick`.

**Amendment owed, committed alone before trainer code.** The oracle fixtures depend on H1 and H2.

| Hole | Value to register | Why |
| --- | --- | --- |
| H1 L-BFGS internals | Two-loop recursion; H0 = (sᵀy / yᵀy)·I from the newest pair, I on the first iteration. A pair is skipped if sᵀy ≤ ε·yᵀy. A non-descent direction clears history and uses −g. Line search is Moré–Thuente (MINPACK-2 `dcsrch`), ftol 1e-4, gtol 0.9, first trial step 1 in every search. The 20 count trial evaluations. On a line-search failure the fit returns the last accepted iterate. The stop test is max-abs of the full gradient, L2 term included, checked at the start and after each update. | A fit that stops at the cap is "used as is", so these change numbers. |
| H2 MLP generator | `qd_train::np_random::default_rng([seed])`, fresh per fit. Draw order W1, b1, W2, b2; u = (next_u64 >> 11)·2⁻⁵³; value = (2u − 1)/sqrt(fan_in) in f64, cast to f32. One permutation per epoch. Epochs count from 1. A non-finite loss marks the config `diverged`, and it cannot be selected. No seed is dropped or averaged around. | The recipe says "named in the ledger row" but fixes no draw. |
| H3 Selection unit | (arm, base, slot): each slot's head picks its own grid point. | Heads and val macro-F1 are per slot; the text never says it. |
| H4 Temperature | Minimise mean val NLL over β = 1/T in [0.05, 20] (convex in β), golden-section to 1e-8; a bound hit is flagged. Val rows whose label has no trained output are excluded and counted. | Solver and bounds are unstated. |
| H5 Head file | One safetensors file per fit (W, b, mean, std, or the MLP tensors, plus metadata). "Head sha256" is the sha256 of the file bytes. Mode 0444 under `build/.../heads/<base>/<arm>/<slot>/`. | The step-11 freeze names a head sha256. |
| H6 Ledger level | Rows carry per-slot totals, macro-F1, stop reasons, iterations, final gradients and option indices. Per-class supports, per-class F1 and class weights live in a `build/` report cited by sha. | The repo is public; class weights are class balance. |

H6 reconciles two registered texts. `head_recipe.classes` says absent options are "listed in the
ledger row"; the q1 conditions say no label or option in any ledger row. Option indices in fixture
order satisfy both. Per-class numbers at step 11 need the owner's word before they enter a
committed row.

The threshold rule (candidate thresholds, and what "highest val precision reached" sweeps) is also
unstated. It is owed before any recall number and can ride in the same amendment.

**Implementation details, no amendment:**

- **Ledger rows:** in `ledger/job-model-j4-2026-11-13.jsonl`, appended with O_APPEND and fsync.
  - `job-model-j4-head-fits-<base>`, one per (arm, slot);
  - `job-model-j4-head-selection-<base>`;
  - `job-model-j4-head-extension-<base>`, one per step as registered;
  - `job-model-j4-head-scipy-crosscheck-<base>`, with `quick: true`.
- **Fit fields:** family, L2, lr, weighting, seed, n rows (real and floor), K, stop reason,
  iterations, final max-abs gradient, converged, kept epoch, val macro-F1, n val rows, head sha256,
  generator name, trainer binary sha, code commit, caveats.
- **Control rows:** for slot s, sonnet_single rows whose `posting_key` is in the d1_single key set
  for s. The join is in memory. A `row_version_sha256` mismatch on a matched key refuses. Only
  counts are printed.
- **Summation order:** fixed chunks combined in index order, so the result is thread-independent.

## 6. Oracle plan

- **Fixtures:** `crates/qd-train/tests/fixtures/posting-head/`, in the pattern of
  `adamw-decay-sensitive/` (`manifest.json` plus `preregistration.json` carrying these tolerances).
- **Generator:** `tools/posting_head_oracle.py` with `linear` and `mlp` subcommands, run in the ml
  venv. It is Python category 1 (reference oracle).
- **Versions:** scipy 1.18.0, torch 2.12.1, numpy 2.5.0. [V]
- **Stop config:** the library takes a stop config and tests may tighten it. The CLI uses the
  registered one only.

| Item | Test | Tolerance |
| --- | --- | --- |
| (1) scipy toy | N 240, D 6, K 4, imbalanced, non-separable; L2 in {1e-2, 1e-1} × both weightings. Reference is L-BFGS-B plus Newton polish to max-abs gradient ≤ 1e-13. The fixture records that gradient and λ_min of the Hessian on the sum(b) = 0 subspace. The generator refuses to write if λ_min < 1e-2. | Tight stop (1e-10): W and mean-centred b within 1e-7; objective within 1e-12·max(1, abs(f)). Registered stop (1e-6): `converged` true, objective gap ≤ 28·1e-12/λ_min + 1e-12. |
| (2) Finite differences | Rust only, f64, central, h = 1e-6. Linear loss with L2 and both weightings; MLP loss in its f64 instantiation. Every hidden pre-activation is asserted at least 1e-3 from zero. | abs difference ≤ 1e-7·max(1, abs(g)) per parameter. |
| (3) Closed forms | One all-zero feature column, which also exercises the std floor. Class counts 50, 30, 15, 5. | abs(p_c − n_c/N) ≤ 1e-6 unweighted; abs(p_c − 1/K) ≤ 1e-6 inverse-frequency. W is exactly 0. |
| (4) Determinism | Seeds 0, 1, 2 and thread counts 1 and 4 give identical tensor bytes. A cap of 3 gives `converged: false`, stop reason `iteration_cap`, iterations 3. A forced line-search failure returns the last accepted iterate. | Exact. |
| (5) MLP vs torch | Fixture holds X (32 × 8), y, a fixed init (hidden 16), and torch's loss and gradients in f64 and f32, both weightings. | f64: 1e-12·max(1, max abs g). f32: 1e-5 of each tensor's max. |
| (5b) Added | Five AdamW steps on fixed batches, L2 1e-1, non-zero biases, against `torch.optim.AdamW` with decay on weights only. | 1e-5 of each tensor's max. |

- **Why the tolerances hold.** In (1), the bias is unpenalised, so b is free up to a constant shift
  and the full Hessian is singular along it; that is why b is centred and λ_min is taken on the
  subspace. λ_min is a local quantity at the optimum, so the tight-stop comparison is the sharp
  one. In (3), the bias gradient equals p_c minus the target, so 1e-6 follows from the stop rule
  exactly.
- **Why (5b) is added.** The registered five items leave the weights-only decay wiring unchecked.

**Quick real-feature cross-check:** arm c, role_fit, L2 1e-2, no class weights, train plus floor,
never val.

- **Export:** `qd-heads` writes the standardized matrix, label indices and its W and b to a 0444
  directory under `build/`, through the same gate.
- **Python side:** the script reads only that export. It recomputes the objective at Rust's W and
  b, and runs scipy from zero.
- **Recompute expectation:** agreement to 1e-10 relative. A miss is an implementation bug to fix
  before step 7.
- **Optimum gap:** reported only.
- **Ledger:** written `quick`; it enters no decision.

## Not verified, and what Fable ran

- **DevMap:** the MCP server refused calls (GAP-J4-DEVMAP-MCP-BINARY-REPLACED-2026-11-14); the CLI
  answered `search` and `skeleton`. Everything else is `sed` and `grep` reads, not
  graph-confirmed. No `impact` or `neighbors` call was made.
- **GitPulse:** one live session (the launching one). The collisions facet is `ok:false` and
  truncated (one stale scratchpad worktree), and the ledger facet is stale. "No contention" is
  unverified.
- **[U]:**
  - whether `qd-export`'s safetensors writer handles F64 (only the reader's dtype was seen); if
    not, H5 needs a writer change;
  - whether `PostingCache::open` accepts a j4 cache end to end (read to line 100, not run);
  - whether ojas-train's AdamW oracle test passes at da2e81e;
  - that no doc or code path lets `read_sources(Split::Val, …)` touch anything but `report.json`
    and `val.jsonl` (read, not run).
- **Fable's slips:** two heredocs and one `git -C`; directory listings under `build/`, including
  `heldout/` (names and sizes only, no contents, by a read-only agent, not a training process); a
  `shasum` of `pairs/report.json`; a read of `features/0.8b/train/report.json` (counts and shas);
  reads in both ojas checkouts.

## Corrections (2026-11-14, appended; the sections above are left as ruled)

- **Section 6, item (1), λ floor.** "The generator refuses to write if λ_min < 1e-2" could not
  pass at L2 = 1e-2. A shared shift of every class row of W is softmax-invariant and lies in the
  sum(b) = 0 subspace, so λ_min ≤ L2 for any data. Restated as λ_min < 1e-2·(1 − 1e-9) by
  `amendment_2026_11_14_j4_oracle_lambda_floor` (2f074610), before any fixture was written.
- **Section 6, item (1), tight stop: claim withdrawn.** The claim that a correct implementation
  provably meets 1e-7 at the 1e-10 stop is withdrawn. The 1e-10 stop is not reached in f64 on
  the toy: the line search fails between 6e-10 and 1.7e-9, and scipy's own DCSRCH stalls in two
  of four cases. The registered tolerances were met as observed and stay unchanged.
  `amendment_2026_11_14_j4_oracle_tight_stop` (86ff75ef) records this, adds three
  algorithm-derived assertions, and labels the lane's 1e-8 guard post hoc. Results were read
  before that amendment was written.
