# HANDOFF wC: writers for W2a's and W3b's new refusals (ft-2257e042, 2026-11-08)

Branch `lane/ft-2257e042-1108` (from main 09bab9f). Not merged; no pin bumped; no launchd install.

## Status of verification: READ THIS FIRST

The verification batch (`build/wc-batch.sh`, one job, submitted as `wC-batch`) was **queued behind
other repos' heavy jobs and had not run when this file was written**. Until
`build/wc-batch/summary.txt` exists and its rows are copied below, nothing in this lane is green:
every claim below is "written", not "run". The first attempt (`wc-red`, 3600 s wait) exited without
running ("no cargo slot free"), which is why the batched job was resubmitted with an 8 h wait.

## What was measured (ledger rows)

None. This lane writes no ledger row (rule 8 does not apply; no run was made).

## What changed (commits on the branch)

- `20fe813` writers and tests; `785ecbd` gap records. This file is committed after them.

### AC1 adapter_visibility writers
- `python/qd_data/manifest.py`: `Manifest.adapter_visibility` (default `"public"`), written as
  `adapter_visibility` in `to_json`, validated by `qd_data.licences.parse_visibility` (one owner of
  the spellings), read back (absent or null reads as public), outside `hashed_body` so no
  `data_snapshot_hash` moves. `build_manifests(adapter_visibility="public")`: `private` only when
  passed.
- `tools/real_tokenizer_pipeline.py`: `--adapter-visibility public|private` (default public), passed to
  both `build_manifests` calls; recorded in the recipe only when not the default so public builds keep
  their recipe_hash.
- `crates/qd-export`: `ExportRequest.adapter_visibility: AdapterVisibility` (required field, no
  Default), `--adapter-visibility public|private` (default public), recorded as the release
  manifest's top-level `adapter_visibility`. The train manifest's own field is parsed (absent/null =
  public, other values refused as `TrainManifest`). `--adapter-visibility private` over a train
  manifest that does not say private is refused: the reader needs both to say private, so the record
  would claim a protection the check does not give. `verify_release_train_manifest` signature untouched.
- Callers enumerated (DevMap unavailable for this; `rg -uu`): `build_manifests` in
  `tools/real_tokenizer_pipeline.py` (2 sites, now plumbed), `tools/qd_train_oracle_shards.py` (fixture
  generator: no basis, records public), tests; `Manifest.write` sites unchanged. `ExportRequest` literals:
  `qd-export/src/main.rs`, `qd-export/tests/common/mod.rs`, `qd-export/tests/roundtrip.rs`, and one
  outside my ownership, `crates/qd-metal/tests/common/mod.rs` (a one-line `Public` addition, needed to
  compile; flagged for review). The vendored copy `crates/qd-train/tests/fixtures/shards-tiny-v64/qd_data/`
  is a fixture and was not touched. The ensemble manifest (`export_ensemble`) records no train manifest and
  no visibility; not changed.
- Tests: `python/tests/test_adapter_visibility_writer.py` (writer, default public, unknown refused, old
  manifests read public, hash unmoved, and three end-to-end cases against the real `qd-release-check`:
  private over BY-SA passes gate 4, public fails, release manifest silent = public fails);
  `crates/qd-export/tests/adapter_visibility.rs` and `adapter_visibility_cli.rs` (the CLI file fails at
  runtime against the old code; the library file fails to compile against it, which is its red).

### AC2 measurement half
Release on disk: `/Users/bharath/qd-campaign/preview-2026-10-05/release-lappi-v0.1-preview/` (the
other `release_manifest.json` files found: `lappi-bench-2026-10-03/p4-v4-avg-masters-v1`,
`preview-2026-10-05/trial-export-cal`, `trial-export-nocal`). The batch step `40-release-check-v01-preview`
runs `qd-release-check check` against it read-only with an empty replay-results file; its exact output and
exit code belong here once it has run: **NOT RUN as of this writing.** From the code, it cannot pass
gate 4: the preview was exported before the field and before `train_manifest.path`/`.sha256` existed.
Owner question: mark the preview private or not (see GAP-WC-EXISTING-RELEASES-STILL-FAIL-GATE-4-UNTIL-REBUILT-PRIVATE-2026-11-08).

### AC3 `--run-target`
- `Makefile`: `RUN_TARGET ?=` (no default); `TRAIN_DATA_CMD` passes `--run-target "<value>"` only when set,
  so an unstated target leaves the flag off and `qd-train-data` refuses vani-agreed rows; `mac` admits,
  `cloud` refuses, anything else is a usage error. No run declared its target anywhere before.
- Test: `python/tests/test_preflight_run_target.py` expands the real `TRAIN_DATA_CMD` with make and runs it
  against the built `qd-train-data` through a stand-in `cargo`.

### AC4 MAC_HEAVY_TRAINING=1: classification of every launcher
| launcher | runs | marked |
| --- | --- | --- |
| `tools/span_refit_b.sh` fit-c, fit-e | `span_refit_fit.py` LBFGS head fit | yes (`train_step`) |
| `tools/span_refit_b.sh` extract-avg-val, extract-avg-train, extract-seed1-val, gate | tower forward / scoring | no (a caller's exported marker still reaches them) |
| `tools/stress_runner.sh` | stress suite cargo tests | no |
| `tools/launch_*.sh` (9) | `rung0_real_run.py --device cuda` on the GH200 box under `require_driver.sh`; never invoke mac_heavy | n/a, nothing to mark |
| `campaign/post-f-queue/*.sh` | GH200 box waiters; no mac_heavy reference | n/a |
| `campaign/post-f-queue/v5_prelude_mac.py` | documents a mac_heavy call; stops before any tower loads (plan check) | not training |

`--print` mode shows each marked step on a `TRAINING <label> MAC_HEAVY_TRAINING=1` line before its
unchanged `STEP` line (the existing launcher tests pin the STEP lines, and are not mine).
Tests: `python/tests/test_training_launchers_marker.py`: a registry test (a new launcher invoking mac_heavy
must be classified), the GH200 and queue scripts never reach mac_heavy, the env each job receives under the
real `mac_heavy.sh`, and an end-to-end exit 77 (stub daemon socket answering) and 78 (undeterminable) for the
fit step. Open question for the owner: should the extraction steps be marked too
(GAP-WC-SPAN-REFIT-EXTRACTION-STEPS-NOT-MARKED-TRAINING-2026-11-08).

### Scope addition: `--ft-ledger` / `--train-manifest` wiring for wB's `train_manifest_file` check
- Spellings read from lane wB's branch (`wB-heldout` HEAD 63fd9d5 at my last read, `qd-release-check.rs`,
  committed): `check ... [--ft-ledger LEDGER.jsonl] [--train-manifest FILE]`, both `Option<PathBuf>`.
- `Makefile`: `FT_LEDGER ?=` (required, no default) and `TRAIN_MANIFEST ?=` (optional override). `RELEASE_CHECK_CMD`
  guards FT_LEDGER with the `need` macro (unset: `NotRun: ... FT_LEDGER is not set`, exit 3, cargo never run), passes
  `--ft-ledger "$(FT_LEDGER)"` always and `--train-manifest "$(TRAIN_MANIFEST)"` only when TRAIN_MANIFEST is set
  (the release records the path; wB's flag is an override); `RELEASE_REPLAY_CMD` exports both.
  `tools/release_replay.sh`: `need FT_LEDGER`; `--train-manifest` passed only when the env var is non-empty.
- wB's missing-ledger behaviour: at 63fd9d5 its check FAILS without `--ft-ledger` (no not-run branch); the
  coordinator reports wB is converting it to tri-state (NotRun inside the binary too). I re-read wB's branch
  before writing this and it had no newer commit; re-read it before merging. The NotRun here is this wiring's own,
  raised before `check` runs, and is correct under either.
- Tests: `python/tests/test_release_check_flags_wiring.py` (make expands the real `RELEASE_CHECK_CMD`, run with a
  stand-in cargo that records argv; and the script end to end behind a logging wrapper), covering: FT_LEDGER unset
  -> NotRun and nothing runs; FT_LEDGER set -> passed verbatim; TRAIN_MANIFEST unset -> flag left off and the check
  runs; TRAIN_MANIFEST set -> passed verbatim. To keep the existing flow tests valid on a binary without wB's flags,
  `test_release_replay_flow.py::_run` supplies FT_LEDGER and TRAIN_MANIFEST and runs `qd-release-check` through
  `_check_wrapper`, which logs argv and strips those two flags. With wB's binary the flow tests therefore still do
  not exercise `train_manifest_file`; that needs a fixture with a real hash-chained ft ledger. Not built.
- **Merge order: wB then wC.** This branch passes flags only wB's binary accepts: on a binary without them clap
  refuses (exit 2), which is why the flow tests strip them.

### Adversarial-review follow-ups
- `tools/release_replay.sh`: a whitespace-only value now reads as unset for every `need` (new `blank`
  helper), and a whitespace-only TRAIN_MANIFEST leaves `--train-manifest` off, as the Makefile's `$(strip)`
  already did. Test (fails before, run as batch step 16 against the tree at 1d72b62):
  `test_release_replay_reads_a_whitespace_only_required_value_as_unset` and the TRAIN_MANIFEST case.
- Make-to-shell quote injection in recipe variables is a pre-existing class, NOT fixed here:
  GAP-WC-MAKE-TO-SHELL-QUOTE-INJECTION-IN-RECIPE-VARIABLES-2026-11-08 (carried to ft-33e1b940).
- Gate 4 reads the train manifest at the path the release records, not wB's `--train-manifest` override, so
  TRAIN_MANIFEST steers the `train_manifest_file` check only: GAP-WC-GATE-4-IGNORES-THE-TRAIN-MANIFEST-OVERRIDE-2026-11-08
  (qd-preflight is wB's; wave 2).
- Definition of "the run's declared target" (AC3): `qd-train-data` reads the target from `--run-target`
  (the Makefile's `RUN_TARGET`) AND from a `run_target` field inside the train manifest
  (`train_data.rs::tier_mac_only`; either saying `cloud` is cloud, `mac` from either admits). "An unset RUN_TARGET
  refuses vani-agreed rows" therefore holds for manifests that declare no `run_target`; the Python writer never
  writes one, so every manifest it produces is in that case.

### Deferred, with reasons
- AC5 ledger row (daemon + LoRA-2B step, pressure sampled): needs a LoRA provider (ft-d066187f,
  ft-57fc7484 b5) and a quiet host.
- AC6 (build `qd-metal-serve`, launchd render/install/health): owner-approved install.
- AC2's decision (preview private or not): owner.
(GAP-WC-BUDGET-ROW-AND-LAUNCHD-INSTALL-DEFERRED-2026-11-08)

## Does any batch step reach ojas? (Fable's verification ruling on qd-train-metal)
No step builds `qd-train-metal` or `--workspace`; the batch builds `-p qd-preflight --bins`, `-p qd-export`
(tests, fmt, clippy) and `qd-metal --no-run`, so nothing was repointed and `build/wc-batch.sh` is unchanged.
Evidence: `cargo tree --manifest-path Cargo.toml -p <crate> --offline -e normal,dev,build` (Cargo.lock restored
after it): `qd-preflight` has no `ojas*` and no `qd-train-metal` in its closure; `qd-export` and `qd-metal` reach
only `ojas-core` and `ojas-io` (through the dev-dependency `tessl`, at `.claude/worktrees/ojas/`), never
`ojas-qwen35` or `qd-train-metal`. Residual, unverified: `ojas-core`/`ojas-io` at the live ojas checkout are
compiled by the `qd-export` and `qd-metal` steps; if they fail to build there, that step's log will say so and it is
reported as such, not as a pass or a skip.

## What is open (gap ids)
GAP-WC-EXISTING-RELEASES-STILL-FAIL-GATE-4-UNTIL-REBUILT-PRIVATE-2026-11-08,
GAP-WC-SPAN-REFIT-EXTRACTION-STEPS-NOT-MARKED-TRAINING-2026-11-08,
GAP-WC-NO-END-TO-END-FROM-QD-EXPORT-TO-QD-RELEASE-CHECK-2026-11-08,
GAP-WC-BUDGET-ROW-AND-LAUNCHD-INSTALL-DEFERRED-2026-11-08;
still open from the card: GAP-W3B-NO-MEASURED-BUDGET-FOR-DAEMON-PLUS-TRAINING-2026-10-21,
GAP-W3B-NO-V2-RELEASE-AND-NO-RELEASE-BINARY-2026-10-21.
DevMap was not consulted for caller lists (the index is degraded and the lane started from `rg -uu`);
`rg -uu` over `crates tools python` is the evidence, not graph-confirmed.

## Security impact
No change widens what a release or a training job may do. `private` is only ever an explicit caller
statement; an unstated visibility records `public`; qd-export refuses a `private` record the reader
would not honour; an unstated `RUN_TARGET` is refused by the binary for vani-agreed rows; the training
marker only adds a refusal (exit 77/78) and never removes one.

## First command for the next lane
```
cat build/wc-batch/summary.txt && tail -n 40 build/wc-batch/20-green-rust-qd-export.log
```
(if absent, the batch has not run: `MAC_HEAVY_MAX_LOAD=48 MAC_HEAVY_MAX_WAIT_S=28800 bash tools/mac_heavy.sh wC-batch bash build/wc-batch.sh`).
