# HANDOFF wC: writers for W2a's and W3b's new refusals (ft-2257e042, 2026-11-08)

Branch `lane/ft-2257e042-1108` (from main 09bab9f). Not merged; no pin bumped; no launchd install.

## Status of verification (batch `wC-batch` ran, 2026-11-08 23:09Z-23:17Z; logs in AUDIT/wc-writers-2026-11-08/)

One batched job (`build/wc-batch.sh`, ticket 31, waited 9520 s) ran every step; per-step exits in
`AUDIT/wc-writers-2026-11-08/summary.txt`. Real results:

| step | result |
| --- | --- |
| 00 build qd-preflight bins | exit 0 |
| 10 baseline pytest (11 files, unmodified tree = git archive of 09bab9f) | 248 passed, 5 skipped, 2 failed: `test_gaps_ledger::test_every_gap_id_cited_in_a_tracked_file_exists_in_the_ledger` and `test_lint_gate::test_ruff_is_installed_not_merely_declared` (no .venv in the archive: environment, not code) |
| 11 fails-before, python, 3 new files vs unmodified tree | 24 failed, 6 passed (the 6 are classification/registry tests that describe the existing launchers). Reasons seen: `TypeError: build_manifests() got an unexpected keyword argument 'adapter_visibility'`; span_refit_b exit 0 where 77/78 expected |
| 15 fails-before, release-check wiring vs unmodified Makefile/script | 25 failed, 1 passed |
| 16 fails-before, whitespace-only `need`, vs the tree at 1d72b62 | 19 failed (a blank value passes `need` and the flow runs on to a later step) |
| 12/13/14 Rust baseline and fails-before | **NOT RUN**: the scratchpad copy cannot resolve `../../../tessl`; exit 101, nothing compiled (GAP-WC-RUST-FAILS-BEFORE-NOT-RUN-PRISTINE-PATH-DEPS-2026-11-08). The CLI test file would fail at runtime on old code and the lib test file at compile time; that is argued, not run |
| 20 green `cargo test -p qd-export` | exit 0; new `adapter_visibility` 5 passed, `adapter_visibility_cli` 4 passed, every other qd-export suite ok |
| 21 `cargo test -p qd-metal --no-run` | exit 0 (the one-line edit to qd-metal's test helper compiles) |
| 22 `cargo fmt -p qd-export --check` | exit 1: diffs in my `main.rs` and the two new test files (fixed afterwards with rustfmt, not re-run), and in `calibration_gate.rs`/`ensemble.rs`, which are not mine and untouched |
| 23 clippy `-D warnings` | exit 101: one error in my code (`needless_borrows_for_generic_args` at export.rs:994), fixed afterwards, not re-run |
| 30 green pytest (22 files) | 364 passed, 2 skipped, 2 failed: my `test_both_set_are_passed_to_check_verbatim` (its stub logged `$*`, so a value with a space was split; fixed to log one argument per line, not re-run) and `test_the_repository_has_no_ruff_findings` (308 findings in the unmodified tree, e.g. `tools/span_refit_score.py`; mine, 4 E501, fixed, not re-run) |
| 31 ruff on my files | 4 E501, fixed, not re-run |
| 40 `qd-release-check check` on the v0.1 preview | see AC2 |
| 90 `dev verify` | **NOT RUN**: exit 1, `{"error": "DevCouncil state is unavailable in this directory.", "ok": false}` (GAP-WC-DEV-VERIFY-NOT-RUN-2026-11-08) |

### Second batch (`wC-batch2`, ticket 46, waited 3360 s, ran 2026-11-09 00:16Z-00:22Z; logs in AUDIT/.../wc-batch2/)
| step | result |
| --- | --- |
| 12 Rust baseline, unmodified qd-export (7 suites) | exit 0, all ok (scratch symlinks fixed the manifest load) |
| 13 fails-before, `adapter_visibility_cli` vs unmodified qd-export | exit 101: 4 failed at runtime (`error: unexpected argument '--adapter-visibility' found`) |
| 14 fails-before, `adapter_visibility` vs unmodified qd-export | exit 101: does not compile (`unresolved import qd_export::AdapterVisibility`, no field `adapter_visibility` on `ExportRequest`) |
| 20 green `cargo test -p qd-export` | exit 0 (5 + 4 new tests passed again) |
| 22 rustfmt on my Rust files | exit 0 |
| 23 clippy `-p qd-export --all-targets -D warnings` | **NOT RUN for qd-export**: exit 101 on `qd-train` (lib), `collapsible_if` in a crate this lane does not touch, so qd-export was never linted. Needs `--no-deps`; not re-run |
| 31 ruff on my Python files | exit 0 ("All checks passed") |
| 30 pytest (6 test files + test_gaps_ledger + test_lint_gate) | 92 passed, 3 failed: (a) `test_only_the_fit_steps_receive_the_marker` and (b) `test_no_extraction_or_gate_step_is_marked_under_redo` got exit 76 from the nested `mac_heavy.sh` instead of 0/66: 76 is its busy-machine/cargo-slot exit and the host was loaded by other lanes (inferred from the exit code; both passed in batch 1). Fixed by pointing the tests at an absent cargo-slots dir (hermetic); **not re-run**. (c) `test_the_repository_has_no_ruff_findings`, see below |
| 34 two reds on a REAL main checkout (HEAD 61549f6, dirty: gaps.jsonl, tools/span_refit_extract.py, two untracked files, so not a clean main) | `test_every_gap_id_cited_in_a_tracked_file_exists_in_the_ledger` FAILS on main too (`GAP-WSP-MPS-FOOTPRINT-CREEP cited in tools/span_refit_extract.py`, a dirty file another session holds): attributed to main, not this lane. `test_the_repository_has_no_ruff_findings` and `test_ruff_is_installed_not_merely_declared` PASS on main |

The ruff-findings test fails on this branch's worktree and passed on main, with an identical `pyproject.toml` (cmp). Cause
(read from the failure, not guessed): the findings are printed as `.claude/worktrees/wC-writers/tools/span_refit_score.py`,
i.e. relative to the main checkout as cwd, so the `per-file-ignores` globs (`tools/span_refit_score.py`) do not match; I
confirmed `ruff check tools/span_refit_score.py` is clean from main and has 12 findings from the worktree. A location
artifact of running the suite from a `.claude/worktrees/` tree, not a finding about this lane's files (step 31 is clean).

Sibling drift: no step failed inside `ojas-core` or `tessl`.

**Edits made after the second batch, unverified by any run:** the hermetic cargo-slots env in
`test_training_launchers_marker.py::_run`.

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
Release on disk: `/Users/bharath/qd-campaign/preview-2026-10-05/release-lappi-v0.1-preview/` (release_manifest.json
sha256 `7bf2dcc410e1782e683a7bfcfa369803ab9a04b4feb9628fa9b62168c8efde63`; other `release_manifest.json` files found:
`lappi-bench-2026-10-03/p4-v4-avg-masters-v1`, `preview-2026-10-05/trial-export-cal`, `trial-export-nocal`).
`qd-release-check check --release <dir> --results <empty file> --min-answered 1 --repo <wt>` (read-only, no daemon
asked; the replay-dependent lines fail by construction), **exit 1, `RESULT: FAIL`**:
```
Fail c_identity: ... the replay recorded none
Fail ledger_binding: the release manifest has no ledger_binding block in train_manifest (exported before the binding was recorded) ... re-export with --ft-ledger
Fail adapter_visibility: adapter_visibility is public (or absent, which reads as public), and the pool holds rows a published adapter may not carry: 123319 share-alike (BY-SA) [...], 0 research-only [], 0 vani-agreed [], of 487407 rows
Fail replay_path: the results file holds no replayed request
Fail a_coverage: the release records no trained_slot_shapes ... re-export with the gated qd-export
Fail b_documented_examples: not replayed: [...]
NotRun headline metrics: no --verdicts
RESULT: FAIL
```
Full output: `AUDIT/wc-writers-2026-11-08/40-release-check-v01-preview.log`. Owner question, unchanged: mark the preview
private or not. Note what that would take: 123,319 of its 487,407 rows are BY-SA, so a public record fails gate 4
and a private one needs the train manifest to say private (rebuilt, not edited), plus the missing ledger_binding and
trained_slot_shapes (re-export with the gated qd-export). Not decided here.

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
