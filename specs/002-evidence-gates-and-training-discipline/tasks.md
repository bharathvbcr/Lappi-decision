# Tasks: 002 - Evidence, Gates and Training Discipline

## Phase 1: Three-Outcome Gates (Shipped)
- [x] [T-001] [US1] Provide one entry point whose gates report PASS, FAILED or NotRun `Makefile` `python/tests/test_lint_gate.py`
- [x] [T-002] [P] [US1] Run ruff with the whole configured rule set from the locked venv `Makefile` `pyproject.toml` `python/tests/test_declared_dependencies.py`
- [x] [T-003] [P] [US1] Check formatting per workspace member, never across path dependencies `Makefile` `python/tests/test_fmt_gate.py`
- [x] [T-004] [P] [US1] Share the tri-state type across Python and Rust `python/qd_train/tristate.py` `crates/qd-train/src/tristate.rs` `crates/qd-preflight/src/tristate.rs`

## Phase 2: Held-Out Door (Shipped)
- [x] [T-005] [US2] Refuse held-out roots, path markers, manifest splits and held-out families `crates/qd-train/src/held_out.rs` `crates/qd-train/tests/door.rs` `python/qd_train/data_access.py`
- [x] [T-006] [P] [US2] Refuse hard links into the held-out tree `crates/qd-train/tests/hardlink_refusal.rs` `crates/qd-train/tests/hardlink_door.rs`
- [x] [T-007] [P] [US2] Refuse caller records by content `crates/qd-train/tests/caller_records_are_held_out.rs` `crates/qd-runtime/src/caller_record.rs`

## Phase 3: Ledger and Citation (Shipped)
- [x] [T-008] [US3] Write and verify an append-only hash-chained ledger `python/qd_train/ledger.py` `crates/qd-train/src/ledger.rs` `docs/ledger-schema.md` `ledger/runs.jsonl`
- [x] [T-009] [P] [US3] Record counted suites into one build row from a single command spelling `Makefile` `python/tests/test_lint_gate.py`
- [x] [T-010] [P] [US3] Require measured numbers in handoffs and audits to cite a row, a gap or an evidence tag `crates/qd-preflight/src/cite.rs` `crates/qd-preflight/src/bin/qd-cite.rs`
- [x] [T-011] [P] [US3] Keep navigation gaps as an append-only record with a status check `gaps.jsonl` `python/tests/test_gaps_ledger.py`

## Phase 4: Pre-Registration, Pins and Preflight (Shipped)
- [x] [T-012] [US4] Commit a run's bar before its result is read `campaign/v5-preregistered.json` `crates/qd-preflight/src/prereg_bind.rs`
- [x] [T-013] [P] [US4] Compare the sibling ojas checkout with the lock `upstream.lock.json` `crates/qd-preflight/src/pin.rs` `python/tests/test_pin_gate.py`
- [x] [T-014] [P] [US4] Gate training and release launches through preflight targets `Makefile` `crates/qd-preflight/src/train_data.rs` `crates/qd-preflight/src/release_check.rs` `python/tests/test_preflight_targets.py`
- [x] [T-015] [P] [US4] Replay a release through the socket before its release check `tools/release_replay.sh` `python/tests/test_release_replay_flow.py`

## Phase 5: Labels and Splits by Construction (Shipped)
- [x] [T-016] [US5] Generate labelled code-change rows with tree-sitter edits `crates/qd-mutate/src/ops.rs` `crates/qd-mutate/src/span.rs` `docs/mutation-operators.md` `crates/qd-mutate/tests/determinism.rs`
- [x] [T-017] [P] [US5] Dedupe and split with MinHash/LSH, in parity with the Python reference `crates/qd-prep/src/dedupe.rs` `crates/qd-prep/src/lsh.rs` `crates/qd-prep/tests/dedupe_parity.rs`
- [x] [T-018] [P] [US5] Fit linear controls per family `crates/qd-prep/src/linfit.rs` `tools/fit_linear_control.py`

## Phase 6: Spec Gate and Open Gaps
- [x] [T-019] [US1] Add the `check-specs` gate to the entry point and to `gates` `Makefile` `specs/README.md` tests: make check-specs
- [ ] [T-020] [US3] Give the J-track ledgers a row-schema and chain check, or make them pass the existing one (`GAP-J-TRACK-LEDGERS-FAIL-QD-TRAIN-VERIFY-CHAIN-ON-MAIN-2026-11-24`) `python/tests/test_ledger_row_schema.py` `ledger/job-model-j4-2026-11-13.jsonl` `gaps.jsonl`
- [ ] [T-021] [P] [US1] Audit earlier lane builds that shared one cargo target directory across worktrees (`GAP-CARGO-SHARED-TARGET-DIR-ACROSS-WORKTREES-REUSES-STALE-BUILDS-2026-11-24`) `gaps.jsonl` `HANDOFF/job-model-lora-quick2-2026-11-19.md`
