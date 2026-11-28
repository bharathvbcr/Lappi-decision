# Tasks: 001 - Typed Decision Runtime and Release Binding

## Phase 1: Request, Answer and Wire Contract (Shipped)
- [x] [T-001] [US1] Specify the typed request and answer `docs/schema-api.md`
- [x] [T-002] [US1] Implement the schema, wire encoding and byte-exact context `crates/qd-runtime/src/schema.rs` `crates/qd-runtime/src/wire.rs` `crates/qd-runtime/src/context.rs`
- [x] [T-003] [P] [US1] Build the answer envelope with the reserved abstain row last `crates/qd-runtime/src/answer.rs` `crates/qd-runtime/tests/answer_envelope_contract.rs`
- [x] [T-004] [P] [US1] Ask each choice twice with permuted options `crates/qd-runtime/src/runtime.rs` `crates/qd-runtime/tests/answering_procedure.rs`

## Phase 2: Admission and Refusals (Shipped)
- [x] [T-005] [US2] Refuse unanswerable requests as typed errors distinct from abstention `crates/qd-runtime/src/refusal.rs` `crates/qd-runtime/src/admission.rs` `crates/qd-runtime/tests/refusal_is_not_noul.rs`
- [x] [T-006] [P] [US2] Keep one fixture per refusal and error kind `fixtures/wire/index.json` `crates/qd-runtime/tests/wire_fixtures.rs` `crates/qd-runtime/tests/wire_refusals.rs`
- [x] [T-007] [P] [US2] Serve only trained families and trained slot shapes `crates/qd-runtime/tests/trained_families.rs` `crates/qd-runtime/tests/admission_shapes.rs`
- [x] [T-008] [P] [US2] Admit languages by path `crates/qd-lang/src/lib.rs`

## Phase 3: Calibration and Release Binding (Shipped)
- [x] [T-009] [US3] Serve through a fitted calibration table per slot width `crates/qd-runtime/src/calibration.rs` `crates/qd-runtime/src/calibration_fit.rs` `crates/qd-runtime/tests/calib_fit_roundtrip.rs`
- [x] [T-010] [US3] Pin the release's hashes at load `crates/qd-runtime/src/release.rs` `crates/qd-runtime/tests/calibration_hash_pin.rs`
- [x] [T-011] [P] [US3] Export a release bound to its training manifest and calibration gate `crates/qd-export/src/export.rs` `crates/qd-export/tests/release_binding.rs` `crates/qd-export/tests/train_manifest_binding.rs` `crates/qd-export/tests/calibration_gate.rs`

## Phase 4: Serving Modes and Backend (Shipped)
- [x] [T-012] [US4] Provide serve and oneshot under one contract `crates/qd-runtime/src/serve.rs` `crates/qd-runtime/src/oneshot.rs` `crates/qd-runtime/tests/two_modes_one_contract.rs`
- [x] [T-013] [P] [US4] Run the decision backend on Metal `crates/qd-metal/src/backend.rs` `crates/qd-metal/src/choice.rs` `crates/qd-metal/src/bin/serve.rs` `crates/qd-metal/tests/serve_cpu.rs`
- [x] [T-014] [P] [US4] Pin prompt bytes and byte caps across Python and Rust `crates/qd-runtime/tests/render_contract.rs` `crates/qd-runtime/tests/wire_context_crosslang.rs` `python/qd_data/render.py`
- [x] [T-015] [P] [US4] Release the v0.1 preview with its notes and model card `HANDOFF/lappi-v0.1-preview-release-notes-2026-10-06.md` `docs/outreach/hf-model-card.md`

## Phase 5: Open Work Recorded in docs/schema-api.md, README.md and the v2 Plan
- [ ] [T-016] [US2] Unify the six refusal identifiers the Python and Rust lanes still spell differently (`GAP-XLANG-REFUSAL-VOCABULARIES`) `docs/schema-api.md` `crates/qd-runtime/src/refusal.rs`
- [ ] [T-017] [P] [US1] Re-derive the payload cap from the slot list, jointly with the Python renderer's caps `docs/schema-api.md` `crates/qd-runtime/src/wire.rs` `python/qd_data/render.py`
- [ ] [T-018] [P] [US3] Calibrate and serve span and score slots, which the preview refuses `README.md` `crates/qd-runtime/src/calibration.rs` `crates/qd-metal/src/span.rs`
- [ ] [T-019] [P] [US3] Publish the preview weights (marked pending) `README.md` `docs/outreach/hf-model-card.md`
- [ ] [T-020] [P] [US1] Update the caller contract and the score-slot note when the v2 first-scope families land `docs/caller-contract.md` `docs/schema-api.md` `docs/lappi-v2-plan-2026-10-20.md`
