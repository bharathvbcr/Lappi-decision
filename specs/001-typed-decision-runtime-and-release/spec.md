# Feature: 001 - Typed Decision Runtime and Release Binding

**Status**: Active Specification | **Canonical Owner**: Lappi-decision (`crates/qd-runtime`, `crates/qd-metal`, `crates/qd-export`, `docs/schema-api.md`) | **Implementation State**: Shipped as the v0.1 preview (released, not promoted, per `README.md`). Open items are the ones `README.md`, `docs/schema-api.md` and `docs/lappi-v2-plan-2026-10-20.md` record.

## 1. Problem Statement & Motivation

Lappi answers typed questions. A caller sends a context, a question and named options; the model returns one option with a score, or an explicit abstention. It does not generate text. An application that asks a general model for a decision gets prose it must parse and cannot tell a refusal from a low-confidence answer; Lappi's contract makes both distinctions part of the type.

The contract is `docs/schema-api.md`. `crates/qd-runtime` implements it: the schema, admission, prompt rendering, the wire encoding, calibration serving, and the `serve` and `oneshot` modes. `crates/qd-metal` is the Apple-silicon backend on tessl's Metal kernels, taken as a sibling path dependency, with the server binary `qd-metal-serve`. `crates/qd-export` writes a release directory whose manifest binds weights, tokenizer, calibration and the trained task families; `crates/qd-lang` decides language admission.

This specification covers serving and release binding. How the data, training runs and gates are disciplined is `specs/002-evidence-gates-and-training-discipline`.

## 2. User Stories & Acceptance Scenarios

### US1: A caller gets one typed answer or a typed abstention (Priority: P1)

As a calling application, I send one request shape and receive, per slot, a value with a score, or `noul` when the model abstains, never free text.

**Acceptance Scenarios**:
- **Scenario 1: The abstain row is reserved and last**
  - **Given** a choice slot with up to 16 options
  - **When** it is decoded
  - **Then** the decode runs over the option rows plus one reserved abstain row placed last, and `value` is absent if and only if the answer is `noul` (`docs/schema-api.md`, "The letter budget" and "`value` is absent if and only if `noul`"; `crates/qd-runtime/src/answer.rs`, `crates/qd-runtime/tests/answer_envelope_contract.rs`).
- **Scenario 2: A choice is asked twice and disagreement abstains**
  - **Given** a choice request
  - **When** the second pass, with the options permuted, disagrees with the first
  - **Then** the answer is `noul` (`README.md`, "How it works"; `crates/qd-runtime/tests/answering_procedure.rs`).
- **Scenario 3: The context travels as bytes**
  - **Given** a request whose `context_b64` and `context_len` disagree
  - **When** it is admitted
  - **Then** it is refused, so Unicode normalisation can never move a line (`docs/schema-api.md`, "The wire encoding of `context`"; `crates/qd-runtime/src/wire.rs`).

### US2: A request that cannot be answered as posed is refused, not answered (Priority: P1)

As a caller, I can tell "the model abstained" from "the request was not answerable", because a hash mismatch must never read as model humility.

**Acceptance Scenarios**:
- **Scenario 1: A refusal is a typed error and never `noul`**
  - **Given** an untrained task, too many options, an over-cap context, an unknown `schema_version` or a duplicate slot name
  - **When** the runtime admits the request
  - **Then** it returns a refusal naming the check and both compared values (`crates/qd-runtime/src/refusal.rs`, `crates/qd-runtime/tests/refusal_is_not_noul.rs`, `crates/qd-runtime/tests/wire_refusals.rs`).
- **Scenario 2: The refusal vocabulary is a corpus, not a table**
  - **Given** the fixtures indexed by `fixtures/wire/index.json`
  - **When** `crates/qd-runtime/tests/wire_fixtures.rs` runs
  - **Then** every refusal and backend-error kind has a real instance, and adding a variant without a fixture fails to compile.
- **Scenario 3: Only trained families and trained slot shapes are served**
  - **Given** a release manifest listing its trained families
  - **When** a request names another task, or a slot shape the family was not trained with
  - **Then** it is refused as `task_not_trained` or `slot_shape_not_trained` (`crates/qd-runtime/tests/trained_families.rs`, `crates/qd-runtime/tests/admission_shapes.rs`).

### US3: A release serves only when its hashes and calibration bind (Priority: P1)

As an operator, I know the server refuses to bind a release whose weights, tokenizer or calibration differ from what its manifest records.

**Acceptance Scenarios**:
- **Scenario 1: The server checks the release at bind time**
  - **Given** a release directory with `release_manifest.json` and `calibration.json`
  - **When** `qd-metal-serve` starts
  - **Then** it verifies the weight, tokenizer and calibration hashes before listening (`README.md`, "Run it"; `crates/qd-runtime/src/release.rs`, `crates/qd-runtime/tests/calibration_hash_pin.rs`).
- **Scenario 2: Export binds the release to its training manifest**
  - **Given** an export run
  - **When** `qd-export` writes the release
  - **Then** the trained families and the train-manifest binding are recorded, and a release without a calibration table for a slot width does not serve that width (`crates/qd-export/tests/release_binding.rs`, `crates/qd-export/tests/train_manifest_binding.rs`, `crates/qd-export/tests/calibration_gate.rs`).

### US4: Serve and oneshot are one contract (Priority: P2)

As a caller, I get the same answer envelope from the socket server and from a single-shot invocation.

**Acceptance Scenarios**:
- **Scenario 1: Both modes produce the same envelope**
  - **Given** one request
  - **When** it is sent through `serve` and through `oneshot`
  - **Then** the contract is identical (`crates/qd-runtime/tests/two_modes_one_contract.rs`, `crates/qd-runtime/src/serve.rs`, `crates/qd-runtime/src/oneshot.rs`).
- **Scenario 2: The Python and Rust sides render the same prompt bytes and caps**
  - **Given** the live Python renderer and the Rust renderer
  - **When** `crates/qd-runtime/tests/wire_context_crosslang.rs` and `crates/qd-runtime/tests/render_contract.rs` run
  - **Then** the byte caps and the golden prompt bytes agree.

## 3. Success Metrics & Testability Criteria

- **SC-001**: `cargo test --workspace` passes for the eleven workspace members listed in `Cargo.toml`. Not run during authoring; `README.md` says to re-run rather than quote totals.
- **SC-002**: Every refusal kind and backend-error kind in `crates/qd-runtime/src/refusal.rs` has a fixture under `fixtures/wire`, enforced by exhaustive matches in the tests.
- **SC-003**: The release's measures against its pre-registered bar are those in the `README.md` status table, taken from `HANDOFF/lappi-v0.1-preview-release-notes-2026-10-06.md`. That table reports two missed bars (span accuracy and out-of-distribution abstention); this spec does not restate the figures.
- **SC-004**: The GPU tests in `crates/qd-metal` are `#[ignore]`d and count as not run unless executed with `--ignored` on Apple silicon in an agreed GPU window (`make gpu-pins`).
- **SC-005**: A preview that has not passed its bar stays labelled "released, not promoted" in `README.md` until a recorded decision in `docs/promotion-decisions.json` changes it.

## 4. Edge Cases & Exclusions

- **Exclusion**: `code.defect_class` is not served by the preview; its trained request needs a span slot, which has no calibration in this release (`README.md`, "What it does not serve").
- **Exclusion**: Span and score slots are not served by the preview.
- **Exclusion**: Apple silicon only; `crates/qd-metal` depends on a sibling tessl checkout. CUDA kernels live in ojas, not here (`CLAUDE.md` rule 6).
- **Exclusion**: Product wiring never emits PASS or `allow`; the model is admission only (`CLAUDE.md` rule 7).
- **Edge case**: A request must use a trained family's id as `task` and that family's trained question verbatim, because both are rendered into the prompt.
- **Edge case**: `docs/schema-api.md`'s worked example is a `code.defect_class` request, which the preview refuses.
- **Edge case**: The payload cap does not cover a maximal slot list (`docs/schema-api.md`, "The payload cap does not cover a maximal slot list").
