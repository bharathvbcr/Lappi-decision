# Feature: 002 - Evidence, Gates and Training Discipline

**Status**: Active Specification | **Canonical Owner**: Lappi-decision (`Makefile`, `crates/qd-preflight`, `crates/qd-train`, `crates/qd-mutate`, `crates/qd-prep`, `python/qd_train`, `ledger/`, `campaign/`) | **Implementation State**: Shipped and in daily use. Two open gaps dated 2026-11-24 and the spec gate's wiring are tracked in `tasks.md`.

## 1. Problem Statement & Motivation

A model repository produces claims: this run passed, this number beat that one, this data was held out. The `Makefile` header records how those claims went wrong here before there was an entry point: a ledger with no rows, a declared linter that had never been installed, a piped test command that reported a broken build as green. The response is a set of mechanisms that make a claim impossible to state without its evidence.

- **Labels by construction.** `crates/qd-mutate` edits real files with tree-sitter, so a defect's class and line span are facts about the edit (`docs/mutation-operators.md`).
- **Deduplicated, split data.** `crates/qd-prep` does MinHash/LSH dedupe and splits, and fits the linear controls.
- **A held-out door.** `crates/qd-train/src/held_out.rs` refuses held-out paths, manifests, families and caller records to any training process (`CLAUDE.md` rule 3).
- **An append-only, hash-chained ledger.** `python/qd_train/ledger.py`, `crates/qd-train/src/ledger.rs` and `docs/ledger-schema.md`; every metric is a tri-state.
- **Pre-registration.** A run's bar is committed under `campaign/` before its result is read, and `qd-prereg-bind` ties a run to it.
- **One gate entry point.** `make gates`, with three outcomes (PASS, FAILED, NotRun), plus `make preflight-train` and `make preflight-release`.

This specification describes those mechanisms. Serving and the release format are `specs/001-typed-decision-runtime-and-release`.

## 2. User Stories & Acceptance Scenarios

### US1: A check that could not run never looks like a pass (Priority: P1)

As the owner reading a gate summary, I can tell which gates ran and passed, which ran and failed, and which could not run.

**Acceptance Scenarios**:
- **Scenario 1: A gate with its tool missing is NotRun and non-zero**
  - **Given** a machine without the project venv, without cargo, or without a ledger
  - **When** `make lint`, `make pytest` or `make ledger-verify` runs
  - **Then** it prints `NotRun:` with the reason and does not exit 0 (`test_a_gate_that_cannot_run_never_exits_zero` in `python/tests/test_lint_gate.py`).
- **Scenario 2: The aggregate is never more confident than its least informed input**
  - **Given** every tool pointed at nothing
  - **When** `make gates` runs
  - **Then** its last line is `RESULT: NotRun` and it exits non-zero (`test_the_aggregate_reports_notrun_rather_than_passing`).
- **Scenario 3: The spec gate follows the same rule**
  - **Given** a machine without the `devcouncil` binary
  - **When** `make check-specs` runs
  - **Then** it prints `NotRun: check-specs` and exits non-zero; with the binary present it runs `devcouncil spec validate --all --strict` from the repository root.

### US2: Held-out data is never read by a training process (Priority: P1)

As the owner of the evaluation, I know a training run cannot open held-out data by any route: path, symlink, hard link, a moved manifest, a held-out family or a copied caller-record file.

**Acceptance Scenarios**:
- **Scenario 1: Every layer of the door refuses on its own**
  - **Given** a path under a held-out root, a path with a held-out segment, a manifest declaring a held-out split, or a manifest naming a held-out family
  - **When** a training process opens it through `crates/qd-train/src/held_out.rs`
  - **Then** it is refused (`crates/qd-train/tests/door.rs`, `crates/qd-train/tests/hardlink_refusal.rs`).
- **Scenario 2: Caller records are refused by content**
  - **Given** a copy of a caller-record file under any name
  - **When** it is opened as training data
  - **Then** the content guard refuses the whole file (`crates/qd-train/tests/caller_records_are_held_out.rs`).

### US3: Every reported number has a ledger row (Priority: P1)

As a reader of a handoff, I can trace each measured number to an append-only row whose chain verifies.

**Acceptance Scenarios**:
- **Scenario 1: The chain detects a rewritten row**
  - **Given** `ledger/runs.jsonl`
  - **When** `make ledger-verify` recomputes the hash chain
  - **Then** a changed byte in an existing line fails it (`docs/ledger-schema.md`; `python/qd_train/ledger.py`).
- **Scenario 2: A tri-state must say whether it ran**
  - **Given** a row whose metric has `state: ran` without `passed`, or `state: not_run` without a reason
  - **When** it is deserialised
  - **Then** it is refused (`docs/ledger-schema.md`, "The tri-state rule"; `python/qd_train/tristate.py`, `crates/qd-preflight/src/tristate.rs`).
- **Scenario 3: A handoff number cites its source**
  - **Given** a `HANDOFF/*.md` or `AUDIT/**/*.md` file dated on or after the cutoff
  - **When** `qd-cite` scans it
  - **Then** a measured number without a ledger row id, a gap id or an evidence tag in the same unit is a finding (`crates/qd-preflight/src/cite.rs`).

### US4: A run is bound to a bar written before its result (Priority: P2)

As the owner, I decide a run's pass bar before the run, and a `quick` run cannot promote anything.

**Acceptance Scenarios**:
- **Scenario 1: Preflight refuses to launch unbound or unfresh**
  - **Given** a training launch
  - **When** `make preflight-train` runs `gates`, `qd-base-fresh`, `qd-train-data` and `qd-prereg-bind`
  - **Then** a missing required argument is NotRun, never PASS, and a failed check fails the target (`python/tests/test_preflight_targets.py`, `crates/qd-preflight/src/prereg_bind.rs`).
- **Scenario 2: The sibling pin is checked, not assumed**
  - **Given** `upstream.lock.json`
  - **When** `make pin` runs `qd-pin`
  - **Then** a sibling ojas checkout at another commit fails, and an unreadable sibling or lock is NotRun (`crates/qd-preflight/src/pin.rs`, `python/tests/test_pin_gate.py`).

### US5: Training labels and splits are reproducible facts (Priority: P2)

As a data lane, I generate labelled code-change rows whose class and span follow from the edit, and split them so validation rows do not leak into training.

**Acceptance Scenarios**:
- **Scenario 1: Mutation is deterministic and spans follow one convention**
  - **Given** a source file and an operator
  - **When** `qd-mutate` applies it twice
  - **Then** the output is identical and the span follows the documented convention (`crates/qd-mutate/tests/determinism.rs`, `crates/qd-mutate/tests/span_convention.rs`).
- **Scenario 2: The Rust dedupe agrees with the Python reference**
  - **Given** the same input pool
  - **When** `crates/qd-prep/tests/dedupe_parity.rs` runs
  - **Then** the two implementations agree.

## 3. Success Metrics & Testability Criteria

- **SC-001**: `make gates` prints a `RESULT:` line that is one of PASS, FAILED or NotRun, and exits 0 only on PASS. Not run during authoring: it appends a row to `ledger/runs.jsonl`.
- **SC-002**: The four pytest files that pin the `Makefile` pass after the `check-specs` gate was added: `python/tests/test_lint_gate.py`, `python/tests/test_pin_gate.py`, `python/tests/test_fmt_gate.py`, `python/tests/test_preflight_targets.py`. The result of that run is in `verification.md`.
- **SC-003**: `make check-specs` exits 0 with every `specs/NNN-*` directory valid under `--strict`. Run during authoring; result in `verification.md`.
- **SC-004**: `python/tests/test_ledger_row_schema.py` validates every committed ledger. Open: `GAP-J-TRACK-LEDGERS-FAIL-QD-TRAIN-VERIFY-CHAIN-ON-MAIN-2026-11-24` records that six J-track ledgers fail it and that no J-track row schema check exists.
- **SC-005**: No gate threshold, seed count or held-out set is changed by an agent (`CLAUDE.md` rule 2); gate definitions change only by a recorded owner decision.

## 4. Edge Cases & Exclusions

- **Exclusion**: Kernel work is not here. Metal kernels are in the tessl repository and CUDA kernels in ojas (`CLAUDE.md` rule 6).
- **Exclusion**: GitHub Actions is not a gate here. The `Makefile` header states there is no CI; `check-specs` is local only.
- **Edge case**: GNU make collapses every failed recipe to exit status 2, so `make <target>` gives 0 or 2; the three-way result is read from the printed `NotRun:` or `FAILED` line and from the `RESULT:` line (`Makefile` header).
- **Edge case**: `gates` does not run the counted suites directly; `ledger-record` re-runs them to parse their counts and writes the row.
- **Edge case**: A gate's output is never piped, because the pipe's last command would supply the exit status.
- **Edge case**: `gaps.jsonl` is merged with `merge=union` (`.gitattributes`); the last line per id wins, so a merge can silently reopen a resolved gap (`BRANCH_REPORT.md`, pass 10).
