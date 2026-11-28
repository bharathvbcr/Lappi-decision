# Implementation Plan: 002 - Evidence, Gates and Training Discipline

## 1. Technical Context

- **Entry point**: `Makefile`. Targets `gates` (the default), `lint`, `clippy`, `fmt`, `pin`, `check-specs`, `cargo-test`, `pytest`, `torch-pytest`, `ledger-record`, `ledger-verify`, `gpu-pins`, `preflight-train`, `preflight-release`, `release-replay`.
- **Preflight binaries**: `crates/qd-preflight/src/bin` (`qd-pin`, `qd-base-fresh`, `qd-train-data`, `qd-prereg-bind`, `qd-release-check`, `qd-cite`, `qd-parity-judge`).
- **Training door and ledger (Rust)**: `crates/qd-train/src/held_out.rs`, `crates/qd-train/src/ledger.rs`, `crates/qd-train/src/tristate.rs`.
- **Ledger and harness (Python)**: `python/qd_train/ledger.py`, `python/qd_train/tristate.py`, `python/qd_train/data_access.py`, `python/qd_train/eval_harness.py`.
- **Data**: `crates/qd-mutate` (tree-sitter mutation, spans), `crates/qd-prep` (dedupe, splits, held-out handling, linear controls), `python/qd_data`.
- **Records**: `ledger/` (append-only JSONL), `campaign/` (pre-registrations), `HANDOFF/` (one file per lane), `AUDIT/` (evidence), `gaps.jsonl` (what the navigation tools could not answer), `upstream.lock.json` (the ojas pin).
- **Tooling**: ruff from the project venv, cargo clippy and fmt, pytest in a torch-free venv and again in a borrowed torch venv; heavy jobs run under `tools/mac_heavy.sh`.

## 2. Constitution Check & Complexity Tracking

Judged against DevCouncil's `constitution.md`. `CLAUDE.md` holds this repository's binding rules for agents; no repo-local constitution was derived from it.

| Article | Status | Compliance Details / Justification |
| :--- | :--- | :--- |
| **I: Library-First** | PASSED | Each check is a library module in `crates/qd-preflight/src` with a thin binary. |
| **II: CLI as First-Class Consumer** | PASSED | Every gate is a `make` target and a binary with a documented exit code. |
| **III: Test-First** | PASSED | `CLAUDE.md`: every fix ships with a test that fails against the pre-fix code. Not re-verified per commit. |
| **IV: Fail-Closed Gates** | PASSED | The three-outcome contract: a gate that cannot run is NotRun, never PASS (`Makefile` header; `python/tests/test_lint_gate.py`). |
| **V: Single Source of Truth** | PASSED | Each counted suite's command is spelled once in a `*_RUN` variable and both entry points are built from it (`Makefile`, "Gate commands"). |
| **VI: Memory & Allocator Symmetry** | N/A | No allocator boundary in the gates. |
| **VII: Simplicity Limit (<= 3 modules)** | N/A | A DevCouncil module-count rule; this spec adds one `Makefile` gate and no module. |
| **VIII: Anti-Abstraction** | N/A | Not assessed in this pass. |
| **IX: Observability & Auditability** | PASSED | The ledger is hash-chained and append-only, and `qd-cite` requires numbers in handoffs to cite a row. |

## 3. Complexity Tracking

One gate was added: `check-specs`, defined once as `CHECK_SPECS_CMD` and used by its own target and by `gates`, like `LINT_CMD`. Because `preflight-train` and `preflight-release` run `gates`, both now also need the `devcouncil` binary and valid specs; without the binary they report NotRun.
