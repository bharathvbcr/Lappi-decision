# Implementation Plan: 001 - Typed Decision Runtime and Release Binding

## 1. Technical Context

- **Language**: Rust, edition 2024, `rust-version = "1.100"` (`Cargo.toml` workspace package). Eleven workspace members under `crates/`.
- **Runtime**: `crates/qd-runtime/src` holds `schema.rs`, `admission.rs`, `render.rs`, `wire.rs`, `context.rs`, `answer.rs`, `refusal.rs`, `calibration.rs`, `release.rs`, `registry.rs`, `deadline.rs`, `serve.rs`, `oneshot.rs` and `backend.rs`.
- **Backend**: `crates/qd-metal` (model, tokenizer, weights, choice and span decoders, `serve.rs`), on tessl's Qwen3.5 Metal kernels from a sibling checkout.
- **Release**: `crates/qd-export` (export, layout, calibration gate, ensemble, safetensors) and `crates/qd-lang` (language admission).
- **Contracts**: `docs/schema-api.md` (request and answer), `docs/caller-contract.md` (callers), `fixtures/wire` (the refusal and error corpus).
- **Transport**: a Unix socket for `serve`; standard input for `oneshot` (`README.md`, "Run it").
- **Persistence**: none in the runtime. A release directory holds `model.safetensors`, the base model's config and tokenizer files, `calibration.json` and `release_manifest.json`.
- **Gates**: `make gates`, `make preflight-release` and `make release-replay` in `Makefile`; see spec 002.

## 2. Constitution Check & Complexity Tracking

Judged against DevCouncil's `constitution.md`, which is DevCouncil-specific. This repository's own binding rules are `CLAUDE.md` ("The ten rules that bind every agent" and "Engineering rules"); they are instructions for agents, not a principles document, so no repo-local constitution was derived.

| Article | Status | Compliance Details / Justification |
| :--- | :--- | :--- |
| **I: Library-First** | PASSED | The runtime, backend and exporter are library crates with thin binaries. |
| **II: CLI as First-Class Consumer** | PASSED | `qd oneshot` and `qd-metal-serve` are the documented entry points (`README.md`). |
| **III: Test-First** | PASSED | `CLAUDE.md` requires every fix to ship with a test that fails against the pre-fix code. Not re-verified per commit here. |
| **IV: Fail-Closed Gates** | PASSED | Refusals are typed and never degrade to an answer; a release without calibration does not serve (`docs/schema-api.md`, "Refusals"). |
| **V: Single Source of Truth** | PASSED | The refusal vocabulary's authority is `Refusal::kind()`; the corpus under `fixtures/wire` is pinned to it. The byte caps still live in two copies, pinned by a cross-language test, which `docs/schema-api.md` records as open. |
| **VI: Memory & Allocator Symmetry** | N/A | No cross-language allocator boundary in this spec; Python and Rust meet at files and bytes. |
| **VII: Simplicity Limit (<= 3 modules)** | N/A | A DevCouncil module-count rule; this spec describes existing crates and adds none. |
| **VIII: Anti-Abstraction** | N/A | Not assessed in this pass. |
| **IX: Observability & Auditability** | PASSED | Measured numbers must cite a ledger row (`CLAUDE.md` rule 5; `qd-cite` in `crates/qd-preflight/src/cite.rs`). |

## 3. Complexity Tracking

*None added.* Open tasks are contract clean-ups and release steps already named in the repository's documents.
