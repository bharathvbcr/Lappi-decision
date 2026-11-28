# Lappi-decision Specifications

7-layer specifications in the DevCouncil format (`devcouncil spec`), one per `NNN-*` directory. They describe the repository as it is, plus the open work that `README.md`, `docs/lappi-v2-plan-2026-10-20.md` and `gaps.jsonl` record.

Lappi-decision has no repo-local constitution; each `plan.md` judges its spec against the applicable articles of DevCouncil's `constitution.md` and marks the rest N/A. The binding rules for agents are the ten in `CLAUDE.md`.

## Active Specifications

| ID | Title | Scope | State | Entry |
|---|---|---|---|---|
| `001` | Typed Decision Runtime and Release Binding | The schema API (`docs/schema-api.md`), `crates/qd-runtime` admission, refusals, wire and calibration, the `serve` and `oneshot` modes, the Metal backend `crates/qd-metal`, and release export and binding in `crates/qd-export` | Shipped as the v0.1 preview (released, not promoted) | [`001-typed-decision-runtime-and-release/spec.md`](001-typed-decision-runtime-and-release/spec.md) |
| `002` | Evidence, Gates and Training Discipline | The three-outcome `Makefile` gates, the held-out door, the hash-chained ledger and citation check, pre-registration, the sibling pin and preflight targets, and labels and splits by construction (`crates/qd-mutate`, `crates/qd-prep`) | Shipped; two gaps dated 2026-11-24 open | [`002-evidence-gates-and-training-discipline/spec.md`](002-evidence-gates-and-training-discipline/spec.md) |

## Validation

Run from the repository root:

```bash
make check-specs
```

It runs `devcouncil spec validate --all --strict` from the repository root, which validates every `specs/NNN-*` directory and exits non-zero when any is invalid or none exists. Following the `Makefile`'s three-outcome rule, it prints `NotRun: check-specs - …` and exits 3 (GNU make reports 2) when the `devcouncil` binary is not on `PATH`: a spec gate that could not run is never a pass.

`check-specs` is also one of the gates in `make gates`, so `make gates`, `make preflight-train` and `make preflight-release` report `RESULT: NotRun` on a host without `devcouncil`. The repository has no `.github/` workflows, so `make` on a developer machine is the only place it runs.

To validate one spec:

```bash
devcouncil spec validate 001-typed-decision-runtime-and-release --strict --json --project-root /Users/bharath/Code/research/Lappi-decision
devcouncil spec validate 002-evidence-gates-and-training-discipline --strict --json --project-root /Users/bharath/Code/research/Lappi-decision
```
