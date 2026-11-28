# Verification Plan: 001 - Typed Decision Runtime and Release Binding

## Deterministic Verification Matrix

| Check | Command | Expected Outcome | Run during authoring |
| :--- | :--- | :--- | :--- |
| Spec schema and strictness | `devcouncil spec validate 001-typed-decision-runtime-and-release --strict --json --project-root /Users/bharath/Code/research/Lappi-decision` | `valid: true`, no blocking findings | yes |
| Runtime tests | `cargo test -p qd-runtime` | passes | not run |
| Export tests | `cargo test -p qd-export` | passes | not run |
| Workspace tests | `make cargo-test` | passes, with counts | not run |
| GPU digest pins | `make gpu-pins GPU_WINDOW=1` | passes on Apple silicon with the snapshot; NotRun otherwise | not run |
| Release preflight | `make preflight-release` with `RELEASE_DIR`, `REPLAY_RESULTS`, `MIN_ANSWERED`, `FT_LEDGER` | `RESULT: PASS`; NotRun when an argument is missing | not run |

## Not Verified Here

No build or test in this repository was executed for this spec. Under this repository's rule 5 that means none of the rows above is green; they are the checks to run.
