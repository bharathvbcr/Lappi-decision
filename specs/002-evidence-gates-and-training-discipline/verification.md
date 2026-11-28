# Verification Plan: 002 - Evidence, Gates and Training Discipline

## Deterministic Verification Matrix

| Check | Command | Expected Outcome | Run during authoring (2026-11-28) |
| :--- | :--- | :--- | :--- |
| Spec schema and strictness | `devcouncil spec validate 002-evidence-gates-and-training-discipline --strict --json --project-root /Users/bharath/Code/research/Lappi-decision` | `valid: true`, no blocking findings | yes: valid |
| Spec gate | `make check-specs` | exits 0, `2 of 2 specifications valid (0 invalid)` | yes: exit 0, 2 of 2 valid |
| Spec gate without the binary | `make check-specs PATH=/nonexistent/bin` | prints `NotRun: check-specs - …`, non-zero exit | yes: `NotRun` printed, make exit 2 (recipe exit 3) |
| `gates` runs the spec gate | `make -n gates` | the expansion contains the `check-specs)` case | yes |
| Aggregate stays NotRun with every tool absent | `.venv/bin/python -m pytest -o addopts= python/tests/test_lint_gate.py::test_the_aggregate_reports_notrun_rather_than_passing` | passes | yes: passed |
| Help text and preflight targets | `.venv/bin/python -m pytest -o addopts= python/tests/test_preflight_targets.py` | passes | yes: passed |
| fmt gate pins | `.venv/bin/python -m pytest -o addopts= python/tests/test_fmt_gate.py` | passes | yes: **1 failure**, see below |
| pin gate, Makefile cases | `.venv/bin/python -m pytest -o addopts= python/tests/test_pin_gate.py -k "make_gates or without_cargo or pin_target"` | passes | yes: passed |
| pin gate, sibling cases | `.venv/bin/python -m pytest -o addopts= python/tests/test_pin_gate.py` | passes | not run: these build and run `qd-pin` through cargo |
| Whole lint-gate file | `.venv/bin/python -m pytest -o addopts= python/tests/test_lint_gate.py` | passes | not run beyond the two cases above: it runs ruff and the counted suites |
| Every gate with a summary | `make gates` | `RESULT: PASS` | not run: it appends a row to `ledger/runs.jsonl` and runs clippy and cargo |
| Ledger row schema | `.venv/bin/python -m pytest -o addopts= python/tests/test_ledger_row_schema.py` | passes | not run; T-020 records that J-track ledgers fail it |

## Findings

- `python/tests/test_fmt_gate.py::test_the_fmt_target_checks_every_workspace_member_and_never_all` fails: `Cargo.toml` lists eleven members, and `FMT_MEMBERS` in the `Makefile` omits `qd-heads` and `qd-span-extract`. The failure is independent of the spec gate, which did not touch `FMT_MEMBERS` or the `fmt` recipe this test expands (it was not re-run against the pre-change `Makefile`). Until that is fixed, SC-002 does not hold for `test_fmt_gate.py`.

## Not Verified Here

No cargo build or test ran for this spec. Under this repository's rule 5, the rows marked "not run" are not green.
