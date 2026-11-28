# Technical Research & Alternatives

## 1. Options Evaluated

- **One Makefile versus gates run by hand.** The `Makefile` header gives the reason: gates that existed only in configuration were not run.
- **Three outcomes versus two.** A missing tool must not read as a pass, so NotRun is its own result (`docs/ledger-schema.md`, "The tri-state rule").
- **Inline gate commands versus recursive make.** GNU make collapses failures to exit 2, which would erase the FAILED/NotRun distinction, so `gates` runs each command in a subshell (`Makefile` header).
- **Asserting the lint gate inside pytest.** Ruff prints no test summary, so the ledger would read a clean run as `not_run`; the gate is asserted in `python/tests/test_lint_gate.py` instead (`Makefile`, comment above `LEDGER_RECORD_CMD`).
- **Cheapest rung first.** A byte model and a linear control ran before the 2B model (`docs/build-order-2026-09-19.md`).
- **How `check-specs` handles a missing binary.** The brief for this spec work asked for a plain invocation, which exits 127 and would be tallied FAILED. `test_the_aggregate_reports_notrun_rather_than_passing` runs `make gates` with an empty `PATH` and requires `RESULT: NotRun`, so a plain invocation would break an existing test and misreport "could not run" as "ran and failed". The gate therefore follows the file's contract: `NotRun:` and exit 3 when `devcouncil` is absent. It is still loud and non-zero.

## 2. Benchmarks & Memory Impact

None quoted. Performance audits live under `AUDIT/` (for example `AUDIT/perf-pipeline-shards-2026-09-30.md`), and each number there is subject to `qd-cite` from its cutoff date.

## 3. Navigation Evidence

- Waylode Insights: `ok: true`, five worktrees, no overlapping files, no live session; `waylode_collision_risk` for `Makefile` returned no holder.
- DevMap: store fresh at generation 4396; used for status only. File and test names were found by listing and `rg`, not graph-confirmed.
- `gaps.jsonl` was not appended to for this pass because it is outside the files this work may change.

## 4. Unverified

- `make gates`, `make preflight-train` and `make preflight-release` were not run: `gates` appends a ledger row, and the preflights need run arguments.
- No `cargo test` was run; the door, ledger and mutation tests are cited by file name.
- `docs/lappi-v2-plan-2026-10-20.md` section 10 lists "v1 open items" as of 2026-10-20. At least one is stale (it says the D3 quantisation gate tool is absent, and `tools/d3_quant_gate.py` exists now), so that list was not turned into tasks. The state of the v2 phases P0 to P5 was not established.
- The two open gaps in `tasks.md` were read from the last `gaps.jsonl` line for each id; nothing was re-run to confirm them.
- `HANDOFF/job-model-lora-quick2-2026-11-19.md` reports `test_time` as declared not run under a recorded ruling; that is a decision, not open work, and is not a task here.
- `data/ARCHIVED_TO_HF.md` is another session's untracked file and was not used or touched.
