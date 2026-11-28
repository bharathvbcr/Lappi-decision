# Quickstart: 002 - Evidence, Gates and Training Discipline

## Verification Commands

Validate this specification:

```bash
devcouncil spec validate 002-evidence-gates-and-training-discipline --strict --json --project-root /Users/bharath/Code/research/Lappi-decision
```

One gate at a time, from the repository root:

```bash
make check-specs
make lint
make pin
make ledger-verify
```

Every gate with a summary. This appends a build row to `ledger/runs.jsonl`, so run it when a row is wanted:

```bash
make gates
```

The tests that pin the `Makefile` itself:

```bash
.venv/bin/python -m pytest python/tests/test_lint_gate.py python/tests/test_pin_gate.py python/tests/test_fmt_gate.py python/tests/test_preflight_targets.py -o 'addopts='
```

Read first: the header of `Makefile`, then `docs/ledger-schema.md`, then `crates/qd-train/src/held_out.rs`, then `CLAUDE.md`.
