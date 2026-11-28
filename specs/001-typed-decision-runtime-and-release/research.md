# Technical Research & Alternatives

## 1. Options Evaluated

- **A typed decision head versus generated text.** Each answer is one token read from a fixed slice of the output layer; the model does not reason first (`README.md`; `docs/lappi.md`).
- **A reserved abstain row versus a threshold on the label distribution.** The abstain row competes in the same softmax so the abstain rate is not entangled with the label distribution. `README.md` states that this alone did not make out-of-distribution abstention pass its bar.
- **Refuse versus degrade.** Truncating a context or dropping an option changes the question, so the runtime refuses (`docs/schema-api.md`, "Refusals").
- **A corpus versus a table for refusal kinds.** A table went stale; the fixtures and exhaustive matches replaced it (`docs/schema-api.md`, "The refusal identifiers, all of them").
- **Peers and prior art** are examined in `AUDIT/prior-art-jev-nimble-2026-09-19.md`; a third-party runtime comparison is `docs/third-party-decider-runtime-2026-10-18.md`.

## 2. Benchmarks & Memory Impact

No figure is quoted in this spec. Serving speed on the Mac and the JevArena comparison are in `HANDOFF/merge-and-bench-2026-10-06.md`; the release measures are in the `README.md` status table. This repository's rule is that a number cites a ledger row, so they are referenced, not copied.

## 3. Navigation Evidence

- Waylode Insights: `ok: true`; five worktrees (three dirty, none overlapping), no live agent session, no collision on `Makefile`.
- DevMap: the store is built and fresh (generation 4396). It was used only for status; crate layouts and test names in this spec come from directory listings and `rg`, and are not graph-confirmed.
- No record was appended to `gaps.jsonl` for this pass: that file is outside the files this spec work may change. The gap is stated here instead.

## 4. Unverified

- No `cargo` or `pytest` command was run in this repository during authoring. Every test cited is cited by file name; its assertions were not read line by line except where `docs/schema-api.md` describes them.
- The "36 refusal kinds and 12 backend-error kinds" in `docs/schema-api.md` were not recounted against `crates/qd-runtime/src/refusal.rs`; `fixtures/wire` holds 63 entries by listing, which was not reconciled with those counts.
- That `qd-metal-serve` verifies hashes at bind is taken from `README.md` and the test file names, not from a run.
- Whether the preview weights have since been published is unknown; `README.md` marks it pending.
- The open items in `tasks.md` are taken from `docs/schema-api.md`, `README.md` and `docs/lappi-v2-plan-2026-10-20.md`; their current status in `gaps.jsonl` was checked only for `GAP-XLANG-REFUSAL-VOCABULARIES` (last record still open).
