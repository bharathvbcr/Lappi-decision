# Data Model

## 1. Entities & Types

| Entity | Defined in | Notes |
| :--- | :--- | :--- |
| Ledger row | `docs/ledger-schema.md`; `python/qd_train/ledger.py`; `crates/qd-train/src/ledger.rs` | One JSON object per line in `ledger/*.jsonl`, hash-chained; carries `quick` and `quick_reason`. |
| Tri-state | `python/qd_train/tristate.py`; `crates/qd-train/src/tristate.rs`; `crates/qd-preflight/src/tristate.rs` | `state` is `ran` or `not_run`; `ran` needs `passed`, `not_run` needs a non-empty `reason`. |
| Gate outcome | `Makefile` | Exit 0 PASS, 1 FAILED, 3 NotRun (`NOT_RUN := 3`). |
| Pre-registration | `campaign/*.json` | A run's bar and risks, committed before the result is read; bound by `qd-prereg-bind`. |
| Upstream lock | `upstream.lock.json` | `schema_version` and the ojas `url` and `revision` that `qd-pin` compares with the sibling checkout. |
| Gap record | `gaps.jsonl` | One line per record with a `GAP-` id; the last line per id is its status (`python/tests/test_gaps_ledger.py`). |
| Data config and manifest | `crates/qd-train/src/held_out.rs`; `python/qd_data/manifest.py` | Held-out roots, the split a manifest declares, the family holdout and a re-derived `data_snapshot_hash`. |
| Mutation manifest | `crates/qd-mutate/src/manifest.rs` | Records the operator, class and span of each generated row. |

## 2. Invariants

- **Append-only**: ledger files are opened in append mode and a rewritten byte is detected by the chain.
- **No default tri-state**: a consumer branches on `state` before reading `passed` or `value`.
- **`quick` cannot promote**: fewer than three seeds, a truncated schedule or a subsample is `quick` and excluded from decisions (`CLAUDE.md` rule 8).
- **Held-out is refused by five layers**: configured roots, path markers, the manifest's split, the family holdout and the caller-record content guard.
- **Aggregate rule**: FAILED outranks NotRun, and NotRun outranks PASS.

## 3. Serialisation

JSONL throughout: ledgers, `gaps.jsonl` and caller records. `gaps.jsonl` is appended with `O_APPEND` and `fsync`, one line per record, never read-modify-write (`CLAUDE.md`, "Navigation before reading").
