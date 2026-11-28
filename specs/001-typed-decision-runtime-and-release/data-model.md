# Data Model

## 1. Entities & Types

| Entity | Defined in | Notes |
| :--- | :--- | :--- |
| Request | `docs/schema-api.md`; `crates/qd-runtime/src/schema.rs` | `schema_version`, `task`, `context_b64`, `context_len`, `question`, `slots` (name, type, options), `route`. |
| Slot | `crates/qd-runtime/src/schema.rs` | Kinds `choice`, `score`, `span`. The preview serves choice only. |
| Answer | `crates/qd-runtime/src/answer.rs` | Per slot: `value`, `conformal_set`, `score`, `noul`, `degraded`. |
| Refusal, BackendError | `crates/qd-runtime/src/refusal.rs` | Typed errors with a `kind()`; one fixture per kind under `fixtures/wire`. |
| Calibration table | `crates/qd-runtime/src/calibration.rs` | Per slot width: temperature, conformal quantile, abstention margin. |
| Release manifest | `crates/qd-runtime/src/release.rs`; written by `crates/qd-export/src/export.rs` | Hashes of weights, tokenizer and calibration; `trained_families`; `trained_slot_shapes`; the train-manifest binding. |
| Caller record | `crates/qd-runtime/src/caller_record.rs` | Records of real caller requests; held out from training (spec 002). |

## 2. Invariants

- **Letter budget**: at most 16 options plus one reserved `noul` row, 17 rows, with the abstain row last for every slot kind.
- **`value` is absent if and only if `noul`.**
- **Unknown fields are refused** in both directions.
- **A refusal is never `noul`** and never an empty answer.
- **Context is bytes**: `context_b64` and `context_len` must agree.
- **A release without its calibration table for a width does not serve that width.**

## 3. Serialisation

JSON on the wire, with the context base64-encoded in exactly one form (`docs/schema-api.md`, "The wire encoding of `context`"). The golden request, answer, refusal and error instances are the files under `fixtures/wire`, listed by `fixtures/wire/index.json`.
