# Phase 2 Milestone Specification: `career.kb_match`, Employer-Split Decidability, and Ungated Dense Qwen3 Metal Kernels

> **Status:** Deferred from Phase 1 (`v2-5slot` `domain_fit` serving on Qwen3.5).
> This milestone isolates higher-effort dataset stratification, new serving families, and Metal
> kernel work so Phase 1 can unblock local 5-slot `career.jd_triage` serving immediately.

## 1. Scope and Objectives

Phase 2 covers three workstreams explicitly deferred from Phase 1, plus two additional Vani
families kept out of Phase 1:

1. **`career.kb_match` serving path** (`qd-prep`, `qd-runtime`, `qd-metal`, `qd-heads`).
2. **Employer-split decidability for `career.kb_match`** (`min_positives = 100`).
3. **Ungated dense Qwen3 Metal attention kernels** (`qd-metal` and `qd-export`).
4. **Deferred Vani families**: `career.job_category` (8 options) and `career.jd_reasons`.

## 2. Workstream A: `career.kb_match` Decidability and Data Stratification

### Baseline Evidence
- `ledger/job-model-j3-2026-11-12.jsonl:L1` (Sonnet teacher-store reader reference, B1 keys,
  `min_positives = 100`) records `career.kb_match` as **not decidable** on `test_employer`
  (91 lines):
  - `kb_match:core`: `decidable = false`, `n = 2` (eligible `n = 0`, not_eligible `n = 2`).
  - `kb_match:unrelated`: `decidable = false`, `n = 43` (eligible `n = 1`, not_eligible `n = 42`).
- On `test_time` (577 lines), `kb_match:core` is also `decidable = false` (`n = 14`), while
  `kb_match:unrelated` is `decidable = true` (`n = 411`).

### Phase 2 Deliverables
- Design and pre-register a held-out employer-split augmentation / sampling strategy that reaches
  `min_positives >= 100` for `kb_match:core` and `kb_match:unrelated` without leaking employer
  identities across train/held-out splits.
- Obtain explicit owner approval before incurring any paid Claude, Jev, or cloud API teacher spend.
- Define a dedicated `kb_match` slot contract (4 options plus `none`, matching
  `vani/internal/decide/kbmatch/kbmatch.go`) without mutating `FIXTURE_V2_SHA256` or
  `FIXTURE_V3_SHA256`.
- Wire `career.kb_match` through `qd-prep`, `qd-runtime`, `qd-metal`, and `qd-heads` with
  fail-closed provenance, calibration, and `prompt_hash` binding where applicable.

## 3. Workstream B: Ungated Dense Qwen3 Metal Kernels

### Baseline Evidence
- `crates/qd-metal/src/model.rs:L473-L479` explicitly refuses checkpoints with
  `attn_output_gate == false`:
  > `qd-metal's fused attention kernel requires attn_output_gate=true; use ojas-model or ojas-infer for ungated dense Qwen 3`
- `crates/qd-export/src/layout.rs:L213-L244` and `require_qwen35_config_json_refuses_qwen3_and_moe`
  explicitly guard the Qwen3.5-only boundary (`qwen3_5` / `qwen3_5_text`), refusing `qwen3` and
  MoE checkpoints until ungated dense Qwen3 kernels land.

### Phase 2 Deliverables
- Implement or integrate ungated dense Qwen3 attention kernels in canonical `tessl` (no vendored
  copies) and wire `attn_output_gate = false` dispatch in `crates/qd-metal/src/model.rs`.
- Add parity and latency gates comparing `qd-metal` Qwen3 dense logits against the reference
  implementation (`ojas-model` / PyTorch) on Apple Silicon.
- Update `crates/qd-export/src/layout.rs` to admit dense `qwen3` checkpoints behind explicit
  architecture validation while continuing to fail closed on MoE (`num_experts`, `Qwen3Moe*`) and
  unknown model families.

## 4. Workstream C: Additional Deferred Vani Families

- **`career.job_category`** (`vani/internal/jobcategory/jobcategory.go`, 8 options): remains on
  incumbent route until a dedicated contract, held-out decidability check, and head/LoRA
  evaluation are pre-registered.
- **`career.jd_reasons`**: remains on incumbent route until structured reason extraction is
  scoped against the typed decision runtime schema.

## 5. Exit Criteria for Phase 2

- `career.kb_match` achieves `decidable: true` (`n >= 100`) on `test_employer` for target classes
  and passes pre-registered held-out gates.
- Ungated dense Qwen3 checkpoints pass `qd-export` layout validation, `qd-metal` parity gates,
  and offline crate tests without regressing Qwen3.5 `v1-4slot` or `v2-5slot` releases.
- No existing pinned `v1-4slot` (`FIXTURE_V2_SHA256`) or `v2-5slot` (`FIXTURE_V3_SHA256`)
  artifacts change bytes.
