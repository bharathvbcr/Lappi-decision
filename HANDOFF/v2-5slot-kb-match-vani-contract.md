# Handoff: Coordinated Vani Contract for `v2-5slot`, `career.kb_match`, and Dense Qwen3

## Scope

This document records the Lappi-decision serving, training/export, evaluation, and runtime contract updates for:

1. **Dynamic 5-slot `career.jd_triage` (`v2-5slot`)** adding `domain_fit` (`career.jd_domain_fit`) while keeping `v1-4slot` (`FIXTURE_V2_SHA256`) byte-identical.
2. **`career.kb_match` choice-slot serving** matching `vani/internal/decide/kbmatch/kbmatch.go` (`core`, `partial`, `adjacent`, `unrelated`, plus `noul`), with pre-inference redaction refusal, digest-hash binding, and held-out promotion gating.
3. **Dense Qwen3 support** in `qd-export` (`require_dense_qwen_config_json`) and `qd-metal` (ungated dense attention and plain RMSNorm when `attn_output_gate == false && is_pure_dense() == true`, keeping MoE refusal intact).

`bharathvbcr/vani` is treated as a read-only contract reference in this change; no Vani files were modified.

---

## 1. `career.jd_triage` 5-Slot Contract (`v2-5slot`)

### Fixture & Contract Resolution

`qd-metal/src/choice.rs` resolves the active `SlotContract` dynamically from `choice_heads.json`'s `fixture_sha256` via `qd_runtime::slot_contract::contract_by_fixture_sha256`:

| Contract ID | Fixture File | Expected Slots | `requires_prompt_hash` |
| --- | --- | --- | --- |
| `v1-4slot` | `fixtures/caller/career-jd-triage-fixture.json` (`FIXTURE_V2_SHA256`) | `role_fit`, `sponsorship`, `work_mode`, `seniority` | `role_fit` |
| `v2-5slot` | `fixtures/caller/career-jd-triage-fixture-v3.json` (`FIXTURE_V3_SHA256`) | `role_fit`, `sponsorship`, `work_mode`, `seniority`, `domain_fit` | `role_fit`, `domain_fit` |

- `fixtures/caller/career-jd-triage-fixture.json` and `v1-4slot` behavior remain byte-identical.
- `choice_heads.json` binds `prompt_hash` for every slot where `contract.requires_prompt_hash(slot)` is true (`role_fit` in `v1-4slot`; both `role_fit` and `domain_fit` in `v2-5slot`).
- `choice_heads.json` supports either a shared `prompt_hash` or per-slot `prompt_hashes` (a map of `slot -> sha256`), refusing missing or mismatched prompt hashes before scoring.
- `qd-runtime/src/answer.rs` and `qd-metal/src/backend.rs` use dynamic slot contract lookup (`is_registered_slot` / `ServedChoices::contains_slot`) instead of hardcoded 4-slot `SLOTS` arrays.
- `qd-heads/src/j5_export.rs` validates slots and gate pins against the registration's active `SlotContract` (defaulting to `v1-4slot` when omitted).

### Vani Opt-In Checklist (Once a Promoted `v2-5slot` Release Exists)

1. Pin the promoted `v2-5slot` release and update the caller fixture to `FIXTURE_V3_SHA256`.
2. Pass `domain_fit` alongside `role_fit`, `sponsorship`, `work_mode`, and `seniority` in `career.jd_triage` requests (or via `career.jd_domain_fit` per-slot family routing), including the `prompt_hash` bound to the active `domain_fit` prompt.
3. Consume the calibrated `domain_fit` option (`strong_fit`, `partial_fit`, `adjacent`, `mismatch_domain`, or `noul`) from the response.
4. Keep `career.job_category`, `career.jd_reasons`, and `schema_version: 2` vector slots out of scope until separately specified.

---

## 2. `career.kb_match` Serving & Promotion Contract

### Request / Response Wire Contract

Matches `vani/internal/decide/kbmatch/kbmatch.go`:

- **Task**: `career.kb_match`
- **Slot**: `kb_match`
- **Options** (exact order): `["core", "partial", "adjacent", "unrelated"]`, plus `noul` (`OptionId::Noul`) when `allow_noul: true` (default).
- **Owner-Text Redaction Guard (pre-inference)**:
  - Before prefill/inference, `qd-runtime/src/kb_match.rs` (`admit_kb_match_request` / `check_owner_redaction`) inspects the owner sections before `JOB POSTING:`: `JOB SEEKER'S TARGET ROLES:` and `JOB SEEKER'S EXPERIENCE:` (or, in compact+focus mode, `JOB SEEKER'S EXPERIENCE (stack terms and entry titles):` plus `THE JOB SEEKER'S EXPERIENCE CLOSEST TO THIS POSTING (picked by an embedding model):`).
  - Refuses with `Refusal::MalformedRequest` (never echoing owner text) if residual identifying terms are detected: email addresses (including `[at]`/`(at)` obfuscations), phone numbers, LinkedIn/GitHub/personal profile URLs, credential-shaped secrets, visa/immigration/PII markers, or caller-supplied identifying terms.
- **Digest-Hash Binding**:
  - `digest_sha256` binds the head to the full redacted experience digest (`d.Text`, lowercase hex `sha256(d.Text)`), and optional `compact_digest_sha256` binds compact+focus requests to the compact redacted experience digest (`d.Compact`, lowercase hex `sha256(d.Compact)`).
  - If a loaded `kb_match` head (`kb_match_head.json`) receives a full request with a mismatched `digest_sha256` or a compact+focus request with a missing or mismatched `compact_digest_sha256`, `KbMatchHead::bind` fails closed.
- **Serving Artifacts**:
  - Optional `kb_match_head.json` + `kb_match_head.f32` alongside `choice_heads.json` / `choice_heads.f32` in the release directory.
  - When absent, `ServedChoices::weight_digest()` is byte-identical to prior releases.

### Held-Out Evaluation & Promotion Gate

- `qd-prep/src/job_decidability.rs` includes `kb_match_promotion` in `report.json` and exposes `evaluate_kb_match_promotion` and `check_kb_match_promotion_gate`.
- Promotion of `career.kb_match` is **blocked** until both `test_employer` and `test_time` reach `decidable: true` (`n >= MIN_POSITIVES = 100`) on both `kb_match:core` and `kb_match:unrelated`.
- `augment_kb_match_strata` provides deterministic local/synthetic augmentation (`augmentation_cost_usd: 0.0`, zero paid cloud API calls) with isolated `synth-heldout-employer-*` keys for `test_employer` and post-cutoff timestamps for `test_time`.

---

## 3. Dense Qwen3 Support

- `qd-export/src/layout.rs`:
  - `require_qwen35_config_json` continues to enforce the Qwen3.5-only scope (with `layout::tests::require_qwen35_config_json_refuses_qwen3_and_moe` fixed).
  - `require_dense_qwen_config_json` allows dense `qwen3`, `qwen3_5`, and `qwen3_5_text` while refusing MoE (`qwen3_moe`, `num_experts > 0`, `sparse` markers) and non-Qwen3 families.
- `qd-metal/src/{config.rs, span.rs, model.rs}`:
  - `ModelConfig::is_pure_dense()` detects pure dense attention models (`n_gdn() == 0 && n_attention() > 0`).
  - When `cfg.attn_output_gate == false && cfg.is_pure_dense() == true`:
    - `Model::load` accepts dense `qwen3` (including untied `lm_head.weight` when `!tie_word_embeddings` and `head_dim` in `64 | 128 | 256`).
    - `Model::run` dispatches ungated dense attention via `qwen35::attn_qk_norm_rope_columns` (`weight_bias = 0.0` when `!zero_centered_rmsnorm`) and `nn::flash_attn_rows(..., out_bf16 = true)`.
    - `Model::final_hidden` applies plain RMSNorm (`weight_bias = 0.0`) when `!zero_centered_rmsnorm`.
  - The gated Qwen3.5 Metal kernel path (`cfg.attn_output_gate == true`) is unchanged.
