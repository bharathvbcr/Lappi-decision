# Vani `v2-5slot` (`domain_fit`) Integration Checklist

> **Status:** Reference checklist only. `vani` is treated as a read-only contract reference during
> Phase 1. **Do not modify Vani routing until a promoted `v2-5slot` Qwen3.5 Lappi release passes
> all local evidence gates.**

## 1. Contract Reference (Vani Read-Only Source of Truth)

| Surface | Location | Contract |
| --- | --- | --- |
| Additive slot wiring | `vani/cmd/vani/decisionwire.go:L90-L96` (`triageExtraSlots`) | Appends `jdtriage.DomainFitSlot()` when `decide.DomainFit` is enabled, keeping `career.job_category` separate. |
| Option table & prompt | `vani/internal/decide/jdtriage/domainfit.go:L9-L41` | Seniority-free four-option slot `domain_fit`: `["strong_fit", "partial_fit", "adjacent", "mismatch_domain"]`. |
| Slot manifest | `Lappi-decision/fixtures/caller/career-jd-slot-contracts.json` | Contract `v2-5slot` (`fixture_version = 3`, `fixture_sha256 = 620c68db5e700a76b4400d14833a964dc97f1ff8d6879ee2fd9245dbf935b5d4`). |
| Pinned v1 baseline | `Lappi-decision/fixtures/caller/career-jd-triage-fixture.json` | `FIXTURE_V2_SHA256 = 0cf04ad791d67fb04bf4e1c5be9b3206f61cf356dddf0a3054c9a8b5a13be47d` — must remain byte-identical. |

## 2. Promotion Preconditions (Lappi Side)

Before touching Vani routing, verify every item below on a promoted `v2-5slot` Qwen3.5 release:

- [ ] **Five-slot choice heads packaged**: Release directory contains `choice_heads.json` (`version = "qd-choice-heads.v1"`, `dtype = "float32"`, `fixture_sha256 = FIXTURE_V3_SHA256`, `slots = ["role_fit", "sponsorship", "work_mode", "seniority", "domain_fit"]`, `rows = [6, 5, 5, 6, 5]`) and matching `choice_heads.f32`.
- [ ] **`prompt_hash` bound on both `role_fit` and `domain_fit`**: `choice_heads.json` carries the non-empty `prompt_hash` matching the promoted target-summary prompt; `qd-metal/src/choice.rs` binds it to every slot where `contract.requires_prompt_hash(slot)` is true (`role_fit` and `domain_fit`) and fails closed before the socket listens if missing or mismatched.
- [ ] **Per-slot calibration entries present**: Calibration table includes explicit named entries for all five slots (`role_fit`, `sponsorship`, `work_mode`, `seniority`, `domain_fit`), with no fallback to shared `choice:N` buckets.
- [ ] **Local quality gates pass**: `cargo test -p qd-export --lib --offline`, `cargo test -p qd-runtime --offline`, and `cargo test -p qd-metal --offline` pass, and held-out gates for `career.jd_domain_fit` pass without incurring unapproved paid API spend.
- [ ] **`v1-4slot` compatibility preserved**: Existing pinned `v1-4slot` releases and `FIXTURE_V2_SHA256` remain byte-identical.

## 3. Vani Cutover Steps (Post-Promotion Only)

1. **Pin the promoted `v2-5slot` release identity** (`weight_hash`, `calibration_hash`, and `FIXTURE_V3_SHA256`) in Vani's Lappi caller configuration.
2. **Send `domain_fit` on the Lappi `career.jd_triage` request** alongside `role_fit`, `sponsorship`, `work_mode`, and `seniority` using the canonical 4-option list (`strong_fit`, `partial_fit`, `adjacent`, `mismatch_domain`) in one prefill.
3. **Keep non-Phase-1 families off the Lappi route**:
   - `career.job_category` (8 options) stays on its existing route.
   - `career.kb_match` (4 options + none) stays deferred to Phase 2.
   - `career.jd_reasons` stays deferred to Phase 2.
4. **Enforce caller-contract fail-closed handling** (`docs/caller-contract.md`):
   - Treat `degraded: true`, `noul: true`, `request_refused`, `backend_failed`, and `unavailable` as non-answers and fall back cleanly to Vani's existing path without silently dropping `domain_fit`.
   - Confirm that sending `domain_fit` to a `v1-4slot` daemon fails closed (`BackendError::DecodeFailed`) rather than silently falling back to uncalibrated letter decoding.
5. **Shadow-verify before disabling paid incumbent**:
   - Compare local `domain_fit` predictions against existing logged readings (no new paid API calls without owner approval) and verify abstention rate and latency stay within the batch caller deadline (`<= 10 s`).

## 4. Rollback Plan

- Point `qd-metal-serve` back to a `v1-4slot` release directory and disable Lappi routing for `domain_fit` in Vani (`decide.DomainFit` remains served via `triageExtraSlots` on its incumbent path).
- Because `FIXTURE_V2_SHA256` and `v1-4slot` manifests remain byte-identical, rollback requires zero fixture or schema migration.
