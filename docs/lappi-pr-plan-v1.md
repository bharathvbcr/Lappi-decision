# Lappi-PR v1 Plan (Frozen 2026-12-19)

This document is the frozen v1 engineering, data, runtime, and evaluation plan for **Lappi-PR**:
the pull-request defect-detection and review-triage sibling of Lappi-D. Its pre-registration record
lives at `campaign/lappi-pr-v1-preregistered.json`, and its natural-bug held-out scoring protocol
lives at `campaign/natural-bug-tssb-heldout-v2-scoring-preregistered.json` (the original
`campaign/natural-bug-tssb-heldout-preregistered.json` remains immutable and untouched).

## 1. Base Model Decision

- **Lappi-PR v1 base model (pinned): `Qwen3.5-2B-Base`**
  - Matches the v1 runtime, calibration, and `qd-metal` / `qd-train` serving stack already proven
    in this repository (`docs/lappi.md`).
  - Enables immediate local-first training, calibration, and multi-seed evaluation without waiting
    for new backbone kernels or external API budgets.
- **Deferred Phase 2 candidate: `Qwen3-8B`**
  - Tracked strictly as a Phase 2 scale-up candidate after v1 local baselines and held-out gates
    are established.
  - **Out of scope for v1**: full `Qwen3-8B` Metal and CUDA serving support is explicitly out of
    scope for this v1 plan.

## 2. `pr.*` Task Families and Caller Contracts

Lappi-PR v1 defines four `pr.*` task families enforced at runtime admission in
`crates/qd-runtime/src/admission.rs` (`PR_TASKS`) and documented in `docs/caller-contract.md`:

| Task family | Slot shape | Callers | Context schema |
| --- | --- | --- | --- |
| `pr.diff_quality` | `[choice:3]` (`[needs_review, no_review_needed]` + `noul`) | Manvi, Waylode | `file: <path>\n\n<unified diff hunks>` or composed `diff --git` blocks |
| `pr.defect_triage` | `[choice:5]` (`[defect_logic, defect_security, defect_edge_case, clean]` + `noul`) | Manvi | `file: <path>\n\n<unified diff hunks>` or composed `diff --git` blocks |
| `pr.review_comment_match` | `[choice:3]` (`[addresses_defect, not_defect]` + `noul`) | Waylode | unified diff context + optional `\n\ncomment:\n<review comment>` |
| `pr.code_refinement` | `[choice:3]` (`[resolves_comment, unresolved]` + `noul`) | Waylode | unified diff context + optional `\n\ncomment:\n<review comment>` |

### Guardrails
- `code.defect_class` admission (`DEFECT_CLASS_TASK`) remains completely intact so DevCouncil and
  existing callers do not break during the `pr.*` rollout.
- Admission only refuses malformed or untrained requests; Lappi-PR answers narrow, rank, or
  annotate review findings and never grant merge approval or bypass deterministic CI checks.

## 3. Data Pipeline and Verified SHA-256 Pinning

1. **TSSB-3M Natural-Bug Held-Out Builder (`qd-prep tssb-heldout`)**:
   - Implemented in `crates/qd-prep/src/tssb_heldout.rs`.
   - Executes steps 1–6 of `campaign/natural-bug-tssb-heldout-preregistered.json` in exact order:
     strict boolean filter (`likely_bug && !comodified && in_function`), Python language admission
     (`qd-lang`), permissive project licence gate, train-repo & word 8-gram containment
     decontamination (threshold `0.5`), one row per project by `sha256(seed|project|commit_sha|file_path)`
     (`seed = 20261006`), and top-500 project cap by `sha256(seed|project_url)`.
   - Output directory must carry a held-out path marker (`heldout` / `held_out` / `held-out`).
   - Byte-deterministic: running twice produces identical `tssb-heldout.jsonl` and `manifest.json`
     SHA-256 digests.
2. **CodeReviewer Rust Converter (`qd-prep convert --pool codereviewer`)**:
   - Implemented in `crates/qd-prep/src/convert_codereviewer.rs` for `zenodo/CodeReviewer`
     (DOI `10.5281/zenodo.6900648`, `cc-by-4.0`).
   - Produces `pr.diff_quality`, `pr.review_comment_match`, and `pr.code_refinement` rows with
     secret/PII screening, repository-disjoint splitting, and target decontamination.
3. **Zero / Placeholder SHA-256 Rejection**:
   - `python/qd_data/target_manifest.py`, `crates/qd-preflight/src/train_data.rs`, and
     `python/qd_data/sources.py` reject all-zero (`0000...0000`) and `PENDING_SHA256_PIN` hashes.
   - All 10 entries in `data/targets/benchmark-targets-v1.json` and all 3 `zenodo/CodeReviewer`
     archive pins in `python/qd_data/sources.py` carry verified non-zero 64-character hex SHA-256
     digests.

## 4. Tiered Local-First Evaluation Protocol

Every reported benchmark claim names:
- Held-out set (`natural-bug-tssb-heldout-v2`)
- Exact sample size (`n`)
- Strongest local baseline
- Random seeds (`[20261219, 20261220, 20261221]`, ≥3 seeds)
- Mean and spread (std, min, max) across seeds
- Failing-before-change test references (`crates/qd-runtime/tests/pr_admission.rs`,
  `python/tests/test_lappi_pr_readiness.py`)

### Tier 1: Local-First Baselines (`tools/lappi_pr_benchmark.py`, $0.00 API spend)
Evaluates four local systems on the identical TSSB-3M held-out set across 3 seeds:
- **Lappi-PR (`Qwen3.5-2B-Base` calibrated decision runtime)**
- **Manvi** (local deterministic PR triage baseline)
- **Waylode** (local static diff heuristic baseline)
- **Char-n-gram linear control** (`docs/teacher-plan.md:126`)

Reported metrics per system and per seed:
- `defect_precision`
- `defect_recall`
- `hard_pr_abstention_rate`
- `latency_ms_mean` / `latency_ms_p95`
- `cost_per_pr_usd`

Outputs:
- Cryptographically chain-verified ledger: `ledger/lappi-pr-v1-local-baselines-2026-12-19.jsonl`
- Aggregate summary: `campaign/lappi-pr-v1-baseline-summary.json`

### Tier 2: Opt-In Paid-Model Comparison (`tools/lappi_pr_paid_benchmark.py`)
- Disabled by default.
- Requires **both** `--owner-approved-spend` and `LAPPI_PAID_BENCH_APPROVED=1` before any network
  call or paid API spend is permitted.
- When approval is absent, exits cleanly with code `0`, `status: "not_run"`, `network_calls: 0`,
  and `spend_usd: 0.0`.
- When approved by the owner, evaluates frontier API models on the identical held-out set and
  reports the exact same 5 metrics.

## 5. Readiness Checklist (`lappi-pr-eval-and-baseline-readiness`, 8/8)

1. Frozen versioned plan exists (`docs/lappi-pr-plan-v1.md`).
2. Pre-registration record exists (`campaign/lappi-pr-v1-preregistered.json`) with prior records untouched.
3. Base model pinned (`Qwen3.5-2B-Base`) with `Qwen3-8B` explicitly deferred to Phase 2.
4. `pr.*` runtime admission rules (`crates/qd-runtime/src/admission.rs`) and Manvi/Waylode caller
   contracts (`docs/caller-contract.md`) defined with `code.defect_class` intact.
5. Deterministic `qd-prep tssb-heldout` builder implemented and scoring protocol fixed in
   `campaign/natural-bug-tssb-heldout-v2-scoring-preregistered.json`.
6. All 3 `zenodo/CodeReviewer` archive pins and all 10 `data/targets/benchmark-targets-v1.json`
   hashes verified non-zero, with Rust converter wired in `qd-prep`.
7. Multi-seed local-first PR evaluation ledger (`≥3` seeds, mean + spread, strongest baseline)
   generated and chain-verified.
8. Opt-in paid-model comparison runner stays disabled with zero network spend without explicit
   owner approval.
