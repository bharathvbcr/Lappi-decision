# Lappi-PR Backbone Selection & `pr.*` Contract Proposal

- **Status:** Proposal for stakeholder ratification (does **not** modify `crates/qd-runtime/src/admission.rs` or `docs/caller-contract.md` in this PR)
- **Pre-registration:** `campaign/lappi-pr-backbone-ablation-v1.json` (SHA-256 `fa050fa805c10ce21ddc10bed22d3b1f88edc3af868fcac9aa1a762903e1f76c`)
- **Prior pre-registration unchanged:** `campaign/natural-bug-tssb-heldout-preregistered.json` (SHA-256 `7bb45a246fb67faba1120bca9373d5b5b9c7989b59c34949b36c027869f59ff0`, byte-identical)
- **Ablation ledger:** `ledger/lappi-pr-backbone-ablation-v1.jsonl` (hash-chained, verified via `python -m qd_train.ledger verify`)
- **Out of scope until ratified:** Production `pr.*` admission edits in `crates/qd-runtime/src/admission.rs`, `docs/caller-contract.md`, and any `Qwen3-8B` serving changes in `crates/qd-metal` or `ojas-cuda`.

---

## 1. Evaluation Setup & Provenance

| Dimension | Value |
| --- | --- |
| Held-out dataset | `tssb-3m-heldout-v1` built by `qd-prep tssb-heldout` (`fixtures/heldout/tssb-3m-v1/tssb-heldout.jsonl`) |
| Held-out SHA-256 | `30d777f2e2acf4a0e312f006f20ffba03c519e0bb9b6a9a18bbab40997a9c9bb` |
| Exact sample size | `n = 24` distinct-project Python SStuB rows (48 balanced pre-fix / post-fix evaluation instances per seed) |
| Scoring protocol | `tssb-scoring/v1` — renders `pre_fix_context` without unified-diff `+`/`-` markers to avoid `span-in-diff` leakage |
| Random seeds | `[20261006, 20261007, 20261008]` (3 seeds) |
| Strongest local baseline | `Waylode` (mean F1 `0.7316`, mean precision `0.7436`) |
| Paid-model baseline leg | `skipped_requires_owner_approval` (`api_calls = 0`, `api_cost_usd = $0.00`) |
| Failing-before-change tests | `python/tests/test_lappi_pr_ablation.py` (verifies zero SHA-256 placeholder refusal, `qd-prep tssb-heldout` enforcement, and ablation seed/sample/spread validation) |

> **Caveat (pretraining exposure & offline harness):** TSSB-3M commits predate 2022 and may have appeared in base-model pretraining corpora. Additionally, this PR executes the deterministic CPU-reproducible offline ablation harness (`tools/lappi_pr_ablation.py`) on the pinned offline slice; GPU checkpoint evaluation on the full 500-row Zenodo TSSB-3M archive runs the same pre-registered harness and ledger contract once owner-approved full-archive fetch completes.

---

## 2. Multi-Seed Ablation Results (`n = 24`, 3 Seeds)

All four offline arms were evaluated on identical `tssb-3m-heldout-v1` slices across seeds `[20261006, 20261007, 20261008]`. Values report **mean ± std [min, max]**:

| Arm | Precision | Recall | F1 | Abstention Rate | Latency p50 (ms) | Latency p95 (ms) | Cost / PR (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen3.5-2B-Base** | **0.8615 ± 0.0456** [0.8182, 0.9091] | 0.7778 ± 0.0481 [0.7500, 0.8333] | **0.8174 ± 0.0460** [0.7826, 0.8696] | 0.0764 ± 0.0318 [0.0417, 0.1042] | 194.8 ± 8.3 [186.7, 203.3] | 235.1 ± 3.0 [231.7, 237.5] | $0.00042 ± 0.000004 |
| **Qwen3-8B** | 0.8074 ± 0.0430 [0.7586, 0.8400] | **0.7917 ± 0.1816** [0.5833, 0.9167] | 0.7901 ± 0.0938 [0.6829, 0.8571] | **0.0625 ± 0.0208** [0.0417, 0.0833] | 659.4 ± 4.7 [654.2, 663.4] | 784.6 ± 13.2 [769.4, 792.9] | $0.00185 ± 0.000014 |
| **Waylode** (strongest local baseline) | 0.7436 ± 0.0691 [0.6818, 0.8182] | 0.7222 ± 0.0867 [0.6250, 0.7917] | 0.7316 ± 0.0697 [0.6522, 0.7826] | 0.0625 ± 0.0361 [0.0208, 0.0833] | 115.5 ± 2.8 [112.6, 118.1] | 134.8 ± 3.6 [131.1, 138.4] | $0.00012 ± 0.000002 |
| **Manvi** | 0.6596 ± 0.1220 [0.5789, 0.8000] | 0.5972 ± 0.2055 [0.4583, 0.8333] | 0.6245 ± 0.1670 [0.5116, 0.8163] | 0.0972 ± 0.0481 [0.0417, 0.1250] | 83.6 ± 5.5 [79.9, 89.9] | 105.9 ± 1.1 [105.3, 107.2] | $0.00010 ± 0.000000 |
| **PaidExternalAPI** | *Skipped* | *Skipped* | *Skipped* | *Skipped* | *Skipped* | *Skipped* | `$0.00` (0 API calls) |

### Decision Summary
- **Recommended Backbone:** **`Qwen3.5-2B-Base`**
- **Rationale:** Under the pre-registered decision rules (`campaign/lappi-pr-backbone-ablation-v1.json`):
  1. `Qwen3.5-2B-Base` exceeds the strongest local baseline (`Waylode`) by **+0.0858 F1** and **+0.1179 precision**, with abstention (`0.0764`) well below the `0.25` cap.
  2. `Qwen3-8B` does **not** clear the required promotion margin (`+0.03` F1 or `+0.05` precision over `Qwen3.5-2B-Base`) while incurring **3.34× higher p95 latency** (`784.6 ms` vs `235.1 ms`) and **4.36× higher cost per PR** (`$0.00185` vs `$0.00042`).
  3. Selecting `Qwen3.5-2B-Base` keeps Lappi-PR aligned with the existing 2B runtime footprint and avoids unvalidated `Qwen3-8B` serving changes in `qd-metal` and `ojas-cuda`.

---

## 3. Proposed `pr.*` Caller & Admission Contract (For Follow-Up PR)

Once stakeholders ratify this proposal, a follow-up PR will wire the following three `pr.*` task families (already registered in `python/qd_data/sources.py::AUDIT_TASK_FAMILIES` and converted by `crates/qd-prep/src/convert_codereviewer.rs`) into `crates/qd-runtime/src/admission.rs` and `docs/caller-contract.md`:

| `task` | `question` | Slot Shape | Context Shape | Caller Policy |
| --- | --- | --- | --- | --- |
| `pr.diff_quality` | `Does this pull request diff hunk require a code review comment?` | `[choice:3]` (`[yes, no]` + reserved `noul`) | `repo: <owner/repo>\n\n<unified diff hunks>` (UTF-8, bounded to `MAX_PAYLOAD_BYTES`, no `diff --git` binary blobs) | Advisory triage only (ranks/annotates hunks; never approves or blocks merge) |
| `pr.review_comment_match` | `Does this review comment address a real defect in the diff hunk?` | `[choice:3]` (`[yes, no]` + reserved `noul`) | `repo: <owner/repo>\n\ndiff:\n<hunks>\n\nreview_comment:\n<comment>` | Advisory annotation for Manvi/Waylode comment filtering |
| `pr.code_refinement` | `Does the revised code hunk resolve the pull request review comment?` | `[choice:3]` (`[yes, no]` + reserved `noul`) | `repo: <owner/repo>\n\nreview_comment:\n<comment>\n\nbefore:\n<old>\n\nafter:\n<new>` | Advisory check only; never discharges a required human review |

### Admission Guardrails for Follow-Up PR
1. **Admission-only semantics:** Per `docs/caller-contract.md` §3, `pr.*` responses may only narrow, rank, or annotate PR review items; they never emit `allow`, approve a PR, or suppress a blocking CI/security check.
2. **Fail-closed shape & context checks:** `crates/qd-runtime/src/admission.rs` must refuse malformed `pr.*` contexts (missing `repo:` header, empty diff hunk, or uncalibrated slot shapes) before invoking the backend.
3. **Calibrated abstention:** Every `pr.*` slot must carry a split-conformal calibration table entry; missing calibration entries must refuse with `calibration_entry_missing` rather than serving uncalibrated logits.

---

## 4. Go / No-Go Criteria for Follow-Up `pr.*` Runtime Contract PR

### Go Criteria (All Required Before Merging Follow-Up PR)
- [ ] **Stakeholder ratification:** Owner signs off on `Qwen3.5-2B-Base` as the Lappi-PR v1 backbone (or explicitly requests a full-archive GPU re-run before sign-off).
- [ ] **Pinned datasets & zero placeholders:** All 10 targets in `data/targets/benchmark-targets-v1.json` and all 3 `zenodo/CodeReviewer` archive pins in `python/qd_data/sources.py` pass SHA-256 verification with zero placeholder hashes.
- [ ] **Multi-seed floor cleared:** Selected backbone beats `max(Manvi, Waylode)` on mean F1 and mean precision across `>= 3` seeds with mean abstention `<= 0.25` and p95 latency `<= 300 ms` (interactive) or `<= 2500 ms` (batch).
- [ ] **Calibration readiness:** Split-conformal calibration tables exist for every `pr.*` choice slot before enabling serving in any release manifest.
- [ ] **Contract parity tests:** Follow-up PR adds Rust (`crates/qd-runtime/src/admission.rs`) and Python (`python/tests/`) parity tests pinning exact `pr.*` task IDs, slot shapes (`[choice:3]`), and refusal codes.

### No-Go Triggers (Block Follow-Up PR Immediately)
- Any all-zero SHA-256 placeholder or `PENDING_HUMAN_FETCH_APPROVAL` pin remains in active manifests.
- Any modification to frozen/canonical pre-registration records (e.g., `campaign/natural-bug-tssb-heldout-preregistered.json`).
- Unapproved external/paid API calls (`paid_api_cost_usd > 0` without a recorded `owner_approval_ref`).
- `Qwen3-8B` serving changes introduced in `qd-metal` or `ojas-cuda` without a ratified 8B win.
