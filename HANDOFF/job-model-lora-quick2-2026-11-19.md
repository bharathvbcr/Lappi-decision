# HANDOFF: next wave after the J5 stop (successor registration, attribution diagnostic), 2026-11-19

## Measured
- ledger/cuda-fla-attribution-quick-2026-11-19.jsonl: started c8a8b86e, arms 9c7d89ae, 20ef65b6, 3078d810, 1c4ac25c, b57885e3, c2f2ae59, cdf905b4, ended 5bb682cb, then the Mac compare row.
  All quick, no pass bar. 7/7 arms completed on one A100. a1 = J5 701b8629 bit for bit; noise floor 0. Only chunk_gated_delta_rule on the
  torch reference: 3.1e-6 from ojas, 0 flips; only the conv: 1.40e-3, 4 flips; TF32 on: +9.2e-4. Report:
  AUDIT/job-model-2026-11-09/cuda-attribution-2026-11-19/RESULT.md.
- Merge gates for j5/integrate at ae2982ec (clean worktree, mac_heavy): AUDIT/job-model-2026-11-09/j5-merge-2026-11-19/gates-ae2982ec.txt.
- HF archive check, restore and deletion: AUDIT/job-model-2026-11-09/hf-archive-check-2026-11-19/RESULT.md.

## Changed
- Owner reply and rulings: AUDIT/job-model-2026-11-09/owner-reply-2026-11-19-next-wave.md (18ca3862),
  owner-ruling-2026-11-19-next-wave.md; Fable's rulings verbatim: fable-ruling-2026-11-19-successor-and-attribution.md (44aa44d4).
- main fast-forwarded 188f9a33 -> b87e082b (j5/integrate: door, exporter, driver, J5 stop record). **Not pushed** (main is ahead of origin).
- 8e7157b6 campaign/job-model-lora-quick2-preregistered.json + data/synth/career-floor-lora-quick2-gate-2026-11-19.json (gate committed
  before any attribution number). ae2982ec campaign/cuda-fla-attribution-quick-preregistered.json.
- Branch wave2/attribution (worktree build/wt-j5), not merged: f8a34841 J5 driver refuses its stopped registration in every model mode;
  tools/cuda_attribution_run.py with tests (fail first, pass after: AUDIT/.../cuda-attribution-2026-11-19/tests-fail-first-and-pass.txt;
  7 passed on the A100 too); e5d22c38 the run's ledger rows and report.
- HF dataset Bharathvbcr/lappi-decision-build-2026 deleted after a hash-verified restore into build/ (GAP-JOB-HF-ARCHIVE-… closed).

## Open
- **Owner, before the successor's gate is built:** the attribution forecasts that the successor's CUDA (fla) vs Mac (torch reference)
  comparison differs at about 1.4e-3 at fp32 (bf16 unmeasured). Proceed to the synthetic gate as registered, or end the successor arm.
  The gate, bound (0.995 per slot) and dtype are not changed by these numbers (rule 2; any change is a third registration).
- If proceeding (Fable's order, step 7): exporter gate-rows scope with its own pin and tests; driver registration table admitting
  job-model-lora-quick2 (J5 stays stopped) with a per-slot comparison; generate the gate rows (qd-prep job-floor with the committed config,
  filter J4 floor contexts); Mac ml-venv environment row; then one CUDA gate-adapter + logits session and one MPS forward.
- **Owner, before any Vani row for the successor:** R12 scope naming EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS; role_fit labels and
  titles/locations; the held-out read. lappi-decision-data-2026 and qd-campaign-archive-2026 are uninspected.
- Gaps: GAP-J5-NEXTWAVE-NAV-GITPULSE-DEFERRED-NO-WT-INDEX-2026-11-19, GAP-J5-ORDERING-RULING-NAV-NO-WT-STORE-GITPULSE-DEFERRED-2026-11-19.
- Merge wave2/attribution to main and any push: owner's call.

## First command for the next lane
```
jq -c 'select(.kind=="cuda-attribution-compare") | .vs_reference | map_values(.max_row_rel_l2)' ledger/cuda-fla-attribution-quick-2026-11-19.jsonl
```
(on branch wave2/attribution, worktree build/wt-j5)
