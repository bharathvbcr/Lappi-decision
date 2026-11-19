# HANDOFF: next wave after the J5 stop: successor registration, attribution, door, synthetic gate (2026-11-19)

## Measured
- **Attribution** (ledger/cuda-fla-attribution-quick-2026-11-19.jsonl; AUDIT/job-model-2026-11-09/cuda-attribution-2026-11-19/RESULT.md):
  quick, no pass bar. The 1.42e-3 fp32 CUDA-vs-ojas gap goes away when only fla's chunk_gated_delta_rule is replaced by the torch
  reference (3.1e-6, 0 flips); TF32 matmul was already off.
- **quick2 synthetic gate: PASS** (ledger/job-model-lora-quick2-2026-11-19.jsonl, verdict row 27a96f1b;
  AUDIT/job-model-2026-11-09/lora-quick2-gate-2026-11-19/RESULT.md). CUDA (fla, bf16, TF32 off) vs Mac MPS (torch reference, bf16),
  letter argmax on 3,844 fresh synthetic rows: role_fit 4/1099 flips (allowed 5), sponsorship 0/931, work_mode 0/779, seniority 0/1035.
  Gate adapter: train row 9c921c1c, 50 steps, 2538 tok/s. All three run rows carry trainer_sha256 8db80584 = tools/job_lora_run.py at 777406ff.
- **HF archives:** lappi-decision-build-2026 restored (hash-verified) and deleted; lappi-decision-data-2026 inspected only: 79 HF-only
  files including held-out/val (GAP-DATA-HF-ARCHIVE-HOLDS-HELDOUT-OFF-MAC-2026-11-19). qd-campaign-archive-2026 uninspected.

## Changed
- main fast-forwarded to c41cd879 (j5/integrate, wave2/attribution, the door's stopped-exception refusal and its test fix). **Not pushed**
  (40 ahead of origin at 19:11Z).
- Branch wave3/quick2-gate (worktree build/wt-j5), **not merged**: Fable's readings ruling (411b21b6), the record-only amendment with the
  gate-row pins (b3a37d53), the gate code (b0019532: exporter and driver closed tables of two registrations, gate-rows scope, TF32 read-back,
  MPS fp32 fallback on a library exception only, per-slot integer verdict, compare-gate once), two test fixes (777406ff, c6931a7a),
  ledger rows and the gate report.
- Owner rulings verbatim: owner-reply-2026-11-19-next-wave.md, owner-ruling-2026-11-19-next-wave.md,
  owner-ruling-2026-11-19-after-attribution.md. Fable rulings verbatim: fable-ruling-2026-11-19-successor-and-attribution.md,
  fable-ruling-2026-11-19-quick2-gate-readings.md.

## What the gate does not show
- role_fit passed one flip under its bound (4 vs 5).
- The gate rows come from the same synthetic generator the 50-step adapter trained on; agreement on real postings, or on the 91-line val
  sets, is not bounded by it. It is synthetic, quick, and cannot promote anything.

## Open
- **Owner answered (20:10Z, AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-quick2-r12-and-heldout.md):** R12 "Yes, quick2 only";
  role_fit and titles/locations "As registered"; held-out "One read"; merge wave3 (done: main at 9bb8219c, not pushed);
  lappi-decision-data-2026 "Restore, then delete" (done; gap closed). qd-campaign-archive-2026 remains uninspected.
- **Next lane: the training phase, not built yet.** In order, each with tests that fail first:
  1. the door constant for EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS in qd-preflight (security-impact statement from the ruling file);
  2. a quick2 train scope in the exporter and the driver (agreed train rows + J4 floor, as registered);
  3. the J1 supplement key amendment_2026_11_19_lora_quick2_supplement (committed alone);
  4. the Mac scoring mode (val, then the frozen row, then one held-out read per test set).
- **Budget:** the gate adapter ran at 2538 tok/s (short rows); at that rate a seed is about 10.8 h, so three seeds exceed the
  registered 27 h; the registration stops the arm after seed 0 if seed 0's rate projects past 27 h. The cap is not raised.
- Push main: owner's call.

## First command for the next lane
```
jq -c 'select(.kind=="job-model-lora-quick2-gate-verdict") | {gate, per_slot}' ledger/job-model-lora-quick2-2026-11-19.jsonl
```
(on branch wave3/quick2-gate, worktree build/wt-j5)
