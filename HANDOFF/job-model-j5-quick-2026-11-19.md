# HANDOFF: job-model J5 quick LoRA arm, 2026-11-19

## Measured (ledger/job-model-j5-quick-2026-11-19.jsonl, all quick)
- f553a0b6 smoke-parity bf16 (registered): 89 fixed-probe top-1 flips vs features/2b/floor/vec.f32,
  max row rel-L2 1.31e-2 -> **the registered stop condition is met; the arm stops.**
- 701b8629 smoke-parity fp32 (diagnostic): 4 flips, max row rel-L2 1.42e-3.
- 01430a82 50 LoRA steps on the synthetic floor (bf16): completed; adapter 6058d628.
- 4a8405f5 CUDA letter logits with that adapter. Step 4 (MPS vs CUDA): not run.
- Verdict row: kind job-model-j5-quick-smoke-verdict. Report: AUDIT/job-model-2026-11-09/j5-smoke-2026-11-19/SMOKE.md.

## Changed (branch j5/integrate, not merged, not pushed)
e6493129/baf730a9 door; 55a4a853 exporter; 39743eea driver; 10ff29eb setup; a130c893 CUDA tests;
1ece6394 parity-floor scope; 4b0533f6 rustfmt; 2edfec4b test scratch-dir fix; f177052e Cargo.lock and
Mac verification logs; then the smoke AUDIT and ledger commit.
Verified: door tests fail 9/26 before, pass after; qd-preflight and qd-heads all pass on the Mac;
driver pytest passes on the Mac (49) and in the pinned env on an A100 (47 passed, 2 skipped).

## Open
- Fable's recommendation (AUDIT/job-model-2026-11-09/j5-smoke-2026-11-19/fable-ruling-2026-11-19.md):
  the stop stands and counts; default is to end the J5 quick arm. A further LoRA quick arm needs a
  fresh owner yes for a separately named registration whose gate is the unread CUDA vs Mac torch-MPS
  letter-argmax comparison, today's numbers disclosed, a bound not derived from them, and the fp32
  fla-vs-reference gap attributed on the VM first (TF32 is neither set nor recorded by the driver).
- The stop needs a human ruling before anything else in J5 runs. A gate is read-only (rule 2): any
  change to the flip condition (for example margin-aware, or against a CUDA fp32 reference, or a
  re-extracted reference) is a new pre-registration written before its result is read, not an edit.
- Owner questions from 2026-11-19 still open: the HF archive (delete or ratify), whether the ruling-12
  amendment is standing, whether role_fit labels and titles/locations may travel, the one held-out read.
- No Vani row has left the Mac. The train export (qd-heads j5-export with --pool-report/--agreed-rows)
  has not been run.

## First command for the next lane
```
jq -c 'select(.kind=="job-model-j5-quick-smoke-verdict")' ledger/job-model-j5-quick-2026-11-19.jsonl
```
(on branch j5/integrate, worktree build/wt-j5)
