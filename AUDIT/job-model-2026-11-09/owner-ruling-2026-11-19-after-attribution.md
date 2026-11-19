# Owner rulings after the CUDA attribution diagnostic, 2026-11-19

Asked by the lead session via AskUserQuestion (answered ~17:23Z), after the attribution report
(AUDIT/job-model-2026-11-09/cuda-attribution-2026-11-19/RESULT.md) and HANDOFF/job-model-lora-quick2-2026-11-19.md. Verbatim.

1. **Q:** The attribution shows the CUDA (fla) vs torch-reference gap is the fla chunk kernel. On the random probe, fp32 fla vs reference agrees at 0.99975 (above the gate's 0.995); J5's bf16 vs fp32 was 0.9944 (below). The successor's real gate (bf16 both sides, letter argmax, CUDA vs Mac MPS) is unmeasured. What next for the successor arm?
   **Options offered:** "Build the gate" (Write the gate-rows export scope, the driver table and the per-slot comparison (tests first), generate the fresh rows, then one CUDA session and one MPS forward. Gate stays as registered (0.995 per slot).); "End the successor" (Stop here; record the arm as ended by the owner before its gate. No Vani row ever moves.)
   **Owner chose:** "Build the gate"

2. **Q:** Merge branch wave2/attribution into main (fast-forward; no push)? It carries the J5 driver's stopped-registration refusal, the attribution tool, ledger and report.
   **Options offered:** "Merge, no push" (Re-run the driver and attribution tests under mac_heavy on a clean checkout, then fast-forward main.); "Hold" (Leave it on the branch.)
   **Owner chose:** "Merge, no push"

3. **Q:** The door and exporter still admit the stopped J5 exception (EXC-2026-11-19-J5-COLAB-TRAIN-ROWS). Should the door refuse it now? (Security change: narrows access only.)
   **Options offered:** "Refuse it" (Add a stopped-exception refusal to qd-preflight's pool_policy with a failing-first test and a security-impact note.); "Leave as is" (The driver refusal (once merged) is the only stop.)
   **Owner chose:** "Refuse it"

4. **Q:** The second HF dataset lappi-decision-data-2026 (126 files, 2.3 GB of data/ that its note says were removed locally) is uninspected. What should I do?
   **Options offered:** "Inspect only" (List its files and check each against the Mac by hash; report; delete nothing.); "Restore, then delete" (Same as the build archive: restore what is HF-only, verify every hash, then delete the dataset.); "Leave it" (Don't touch it now.)
   **Owner chose:** "Inspect only"

## Scope as the lead session reads it
- **Successor:** build job-model-lora-quick2's synthetic gate exactly as registered (tests first); the gate's bound, rows rule and
  dtype are unchanged. No Vani row moves; the R12 / role_fit / held-out questions stay open until a gate result exists.
- **Merge:** wave2/attribution to main by fast-forward after its tests re-run on a clean checkout under mac_heavy; no push.
- **Door:** qd-preflight refuses EXC-2026-11-19-J5-COLAB-TRAIN-ROWS as a stopped exception, with a failing-first test and a
  security-impact statement (narrows access only).
- **Data archive:** list lappi-decision-data-2026 and check each file against the Mac by hash; report; delete nothing.
