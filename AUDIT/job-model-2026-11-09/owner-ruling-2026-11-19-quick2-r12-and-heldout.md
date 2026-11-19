# Owner rulings for the successor quick2 after its synthetic gate passed, 2026-11-19

Asked by the lead session via AskUserQuestion (~20:10Z), after the gate report
(AUDIT/job-model-2026-11-09/lora-quick2-gate-2026-11-19/RESULT.md). Verbatim. These are the owner answers
campaign/job-model-lora-quick2-preregistered.json owner_answers_by_step names.

1. **Q:** Ruling 12 for the successor (quick2): may redacted Vani train rows (agreed pool, train split, the four career.jd slots) go to one Colab VM under EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS? Security impact: re-widens ruling 12 for this arm only: posting text, rule-redacted (employer names, titles and locations as posted), plus labels, on a Google VM; held-out, val, owner labels, signatures and the target summary still never leave; rows deleted before stop.
   **Options offered:** "Yes, quick2 only" (Write the door constant for this exception (failing test first, security-impact statement), then the train export.); "No" (No Vani row moves; the arm ends at its synthetic gate.)
   **Owner chose:** "Yes, quick2 only"

2. **Q:** role_fit and titles/locations: role_fit labels were read under your target summary (the summary itself never travels), and titles/locations travel unredacted as posted. What may travel?
   **Options offered:** "As registered" (All four slots, titles and locations as posted (the registered render).); "Drop role_fit" (Three slots only (sponsorship, work_mode, seniority); recorded as a dated amendment before export.); "Hold" (Decide later; nothing travels meanwhile.)
   **Owner chose:** "As registered"

3. **Q:** Held-out: may the successor have one held-out read per test set (test_time, test_employer) on the Mac, after its frozen row, via a new J1 supplement key?
   **Options offered:** "One read" (Add amendment_2026_11_19_lora_quick2_supplement to J1; the read happens only after the frozen row.); "Val only" (No held-out read; the arm reports on val only.)
   **Owner chose:** "One read"

## Security-impact statement (as put to the owner in question 1)
Re-widens ruling 12 for job-model-lora-quick2 only: redacted Vani train rows of the four career.jd slots (posting text rule-redacted;
employer names, titles and locations as posted) and their labels go to one Colab VM under EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS.
Held-out, val, heldout_owner, owner labels, posting-door signatures, the events snapshot, posting keys, teacher readings and the target
summary still never leave the Mac. Rows are deleted from the VM before session stop. No adapter is published.

## Second set (same session, ~20:10Z), verbatim

1. **Q:** Merge branch wave3/quick2-gate into main (fast-forward, no push)? It holds the gate code (exporter and driver tables, gate-rows scope, MPS fallback, per-slot verdict), the amendment, ledger rows, the gate report and your rulings.
   **Owner chose:** "Merge, no push"

2. **Q:** The HF dataset lappi-decision-data-2026 holds 79 files that exist only there, including held-out and val files from an old code-pool build (pool/.build-b/.../heldout.json, val.json). What should happen to it?
   **Owner chose:** "Restore, then delete"
