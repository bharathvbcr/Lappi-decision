# Owner ruling, 2026-11-28: the v2 promotable LoRA arm on Colab

Verbatim sequence (chat):
1. "ask fable which path for v2": Fable ruled path B (fable-ruling-2026-11-28-v2-path.md).
2. "my pre-traininig alone is taking 1 month"
3. "run on colab." (owner-reply-2026-11-28-run-on-colab.md)
4. The lead put four questions (an AskUserQuestion modal timed out unanswered after 2 h; the same four were then put in chat):
   Q1 register a promotable full-recipe 2B LoRA arm though J4's refuter reads "not pursued (underpowered)";
   Q2 security impact: redacted agreed Vani train rows to a Colab A100 for a promotable arm, this arm only;
   Q3 epoch: select on val (3 epochs) or one epoch (ruling 13);
   Q4 credit cap: 60 or 100 units.
5. Owner: "proceed"

## The lead's reading (vetoable; not the owner's words)
- Q1: yes, register it. Q3: select on val, registered up front as a dated departure from ruling 13. Q4: 60 units (the lower cap).
- Q2: read as yes from "run on colab." plus "proceed", but **not treated as in force**. This widens ruling 12 for a run that can
  promote (a security change), and the repo's precedent (2026-11-19, "Next wave") did not read a terse reply as a yes. No real row
  is exported or uploaded until the owner gives one explicit line on Q2 when the pre-registration draft is shown.

## Pre-checks run 2026-11-29 (read-only)
- Train rows on disk: build/job-model-2026-11-09/lora-quick2/train/rows.jsonl sha256 b0c7254a... and manifest.json c6f8c092...
  equal the quick2 export row (ledger/job-model-lora-quick2-2026-11-19.jsonl, kind job-model-lora-quick2-export, rows_scope train). [verified]
- Serve path: qd-metal has no LoRA adapter loader. Its only adapter-like input is the D17 answer-row delta
  (crates/qd-metal/src/weights.rs:261-290, compose_answer_row :421). rg -uu over crates/qd-metal and crates/qd-runtime finds no LoRA
  A/B load or merge. DevMap search "lora" was truncated (24 of 819 shown), so this is rg-derived, not graph-confirmed
  (GAP-V2-COLAB-ARM-QD-METAL-NO-LORA-SERVE-PATH-2026-11-29). The v1 open item "LoRA checkpoint converter: not started"
  (docs/lappi-v2-plan-2026-10-20.md section 10) still applies. A candidate that cannot be served cannot be shadowed, so no Colab
  unit is spent before a serve path exists and agrees with the MPS scorer on val.
