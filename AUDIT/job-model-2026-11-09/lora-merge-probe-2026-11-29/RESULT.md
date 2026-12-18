# lora-merge probe, torch half: FAIL (2026-11-29)

Registration: campaign/lora-merge-probe-2026-11-29-preregistered.json (543a9b21, committed alone before any forward).
Code: tools/lora_merge_probe.py at 14e28a79. Ledger: ledger/lora-merge-probe-2026-11-29.jsonl (three rows: val set, gate set,
verdict). Run log: run.txt (under tools/mac_heavy.sh; lock held 02:43:37Z-03:25:29Z after a 31 min wait).

## Verdict: fail (as registered; rule 2, not re-read)
- Harness check held: arm U's val logits equal the pinned quick2 val forward byte for byte (d2aee7d6...), so both arms ran
  the scorer's exact path.
- val (91 rows per slot, bound 0 flips each): role_fit **1 flip** (over), seniority 0, sponsorship 0, work_mode 0.
- gate (3,844 synthetic rows; bounds 5/5/4/3): 0 flips on every slot.
- Per the registration's "meaning.fail": the bf16 merge is not accepted as the serve form of this adapter. The options it
  names are an F32 store of the adapted linears with a qd-metal change, or a runtime LoRA path in qd-metal; neither is built.

## What the numbers say beyond the verdict (descriptive, not a re-reading)
- The flip is val row 12 (role_fit, k 5): U picked option 2 with a top-2 log-probability margin of 0.245; M picked
  option 4 with a margin of 0.031. A near tie moved.
- 1 flip in 4,208 compared rows overall (val 364 + gate 3,844). Mean |d log p| per slot 0.017-0.030; max 0.51 (val work_mode,
  no flip).
- The registration stated the limit up front: at 91 rows per slot the val bound allows no flip.

## Not shown
- Nothing about qd-metal (the second half was never registered and is moot for the bf16 form).
- One adapter (seed 0, epoch 3). No label was read; no held-out test set was read.
