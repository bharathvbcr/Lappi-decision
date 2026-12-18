# Fable ruling, 2026-11-28: which path for v2

Asked by the lead on the owner's instruction ("ask fable which path for v2"); model claude-fable-5-2, read-only subagent.
Paths put to Fable: A (J6: shadow the J4 2B heads), B (new pre-registered full-recipe LoRA aimed at promotion),
C (more owner labels first), D (Gemma bake-off first). Fable's reply, verbatim:

---

**Ruling: B, as a new registration. Do not shadow the J4 heads, and file no per-slot owner label until a full-recipe LoRA candidate is frozen and shadowing.** A is rejected; C and D are rejected as stated.

**Why**
- **The J4 heads are weak on held-out, on J4's own non-quick rows.** 2B arm c macro-F1 is 27–43 on every cell of both test sets (`ledger/job-model-j4-2026-11-13.jsonl`, the four `job-model-j4-heldout-metrics` rows); val was about 0.66 (HANDOFF). On work_mode, zero-shot arm d (53–65) is numerically above the trained head (24–43) on every cell. J4 itself read trained-vs-zero-shot as "undetermined" (`HANDOFF/job-model-j4-2026-11-13.md:22`). [verified]
- **Label windows are single-use.** Two fixed 100-posting windows; a label counts only if the shadow reading existed first, and a closed non-promotable window is final (`Vani/internal/eval/windows.go:36-39,258-269`). Backfill skips any slot that already holds a shadow reading (`Vani/internal/pipeline/shadowbackfill.go`, RecordShadows comment). So A spends all 200 labels on the heads. [verified]
- **C cannot work as stated.** Labels made before a shadow is on are never filed. The J4 "underpowered" flag is a seed-floor cap (`campaign/job-model-preregistered.json:106`), so owner labels do not fix it. [verified]
- **Nothing is in place on the Vani side.** 32 owner labels, all `would_apply`, zero per-slot; no `windows.json`; live `decide` config has no `shadow` or `lappi` key. [verified at the default state dir; a `VANI_STATE_DIR` override is unchecked]
- **quick2 is motivation only (rule 8).** LoRA minus arm c on test_employer is +35 to +49 points, interval lower bounds +16 to +40, sign +++ (ledger line 25). Caveats: one cell, teacher-referenced, eval text raw against redacted train text. [verified]
- **D:** ruling 10 puts d1-ultra retirement on Qwen first (`docs/lappi-v2-plan-2026-10-20.md:67-69`), and P0b needs ≥30 held-out labels that do not exist per slot.

**What must happen first, in order**
1. Owner: "Register a new full-recipe 2B LoRA arm although J4's refuter reads 'not pursued (underpowered)' (prereg:109)? yes/no." The J4 verdict stands and is not re-read.
2. Owner: "May this arm train on one Colab A100 on redacted agreed rows and still count as promotable, amending ruling 12 beyond 'quick2 only'? yes/no." Colab is about 3.1 A100-h for three seeds (HANDOFF lines 12-18). If no, a promotable Mac trainer comes first: `tools/job_lora_run.py` is quick-only and `GAP-BACKLOG-1108-QD-TRAIN-METAL-UNBUILDABLE…` is open. The 37 h/seed figure is arithmetic, not measured.
3. Owner: "Ruling 13 says one epoch; quick2 froze epoch 3. Register epoch selection on val? yes/no."
4. Pre-registration committed alone. It names the scorer cap or sharding up front (test_time needs at least 13 h per adapter), both test sets, same-text evaluation, and d1-ultra and arm d as baselines.
5. Ledger rows that pass chain verification; the owner's acceptance of the baseline substitute covered quick2 only.
6. Adapter serve path with a parity row and a measured latency row. `qd-metal/src/weights.rs` has LoRA compose code (found with `rg -uu`); whether it loads this adapter is unverified.
7. Commit d1 eval amendment 2 (still a draft) before any per-slot label is read.
8. Then Vani: `decide.shadow: lappi`, `shadow_every: 1`, labels through `vani label --window`, `Verdict()` in both windows.

**Gaps:** blocking B are J-TRACK-LEDGERS, CARGO-SHARED-TARGET (fresh target per worktree), and on the Mac route only L2-LORA-TRAINER, LORA-FT-ROW and MAC-HEAVY-LOCK. OJAS-PIN-4123DFB and W2D-V6-SCAN are v1-era and block neither path. [inferred]

**What would change this**
- d1-ultra scoring at or below arm c on the same cells; no committed number exists (comparator records are never committed). Then A is worth its labels.
- The full-recipe arm failing to hold its gap over arm c and d on both sets.
- A Vani change that lets a second shadow be paired on filed postings.

**Rules touched:** 2 (refuter and `Verdict()` thresholds unchanged; sponsorship may never reach 10 discordant), 3 (held-out and owner labels never reach Colab), 4 (single GPU under $20, but ruling 12 needs the owner), 5, 7 (shadow only), 8 (quick2 adapters are not the candidate), 10.

**Corrections to the lead's brief**
- The three quick2 items and the merge were answered on 2026-11-25: "Yes", "Yes, both", "Merge, no push" (`AUDIT/job-model-2026-11-09/owner-ruling-2026-11-25-quick2-heldout-vetoes-and-merge.md`). wave3 is an ancestor of main.
- Local `origin/main` equals main (0/0, no fetch), which does not match "no push" with main 55 ahead. Check it.

**Navigation:** DevMap answered for Lappi (fresh, generation 4414, `walk_incomplete` on partial parses). Waylode insights: collisions ok, 5 worktrees, 0 overlaps. Vani was read with rg and direct file reads, not graph-confirmed. I am read-only, so this is owed as `GAP-V2-PATH-RULING-VANI-NAV-RG-ONLY-2026-11-28`. Colab balance and host load were not re-checked.
