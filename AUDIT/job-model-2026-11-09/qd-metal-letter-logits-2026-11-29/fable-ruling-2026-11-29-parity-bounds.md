# Fable ruling, 2026-11-29: bounds for the qd-metal kernel-parity probe

Asked by the lead (the owner's "continue" on the plan in AUDIT/job-model-2026-11-09/qd-metal-lora-plan-2026-11-29.md); model claude-fable-5-2, read-only subagent. Put to Fable: the draft registration draft-registration.json in this directory (its OPEN_FOR_FABLE block). Fable's reply, verbatim:

---

**Ruling (Fable, 2026-11-29).** W = `/Users/bharath/Code/research/Lappi-decision/build/wt-v2-merge`. The draft is not committable yet: arm Q names a binary that does not exist, and no code is pinned.

**1. bound_C1: option (i).** Gate per slot flips <= floor(0.005n), i.e. 5/5/4/3; val reported, unbounded. The quick2 gate kept val out because 91 x 0.005 is under one flip (W/campaign/job-model-lora-quick2-preregistered.json:55,68, verified). Condition: plan step 6b currently says "the per-slot flip bound as in the merge probe" (W/AUDIT/job-model-2026-11-09/qd-metal-lora-plan-2026-11-29.md:47, verified). It must take this same bound, or a "go" here sends runtime LoRA into a gate with val 0.

**2. gap_rule: amend.**
- Drop the flips clause. One flip from one run cannot separate 1 from 2.
- Criterion: on gate, row-weighted pooled mean |dlogp| of Q vs T >= the pinned U-vs-M constant. That constant is 0.020462 (computed from W/ledger/lora-merge-probe-2026-11-29.jsonl row 2, verified); the draft's 0.0207 is wrong (draft:57). Pin the pooling formula.
- C1 pass and below the constant: pieces 1-4 proceed.
- C1 pass and at or above it: stop; ask the owner whether the serve requirement is a cross-backend bound against the scorer.
- C1 fail: stop; qd-metal does not reproduce the scorer on these rows in any form. Qb then says only where to look (readout or kernels) and gives no verdict.

**3. C2_status: descriptive only.** Any bound whose pass reads "merged form is servable" re-reads the merge verdict, which `meaning.fail` closed (W/campaign/lora-merge-probe-2026-11-29-preregistered.json:62, verified). That question needs a new registration and an owner yes. Add a line: no C2 number changes the merge verdict.

**4. harness_invalid_stop: reject the 0.90 rule.** A stop keyed on the verdict statistic turns a bad result into "no verdict" plus a rerun. Below the bound is a fail at any size. Stops are structural only:
- sha mismatch on rows or on T/U logits, checked before the forward;
- row count, k or letters differing from T's index;
- a non-finite logit, a refusal or a death.

Prove wiring beforehand with tests on other rows.

**Wrong or missing in the draft**
- **Harness absent.** W/crates/qd-metal/Cargo.toml:14-32 lists four bins, none `qd-metal-letter-logits`; only W/crates/qd-metal/src/letter_rows.rs:1 names it (verified).
- **Pins missing.** Add: qd-metal commit, binary sha, tessl revision, Mac environment, `manifest_sha256` (in the prior registration at :35, dropped here), and the prior registration's sha 3fdf8028.
- **Verdict incomplete.** It reads "pending" (draft:61), with no meaning block, stop list or ledger row kinds.
- **Paths.** Row paths resolve only in the main checkout; W/build has no val rows (verified by glob). Name the root.
- **Labels.** "No label is read" holds: a gate row's label is type-checked then dropped (letter_rows.rs:8-9, 62-68, 105-107, verified).
- **Outputs.** No output or ledger file exists yet (verified by glob). The val output sits under a `heldout` segment as required (letter_rows.rs:13-15, per the module comment; enforcement inferred).
- **Readout difference.** The f32-vs-bf16 claim is unverified by me; I read `Model::score` only to W/crates/qd-metal/src/model.rs:1194.
- **Batching.** Torch ran with an attention mask (W/tools/job_lora_run.py:668); Q is unpadded batch 1. State that as part of the gap (inferred).
- **"Not reopened".** True only with ruling 3 written in.

**DevMap gap.** `devmap_status` resolves the worktree to the main root, and `devmap_search letter_logits` returned only Python, missing letter_rows.rs. Everything above is Grep/Read, not graph-confirmed. I am read-only, so the lead records the GAP.
