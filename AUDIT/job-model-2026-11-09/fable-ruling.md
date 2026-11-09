# Fable ruling: Lappi v2 job-decision model (2026-11-09)

Recorded verbatim from the Fable advisor lane (read-only), asked by the session "Lappi V2 job model
training plan" [8401d4]. The brief it answered is not saved separately: it carried the evidence
summarised in `docs/lappi-v2-job-plan-2026-11-09.md` §1 and the lead's draft position, which Fable
was asked to attack. The lead's corrections to this ruling are in that plan's §6. One premise in Q1
is corrected there: a torch MPS LoRA driver does exist (`tools/lora_reference_run.py`), but it
writes `quick` rows only and has never run on a real model (`GAP-L3-LORA-DRIVER-BUILT-2026-10-17`).
Where Fable cited a gap by a short form, the full id is substituted and marked "[ed.]", so the
repo's citation gate (`test_gaps_ledger.py`) resolves it; the wording is otherwise Fable's.

---

Read-only. Checked: `docs/lappi-v2-plan-2026-10-20.md` §2-7, `docs/cloud-cost-estimate-2026-10-21.md`, `crates/qd-prep/src/{vani_pool,posting_door,synth_career}.rs`, `crates/qd-span-extract/src/lib.rs`, `fixtures/caller/career-jd-triage-fixture.json`, `ojas/docs/lappi-lora-mac-runbook.md`, `gaps.jsonl` tail. Lappi DevMap is fresh but degraded (`devmap_status`: gen 4065, 18 partial-parse files, `qd-metal/src/parity_row.rs` largely absent) [V]; the ojas index is malformed (GAP-DEVMAP-OJAS-INDEX-MALFORMED-2026-11-08) [V]. Every ojas claim below is from files read, not graph-confirmed. Labels: [V] read, [I] inferred, [U] unverified.

## Q1. Architecture: the ladder is right, but for a harder reason than the draft gives

**Position 1 of the draft is wrong as stated.** "Train with PyTorch, the proven path" was proven as a cloud full fine-tune. The job rows cannot leave the Mac (ruling 12), and on the Mac **no LoRA driver exists in either stack**: runbook §1.2 is BLOCKED on the Tape `StepProvider` port and on the torch MPS driver, both named gaps (`GAP-LORA2B-TAPE-PROVIDER-MISSING-2026-10-17`, `GAP-LORA2B-TORCH-DRIVER-MISSING-2026-10-17` [ed.: full ids substituted for Fable's short forms; the second closed resolved-with-residual 2026-10-21]), and `qd-train-metal` drives full fine-tune and is unbuildable at ojas HEAD [V runbook §1.2; `GAP-BACKLOG-1108-QD-TRAIN-METAL-UNBUILDABLE-AGAINST-LIVE-OJAS-2026-11-08` [ed.: full id substituted]]. So frozen-features-plus-heads is not a preference; it is the only arm the current code can train on this data. The LoRA question becomes "is writing a Mac LoRA driver worth it", answered by the refuter below.

Correction: `qd-span-extract` caches the final-norm hidden row at the query and at line starts for *span* rows under the span plan (`lib.rs:4-6`) [V]. A choice-slot feature (one vector per rendered context) needs a new plan arm. Small, but "needs a plan arm", not "already does this".

Does it under-use the data? For sponsorship, work_mode and seniority (extractive) no: 30k rows on a ~2k-d frozen feature is ample for linear or small-MLP heads. For role_fit the limit is the labels, not the model (Q3). One prefill of the bare context serving four heads changes the wire's meaning: the per-slot question is baked into the head, so the heads are bound to the fixture sha (`synth_career.rs:FIXTURE_SHA256`) and must refuse a different fixture. State that in the pre-registration.

**Strongest baseline.** Not majority/regex. It is (i) d1-ultra on owner labels, the incumbent being retired, and (ii) the frozen zero-shot option-logit read on Qwen3.5-2B-Base (v1 "added little OOD over its base", so a trained arm that does not beat (ii) learned nothing). Majority (76% not_stated) and regex are floors reported per class, not baselines.

**Refuter for "LoRA is needed".** The measurement ceiling is inter-teacher agreement on the same held-out rows. If the best head arm (3 seeds, full) lands within its own 3-seed noise floor of that ceiling per slot, LoRA's benefit is unmeasurable with these labels and is not pursued. LoRA is justified only for a slot where the head gap to the ceiling exceeds the paired noise floor and (ii) is also below the bar. Head seeds cost minutes; rule 8 gives no excuse for `quick`.

## Q2. Bases

Qwen3.5-2B-Base is the job model's base now; Qwen3.5-0.8B-Base is the latency arm (ruling 10 holds). Both have kernels, parity rows, serving, and the ojas forward matched torch on 7,243 rows [V, your survey]. Gemma 4 E2B enters only as the frozen transformers-MPS arm ruling 10 already requires, run in parallel, never on the job model's critical path: no serving path, PLE Q4 collapse reports, softcap refits. At 1.4k median tokens the 512 window matters less under features-plus-heads than under Format 2's answer-token read, because the end-of-context hidden state aggregates through the 7 global layers; it still matters for the p90-p99 tail, so keep the >512-token needle gate as written.

Encoders: no arm. Serving one on the Mac needs a non-tessl runtime, which under the language policy is a new Rust BERT port, and it breaks "one resident base". Arm (b), EmbeddingGemma vectors plus heads, already on tessl, is the encoder-shaped arm; if (b) beats (c) that is the signal to revisit.

## Q3. Teacher of record and role_fit

`vani_pool::agree` admits any two distinct teacher ids (`vani_pool.rs:165-195`) [V], so d1 + d3-mini-q8 passes. Propose, as a pre-registered admission rule and a ruling-9 amendment for the owner: at least one reader of the pair from {Opus, Sonnet, Haiku}. Stricter is proposable; it is still the owner's ruling. Record the teacher pair in every row (already done, `teachers`) and stratify results by pair.

role_fit is owner-specific by construction: the fixture asks fit "to the target roles stated before the title" [V fixture]. Teachers approximate the owner; 50% agreement says the label is the problem. Owner labels are the only ground truth for role_fit; teacher labels train it, owner labels gate it. [U, must check before any pool build]: whether the ledger records the target-summary hash per triage. If the summary changed over three weeks, role_fit labels are non-stationary.

Metrics follow the 76% not_stated: accuracy is dead. Rule per-class recall at fixed precision on the decision-bearing minority classes (no_sponsorship, citizenship_or_clearance_required), macro-F1, ECE per slot. Never conflate Lappi's abstention with the `not_stated` option. A Sonnet relabel of a stratified subset is API spend: owner's call, priced from the rate sheet, not recalled here.

## Q4. Rulings 1 and 12: split them

**Ruling 1 needs amending now.** §6 assumed 2.2k real postings [V plan §6]; `synth_career.rs` draws from 16 companies, 10 cities, 5 layouts [V `COMPANIES`, `CITIES`, `LAYOUTS`]. Forcing 3× template rows over 30k real rows is duplication, not data, and v1's lesson is that in-distribution rows are the lever. Proposed wording: "Ruling 1a (career.jd_* only): agreed real rows are uncapped in share and carry loss weight 1.0 when the pair meets the tier rule; synthetic-by-rule rows stay as a hard-case floor (the written-in cases) at a pre-registered per-class count. The synthetic-only versus synthetic-plus-real arm is still reported (§6). Ruling 1 is unchanged for every other family."

**Ruling 12 needs no amendment.** Features and heads train on the Mac. If LoRA is ever proven needed and Mac hours (0.8B ~19 h/seed, 2B ~37 h/seed at 45M tokens/epoch [I from the runbook rates]) are too slow, the ask is a licence and copyright question (Vani noncommercial; employer copyright) before it is a technical one. Owner's, later.

## Q5. GH200: $0, as a costed option

Not justified. `ojas-cuda` refuses compute, the cloud LoRA rate is unmeasured (cost doc "What cannot be estimated yet") [V], the real rows cannot go, and a synthetic-plus-public LoRA trains on the wrong distribution. Mac extraction of 54k postings at ~0.35 s/row ([I] from 7,243 rows in 2,560 s) is ~5 h. Options: (A) nothing, $0, recommended. (B) relabel is API spend, not GPU. (C) only if ruling 12 is amended and LoRA is proven needed: 1x GH200 at the doc's stale $2.29/h, three seeds at an 8 h cap is ~$55 by cap arithmetic; rule-4 checklist applies and the price must be re-read on the day.

## Q6. ojas: two readiness criteria

Inference readiness, which the job model needs: an ojas feature cache versus a torch cache on ≥500 job rows under pre-registered thresholds (rel-L2 and zero top-1 head flips), written as a ledger row at a **committed** ojas sha that `upstream.lock.json` names. 39 uncommitted files and 5 unmerged branches mean "ready at HEAD" is not ready. Training readiness is runbook §1.2 (60-step 0.8B smoke, |Δloss| ≤ 0.02 nats steps 1-50 against torch MPS) and stays a parallel lane; running it on job rows is fine but does not gate the job model.

## Q7. What the draft misses

- `data/heldout/vani-postings/signatures.json` is absent, so `PostingDoor::load` refuses every pool [V `posting_door.rs:55`, `vani_pool.rs:run`]; Vani exports sha256 only. First code blocker, and it is in the Vani repo: a `qd-posting-heldout.v1` MinHash export.
- 61,180 keys vs 54,049 distinct hashes is ~7k exact duplicates; near-duplicate reposts need `posting_door`'s MinHash (n=8, Jaccard 0.8, containment 0.5) [V `:57-63`] clustered across train/val/test, not only against held-out.
- Split by time (hold the last week) and by employer/ATS (Greenhouse is half), never random.
- `calibration.rs` keys entries by `(SlotKind, rows)` so slots share tables [V plan §6]; per-head calibration fixes that but needs per-slot entries in qd-runtime and `calibration_hash` covering the heads. Serving heads is a new qd-metal path, not free.
- `Promotion.Verdict()` needs ≥10 discordant of ≥30 paired [V plan ruling 14]; a 91%-agreement extractive slot may never reach 10 discordant in 100 labels and never promote. Report the hazard; do not touch it (rule 2).
- `category` is not in the fixture; out of scope, say so.
- Owner labels: 0 per slot; the 28 `would_apply` labels answer a different question. Ruling 14 needs two disjoint windows, so calendar time binds before GPU time.
- Render at 4K tokens is inside the fixture's 24,576-byte cap; truncation must be model-side, after the fixture's byte-identical render.

## Plan in 6 steps I would sign

1. **Vani lane first (owner):** per-slot label mode; MinHash export in `qd-posting-heldout.v1`; target-summary hash per triage; ~230 postings labelled disagreement-first across two windows.
2. **Pre-registration (Lappi), before any held-out feature is read:** splits (time + employer + MinHash cluster), per-class metrics, arms (a)-(d), 3-seed noise floor, the LoRA refuter, the teacher-tier rule, the ruling-1a and ruling-9 amendment asks attached.
3. **Choice-slot plan arm in `qd-span-extract`;** extract 0.8B and 2B features on the Mac via ojas; torch-cache compare on ≥500 rows at a committed ojas sha; ledger row. This is ojas's inference-readiness row.
4. **Heads:** per-slot heads on (b) and (c), zero-shot (d), floors (a); comparators d1-ultra, Haiku, Sonnet on the same held-out; 3 seeds, full, ledger rows.
5. **LoRA only by the refuter;** if triggered, the Tape port on the Mac at 0.8B first; GH200 stays $0 unless the owner amends ruling 12.
6. **Serve:** one prefill plus heads in qd-metal bound to the fixture sha; per-head calibration; Q8/Q4 flip and ECE measured against bf16 on held-out before any quantised serve; `shadow_every: 1`; promotion by `Verdict()` in two windows, with the discordant-count hazard reported to the owner.
