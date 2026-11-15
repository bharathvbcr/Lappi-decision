# Lappi v2 job model plan (2026-11-09)

Status: **plan; nothing here is measured.** No ledger row backs any claim below. The labels follow
the v2 plan's convention: **[V]** = read in a file or counted by a recorded command, **[I]** =
inferred, **[U]** = unverified. This plan narrows `docs/lappi-v2-plan-2026-10-20.md` to the four
`career.jd_*` slots, using today's data. It does not change any ruling there; the amendments it
needs are asked in §4. The technical rulings are Fable's (`AUDIT/job-model-2026-11-09/fable-ruling.md`),
with one correction (§6). The data provenance is in `AUDIT/job-model-2026-11-09/data-inventory-provenance.md`.

The owner's ask: "enough vanilla job listing data to train a Lappi V2 Job-specific decision model,
check if Ojas is ready for testing, pick a good base model and change architecture if needed, train
on GH200 if needed, optimized to later run on my Mac." This plan reads "vanilla job listing data" as
Vani's posting ledger, the only job data on disk [V].

## 1. What exists today

**Data, from the Vani ledger [V unless marked; counts as of 2026-11-09, re-derived at pool build]:**

| | |
| --- | --- |
| Postings | 61,180 keys with a description; 54,049 distinct by text, so ~7k exact reposts. 3 weeks of data (10-18 to 11-09). Greenhouse is about half. |
| Length | median 5,561 chars, p90 8,768, p99 11,729. That is about 1.4k / 2.2k / 3k tokens [I]. **4K tokens covers p99; 8K is not needed.** |
| Teacher readings | 31,241 triaged events over 29,691 keys. The primary reader is d1-ultra (30,897), the model being retired. Also Haiku 3.7k, Sonnet 3.5k, Opus-escalate shadow ~9.8k [U, see provenance]. |
| Second-reader provenance | **Sonnet (3,508):** the owner's manual retriage button (`vani jobs retriage`), i.e. the top of the ranked queue, not a sample. It over-represents strong_fit (19% vs 4%) and sponsors_visa (18% vs 5%). **Haiku (3,668):** a one-day census on 2026-10-22, week-3 postings only. Rubric and fixture are byte-identical across d1, Haiku, Sonnet and Lappi (fixture sha `0cf04ad791d6…`). [V, Fable second opinion] |
| Agreement | d1 vs Sonnet: role_fit 58%, seniority 82%, sponsorship 94%, work_mode 83% (n=3,460). Sonnet vs Haiku: role_fit 78%, sponsorship 99% (n=892). All three on role_fit: 53%. [V-script, Fable; re-derive in qd-prep; biased samples, not population rates] |
| Skew | sponsorship not_stated 76%; role_fit mismatch_domain 47% vs strong_fit 4%; seniority senior 56%. |
| Owner labels | **0 per slot.** There are 28 `would_apply` labels, which answer a different question. |
| Held-out door | `data/heldout/vani-postings/signatures.json` is absent, so `PostingDoor::load` refuses every pool (`posting_door.rs:55`). Vani exports only sha256. |
| Licence | Vani is noncommercial and postings are employer copyright, so adapters stay private (ruling 6). |

**ojas, as a trainer: not ready on either target [V, `ojas` survey 2026-11-09].**
- Mac:
  - `TapeStepProvider` does LoRA. On synthetic rows it ran 2B at 336 tok/s (T=2,048) and 262 tok/s (T=9,638).
  - No rung b, c or d has run, and there is no real-data loss curve.
  - `qd-train-metal` is unbuildable at ojas HEAD since f678ba7 (`GAP-BACKLOG-1108-QD-TRAIN-METAL-UNBUILDABLE-AGAINST-LIVE-OJAS-2026-11-08`).
  - ojas main has 39 uncommitted files and 5 unmerged branches.
- CUDA: every compute op in the Qwen3.5 step refuses. There is no attention, no LoRA and no graph, about 40 days of work. **ojas cannot train on a GH200.**
- Gemma 4: inference only (`gemma-metal`, E4B). No training path.

**ojas, as an inference engine: close to ready [V].**
- The ojas Metal forward matched torch on 7,243 rows (median rel-L2 1.5e-6, 15.2 GB peak).
- qd-metal Qwen3.5-2B: ~217 ms per decision at 200 tokens, 2.0 s prefill at 8,192 tokens. **[U]: no ledger
  row or bench record backs either figure (Fable, 2026-11-10); they are not cited anywhere, and J6 owes a measured
  latency row** (`GAP-JOB-QDMETAL-LATENCY-FIGURES-UNSOURCED-2026-11-10`).

**torch on the Mac.** `tools/lora_reference_run.py` is a LoRA driver for MPS bf16 / CPU fp32. It writes `quick` rows only, by design, and has never run on a real model (`GAP-L3-LORA-DRIVER-BUILT-2026-10-17`).

## 2. Technical decisions (Fable-ruled, adopted)

1. **Base: Qwen3.5-2B-Base, with Qwen3.5-0.8B-Base as the latency arm.**
   - Both have kernels, parity, serving and an ojas forward that matches torch.
   - Gemma 4 E2B enters only as ruling 10's frozen transformers-MPS bake-off arm, off the critical path. It has no serving path, and Q4 has been reported to collapse through PLE.
   - The 512-token window is a smaller risk at a 1.4k median, but the >512-token needle gate stays.
   - No encoder arm. It would need a new non-tessl runtime on the Mac and would break "one resident base". The EmbeddingGemma-vector arm is the encoder-shaped test; if it beats the Qwen features, revisit.
2. **Architecture change: one prefill, frozen base, per-slot heads.**
   - The bare posting is prefilled once.
   - The final-norm hidden state feeds four small heads (linear or a 1-layer MLP), one per slot.
   - Serving cost is one prefill (~0.5 s at 2k tokens [I, interpolated]) for all four slots, versus a per-slot snapshot read today.
   - The heads bake the question in, so they are **bound to the fixture sha** (`synth_career.rs` `FIXTURE_SHA256`) and refuse any other.
   - `qd-span-extract` caches span rows only. It needs a **choice-slot plan arm** (Fable's correction to the lead's draft).
3. **Arms, all on the same held-out set:**
   - (a) majority and regex floors, per class;
   - (b) EmbeddingGemma vectors + heads;
   - (c) frozen Qwen3.5-0.8B and 2B features + heads;
   - (d) zero-shot option logits on Qwen3.5-2B-Base, the current Lappi read;
   - (e) LoRA, only by the refuter below.
   - **Strongest baselines:** d1-ultra on owner labels, and arm (d). A trained arm that does not beat (d) learned nothing (v1's lesson).
   - Comparators: d1-ultra, Haiku, Sonnet. Sonnet on the uniform audit sample (B1, §4.5) is the reference comparator.
4. **The refuter for "LoRA is needed".**
   - The ceiling is **Claude-tier vs Claude-tier** agreement (Sonnet vs Haiku on B1's keys), per slot with a CI, on the held-out rows of the uniform sample. d1 is never in the ceiling pair (Fable second opinion).
   - If the best head arm (3 seeds, full schedule) is within its own 3-seed noise floor of that ceiling for a slot, LoRA is not pursued for that slot.
   - LoRA is justified only where the head's gap to the ceiling exceeds the paired noise floor and (d) is also below the bar.
5. **Where it trains: the Mac. GH200 time: $0.**
   - Ruling 12 keeps real rows on the Mac.
   - Head training costs minutes. Feature extraction for 54k postings is ~5 h at ~0.35 s/row [I].
   - LoRA, if the refuter triggers, would take 0.8B ~19 h/seed or 2B ~37 h/seed on the Mac [I, Fable arithmetic].
   - Whether the GH200 is available is itself unverified; the last memory says it was lent to MLresearch. Under this ruling the question is moot.
6. **Metrics.**
   - Accuracy is not reported as a headline. The headline metrics are:
     - per-class recall at fixed precision on decision-bearing minority classes (no_sponsorship, citizenship_or_clearance_required, strong_fit);
     - macro-F1;
     - ECE per slot.
   - Abstention is never conflated with the `not_stated` option.
   - role_fit is **owner-specific by construction**: teachers train it, owner labels gate it.
7. **Splits.**
   - By time: hold out the last week.
   - By employer/ATS.
   - By MinHash cluster (n=8, Jaccard 0.8, containment 0.5, the `posting_door` rule), so reposts never straddle a split.
   - Never random.
   - **Frozen 2026-11-09** in `campaign/job-model-split-2026-11-09.json`. The snapshot sha is `c90e8759…`. test_time is ≥ 2026-11-03 and is reported in known-employer and new-employer strata, because the 11-07 crawl added 134 new employers. The B1 seed is 20261109.
   - Registered **before any audit draw**: a new named entry in Vani `eval.Splits` (`internal/eval/heldout.go`) and in `campaign/`, with a ledger snapshot (line count + sha). Lappi has no time/employer split code today.
8. **Mac optimisation.**
   - Model-side truncation at 4K, after the fixture's byte-identical render.
   - Shared prefix first.
   - Per-head calibration entries (today `calibration.rs` keys by `(SlotKind, rows)`, so slots share tables), with `calibration_hash` covering the heads.
   - Q8 and Q4 measured for decision flips and ECE against bf16 on held-out before any quantised serve.
   - The base stays on qd-metal/tessl. Serving heads is a new qd-metal path, not free.
9. **Out of scope:** `category` (not in the fixture); jd_reasons and form_field (ruling 15).
   - Correction (2026-11-11): this line first listed kb_match under ruling 15 too. Ruling 15 covers
     only form_field and jd_reasons (`lappi-v2-plan-2026-10-20.md:87-90`); kb_match was out of scope
     on 11-09 because no kb_match reading existed. Fable re-admitted it on 2026-11-10 as a fifth head
     in its own lane (`AUDIT/job-model-2026-11-09/fable-ruling-2026-11-10b-kb-ranking.md`), and K1/K2
     stored 1,000 Sonnet and 1,000 Haiku readings under one KB digest (`sonnet-audit/K-prereg.md`).
     Gap: `GAP-JOB-PLAN-RULING-15-MISCITED-FOR-KBMATCH-2026-11-10`.

## 3. ojas readiness: two criteria the owner will see

- **Inference readiness (on the critical path):**
  - An ojas feature cache vs a torch cache on ≥500 job rows, under pre-registered thresholds: rel-L2 and zero top-1 head flips.
  - Written as a ledger row at a **committed** ojas sha that `upstream.lock.json` names.
  - "Works at a dirty HEAD" is not ready.
- **Training readiness (parallel, does not gate the job model):**
  - Port `qd-train-metal` to `TapeStepProvider`.
  - Run runbook §1.2: a 60-step 0.8B smoke vs torch MPS, |Δloss| ≤ 0.02 nats for steps 1-50 (~71 min).
  - It may use job rows as its data.

## 4. Owner decisions (yes/no; Fable's recommended wording)

1. **Ruling 1a (recommended: yes).** "For career.jd_* only, agreed real rows are uncapped in share and carry loss weight 1.0 when the teacher pair meets the tier rule. Synthetic-by-rule rows stay as a hard-case floor at a pre-registered per-class count. The synthetic-only vs synthetic+real arm is still reported. Ruling 1 is unchanged for every other family."
   - Why: ruling 1 assumed 2.2k real postings. `synth_career.rs` draws from 16 companies, 10 cities and 5 layouts, so padding 30k real rows with 3× template rows is duplication, not data.
2. **Ruling 9 teacher tier (recommended: yes).** "An admitted pair must include at least one of {Opus, Sonnet, Haiku}."
   - Why: `vani_pool::agree` admits any two distinct teacher ids (`vani_pool.rs:165-195`), so d1-ultra + local d3-mini-q8 passes today.
3. **Relabel spend (cost; owner's call).** The owner has expiring Sonnet credits (2026-11-09). Price each batch with `vani teacher --dry-run --sample <n> --seed <s> --json`, which measures the real prompts at configured prices. Do not use recalled prices.
4. **Promotion hazard (report only; rule 2, gates are read-only).** `Promotion.Verdict()` needs ≥10 discordant pairs out of ≥30. A ~91%-agreement slot like sponsorship may never reach 10 discordant in 100 labels, and so never promote. The gate stays as written; the owner decides whether to revisit it.
5. **Sonnet audit (Fable second opinion, `AUDIT/job-model-2026-11-09/fable-sonnet-audit.md`).**
   - Tool: `vani teacher` (seeded uniform draw, records abstentions, no ranking side effect, no store cap). **Never `vani jobs retriage`**, which samples the queue top, changes ranking, and caps at 5,000. **Never `--max` without `--sample`**, which takes keys in key order.
   - Order: register the split and snapshot the ledger (§2.7) → B1 → B2 → B3 → B4. Each batch extends as credits allow.
     - **B1:** Sonnet on a uniform 1,000, with a pre-registered seed. The only unbiased d1-vs-Sonnet measure.
     - **B2:** Haiku on B1's keys (`--with-readings-of claude-sonnet-5-5`). This is the ceiling pair.
     - **B3:** Sonnet on the ~4,500 role_fit postings where d1 and the Opus shadow disagree. Needs a `--keys FILE` or `--disagree` filter added to `vani teacher` (a Vani change).
     - **B4:** extend B1 with the same seed to 3,000-5,000, for minority-class recall.
   - Save each batch's `--json` output, the vani version, the seed and the ledger snapshot under `AUDIT/job-model-2026-11-09/sonnet-audit/`.
   - Sonnet never stands in for owner labels at `Verdict()`. The tier rule, the pair precedence and every threshold are fixed before any held-out agreement is read.
   - Optional (cost): an Opus slice on B1's keys, as a second ceiling.
6. **GH200: $0 recommended.** It only becomes a question if ruling 12 is amended and the refuter proves LoRA is needed. In that case: 1x GH200 at the stale $2.29/h, three seeds at an 8 h cap is ~$55 by cap arithmetic, under the rule-4 checklist with the price re-read on the day.

## 5. Phases

| # | Work | Repo | Entry | Exit |
| --- | --- | --- | --- | --- |
| J0 | Vani: split registered in `eval.Splits` + ledger snapshot; `qd-posting-heldout.v1` MinHash export; Sonnet audit B1 then B2 (then B3 after `--keys`); per-slot owner-label mode; target-summary hash per triage; ~230 postings labelled disagreement-first across two windows (ruling 14) | Vani | now | signatures file present; B1+B2 stored; ≥30 held-out owner labels to start, 2×100 per slot to promote |
| J2 note | `vani_pool::agree` takes exactly two readings (`vani_pool.rs:120,165`), and no pairs exporter exists in either repo. Three-reader rows need a pre-registered pair-precedence or n-reading rule. | Lappi | | |
| J1 | Pre-registration before any held-out feature is read: splits, metrics, arms (a)-(e), 3-seed noise floor, LoRA refuter, teacher tier, fixture-sha binding, owner answers to §4 | Lappi | §4 answered | committed `campaign/` file |
| J2 | Pool build: `vani_pool` re-derives every count in §1, applies the tier rule, the door, the redactor, MinHash clustering and time/employer splits | Lappi | J0 signatures + J1 | attested manifest; counts replace §1's |
| J3 | Choice-slot plan arm in `qd-span-extract`; extract 0.8B + 2B features on the Mac; torch-cache compare on ≥500 rows at a committed ojas sha | Lappi + ojas | J2 | ledger row = ojas inference readiness |
| J4 | Heads for (b) and (c); (a) and (d); comparators; 3 seeds, full | Lappi | J3 | ledger rows; refuter verdict per slot |
| J5 | LoRA only for slots the refuter flags; 0.8B on the Mac first | Lappi + ojas | J4 verdict + training readiness | ledger rows |
| J6 | Serve one prefill + heads in qd-metal; per-head calibration; Q8/Q4 flip and ECE gate; `shadow_every: 1`; per-slot `Verdict()` in two windows; retire d1-ultra slot by slot | Lappi + Vani | J4/J5 | d1-ultra off for promoted slots |

Calendar time binds before compute: J0's two label windows are the long pole.

## 6. Corrections to the Fable ruling

- Fable wrote that "no LoRA driver exists in either stack" on the Mac. That is half right.
  - The torch driver exists: `tools/lora_reference_run.py` (`GAP-LORA2B-TORCH-DRIVER-MISSING-2026-10-17` closed `resolved-with-residual` on 2026-10-21).
  - But it writes `quick` rows only, by design, and has never run on a real model (`GAP-L3-LORA-DRIVER-BUILT-2026-10-17`).
  - So the conclusion stands: no *promotable* Mac LoRA trainer exists. If J5 triggers, the choice is between making the torch driver promotable and finishing the Tape port.
- The data-agreement and teacher-pairing figures in §1 are [U] for reproducibility (see the provenance file), and they come from a biased sample.

## 7. Open gaps

Recorded in `gaps.jsonl` on 2026-11-09:
- `GAP-JOB-PLAN-SURVEY-NOT-GRAPH-CONFIRMED-2026-11-09`: no claim in today's survey is graph-confirmed.
- `GAP-JOB-ROLE-FIT-TARGET-SUMMARY-HASH-UNKNOWN-2026-11-09`: does the ledger record the target summary per triage? This blocks the role_fit pool build.
- `GAP-JOB-TEACHER-AGREEMENT-COUNTS-UNREPRODUCIBLE-2026-11-09`.
- `GAP-JOB-NO-PAIRS-EXPORTER-OR-SPLIT-CODE-2026-11-09`: no Vani-to-Lappi pairs exporter, and no time or employer split code in Lappi.

The target-summary gap narrowed on 2026-11-09. Prompt hashes are constant from 10-22 to 11-09; 10-18 to 10-22 is still open, and d1 events record no hash.

Existing gaps this plan depends on: `GAP-BACKLOG-1108-QD-TRAIN-METAL-UNBUILDABLE-AGAINST-LIVE-OJAS-2026-11-08`, `GAP-L3-LORA-DRIVER-BUILT-2026-10-17`, GAP-DEVMAP-OJAS-INDEX-MALFORMED-2026-11-08.
