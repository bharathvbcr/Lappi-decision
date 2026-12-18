> Public extract of the 2026-12-04 record. Withheld: home-directory paths (replaced by repo-relative or described locations); no private CUDA-backend design occurs in the record. The full record is kept outside the repository.

# Lappi v2 inventory (lane F), 2026-12-04

Read-only inventory for the Fable ruling of 2026-12-04 (AUDIT/lappi-v2-2026-12-04/fable-ruling-2026-12-04-decision-model.md). No row content, label, answer, option or KB text is recorded here: counts, hashes and file/line references only. Labels: [V] verified this session, [I] inferred, [U] unverified. Nothing was edited or committed; no worktree or branch was created.

## 1. Token-width histogram (Qwen3.5 tokenizer)

Tokenizer check [V]: sha256 of tokenizers' tokenizer.json at build/job-model-2026-11-09/lora-merge/seed0-epoch3/tokenizer.json and of the HF cache copy models--Qwen--Qwen3.5-2B-Base both = fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927, equal to the pin tokenizer_json_sha256 in lora-quick2/train/manifest.json.

Command (under the heavy lock): MAC_HEAVY_MAX_WAIT_S=28800 MAC_HEAVY_MAX_LOAD=24 CARGO_INCREMENTAL=0 bash tools/mac_heavy.sh lane-f-tokhist python -I <scratchpad>/lane_f_tokhist.py build/job-model-2026-11-09/lora-quick2/train/rows.jsonl

The rows carry the token ids the trainer consumes (field ids), so no re-tokenisation was needed.

quick2 train (12,077 rows) [V]: 1-512: 4,378; 513-1024: 4,992; 1025-2048: 2,612; 2049-3072: 95; 3073-4096: 0; >4096: 0. Max 2,638, min 171, p50 720, p90 1,253, p99 1,973. Total 8,540,531 tokens (equals manifest counts.tokens).
- Rows over 2,048: 95 (all source=real). Rows over 4,096: 0.
- Real subset (8,036): max 2,638, p50 907, p99 2,093, over 2,048: 95, tokens 7,642,560.
- Synthetic subset (4,041): max 273, tokens 897,971.

pool-v2 [V]: not tokenised. agreed/rows.jsonl (8,036 rows) has no ids field; it carries raw pool fields (context, readings, teachers, etc.). Tokenising it needs the renderer (python/qd_data/render.py render()) plus the Request built by python/qd_data/mixture.py _request(); not done. [I] the quick2 real subset (8,036) is the agreed pool, by count. d1_single (17,584) and sonnet_single (9,308) are single-reader pools; the report says they may train only as the owner's questions allow. Not tokenised.

**Discrepancy with the ruling (D4).** The ruling says the longest quick2 row is 3,984 tokens, citing campaign/job-model-j5-lora-quick-preregistered.json:35. That line says "8,036 rows over 4,575 texts, longest 3,984 tokens (features/2b/train/report.json)". That report (format qd-j4-posting-features.v1, 34,928 rows, counts.longest_full_tokens 3984) measures a different artifact. The quick2 ids give max 2,638 [V]. The reason the two differ is [U]; the measure behind the 3,984 is not established here.

## 2. Ledger chain state (GAP-J-TRACK-LEDGERS-FAIL-QD-TRAIN-VERIFY-CHAIN-ON-MAIN-2026-11-24)

Command (under the lock, the same recipe as Makefile LEDGER_VERIFY_CMD per file): PYTHONPATH=python .venv/bin/python -I -m qd_train.ledger verify --ledger ledger/<file>, for each of the 109 ledger/*.jsonl files [V].
- 103 pass ("chain verifies").
- 6 fail with KeyError 'protocol': cuda-fla-attribution-quick-2026-11-19, job-model-j2-2026-11-11, job-model-j3-2026-11-12, job-model-j4-2026-11-13, job-model-j5-quick-2026-11-19, job-model-lora-quick2-2026-11-19.
- This is the same six the gap names, still reproducing on the current checkout [V]. The gap is still open [V]. The check that would catch it (python/tests/test_ledger_row_schema.py) is still not in the suite [I, from the gap text].

## 3. Vani: skills picker

Command: rg -uu -i skill over the Vani repository root (minus node_modules and locks), then a targeted pass over decide/, jobview/, posting/, rkb/, resumestore/ and extension/src [V].
- No skills selection step was found in the decide, jobview, posting, rkb or resumestore Go code [V].
- Hits are only: extension/src/relevance.ts:20, 35-36, 50, 59-60 (skill extraction from the JD against a dictionary; matchedSkills/missingSkills, a match report, not a picker); extension/src/content.ts:2013-2028 (relevance card display); extension/src/workdayprompt.ts:1 (header comment naming Workday's "Type to Add Skills" search-and-pick prompt); internal/posting/source.go:27 (a path mention).
- Not read [U]: how workdayprompt.ts handles that prompt beyond the comment.
- Related but not skills: internal/posting/applyform.go:39 (FlagPlaceList, a required pick from a short list).

## 4. Vani decide/jev: abstain or low confidence

Vani copy: decide/jev/jev.go:595-611 in the Vani repository, readSlot [V]:
- empty choice -> Failed "missing_choice" (597); choice not a valid option -> Failed "unknown_choice" (600).
- p = Probabilities[choice], overridden by Confidence when present (602-605); NaN, <0 or >1 -> Failed "bad_probability" (607).
- Otherwise Answered with Jev.Probability = p (611). Comment at 609-610: "Jev has no abstain: every valid choice is Answered, and the caller decides what probability is enough."
- There is no reserved "none" option in jev.go [V].
- Callers apply their own threshold: kbmatch/kbmatch.go:575-576 copies rd.Jev.Probability into the verdict; jdreasons/jdreasons.go:400-401 prints it [V]. I did not find the threshold itself [U].
- Contrast: internal/decide/llmbackend treats the "none" choice as Abstained (llm_test.go:154-156, TestNoneIsAbstained) [V]. The LLM backend abstains; Jev does not.
- Caveat [V]: the Vani copy of jev.go (sha256 5648118f...) differs from a second copy in a local devtools checkout, decide/jev/jev.go (sha256 1e6443e9...). The devtools copy has the same readSlot logic and comment at lines 447-463. I did not diff the two.

## 5. Vani state ledger: teacher readings (counts only)

Source: Vani's local state ledger, state/ledger/events.jsonl under its application-support directory (1.65 GB, 853,685 lines, 0 unparseable) [V]. Counted annotation keys triage.<slot>.backend and triage.<slot>.reading, which the four career.jd_* slots appear under (mapping by name [I]).

Command: lane_f_vani_counts.py under the lock.

| slot (career.jd_*) | backend counts (teacher label as stored) | reading counts |
|---|---|---|
| role_fit | d1-ultra 75,505; d1-2-ultra 26,697; title 26,644; d1-3-ultra 8,757; llm 745; jev 382; (empty) 10,449. Total 149,179 | answered 138,430; unavailable 300; (empty) 10,449 |
| seniority | d1-ultra 75,505; d1-2-ultra 26,697; title 31,095; d1-3-ultra 8,757; llm 745; jev 382; (empty) 13,539. Total 156,720 | answered 142,881; unavailable 300; (empty) 13,539 |
| sponsorship | d1-ultra 75,505; d1-2-ultra 26,697; d1-3-ultra 8,757; llm 745; jev 382; (empty) 7,512. Total 119,598 | answered 111,786; unavailable 300; (empty) 7,512 |
| work_mode | same as sponsorship (119,598) | answered 111,786; unavailable 300; (empty) 7,512 |

- Each reading row sums across the two columns (checked) [V].
- These are annotation entries per event line, not de-duplicated per posting [V].
- The teacher labels are stored strings; I did not confirm what each one denotes [U].
- career.kb_match: 0 annotation keys containing "kb" in the whole events.jsonl [V]. The literal "career.kb_match" does not occur in events.jsonl or readmodel/ledger.ckpt [V]. The kbmatch store (kbmatch/store.go:25, FileName "kbmatch.json") is absent from the state dir [V]. So there are no kb_match teacher readings in the ledger or the store. readmodel/jobfacts holds 15 lines containing the literal career.kb_match; I did not decode them [U].

## 6. build/job-model-2026-11-09/lora-v2/cuda-2026-11-30

It is a CUDA run of the exploratory v2 registration, not a promotable run [V]. Files read: v2-out/train50/{ledger.jsonl, loss-log.jsonl}, v2-out/logits-cuda/ledger.jsonl.
- Train ledger, status completed, termination max_steps, 2026-11-30 15:49-15:54 UTC, wall 345 s, device cuda, dtype bf16 [V].
- Registration job-model-lora-v2-2026-11-29, campaign/job-model-lora-v2-preregistered.json, sha 3e92ceed...; seed 3; quick=true, "cannot promote" [V].
- Rows: 4,041 synthetic, 0 real; 897,971 tokens; max_len 273; by slot role_fit 1,122, seniority 1,100, sponsorship 964, work_mode 855 [V].
- Loss log: 50 steps. Step 0 loss 2.088; step 48 loss 0.0005; step 49 loss 0.620 [V]. The step-48 value is an outlier; not analysed. The loss-log epoch field reads 0 at the last step, while the ledger says epochs 3 [V]; not reconciled.
- logits-cuda: a smoke logits run (kind job-model-lora-v2-smoke-logits), status completed, device cuda, bf16 [V].
- A sibling mps-2026-11-30 directory holds logits-mps and a logits-mps.dead-1 attempt [V].
- No CUDA run was started or read from forge in this lane.

## Gaps and what was not run

- pool-v2 histogram not produced (needs the renderer path; see section 1).
- The 3,984 vs 2,638 discrepancy is unresolved (section 1).
- The Vani ledger counts are whole-file and exact; the teacher meanings are unverified.
- Not checked: whether the ledger verify results are on the same HEAD as the gap's dc4d7781 (the working tree has uncommitted Cargo.lock and two untracked paths, which I did not touch).
- Mistake, disclosed: I also ran the Vani count script once outside the lock on the quick2 rows file (a 40 MB read; output discarded).