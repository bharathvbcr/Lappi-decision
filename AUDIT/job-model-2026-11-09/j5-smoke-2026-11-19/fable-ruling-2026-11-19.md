# Fable's ruling on the J5 smoke stop, 2026-11-19 (verbatim)

Asked by the lead session after the smoke verdict row (ledger/job-model-j5-quick-2026-11-19.jsonl:9),
read-only, model claude-fable-5-2. A recommendation to the owner, not an owner ruling.

---

Read-only review; nothing edited, committed or run. Findings are read- or grep-derived: DevMap and GitPulse were not consulted, `ListAgents` is not available in this session, and no gap record was written. Labels: [V] checked this session, [I] inferred, [U] unverified. Paths are relative to `/Users/bharath/Code/research/Lappi-decision/build/wt-j5` unless absolute.

## 1. Does the stop stand?

Yes. The arm `job-model-j5-lora-quick-2026-11-19` is stopped as registered.

- **The condition is unconditional.** Step 2 says "the stop condition is any fixed-probe top-1 flip" (`campaign/job-model-j5-lora-quick-preregistered.json:65`), and `kill_and_stop.stop` says the smoke's flip condition "stops the arm; it is reported, not worked around" (`:89`) [V].
- **It is met on the registered dtype.** bf16 has 89 flips on 84 rows (`AUDIT/job-model-2026-11-09/j5-smoke-2026-11-19/compare.json:23-24`), and the verdict row agrees (`ledger/job-model-j5-quick-2026-11-19.jsonl:9`) [V].
- **The dtype reading cannot rescue it.** The fp32 diagnostic also flips (4) and exceeds 1e-3 (`compare.json:55-56`) [V].
- **The gate was mine and it was strict.** My earlier ruling set zero flips while expecting bf16 to exceed 1e-3 (`AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-r12-amend-and-j5.md:184`). Strict is not mis-specified, and rule 2 binds it (`:87`).

## 2. Path forward

**a. Ending J5 here is fully legitimate and owes nothing.** The arm was quick, could not promote, and J6 serves nothing from it (`:5`).

**b. An amendment cannot reopen it.** An amendment "never edits a committed value" (`:88`). A successor that differs only by a looser gate on the same comparison is the workaround `:89` forbids, under a new filename.

**c. What is now read, and so cannot be a pre-registered outcome:**
- bf16 vs ojas, fp32 vs ojas and bf16 vs CUDA-fp32 on all 4,041 floor rows, with their flip margins (`compare.json:19-33, 52-66, 194-208`; `margins.json`).
- The 50-step loss and throughput (`SMOKE.md:28`).

Any rel-L2 bound, flip rate or margin cutoff chosen now for a CUDA-vs-ojas base-vector comparison is fitted. A fresh draw from the same generator has a predictable result, so it does not decontaminate. A margin-aware condition is the most contaminated choice, because the "bottom 7.4%" figure is the thing it would be cut from.

**d. No existing tolerance rescues bf16.** The only earlier decision tolerance I found is `tower_decisions` agreement of at least 0.995, in `AUDIT/ojas-span-extract-2026-11-08/parity-preregistered.json` (written 2026-11-08). My arithmetic from `compare.json:25-30`:

| Slot | bf16 flips | Agreement | Against 0.995 |
|---|---|---|---|
| role_fit | 22 | 0.99456 | below |
| sponsorship | 29 | 0.99282 | below |
| work_mode | 28 | 0.99307 | below |
| seniority | 10 | 0.99753 | above |
| pooled | 89 of 16,164 | 0.99449 | below |

fp32 is 0.99975 on agreement but fails the 1e-3 rel-L2 bound.

**e. If the owner still wants a LoRA quick arm, the only form I would call legitimate:**
- **New file, new name, new owner yes.** The driver binds to this one registration file and name (`tools/job_lora_run.py:73-77, 221, 236`), the manifest to its sha (`:344-347`), and the door to one compiled exception id (`crates/qd-preflight/src/pool_policy.rs:62, 349`). The R12 amendment defaults to J5-only (`owner-ruling…md:29-30`).
- **Disclosure.** `read_before_writing` lists every number in (c), and every row is labelled "designed after the J5 smoke's parity numbers were read".
- **Reference.** The arm's own consumer, not ojas: the Mac torch-MPS scorer forwarding the same token ids through the same driver. The arm trains on CUDA and scores on torch-MPS (`owner-ruling…md:118-120`); ojas is on neither path.
- **Condition.** On the real readout (letter argmax over K), not the random probe. This is the registered step 4, the only comparison still unread (`SMOKE.md:30`).
- **Bound.** Derived from a stated purpose without reference to today's numbers. The 0.995 per-slot agreement is the only earlier figure available, and the registration must say that today's bf16-vs-fp32 result (91 flips) forecasts a narrow outcome.
- **Rows.** The floor's synthetic-only prompts have already been forwarded on CUDA under the step-50 adapter (run 4a8405f5), so a stricter design uses rows never forwarded on CUDA.
- **Fixed before the MPS forward.** Scorer dtype, the stopping result, and no rerun.
- **Attribution first.** Step (i) is fla-vs-torch-reference fp32 on the same VM, with TF32 state recorded (see 3c).

Even then it is exploratory twice over and reads only "above / not shown".

## 3. Is anything in the smoke invalid?

Nothing that makes the result not count.

**a. Alignment holds.**
- The parity input is the bare context cut as the reference was. This was recorded before any CUDA step (`:95`) and matches `layout.json`'s `cut`: `add_special_tokens` false, last kept token [V].
- Ordinals are asserted to be 0..4040 (`smoke_analyze.py:17`) [V].
- An fp32 mean rel-L2 of 6.1e-4 across all 4,041 rows is incompatible with misaligned rows, tokens or weights [I].

**b. Code and reference identity.**
- `tools/job_lora_run.py` at f177052e hashes to `88adfeae…`, the `trainer_sha256` in the VM rows [V].
- The reference directory's `layout.json` (`8b00be1a…`) and `report.json` (`f445350e…`) match J4 ledger row 83 (`ledger/job-model-j4-2026-11-13.jsonl:83`) [V].
- `vec.f32` (`3ee7c76f…`, re-hashed) has no earlier pin. `rg -uu` over `ledger/` and `AUDIT/` finds it only in today's three files, confirming `SMOKE.md:41-42` [V]. That it is the J4 file rests on (a), which is inference.

**c. Weaknesses in the reading, none helping the arm:**
- **"Two correct towers" is unproven.** `SMOKE.md:36` says so itself. The 2B readiness row had ojas within 4.36e-6 of a torch-CPU fp32 oracle on 500 train postings with 0 flips (`ledger/job-model-j4-2026-11-13.jsonl:85`) [V]. CUDA-fla fp32 sits at 1.42e-3 from ojas, about 300 times further, on different rows. I assert no cause; the fla chunk kernel, causal-conv1d and TF32 are all unexamined [U].
- **TF32 is neither set nor recorded.** `rg` for `tf32`/`matmul_precision` in the driver, `backbone.py` and `lora.py` returns nothing (not re-run with `-uu`) [V].
- **Rule 9 naming is asserted, not checked.** `"rule": "published"` is a constant (`tools/job_lora_run.py:120`), never tested against the fla kernel [V].
- **The probe is a random projection, not the arm's readout.** Flips measure tower drift near ties, not label changes. That was the registered design, already flagged by GAP-JOB-READY-FLIPS-ARE-FIXED-PROBE-NOT-HEADS-2026-11-11.

**d. Step order is not a violation.** Steps 3 and 3b ran in the same cell before the Mac-side comparison could exist (`smoke_cell.py:18-25`). They used synthetic rows only, but their numbers are now read.

## Recommendation for the owner

Hold the stop: it executed exactly as registered and counts, and I recommend ending the J5 quick arm here as the default. Every tolerance one could now write for CUDA-vs-ojas parity on the floor has a known answer, and the one earlier tolerance (0.995 agreement) already reads fail for bf16 on three of four slots, so no honest re-gating of that comparison exists. If you still want a LoRA quick arm, give a fresh explicit yes for a separately named registration. Its parity gate must be the unread train-side vs score-side comparison (CUDA vs Mac torch-MPS letter argmax), with today's numbers disclosed, a bound not derived from them, and the fp32 fla-vs-reference gap attributed on the VM first. Either way, no Vani row should leave the Mac under the current registration, and the earlier owner questions (HF archive, R12 scope, role_fit labels, held-out read) remain open.
