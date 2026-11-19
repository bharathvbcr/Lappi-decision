# job-model-lora-quick2: the synthetic gate, 2026-11-19 — PASS

Registration: campaign/job-model-lora-quick2-preregistered.json (sha256 264c50bc17cad5334d986c953f88e6aa31d243ed244e80c67fd587c8fa6f2c71; gate committed 8e7157b6, record-only amendment
b3a37d53 before any export). Owner rulings: "Yes, register it" and "Build the gate". Ledger: ledger/job-model-lora-quick2-2026-11-19.jsonl
(verdict row 27a96f1b-2989-4bb4-97c4-3a890d9be125). **quick; exploratory; cannot promote.** The gate decides only whether this arm may continue.

## What ran

| Step | Where | Result | Ledger |
|---|---|---|---|
| Gate rows | Mac, kept J4 qd-prep a49af5a6 | 3,967 generated, 123 dropped as J4 floor contexts, 3,844 kept | export row |
| Exports | Mac, qd-heads cc919292 @ 777406ff | synthetic-only 4,041 (byte-identical to J5's), gate-rows 3,844 | export rows |
| Mac environment | Mac | torch 2.14.0, transformers 5.17.0, MPS on, PYTORCH_ENABLE_MPS_FALLBACK unset | env row |
| Driver tests on the A100 | Colab | 57 passed, 4 skipped (after adding the J5 registration file the tarball had left out, and fixing one wrong test assertion, c6931a7a) | — |
| Gate adapter | Colab A100, bf16, TF32 off read back | 50 steps, adapter 9e59e1cc06b8…, wall 282 s | 9c921c1c |
| CUDA logits | Colab A100, bf16, fla / causal-conv1d | 3,844 rows, logits 681342ac… | VM rows |
| MPS logits | Mac, bf16 (no fallback), torch reference kernels | 3,844 rows, logits cd682c81…, 983 s | MPS rows |
| Comparison | Mac, once | **pass** | 27a96f1b |

## The gate (per slot, letter argmax over K, CUDA vs MPS; pass iff flips × 200 ≤ n, n ≥ 500)

| Slot | n | Flips | Allowed | Agreement | Verdict |
|---|---|---|---|---|---|
| career.jd_role_fit | 1099 | 4 | 5 | 0.99636 | pass |
| career.jd_seniority | 1035 | 0 | 5 | 1.00000 | pass |
| career.jd_sponsorship | 931 | 0 | 4 | 1.00000 | pass |
| career.jd_work_mode | 779 | 0 | 3 | 1.00000 | pass |

Reported only: pooled agreement 0.99896, largest absolute letter-logit difference 0.592,
non-finite rows 0. The MPS scorer stayed bf16 (no exception, no departure).

## Reading

- The train side (CUDA, fla kernels) and the score side (Mac MPS, torch reference) choose the same letter on every row of three slots and
  on 1,095 of 1,099 role_fit rows; role_fit sits one flip under its bound. That is a pass by the registered rule, with little margin on
  role_fit.
- This is a synthetic gate after 50 steps on synthetic rows. It says nothing about accuracy on real postings and does not change the J4
  refuter verdict. The forecast facts in the attribution report (a probe agreement of 0.99975 fp32; J5's bf16-vs-fp32 0.9944) were
  disclosed before this ran and set nothing here.

## What the pass does not show

- role_fit passed with 4 flips against 5 allowed: one flip of margin.
- The gate rows come from the same synthetic generator the 50-step adapter had just trained on, so the decisions there are probably far from
  ties. The gate does not bound train-side vs score-side agreement on real postings or on the 91-line val sets.
- "50 steps" rests on the train row (9c921c1c: optimizer_steps 50, 2538 tok/s), not on the CUDA test, which runs fewer steps on
  tiny rows. All three run rows carry trainer_sha256 8db80584…, the driver at 777406ff; the CUDA rows read back fla / causal-conv1d and
  the MPS row the torch reference.

## Costs

Colab balance 2,096.47 before and 2,087.40 after (about 15 min of one A100, a shared meter with another agent's sessions, so not separable).

## What the arm needs next (owner)

Per the registration's owner_answers_by_step, no Vani row moves until the owner answers: (1) R12 scope naming
EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS, (2) role_fit labels and titles/locations travelling, (3) the one held-out read (J1 supplement).
Then: the door constant (security-impact statement), the train export, three seeds at the registered caps (27 h, about 182 units).
