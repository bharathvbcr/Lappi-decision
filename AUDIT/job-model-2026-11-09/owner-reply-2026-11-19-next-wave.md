# Owner reply after the J5 smoke stop, and Fable's next-wave recommendation, 2026-11-19

## Owner reply (verbatim, in full, chat, 2026-11-19 ~13:56Z)

> Next wave, ask fable

Read (per Fable, below) as a delegation to define and start the next wave, **not** as the fresh explicit
owner yes that a successor LoRA quick arm requires (fable-ruling-2026-11-19.md:44, 79). No Vani row,
no reuse of EXC-2026-11-19-J5-COLAB-TRAIN-ROWS, no step-4 MPS forward and no HF deletion follow from it.

## Fable's recommendation (verbatim)

Asked by the lead session, read-only, model claude-fable-5-2 (agent a8212cfc47a17c8ef). A
recommendation to the owner, not an owner ruling.

---

**Navigation.** Every citation below is read- or grep-derived, not graph-confirmed.
- **GitPulse:** `gitpulse_insights` returned `ok:false` on every facet, twice (git deferred under load).
- **DevMap:** no store exists in `build/wt-j5`, and main's index reports `is_fresh:false`.
- **ListAgents:** not available in this session.
- **Gap owed:** nothing was appended (read-only). The lead should record `GAP-J5-NEXTWAVE-NAV-GITPULSE-DEFERRED-NO-WT-INDEX-2026-11-19`.

Labels: [V] read this session, [I] inferred, [U] unverified. `W/` means `build/wt-j5/`.

## 1. What "Next wave, ask fable" means

It reads as "proceed with what comes next", not as the fresh yes for a successor LoRA arm.

- **It has the shape of a delegation.** The owner's two real decisions on 2026-11-19 were explicit option choices; "Ask fable and proceed" was recorded separately as a delegation (`AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-r12-amend-and-j5.md:12-20`) [V].
- **It answers nothing the ruling asked for.** My ruling requires "New file, new name, new owner yes" (`W/AUDIT/job-model-2026-11-09/j5-smoke-2026-11-19/fable-ruling-2026-11-19.md:44, 79`). The reply names no arm, extends no exception (`owner-ruling…md:29-30`) and answers none of the four open questions (`W/HANDOFF/job-model-j5-quick-2026-11-19.md:27-28`) [V].
- **"Next" already has a registered meaning.** J5 is "LoRA only for slots the refuter flags" and J6's entry is "J4/J5" (`docs/lappi-v2-job-plan-2026-11-09.md:147-148`); the refuter read "not pursued" on all four slots (`HANDOFF/job-model-j4-2026-11-13.md:20`) [V].
- **My recommendation cannot stand in for the owner's yes.** I wrote the ruling that asks for it.

What an agent may do now:
- Record the reply.
- Land the stop record.
- Run synthetic-only diagnostics under their own quick registration.
- Do ruling and scoping work that uses no GPU.
- Put the successor question to the owner as explicit options.

What an agent may not do:
- Export or upload any Vani row.
- Reuse `EXC-2026-11-19-J5-COLAB-TRAIN-ROWS` for another arm.
- Run the MPS forward for step 4 (see 4a).
- Re-gate the stopped comparison (ruling `:23`).

## 2. The next wave, in order

| # | Lane | Goal | Needs | Pre-registration | Stop condition |
|---|---|---|---|---|---|
| 1 | Record and ask | The owner's reply verbatim, this recommendation, and the owner questions as options | No GPU; a commit on `j5/integrate` | None; an AUDIT record committed alone (pattern at `owner-ruling…md:5-6`) | None |
| 2 | Land `j5/integrate` | Put the stop record and the door, exporter and driver on main | An explicit owner ask to merge (push is a separate ask); owed gates re-run under `tools/mac_heavy.sh` | None | Any red gate, or a peer claim on the files |
| 3 | CUDA attribution diagnostic | Attribute the fp32 gap between CUDA-fla and the torch reference on the same VM, with TF32 state set and recorded | No owner yes: synthetic floor rows only, under rule 4's $20 line (`CLAUDE.md:75`). About 7 units for a 1 h cap at 6.73 units per A100-hour [I, from `W/campaign/job-model-j5-lora-quick-preregistered.json:77` and `SMOKE.md:26`] | Its own quick registration, written before step 0 | One session and one retry cap, given the three dead sessions at `SMOKE.md:51-54`; no pass bar |
| 4 | Rulings and scoping, no GPU | Rule on the LoRA-2B box draft's open items; scope J6 | "Ask fable" covers the box rulings: the draft says "the owner or Fable rules" (`campaign/lora-2b-box-2026-11-18.draft.json:4`). J6 execution would need `mac_heavy` and a Vani-rooted session | The box stays a draft until every open ruling is written in; its parity run needs its own registration (`:41`). J6 needs a registration before any calibration or flip metric | No box CUDA step while `stale_code_shards` (`:73`) and `cuda_parity_bound` (`:71`) are open |
| 5 | Successor LoRA quick arm | The form in ruling `:43-51`: gate on CUDA vs Mac torch-MPS letter argmax | A fresh explicit owner yes, plus answers on R12 scope, role_fit labels and titles travelling, and the held-out read. At most about 101 units [V, J5 registration `:77`] | New file and name, new exception id, new J1 supplement, `read_before_writing` listing every number in ruling `:25-29` | Scorer dtype, stopping result and no rerun fixed before the MPS forward (ruling `:50`) |

Notes per lane:

- **Lane 2 is a fast-forward today.** `j5/integrate..main` is empty and the branch is 17 commits ahead [V]. Main carries the J5 registration but not the verdict row, `SMOKE.md` or the ruling [V]. The handoff's test results (`:15-16`) are the lane's claims; I did not re-run them.
- **Lane 2 needs a security-impact line for the owner.** Merging lands a compiled, admissible cloud exception (`W/crates/qd-preflight/src/pool_policy.rs:62, 349`) whose only arm is stopped.
- **Lane 3 needs code first.** The driver binds to the one stopped registration (`W/tools/job_lora_run.py:72-76, 221-238`) and refuses the torch reference on CUDA (`:610-614`). `rg -uu` finds no `tf32` or `matmul_precision` in the driver, `python/qd_train` or the setup script [V].
- **Lane 3 guardrails:**
  - It forwards only the 4,041 floor contexts already forwarded on CUDA; fresh rows stay reserved for a successor's gate (ruling `:49`).
  - It touches neither the step-50 adapter nor the 4a8405f5 logits, and runs no MPS forward.
  - It names no suspected cause (ruling `:70`).
  - It is not "step (i)" of an arm that does not exist, and it cannot reopen J5 (`:23`).
- **Lane 3 also feeds lane 4.** The box draft's parity bound is open on the same kernel, and the J5 fp32 numbers now belong in the box draft's `read_before_writing`.
- **Lane 4 blockers visible in the box draft:** the 0.8B parity set 291198f3 is not on this Mac (commit 8133970e). I read only the first 260 characters of each open ruling, so I rule on none of them here.
- **J6 is scoping only [U].** I read its table row, not its readiness criteria. It owes a measured latency row (`docs/lappi-v2-job-plan-2026-11-09.md:41-43`), and promotion needs two 100-label windows per slot (`:142`).
- **The Gemma bake-off is not in this wave.** Its entry (at least 30 held-out owner labels, `docs/lappi-v2-plan-2026-10-20.md:396`) is not shown met [U]: 28 keys were owner-labelled at snapshot (`campaign/job-model-preregistered.json:172`). The Gemma download yes and licence read are still open (`HANDOFF/lappi-v2-plan-2026-10-20.md:48`).

**Does the successor arm belong in the wave?** Only as lane 5, parked behind the owner's yes, and after lanes 2 and 3. Attribution (lane 3) runs regardless, as a stand-alone diagnostic.

## 3. First action, and what must be written before any GPU step

**First action.** In `build/wt-j5` on `j5/integrate`, write `AUDIT/job-model-2026-11-09/owner-reply-2026-11-19-next-wave.md` with the owner's four words verbatim and this recommendation, and commit it alone. Do not commit it on main: that turns lane 2's fast-forward into a merge. Then ask the owner, as options: merge yes/no, successor arm yes/no, and the four open questions.

**Before any GPU step (lane 3):**
1. The AUDIT record above.
2. The gap line named at the top, appended with `O_APPEND` and `fsync`.
3. A registration such as `campaign/cuda-fla-attribution-quick-2026-11-19-preregistered.json`, stating:
   - rows = the parity-floor export only;
   - `read_before_writing` = every number in `W/…/compare.json`, `margins.json` and `SMOKE.md:25-28`;
   - TF32 on and off as recorded arms;
   - no pass bar, a 1 h cap, auto-stop, and the units estimate.
4. The diagnostic code and its tests, with a ledger file named for the registration.

**Additionally, before any lane-5 step:**
- A new `campaign/…-preregistered.json` and a new owner-ruling AUDIT file with a new exception id.
- A new J1 amendment key (a supplement) for the held-out read.
- A dated note at `docs/lappi-v2-plan-2026-10-20.md:71`.
- The door constant and driver binding changed, with tests that fail first.

## 4. Constraints you might be missing

- **a. Do not run step 4 informally.** The CUDA logits from 4a8405f5 are already on the Mac (`SMOKE.md:29-30`). One MPS forward reads the only unread comparison a successor could gate on, and continues a stopped arm (rule 2, `CLAUDE.md:71`; J5 registration `:89`).
- **b. Rule 3 and the held-out read.** `e_quick` never reached a frozen row, so no read was consumed. The J1 supplement names the J5 file and exception (`campaign/job-model-preregistered.json:800`) and does not transfer to a successor.
- **c. Rule 8.** Everything in lanes 3 and 5 is quick and cannot promote (`CLAUDE.md:87`). J6 serves nothing from J5 (`owner-ruling…md:213`).
- **d. Ruling 12 scope.** The amendment defaults to J5-only (`owner-ruling…md:29-30`). It covers redacted train rows only: not val, held-out, owner labels, signatures or the target summary (`:16`). Whether role_fit labels and unredacted titles and locations may travel is still unanswered (`:31-32`).
- **e. The HF archive.** `GAP-JOB-HF-ARCHIVE-OF-MAC-ONLY-DATA-UNATTRIBUTED-2026-11-19` is open (`gaps.jsonl:2348`): held-out lines, val, the events snapshot and posting keys sit off the Mac. Delete-or-ratify is the owner's call, and nothing is deleted meanwhile.
- **f. A second HF dataset is uninspected.** `lappi-decision-data-2026` (`owner-ruling…md:67`) is named in the untracked `data/ARCHIVED_TO_HF.md` on main [V].
- **g. No HF token on a Colab VM** (`owner-ruling…md:63`).
- **h. The ml venv.** `/Users/bharath/.venvs/ml` exists again [V], but its package versions are unverified [U] (`gaps.jsonl:2349`). Any MPS gate depends on it.
- **i. Shared Colab meter.** Another agent shares it (`SMOKE.md:55`), so units are not separable unless sessions are sequenced.
- **j. Unpushed main.** Main is 5 commits ahead of `origin/main` [V].

## Recommendation

Treat "Next wave, ask fable" as a delegation to define and start the next wave, not as approval of a successor LoRA arm. Start by committing the reply and this recommendation alone on `j5/integrate`, then ask the owner for the merge and for an explicit yes or no on the successor, together with the four open questions. While that is pending, land the stop record on main by fast-forward once the owner agrees. Then run the stand-alone, synthetic-only CUDA attribution diagnostic under its own quick registration, on the already-forwarded floor rows, with no pass bar. Use the no-GPU time to rule on the box draft's open items and scope J6, which is the registered next phase of the job track. Hold the successor arm, every Vani row, the step-4 MPS forward and any HF deletion until the owner answers in explicit terms.
