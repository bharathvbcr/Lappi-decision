# HANDOFF: next wave after the J5 stop (successor registration, attribution diagnostic, synthetic gate), 2026-11-19

## Update 20:06Z: the quick2 synthetic gate PASSED
- Verdict row (kind job-model-lora-quick2-gate-verdict) in ledger/job-model-lora-quick2-2026-11-19.jsonl; report
  AUDIT/job-model-2026-11-09/lora-quick2-gate-2026-11-19/RESULT.md. role_fit 4/1099 flips (allowed 5), sponsorship 0/931,
  work_mode 0/779, seniority 0/1035; MPS stayed bf16.
- Owner rulings after the attribution (AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-after-attribution.md): build the gate (done),
  merge (main fast-forwarded to c41cd879, not pushed), door refuses the stopped J5 exception (done, 8b4613e3 + c41cd879), inspect the data
  archive (done: 79 HF-only files incl. held-out/val; GAP-DATA-HF-ARCHIVE-HOLDS-HELDOUT-OFF-MAC-2026-11-19).
- Branch wave3/quick2-gate (worktree build/wt-j5), not merged: Fable's readings ruling, the record-only amendment b3a37d53, the gate code
  b0019532 (+ two test fixes), ledger rows, the gate report.
- **Next, owner only:** R12 scope naming EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS; role_fit labels and titles/locations; the held-out
  read; then the door constant, the train export and three seeds (27 h cap, about 182 units). Also: merge wave3/quick2-gate; the data
  archive (delete, restore-then-delete, or keep).


## Measured
- ledger/cuda-fla-attribution-quick-2026-11-19.jsonl: started c8a8b86e, arms 9c7d89ae, 20ef65b6, 3078d810, 1c4ac25c, b57885e3, c2f2ae59, cdf905b4, ended 5bb682cb, then the Mac compare row.
  All quick, no pass bar. 7/7 arms completed on one A100. a1 = J5 701b8629 bit for bit; noise floor 0. Only chunk_gated_delta_rule on the
  torch reference: 3.1e-6 from ojas, 0 flips; only the conv: 1.40e-3, 4 flips; TF32 on: +9.2e-4. Report:
  AUDIT/job-model-2026-11-09/cuda-attribution-2026-11-19/RESULT.md.
- Merge gates for j5/integrate at ae2982ec (clean worktree, mac_heavy): AUDIT/job-model-2026-11-09/j5-merge-2026-11-19/gates-ae2982ec.txt.
- HF archive check, restore and deletion: AUDIT/job-model-2026-11-09/hf-archive-check-2026-11-19/RESULT.md.

## Changed
- Owner reply and rulings: AUDIT/job-model-2026-11-09/owner-reply-2026-11-19-next-wave.md (18ca3862),
  owner-ruling-2026-11-19-next-wave.md; Fable's rulings verbatim: fable-ruling-2026-11-19-successor-and-attribution.md (44aa44d4).
- main fast-forwarded 188f9a33 -> b87e082b (j5/integrate: door, exporter, driver, J5 stop record). **Not pushed** (main is ahead of origin).
- 8e7157b6 campaign/job-model-lora-quick2-preregistered.json + data/synth/career-floor-lora-quick2-gate-2026-11-19.json (gate committed
  before any attribution number). ae2982ec campaign/cuda-fla-attribution-quick-preregistered.json.
- Branch wave2/attribution (worktree build/wt-j5), not merged: f8a34841 J5 driver refuses its stopped registration in every model mode;
  tools/cuda_attribution_run.py with tests (fail first, pass after: AUDIT/.../cuda-attribution-2026-11-19/tests-fail-first-and-pass.txt;
  7 passed on the A100 too); e5d22c38 the run's ledger rows and report.
- HF dataset Bharathvbcr/lappi-decision-build-2026 deleted after a hash-verified restore into build/ (GAP-JOB-HF-ARCHIVE-… closed).

## Open
- **Owner, before the successor's gate is built:** read the forecast facts below. Proceed to the synthetic gate as registered, or end the successor arm.
  The gate, bound (0.995 per slot) and dtype are not changed by these numbers (rule 2; any change is a third registration).
- If proceeding (Fable's order, step 7): exporter gate-rows scope with its own pin and tests; driver registration table admitting
  job-model-lora-quick2 (J5 stays stopped) with a per-slot comparison; generate the gate rows (qd-prep job-floor with the committed config,
  filter J4 floor contexts); Mac ml-venv environment row; then one CUDA gate-adapter + logits session and one MPS forward.
- **Owner, before any Vani row for the successor:** R12 scope naming EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS; role_fit labels and
  titles/locations; the held-out read. lappi-decision-data-2026 and qd-campaign-archive-2026 are uninspected.
- Gaps: GAP-J5-NEXTWAVE-NAV-GITPULSE-DEFERRED-NO-WT-INDEX-2026-11-19, GAP-J5-ORDERING-RULING-NAV-NO-WT-STORE-GITPULSE-DEFERRED-2026-11-19.
- Merge wave2/attribution to main and any push: owner's call.

## Forecast facts for the successor's gate (put side by side, none decides it)

- fla vs torch reference on CUDA, fp32, TF32 off (a2 vs a6): max row rel-L2 1.42e-3, 4 fixed-probe flips in
  16,164 (agreement 0.99975; per slot {"role_fit":1,"seniority":0,"sponsorship":1,"work_mode":2}), above the gate's 0.995 on this probe.
- J5's CUDA bf16 vs CUDA fp32 on the same rows: 91 flips in 16,164 (0.9944), below 0.995.
- The gate itself (bf16 on both sides, CUDA fla vs Mac torch-MPS, letter argmax over K on fresh rows, after 50 LoRA steps) is
  unmeasured. The probe is a random projection, not the letter readout.

## Departures from Fable's section 3 (disclosed)
- Rows were admitted by their sha256 pin and count, not re-exported under the new registration (the J5 manifest is not consulted).
- A separate tool (tools/cuda_attribution_run.py) plus a path-keyed stopped-registration refusal in the J5 driver, instead of a
  registration table in the driver. The successor registration's trainer.tool text still describes the table; when the successor's
  driver work is done it must match that text or record a dated amendment.
- The HF dataset was deleted without first asking peer sessions whether anything depended on it (none was known; its author is unknown).
- The VM's "7 passed" rests on the cell's printed tail; /content/attr-tests-vm.log was not downloaded before the VM was cleaned.
- Scope of the merge gate: qd-preflight, qd-heads, the driver pytest and ruff. A grep (not -uu) found no test enumerating campaign/*.json
  or data/synth/ (only test_training_launchers_marker.py globs campaign/*.sh); the wider suite was not run.

## Not enforced on main yet
- main's tools/job_lora_run.py still loads the stopped J5 registration (the refusal is on wave2/attribution, unmerged).
- The door (crates/qd-preflight/src/pool_policy.rs) and the exporter still admit EXC-2026-11-19-J5-COLAB-TRAIN-ROWS on every branch;
  refusing a stopped exception there is a security change for the owner to approve.

## First command for the next lane
```
jq -c 'select(.kind=="job-model-lora-quick2-gate-verdict") | {gate, per_slot}' ledger/job-model-lora-quick2-2026-11-19.jsonl
```
(on branch wave3/quick2-gate, worktree build/wt-j5)
