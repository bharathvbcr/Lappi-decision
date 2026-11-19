# Fable's ruling: ordering, successor gate and attribution diagnostic, 2026-11-19 (verbatim)

Asked by the lead session after the owner's next-wave rulings (owner-ruling-2026-11-19-next-wave.md), read-only,
model claude-fable-5-2 (agent aecaeb23d7fef7336). Owner delegated ("ask fable"); a recommendation, not an owner ruling.

---

Nothing was edited, committed or run. Labels: [V] read this session, [I] inferred, [U] unverified. `W/` is `/Users/bharath/Code/research/Lappi-decision/build/wt-j5/`.

**Navigation: every citation is read- or grep-derived, not graph-confirmed.**
- **DevMap:** no store exists in `W/`. Main's index is fresh (generation 4390) but answered `Unavailable` with `walk_incomplete` for `load_registration`, and the driver is not on main.
- **GitPulse:** `gitpulse_insights` returned `ok:false` on every facet (git deferred under load).
- **ListAgents:** not available in this session.
- **Gap owed:** the lead should append `GAP-J5-ORDERING-RULING-NAV-NO-WT-STORE-GITPULSE-DEFERRED-2026-11-19`.

## 1. Ordering

**Rule: the successor's whole gate is committed before any attribution number is read, and no attribution number may set or change any successor field.**

- **Attribution forecasts the gate.** The Mac has no fla kernel, so MPS runs the torch reference (`W/tools/lora_reference_run.py:242-243`) [V]. fla-CUDA against torch-reference-CUDA is therefore a near-direct forecast of CUDA against MPS. A bound, dtype or TF32 setting written after it is fitted (`W/AUDIT/job-model-2026-11-09/j5-smoke-2026-11-19/fable-ruling-2026-11-19.md:29`).
- **What "Attribution first" meant.** My line at `fable-ruling…md:51` meant before the successor's CUDA steps, not before its gate is written. That order still holds.
- **No "pre-stated rule" lets attribution pick the config.** Any threshold in such a rule would itself be written after the J5 numbers. The config is fixed by what the arm runs:
  - train side: bf16 on CUDA with fla (J5 registration `:28`);
  - score side: MPS bf16 (`W/AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-r12-amend-and-j5.md:118`);
  - TF32: off, set and read back (cublas and cudnn `allow_tf32` false, matmul precision `highest`).
- **Attribution may only stop the successor, on integrity facts.** These are a non-finite vector, or a kernel read-back that is not the arm's stated binding. The owner may also end the arm after reading it.
- **Any other change after attribution is a third registration with a new owner yes.**

## 2. Successor registration: gate fields

**Names**
- Registration: `job-model-lora-quick2-2026-11-19`, in `campaign/job-model-lora-quick2-preregistered.json`.
- Arm: `e_quick2`. Ledger: `ledger/job-model-lora-quick2-2026-11-19.jsonl`.
- Exception: `EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS`, marked "named, not in force". It follows the J5 pattern `EXC-<ruling date>-<arm>-COLAB-TRAIN-ROWS`.
- J1 key: `amendment_2026_11_19_lora_quick2_supplement`. The J5 supplement does not transfer (`W/campaign/job-model-preregistered.json:800-804`).

**Reference and code path**
- The reference is the same adapter and the same token ids through `tools/job_lora_run.py --mode smoke-logits --device mps`.
- Exists: `mps` is an admitted device (`W/tools/job_lora_run.py:98, 571`), and `smoke-logits` (`:1354-1384`) and `compare_logits` (`:900-917`) are written [V].
- Never run: the real 2B on MPS. The tests exercise neither CUDA nor MPS (`W/python/tests/test_job_lora_run.py:5-6`), and step 4 was not run (`SMOKE.md:30`).
- To write:
  - a per-slot comparison with a verdict, because `compare_logits` returns only a pooled count and `index.json` carries no slot (`:1367-1377`);
  - TF32 set and recorded;
  - a new exporter scope and pin for the gate rows, because the exporter binds the J5 file, the J5 exception and one floor pin (`W/crates/qd-heads/src/j5_export.rs:59, 186-192, 546-551`);
  - the `--score` mode, which does not exist (`:91-97`); it is needed only after the gate.

**Condition**
- Per row, argmax over the first K letter logits, CUDA against MPS.
- Agreement is computed per slot for the four slots, and pooled.

**Rows**
- Source: `qd-prep job-floor` (`W/crates/qd-prep/src/job_floor.rs:1-22`) under a new config that differs from the J4 one only in `seed` (20261119) and `kind`. The config sha256 goes in the registration before generation.
- Filter: drop every context whose sha256 appears in the J4 floor `rows.jsonl` (pin `8c8a8472…`), and record the dropped count.
- Rendering: slot prompts, as the `synthetic-only` scope renders them.
- Size: expect about 4,000 rows [I]. A slot left with fewer than 500 rows is `not_run`, never pass (500 is J1's readiness minimum, `job-model-preregistered.json:343`).
- Safety: the generator opens no pool, val, held-out or owner file.
- Two things to check before generating:
  - That a new seed gives different contexts rests only on a unit-test name (`W/crates/qd-prep/src/synth_career.rs:1836`) [U]; the sha filter is what enforces it.
  - Confirm the `Target roles` header is generator-made, not the owner's summary (`owner-ruling…md:98`) [U].

**Adapter**
- The successor trains its own: 50 steps on the J4 floor, seed 0 (as J5 `:66`).
- It never uses adapter 6058d628 or the 4a8405f5 logits.

**Bound**
- Purpose: a train-side decision must be the score-side decision closely enough that val selection cannot move.
- Rule: per-slot agreement at least 0.995, that is flips at most floor(0.005 × n_slot), on each of the four slots.
- Derivation: 91 val lines per slot × 0.005 = 0.46, under one expected flipped val line (J5 `:72`).
- Precedent: the figure is borrowed from `tower_decisions` in `W/AUDIT/ojas-span-extract-2026-11-08/parity-preregistered.json:28-31`, written 2026-11-08 for near-ties between two implementations (`:37`). Say it is borrowed, and copy its `not_run_rule` (`:36`).
- Disclosure: the registration must state that bf16-vs-fp32 on CUDA read 91 probe flips in 16,164 (0.9944), which forecasts a narrow outcome.

**Scorer dtype**
- MPS bf16.
- If the load or forward raises, the scorer is fp32, recorded as a departure. An exception decides this, never a number.
- Pin the Mac environment in a ledger row before the MPS forward. The ml venv now holds torch 2.14.0, not CLAUDE.md's 2.12.1 [V, dist-info listing].

**Stop**
- Any slot below 0.995 stops the arm.
- Any `not_run` stops the arm.
- A CUDA read-back of the torch reference stops the arm.
- A door or screen refusal stops the arm.
- The arm reads "above / not shown" only.

**No rerun**
- One CUDA logits file, with its sha256 in a ledger row before download.
- One MPS forward and one comparison.
- A session that dies before `logits.f32` is written may be retried once. After both files exist, nothing is re-forwarded.

**`read_before_writing`**
- Everything in J5 `:9`.
- All of `compare.json` and `margins.json`.
- `SMOKE.md:25-28`, including the loss curve and 2,835 tok/s.
- The 0.995 table at `fable-ruling…md:33-39`.
- That J5's TF32 state was unrecorded.
- Label: "designed after the J5 smoke's parity numbers were read".

**Copy from J5:** `:10-29`, `:30-43`, `:53-58`, `:71-76`, `:82-83`, `:86-88`.

**Change from J5:**
- `:3-9` (name, status, exception, ruled_by, label, read list).
- `:52` and `:59`: the torch pin is 2.10.0+cu128 (`:94`).
- `:61-70`: drop step 2, the stopped comparison.
- `:74` and `:85`: the J1 key and the ledger.
- `:80-81`: redo the cost. At the smoke's 2,835 tok/s, 32.9 M tokens is 3.2 h per epoch, about 29 h and 195 units for three seeds [I, on short rows]. That is over J5's 15 h cap and near rule 4's $20 line, so the cap needs an explicit statement.

**Owner answers by step**
- Registration, attribution and the synthetic gate: none beyond "Yes, register it".
- Door constant, train export and any upload: the R12 scope answer naming this exception, and the role_fit labels and titles/locations answer. Both are recorded verbatim with a security-impact statement, because this widens access (`owner-ruling…md:29-32`).
- J1 supplement key and the frozen row: the held-out read answer. Without it the arm is val-only (`:222`).

## 3. Attribution diagnostic

**Registration**
- Name: `cuda-fla-attribution-quick-2026-11-19`, with its own ledger and family.
- `exception`: none; synthetic rows only.
- Rows: the parity-floor export only (4,041 bare contexts), re-exported under this registration. The old manifest names the J5 exception, file and sha (`job_lora_run.py:340-350`). The `rows.jsonl` sha256 must equal `84952b069e21…f9d9` (ledger run 701b8629) as an identity check.
- All arms are fp32 on CUDA, with seed 0 recorded, run in this order:
  1. as-found flags, fla: must reproduce vec sha `5d5627b0…` of 701b8629; a mismatch is reported.
  2. fla, TF32 off.
  3. a repeat of arm 2, for the noise floor.
  4. fla, TF32 on.
  5. all four kernels on the torch reference, TF32 off.
  6. only `chunk_gated_delta_rule` on the reference.
  7. only `causal_conv1d_fn` on the reference.
- An arm the cap cuts is `not_run`.
- Each arm records: TF32 as found and as set (cublas, cudnn, matmul precision), the kernel read-back, the vec sha256 and the wall time.
- Outputs: pairwise max and mean row rel-L2 with fixed-probe flips, and each arm against `features/2b/floor/vec.f32` on the Mac.
- No pass bar, no verdict and no named cause.
- Limits: 1 h cap, one session, one retry, about 7 units at 6.73 per A100-hour.
- It may not touch: any adapter, any letter logits, any slot prompt, the gate rows, MPS, a Vani row, or a J5 value. It is never cited as gate evidence.

**Driver change**
- **Replace the single binding with a closed table.** `job_lora_run.py:72-77, 221, 236-241` become a table keyed by registration name, giving the file, family, exception or none, the admitted modes and scopes, and the kernel policy.
- **Mark J5 stopped.** `job-model-j5-lora-quick-2026-11-19` sits in a stopped set citing the verdict row, and no other registration may name the J5 exception.
- **Stop test, failing first:** `test_the_stopped_j5_registration_is_refused_by_every_model_mode`. It fails today because `load_registration` loads the real file. The existing test at `test_job_lora_run.py:198-205` asserts that load; its expectation changes because the arm is stopped, and its field assertions move to a fixture.
- **Make the kernel policy per arm.** `check_kernels` (`:609-614`) takes the arm's expected binding. Train modes keep the refusal. The attribution mode requires the read-back from `backbone.linear_attention_kernels` (`W/python/qd_train/backbone.py:757-779`) to equal the arm's binding exactly, and refuses otherwise. `lora_reference_run.py` is not changed.
- **Kernel test, failing first:** extend the test at `:396-408` so the reference on CUDA is admitted only under the attribution registration and arm. Today that is a TypeError.
- **Forcing the reference is unverified [U].** The dispatch wrapper is itself wrapped (`transformers/integrations/hub_kernels.py:866-888`). The lead must prove the rebind on the A100 in the pinned env by read-back plus a vec that differs from arm 2. A skipped GPU test is "not run".

**Order of commits** (each alone, on `j5/integrate` or on main after the fast-forward)
1. The gap line.
2. This ruling, verbatim, as an AUDIT record.
3. The successor registration with the gate above, the gate-rows config sha, and the exception named but not in force.
4. The attribution registration.
5. The driver's failing tests, then the table, the stopped-J5 refusal, the per-arm kernels and TF32 recording; the exporter's attribution re-export with its tests.
6. Only then the attribution session, its ledger rows and report.
7. The successor's gate-rows scope and per-slot comparison with tests, the gate rows, the Mac environment row, then the synthetic gate.
8. After the owner's answers, in this order: the R12 and role_fit record, the door constant with its security-impact statement, the J1 supplement, the export.
