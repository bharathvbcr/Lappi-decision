# Fable's ruling: the quick2 gate's open readings and row pins, 2026-11-19 (verbatim)

Asked by the lead session after the owner's "Build the gate", read-only, model claude-fable-5-2 (agent a920608a933a66539).
A recommendation, not an owner ruling.

---

Nothing was edited, committed or run; I only read files and `git log` / `git diff --stat`. Labels: [V] read this session, [I] inferred, [U] unverified. `R` is `/Users/bharath/Code/research/Lappi-decision/build/wt-j5/campaign/job-model-lora-quick2-preregistered.json`, `D` is `/Users/bharath/Code/research/Lappi-decision/build/wt-j5/tools/job_lora_run.py`.

**Navigation: every citation is read- or grep-derived, none graph-confirmed.**
- **DevMap:** no store in `build/wt-j5` (the call refused and did not fall back). Main's store answers, but it does not hold this branch.
- **GitPulse:** `gitpulse_insights` returned `app_unserved` for worktrees, agents, changes and collisions (1600 ms timeout). That is unscanned, not clean.
- **ListAgents:** not available in this session.
- **Gap owed:** the lead should append `GAP-QUICK2-GATE-AMENDMENT-NAV-NO-WT-STORE-GITPULSE-UNSERVED-NO-LISTAGENTS-2026-11-19`.

## 1. Non-finite MPS logit with no exception: a stop

The lead's reading holds, but "raises" needs a tighter definition than the lead gave.

- **A non-finite logit is a number.** `R:70` says "an exception decides this, never a number", and `R:72` lists a non-finite logit as a stop. Falling back to fp32 on one would let a number choose the dtype.
- **The driver turns that number into an exception.** `forward_rows` checks finiteness for vectors only (`D:1016-1017`), so a non-finite logit surfaces as a `JobLoraRefusal` in `compare_logits` (`D:930-931`). The driver's own refusals must therefore not count as "raises".
- **Signals and the cap also raise.** SIGTERM becomes `RunTerminated` (`D:1255-1256`) and the wall-clock cap raises `JobLoraRefusal` (`D:996-999`). Read literally, a memguard kill would switch the scorer to fp32 and contradict question 2.
- **Ruling:** the fp32 trigger is an exception from torch, transformers or the MPS backend during the bf16 load or forward. `JobLoraRefusal`, `RunTerminated`, `KeyboardInterrupt` and `SystemExit` are never triggers.
- **MPS out-of-memory is a trigger.** It is a torch `RuntimeError`, so the literal text sends it to fp32; I would not narrow that. If fp32 then raises, the arm stops.
- **`PYTORCH_ENABLE_MPS_FALLBACK` must be unset and recorded.** With it set, unsupported ops fall back to CPU silently and the exception rule can never fire.
- **Finiteness covers the first K logits per row only.** Columns past K are `-inf` by design (`D:1009-1013`).

## 2. Process killed before `logits.f32`: one identical retry per side

The lead's reading holds, with the cause left out of the rule.

- **The clause covers both sides.** `R:73` names "one CUDA logits file" and "one MPS forward" and then gives the retry sentence. Each side writes its own `logits.f32`, and a death before it leaves no number to select on.
- **Do not condition on memguard.** A memguard kill leaves no log on this Mac (CLAUDE.md, environment facts), so the cause is unprovable. Any death before the file counts, whatever killed it.
- **Scope:** one retry per side, with identical configuration. A second death on a side stops the arm.
- **"Written" needs a definition.** `tofile` is not atomic (`D:1383-1384`). I would define it as a completed terminal ledger row carrying `logits_sha256`; a partial file with no such row is moved aside, recorded and never read.
- **A SIGKILL leaves no terminal row.** The lead appends a death row by hand before the retry.
- **A retried CUDA session retrains the adapter.** The MPS side uses the adapter sha named by the surviving CUDA `index.json`.
- **No MPS wall-clock cap is registered.** I would use the gate's 1 h (`R:103`); a cap hit counts as that side's one death.

## 3. Recording the row pin after generation, before any export: legitimate

- **Why it is legitimate.** The config sha is committed (`R:59`; the file hashes to `7c6c00b2…` in `git`-tracked `data/synth/` [V]), the 500 minimum is committed (`R:63`), and no model number exists at that point.
- **The per-slot counts must be recorded before the export.** They fix `n_slot`, the allowed flips and any `not_run`. A `not_run` slot stops the arm (`R:72`) before any CUDA spend.
- **One generation only.** No reseed, no config change and no regeneration to lift a slot over 500; that would be a third registration (`R:74`). Running the same command twice to check the bytes are identical is fine.
- **Pin the filtered set too.** The lead's list pins qd-prep's outputs, which are pre-filter. The filtered rows file and the exported gate `rows.jsonl` and manifest need their own sha256.
- **Filter key:** membership of `context_sha256` in the J4 floor's set, regardless of slot or class. That is the literal text of `R:61` and the strictest reading.
- **Binary provenance is partly inferred.**
  - The kept file is `build/job-model-2026-11-09/bin/qd-prep-a49af5a6…` in the main checkout [V it exists; U its hash, I did not hash it]. It is mode 0644, so it needs a copy or chmod to run.
  - `git log` shows `synth_career.rs` and `job_floor.rs` last changed at `1cf80684` [V].
  - `git diff --stat 1cf80684 HEAD -- crates/qd-prep` shows `main.rs`, `lsh.rs`, `dedupe.rs` and others changed [V]. So "generator unchanged" holds for those two files only, and the kept binary is the right one to use.

## 4. Integer bound: confirmed

- **Equivalence.** For integer flips, `flips <= floor(0.005 x n)` is `flips <= n // 200`, which is `flips * 200 <= n`. It is also exactly `(n - flips)/n >= 0.995` (`R:68`). The integer form avoids float rounding at multiples of 200.
- **Pooled agreement is reported only** (`R:67`), as is `max_abs_diff`.
- **Tie rule.** bf16 logits can tie exactly. Argmax is `np.argmax` (lowest index) on the stored f32 values on both sides, as `D:932` does today.
- **`n_slot` must equal the pinned count.** Any mismatch is a refusal.

## 5. Other points to settle in the same amendment

- **The amendment changes the registration's sha256.** Manifests bind it (`D:363-364`). Every export must come after this commit, and no other amendment can land before the comparison.
- **The 50 steps.** Train mode over the `synthetic-only` export, `--max-steps 50`, seed 0, 16,384 batch tokens, with the schedule built over 50 steps (`D:741-746`). J5 run 01430a82 ran the same shape.
- **One adapter file, one rows file.** Both sides load the same adapter by sha256 and the same gate rows by manifest sha256. `run_compare` checks rows (`D:956-959`) but not the adapter sha; the per-slot comparison should refuse a mismatch.
- **TF32.** `cudnn.allow_tf32` was found True on the VM (`RESULT.md:18`), so the setter matters. A read-back that is not off refuses before step 0 and uses the CUDA retry.
- **Batch budget.** 16,384 tokens on both sides (`R:90`, `D:1095-1097`).
- **Comparison code.** It is committed with tests before either logits file exists, and run once.
- **Driver shape.** `R:84` says "closed table", and today the driver has one binding plus a path-keyed stopped set (`D:71-86`). If the lead builds anything other than the table, the HANDOFF requires a dated departure; add that line to this amendment if it applies.
- **Attribution.** The amendment should state that no value in it was chosen from `RESULT.md` (`R:74`).

## Amendment

Key: `amendment_2026_11_19_gate_readings_and_row_pins`. Values in `<…>` exist only after the single generation and are filled before the commit.

```json
"amendment_2026_11_19_gate_readings_and_row_pins": {
  "written_utc": "2026-11-19",
  "kind": "record-only. Readings of text this file leaves open, and pins of the gate rows. No committed value is edited; no bound, slot, seed, dtype, row rule or stop condition is moved (kill_and_stop.rule_2, kill_and_stop.amendments). Committed alone.",
  "written_before": "any export under this registration, any CUDA or MPS step of this arm, any adapter and any logit. Written after one generation of the gate rows (counts only; no model was involved) and after the attribution report was read (AUDIT/job-model-2026-11-09/cuda-attribution-2026-11-19/RESULT.md). No value here was chosen from an attribution number (gate.attribution_relation).",
  "ruled_by": "the owner ('Build the gate', AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-after-attribution.md) and Fable (claude-fable-5-2), read-only ruling of 2026-11-19 on these readings; a recommendation recorded by the lead, not an owner ruling",
  "registration_sha256_note": "this commit changes this file's sha256, which every rows manifest binds. Every export of this arm is made after this commit. No further amendment is committed between the first export and the comparison.",
  "scorer_dtype_reading": {
    "trigger": "the scorer is fp32 only if an exception raised by torch, transformers or the MPS backend escapes the model load or the forward at bf16 on MPS. An MPS out-of-memory RuntimeError is such an exception.",
    "not_a_trigger": "the driver's own refusals (JobLoraRefusal: a pin, admission, vocabulary, wall-clock cap or non-finite check), a signal (RunTerminated), KeyboardInterrupt and SystemExit. No logit value, finite or not, selects the dtype.",
    "non_finite": "a non-finite value among a row's first K letter logits, on either side, with or without an exception, is gate.stop's non-finite logit: the arm stops. Columns past K are padding and are not read.",
    "fp32_once": "the fp32 forward is attempted once, recorded as a departure with the bf16 exception's type and message, and is then the one MPS forward. If it raises, the arm stops. No third dtype, device or kernel is tried.",
    "environment": "PYTORCH_ENABLE_MPS_FALLBACK is unset for the MPS forward and its state is in the Mac environment row; if it is set, the forward does not start."
  },
  "death_before_logits_reading": {
    "rule": "gate.no_rerun's retry applies to each side separately: the CUDA session once, the MPS process once. A death is any end of the process before its logits file is written (a signal, memguard, the tools/mac_heavy.sh footprint cap, a wall-clock cap, a host or VM loss), whatever the cause; the cause is recorded when known and never decides the retry.",
    "written_means": "the run's terminal ledger row is 'completed' and carries logits_sha256. A logits.f32 left by a dead process without that row is not a result: it is moved aside, its size and sha256 are recorded, and it is never read.",
    "retry": "identical: same code commit, rows manifest, adapter sha256 (MPS), dtype, device, seed and batch budget. A ledger row records the death before the retry starts (written by hand when SIGKILL left none). A second death on the same side stops the arm.",
    "cuda_adapter": "a retried CUDA session trains the gate adapter again. The MPS forward loads the adapter whose sha256 the surviving CUDA index.json names; an adapter from a dead session is never used.",
    "mps_bounds": "the MPS forward runs under tools/mac_heavy.sh with a 1 h wall-clock cap, the gate's registered figure. At most three MPS process starts can occur: bf16, its one retry, and one fp32 attempt after a torch exception; the fp32 attempt has no retry of its own if the bf16 retry was used.",
    "tf32": "a CUDA TF32 read-back that is not off (matmul allow_tf32 False, cudnn allow_tf32 False, float32 matmul precision 'highest') refuses before step 0 and counts as the CUDA session's death. No logit produced under another TF32 state is used."
  },
  "gate_rows_pins": {
    "generation": "one generation, by the kept J4 qd-prep binary with the committed config; no reseed, no config change and no second draw. A slot under 500 rows after the filter is not_run and the arm stops before any export (gate.rows.minimum, gate.stop, unchanged).",
    "qd_prep_binary_sha256": "a49af5a66109d3d95b10871a42a3047113ca10660350f8c150fba89a1df44350",
    "qd_prep_binary_note": "hashed on the Mac before use: <yes, by which command>. crates/qd-prep/src/synth_career.rs and job_floor.rs are unchanged since 1cf80684 (git log); other qd-prep files changed after it, which is why the kept binary and not a rebuild is used.",
    "config_sha256": "7c6c00b2fe31c43ebb1c471fcf3d9e00fc81e3250d6c20c3c9108e6c66d654f0",
    "floor_rows_jsonl_sha256": "<sha256>",
    "floor_report_json_sha256": "<sha256>",
    "rows_generated": "<n>",
    "filter_key": "a row is dropped if its context_sha256 is in the set of context_sha256 values of the J4 floor rows.jsonl (pin 8c8a8472bdd9f54c27662b7b24c339ec9cc933729653adcc39e6d694d4b51311), regardless of slot or class",
    "rows_dropped": "<n>",
    "filtered_rows_sha256": "<sha256>",
    "n_slot_after_filter": {
      "career.jd_role_fit": "<n>",
      "career.jd_sponsorship": "<n>",
      "career.jd_work_mode": "<n>",
      "career.jd_seniority": "<n>"
    },
    "allowed_flips": "n_slot // 200 per slot: <role_fit>, <sponsorship>, <work_mode>, <seniority>",
    "not_run_slots": "<none, or the slots under 500>",
    "export_pin": "the gate-rows export's rows.jsonl and manifest sha256 are appended to the ledger before upload; the exporter's gate-rows pin equals filtered_rows_sha256's source and the comparison refuses if a slot's row count differs from n_slot_after_filter"
  },
  "bound_arithmetic": {
    "test": "a slot passes if and only if flips * 200 <= n_slot, in integers. This is exactly flips <= floor(0.005 x n_slot) and exactly agreement >= 0.995.",
    "argmax": "numpy argmax (lowest index on ties) over the row's first K logits as stored in little-endian f32, the same on both sides; no tie is special-cased",
    "reported_only": "the pooled agreement and the largest absolute logit difference; neither enters the verdict"
  },
  "gate_run_readings": {
    "adapter": "tools/job_lora_run.py train mode over the synthetic-only export of the J4 floor (slot prompts, bare context), --max-steps 50, seed 0, bf16, batch at most 16,384 tokens, lora_schedule built over the 50 steps, one adapter file at step 50 with its sha256 in the ledger. The export's rows sha256 is recorded before upload.",
    "cuda_logits": "smoke-logits on CUDA, bf16, fla / causal-conv1d kernels read back, TF32 off read back, over the gate-rows export with that adapter loaded by sha256, 16,384 batch tokens",
    "mps_logits": "smoke-logits on MPS over the same gate-rows manifest and the same adapter sha256, 16,384 batch tokens, after the Mac environment row",
    "same_inputs": "the comparison refuses unless both index.json files name the same rows_manifest_sha256, the same ordinals and the same adapter_sha256",
    "comparison": "the per-slot comparison and its tests are committed before either logits file exists; it is run once, and its output is a ledger row"
  }
}
```

Two things remain for the lead before the commit: hash the kept binary and fill `qd_prep_binary_note`, and add a `driver_shape_departure` line if the driver does not end up as the closed table `R:84` describes.
