# Lane B (Lappi v2 wave 1): offline LoRA merge in qd-export, merged tower served by qd-metal (2026-12-04)

Ruling: AUDIT/lappi-v2-2026-12-04/fable-ruling-2026-12-04-decision-model.md D2 (main checkout). Branch `v2w1/lane-b-merge-serve`, worktree
`build/wt-v2w1-laneb`, cut from `v2/lora-merge` e191ef6d (it carries that branch's 42 unmerged commits, the Colab door exception
EXC-2026-11-29-LORA-V2-COLAB-TRAIN-ROWS among them). Labels: [V] verified here, [I] inferred, [U] unverified.

## Prior work reused, not ported
- The merge already existed as committed Rust on `v2/lora-merge`: `crates/qd-export/src/lora_merge.rs` + bin `qd-merge-lora`
  (AUDIT/job-model-2026-11-09/lora-merge-2026-11-29/RESULT.md). The ruling's "no merge code exists in crates/" was true of main only [V].
- `build/job-model-2026-11-09/lora-merge/seed0-epoch3/model.safetensors` (c7a3c4f5...) was written by that bin, not a script [V: real-merge-seed0-epoch3.txt].
- `qd-metal-letter-logits` (the served-readout harness) and the on-disk qd-metal val logits (11-29) were reused.

## What changed
1. **Pins bound before anything is written** (qd-export): `MergeRequest` gains `base_sha256`, `rank`, `train_row`; a base shard that does
   not hash to its pin is refused (new `RefusalKind::Base`), an adapter whose rank is not the pinned rank is refused.
   `read_train_row` + `pins_from_train_row` read base sha, adapter sha (per epoch), `lora.r`, `lora.alpha` from a completed `*-train`
   row; `GivenPins::resolve` refuses a hand-given value that disagrees with the row (the alpha-mismatch refusal). The manifest records
   the row. CLI: `--train-ledger/--train-run-id/--epoch`, or all four pins by hand. `tools/qd_metal_serve_gate.py` passes the new pins.
2. **Hand-computed tiny tower** test: literal bf16 bits for a tie-down, a tie-up, a sub-half-ulp loss, a carry into the exponent and a
   negative round (characterization: the arithmetic is unchanged).
3. **Comparator** (qd-metal, CPU): `letter_rows::read_arm` / `compare_arms` / `latency_summary` and bin `qd-metal-letter-parity`
   (definitions on `ParityStats`, fixed in tests before any real arm was compared). `qd-metal-letter-logits` now reports per-row latency.

Fail-first: failfirst-merge-pins.txt (12 compile errors at e191ef6d), failfirst-letter-parity.txt (letter_rows.rs restored to e191ef6d).

## Arithmetic: a stated deviation, kept
The brief and `campaign/lora-2b-preregistered.json` word it "in f32, rounded once to bf16, RNE". The committed rule sums in f64, rounds to
f32, then once to bf16 (RNE). Against a B@A-in-f32 merge it differs by one bf16 ulp on 3,165 of 1,371,537,408 elements (11-29, oracle_f32_canonical.py).
Kept because c7a3c4f5 and every logit read from it were made by this rule. Re-merge at this branch with train-row pins reproduced
**c7a3c4f5... byte for byte** [V: remerge-seed0-epoch3.txt]; the duplicate was deleted.

## Parity (quick; one adapter, one run, no noise floor)
Readout: the served letter readout (`Model::score` at the last position over the row's k option-letter ids; tied bf16 embedding; f32).
No D17: quick2 has neither D17 nor a `noul` row, so abstain is not measured. Oracle: the MPS torch scorer's val forward of the
unmerged quick2 seed0 epoch3 adapter, `heldout/quick2/val/logits/seed0-epoch3/logits.f32` = d2aee7d6 [V sha]. Val n 364 (91/slot).
The fresh qd-metal val logits hash c70c85fc, equal to the 11-29 run's [V]. Ledger: ledger/qd-metal-merge-serve-2026-12-04.jsonl rows 1-3.

| row | compared | argmax agree | max rel-L2 (raw logits) | pooled rel-L2 | max abs dlogp | mean abs dlogp |
|---|---|---|---|---|---|---|
| 1 | qd-metal merged vs MPS unmerged (acceptance) | 363/364 | 0.0170 | 0.0029 | 0.477 | 0.0236 |
| 2 | qd-metal merged vs MPS merged (kernels only) | 364/364 | 0.0126 | 0.0026 | 0.369 | 0.0214 |
| 3 | MPS merged vs MPS unmerged (merge rounding only) | 363/364 | 0.0142 | 0.0029 | 0.509 | 0.0245 |

Row 1 per slot (n, agree, max rel-L2, pooled rel-L2, max/mean abs dlogp):

| slot | n | agree | max rel-L2 | pooled | max dlogp | mean dlogp |
|---|---|---|---|---|---|---|
| career.jd_role_fit | 91 | 90 | 0.0061 | 0.0023 | 0.187 | 0.0213 |
| career.jd_seniority | 91 | 91 | 0.0111 | 0.0026 | 0.304 | 0.0221 |
| career.jd_sponsorship | 91 | 91 | 0.0054 | 0.0020 | 0.132 | 0.0180 |
| career.jd_work_mode | 91 | 91 | 0.0170 | 0.0044 | 0.477 | 0.0337 |

- **The D7 bar (max rel-L2 1e-3) is not met:** 0.0170 (row ordinal 224, work_mode). The one argmax disagreement is ordinal 12
  (role_fit), the merge's own flip (row 3 has it, row 2 does not), as the 11-29 kernel-parity note found. The D7 bar was written for a
  LoRA-composed Metal forward, which does not exist; against the MPS oracle the kernel gap alone (row 2) is 0.0126, so no merged-or-composed
  qd-metal form can reach 1e-3 on raw logits without the kernel gap closing first [I]. Rule 2: no bound moved; numbers reported as measured.
- Comparator check: on the 11-29 Q vs this oracle it reproduces the Python probe's per-slot flips and max abs dlogp exactly and mean abs dlogp
  to 1e-16 (validation-comparator-vs-1129-C2.json) [V].

## Latency (qd-metal, merged 2B, M5 Pro, batch 1, one forward from nothing per row)
**Quiet run (ledger row 4, MAC_HEAVY_MAX_LOAD=12, logits again c70c85fc):** load 2.0 s; per row p50 242 ms,
p90 347 ms, p99 502 ms, max 582 ms, mean 245 ms; forward 89 s for 364 rows
(11-29: 92 s). One run, no min-of-N: a single reading, not a benchmark.

First run (ledger row 1, under contention, an upper bound):
Load 7.8 s. Per row (run + score): p50 606 ms, p90 891 ms,
p99 1168 ms, max 1339 ms; 409346 tokens over 364 rows (max 2193).
**Measured under load ~23-29 (other lanes building)**; the 11-29 run did the same rows in 92 s forward vs 222 s here, so this
is a pessimistic single run, not a benchmark (no min-of-N, no interleaving) [V numbers, I interpretation].

## Not done / owed
- **"Plus D17 when present" (ruling D2) is not delivered; it is owed with the release step.** Three things stop a D17 riding with a merged
  tower today [V, read]: `qd-merge-lora` refuses any adapter key that is not a LoRA factor (lora_merge.rs `plan`);
  `weights::open_answer_delta` refuses a `d17.safetensors` unless `release_manifest.json` carries a matching `d17` block (sha256,
  hidden_size, row_letters), which a merged snapshot does not have; `qd-metal-letter-logits` refuses a model carrying a D17.
- A merged snapshot is still not a servable release (`calibration.json`, `release_manifest.json`; qd-export's release path wants a span head
  and v1 ft rows). The backend's load path (backend.rs:484-489: `Model::load` then `open_answer_delta`) was not run on the merged tower.
- **Unbound mode:** with explicit pins and no train row, alpha is still typed by hand; `tools/qd_metal_serve_gate.py` uses that mode
  (its registration's alpha and `qd_train.lora.LORA_RANK`).
- **Ledger rows are probe-style:** ledger/qd-metal-merge-serve-2026-12-04.jsonl does not parse as `LedgerRow` (KeyError 'protocol'), the
  same failure as ledger/qd-metal-kernel-parity-2026-11-29.jsonl and ledger/lora-merge-probe-2026-11-29.jsonl [V, gates-ledger-parse.txt,
  the three files]; `test_every_committed_ledger_parses_unchanged_and_its_chain_verifies` is already red on this branch for those files.
- `cargo fmt -p qd-export -p qd-metal --check` fails on three untouched files (qd-export tests adv_visibility_wc.rs, calibration_gate.rs,
  ensemble.rs), none of them changed by this lane [V: gates-fmt.txt]; every touched file passes rustfmt --check.
- **Writes outside the worktree** (gitignored, flagged by the MANVI gate hook, let through by bypass mode): build/lane-b-merge-serve-2026-12-04/bin/
  (durable binary copies), build/job-model-2026-11-09/heldout/lane-b-merge-serve-2026-12-04*/ (val logits, under the held-out segment), the
  re-merged duplicate (deleted), and the target dir .gitpulse/scratch/target-v2w1-laneb (deleted at lane end).
- No D17 / noul readout parity (none exists for quick2). No gate-set rerun (11-29 rows on disk). qd-metal #[ignore]d GPU suites not run.
- Binaries (durable copies, gitignored): build/lane-b-merge-serve-2026-12-04/bin/ — qd-merge-lora 31f2d641..., qd-metal-letter-logits
  e8101e2e..., qd-metal-letter-parity 1125385c...; tessl = build/tessl -> build/tessl-pin-31f81446. Ledger rows record code_commit
  "e191ef6d-dirty" (built before this commit); the commit holding the code is this branch's lane-B commit.
