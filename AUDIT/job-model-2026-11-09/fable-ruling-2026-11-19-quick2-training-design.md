# Fable's design ruling for the quick2 training lane, 2026-11-19 (verbatim)

Asked by the lead session after the owner's "Next" (following the R12, role_fit and held-out answers), read-only, model claude-fable-5-2
(agent a10c1f01f7555b79b). A recommendation, not an owner ruling.

---

**Read-only ruling for the quick2 training lane** (nothing edited, committed or run). The two points that change the plan: the "10.8 h / 73 units" figure is a ceiling, not a forecast, and the registration amendment plus the J1 key must both be committed before the train export.

Tool coverage:
- **GitPulse Insights:** every facet came back `ok:false` (deferred under load), so it could not answer. That is not a clean scan.
- **DevMap:** the index is stale (generation 4393, "source tree differs"). It did confirm the callers of `check_cloud_train_rows`, matching rg. It did not resolve the Python symbol `check_quick2_config`.
- **Everything else** is from rg and direct reads of tracked source, not graph-confirmed.
- **ListAgents:** not run, since I edited nothing. The lead should run it before writing and append the two `GAP-` records.

## 1. Door

The table generalisation is right. Today `check_cloud_train_rows` hard-codes one id (`crates/qd-preflight/src/pool_policy.rs:365-368`) and checks format, exception, split, run_target, redacted and the pool pin (`:379-394`), then exact source, the four families and stopped-last (`:395-419`).

Additional conditions for the quick2 entry:
- **Registration relpath:** the door checks no `registration` field today, so this is new. Require the entry's relpath and a 64-hex `registration_sha256`. Test both cross-bindings (quick2 id with J5's relpath, and the reverse) as refusals.
- **`rows_scope == "train"`:** quick2's synthetic scopes state no exception (`crates/qd-heads/src/j5_export.rs:749-781`) and must never reach the door.
- **Pool pin per entry:** it is hard-wired at `crates/qd-preflight/src/train_data.rs:500` and `crates/qd-heads/src/main.rs:1455`. The value is the same (`pool_policy.rs:80-81` equals quick2 registration `:42`).
- **Canonical owner:** move `QUICK2_EXCEPTION_ID` from `j5_export.rs:72` into `pool_policy.rs`.
- **J5 stays stopped:** keep the test at `crates/qd-preflight/tests/pool_policy_gates.rs:456-475` green.
- **Module doc:** add the second security-impact statement verbatim from the ruling file (`owner-ruling-2026-11-19-quick2-r12-and-heldout.md:22-25`).

On the amendment:
- **Not required for the door code.** The registration's condition (`:7`, `:110`) is the verbatim record with a security statement, which exists at commit 9176a151.
- **Recommended anyway, as one record-only key committed alone.** Otherwise the file every manifest hashes still reads "named, not in force", and it is the only place to fix the training and scoring readings below.
- **Forced ordering if written:** before the train export. Every manifest binds `registration_sha256` (`j5_export.rs:721`, driver `tools/job_lora_run.py:437`), and each seed is a fresh session. Nothing may land between the export and seed 2's admission (precedent at registration `:123`).
- **Before the door code:** cleaner, not mechanically required. Have the exporter refuse a quick2 train scope unless that key is present, as `main.rs:861-873` does for BINN.

## 2. Train scope

Confirmed: `Rows::Train` is the agreed train rows then the J4 floor, as slot prompts (`j5_export.rs:668-684`, `real_rows` at `:360`). Quick2 train is the same rows with the J5-shaped manifest (`:716-746`) carrying the quick2 id, relpath and run_target, passed through the door.

Two structural fixes are needed first:
- **Exporter:** `Bound::Quick2.admits` must add `train` (`:96-101`), and the manifest must branch on (bound, scope), because the Quick2 branch refuses any real row (`:751`).
- **Driver:** `exception_in_force` is per binding (`job_lora_run.py:105`, `:130`, used at `:430-447`, `:461-467`, `:530`). Make it per scope, so quick2 is in force for `train` only and the gate scopes keep admitting as they do now.

The quick2 train mode must enforce:
- **Shape:** scope `train`, CUDA, bf16, seed in {0,1,2}, no `--epochs`, `--max-batch-tokens` or `--max-steps`. Refuse instead of recording departures, as `check_quick2_config` does (`:1505-1532`).
- **Per-seed cap:** 32,400 s. The 5 h cap is hard-coded in two places (`:167` with `:1448-1456`, and `:1004`); make it a field of the binding.
- **Already in place:** TF32 off with read-back (`:1720`, `:765-781`), kernel read-back, gradient checkpointing (`:1017`), adapter per epoch (`:1074-1078`).
- **Adapter stamp bug:** adapters are stamped with J5's `FAMILY` (`:1076`, `:1086`). Fix before seed 0, because those bytes get sha-pinned in the frozen row.
- **Rule 3:** train mode has no held-out path refusal today (rg over the file found none). Add one, failing test first.
- **Seed ordering:** seeds 1 and 2 must take the prior seeds' ledgers as input, as `compare-gate` takes `--train-ledger` (`:1884`). They refuse unless seed 0 is `completed` on the same rows manifest and a "continue" projection row exists. They also refuse if prior wall time plus the asked cap exceeds 97,200 s.

Projection, as arithmetic:
- Have the exporter record `counts.tokens` (the sum of id lengths; extra count keys are tolerated at `:524`).
- N = 3 × tokens. From seed 0's terminal row take R = `real_tokens` and W = `train_wall_s` (`:1834-1837`). P = 3·W·N/R.
- Stop if and only if P > 97,200 s. If seed 0 completed, R must equal N (refuse otherwise) and P = 3W. If seed 0 hit the cap (`:1068-1071`), the stop follows automatically.
- A pure Mac mode writes one `job-model-lora-quick2-projection` row with the inputs and the verdict.

Readings to put in the amendment (my recommendations, not owner rulings):
- The projection clock is `train_wall_s`, because the registered trigger is the measured rate; session time and meter units are recorded beside it.
- A session that dies before a seed's `completed` row gets one identical retry from step 0, and its wall time counts toward 27 h.

## 3. Mac scoring

The forward must be the torch-MPS path the gate bounded (`mps_gate_logits`, `job_lora_run.py:812-873`). Arm d's tessl forward (`crates/qd-heads/src/arm_d.rs:381`) has no LoRA and was never compared to CUDA. The shape follows BINN: an external scorer reads label-free inputs, and a Rust wrapper owns the door, the join and the report.

Two premises to correct:
- **Arm d was not bare.** Every arm d row in the J4 ledger, including the frozen row, is `vani_header_verified`. Quick2 is registered bare, so the scorer passes summary `""` (`crates/qd-heads/src/zero_shot.rs:343-347`) and never calls `read_branch` (`:359`). The report must label the prompt mismatch.
- **Eval descriptions are raw, train is redacted** (`crates/qd-span-extract/src/posting_features.rs:566`). Label that too.

New pieces (about 450 lines of Rust in one module `quick2_score.rs` with five subcommands, about 120 of Python):

- **Render (Rust), reused:**
  - `eval_lines` (`zero_shot.rs:442`), `slot_prompts(…, "")` (`:536`), `letter_ids` (`:53`), `read_pinned` (`:490`), and `heldout_file` for the test sets (`crates/qd-heads/src/heldout.rs:498`).
  - Output goes under `build/…/heldout/quick2/<set>/`, for val too, so every training producer refuses the path.
- **Render (Rust), new:**
  - Rows in a new format `qd-quick2-eval-rows.v1` with keys `{i, slot, ids, k, letters}` and no label; train mode already refuses the format and the keys (`job_lora_run.py:426`, `:387`).
  - A Mac-only index maps each ordinal to file, line and slot.
- **Forward (Python), new:**
  - A separate `tools/job_lora_score.py` importing the driver, as `tools/cuda_attribution_run.py:43` does. Run rows pin `trainer_sha256` (`job_lora_run.py:1628`), so a score mode added to the driver after seed 0 would change it.
  - MPS only; it requires a held-out path segment. It needs its own label-free row type and collation, because `collate` reads `r.label` unconditionally (`:643`). No dummy label.
  - It reuses `load_base`, `attach_lora`, `load_adapter` (`:945`), `forward_rows` (`:1372`, eval and no-grad) and `write_logits` (`:876`). No optimizer is built, so it is not a training process.
- **Selection (Rust), reused:**
  - Macro-F1 (`crates/qd-train/src/posting_head/metrics.rs:27`) for each of the 36 seed × epoch × slot cells.
  - `run::calibrate` (`crates/qd-heads/src/run.rs:586-620`) on the selected epoch for the temperature and the `precision_unattainable_on_val` classes, as arm d's val does (`arm_d.rs:467-505`).
- **Selection (Rust), new:**
  - Check the first K logits are finite, as `arm_d.rs:404-409` does; `forward_rows` only checks vectors (`:1413`).
  - Epoch score is the unweighted mean of the 12 seed × slot cells; pick the maximum, ties to the earlier epoch. Refuse unless all nine adapters match their seeds' `completed` rows.
- **Frozen row:** `job-model-lora-quick2-frozen`, written once, following `arm_d.rs:535-596` and `binn_frozen_row` (`crates/qd-heads/src/binn.rs:671`). It names three adapter sha256s, the epoch, temperatures, val logits and report sha256s, the scorer file sha256 and the Mac environment row.
- **Supplement row:** `job-model-lora-quick2-supplement`, following `binn.rs:733-755`.
- **Held-out door:** one wrapper invocation per test set, all-or-nothing.
  - It refuses without the J1 key (pattern `main.rs:894-908`), the J4 manifest (`heldout.rs:112`), the frozen row, and the supplement row naming it.
  - It refuses an existing directory, `.partial` or logits row (pattern `crates/qd-heads/src/binn_heldout.rs:466-492`).
  - It renders, runs the three selected adapters, checks sizes and sha256s, renames once and appends one row (`:526-534`).
- **Join and report, reused:**
  - Row identity, cluster and reference from arm c's 2B records (`binn_heldout.rs:670-720`).
  - `seed_entry` with the frozen beta (`crates/qd-heads/src/score.rs:287`), as `arm_d_values` does (`:476-510`).
  - `decisions::{load, Engine, compare}` against `2b/c` and `2b/d` on macro-F1 and ECE, with `one_way` (`binn_heldout.rs:803-809`, pattern `:838-959`).
- **Report labels:** quick; bare versus arm d's summary prompt; role_fit labels read under the summary; arm d's position bias; raw versus redacted text; the gate does not bound real postings.

Scoring readings for the amendment (recommendations):
- **Dtype:** all fifteen forwards (nine val, six held-out) run bf16 on MPS with no fp32 fallback. This is stricter than `gate.scorer_dtype`; the reason is that selection must not mix dtypes and fp32-MPS was never gated.
- **Death before a logits row:** the partial directory is removed by hand, a death row is written, and one identical retry is allowed. A second death makes the arm val-only.

## 4. J1 key (committed alone)

`lora_quick2` is my proposed arm label.

```json
"amendment_2026_11_19_lora_quick2_supplement": {
  "dated_utc": "2026-11-19",
  "ruled_by": "the owner, 2026-11-19 ('Yes, quick2 only'; 'As registered'; 'One read': AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-quick2-r12-and-heldout.md, commit 9176a151)",
  "kind": "record only; supplement",
  "text": "Admits the separately registered arm lora_quick2 (campaign/job-model-lora-quick2-preregistered.json, exception EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS) to one held-out read per test set (test_time pooled, test_employer), on the Mac, through a job-model-lora-quick2-supplement row written after its job-model-lora-quick2-frozen row; without both rows the arm is val-only. lora_quick2 is not arm e and not e_quick; amendment_2026_11_19_j5_quick_supplement does not transfer to it. It changes no comparison, default, metric, operating point, verdict, threshold, cap, seed, split, arm or held-out set of this file, and no J4 decision reads it. The q1 condition 'never off the Mac' is superseded, by the owner, for the qd-j5-colab-rows.v1 train projection exported under this exception only; held-out, val, heldout_owner and the arm-d summary stay on the Mac, and val and held-out prompts are rendered and forwarded on the Mac only.",
  "read_before_writing": "everything amendment_2026_11_19_j5_quick_supplement.read_before_writing lists; the J5 smoke parity numbers; the attribution report; the quick2 synthetic gate's per-slot flips (ledger row 27a96f1b: role_fit 4/1099, the other three 0) and its 2,538 tok/s. No quick2 val or held-out logit, record or metric exists, and no Vani row has been exported for this arm."
}
```

Because the key carries the q1 supersession for the train projection, it must precede the train export, not just the held-out read. The J5 key was committed (5d1a46d7, 06:48Z) before J5's first run rows (12:18Z). I did not locate q1's own line in J1; that is unverified.

## 5. Budget, owner, and where each step runs

- **The 10.8 h figure is a ceiling.** 32.9 M is 8,036 × 4,096, every real row at the length cap (J5 registration `:80`). The 2,538 is real tokens per second on rows of at most 109 tokens (ledger row 9c921c1c: 714,940 tokens in 281.65 s).
- **The real total is free to learn.** The Mac train export gives it before any spend. Both caps fit at the gate rate if and only if the export holds at most about 27.4 M tokens per epoch (9 h × 2,538 ÷ 3). This is inferred; the rate on long rows is unmeasured.
- **Tell the owner before upload:** the exported token total and the projected hours and units. This is information, not a new stop; the registered trigger stays seed 0's measured rate (rule 2).
- **Ask the owner if the projection exceeds the fit:** seed 0 would be killed at 9 h (about 60.6 units) with no epoch-3 adapter. Then the registered selection is not computable, and there is no frozen row and no held-out read. Whether to spend on that, and what a one-seed arm may report on val, is the owner's call.
- **Colab:** driver tests on the A100, and seeds 0, 1 and 2 in sequence, each ending with a download and sha256.
- **Mac only:** the door, the export, the projection row, all val and held-out rendering and forwards (under `tools/mac_heavy.sh`), selection, freeze, supplement row, records and report.

## Commit order

1. `gaps.jsonl`: the GitPulse and DevMap gap records.
2. Quick2 registration: one record-only amendment, alone (exception in force citing 9176a151 and the security statement; the cap, projection and retry readings; the scoring readings).
3. J1: `amendment_2026_11_19_lora_quick2_supplement`, alone.
4. Door: failing tests, then the table in `pool_policy.rs` and its two callers.
5. Exporter and driver train scope, tests first (per-scope in-force, `counts.tokens`, 9 h cap, family stamp, held-out path refusal, projection mode, prior-ledger checks), plus `tools/job_lora_score.py`. The driver is frozen from here.
6. Rust scorer module and subcommands with tests, including the refusals. This must land before any val forward; no registration amendment after step 2.
7. Mac train export, then a ledger row (rows, manifest, tokens) and the projection note to the owner.
8. Seed 0, then its ledger rows and the projection row; seeds 1 and 2 only on "continue".
9. Mac: nine val forwards, selection, frozen row, supplement row, one read per test set, records, report; then the ledger commits and `HANDOFF/`.
