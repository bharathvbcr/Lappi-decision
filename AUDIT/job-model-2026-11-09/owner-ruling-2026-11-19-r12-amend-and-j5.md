# Owner ruling 2026-11-19: ruling 12 amended for train rows; J5 quick LoRA arm on Colab

Exception id: **EXC-2026-11-19-J5-COLAB-TRAIN-ROWS** (proposed by Fable, item 5 below).

Recorded by session lappi-decision-ca on 2026-11-19, before any J5 row, export, upload or Colab
spend. This file is a record: it moves no gate, threshold, seed count, held-out set or bar (rule 2).

## What the owner said (verbatim)

1. "Strat lappi v2 on google colab"
2. "Lappi-V2 is trained on heavily Vani jobs data"
3. Answers to a multiple-choice question (AskUserQuestion, 2026-11-19T06:17Z). The questions and
   the chosen options, verbatim:

   - Question: "Ruling 12 (2026-10-20) says real Vani rows never leave the Mac, and the job plan says 'Where it trains: the Mac'. Training the job model on Colab means uploading Vani-derived rows to Google. Do you amend ruling 12?"
     - Chosen: **"Amend: train rows"**: "Redacted train rows (vani_pool output, redactor applied) may go to Colab. Held-out, val, owner labels and the posting-door signatures stay on the Mac; scoring stays on the Mac."
   - Question: "J4's refuter read 'not pursued (underpowered)' on all four slots, so J5 LoRA is not triggered by the registered rule. What should run on Colab?"
     - Chosen: **"J5 LoRA, quick"**: "LoRA on the job slots as an exploratory quick arm under a new pre-registration written before step 0. It cannot promote (rules 2 and 8); the refuter verdict stands."

4. "Download all that's needed and work on it; Ask fable and proceed"

## Open questions put back to the owner (not answered when this file was written)

Fable's "Back to the owner" list (below) is open. Until the owner answers, work proceeds on Fable's
recommended defaults, and nothing is deleted:

1. The HF build archive: delete after a sha256-verified restore (recommended), ratify, or keep only
   non-Vani subtrees; and who made it. Tracked as GAP-JOB-HF-ARCHIVE-OF-MAC-ONLY-DATA-UNATTRIBUTED-2026-11-19.
2. Whether the ruling-12 amendment is standing or J5-only. Default: the code binds it to this
   exception only.
3. Whether role_fit labels and unscreened titles and locations may travel. Default: the export
   carries them as Fable item 4 specifies; no upload of Vani rows happens before the synthetic smoke.
4. The single held-out read per test set under the post-hoc label. Default: as Fable item 2.

## Fable's ruling (verbatim, claude-fable-5-2, 2026-11-19, read-only review)

# Fable ruling 2026-11-19: J5 quick LoRA arm, ruling-12 train-row amendment, HF archive

**Labels.** [V] = read at file:line this session; [I] = inferred; [U] = unverified.

**Navigation.**
- **DevMap:** index is fresh (generation 4389) but partial, with 2 of 21 `partial_parse` files hiding declarations. `check_run_target`, `tier_mac_only` and `ShardReader` are graph-located; everything else below is grep- or read-derived, not graph-confirmed.
- **GitPulse:** `gitpulse_insights` could not answer (60 s server-budget timeout, then a 25 s timeout). A `git status` fallback showed `main` at dedb0413 with one untracked file, `data/ARCHIVED_TO_HF.md`.
- **ListAgents:** not available to me, not run.
- **Restore state at 06:42Z:** `build/job-model-2026-11-09/` has no `pool/`, `pool-v2/`, `pairs/`, `heldout/` or `inputs/` yet. Pool contents are [U]; counts come from `features/2b/train/report.json` and the J4 handoff.

---

## 1. HF archive

**Ruling.** Not acceptable at rest. After a verified restore, remove the build archive from HF; the orchestrator puts this to the owner and does not delete. Rule 3 is not the breached rule: it governs what a training process reads. The breached texts are ruling 12 and three recorded J1 conditions.

**Why.**
- Ruling 12: "Real Vani rows never leave the Mac" (`docs/lappi-v2-plan-2026-10-20.md:71`) [V].
- q1 conditions in force: "Rows mode 0444 under build/, never off the Mac" (`amendment_2026_11_13_j4_answers_and_pins.q1.conditions_in_force`) [V].
- Arm d's target summary: "neither is committed or leaves the Mac" (`amendment_2026_11_14_j4_arm_d_context.context.verification`) [V]. `arm-d/summary.txt` is in the restored tree [V], so it is in the archive [I].
- BINN: "features, labels, read-outs, logits and records stay under Lappi's build/ on the owner's Mac (ruling 12)" (prereg line 781) [V].
- Today's R12-amend covers Colab training rows only, and itself says held-out, val, owner labels and signatures "stay on the Mac".
- The archive also holds `events-snapshot.jsonl` (598 MB raw ledger), `b1-keys.txt` and `K1/K2-draw.keys` [V, local listing].

"Verified restore" means sha256 against ledger pins, not the "12,888 files" count in `build/ARCHIVED_TO_HF.md`. The pins include agreed rows `4168c44e…`, pool report `c1460510…`, floor rows `8c8a8472…` and the held-out feature rows.

Deleting files from an HF dataset does not purge history [I], so the dataset repo itself must be deleted. No HF token may ever be placed on a Colab VM; base weights are public and download anonymously.

**Record-text** (owner question): "The private HF dataset lappi-decision-build-2026 holds held-out lines, val, the Vani ledger snapshot, posting keys, teacher readings and the arm-d target summary. Rulings 12, q1 and the arm-d amendment say these never leave the Mac. (a) Delete the HF dataset repo after a sha256-verified restore [recommended]; (b) ratify it as an owner exception EXC-2026-11-19-HF-ARCHIVE-AT-REST, naming what may stay; (c) keep only non-Vani subtrees." Also record the gap `GAP-JOB-HF-ARCHIVE-OF-MAC-ONLY-DATA-UNATTRIBUTED-2026-11-19`.

**Open (owner).** Who archived it, and whether it stands. `lappi-decision-data-2026` and `qd-campaign-archive-2026` were not inspected [U]; the same question applies if they hold caller records or held-out sets.

---

## 2. J5 design

**Ruling.**
- **Name and status.** Arm `e_quick` ("J5-quick"). It is explicitly not J1's arm e and re-evaluates no J1 comparison.
- **Slots.** The four `career.jd_*` only. kb_match is excluded, confirmed: its rows embed the owner KB digest and target summary (`kb_match.architecture`) [V], and `job-pool` never emits kb_match rows (`job_pool.rs:11-12`) [V].
- **Base.** Qwen3.5-2B-Base only (safetensors `928acbf1…`). Arm d, the same-readout baseline, exists only at 2B (`arms.d`) [V], and the Colab bench is 2B. "0.8B first" in the plan's J5 row is tied to the Mac-only arm e.
- **Objective and readout.** Arm d's registered readout, trained:
  - prompt from `qd_runtime::render` format 2, one per (posting, slot);
  - first-token logits = final-norm state at the last prompt token, dotted with the tied embedding rows of the K option letters; softmax over K; cross-entropy (`amendment_2026_11_14_j4_arm_d_context.prompt`) [V];
  - no D17 delta, no span head, no remap, no noul row;
  - LoRA r16/alpha16 on the registered suffixes, lr 2e-4, wd 0.01, clip 1.0 (`python/qd_train/lora.py:97-110`) [V].
  - J4's head recipe on LoRA'd features is rejected: it needs a second feature-cache path and gives no same-readout baseline.
- **Context.** Bare render (empty summary) on Colab and on the Mac, as arm c used. R12-amend does not cover the owner's target summary. Every role_fit number is labelled "bare; labels were read under the owner summary".
- **Rows.** pool-v2 `agreed/rows.jsonl` pinned at `4168c44e…` (8,036 rows over 4,575 texts, longest 3,984 tokens; `features/2b/train/report.json`) [V], plus the synthetic floor.
  - The floor exists: 4,041 rows, ledger kind `job-model-j4-synthetic-floor`, built 2026-11-14 (`floor/report.json`; handoff lines 340-346) [V]. The handoff's "not built" at line 521 is an older section.
  - `sonnet_single` and `d1_single` do not go. The owner's word was "train rows (vani_pool output)", and those pools sit outside the two-teacher wording.
- **Seeds.** 0, 1, 2.
- **Schedule.** 3 epochs, batch at most 16,384 tokens, existing `lora_schedule`, adapter checkpoint at each epoch end.
- **Selection.** On the Mac, val only: one epoch from {1, 2, 3} by mean val macro-F1 over seeds and slots, ties to the earlier epoch; per-seed per-slot temperature by the J4 procedure. Val is at most 91 labelled lines per slot (`amendment_2026_11_11_j3_pool.val`) [V], so no grid is run and every recall@0.90 carries `precision_unattainable_on_val`.
- **Held-out.** One read per test set (test_time pooled, test_employer), on the Mac, after a `job-model-j5-quick-frozen` ledger row names the adapters' sha256, epoch and temperatures.
- **Reporting.** Beside arm d and the selected arm c at 2B, with J4's floor, caps and bootstrap, as "above" or "not shown" only (BINN precedent, prereg line 777) [V]. No refuter, size-pick or trained-vs-zero-shot string is produced.
- **Label on every row.** "quick; exploratory; designed after J4 test verdict strings and one refuter comparison's numbers were read; cannot promote (rules 2, 8); J4 refuter verdict 'not pursued (underpowered)' stands".

**Why.** It is the cheapest design whose scoring definition is already registered, and the only one with a like-for-like zero-shot baseline. Arm d's first-letter bias (handoff line 13) [V] makes "above arm d" a weak bar; say so in the report.

**Open.**
- Owner: role_fit labels encode the owner's target roles; confirm they may travel as labels.
- Floor "Target roles" headers are generator-made, not the owner's [I]; verify in `synth_career.rs` before upload.
- The Mac scorer is new code, and J4's freeze manifest refuses unlisted arms, so a record-only J1 supplement is needed (item 5).

---

## 3. Trainer path

**Ruling.** Option (c), split in two: a Rust exporter on the Mac plus a new thin driver `tools/job_lora_run.py`. Not (a), not (b).

**Why.**
- **(a) is not "unchanged".**
  - `load_decision_pool` refuses a `career.jd_*` row whose source is not `lappi/synth-career` (`python/qd_data/decisions.py:286-291`; `sources.py:830`) [V].
  - It needs an applied `qd-prep allocate` manifest (`decisions.py:250-262`) [V].
  - The pipeline re-dedupes and re-splits a pool J1 already froze.
  - `lora_reference_run.py` then demands a remap table, span-head init, the 17 answer rows and `qd-prereg-bind` (lines 479-560, 423) [V]. The bind needs a git clone and a Linux `qd-preflight` on the VM (box draft `open_rulings.code_transfer`) [V].
  - Editing `qd_data` trips the stale-code shard refusal (`open_rulings.stale_code_shards`) [V].
- **(b) contaminates the v1 parity oracle.** That tool's rows c9657f63 and d81e58bf are the bound-d′ reference, and it hardcodes family `lora-2b`.
- **What (c) takes.**
  1. `qd-heads j5-export` on the Mac, reusing `zero_shot::build_prompt`, `slot_prompts` and `letter_ids` (`crates/qd-heads/src/zero_shot.rs:53, 236, 517`) [V]. It emits token ids, label index, K and letter ids, so no Python render-parity question arises.
  2. `tools/job_lora_run.py` (about 300 lines), reusing `lora.attach_lora`, `lora_param_groups`, `lora_schedule`, `backbone.load_text_tower` and `check_linear_attention_kernels` (`lora_reference_run.py:238`) [V]. It refuses drafts, refuses the torch-reference GDN on CUDA, and writes a ledger row, a loss log and per-epoch adapters.
  3. A Mac scorer (same file, `--score`, MPS bf16) that reads val and test lines only through the J4 held-out door, and refuses without the frozen row.

**Open.** Whether to score on the Mac with torch-MPS or with merged weights through `qd-heads zero-shot`. I rule torch-MPS. The existing binaries bind the base weights' sha [I, `arm_d.rs:126 admit`; U], and a merged-weight ojas path owes its own readiness row.

---

## 4. Run-target door

**Ruling.** Add `RunTarget::CloudTrainRows { exception }`, parsed from `--run-target cloud-train-rows:<EXC-id>`. `check_run_target` admits vani rows on it only when all of these hold:
- the id equals one compiled constant;
- every vani row's source is exactly `vani-agreed`, with no sub-source (`is_vani_agreed` currently admits prefixes; `pool_policy.rs:97-101`) [V];
- the manifest states `split: train`, `redacted: true`, format `qd-j5-colab-rows.v1` and the pool pin `4168c44e…`.

Plain `cloud` and an unstated target still refuse.

A job pool has no `qd-train-data` manifest, so the real gate is the exporter, as the single permitted entry. It:
- verifies the pool report and rows sha256;
- refuses any held-out path segment, any `split != train`, and any family outside the four;
- never opens `arm-d/summary.txt`;
- re-runs `residual` and `secret_like_prefix` over the rendered prompt (title and location are screened, never redacted; `job_pool.rs:30-32`) [V];
- writes a projection only: ordinal index, slot, token ids, label index, K. It writes no `posting_key`, hashed id, teachers, readings or `row_version_sha256`; the index-to-row map stays on the Mac.

The uploader sends only files the export manifest lists by sha256.

**Security-impact statement (record verbatim).** "This change lets redacted, door-screened, two-teacher-agreed TRAIN posting text and labels for the four career.jd slots leave the Mac to one Colab VM under EXC-2026-11-19-J5-COLAB-TRAIN-ROWS. It widens ruling 12 for that set only. It does not admit held-out, val, heldout_owner, kb_match, KB-digest or target-summary bytes, single-reader rows, posting keys, teacher readings or signatures. Residual risk: redaction is rule-based, so employer names, titles and locations travel as posted, and Google can read VM disk. Rows are deleted from the VM before session stop, and no adapter is published (adapter_visibility private)."

**Test that fails on current code.** `a_bound_exception_admits_exact_agreed_train_rows` in `crates/qd-preflight/tests/pool_policy_gates.rs`. Today `RunTarget::parse` returns "run target must be 'mac' or 'cloud'" (`pool_policy.rs:45-52`) [V], so the binary exits 2.

Still-refuses tests, each a separate case:
- wrong or absent exception id;
- `vani-agreed/sonnet-single` and `vani-agreed/d1-single` under the exception;
- a val-split entry;
- a missing `redacted` field;
- plain `cloud`;
- a kb_match family;
- an export path containing `heldout`.

**Open.** `python/qd_data/licences.py` shows no "vani" hit [V, rg], so no shard-content module should change; the Makefile's RUN_TARGET pass-through (`python/tests/test_preflight_run_target.py`) is [U]. Owner: is R12-amend standing, or scoped to J5? The code binds it to J5 until told otherwise.

---

## 5. Exception id and record

**Ruling.**
- **Id:** `EXC-2026-11-19-J5-COLAB-TRAIN-ROWS`. Precedent format is the J1 `exception` field at prereg line 714 [V]; no AUDIT-file EXC precedent was found.
- **Records, each committed alone, in this order, before any row is exported:**
  1. `AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-r12-amend-and-j5.md`: the owner's two option texts verbatim, the question asked, and this ruling.
  2. `campaign/job-model-j5-lora-quick-preregistered.json`: a new file, not a J1 arm.
  3. J1 key `amendment_2026_11_19_j5_quick_supplement`. Record only: it admits `e_quick` to one held-out read per test set through a `job-model-j5-quick-supplement` row. It states that the q1 condition "never off the Mac" is superseded for the item-4 projection only, by the owner. It states `read_before_writing` (the J4 verdict strings, the owner flag, and the leaked role_fit arm-d-vs-Haiku numbers; handoff line 44) [V].
- Then the door and exporter code with tests, then the driver.

**Why.** J1's `kill_and_stop.amendments` forbids editing committed values, so J5 cannot be arm e (item 7). A supplement that changes no comparison is the BINN pattern.

**Open.** `docs/lappi-v2-plan-2026-10-20.md:71` should gain a dated note pointing to the exception. Owner wording check on "one-time" versus standing.

---

## 6. Order to first Colab spend

**Ruling.**
1. Finish the restore and verify sha256 pins (item 1). Put the item-1 question to the owner; it does not block.
2. Commit the three item-5 records, then the door, exporter, driver and scorer with tests.
3. **Mac ml venv:** Python 3.14, torch 2.12.1 (the CLAUDE.md fact, to be re-verified), transformers 5.17.0, plus tokenizers, safetensors, numpy, scipy. `stack/train.lock` is x86_64/cu128 and is not a Mac spec [V, lock header].
4. **Colab venv:** `stack/train.lock` in a Python 3.12 uv venv (torch 2.11.0+cu128, transformers 5.17.0, fla 0.5.2, causal-conv1d 1.7.0) [V]. If it will not install on the image, stop and report; do not fall back to Colab's torch 2.14.
5. **Synthetic CUDA smoke, floor rows only, before any Vani row is uploaded:**
   - (i) Record `linear_attention_kernels`. If `chunk_gated_delta_rule` is the torch reference, stop.
   - (ii) Parity: 2B final-norm last-token vectors on the 4,041 floor contexts against `features/2b/floor/vec.f32` (ojas da2e81e). Report max row rel-L2 against the J1 readiness figure of 1e-3 (`inference_readiness.jd_star`) [V]. The row must name the GDN rule ("published", rule 9). bf16 against an fp32-validated target may exceed 1e-3; that is reported, with zero fixed-probe top-1 flips as the stop condition.
   - (iii) 50 LoRA steps on floor rows; the loss log returns to the Mac.
   - (iv) After training, the same adapter's floor letter-logits on CUDA against Mac-MPS, with flips counted.
   - The missing v1 parity set 291198f3 is not needed: this arm makes no bound-d′ claim.
6. Export, door check, upload, then three sequential seeds.
   - **Cap:** 5 h wall-clock per seed, 15 h in total.
   - **Auto-terminate:** `colab stop` after each seed's adapters and log are downloaded and hashed; rows are deleted from the VM first.
   - **Cost:** at most 8,036 × 4,096 = 32.9 M tokens per epoch. At 7.6k tok/s that is at most 72 min per epoch, 3.6 h per seed, 73 units for three seeds [I, from bench]. The cap gives 101 units, about $10, under rule 4's $20 line. The bench used random rows with operator dispatch unestablished, so the smoke's own step time replaces it.
7. Val selection, frozen row, supplement row, one read per test set, report rows, then `HANDOFF/job-model-j5-quick-2026-11-19.md`.

**Open.** Floor rows are at most 109 tokens (`floor-lengths.json`) [V], so the parity smoke does not exercise long sequences; carry the caveat "cap length not exercised on CUDA".

---

## 7. What J1 forbids or constrains

**Ruling.** J1 forbids running this as arm e or reading it as a refuter outcome. It does not forbid a separately registered, report-only arm.

Quotes, all from `campaign/job-model-preregistered.json` [V]:
- `arms.e`: "LoRA, only where the refuter fires; 0.8B first, Mac only".
- `lora_refuter`: "underpowered -> not pursued".
- `noise_floor`: "the pre-stated default holds: … LoRA not pursued".
- `kill_and_stop.rule_2`: "no threshold, seed count, held-out set or bar in this file is moved after it is committed".
- `kill_and_stop.amendments`: "an amendment … never edits a committed value; an amendment that changes a comparison's default, metric or operating point after any related metric is read is refused".
- `splits_and_reporting.model_selection`: "val only … Test is read once per arm, after that arm's configuration is frozen in a ledger row."
- `amendment_2026_11_11_j3_pool.text`: "(arm e stays redacted)".
- `role_fit_and_promotion`: "no teacher-referenced number promotes role_fit".
- `size_pick`: 4B reconsidered "only if 2B plus refuter-triggered LoRA still misses". J5-quick is not refuter-triggered and cannot feed this clause.

**Record-text** (registration `status`): "Not J1's arm e. The J4 refuter verdict 'not pursued (underpowered)' stands on all four slots and both test sets. This arm exists by the owner's ruling of 2026-11-19 ('J5 LoRA, quick'); it is quick and exploratory, enters no refuter, size pick, trained_vs_zero_shot, 4B or promotion decision, and J6 serves nothing from it."

---

## Back to the owner

1. The HF archive: delete or ratify, and who made it (item 1).
2. Whether R12-amend is standing or J5-only (items 4 and 5).
3. Confirm that role_fit labels and unredacted titles and locations may travel (items 2 and 4).
4. Confirm the single held-out read per test set under the post-hoc label (item 2). Without it the arm is val-only on at most 91 lines.

### Critical Files for Implementation
- /Users/bharath/Code/research/Lappi-decision/crates/qd-preflight/src/pool_policy.rs
- /Users/bharath/Code/research/Lappi-decision/crates/qd-preflight/tests/pool_policy_gates.rs
- /Users/bharath/Code/research/Lappi-decision/crates/qd-heads/src/zero_shot.rs
- /Users/bharath/Code/research/Lappi-decision/python/qd_train/lora.py
- /Users/bharath/Code/research/Lappi-decision/campaign/job-model-preregistered.json
