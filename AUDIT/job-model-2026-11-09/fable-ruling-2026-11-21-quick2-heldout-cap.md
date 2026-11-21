# Fable's ruling on the quick2 held-out cap, 2026-11-21 (verbatim)

Asked by the lead session after the test_time forward died at the scorer's 2 h default (death 1 of 2, ebcad9cc), read-only,
model claude-fable-5-2 (agent a4fa351ce9a3fb091). A recommendation recorded by the lead, not an owner ruling.

---

**Ruling (read-only; nothing edited, run or committed)**

Navigation: DevMap could not answer because `build/wt-j5` has no store (`devmap_status` refused: "no readable DevMap store at …/build/wt-j5/.devmap/codeintel/devmap.sqlite"). GitPulse `gitpulse_insights` gave no answer within 25 s. Every citation below is read- or ripgrep-derived, not graph-confirmed. Paths are relative to `/Users/bharath/Code/research/Lappi-decision/build/wt-j5` unless absolute.

**Facts that change the picture**

- **Measured rate:** each of the nine val forwards took 355.8 to 358.2 s for 364 rows (`forward_wall_s` in `build/job-model-2026-11-09/heldout/quick2/val/logits/*/index.json`), about 1.02 rows/s.
- **test_time:** 48,275 rows, max 4,096 tokens, 294,496,711 bytes (`…/heldout/quick2/test_time.dead-1/rows/manifest.json`). That is at least 13.1 h per adapter scaled by rows and 15.3 h scaled by bytes, so 39 to 46 h for three adapters.
- **This is a floor.** `eval_batches` sorts ascending by length (`tools/job_lora_run.py:1385`), so the dead run only touched the shortest rows. MPS has never forwarded a row above val's 2,193 tokens.
- **test_employer is not similar in size (inferred).** The J2 pairs row gives 3,423 lines minus 1,719 `no_pair` per slot, about 1,704 rows per slot and about 6,815 in total (`ledger/job-model-j2-2026-11-11.jsonl` row 2). The same arithmetic reproduces test_time to within one row (24,276 − 12,200 = 12,076 against 12,075 rendered) and val exactly (193 − 102 = 91).
- **So the total is about 45 to 53 h, not 80 h.** test_employer is about 1.9 to 2.2 h per adapter and 6 to 7 h for three. It would probably also die at the 2 h default.
- **The partial holds no logits.** `test_time.dead-1` contains only `index.jsonl` and `rows/`.
- **The scorer file is pinned.** The door refuses if the frozen row's `scorer_sha256` differs (`crates/qd-heads/src/quick2_score.rs:982`) or if the forward's `env_sha256` differs (`:1071`), and `env.json` carries `scorer_sha256` (`tools/job_lora_score.py:293`).
- **The 4 h maximum sits in that pinned file.** `MAX_CAP_S` is checked at `tools/job_lora_score.py:59, 320`. The door passes no cap flag (`quick2_score.rs:900-916`).
- **The registration file cannot take an amendment now.** The frozen row pins its sha256 (`quick2_score.rs:979`), every rows manifest binds it (`tools/job_lora_score.py:173`), and the design said "no registration amendment after step 2" (`AUDIT/job-model-2026-11-09/fable-ruling-2026-11-19-quick2-training-design.md:134`).

**1. Is changing the cap or chunking legitimate before the retry?**

- **Not as the registered retry, and not as a record-only amendment.**
  - `scoring_readings.death` says "one identical retry" (`campaign/job-model-lora-quick2-preregistered.json:204`).
  - The file's own use of "identical" lists "same code commit" (`:134`, the gate reading, by analogy).
  - The same reading counts a wall-clock cap as a death "whatever the cause; the cause … never decides the retry" (`:132`).
  - Record-only amendments in this file move "no bound, seed, cap…" (`:182`).
- **It is a departure that moves a stop condition.** The two-death, val-only rule is enforced at `quick2_score.rs:986-990`. Under rule 2 an agent may not move it. The owner, who granted "One read" (`AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-quick2-r12-and-heldout.md`, Q3), may.
- **It is a defensible thing for the owner to grant.** No held-out logit exists, and a cap or contiguous chunking cannot select a result.
- **Registered default without an owner ruling:** test_time is reported as "not run: death 1 of 2 (row committed in ebcad9cc), retry not taken". Do not run the identical retry. It would die at 2 h against at least 13 h, burn 2 h of MPS, and close the owner's option at `:986`. Never hand-write a second death row.
- **test_employer** has no death, so the retry rule is not engaged. But any cap or chunk change is still a door change after the freeze. Put it in the same owner question, and do not launch it at the default cap.

**2. Bound, disclosure, cost, alternatives**

- **Smallest faithful mechanism (inferred from code, not built):** change the Rust door only, and keep `tools/job_lora_score.py` and `tools/job_lora_run.py` byte-identical so `:979`, `:982` and `:1071` still pass.
  - test_employer needs only `--wall-clock-cap-s 14400`, which the scorer already accepts.
  - test_time needs shards, because 13 h exceeds the 4 h maximum. The scorer requires ordinals from 0 and one `rows.jsonl` per manifest (`tools/job_lora_score.py:137, 180-195`), and `read_logits` requires ordinals `0..n` (`quick2_score.rs:386`). So each shard is its own rows directory with re-based ordinals, stitched in Rust.
- **Bounds to pre-state (proposed, about 1.5 times the byte-scaled floor):**
  - Shards are contiguous ordinal ranges of fixed size, so long rows are exercised in the first shard.
  - 4 h cap per shard; total forward wall of 72 h for test_time and 10 h for test_employer.
  - A projection after seed 0's first shard, P = 3 × W1 × N / n1, mirroring `:194`. P above the bound stops the read and counts as a death.
  - All-or-nothing per set, with no resume across a death, kept as at `:204`. test_time then has one life for a run of 46 h or more; that risk goes to the owner.
- **Parity before any held-out forward:** run the sharded door on val for one frozen adapter against its pinned val logits (about 6 min, not a test set). Pre-state zero argmax flips in 364 rows, and report max |Δlogit|. Sharding changes co-batching and padding widths.
- **Disclosure on every row and in the report:**
  - "departure: retry not identical (door commit, sharded, cap)";
  - the held-out rows' `binary_sha256` and `code_commit` will differ from the frozen row's;
  - death 1 stands and counts.
- **Cost is the owner's call.** Rule 4 does not bind because there is no spend. But this is about two days of the Mac lock for an arm that reads only "above" or "not shown" (`:97`) and cannot promote (rule 8).
- **No cheaper faithful alternative found:**
  - One seed is not registered; the door loops all three (`quick2_score.rs:1016`).
  - A subsample shrinks a held-out set (rule 2).
  - Prefix sharing, fp32, CPU or tessl-Metal are ungated numerics (`:200`).
  - A larger batch moves the registered 16,384 (`tools/job_lora_score.py:332`).
  - Cloud breaks rule 3 and ruling 12 (`:188`).
  - The fla and causal-conv1d kernels are absent on the Mac; the death row shows the reference fallback, which is the path the gate bounded.

**3. What to commit, in order, before any retry**

1. `gaps.jsonl`, alone, one appended line:
   `{"id":"GAP-QUICK2-HELDOUT-CAP-RULING-NAV-NO-WT-STORE-GITPULSE-TIMEOUT-2026-11-21","lane":"job-model-lora-quick2","status":"open","question":"Could Fable's held-out cap ruling be navigated by DevMap and GitPulse Insights?","answer":"No: build/wt-j5 has no DevMap store (devmap_status refused); gitpulse_insights did not answer within 25 s. Citations are read- or ripgrep-derived.","when":"2026-11-21"}`
2. This ruling as `AUDIT/job-model-2026-11-09/fable-ruling-2026-11-21-quick2-heldout-cap.md`, recorded by the lead as a recommendation, not an owner ruling.
3. The owner question, then the verbatim answer as an AUDIT owner-ruling file, committed alone.
4. Only if a departure is authorised:
   - failing tests, then the Rust door change (`git diff` must show the scorer and driver untouched);
   - gate logs into AUDIT;
   - the val parity result;
   - a clean worktree, because `clean_head` refuses a dirty one (`crates/qd-heads/src/lib.rs:73`);
   - test_employer first, then test_time.

   A new ledger kind appears to be tolerated, since the readers filter by kind (`quick2_score.rs:684-697, 950, 993`). I did not read `exactly_one`, so keep the departure text in AUDIT unless you verify that.

**Owner question (one question, three options)**

"quick2 held-out: test_time's first forward died at an unregistered 2 h scorer default; the read needs at least 39 to 46 h of Mac MPS (three adapters), and test_employer about 6 to 7 h. The registered rule is one identical retry, which would die again. The arm is quick and cannot promote."

- **A. As registered:** both sets are reported "not run"; the arm is val-only.
- **B. test_employer only:** door passes the scorer's existing 4 h cap, about 7 h; test_time is "not run".
- **C. Both:** sharded door, bounds of 72 h and 10 h, about two days of Mac lock, one life left on test_time.

**Recommendation:** hold both reads now, commit steps 1 and 2, and ask. My lean is B: it is the smallest departure (no retry rule touched, scorer untouched, no sharding) and gives one held-out reading for about 7 h. Choose C only if the owner values test_time at two days of Mac time.

**Departure text for the AUDIT owner-ruling file if B or C is chosen (not for the registration file)**

"Departure, owner-ruled 2026-11-21, job-model-lora-quick2 held-out reads. Written after death 1 of 2 on test_time (wall-clock cap 7,200 s, a scorer default never registered) and before any held-out logit of this arm exists; `test_time.dead-1` holds rendered rows only. The door (Rust only) [B: passes `--wall-clock-cap-s 14400` for test_employer] [C: also forwards test_time in contiguous fixed-size ordinal shards, each under 14,400 s, with total forward wall bounded at 72 h for test_time and 10 h for test_employer and a projection stop after the first shard]. `tools/job_lora_score.py` and `tools/job_lora_run.py` are byte-identical to the frozen row's pins; dtype, device, batch budget, adapters, seeds, rows, selection, temperatures and the two-death rule are unchanged; death 1 stands and counts. The test_time retry is not the registered identical retry, and every row and report says so. The held-out rows' `binary_sha256` and `code_commit` differ from the frozen row's. No registration value is edited. Quick; cannot promote (rules 2, 8)."
