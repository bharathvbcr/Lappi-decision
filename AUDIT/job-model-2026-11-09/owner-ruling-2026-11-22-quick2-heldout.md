# Owner ruling on the quick2 held-out reads, 2026-11-22: delegated to Fable (verbatim)

The owner's reply was "Ask fable" (owner-reply-2026-11-22-quick2-heldout.md, e1571b9f), which delegated this one choice. Fable (claude-fable-5-2, agent aa0662ab74970a8f6, read-only) ruled as follows. Its text below is verbatim and binds as the owner's ruling. The owner may veto any item, including the widening Fable names in its first line (the report change and the not-run row).

---

**Ruling: B (test_employer only), with one widening you can veto: B also needs a report change, which the option as put to the owner did not mention.** Nothing was edited, run, committed or launched.

- **Navigation:** DevMap has no store for `build/wt-j5`, and on the main root `devmap_search heldout_pass` returned only `crates/qd-heads/src/binn_heldout.rs:424` with `walk_incomplete` set, so the graph does not cover `quick2_score.rs`. Every GitPulse facet came back `ok:false` (deferred under load) on both roots. `ListAgents` was not available to me. Every citation below is read- or ripgrep-derived, not graph-confirmed.
- **HEAD:** the worktree is at `e1571b9f`, one AUDIT commit past `cbb58237` (the owner-reply file), and clean.
- **Paths:** relative to `build/wt-j5`; `q2s` = `crates/qd-heads/src/quick2_score.rs`.

## 1. The choice

- **The delegation carries B, not C.**
  - B moves no registered value: the 2 h default was never registered (`tools/job_lora_score.py:60`; the registration's caps at `campaign/job-model-lora-quick2-preregistered.json:103` name only the gate and training).
  - test_employer has no death, and the two-death rule (`q2s:985-990`) stays byte-identical.
  - C rewrites the "identical retry" rule and adds new stop bounds. I would not carry that on "Ask fable".
- **B over A: test_employer can read "above".** `one_way` tests only `status == evaluated` and beyond-floor (`binn_heldout.rs:803-809`). On the same cell and comparators, the BINN report (`ledger/job-model-j4-2026-11-13.jsonl` line 312) read 8 of 16 "above" at 2B.
- **It is the weak cell, and the report must say so.** In that row all 16 test_employer comparisons carry `underpowered: true`, and macro-F1 against `2b/c` read 0 of 4 above, with floors of 4.2 to 8.5 points against a cap of 3. Only a large LoRA gap over arm c will show.
- **A leaves the arm with nothing usable.** Val is 91 lines per slot, and the owner already answered "One read" (`AUDIT/job-model-2026-11-09/owner-ruling-2026-11-19-quick2-r12-and-heldout.md`, Q3).
- **Cost is about 6.7 h of the Mac lock, hard bound 12 h** (3 adapters × 14,400 s).
  - Inferred from 357 s per 1.9 MB of val rows, with test_employer at about 43 MB rendered.
  - This is a floor: MPS has never forwarded a row above 2,193 tokens.
  - Other sessions' `mac_heavy` waits expire at 4 h with exit 75, so run it overnight and tell peers. The lock is currently held by `g22-ds` (ojas).
- **Not C:** two days of lock for a quick arm that cannot promote (rule 8), with one life left on test_time.
- **What I missed last time:** `report_row` requires a scores row for both sets (`q2s:1350-1362`, test at `crates/qd-heads/tests/quick2_score.rs:1408`). B as I drafted it would have run 7 h and produced no report row.

## 2. Departure text (for `AUDIT/job-model-2026-11-09/owner-ruling-2026-11-22-quick2-heldout.md`, committed alone)

> Departure, 2026-11-22, job-model-lora-quick2 held-out reads. Ruled by Fable (claude-fable-5-2) under the owner's verbatim reply "Ask fable" (`owner-reply-2026-11-22-quick2-heldout.md`, e1571b9f), which delegated this one choice; the owner may veto any item. Choice: B, test_employer only. Written after death 1 of 2 on test_time (wall-clock cap 7,200 s, a scorer default never registered; ledger line 21, ebcad9cc) and before any held-out logit of this arm exists; `test_time.dead-1` holds rendered rows only.
>
> Rust changes, all in `crates/qd-heads`:
> (1) the door passes `--wall-clock-cap-s 14400` to the scorer for test_employer only; test_time's argv is unchanged;
> (2) held-out logits and death rows record the cap passed and name this file;
> (3) a `job-model-lora-quick2-heldout-not-run` row, written once per set by a new subcommand, only for a set with at least one death row and no logits row; the door then refuses that set;
> (4) the report reads the sets that were read and lists a declared set as `not_run`; it still refuses a set with neither row, and refuses when no set was read.
>
> `tools/job_lora_score.py` (sha256 1d2a825a…) and `tools/job_lora_run.py` (c1552242…) are byte-identical to the frozen row's pins. Dtype, device, batch budget, adapters, seeds, rows, selection, temperatures, floors, caps, `one_way` and the two-death rule are unchanged. No registration value is edited.
>
> test_time: death 1 stands and counts; the registered identical retry is not taken (it would end at 7,200 s against at least 13 h per adapter); the set is declared not run before the test_employer read.
>
> test_employer bound: 14,400 s per adapter (the pinned scorer's maximum), 43,200 s per attempt. A death at the cap ends the set as not run with no retry and no further raise. A death from any other cause keeps the one registered identical retry (same commit, binary and cap), so the worst case is about 24 h of lock.
>
> The held-out rows' `binary_sha256` and `code_commit` differ from the frozen row's. Quick; cannot promote (rules 2, 8).

## 3. Implementation plan

**What changes (all in `q2s`; `heldout_pass`'s refusal order and `:985-990` untouched):**
- **Cap, test_employer only.**
  - `ScoreRequest` (`:877-883`) gains `wall_clock_cap_s: Option<u64>`.
  - `heldout_pass` sets it at `:1056-1062` from a private set-to-cap function: `test_employer` gives `Some(14_400)`, anything else `None`.
  - `ProcessScorer::score` (`:899-916`) appends the flag when it is `Some`.
- **Row disclosure.** The HELDOUT row (`:1107`) and the DEATH row (`:1092`) gain `"wall_clock_cap_s"` (null means the scorer default) and, when capped, `"departure"` naming the ruling file.
- **Not-run row.** A new `not_run_row` function and `Cmd::NotRun { c, set, ruling }` write the kind in departure item (3), with `deaths`, `of`, `reason` and the ruling's path and sha256. `heldout_pass` refuses a set that has one, placed after the existing checks.
- **Report.** `report_row` (`:1349-1362`, `:1411-1412`) takes, per set, exactly one scores row or exactly one not-run row.
  - It loops `test_cells()` over read sets only and adds `"not_run": [...]` to the row.
  - Do not make `compare` tolerate a missing arm, and do not touch `one_way`.
  - `Engine::new` still needs J4 records for both sets (`decisions.rs:225-229`); they exist.

**Readers, verified this time:**
- `exactly_one` filters by kind (`heldout.rs:97-109`).
- `q2_lines` parses any JSON line (`q2s:684-698`).
- `deaths`, `adapter_pins`, `records_pass` and `report_row` all filter by kind and set (`:463-471, 948-952, 1154-1164, 1345-1354`).
- A new field or kind therefore breaks none of them.
- **Not verified:** `python/tests/test_ledger_row_schema.py:158-170` runs `LedgerRow.from_json` over every `ledger/*.jsonl`, and `from_json` indexes `raw["protocol"]` (`python/qd_train/ledger.py:1443`), which committed lines 19-21 lack. I ran nothing; the lead should run that test before and after and compare.

**Failing tests** (in `crates/qd-heads/tests/quick2_score.rs`, using only existing signatures and literal kind strings so the file compiles at `e1571b9f` and each fails by assertion):
1. **Cap by set.** Drive the door with `ProcessScorer` and a stub "python" that records its argv and exits 1. Assert `--wall-clock-cap-s 14400` is present for test_employer and absent for test_time. Today the first assertion fails.
2. **Rows carry the cap.** A test_employer logits row and a test_employer death row have `wall_clock_cap_s == 14400` and a `departure`; a test_time row has null and none. Today the fields are null.
3. **Report with one set.** With the J4 world of the test at `:1644`, a scores row for test_employer only and a hand-appended not-run row for test_time, the report succeeds with 16 primary entries, all test_employer, and `not_run` naming test_time with deaths 1 of 2. Today it fails with "0 … rows for test_time; exactly one is required".
4. **Report refusals.** Two not-run rows refuse with "no set was read"; a scores row plus a not-run row for one set refuses. Today the message differs.
5. **Door refuses a declared set.** No scorer call, no new row. Today it reads.
- Tests of `not_run_row` itself go in a new file `tests/quick2_not_run.rs`, which fails by compilation; say so in the log.
- The test at `:1408` stays unchanged and still passes.

**Commands, in order** (each under `bash tools/mac_heavy.sh <label> …`; `WT` = `/Users/bharath/Code/research/Lappi-decision/build/wt-j5`, `B` = `/Users/bharath/Code/research/Lappi-decision/build/job-model-2026-11-09`):
1. Check peers and the lock holder. Commit the ruling file alone, then the gap line alone.
2. Commit the tests only, then run `cargo test --manifest-path WT/Cargo.toml -p qd-heads --test quick2_score` and `--test quick2_not_run`. Expect RC 101 with only the new tests failing; log to AUDIT.
3. Commit the fix, then run:
   - `cargo test --manifest-path WT/Cargo.toml -p qd-heads`
   - `cargo clippy --manifest-path WT/Cargo.toml -p qd-heads --all-targets -- -D warnings`
   - `cargo build --release --manifest-path WT/Cargo.toml -p qd-heads` (one build, reused for every command below)
   - pytest on `python/tests/test_job_lora_score.py`, `test_job_lora_run.py` and `test_ledger_row_schema.py`, with the invocation in `AUDIT/job-model-2026-11-09/lora-quick2-train-2026-11-20/scorer-gates-0bbcc924.txt`
   - `git diff --stat cbb58237 -- tools/job_lora_score.py tools/job_lora_run.py` (must be empty) and `shasum -a 256` on both.
   Commit the logs.
4. **Environment pre-check, mandatory.** The frozen env pins python 3.14.10, torch 2.14.0 and macOS-27.2.1, and the door only checks it after seed 0's full forward (`:1071`).
   - With the scoring interpreter, hash `json.dumps(environment("mps","bf16"), sort_keys=True)` from `tools/job_lora_score.py:271-296`.
   - It must equal the frozen `env_sha256` `349795bb…`; the door hashes the `env.json` bytes (`q2s:425-431`).
   - If it differs, stop: nothing is forwarded and both sets are "not run".
5. `<qd-heads> quick2 not-run --build-root B --j4-ledger WT/ledger/job-model-j4-2026-11-13.jsonl --j2-ledger WT/ledger/job-model-j2-2026-11-11.jsonl --ledger WT/ledger/job-model-lora-quick2-2026-11-19.jsonl --registration WT/campaign/job-model-lora-quick2-preregistered.json --set test_time --ruling WT/AUDIT/job-model-2026-11-09/owner-ruling-2026-11-22-quick2-heldout.md`, then commit the ledger alone.
6. `<qd-heads> quick2 heldout <same five common flags> --set test_employer --j1 WT/campaign/job-model-preregistered.json --adapters-dir B/lora-quick2/adapters --snapshot <SNAPSHOT> --scorer WT/tools/job_lora_score.py --python <PYTHON>`, then commit the ledger alone.
7. `quick2 records <common> --set test_employer`, commit; `quick2 report <common>`, commit; then the HANDOFF.
- **Why a ledger-only commit between steps:** each command calls `clean_head` (`:1664, 1683, 1697`; `lib.rs:60-80`) and appends a tracked row. The missing commit is what refused test_employer last time.
- **Unverified:** I found no recorded launch line for the death-1 run. `<SNAPSHOT>`, `<PYTHON>` and the release binary path must be the ones used for the nine val forwards.

**Gap line for the lead to append:**
`{"id":"GAP-QUICK2-HELDOUT-CHOICE-NAV-NO-WT-STORE-MAIN-GRAPH-LACKS-QUICK2-GITPULSE-DEFERRED-2026-11-22","lane":"job-model-lora-quick2","status":"open","question":"Could Fable's held-out choice ruling be navigated by DevMap and GitPulse Insights?","answer":"No: build/wt-j5 has no DevMap store; the main-root graph returned only binn_heldout.rs for heldout_pass (walk_incomplete), so quick2_score.rs is not covered; every GitPulse facet was ok:false (deferred under load) on both roots; ListAgents was not available. Citations are read- or ripgrep-derived.","when":"2026-11-22"}`

## 4. What the report must say

- **test_time:** "not run: death 1 of 2 (row committed in ebcad9cc; scorer default cap 7,200 s, never registered), retry not taken by ruling 2026-11-22; no test_time logit of this arm exists." It appears only under `not_run`, never as "not shown".
- **Departure:** cite the ruling file and state that:
  - the choice was Fable's under the owner's "Ask fable";
  - the door passed a 14,400 s cap for test_employer;
  - the scorer and driver are byte-identical to the frozen pins;
  - the held-out rows' binary and commit differ from the frozen row's.
- **Readings:** one cell only (test_employer, about 1,704 rows per slot), "above" or "not shown". Print each comparison's `underpowered` flag and floor beside its reading, as the registration's `:97` requires ("with J4's floor, caps"). An "above" under an exceeded cap must say so.
- **Existing labels stay:** quick and cannot promote; bare prompt against arm d's summary prompt; role_fit labels read under the summary; arm d's position bias makes "above arm d" a weak bar; eval text raw and train text redacted (`q2s:1431-1439`).
- **If test_employer dies:** no report row. The arm is val-only, both sets are "not run", and the HANDOFF cites the death row.

result:
Ruled B (test_employer only, 14,400 s cap, about 7 h and at most 12 h per attempt) under the owner's "Ask fable"; B also needs a report change so the unread test_time appears as "not run", and nothing was edited or run.
