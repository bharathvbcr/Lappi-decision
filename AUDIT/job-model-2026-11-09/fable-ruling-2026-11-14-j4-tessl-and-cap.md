# Fable ruling: J4 tessl pairing, long-length coverage, batching, order (2026-11-14)

Asked by the J4 lane on the owner's "Ask fable" after the 0.8B features and readiness supplement
(ledger rows 3–5 of `ledger/job-model-j4-2026-11-13.jsonl`, commit 6ae7f628). Fable worked
read-only and opened nothing under `build/`. Recorded verbatim in substance; claims are labelled
[V] verified, [I] inferred, [U] unverified.

**Short version.** The 0.8B features and the supplement PASS stand, and 0.8B heads are unblocked
on parity. Two things are owed: the test suite run inside the pinned layout before step 7, and a
new cap-parity amendment committed before the floor features are extracted.

**Basis.** Everything below is a direct read, not graph-confirmed:
- DevMap answered `binary_replaced` on both calls (GAP-DEVMAP-MCP-BINARY-REPLACED-2026-11-13).
- GitPulse Insights showed main clean and one live session. Its collisions facet returned
  `ok:false` (one worktree unscannable), so "no contention" is unverified.
- Fable's own rule slips: a `cd`, heredocs, and `git --git-dir` reads of tessl.

## 1. tessl 31f81446

- **Same binary throughout.** Ledger rows 3–5 carry one `binary_sha256` (cb35302e…),
  `tessl_head` 31f81446 and `ojas_head` da2e81e. [V]
- **The PASS conditions do not include tessl.** The supplement registers the 1e-3 bound, at least
  500 rows, the ojas lock sha and zero flips. All are met in row 5. [V]
- **The tessl revision is provenance, not a correctness question.** The judged vectors are this
  binary's own train output.
- **31f81446 is reproducible.** It is an ancestor of canonical 012eb02, and bdbfd34 is an ancestor
  of it (75 commits). [V]
- **bdbfd34 buys nothing.** It would force re-extraction and a new supplement, and BUILD_REPORT.md:99
  calls that pairing "assumed, not re-derived". [V]
- **No pin bump for J4.** A bump mid-campaign would put the two bases on different stacks.

Owed:
- **2B uses this exact build.** The 2B supplement and features use the same layout and the same
  binary. Re-hash the binary first and confirm both checkouts are clean.
- **A pairing change costs both bases.** If the pairing ever changes, both bases are re-extracted
  and re-supplemented.
- **A locked tessl is the human's call.** Adding a tessl field to `upstream.lock.json` is a pin
  change. GAP-J4-TESSL-UNPINNED-FOR-OJAS-DA2E81E-2026-11-14 stays open with owner human.
- **cf5f6223 is not evidence for J4.** That ratified row is not re-judged, but the J4 path cites
  only the supplement row.

**Ruling:** 31f81446 is accepted for J4 at both bases, the 0.8B PASS stands, and bdbfd34 and a pin
bump are both refused for J4.

## 2. Long-length coverage

- **The widest width was run once.** `WIDTH_STEP` is 256 (`plan.rs:13`), so the one 3,984-token row
  padded to 4,096, and it was run and compared. [V]
- **Every vector a 0.8B head will read is inside the compared range.** Train and val have zero cuts
  and nothing longer than 3,984 tokens (val longest 2,020). [V]
- **Two things remain uncovered:**
  - no row with zero padding at exactly 4,096;
  - truncation on real input.
- **Required wording.** Row 5 records `at_4096_selected: 0` but not the registered phrase.
  "Cap length not exercised" must appear beside every 0.8B number in reports. [V]

The gate passed as registered and is sufficient for 0.8B head fits on real rows. Nothing is redrawn.

Owed: a new record-only amendment, committed alone before any floor feature is extracted and before
its result is read. It moves nothing and does not re-judge the passed row.
- **Rows:** 32 non-posting, non-held-out token rows per base, with generator, seed and ids sha256
  named. 16 are exactly 4,096 tokens uncut; 16 are over-cap texts passed through the J4 render and
  cut path.
- **Judge:** the same oracle, `ready.rs` and the 1e-3 bound, with zero flips.
- **Gates:**
  - (a) no head fit reads a row with a token cut or more than 3,984 tokens until it passes;
  - (b) no held-out feature of that base is extracted (step 11) until it passes.
- **On fail:** those features are discarded and nothing is moved.
- The registered `optional_cap_check` stays quick and decision-free and does not substitute for
  this.

**Ruling:** 0.8B heads are unblocked on parity; the cap-parity amendment gates cut or over-3,984
rows and step 11, not real-row head fits.

## 3. Widest-first batching and tests

- **Batching changes only batch-mates.** `plan_batches` never mixes widths: it cuts on a width
  change (`plan.rs:55-58`). [V]
- **Train coverage is empirical.** The 500 supplement rows were judged in their real batches.
- **Val coverage is inferred.** The val cache was a separate run with none of its rows compared. It
  rests on the shared binary; label it [I] wherever cited. No new gate.
- **The pinned build's tests have not run.** Tests against live ojas b7ecc979 say nothing about the
  pinned build.

Owed before step 7: run the `qd-span-extract` tests, clippy and fmt inside `lappi-j4-pin`
(cargo -j 2, its own target dir), and record the result in the handoff. A failure in cut, dedupe,
draw or cache tests means the 0.8B features are re-extracted.

**Ruling:** no further parity check for batching; the pinned-layout test run is required before any
head fit and reads "not run" until then.

## 4. Order

The registered `order_of_operations` stands and is not reordered:

1. Now, light work: the pinned-layout test run (item 3); commit the cap-parity amendment alone
   (item 2).
2. Step 5: the synthetic floor, its ledger row (every fixture option of every slot with rows) and
   its features on the same binary. Run the cap-parity row at 0.8B alongside.
3. Step 6: the head trainer with its oracle tests.
4. The arm d context amendment, committed before step 7.
5. Step 7: 0.8B heads on val.
6. Step 8: the 2B supplement in the same layout, with the same draw and its own cap-parity row, then
   2B features and heads.
7. Steps 9–11 as registered.

**Ruling:** tests-at-pin and the cap amendment go first, then steps 5, 6, the arm d amendment, 7
and 8.

## Review of the cap-parity amendment draft (2026-11-14, later)

Fable reviewed the J4 lane's draft of `amendment_2026_11_14_j4_cap_parity` read-only and approved it with six text changes, all applied before the amendment was committed alone (9819ec10). The fixture generator is `AUDIT/job-model-2026-11-09/cap_rows.py` (f5a083c8).

- **Verdict rule is legitimate.** ready.rs can never read pass on 32 rows (MIN_ROWS 500, `ready.rs:14,91`). Defining cap_parity pass from its report fields (compared 32, 0 over, 0 flips, sha matches lock) moves no threshold. MIN_ROWS still governs every readiness row. ready.rs's own verdict and exit code are recorded verbatim as `ready_rs_verdict`. [V]
- **Supporting reads.** ready.rs writes its report before exiting 1 (`main.rs:321-333`). Non-finite vectors are refused on both sides (`posting.rs:203`; the oracle). Empty pool files read as zero lines. [V by read]
- **Changes applied:**
  1. A posting_id list-hash precondition, the row-to-kind line map, and a run-time tokenizer hash.
  2. Torch checks the forward on cut-path ids, not the cut itself; the reason field is reworded to match.
  3. The cache's layout `source "real"` and render string are wrong for a fixture and are noted in the ledger. The head trainer refuses this cache by report sha.
  4. A full verdict text with not_run cases and a ledger kind that is never a readiness row.
  5. Gate and on_fail use each base's supplement longest_selected (3,984 at 0.8B).
  6. A `two_b` field: the 2B supplement inputs_sha256 must equal the 0.8B one.
- **Answers.** The pool label for fixture rows is acceptable. The docs source is suitable; that no doc quotes posting text is [I]. The "cap length not exercised" wording stays, printed beside the cap result. 3,984 is correct [V].
- **Fable's disclosures.** DevMap returned binary_replaced. GitPulse collisions came back ok:false. Fable's own slips: one heredoc and two `git -C` reads. Nothing under build/ was opened.
