# Fable ruling 2026-11-13: J3 posting-key screen

The lead asked for this ruling after the owner said "Yes, ask Fable". A counts-only probe had shown that
the J3 pool's `residual_pii` refusals come from the posting key, not the description. Fable ran
read-only, with no access to `build/`. The text below is its ruling, verbatim.

---

Read-only ruling. Nothing was written or run. DevMap answered nothing (`binary_replaced` on the first call), so every caller claim below rests on `rg` with default ignores (no `-uu`, `build/` not read) over `crates/`, `tools/`, `python/`, `campaign/`, `docs/`, `stack/`, plus direct reads. None is graph-confirmed. All repo paths are under `/Users/bharath/Code/research/Lappi-decision/`.

**Conclusion:** keep the key screen, but stop counting a digits-only span in the posting key as a phone number. Rebuild the three pools into a new directory after the fragment below is committed alone; the first pool and its ledger row stay.

## Rulings

**1. Why the key is screened.**
- The key is written verbatim into every row (`crates/qd-prep/src/vani_pool.rs:265`), so the gate screens it with the slot, teacher ids and label (`vani_pool.rs:241-247`; module doc `:16-20`). [V]
- The only wording that supports this is the plan's "refuses a row that still carries one" (`docs/lappi-v2-plan-2026-10-20.md:276-277`) and the whole-row assertion at `crates/qd-prep/tests/vani_gates.rs:374-376`. [V]
- The Vani exception speaks of the redactor on postings, not of keys (`docs/caller-contract.md:165-166`). [V]
- No test plants PII in a key (`vani_gates.rs`; `crates/qd-prep/src/job_pool_tests.rs:100-386`). [V] When and why the key screen was added is [U]; I have no git access.
- Vani keys are `ats:part:part`, lowercased, e.g. `gh:{board_token}:{job_id}`; page and fallback keys end in a 24-hex hash (`/Users/bharath/Code/apps/Vani/internal/posting/key.go:10-33,157,190`). [V] The other ATS builders (`key.go:36-150`) are unread. [U]
- So keys are not URLs. The fence guards a board token or id part that carries an `@`, a credential or a formatted number. It is cheap; it stays.

**2. The fix.**
- Defect: `phone_spans` accepts any run of ten or more digits bounded by non-alphanumerics (`crates/qd-prep/src/redact.rs:272-273,289,303`). [V] A numeric job id is exactly that.
- Owner of "what is a phone span": `redact.rs`. Add one public entry point for identifiers. It is `residual` minus phone spans whose every character is a digit (one group, no `+`, `(` or separator).
- `residual`, `redact` and `is_phone` stay byte-identical. The description, title and location paths are untouched (`vani_pool.rs:241`; `crates/qd-prep/src/job_pool.rs:196-205`).
- Owner of "which field gets which policy": `vani_pool::gate`, which uses the new entry for `posting_key` only (`vani_pool.rs:242`). Email, name, secret and formatted-phone refusals on the key remain.
- The class, and what is left alone:
  - **Teacher ids:** a dated model id such as `x-4-5-20251001` would read as a phone (groups 1,1,8; `redact.rs:272`). [I] Today's ids are undated (`job_pool_tests.rs:10-11`; prereg `:67-70`). [V] A digits-only exemption would not rescue it. Left on the full screen, with a gap.
  - **Title and location:** free text and model input, so the full screen stays. The one `title_residual_pii` line's cause is [U].
  - **Slot and label:** closed vocabulary, unchanged.
- This does not waive the owner's redactor term, which my 11-12 ruling said I cannot waive. It corrects a detector on a non-text field. Accepted edge: an unformatted digits-only phone number inside a key would now pass.

**3. Rebuild: yes.**
- The change is outside the `train_agreement` bar. It touches neither the ceiling (prereg `:108`), the pair rule (`:73,161`) nor any comparison's default, metric or operating point (`:145`). [V]
- Agreement is decided before the gate (`vani_pool.rs:279-281`; `job_pool.rs:324`), so the screen cannot move an agreement count. [V]
- It is label-blind, was decided on field and kind counts, and applies identically to all three pools. No feature or head metric exists yet.
- Before the rebuilt report is read: the fragment committed alone, then the code and tests in their own commit.
- The rebuild goes to a new out dir at that commit and appends a new ledger row. The first pool, its directory and row `job-model-j3-pool` stay recorded.
- J4 pins the new report sha256 and per-pool `rows.jsonl` sha256. The handoff's "expect a78e25…" line must be corrected.
- The run is not used until ruled on unless all of these hold:
  - per-slot disagree counts 466 / 329 / 15 / 489;
  - door refusals 0 and emptied 0;
  - `title_location_refused_lines` identical;
  - every first-pool row id present in the rebuilt pool;
  - posting-key residual refusals on at most 1% of train lines.
- Do not check `admitted + residual_pii = agreed`. A gate refusal masks a title refusal (`job_pool.rs:336-338`), and a residual hit masks a secret (`vani_pool.rs:202-209`).
- The q1 branch's "rebuilt once" is separate, runs from the fixed code, and keeps the key screen.

**4. Field and kind: yes, same commit.**
- Take them from `Refusal::Residual { field, kinds }` and `Refusal::Secret { field }` (`vani_pool.rs:84-92`), never from `to_string()`. `Display` echoes labels and the held-out key (`vani_pool.rs:127-131`; `crates/qd-prep/src/posting_door.rs:111`). [V]
- `refusals.jsonl`: add `field` and `residual_kinds` to residual records only. Other records keep exactly `id` and `kind`, so `job_pool_tests.rs:186` stays true.
- Report: per pool and slot, counts by `field:kind`. Give the title/location screen the same breakdown, since the amendment says "by field and kind" and `job_pool.rs:198-199` records the field only. [V]
- Bump the report format to `qd-job-pool.v2`.

**5. Owner.** The wording and defaults of q1 and q2 do not change. Tell the owner:
- The lost third was job ids, not PII. q1 never bore on it; only about 20 lines are refused on the description.
- The first pool excluded numeric-id sources. The rebuilt pools are about half again larger (about 1,463 more of 4,703 lines admitted).
- A privacy screen on the key was narrowed, with the edge named in ruling 2. Rows still never leave the Mac.
- This notice travels with q1, which J4 waits on anyway (`HANDOFF/job-model-j3-2026-11-12.md:10`). The owner may veto it.

**6. Tests** (synthetic ids only).
- **Fail at e16d29d7, pass after:**
  - `gate("gh:acme:4012345678", …)` is `Ok`.
  - `vani_gates`: an agreed pair with that key is admitted through the binary.
  - `job-pool`: such a line gives rows in all three pools.
  - `job-pool`: a description with a stray `@` gives a refusal record with `field: "context"`, `residual_kinds: ["email"]`, the report's `context:email` count, and keys within `{id, kind, field, residual_kinds}`.
- **Pass before and after (guards against over-loosening):**
  - A key carrying `jobs@acme.com`, `+1 415 555 1234`, `415-555-1234` or a `ghp_…` token is refused with `field: "posting_key"`.
  - `residual("ring 4155551234") == ["phone"]`.
  - A title carrying a ten-digit run is still refused.
  - The tests at `redact.rs:522-538` pass unmodified.

## Fragment

I could not run `json.loads`. The lead must wrap this in braces and parse it before committing. The key collides with none of the 22 existing top-level keys (prereg `:1-250`). [V]

```json
"amendment_2026_11_13_j3_key_screen": {
  "dated_utc": "2026-11-13",
  "ruled_by": "Fable (advisor lane), AUDIT/job-model-2026-11-09/fable-ruling-2026-11-13-key-screen.md",
  "reason": "The J3 pool at report a78e25132559 refused about a third of every pool as residual_pii. A counts-only probe showed 1,463 of 4,703 train lines refused by the posting key alone: the phone rule read a numeric ATS job id as a phone number. This is a detector false positive on an identifier field, not PII. The first pool excluded numeric-id sources.",
  "read_before_writing": "Already read, and stated as such: the J3 pool report (train agreement per slot, refusals by kind) and the probe counts by field and kind (posting_key:phone 1,473 lines, context:email 20, key only 1,463, context only 10, both 10, neither 3,220). No key, text, slot value, per-class count, feature or head metric.",
  "admissibility": "Agreement is decided before the gate, so the screen cannot change any agreement count. The ceiling, the pair rule, every comparison's default, metric and operating point, the door, the redactor on description text and the title and location screen are unchanged. The change is label-blind and identical for the three pools. No feature or head metric exists.",
  "key_screen": "For the posting_key field only, a phone span made of digits alone (one unbroken run; no plus sign, parenthesis or separator) is an identifier and does not refuse the row. Every other residual finding on the key (any at sign or email, a name-rule hit, a phone span with a plus sign, parenthesis or separator) and a credential-shaped string still refuse it. redact::residual and redact are unchanged. Teacher ids, slot, label, title and location keep the full screen.",
  "accepted_edge": "A phone number written in a posting key as bare digits would pass. Keys are Vani ATS identifiers, rows never leave the Mac, and the owner is told with q1 and may veto.",
  "refusal_records": "Each pool's refusals.jsonl gains field and residual_kinds on residual refusals only, taken from the refusal's own fields and never from its message. The report gains counts by field:kind per pool and slot, and for title and location. Format qd-job-pool.v2. No key, text, value or option.",
  "order_of_operations": "1 this section is committed alone. 2 the code and its tests are committed; the tests named in the ruling fail at e16d29d7. 3 job-pool is rebuilt at that commit into a new directory from the same pinned inputs, and a new ledger row is appended. The first pool, its directory and ledger row job-model-j3-pool stay recorded. 4 the rebuilt report is read. 5 J4 pins the rebuilt report sha256 and the per-pool rows.jsonl sha256, and still waits on owner_questions.q1 of amendment_2026_11_11_j3_pool.",
  "rebuild_checks": "The rebuilt pool is reported and not used until ruled on unless all hold: per-slot disagree counts equal the first report (role_fit 466, seniority 329, sponsorship 15, work_mode 489); door refusals 0; emptied_by_redaction 0; title_location_refused_lines identical; every row id of the first pool is in the rebuilt pool; posting_key residual refusals on at most 1 percent of train lines.",
  "q1_branch": "If q1 is yes, the pre-stated rebuild of amendment_2026_11_11_j3_pool text runs from the same fixed code. The key screen applies in both branches.",
  "consequences_stated_now": "The agreed and single-reader pools grow by roughly the 1,463 key-refused lines. Every J4 number cites the rebuilt pool. No number from the first pool enters a decision."
}
```

## Gaps

- **Close after the rebuild checks pass:** `GAP-JOB-POOL-RESIDUAL-PII-REFUSES-A-THIRD-OF-TRAIN-2026-11-13` and `GAP-JOB-RESIDUAL-KIND-NOT-RECORDED-IN-POOL-REFUSALS-2026-11-13`.
- **Update:** `GAP-JOB-POOL-REDACTED-TRAIN-RAW-EVAL-SKEW-2026-11-12` (q1's stake is about 20 refused lines plus rewritten rows, not a third).
- **Open:**
  - `GAP-DEVMAP-MCP-BINARY-REPLACED-2026-11-13`: the server refused every call.
  - `GAP-JOB-TEACHER-ID-DATED-MODEL-READS-AS-PHONE-2026-11-13`: latent.
  - `GAP-JOB-POSTING-KEY-SCREEN-HAS-NO-TEST-2026-11-13`: closed by the ruling-6 tests.
  - `GAP-JOB-TITLE-RESIDUAL-KIND-NOT-RECORDED-2026-11-13`.
  - `GAP-JOB-KEY-BARE-DIGIT-PHONE-PASSES-OWNER-NOTICE-2026-11-13`.
  - `GAP-VANI-POOL-REFUSAL-REASON-ECHOES-LABELS-AND-KEY-2026-11-13`: `vani_pool.rs:364-365` writes `reason`.

## Wrong or missing in the lead's account

- "Ten or more digits after a non-alphanumeric" omits the tail check and three other phone paths: keyword, leading `+` or `(`, and separators (`redact.rs:254,259,275,303`). Two of the 1,473 keys are unexplained (1,473 against 1,471). [U]
- "Keys are not hashes" is partly right: page and fallback keys end in a 24-hex hash (`key.go:157,190`). [V]
- `vani_pool.rs:188` says the row id avoids echoing the key, yet `row` writes the key at `:265`. [V]
- The amendment's "counted by field and kind" for title and location is only half met.
- `gate` and `admit` have no caller outside `qd-prep`: `job_pool.rs:336,357`, `vani_pool.rs:281,355`, `crates/qd-prep/src/main.rs:707`. Nothing under `tools/` or `python/` calls them (rg). The three mentions in `docs/lappi-v2-job-plan-2026-11-09.md` are unread. [U]
- The model ids in the real train lines are [U]; I did not read `build/`.
