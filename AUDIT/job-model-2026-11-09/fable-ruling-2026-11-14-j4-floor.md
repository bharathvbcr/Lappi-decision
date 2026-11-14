# Fable ruling: J4 order step 5, the synthetic floor design (2026-11-14)

Asked by the J4 lane after the owner said "Ask Fable about the floor design". Fable worked
read-only at HEAD a49cd4ee and opened nothing under `build/`.

**Basis.** These are file reads, not graph-confirmed:
- DevMap returned `binary_replaced`.
- GitPulse's collisions facet was `ok:false` (one worktree failed to scan).
- `git diff --stat 8d1a72f9 HEAD` over `crates/qd-span-extract` and `crates/qd-prep/src` was empty. [V]

**Short version.** An amendment is owed before any floor row is built. The floor goes through a
new generator entry and a new reader path, so a second binary (B2) is needed. B2 must be bridged
to cb35302e or fully re-qualified.

## 1. "Runs until"

- **Rows are prefix-stable.** `scope_for` (synth_career.rs:1339) keys each row on (seed, family,
  template, r) only. The rows at R are a prefix of the rows at R+1, so per-cell distinct counts
  never fall as R grows. [V]
- **Meaning.** "Runs until" is R\*, the smallest `rows_per_template` in 1..=10,000 at which every
  (slot, class) cell holds at least 200. The driver steps R upward by 1.
- **Distinct.** sha256 of the context bytes, header included, counted per cell on the rows in the
  final file after dedupe.
- **Same context under two classes of one slot.** The whole build is refused. `assemble`'s
  digest (synth.rs:582) would silently keep one copy, and the floor must not inherit that.
- **Cell cannot reach 200.** If R reaches 10,000 or the total passes 400,000 rows
  (synth.rs:60-61), no floor is written and no arm that reads the floor is fit. The 200 does not
  move (rule 2).
- **Overshoot.** Recorded per cell, never trimmed.
- **Report-only count.** Per-cell distinct count with the header line stripped, because a
  header-only difference inflates "distinct" on the three slots where the header is noise.

**Ruling:** smallest R, via `synth_career::generate`, with counts at R\* and R\*−1 both in the
ledger row.

## 2. Config

- **`qd-prep synth` cannot do val = 0.** `Config::parse` refuses `val_templates_per_class`
  outside 1..=3 (synth.rs:259-265), and `build` runs a template split and a leak probe. [V]
- **A new floor entry instead.** The registered text names the generator, not the pool builder.
  A Rust entry in qd-prep calls the generator directly, with no template split, no option
  shuffle and no probe. Every row is train. The ledger records `leak_probe: not_run`, never
  "passed".
- **Decontamination: none, recorded `not_run`.** The reasons:
  - No floor scan is registered. [V, jq sweep of the prereg]
  - The containment record carries row keys (containment.rs:35), which rule_3 bans from any
    report.
  - rule_3 reads heldout_owner "not at all".
  - Whether a posting-text target file exists is [U].
- **Rule 3 and a scan.** A prep-time scan is not a training process, so it would not breach the
  letter of rule 3. It would still need its own amendment with a counts-only output.
- **Caveat beside every number.** "Floor not scanned against val/test" is printed beside every
  number of an arm that trains on the floor.
- **Config file.** Committed as `data/synth/career-floor-j4-2026-11-14.json` (kind, seed
  20261111, min_per_cell 200, bounds, format), with its sha256 in the ledger row.

**Ruling:** new floor entry, all rows train, no scan, config committed and pinned.

## 3. Output and binary

- **Format: `qd-job-floor.v1`.** `rows.jsonl` plus a counts-only `report.json`. A row carries
  family, slot, class index, template, r, context and context_sha256.
- **Reader: `posting-features --split train --source synthetic`.** It:
  - takes the context verbatim, with no `render`;
  - refuses any context over 24,576 bytes;
  - tokenizes and cuts through the same code as real rows;
  - writes `j4.source` "synthetic" and a truthful render string;
  - refuses a `report.json` whose sha differs from the ledger's.
- **Same-binary ruling.** Source identity alone is not enough. B2 is built in the pin layout:
  ojas da2e81e, tessl 31f81446, lockfile and toolchain unchanged. The diff from 8d1a72f9 is
  additive, with `posting_forward.rs`, `plan.rs`, `tower.rs` and the real path byte-identical.
- **The bridge.** B2 re-extracts the cap-rows fixture and the 0.8B val cache, both already
  extracted by cb35302e.
  - If the vectors and the index all hash equal, B2 inherits cb35302e's supplement and
    cap-parity evidence, and the existing 0.8B real caches stand.
  - On any difference, B2 is a new binary: the supplement and cap parity are re-run on it, and
    every 0.8B cache is re-extracted with it. No mixed caches.
  - Whether the Metal forward is bit-reproducible is [U]; if it is not, the second branch is the
    cost.
  - The bridge compares B2 with cb35302e, not with the oracle, so it does not wait on the
    in-flight row's verdict.
- **2B.** All 2B extraction uses B2, including its cap-parity row. That changes the binary
  amendment_2026_11_14_j4_cap_parity names, so the new amendment says so.
- **Test (required).** A headered floor row through 8d1a72f9's path yields kept text that differs
  from the context; through the new path the kept-text sha equals context_sha256. The tests also
  cover refusing a floor directory on the pool path, and the reverse.

**Ruling:** new format and reader, B2 bridged by hash equality or fully re-qualified, test
required.

## 4. Truncation

- **Byte cuts: 0 by construction.** `emit` refuses a cut draft (synth_career.rs:1305), and the
  reader asserts it.
- **Length counts first.** A tokenizer-only pass, with no forward, writes per-slot counts to the
  floor's ledger row: max tokens, rows over 3,984 and rows over 4,096.
- **No length-based membership.** Rows are never dropped or regenerated for length. One pool
  serves both bases, and 2B's longest_selected does not exist yet.
- **Gate (a) on floor arms.** If any floor row is token-cut, or over a base's longest_selected,
  no arm that reads the floor at that base is fit until that base's cap-parity row passes. That
  covers c, c_prime, c_double_prime, c_synth and the matched control. No arm is fit on a subset,
  because "c_synth trains on exactly this pool". On cap-parity fail, those arms stay blocked
  pending an amendment.

**Ruling:** counts first, whole pool or wait.

## 5. Amendment

Owed: each item above decides which rows exist or which binary makes features.
`amendment_2026_11_14_j4_synthetic_floor` is committed alone before any floor row is built. Its
fields:
- scope (record only; the 200 and the seed unchanged) and read_before_writing;
- generator (entry, code commit, config path and sha256);
- stopping_rule (R\*, bounds, the R\*−1 record) and distinct;
- cross_class_collision (refuse), unreachable_cell (fail closed) and overshoot (recorded);
- split (all train; no template split, shuffle or probe);
- decontamination (not_run, with the caveat text);
- format (`qd-job-floor.v1`) and reader;
- binary_bridge (both branches; the a14 2B binary change);
- length_counts and gate_a_on_floor_arms;
- ledger_row (kind, total, per-cell counts, header share per slot, rows sha256, config sha256,
  generator commit);
- tests and order.

**Ruling:** amendment first, then code, then the build.

## Review of the floor amendment draft (2026-11-14, later)

Fable reviewed the draft of `amendment_2026_11_14_j4_synthetic_floor` read-only at 98fb87a1. The verdict was not "approve as is": seven text changes, all applied before the amendment was committed alone (fef32a6c).

1. **Slot names.** "the four jd_* slots" became the four slot names: role_fit, sponsorship, work_mode, seniority. No jd_* slot exists (posting.rs:26, synth_career.rs:68-71). [V]
2. **Bridge equality.** Defined as sha256 equality of eleven files across the two caches: vec.f32, rows.jsonl, index.jsonl, layout.json and report.json for each, plus the cap-rows supplement/inputs.jsonl. layout.json and report.json are included because they carry no time, path or binary name (posting.rs:215-222, posting_features.rs:388-423). [V]
3. **Order.** Step 4 is tokenizer-only. On the unequal branch, re-qualification precedes step 6, and the bridge outputs are never read by a head.
4. **Config.** The entry refuses unknown config keys and builds the generator Config from seed and R only. generate reads only seed and rows_per_template. [V]
5. **Head trainer.** A new `head_trainer_refusals` field. Binary identity is read from ledger rows, never from layout.json, because a binary field on the real path would break the bridge.
6. **Ledger.** The ledger_row field names the bridge kind (job-model-j4-binary-bridge-0.8b). Every features ledger row must name its binary sha256.
7. **two_b.** Rescoped to replace, for 2B only, the cap-parity binary and its "same binary" wording.

Accepted additions: "the failure is ledgered" and rows.jsonl in the bridge. Still open: whether the Metal forward is bit-reproducible is [U], so budget for the unequal branch. Neither ruling could cite the code graph (GAP-DEVMAP-MCP-BINARY-REPLACED-J4-RULINGS-2026-11-14).
