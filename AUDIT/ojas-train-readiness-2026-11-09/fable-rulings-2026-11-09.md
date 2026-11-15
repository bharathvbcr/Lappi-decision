# Fable rulings, 2026-11-09: the manifest door and the registered smoke

The owner wrote "Ask Fable and build anything that's needed, build in Rust only." This lane asked Fable two
questions. Fable answered read-only (Read, rg, git, shasum; DevMap had no store in this worktree, so caller counts
are rg). What follows is the rulings as given. The notes marked *Lane* are this lane's checks and what it built.

## Ruling 1: the Python trainers take the Rust door's policy

**Ruling.** `tools/real_ft_run.py` refuses a `not_run` train snapshot by default and admits it only with
`--allow-not-run-snapshot`, with the reason in the row. A `ran, passed=false` snapshot is refused with no override.
This is the policy `qd_train.data_access.open_training_data` and Rust's `open_training_manifest` already state.
Labelling a row after the fact was the weaker signal.

**Correction to the question.** `real_ft_run` already read the manifest's status (`corpus_facts`). It bound the
manifest's `data_snapshot_hash` to the shard header, and on `not_run` it labelled the row quick. So the two doors
differed in policy, not in whether they looked. A second hole: `ran, passed=false` was admitted.

**Seam.** `read_train_manifest` / `corpus_facts`, not Python `ShardReader`. That reader has 21 production
constructions, most on val, replay, slice and perf sets with no train manifest beside them. No Rust work: Rust is
already the stricter side.

**Existing rows.** About 40 rows in 7 ledger files (2026-09-29 to 10-01) carry the "data snapshot is NotRun" quick
reason. They stand as written: they are already quick.

**Wrong if:** after the change, a train row exists whose manifest is `not_run` and whose run did not pass the
flag, or a `passed=false` snapshot still opens.

*Lane, built:*

* `corpus_facts` calls a new `check_snapshot_admitted` (refuses `not_run` without the flag; refuses `ran,
  passed=false` always), and `real_ft_run` gains `--allow-not-run-snapshot`.
* The policy is applied where the status is parsed. Fable named routing the read through `open_training_data`
  itself. That would also re-derive the manifest hash, which the fake manifests of five test files
  (`data_snapshot_hash = "d" * 64`) cannot pass, so the full re-derivation is not wired here. The binding to the
  shard header's `data_snapshot_hash` was already in `corpus_facts`.
* Tests: the old test `test_a_not_run_snapshot_is_carried_with_its_reason` encoded the admit-and-label policy. It
  is now `..._refused_unless_asked_for_and_then_carried_with_its_reason`, plus a new `ran, passed=false` test. Both
  fail on the old code.
* Four tests in these files failed at HEAD before this change. Their fake readers lack `checks`, which
  `cf89eb26` (X6 round 2) made every ft-row writer read. The fixtures now carry `checks={}`.
* Result: 94 passed, 3 skipped over `test_real_ft_{campaign,general_record,manifest_binding,heldout_readers}` and
  `test_v6_trainer_rules`.
* `tools/lora_reference_run.py` already complied (ce858796), and `qd-train-metal` keeps refusing the hatch.

## Ruling 2: rebuild the registered set to a `ran` snapshot ((b)); (a) refused; (c) the fallback

**(a) refused.** Allowing the not_run hatch and reconstructing the manifest is refused.

* The manifest is a pipeline output over every row's provenance plus the dedupe and split reports. The shards do
  not carry it.
* A reconstructed manifest is one no tool produced, and a Rust reconstructor would be a second manifest writer.
* Both doors need the file anyway.

**(b) chosen.** The verified premises:

* `data_snapshot_hash` excludes the status.
* `max_candidate_pairs` is outside the config fingerprint.
* The composed-file check (`python/qd_data/split.py` `_crossing_near_duplicates`) drops no row: it returns `Ran`
  or `NotRun`.
* The registered shards' `code_fingerprint` matches qd_data at commit `c172ab7e`.

So a rebuild from identical inputs, at `c172ab7e`'s qd_data, whose composed-file search completes with no
offender, gives the same entries. That means `data_snapshot_hash` 1d33e7da with status `ran`, and shard_hash
94bef49a. The Rust door then admits the existing shards against that manifest, and amendment 6 only records the
manifest's recovery.

If the completed search finds an offender, the snapshot is `ran, passed=false`, no door admits it, and the
registered set is dead by its own rule. That forces (c): amendment 6 with new hashes, which needs the owner.

**Inputs.**

* On disk: commitpackft corpus, pool and split map; the four commitpackft language downloads; defect-noul-v3c;
  own-prose; pool-v6-decisions-v1 (examples sha 25a88f6e); and the targets.
* `~/qd-campaign/v5-data-2026-10-02/data/pool/commitpackft-composed-v2/examples.jsonl` (sha 6cad5948, equal to
  the row's).
* Missing: `fetch-record-2026-09-29.json` (sha a0841f0d). The four HF datasets are cached and the chain ran
  `HF_HUB_OFFLINE=1`, so it can be re-derived. Its own sha feeds only the ledger, not the shard hash. [I] The rows
  are identical if the cached snapshots are the ones read in October.

**Build (Rust).** The bound was hit in the pure-Python path: `_crossing_near_duplicates` calls
`qd_data.minhash.candidate_pairs` and Python `exact_jaccard`, not the native `qd-prep minhash/lsh` seam the main
dedupe uses.

* Add a `qd-prep confirm` stage (`crates/qd-prep/src/confirm.rs`, through `lsh.rs` and `wire.rs`). It reads packed
  shingle sets, banded signatures, a per-unit split label and a composed flag, and outputs only the
  Jaccard >= threshold pairs that cross a repo split with a composed end.
* Python never holds the candidate set, so the bound becomes a Rust-side cap, reported as a measured figure.
* A parity test against Python `exact_jaccard` as the oracle, and a committed benchmark.
* Python edits only: `split.py` routes to it, and a tools/ pipeline flag sets `max_candidate_pairs` through
  `dataclasses.replace`. `config.py` is never edited, because it is fingerprinted.

**Owner.** The decision is Fable's. The cost is one more `mac_heavy` job. Amendment 6 needs the owner only if the
hash moves.

**Wrong if:** identical inputs give a different `data_snapshot_hash`; offenders > 0; or the confirm stage exceeds
its Rust cap.

*Lane, checked and built:*

* **Two premises corrected.**
  * The banding in the composed-file search was not pure Python. `native_minhash` already patches `split`'s
    `MinHasher`, `shingle` and `candidate_pairs` with `qd-prep`. The 12.5 M bound was hit because the whole
    candidate set came back to Python as a set of string tuples. So no new `confirm` stage: the existing `qd-prep
    lsh` gained a `QDPLSIN3` request. It runs the same walk, counts every candidate and returns only the pairs that
    cross a split with a touched end. Python never holds the set, so the bound (`--max-candidate-pairs`, at most
    2^28) applies on the Rust side. The exact Jaccard of the few crossing pairs stays the module's
    `exact_jaccard`. Commit `47f1f118`: three Rust unit tests and a Python parity test against the reference
    crossing rule.
  * The general fetch record is not missing. `~/.cache/qd-decision/general/fetch-record-2026-09-29.json` is on
    disk at sha256 a0841f0d, the record W2-d's `chain.sh` read. Nothing is re-derived.
* **The tree.** "Current tools/crates with `c172ab7e`'s qd_data" does not import. The current
  `qd_train.artifacts` imports `KNOWN_FINGERPRINT_VERSIONS` and `uncovered_modules`, which `c172ab7e`'s
  `qd_data.fingerprint` lacks. The shard writer is also in `qd_train`. So the rebuild runs all of `c172ab7e` plus
  the seam: branch `rebuild/v6-1d33e7da-ran-1109b`, commits `3bac3a3a` and `0785916c`. qd_data and qd_train are
  `c172ab7e`'s bytes (`git diff c172ab7e -- python/qd_data python/qd_train` is empty). The seam is adapted to that
  tree's `native_minhash`.
* **The command.** W2-d's `build/w2d-scratch-logs/chain.sh` stage 4, with three changes:
  * plus `--max-candidate-pairs 268435456`;
  * the exclusions file is `AUDIT/l3-containment-scan-2026-10-21/scan-outputs/exclusions.txt` (sha256
    37b84644, the pinned header's), so the scan stage is not re-run;
  * a new out dir, `build/v6-rebuild-ran-2026-11-09`, and a new ledger file.
* **The check.** Each manifest at its pinned header's `data_snapshot_hash` (train 1d33e7da, val 3743996d), with
  status `ran, passed`. Every shard file
  byte-identical to `build/shards-v6-lora2b-6bf4abfc/{train,val}`, `header.json` compared without its
  `created_at`.

*Lane, the result (2026-11-10): `passed=false`, from 68 offenders, none of which is trained on. Needs a ruling.*

* The rebuild ran under mac_heavy, 12:29Z to 12:51Z, at rebuild branch `b6c56ab9`, with every input sha matching.
* It reproduced both snapshot hashes exactly (train 1d33e7da, val 3743996d). The composed-file search completed:
  * 14,209,398 candidates. That is above October's 12.5M bound, so the bound was the October cause.
  * 2 crossing searches, none handed to the reference, every canary equal.
* `composed_file_near_duplicate_disjoint` found **68 offending pairs** by exact Jaccard, so the snapshot is
  `ran, passed=false` and `write_shards` refused it. Every other split check passed.
* A diagnostic run listed all 68 (`rebuild/offenders-2026-11-10.json`). Each pair is a composed **train** row
  against one of 3 val rows. All 68 composed rows are on the L3 exclusion list (37b84644), which the pipeline
  applies after split.
* None of the 68 is in the registered train shards. Their sequence index lists 525,274 sequences from 453,987
  distinct rows (17,657 composed rows), and none of the 68. (This said "453,987 sequences" until ruling 4 caught
  it.)
* So the failure comes from the order of check and exclusion, not a leak into the trained data.
* Your second "wrong if" (offenders > 0) happened literally; the first and third did not. Whether it forces (c)
  given that every offender is excluded is the open question. The choices are (c) new hashes, re-evaluating the
  check after the exclusion, or admitting the set on this record.
* Evidence: `rebuild/verdict-2026-11-10.md`; the gap's latest 2026-11-10 record.

## Ruling 3 (2026-11-10): the parity set is not a training mixture, so R1 does not bind it

Asked after the parity build (ruling (d)) produced a train manifest `ran, passed=true` (data_snapshot_hash 23bca908..., 203,022 train / 5,937 val rows) and then stopped: "v6 data rules: defect_token_share not_run ... Refusing to write a shard set (Fable R1)".

**Ruling.** R1 (code.defect_class >= 55.8% of train tokens) is the dilution bound on the v6 *training mixture*, not a data rule. `DataConfig.with_rules(v6=True)` carries no defect-share key. The parity set is built under v6's data rules and trains nothing that is kept. So the refusal is a category error.

* Mechanism: a narrow, header-pinned *purpose mark*, not a third rule set. `DataConfig`, the fingerprint, the manifest and `data_snapshot_hash` stay v6's.
* Rejected: `--legacy-v5-data-rules`. It is reproduction-only, it changes the rows, and the doors would admit the result silently.
* Rejected: adding a defect corpus. It recreates a v6-shaped mixture, and composed-v2 carries the 68 offenders.
* Rejected: reusing `report_only`. It is val-only by both headers' rules.

**What to build.**

1. Pipeline: `--purpose parity` (default `train`, today's behaviour).
   * It refuses every input but `--decisions-pool`: `--defect-class`, `--general-record`, repo history, replay, report-only slices and `--legacy-v5-data-rules`.
   * R2 still runs. `defect_token_share` is recorded `not_run` with the purpose as its reason, and the R1 raise is skipped only for `parity`.
   * The header gets `purpose: "parity"`, and `recipe["purpose"]` keeps its `recipe_hash` apart from any train build's.
2. `ShardHeader` (Python and Rust): `purpose: str = ""`.
   * It is hash-covered only when non-empty, as a tagged part (the `report_only` contract), so old headers hash unchanged.
   * `from_json` refuses a non-string. `shard_header_parity.rs` gets a parity header.
3. Doors (Rust `ShardOpen`/`shard_trainable`; Python `assert_shard_trainable`/`ShardReader`): `admit_purpose`, default none.
   * A purpose-marked header is refused unless `admit_purpose` equals it.
   * An unmarked header is refused when `admit_purpose` is set.
4. Trainers: `qd-train-metal --purpose parity` and `lora_reference_run.py --purpose parity`.
   * Each is recorded in the row's recipe.
   * The torch leg refuses a purpose with the campaign prereg. `real_ft_run.py` passes nothing, so it refuses the set.
5. Tests that fail on the pre-fix code.

**Admission condition.** The `--purpose parity` rerun on identical inputs must reproduce `data_snapshot_hash 23bca908...`. If it moves, the flag changed the data and the ruling is void.

**Prereg.** Amendment 1 to `parity-preregistered.json` records the 12:52Z outcome and supersedes the file before any step 0. A new `parity-preregistered-v2.json`, committed before step 0, restates the plan with the purpose mark, the R1 reasoning, both legs' opt-in and the span-sequence count. If that count is 0, it must say the span head's loss term is unexercised.

**Gap to record (owner's).** The torch leg's `check_data_rules` checks the caller's config, not the shard manifest's fingerprint, and Rust `DataConfig` has no notion of a rule set.

**Wrong if:**

* a ruling makes the 55.8% floor bind every v6 shard set whatever its use;
* a trainer reaches train shards without `assert_shard_trainable`;
* the rerun's snapshot hash moves;
* the set has 0 span sequences and the lane still calls the span head covered.

## Ruling 4 (2026-11-10): offenders that the same build excludes before writing

**Ruling.** Offenders > 0 does not force (c) on this fact pattern, but it does not admit the set either.

* The 68 are real near-duplicates in the *pre-exclusion* population. None can exist in what the manifest and shards hold, because every offender's composed end is a train row the registered recipe itself excluded before writing.
* The failure is a pipeline defect: the manifest's `split` status is computed over rows the manifest does not contain.
* Ranking: (b') at the exclusions seam > (c) > (b') in `split.py` > (a').

**Each option.**

* **(a') refused.** No door admits `ran, passed=false`, deliberately. The snapshot `status` is outside the hashed body and no door compares it, so a hand-edited `passed: true` would pass both doors undetected. That is a gap of the owner's.
* **(c) via `--drop-before-dedupe` collides with the pinned L3 list.** `apply_exclusions` refuses a key that names no train row. So (c) also means a new exclusions list, a new header `exclusions_sha256` and a full re-tokenisation: it treats a status-ordering defect as a data problem.
* **(b') in `split.py` strands the registered set.** `split.py` is in both fingerprint lists, so the registered header (`code_fingerprint_version` 2, c172ab7e's bytes) would read as drifted at both doors.
* **(b') at the exclusions seam keeps every pin.** `qd_train/exclusions.py` is in neither list, and `data_snapshot_hash` does not cover status.

**Rule 2 applies: the owner rules; the lane does not self-apply.** The fix corrects a gate's population after the result is known. If the owner approves:

1. After `apply_exclusions` and the contrast rows (exactly the rows `build_manifests` receives), re-derive *every* split post-condition.
   * Not only the composed check, and not only the checks that failed.
   * Cleanest: run `split` again on the reduced kept set, with a guard that no surviving row moves and that only train shrank.
2. Run it inside the native seam with `--max-candidate-pairs 268435456`.
3. Put it in `qd_train` (the exclusions seam) or `tools/`, never `qd_data`.
4. Tests that fail on the pre-fix code:
   * an excluded offender gives `ran, passed`;
   * a non-excluded offender still gives `passed=false`;
   * a contrast-row offender gives `passed=false`;
   * the guard refuses a moved row.
5. Rerun on identical inputs. Pre-stated admission conditions:
   * train 1d33e7da and val 3743996d, `ran, passed`;
   * every shard file byte-identical to `build/shards-v6-lora2b-6bf4abfc` (header without `created_at`);
   * all 68 row ids absent from the registered index, and all 68 identity keys in exclusions 37b84644.
6. Amendment 6 records the recovery (no new hashes), the fix commit, the 68, defect (i), the owner's choice on (ii) and the `status`-unprotected gap.

If any admission condition fails, (c) with new hashes, as ruling 2 said.

**Two defects, two owners.**

* (i) The manifest's split status describes a population it does not hold. It is the pipeline/data lane's, for every future build with an exclusion list.
* (ii) Plan item 5 (`HANDOFF/data-clean-v6-plan-2026-10-06.md:62`) says a composed train row holding a val file's near-duplicate "is excluded". The code refuses the build and drops nothing. The campaign owner chooses which to keep.

**Wrong if:**

* the post-exclusion, post-contrast re-derivation finds any offender (the live risk: a contrast mutant's file block);
* the rerun's snapshot or any shard byte differs;
* any of the 68 row ids is in the registered index, or any key is missing from the list;
* a ruling says a crossing pair must fail the build regardless of exclusion.

*Lane:*

* All 68 row ids are absent from the registered index, and all 68 identity keys are in exclusions 37b84644. Both were checked by set operations over the full 68 in `offenders_diag.py`, not a sample [V].
* Correction: the index holds 525,274 sequences from 453,987 rows. The lane's earlier "453,987 sequences" is fixed above.
* The lane had not built the fix: it awaited the owner.

**Owner's decision (2026-11-10, in this lane's session):** "Approve fix + rerun", the answer to "Approve the
post-exclusion re-check fix and rerun for the registered v6 set?". Built as ruling 4 specifies:

* `tools/real_tokenizer_pipeline.py` `rederive_split_after_exclusions` re-runs `split` over exactly the rows
  `build_manifests` receives, in the native seam under the build's `--max-candidate-pairs`.
  * It refuses a row that would move split, and any change to val or held-out.
  * It keeps post's rows byte for byte, and returns the report itself when nothing was applied.
  * The pre-exclusion status stays on the ledger row (`split_rederived_after_exclusions`).
* It is in `tools/`, not `qd_data` or `qd_train/exclusions.py`, so no fingerprint or containment closure moves.
* Tests: `python/tests/test_split_rederived_after_exclusions.py`.
  * Ruling 4's four cases: an excluded offender gives ran/passed; an offender that stayed, and one a contrast
    row brings in, still fail; a moved row is refused. Two more: a val change is refused, and nothing
    applied is the identity.
  * Against the pre-fix pipeline, 6 of 7 fail. The seventh is the fixture's own characterization, which
    passes by design.
* Commits: rebuild branch `rebuild/v6-1d33e7da-ran-1109b` a6ce5f95, the tree the rerun builds from; and this
  lane's branch, the same change.
* The rerun is `rebuild_chain.sh` at a6ce5f95 into `build/v6-rebuild-ran-2026-11-10`, under the admission
  conditions above.
