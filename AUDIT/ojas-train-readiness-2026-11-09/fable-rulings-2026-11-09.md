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
