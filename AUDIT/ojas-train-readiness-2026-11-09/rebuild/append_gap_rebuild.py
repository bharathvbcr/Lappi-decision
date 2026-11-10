"""Record the v6 rebuild's verdict (Fable's ruling 2) on the registered-manifest gap, through
qd_train.gaps.append_gap: one O_APPEND + fsync line, validated first, never a read-modify-write.
Skipped if the current record already carries this answer.

The first 2026-11-10 record said the set was dead by its own rule. That was written before the
offender diagnostic showed every offender is excluded before training. This answer replaces it as
the current record; the earlier line stays, as the ledger is append-only.

Run from the repo root:
    PYTHONPATH=python /Users/bharath/.venvs/ml/bin/python \
        AUDIT/ojas-train-readiness-2026-11-09/rebuild/append_gap_rebuild.py
"""

from qd_train.gaps import append_gap, current_records

GID = "GAP-V6-TRAIN-MANIFEST-1D33E7DA-MISSING-2026-11-09"
QUESTION = (
    "Is the train manifest that produced the registered LoRA-2B v6 shards (data_snapshot_hash "
    "1d33e7da..., shard_hash 94bef49a...) on disk, and would the Rust shard door admit those "
    "shards with it?"
)
ANSWER = (
    "[V] Rebuilt (Fable's ruling 2), but as the doors stand it does not admit them. The rebuild "
    "used c172ab7e plus qd-prep's crossing request (rebuild branch b6c56ab9) and identical inputs "
    "(fetch record a0841f0d, exclusions 37b84644, pool 25a88f6e, composed-v2 6cad5948), run "
    "2026-11-10 under mac_heavy. It reproduced both snapshot hashes exactly (train 1d33e7da, val "
    "3743996d), and the composed-file search completed: 14,209,398 candidates, above October's "
    "12.5M bound, which confirms that bound as the cause of the not_run. "
    "composed_file_near_duplicate_disjoint found 68 offenders (exact Jaccard >= 0.8), so the "
    "snapshot is 'ran, passed=false' and write_shards refused it. Every other split check passed. "
    "BUT every one of the 68 pairs is a composed train row against one of 3 val rows, and all 68 "
    "composed rows are on the L3 exclusion list, which the pipeline applies after split. None is "
    "in the registered train shards (sequence_index: 453,987 sequences, 17,657 composed, none of "
    "the 68). So the failure comes from the order of check and exclusion, not a leak into trained "
    "data. Ruling 2's 'offenders > 0 forces (c)' predates this. The choice between (c) new "
    "hashes, re-evaluating the check after the exclusion, and admitting the set on this record is "
    "Fable's or the owner's. Evidence: "
    "AUDIT/ojas-train-readiness-2026-11-09/rebuild/{verdict-2026-11-10.md, "
    "offenders-2026-11-10.json, compare-2026-11-10.json}."
)


def main() -> None:
    now = current_records().get(GID)
    if now is not None and now.get("answer") == ANSWER:
        print(f"skip {GID}: already recorded")
        return
    append_gap(
        {
            "id": GID,
            "opened": "2026-11-09",
            "lane": "ojas-train-readiness-2026-11-09",
            "owner": "Fable / owner (ruling on a passed=false caused only by excluded rows)",
            "status": "open",
            "tool": (
                "tools/mac_heavy.sh v6-rebuild-ran-1109 (rebuild_chain.sh) and "
                "v6-offenders-diag-1110 (offenders_diag.py); python json reads of the rebuilt "
                "manifests, the L3 exclusions and the registered train sequence_index.json"
            ),
            "question": QUESTION,
            "answer": ANSWER,
        }
    )
    print(f"appended {GID} (open)")


if __name__ == "__main__":
    main()
