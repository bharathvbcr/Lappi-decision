"""Add --max-candidate-pairs to tools/real_tokenizer_pipeline.py (after edit_seam.py)."""

import sys
from pathlib import Path

p = Path(sys.argv[1]) / "tools/real_tokenizer_pipeline.py"
s = p.read_text(encoding="utf-8")


def sub(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


sub(
    "    v6_data_rules: bool = True,\n) -> Measured:",
    "    v6_data_rules: bool = True,\n    max_candidate_pairs: int | None = None,\n) -> Measured:",
)
sub(
    "    config = data_rules(\n"
    "        DataConfig() if decisions_pool is None else pool_data_config(), v6=v6_data_rules\n"
    "    )\n",
    "    config = data_rules(\n"
    "        DataConfig() if decisions_pool is None else pool_data_config(), v6=v6_data_rules\n"
    "    )\n"
    "    if max_candidate_pairs is not None:\n"
    "        # Outside the config fingerprint (qd_data.config), so the manifests' config_fingerprint\n"
    "        # and data_snapshot_hash do not move with it; it decides only whether a near-duplicate\n"
    "        # search completes. Fable's ruling 2 (2026-11-09) pairs it with the native crossing\n"
    "        # seam, which never returns the candidate set to Python.\n"
    "        if not 0 <= max_candidate_pairs <= MAX_CANDIDATE_PAIRS_FLAG:\n"
    "            raise SystemExit(\n"
    "                f\"--max-candidate-pairs {max_candidate_pairs}: 0 to {MAX_CANDIDATE_PAIRS_FLAG} \"\n"
    "                \"(qd-prep lsh's MAX_PAIRS)\"\n"
    "            )\n"
    "        config = dataclasses.replace(config, max_candidate_pairs=max_candidate_pairs)\n",
)
sub(
    '_LSH_REQUEST_MAGIC_V3: Final[bytes] = b"QDPLSIN3"\n',
    '_LSH_REQUEST_MAGIC_V3: Final[bytes] = b"QDPLSIN3"\n'
    "#: The largest --max-candidate-pairs: qd-prep lsh's MAX_PAIRS (crates/qd-prep/src/lsh.rs).\n"
    "MAX_CANDIDATE_PAIRS_FLAG: Final[int] = 1 << 28\n",
)
sub(
    '        "v6_data_rules": not args.legacy_v5_data_rules,\n    }\n',
    '        "v6_data_rules": not args.legacy_v5_data_rules,\n'
    '        "max_candidate_pairs": args.max_candidate_pairs,\n    }\n',
)
sub(
    "    if args.replay_shards:\n        recipe[\"replay_shards\"] = True\n",
    "    if args.max_candidate_pairs is not None:\n"
    "        # Only when used: whether a near-duplicate search completed depends on it.\n"
    "        recipe[\"max_candidate_pairs\"] = args.max_candidate_pairs\n"
    "    if args.replay_shards:\n        recipe[\"replay_shards\"] = True\n",
)
sub(
    "    parser.add_argument(\n        \"--wall-clock-cap-s\",",
    "    parser.add_argument(\n"
    "        \"--max-candidate-pairs\", type=int, default=None,\n"
    "        help=(\n"
    "            \"the near-duplicate searches' candidate-pair bound, in place of the config's \"\n"
    "            \"(outside the config fingerprint, so no hash moves). With the native seam the \"\n"
    "            \"cross-split searches return only crossing pairs to Python (qd-prep lsh QDPLSIN3), \"\n"
    "            \"so the bound is the Rust walk's; at most 2^28\"\n"
    "        ),\n"
    "    )\n"
    "    parser.add_argument(\n        \"--wall-clock-cap-s\",",
)
p.write_text(s, encoding="utf-8")
print("ok")
