"""The built parity set's facts for parity-preregistered-v2.json, read through the torch leg's
own doors (open_training_data + ShardReader with admit_purpose='parity'), never by hand.

usage: parity_facts.py <lappi worktree> <out dir> <facts.json>
Prints the facts and writes them as JSON. Exits 1 when an admission condition fails.
"""

import hashlib
import json
import sys
from pathlib import Path

wt, out, dest = (Path(a) for a in sys.argv[1:4])
sys.path.insert(0, str(wt / "tools"))
sys.path.insert(0, str(wt / "python"))

from real_ft_run import BATCH_ORDER_SEED, _resolve_batch_tokens, plan_order_digest, plan_seed_for  # noqa: E402
from qd_data.config import DataConfig  # noqa: E402
from qd_train.artifacts import assign_buckets  # noqa: E402
from qd_train.data_access import open_training_data  # noqa: E402
from qd_train.pool_rule import this_host  # noqa: E402
from qd_train.shards import ShardReader  # noqa: E402

EXPECT_SNAPSHOT = "23bca9080a24e37c779e152f4027c9a8702b735d8936dd093d853fa9381a94fe"
BATCH_TOKENS = 4096
STEPS = 60
SEED = 0

config = DataConfig()
manifest = out / "data" / "pool" / "train.json"
data = open_training_data(manifest, run_target=this_host(), config=config, repo_root=out)
reader = ShardReader(out / "shards" / "train", config=config, repo_root=out, admit_purpose="parity")
h = reader.header
lengths = reader.lengths()
widths = [h.buckets[b] for b in assign_buckets(lengths, h.buckets)]
widest = int(max(h.buckets))
batch_tokens, _ = _resolve_batch_tokens(BATCH_TOKENS, widest=widest)
plan_seed = plan_seed_for(BATCH_ORDER_SEED, seed=SEED, config=config)
plan = reader._plan(batch_tokens=batch_tokens, seed=plan_seed, epoch=0)
facts = {
    "train_header": str(out / "shards" / "train" / "header.json"),
    "train_header_sha256": hashlib.sha256((out / "shards" / "train" / "header.json").read_bytes()).hexdigest(),
    "shard_hash": h.shard_hash(),
    "purpose": h.purpose,
    "data_snapshot_hash": h.data_snapshot_hash,
    "manifest_snapshot_hash": data.manifest.snapshot_hash(),
    "manifest_status": data.manifest.status.to_json(),
    "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    "sequences": h.n_sequences,
    "total_tokens": h.total_tokens,
    "padded_tokens": sum(widths),
    "max_width": max(lengths),
    "buckets": list(h.buckets),
    "batch_tokens": batch_tokens,
    "plan_seed": plan_seed,
    "plan_batches_epoch0": len(plan),
    "plan_order_digest": plan_order_digest(reader, batch_tokens=batch_tokens, plan_seed=plan_seed),
}
checks = {
    "snapshot_reproduces_23bca908": h.data_snapshot_hash == EXPECT_SNAPSHOT == data.manifest.snapshot_hash(),
    "manifest_ran_passed": facts["manifest_status"].get("state") == "ran" and facts["manifest_status"].get("passed") is True,
    "purpose_parity": h.purpose == "parity",
    "padded_tokens_at_least_60_batches": facts["padded_tokens"] >= STEPS * batch_tokens,
    "plan_holds_60_batches": len(plan) >= STEPS,
}
facts["admission_checks"] = checks
Path(dest).write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
print(json.dumps(facts, indent=2))
sys.exit(0 if all(checks.values()) else 1)
