"""Compare a rebuild's output with the pinned v6 set (Fable ruling 2's "wrong if" checks).

    python -I rebuild_compare.py <rebuild out dir> <pinned shards dir>

Prints one JSON verdict. Wrong if: a manifest's data_snapshot_hash is not the pinned header's
(train 1d33e7da..., val read from the pinned val header), its status is not ran/passed, or any
shard file differs byte for byte from the pinned set.
"""

import filecmp
import hashlib
import json
import sys
from pathlib import Path

WANT_SNAPSHOT = {
    split: json.loads(
        (Path(sys.argv[2]) / split / "header.json").read_text(encoding="utf-8")
    )["data_snapshot_hash"]
    for split in ("train", "val")
}
assert WANT_SNAPSHOT["train"].startswith("1d33e7da"), WANT_SNAPSHOT
WANT_SHARD = {
    "train": "94bef49aa2c13ed675d64d1d93b75ce201c2b47932596908e927c7172e01a0ac",
    "val": "58bd753fc93391f191f9f7ff2bf8a5ea3d1e990f83c33752c7399a951a62435b",
}

out, pinned = Path(sys.argv[1]), Path(sys.argv[2])
verdict: dict = {"out": str(out), "pinned": str(pinned)}
ok = True
for split in ("train", "val"):
    manifest = out / "data" / "pool" / f"{split}.json"
    m = json.loads(manifest.read_text(encoding="utf-8"))
    raw = manifest.read_bytes()
    entry = {
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "data_snapshot_hash": m["data_snapshot_hash"],
        "status": m["status"],
        "n_rows": m["n_rows"],
    }
    entry["want_data_snapshot_hash"] = WANT_SNAPSHOT[split]
    if m["data_snapshot_hash"] != WANT_SNAPSHOT[split]:
        ok = False
        entry["snapshot_mismatch"] = True
    state = m["status"].get("state")
    if state != "ran" or m["status"].get("passed") is not True:
        ok = False
        entry["status_not_ran_passed"] = True
    entry["split_report_status"] = m.get("split_report", {}).get("status")
    header_path = out / "shards" / split / "header.json"
    if not header_path.is_file():
        # The shard door refuses a snapshot that is not 'ran, passed' before writing anything,
        # so a failing snapshot has no shards: that is a verdict, not a crash.
        ok = False
        entry["shards_written"] = False
        entry["shard_hash"] = None
        verdict[split] = entry
        continue
    entry["shards_written"] = True
    header = json.loads(header_path.read_text(encoding="utf-8"))
    entry["shard_hash"] = header["shard_hash"]
    if header["shard_hash"] != WANT_SHARD[split]:
        ok = False
        entry["shard_hash_mismatch"] = True
    a, b = out / "shards" / split, pinned / split
    names = sorted({p.name for p in a.iterdir()} | {p.name for p in b.iterdir()})
    differ, only = [], []
    for name in names:
        pa, pb = a / name, b / name
        if not (pa.is_file() and pb.is_file()):
            only.append(name)
        elif name == "header.json":
            # Its created_at is the write time; every other field must be equal.
            ha = json.loads(pa.read_text(encoding="utf-8"))
            hb = json.loads(pb.read_text(encoding="utf-8"))
            ha.pop("created_at", None)
            hb.pop("created_at", None)
            if ha != hb:
                differ.append(name)
        elif not filecmp.cmp(pa, pb, shallow=False):
            differ.append(name)
    entry["files_compared"] = len(names)
    entry["files_differ"] = differ
    entry["files_on_one_side"] = only
    if differ or only:
        ok = False
    verdict[split] = entry
verdict["identical_and_ran"] = ok
print(json.dumps(verdict, indent=2))
sys.exit(0 if ok else 1)
