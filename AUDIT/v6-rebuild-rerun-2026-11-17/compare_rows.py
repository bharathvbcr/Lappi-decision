"""Compare the rerun's completed build row with the registered build row 6bf4abfc.

Read-only. Prints, for every metric the two rows share, whether the detail text and the passed flag
are equal, then lists the differences. Also searches both rows for the registered shard hashes.
"""
import json
import sys

new_path, old_path = sys.argv[1], sys.argv[2]
new = [json.loads(line) for line in open(new_path)][1]
old_rows = [json.loads(line) for line in open(old_path)]
old = next((r for r in old_rows if r.get("row_id", "").startswith("6bf4abfc")), None)
if old is None:
    print("registered row 6bf4abfc NOT FOUND in", old_path, "rows:", [r.get("row_id", "")[:8] for r in old_rows])
    sys.exit(1)

print("new row:", new["row_id"][:8], "code", new["code_commit"], "quick", new["quick"], "kind", new["run_kind"])
print("old row:", old["row_id"][:8], "code", old["code_commit"], "quick", old["quick"], "kind", old["run_kind"])
for needle in ("94bef49a", "58bd753f"):
    print(f"  {needle}: in new row = {needle in json.dumps(new)}, in old row = {needle in json.dumps(old)}")

nm, om = new["metrics"], old["metrics"]
same, differ, only_new, only_old = [], [], [], []
for k in sorted(set(nm) | set(om)):
    if k not in om:
        only_new.append(k)
    elif k not in nm:
        only_old.append(k)
    else:
        a, b = nm[k], om[k]
        da = a.get("detail") if isinstance(a, dict) else a
        db = b.get("detail") if isinstance(b, dict) else b
        pa = a.get("passed") if isinstance(a, dict) else None
        pb = b.get("passed") if isinstance(b, dict) else None
        (same if (da == db and pa == pb) else differ).append((k, pa, pb, str(da)[:130], str(db)[:130]))
print(f"\nmetrics: {len(same)} identical (detail and passed), {len(differ)} differ, "
      f"{len(only_new)} only in new, {len(only_old)} only in old")
for k, pa, pb, da, db in differ[:12]:
    print(f"DIFFER {k[:60]} | passed new={pa} old={pb}\n   new: {da}\n   old: {db}")
print("only in new:", only_new[:8])
print("only in old:", only_old[:8])
for k in ("shard_sequences", "shard_slots_written", "val_shard_slots_written", "span_sequences_written"):
    for tag, m in (("new", nm), ("old", om)):
        v = m.get(k)
        if isinstance(v, dict):
            print(f"{k} [{tag}] passed={v.get('passed')} :: {str(v.get('detail'))[:150]}")
