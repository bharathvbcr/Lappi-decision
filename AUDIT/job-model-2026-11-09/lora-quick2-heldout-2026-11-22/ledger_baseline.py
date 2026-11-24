"""Ledger baseline for the quick2 chain (throwaway analysis, not shipped).
qd_train's LedgerRow.verify_chain fails with KeyError 'protocol' on every J-track ledger on main at dc4d7781
(they are Rust append_row rows, not LedgerRow). Exit 0 iff the failing set is exactly the expected six and
every quick2 ledger line parses as JSON with a job-model-lora-quick2-* kind."""
import sys, json, pathlib
root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root / "python"))
from qd_train.ledger import Ledger
EXPECTED = {"cuda-fla-attribution-quick-2026-11-19.jsonl", "job-model-j2-2026-11-11.jsonl",
            "job-model-j3-2026-11-12.jsonl", "job-model-j4-2026-11-13.jsonl",
            "job-model-j5-quick-2026-11-19.jsonl", "job-model-lora-quick2-2026-11-19.jsonl"}
bad, ok = set(), 0
for p in sorted((root / "ledger").glob("*.jsonl")):
    try:
        Ledger(p).verify_chain(); ok += 1
    except KeyError as e:
        if e.args == ("protocol",): bad.add(p.name)
        else: bad.add(p.name + " (other KeyError)")
    except Exception as e:
        bad.add(f"{p.name} ({type(e).__name__})")
print(f"verify_chain: {ok} ledgers pass; failing {sorted(bad)}")
rc = 0
if bad != EXPECTED:
    print(f"MISMATCH: new {sorted(bad - EXPECTED)}, no longer failing {sorted(EXPECTED - bad)}"); rc = 1
q = root / "ledger" / "job-model-lora-quick2-2026-11-19.jsonl"
n = 0
for i, line in enumerate(q.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
        continue
    row = json.loads(line); n += 1
    if not str(row.get("kind", "")).startswith("job-model-lora-quick2-"):
        print(f"quick2 line {i}: kind {row.get('kind')!r}"); rc = 1
print(f"quick2 ledger: {n} lines, all JSON; last kind {row.get('kind') if n else None}")
sys.exit(rc)
