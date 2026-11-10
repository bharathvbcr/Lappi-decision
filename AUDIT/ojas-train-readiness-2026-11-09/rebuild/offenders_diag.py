"""Throwaway diagnostic: every offender of the composed-file near-duplicate check, with both rows'
identity keys and whether the L3 exclusion list (applied after split) removes each.

Runs the rebuild tree's pipeline with the rebuild's stage-4 arguments (no --ledger), wraps
qd_data.split._composed_file_near_duplicates to capture the offenders from the crossing search
that is installed at call time, writes them as JSON, and stops right after (SystemExit 0).

    python offenders_diag.py <rebuild tree> <out json> <exclusions.txt> -- <pipeline args...>
"""

import json
import sys
from pathlib import Path

tree, out_json, excl_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
assert sys.argv[4] == "--"
pipeline_args = sys.argv[5:]
sys.path.insert(0, str(tree / "python"))
sys.path.insert(0, str(tree / "tools"))

import qd_data.split as split  # noqa: E402

excluded = {k for k in excl_path.read_text(encoding="utf-8").split("\n") if k}
original = split._composed_file_near_duplicates


class Captured(SystemExit):
    pass


def wrapped(rows, **kw):
    inner = split._crossing_near_duplicates
    seen: list = []

    def capture(texts, **k):
        r = inner(texts, **k)
        seen.append(r)
        return r

    split._crossing_near_duplicates = capture
    try:
        result = original(rows, **kw)
    finally:
        split._crossing_near_duplicates = inner
    by_id = {r.row_id: r for r in rows}
    found = seen[-1] if seen else None
    record: dict = {"result": result.to_json() if result is not None else None}
    if found is not None:
        cands, crossing, offenders = found
        record["n_candidates"] = len(cands) if hasattr(cands, "__len__") else int(cands)
        record["n_crossing"] = len(crossing)
        out = []
        for a, b, j in offenders:
            ra, rb = a.split("#file")[0], b.split("#file")[0]
            row_a, row_b = by_id[ra], by_id[rb]
            out.append({
                "unit_a": a, "unit_b": b, "jaccard": j,
                "row_a": ra, "row_b": rb,
                "split_a": kw["repo_split_of"][ra], "split_b": kw["repo_split_of"][rb],
                "identity_a": row_a.identity_key, "identity_b": row_b.identity_key,
                "excluded_a": row_a.identity_key in excluded,
                "excluded_b": row_b.identity_key in excluded,
            })
        record["offenders"] = out
        record["n_offenders"] = len(out)
        record["n_offenders_with_an_excluded_end"] = sum(
            o["excluded_a"] or o["excluded_b"] for o in out
        )
        record["n_offenders_neither_end_excluded"] = sum(
            not (o["excluded_a"] or o["excluded_b"]) for o in out
        )
    out_json.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"offenders_diag: wrote {out_json}", file=sys.stderr, flush=True)
    raise Captured(0)


split._composed_file_near_duplicates = wrapped

import real_tokenizer_pipeline as pipeline  # noqa: E402

try:
    rc = pipeline.main(pipeline_args)
except Captured:
    rc = 0
print(f"offenders_diag: pipeline returned {rc}", file=sys.stderr)
sys.exit(0 if out_json.exists() else 1)
