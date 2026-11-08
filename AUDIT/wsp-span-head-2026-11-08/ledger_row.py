"""Write the wsp-span-head result as one report-only ledger row.

Throwaway analysis (house Python policy, category 3): it never ships.

Reads score.py's result JSON and the val cache's layout, and appends one ``eval`` row through
``qd_train.ledger.RunRecorder``, marked quick: v6 is a report-only set and the edit is one
deterministic config (rule 8). The row's wall clock is the extraction runs' measured seconds
(passed in), not the seconds this script takes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path("/Users/bharath/Code/research/Lappi-decision")
sys.path.insert(0, str(REPO / "python"))

from qd_train.ledger import Environment, Ledger, Protocol, RunRecorder  # noqa: E402
from qd_train.tristate import NotRun, Ran  # noqa: E402

HERE = Path(__file__).resolve().parent
PREREG = REPO / "campaign" / "wsp-span-head-preregistered.json"
QUICK_REASON = (
    "report-only: the v6 val set is report-only until its byte-identity rebuild (X6), and each "
    "arm is one deterministic gradient-free edit of span_head.* scored once; nothing promotes"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--val-cache", type=Path, required=True)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--extraction-wall-s", type=float, required=True)
    p.add_argument("--explore", type=Path, default=None,
                   help="explore_train.py's JSON: written as wsp.explore_train.* (exploratory)")
    p.add_argument("--supplements", default=None,
                   help="row id this row supplements (same result, metrics it did not carry)")
    args = p.parse_args(argv)
    result = json.loads(args.result.read_text(encoding="utf-8"))
    layout = json.loads((args.val_cache / "layout.json").read_text(encoding="utf-8"))
    header = json.loads(
        (Path(json.loads(PREREG.read_text(encoding="utf-8"))["inputs"]["val_shard"]["path"])
         / "header.json").read_text(encoding="utf-8"))
    if header["shard_hash"] != layout["shard_hash"]:
        raise SystemExit("the val cache was not extracted from the prereg's val shard")
    recipe = {
        "tool": "AUDIT/wsp-span-head-2026-11-08/score.py",
        "prereg": "campaign/wsp-span-head-preregistered.json",
        "prereg_sha256": sha256_file(PREREG),
        "code_sha256": {n: sha256_file(HERE / n)
                        for n in ("extract.py", "score.py", "diag_span_weights.py")},
        "val_shard_hash": layout["shard_hash"],
        "averaged_tower_sha256": layout["weights"]["averaged_tower_sha256"],
        "seed1_head_payload_digest": layout["weights"]["seed1_head_payload_digest"],
        "device": layout["device"], "score_dtype": "fp32",
        "qd_data_pin": layout["qd_data_pin"],
        "shard_code_not_covered": "manifest.py,val_requests.py (the header's fingerprint rule "
                                  "predates them; reported by ShardReader.checks)",
        "result_sha256": sha256_file(args.result),
        "a4_alpha": result.get("A4_alpha"),
    }
    if args.explore is not None:
        recipe["explore_tool"] = "AUDIT/wsp-span-head-2026-11-08/explore_train.py"
        recipe["explore_sha256"] = sha256_file(args.explore)
        recipe["explore_code_sha256"] = sha256_file(HERE / "explore_train.py")
    notes = ("wsp-span-head: gradient-free span_head.* edits on the v0.1 averaged tower, "
             "scored offline from one fp32 feature pass over every v6 val span row; "
             "report-only; needle_hunk_recall NOT RUN")
    if args.supplements:
        notes += (f" | SUPPLEMENTS row {args.supplements}: same result_sha256, adding the "
                  "pre-registered secondaries, the A4 dose curve, the cell drops"
                  + (", and an EXPLORATORY train-only diagnostic (wsp.explore_train.*: not "
                     "pre-registered, the dose set used beyond its registered purpose; a lead "
                     "for a new pre-registration, never a result)" if args.explore else ""))
    protocol = Protocol(
        data_snapshot_hash=header["data_snapshot_hash"], tokenizer_hash=header["tokenizer_hash"],
        backbone_commit="b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
        recipe_hash=hashlib.sha256(
            json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        seed=20261108,
    )
    gate = result["validity_gate"]
    with RunRecorder(
        Ledger(args.ledger), entry_point=HERE / "score.py", protocol=protocol, run_kind="eval",
        repo=REPO, env=Environment.detect(device=layout["device"]),
        wall_clock_s=args.extraction_wall_s, cost=None, recipe=recipe, quick=True,
        quick_reason=QUICK_REASON, notes=notes,
    ) as rec:
        rec.metric("wsp.validity_gate", Ran(
            passed=bool(gate["passed"]), value=min(gate["a0_live_agreement"],
                                                   gate["a1_live_agreement"]),
            detail=f"offline A0/A1 reproduce live tops on {gate['a0_live_agreement']:.5f} / "
                   f"{gate['a1_live_agreement']:.5f} of rows (min {gate['min']})"))
        for arm, s in result["arms"].items():
            rec.metric(f"wsp.span_top1.{arm}", Ran(
                passed=True, value=s["top1"], n=s["correct"], n_total=s["n"],
                detail="val span top-1, _decode's rule (reported, not a gate)"))
            for cell, c in s["cells"].items():
                rec.metric(f"wsp.span_top1.{arm}.{cell}", NotRun(
                    reason="the val population holds no row in this cell")
                    if c["top1"] is None else Ran(
                    passed=True, value=c["top1"], n=round(c["top1"] * c["n"]), n_total=c["n"],
                    detail="reported (n = correct rows in the cell)"))
        for arm, s in result["arms"].items():
            for key in ("pointing_false_abstain_rate", "pointing_exact_rate", "abstain_recall"):
                rec.metric(f"wsp.{key}.{arm}", Ran(
                    passed=True, value=s[key], detail="pre-registered secondary (reported)"))
        for alpha, top1 in (result.get("A4_dose_curve_on_train") or {}).items():
            rec.metric(f"wsp.a4_dose_curve_train.alpha_{alpha}", Ran(
                passed=True, value=top1,
                detail="A0 with alpha * a_bar, span top-1 on the 1,500-row train dose set"))
        for arm, r in result["decision_rules"].items():
            if not isinstance(r, dict):
                continue
            vs0 = r["vs_A0"]
            rec.metric(f"wsp.vs_A0.{arm}", Ran(
                passed=bool(r["improves_on_shipped"]), value=vs0["diff"],
                detail=f"paired diff vs A0, 95% CI {vs0['ci95']}, wins {vs0['wins']}, "
                       f"losses {vs0['losses']}; passed = the prereg's improves_on_shipped"))
            drops = r["cell_drops_vs_A0"]
            rec.metric(f"wsp.cell_drop_worst_vs_A0.{arm}", Ran(
                passed=drops["worst"] <= 0.02, value=drops["worst"],
                detail=f"per-cell top-1 drop vs A0 {drops['drops']}; empty {drops['empty']}; "
                       "passed = worst <= 0.02 (the prereg's no-cell-drop limit)"))
        result_rules = result["decision_rules"]
        rec.metric("wsp.theory_refuted", Ran(
            passed=True, value=bool(result_rules["theory_refuted"]),
            detail="prereg: A2 does not improve on A0, or C1's delta lies inside A2's 95% CI"))
        if args.explore is not None:
            ex = json.loads(args.explore.read_text(encoding="utf-8"))
            tag = "EXPLORATORY train-only diagnostic, not pre-registered"
            for name, block in (("alpha", ex["alpha_curve"]),
                                ("threshold", ex["constant_threshold_curve"]),
                                ("mean_dir_edit", ex["mean_direction_weight_edit"]["curve"])):
                for k, s in block.items():
                    for key, val in s.items():
                        rec.metric(f"wsp.explore_train.{name}_{k}.{key}", Ran(
                            passed=True, value=val, detail=tag))
            for key, val in ex["A1_transplant"].items():
                rec.metric(f"wsp.explore_train.A1_transplant.{key}", Ran(
                    passed=True, value=val, detail=tag))
            for key, val in ex["mechanism"].items():
                if isinstance(val, dict):
                    for side, x in val.items():
                        rec.metric(f"wsp.explore_train.mechanism.{key}.{side}", Ran(
                            passed=True, value=x, detail=tag))
                else:
                    rec.metric(f"wsp.explore_train.mechanism.{key}", Ran(
                        passed=True, value=val, detail=tag))
            for side, x in ex["mean_direction_weight_edit"][
                    "projection_coefficient_of_variation"].items():
                rec.metric(f"wsp.explore_train.mean_dir_projection_cv.{side}", Ran(
                    passed=True, value=x, detail=tag))
        rec.metric("wsp.needle_hunk_recall", NotRun(
            reason="the needle suite reads the span head and was not run for any arm"))
    print(f"wrote row {rec.row.row_id if rec.row else '?'} to {args.ledger}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
