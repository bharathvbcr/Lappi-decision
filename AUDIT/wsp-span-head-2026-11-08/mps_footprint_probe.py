"""Why extract.py's MPS footprint creeps (GAP-WSP-MPS-FOOTPRINT-CREEP-UNDER-MAC-HEAVY-2026-11-08).

Throwaway analysis (house Python policy, category 3): it never ships, and writes no ledger row.

extract.py pads every batch to its own longest row, and the rows are length-sorted, so nearly
every batch has a (rows, width) shape no earlier batch had. It already calls empty_cache after
every batch. Three explanations, and what each predicts:

  H1 Python-held tensors   -> torch.mps.current_allocated_memory() grows.
  H2 allocator retention   -> driver_allocated_memory() grows, current_allocated stays flat.
  H3 per-shape state outside the allocator (e.g. PyTorch's MPS graph cache, keyed by shape)
                           -> both allocator numbers flat, phys_footprint grows with the number
                              of DISTINCT shapes, not with the number of batches.

Arms, each its own process (one tower load each), over the TRAIN dose set's batches 100..250 in
extract.py's own plan (2048 batch tokens, 32 rows): the region where the dose run was killed.
Val is not read.
  varied    the window's batches exactly as extract.py ran them; then the window's first batch
            once more (tail): a footprint that stays up is retained, one that drops was working set.
  fixed     the window's first batch, repeated as many times: one shape.
  bucketed  the window's rows re-planned with widths rounded up to a multiple of 256: few shapes.

Pre-stated predictions (written into the output before the first batch):
  H3 holds iff varied's footprint rises with distinct shapes while both allocator numbers stay
  flat, fixed's footprint is flat, and bucketed's rises only while new shapes appear. H3 is
  refuted if fixed creeps like varied.

Pre-stated parity rule for adopting bucketing as the fix (varied and bucketed are both checked
against the committed cache build/wsp-span-head-2026-11-08/dose-train2, which is read, never
written): every row's live (top_start, top_end) for A0 and A1 equals rows.jsonl's, and
max |hq - ref| and max |hc - ref| are each <= 1e-4 x the largest |ref| in the window. varied's own
figures are the noise floor of re-running unbucketed.

Measurement: after every batch, torch.mps.synchronize() then release_device_cache(), then this
process's phys_footprint (tools/mac_footprint.py, the reader mac_heavy's cap uses) and both MPS
allocator figures. One JSON line per batch, flushed, so a capped run still leaves its curve.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("wsp_extract", HERE / "extract.py")
if _spec is None or _spec.loader is None:
    raise SystemExit("cannot load extract.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)  # puts the qd_data pin, python/ and tools/ on sys.path

import mac_footprint as mf  # noqa: E402
from real_ft_run import release_device_cache  # noqa: E402
from span_refit_extract import build_batch, plan_batches, tops_of  # noqa: E402

from qd_train.heads import plan_span_batch  # noqa: E402
from qd_train.shards import assemble_batch  # noqa: E402
from qd_train.trainer import ft_supervision  # noqa: E402

WINDOW = (100, 250)
BATCH_TOKENS = 2048
MAX_ROWS = 32
BUCKET = 256
PARITY_REL_TOL = 1e-4
CACHE = ex.REPO / "build" / "wsp-span-head-2026-11-08" / "dose-train2"
PREDICTIONS = {
    "H3_holds_iff": "varied footprint rises with distinct shapes while current and driver "
                    "allocated stay flat; fixed footprint flat; bucketed rises only while new "
                    "shapes appear",
    "H3_refuted_if": "fixed creeps like varied",
    "parity_rule": f"tops equal on every row (A0 and A1) and max |diff| <= {PARITY_REL_TOL} x "
                   "max |ref| for hq and hc, against dose-train2",
}


def bucketed_groups(rows: list[int], lengths: np.ndarray) -> list[tuple[list[int], int]]:
    """Length-sorted rows into (group, padded width): one width per bucket of BUCKET tokens."""
    out: list[tuple[list[int], int]] = []
    cur: list[int] = []
    cur_w = 0
    for i in rows:
        w = int(math.ceil(int(lengths[i]) / BUCKET) * BUCKET)
        cap = max(1, min(MAX_ROWS, BATCH_TOKENS // w))
        if cur and (w != cur_w or len(cur) >= cap):
            out.append((cur, cur_w))
            cur = []
        cur.append(i)
        cur_w = w
    if cur:
        out.append((cur, cur_w))
    return out


def bucketed_batch(reader, group: list[int], width: int, index: int):
    rows = np.asarray(group, dtype=np.int64)
    seqs = [reader.sequence(i) for i in group]
    if max(s.size for s in seqs) > width:
        raise SystemExit(f"bucket {width} is narrower than a row of group {index}")
    return assemble_batch(
        seqs, kinds=reader._slot_kind[rows], target_index=reader._target_index[rows],
        spans=reader._span_target[rows], candidates=[reader.candidates(i) for i in group],
        width=width, bucket=0, index=index,
    )


class Reference:
    """The committed dose cache, read only: features and live tops by sequence index."""

    def __init__(self, cache: Path) -> None:
        layout = json.loads((cache / "layout.json").read_text(encoding="utf-8"))
        self.slot = {int(i): k for k, i in enumerate(layout["order"])}
        self.off = np.asarray(layout["cand_offsets"], dtype=np.int64)
        n, m = len(layout["order"]), int(layout["n_candidate_vectors"])
        self.hq = np.memmap(cache / "hq.f32", dtype=np.float32, mode="r", shape=(n, 2048))
        self.cand = np.memmap(cache / "cand.f32", dtype=np.float32, mode="r", shape=(m, 2048))
        self.tops: dict[int, tuple[list[int], list[int]]] = {}
        with (cache / "rows.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                self.tops[int(r["seq"])] = (list(r["live_top_a0"]), list(r["live_top_a1"]))
        self.max_dq = self.max_dc = self.max_ref = 0.0
        self.rows = self.top_mismatch = self.count_mismatch = 0

    def check(self, seq: int, hq: np.ndarray, hc: np.ndarray, nk: int, a0, a1) -> None:
        k = self.slot[seq]
        lo, hi = int(self.off[k]), int(self.off[k + 1])
        self.rows += 1
        if hi - lo != nk:
            self.count_mismatch += 1
            return
        rq, rc = np.asarray(self.hq[k]), np.asarray(self.cand[lo:hi])
        self.max_dq = max(self.max_dq, float(np.abs(hq - rq).max()))
        self.max_dc = max(self.max_dc, float(np.abs(hc[:nk] - rc).max()))
        self.max_ref = max(self.max_ref, float(np.abs(rq).max()), float(np.abs(rc).max()))
        if (list(a0), list(a1)) != self.tops[seq]:
            self.top_mismatch += 1

    def verdict(self) -> dict[str, object]:
        tol = PARITY_REL_TOL * self.max_ref
        return {
            "rows": self.rows, "candidate_count_mismatch": self.count_mismatch,
            "top_mismatch": self.top_mismatch, "max_abs_diff_hq": self.max_dq,
            "max_abs_diff_hc": self.max_dc, "max_abs_ref": self.max_ref, "tolerance": tol,
            "passed": self.rows > 0 and self.count_mismatch == 0 and self.top_mismatch == 0
                      and self.max_dq <= tol and self.max_dc <= tol,
        }


def slope(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(set(x)) < 2:
        return None
    return float(np.polyfit(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), 1)[0])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arm", choices=("varied", "fixed", "bucketed"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=None, help="smoke only: the first N batches")
    args = p.parse_args(argv)
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    pid = os.getpid()
    gib = 1024.0**3

    def sample() -> dict[str, float]:
        torch.mps.synchronize()
        release_device_cache()
        return {"footprint_gib": mf.phys_footprint_bytes(libproc, pid) / gib,
                "current_alloc_gib": torch.mps.current_allocated_memory() / gib,
                "driver_alloc_gib": torch.mps.driver_allocated_memory() / gib}

    prereg = json.loads(ex.PREREG.read_text(encoding="utf-8"))
    reader = ex.open_reader(prereg, "train")
    lengths = np.asarray(reader.lengths())
    order = sorted(ex.select(reader, "train"), key=lambda i: (int(lengths[i]), i))
    window = plan_batches(order, lengths, BATCH_TOKENS, MAX_ROWS)[WINDOW[0]:WINDOW[1]]
    if args.arm == "varied":
        plan = [(g, build_batch(reader, g, b)) for b, g in enumerate(window)]
    elif args.arm == "fixed":
        first = build_batch(reader, window[0], 0)
        plan = [(window[0], first)] * len(window)
    else:
        rows = [i for g in window for i in g]
        plan = [(g, bucketed_batch(reader, g, w, b))
                for b, (g, w) in enumerate(bucketed_groups(rows, lengths))]
    if args.n is not None:
        plan = plan[: args.n]
    step, _ = ex.load_step(reader, [b for _, b in plan], "mps")
    seed1_head, _ = ex.load_seed1_head(step.device)
    ref = Reference(CACHE)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fh = args.out.open("w", encoding="utf-8")

    def emit(rec: dict[str, object]) -> None:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()

    base = sample()
    emit({"kind": "header", "arm": args.arm, "window": list(WINDOW), "batches": len(plan),
          "rows": sum(len(g) for g, _ in plan), "torch": torch.__version__,
          "predictions": PREDICTIONS, "baseline": base})
    seen: set[tuple[int, int]] = set()
    curve: list[dict[str, float]] = []
    t0 = time.monotonic()

    def run(group: list[int], batch) -> None:
        sup = ft_supervision(batch)
        if sup.span is None or sup.span.rows.size != len(group):
            raise SystemExit("not every row is a span row")
        sp = plan_span_batch(sup.span, device=step.device)
        with torch.no_grad():
            hidden = step.hidden(batch)
            hs = hidden[torch.as_tensor(sup.span.rows, device=step.device)].float()
            del hidden
            k, _, h = hs.shape
            hc = hs.gather(1, sp.candidate_pos.unsqueeze(-1).expand(-1, -1, h))
            hq = hs.gather(1, sp.query_index.view(k, 1, 1).expand(-1, 1, h)).squeeze(1)
            a0 = tops_of(step.span_head, hs, sp)
            a1 = tops_of(seed1_head, hs, sp)
            hq_np, hc_np = hq.cpu().numpy(), hc.cpu().numpy()
            del hs, hq, hc
        if args.arm != "fixed" or not ref.rows:
            for r, seq in enumerate(group):
                ref.check(seq, hq_np[r], hc_np[r], int(sp.n_candidates[r]), a0[r], a1[r])

    for b, (group, batch) in enumerate(plan):
        run(group, batch)
        shape = (int(batch.tokens.shape[0]), int(batch.tokens.shape[1]))
        seen.add(shape)
        s = sample()
        rec = {"kind": "batch", "b": b, "rows": shape[0], "width": shape[1],
               "distinct_shapes": len(seen), "s": round(time.monotonic() - t0, 2), **s}
        curve.append(rec)
        emit(rec)
    tail = None
    if args.arm == "varied":
        run(window[0], build_batch(reader, window[0], 0))
        tail = sample()
    xs = [c for c in curve if c["b"] >= 10]

    def fp_slope(key: str) -> float | None:
        return slope([float(c[key]) for c in xs], [float(c["footprint_gib"]) for c in xs])

    summary = {
        "kind": "summary", "arm": args.arm, "batches": len(curve),
        "distinct_shapes": len(seen), "baseline": base,
        "first": curve[0] if curve else None, "last": curve[-1] if curve else None,
        "max_footprint_gib": max((c["footprint_gib"] for c in curve), default=None),
        "footprint_gib_per_batch": fp_slope("b"),
        "footprint_gib_per_new_shape": fp_slope("distinct_shapes"),
        "current_alloc_range_gib": [min(c["current_alloc_gib"] for c in curve),
                                    max(c["current_alloc_gib"] for c in curve)] if curve else None,
        "driver_alloc_range_gib": [min(c["driver_alloc_gib"] for c in curve),
                                   max(c["driver_alloc_gib"] for c in curve)] if curve else None,
        "tail_after_rerunning_first_batch": tail,
        "parity_vs_dose_train2": ref.verdict(),
        "wall_s": round(time.monotonic() - t0, 1),
    }
    emit(summary)
    fh.close()
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
