"""Cache span features of the v0.1 averaged tower for campaign/wsp-span-head-preregistered.json.

Throwaway analysis (house Python policy, category 3): it never ships.

One fp32 forward pass of the averaged tower (tools/real_ft_run.py ``_real_step``, the scoring
step, ``training=False``) over a population of span rows. Per row it writes the post-final-norm
hidden state at the query index and at every candidate line start, in fp32, gathered exactly as
``SpanPointerHead.forward`` gathers them. On device it also decodes the shipped head (A0) and
seed 1's head (A1) with ``serving_scores`` and the ``_decode`` rule, so the offline scorer's
validity gate has live answers to reproduce.

Reuses span_refit_extract's batching (``plan_batches``, ``build_batch``, ``tops_of``). It does
not use that tool's ``select``/``load_tower``, which belong to the held span-refit campaign.

Resumable: rows already in rows.jsonl are skipped; a layout from other inputs is refused.
Rule 3: ShardReader refuses held-out sets; this reads only the two shard dirs the
pre-registration names.
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path("/Users/bharath/Code/research/Lappi-decision")
# The v6 shard sets were written by qd_data at main 61ae119: all 16 digests in the header's
# code_fingerprint match `git show 61ae119:python/qd_data/<file>`. Of those 16 content modules
# only licences.py differs at HEAD, by 83 additive lines (adapter-visibility names used only by
# python/tests/test_licence_visibility.py). HEAD's qd_train needs HEAD's qd_data.fingerprint,
# so the pin is HEAD's qd_data with licences.py restored to the shard-era bytes.
# assert_shard_trainable hashes the qd_data that is LOADED, so the guard passes on its own
# terms: no allow_stale_code. qd_train and tools stay at HEAD.
QD_DATA_PIN_COMMIT = "189e798 with licences.py from 61ae119"
QD_DATA_PIN = REPO / "build" / "wsp-span-head-2026-11-08" / "qd_data-pin"
if not (QD_DATA_PIN / "python" / "qd_data" / "__init__.py").is_file():
    raise SystemExit(
        f"{QD_DATA_PIN} is missing; create it with: mkdir -p {QD_DATA_PIN} && "
        f"git archive 189e798 python/qd_data | tar -x -C {QD_DATA_PIN} && "
        f"git show 61ae119:python/qd_data/licences.py > {QD_DATA_PIN}/python/qd_data/licences.py"
    )
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(QD_DATA_PIN / "python"))

import qd_data  # noqa: E402

if not Path(qd_data.__file__).resolve().is_relative_to(QD_DATA_PIN.resolve()):
    raise SystemExit(f"qd_data loaded from {qd_data.__file__}, not the pin {QD_DATA_PIN}")

from span_refit_extract import build_batch, plan_batches, tops_of  # noqa: E402

from qd_data.config import DataConfig  # noqa: E402
from qd_train.artifacts import SLOT_SPAN  # noqa: E402
from qd_train.heads import SpanPointerHead, plan_span_batch  # noqa: E402
from qd_train.shards import ShardReader  # noqa: E402
from qd_train.trainer import ft_supervision  # noqa: E402

PREREG = REPO / "campaign" / "wsp-span-head-preregistered.json"
BACKBONE = Path(
    "/Users/bharath/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B-Base/snapshots/"
    "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"
)
FT_LEDGER = Path(
    "/Users/bharath/qd-campaign/ledgers-h100-2026-10-05/ledger/h100x2-v5-2026-10-03.jsonl"
)
DOSE_SEED = 20261108
DOSE_WANT = {"qa.answer_span": 1065, "code.defect_class": 435}
DOSE_LENGTH_CAP = 2084


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3


def family_of(row_id: str) -> str:
    return row_id.split(":")[1]


def open_reader(prereg: dict, split: str) -> ShardReader:
    spec = prereg["inputs"]["val_shard" if split == "val" else "train_shard_for_dose"]
    shard_dir = Path(spec["path"])
    reader = ShardReader(shard_dir, config=DataConfig(), repo_root=shard_dir.parent.parent)
    if reader.header.split != split:
        raise SystemExit(f"{shard_dir} declares split {reader.header.split!r}, not {split!r}")
    if reader.header.shard_hash() != spec["shard_hash"]:
        raise SystemExit(f"{shard_dir} hashes to {reader.header.shard_hash()}, not the prereg's")
    if reader.sequence_index is None or reader.remap is None:
        raise SystemExit(f"{shard_dir}: no sequence index or remap")
    return reader


def select(reader: ShardReader, split: str) -> list[int]:
    span = np.flatnonzero(reader._slot_kind == SLOT_SPAN)
    if split == "val":
        return [int(i) for i in span]
    seqs = reader.sequence_index.sequences
    lengths = np.asarray(reader.lengths())
    rng = np.random.default_rng(DOSE_SEED)
    picked: list[int] = []
    for fam in ("qa.answer_span", "code.defect_class"):
        members = np.asarray([i for i in span if family_of(seqs[i][0]) == fam], dtype=np.int64)
        eligible = members[lengths[members] <= DOSE_LENGTH_CAP]
        if eligible.size < DOSE_WANT[fam]:
            raise SystemExit(f"{fam}: {eligible.size} eligible, fewer than {DOSE_WANT[fam]}")
        picked.extend(int(i) for i in rng.choice(eligible, size=DOSE_WANT[fam], replace=False))
    return sorted(picked)


def load_step(reader: ShardReader, batches, device: str):
    from ckpt_average import read_average, read_manifest
    from real_ft_run import _ft_row, _one_configuration, _real_step, optimizer_spec

    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    avg_path = Path(prereg["inputs"]["averaged_tower"]["path"])
    manifest = read_manifest(avg_path)
    if manifest.body["safetensors_sha256"] != prereg["inputs"]["averaged_tower"]["sha256"]:
        raise SystemExit("the average's manifest names another safetensors than the prereg")
    rows = [_ft_row(FT_LEDGER, rid) for rid in manifest.ft_row_ids]
    steps = _one_configuration(rows, what=avg_path.name)
    recipe = rows[0]["recipe"]
    if BACKBONE.name != recipe["backbone_snapshot"]:
        raise SystemExit(f"backbone {BACKBONE.name} is not {recipe['backbone_snapshot']}")
    # Build the step BEFORE reading the 3.8 GB average: the first smoke run held the raw
    # payload alive through model construction (CPU fp32 copy + its MPS copy) and its tree
    # reached 30402 MiB of phys_footprint, over mac_heavy's 28672 MiB cap (exit 70).
    step, _, budget = _real_step(
        backbone=BACKBONE, reader=reader, plan=batches, device=device, dtype="fp32",
        spec=optimizer_spec("fp32", str(recipe.get("optimizer_recipe", "bf16"))),
        attn_implementation=str(recipe["attn_implementation"]), seed=int(DataConfig().seed),
        lr=float(recipe["lr"]), total_steps=steps, span_weight=float(recipe["span_weight"]),
        width=max(int(b.tokens.shape[1]) for b in batches), training=False,
    )
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    print(f"step built; max RSS {rss_gib():.1f} GiB", flush=True)
    weights = read_average(manifest)  # checks the file's sha256 against the manifest
    if float(weights["span_weight"]) != float(recipe["span_weight"]):
        raise SystemExit("the average's span_weight is not its ft rows'")
    step.load_weights(weights)
    del weights
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return step, {"averaged_tower_sha256": manifest.body["safetensors_sha256"],
                  "ft_row_ids": manifest.ft_row_ids, "optimizer_step": steps,
                  "device_budget": budget.to_json()}


def load_seed1_head(device: str) -> tuple[SpanPointerHead, str]:
    from qd_train.backbone import revive_tensors
    from qd_train.run_control import Checkpoint

    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    s1_json = Path(prereg["inputs"]["seed1_checkpoint"]["path"])
    sub, meta = Checkpoint.read_weights(s1_json, subtrees=("span_head",))
    if int(meta["seed"]) != 1:
        raise SystemExit(f"{s1_json} is seed {meta['seed']}, not 1")
    head = SpanPointerHead(2048).to(device=device, dtype=torch.float32)
    head.load_state_dict(revive_tensors(sub["span_head"], where="span_head"), strict=True)
    return head, str(meta["payload_digest"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=("val", "train"), required=True)
    p.add_argument("--device", choices=("cpu", "mps"), default="mps")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="smoke only: the first N by length")
    p.add_argument("--batch-tokens", type=int, default=8192)
    p.add_argument("--max-rows", type=int, default=32)
    args = p.parse_args(argv)
    t0 = time.monotonic()
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    reader = open_reader(prereg, args.split)
    lengths = np.asarray(reader.lengths())
    order = sorted(select(reader, args.split), key=lambda i: (int(lengths[i]), i))
    if args.limit is not None:
        stride = max(1, len(order) // args.limit)
        order = order[::stride][: args.limit]
    seqs = reader.sequence_index.sequences
    # The head's candidate set is DISTINCT line-start positions: ft_supervision carries them as
    # a boolean line_starts mask, so two lines whose starts map to one token are one candidate
    # (56 of the 1,500 dose rows; none of the 7,243 val rows). Count what the head sees.
    n_cands = [int(np.unique(reader.candidates(i)).size) for i in order]
    n_collapsed = sum(1 for i, k in zip(order, n_cands, strict=True)
                      if k != len(reader.candidates(i)))
    print(f"{n_collapsed} rows have line starts collapsed onto a shared token", flush=True)
    offsets = np.zeros(len(order) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(n_cands)
    args.out.mkdir(parents=True, exist_ok=True)
    layout = {
        "split": args.split, "shard_hash": reader.header.shard_hash(), "limit": args.limit,
        "hidden": 2048, "order": order, "cand_offsets": offsets.tolist(),
        "n_candidate_vectors": int(offsets[-1]),
        "hidden_state": "QwenDecisionStep.hidden (post-final-norm), fp32 averaged tower",
        "cache_dtypes": {"hq": "float32", "cand": "float32"},
        "qd_data_pin": {"commit": QD_DATA_PIN_COMMIT, "path": str(QD_DATA_PIN),
                        "loaded_from": str(Path(qd_data.__file__).resolve().parent)},
    }
    lpath = args.out / "layout.json"
    if lpath.exists():
        old = json.loads(lpath.read_text(encoding="utf-8"))
        if {k: old[k] for k in layout} != layout:
            raise SystemExit(f"{lpath} describes another extraction; use a fresh --out")
        layout = old
    n, m = len(order), int(offsets[-1])
    mode = "r+" if (args.out / "hq.f32").exists() else "w+"
    hq_mm = np.memmap(args.out / "hq.f32", dtype=np.float32, mode=mode, shape=(n, 2048))
    cd_mm = np.memmap(args.out / "cand.f32", dtype=np.float32, mode=mode, shape=(m, 2048))
    rows_path = args.out / "rows.jsonl"
    done: set[int] = set()
    if rows_path.exists():
        with rows_path.open(encoding="utf-8") as fh:
            done = {int(json.loads(line)["seq"]) for line in fh if line.strip()}
    slot_of = {i: k for k, i in enumerate(order)}
    pending = [i for i in order if i not in done]
    print(f"{len(done)} rows cached, {len(pending)} to extract into {args.out}", flush=True)
    if not pending:
        return 0
    groups = plan_batches(pending, lengths, args.batch_tokens, args.max_rows)
    batches = [build_batch(reader, g, b) for b, g in enumerate(groups)]
    step, provenance = load_step(reader, batches, args.device)
    seed1_head, s1_digest = load_seed1_head(step.device)
    provenance["seed1_head_payload_digest"] = s1_digest
    if "weights" not in layout:
        layout["weights"] = provenance
        layout["device"] = args.device
        lpath.write_text(json.dumps(layout) + "\n", encoding="utf-8")
    elif layout["weights"]["averaged_tower_sha256"] != provenance["averaged_tower_sha256"]:
        raise SystemExit(f"{lpath} was extracted from other weights")
    print(f"tower loaded in {time.monotonic() - t0:.0f}s; max RSS {rss_gib():.1f} GiB", flush=True)
    from real_ft_run import release_device_cache

    t_loop = time.monotonic()
    for b, (group, batch) in enumerate(zip(groups, batches, strict=True)):
        sup = ft_supervision(batch)
        if sup.span is None or sup.span.rows.size != len(group):
            raise SystemExit(f"batch {b}: not every row is a span row")
        plan = plan_span_batch(sup.span, device=step.device)
        with torch.no_grad():
            hidden = step.hidden(batch)
            hs = hidden[torch.as_tensor(sup.span.rows, device=step.device)].float()
            del hidden
            k, _, h = hs.shape
            hc = hs.gather(1, plan.candidate_pos.unsqueeze(-1).expand(-1, -1, h))
            hq = hs.gather(1, plan.query_index.view(k, 1, 1).expand(-1, 1, h)).squeeze(1)
            live_a0 = tops_of(step.span_head, hs, plan)
            live_a1 = tops_of(seed1_head, hs, plan)
            hq, hc = hq.cpu().numpy(), hc.cpu().numpy()
            del hs
        records = []
        for r, i in enumerate(group):
            slot = slot_of[i]
            nk = int(plan.n_candidates[r])
            if nk != n_cands[slot]:
                raise SystemExit(f"seq {i}: plan has {nk} candidates, reader {n_cands[slot]}")
            lo = int(offsets[slot])
            hq_mm[slot] = hq[r]
            cd_mm[lo:lo + nk] = hc[r, :nk]
            records.append({
                "slot": slot, "seq": i, "row_id": seqs[i][0], "slot_name": seqs[i][1],
                "family": family_of(seqs[i][0]), "abstaining": bool(plan.abstaining[r]),
                "gold_start": int(plan.gold_start[r]), "gold_end": int(plan.gold_end[r]),
                "n_candidates": nk, "length": int(lengths[i]),
                "live_top_a0": list(live_a0[r]), "live_top_a1": list(live_a1[r]),
            })
        hq_mm.flush()
        cd_mm.flush()
        with rows_path.open("a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(x) + "\n" for x in records))
        if args.device == "mps":
            release_device_cache()
        if b % 20 == 0 or b == len(groups) - 1:
            el = time.monotonic() - t_loop
            print(f"batch {b + 1}/{len(groups)} rows {sum(len(g) for g in groups[: b + 1])} "
                  f"elapsed {el:.0f}s max RSS {rss_gib():.1f} GiB", flush=True)
    print(f"done: {n} rows, {m} candidates, wall {time.monotonic() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
