"""Offline feature-space OOD extractor and calibration-table fitter.

Sibling to ``tools/span_refit_extract.py``
(per ``HANDOFF/ood-feature-space-feasibility-2026-10-12.md``).
Heavy Mac hidden-state extraction must be launched under ``tools/mac_heavy.sh`` with a recorded
memory and wall-clock cap.

Workflow:
1. Reads ``campaign/ood-feature-space-preregistered.json`` to lock detector, layer, token position,
   split key, and conformal ``alpha``.
2. ``--extract`` samples 5,000-10,000 choice rows from a v5 train shard directory (refusing
   held-out splits), runs the frozen tower, and writes resumable ``hidden.jsonl`` records with
   ``row_id`` and post-final-norm ``final_hidden_row`` (width 2048) at ``target_index``.
3. ``--fit`` partitions the extracted rows into disjoint fit and calibration folds via the
   pre-registered two-fold hash rule (``sha256(split_key || 0x00 || row_id)[0] % 2 == 0``), fits
   ``relative_mahalanobis`` or ``knn_cosine`` on the fit fold, calibrates the split-conformal
   threshold on the calibration fold, and writes/updates ``calibration.json`` with ``feature_ood``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from qd_train.ood_features import (  # noqa: E402
    DEFAULT_CONFORMAL_ALPHA,
    DEFAULT_SPLIT_KEY,
    fit_knn_cosine,
    fit_relative_mahalanobis,
    split_fit_and_calibration,
    validate_feature_ood,
)

DEFAULT_PREREG = REPO / "campaign" / "ood-feature-space-preregistered.json"


def load_prereg(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"pre-registration file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("splits", {}).get("held_out_families_read") is not False:
        raise SystemExit("pre-registration must explicitly forbid reading held-out families")
    return data


def fit_from_extracted_jsonl(
    extracted_path: Path,
    *,
    detector_kind: str,
    split_key: str,
    alpha: float,
    shrinkage: float = 1e-2,
    diagonal: bool = True,
    knn_k: int = 10,
    max_prototypes: int | None = None,
    background_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit a feature-space OOD detector from extracted ``{row_id, final_hidden_row}`` JSONL."""
    row_ids: list[str] = []
    vectors: list[list[float]] = []
    for raw in extracted_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        rec = json.loads(raw)
        row_ids.append(str(rec["row_id"]))
        vectors.append([float(x) for x in rec["final_hidden_row"]])

    fit_idx, cal_idx = split_fit_and_calibration(row_ids, split_key=split_key)
    if not fit_idx or not cal_idx:
        raise SystemExit(
            f"two-fold split produced empty fold (fit={len(fit_idx)}, cal={len(cal_idx)})"
        )
    fit_vecs = [vectors[i] for i in fit_idx]
    cal_vecs = [vectors[i] for i in cal_idx]

    bg_vecs: list[list[float]] | None = None
    if background_path is not None:
        bg_vecs = [
            [float(x) for x in json.loads(line)["final_hidden_row"]]
            for line in background_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    if detector_kind == "relative_mahalanobis":
        detector = fit_relative_mahalanobis(
            fit_vecs,
            cal_vecs,
            background_vectors=bg_vecs,
            shrinkage=shrinkage,
            diagonal=diagonal,
            alpha=alpha,
        )
    elif detector_kind == "knn_cosine":
        detector = fit_knn_cosine(
            fit_vecs,
            cal_vecs,
            k=knn_k,
            max_prototypes=max_prototypes,
            alpha=alpha,
        )
    else:
        raise SystemExit(f"unsupported detector_kind {detector_kind!r}")

    summary = {
        "detector_kind": detector_kind,
        "split_key": split_key,
        "fit_n": len(fit_idx),
        "calibration_n": len(cal_idx),
        "conformal_alpha": alpha,
        "conformal_threshold": detector["conformal_threshold"],
        "extracted_sha256": hashlib.sha256(extracted_path.read_bytes()).hexdigest(),
    }
    return detector, summary


def write_calibration_with_feature_ood(
    *,
    base_calibration: Path | None,
    out_calibration: Path,
    detector: dict[str, Any],
    table_name: str = "fitted-with-feature-ood",
) -> Path:
    """Attach ``detector`` to an existing or minimal ``CalibrationTable`` JSON file."""
    validate_feature_ood(detector)
    if base_calibration is not None:
        table = json.loads(base_calibration.read_text(encoding="utf-8"))
    else:
        table = {"name": table_name, "letters": {}, "span": None}
    table["feature_ood"] = detector
    out_calibration.parent.mkdir(parents=True, exist_ok=True)
    out_calibration.write_text(
        json.dumps(table, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return out_calibration


def extract_choice_hidden_states(
    *,
    shard_dir: Path,
    backbone_dir: Path,
    checkpoint: Path | None,
    out_jsonl: Path,
    sample_size: int,
    seed: int,
    device: str,
) -> int:
    """Extract post-final-norm ``final_hidden_row`` vectors at ``target_index`` from train shards.

    Imports torch lazily so CPU fitting and unit tests stay torch-free.
    """
    if shard_dir.name not in ("train", "val"):
        raise SystemExit(
            f"refusing shard directory {shard_dir}: only train or val shards may be read "
            "(held-out families are never read)"
        )
    import torch  # type: ignore[import-not-found]

    from qd_data.config import DataConfig
    from qd_train.artifacts import SLOT_CHOICE
    from qd_train.shards import ShardReader, assemble_batch

    sys.path.insert(0, str(REPO / "tools"))
    import numpy as np
    import real_ft_run as rft  # type: ignore[import-not-found]

    # The shard's pool manifest, as tools/span_refit_extract.py opens it: shards/<split> pairs
    # with data/pool/<split>.json under the same root.
    reader = ShardReader(
        shard_dir,
        manifest=shard_dir.parent.parent / "data" / "pool" / f"{shard_dir.name}.json",
        config=DataConfig(),
        repo_root=shard_dir.parent.parent,
    )
    if reader.header.split not in ("train", "val"):
        raise SystemExit(f"refusing shard split {reader.header.split!r}")
    if reader.sequence_index is None:
        raise SystemExit(f"{shard_dir}: missing sequence_index")

    choice_indices = [i for i, kind in enumerate(reader._slot_kind) if int(kind) == SLOT_CHOICE]
    if len(choice_indices) < sample_size:
        raise SystemExit(
            f"{shard_dir} has only {len(choice_indices)} choice rows; requested {sample_size}"
        )
    rng = random.Random(f"ood_feature_fit.sample.v1:{seed}")
    picked = sorted(rng.sample(choice_indices, sample_size))

    done_ids: set[str] = set()
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(str(json.loads(line)["row_id"]))

    step = rft._real_step(
        backbone_dir,
        reader=reader,
        device=device,
        checkpoint=checkpoint,
    )
    written = 0
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8") as fh, torch.no_grad():
        for seq_idx in picked:
            row_id = str(reader.sequence_index.sequences[seq_idx][0])
            if row_id in done_ids:
                continue
            seq = reader.sequence(seq_idx)
            rows = np.asarray([seq_idx], dtype=np.int64)
            batch = assemble_batch(
                [seq],
                kinds=reader._slot_kind[rows],
                target_index=reader._target_index[rows],
                spans=reader._span_target[rows],
                candidates=[reader.candidates(seq_idx)],
                width=int(seq.size),
                bucket=0,
                index=written,
            )
            hidden = step.hidden(batch)
            target_pos = int(batch.target_index[0])
            vec = hidden[0, target_pos].float().cpu().tolist()
            fh.write(json.dumps({"row_id": row_id, "final_hidden_row": vec}) + "\n")
            written += 1
    return written


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Extract hidden states and fit feature-space OOD gate.")
    p.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    p.add_argument("--extract", action="store_true", help="Extract hidden states from shards")
    p.add_argument("--fit", action="store_true", help="Fit OOD detector from extracted JSONL")
    p.add_argument("--shard-dir", type=Path, default=None)
    p.add_argument("--backbone", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--extracted-jsonl", type=Path, required=True)
    p.add_argument("--background-jsonl", type=Path, default=None)
    p.add_argument("--base-calibration", type=Path, default=None)
    p.add_argument("--out-calibration", type=Path, default=None)
    p.add_argument("--detector", choices=("relative_mahalanobis", "knn_cosine"), default=None)
    p.add_argument("--sample-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--full-covariance", action="store_true")
    p.add_argument("--shrinkage", type=float, default=None)
    p.add_argument("--knn-k", type=int, default=None)
    p.add_argument("--max-prototypes", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prereg = load_prereg(args.prereg)
    if not args.extract and not args.fit:
        raise SystemExit("pass at least one of --extract or --fit")

    if args.extract:
        if args.shard_dir is None or args.backbone is None:
            raise SystemExit("--extract requires --shard-dir and --backbone")
        sample_size = args.sample_size or int(prereg["splits"]["id_fit_sample_size"]["default"])
        n = extract_choice_hidden_states(
            shard_dir=args.shard_dir,
            backbone_dir=args.backbone,
            checkpoint=args.checkpoint,
            out_jsonl=args.extracted_jsonl,
            sample_size=sample_size,
            seed=args.seed,
            device=args.device,
        )
        print(json.dumps({"extracted_rows": n, "out": str(args.extracted_jsonl)}))

    if args.fit:
        if args.out_calibration is None:
            raise SystemExit("--fit requires --out-calibration")
        detector_kind = args.detector or str(prereg["detector"]["primary"])
        split_key = str(prereg["splits"].get("split_key", DEFAULT_SPLIT_KEY))
        alpha = float(prereg["conformal_thresholding"].get("alpha", DEFAULT_CONFORMAL_ALPHA))
        shrinkage = (
            args.shrinkage
            if args.shrinkage is not None
            else float(prereg["detector"].get("shrinkage_lambda", 1e-2))
        )
        knn_k = args.knn_k if args.knn_k is not None else int(prereg["detector"].get("knn_k", 10))
        detector, summary = fit_from_extracted_jsonl(
            args.extracted_jsonl,
            detector_kind=detector_kind,
            split_key=split_key,
            alpha=alpha,
            shrinkage=shrinkage,
            diagonal=not args.full_covariance,
            knn_k=knn_k,
            max_prototypes=args.max_prototypes,
            background_path=args.background_jsonl,
        )
        write_calibration_with_feature_ood(
            base_calibration=args.base_calibration,
            out_calibration=args.out_calibration,
            detector=detector,
        )
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
