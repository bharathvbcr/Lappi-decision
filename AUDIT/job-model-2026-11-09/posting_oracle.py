"""Torch reference for one post-final-norm vector per rendered job posting.

Reference oracle (house Python policy, category 1). It reads the token ids
`qd-span-extract posting-extract` wrote to `inputs.jsonl`, runs
`QwenDecisionStep.hidden` in fp32, and writes a posting cache from those
vectors. Tops are the same probe as `posting_arm::tops`, applied here to this
process's vectors. This file never opens `vec.f32`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

SLOT_ROWS = (6, 5, 5, 6)
SLOTS = ("role_fit", "sponsorship", "work_mode", "seniority")
BIAS_DIM = 1_000_000_003
MAX_TOKENS = 4096


def probe_weight(slot: int, row: int, dim: int) -> np.float32:
    """Match `posting_arm::probe_weight`. The sum fits in uint32 for legal inputs."""
    u = (slot * 1_000_003 + row * 1_000_033 + dim) % 10_007
    return np.float32(np.float32(u) / np.float32(10007.0) - np.float32(0.5))


def slot_top(slot: int, rows: int, vector: np.ndarray) -> int:
    """Argmax of ChoiceHead::logits: f64 dot, one f32 round, lower row wins a tie."""
    best_i = 0
    best_v: np.float32 | None = None
    for r in range(rows):
        acc = float(probe_weight(slot, r, BIAS_DIM))
        for d, value in enumerate(vector):
            acc += float(probe_weight(slot, r, d)) * float(value)
        score = np.float32(acc)
        if best_v is None or score > best_v:
            best_v = score
            best_i = r
    return best_i


def tops_of(vector: np.ndarray) -> list[int]:
    return [slot_top(i, n, vector) for i, n in enumerate(SLOT_ROWS)]


def check_probe() -> None:
    bits = {
        (0, 0, 0): 3204448256,
        (0, 0, 1): 3204444903,
        (1, 2, 3): 1050164530,
        (3, 5, BIAS_DIM): 1004984960,
    }
    for key, want in bits.items():
        got = int(np.float32(probe_weight(*key)).view(np.uint32))
        if got != want:
            raise SystemExit(f"probe {key} bits {got} != {want}")
    vector = np.array([0.25, -0.5, 0.75, 1.0], dtype=np.float32)
    got = tops_of(vector)
    if got != [1, 0, 0, 0]:
        raise SystemExit(f"probe tops {got} != [1, 0, 0, 0]")
    zeros = np.zeros(8, dtype=np.float32)
    base = tops_of(zeros)
    spiked = zeros.copy()
    spiked[0] = np.float32(-100.0)
    if tops_of(spiked) == base:
        raise SystemExit("a changed vector did not change a top")


def read_inputs(path: Path) -> list[tuple[str, list[int]]]:
    rows: list[tuple[str, list[int]]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            posting_id = value["posting_id"]
            tokens = value["tokens"]
            if not isinstance(posting_id, str) or not posting_id:
                raise SystemExit(f"{path}:{line_no}: posting_id is empty")
            if posting_id in seen:
                raise SystemExit(f"{path}:{line_no}: duplicate {posting_id}")
            if not isinstance(tokens, list) or not 1 <= len(tokens) <= MAX_TOKENS:
                raise SystemExit(f"{path}:{line_no}: {len(tokens)} tokens")
            if any(not isinstance(tok, int) or tok < 0 for tok in tokens):
                raise SystemExit(f"{path}:{line_no}: a token is not a count")
            seen.add(posting_id)
            rows.append((posting_id, tokens))
    if not rows:
        raise SystemExit(f"{path}: no token rows")
    return rows


def write_cache(root: Path, ids: list[str], vectors: np.ndarray) -> None:
    if vectors.ndim != 2 or vectors.shape[0] != len(ids):
        raise SystemExit(f"{vectors.shape} vectors for {len(ids)} postings")
    if not np.isfinite(vectors).all():
        raise SystemExit("a torch feature is non-finite")
    root.mkdir(parents=True, exist_ok=True)
    vectors.astype("<f4", copy=False).tofile(root / "vec.f32")
    lines: list[str] = []
    for seq, (posting_id, vector) in enumerate(zip(ids, vectors, strict=True)):
        record = {
            "seq": seq,
            "posting_id": posting_id,
            "tops": tops_of(vector),
        }
        lines.append(json.dumps(record, separators=(",", ":")))
    (root / "rows.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    layout = {
        "kind": "posting",
        "order": list(range(len(ids))),
        "hidden": int(vectors.shape[1]),
        "n_postings": len(ids),
        "slots": list(SLOTS),
        "cache_dtypes": {"vec": "float32"},
    }
    (root / "layout.json").write_text(json.dumps(layout) + "\n", encoding="utf-8")


def pad(rows: list[list[int]]) -> tuple[np.ndarray, list[int]]:
    width = max(len(row) for row in rows)
    tokens = np.zeros((len(rows), width), dtype=np.int32)
    lengths: list[int] = []
    for i, row in enumerate(rows):
        tokens[i, : len(row)] = row
        lengths.append(len(row))
    return tokens, lengths


def forward(snapshot: Path, rows: list[tuple[str, list[int]]], device: str) -> np.ndarray:
    import torch

    from qd_train.backbone import QwenDecisionStep, load_text_tower
    from qd_train.memory import ADAMW_FP32, spec_from_checkpoint

    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("mps was asked for and is not available")
    if device not in ("mps", "cpu"):
        raise SystemExit(f"device {device} is not mps or cpu")
    width = max(len(tokens) for _, tokens in rows)
    tower = load_text_tower(
        snapshot,
        gradient_checkpointing=True,
        optimizer=ADAMW_FP32,
        attn_implementation="sdpa",
        device=device,
        dtype="fp32",
        rows=1,
        width=width,
        spec=spec_from_checkpoint(snapshot),
        training=False,
    )
    step = QwenDecisionStep(
        tower,
        seed=1,
        lr=1e-5,
        total_steps=1,
        span_weight=1.0,
        max_width=max(width, 2),
    )
    tower.model.eval()
    hidden_size = int(tower.hidden_size)
    out = np.empty((len(rows), hidden_size), dtype=np.float32)
    # One row at a time. Batching does not change a causal last-token read; a
    # single row keeps the activation inside the scoring budget.
    for i, (_posting_id, tokens) in enumerate(rows):
        batch_tokens, lengths = pad([tokens])

        class TokenBatch:
            def __init__(self, tokens: np.ndarray, lengths: list[int]) -> None:
                self.tokens = tokens
                self.lengths = lengths

        with torch.no_grad():
            hidden = step.hidden(TokenBatch(batch_tokens, lengths))
            last = int(lengths[0] - 1)
            vector = hidden[0, last].float().cpu().numpy()
            del hidden
        if vector.shape != (hidden_size,):
            raise SystemExit(f"row {i}: hidden {vector.shape}, width {hidden_size}")
        if not np.isfinite(vector).all():
            raise SystemExit(f"row {i}: a hidden value is non-finite")
        out[i] = vector
        if i % 20 == 0 or i + 1 == len(rows):
            print(f"torch row {i + 1}/{len(rows)}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, help="inputs.jsonl from posting-extract")
    parser.add_argument("--snapshot", type=Path, help="HF snapshot directory")
    parser.add_argument("--out", type=Path, help="posting cache directory to write")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument(
        "--check-probe",
        action="store_true",
        help="check the probe bits and exit; does not load a model",
    )
    args = parser.parse_args(argv)
    check_probe()
    if args.check_probe:
        print("probe ok")
        return 0
    if args.inputs is None or args.snapshot is None or args.out is None:
        raise SystemExit("forward needs --inputs, --snapshot and --out")
    if args.out.resolve() == args.inputs.resolve().parent:
        raise SystemExit("--out is the ojas cache; the torch cache is a different directory")
    rows = read_inputs(args.inputs)
    started = time.monotonic()
    vectors = forward(args.snapshot, rows, args.device)
    ids = [posting_id for posting_id, _tokens in rows]
    write_cache(args.out, ids, vectors)
    identity = {
        "side": "torch",
        "read": "QwenDecisionStep.hidden last real token, fp32, sdpa",
        "snapshot": str(args.snapshot),
        "inputs": str(args.inputs),
        "device": args.device,
        "written": len(ids),
        "hidden": int(vectors.shape[1]),
    }
    (args.out / "identity.json").write_text(json.dumps(identity) + "\n", encoding="utf-8")
    print(f"done: {len(ids)} postings in {time.monotonic() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
