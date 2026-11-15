"""Reference oracle for arm d's letter rows (house Python policy, category 1).

Fable's ruling of 2026-11-15 (Q4): on the real 2B weights, the rows `qd-heads letter-rows`
reads must equal torch's `embed_tokens.weight[ids]` exactly. This reads the export
(`meta.json`, `rows.f32`) and the snapshot only: model weights and the tokenizer, nothing private.
No forward is run.

Checks, each reported:
  ids     - the 17 letter ids from the Python tokenizers library (each of A..P, Z alone,
            add_special_tokens False, one token each) equal the export's ids;
  rows    - torch's bf16 embedding rows at those ids, widened to fp32, equal the export's rows
            bit for bit;
  tied    - no lm_head.weight tensor in the weights file.

Usage: python -I tools/arm_d_letter_rows_oracle.py --export DIR --snapshot DIR
Prints one JSON object; exits 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

LETTERS = "ABCDEFGHIJKLMNOPZ"
WEIGHTS = "model.safetensors-00001-of-00001.safetensors"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--snapshot", required=True, type=Path)
    a = ap.parse_args()

    import torch
    from safetensors import safe_open
    from tokenizers import Tokenizer

    meta = json.loads((a.export / "meta.json").read_text())
    hidden = int(meta["hidden"])
    ids = [int(i) for i in meta["ids"]]
    raw = (a.export / "rows.f32").read_bytes()
    if len(raw) != len(ids) * hidden * 4:
        print(json.dumps({"verdict": "fail", "why": "rows.f32 size does not match ids x hidden"}))
        return 1
    ours = torch.tensor(struct.unpack(f"<{len(ids) * hidden}f", raw)).view(len(ids), hidden)

    tok = Tokenizer.from_file(str(a.snapshot / "tokenizer.json"))
    py_ids = []
    for ch in LETTERS:
        enc = tok.encode(ch, add_special_tokens=False).ids
        py_ids.append(enc[0] if len(enc) == 1 else None)
    ids_ok = py_ids == ids

    with safe_open(str(a.snapshot / WEIGHTS), framework="pt") as f:
        names = list(f.keys())
        tied_ok = not any(n.endswith("lm_head.weight") for n in names)
        emb = f.get_slice(meta["tensor"])
        theirs = torch.stack([emb[i : i + 1, :][0] for i in ids]).to(torch.float32)
    rows_ok = bool(
        theirs.shape == ours.shape
        and torch.equal(theirs.view(torch.int32), ours.contiguous().view(torch.int32))
    )
    out = {
        "format": "qd-j4-arm-d-letter-rows-oracle.v1",
        "ids_equal": ids_ok,
        "rows_bit_equal": rows_ok,
        "no_lm_head": tied_ok,
        "letters": LETTERS,
        "ids": ids,
        "hidden": hidden,
        "tensor": meta["tensor"],
        "torch": torch.__version__,
        "verdict": "pass" if (ids_ok and rows_ok and tied_ok) else "fail",
    }
    print(json.dumps(out))
    return 0 if out["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
