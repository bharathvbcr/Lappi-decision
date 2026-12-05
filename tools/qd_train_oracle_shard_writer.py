"""Reference oracle for the Rust shard writer (lane S). Python here is an oracle only.

Builds two choice-only shard sets **through the real Python writer** (`write_shards`), from the
synthetic corpus `tools/qd_train_oracle_shards.py --weighted` uses (`small_corpus` under
`DataConfig.legacy_v5()`), restricted to rows with exactly one choice slot and a non-noul gold, and writes beside
each set the same rows as a `qd-window-rows` output directory (`rows.jsonl`, `window.jsonl`,
`summary.json`) whose ids are Python's own: a sequence's ids without its last token are the
prompt ids, and the last token is the gold letter. `crates/qd-prep/tests/window_shards_parity.rs`
hands those directories to the Rust writer and compares every member with Python's, byte for byte.

* `weighted/`: the train rows given a cycle of loss weights, so `loss_weight.npy` is written.
* `unit/`: every weight 1.0, so it is omitted (registration 1's case).
* `jd/`: the `unit` rows with their family renamed (`JD_FAMILY_OF`) to registration 1's four
  `career.jd_*` families, each family keeping one slot name (`crates/qd-prep/src/synth_career.rs`), bound to
  `data/pool/train-jd.json`, the same manifest with the same renaming. It shows the Python
  writer and both readers take those families; nothing in the format names a family.
  `jd/shards-plain/` is the same set written without the `window` record, so a reader that
  predates the record (lane S's base) can be shown to open a `career.jd_*` set.

Each set's header records a `window` (path `train`, 2,048 tokens, nothing cut) whose
`prepass_summary_sha256` is the sha256 of the `summary.json` written beside it.

The `label` of a `rows.jsonl` line is the index of the letter Python emitted. Python's training
render shuffles a choice slot's options per example, so that index names a letter, not the request's
option at that index; the writer is given the ids and the label and never renders, so its output
depends on the letter only.

Usage (repository root)::

    PYTHONPATH=python /Users/bharath/.venvs/ml/bin/python -I \\
        tools/qd_train_oracle_shard_writer.py --out crates/qd-prep/tests/fixtures/window-shards

Refuses a non-empty `--out`. Nothing here reads real rows: every row is synthetic.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "python" / "tests"))

from data_fixtures import small_corpus  # noqa: E402

from qd_data.config import DataConfig  # noqa: E402
from qd_data.dedupe import dedupe  # noqa: E402
from qd_data.manifest import build_manifests  # noqa: E402
from qd_data.mixture import build_mixture  # noqa: E402
from qd_data.rows import LOSS_WEIGHT_KEY, row_content_hash  # noqa: E402
from qd_data.schema import NOUL_LETTER, OPTION_LETTERS, ChoiceSlot  # noqa: E402
from qd_data.split import split  # noqa: E402
from qd_train import shards  # noqa: E402
from qd_train.artifacts import RemapTable  # noqa: E402
from qd_train.shards import write_shards  # noqa: E402

CORPUS_N = 24
VOCAB = 256
TOKENIZER_HASH = hashlib.sha256(b"lane-s oracle byte tokenizer").hexdigest()
EXCLUSIONS_SHA256 = hashlib.sha256(b"lane-s oracle exclusions").hexdigest()
CORPUS_REV = "oracle-rev-0000000000000000000000000000000000"
WINDOW_TOKENS = 2048
WEIGHT_CYCLE = ("0.5", "1.0", "2.0", "0.25", "1.5")
#: Each corpus family's registration-1 family (`crates/qd-prep/src/synth_career.rs`'s names), so
#: every jd family keeps one slot name; `intent.classification` rows alternate between two.
JD_FAMILY_OF = {
    "code.commit_intent": ("career.jd_role_fit",),
    "intent.in_scope": ("career.jd_sponsorship",),
    "intent.classification": ("career.jd_seniority", "career.jd_work_mode"),
}
#: The 17 D17 answer ids under the byte tokenizer: each letter's byte, then noul's.
ANSWER_IDS = [ord(c) for c in OPTION_LETTERS] + [ord(NOUL_LETTER)]
PROVENANCE = {"built_at_utc": "2026-12-05T00:00:00+00:00",
              "oracle": "tools/qd_train_oracle_shard_writer.py"}


def byte_tokenize(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def identity_remap() -> RemapTable:
    ids = np.arange(VOCAB, dtype=np.int32)
    return RemapTable(old_to_new=ids.copy(), new_to_old=ids, tokenizer_hash=TOKENIZER_HASH,
                      special_ids=())


def ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def read_sequences(shard_dir: Path) -> list[list[int]]:
    offsets = np.load(shard_dir / shards.OFFSETS_NAME)
    tokens = np.fromfile(shard_dir / shards.TOKENS_NAME, dtype="<u4")
    return [tokens[offsets[i]:offsets[i + 1]].tolist() for i in range(len(offsets) - 1)]


def prepass(dir_: Path, rows_by_id: dict, shard_dir: Path, weights: dict[str, str]) -> bytes:
    """The qd-window-rows output for Python's sequences; returns summary.json's bytes."""
    index = json.loads((shard_dir / shards.SEQUENCE_INDEX_NAME).read_text(encoding="utf-8"))
    sequences = read_sequences(shard_dir)
    dir_.mkdir(parents=True)
    rows_lines, window_lines, kept = [], [], []
    for entry, ids in zip(index["sequences"], sequences, strict=True):
        row = rows_by_id[entry["row_id"]]
        (slot,) = row.request.slots
        prompt, gold = ids[:-1], ids[-1]
        label = OPTION_LETTERS.index(chr(gold))
        rows_lines.append(json.dumps({
            "row_id": row.row_id, "request": row.request.to_wire(), "slot": row.family_id,
            "label": label, "k": len(slot.options), "source": "synthetic",
            "loss_weight": float(weights.get(row.row_id, "1.0")),
        }, sort_keys=True))
        window_lines.append(json.dumps({
            "row_id": row.row_id, "truncated": False, "tokens_cut": 0,
            "full_tokens": len(prompt), "kept_tokens": len(prompt),
            "slots": [{"slot": slot.name, "tokens": len(prompt),
                       "ids_sha256": ids_sha256(prompt), "ids": prompt}],
        }, sort_keys=True))
        kept.append(len(prompt))
    rows_bytes = ("\n".join(rows_lines) + "\n").encode("utf-8")
    window_bytes = ("\n".join(window_lines) + "\n").encode("utf-8")
    (dir_ / "rows.jsonl").write_bytes(rows_bytes)
    (dir_ / "window.jsonl").write_bytes(window_bytes)
    summary = {
        "format": "qd-window-rows.v1", "window_path": "train", "window_tokens": WINDOW_TOKENS,
        "registration_sha256": hashlib.sha256(b"lane-s oracle registration").hexdigest(),
        "tokenizer_sha256": TOKENIZER_HASH,
        "rows_in_sha256": hashlib.sha256(rows_bytes).hexdigest(),
        "rows_out_sha256": hashlib.sha256(rows_bytes).hexdigest(),
        "window_jsonl_sha256": hashlib.sha256(window_bytes).hexdigest(),
        "rows": len(rows_lines), "truncated_rows": 0, "tokens_cut_total": 0,
        "max_kept_tokens": max(kept),
        "note": "oracle fixture: synthetic rows, ids from the Python writer",
    }
    raw = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (dir_ / "summary.json").write_bytes(raw)
    return raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    config = DataConfig.legacy_v5()
    mixture = build_mixture(small_corpus(CORPUS_N), config=config)
    report = dedupe(list(mixture.rows), config=config)
    split_report = split(report, config=config)
    manifests = build_manifests(config=config, mixture=mixture, dedupe_report=report,
                                split_report=split_report, provenance=dict(PROVENANCE))
    train_rows = [
        r for r in split_report.rows_by_split["train"]
        if len(r.request.slots) == 1 and isinstance(r.request.slots[0], ChoiceSlot)
        # Registration 1 trains no noul-gold row (ruling DC item 9): label < k always.
        and not any(g.is_noul for g in r.gold)
    ]
    keep = {r.row_id for r in train_rows}
    train = manifests["train"]
    manifest = dataclasses.replace(
        train, entries=tuple(e for e in train.entries if e.row_id in keep)
    )
    manifest_path = out / "data" / "pool" / "train.json"
    manifest.write(manifest_path)
    ordered = sorted(keep)
    cycle = {rid: WEIGHT_CYCLE[i % len(WEIGHT_CYCLE)] for i, rid in enumerate(ordered)}
    by_id = {r.row_id: r for r in train_rows}
    jd_family = {}
    for i, rid in enumerate(ordered):
        choices = JD_FAMILY_OF[by_id[rid].family_id]
        jd_family[rid] = choices[i % len(choices)]
    jd_manifest_path = out / "data" / "pool" / "train-jd.json"
    jd_rows = [dataclasses.replace(r, family_id=jd_family[r.row_id]) for r in train_rows]
    jd_hash = {r.row_id: row_content_hash(r) for r in jd_rows}
    dataclasses.replace(
        manifest,
        entries=tuple(
            dataclasses.replace(e, family_id=jd_family[e.row_id], content_hash=jd_hash[e.row_id])
            for e in manifest.entries
        ),
    ).write(jd_manifest_path)
    weighted_rows = [
        dataclasses.replace(r, metadata={**r.metadata, LOSS_WEIGHT_KEY: cycle[r.row_id]})
        for r in train_rows
    ]
    meta: dict = {"answer_ids": ANSWER_IDS, "vocab_size": VOCAB, "corpus_rev": CORPUS_REV,
                  "exclusions_sha256": EXCLUSIONS_SHA256, "sets": {}}
    for name, rows, weights, set_manifest in (
        ("weighted", weighted_rows, cycle, manifest_path),
        ("unit", train_rows, {}, manifest_path),
        ("jd", jd_rows, {}, jd_manifest_path),
    ):
        rows_by_id = {r.row_id: r for r in rows}
        kwargs = dict(remap=identity_remap(), tokenize=byte_tokenize, config=config,
                      repo_root=out, corpus_rev=CORPUS_REV, exclusions_sha256=EXCLUSIONS_SHA256)
        with tempfile.TemporaryDirectory() as tmp:
            # First without the window record: the record pins the pre-pass summary, which is
            # made from these sequences. The second write must produce the same sequences.
            first = Path(tmp) / "first"
            write_shards(set_manifest, rows, out_dir=first, **kwargs)
            summary = prepass(out / name / "prepass", rows_by_id, first, weights)
            if name == "jd":
                shutil.copytree(first, out / name / "shards-plain")
            window = {"path": "train", "tokens": WINDOW_TOKENS, "truncated_rows": 0,
                      "tokens_cut_total": 0,
                      "prepass_summary_sha256": hashlib.sha256(summary).hexdigest()}
            shard_dir = out / name / "shards"
            header = write_shards(set_manifest, rows, out_dir=shard_dir, window=window,
                                  **kwargs)
            if read_sequences(first) != read_sequences(shard_dir):
                raise SystemExit("oracle: the two writes produced different sequences")
        meta["sets"][name] = {
            "shard_hash": header.shard_hash(),
            "n_sequences": header.n_sequences,
            "loss_weight_sha256": header.loss_weight_sha256,
            "manifest": set_manifest.relative_to(out).as_posix(),
            "families": sorted({(r.family_id, r.request.slots[0].name) for r in rows}),
        }
    (out / "oracle.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n",
                                     encoding="utf-8")
    lines = []
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(out).as_posix()}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(meta["sets"], sort_keys=True))


if __name__ == "__main__":
    main()
