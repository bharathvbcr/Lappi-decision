"""Fixture generator for the J4 cap-parity rows (amendment_2026_11_14_j4_cap_parity).

Fixture generator (house Python policy, category 1). It writes 32 non-posting, non-held-out rows
in the pool-row shape `qd-span-extract posting-features --split train` reads, so they pass through
the J4 render, cut and forward of the features binary itself:

* 16 `exact` rows whose rendered text (`synth_career::render(title, "", text, "")`) is exactly
  4,096 tokens under `tokenizer.json` with `add_special_tokens` false: no byte cut, no token cut,
  zero padding at the widest width;
* 8 `token_cut` rows whose rendered text is 4,600 to 6,000 tokens and at most 24,576 bytes: token
  cut only;
* 8 `byte_cut` rows whose description alone is over 30,000 bytes: byte cut, then token cut.

Text is the repository's own committed `docs/*.md` at a named commit, read with `git show`, split
into paragraphs on blank lines, each paragraph's whitespace collapsed to single spaces. Row k
shuffles the paragraph list with `random.Random(seed)` (one shared generator, rows in order) and
takes paragraphs from the front, joined by a blank line. No job posting, pool row, held-out file or
KB is read. Prints counts and sha256 values only.

Usage: cap_rows.py --commit SHA --tokenizer tokenizer.json --seed 20261114 --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MAX_CONTEXT_BYTES = 24_576
MAX_TOKENS = 4096
POOLS = ("agreed", "sonnet_single", "d1_single")
N_EXACT, N_TOKEN_CUT, N_BYTE_CUT = 16, 8, 8
TOKEN_CUT_RANGE = (4_600, 6_000)
BYTE_CUT_DESCRIPTION_MIN = 30_000
LOCATION = ""


def render(title: str, location: str, description: str) -> tuple[str, bool]:
    """`synth_career::render` with an empty summary: the context, cut at a char boundary."""
    full = f"Title: {title}\nLocation: {location}\n\n{description}"
    raw = full.encode("utf-8")
    if len(raw) <= MAX_CONTEXT_BYTES:
        return full, False
    cut = MAX_CONTEXT_BYTES
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    return raw[:cut].decode("utf-8"), True


def git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True)
    return out.stdout


def paragraphs(commit: str) -> tuple[list[str], list[str]]:
    paths = sorted(p for p in git("ls-tree", "-r", "--name-only", commit, "docs").splitlines()
                   if p.endswith(".md") and p.count("/") == 1)
    if not paths:
        raise SystemExit(f"no docs/*.md at {commit}")
    paras: list[str] = []
    for p in paths:
        for block in git("show", f"{commit}:{p}").split("\n\n"):
            words = block.split()
            if words:
                paras.append(" ".join(words))
    return paths, paras


def tokens(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids)


def exact_row(tok, title: str, paras: list[str]) -> str | None:
    """The shortest paragraph prefix reaching 4,096 tokens, then trimmed word by word from its
    last paragraph until the rendered text is exactly 4,096 tokens; None if no trim lands on it."""
    acc: list[str] = []
    for para in paras:
        acc.append(para)
        if tokens(tok, render(title, LOCATION, "\n\n".join(acc))[0]) >= MAX_TOKENS:
            break
    else:
        return None
    head, last = acc[:-1], acc[-1].split(" ")
    for keep in range(len(last), 0, -1):
        desc = "\n\n".join(head + [" ".join(last[:keep])])
        rendered, cut = render(title, LOCATION, desc)
        n = tokens(tok, rendered)
        if n == MAX_TOKENS and not cut:
            return desc
        if n < MAX_TOKENS:
            return None
    return None


def token_cut_row(tok, title: str, paras: list[str]) -> str | None:
    acc: list[str] = []
    for para in paras:
        acc.append(para)
        desc = "\n\n".join(acc)
        rendered, cut = render(title, LOCATION, desc)
        if cut:
            return None
        n = tokens(tok, rendered)
        if TOKEN_CUT_RANGE[0] <= n <= TOKEN_CUT_RANGE[1]:
            return desc
        if n > TOKEN_CUT_RANGE[1]:
            return None
    return None


def byte_cut_row(tok, title: str, paras: list[str]) -> str | None:
    acc: list[str] = []
    for para in paras:
        acc.append(para)
        desc = "\n\n".join(acc)
        if len(desc.encode("utf-8")) > BYTE_CUT_DESCRIPTION_MIN:
            rendered, cut = render(title, LOCATION, desc)
            if cut and tokens(tok, rendered) > MAX_TOKENS:
                return desc
            return None
    return None


def write_ro(path: Path, data: bytes) -> str:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit", required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer

    commit = git("rev-parse", a.commit).strip()
    tok_bytes = a.tokenizer.read_bytes()
    tok = Tokenizer.from_str(tok_bytes.decode("utf-8"))
    paths, paras = paragraphs(commit)
    rng = random.Random(a.seed)
    plan = ["exact"] * N_EXACT + ["token_cut"] * N_TOKEN_CUT + ["byte_cut"] * N_BYTE_CUT
    build = {"exact": exact_row, "token_cut": token_cut_row, "byte_cut": byte_cut_row}
    rows: list[dict] = []
    tries = 0
    for k, kind in enumerate(plan, start=1):
        title = f"Cap parity row {k:02d}"
        while True:
            tries += 1
            if tries > 400:
                raise SystemExit(f"row {k} ({kind}): no draw within 400 shuffles")
            order = paras[:]
            rng.shuffle(order)
            desc = build[kind](tok, title, order)
            if desc is not None:
                break
        rendered, cut = render(title, LOCATION, desc)
        rows.append({
            "id": f"cap-{k:02d}",
            "split": "train",
            "title": title,
            "location": LOCATION,
            "context": desc,
            "cap_kind": kind,
            "rendered_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            "rendered_tokens_py": tokens(tok, rendered),
            "byte_cut": cut,
        })
    if len({r["rendered_sha256"] for r in rows}) != len(rows):
        raise SystemExit("two rows render to the same text")
    a.out.mkdir(parents=True, exist_ok=False)
    pools = {}
    for p in POOLS:
        (a.out / p).mkdir()
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) if p == "agreed" else ""
        pools[p] = {"files": {"rows.jsonl": {"sha256": write_ro(a.out / p / "rows.jsonl", body.encode())}}}
    ids = "\n".join(r["rendered_sha256"] for r in sorted(rows, key=lambda r: r["rendered_sha256"]))
    report = {
        "format": "qd-job-pool.v2",
        "kind": "j4-cap-parity-fixture",
        "note": "not a pool: 32 non-posting rows from committed docs, all under agreed/ so that "
                "posting-features --split train reads them; sonnet_single and d1_single are empty",
        "generator": "AUDIT/job-model-2026-11-09/cap_rows.py",
        "docs_commit": commit,
        "docs_paths": paths,
        "seed": a.seed,
        "tokenizer_sha256": hashlib.sha256(tok_bytes).hexdigest(),
        "py_tokenizers": __import__("tokenizers").__version__,
        "shuffles": tries,
        "by_kind": {kind: sum(r["cap_kind"] == kind for r in rows) for kind in build},
        "rendered_sha256_list_sha256": hashlib.sha256((ids + "\n").encode()).hexdigest(),
        "pools": pools,
    }
    report_sha = write_ro(a.out / "report.json", (json.dumps(report, indent=1, sort_keys=True) + "\n").encode())
    print(json.dumps({k: report[k] for k in ("docs_commit", "seed", "shuffles", "by_kind",
                                              "rendered_sha256_list_sha256", "tokenizer_sha256",
                                              "py_tokenizers")}))
    print("tokens_py by kind:", {kind: sorted(r["rendered_tokens_py"] for r in rows if r["cap_kind"] == kind)
                                 for kind in build})
    print("report_sha256", report_sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
