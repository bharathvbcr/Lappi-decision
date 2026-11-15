"""Install the crossing-pairs seam in tools/real_tokenizer_pipeline.py (HEAD or the c172ab7e branch)."""

import sys
from pathlib import Path

p = Path(sys.argv[1]) / "tools/real_tokenizer_pipeline.py"
s = p.read_text(encoding="utf-8")


def sub(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


sub(
    '_LSH_REPLY_MAGIC: Final[bytes] = b"QDPLSOK1"\n',
    '_LSH_REPLY_MAGIC: Final[bytes] = b"QDPLSOK1"\n'
    '_LSH_REQUEST_MAGIC_V3: Final[bytes] = b"QDPLSIN3"\n'
    '_LSH_REPLY_MAGIC_V2: Final[bytes] = b"QDPLSOK2"\n',
)

sub(
    "def _prep_candidate_pairs(\n",
    '''@dataclass(frozen=True)
class NativeCrossing:
    """One ``qd-prep lsh`` crossing reply (``QDPLSIN3``): how many candidate pairs the walk
    added, the ones crossing a split with a touched end in the order it added them, and whether
    the bound stopped it."""

    n_candidates: int
    crossing: tuple[tuple[str, str], ...]
    truncated: bool


class CandidateCount:
    """The candidate set's stand-in where only its size is read (``len(cands)`` in
    ``qd_data.split``'s check details): the native crossing seam never holds the set itself."""

    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n


def _prep_crossing_pairs(
    binary: Path, keys: list[str], banded: np.ndarray, *, bands: int, rows: int, max_pairs: int,
    min_agreement_permille: int, labels: np.ndarray, touch: np.ndarray,
) -> NativeCrossing:
    """The candidate pairs of ``keys`` that cross a split label with a touched end, by
    ``qd-prep lsh``'s ``QDPLSIN3`` request (Fable's ruling 2, 2026-11-09): the same banded walk
    as :func:`_prep_candidate_pairs`, the same bound over ALL candidates, but only the crossing
    pairs come back, with the total. The reply is checked in full: magic, flag, exact length,
    indices in range, ``lo < hi``, no pair twice, every pair crossing a label with a touched end,
    and a total that is the bound plus one exactly when it says truncated."""
    n, width = len(keys), bands * rows
    if banded.shape != (n, width) or banded.dtype != np.uint64:
        raise SystemExit(
            f"qd-prep lsh was handed a {banded.dtype} {banded.shape} signature block for {n} "
            f"keys of {width} banded values"
        )
    if labels.shape != (n,) or touch.shape != (n,):
        raise SystemExit(f"qd-prep lsh crossing: {n} keys but labels {labels.shape}, "
                         f"touch {touch.shape}")
    encoded = [key.encode("utf-8", "surrogatepass") for key in keys]
    parts = [
        _LSH_REQUEST_MAGIC_V3,
        struct.pack("<IIIQQ", bands, rows, min_agreement_permille, max_pairs, n),
        np.fromiter(map(len, encoded), dtype="<u4", count=n), b"".join(encoded),
        np.ascontiguousarray(banded, dtype="<u8"),
        np.ascontiguousarray(labels, dtype="<u4"),
        np.ascontiguousarray(touch, dtype="u1"),
    ]
    reply = _run_prep(binary, "lsh", parts)
    header = len(_LSH_REPLY_MAGIC_V2) + 1 + 8 + 8
    if len(reply) < header or reply[: len(_LSH_REPLY_MAGIC_V2)] != _LSH_REPLY_MAGIC_V2:
        raise SystemExit(f"{binary} wrote a reply that is not a {_LSH_REPLY_MAGIC_V2!r} file")
    flag, n_candidates, n_crossing = struct.unpack_from("<BQQ", reply, len(_LSH_REPLY_MAGIC_V2))
    if flag not in (0, 1) or len(reply) != header + n_crossing * 8 or n_crossing > n_candidates:
        raise SystemExit(
            f"{binary} replied flag {flag}, {n_candidates} candidates and {n_crossing} crossing "
            f"pairs in {len(reply)} bytes, which is not a qd-prep lsh crossing reply"
        )
    truncated = flag == 1
    if n_candidates > max_pairs + 1 or truncated != (n_candidates == max_pairs + 1):
        raise SystemExit(
            f"{binary} counted {n_candidates} candidates, truncated={truncated}, under a bound "
            f"of {max_pairs}: the reference stops at the bound plus one, and only there"
        )
    index = np.frombuffer(reply, dtype="<u4", offset=header).reshape(n_crossing, 2)
    if n_crossing and int(index.max()) >= n:
        raise SystemExit(f"{binary} replied a key index past the {n} keys it was sent")
    pairs = index.tolist()
    if any(
        labels[lo] == labels[hi] or not (touch[lo] or touch[hi]) for lo, hi in pairs
    ):
        raise SystemExit(f"{binary} replied a pair that does not cross a label with a touched end")
    ordered = tuple((keys[lo], keys[hi]) for lo, hi in pairs)
    if not all(lo < hi for lo, hi in ordered):
        raise SystemExit(f"{binary} replied a pair that is not (lo, hi) in key order")
    if len(set(ordered)) != n_crossing:
        raise SystemExit(f"{binary} replied a crossing pair twice")
    return NativeCrossing(n_candidates=n_candidates, crossing=ordered, truncated=truncated)


def _prep_candidate_pairs(
''',
)

# The seam inside the native block: install a native _crossing_near_duplicates on split.
sub(
    "    for module in modules:\n"
    "        module.MinHasher = NativeMinHasher  # type: ignore[attr-defined]\n"
    "        module.shingle = table_shingle  # type: ignore[attr-defined]\n"
    "        module.candidate_pairs = native_candidate_pairs  # type: ignore[attr-defined]\n"
    "    try:\n"
    "        yield\n"
    "    finally:\n"
    "        for module in modules:\n"
    "            module.MinHasher = MinHasher  # type: ignore[attr-defined]\n"
    "            module.shingle = shingle  # type: ignore[attr-defined]\n"
    "            module.candidate_pairs = candidate_pairs  # type: ignore[attr-defined]\n",
    "    crossed = 0\n"
    "    reference_crossing = split_module._crossing_near_duplicates\n"
    "\n"
    "    def native_crossing_near_duplicates(\n"
    "        texts: dict[str, str], *, split_of: dict[str, str], config: Any,\n"
    "        max_candidate_pairs: int, only_pairs_touching: frozenset[str] | None = None,\n"
    "    ) -> tuple[Any, list[tuple[str, str]], list[tuple[str, str, float]]] | None:\n"
    "        \"\"\"``qd_data.split._crossing_near_duplicates`` with the banding and the crossing\n"
    "        filter in ``qd-prep lsh`` (``QDPLSIN3``): Python receives the candidate count and the\n"
    "        crossing pairs only, never the candidate set, so the search's bound is the Rust\n"
    "        walk's (Fable's ruling 2, 2026-11-09). Shingles, signatures and the exact Jaccard are\n"
    "        this block's native tables, as the reference reads them through the module names.\n"
    "        The reference re-derives the crossing pairs among :data:`NATIVE_LSH_CANARIES` keys\n"
    "        from each end of the request and of the reply, and must agree.\"\"\"\n"
    "        nonlocal crossed\n"
    "        hasher = split_module.MinHasher(num_perm=config.num_perm, seed=config.seed)\n"
    "        sh = {\n"
    "            uid: split_module.shingle(text, k=config.shingle_size).shingles\n"
    "            for uid, text in texts.items()\n"
    "        }\n"
    "        sigs = {uid: hasher.signature(x) for uid, x in sh.items()}\n"
    "        band = split_module.band_config_for(config)\n"
    "        width = band.bands * band.rows\n"
    "        if max_candidate_pairs < 0 or width > reference.num_perm:\n"
    "            return reference_crossing(\n"
    "                texts, split_of=split_of, config=config,\n"
    "                max_candidate_pairs=max_candidate_pairs, only_pairs_touching=only_pairs_touching,\n"
    "            )\n"
    "        keys = list(sigs)\n"
    "        at = np.fromiter(\n"
    "            (row_of.get(id(sig), -1) for sig in sigs.values()),\n"
    "            dtype=np.int64, count=len(keys),\n"
    "        )\n"
    "        if (at < 0).any():\n"
    "            raise SystemExit(\n"
    "                f\"{int((at < 0).sum())} of {len(keys)} units of a crossing search were not \"\n"
    "                f\"signed by {named} in this block; refusing to band them in Python\"\n"
    "            )\n"
    "        label_of = {name: i for i, name in enumerate(sorted({split_of[k] for k in keys}))}\n"
    "        labels = np.fromiter((label_of[split_of[k]] for k in keys), dtype=np.uint32,\n"
    "                             count=len(keys))\n"
    "        touch = np.fromiter(\n"
    "            (only_pairs_touching is None or k in only_pairs_touching for k in keys),\n"
    "            dtype=np.uint8, count=len(keys),\n"
    "        )\n"
    "        bound = min(max_candidate_pairs, len(keys) * (len(keys) - 1) // 2)\n"
    "        got = _prep_crossing_pairs(\n"
    "            Path(named), keys, matrix[at, :width], bands=band.bands, rows=band.rows,\n"
    "            max_pairs=bound, min_agreement_permille=band.min_agreement_permille,\n"
    "            labels=labels, touch=touch,\n"
    "        )\n"
    "        if got.truncated:\n"
    "            return None\n"
    "        # Canaries: the reference's crossing pairs among a few keys equal the reply's.\n"
    "        n = NATIVE_LSH_CANARIES\n"
    "        chosen = set(keys[:n] + keys[-n:])\n"
    "        chosen.update(k for pair in got.crossing[:n] + got.crossing[-n:] for k in pair)\n"
    "        sub = {k: sigs[k] for k in chosen}\n"
    "        want, _ = candidate_pairs(sub, config=band, max_pairs=len(sub) * len(sub))\n"
    "        want_crossing = {\n"
    "            (a, b) for a, b in want\n"
    "            if split_of[a] != split_of[b]\n"
    "            and (only_pairs_touching is None or a in only_pairs_touching\n"
    "                 or b in only_pairs_touching)\n"
    "        }\n"
    "        seen = {p for p in got.crossing if p[0] in chosen and p[1] in chosen}\n"
    "        if want_crossing != seen:\n"
    "            raise SystemExit(\n"
    "                f\"{named} reported crossing pairs among its canary keys that the reference \"\n"
    "                \"qd_data.minhash.candidate_pairs and the crossing rule do not\"\n"
    "            )\n"
    "        crossed += 1\n"
    "        crossing = sorted(got.crossing)\n"
    "        offenders = [\n"
    "            (a, b, j) for a, b in crossing\n"
    "            if (j := split_module.exact_jaccard(sh[a], sh[b])) >= config.dedupe_threshold\n"
    "        ]\n"
    "        return CandidateCount(got.n_candidates), crossing, offenders\n"
    "\n"
    "    for module in modules:\n"
    "        module.MinHasher = NativeMinHasher  # type: ignore[attr-defined]\n"
    "        module.shingle = table_shingle  # type: ignore[attr-defined]\n"
    "        module.candidate_pairs = native_candidate_pairs  # type: ignore[attr-defined]\n"
    "    split_module._crossing_near_duplicates = native_crossing_near_duplicates  # type: ignore[attr-defined]\n"
    "    try:\n"
    "        yield\n"
    "    finally:\n"
    "        for module in modules:\n"
    "            module.MinHasher = MinHasher  # type: ignore[attr-defined]\n"
    "            module.shingle = shingle  # type: ignore[attr-defined]\n"
    "            module.candidate_pairs = candidate_pairs  # type: ignore[attr-defined]\n"
    "        split_module._crossing_near_duplicates = reference_crossing  # type: ignore[attr-defined]\n",
)
p.write_text(s, encoding="utf-8")
print("ok")
