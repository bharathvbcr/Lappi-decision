"""Drive the whole data -> shards path with the REAL Qwen tokenizer, over real code.

Every test of this path drives it with a byte-level stand-in (``test_shards.py``'s
``byte_tokenize``/``byte_offsets``/``byte_decode``), and that stand-in cannot fail the
checks that exist for BPE: in byte space no token straddles a line boundary, every
``decode([id])`` is exact, and the trailing answer letter is always a token of its own.
``tools/bpe_line_start_collapse.py`` measured *one* piece of the path against the real
tokenizer. This script runs the rest of it: mixture -> dedupe -> split -> manifest ->
``write_shards`` -> ``ShardReader``, with ``tokenize``, ``token_offsets`` **and**
``decode`` all supplied by ``Qwen/Qwen3.5-2B-Base``.

The corpus is real. By default the code rows are this repository's own git history: every
``(commit, path)`` pair whose file was modified by that commit, with the true before and
after contents and the true commit message, rewritten by ``qd_data.mixture`` exactly as a
``bigcode/commitpackft`` row would be. ``--commitpackft`` takes them from the plan's own
``bigcode/commitpackft`` download instead, each file pinned by its manifest's sha256. The
``qa.answer_span`` rows are built over real prose from the tracked Markdown, with real
answer offsets, under either source. Nothing is fetched at run time: the HF
datasets-server was returning HTTP 500 when this was written, and a corpus that needs the
network makes the measurement unrepeatable anyway.

Three things it is careful about:

* **Both numbers, everywhere.** Every stage reports rows in and rows out. A rate alone
  hides whether the denominator was the corpus or what survived the previous stage.
* **Every refusal is classified, counted and exampled.** ``--census`` mirrors the per-row
  work ``write_shards`` does, in the same order, so a refusal can be attributed to the
  function that raised it; the census total is then cross-checked against the
  ``coverage.json`` the real write produces, and a disagreement is reported rather than
  reconciled.
* **The decode check is run.** ``write_shards``'s ``decode=`` argument is the only check in
  the module that does not consult the offsets it is checking, and the repo venv has no
  tokenizer to decode with, so it has never run against a real one.

Run it with the ML venv -- the repo venv deliberately carries no ``transformers``::

    /Users/bharath/.venvs/ml/bin/python tools/real_tokenizer_pipeline.py --out <dir>

``--max-pairs`` bounds the corpus. Any bound that actually binds is reported in the
summary as a cap, and the run is marked a capped sample: a capped read is never presented
as complete coverage.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

# Inlined rather than assigned to REPO first, matching tools/bpe_line_start_collapse.py:
# ruff's E402 exemption covers a `sys.path` modification before the imports, but an
# ordinary assignment in between is not one.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from repo_git import git_bytes, git_text, require_full_sha, resolve_rev, tracked_paths

from qd_data.caller_records import assert_no_caller_records, jsonl_lines, split_jsonl_text
from qd_data.config import SPLITS, DataConfig
from qd_data.decisions import load_decision_pool, pool_data_config
from qd_data.dedupe import DedupeReport, dedupe
from qd_data.defect_class import (
    CHOICE_SLOT as DEFECT_CHOICE_SLOT,
)
from qd_data.defect_class import (
    DEFECT_FAMILY_ID,
    DEFECT_SOURCE_ID,
    DefectRow,
    load_defect_rows,
    sha256_file,
)
from qd_data.errors import NOUL, QdRefusal
from qd_data.general import (
    CLINC_DOMAINS_COMMIT,
    REPLAY_FAMILIES,
    ClincDomainMap,
    ReplayPartition,
    load_clinc_domains,
    partition_replay,
)
from qd_data.loaders import (
    REFUSED_READS,
    CommitPackFtRow,
    RawRow,
    SquadRow,
    parse_clinc,
    parse_commitpackft,
    parse_csqa,
    parse_mmlu,
    parse_squad,
    read_jsonl,
)
from qd_data.manifest import ADAPTER_VISIBILITY_DEFAULT, build_manifests
from qd_data.mixture import build_mixture
from qd_data.rows import MAX_DEDUPE_TEXT_BYTES, DataRow
from qd_data.schema import SpanSlot
from qd_data.split import HELD_OUT, SplitReport, composed_file_blocks, split
from qd_train import shards as shards_module
from qd_train.artifacts import (
    SLOT_SPAN,
    SPAN_ABSTAIN,
    RemapTable,
    ShardContractViolation,
    ShardHeader,
    assign_buckets,
    padding_waste,
)
from qd_train.contrast import ContrastRecord, apply_contrast
from qd_train.exclusions import (
    ATTESTATION_NAME,
    SAME_FAMILY_SCOPE_KEY,
    ExclusionRefusal,
    Exclusions,
    apply_exclusions,
    drop_before_dedupe,
    pre_dedupe_drops_identity,
    read_exclusions,
    read_pre_dedupe_drops,
)
from qd_train.ledger import (
    DEFAULT_LEDGER_PATH,
    Environment,
    Ledger,
    Protocol,
    RunRecorder,
)
from qd_train.memory import CheckpointRefused, validate_dense_model_config
from qd_train.remap import (
    build_remap,
    count_corpus_tokens,
    full_vocab_remap,
    named_special_ids,
)
from qd_train.run_control import CostEstimate, WallClockCap
from qd_train.shards import (
    COVERAGE_NAME,
    HEADER_NAME,
    SPAN_CHECK_NAME,
    SPAN_COLLAPSE_POLICIES,
    SPAN_COLLAPSE_REFUSE_ANY,
    SPAN_COLLAPSE_REFUSE_GOLD,
    Decode,
    SequenceSpec,
    ShardReader,
    TokenOffsets,
    UnencodableGold,
    choose_buckets,
    training_texts,
    write_shards,
)
from qd_train.tristate import NotRun, Ran, TriState

REPO = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3.5-2B-Base"


def model_ref_path(model: str = MODEL) -> Path:
    """Where the HF cache records which revision of ``model`` is on this host."""
    return (
        Path.home() / ".cache/huggingface/hub"
        / f"models--{model.replace('/', '--')}" / "refs" / "main"
    )


#: Where the HF cache records which revision of ``MODEL`` is on this host. Read rather than
#: written down, so the ledger row names the snapshot that actually produced the numbers.
MODEL_REF = model_ref_path(MODEL)

#: Extensions this repository's history offers, mapped onto the closed label set
#: ``qd_data.mixture.LANGUAGE_OPTIONS`` uses. A suffix outside this table is skipped at
#: corpus-build time rather than refused at rewrite time: it would only ever produce the
#: ``lang_not_in_option_set`` refusal, which says nothing about the tokenizer.
LANG_BY_SUFFIX: dict[str, str] = {".py": "Python", ".rs": "Rust", ".md": "Markdown"}

#: The repository's own licence, which is what these rows actually carry.
REPO_LICENCE = "apache-2.0"

#: Bound on the corpus. Stated, not defaulted away: `count_corpus_tokens` demands a
#: sequence bound for the same reason, and an unbounded read here is an unbounded memmap
#: three stages later.
DEFAULT_MAX_PAIRS = 400

#: Bound on the tokenizer memo. A memo without one is a second unbounded allocation
#: hiding behind a speed optimisation.
MEMO_LIMIT = 8192

#: The ``bigcode/commitpackft`` download ``--defect-class`` joins licences from: the qd-mutate
#: corpus and its pool carry none (``qd_data.defect_class``).
DEFAULT_DEFECT_DOWNLOAD = REPO / "data" / "pool" / "commitpackft"


# -- the corpus -------------------------------------------------------------------------


def _git(*args: str) -> str:
    """This repository, bound. The implementation is ``repo_git.git_text``.

    A one-line adapter rather than a second copy: ``tools/rung0_real_run.py`` needs the
    same two calls, and when it had its own pair ``devmap_clones`` reported them as an
    Exact group. Nine call sites below pass only the git arguments, so binding ``REPO``
    here is what keeps them unchanged.
    """
    return git_text(REPO, *args)


def _git_bytes(*args: str) -> bytes:
    """As :func:`_git`, for a blob. See ``repo_git.git_bytes`` on why it stays undecoded."""
    return git_bytes(REPO, *args)


def _split_unit(name: str) -> str:
    """The first two path components of a tracked path, or the file itself at the root."""
    parts = Path(name).parts
    return "/".join(parts[:2]) if len(parts) > 1 else name


def commit_rows(*, max_pairs: int, rev: str) -> tuple[list[CommitPackFtRow], bool]:
    """Real ``(commit, path)`` pairs from this repository, as commitpackft rows.

    Returns the rows and whether the bound actually bound. Only files the commit
    *modified* are used: an added file has no before-contents, and inventing one
    ("" as the old side) would manufacture a diff the repository never contained.

    ``rev`` is explicit because several lanes share this worktree and commit to it while a
    run is in progress: two runs against "HEAD" hours apart read different corpora and
    their numbers are not comparable. This one was measured against a named revision.
    """
    rows: list[CommitPackFtRow] = []
    capped = False
    for commit in _git("rev-list", rev).split():
        # `check=False`: the root commit has no parent and `rev-parse` exits 1 for it.
        # That is the expected answer for one commit in every history, not an error.
        probe = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{commit}^"],
            cwd=REPO, capture_output=True, check=False, text=True,
        )
        parents = probe.stdout.split()
        if not parents:
            continue
        parent = parents[0]
        message = _git("log", "-1", "--format=%B", commit).strip()
        subject = _git("log", "-1", "--format=%s", commit).strip()
        names = _git(
            "diff", "--name-only", "--diff-filter=M", parent, commit
        ).splitlines()
        for name in names:
            suffix = Path(name).suffix
            if suffix not in LANG_BY_SUFFIX:
                continue
            if len(rows) >= max_pairs:
                capped = True
                return rows, capped
            try:
                old = _git_bytes("show", f"{parent}:{name}").decode("utf-8")
                new = _git_bytes("show", f"{commit}:{name}").decode("utf-8")
            except (subprocess.CalledProcessError, UnicodeDecodeError):
                continue
            # A commit row's dedupe_text is the new contents, and DataRow refuses one over
            # MAX_DEDUPE_TEXT_BYTES with a ValueError that stops the whole build. This
            # repository's own tools/real_ft_run.py crossed that bound on 2026-09-30, so a
            # file that size is skipped here, like one that does not decode, rather than
            # crashing every --repo-history build whose window holds such a commit.
            if len(new.encode("utf-8")) > MAX_DEDUPE_TEXT_BYTES:
                continue
            rows.append(
                CommitPackFtRow(
                    commit=commit,
                    # commitpackft's split unit is its `repos` field. This repository is
                    # one repo, so the nearest real structural unit stands in for it: the
                    # first two path components, which is what actually separates
                    # `python/qd_train` from `crates/qd-mutate`. Stated rather than
                    # silently one constant, because with one group the splitter puts
                    # every row on one side and its disjointness checks report not_run.
                    repos=f"qwen-decision/{_split_unit(name)}",
                    old_file=name,
                    new_file=name,
                    old_contents=old,
                    new_contents=new,
                    subject=subject,
                    message=message,
                    lang=LANG_BY_SUFFIX[suffix],
                    licence=REPO_LICENCE,
                )
            )
    return rows, capped


def pool_manifest_shas(root: Path) -> dict[str, str]:
    """``{language: sha256}`` as the local commitpackft download's manifest records them."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("source_id") != "bigcode/commitpackft":
        raise SystemExit(
            f"{root / 'manifest.json'} names source {manifest.get('source_id')!r}, not "
            "bigcode/commitpackft; refusing to read its rows as commitpackft rows"
        )
    return {lang: str(meta["sha256"]) for lang, meta in sorted(manifest["languages"].items())}


def commitpackft_pool_rows(
    root: Path, *, max_pairs: int
) -> tuple[list[CommitPackFtRow], bool, int]:
    """Rows from the plan's own code source: a local ``bigcode/commitpackft`` download.

    :func:`commit_rows` renders this repository's history AS commitpackft rows, which
    measures the tokenizer path on real code but trains on one repository's commits. The
    plan names commitpackft itself, and it has been on disk under ``data/pool/commitpackft``
    since 2026-09-21: one JSONL per language, each pinned by a sha256 in ``manifest.json``.

    Every file is checked against its recorded sha256 before a row is read, and a mismatch
    refuses the run: a file that changed after it was downloaded holds rows nobody can name.

    A cap is a SAMPLE, not a prefix. The files are read in language order, so the first
    ``max_pairs`` rows would all be Go; instead every row is ordered by a sha256 of its
    ``(commit, old_file)`` and the first ``max_pairs`` are kept, which is reproducible and
    keeps the language mix in expectation. Returns the rows, whether the cap bound, and how
    many rows the download held, so both numbers are reported.
    """
    expected = pool_manifest_shas(root)
    rows: list[CommitPackFtRow] = []
    for lang, sha in expected.items():
        path = root / f"{lang}.jsonl"
        assert_no_caller_records(path)
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != sha:
            raise SystemExit(
                f"{path} hashes to {actual} but {root / 'manifest.json'} records {sha}: the "
                "file changed after it was downloaded, so which rows it holds cannot be stated"
            )
        for index, line in enumerate(split_jsonl_text(data.decode("utf-8"))):
            if line.strip():
                rows.append(parse_commitpackft(json.loads(line), index=index))
    total = len(rows)
    rows.sort(key=lambda r: hashlib.sha256(f"{r.commit}\0{r.old_file}".encode()).hexdigest())
    return rows[:max_pairs], total > max_pairs, total


def code_rows(
    *, commitpackft: Path | None, max_pairs: int, rev: str
) -> tuple[list[CommitPackFtRow], bool, int | None]:
    """The code rows a build with these arguments reads -- for the builder and every reader.

    ``tools/real_ft_run.py`` does not read its labels out of a shard set; it rebuilds them
    by re-running this corpus and refuses unless the result lines up with
    ``supervision.npz`` row for row. When ``--commitpackft`` arrived (7f23355) only this
    tool learned it, so the FT runner kept rebuilding this repository's history over a
    shard set built from the download. Measured on the first such set: "793 labels
    against 3364 sequences" -- a correct refusal, and no way to run at all. One function now
    answers "which rows" for both.

    Returns the rows, whether the cap bound, and how many rows the download held -- ``None``
    for this repository's history, whose population this function does not count.
    """
    if commitpackft is None:
        rows, capped = commit_rows(max_pairs=max_pairs, rev=rev)
        return rows, capped, None
    return commitpackft_pool_rows(commitpackft, max_pairs=max_pairs)


#: The sources whose rows :func:`base_sources` reads out of this repository's git history
#: when nothing else supplies them: the code rows (without ``--commitpackft``) and the span
#: prose that stands in for ``rajpurkar/squad_v2``.
REPO_HISTORY_SOURCES: tuple[str, ...] = ("bigcode/commitpackft", "rajpurkar/squad_v2")


@dataclass(frozen=True)
class BaseSources:
    """The code and span rows every build starts from, before the optional families."""

    raw: dict[str, list[Any]]
    #: Sources whose read hit ``max_pairs``; each makes the mixture ``NotRun``.
    capped: tuple[str, ...]
    n_commits: int
    n_spans: int
    #: Rows the commitpackft download held, or ``None`` when it was not read.
    pool_total: int | None
    #: Which of :data:`REPO_HISTORY_SOURCES` were read from this repository's history.
    from_history: tuple[str, ...]


def base_sources(
    *, repo_history: bool, commitpackft: Path | None, max_pairs: int, blank_line_runs: bool,
    rev: str,
) -> BaseSources:
    """Which code and span rows a build reads -- one owner for the builder and every rebuild.

    ``run`` and ``real_ft_run.ft_splits`` composed this dict separately, and a flag added to
    one of them would have left the other rebuilding a different corpus. ``repo_history``
    False reads nothing from this repository's git history: no span prose, and code rows only
    from the ``--commitpackft`` download when one is given. Absent sources are omitted rather
    than passed empty, so ``build_mixture`` asks nothing of their families.
    """
    raw: dict[str, list[Any]] = {}
    capped: list[str] = []
    from_history: list[str] = []
    commits: list[CommitPackFtRow] = []
    pool_total: int | None = None
    if commitpackft is not None or repo_history:
        commits, commits_capped, pool_total = code_rows(
            commitpackft=commitpackft, max_pairs=max_pairs, rev=rev
        )
        raw["bigcode/commitpackft"] = list(commits)
        if commits_capped:
            capped.append("bigcode/commitpackft")
        if commitpackft is None:
            from_history.append("bigcode/commitpackft")
    spans: list[SquadRow] = []
    if repo_history:
        spans, spans_capped = span_rows(
            max_rows=max_pairs, blank_line_runs=blank_line_runs, rev=rev
        )
        raw["rajpurkar/squad_v2"] = list(spans)
        if spans_capped:
            capped.append("rajpurkar/squad_v2")
        from_history.append("rajpurkar/squad_v2")
    return BaseSources(
        raw=raw, capped=tuple(capped), n_commits=len(commits), n_spans=len(spans),
        pool_total=pool_total, from_history=tuple(from_history),
    )


def quick_reason_for(
    *, commitpackft_rows: tuple[int, int] | None, repo_history: bool = True
) -> str:
    """Why a row this tool writes is ``quick``, stated for the corpus the run actually read.

    ``commitpackft_rows`` is ``(rows read, rows the download held)`` when ``--commitpackft``
    supplied the code rows, and ``None`` when this repository's history did.

    Until 2026-09-22 this was one literal in :func:`main`, written for the only corpus
    the tool then had. ``--commitpackft`` was added without touching it, so the first shard
    set built from the download -- row ``0c3fd775`` -- says its corpus was "drawn from this
    repository alone" beside a recipe pinning four commitpackft sha256s: the defect
    ``tools/rung0_real_run.quick_reason_for`` was written to prevent, repeated one tool
    over. The flag stays ``True`` for both sources: one seed, and the span rows are this
    repository's Markdown standing in for ``rajpurkar/squad_v2`` whichever source the code
    rows came from.

    ``repo_history=False`` (``--no-repo-history``) reads no span prose and no history rows,
    so neither stand-in sentence is true of it; it is still one seed.
    """
    if not repo_history:
        code = (
            "no code rows from bigcode/commitpackft"
            if commitpackft_rows is None
            else (
                f"{commitpackft_rows[0]} of {commitpackft_rows[1]} code rows from the plan's "
                "bigcode/commitpackft download"
            )
        )
        return (
            "one seed; --no-repo-history: no row was read from this repository's git "
            f"history ({code}, no repository-prose span rows). Repo rule 8: fewer than 3 "
            "seeds is marked quick and excluded from decisions."
        )
    if commitpackft_rows is None:
        return (
            "one seed, and a corpus drawn from this repository alone rather than from the "
            "pool the plan names. Repo rule 8: a subsample is marked quick and excluded "
            "from decisions."
        )
    read, held = commitpackft_rows
    code = (
        f"all {held} rows of the plan's bigcode/commitpackft download"
        if read >= held
        else (
            f"a {read}-of-{held} sha256-ordered sample of the plan's bigcode/commitpackft "
            "download (the --max-pairs cap)"
        )
    )
    # Rule 8 is quoted by its conditions rather than as "a subsample is quick": an uncapped
    # read is not a subsample, and the row is quick for its one seed regardless.
    return (
        f"one seed; the code rows are {code}, but the span rows are this repository's own "
        "Markdown standing in for rajpurkar/squad_v2. Repo rule 8: fewer than 3 seeds, or "
        "a subsample, is marked quick and excluded from decisions."
    )


def _paragraphs(text: str, *, min_lines: int) -> list[str]:
    """Blank-line-separated blocks of at least ``min_lines`` lines."""
    out: list[str] = []
    block: list[str] = []
    for line in text.split("\n"):
        if line.strip():
            block.append(line)
        else:
            if len(block) >= min_lines:
                out.append("\n".join(block))
            block = []
    if len(block) >= min_lines:
        out.append("\n".join(block))
    return out


def span_rows(*, max_rows: int, blank_line_runs: bool, rev: str) -> tuple[list[SquadRow], bool]:
    """Span rows over real prose from this repository's tracked Markdown.

    The passage and the answer are real: the answer is a literal substring of the passage,
    at its real offset, so the ``(start_line, end_line)`` gold ``qd_data.mixture._line_span``
    derives is the real line range of real text.

    ``blank_line_runs`` controls the one thing about the passage that is not taken as
    found. With it false, paragraphs are joined by a single blank line, so no run of three
    newlines occurs. That is the documented workaround for
    ``GAP-S4-LINE-STARTS-COLLAPSE-UNDER-BPE``: ``'\\n\\n\\n'`` is one Qwen token and swallows
    two line starts, which the writer refuses, and with it left on almost every span row is
    refused before any of the rest of the span path runs. Both settings are measured.
    """
    rows: list[SquadRow] = []
    capped = False
    joiner = "\n\n\n" if blank_line_runs else "\n\n"
    for name in tracked_paths(REPO, rev=rev, suffixes=frozenset({".md"})):
        try:
            # Read at `rev`, not from the working tree: other lanes edit these files while
            # a run is in progress, and a corpus half from the tree and half from history
            # is not a corpus anyone can reproduce.
            text = _git_bytes("show", f"{rev}:{name}").decode("utf-8")
        except (subprocess.CalledProcessError, UnicodeDecodeError):
            continue
        blocks = _paragraphs(text, min_lines=3)
        if len(blocks) < 2:
            continue
        passage = joiner.join(blocks[:3])
        # A real token of the passage, long enough to be an answer rather than a word
        # fragment, and taken at its real offset -- never searched for by string, which
        # would land on the first of several occurrences.
        lines = [ln for ln in passage.split("\n") if len(ln.strip()) > 24]
        if len(lines) < 2:
            continue
        answer = lines[len(lines) // 2].strip()
        start = passage.index(answer)
        for impossible in (False, True):
            if len(rows) >= max_rows:
                capped = True
                return rows, capped
            # THE TWO QUESTIONS MUST DIFFER. Until 2026-09-20 both rows of this pair asked
            # `f"Which line of {name} states the rule?"` over the same passage, so the
            # prompt was byte-identical and only the gold differed -- one a real line span,
            # the other `noul`. That is a corpus no model can score above chance on, and the
            # REALFT lane measured exactly that: the span loss floor came out at
            # 0.693147 = ln 2, the entropy of a fair coin, and span accuracy was capped at
            # 39 of 78 permanently.
            #
            # Nothing in qd_data refused it, and that is not an oversight this file can fix:
            # `dedupe_text` is `f"{question}\n{passage}"`, identical for both rows, so
            # dedupe correctly makes them ONE content unit for leakage purposes and then
            # keeps both. The contract has no notion of two rows whose prompts agree and
            # whose golds contradict. Recorded separately; what this file owes is a corpus
            # where unanswerable means the passage does not answer THIS question.
            question = (
                f"Which line of {name} gives the release date?"
                if impossible
                else f"Which line of {name} states the rule?"
            )
            assert answer not in question, "the unanswerable question must not contain the gold"
            rows.append(
                SquadRow(
                    qid=f"{name}:{'imp' if impossible else 'ans'}",
                    title=name,
                    context=passage,
                    question=question,
                    answers=() if impossible else (answer,),
                    answer_starts=() if impossible else (start,),
                    is_impossible=impossible,
                )
            )
    return rows, capped


# -- the tokenizer ----------------------------------------------------------------------


@dataclass
class RealTokenizer:
    """``tokenize`` / ``token_offsets`` / ``decode``, all from the same live tokenizer.

    One encode per text, memoized, because ``write_shards`` asks for ids and offsets
    separately and the census asks for both again. The memo is bounded and *raises* when
    it fills rather than evicting silently: an eviction would make the run's cost depend
    on the order rows happen to arrive in.
    """

    tok: Any
    _memo: dict[str, tuple[list[int], list[tuple[int, int]]]]
    #: ``0`` disables the memo: every call encodes, so the cost is still independent of row
    #: order. That is the setting for a corpus far over :data:`MEMO_LIMIT` -- the 50,177-row
    #: ``code.defect_class`` corpus renders two sequences per row, and a memo holding ids
    #: and offsets for all of them is several GB of Python objects.
    memo_limit: int = MEMO_LIMIT
    model: str = MODEL

    @classmethod
    def load(cls, *, model: str = MODEL, memo_limit: int = MEMO_LIMIT) -> RealTokenizer:
        if memo_limit < 0:
            raise SystemExit(f"--memo-limit must be >= 0, got {memo_limit}")
        try:
            from transformers import AutoTokenizer
        except ModuleNotFoundError:
            raise SystemExit(
                "transformers is not importable from this interpreter. The repo venv does "
                "not carry it on purpose; run this with /Users/bharath/.venvs/ml/bin/python."
            ) from None
        return cls(
            tok=AutoTokenizer.from_pretrained(model),
            _memo={},
            memo_limit=memo_limit,
            model=model,
        )

    def _encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        key = hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()
        hit = self._memo.get(key)
        if hit is not None:
            return hit
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        value = ([int(i) for i in enc["input_ids"]], [tuple(o) for o in enc["offset_mapping"]])
        if self.memo_limit == 0:
            return value
        if len(self._memo) >= self.memo_limit:
            raise RuntimeError(
                f"the tokenizer memo reached its {self.memo_limit}-entry bound. Raise the "
                "bound deliberately (--memo-limit), or pass --memo-limit 0 to encode every "
                "call, rather than evicting: an eviction policy would make this run's "
                "timing depend on row order."
            )
        self._memo[key] = value
        return value

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Ids and offsets from one encode: what ``build_native_spancheck``'s pre-pass reads,
        so it does not encode twice per text when the memo is off."""
        return self._encode(text)

    def tokenize(self, text: str) -> list[int]:
        return self._encode(text)[0]

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return self._encode(text)[1]

    def decode(self, ids: Any) -> str:
        return self.tok.decode([int(i) for i in ids], clean_up_tokenization_spaces=False)

    def decode_default_kwargs(self, ids: Any) -> str:
        """``tokenizer.decode`` exactly as a caller would reach for it, with no kwargs.

        Separate from :meth:`decode` because the difference is load-bearing:
        ``_assert_spans_decode_to_their_text`` requires the ids to round-trip to the text
        they were produced from, and HuggingFace's ``clean_up_tokenization_spaces`` rewrites
        punctuation spacing over a *sequence*. If the default rewrites, then passing
        ``tokenizer.decode`` straight into ``write_shards`` -- the obvious call -- refuses
        every span row with a message about the offsets, which is not where the fault is.
        """
        return self.tok.decode([int(i) for i in ids])

    def hash(self) -> str:
        """Identity of this tokenizer's vocabulary, for ``RemapTable.tokenizer_hash``."""
        vocab = json.dumps(self.tok.get_vocab(), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(f"{self.model}\n{vocab}".encode()).hexdigest()

    def byte_token_ids(self) -> frozenset[int]:
        """Ids of the 256 byte-level symbols, the pieces any text can always be spelled in.

        Refuses rather than returning fewer: a byte-fallback cost measured against a
        partial alphabet would under-count every token spelled with a missing byte.
        """
        from tokenizers.pre_tokenizers import ByteLevel

        symbols = sorted(ByteLevel.alphabet())
        ids = self.tok.convert_tokens_to_ids(symbols)
        found = {int(i) for i in ids if i is not None and i != self.tok.unk_token_id}
        if len(symbols) != 256 or len(found) != 256:
            raise SystemExit(
                f"{self.model}'s vocabulary holds {len(found)} of the {len(symbols)} byte-level "
                "symbols as single tokens; a byte fallback cannot be priced against it"
            )
        return frozenset(found)

    def byte_lengths(self, token_ids: Iterable[int]) -> dict[int, int]:
        """Single-byte tokens needed to spell each id: its byte-level symbol count.

        Refuses an id whose symbols are not all byte-level -- an added or special token --
        because its length in bytes is not the length of its symbol string.
        """
        from tokenizers.pre_tokenizers import ByteLevel

        alphabet = frozenset(ByteLevel.alphabet())
        out: dict[int, int] = {}
        for token_id in token_ids:
            symbols = self.tok.convert_ids_to_tokens(int(token_id))
            if not symbols or not set(symbols) <= alphabet:
                raise SystemExit(
                    f"token id {token_id} is {symbols!r}, which is not spelled in byte-level "
                    "symbols; its byte length cannot be read off its string"
                )
            out[int(token_id)] = len(symbols)
        return out


# -- classifying what refused ------------------------------------------------------------

#: Message fragment -> the refusal class it names. Every fragment is a literal from the
#: refusing function, so a class here is attributable to a line of the module under test.
#: A refusal matching nothing is reported as ``unclassified``, never folded into a
#: neighbour: an unattributed refusal is the one worth reading.
REFUSAL_SIGNATURES: tuple[tuple[str, str], ...] = (
    ("share one candidate", "span:line_starts_collapse_under_bpe"),
    ("gold's line start shares token", "span:gold_line_collapses_under_bpe"),
    ("lies in no token's offset span", "span:line_start_in_no_token"),
    ("are not line-start candidates", "span:gold_not_a_candidate"),
    ("both fall inside token", "span:multiline_span_in_one_token"),
    ("offsets are not monotonic", "span:offsets_not_monotonic"),
    ("span row whose context has no lines", "span:empty_context"),
    ("needs the tokenizer's character offsets", "span:no_offsets_supplied"),
    ("outside the context's", "span:gold_outside_context"),
    ("decodes to", "decode:token_text_disagrees_with_offsets"),
    ("are recorded as the start of a", "decode:candidate_not_a_line_start"),
    ("do not decode to the text", "decode:ids_do_not_round_trip"),
    ("describe a different string", "offsets:reach_wrong_length"),
    ("describe different tokenizations", "offsets:count_disagrees_with_ids"),
    ("the tokenizer returned", "tokenize:bad_return_value"),
    ("not among the rendered options", "gold:not_a_rendered_option"),
    ("has no gold answer", "gold:missing"),
    ("escaped context has", "render:escape_changed_the_line_count"),
    ("context region was not found", "render:region_not_where_delimiters_say"),
    ("at most", "caps:payload_over_render_cap"),
    ("all whitespace", "caps:empty_context"),
    ("were dropped by the remap", "remap:token_not_in_remap"),
)


def classify_refusal(exc: BaseException) -> str:
    text = str(exc)
    for fragment, name in REFUSAL_SIGNATURES:
        if fragment in text:
            return name
    return f"unclassified:{type(exc).__name__}"


@dataclass
class Census:
    """Per-row outcomes of the work ``write_shards`` does, in the order it does it."""

    rows_in: int = 0
    rows_out: int = 0
    sequences_out: int = 0
    span_rows_out: int = 0
    lengths: list[int] = None  # type: ignore[assignment]
    refused: collections.Counter[str] = None  # type: ignore[assignment]
    examples: dict[str, str] = None  # type: ignore[assignment]
    fatal_classes: set[str] = None  # type: ignore[assignment]
    #: Accepted line-start candidates whose token does NOT begin at that character. The
    #: writer takes "the token *containing* the line start", which it documents, so these
    #: are accepted by design -- but nothing had ever counted them, and a candidate token
    #: that starts mid-previous-line is what the pointer head is asked to select.
    candidates_total: int = 0
    candidates_not_at_token_start: int = 0
    #: Ids of every sequence that TOKENIZED, including those whose row was refused later.
    #: This is the set a remap must cover, and it is deliberately a superset of what gets
    #: written: `write_shards` calls `RemapTable.encode` *before* it decides whether the row
    #: is excludable, so a remap built over the written subset alone is refused by
    #: `TokenNotInRemap` for a token that only ever appears in a row the writer drops.
    #: Measured 2026-09-20; recorded as GAP-PIPELINE-REMAP-DEMANDED-BEFORE-EXCLUSION.
    ids: list[np.ndarray] = None  # type: ignore[assignment]
    #: The row each entry of ``ids`` came from, index for index. A row renders to one
    #: sequence per slot, and "can this row be encoded" is a question about all of them.
    id_rows: list[str] = None  # type: ignore[assignment]
    #: Every row that wrote NO sequence, by id, with its refusal class: refused before any
    #: slot was tokenized, or ``every_slot_refused``. ``refused`` counts the first kind.
    refused_rows: dict[str, str] = None  # type: ignore[assignment]
    #: Slot-scoped refusals: ``(row_id, slot_name)`` -> class, and their counts. Since the
    #: writer refuses only the slot whose span cannot be placed, a two-slot family whose
    #: span collapses under BPE keeps its class sequence; these are counted separately so a
    #: slot refusal is never read as a lost row (GAP-A3-BPE-SPAN-COLLAPSE-DROPS-...).
    refused_slots: dict[tuple[str, str], str] = None  # type: ignore[assignment]
    refused_slot: collections.Counter[str] = None  # type: ignore[assignment]
    slots_in: int = 0
    #: One entry per composed row's span slot (``COMPOSED_ROW_MARK`` in its id):
    #: ``(tokens, files, written under the run's policy, written under refuse-any)``. The
    #: tokens are the span sequence's own length; the files are its ``diff --git`` blocks.
    composed_span: list[tuple[int, int, bool, bool]] = None  # type: ignore[assignment]
    #: Tokens of the sequences the writer writes, by the row's family: the rows ``lengths``
    #: counts, so the defect-share check (R1) reads what reaches the shard set.
    tokens_by_family: collections.Counter[str] = dataclasses.field(
        default_factory=collections.Counter
    )

    def __post_init__(self) -> None:
        self.lengths = []
        self.refused = collections.Counter()
        self.examples = {}
        self.fatal_classes = set()
        self.ids = []
        self.id_rows = []
        self.refused_rows = {}
        self.refused_slots = {}
        self.refused_slot = collections.Counter()
        self.composed_span = []


#: The census's name for ``write_shards``' ``OverMaxSeqLen`` row exclusion.
OVER_MAX_SEQ_LEN: Final[str] = "over_max_seq_len"
#: In a composed row's row id: ``qd_data.mixture`` writes ``qdm:<family>:<example id>`` and
#: ``qd-mutate compose`` names every example ``compose:<split>:<index>``.
COMPOSED_ROW_MARK: Final[str] = ":compose:"


def census(
    rows: list[DataRow], *, tok: RealTokenizer, config: DataConfig,
    max_seq_len: int | None = None, span_collapse_policy: str = SPAN_COLLAPSE_REFUSE_ANY,
) -> Census:
    """Mirror ``write_shards``' per-row work and record what every row did.

    ``span_collapse_policy`` mirrors the writer's (``qd_train.shards``); for every composed
    row the census also records whether its span slot would have been written under
    ``refuse-any``, which is the before half of Fable round K's survival readout.

    The order is ``training_texts`` -> ``_tokenize_checked`` -> ``_span_token_positions``,
    which is ``write_shards``' order minus ``RemapTable.encode``: the remap is built *from*
    this pass's ids, so it cannot refuse one of them, and building it first would need the
    ids this pass produces. The one thing the mirror adds is that it catches every
    exception rather than only ``UnencodableGold``, which is how a class that kills the
    whole write is told apart from one that is excluded and counted.

    ``max_seq_len`` mirrors the writer's hard width: a row with any sequence longer is
    refused whole as :data:`OVER_MAX_SEQ_LEN`, after its ids are recorded (the writer, too,
    encodes before it can measure).
    """
    out = Census()
    for row in rows:
        out.rows_in += 1
        out.slots_in += len(row.request.slots)
        staged_ids: list[np.ndarray] = []
        staged_spans = 0
        # The writer's two scopes (qd_train.shards.write_shards): what `training_texts`
        # raises refuses the row; an UnencodableGold from one slot's span projection
        # refuses that slot's sequence and keeps the others.
        try:
            specs = training_texts(row, seed=config.seed)
        except (UnencodableGold, ShardContractViolation, QdRefusal) as exc:
            name = classify_refusal(exc)
            out.refused[name] += 1
            out.refused_rows[row.row_id] = name
            out.examples.setdefault(name, f"{row.row_id}: {exc}")
            if not isinstance(exc, (UnencodableGold, QdRefusal)):
                # write_shards excludes UnencodableGold and QdRefusal at this point and
                # nothing else, so anything else aborts the entire write.
                out.fatal_classes.add(name)
            continue
        slot_refused: dict[str, str] = {}
        composed = COMPOSED_ROW_MARK in row.row_id
        # (tokens, files, written under the policy, written under refuse-any), or None.
        span_entry: tuple[int, int, bool, bool] | None = None
        for spec in specs:
            where = f"row {row.row_id!r} slot {spec.slot_name!r}"
            n_tokens = 0
            try:
                ids = shards_module._tokenize_checked(tok.tokenize, spec.text, where=where)
                n_tokens = int(ids.size)
                # Recorded here, before the span projection can refuse the slot, because
                # this is the point at which `write_shards` itself demands remap coverage.
                out.ids.append(ids)
                out.id_rows.append(row.row_id)
                projected = shards_module._span_token_positions(
                    spec, ids, token_offsets=tok.offsets, decode=tok.decode, where=where,
                    span_collapse_policy=span_collapse_policy,
                )
            except (UnencodableGold, ShardContractViolation) as exc:
                name = classify_refusal(exc)
                out.refused_slot[name] += 1
                slot_refused[spec.slot_name] = name
                out.examples.setdefault(name, f"{row.row_id} slot {spec.slot_name}: {exc}")
                if not isinstance(exc, UnencodableGold):
                    # Only UnencodableGold is slot-scoped in the writer; a contract fault
                    # from the tokenizer wiring aborts the whole write.
                    out.fatal_classes.add(name)
                if composed and spec.line_char_starts is not None:
                    span_entry = (n_tokens, spec.text.count("\ndiff --git a/"), False, False)
                continue
            if composed and projected is not None:
                cands = projected[1]
                span_entry = (
                    n_tokens, spec.text.count("\ndiff --git a/"), True,
                    len(set(cands)) == len(cands),
                )
            if projected is not None and spec.line_char_starts:
                offs = tok.offsets(spec.text)
                for position, char in zip(projected[1], spec.line_char_starts, strict=True):
                    out.candidates_total += 1
                    out.candidates_not_at_token_start += 0 if offs[position][0] == char else 1
            staged_ids.append(ids)
            staged_spans += 1 if projected is not None else 0
        for slot_name, name in slot_refused.items():
            out.refused_slots[(row.row_id, slot_name)] = name
        over = max_seq_len is not None and any(int(i.size) > max_seq_len for i in staged_ids)
        if span_entry is not None:
            # A row excluded whole writes no span slot under either policy.
            tokens, files, kept, kept_any = span_entry
            out.composed_span.append((tokens, files, kept and not over, kept_any and not over))
        if over:
            out.refused[OVER_MAX_SEQ_LEN] += 1
            out.refused_rows[row.row_id] = OVER_MAX_SEQ_LEN
            out.examples.setdefault(
                OVER_MAX_SEQ_LEN,
                f"{row.row_id}: {max(int(i.size) for i in staged_ids)} tokens, over "
                f"max_seq_len={max_seq_len}",
            )
            continue
        if not staged_ids:
            # Every slot refused on its own account: the writer excludes the row too.
            out.refused_rows[row.row_id] = "every_slot_refused"
            continue
        out.rows_out += 1
        out.sequences_out += len(staged_ids)
        out.span_rows_out += staged_spans
        out.lengths.extend(int(i.size) for i in staged_ids)
        out.tokens_by_family[row.family_id] += sum(int(i.size) for i in staged_ids)
    return out


#: Fable round K's pre-registered bar: composed rows' span-slot survival in every length bin.
COMPOSED_SPAN_SURVIVAL_BAR: Final[float] = 0.90


def composed_span_survival(
    entries: Iterable[tuple[int, int, bool, bool]], *, by: str, policy: str
) -> TriState:
    """Composed rows' span-slot survival, binned ``by`` ``"length"`` or ``"files"``.

    Each bin carries both halves of the readout: written under the run's ``policy`` and
    under ``refuse-any``. ``passed`` is the bar on the worst bin under the policy; ``NotRun``
    when no composed span slot reached the census.
    """
    if by not in ("length", "files"):
        raise ValueError(f"by must be 'length' or 'files', got {by!r}")
    table: dict[str, list[int]] = {}
    for tokens, files, kept, kept_any in entries:
        if by == "length":
            # Every bin is the 1k it names. v4 (real 0.9k-7.9k) never reached the old cap at
            # 8k; v5's band (real to ~10k under --max-seq-len 10240) does, and the cap would
            # have counted its 9-10k rows into a bin labelled 8-9k. A row over max_seq_len
            # lands in its own bin, written under neither policy.
            lo = tokens // 1000 * 1000
            key = f"{lo:05d}-{lo + 999:05d}"
        else:
            lo = files // 8 * 8
            key = f"{lo:02d}-{lo + 7:02d}"
        cell = table.setdefault(key, [0, 0, 0])
        cell[0] += 1
        cell[1] += int(kept)
        cell[2] += int(kept_any)
    if not table:
        return NotRun(reason="no composed row's span slot reached the census")
    bins = {
        k: {
            "rows": n, "written": w, "written_refuse_any": wa,
            "survival": round(w / n, 4), "survival_refuse_any": round(wa / n, 4),
        }
        for k, (n, w, wa) in sorted(table.items())
    }
    worst = min(b["survival"] for b in bins.values())
    return Ran(
        passed=worst >= COMPOSED_SPAN_SURVIVAL_BAR,
        value=worst,
        n=sum(b["written"] for b in bins.values()),
        n_total=sum(b["rows"] for b in bins.values()),
        detail=json.dumps({
            "policy": policy, "bar": COMPOSED_SPAN_SURVIVAL_BAR, "by": by,
            "bins": bins,
            "note": (
                "Fable round K: the bar is on every length bin; value is the worst bin's "
                "survival under the policy"
            ),
        }, sort_keys=True),
    )


# -- the report-only long-context slice (Fable G5(ii) slice ruling) -------------------------

#: The ``mode`` a ``qd-mutate compose --diag-rows`` corpus records: rows scored for a report,
#: never trained on and never a gate population. The corpus's own marker. The pipeline's
#: ``--report-only-slice`` is the other signal, and the two must agree (condition 2): the
#: marker cannot live in ``qd_data``, which is frozen at v4's fingerprint (condition 9).
REPORT_ONLY_MODE: Final[str] = "report_only"
#: Where the slice's val set is written: its own shard set beside ``shards/val``, never in
#: it (condition 1).
REPORT_ONLY_VAL_DIR: Final[str] = "val-report-only-composed"
REPORT_ONLY_SCOPE: Final[str] = (
    "report-only long-context slice; gate val and needle suite refuse-any"
)
#: ``diag_half`` on a diagnostic row: its needle is a train file v4 trained on as a filler,
#: or a val file outside the val universe. A slice row without one is a plain composed val
#: row.
DIAG_SEEN_FILLER: Final[str] = "seen_filler"
DIAG_UNSEEN: Final[str] = "unseen"
#: The key a plain composed val row is counted under, beside the two diag halves.
SLICE_COMPOSED_VAL: Final[str] = "composed_val"


def report_only_violation(
    obj: dict[str, Any], *, pool: dict[str, str], licences: dict[str, str], config: DataConfig
) -> str | None:
    """Why a report-only slice row may not be read, or ``None``.

    ``qd_data.defect_class._composed_violation`` decides every row but one kind, unchanged.
    The single relaxation is a ``diag_half: seen_filler`` row's needle, which is a train
    file by design. That row's fillers go through the canonical check on their own (one
    split, the row's, never held out). Its needle goes through the same pool and licence
    joins and must split train. Every slice row must split val.
    """
    from qd_data import defect_class as dc
    from qd_data.errors import LicenceRefused
    from qd_data.licences import admit_licence

    if dc._split_of(str(obj.get("repo")), config) != "val":
        return "row_does_not_split_val"
    half = obj.get("diag_half")
    if half is None or half == DIAG_UNSEEN:
        return dc._composed_violation(obj, pool=pool, licences=licences, config=config)
    if half != DIAG_SEEN_FILLER:
        return "unknown_diag_half"
    constituents = obj.get("constituents")
    if not isinstance(constituents, list):
        return "fewer_than_two_constituents"
    needles = [c for c in constituents if isinstance(c, dict) and c.get("role") == "needle"]
    if len(needles) != 1:
        return "diag_row_without_exactly_one_needle"
    (needle,) = needles
    fillers_only = {**obj, "constituents": [c for c in constituents if c is not needle]}
    reason = dc._composed_violation(fillers_only, pool=pool, licences=licences, config=config)
    if reason is not None:
        return reason
    nid = needle.get("pool_id")
    if not isinstance(nid, str) or nid not in pool:
        return "constituent_not_in_pool"
    if pool[nid] != needle.get("repo"):
        return "constituent_repo_disagrees_with_pool"
    if nid not in licences:
        return "constituent_without_download_licence"
    try:
        admit_licence(licences[nid], config=config.licence, source=f"report-only {nid}")
    except LicenceRefused:
        return "constituent_licence_not_admitted"
    if dc._split_of(str(needle.get("repo")), config) != "train":
        return "seen_filler_needle_not_train"
    return None


@dataclass(frozen=True)
class ReportOnlySlice:
    """A report-only slice, joined and checked, and the base rows that carry the build.

    ``base`` is the slice's own base corpus, sampled by ``max_rows`` and then kept to the
    rows that split train: the pipeline needs a train set to measure and write, and a base
    row in val would enter the slice's val set beside the slice rows. ``rows`` are the
    slice's, every one val.
    """

    base: tuple[DefectRow, ...]
    base_sampled: int
    rows: tuple[DefectRow, ...]
    by_half: dict[str, int]
    manifest_sha256: str
    examples_sha256: str
    #: The train corpus a ``seen_filler`` needle was seen in as a filler, as the slice's
    #: manifest names it (``diag.train_corpus.examples_sha256``).
    diag_train_corpus_sha256: str


def load_report_only_slice(
    slice_dir: Path,
    *,
    download_root: Path,
    config: DataConfig,
    repo_root: Path,
    base_max_rows: int,
) -> ReportOnlySlice:
    """Read a report-only slice through the defect loader's own joins. Fails closed.

    The manifest must say ``mode: report_only``; a corpus that does not is refused here
    rather than read as a slice. Schema, split parameters, base corpus and pool are checked
    by ``qd_data.defect_class._load_composed_base``, which also returns the base sample.
    The examples and pool are sha256-checked, every row is decided by
    :func:`report_only_violation`, and any refused row refuses the whole slice.
    """
    from qd_data import defect_class as dc
    from qd_train.data_access import assert_path_not_held_out
    from qd_train.mutate_adapter import MalformedExample

    slice_dir = Path(slice_dir)
    examples_path = slice_dir / "examples.jsonl"
    manifest_path = slice_dir / "manifest.json"
    for p in (examples_path, manifest_path, download_root):
        assert_path_not_held_out(Path(p), config=config, repo_root=Path(repo_root))
    assert_no_caller_records(examples_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("mode") != REPORT_ONLY_MODE:
        raise SystemExit(
            f"--report-only-slice {slice_dir}: its manifest's mode is {manifest.get('mode')!r}, "
            f"not {REPORT_ONLY_MODE!r}. The flag and the corpus's own marker must agree; a "
            "corpus composed for training or gating is never read as a report-only slice"
        )
    diag = manifest.get("diag")
    train_corpus = diag.get("train_corpus") if isinstance(diag, dict) else None
    if not isinstance(train_corpus, dict) or not isinstance(
        train_corpus.get("examples_sha256"), str
    ):
        raise SystemExit(
            f"{manifest_path}: a report-only slice names the train corpus its seen_filler "
            "needles were seen in (diag.train_corpus.examples_sha256); this one does not"
        )
    base = dc._load_composed_base(
        manifest, manifest_path=manifest_path, download_root=Path(download_root),
        config=config, repo_root=Path(repo_root), max_rows=base_max_rows,
    )
    pool_meta = manifest["pool"]
    pool_path = Path(repo_root) / "data" / "pool" / Path(str(pool_meta["path"])).name
    assert_path_not_held_out(pool_path, config=config, repo_root=Path(repo_root))
    dc._check_sha(examples_path, str(manifest["examples_sha256"]), recorded_in=manifest_path)
    dc._check_sha(pool_path, str(pool_meta["sha256"]), recorded_in=manifest_path)
    pool = dc._load_pool_ids(pool_path)
    licences = dc._load_licences(Path(download_root))

    rows: list[DefectRow] = []
    halves: collections.Counter[str] = collections.Counter()
    bad: collections.Counter[str] = collections.Counter()
    first_bad: list[str] = []
    with contextlib.closing(jsonl_lines(examples_path)) as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            if len(line.encode("utf-8")) > config.max_row_bytes:
                raise SystemExit(
                    f"{examples_path}:{lineno}: over the {config.max_row_bytes}-byte row bound"
                )
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{examples_path}:{lineno}: not JSON: {exc}") from exc
            reason = (
                "not_composed" if obj.get("composed") is not True
                else report_only_violation(obj, pool=pool, licences=licences, config=config)
            )
            if reason is not None:
                bad[reason] += 1
                if len(first_bad) < 5:
                    first_bad.append(f"{obj.get('id')}:{reason}")
                continue
            try:
                rows.append(dc._parse_one(obj, licence=licences[str(obj["pool_id"])]))
            except MalformedExample as exc:
                raise SystemExit(f"{examples_path}:{lineno}: {exc}") from exc
            halves[str(obj.get("diag_half") or SLICE_COMPOSED_VAL)] += 1
    if bad:
        raise SystemExit(
            f"{sum(bad.values())} row(s) of {examples_path} cannot be read as a report-only "
            f"slice: {dict(sorted(bad.items()))}; first five {first_bad}. Refusing the whole "
            "slice"
        )
    recorded = int(manifest.get("totals", {}).get("examples", -1))
    if len(rows) != recorded:
        raise SystemExit(
            f"{examples_path} holds {len(rows)} rows, {manifest_path} records {recorded}"
        )
    base_train = tuple(r for r in base.rows if dc._split_of(r.repo, config) == "train")
    if not base_train:
        raise SystemExit(
            f"none of the {len(base.rows)} sampled base rows splits train; the build needs a "
            "train set to measure. Raise --defect-max-rows"
        )
    ids = collections.Counter(r.example_id for r in (*base_train, *rows))
    dupes = sorted(i for i, c in ids.items() if c > 1)
    if dupes:
        raise SystemExit(f"duplicate example ids {dupes[:5]} ({len(dupes)} total)")
    return ReportOnlySlice(
        base=base_train,
        base_sampled=len(base.rows),
        rows=tuple(rows),
        by_half=dict(sorted(halves.items())),
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        examples_sha256=str(manifest["examples_sha256"]),
        diag_train_corpus_sha256=str(train_corpus["examples_sha256"]),
    )


def refuse_report_only_corpus(corpus_dir: Path) -> None:
    """Refuse a report-only corpus offered as a training corpus (``--defect-class``).

    The marker on a corpus that would be trained on is a contradiction, whatever the frozen
    loader would make of its rows (condition 2).
    """
    manifest = json.loads((Path(corpus_dir) / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("mode") == REPORT_ONLY_MODE:
        raise SystemExit(
            f"--defect-class {corpus_dir}: its manifest's mode is {REPORT_ONLY_MODE!r}. A "
            "report-only slice is never a training corpus; build it with "
            "--report-only-slice, which writes it as a report-only val set"
        )


def gate_val_row_ids(gate_set: Path, *, config: DataConfig) -> tuple[frozenset[str], str, str]:
    """``(row ids, train remap_hash, val shard_hash)`` of the gate set a slice must not touch.

    Every row id the gate val set's sequence index names, written or excluded, through
    ``ShardReader`` (which checks the index against its header's pin). The gate val header
    must itself be a gate population, and the train header supplies the remap the slice
    must be written under.
    """
    val_reader = ShardReader(
        gate_set / "shards" / "val",
        manifest=gate_set / "data" / "pool" / "val.json",
        config=config,
        repo_root=gate_set,
    )
    val_reader.header.require_gate_population(where=str(gate_set / "shards" / "val"))
    index = json.loads(
        (gate_set / "shards" / "val" / shards_module.SEQUENCE_INDEX_NAME).read_text(
            encoding="utf-8"
        )
    )
    ids = frozenset(
        str(e["row_id"]) for key in ("sequences", "excluded") for e in index.get(key, ())
    )
    train_header = ShardHeader.from_json(
        json.loads((gate_set / "shards" / "train" / HEADER_NAME).read_text(encoding="utf-8"))
    )
    return ids, train_header.remap_hash, val_reader.header.shard_hash()


def check_slice_split(
    report_slice: ReportOnlySlice, *, by_split: dict[str, set[str]], gate_ids: frozenset[str]
) -> None:
    """Refuse a slice build whose split is not the slice in val and its base in train, or
    whose rows meet the gate val set or claim the needle suite's identity.

    ``by_split`` is the row ids of each split after dedupe and split; ``gate_ids`` every
    row id the gate val set's sequence index names (:func:`gate_val_row_ids`).
    """
    slice_ids = {f"qdm:{DEFECT_FAMILY_ID}:{r.example_id}" for r in report_slice.rows}
    strays = sorted(by_split.get("val", set()) - slice_ids)
    held = by_split.get(HELD_OUT, set())
    in_train = by_split.get("train", set()) & slice_ids
    if strays or held or in_train:
        raise SystemExit(
            f"the report-only slice's split is not slice rows in val and base rows in "
            f"train: val rows not of the slice {strays[:5]} ({len(strays)}), held-out rows "
            f"{len(held)}, slice rows in train {len(in_train)}"
        )
    overlap = sorted(slice_ids & gate_ids)
    if overlap:
        raise SystemExit(
            f"{len(overlap)} slice row(s) are rows of the gate val set (first five "
            f"{overlap[:5]}); a report-only slice never shares a row with a gate population"
        )
    # The needle suite is synthetic: every case is pool id "needle-suite" in a repo
    # "needle-suite/<case>" (qd_train.needle.needle_defect_row), whatever its size.
    needle_like = [
        r.example_id for r in report_slice.rows
        if r.pool_id == "needle-suite" or r.repo.startswith("needle-suite/")
    ]
    if needle_like:
        raise SystemExit(f"slice rows {needle_like[:5]} claim the needle suite's identity")


def defect_balance(
    rows: list[DataRow],
    *,
    refused: dict[str, str] | None = None,
    refused_slots: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """``code.defect_class``'s class balance over the rows whose CHOICE sequence is written.

    With ``refused`` (a census's ``refused_rows``) and ``refused_slots`` (its
    ``refused_slots``) this is the class balance that reaches the shard set: a row counts
    unless its choice slot wrote nothing, whether because the row was refused whole or the
    choice slot was refused on its own. A span-slot refusal leaves the class label in the
    set, so it does not move the balance; it is reported beside it, by class and reason,
    under ``slot_refused_by_class_and_reason``. A refusal that falls unevenly across classes
    moves the majority rate the trained head is judged against.
    """
    refused = refused or {}
    refused_slots = refused_slots or {}
    fam = [r for r in rows if r.family_id == DEFECT_FAMILY_ID]

    def label(r: DataRow) -> str:
        gold = next(g for g in r.gold if g.slot_name == DEFECT_CHOICE_SLOT)
        # A noul-corpus row's choice gold is the abstention, whose value is None.
        return NOUL if gold.is_noul else str(gold.value)

    kept = [
        r for r in fam
        if r.row_id not in refused and (r.row_id, DEFECT_CHOICE_SLOT) not in refused_slots
    ]
    classes = collections.Counter(label(r) for r in kept)
    out: dict[str, Any] = {
        "family": DEFECT_FAMILY_ID,
        "rows": len(kept),
        "of": len(fam),
        "repos": len({r.repo_key for r in kept}),
        "classes": dict(sorted(classes.items())),
        "languages": dict(
            sorted(collections.Counter(r.metadata["language"] for r in kept).items())
        ),
    }
    if classes:
        top, k = classes.most_common(1)[0]
        out["majority"] = {"class": top, "n": k, "rate": round(k / len(kept), 4)}
    if refused:
        by = collections.Counter(
            f"{label(r)}:{refused[r.row_id]}" for r in fam if r.row_id in refused
        )
        out["refused_by_class_and_reason"] = dict(sorted(by.items()))
    fam_ids = {r.row_id: r for r in fam}
    slot_by = collections.Counter(
        f"{label(fam_ids[row_id])}:{slot_name}:{reason}"
        for (row_id, slot_name), reason in refused_slots.items()
        if row_id in fam_ids
    )
    if slot_by:
        out["slot_refused_by_class_and_reason"] = dict(sorted(slot_by.items()))
    return out


def shard_sequences_metric(
    *, n_sequences: int, rows: list[DataRow], total_tokens: int
) -> TriState:
    """Sequences written, against the sequences the split's rows render: one per slot.

    Not against rows. Until ``code.defect_class`` every family had one slot, so sequences
    and rows were one number and ``n_total=rows`` held by coincidence; a two-slot family
    writes ~2 sequences per row and the pair became ``78643 of 46167`` -- refused by
    ``Ran`` as n > n_total, after the whole shard set had been written.
    """
    offered = sum(len(r.request.slots) for r in rows)
    return Ran(
        passed=True, value=n_sequences, n=n_sequences, n_total=offered,
        detail=(
            f"total_tokens={total_tokens}; {n_sequences} of {offered} slot sequences "
            f"offered by {len(rows)} rows were written"
        ),
    )


def remap_coverage(
    cen: Census, remap: RemapTable, *, split_name: str, built_from: str
) -> TriState:
    """How many rows of a split the remap can encode at all, when it was not built from them.

    The remap keeps every token the TRAIN rows use and nothing else, and
    :meth:`RemapTable.encode` raises on any other id rather than substituting an ``UNK``
    (``qd_train.remap``'s coverage policy, deliberately). So a row of another split that
    holds one token the train rows never used cannot be written, scored or served under
    that remap -- not scored badly, not scored at all. The plan's S2 gate is a loss on
    held-out sequences under the remap, and row af64957d measured parity only on sequences
    the remap was built from, because nothing had counted how many held-out rows the remap
    can reach.

    Counted over ``cen``, the same per-row work ``write_shards`` does, so a row the writer
    would refuse before tokenizing is not charged to the remap. Both populations are stated:
    the rows that tokenized, and the rows that came in.
    """
    if not cen.ids:
        return NotRun(
            reason=(
                f"no row of the {split_name} split tokenized ({cen.rows_in} in), so there "
                "is nothing to check the remap against"
            )
        )
    tokenized: set[str] = set()
    short: set[str] = set()
    missing: collections.Counter[int] = collections.Counter()
    tokens = 0
    for row_id, ids in zip(cen.id_rows, cen.ids, strict=True):
        tokenized.add(row_id)
        tokens += int(ids.size)
        dropped = ids[remap.old_to_new[ids] < 0]
        if dropped.size:
            short.add(row_id)
            missing.update(int(i) for i in dropped)
    encodable = len(tokenized) - len(short)
    return Ran(
        passed=not short,
        value=encodable,
        n=encodable,
        n_total=len(tokenized),
        detail=(
            f"{encodable} of {len(tokenized)} tokenized {split_name} row(s) use only ids the "
            f"{built_from} remap kept ({cen.rows_in} row(s) in, {cen.rows_in - len(tokenized)} "
            f"never tokenized). {len(short)} hold at least one dropped id: "
            f"{sum(missing.values())} of {tokens} tokens, {len(missing)} distinct ids. "
            "RemapTable.encode raises on each of those rows and has no UNK, so under this "
            "remap they cannot be written, scored or served."
        ),
    )


def byte_fallback_cost(
    cen: Census,
    remap: RemapTable,
    *,
    byte_ids: frozenset[int],
    byte_lengths: Callable[[Iterable[int]], dict[int, int]],
    split_name: str,
) -> TriState:
    """What a lossless byte fallback would add to a split the remap cannot encode.

    GAP-REMAP-CANNOT-ENCODE-THE-ROWS-IT-WAS-NOT-BUILT-FROM leaves the choice of fix to a
    human, and this prices one option on the same rows: keep the 256 byte tokens and spell
    every dropped token in them. The count is an UPPER bound -- a fallback that re-segments
    into the longest kept pieces is never longer than one that spells single bytes -- and
    it says how many of the byte tokens the remap would have to add.
    """
    if not cen.ids:
        return NotRun(
            reason=f"no row of the {split_name} split tokenized ({cen.rows_in} in)"
        )
    tokens = 0
    dropped: collections.Counter[int] = collections.Counter()
    for ids in cen.ids:
        tokens += int(ids.size)
        dropped.update(int(i) for i in ids[remap.old_to_new[ids] < 0])
    lengths = byte_lengths(dropped)
    extra = sum((lengths[i] - 1) * n for i, n in dropped.items())
    unkept = sum(1 for i in byte_ids if remap.old_to_new[i] < 0)
    # `value` is the tokens a fallback adds; the pair is the tokens it re-spells, of all.
    return Ran(
        passed=True,
        value=extra,
        n=sum(dropped.values()),
        n_total=tokens,
        detail=(
            f"spelling the {sum(dropped.values())} dropped token(s) of the {split_name} "
            f"split in single bytes adds at most {extra} token(s) to its {tokens} "
            f"({extra / tokens:.2%}); {unkept} of the 256 byte tokens are not in this remap "
            "and a fallback would add them. An upper bound: re-segmenting into the longest "
            "kept pieces is never longer."
        ),
    )


# -- the run ----------------------------------------------------------------------------


def _default_decode_survives(
    rows: list[DataRow], *, tok: RealTokenizer, config: DataConfig
) -> TriState:
    """Would ``decode=tokenizer.decode`` -- the obvious call -- pass the writer's check?

    Run over the first span row that projects at all, so the answer is about the decode
    argument rather than about a row that was going to be refused anyway. ``NotRun`` when
    no such row exists: a corpus with no usable span row says nothing about decode.
    """
    for row in rows:
        try:
            specs = training_texts(row, seed=config.seed)
        except (UnencodableGold, QdRefusal):
            continue
        for spec in specs:
            if spec.line_char_starts is None:
                continue
            where = f"row {row.row_id!r} slot {spec.slot_name!r}"
            try:
                ids = shards_module._tokenize_checked(tok.tokenize, spec.text, where=where)
                shards_module._span_token_positions(
                    spec, ids, token_offsets=tok.offsets,
                    decode=tok.decode_default_kwargs, where=where,
                )
            except ShardContractViolation as exc:
                return Ran(
                    passed=False, value=row.row_id, n=0, n_total=1,
                    detail=f"refused with: {exc}"[:600],
                )
            except UnencodableGold:
                continue
            return Ran(
                passed=True, value=row.row_id, n=1, n_total=1,
                detail=(
                    "tokenizer.decode with no kwargs satisfies all three statements "
                    "_assert_spans_decode_to_their_text makes, so a caller need not know "
                    "to pass clean_up_tokenization_spaces=False"
                ),
            )
    return NotRun(
        reason=(
            "no span row in this split projected to token positions, so whether the "
            "default decode would have been accepted was never exercised"
        )
    )


def _write_manifests(
    manifests: dict[str, Any], out: Path, *, allow_not_run: bool
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name, manifest in manifests.items():
        directory = out / "data" / (HELD_OUT if name == HELD_OUT else "pool")
        path = directory / f"{name}.json"
        manifest.write(path, allow_not_run=allow_not_run)
        paths[name] = path
    return paths


def _read_back(reader: ShardReader, *, tok: RealTokenizer, remap: RemapTable) -> dict[str, Any]:
    """Read every sequence back and re-derive what the shard claims about it.

    The token round-trip goes back through the remap's ``new_to_old`` rather than through
    the ids the writer held, so it checks the bytes on disk rather than a variable.
    """
    findings: dict[str, Any] = {
        "sequences": len(reader),
        "batches": 0,
        "rows_in_batches": 0,
        "span_rows": 0,
        "gold_off_candidate": 0,
        "candidate_in_padding": 0,
        "target_not_before_last": 0,
        "tail_not_one_letter": 0,
        "decode_mismatch": 0,
    }
    for index in range(len(reader)):
        new_ids = reader.sequence(index)
        old_ids = remap.new_to_old[new_ids]
        text = tok.decode(old_ids)
        if not text:
            findings["decode_mismatch"] += 1
        # The convention training_texts documents: target_index is the token before the
        # last, and the last token is the answer letter alone. Checked against the real
        # tokenizer, because in byte space it cannot fail.
        if int(reader._target_index[index]) != int(new_ids.size) - 2:
            findings["target_not_before_last"] += 1
        tail = tok.decode(old_ids[-1:])
        if len(tail) != 1 or not tail.isalpha():
            findings["tail_not_one_letter"] += 1

    for batch in reader.batches(batch_tokens=1 << 16, seed=7, epoch=0):
        findings["batches"] += 1
        findings["rows_in_batches"] += int(batch.tokens.shape[0])
        if batch.span_target is None:
            continue
        for r in range(batch.tokens.shape[0]):
            if int(batch.slot_kind[r]) != SLOT_SPAN:
                continue
            findings["span_rows"] += 1
            mask = batch.line_starts[r]
            real = int(batch.lengths[r])
            if bool(mask[real:].any()):
                findings["candidate_in_padding"] += 1
            start, end = int(batch.span_target[r, 0]), int(batch.span_target[r, 1])
            if start >= 0 and (not mask[start] or not mask[end]):
                findings["gold_off_candidate"] += 1
    return findings


def _artifact_digest(out: Path) -> dict[str, str]:
    """What a later reader could tell about this shard set from its files."""
    header = json.loads((out / HEADER_NAME).read_text(encoding="utf-8"))
    coverage = json.loads((out / COVERAGE_NAME).read_text(encoding="utf-8"))
    header.pop("created_at", None)
    digest = {
        "header_without_created_at": json.dumps(header, sort_keys=True),
        "coverage": json.dumps(coverage, sort_keys=True),
    }
    span_check = out / SPAN_CHECK_NAME
    # Absent on a shard set written before this file existed, which is itself the answer
    # rather than a reason to skip the comparison.
    digest["span_check"] = (
        span_check.read_text(encoding="utf-8") if span_check.exists() else "<absent>"
    )
    return digest


@dataclass
class Measured:
    """What the run measured, in the shape a ledger row carries it.

    Every entry is a ``TriState``, so a stage that could not run is recorded as ``NotRun``
    and never as a zero that reads like a pass.
    """

    metrics: dict[str, TriState]
    gates: dict[str, TriState]
    data_snapshot_hash: str
    tokenizer_hash: str
    notes: str
    #: From :func:`quick_reason_for`, because only the run knows which corpus it read.
    quick_reason: str


# -- the general families, from the approved download ------------------------------------

#: A fetch record is a short JSON list; a file this large is not one.
MAX_FETCH_RECORD_BYTES = 1 << 20
#: Per-line bound for the general caches. SQuAD's longest train context is ~25 KB; a line
#: forty times that is not a row.
GENERAL_MAX_ROW_BYTES = 1 << 20
#: Per-file row bound. SQuAD v2 train, the largest file, is 130,319 rows.
DEFAULT_GENERAL_MAX_ROWS = 200_000
#: The bound this tool passes to build_mixture's consistency pass, stated rather than
#: inherited. qd_data.mixture.DEFAULT_MAX_CONSISTENCY_ROWS (250,000) is a rendering-
#: cost bound for callers that render nothing else; this tool renders every row again
#: in stage 3, so the cost argument does not apply here. At the default, the
#: 2026-09-29 corpus (315,239 rows with the general families) was NotRun, and 42
#: contradictory sequences reached write_shards unremoved. Recorded in the recipe:
#: it decides which rows exist.
PIPELINE_MAX_CONSISTENCY_ROWS = 1_000_000
#: The vocabulary policy. ``full`` keeps every tokenizer id (qd_train.remap.full_vocab_remap):
#: a served model is sent text no corpus was counted over, and the corpus-built remap
#: refuses 608 of 2,210 held-out rows of the phase-3 set (row d849d700). Decided (c) on
#: 2026-09-29, so it is the default; ``corpus`` is the older remap over the written rows.
VOCAB_FULL = "full"
VOCAB_CORPUS = "corpus"
VOCAB_POLICIES = (VOCAB_FULL, VOCAB_CORPUS)


def _pipeline_cost(env_device: str, args: argparse.Namespace) -> CostEstimate | None:
    """``None`` on a local device; on a rented one, the priced ``CostEstimate``.

    ``env_device`` is ``Environment.detect``'s string (``"mps"``, ``"cpu"``, or
    ``"cuda:<n>x<name>"``). ``run_cost`` imports torch, so it is imported here, on the rented
    branch only: the Mac and the torch-free gate never reach it.
    """
    kind = env_device.split(":", 1)[0]
    if kind in CostEstimate.LOCAL_DEVICES:
        return None
    from run_cost import n_gpus_for_device

    return CostEstimate.for_device(
        cap=WallClockCap(cap_s=args.wall_clock_cap_s), device=kind,
        n_gpus=n_gpus_for_device(kind), usd_per_hour=args.usd_per_hour,
        instance=args.instance,
    )


def checkpoint_vocab_rows(*, tokenizer_len: int, model: str = MODEL) -> int:
    """The embedding rows of ``model``'s checkpoint, read from its own config.

    ``--vocab full`` keeps every one of them, not only the tokenizer's ids: Qwen3.5 pads its
    248,077 ids to 248,320 rows, and a remap sized to the tokenizer slices those 243 rows off,
    so a trained checkpoint no longer matches the ``config.json`` it is served under
    (GAP-EXPORT-FULL-VOCAB-CHECKPOINT-IS-243-ROWS-SHORT-OF-THE-CONFIG). Sized to the
    checkpoint, ``remap_text_tower`` is a no-op and nothing downstream re-pads anything.
    """
    try:
        from transformers import AutoConfig
    except ModuleNotFoundError:
        raise SystemExit(
            "transformers is not importable from this interpreter; run this with "
            "/Users/bharath/.venvs/ml/bin/python."
        ) from None
    config = AutoConfig.from_pretrained(model)
    text = getattr(config, "text_config", None) or config
    rows = getattr(text, "vocab_size", None)
    if not isinstance(rows, int) or rows <= 0:
        raise SystemExit(f"{model}'s config states no usable vocab_size ({rows!r})")
    if rows < tokenizer_len:
        raise SystemExit(
            f"{model}'s checkpoint has {rows} embedding rows but its tokenizer has "
            f"{tokenizer_len} ids; a token id past the last row cannot be embedded"
        )
    return rows


def infer_model_architecture(model: str) -> str:
    """Return the ``ShardHeader.model_architecture`` contract for ``model``.

    Returns ``"hybrid_gdn"`` for the default ``Qwen/Qwen3.5-2B-Base`` so newly written v7
    shards declare an explicit architecture. For any other model (e.g. ``Qwen/Qwen3-8B``),
    inspects its config, refuses MoE/sparse architectures, and returns ``"dense"`` when there
    are zero linear-attention layers or ``"hybrid_gdn"`` otherwise.
    """
    if model == MODEL:
        return "hybrid_gdn"
    try:
        from transformers import AutoConfig
    except ModuleNotFoundError:
        raise SystemExit(
            "transformers is not importable from this interpreter; run this with "
            "/Users/bharath/.venvs/ml/bin/python."
        ) from None
    config = AutoConfig.from_pretrained(model)
    raw = config.to_dict() if hasattr(config, "to_dict") else {}
    try:
        validate_dense_model_config(raw, where=model)
    except CheckpointRefused as exc:
        raise SystemExit(str(exc)) from exc
    text = getattr(config, "text_config", None) or config
    layer_types = list(getattr(text, "layer_types", None) or [])
    if any(t == "linear_attention" for t in layer_types):
        return "hybrid_gdn"
    return "dense"
#: The datasets a fetch record may name, and the source each becomes.
GENERAL_DATASETS = frozenset(
    {"cais/mmlu", "tau/commonsense_qa", "clinc/clinc_oos", "rajpurkar/squad_v2"}
)


@dataclass(frozen=True)
class GeneralLoad:
    """The general-family rows read from a fetch record's caches, every file sha-checked."""

    raw: dict[str, list[RawRow]]
    clinc_domain_map: ClincDomainMap | None
    #: ``{jsonl path: {"dataset", "rows", "sha256"}}`` for the ledger recipe.
    files: dict[str, dict[str, Any]]
    capped: tuple[str, ...]
    record_sha256: str
    #: ``{jsonl path: reason}`` for record files whose split
    #: ``qd_data.loaders.REFUSED_READS`` refuses to read.
    refused_reads: dict[str, str]


def fetch_record_entries(
    record: Path,
    *,
    allowed_datasets: frozenset[str] | None = None,
) -> tuple[bytes, list[dict[str, Any]]]:
    """``(raw bytes, entries)`` of a fetch record, bounded and shape-checked, nothing read.

    Every entry must be an object naming one of ``allowed_datasets`` (defaults to
    :data:`GENERAL_DATASETS` union ``qd_data.sources.BENCHMARK_TARGET_SPLITS``). The one
    parser of the record's outer shape: :func:`general_rows` reads the caches through it,
    ``containment_scan.benchmark_target_sets`` reads benchmark target splits through it, and
    ``real_ft_run`` asks it which datasets a record supplies before a rebuild starts.
    """
    if allowed_datasets is None:
        from qd_data.sources import BENCHMARK_TARGET_SPLITS

        allowed: frozenset[str] = frozenset(GENERAL_DATASETS) | frozenset(BENCHMARK_TARGET_SPLITS)
    else:
        allowed = allowed_datasets
    raw_bytes = record.read_bytes()
    if len(raw_bytes) > MAX_FETCH_RECORD_BYTES:
        raise SystemExit(f"{record}: {len(raw_bytes)} bytes is not a fetch record")
    entries = json.loads(raw_bytes)
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"{record}: a fetch record is a non-empty JSON list")
    for entry in entries:
        if not isinstance(entry, dict):
            raise SystemExit(f"{record}: every fetch record entry is a JSON object")
        dataset = str(entry.get("dataset"))
        if dataset not in allowed:
            raise SystemExit(
                f"{record}: dataset {dataset!r} is not one of {sorted(allowed)}"
            )
    return raw_bytes, entries


def general_rows(record: Path, *, max_rows_per_file: int = DEFAULT_GENERAL_MAX_ROWS) -> GeneralLoad:
    """Read every cache a fetch record names, refusing anything the record does not vouch for.

    Each ``jsonl`` must sit under the record's own directory (the cache root), hash to the
    record's ``jsonl_sha256`` and hold the record's ``rows``; CLINC's ``intent_names.json``
    must hold ``n_intent_names`` names; the CLINC domain map is read through
    ``qd_data.general.load_clinc_domains``, which checks its own pinned sha256. Any mismatch
    stops the run: a corpus the record does not describe is not the approved download.
    """
    raw_bytes, entries = fetch_record_entries(record)
    root = record.parent.resolve()
    out: dict[str, list[RawRow]] = {}
    files: dict[str, dict[str, Any]] = {}
    capped: list[str] = []
    refused_reads: dict[str, str] = {}
    for entry in entries:
        dataset = str(entry["dataset"])
        if dataset not in GENERAL_DATASETS:
            # Held-out-only code/security benchmark targets in the fetch record are never read
            # as training rows; containment_scan.benchmark_target_sets reads and verifies them.
            continue
        path = Path(str(entry["jsonl"])).resolve()
        if not path.is_relative_to(root):
            raise SystemExit(f"{record}: {path} is outside the cache root {root}")
        found = sha256_file(path)
        if found != entry["jsonl_sha256"]:
            raise SystemExit(
                f"{path}: sha256 {found} but the fetch record says {entry['jsonl_sha256']}; "
                "the cache is not the approved download"
            )
        rows, hit = read_jsonl(path, limit=max_rows_per_file, max_row_bytes=GENERAL_MAX_ROW_BYTES)
        if hit:
            capped.append(dataset)
        elif len(rows) != int(entry["rows"]):
            raise SystemExit(f"{path}: {len(rows)} rows but the fetch record says {entry['rows']}")
        split_name = path.stem
        why = REFUSED_READS.get((dataset, split_name))
        if why is not None:
            # Fetched, sha-checked and not read: the licence covers the source but not
            # this split (e.g. CommonsenseQA's unlabelled test). Counted, never parsed.
            refused_reads[str(path)] = why
            continue
        parsed: list[RawRow]
        if dataset == "cais/mmlu":
            parsed = [parse_mmlu(r, index=i, split_name=split_name) for i, r in enumerate(rows)]
        elif dataset == "tau/commonsense_qa":
            parsed = [parse_csqa(r, index=i, split_name=split_name) for i, r in enumerate(rows)]
        elif dataset == "clinc/clinc_oos":
            names = json.loads((path.parent / "intent_names.json").read_text(encoding="utf-8"))
            if len(names) != int(entry["n_intent_names"]):
                raise SystemExit(
                    f"{path.parent}/intent_names.json holds {len(names)} names but the fetch "
                    f"record says {entry['n_intent_names']}"
                )
            parsed = [
                parse_clinc(r, index=i, label_names=names, split_name=split_name)
                for i, r in enumerate(rows)
            ]
        else:
            parsed = [parse_squad(r, index=i) for i, r in enumerate(rows)]
        out.setdefault(dataset, []).extend(parsed)
        files[str(path)] = {"dataset": dataset, "rows": len(parsed), "sha256": found}
    domain_map: ClincDomainMap | None = None
    if "clinc/clinc_oos" in out:
        domain_map = load_clinc_domains(
            root / "clinc__oos-eval" / CLINC_DOMAINS_COMMIT / "domains.json"
        )
    return GeneralLoad(
        raw=out, clinc_domain_map=domain_map, files=files,
        capped=tuple(sorted(set(capped))),
        record_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        refused_reads=refused_reads,
    )


def corpus_identity(
    *, rev: str, max_pairs: int, commitpackft: Path | None, defect_class: Path | None,
    defect_max_rows: int | None, repo_history: bool = True,
    general_record: Path | None = None, general_max_rows: int | None = None,
    defect_noul: Path | None = None, decisions_pool: Path | None = None,
    drop_before_dedupe: Path | None = None,
) -> dict[str, object]:
    """What this pipeline's corpus inputs are -- equally, what ``real_ft_run.ft_splits`` was
    called with -- as an attestation records them. The one owner: the replay attestation
    (``real_ft_run.replay_corpus_identity``, which delegates here) and the containment
    attestation (``qd_train.exclusions.containment_corpus``) both name the corpus with it,
    and this module checks an exclusion list against it without importing the trainer.
    ``repo_history`` is named only when False, and the general record only when given, so
    every attestation written before either existed still matches. The record is named by
    its sha256, as the pipeline's recipe names it."""
    if general_record is None and general_max_rows is not None:
        raise ValueError("general_max_rows without general_record read nothing")
    general: dict[str, object] = {}
    if general_record is not None:
        general = {
            "general_record_sha256": hashlib.sha256(general_record.read_bytes()).hexdigest(),
            "general_max_rows": (
                DEFAULT_GENERAL_MAX_ROWS if general_max_rows is None else general_max_rows
            ),
        }
    return {
        "rev": rev,
        "max_pairs": max_pairs,
        "commitpackft": None if commitpackft is None else commitpackft.name,
        "defect_class": None if defect_class is None else defect_class.name,
        "defect_max_rows": defect_max_rows,
        **({} if repo_history else {"repo_history": False}),
        **general,
        # Named by its examples' sha256, and only when given, so every attestation written
        # before it still matches: a corpus with the noul rows is not the corpus without.
        **(
            {} if defect_noul is None else {
                "defect_noul_examples_sha256": str(json.loads(
                    (defect_noul / "manifest.json").read_text(encoding="utf-8")
                )["examples_sha256"]),
            }
        ),
        # The general-decision pool, the same way: named only when given. With it, the
        # containment scope over its families (decisions_pool_scope).
        **({} if decisions_pool is None else decisions_pool_scope(decisions_pool)),
        # The pre-dedupe drop list, by its sha256, only when given: the rows it removes
        # before dedupe change which rows survive, so a scan of the corpus without it is
        # another corpus's (qd_train.exclusions.drop_before_dedupe).
        **pre_dedupe_drops_identity(drop_before_dedupe),
    }


def decisions_pool_scope(decisions_pool: Path) -> dict[str, object]:
    """A general-decision pool as a corpus names it: its examples' sha256, and the families
    whose same-family containment pairs are not enforced -- every family the pool holds, read
    from its manifest's ``text_bytes_by_family``, byte-sorted (Fable's ruling of 2026-10-03,
    ratified by the human, ``AUDIT/finalize-2026-10-03/containment-scope-ruling-2026-10-03.md``:
    the pool's rows share task templates and rule prose within a family, so word 8-gram
    containment between two rows of one family measures the template; the pool's own split
    checks govern its train/val hygiene). Pairs across families stay enforced. Because the
    scope is part of the corpus, a containment attestation made without it (or for other
    families) does not match this build's corpus and its exclusion list is refused."""
    manifest = json.loads((decisions_pool / "manifest.json").read_text(encoding="utf-8"))
    families = manifest.get("text_bytes_by_family")
    if not isinstance(families, dict) or not families or not all(
        isinstance(f, str) and f for f in families
    ):
        raise SystemExit(
            f"{decisions_pool}/manifest.json: text_bytes_by_family names no families; the "
            "containment scope is read from it"
        )
    return {
        "decisions_pool_examples_sha256": str(manifest["examples_sha256"]),
        SAME_FAMILY_SCOPE_KEY: sorted(families, key=lambda f: f.encode("utf-8")),
    }


#: What ``tools/replay_decontam.py --hits-out`` names as its writer (its ``HITS_TOOL``). Spelled
#: here rather than imported: that tool imports ``real_ft_run``, and this one stays light.
REPLAY_HITS_TOOL: Final[str] = "tools/replay_decontam.py --hits-out"


def read_replay_exclude(path: Path) -> frozenset[str]:
    """The identity keys a ``--hits-out`` hit list names, for ``--replay-exclude``.

    Refused unless the file is such a list, and unless its ``identity_keys`` are exactly the
    keys its pairs carry: a hand-edited list is not the decontamination's finding.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"--replay-exclude {path}: unreadable ({exc})") from exc
    if not isinstance(raw, dict) or raw.get("tool") != REPLAY_HITS_TOOL:
        raise SystemExit(
            f"--replay-exclude {path} is not a hit list written by {REPLAY_HITS_TOOL!r}"
        )
    keys = raw.get("identity_keys")
    pairs = raw.get("pairs")
    if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys) or not isinstance(
        pairs, list
    ):
        raise SystemExit(f"--replay-exclude {path}: identity_keys and pairs must be lists")
    from_pairs = {str(p["identity_key"]) for p in pairs}
    if set(keys) != from_pairs or len(keys) != len(set(keys)):
        raise SystemExit(
            f"--replay-exclude {path}: its identity_keys ({len(keys)}) and the keys its pairs "
            f"carry ({len(from_pairs)}) disagree; refusing a list its own pairs do not support"
        )
    return frozenset(keys)


def split_off_replay(
    split_report: SplitReport, *, seed: int, exclude: frozenset[str] = frozenset()
) -> tuple[SplitReport, SplitReport, ReplayPartition]:
    """``(gold_report, replay_report, partition)``: the replay slice as its own split report.

    ``qd_data.general.partition_replay`` marks a deterministic share of the replay
    families' TRAIN rows replay-only. Those leave the gold train split -- a row both
    gold-trained and replay-trained is the case the partition exists to prevent -- and
    become a train-only report of their own, so each gets its own manifest and its own
    shard set (``write_shards(replay=True)``). val and held-out are untouched.

    ``exclude`` (``--replay-exclude``) names identity keys the decontamination found in the
    replay slice. They go to ``partition.excluded_rows``: neither replayed nor gold-trained.
    Only replay-drawn keys are accepted -- the J6(a) plan's option (a) -- so the gold train
    is exactly the one without ``exclude``, which ``tools/real_ft_run.py``'s
    ``--replay-partition`` rebuild (this function, called without it) reproduces. A key the
    draw puts on the gold side is refused: excluding it would change the gold train.
    """
    train = list(split_report.rows_by_split.get("train", ()))
    general_train = [r for r in train if r.family_id in REPLAY_FAMILIES]
    part = partition_replay(general_train, seed=seed)
    if exclude:
        gold_side = sorted(exclude & {r.identity_key for r in part.gold_rows})
        if gold_side:
            raise SystemExit(
                f"--replay-exclude names {len(gold_side)} key(s) this build draws as gold, "
                f"first {gold_side[:3]}: only replay-drawn rows may be excluded, or the gold "
                "train would differ from the one the trainer's --replay-partition rebuilds"
            )
        plain_gold = part.gold_rows
        part = partition_replay(general_train, seed=seed, contaminated_identity_keys=exclude)
        if part.gold_rows != plain_gold:
            raise SystemExit("--replay-exclude moved a gold row; the partition is not keyed")
    drawn = {r.row_id for r in general_train}
    gold_train = tuple(r for r in train if r.row_id not in drawn) + part.gold_rows
    gold = dataclasses.replace(
        split_report, rows_by_split={**split_report.rows_by_split, "train": gold_train}
    )
    replay = dataclasses.replace(
        split_report,
        rows_by_split={"train": part.replay_rows, "val": (), HELD_OUT: ()},
    )
    return gold, replay, part


#: The environment variable naming the ``qd-prep`` binary (``crates/qd-prep``) that
#: :func:`native_minhash` runs. An absolute path, never searched for: the aarch64 box has no
#: Rust toolchain, so its binary is cross-built on the Mac and copied there, and which file
#: runs is the operator's statement rather than this tool's guess.
PREP_BIN_ENV: Final[str] = "QD_PREP_BIN"
#: Seconds one ``qd-prep minhash`` call may take. The phase-3 rebuild's ~50k sets take about a
#: second on the Mac's 18 cores; ten minutes is a hang, not a slow host.
PREP_TIMEOUT_S: Final[float] = 600.0
#: Sets re-signed by the Python reference after every native call -- this many from each end
#: of the batch -- and compared bit for bit. A binary whose arithmetic drifted is refused on
#: the run's own data, not only in the parity test.
NATIVE_MINHASH_CANARIES: Final[int] = 4
#: Keys the reference re-bands after every native LSH call: this many from each end of the
#: request, with both keys of this many pairs from each end of the reply. The pairs the native
#: call found among those keys must be exactly the pairs the reference finds among them.
NATIVE_LSH_CANARIES: Final[int] = 4
_PREP_REQUEST_MAGIC: Final[bytes] = b"QDPMHIN1"
_PREP_REPLY_MAGIC: Final[bytes] = b"QDPMHOK1"
_LSH_REQUEST_MAGIC: Final[bytes] = b"QDPLSIN1"
_LSH_REQUEST_MAGIC_V2: Final[bytes] = b"QDPLSIN2"
_LSH_REPLY_MAGIC: Final[bytes] = b"QDPLSOK1"
_LSH_REQUEST_MAGIC_V3: Final[bytes] = b"QDPLSIN3"
#: The largest --max-candidate-pairs: qd-prep lsh's MAX_PAIRS (crates/qd-prep/src/lsh.rs).
MAX_CANDIDATE_PAIRS_FLAG: Final[int] = 1 << 28
_LSH_REPLY_MAGIC_V2: Final[bytes] = b"QDPLSOK2"
_PREP_BUILD: Final[str] = (
    "build it with `cargo build --release -p qd-prep` (target/release/qd-prep) on the Mac, or "
    "cross-build it for the aarch64 box with `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="
    "/Users/bharath/qd-campaign/sysroot-aarch64-linux-gnu/link.sh "
    "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS='-C linker-flavor=gcc' cargo build "
    "--release -p qd-prep --bin qd-prep --target aarch64-unknown-linux-gnu --target-dir "
    f"/Users/bharath/qd-campaign/target-aarch64-linux`, and set {PREP_BIN_ENV} to its "
    "absolute path"
)


def _run_prep(binary: Path, command: str, parts: Iterable[Any]) -> bytes:
    """``binary command --input REQUEST --output REPLY`` over ``parts`` (bytes-like); the reply.

    A missing or relative binary, one that cannot run, a timeout and a non-zero exit are
    refusals; the reply's content is the caller's to check.
    """
    if not binary.is_absolute() or not binary.is_file():
        raise SystemExit(
            f"{PREP_BIN_ENV}={binary} is not an absolute path to a file; {_PREP_BUILD}"
        )
    with tempfile.TemporaryDirectory(prefix=f"qd-prep-{command}-") as tmp:
        request, reply_path = Path(tmp) / "request.bin", Path(tmp) / "reply.bin"
        with request.open("wb") as fh:
            fh.writelines(parts)
        cmd = [str(binary), command, "--input", str(request), "--output", str(reply_path)]
        try:
            done = subprocess.run(
                cmd, capture_output=True, text=True, timeout=PREP_TIMEOUT_S, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise SystemExit(
                f"{binary} {command} ran past {PREP_TIMEOUT_S:.0f} s and was killed"
            ) from exc
        except OSError as exc:
            raise SystemExit(
                f"{binary} could not be run ({exc}) -- built for another platform?; {_PREP_BUILD}"
            ) from exc
        if done.returncode != 0:
            raise SystemExit(
                f"{binary} {command} exited {done.returncode}: {done.stderr.strip()[-2000:]}"
            )
        return reply_path.read_bytes()


def _prep_signature_matrix(
    binary: Path, sets: list[frozenset[bytes]], reference: Any
) -> np.ndarray:
    """``reference.signature(s)`` for every ``s`` in ``sets``, computed by ``qd-prep minhash``,
    as one ``(len(sets), num_perm)`` uint64 array.

    ``reference`` is the ``qd_data.minhash.MinHasher`` whose permutation family (``_a``,
    ``_b``, ``_key``) is handed over as numbers, so the derivation has one owner. Everything
    about the reply is checked -- magic, permutation count, document count, exact length --
    and anything else is a refusal: a reply shorter than its request would sign a prefix.
    """
    k = int(reference.num_perm)
    key = bytes(reference._key)
    parts = [
        _PREP_REQUEST_MAGIC, struct.pack("<II", k, len(key)), key,
        struct.pack(f"<{k}Q", *reference._a), struct.pack(f"<{k}Q", *reference._b),
        struct.pack("<Q", len(sets)),
    ]
    for shingles in sets:
        items = list(shingles)
        parts.append(struct.pack(f"<I{len(items)}I", len(items), *map(len, items)))
        parts.append(b"".join(items))
    reply = _run_prep(binary, "minhash", parts)
    header = len(_PREP_REPLY_MAGIC) + 4 + 8
    if len(reply) < header or reply[: len(_PREP_REPLY_MAGIC)] != _PREP_REPLY_MAGIC:
        raise SystemExit(f"{binary} wrote a reply that is not a {_PREP_REPLY_MAGIC!r} file")
    got_k, got_n = struct.unpack_from("<IQ", reply, len(_PREP_REPLY_MAGIC))
    if (got_k, got_n) != (k, len(sets)) or len(reply) != header + got_n * got_k * 8:
        raise SystemExit(
            f"{binary} replied {got_n} signatures of {got_k} values in {len(reply)} bytes; "
            f"{len(sets)} of {k} were asked for, so the reply is not this request's"
        )
    return np.frombuffer(reply, dtype="<u8", offset=header).reshape(got_n, got_k)


def _prep_signatures(
    binary: Path, sets: list[frozenset[bytes]], reference: Any
) -> list[tuple[int, ...]]:
    """:func:`_prep_signature_matrix` as the reference's type: one tuple of ints per set."""
    return [tuple(row) for row in _prep_signature_matrix(binary, sets, reference).tolist()]


@dataclass(frozen=True)
class NativePairs:
    """One ``qd-prep lsh`` reply: the pairs, in the order the reference adds them, and
    whether the bound stopped the search."""

    ordered: tuple[tuple[str, str], ...]
    pairs: frozenset[tuple[str, str]]
    truncated: bool


@dataclass(frozen=True)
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
    binary: Path, keys: list[str], banded: np.ndarray, *, bands: int, rows: int, max_pairs: int,
    min_agreement_permille: int = 0,
) -> NativePairs:
    """``qd_data.minhash.candidate_pairs`` over ``keys``, computed by ``qd-prep lsh``.

    ``banded[i]`` is the first ``bands * rows`` values of ``keys[i]``'s signature -- all the
    reference reads. With ``min_agreement_permille`` (v6's prefilter, ``BandConfig``) the request
    is a ``QDPLSIN2`` carrying it; without, the ``QDPLSIN1`` request v5 sent, byte for byte.
    Keys go over as UTF-8 with ``surrogatepass``, which keeps Python's
    code-point order bytewise (``crates/qd-prep/src/lsh.rs``). The reply is checked in full:
    magic, flag, exact length, every index in range, every pair ``(lo, hi)`` with ``lo < hi``,
    no pair twice, and a pair count that is the bound plus one exactly when it says truncated.
    """
    n, width = len(keys), bands * rows
    if banded.shape != (n, width) or banded.dtype != np.uint64:
        raise SystemExit(
            f"qd-prep lsh was handed a {banded.dtype} {banded.shape} signature block for {n} "
            f"keys of {width} banded values"
        )
    encoded = [key.encode("utf-8", "surrogatepass") for key in keys]
    header = (
        [_LSH_REQUEST_MAGIC_V2, struct.pack("<IIIQQ", bands, rows, min_agreement_permille,
                                            max_pairs, n)]
        if min_agreement_permille
        else [_LSH_REQUEST_MAGIC, struct.pack("<IIQQ", bands, rows, max_pairs, n)]
    )
    parts = [
        *header,
        np.fromiter(map(len, encoded), dtype="<u4", count=n), b"".join(encoded),
        np.ascontiguousarray(banded, dtype="<u8"),
    ]
    reply = _run_prep(binary, "lsh", parts)
    header = len(_LSH_REPLY_MAGIC) + 1 + 8
    if len(reply) < header or reply[: len(_LSH_REPLY_MAGIC)] != _LSH_REPLY_MAGIC:
        raise SystemExit(f"{binary} wrote a reply that is not a {_LSH_REPLY_MAGIC!r} file")
    flag, n_pairs = struct.unpack_from("<BQ", reply, len(_LSH_REPLY_MAGIC))
    if flag not in (0, 1) or len(reply) != header + n_pairs * 8:
        raise SystemExit(
            f"{binary} replied flag {flag} and {n_pairs} pairs in {len(reply)} bytes, which is "
            "not a qd-prep lsh reply"
        )
    truncated = flag == 1
    if n_pairs > max_pairs + 1 or truncated != (n_pairs == max_pairs + 1):
        raise SystemExit(
            f"{binary} replied {n_pairs} pairs, truncated={truncated}, under a bound of "
            f"{max_pairs}: the reference stops at the bound plus one, and only there"
        )
    index = np.frombuffer(reply, dtype="<u4", offset=header).reshape(n_pairs, 2)
    if n_pairs and int(index.max()) >= n:
        raise SystemExit(f"{binary} replied a key index past the {n} keys it was sent")
    ordered = tuple((keys[lo], keys[hi]) for lo, hi in index.tolist())
    if not all(lo < hi for lo, hi in ordered):
        raise SystemExit(f"{binary} replied a pair that is not (lo, hi) in key order")
    pairs = frozenset(ordered)
    if len(pairs) != n_pairs:
        raise SystemExit(f"{binary} replied {n_pairs} pairs of which {len(pairs)} are distinct")
    return NativePairs(ordered=ordered, pairs=pairs, truncated=truncated)


#: Distinct shingle sets whose bytes are held at once while the block signs: they go to one
#: ``qd-prep minhash`` call and are dropped. The block's peak is this many sets' shingles plus
#: compact per-set arrays (8 bytes per shingle, 1 KiB per signature), not every set's shingles as
#: Python ``bytes`` (116 to 160 bytes each, measured 2026-10-21). 10,000 sets are about 0.6 GiB at
#: the LoRA-2B v6 corpus's ~400 shingles per set; one call per batch is one process spawn.
NATIVE_MINHASH_BATCH_SETS: Final[int] = 10_000
MAX_NATIVE_MINHASH_BATCH_SETS: Final[int] = 1_000_000


class PackedShingles:
    """A shingle set held as the sorted 64-bit ``hash`` of each shingle, with the matrix row of
    its signature (``-1`` for the empty set, which has none).

    It stands in for the ``frozenset[bytes]`` of ``qd_data.minhash.shingle`` inside a
    :func:`native_minhash` block, where the only things ``qd_data`` does with a shingle set are
    test it for emptiness, hand it to ``MinHasher.signature`` and take ``exact_jaccard`` of two.
    The block answers the last two. It holds the hashes, not the shingles, so iterating one is a
    ``TypeError`` rather than a silently empty set. ``hash(bytes)`` is the interpreter's keyed
    hash: it is the same for equal bytes for the life of the process, which is the block's, and
    is never stored or compared across processes.

    Hash collisions are treated by kind. One inside a set is refused when the set is packed. One
    between two DIFFERENT sets that makes their whole packed forms equal would silently merge them,
    so the block keeps a content digest per distinct set (blake2b-128 over its sorted shingle
    bytes) and refuses when an equal packed form has another digest. What nothing detects is a
    collision between single shingles of two sets whose packed forms still differ: it moves one
    intersection count by one, about ``(|A|+|B|)**2 / 2**65`` per compared pair (1.7e-14 at 400
    shingles each, under 3e-7 over the 17M candidate pairs of the v6 scan). That one is accepted,
    not checked.

    ``block`` names the :func:`native_minhash` block the set was packed for; ``row`` means
    something only there, so any other block refuses it."""

    __slots__ = ("block", "hashes", "row")

    def __init__(self, hashes: np.ndarray, row: int, block: object = None) -> None:
        self.hashes = hashes
        self.row = row
        self.block = block

    def __len__(self) -> int:
        return int(self.hashes.shape[0])

    def __iter__(self) -> Iterator[bytes]:
        raise TypeError(
            "a packed shingle set holds the hashes of its shingles, not the shingles; the block "
            "answers signature() and exact_jaccard() for it"
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PackedShingles) and bool(
            np.array_equal(self.hashes, other.hashes)
        )

    def __hash__(self) -> int:
        return hash(self.hashes.tobytes())


def shingle_set_digest(shingles: frozenset[bytes] | set[bytes]) -> bytes:
    """blake2b-128 over the set's sorted shingles joined by ``0xff``, a byte UTF-8 never holds, so
    two different sets never join to the same bytes: the whole-set content check a packed form
    cannot give."""
    return hashlib.blake2b(b"\xff".join(sorted(shingles)), digest_size=16).digest()


def pack_shingles(
    shingles: frozenset[bytes] | set[bytes], row: int, block: object = None
) -> PackedShingles:
    """``shingles`` as a :class:`PackedShingles`; a hash collision inside the set is a refusal."""
    hashes = np.fromiter(map(hash, shingles), dtype=np.int64, count=len(shingles))
    hashes.sort()
    if len(hashes) > 1 and not bool((hashes[1:] != hashes[:-1]).all()):
        raise SystemExit(
            f"two of one set's {len(shingles)} shingles have the same 64-bit hash; packing it "
            "would count them as one shingle"
        )
    return PackedShingles(hashes, row, block)


def packed_exact_jaccard(a: PackedShingles, b: PackedShingles) -> float:
    """``qd_data.minhash.exact_jaccard`` of the two sets: ``|A and B| / |A or B|``, two empty
    sets 0.0. The same integers divided, so the float is the reference's."""
    if not len(a) and not len(b):
        return 0.0
    both = int(np.intersect1d(a.hashes, b.hashes, assume_unique=True).shape[0])
    union = len(a) + len(b) - both
    return both / union if union else 0.0


class SignatureRow(Sequence[int]):
    """One row of the block's signature matrix, as the ``tuple[int, ...]`` ``qd_data`` expects
    ``MinHasher.signature`` to return: a length, integer and slice indexing, iteration and
    equality with a tuple. ``dedupe`` and ``split`` keep one per unit until their candidate
    search is done; a tuple of 128 Python ints is 7.3 KB, this is under 100 bytes."""

    __slots__ = ("matrix", "row")

    def __init__(self, matrix: np.ndarray, row: int) -> None:
        self.matrix = matrix
        self.row = row

    def __len__(self) -> int:
        return int(self.matrix.shape[1])

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            return tuple(self.matrix[self.row, index].tolist())
        return int(self.matrix[self.row, index])

    def __iter__(self) -> Iterator[int]:
        return iter(self.matrix[self.row].tolist())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, tuple | SignatureRow) and tuple(self) == tuple(other)

    def __hash__(self) -> int:
        return hash(tuple(self))


@dataclass
class NativeBlock:
    """What :func:`native_minhash` yields: where the caller says what the block was for.

    The block refuses a table nobody read, because that means ``qd_data`` signs (or shingles)
    through a name other than the one replaced. One caller does no signing on purpose: the
    split re-derivation after exclusions (``rederive_split_after_exclusions``) runs ``split``
    alone, and ``split`` searches no pair -- so reads nothing -- when its near-duplicate checks
    cannot run (fewer than two searched rows, or every row in one repo split). That caller hands
    the report to :meth:`split_only`; the block then accepts an unread table only if the report
    itself says neither near-duplicate check ran. A check that ran (passed or failed) searched,
    and a search that read nothing from the table is still refused.
    """

    #: The report's own reasons, when the split that was the block's only work searched nothing.
    searched_nothing: str | None = None

    def split_only(self, report: SplitReport) -> None:
        """Record that ``report`` is the block's only work (no ``dedupe`` in the block)."""
        checks = (report.near_duplicate_disjoint, report.composed_file_near_duplicate_disjoint)
        if any(not isinstance(c, NotRun) and c is not None for c in checks):
            self.searched_nothing = None
            return
        self.searched_nothing = "; ".join(c.reason for c in checks if isinstance(c, NotRun))


@contextlib.contextmanager
def native_minhash(
    rows: Iterable[DataRow], *, config: DataConfig,
    batch_sets: int = NATIVE_MINHASH_BATCH_SETS,
) -> Iterator[NativeBlock]:
    """Within the block, ``qd_data.dedupe`` and ``qd_data.split`` sign with ``qd-prep``.

    ``MinHasher.signature`` was 346 of the 462 profiled seconds of a ``--score-checkpoint``
    prelude (cProfile, 2026-09-30): every content unit signed for ``dedupe`` and every row
    again for ``split``'s cross-check, in arbitrary-precision Python. ``qd_data`` cannot be
    edited for this -- ``qd_data.fingerprint`` hashes every module of it into each shard set's
    header, so any edit there marks every existing shard set stale -- so the seam is here: the
    shingle set of every row's ``dedupe_text`` is computed by the reference ``shingle``, all
    of them are signed in one ``qd-prep`` call, and ``MinHasher`` in those two modules is
    replaced, for the duration of the block, by a subclass that answers from that table.

    ``qd_data.minhash.MinHasher.signature`` is now the reference oracle and nothing else: the
    permutation family is the reference ``MinHasher``'s, an empty set goes to the reference
    (which refuses it), a set the table does not hold is a refusal rather than a quiet Python
    signature, the first and last :data:`NATIVE_MINHASH_CANARIES` sets of EVERY batch are
    re-signed by the reference and compared (at most 2 * that many reference signings per
    batch: about 6 ms each at 400 shingles, so ~2.4 s over the 51 batches of the v6 scan; a wrong
    reply confined to sets between a batch's ends is not caught), a packed set from another block
    and a set whose packed form equals a signed set's but whose content digest does not are
    refused, and a block that never asked for a signature is refused, because then the
    replacement was not where the signing happens.
    ``python/tests/test_qd_prep_minhash_parity.py`` holds the byte-for-byte parity on real and
    adversarial rows. There is no Python fallback: without :data:`PREP_BIN_ENV` the block
    refuses before signing anything.

    ``shingle`` is replaced the same way, by the reference's own results. The block shingles
    each distinct ``dedupe_text`` once to build the table, and ``dedupe`` (every content unit)
    and ``split`` (every kept row) read those results instead of shingling again. The three
    passes were 104 s (869,849 calls) of the J1-shaped ``ft_splits`` rebuild's cProfile
    (GAP-PERF-PRELUDE-J1-REMAINDER-IS-SHINGLE-BANDING-AND-RENDER). ``shingle`` is not ported
    -- the reference still computes every result -- and a text the table does not hold,
    another ``k`` or ``max_doc_bytes``, or a table nobody read is a refusal, as for signatures.

    **Memory.** The block never holds every set's shingles as Python ``bytes``. A text is
    shingled by the reference, packed to the sorted 64-bit hashes of its shingles
    (:class:`PackedShingles`, 8 bytes per shingle against 116 to 160 for a frozenset of ``bytes``),
    and the bytes of each new distinct set wait in a batch of at most ``batch_sets`` sets
    (:data:`NATIVE_MINHASH_BATCH_SETS`, 1 to :data:`MAX_NATIVE_MINHASH_BATCH_SETS`, refused
    otherwise) for one ``qd-prep minhash`` call, then are dropped. ``MinHasher.signature`` hands
    back a :class:`SignatureRow` over the signature matrix, not a 7.3 KB tuple, and
    ``exact_jaccard`` in both modules compares two packed sets by their hashes. The result does
    not depend on ``batch_sets`` (``python/tests/test_native_minhash_packed.py``). What stays
    O(corpus) is ``qd_data``'s own state (its rows, units and candidate pairs), which this seam
    cannot change: editing ``qd_data`` re-fingerprints every shard set and attestation.

    ``candidate_pairs`` -- the banded-LSH bucketing over those signatures, 24.6 s of the 78 s
    phase-4 rebuild on the Mac (2026-10-01) -- is replaced by ``qd-prep lsh``, which adds the
    reference's pairs in the reference's order, so a truncated answer is the reference's set too.
    It bands only signatures this block signed (it reads them from the signed matrix, not by
    re-packing Python ints), and the reference re-bands :data:`NATIVE_LSH_CANARIES` keys from
    each end of the request and of the reply after every call -- the whole request when the
    bound truncated it -- and must agree. A call with a negative bound or a banding wider than
    the signatures goes to the reference instead: it raises ``ValueError`` for both, except
    that a bound reached before the band that reads past the signatures returns first. Such
    calls are counted on the block's ``lsh:`` line, never folded into the native count. A block
    that signed and never banded is refused. ``python/tests/test_qd_prep_lsh_parity.py``
    holds the parity.
    """
    import qd_data.split as split_module
    from qd_data.minhash import (
        DEFAULT_MAX_DOC_BYTES,
        BandConfig,
        MinHasher,
        ShingleResult,
        candidate_pairs,
        exact_jaccard,
        shingle,
    )

    named = os.environ.get(PREP_BIN_ENV, "")
    if not named:
        raise SystemExit(
            f"{PREP_BIN_ENV} is unset. MinHash signing runs in crates/qd-prep; the Python "
            f"MinHasher is the parity oracle, not a fallback. {_PREP_BUILD}"
        )
    modules = (split_module,)
    for module in modules:
        if getattr(module, "MinHasher", None) is not MinHasher or (
            getattr(module, "shingle", None) is not shingle
        ):
            raise SystemExit(
                f"{module.__name__}.MinHasher or .shingle is not qd_data.minhash's, so the "
                "native tables cannot be installed where that module shingles and signs"
            )
        if getattr(module, "candidate_pairs", None) is not candidate_pairs:
            raise SystemExit(
                f"{module.__name__}.candidate_pairs is not qd_data.minhash's, so the native "
                "banding cannot be installed where that module bands"
            )
        if getattr(module, "exact_jaccard", None) is not exact_jaccard:
            raise SystemExit(
                f"{module.__name__}.exact_jaccard is not qd_data.minhash's, so the packed "
                "shingle sets cannot be compared where that module confirms a pair"
            )
    if (
        not isinstance(batch_sets, int) or isinstance(batch_sets, bool)
        or not 1 <= batch_sets <= MAX_NATIVE_MINHASH_BATCH_SETS
    ):
        raise SystemExit(
            f"native_minhash batch_sets={batch_sets!r}: an integer from 1 to "
            f"{MAX_NATIVE_MINHASH_BATCH_SETS}"
        )
    started = time.perf_counter()
    reference = MinHasher(num_perm=config.num_perm, seed=config.seed)
    #: What a PackedShingles of this block carries as ``block``: another block's set is refused.
    block = object()
    shingled: dict[str, ShingleResult] = {}
    # One entry per distinct shingle set, in first-seen order: the key is a digest of the set's
    # sorted shingle hashes, the value its matrix row; ``content_digest[row]`` is the digest of
    # the set's shingle bytes themselves, which a packed form cannot vouch for.
    row_of_key: dict[bytes, int] = {}
    packed_of_row: list[PackedShingles] = []
    content_digest: list[bytes] = []
    chunks: list[np.ndarray] = []
    pending: list[frozenset[bytes]] = []
    n = NATIVE_MINHASH_CANARIES
    no_shingles = PackedShingles(np.empty(0, dtype=np.int64), -1, block)
    signed = 0
    n_canaries = 0

    def check_batch(first_row: int, reply: np.ndarray) -> None:
        """Re-sign the first and last :data:`NATIVE_MINHASH_CANARIES` sets of the batch in Python
        and compare them with ``qd-prep``'s reply, and compare the exact Jaccard of the packed
        forms with the reference's on those sets. EVERY batch is checked, so a well-formed but
        wrong reply to any batch is caught unless it is wrong only in sets between the two ends;
        the cost is at most ``4 * NATIVE_MINHASH_CANARIES`` reference signings per batch."""
        nonlocal n_canaries
        last = len(pending)
        chosen = sorted({*range(min(n, last)), *range(max(last - n, 0), last)})
        for i in chosen:
            if tuple(reply[i].tolist()) != reference.signature(pending[i]):
                raise SystemExit(
                    f"{named} signed a {len(pending[i])}-shingle set differently from "
                    "qd_data.minhash.MinHasher; its signatures are not the reference's "
                    f"(batch starting at set {first_row}, set {first_row + i})"
                )
        for x, i in enumerate(chosen):
            for j in chosen[x:]:
                if packed_exact_jaccard(
                    packed_of_row[first_row + i], packed_of_row[first_row + j]
                ) != exact_jaccard(pending[i], pending[j]):
                    raise SystemExit(
                        "the packed shingle hashes give a different exact Jaccard than "
                        "qd_data.minhash.exact_jaccard on two of this run's own sets"
                    )
        n_canaries += len(chosen)

    def sign_pending() -> None:
        """Sign the shingle sets waiting in ``pending`` with one ``qd-prep minhash`` call, check
        the reply (:func:`check_batch`), keep the rows (copied off the reply buffer) and drop the
        shingles."""
        nonlocal signed
        if pending:
            reply = np.array(_prep_signature_matrix(Path(named), pending, reference))
            check_batch(signed, reply)
            chunks.append(reply)
            signed += len(pending)
            pending.clear()

    # Every text the block's dedupe and split will shingle: each row's own, and (split's composed
    # file-level near-duplicate check, M9) each composed row's file blocks. A text outside this
    # table is refused below, so a check that shingles a new kind of text fails loudly here
    # instead of running in Python outside the table.
    # The shingles of a text exist only while it is packed: measured on a subsample (W2-d,
    # 2026-10-18, tracemalloc) the shingle frozensets were 5.96 of 7.5 live GiB (48.3M ``bytes``
    # objects for 82k distinct sets) even with equal shingles shared, and the signature tuples
    # 0.4 GiB; at the full v6 corpus that was the 28.7-29.4 GiB footprint kills
    # (GAP-W2D-V6-SCAN-FOOTPRINT-OVER-MAC-HEAVY-CAP-2026-10-18). What stays is a sorted int64
    # array per distinct set, a 16-byte content digest and the signature matrix; the bytes of at
    # most ``batch_sets`` sets wait for their signing call.
    for row in rows:
        for text in (row.dedupe_text, *composed_file_blocks(row.dedupe_text)):
            if text in shingled:
                continue
            result = shingle(text, k=config.shingle_size)
            if not result.shingles:
                shingled[text] = dataclasses.replace(
                    result, shingles=no_shingles  # type: ignore[arg-type]
                )
                continue
            packed = pack_shingles(result.shingles, len(packed_of_row), block)
            key = hashlib.blake2b(packed.hashes.tobytes(), digest_size=16).digest()
            digest = shingle_set_digest(result.shingles)
            known = row_of_key.get(key)
            if known is None:
                row_of_key[key] = packed.row
                packed_of_row.append(packed)
                content_digest.append(digest)
                pending.append(result.shingles)
                if len(pending) >= batch_sets:
                    sign_pending()
            else:
                if content_digest[known] != digest:
                    raise SystemExit(
                        f"two different shingle sets (one of {len(result.shingles)} shingles) "
                        "have the same packed 64-bit hashes: a shingle hash collision; "
                        "refusing to merge them into one signature"
                    )
                packed = packed_of_row[known]
            shingled[text] = dataclasses.replace(
                result, shingles=packed  # type: ignore[arg-type]
            )
    sign_pending()
    n_sets = len(packed_of_row)
    matrix = (
        np.concatenate(chunks) if chunks
        else np.empty((0, reference.num_perm), dtype=np.uint64)
    )
    chunks.clear()
    if matrix.shape != (n_sets, reference.num_perm):
        raise SystemExit(
            f"{named} signed {matrix.shape[0]} sets of {matrix.shape[1]} values; "
            f"{n_sets} of {reference.num_perm} were asked for"
        )
    signed_s = time.perf_counter() - started
    asked = 0

    class NativeMinHasher(MinHasher):
        """``MinHasher`` answering from the table signed above; refuses anything else."""

        def __init__(self, *, num_perm: int, seed: int) -> None:
            if (num_perm, seed) != (reference.num_perm, reference.seed):
                raise SystemExit(
                    f"asked for a MinHasher(num_perm={num_perm}, seed={seed}) but the native "
                    f"table was signed at ({reference.num_perm}, {reference.seed})"
                )
            super().__init__(num_perm=num_perm, seed=seed)

        def signature(self, shingles: frozenset[bytes] | set[bytes]) -> tuple[int, ...]:
            nonlocal asked
            if not shingles:
                return super().signature(shingles)
            if isinstance(shingles, PackedShingles):
                if shingles.block is not block:
                    raise SystemExit(
                        "a packed shingle set from another native_minhash block was handed to "
                        "this block's signature(); its row number names another document here"
                    )
                at: int | None = shingles.row
            else:
                packed = pack_shingles(shingles, -1)
                at = row_of_key.get(
                    hashlib.blake2b(packed.hashes.tobytes(), digest_size=16).digest()
                )
                if at is not None and content_digest[at] != shingle_set_digest(shingles):
                    raise SystemExit(
                        f"a {len(shingles)}-shingle set has the packed form of one of the "
                        f"{n_sets} signed sets but not its content: a 64-bit shingle hash "
                        "collision; refusing to sign it as that set"
                    )
            if at is None or at < 0 or at >= n_sets:
                raise SystemExit(
                    f"a {len(shingles)}-shingle set was not among the {n_sets} signed by "
                    f"{named}; refusing to sign it in Python behind the binary's back"
                )
            asked += 1
            return SignatureRow(matrix, at)  # type: ignore[return-value]

    read = 0

    def table_shingle(
        text: str, *, k: int, max_doc_bytes: int = DEFAULT_MAX_DOC_BYTES
    ) -> ShingleResult:
        """``shingle`` answering from the reference results computed above."""
        nonlocal read
        if (k, max_doc_bytes) != (config.shingle_size, DEFAULT_MAX_DOC_BYTES):
            raise SystemExit(
                f"asked for shingle(k={k}, max_doc_bytes={max_doc_bytes}) but the shingle table "
                f"was built at k={config.shingle_size}, max_doc_bytes={DEFAULT_MAX_DOC_BYTES}"
            )
        found = shingled.get(text)
        if found is None:
            raise SystemExit(
                f"a {len(text)}-character text was not among the {len(shingled)} the block "
                "shingled; refusing to shingle it in Python outside the table it signed"
            )
        read += 1
        return found

    def native_exact_jaccard(
        a: frozenset[bytes] | set[bytes], b: frozenset[bytes] | set[bytes]
    ) -> float:
        """``exact_jaccard``: two packed sets by their hashes, anything else by the reference."""
        if isinstance(a, PackedShingles) and isinstance(b, PackedShingles):
            if a.block is not block or b.block is not block:
                raise SystemExit(
                    "exact_jaccard was handed a packed shingle set from another native_minhash "
                    "block"
                )
            return packed_exact_jaccard(a, b)
        if isinstance(a, PackedShingles) or isinstance(b, PackedShingles):
            raise SystemExit(
                "exact_jaccard was handed one packed shingle set and one that is not; the "
                "block cannot compare a set of hashes with a set of shingles"
            )
        return exact_jaccard(a, b)

    banded = 0
    banded_s = 0.0
    n_lsh_pairs = 0
    to_reference = 0

    def native_candidate_pairs(
        signatures: dict[str, tuple[int, ...]], *, config: BandConfig, max_pairs: int
    ) -> tuple[frozenset[tuple[str, str]], bool]:
        """``candidate_pairs`` answered by ``qd-prep lsh`` over the signed matrix's rows."""
        nonlocal banded, banded_s, n_lsh_pairs, to_reference
        width = config.bands * config.rows
        if max_pairs < 0 or width > reference.num_perm:
            to_reference += 1
            return candidate_pairs(signatures, config=config, max_pairs=max_pairs)
        began = time.perf_counter()
        keys = list(signatures)
        at = np.fromiter(
            (sig.row if isinstance(sig, SignatureRow) and sig.matrix is matrix else -1
             for sig in signatures.values()),
            dtype=np.int64, count=len(keys),
        )
        if (at < 0).any():
            raise SystemExit(
                f"{int((at < 0).sum())} of {len(keys)} signatures handed to candidate_pairs "
                f"were not signed by {named} in this block; refusing to band them in Python "
                "behind the binary's back"
            )
        # Past n*(n-1)/2 no bound can be hit, so the smaller bound is the same search. A bound
        # past qd-prep lsh's MAX_PAIRS (2^28) that n*(n-1)/2 does not shrink is refused by the
        # binary, loudly: its reply would be gigabytes.
        bound = min(max_pairs, len(keys) * (len(keys) - 1) // 2)
        got = _prep_candidate_pairs(
            Path(named), keys, matrix[at, :width], bands=config.bands, rows=config.rows,
            max_pairs=bound, min_agreement_permille=config.min_agreement_permille,
        )
        if got.truncated:
            # The reply is an order-dependent prefix; only the whole search can confirm it.
            want = candidate_pairs(signatures, config=config, max_pairs=max_pairs)
            same = want == (got.pairs, True)
        else:
            n = NATIVE_LSH_CANARIES
            chosen = set(keys[:n] + keys[-n:])
            chosen.update(key for pair in got.ordered[:n] + got.ordered[-n:] for key in pair)
            sub = {key: signatures[key] for key in chosen}
            want = candidate_pairs(sub, config=config, max_pairs=len(sub) * len(sub))
            seen = frozenset(p for p in got.pairs if p[0] in chosen and p[1] in chosen)
            same = want == (seen, False)
        if not same:
            raise SystemExit(
                f"{named} banded {len(keys)} signatures into pairs the reference "
                "qd_data.minhash.candidate_pairs does not find; its pairs are not the reference's"
            )
        banded += 1
        banded_s += time.perf_counter() - began
        n_lsh_pairs += len(got.pairs)
        return got.pairs, got.truncated

    crossed = 0
    reference_crossing = split_module._crossing_near_duplicates

    def native_crossing_near_duplicates(
        texts: dict[str, str], *, split_of: dict[str, str], config: Any,
        max_candidate_pairs: int, only_pairs_touching: frozenset[str] | None = None,
    ) -> tuple[Any, list[tuple[str, str]], list[tuple[str, str, float]]] | None:
        """``qd_data.split._crossing_near_duplicates`` with the banding and the crossing
        filter in ``qd-prep lsh`` (``QDPLSIN3``): Python receives the candidate count and the
        crossing pairs only, never the candidate set, so the search's bound is the Rust
        walk's (Fable's ruling 2, 2026-11-09). Shingles, signatures and the exact Jaccard are
        this block's native tables, as the reference reads them through the module names.
        The reference re-derives the crossing pairs among :data:`NATIVE_LSH_CANARIES` keys
        from each end of the request and of the reply, and must agree."""
        nonlocal crossed
        hasher = split_module.MinHasher(num_perm=config.num_perm, seed=config.seed)
        sh = {
            uid: split_module.shingle(text, k=config.shingle_size).shingles
            for uid, text in texts.items()
        }
        sigs = {uid: hasher.signature(x) for uid, x in sh.items()}
        band = split_module.band_config_for(config)
        width = band.bands * band.rows
        if max_candidate_pairs < 0 or width > reference.num_perm:
            return reference_crossing(
                texts, split_of=split_of, config=config,
                max_candidate_pairs=max_candidate_pairs, only_pairs_touching=only_pairs_touching,
            )
        keys = list(sigs)
        at = np.fromiter(
            (sig.row if isinstance(sig, SignatureRow) and sig.matrix is matrix else -1
             for sig in sigs.values()),
            dtype=np.int64, count=len(keys),
        )
        if (at < 0).any():
            raise SystemExit(
                f"{int((at < 0).sum())} of {len(keys)} units of a crossing search were not "
                f"signed by {named} in this block; refusing to band them in Python"
            )
        label_of = {name: i for i, name in enumerate(sorted({split_of[k] for k in keys}))}
        labels = np.fromiter((label_of[split_of[k]] for k in keys), dtype=np.uint32,
                             count=len(keys))
        touch = np.fromiter(
            (only_pairs_touching is None or k in only_pairs_touching for k in keys),
            dtype=np.uint8, count=len(keys),
        )
        bound = min(max_candidate_pairs, len(keys) * (len(keys) - 1) // 2)
        got = _prep_crossing_pairs(
            Path(named), keys, matrix[at, :width], bands=band.bands, rows=band.rows,
            max_pairs=bound, min_agreement_permille=band.min_agreement_permille,
            labels=labels, touch=touch,
        )
        if got.truncated:
            return None
        # Canaries: the reference's crossing pairs among a few keys equal the reply's.
        n = NATIVE_LSH_CANARIES
        chosen = set(keys[:n] + keys[-n:])
        chosen.update(k for pair in got.crossing[:n] + got.crossing[-n:] for k in pair)
        sub = {k: sigs[k] for k in chosen}
        want, _ = candidate_pairs(sub, config=band, max_pairs=len(sub) * len(sub))
        want_crossing = {
            (a, b) for a, b in want
            if split_of[a] != split_of[b]
            and (only_pairs_touching is None or a in only_pairs_touching
                 or b in only_pairs_touching)
        }
        seen = {p for p in got.crossing if p[0] in chosen and p[1] in chosen}
        if want_crossing != seen:
            raise SystemExit(
                f"{named} reported crossing pairs among its canary keys that the reference "
                "qd_data.minhash.candidate_pairs and the crossing rule do not"
            )
        crossed += 1
        crossing = sorted(got.crossing)
        offenders = [
            (a, b, j) for a, b in crossing
            if (j := split_module.exact_jaccard(sh[a], sh[b])) >= config.dedupe_threshold
        ]
        return CandidateCount(got.n_candidates), crossing, offenders

    for module in modules:
        module.MinHasher = NativeMinHasher  # type: ignore[attr-defined]
        module.shingle = table_shingle  # type: ignore[attr-defined]
        module.candidate_pairs = native_candidate_pairs  # type: ignore[attr-defined]
        module.exact_jaccard = native_exact_jaccard  # type: ignore[attr-defined]
    split_module._crossing_near_duplicates = native_crossing_near_duplicates  # type: ignore[attr-defined]
    handle = NativeBlock()
    try:
        yield handle
    finally:
        for module in modules:
            module.MinHasher = MinHasher  # type: ignore[attr-defined]
            module.shingle = shingle  # type: ignore[attr-defined]
            module.candidate_pairs = candidate_pairs  # type: ignore[attr-defined]
            module.exact_jaccard = exact_jaccard  # type: ignore[attr-defined]
        split_module._crossing_near_duplicates = reference_crossing  # type: ignore[attr-defined]
    # Accepted unread only when the caller's split says it searched nothing (NativeBlock).
    excused = handle.searched_nothing
    if n_sets and not asked and excused is None:
        raise SystemExit(
            "the native MinHash table was installed and never read: qd_data no longer signs "
            "through the name it replaced, so this block measured nothing it claims to"
        )
    if shingled and not read and excused is None:
        raise SystemExit(
            "the shingle table was installed and never read: qd_data no longer shingles "
            "through the name it replaced, so its texts were shingled a second time unseen"
        )
    # A crossing request is a banding by qd-prep lsh too (QDPLSIN3, with its own canaries): a
    # run whose only searches were split's cross-split ones banded every signature it read.
    if asked and not (banded or crossed):
        raise SystemExit(
            "signatures were read from the native table and never banded by qd-prep lsh "
            "(neither a candidate-pair search nor a crossing request): qd_data no longer bands "
            "through the names it replaced, so its pairs were found in Python unseen"
        )
    print(
        f"minhash: {n_sets} distinct sets signed by {named} in {signed_s:.1f} s "
        f"(shingling and canaries included), {asked} lookups, {n_canaries} canaries equal "
        f"to the reference; {len(shingled)} distinct texts shingled once, {read} lookups",
        file=sys.stderr, flush=True,
    )
    if excused is not None and not (asked or read):
        print(
            f"minhash: the table was not read: the block's only work was a split that searched "
            f"no near-duplicate pair ({excused})",
            file=sys.stderr, flush=True,
        )
    canaries_said = (
        "every canary equal to the reference" if banded or crossed
        else "no canary ran: nothing was banded"
    )
    print(
        f"lsh: {banded} candidate-pair searches banded by {named} in {banded_s:.1f} s "
        f"(canaries included), {n_lsh_pairs} pairs, {canaries_said}; {to_reference} handed to "
        "the reference (a negative bound or a banding wider than the signatures); "
        f"{crossed} cross-split search(es) completed by the crossing request (QDPLSIN3)",
        file=sys.stderr, flush=True,
    )


# -- qd-prep spancheck: stage 6's span projection in Rust, the reference in Python ----------

#: ``qd_train.shards._span_token_positions`` as this module imported it: the reference every
#: lookup the native table does not settle goes back to, and what an install must find in place.
_REFERENCE_SPAN_TOKEN_POSITIONS: Final = shards_module._span_token_positions
_SPANCHECK_REQUEST_MAGIC: Final[bytes] = b"QDPSCIN1"
_SPANCHECK_REPLY_MAGIC: Final[bytes] = b"QDPSCOK1"
#: Bytes of one ``qd-prep spancheck`` request. v5's ~386M tokens are ~3 GB of offsets alone, so
#: the pre-pass cuts its stream at this many; ``spancheck::MAX_INPUT_BYTES`` refuses past 4x it.
SPANCHECK_REQUEST_BYTES: Final[int] = 256 << 20
#: ``spancheck::MAX_TEXT_BYTES``: one sequence's UTF-8 text.
SPANCHECK_MAX_TEXT_BYTES: Final[int] = 1 << 26
#: Sequences of every ``qd-prep spancheck`` call the reference re-runs -- this many from each end
#: of the request -- and compares: the refusal class and the value with ``decode=None``, and the
#: whole answer (value, or exception class and text) with the build's decode.
NATIVE_SPANCHECK_CANARIES: Final[int] = 4
#: One sequence's request header: flags, policy, reserved, text bytes, ids, offsets, line starts,
#: span start, span end (``crates/qd-prep/src/spancheck.rs``).
_SPANCHECK_SEQ: Final[struct.Struct] = struct.Struct("<BBHIIIIII")
#: One sequence's reply header (``spancheck::REPLY_SEQ_HEADER_BYTES``).
_SPANCHECK_REPLY_SEQ: Final = np.dtype([
    ("status", "u1"), ("flags", "u1"), ("reserved", "<u2"), ("detail", "<u4"),
    ("start", "<u4"), ("end", "<u4"), ("n_candidates", "<u4"), ("n_runs", "<u4"),
])
_U32_MAX: Final[int] = 0xFFFF_FFFF
#: ``spancheck::Status``, by code.
SPANCHECK_STATUS: Final[dict[int, str]] = {
    0: "ok", 1: "offset_count", 2: "reach", 3: "line_in_no_token", 4: "lines_collapse",
    5: "candidate_past_end", 6: "gold_in_no_token", 7: "gold_reversed", 8: "gold_in_one_token",
    9: "gold_past_end", 10: "gold_not_candidate", 11: "gold_shares_token",
}
_SC_OK: Final[int] = 0
#: The codes whose reference refusal is ``UnencodableGold``, and ``ShardContractViolation``.
_SC_UNENCODABLE: Final[frozenset[int]] = frozenset({3, 4, 6, 7, 8, 10, 11})
_SC_CONTRACT: Final[frozenset[int]] = frozenset({1, 2, 5, 9})
#: Request flags (``spancheck::FLAG_*``) and reply flags (``spancheck::REPLY_*``).
_SC_FLAG_ABSTAIN: Final[int] = 1
_SC_FLAG_NFC_STABLE: Final[int] = 2
_SC_ABSTAIN: Final[int] = 1
_SC_NFC_UNSTABLE: Final[int] = 2
_SC_OFF_GRID: Final[int] = 4
_SC_RUNS_OVER_BUDGET: Final[int] = 8
_SC_REPLY_FLAGS: Final[int] = 0xF
#: Reply flags that send a decode-checked lookup to the reference, and what each is counted as.
_SC_DECODE_IN_REFERENCE: Final[tuple[tuple[int, str], ...]] = (
    (_SC_NFC_UNSTABLE, "nfc_unstable"),
    (_SC_OFF_GRID, "line_start_off_grid"),
    (_SC_RUNS_OVER_BUDGET, "runs_over_budget"),
)
_SC_POLICY: Final[dict[str, int]] = {SPAN_COLLAPSE_REFUSE_ANY: 0, SPAN_COLLAPSE_REFUSE_GOLD: 1}

#: What ``_span_token_positions`` returns for a span slot: ``((start, end), candidates)``.
SpanAnswer = tuple[tuple[int, int], tuple[int, ...]]


@dataclass(frozen=True)
class SpancheckItem:
    """One span sequence as ``qd-prep spancheck`` reads it: what the reference's checks read
    before they decode, in wire form. Built by :func:`spancheck_item`, which refuses anything
    the wire cannot carry exactly."""

    spec: SequenceSpec
    policy: str
    n_ids: int
    text: bytes
    #: ``(n, 2)`` ``<u4``: each token's ``(start, end)``, in code points.
    offsets: np.ndarray
    #: ``<u4``: the line starts, in code points.
    lines: np.ndarray
    #: ``unicodedata.is_normalized("NFC", text)``.
    nfc_stable: bool

    @property
    def abstains(self) -> bool:
        """The reference's own test: ``span_abstains or span_char_starts is None``."""
        return bool(self.spec.span_abstains or self.spec.span_char_starts is None)

    @property
    def wire_bytes(self) -> int:
        return _SPANCHECK_SEQ.size + len(self.text) + self.offsets.nbytes + self.lines.nbytes

    def parts(self) -> list[bytes]:
        gold = self.spec.span_char_starts
        start, end = (0, 0) if self.abstains or gold is None else gold
        flags = (_SC_FLAG_ABSTAIN if self.abstains else 0) | (
            _SC_FLAG_NFC_STABLE if self.nfc_stable else 0
        )
        return [
            _SPANCHECK_SEQ.pack(
                flags, _SC_POLICY[self.policy], 0, len(self.text), self.n_ids,
                len(self.offsets), len(self.lines), start, end,
            ),
            self.text,
            self.offsets.tobytes(),
            self.lines.tobytes(),
        ]


def spancheck_item(
    spec: SequenceSpec, *, policy: str, n_ids: int, offsets: Sequence[tuple[int, int]]
) -> SpancheckItem:
    """``spec`` with its tokenization's id count and offsets, checked into wire form.

    Refused loudly, never approximated and never quietly left to the reference: a policy that
    is not one of the two, a spec with no line starts (the reference answers that without
    offsets, so it is never sent), a text that is not UTF-8 (a lone surrogate), one past
    :data:`SPANCHECK_MAX_TEXT_BYTES`, offsets that are not integer pairs, and any count or
    character offset outside u32. numpy wraps a negative into u32 silently, so every range is
    checked before the conversion.
    """

    def refuse(why: str) -> SystemExit:
        return SystemExit(
            f"qd-prep spancheck cannot carry the span sequence of slot {spec.slot_name!r} "
            f"({len(spec.text)} characters): {why}. Write it without --native-spancheck, where "
            "the reference reads it"
        )

    if policy not in _SC_POLICY:
        raise refuse(f"span_collapse_policy {policy!r} is not one of {SPAN_COLLAPSE_POLICIES}")
    if not spec.line_char_starts:
        raise refuse("it has no line starts, which the reference answers without offsets")
    try:
        text = spec.text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise refuse(f"its text is not UTF-8 ({exc.reason} at character {exc.start})") from exc
    if len(text) > SPANCHECK_MAX_TEXT_BYTES:
        raise refuse(f"its text is {len(text)} bytes, past {SPANCHECK_MAX_TEXT_BYTES}")
    pairs = np.asarray(offsets) if len(offsets) else np.zeros((0, 2), dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer):
        raise refuse(
            f"its offsets are a {pairs.dtype} array of shape {pairs.shape}, not integer "
            "(start, end) pairs"
        )
    lines = np.asarray(spec.line_char_starts)
    if lines.ndim != 1 or not np.issubdtype(lines.dtype, np.integer):
        raise refuse(f"its line starts are a {lines.dtype} array, not integers")
    gold = spec.span_char_starts
    span = () if spec.span_abstains or gold is None else tuple(gold)
    for name, values in (("an offset", pairs), ("a line start", lines)):
        if values.size and (int(values.min()) < 0 or int(values.max()) > _U32_MAX):
            raise refuse(f"{name} lies outside [0, 2^32)")
    if not all(isinstance(v, int) and 0 <= v <= _U32_MAX for v in span):
        raise refuse(f"its gold {span!r} lies outside [0, 2^32)")
    if max(n_ids, len(pairs), len(lines)) > _U32_MAX:
        raise refuse("a count is past 2^32")
    return SpancheckItem(
        spec=spec, policy=policy, n_ids=n_ids, text=text,
        offsets=np.ascontiguousarray(pairs, dtype="<u4"),
        lines=np.ascontiguousarray(lines, dtype="<u4"),
        nfc_stable=unicodedata.is_normalized("NFC", spec.text),
    )


@dataclass(frozen=True)
class SpanReply:
    """One sequence of a ``qd-prep spancheck`` reply, checked against its request."""

    status: int
    flags: int
    detail: int
    start: int
    end: int
    #: ``<u4`` views into the reply: one candidate per line start, and ``(run_end, first,
    #: last)`` per checked position. Both empty unless ``status`` is ok.
    candidates: np.ndarray
    runs: np.ndarray

    @property
    def status_name(self) -> str:
        return SPANCHECK_STATUS[self.status]


def _prep_spancheck(binary: Path, items: Sequence[SpancheckItem]) -> list[SpanReply]:
    """``qd-prep spancheck`` over ``items``, as one request; the reply checked in full."""
    parts: list[bytes] = [_SPANCHECK_REQUEST_MAGIC, struct.pack("<Q", len(items))]
    for item in items:
        parts.extend(item.parts())
    return _spancheck_replies(binary, _run_prep(binary, "spancheck", parts), items)


def _spancheck_replies(
    binary: Path, reply: bytes, items: Sequence[SpancheckItem]
) -> list[SpanReply]:
    """The reply to ``items``, refused unless it is exactly that request's.

    Magic, count and exact length; reserved fields zero; known statuses and flags; the request's
    abstain and NFC bits echoed. An ok sequence has one candidate per line start, every
    candidate and gold position inside the ids, the gold in order (``(0, 0)`` when it abstains),
    and one run per checked position -- the gold's two, then the candidates -- whose end lies
    past its position and within the ids, or no runs and the flag that says so. A refused one
    carries nothing.
    """

    def bad(why: str) -> SystemExit:
        return SystemExit(f"{binary} wrote a spancheck reply that is not this request's: {why}")

    head = len(_SPANCHECK_REPLY_MAGIC) + 8
    if len(reply) < head or reply[: len(_SPANCHECK_REPLY_MAGIC)] != _SPANCHECK_REPLY_MAGIC:
        raise SystemExit(f"{binary} wrote a reply that is not a {_SPANCHECK_REPLY_MAGIC!r} file")
    (n,) = struct.unpack_from("<Q", reply, len(_SPANCHECK_REPLY_MAGIC))
    if n != len(items):
        raise bad(f"{n} sequences for the {len(items)} asked")
    table_end = head + n * _SPANCHECK_REPLY_SEQ.itemsize
    if len(reply) < table_end:
        raise bad(f"{len(reply)} bytes cannot hold {n} sequence headers")
    rows = np.frombuffer(reply, dtype=_SPANCHECK_REPLY_SEQ, count=n, offset=head)
    n_cands = rows["n_candidates"].astype(np.int64)
    n_runs = rows["n_runs"].astype(np.int64)
    total_c, total_r = int(n_cands.sum()), int(n_runs.sum())
    want = table_end + 4 * total_c + 12 * total_r
    if len(reply) != want:
        raise bad(f"{len(reply)} bytes, where its headers describe {want}")
    cands = np.frombuffer(reply, dtype="<u4", count=total_c, offset=table_end)
    runs = np.frombuffer(
        reply, dtype="<u4", count=3 * total_r, offset=table_end + 4 * total_c
    ).reshape(total_r, 3)
    c_at = np.concatenate(([0], np.cumsum(n_cands)))
    r_at = np.concatenate(([0], np.cumsum(n_runs)))
    out: list[SpanReply] = []
    for i, item in enumerate(items):
        row = rows[i]
        status, flags, reserved = int(row["status"]), int(row["flags"]), int(row["reserved"])
        start, end = int(row["start"]), int(row["end"])
        mine_c = cands[int(c_at[i]) : int(c_at[i + 1])]
        mine_r = runs[int(r_at[i]) : int(r_at[i + 1])]
        where = f"sequence {i} (slot {item.spec.slot_name!r})"
        if reserved or status not in SPANCHECK_STATUS or flags & ~_SC_REPLY_FLAGS:
            raise bad(f"{where}: status {status}, flags {flags:#x}, reserved {reserved}")
        echo = (_SC_ABSTAIN if item.abstains else 0) | (0 if item.nfc_stable else _SC_NFC_UNSTABLE)
        if flags & (_SC_ABSTAIN | _SC_NFC_UNSTABLE) != echo:
            raise bad(f"{where}: flags {flags:#x} do not echo the request's {echo:#x}")
        if status != _SC_OK:
            if len(mine_c) or len(mine_r) or flags & (_SC_OFF_GRID | _SC_RUNS_OVER_BUDGET):
                raise bad(f"{where}: refused ({SPANCHECK_STATUS[status]}) and carries an answer")
            out.append(SpanReply(status, flags, int(row["detail"]), start, end, mine_c, mine_r))
            continue
        gold = () if item.abstains else (start, end)
        want_runs = 0 if flags & _SC_RUNS_OVER_BUDGET else len(gold) + len(item.lines)
        if len(mine_c) != len(item.lines) or len(mine_r) != want_runs:
            raise bad(
                f"{where}: {len(mine_c)} candidates and {len(mine_r)} runs for "
                f"{len(item.lines)} line starts and {want_runs} checked positions"
            )
        if (item.abstains and (start, end) != (0, 0)) or (
            not item.abstains and not start <= end < item.n_ids
        ):
            raise bad(f"{where}: gold ({start}, {end}) over {item.n_ids} ids")
        if len(mine_c) and int(mine_c.max()) >= item.n_ids:
            raise bad(f"{where}: a candidate past the {item.n_ids} ids")
        if len(mine_r):
            positions = np.concatenate(
                (np.asarray(gold, dtype=np.int64), mine_c.astype(np.int64))
            )
            ends = mine_r[:, 0].astype(np.int64)
            if not bool(((ends > positions) & (ends <= item.n_ids)).all()):
                raise bad(f"{where}: a run that does not end past its position within the ids")
        out.append(SpanReply(status, flags, int(row["detail"]), start, end, mine_c, mine_r))
    return out


def _spec_key(spec: SequenceSpec, policy: str) -> bytes:
    """What one table entry answers for: everything ``_span_token_positions`` reads of the spec,
    and the policy. A digest rather than the spec, so the table does not hold every rendered
    text alive for the whole write."""
    head = json.dumps([
        policy, spec.slot_name, spec.slot_kind, bool(spec.span_abstains),
        None if spec.span_char_starts is None else list(spec.span_char_starts),
        None if spec.line_char_starts is None else list(spec.line_char_starts),
        len(spec.text),
    ])
    digest = hashlib.blake2b(head.encode("utf-8"), digest_size=16)
    digest.update(spec.text.encode("utf-8", "surrogatepass"))
    return digest.digest()


def _ids_digest(ids: Any) -> bytes:
    """The ids, as ``_tokenize_checked`` hands them over, digested in one dtype."""
    flat = np.ascontiguousarray(np.asarray(ids), dtype=np.int64)
    return hashlib.blake2b(flat.tobytes(), digest_size=16).digest()


def _reply_value(reply: SpanReply, *, abstains: bool) -> SpanAnswer:
    """An ok reply as the reference returns it: Python ints, ``SPAN_ABSTAIN`` twice for an
    abstaining sequence."""
    span = (SPAN_ABSTAIN, SPAN_ABSTAIN) if abstains else (reply.start, reply.end)
    return span, tuple(reply.candidates.tolist())


def _decodes_as_claimed(
    reply: SpanReply, *, abstains: bool, text: str, ids: Any, decode: Decode
) -> bool:
    """``_assert_spans_decode_to_their_text`` on an ok reply: True only when the reference's
    decode check would pass.

    The decode calls are the reference's, in its order -- the gold's two pieces, the whole
    sequence, then every candidate's piece; for an abstaining sequence the candidates' pieces,
    then the whole -- so a decode that raises raises at the input it would have raised at. A
    piece is the run qd-prep walked, ``ids[pos:run_end]``, against ``text[first:last]``.

    One call is skipped: the reference decodes the whole sequence a second time, after the
    candidates, and that answer is taken to be the first's. That is the one assumption this
    path makes: ``decode`` is a pure function of its argument, as a tokenizer's is. The
    line-start statement needs no call: with the ids decoding to ``text`` exactly, the decoded
    text's line grid is ``text``'s, and qd-prep has checked every line start against that grid
    (a reply with ``_SC_OFF_GRID`` never reaches here).
    """
    runs = reply.runs.tolist()
    candidates = reply.candidates.tolist()

    def pieces(positions: Sequence[int], walked: Sequence[Sequence[int]]) -> bool:
        for pos, (run_end, first, last) in zip(positions, walked, strict=True):
            piece = decode([int(i) for i in ids[pos:run_end]])
            if not isinstance(piece, str) or piece != text[first:last]:
                return False
        return True

    def whole() -> bool:
        decoded = decode([int(i) for i in ids])
        return isinstance(decoded, str) and decoded == text

    if abstains:
        return pieces(candidates, runs) and whole()
    return pieces([reply.start, reply.end], runs[:2]) and whole() and pieces(candidates, runs[2:])


def _point_span_projection_at(fn: Callable[..., SpanAnswer | None]) -> None:
    """``qd_train.shards._span_token_positions`` -- the name ``encode_slot`` calls -- set to
    ``fn``. The one place this tool rebinds it."""
    shards_module._span_token_positions = fn  # type: ignore[assignment]


@dataclass(frozen=True)
class _SpanEntry:
    """One table entry: the reply, and the tokenization it was computed over."""

    reply: SpanReply
    abstains: bool
    n_ids: int
    ids_digest: bytes


def _native_answer(
    entry: _SpanEntry, text: str, ids: Any, decode: Decode | None
) -> tuple[SpanAnswer | None, str]:
    """The table's answer when the reference provably returns it, else ``None`` and why not.

    The reference gets every refusal (so its exception is the reference's, text and all), and
    with ``decode`` every sequence whose decode check the reply does not settle: a text that is
    not NFC-stable, a line start off the text's grid, runs over qd-prep's budget, or a piece or
    the whole sequence decoding to anything but what the offsets claim.
    """
    reply = entry.reply
    if reply.status != _SC_OK:
        return None, f"refused:{reply.status_name}"
    value = _reply_value(reply, abstains=entry.abstains)
    if decode is None:
        return value, "native"
    for bit, why in _SC_DECODE_IN_REFERENCE:
        if reply.flags & bit:
            return None, why
    if not _decodes_as_claimed(reply, abstains=entry.abstains, text=text, ids=ids, decode=decode):
        return None, "decode_disagrees"
    return value, "native"


def _outcome(call: Callable[[], Any]) -> tuple[Any, ...]:
    """``("ok", value)``, or ``("raise", class, text)`` for an exception the reference raises."""
    try:
        return ("ok", call())
    except (UnencodableGold, ShardContractViolation, ValueError) as exc:
        return ("raise", type(exc), str(exc))


def _canary(
    binary: Path,
    item: SpancheckItem,
    ids: np.ndarray,
    reply: SpanReply,
    *,
    token_offsets: TokenOffsets,
    decode: Decode | None,
) -> None:
    """Re-run one sequence of a call in the reference and refuse any disagreement.

    With ``decode=None`` the reference fixes the reply: its value where it returns, a status
    naming the same exception class where it raises. With the build's ``decode`` the native
    answer -- the reply, decode-checked here, or the reference where the reply does not settle
    it -- must be the reference's answer exactly: the same value, or the same exception class
    and text. The reference reads ``token_offsets`` itself, so this also holds the pre-pass's
    offsets to the callable the writer will be handed.
    """
    spec, policy = item.spec, item.policy
    where = f"spancheck canary (slot {spec.slot_name!r})"

    def reference(dec: Decode | None) -> tuple[Any, ...]:
        return _outcome(lambda: _REFERENCE_SPAN_TOKEN_POSITIONS(
            spec, ids, token_offsets=token_offsets, decode=dec, where=where,
            span_collapse_policy=policy,
        ))

    want = reference(None)
    if want[0] == "ok":
        agree = reply.status == _SC_OK and _reply_value(reply, abstains=item.abstains) == want[1]
    elif issubclass(want[1], UnencodableGold):
        agree = reply.status in _SC_UNENCODABLE
    elif issubclass(want[1], ShardContractViolation):
        agree = reply.status in _SC_CONTRACT
    else:
        agree = False
    if not agree:
        said = f"returns {want[1]!r}"[:300] if want[0] == "ok" else f"raises {want[1].__name__}"
        raise SystemExit(
            f"{binary} answered {reply.status_name} for a span sequence (slot "
            f"{spec.slot_name!r}, {len(spec.text)} characters) where the reference "
            f"qd_train.shards._span_token_positions {said}; its projection is not the "
            "reference's"
        )
    if decode is None:
        return
    entry = _SpanEntry(reply=reply, abstains=item.abstains, n_ids=item.n_ids, ids_digest=b"")

    def native() -> Any:
        value, _ = _native_answer(entry, spec.text, ids, decode)
        if value is not None:
            return value
        return _REFERENCE_SPAN_TOKEN_POSITIONS(
            spec, ids, token_offsets=token_offsets, decode=decode, where=where,
            span_collapse_policy=policy,
        )

    if _outcome(native) != reference(decode):
        raise SystemExit(
            f"{binary}'s answer for a span sequence (slot {spec.slot_name!r}, "
            f"{len(spec.text)} characters), decode-checked in Python, is not the reference's "
            "answer with the same decode"
        )


@dataclass
class NativeSpancheck:
    """The table one :func:`build_native_spancheck` pre-pass built, and what it answered.

    :meth:`installed` puts the table in place of ``qd_train.shards._span_token_positions`` for
    one block (one ``write_shards`` call); :meth:`finish` closes it once every block has run,
    refuses a table nothing read, and returns the metric the pipeline records.
    """

    binary: Path
    binary_sha256: str
    token_offsets: TokenOffsets
    table: dict[bytes, _SpanEntry]
    #: The pre-pass: requests, sequences sent, sequences answered ok, canaries compared.
    calls: int
    sent: int
    native_ok: int
    canaries: int
    #: Rendering, encoding, the requests, the replies' checks and the canaries.
    prepass_s: float
    #: Lookups the table served; of them, answered from the reply; and calls it handed the
    #: reference without a lookup (no line starts, no offsets, an unknown policy).
    reads: int = 0
    native_answers: int = 0
    passthrough: int = 0
    to_reference: collections.Counter[str] = dataclasses.field(
        default_factory=collections.Counter
    )
    finished: bool = False

    def lookup(
        self,
        spec: SequenceSpec,
        ids: Any,
        *,
        token_offsets: TokenOffsets | None,
        decode: Decode | None = None,
        where: str,
        span_collapse_policy: str = SPAN_COLLAPSE_REFUSE_ANY,
    ) -> SpanAnswer | None:
        """``_span_token_positions``, answered from the table where that is provably the
        reference's answer, and by the reference everywhere else."""

        def reference() -> SpanAnswer | None:
            return _REFERENCE_SPAN_TOKEN_POSITIONS(
                spec, ids, token_offsets=token_offsets, decode=decode, where=where,
                span_collapse_policy=span_collapse_policy,
            )

        if (
            not spec.line_char_starts
            or token_offsets is None
            or span_collapse_policy not in SPAN_COLLAPSE_POLICIES
        ):
            # Answered (None) or refused before any offset is read; never sent.
            self.passthrough += 1
            return reference()
        if token_offsets != self.token_offsets:
            raise SystemExit(
                f"{where}: token_offsets is {token_offsets!r}, not the {self.token_offsets!r} "
                "the spancheck table was built from, so its projections describe another "
                "tokenization"
            )
        entry = self.table.get(_spec_key(spec, span_collapse_policy))
        if entry is None:
            raise SystemExit(
                f"{where}: this span sequence ({span_collapse_policy}) is not among the "
                f"{len(self.table)} the spancheck table holds; refusing to project it in "
                f"Python behind {self.binary}'s back"
            )
        if len(ids) != entry.n_ids or _ids_digest(ids) != entry.ids_digest:
            raise SystemExit(
                f"{where}: {len(ids)} ids at write time, and the table was computed over "
                f"{entry.n_ids} {'other ' if len(ids) == entry.n_ids else ''}ids for this "
                "text: tokenize and the pre-pass's encode disagree"
            )
        self.reads += 1
        value, why = _native_answer(entry, spec.text, ids, decode)
        if value is None:
            self.to_reference[why] += 1
            return reference()
        self.native_answers += 1
        return value

    @contextlib.contextmanager
    def installed(self) -> Iterator[None]:
        """The table in place of ``qd_train.shards._span_token_positions`` for the block."""
        if self.finished:
            raise SystemExit("this spancheck table is finished; build another to install")
        if shards_module._span_token_positions is not _REFERENCE_SPAN_TOKEN_POSITIONS:
            raise SystemExit(
                "qd_train.shards._span_token_positions is not the reference this tool imported "
                "(another table is installed, or something else replaced it), so the spancheck "
                "table cannot be installed where write_shards projects spans"
            )
        _point_span_projection_at(self.lookup)
        try:
            yield
        finally:
            _point_span_projection_at(_REFERENCE_SPAN_TOKEN_POSITIONS)

    def finish(self) -> TriState:
        """Refuse a table nothing read, say what it answered, and return the run's metric."""
        if self.finished:
            raise SystemExit("this spancheck table was already finished")
        self.finished = True
        if self.table and not self.reads:
            raise SystemExit(
                "the spancheck table was built and never read: write_shards no longer projects "
                "spans through qd_train.shards._span_token_positions, so its spans were "
                "projected in Python unseen"
            )
        if not self.table:
            return NotRun(
                reason=(
                    f"no span sequence reached the pre-pass, so {self.binary} (sha256 "
                    f"{self.binary_sha256}) projected nothing and the reference answered "
                    f"all {self.passthrough} call(s)"
                )
            )
        by_reference = sum(self.to_reference.values())
        counts = dict(sorted(self.to_reference.items()))
        print(
            f"spancheck: {self.sent} span sequences sent to {self.binary} in {self.calls} "
            f"call(s), {self.native_ok} answered ok, {self.canaries} canaries equal to the "
            f"reference, pre-pass {self.prepass_s:.1f} s; {self.reads} lookups, "
            f"{self.native_answers} answered from the table and {by_reference} by the reference "
            f"{counts}; {self.passthrough} handed to the reference without a lookup",
            file=sys.stderr, flush=True,
        )
        return Ran(
            passed=True,
            value=self.binary_sha256,
            n=self.native_answers,
            n_total=self.reads + self.passthrough,
            detail=json.dumps({
                "binary": str(self.binary), "binary_sha256": self.binary_sha256,
                "calls": self.calls, "sent": self.sent, "native_ok": self.native_ok,
                "canaries": self.canaries, "prepass_s": round(self.prepass_s, 3),
                "reads": self.reads, "native_answers": self.native_answers,
                "to_reference": counts, "passthrough": self.passthrough,
                "note": (
                    "value is the qd-prep binary's sha256, which the shard headers cannot "
                    "show: code_fingerprint covers python/qd_data only. n of n_total "
                    "_span_token_positions calls were answered from qd-prep spancheck's "
                    "reply; every other call, and every refusal, ran the reference"
                ),
            }, sort_keys=True),
        )


def build_native_spancheck(
    groups: Sequence[tuple[Sequence[DataRow], str]],
    *,
    config: DataConfig,
    encode: Callable[[str], tuple[Sequence[int], Sequence[tuple[int, int]]]],
    token_offsets: TokenOffsets,
    decode: Decode | None,
    request_bytes: int = SPANCHECK_REQUEST_BYTES,
) -> NativeSpancheck:
    """The pre-pass: every span sequence ``write_shards`` will ask about, projected by
    ``qd-prep spancheck`` (``crates/qd-prep/src/spancheck.rs``).

    ``groups`` pairs the rows of each shard set with the policy it is written under. Each row is
    rendered as ``write_shards`` renders it (``training_texts(row, seed=config.seed)`` with the
    default caps) and a row ``training_texts`` refuses is skipped, as the writer skips it. Each
    span sequence is encoded once (``encode`` returns the ids and offsets ``tokenize`` and
    ``token_offsets`` would) and sent; requests are cut at ``request_bytes``. After every call
    :data:`NATIVE_SPANCHECK_CANARIES` sequences from each end are re-run by the reference
    (:func:`_canary`) and must agree.

    ``qd_train.shards`` is not edited: it stays the oracle, and every lookup the table does not
    settle is answered by it (:meth:`NativeSpancheck.lookup`). The ``qd-prep`` binary is
    :data:`PREP_BIN_ENV`'s, never searched for; without it the build refuses.
    """
    named = os.environ.get(PREP_BIN_ENV, "")
    if not named:
        raise SystemExit(
            f"{PREP_BIN_ENV} is unset. --native-spancheck projects span slots in crates/qd-prep; "
            f"{_PREP_BUILD}"
        )
    binary = Path(named)
    if not binary.is_absolute() or not binary.is_file():
        raise SystemExit(
            f"{PREP_BIN_ENV}={binary} is not an absolute path to a file; {_PREP_BUILD}"
        )
    if request_bytes <= len(_SPANCHECK_REQUEST_MAGIC) + 8 + _SPANCHECK_SEQ.size:
        raise ValueError(f"request_bytes {request_bytes} cannot hold one sequence's header")
    if shards_module._span_token_positions is not _REFERENCE_SPAN_TOKEN_POSITIONS:
        raise SystemExit(
            "qd_train.shards._span_token_positions is not the reference this tool imported, so "
            "a spancheck table would not answer where write_shards asks"
        )
    started = time.perf_counter()
    table: dict[bytes, _SpanEntry] = {}
    counts = collections.Counter[str]()
    pending: list[tuple[bytes, SpancheckItem, bytes]] = []
    request_head = len(_SPANCHECK_REQUEST_MAGIC) + 8
    pending_bytes = request_head
    #: The ids of the first and of the last NATIVE_SPANCHECK_CANARIES pending sequences.
    head_ids: dict[int, np.ndarray] = {}
    tail_ids: collections.deque[tuple[int, np.ndarray]] = collections.deque(
        maxlen=NATIVE_SPANCHECK_CANARIES
    )

    def flush() -> None:
        nonlocal pending_bytes
        items = [item for _, item, _ in pending]
        replies = _prep_spancheck(binary, items)
        for (key, item, digest), reply in zip(pending, replies, strict=True):
            table[key] = _SpanEntry(
                reply=reply, abstains=item.abstains, n_ids=item.n_ids, ids_digest=digest
            )
        canary_ids = {**head_ids, **dict(tail_ids)}
        for i in sorted(canary_ids):
            _canary(
                binary, items[i], canary_ids[i], replies[i], token_offsets=token_offsets,
                decode=decode,
            )
        counts["calls"] += 1
        counts["sent"] += len(items)
        counts["native_ok"] += sum(r.status == _SC_OK for r in replies)
        counts["canaries"] += len(canary_ids)
        pending.clear()
        head_ids.clear()
        tail_ids.clear()
        pending_bytes = request_head

    seen: set[bytes] = set()
    for rows, policy in groups:
        if policy not in SPAN_COLLAPSE_POLICIES:
            raise SystemExit(
                f"span_collapse_policy {policy!r} is not one of {SPAN_COLLAPSE_POLICIES}"
            )
        for row in rows:
            try:
                specs = training_texts(row, seed=config.seed)
            except (UnencodableGold, QdRefusal):
                # write_shards excludes the row at this point too, and asks about none of its
                # slots; anything else it raises aborts the write, and aborts this as well.
                continue
            for spec in specs:
                if not spec.line_char_starts:
                    continue
                key = _spec_key(spec, policy)
                if key in seen:
                    continue
                seen.add(key)
                raw_ids, offsets = encode(spec.text)
                ids = np.asarray(raw_ids)
                if ids.ndim != 1:
                    # _tokenize_checked refuses this before any projection is asked for.
                    continue
                item = spancheck_item(spec, policy=policy, n_ids=int(ids.size), offsets=offsets)
                if request_head + item.wire_bytes > request_bytes:
                    raise SystemExit(
                        f"one span sequence (slot {spec.slot_name!r}, {len(spec.text)} "
                        f"characters) is {item.wire_bytes} bytes on the wire, past the "
                        f"{request_bytes}-byte request bound; write it without "
                        "--native-spancheck"
                    )
                if pending and pending_bytes + item.wire_bytes > request_bytes:
                    flush()
                index = len(pending)
                pending.append((key, item, _ids_digest(ids)))
                pending_bytes += item.wire_bytes
                if index < NATIVE_SPANCHECK_CANARIES:
                    head_ids[index] = ids
                tail_ids.append((index, ids))
    if pending:
        flush()
    return NativeSpancheck(
        binary=binary,
        binary_sha256=sha256_file(binary),
        token_offsets=token_offsets,
        table=table,
        calls=counts["calls"],
        sent=counts["sent"],
        native_ok=counts["native_ok"],
        canaries=counts["canaries"],
        prepass_s=time.perf_counter() - started,
    )


@contextlib.contextmanager
def native_spancheck(
    groups: Sequence[tuple[Sequence[DataRow], str]],
    *,
    config: DataConfig,
    encode: Callable[[str], tuple[Sequence[int], Sequence[tuple[int, int]]]],
    token_offsets: TokenOffsets,
    decode: Decode | None,
    request_bytes: int = SPANCHECK_REQUEST_BYTES,
) -> Iterator[NativeSpancheck]:
    """:func:`build_native_spancheck`, installed for the block and finished after it -- the shape
    :func:`native_minhash` has, for a caller with one block. A block that raises is not
    finished: its exception is the answer."""
    built = build_native_spancheck(
        groups, config=config, encode=encode, token_offsets=token_offsets, decode=decode,
        request_bytes=request_bytes,
    )
    with built.installed():
        yield built
    built.finish()


def _spancheck_installed(
    spancheck: NativeSpancheck | None,
) -> contextlib.AbstractContextManager[None]:
    """``spancheck.installed()``, or nothing at all without --native-spancheck."""
    return contextlib.nullcontext() if spancheck is None else spancheck.installed()


#: The :meth:`DataConfig.fingerprint` keys v6's data rules add (and only they add): a corpus is
#: named with them (:func:`name_corpus`), so an exclusion list scanned under one rule set is
#: refused by a build under the other.
V6_CORPUS_KEYS: Final[tuple[str, ...]] = (
    "benchmark_eval_splits_are_targets", "dedupe_keep_rule", "lsh_min_agreement_permille",
)
#: Fable's two-thirds bound on the defect family's share of train tokens: v4's 83.7%
#: (256.9M of 306.9M, ``AUDIT/v5-plan-2026-10-02/v4_token_accounting.json``) times 2/3
#: (``AUDIT/finalize-2026-10-03/fable-weighting-ruling.md``; enforced here for v6 by
#: ``AUDIT/v6-rulings-2026-10-08/fable-v6-data-design-ruling.md`` R1). Read-only (rule 2).
DEFECT_TOKEN_SHARE_FLOOR: Final[float] = 0.558
#: The family v6's benchmark re-pin empties (R2): MMLU's only rows are its dev and test splits.
V6_EMPTY_TRAIN_FAMILY: Final[str] = "knowledge.multiple_choice"


def data_rules(config: DataConfig, *, v6: bool = True) -> DataConfig:
    """``config`` under v6's data rules (the default) or, with ``v6=False``, v5's: **the one
    seam every rebuilder and driver calls** for which rule set a build or rebuild runs under, the
    pipeline's build and ``real_ft_run``'s rebuild of it alike. Delegates to
    :meth:`DataConfig.with_rules`. Both rule sets are in the config fingerprint and so in every
    manifest and ``data_snapshot_hash``. ``v6=False`` is only for reproducing an already-pinned
    v5 artifact (``--legacy-v5-data-rules``); the human ruled on 2026-10-17 that v6 is the
    default (mistakes M6/M7/M8)."""
    return config.with_rules(v6=v6)


def name_corpus(identity: Mapping[str, object], *, config: DataConfig) -> dict[str, object]:
    """``containment_corpus(identity)`` plus the :data:`V6_CORPUS_KEYS` ``config`` fingerprints:
    nothing under :meth:`DataConfig.legacy_v5`, so every v5 attestation still matches; under the
    v6 default exactly the keys ``tools/containment_scan.py`` writes. The build and ``ft_splits``
    both name their corpus here."""
    # Resolved at call time, as ft_splits' own import of it always was.
    from qd_train import exclusions as exclusions_module

    fingerprint = config.fingerprint()
    return {
        **exclusions_module.containment_corpus(identity),
        **{k: fingerprint[k] for k in V6_CORPUS_KEYS if k in fingerprint},
    }


def train_token_share(
    train_rows: Sequence[DataRow], cen: Census, *, defect_source_read: bool
) -> tuple[TriState, TriState]:
    """``(train_tokens_by_family, defect_token_share)`` over the train sequences the census says
    the writer writes (R1). The share is ``code.defect_class`` tokens over all train tokens,
    passed iff at least :data:`DEFECT_TOKEN_SHARE_FLOOR`. ``NotRun`` -- never a pass -- when the
    build read no ``--defect-class`` or the census counted no train token."""
    by_family = dict(sorted(cen.tokens_by_family.items()))
    total = sum(by_family.values())
    n_rows = len(train_rows)
    if total == 0:
        why = NotRun(reason=f"the census counted no written train token over {n_rows} row(s)")
        return why, why
    tokens = Ran(
        passed=True, value=total, n=total, n_total=total,
        detail=json.dumps({"train_tokens_by_family": by_family}, sort_keys=True),
    )
    if not defect_source_read:
        return tokens, NotRun(
            reason=(
                f"this build read no --defect-class, so {DEFECT_FAMILY_ID}'s share of train "
                "tokens is not the mixture bound's question"
            )
        )
    defect = by_family.get(DEFECT_FAMILY_ID, 0)
    share = defect / total
    return tokens, Ran(
        passed=share >= DEFECT_TOKEN_SHARE_FLOOR,
        value=round(share, 6), n=defect, n_total=total,
        detail=(
            f"{DEFECT_FAMILY_ID} train tokens {defect} of {total} written train tokens "
            f"(contrast and noul rows included, replay excluded); floor "
            f"{DEFECT_TOKEN_SHARE_FLOOR} (Fable R1, the two-thirds bound on v4's 83.7%)"
        ),
    )


@dataclass(frozen=True)
class PostSplit:
    """What :func:`exclusions_then_contrast` did to the split."""

    report: SplitReport
    exclusions: Exclusions | None
    excluded_rows: tuple[DataRow, ...]
    contrast: ContrastRecord | None
    contrast_status: TriState | None


def exclusions_then_contrast(
    split_report: SplitReport,
    *,
    exclude_identity_keys: Path | None,
    corpus: Mapping[str, object],
    defect_noul: Path | None,
    config: DataConfig,
    purpose: str = "train",
) -> PostSplit:
    """The two steps between ``split`` and ``split_off_replay``, in their one order.

    Fable's v5 rule first (``qd_train.exclusions.apply_exclusions``: the listed train rows
    leave, failing closed when ``exclude_identity_keys is None`` unless ``purpose`` is an
    explicit non-training purpose such as ``"parity"``), then v5's contrast rows
    (``qd_train.contrast.apply_contrast``: derived from the train twins that survived, and
    only when a list was applied). ``tools/real_ft_run.py``'s ``ft_splits`` takes the same
    two calls with the same arguments, in the same order; ``python/tests/test_contrast_rows.py``
    fails if this function and that sequence derive different rows from one split.
    """
    report, exclusions, excluded = apply_exclusions(
        split_report, exclude_identity_keys, corpus=corpus, purpose=purpose
    )
    report, contrast, status = apply_contrast(
        report, defect_noul=defect_noul, exclusions_applied=exclude_identity_keys is not None,
        config=config,
    )
    return PostSplit(report, exclusions, excluded, contrast, status)


#: ``--purpose`` (Fable's ruling 3): ``train`` is every set written before the flag, ``parity``
#: a tool-parity set (``qd_train.artifacts.SHARD_PURPOSES``'s ``parity``).
PIPELINE_PURPOSES: Final[tuple[str, ...]] = ("train", "parity")


def r1_defect_share(
    defect_share: TriState, tokens_by_family: TriState, *, v6_data_rules: bool, purpose: str
) -> TriState:
    """R1, before any shard is written: what the build records as its defect token share, or a
    refusal. Under v6's rules a training build's share must be ``Ran`` and passed; a share that
    failed, or could not be measured, is not a v6 shard set. A parity build (Fable's ruling 3)
    records the share ``NotRun`` and is never refused here: R1 bounds the v6 training mixture,
    and a parity set trains nothing that is kept. Whatever was measured stays in the reason."""
    if purpose == "parity":
        return NotRun(
            reason=(
                "purpose parity (Fable's ruling 3): R1 bounds the v6 training mixture and is "
                f"not applied to a tool-parity set; measured: {json.dumps(defect_share.to_json())}"
            )
        )
    if v6_data_rules and not (isinstance(defect_share, Ran) and defect_share.passed):
        raise SystemExit(
            f"v6 data rules: defect_token_share {json.dumps(defect_share.to_json())}; "
            f"train tokens by family {json.dumps(tokens_by_family.to_json())}. Refusing to "
            "write a shard set (Fable R1)"
        )
    return defect_share


def rederive_split_after_exclusions(
    pre: SplitReport, post: SplitReport, *, dedupe_report: DedupeReport, config: DataConfig,
) -> SplitReport:
    """``post`` with every split post-condition re-derived over the rows it holds.

    Fable's ruling 4 (2026-11-10, approved by the owner): ``split`` computes its checks over
    the pre-exclusion population, and :func:`exclusions_then_contrast` then removes listed
    train rows and adds contrast rows without re-checking, so a manifest's split status
    described rows it did not contain (the v6 rebuild: 68 composed-file offenders, every one
    a train row the same build excluded; GAP-PIPELINE-SPLIT-STATUS-COMPUTED-BEFORE-EXCLUSIONS-
    2026-11-10). ``split`` is run again on exactly the rows the manifests receive, so a check
    passes only over what is written: an excluded offender no longer fails it, and an offender
    that stayed, or one a contrast row brought in, still does.

    Guarded, because a re-split that moved a row would describe yet another population: every
    row keeps its split, val and held-out are ``pre``'s rows exactly, and only train may differ
    (exclusions out, contrast rows in). ``post``'s rows are returned as ``post`` holds them, in
    its order; the checks, the assignments and the counts behind them come from the re-split.
    ``post is pre`` (no list, no contrast rows) returns ``pre`` itself. The caller runs this
    inside the native seam, under the build's ``max_candidate_pairs``.
    """
    if post is pre:
        return pre
    for name in SPLITS:
        if name == "train":
            continue
        before = {r.row_id for r in pre.rows_by_split.get(name, ())}
        after = {r.row_id for r in post.rows_by_split.get(name, ())}
        if before != after:
            raise SystemExit(
                f"split re-derivation: the {name} split changed between split and the manifests "
                f"({len(before - after)} row(s) left, {len(after - before)} came); only train may "
                "change (exclusions out, contrast rows in)"
            )
    rows = tuple(r for name in SPLITS for r in post.rows_by_split.get(name, ()))
    redone = split(dataclasses.replace(dedupe_report, kept=rows), config=config)
    held = {r.row_id: name for name in SPLITS for r in post.rows_by_split.get(name, ())}
    now = {a.row_id: a.split for a in redone.assignments}
    moved = sorted(i for i in held if now.get(i) != held[i])
    if moved or len(now) != len(held):
        raise SystemExit(
            f"split re-derivation: {len(moved)} row(s) would move split on re-splitting the "
            f"rows the manifests hold, first {moved[:3]}; the re-derived checks would describe "
            "another population, so the build is refused"
        )
    return dataclasses.replace(redone, rows_by_split=post.rows_by_split)


#: Bound decontamination sidecar and strip-v2 examples written into every training shard dir.
DECONTAM_SIDECAR_NAME: Final[str] = "decontam_sidecar.json"
SHARD_EXAMPLES_NAME: Final[str] = "examples.jsonl"
DECONTAM_SIDECAR_VERSION: Final[int] = 1


def require_exclusion_bundle(
    *,
    exclude_identity_keys: Path | None,
    purpose: str,
    report_only_slice: Path | None,
    v6_data_rules: bool,
) -> None:
    """Refuse a training shard build that omits a verified containment exclusion bundle."""
    if (
        purpose == "train"
        and report_only_slice is None
        and v6_data_rules
        and exclude_identity_keys is None
    ):
        raise SystemExit(
            "training builds require --exclude-identity-keys (a verified qd-prep containment "
            "exclusion bundle with a version-3 attestation.json beside it); pass "
            "--legacy-v5-data-rules only when reproducing an already-pinned legacy v5 set"
        )


def _example_text_for_sidecar(row: DataRow) -> str:
    """Strip-v2 text for one training row, falling back to ``dedupe_text`` if unrenderable."""
    from qd_data.render import render
    from qd_train.containment_strip import slot_parts, strip_template

    try:
        rendered = render(row.request, seed=None)
        parts: list[str] = []
        for slot in row.request.slots:
            prompt = rendered.prompt_for(slot.name)
            parts.append(strip_template(slot_parts(prompt)))
        joined = "\n".join(p for p in parts if p)
        if joined:
            return joined
    except Exception:
        pass
    return row.dedupe_text


def write_decontam_sidecar(
    shard_dir: Path,
    *,
    data_snapshot_hash: str,
    shard_hash: str,
    exclusions: Exclusions,
    train_rows: Sequence[DataRow],
    split_report: SplitReport,
    excluded_rows: int,
) -> Path:
    """Write ``examples.jsonl`` and the bound ``decontam_sidecar.json`` into ``shard_dir``."""
    examples_lines = [
        json.dumps(
            {
                "id": row.row_id,
                "source_id": row.source_id,
                "family_id": row.family_id,
                "context": _example_text_for_sidecar(row),
                "options": [],
            },
            sort_keys=True,
        )
        for row in train_rows
    ]
    examples_bytes = ("\n".join(examples_lines) + ("\n" if examples_lines else "")).encode("utf-8")
    examples_path = shard_dir / SHARD_EXAMPLES_NAME
    examples_path.write_bytes(examples_bytes)
    examples_sha256 = hashlib.sha256(examples_bytes).hexdigest()

    att = exclusions.attestation
    att_path = exclusions.path.parent / ATTESTATION_NAME
    att_sha256 = (
        hashlib.sha256(att_path.read_bytes()).hexdigest()
        if att_path.is_file()
        else hashlib.sha256(json.dumps(dict(att), sort_keys=True).encode("utf-8")).hexdigest()
    )
    exact_short = att.get("exact_short")
    exact_short_rule = (
        str(exact_short.get("rule", "")) if isinstance(exact_short, Mapping) else ""
    )
    holdout_check = (
        split_report.task_holdout_content_disjoint.to_json()
        if split_report.task_holdout_content_disjoint is not None
        else {"state": "not_run", "reason": "task_holdout_content_disjoint absent"}
    )
    sidecar = {
        "version": DECONTAM_SIDECAR_VERSION,
        "attestation_version": int(att["version"]),
        "data_snapshot_hash": data_snapshot_hash,
        "shard_hash": shard_hash,
        "exclusions_sha256": exclusions.sha256,
        "attestation_sha256": att_sha256,
        "exact_short_rule": exact_short_rule,
        "clean": bool(att.get("clean")),
        "n": int(att["n"]),
        "code_k": int(att.get("code_k", 3)),
        "threshold": float(att["threshold"]),
        "n_exclusions": len(exclusions.keys),
        "excluded_rows": int(excluded_rows),
        "examples_file": SHARD_EXAMPLES_NAME,
        "examples_sha256": examples_sha256,
        "task_holdout_content_disjoint": holdout_check,
    }
    sidecar_path = shard_dir / DECONTAM_SIDECAR_NAME
    sidecar_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sidecar_path


def run(
    *,
    out: Path,
    max_pairs: int,
    blank_line_runs: bool,
    rev: str,
    commitpackft: Path | None = None,
    val_shards: bool = False,
    defect_class: Path | None = None,
    defect_download: Path = DEFAULT_DEFECT_DOWNLOAD,
    defect_max_rows: int | None = None,
    memo_limit: int = MEMO_LIMIT,
    general_record: Path | None = None,
    general_max_rows: int = DEFAULT_GENERAL_MAX_ROWS,
    replay_shards: bool = False,
    repo_history: bool = True,
    vocab: str = VOCAB_FULL,
    defect_noul: Path | None = None,
    max_seq_len: int | None = None,
    span_collapse_policy: str = SPAN_COLLAPSE_REFUSE_ANY,
    report_only_slice: Path | None = None,
    gate_set: Path | None = None,
    replay_exclude: Path | None = None,
    exclude_identity_keys: Path | None = None,
    decisions_pool: Path | None = None,
    pre_dedupe_drops: Path | None = None,
    dedupe_report_out: Path | None = None,
    spancheck_in_qd_prep: bool = False,
    v6_data_rules: bool = True,
    adapter_visibility: str = ADAPTER_VISIBILITY_DEFAULT,
    max_candidate_pairs: int | None = None,
    purpose: str = "train",
    model: str = MODEL,
) -> Measured:
    """Build, measure and write one shard set, and return what was measured.

    With ``purpose="parity"`` (``--purpose parity``, Fable's ruling 3) the set is a tool-parity
    set: built under v6's data rules from one ``--decisions-pool`` and nothing else, with R1 (the
    v6 training mixture's defect-share bound) recorded ``not_run`` rather than enforced, and
    ``purpose: parity`` in every header it writes, so only a reader that admits that purpose
    opens it. ``DataConfig``, the manifests and their ``data_snapshot_hash`` are unchanged.

    With ``report_only_slice`` the run builds a report-only slice instead (Fable G5(ii)):
    its rows are the whole val set, written under ``refuse-gold`` with ``report_only`` in
    the header to ``shards/`` :data:`REPORT_ONLY_VAL_DIR`, and refused if any of them is a
    row of ``gate_set``'s gate val set or the remap is not the one ``gate_set`` trained
    under. The train set it also writes is the base-corpus sample the pipeline needs to
    measure, not a training set.

    With ``exclude_identity_keys`` (an ``exclusions.txt`` from ``qd-prep containment``, its
    attestation beside it) the train rows it names leave the train split right after
    ``split`` and before ``split_off_replay`` (``qd_train.exclusions.apply_exclusions``), and
    the train and replay headers carry its sha256. Without it nothing here changes.

    With ``pre_dedupe_drops`` (``--drop-before-dedupe``) the train rows it names leave the
    corpus between ``build_mixture`` and ``dedupe`` (``qd_train.exclusions.
    drop_before_dedupe``), so a val or held-out row they knocked out in dedupe survives; its
    sha256 is part of the corpus an exclusion list is checked against, and the recipe's.

    With ``dedupe_report_out`` the stage-2 ``DedupeReport.to_json()`` (every near-duplicate
    component: its kept unit and the units it removed) is written there, once, so a val or
    held-out row's absence can be read from the build's own clusters (A7). It names identity
    keys, not text, and is written outside ``out``. Without it nothing here changes.

    With ``spancheck_in_qd_prep`` (``--native-spancheck``) the span slots of every shard set
    written below are projected by ``qd-prep spancheck`` (:func:`build_native_spancheck`, one
    pre-pass before stage 6) and ``write_shards`` reads the answers through the table it installs
    for each write; the census keeps the reference. Every lookup the table does not settle runs
    the reference, so the sets are the reference's byte for byte, and the ``native_spancheck``
    metric records the binary's sha256. Without it nothing here changes.

    ``v6_data_rules`` is True by default (``--legacy-v5-data-rules`` makes it False, to reproduce
    an already-pinned v5 set; human ruling 2026-10-17). With it (Fable's v6 ruling R2) the config is
    :func:`data_rules`'s v6 one: MMLU and CLINC evaluation splits are targets, never rows, and
    dedupe keeps by split priority behind the LSH prefilter; both are in the config fingerprint,
    the corpus name (:func:`name_corpus`) and ``data_snapshot_hash``. The build refuses unless
    the train split holds no ``knowledge.multiple_choice`` row and ``code.defect_class`` holds at
    least :data:`DEFECT_TOKEN_SHARE_FLOOR` of the written train tokens (R1); v5's MMLU contrast
    quota moves to CSQA (``qd_train.contrast.v6_contrast_spec``). Under the legacy v5 rules the
    share is still measured and recorded, never enforced, and nothing else here changes.
    """
    if dedupe_report_out is not None and dedupe_report_out.exists():
        raise SystemExit(f"--dedupe-report-out {dedupe_report_out} exists; it is written once")
    if pre_dedupe_drops is not None and report_only_slice is not None:
        raise SystemExit("--drop-before-dedupe is a corpus build's; a report-only slice takes none")
    if exclude_identity_keys is not None and replay_exclude is not None:
        raise SystemExit(
            "--exclude-identity-keys and --replay-exclude together: the containment list "
            "already removes every contaminated train row, gold or replay-drawn, before the "
            "replay draw, so partition_replay is handed no contaminated keys (Fable "
            "2026-10-02, Q2) and a --replay-exclude key would name no drawn row"
        )
    if replay_exclude is not None and not replay_shards:
        raise SystemExit(
            "--replay-exclude needs --replay-shards: it removes rows from the replay slice, "
            "and without one there is nothing to remove them from"
        )
    if vocab not in VOCAB_POLICIES:
        raise SystemExit(f"vocab must be one of {VOCAB_POLICIES}, got {vocab!r}")
    exclude_keys = (
        read_replay_exclude(replay_exclude) if replay_exclude is not None else frozenset()
    )
    if max_seq_len is not None and max_seq_len < 2:
        raise SystemExit(f"--max-seq-len must be at least 2, got {max_seq_len}")
    if span_collapse_policy not in SPAN_COLLAPSE_POLICIES:
        raise SystemExit(
            f"--span-collapse-policy must be one of {SPAN_COLLAPSE_POLICIES}, "
            f"got {span_collapse_policy!r}"
        )
    if defect_noul is not None and defect_class is None:
        raise SystemExit(
            "--defect-noul needs --defect-class: its rows are code.defect_class rows whose "
            "gold is noul, and a family of only abstentions teaches nothing but abstaining"
        )
    if replay_shards and general_record is None:
        raise SystemExit(
            "--replay-shards needs --general-record: the replay slice is drawn from the "
            "general families' training rows"
        )
    if report_only_slice is not None:
        # Every val row must be a slice row: any other source puts its own val rows beside
        # them, and the train side is the slice's base sample alone.
        others = [
            name for name, given in (
                ("--defect-class (the slice names its own base corpus)", defect_class),
                ("--defect-noul", defect_noul),
                ("--general-record", general_record),
                ("--decisions-pool", decisions_pool),
                ("--commitpackft", commitpackft),
                ("--replay-shards", replay_shards or None),
                ("--exclude-identity-keys (the slice's train side trains nothing)",
                 exclude_identity_keys),
                ("repository history (pass --no-repo-history)", repo_history or None),
            ) if given is not None
        ]
        if others:
            raise SystemExit(
                f"--report-only-slice reads no other source, and this run names {others}: "
                "their val rows would enter the slice's val set"
            )
        missing = [
            name for name, ok in (
                ("--gate-set", gate_set is not None),
                ("--val-shards", val_shards),
                ("--vocab full", vocab == VOCAB_FULL),
                ("--defect-max-rows (the base sample)", defect_max_rows is not None),
                (
                    f"--span-collapse-policy {SPAN_COLLAPSE_REFUSE_GOLD}",
                    span_collapse_policy == SPAN_COLLAPSE_REFUSE_GOLD,
                ),
            ) if not ok
        ]
        if missing:
            raise SystemExit(
                f"--report-only-slice needs {missing}: the slice is the val set, written "
                "under refuse-gold and under the gate set's own full-vocabulary remap"
            )
    elif gate_set is not None:
        raise SystemExit("--gate-set is read only by --report-only-slice")
    if purpose not in PIPELINE_PURPOSES:
        raise SystemExit(f"--purpose must be one of {list(PIPELINE_PURPOSES)}, got {purpose!r}")
    if purpose == "parity":
        # A parity set reads exactly one decisions pool under v6's data rules; anything more
        # would make the flag "R1 off" for a training mixture (Fable's ruling 3).
        others = [
            name for name, given in (
                ("--defect-class", defect_class),
                ("--defect-noul", defect_noul),
                ("--general-record", general_record),
                ("--commitpackft", commitpackft),
                ("--replay-shards", replay_shards or None),
                ("--report-only-slice", report_only_slice),
                ("--legacy-v5-data-rules", None if v6_data_rules else True),
                ("repository history (pass --no-repo-history)", repo_history or None),
            ) if given is not None
        ]
        if others or decisions_pool is None:
            raise SystemExit(
                f"--purpose parity reads one --decisions-pool under v6's data rules and nothing "
                f"else; this run names {others} and "
                f"{'no' if decisions_pool is None else 'a'} --decisions-pool"
            )
    # What every shard header this run writes says it is for, and what its own read-backs
    # admit: a training run writes and reads unmarked sets, exactly as before the flag.
    header_purpose = "" if purpose == "train" else purpose
    admit_purpose = None if purpose == "train" else purpose
    if defect_class is not None:
        refuse_report_only_corpus(defect_class)
    if not repo_history and commitpackft is None and defect_class is None and (
        general_record is None and decisions_pool is None
    ) and report_only_slice is None:
        raise SystemExit(
            "--no-repo-history with no --commitpackft, --defect-class, --general-record or "
            "--decisions-pool "
            "reads no source at all; there would be nothing to build"
        )
    # A build that reads the decision pool admits its opt-in sources (ARC), with the human's
    # recorded call; one without keeps the default config, so its manifests do not move.
    config = data_rules(
        DataConfig() if decisions_pool is None else pool_data_config(), v6=v6_data_rules
    )
    if max_candidate_pairs is not None:
        # Outside the config fingerprint (qd_data.config), so the manifests' config_fingerprint
        # and data_snapshot_hash do not move with it; it decides only whether a near-duplicate
        # search completes. Fable's ruling 2 (2026-11-09) pairs it with the native crossing
        # seam, which never returns the candidate set to Python.
        if not 0 <= max_candidate_pairs <= MAX_CANDIDATE_PAIRS_FLAG:
            raise SystemExit(
                f"--max-candidate-pairs {max_candidate_pairs}: 0 to {MAX_CANDIDATE_PAIRS_FLAG} "
                "(qd-prep lsh's MAX_PAIRS)"
            )
        config = dataclasses.replace(config, max_candidate_pairs=max_candidate_pairs)
    extra_metrics: dict[str, TriState] = {}
    # The containment bundle (PR #35) is required after every argument check and before any
    # work: placed first, its refusal masked the more specific refusal of a malformed call.
    require_exclusion_bundle(
        exclude_identity_keys=exclude_identity_keys,
        purpose=purpose,
        report_only_slice=report_only_slice,
        v6_data_rules=v6_data_rules,
    )
    resolved = resolve_rev(REPO, rev)
    containment = name_corpus(corpus_identity(
        rev=resolved, max_pairs=max_pairs, commitpackft=commitpackft, defect_class=defect_class,
        defect_max_rows=defect_max_rows, repo_history=repo_history,
        general_record=general_record,
        general_max_rows=general_max_rows if general_record is not None else None,
        defect_noul=defect_noul, decisions_pool=decisions_pool,
        drop_before_dedupe=pre_dedupe_drops,
    ), config=config) if exclude_identity_keys is not None else {}
    if exclude_identity_keys is not None:
        # Verified now, before minutes of building: the same check runs again where it is
        # applied, after the split.
        read_exclusions(exclude_identity_keys, corpus=containment)
    elif purpose != "parity":
        raise ExclusionRefusal(
            f"fail-closed decontamination: --exclude-identity-keys is required for purpose="
            f"{purpose!r} builds (bypass is allowed only for explicit --purpose parity builds)"
        )
    if pre_dedupe_drops is not None:
        # The list's own form, now; its keys are checked against the rows where it applies.
        read_pre_dedupe_drops(pre_dedupe_drops)
    model_architecture = infer_model_architecture(model)
    tok = RealTokenizer.load(model=model, memo_limit=memo_limit)
    print(
        f"tokenizer {type(tok.tok).__name__} for {model}: vocab_size={tok.tok.vocab_size} "
        f"len={len(tok.tok)} fast={tok.tok.is_fast}"
    )
    print(f"corpus revision: {rev} -> {resolved}")

    base = base_sources(
        repo_history=repo_history, commitpackft=commitpackft, max_pairs=max_pairs,
        blank_line_runs=blank_line_runs, rev=resolved,
    )
    commits_n, spans_n, pool_total = base.n_commits, base.n_spans, base.pool_total
    if not repo_history:
        code_source = (
            "no row from this repository's history (--no-repo-history)"
            + (
                f"; bigcode/commitpackft from {commitpackft} ({commits_n} of {pool_total} "
                "rows, a sha256-ordered sample; files pinned by the download's manifest)"
                if pool_total is not None else ""
            )
        )
        quick_reason = quick_reason_for(
            commitpackft_rows=None if pool_total is None else (commits_n, pool_total),
            repo_history=False,
        )
    elif pool_total is None:
        code_source = f"this repository's own history at {resolved}"
        quick_reason = quick_reason_for(commitpackft_rows=None)
    else:
        code_source = (
            f"bigcode/commitpackft from {commitpackft} ({commits_n} of {pool_total} "
            "rows, a sha256-ordered sample; files pinned by the download's manifest), "
            f"with span prose from this repository at {resolved}"
        )
        quick_reason = quick_reason_for(commitpackft_rows=(commits_n, pool_total))
    raw: dict[str, list[RawRow | DefectRow]] = dict(base.raw)
    capped = list(base.capped)
    if defect_class is not None:
        # The corpus, its pool and the licence download are each checked against the
        # sha256 their manifests record, and any row that does not resolve through the
        # pool to a licence refuses the whole load -- see qd_data.defect_class.
        load = load_defect_rows(
            defect_class, download_root=defect_download, config=config, repo_root=REPO,
            max_rows=defect_max_rows, noul_dir=defect_noul,
        )
        raw[DEFECT_SOURCE_ID] = list(load.rows)
        if load.capped:
            capped.append(DEFECT_SOURCE_ID)
        n_main = len(load.rows) - load.n_noul
        code_source += (
            f"; {DEFECT_FAMILY_ID} from {defect_class} ({n_main} of "
            f"{load.n_corpus} qd-mutate examples"
            + (
                f", of which {load.n_composed} composed rows (qd-mutate compose) after "
                "their base corpus"
                if load.n_composed else ""
            )
            + (", a sha256-ordered sample" if load.capped else "")
            + (
                f", plus {load.n_noul} noul rows from {defect_noul} {load.noul_by_source}"
                if defect_noul is not None else ""
            )
            + (f" by v5 route {load.noul_by_route}" if load.noul_by_route else "")
            + f"; classes {load.by_class}; span-rebase refusals {load.span_refusals or 'none'})"
        )
        print(
            f"\n{DEFECT_FAMILY_ID}: {n_main} of {load.n_corpus} rows, "
            f"capped={load.capped}, noul rows {load.n_noul} {load.noul_by_source}, by class "
            f"{load.by_class}, span-rebase refusals {load.span_refusals or 'none'}"
            + (f", v5 routes {load.noul_by_route}" if load.noul_by_route else "")
        )
    report_slice: ReportOnlySlice | None = None
    if report_only_slice is not None:
        if defect_max_rows is None:  # refused above with the other needs; narrowed here
            raise SystemExit("--report-only-slice needs --defect-max-rows")
        report_slice = load_report_only_slice(
            report_only_slice, download_root=defect_download, config=config, repo_root=REPO,
            base_max_rows=defect_max_rows,
        )
        raw[DEFECT_SOURCE_ID] = [*report_slice.base, *report_slice.rows]
        # The base is always a sample here, so the read is a capped one.
        capped.append(DEFECT_SOURCE_ID)
        code_source += (
            f"; REPORT-ONLY slice {report_only_slice} ({len(report_slice.rows)} rows "
            f"{report_slice.by_half}, manifest sha256 {report_slice.manifest_sha256[:16]}, "
            "every row val), over the "
            f"{len(report_slice.base)} train-split rows of a {report_slice.base_sampled}-row "
            "sha256-ordered sample of its base corpus"
        )
        print(
            f"\nreport-only slice: {len(report_slice.rows)} rows {report_slice.by_half}; "
            f"base carrier {len(report_slice.base)} train rows of {report_slice.base_sampled} "
            "sampled"
        )
    general: GeneralLoad | None = None
    if general_record is not None:
        general = general_rows(general_record, max_rows_per_file=general_max_rows)
        for dataset, rows in general.raw.items():
            # Real SQuAD replaces the repository-prose stand-in under the same source.
            raw[dataset] = list(rows)
        capped = [c for c in capped if c not in general.raw] + list(general.capped)
        code_source += (
            f"; general families from {general_record} (sha256 "
            f"{general.record_sha256[:16]}; "
            + ", ".join(f"{d} {len(r)}" for d, r in sorted(general.raw.items()))
            + "; real SQuAD replaces the prose stand-in)"
        )
        print(
            f"\ngeneral families: {({d: len(r) for d, r in sorted(general.raw.items())})}, "
            f"capped={list(general.capped) or 'none'}, clinc domain map="
            f"{general.clinc_domain_map is not None}"
        )
    if decisions_pool is not None:
        # Read whole or refused (load_decision_pool): every decision about a row was made
        # by qd-prep decisions, and its manifest names the rows by sha256.
        pool = load_decision_pool(decisions_pool, config=config)
        clash = sorted(set(pool.raw) & set(raw))
        if clash:
            raise SystemExit(f"--decisions-pool sources {clash} are already read by this run")
        raw.update({source_id: list(rows) for source_id, rows in pool.raw.items()})
        code_source += (
            f"; general-decision pool {decisions_pool} (examples sha256 "
            f"{pool.examples_sha256[:16]}; "
            + ", ".join(f"{s} {len(r)}" for s, r in sorted(pool.raw.items())) + ")"
        )
        print(f"\ndecision pool: {({s: len(r) for s, r in sorted(pool.raw.items())})}")
    print(
        f"\ncorpus: {commits_n} real (commit, path) pairs, {spans_n} real prose "
        f"passages; blank_line_runs={blank_line_runs}; capped={capped or 'none'}"
    )

    mixture = build_mixture(
        raw, config=config, capped_sources=capped,
        clinc_domain_map=general.clinc_domain_map if general is not None else None,
        max_consistency_rows=PIPELINE_MAX_CONSISTENCY_ROWS,
    )
    if isinstance(mixture.prompt_consistency, NotRun):
        # Fail fast: a capped read is accepted below as a deliberate NotRun, but an
        # unchecked corpus reaches write_shards' own contradiction refusal twenty
        # minutes later, having removed nothing.
        raise SystemExit(
            "build_mixture could not run its consistency pass, so contradictory "
            f"prompts were not removed: {mixture.prompt_consistency.reason}"
        )
    extra_metrics["prompt_consistency"] = mixture.prompt_consistency
    n_attempted = sum(
        len(v) for v in raw.values()
    )
    print("\n== stage 1: build_mixture ==")
    print(f"  raw rows in: {n_attempted}   DataRows out: {len(mixture.rows)}")
    print(f"  status: {json.dumps(mixture.status.to_json(), sort_keys=True)[:600]}")
    print(
        "  prompt consistency: "
        f"{json.dumps(mixture.prompt_consistency.to_json(), sort_keys=True)[:800]}"
    )
    for source_id, counts in sorted(mixture.refusals.items()):
        for code, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"    refused {source_id} {code}: {n}")

    deduped_rows, drops, dropped_rows = drop_before_dedupe(
        mixture.rows, pre_dedupe_drops, config=config
    )
    if drops is not None:
        by_family = collections.Counter(r.family_id for r in dropped_rows)
        extra_metrics["pre_dedupe_drops"] = Ran(
            passed=True, value=len(dropped_rows), n=len(dropped_rows),
            n_total=len(mixture.rows),
            detail=(
                f"{len(dropped_rows)} train row(s) under {len(drops.keys)} identity key(s) of "
                f"{drops.path} (sha256 {drops.sha256}) left the corpus before dedupe, by "
                f"family {dict(sorted(by_family.items()))}; every one is a row the split puts "
                "in train"
            ),
        )
        print(f"\n== stage 1b: pre-dedupe drops ==\n  {len(dropped_rows)} train row(s), "
              f"{len(drops.keys)} key(s), sha256 {drops.sha256}, by family "
              f"{dict(sorted(by_family.items()))}")
    report = dedupe(list(deduped_rows), config=config)
    with native_minhash(report.kept, config=config) as block:
        split_report = split(report, config=config)
        block.split_only(split_report)
    if dedupe_report_out is not None:
        with dedupe_report_out.open("x", encoding="utf-8") as fh:
            json.dump(report.to_json(), fh, sort_keys=True)
            fh.write("\n")
    print("\n== stage 2: dedupe + split ==")
    print(f"  rows in: {len(deduped_rows)}   kept: {len(report.kept)}")
    if dedupe_report_out is not None:
        print(f"  dedupe report: {dedupe_report_out} ({len(report.clusters)} clusters)")
    print(f"  split counts: {split_report.counts()}")
    if DEFECT_SOURCE_ID in raw:
        # The number the rung-3 collapse (46/90, the val majority) is read against: a
        # choice head that learned nothing scores exactly this on each split.
        for split_name, split_rows in sorted(split_report.rows_by_split.items()):
            print(f"  {split_name}: {json.dumps(defect_balance(list(split_rows)))}")
    print(f"  split status: {json.dumps(split_report.status.to_json(), sort_keys=True)[:400]}")

    # Fable's v5 rule, then v5's contrast rows: once each, after the split and before the
    # replay draw. Training builds fail closed if --exclude-identity-keys is omitted; only an
    # explicit non-training purpose (e.g. parity) may bypass exclusions, and stamps the
    # output manifest as uncertified.
    post = exclusions_then_contrast(
        split_report, exclude_identity_keys=exclude_identity_keys, corpus=containment,
        defect_noul=defect_noul, config=config, purpose=purpose,
    )
    pre_exclusion_split = split_report
    split_report, exclusions, excluded_rows = post.report, post.exclusions, post.excluded_rows
    if split_report is not pre_exclusion_split:
        # Fable's ruling 4: every split post-condition re-derived over the rows the manifests
        # hold, in the native seam under this build's bound. The pre-exclusion status stays
        # on the row, beside the one the manifests carry.
        held = [r for name in SPLITS for r in split_report.rows_by_split.get(name, ())]
        with native_minhash(held, config=config) as block:
            split_report = rederive_split_after_exclusions(
                pre_exclusion_split, split_report, dedupe_report=report, config=config,
            )
            block.split_only(split_report)
        extra_metrics["split_rederived_after_exclusions"] = Ran(
            passed=True, value=len(held), n=len(held), n_total=len(held),
            detail=(
                "split's post-conditions re-derived over the rows the manifests hold, after the "
                "exclusions and contrast rows (Fable ruling 4); no row moved split, val and "
                "held-out unchanged. Before: "
                f"{json.dumps(pre_exclusion_split.status.to_json(), sort_keys=True)}. After: "
                f"{json.dumps(split_report.status.to_json(), sort_keys=True)}"
            ),
        )
        print(f"  split status re-derived over the {len(held)} rows the manifests hold: "
              f"{json.dumps(split_report.status.to_json(), sort_keys=True)[:400]}")
    contrast_header = None if post.contrast is None else post.contrast.header()
    if post.contrast_status is not None:
        extra_metrics["contrast_rows"] = post.contrast_status
        print(f"  contrast rows: {json.dumps(post.contrast_status.to_json())[:600]}")
    if v6_data_rules:
        # R2: MMLU's evaluation splits are targets, so no knowledge.multiple_choice row may
        # reach train -- after the contrast rows, which are code.defect_class rows.
        mmlu_train = sum(
            1 for r in split_report.rows_by_split.get("train", ())
            if r.family_id == V6_EMPTY_TRAIN_FAMILY
        )
        if mmlu_train:
            raise SystemExit(
                f"v6 data rules: {mmlu_train} {V6_EMPTY_TRAIN_FAMILY} row(s) in the train "
                "split; v6 trains on none (Fable R2: MMLU at zero). Refusing to write a shard set"
            )
        extra_metrics["v6_knowledge_multiple_choice_train_rows"] = Ran(
            passed=True, value=0, n=0,
            n_total=len(split_report.rows_by_split.get("train", ())),
            detail=f"{V6_EMPTY_TRAIN_FAMILY} train rows under the v6 data rules (Fable R2: zero)",
        )
    exclusions_sha256 = "" if exclusions is None else exclusions.sha256
    manifest_provenance: dict[str, str] | None = None
    if exclusions is not None:
        extra_metrics["decontam_exclusion"] = Ran(
            passed=True, value=len(excluded_rows), n=len(excluded_rows),
            n_total=len(excluded_rows) + len(split_report.rows_by_split.get("train", ())),
            detail=(
                f"{len(excluded_rows)} train row(s) under {len(exclusions.keys)} identity "
                f"key(s) of {exclusions.path} (sha256 {exclusions.sha256}) left the train "
                "split before the replay draw; val and held-out are untouched"
            ),
        )
        print(f"  decontamination exclusion: {len(excluded_rows)} train row(s), "
              f"{len(exclusions.keys)} key(s), exclusions sha256 {exclusions.sha256}")
    else:
        reason = (
            f"exclusions bypassed for non-training purpose {purpose!r}; "
            "output manifest stamped uncertified"
        )
        extra_metrics["decontam_exclusion"] = NotRun(reason=reason)
        manifest_provenance = {
            "certification": "uncertified",
            "uncertified_reason": reason,
        }
        print(f"  decontamination exclusion: BYPASSED (uncertified, purpose={purpose!r})")

    replay_report: SplitReport | None = None
    if replay_shards:
        split_report, replay_report, partition = split_off_replay(
            split_report, seed=config.seed, exclude=exclude_keys
        )
        drawn = sum(sum(c.values()) for c in partition.counts().values())
        excluded_note = (
            f" {len(partition.excluded_rows)} replay-drawn row(s) excluded by --replay-exclude "
            f"({replay_exclude}, {len(exclude_keys)} identity key(s)): neither replayed nor "
            "gold-trained."
            if replay_exclude is not None else ""
        )
        extra_metrics["replay_partition"] = Ran(
            passed=True, value=len(partition.replay_rows), n=len(partition.replay_rows),
            n_total=drawn,
            detail=(
                f"replay-only rows drawn from the replay families' train rows at "
                f"fraction {partition.fraction}: {partition.counts()}.{excluded_note} Not yet "
                "decontaminated: tools/replay_decontam.py attests the replay set."
            ),
        )
        print(f"  replay partition: {partition.counts()}")
    manifests = build_manifests(
        config=config, mixture=mixture, dedupe_report=report, split_report=split_report,
        provenance=manifest_provenance, adapter_visibility=adapter_visibility,
    )
    without_train = manifests["train"].val_without_train
    if without_train and without_train["count"]:
        # Recorded in every manifest; printed because a manifest field is not read at launch.
        print(
            f"\n  VAL WITHOUT TRAIN: {without_train['count']} family(ies) have val rows and no "
            f"train rows: {without_train['families']}; no control can be fitted for them, so a "
            "gate pooled over them is not_run "
            "(GAP-PAIRED-MARGIN-POOL-INCLUDES-A-FAMILY-WITH-NO-TRAINING-ROWS-2026-10-05)"
        )
    snapshot_status = manifests["train"].status
    not_run_snapshot =snapshot_status.to_json()["state"] == "not_run"
    if not_run_snapshot:
        # Stated, never absorbed. The manifest door and `open_training_data` both refuse a
        # not-run snapshot by default, and this run overrides both -- so the reason it
        # overrode them is printed rather than left in a file nobody reads.
        print(
            "\n  NOT-RUN SNAPSHOT, accepted deliberately for this measurement:\n"
            f"    {snapshot_status.to_json()['reason']}"
        )
    paths = _write_manifests(manifests, out, allow_not_run=not_run_snapshot)
    replay_rows: list[DataRow] = []
    if replay_report is not None:
        replay_rows = list(replay_report.rows_by_split["train"])
        paths["replay"] = out / "data" / "pool" / "train-replay.json"
        build_manifests(
            config=config, mixture=mixture, dedupe_report=report,
            split_report=replay_report, provenance=manifest_provenance,
            adapter_visibility=adapter_visibility,
        )["train"].write(paths["replay"], allow_not_run=not_run_snapshot)
        print(f"  replay manifest: {paths['replay']} ({len(replay_rows)} entries)")
    train_rows = list(split_report.rows_by_split.get("train", ()))
    print(f"  train manifest: {paths['train']} ({len(train_rows)} entries)")
    gate_remap_hash = gate_val_shard_hash = ""
    if report_slice is not None:
        if gate_set is None:  # refused above with the other needs; narrowed here
            raise SystemExit("--report-only-slice needs --gate-set")
        slice_ids = {f"qdm:{DEFECT_FAMILY_ID}:{r.example_id}" for r in report_slice.rows}
        by_split = {
            s: {r.row_id for r in split_report.rows_by_split.get(s, ())}
            for s in ("train", "val", HELD_OUT)
        }
        gate_ids, gate_remap_hash, gate_val_shard_hash = gate_val_row_ids(
            gate_set, config=config
        )
        check_slice_split(report_slice, by_split=by_split, gate_ids=gate_ids)
        lost = len(slice_ids) - len(by_split["val"])
        extra_metrics["report_only_slice_rows"] = Ran(
            passed=True, value=len(by_split["val"]), n=len(by_split["val"]),
            n_total=len(slice_ids),
            detail=(
                f"report_only=true; not a gate population. Slice rows that reached the val "
                f"split of the {len(slice_ids)} read ({lost} removed by build_mixture or "
                f"dedupe), by half {report_slice.by_half}; 0 shared with the gate val set at "
                f"{gate_set} ({len(gate_ids)} row ids, val shard_hash {gate_val_shard_hash}); "
                "0 claiming the needle suite's identity. Slice manifest sha256 "
                f"{report_slice.manifest_sha256}, examples sha256 "
                f"{report_slice.examples_sha256}, seen_filler needles seen as fillers in "
                f"examples sha256 {report_slice.diag_train_corpus_sha256}"
            ),
        )
        print(
            f"  report-only slice: {len(by_split['val'])} of {len(slice_ids)} slice rows in "
            f"val, 0 of them in the gate val set ({len(gate_ids)} ids)"
        )

    print("\n== stage 3: census (unmodified write_shards work, per row) ==")
    cen = census(
        train_rows, tok=tok, config=config, max_seq_len=max_seq_len,
        span_collapse_policy=span_collapse_policy,
    )
    print(f"  rows in: {cen.rows_in}   rows that encoded: {cen.rows_out}   "
          f"sequences: {cen.sequences_out}   span sequences: {cen.span_rows_out}")
    for name, n in sorted(cen.refused.items(), key=lambda kv: (-kv[1], kv[0])):
        fatal = " FATAL(aborts the write)" if name in cen.fatal_classes else ""
        print(f"    {name}: {n}{fatal}")
        print(f"      e.g. {cen.examples[name][:300]}")
    if not cen.refused:
        print("    (no row was refused)")
    for name, n in sorted(cen.refused_slot.items(), key=lambda kv: (-kv[1], kv[0])):
        fatal = " FATAL(aborts the write)" if name in cen.fatal_classes else ""
        print(f"    slot-scoped {name}: {n} of {cen.slots_in} slot(s){fatal}")
        print(f"      e.g. {cen.examples[name][:300]}")
    if DEFECT_SOURCE_ID in raw:
        print(
            "  train, as written: "
            + json.dumps(defect_balance(
                train_rows, refused=cen.refused_rows, refused_slots=cen.refused_slots
            ))
        )
    print(
        f"  accepted line-start candidates: {cen.candidates_total}, of which "
        f"{cen.candidates_not_at_token_start} sit inside a token that begins earlier "
        "(accepted by design: the writer takes the token containing the line start)"
    )

    if cen.composed_span:
        # Fable round K's pre-registered readout, before (refuse-any) and after (the run's
        # policy), on the build row.
        for by in ("length", "files"):
            survival = composed_span_survival(
                cen.composed_span, by=by, policy=span_collapse_policy
            )
            extra_metrics[f"composed_span_survival_by_{by}"] = survival
            print(f"  composed span survival by {by}: {json.dumps(survival.to_json())[:1200]}")

    if not cen.lengths:
        raise SystemExit(
            f"no row of {cen.rows_in} survived the census, so there is nothing to write. "
            f"Refusals: {dict(cen.refused)}"
        )
    tokens_by_family, defect_share = train_token_share(
        train_rows, cen, defect_source_read=DEFECT_SOURCE_ID in raw
    )
    defect_share = r1_defect_share(
        defect_share, tokens_by_family, v6_data_rules=v6_data_rules, purpose=purpose
    )
    extra_metrics["train_tokens_by_family"] = tokens_by_family
    extra_metrics["defect_token_share"] = defect_share
    print(f"  defect token share: {json.dumps(defect_share.to_json())[:600]}")

    print("\n== stage 3b: does the obvious decode= argument work? ==")
    default_decode = _default_decode_survives(train_rows, tok=tok, config=config)
    print(f"  tokenizer.decode with no kwargs: {json.dumps(default_decode.to_json())[:400]}")

    print("\n== stage 4: buckets and padding, under the real tokenizer ==")
    buckets = choose_buckets(cen.lengths)
    waste = padding_waste(cen.lengths, buckets)
    per_bucket = collections.Counter(assign_buckets(cen.lengths, buckets))
    print(f"  lengths: n={len(cen.lengths)} min={min(cen.lengths)} "
          f"max={max(cen.lengths)} mean={sum(cen.lengths) / len(cen.lengths):.1f}")
    ordered = sorted(cen.lengths)
    print("  quantiles: " + " ".join(
        f"p{q}={ordered[min(len(ordered) - 1, (q * len(ordered)) // 100)]}"
        for q in (10, 50, 90, 99)
    ))
    print(f"  choose_buckets -> {list(buckets)}")
    print(f"  occupancy: {dict(sorted(per_bucket.items()))}")
    print(f"  padding_waste: {waste.to_json()}")

    val_rows = list(split_report.rows_by_split.get("val", ()))
    # A gate val set is refuse-any, always; only a report-only slice's val set is not.
    val_policy = (
        SPAN_COLLAPSE_REFUSE_GOLD if report_slice is not None else SPAN_COLLAPSE_REFUSE_ANY
    )
    val_census = census(
        val_rows, tok=tok, config=config, max_seq_len=max_seq_len,
        span_collapse_policy=val_policy,
    )
    if report_slice is not None:
        # Condition 7: the slice's own survival under both policies, as a readout. The
        # pre-registered bar is v4's train census's; here it is reported, not gated.
        for by in ("length", "files"):
            survival = composed_span_survival(
                val_census.composed_span, by=by, policy=val_policy
            )
            extra_metrics[f"composed_span_survival_by_{by}"] = survival
            print(f"  slice span survival by {by}: {json.dumps(survival.to_json())[:1200]}")
    if DEFECT_SOURCE_ID in raw:
        print(
            "  val, as written: "
            + json.dumps(defect_balance(
                val_rows, refused=val_census.refused_rows,
                refused_slots=val_census.refused_slots,
            ))
        )
    if max_seq_len is not None:
        # The hard width's exclusions, per split, over every row and over the composed rows
        # alone: Fable round I-5 tightens the compose budget, never the width, when the
        # composed share passes ~1%.
        for split_name, rows_, cen_ in (("train", train_rows, cen), ("val", val_rows, val_census)):
            over = [r for r, why in cen_.refused_rows.items() if why == OVER_MAX_SEQ_LEN]
            composed_in = sum(1 for r in rows_ if COMPOSED_ROW_MARK in r.row_id)
            composed_over = sum(1 for r in over if COMPOSED_ROW_MARK in r)
            extra_metrics[f"over_max_seq_len_{split_name}"] = Ran(
                passed=True, value=len(over), n=len(over), n_total=len(rows_),
                detail=f"rows with a sequence over max_seq_len={max_seq_len}, excluded whole",
            )
            extra_metrics[f"over_max_seq_len_composed_{split_name}"] = Ran(
                passed=True, value=composed_over, n=composed_over, n_total=composed_in,
                detail=f"composed rows ({COMPOSED_ROW_MARK!r} in the row id) of those",
            )
    # With --val-shards the val rows are part of the written corpus, and the remap policy is
    # "keep every token the written corpus uses" -- so it is counted over them too. val is
    # a TRAINING_SPLITS member; the held-out rows never enter the count (rule 3).
    remap_ids = cen.ids + val_census.ids if val_shards else cen.ids
    replay_census = (
        census(
            replay_rows, tok=tok, config=config, max_seq_len=max_seq_len,
            span_collapse_policy=span_collapse_policy,
        )
        if replay_rows else None
    )
    if replay_census is not None:
        # The replay set is written under the same remap, so its tokens are kept too.
        remap_ids = remap_ids + replay_census.ids
    counts = count_corpus_tokens(
        remap_ids, source_vocab_size=len(tok.tok), max_sequences=len(remap_ids) + 1
    )
    special_ids = named_special_ids(
        tok.tok.special_tokens_map,
        tok.tok.convert_tokens_to_ids,
        tok.tok.convert_ids_to_tokens,
    )
    if vocab == VOCAB_FULL:
        remap = full_vocab_remap(
            source_vocab_size=checkpoint_vocab_rows(
                tokenizer_len=len(tok.tok), model=model
            ),
            tokenizer_hash=tok.hash(), special_ids=special_ids,
        )
    else:
        remap = build_remap(
            counts=counts,
            source_vocab_size=len(tok.tok),
            tokenizer_hash=tok.hash(),
            special_ids=special_ids,
            target_vocab_size=None,
        )
    if report_slice is not None and remap.remap_hash() != gate_remap_hash:
        raise SystemExit(
            f"this slice's remap hashes to {remap.remap_hash()}, and the gate set at "
            f"{gate_set} trained under {gate_remap_hash}: a slice scored against a model "
            "trained under another remap reads other token ids"
        )
    print(f"\n== stage 5: remap over the real vocabulary (--vocab {vocab}) ==")
    print(f"  source vocab {remap.source_vocab_size} -> kept {remap.vocab_size} "
          f"({counts.n_distinct} distinct ids used by {counts.n_tokens} tokens)")
    print(f"  counted over {len(remap_ids)} tokenized sequence(s) -- "
          f"{'train and val' if val_shards else 'train only'} -- of which "
          f"{len(cen.lengths)} train sequences reach the shard set; the difference is rows "
          "the writer excludes but still demands remap coverage for")

    # The held-out rows are tokenized here and counted, never written: nothing below stage
    # 5b sees them, so no training artifact depends on held-out text (rule 3).
    print("\n== stage 5b: the rows the remap was not built from ==")
    unseen: dict[str, TriState] = {}
    fallback: dict[str, TriState] = {}
    byte_ids = tok.byte_token_ids()
    for split_name in ("val", HELD_OUT):
        if vocab == VOCAB_FULL:
            whole = NotRun(
                reason=(
                    "--vocab full keeps every tokenizer id, so every row of this split "
                    "encodes by construction and a count here would measure nothing"
                )
            )
            unseen[split_name] = fallback[split_name] = whole
            print(f"  {split_name}: {whole.reason}")
            continue
        if split_name == "val" and val_shards:
            by_construction = NotRun(
                reason=(
                    "--val-shards built the remap over the val rows, so every one of them "
                    "encodes by construction and a count here would measure nothing"
                )
            )
            unseen[split_name] = fallback[split_name] = by_construction
            print(f"  val: {by_construction.reason}")
            continue
        split_census = (
            val_census
            if split_name == "val"
            else census(
                list(split_report.rows_by_split.get(split_name, ())), tok=tok, config=config,
                max_seq_len=max_seq_len,
            )
        )
        unseen[split_name] = remap_coverage(
            split_census, remap, split_name=split_name,
            built_from="train and val" if val_shards else "train",
        )
        fallback[split_name] = byte_fallback_cost(
            split_census, remap, byte_ids=byte_ids, byte_lengths=tok.byte_lengths,
            split_name=split_name,
        )
        print(f"  {split_name}: {json.dumps(unseen[split_name].to_json())[:600]}")
        print(f"  {split_name} byte fallback: {json.dumps(fallback[split_name].to_json())[:600]}")

    spancheck: NativeSpancheck | None = None
    if spancheck_in_qd_prep:
        print("\n== stage 5c: span slots projected in qd-prep spancheck ==")
        spancheck_groups: list[tuple[Sequence[DataRow], str]] = [
            (train_rows, span_collapse_policy)
        ]
        if val_shards:
            spancheck_groups.append((val_rows, val_policy))
        if replay_rows:
            spancheck_groups.append((replay_rows, span_collapse_policy))
        spancheck = build_native_spancheck(
            spancheck_groups, config=config, encode=tok.encode, token_offsets=tok.offsets,
            decode=tok.decode,
        )
        print(
            f"  {len(spancheck.table)} span sequences in {spancheck.calls} call(s), "
            f"{spancheck.native_ok} answered ok, {spancheck.canaries} canaries, "
            f"{spancheck.prepass_s:.1f} s; {spancheck.binary} sha256 {spancheck.binary_sha256}"
        )

    print("\n== stage 6: write_shards with tokenize + token_offsets + decode ==")
    shard_dir = out / "shards" / "train"
    with _spancheck_installed(spancheck):
        header = write_shards(
            paths["train"],
            train_rows,
            out_dir=shard_dir,
            remap=remap,
            tokenize=tok.tokenize,
            token_offsets=tok.offsets,
            decode=tok.decode,
            config=config,
            repo_root=out,
            allow_unencodable=True,
            allow_not_run_snapshot=not_run_snapshot,
            # The revision the corpus above was read at. Nothing else in the header covers it:
            # data_snapshot_hash hashes the rows that came out and code_fingerprint hashes the
            # code that made them, so a set built from the wrong rev is self-consistent in
            # both. `resolved`, never `rev`: --rev defaults to "HEAD", and "HEAD" in a header
            # compares equal to "HEAD" tomorrow, so it would read as verified while naming no
            # commit.
            corpus_rev=resolved,
            max_seq_len=max_seq_len,
            span_collapse_policy=span_collapse_policy,
            exclusions_sha256=exclusions_sha256,
            contrast_rows=contrast_header,
            purpose=header_purpose,
            model_architecture=model_architecture,
        )
    print(f"  header: n_sequences={header.n_sequences} total_tokens={header.total_tokens} "
          f"max_seq_len={header.max_seq_len} vocab_size={header.vocab_size}")
    print(f"  buckets: {list(header.buckets)}")
    if exclusions is not None:
        sidecar_path = write_decontam_sidecar(
            shard_dir,
            data_snapshot_hash=header.data_snapshot_hash,
            shard_hash=header.shard_hash(),
            exclusions=exclusions,
            train_rows=train_rows,
            split_report=split_report,
            excluded_rows=len(excluded_rows),
        )
        print(f"  decontamination sidecar: {sidecar_path}")
    coverage = json.loads((shard_dir / COVERAGE_NAME).read_text(encoding="utf-8"))
    print(f"  coverage.json: {json.dumps(coverage, sort_keys=True)[:400]}")
    if header.n_sequences != cen.sequences_out:
        print(
            f"  MISMATCH: the census counted {cen.sequences_out} sequences and the writer "
            f"wrote {header.n_sequences}. One of them is wrong."
        )

    val_coverage: TriState = NotRun(
        reason="--val-shards was not passed, so no val shard set was written"
    )
    val_slot_coverage: TriState = NotRun(
        reason="--val-shards was not passed, so no val shard set was written"
    )
    if val_shards:
        # Through the same door and the same writer as train: val is a TRAINING_SPLITS
        # member, so open_training_data admits its manifest, and scoring a model on it
        # reads it without a gradient. Its own buckets, from its own lengths.
        print("\n== stage 6b: the val split, under the same remap ==")
        val_dir = out / "shards" / (REPORT_ONLY_VAL_DIR if report_slice is not None else "val")
        with _spancheck_installed(spancheck):
            val_header = write_shards(
                paths["val"],
                val_rows,
                out_dir=val_dir,
                remap=remap,
                tokenize=tok.tokenize,
                token_offsets=tok.offsets,
                decode=tok.decode,
                config=config,
                repo_root=out,
                allow_unencodable=True,
                allow_not_run_snapshot=not_run_snapshot,
                corpus_rev=resolved,
                max_seq_len=max_seq_len,
                span_collapse_policy=val_policy,
                report_only=report_slice is not None,
                purpose=header_purpose,
                model_architecture=model_architecture,
            )
        val_reader = ShardReader(
            val_dir,
            manifest=paths["val"],
            config=config,
            repo_root=out,
            admit_purpose=admit_purpose,
            allow_not_run_snapshot=not_run_snapshot,
        )
        val_coverage = val_reader.coverage
        val_slot_coverage = val_reader.slot_coverage
        print(f"  header: n_sequences={val_header.n_sequences} "
              f"total_tokens={val_header.total_tokens} vocab_size={val_header.vocab_size}")
        if report_slice is not None:
            extra_metrics["report_only_slice_header"] = Ran(
                passed=True, value=val_header.shard_hash(),
                detail=(
                    f"{val_dir}: report_only={val_header.report_only}, "
                    f"span_collapse_policy={val_header.span_collapse_policy!r} "
                    f"(non-gold collapsed lines share one candidate token index), both "
                    f"covered by shard_hash {val_header.shard_hash()}; header.json sha256 "
                    f"{hashlib.sha256((val_dir / HEADER_NAME).read_bytes()).hexdigest()}; "
                    f"scope: {REPORT_ONLY_SCOPE}; remap_hash {val_header.remap_hash} equal "
                    f"to the gate set's train header"
                ),
            )
        print(f"  coverage: {json.dumps(val_coverage.to_json())[:400]}")

    if replay_rows:
        print("\n== stage 6c: the replay slice, as its own shard set ==")
        replay_dir = out / "shards" / "replay"
        with _spancheck_installed(spancheck):
            write_shards(
                paths["replay"], replay_rows, out_dir=replay_dir, remap=remap,
                tokenize=tok.tokenize, token_offsets=tok.offsets, decode=tok.decode,
                config=config, repo_root=out, allow_unencodable=True,
                allow_not_run_snapshot=not_run_snapshot, corpus_rev=resolved, replay=True,
                max_seq_len=max_seq_len, span_collapse_policy=span_collapse_policy,
                exclusions_sha256=exclusions_sha256,
                model_architecture=model_architecture,
            )
        replay_reader = ShardReader(
            replay_dir,
            manifest=paths["train"],
            config=config,
            repo_root=out,
            allow_not_run_snapshot=not_run_snapshot,
        )
        extra_metrics["replay_shard_slots_written"] = replay_reader.slot_coverage
        extra_metrics["replay_shard_padding_waste"] = replay_reader.padding_waste()
        print(f"  replay: n_sequences={len(replay_reader)} "
              f"{json.dumps(replay_reader.slot_coverage.to_json())[:300]}")

    print("\n== stage 7: read back through ShardReader/Batch ==")
    reader = ShardReader(
        shard_dir,
        manifest=paths["train"],
        config=config,
        repo_root=out,
        admit_purpose=admit_purpose,
        allow_not_run_snapshot=not_run_snapshot,
    )
    print(f"  checks: {sorted(reader.checks)}")
    print(f"  coverage: {reader.coverage.to_json()}")
    print(f"  padding_waste: {reader.padding_waste().to_json()}")
    findings = _read_back(reader, tok=tok, remap=remap)
    for k, v in findings.items():
        print(f"    {k}: {v}")

    print("\n== stage 8: the same corpus written WITHOUT decode= ==")
    undecoded_dir = out / "shards" / "train-no-decode"
    with _spancheck_installed(spancheck):
        write_shards(
            paths["train"],
            train_rows,
            out_dir=undecoded_dir,
            remap=remap,
            tokenize=tok.tokenize,
            token_offsets=tok.offsets,
            config=config,
            repo_root=out,
            allow_unencodable=True,
            allow_not_run_snapshot=not_run_snapshot,
            # The revision the corpus above was read at. Nothing else in the header covers it:
            # data_snapshot_hash hashes the rows that came out and code_fingerprint hashes the
            # code that made them, so a set built from the wrong rev is self-consistent in
            # both. `resolved`, never `rev`: --rev defaults to "HEAD", and "HEAD" in a header
            # compares equal to "HEAD" tomorrow, so it would read as verified while naming no
            # commit.
            corpus_rev=resolved,
            max_seq_len=max_seq_len,
            span_collapse_policy=span_collapse_policy,
            exclusions_sha256=exclusions_sha256,
            contrast_rows=contrast_header,
            purpose=header_purpose,
            model_architecture=model_architecture,
        )
    if spancheck is not None:
        # Every set above has been written; the table is closed, and refused if nothing read it.
        extra_metrics["native_spancheck"] = spancheck.finish()
    checked = _artifact_digest(shard_dir)
    unchecked = _artifact_digest(undecoded_dir)
    same = sorted(k for k in checked if checked[k] == unchecked[k])
    differ = sorted(k for k in checked if checked[k] != unchecked[k])
    print(f"  artifacts identical between decode-checked and unchecked writes: {same}")
    print(f"  artifacts that differ: {differ}")
    r2 = ShardReader(
        undecoded_dir,
        manifest=paths["train"],
        config=config,
        repo_root=out,
        admit_purpose=admit_purpose,
        allow_not_run_snapshot=not_run_snapshot,
    )
    to_json_identical = _strip_created(reader.to_json()) == _strip_created(r2.to_json())
    print(f"  ShardReader.to_json() identical: {to_json_identical}")
    print(f"  span_check, decode supplied : {json.dumps(reader.span_check.to_json())[:220]}")
    print(f"  span_check, decode omitted  : {json.dumps(r2.span_check.to_json())[:220]}")

    spans_offered = sum(
        1 for r in train_rows for slot in r.request.slots if isinstance(slot, SpanSlot)
    )
    clean = [k for k, v in findings.items() if k.endswith(
        ("off_candidate", "in_padding", "before_last", "one_letter", "mismatch")
    )]
    metrics: dict[str, TriState] = {
        "mixture_rows_built": Ran(
            passed=True, value=len(mixture.rows), n=len(mixture.rows),
            n_total=len(mixture.rows) + sum(sum(c.values()) for c in mixture.refusals.values()),
            detail="DataRows built against rows attempted, over every family",
        ),
        "shard_rows_written": reader.coverage,
        "shard_slots_written": reader.slot_coverage,
        "val_shard_slots_written": val_slot_coverage,
        "shard_sequences": shard_sequences_metric(
            n_sequences=header.n_sequences, rows=train_rows,
            total_tokens=header.total_tokens,
        ),
        "shard_max_seq_len": Ran(passed=True, value=header.max_seq_len,
                                 detail=f"buckets={list(header.buckets)}"),
        "span_sequences_written": Ran(
            passed=cen.span_rows_out == spans_offered,
            value=cen.span_rows_out, n=cen.span_rows_out, n_total=spans_offered,
            detail="span rows that reached the shard set against span rows in the split",
        ),
        "span_mapping_decode_verified": reader.span_check,
        "default_decode_kwargs_accepted": default_decode,
        "candidates_starting_mid_token": Ran(
            passed=True,
            value=cen.candidates_not_at_token_start,
            n=cen.candidates_not_at_token_start,
            n_total=cen.candidates_total,
            detail=(
                "accepted by design -- _token_index_for_char takes the token CONTAINING "
                "the line start -- and counted here because nothing had counted it"
            ),
        ),
        "read_back_span_invariants": Ran(
            passed=all(findings[k] == 0 for k in clean),
            value=sum(findings[k] for k in clean),
            n=findings["sequences"], n_total=findings["sequences"],
            detail=f"violations over the whole set: {({k: findings[k] for k in clean})}",
        ),
        "remap_vocabulary": Ran(
            passed=True, value=remap.vocab_size, n=remap.vocab_size,
            n_total=remap.source_vocab_size,
            detail=(
                "--vocab full: every tokenizer id kept, none counted"
                if vocab == VOCAB_FULL
                else f"counted over {len(remap_ids)} tokenized sequence(s), "
                f"{'train and val' if val_shards else 'train only'}"
            ),
        ),
        "remap_covers_val_rows": unseen["val"],
        "remap_covers_heldout_rows": unseen[HELD_OUT],
        "remap_byte_fallback_val_tokens": fallback["val"],
        "remap_byte_fallback_heldout_tokens": fallback[HELD_OUT],
        "val_shard_coverage": val_coverage,
        "decode_check_leaves_a_trace": Ran(
            passed=not to_json_identical or cen.span_rows_out == 0,
            value=str(not to_json_identical),
            detail=(
                "ShardReader.to_json() for a set written with decode= against one written "
                f"without; identical={to_json_identical}, span sequences={cen.span_rows_out}"
            ),
        ),
    }
    for name, n in sorted(cen.refused.items()):
        metrics[f"refused:{name}"] = Ran(
            passed=False, value=n, n=n, n_total=cen.rows_in,
            detail=cen.examples[name][:400],
        )
    metrics.update(extra_metrics)
    for name, n in sorted(cen.refused_slot.items()):
        # Slot-scoped: this slot's sequence was refused and the row's other slots written.
        metrics[f"refused_slot:{name}"] = Ran(
            passed=False, value=n, n=n, n_total=cen.slots_in,
            detail=cen.examples[name][:400],
        )
    return Measured(
        metrics=metrics,
        # The S4 gate, reported and never touched: MAX_PADDING_WASTE is read-only.
        gates={"padding_waste": reader.padding_waste()},
        data_snapshot_hash=header.data_snapshot_hash,
        tokenizer_hash=remap.tokenizer_hash,
        notes=(
            (
                f"REPORT-ONLY long-context slice, not a gate population ({REPORT_ONLY_SCOPE}): "
                f"its val set is shards/{REPORT_ONLY_VAL_DIR}, written refuse-gold with "
                "report_only in the header; its train set is the base-corpus carrier the "
                "pipeline measures, not a training set; "
                if report_slice is not None else ""
            )
            + f"real-tokenizer end-to-end over {code_source}; "
            f"blank_line_runs={blank_line_runs}; {commits_n} commit pairs, "
            f"{spans_n} prose passages; snapshot status="
            f"{snapshot_status.to_json()['state']}"
        ),
        quick_reason=quick_reason,
    )


def _strip_created(blob: dict[str, Any]) -> str:
    body = json.loads(json.dumps(blob))
    body["header"].pop("created_at", None)
    body["root"] = ""
    return json.dumps(body, sort_keys=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="directory for artifacts")
    parser.add_argument(
        "--model",
        default=MODEL,
        help=(
            f"HuggingFace model ID or local snapshot path (default {MODEL}). Pass "
            "'Qwen/Qwen3-8B' to tokenize and write shards for the pure dense Qwen3-8B "
            "backbone without editing source constants."
        ),
    )
    parser.add_argument(
        "--max-pairs", type=int, default=None,
        help=(
            f"default {DEFAULT_MAX_PAIRS}. The bound on the repository-history code and span "
            "rows, or the sample size of --commitpackft. Refused under --no-repo-history "
            "without --commitpackft, where it bounds nothing"
        ),
    )
    parser.add_argument(
        "--no-repo-history",
        dest="repo_history",
        action="store_false",
        help=(
            "read no row from this repository's git history: no span prose standing in for "
            "rajpurkar/squad_v2, and code rows only from --commitpackft when it is given. "
            "For a set built from --defect-class (and/or --commitpackft, --general-record) "
            "alone -- the campaign's phase 3 is code.defect_class only"
        ),
    )
    parser.add_argument(
        "--rev",
        default="HEAD",
        help=(
            "the revision the corpus is read at. Several lanes commit to this worktree "
            "while a run is in progress, so two runs against HEAD hours apart read "
            "different corpora; name a commit to reproduce a recorded row. With --ledger "
            "it must be a full 40-character sha: a row recorded against a name cannot be "
            "rebuilt"
        ),
    )
    parser.add_argument(
        "--blank-line-runs",
        action="store_true",
        help=(
            "leave runs of two or more blank lines in the span passages. With it, almost "
            "every span row is refused by the recorded line-start collapse; without it, "
            "the rest of the span path runs."
        ),
    )
    parser.add_argument(
        "--ledger",
        nargs="?",
        const=str(DEFAULT_LEDGER_PATH),
        default=None,
        help=(
            "append one `smoke` row carrying every number this run measured. Without it "
            "the run prints its numbers and records nothing, which under repo rule 5 means "
            "they may not appear in a report."
        ),
    )
    parser.add_argument(
        "--commitpackft",
        type=Path,
        default=None,
        help=(
            "a local bigcode/commitpackft download (one <lang>.jsonl per language plus the "
            "manifest.json pinning their sha256s, e.g. data/pool/commitpackft). The code "
            "rows then come from the plan's own source instead of this repository's "
            "history; --max-pairs becomes a sha256-ordered sample of it."
        ),
    )
    parser.add_argument(
        "--val-shards",
        action="store_true",
        help=(
            "also write the val split as a shard set (shards/val), for scoring a trained "
            "model on rows it did not train on. The remap is then built over the train AND "
            "val rows -- the written corpus -- because RemapTable.encode refuses any token "
            "it did not keep; the held-out rows still never enter it."
        ),
    )
    parser.add_argument(
        "--defect-class",
        type=Path,
        default=None,
        help=(
            "a qd-mutate corpus directory (examples.jsonl + manifest.json, e.g. "
            "data/pool/commitpackft-corpus-v2) to add as the code.defect_class family. "
            "Its pool and licence download are joined and sha256-checked; a row that does "
            "not resolve refuses the whole load."
        ),
    )
    parser.add_argument(
        "--defect-download",
        type=Path,
        default=DEFAULT_DEFECT_DOWNLOAD,
        help="the bigcode/commitpackft download the defect rows take their licence from",
    )
    parser.add_argument(
        "--defect-max-rows",
        type=int,
        default=None,
        help="cap the defect rows at a sha256-ordered sample; a cap that binds is reported",
    )
    parser.add_argument(
        "--defect-noul",
        type=Path,
        default=None,
        help=(
            "a qd-noul-rows corpus directory (examples.jsonl + manifest.json, e.g. "
            "data/pool/defect-noul-v1) whose code.defect_class rows have the gold noul -- "
            "contexts that are not the model's kind. Needs --defect-class; appended uncapped "
            "after its rows. Every row's split unit is re-checked to be train; one that is "
            "not refuses the whole corpus."
        ),
    )
    parser.add_argument(
        "--memo-limit",
        type=int,
        default=MEMO_LIMIT,
        help=(
            "entries the tokenizer memo may hold before the run refuses; 0 disables the "
            "memo. The full defect corpus needs 0 -- it is ~100k sequences."
        ),
    )
    parser.add_argument(
        "--general-record",
        type=Path,
        default=None,
        help=(
            "a fetch record (e.g. ~/.cache/qd-decision/general/fetch-record-2026-09-29.json) "
            "naming the approved MMLU / CommonsenseQA / CLINC / SQuAD v2 JSONL caches. Each "
            "file must sit under the record's directory and match its recorded sha256 and "
            "row count; real SQuAD then replaces the repository-prose stand-in."
        ),
    )
    parser.add_argument(
        "--decisions-pool",
        type=Path,
        default=None,
        help=(
            "a general-decision pool written by `qd-prep decisions` (examples.jsonl and "
            "manifest.json): typed-decision rows, already decontaminated, split by group "
            "and capped; read whole and checked against the manifest's examples sha256."
        ),
    )
    parser.add_argument(
        "--general-max-rows",
        type=int,
        default=DEFAULT_GENERAL_MAX_ROWS,
        help="per-file row bound for the general caches; a bound that binds is reported",
    )
    parser.add_argument(
        "--replay-shards",
        action="store_true",
        help=(
            "split qd_data.general.partition_replay's replay-only slice off the gold train "
            "split and write it as its own shard set (shards/replay, write_shards(replay=True)) "
            "under the same remap. Needs --general-record."
        ),
    )
    parser.add_argument(
        "--replay-exclude", type=Path, default=None,
        help=(
            "a hit list written by tools/replay_decontam.py --hits-out: its identity keys "
            "leave the replay slice for excluded_rows (neither replayed nor gold-trained). "
            "Replay-drawn keys only, so the gold train is unchanged. Needs --replay-shards."
        ),
    )
    parser.add_argument(
        "--vocab",
        choices=VOCAB_POLICIES,
        default=VOCAB_FULL,
        help=(
            "full (default): keep every tokenizer id, so any text encodes -- what a served "
            "model needs. corpus: the older remap over the written rows only, which refuses "
            "any row using a token those rows did not."
        ),
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=None,
        help=(
            "a hard width: any row with a sequence longer is excluded whole (never "
            "truncated), counted in the census and on the row as over_max_seq_len_*. "
            "Without it the width is the longest sequence, as before"
        ),
    )
    parser.add_argument(
        "--span-collapse-policy", choices=SPAN_COLLAPSE_POLICIES, default=None,
        help=(
            "what a TRAINING span slot whose line starts collapse under BPE does "
            "(qd_train.shards.SPAN_COLLAPSE_POLICIES). refuse-gold (Fable round K) refuses only "
            "when a gold line shares its token, and collapsed lines elsewhere share one "
            "candidate. Applied to the train and replay sets; val keeps refuse-any, except a "
            "--report-only-slice val set, which is refuse-gold. Without it, refuse-any "
            "everywhere, as before"
        ),
    )
    parser.add_argument(
        "--instance", default=None,
        help="the priced machine, on a rented box (the row's cost cannot be omitted there)",
    )
    parser.add_argument(
        "--report-only-slice", type=Path, default=None,
        help=(
            "a qd-mutate compose corpus whose manifest says mode report_only (e.g. "
            "data/pool/commitpackft-composed-slice-v1). Its rows become the whole val set, "
            f"written refuse-gold with report_only in the header to shards/{REPORT_ONLY_VAL_DIR}"
            "; the train set is a --defect-max-rows sample of its base corpus's train rows. "
            "Needs --gate-set, --val-shards, --vocab full, --no-repo-history and "
            "--span-collapse-policy refuse-gold; reads no other source"
        ),
    )
    parser.add_argument(
        "--gate-set", type=Path, default=None,
        help=(
            "with --report-only-slice: the pipeline output the slice is scored beside (e.g. "
            "v4's). Its gate val set's row ids must not meet the slice's, and its train "
            "header's remap_hash must equal the slice's"
        ),
    )
    parser.add_argument(
        "--exclude-identity-keys", type=Path, default=None,
        help=(
            "REQUIRED for training builds: an exclusions.txt written by qd-prep containment "
            "(tools/containment_scan.py), with its version-3 attestation.json beside it. Those "
            "train rows leave the train split before the replay draw, and a bound "
            "decontam_sidecar.json + examples.jsonl are written into the shard directory. "
            "Refused unless the attestation is CLEAN, version 3, for this corpus, and every key "
            "names a train row"
        ),
    )
    parser.add_argument(
        "--drop-before-dedupe", type=Path, default=None, dest="pre_dedupe_drops",
        help=(
            "a byte-sorted list of identity keys of train rows that leave the corpus between "
            "build_mixture and dedupe, so the val or held-out twin they would knock out "
            "survives (qd_train.exclusions.drop_before_dedupe; the human's ratification of "
            "Fable's option B, 2026-10-03). Refused if a key names no row or a row the split "
            "would not put in train. Its sha256 is part of the corpus"
        ),
    )
    parser.add_argument(
        "--dedupe-report-out", type=Path, default=None,
        help=(
            "write stage 2's dedupe report (DedupeReport.to_json: every near-duplicate "
            "component, its kept unit and the units it removed) here, once, outside --out: "
            "the evidence A7 reads a removed val or held-out row against"
        ),
    )
    parser.add_argument(
        "--native-spancheck", action="store_true", dest="spancheck_in_qd_prep",
        help=(
            "project every shard set's span slots (write_shards' line-start candidates and "
            f"gold) in qd-prep spancheck (${PREP_BIN_ENV}) instead of qd_train.shards."
            "_span_token_positions. Every slot it does not answer, and every decode check its "
            "reply does not settle, runs the reference, so the sets are the reference's byte "
            "for byte. Off by default. Not recipe: like --memo-limit it changes how the "
            "projection runs, never what it returns; the binary's sha256 is the "
            "native_spancheck metric"
        ),
    )
    parser.add_argument(
        "--adapter-visibility", choices=("public", "private"),
        default=ADAPTER_VISIBILITY_DEFAULT,
        help=(
            "who may receive an adapter trained on this pool, written into every manifest "
            "(qd-release-check gate 4 reads it from the train manifest). Default public, which "
            "refuses a BY-SA, research-only or vani-agreed row; private is written only when "
            "stated here, never inferred from the pool"
        ),
    )
    parser.add_argument(
        "--purpose", choices=PIPELINE_PURPOSES, default="train",
        help=(
            "what the shard set is for. 'train' (the default) is every set before the flag. "
            "'parity' (Fable's ruling 3) is a tool-parity set from one --decisions-pool under "
            "v6's data rules: R1 is recorded not_run instead of enforced, every header says "
            "purpose: parity, and only a reader that admits parity opens it"
        ),
    )
    parser.add_argument(
        "--legacy-v5-data-rules", action="store_true",
        help=(
            "build under v5's data rules, ONLY to reproduce an already-pinned v5 shard set. "
            "Without it the build is under v6's (Fable's v6 ruling R2; the default since the "
            "human's 2026-10-17 ruling): DataConfig.legacy_v5() is what this selects, v6's "
            "rules are in the config fingerprint and the recipe, and the build refuses unless "
            "the train split holds no knowledge.multiple_choice row and code.defect_class is "
            f"at least {DEFECT_TOKEN_SHARE_FLOOR} of the written train tokens (R1). "
            "real_ft_run.py takes the same flag to rebuild a v5 set"
        ),
    )
    parser.add_argument(
        "--usd-per-hour", type=float, default=None,
        help="the instance rate from the provider's price page, on a rented box",
    )
    parser.add_argument(
        "--max-candidate-pairs", type=int, default=None,
        help=(
            "the near-duplicate searches' candidate-pair bound, in place of the config's "
            "(outside the config fingerprint, so no hash moves). With the native seam the "
            "cross-split searches return only crossing pairs to Python (qd-prep lsh QDPLSIN3), "
            "so the bound is the Rust walk's; at most 2^28"
        ),
    )
    parser.add_argument(
        "--wall-clock-cap-s", type=float, default=3600.0,
        help="the cap the row's cost estimate is priced from, on a rented box",
    )
    args = parser.parse_args(argv)
    if args.replay_exclude is not None and not args.replay_shards:
        raise SystemExit(
            "--replay-exclude needs --replay-shards: it removes rows from the replay slice, "
            "and without one there is nothing to remove them from"
        )
    # `--max-pairs` bounds what `base_sources` reads from history or samples from the
    # download. With neither in play it would determine nothing and still land in the
    # recipe, which feeds recipe_hash.
    max_pairs_bounds_nothing = not args.repo_history and args.commitpackft is None
    if max_pairs_bounds_nothing and args.max_pairs is not None:
        raise SystemExit(
            "--max-pairs bounds the repository-history rows and the --commitpackft sample; "
            "under --no-repo-history without --commitpackft it bounds nothing, and a value "
            "that determined nothing would still move recipe_hash. Drop it."
        )
    if not args.repo_history and args.blank_line_runs:
        raise SystemExit(
            "--blank-line-runs shapes the repository-prose span rows, and --no-repo-history "
            "reads none; it would determine nothing"
        )
    if args.max_pairs is None:
        args.max_pairs = DEFAULT_MAX_PAIRS
    if args.ledger is not None:
        # Before any work: a pipeline row is what every FT run downstream trains on, and a
        # recipe that says "HEAD" names a corpus that no longer exists after the next commit.
        try:
            require_full_sha(args.rev)
        except ValueError as exc:
            raise SystemExit(f"--ledger: {exc}") from exc
    args.out.mkdir(parents=True, exist_ok=True)
    run_kwargs: dict[str, Any] = {
        "out": args.out, "max_pairs": args.max_pairs,
        "blank_line_runs": args.blank_line_runs, "rev": args.rev,
        "commitpackft": args.commitpackft, "val_shards": args.val_shards,
        "defect_class": args.defect_class, "defect_download": args.defect_download,
        "defect_max_rows": args.defect_max_rows, "memo_limit": args.memo_limit,
        "general_record": args.general_record, "general_max_rows": args.general_max_rows,
        "replay_shards": args.replay_shards, "repo_history": args.repo_history,
        "vocab": args.vocab, "defect_noul": args.defect_noul,
        "max_seq_len": args.max_seq_len,
        "span_collapse_policy": args.span_collapse_policy or SPAN_COLLAPSE_REFUSE_ANY,
        "report_only_slice": args.report_only_slice, "gate_set": args.gate_set,
        "replay_exclude": args.replay_exclude,
        "exclude_identity_keys": args.exclude_identity_keys,
        "decisions_pool": args.decisions_pool,
        "pre_dedupe_drops": args.pre_dedupe_drops,
        "dedupe_report_out": args.dedupe_report_out,
        "spancheck_in_qd_prep": args.spancheck_in_qd_prep,
        "v6_data_rules": not args.legacy_v5_data_rules,
        "adapter_visibility": args.adapter_visibility,
        "max_candidate_pairs": args.max_candidate_pairs,
        "purpose": args.purpose,
        "model": args.model,
    }
    if args.ledger is None:
        run(**run_kwargs)
        return 0

    ref_path = MODEL_REF if args.model == MODEL else model_ref_path(args.model)
    if not ref_path.exists():
        raise SystemExit(
            f"{ref_path} is absent, so which revision of {args.model} produced these numbers "
            "cannot be stated. A protocol naming no backbone identifies nothing; refusing "
            "to write a row rather than inventing one."
        )
    # Named so the row can carry it as well as be identified by it.
    recipe: dict[str, Any] = {
        "tool": "tools/real_tokenizer_pipeline.py",
        "model": args.model,
        "max_pairs": args.max_pairs,
        "blank_line_runs": bool(args.blank_line_runs),
        "rev": args.rev,
    }
    if not args.repo_history:
        # Only when used, like every key below: a build with history hashes as before.
        recipe["repo_history"] = False
        # Neither bounds anything without history rows to read or span prose to join.
        del recipe["blank_line_runs"]
        if max_pairs_bounds_nothing:
            del recipe["max_pairs"]
    if args.commitpackft is not None:
        # Only when used: every row written before the flag existed hashed the five keys
        # above, and adding a sixth to all of them would rename that protocol family.
        # The sha256s, not the path, identify the corpus; run() refuses a file that no
        # longer matches them.
        recipe["commitpackft_sha256"] = pool_manifest_shas(args.commitpackft)
    if args.val_shards:
        # Only when used, for the same reason: it changes the remap, so it is the recipe.
        recipe["val_shards"] = True
    if args.defect_class is not None:
        # Only when used. The corpus sha256, not its path, names it; load_defect_rows
        # refuses a file that no longer matches. The memo limit is not recipe: it
        # changes how often the tokenizer is called, never what it returns.
        defect_manifest = json.loads(
            (args.defect_class / "manifest.json").read_text(encoding="utf-8")
        )
        recipe["defect_class_examples_sha256"] = str(defect_manifest["examples_sha256"])
        recipe["defect_download_sha256"] = pool_manifest_shas(args.defect_download)
        if args.defect_max_rows is not None:
            recipe["defect_max_rows"] = args.defect_max_rows
    if args.defect_noul is not None:
        # Only when used, so a set built without it hashes as before and one built with it
        # never shares its recipe_hash. The noul corpus's sha256 names it; load_noul_rows
        # refuses examples that no longer match the manifest.
        noul_manifest = json.loads(
            (args.defect_noul / "manifest.json").read_text(encoding="utf-8")
        )
        recipe["defect_noul_examples_sha256"] = str(noul_manifest["examples_sha256"])
    if args.general_record is not None:
        # Only when used. The record's sha256 names the corpus; general_rows() refuses a
        # cache file that no longer matches the record.
        recipe["general_record_sha256"] = hashlib.sha256(
            args.general_record.read_bytes()
        ).hexdigest()
        recipe["general_max_rows"] = args.general_max_rows
    if args.decisions_pool is not None:
        # Only when used. The pool's examples sha256 names it; load_decision_pool refuses
        # examples that no longer match the manifest.
        recipe["decisions_pool_examples_sha256"] = str(json.loads(
            (args.decisions_pool / "manifest.json").read_text(encoding="utf-8")
        )["examples_sha256"])
    if args.max_candidate_pairs is not None:
        # Only when used: whether a near-duplicate search completed depends on it.
        recipe["max_candidate_pairs"] = args.max_candidate_pairs
    if args.replay_shards:
        recipe["replay_shards"] = True
    if args.replay_exclude is not None:
        # Only when used: the hit list decides which replay rows are written.
        recipe["replay_exclude_sha256"] = hashlib.sha256(
            args.replay_exclude.read_bytes()
        ).hexdigest()
    if args.exclude_identity_keys is not None:
        # Only when used, so every recipe written without it hashes as before: the list
        # decides which train rows are written, and the train header names the same digest.
        recipe["exclusions_sha256"] = hashlib.sha256(
            args.exclude_identity_keys.read_bytes()
        ).hexdigest()
    if args.pre_dedupe_drops is not None:
        # Only when used: the list decides which rows dedupe reads.
        recipe["pre_dedupe_drops_sha256"] = hashlib.sha256(
            args.pre_dedupe_drops.read_bytes()
        ).hexdigest()
    if args.max_seq_len is not None:
        # Only when used: it decides which rows are written.
        recipe["max_seq_len"] = args.max_seq_len
    if args.span_collapse_policy is not None:
        # Only when given. It decides which train span slots are written and that collapsed
        # lines share a candidate -- a rule the runtime must serve the same way (G9(a)).
        recipe["span_collapse_policy"] = args.span_collapse_policy
        recipe["span_collapse_policy_scope"] = (
            REPORT_ONLY_SCOPE if args.report_only_slice is not None
            else "train and replay; val refuse-any"
        )
        recipe["span_collapse_non_gold"] = "shared candidate token index (one entry per line)"
    if args.report_only_slice is not None:
        # Only when used. The slice's manifest sha256 names it -- mode, base corpus, pool
        # and examples sha are all inside it -- and its val set is never a gate population.
        recipe["report_only"] = True
        recipe["report_only_slice_manifest_sha256"] = hashlib.sha256(
            (args.report_only_slice / "manifest.json").read_bytes()
        ).hexdigest()
        recipe["defect_download_sha256"] = pool_manifest_shas(args.defect_download)
        recipe["defect_max_rows"] = args.defect_max_rows
    if args.vocab == VOCAB_FULL:
        # Keyed on full, not corpus: every row written before the flag existed used the
        # corpus remap and hashed without this key, so a trimmed set still hashes as before
        # and a full-vocabulary set can never share its recipe_hash.
        recipe["vocab"] = VOCAB_FULL
    if not args.legacy_v5_data_rules:
        # Only under v6 (the default): it decides which rows exist and which survive dedupe.
        # A legacy v5 build records no key, so its recipe_hash is what v5's was.
        recipe["v6_data_rules"] = True
    if args.adapter_visibility != ADAPTER_VISIBILITY_DEFAULT:
        # Stated only when it is not the default, so every public build keeps the recipe_hash it
        # had before the flag existed; a private build is a different artifact and says so.
        recipe["adapter_visibility"] = args.adapter_visibility
    if args.purpose != "train":
        # A purpose-marked set's recipe_hash can never equal a training build's; a training
        # build records no key, so its recipe_hash is what it was (Fable's ruling 3).
        recipe["purpose"] = args.purpose
    # It decides which rows exist (the contradictory-prompt drop runs only under it).
    recipe["max_consistency_rows"] = PIPELINE_MAX_CONSISTENCY_ROWS
    protocol = Protocol(
        # Filled after the run, which is why this is a placeholder only until then: a
        # Protocol is frozen, so the real one is built from what the run measured.
        data_snapshot_hash="pending",
        tokenizer_hash="pending",
        backbone_commit=ref_path.read_text(encoding="utf-8").strip(),
        recipe_hash=hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(),
        seed=DataConfig().seed,
    )
    # `run()` is the work this row describes, and it finishes before the recorder is built
    # below, so the recorder would otherwise time its own metric writes.
    work_t0 = time.monotonic()
    measured = run(**run_kwargs)
    work_s = time.monotonic() - work_t0
    protocol = Protocol(
        data_snapshot_hash=measured.data_snapshot_hash,
        tokenizer_hash=measured.tokenizer_hash,
        backbone_commit=protocol.backbone_commit,
        recipe_hash=protocol.recipe_hash,
        seed=protocol.seed,
    )
    env = Environment.detect(transformers_sha=_transformers_version())
    recorder = RunRecorder(
        Ledger(Path(args.ledger)),
        entry_point=Path(__file__),
        protocol=protocol,
        run_kind="smoke",
        repo=REPO,
        env=env,
        wall_clock_s=work_s,
        # This pipeline tokenises on whatever machine it is run on. On a Mac that is already
        # bought nothing is billed by the hour, and `None` states that. On a rented box the
        # hour bills while this CPU work runs, so the row is priced from --instance and
        # --usd-per-hour; the GH200 hour-0 build of 2026-09-30 wrote its shards and then
        # could not write its row, because nothing here could say what the hour cost.
        cost=_pipeline_cost(env.device, args),
        # The same object the `recipe_hash` above was taken of.
        recipe=recipe,
        quick=True,
        quick_reason=measured.quick_reason,
        notes=measured.notes,
    )
    with recorder:
        # The shard sets this writes are what every FT run downstream trains on, so "which
        # code produced this corpus" is a question asked of its rows more than of any
        # other. `code_commit` cannot answer it: one `-dirty` bit stands for any
        # uncommitted change at all, and is permanent on a box synced by copying files.
        # `RunRecorder.__enter__` has already recorded `code_that_ran` from `entry_point`.
        for name, value in measured.metrics.items():
            recorder.metric(name, value)
        for name, value in measured.gates.items():
            recorder.gate(name, value)
        recorder.noul_rate = NotRun(
            reason="this run tokenizes a corpus; it runs no model, so no noul rate exists"
        )
    row = recorder.row
    if row is None:
        raise SystemExit("the recorder exited without a row; nothing was recorded")
    print(f"\nledger row: {row.row_id}\n  {Path(args.ledger)}")
    return 0


def _transformers_version() -> str:
    try:
        import transformers
    except ModuleNotFoundError:
        return "not-installed"
    return f"transformers=={transformers.__version__}"


if __name__ == "__main__":
    raise SystemExit(main())
