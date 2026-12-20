"""The two artifacts S2 and S4 produce and the trainer consumes — as code, not prose.

S2 writes a [`RemapTable`]; S4 writes token shards described by a [`ShardHeader`]; the
trainer reads both. Three lanes, two shared formats.

**This module exists because a prose contract between lanes has already failed twice in this
repo, on the same day.** `GAP-RT-WIRE-CONTEXT-ENCODING`: `qd_data` emitted `context_b64`
while `qd-runtime` accepted only a JSON integer array, and no caller could satisfy both even
though both lanes' suites were green. `GAP-SCHEMA-LABEL-SET-HASH-TWO-MEANINGS`: one name, two
quantities, again both suites green. In each case the contract was a paragraph, each lane
read it, and each lane implemented something the other could not consume.

So the format here is *executable*. A lane does not implement the shard header from a
description; it imports `ShardHeader` and is bound by its `__post_init__`. There is nothing
left to interpret differently.

## The invariants, and what each is defending against

**`packed` is always `False`.** `docs/plan-corrections.md` SAFETY-2: sequence packing is
unsupported for the hybrid. A GDN layer carries recurrent state *along* the sequence, so two
examples concatenated into one row bleed state across the boundary, and no attention mask
expresses "reset the recurrence here". The damage is silent — loss still falls. Constructing
a header with `packed=True` raises.

**Every token in a shard must survive the remap.** S2 drops ~168K of 248,320 rows; if S4
tokenizes with the full vocabulary and a dropped id reaches the trainer, the embedding lookup
is out of bounds at best and points at an unrelated row at worst. [`RemapTable.encode`]
**raises** on a dropped id and names it. It never substitutes an `UNK`, because a substituted
token is a training example quietly teaching the wrong thing.

**A shard carries its own provenance.** `qd_train.data_access.open_training_data` is the one
door onto training data and it refuses held-out input — but it guards *manifests*. A shard is
derived from a manifest and read by the trainer directly, so without provenance the trainer
would read held-out data through an artifact that never passed the check. Rule 3 would be
satisfied on paper and bypassed by indirection. [`assert_shard_trainable`] is the same check
at the new boundary, and a header without `data_snapshot_hash` cannot be built.

**One bucketing function.** [`bucket_for`] is used by the writer *and* the sampler. Two
implementations of "which bucket is this length in" that disagree at a boundary produce a
padding-waste figure measured against a bucketing nobody trains with.

**One line rule.** [`line_start_indices`] answers "where does a line begin", and a span
slot's pointer head ranges over exactly those positions — so two implementations that
disagree relabel every span by a constant, which `docs/hardening.md` §1 records as
systematic and invisible in accuracy. There were two, both in this package and both called
`line_starts`: S4's over characters and rung 0's over bytes
(`qd_train.byte_context.line_starts`). They disagreed on the empty context — one line
against none — and both suites were green, because the five vectors each was pinned to are
the Rust suite's own and not one of them is empty. The rule now lives here; the byte path
keeps its own offsets because its model's positions *are* bytes, and
`test_artifacts.py::test_the_byte_path_line_rule_is_this_one` holds the two together.
`GAP-S4-LINE-STARTS-SECOND-IMPLEMENTATION`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Final, Self

import numpy as np

from qd_data.config import SPLITS, DataConfig
from qd_data.fingerprint import (
    KNOWN_FINGERPRINT_VERSIONS,
    code_fingerprint,
    describe_drift,
    shard_code_fingerprint,
    uncovered_modules,
)
from qd_data.render import PROMPT_FORMAT

from .data_access import assert_path_not_held_out
from .tristate import NotRun, Ran, TriState

__all__ = [
    "DROPPED",
    "NO_SPAN",
    "REMAP_FORMAT",
    "SHARD_EXPLICIT_MODEL_ARCHITECTURES",
    "SHARD_FORMAT",
    "SHARD_MODEL_ARCHITECTURES",
    "SLOT_CHOICE",
    "SLOT_LM",
    "SLOT_SCORE",
    "SLOT_SPAN",
    "SPAN_ABSTAIN",
    "TOKEN_DTYPE",
    "Batch",
    "ContrastRows",
    "RemapTable",
    "ShardContractViolation",
    "ShardHeader",
    "TokenNotInRemap",
    "assert_remap_covers",
    "assert_shard_trainable",
    "assign_buckets",
    "bucket_for",
    "line_start_indices",
    "padding_waste",
]

REMAP_FORMAT: Final[str] = "qd-remap-v1"
SHARD_FORMAT: Final[str] = "qd-shard-v1"

#: Shard sets no process may open. Key: the full `shard_hash`; value: why. `ShardHeader.from_json`
#: refuses them, so `ShardReader` and every tool that parses a header stop there, with or
#: without `allow_stale_code`. The one registry both languages read is
#: AUDIT/x5-v5r-retire-2026-10-22/retirement.json; this constant and the Rust one in
#: crates/qd-train/src/shards.rs are each tested equal to it. The files stay on disk
#: untouched: ledger rows cite their hashes.
RETIRED_SHARD_SETS: Final[dict[str, str]] = {
    "108082545a66ec3e0b008f8ad7a8425625cd9bc323630f8d0cd186f40e00cdf4":
        "retired: contaminated (LoRA-2B amendment 3)",
    "a485e7f7056d22b9f7e6baf8f19ae64b313db9f3b77b504a094ff1caae3f5d0f":
        "retired: contaminated (LoRA-2B amendment 3)",
    "e8cffbdd95747bf5e1dfe4e5505d5aa7b34fb81b229ce65d7b238373d06927f9":
        "retired: contaminated (LoRA-2B amendment 3)",
}

#: The data-level identity a header records (it records no token-payload digest): the hash of
#: the corpus snapshot the rows were drawn from. A header carrying one of these is refused
#: whatever its `shard_hash`, so a re-hashed copy or a rebuild from the same snapshot is too.
RETIRED_DATA_SNAPSHOTS: Final[dict[str, str]] = {
    "cb4b7d3af8dc57abdafcabd0bac9c31623a409637c45d1c259832230ba84a7b5":
        "retired: contaminated (LoRA-2B amendment 3)",
    "7d11986ad0d07737e6d92b038e77c840ad48a03a91476497e82ca81a230e585c":
        "retired: contaminated (LoRA-2B amendment 3)",
}

#: `old_to_new[i]` for a token the remap dropped. Not a sentinel to be tested for and
#: replaced — a value whose presence in real data is an error.
DROPPED: Final[int] = -1

#: Token ids are stored as `uint32`. The source vocabulary is 248,320, so `uint16` cannot
#: hold a pre-remap id, and `int64` doubles every shard on disk for no reachable value.
TOKEN_DTYPE: Final[str] = "uint32"

#: What a shard set was written for (Fable's ruling 3, 2026-11-10). ``""`` is a training set,
#: which is every set written before the field existed; ``"parity"`` is a tool-parity set (two
#: trainers stepped on identical bytes), built under v6's data rules but outside the v6 training
#: mixture's R1 bound, so no run that keeps weights may read it. A closed vocabulary: a header
#: naming another purpose is refused, as an unknown ``span_collapse_policy`` is.
SHARD_PURPOSES: Final[tuple[str, ...]] = ("", "parity")

#: Model architecture family contract for a shard set. ``""`` is legacy/unspecified (every set
#: written before the field existed; treated as hybrid GDN for SAFETY-2), ``"hybrid_gdn"`` is
#: hybrid Gated DeltaNet + full attention (e.g. Qwen3.5), and ``"dense"`` is a pure dense
#: causal-LM transformer with zero recurrent GDN state (e.g. Qwen3-8B).
SHARD_MODEL_ARCHITECTURES: Final[tuple[str, ...]] = ("", "hybrid_gdn", "dense")
SHARD_EXPLICIT_MODEL_ARCHITECTURES: Final[tuple[str, ...]] = ("hybrid_gdn", "dense")

#: A shard's padding waste gate. `docs/...` S4: "Padding waste <= 15% measured over one epoch
#: of the mixture." Read-only here; rule 2 puts moving it out of an agent's reach.
MAX_PADDING_WASTE: Final[float] = 0.15


class TokenNotInRemap(Exception):
    """A token id reached the remap that the remap dropped. Never recoverable by substitution."""


class ShardContractViolation(Exception):
    """A shard artifact violates the format this module defines."""


def _sha256_hex(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
        h.update(b"\x00")
    return h.hexdigest()


# --- S2's artifact ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RemapTable:
    """The 248,320 -> ~80K vocabulary remap.

    `old_to_new` is `int32[source_vocab_size]`, carrying [`DROPPED`] for a token the remap
    does not keep. `new_to_old` is `int32[vocab_size]`. The two are inverse on the kept set,
    and `__post_init__` checks it rather than trusting the producer: a remap whose tables
    disagree relabels tokens silently, and the loss curve looks fine.
    """

    old_to_new: np.ndarray
    new_to_old: np.ndarray
    tokenizer_hash: str
    special_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.old_to_new.dtype != np.int32 or self.new_to_old.dtype != np.int32:
            raise ShardContractViolation(
                f"remap tables must be int32; got old_to_new={self.old_to_new.dtype}, "
                f"new_to_old={self.new_to_old.dtype}"
            )
        if self.old_to_new.ndim != 1 or self.new_to_old.ndim != 1:
            raise ShardContractViolation("remap tables must be 1-D")
        if not self.tokenizer_hash:
            raise ShardContractViolation(
                "tokenizer_hash is required: a remap is only meaningful against the tokenizer "
                "whose ids it renumbers, and a swapped tokenizer maps wrong ids silently"
            )

        kept = np.flatnonzero(self.old_to_new >= 0)
        if kept.size != self.new_to_old.size:
            raise ShardContractViolation(
                f"{kept.size} kept entries in old_to_new but new_to_old has "
                f"{self.new_to_old.size}; the tables describe different vocabularies"
            )
        if self.new_to_old.size == 0:
            raise ShardContractViolation("a remap that keeps no tokens is not a remap")

        # Inverse on the kept set, both directions. Checked with array ops rather than a loop
        # because this runs over 248,320 entries on every load.
        identity = np.arange(self.new_to_old.size, dtype=np.int32)
        if not np.array_equal(self.old_to_new[self.new_to_old], identity):
            bad = int(np.flatnonzero(self.old_to_new[self.new_to_old] != identity)[0])
            raise ShardContractViolation(
                f"tables are not inverse: new id {bad} maps to old id "
                f"{int(self.new_to_old[bad])}, which maps back to "
                f"{int(self.old_to_new[self.new_to_old[bad]])}"
            )
        if not np.array_equal(self.new_to_old[self.old_to_new[kept]], kept.astype(np.int32)):
            raise ShardContractViolation("tables are not inverse in the old -> new direction")

        missing = [t for t in self.special_ids if not self._kept(t)]
        if missing:
            raise ShardContractViolation(
                f"the remap dropped special token id(s) {missing}. A dropped BOS/EOS/pad is not "
                "a vocabulary saving; it is a model that cannot express the end of a sequence"
            )

    def _kept(self, old_id: int) -> bool:
        return 0 <= old_id < self.old_to_new.size and bool(self.old_to_new[old_id] >= 0)

    @property
    def source_vocab_size(self) -> int:
        return int(self.old_to_new.size)

    @property
    def vocab_size(self) -> int:
        """Rows in the remapped `lm_head`. This is the number a training step pays for."""
        return int(self.new_to_old.size)

    def remap_hash(self) -> str:
        """Identity of this remap. Pinned in the shard header and in the ledger row.

        Over `new_to_old` rather than both tables: the two are inverse, so `new_to_old` plus
        the source size determines `old_to_new` exactly, and hashing both would let a
        corrupted `old_to_new` produce a *different* hash for the same vocabulary.
        """
        return _sha256_hex(
            REMAP_FORMAT.encode(),
            self.tokenizer_hash.encode(),
            str(self.source_vocab_size).encode(),
            self.new_to_old.tobytes(),
        )

    def encode(self, old_ids: np.ndarray) -> np.ndarray:
        """Old ids -> new ids. **Raises** on a dropped id; never substitutes.

        The temptation is an `UNK` fallback. A fallback turns a coverage bug into a corpus
        where some fraction of tokens silently mean "something was here", which trains a model
        to predict that and shows up as nothing worse than slightly worse loss.
        """
        ids = np.asarray(old_ids)
        if ids.size == 0:
            return np.empty(0, dtype=np.int32)
        if ids.min() < 0 or ids.max() >= self.source_vocab_size:
            bad = int(ids.max()) if ids.max() >= self.source_vocab_size else int(ids.min())
            raise TokenNotInRemap(
                f"token id {bad} is outside the source vocabulary [0, {self.source_vocab_size})"
            )
        mapped = self.old_to_new[ids]
        dropped = np.flatnonzero(mapped < 0)
        if dropped.size:
            first = int(dropped[0])
            raise TokenNotInRemap(
                f"{dropped.size} of {ids.size} token(s) were dropped by the remap; the first is "
                f"old id {int(ids.flat[first])} at position {first}. The remap and the corpus "
                "disagree — rebuild the remap over this corpus rather than substituting a token."
            )
        return mapped.astype(np.int32, copy=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "format": REMAP_FORMAT,
            "tokenizer_hash": self.tokenizer_hash,
            "source_vocab_size": self.source_vocab_size,
            "vocab_size": self.vocab_size,
            "special_ids": list(self.special_ids),
            "remap_hash": self.remap_hash(),
        }

    def write(self, path: Path) -> str:
        """Write `<path>.npz` plus a `<path>.json` sidecar. Returns the remap hash."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path.with_suffix(".npz"),
            old_to_new=self.old_to_new,
            new_to_old=self.new_to_old,
        )
        path.with_suffix(".json").write_text(
            json.dumps(self.to_json(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return self.remap_hash()

    @classmethod
    def read(cls, path: Path, *, opener: Callable[[Path], IO[bytes]] | None = None) -> Self:
        """Read and re-verify. The sidecar's `remap_hash` is recomputed, never trusted.

        ``opener`` opens each of the two files (default: a plain open); a caller that has
        already checked the files against rule 3 passes one that proves it is opening them.
        """
        path = Path(path)
        open_file = opener or (lambda p: p.open("rb"))
        with open_file(path.with_suffix(".json")) as fh:
            meta = json.loads(fh.read().decode("utf-8"))
        if meta.get("format") != REMAP_FORMAT:
            raise ShardContractViolation(
                f"{path}: format is {meta.get('format')!r}, expected {REMAP_FORMAT!r}"
            )
        with open_file(path.with_suffix(".npz")) as npz_fh, np.load(npz_fh) as z:
            table = cls(
                old_to_new=z["old_to_new"].astype(np.int32, copy=False),
                new_to_old=z["new_to_old"].astype(np.int32, copy=False),
                tokenizer_hash=meta["tokenizer_hash"],
                special_ids=tuple(int(t) for t in meta.get("special_ids", ())),
            )
        recomputed = table.remap_hash()
        if recomputed != meta.get("remap_hash"):
            raise ShardContractViolation(
                f"{path}: remap_hash on disk is {meta.get('remap_hash')!r} but the tables hash "
                f"to {recomputed!r}. The artifact was modified after it was written."
            )
        return table


# --- S4's artifact ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContrastRows:
    """The v5 contrast rows a train set carries (``qd_train.contrast``).

    ``code.defect_class`` rows whose context is a surviving MMLU/CSQA train twin's question
    and whose gold is the abstention, derived after dedupe, split and the decontamination
    exclusion and never a dedupe or split unit (campaign/v5-preregistered.DRAFT.json
    ``data.sources[4].amended``). ``count`` rows were added; ``sha256`` covers their row ids
    and content hashes in write order; ``seed`` is the draw order's seed.
    """

    count: int
    sha256: str
    seed: int

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count <= 0:
            raise ShardContractViolation(
                f"contrast_rows.count {self.count!r} is not a positive int: a set that "
                "carries no contrast row names none"
            )
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ShardContractViolation(
                f"contrast_rows.sha256 {self.sha256!r} is not a lower-case sha256"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ShardContractViolation(
                f"contrast_rows.seed {self.seed!r} is not a non-negative int"
            )

    def to_json(self) -> dict[str, Any]:
        return {"count": self.count, "sha256": self.sha256, "seed": self.seed}

    @classmethod
    def from_json(cls, raw: object) -> Self:
        if not isinstance(raw, dict) or set(raw) != {"count", "sha256", "seed"}:
            raise ShardContractViolation(
                f"contrast_rows is {raw!r}; a header states it as {{count, sha256, seed}}"
            )
        return cls(count=raw["count"], sha256=raw["sha256"], seed=raw["seed"])


@dataclass(frozen=True, slots=True)
class ShardHeader:
    """What a set of token shards is, and what it was built from.

    Every hash here is a pin the trainer checks before the first step. A shard set whose
    `remap_hash` does not match the remap actually loaded is not a slow run, it is a run whose
    every token id means something else.
    """

    split: str
    data_snapshot_hash: str
    tokenizer_hash: str
    remap_hash: str
    vocab_size: int
    n_sequences: int
    total_tokens: int
    max_seq_len: int
    buckets: tuple[int, ...]
    packed: bool = False
    dtype: str = TOKEN_DTYPE
    format: str = SHARD_FORMAT
    created_at: str = ""
    #: ``{module name: sha256}`` over ``qd_data``'s sources -- the code that turned the
    #: corpus into rows, which the other three hashes do not cover. See
    #: [`qd_data.fingerprint`] for why it is the whole package and why it is source bytes.
    #:
    #: **Empty means "written before this field existed", not "matches".** Those are
    #: different answers and a header cannot be allowed to give the passing one by
    #: omission; `assert_shard_trainable` reports the empty case as `NotRun`.
    code_fingerprint: dict[str, str] = field(default_factory=dict)
    #: Which rule produced ``code_fingerprint``: 1 is every ``qd_data`` module (every header
    #: written before the field), 2 and 3 are ``qd_data.fingerprint.SHARD_CONTENT_MODULES_BY_RULE``
    #: (3 is the current ``SHARD_CONTENT_MODULES``; the readers branch on this number, never on
    #: module counts, and a v2 header's verdict carries ``not_covered``). It is
    #: serialised and hashed only when not 1, so those headers still verify unchanged (the
    #: ``prompt_format`` precedent), and it is covered, so it cannot be edited to move a set
    #: between rules.
    code_fingerprint_version: int = 1
    #: The git revision the corpus was READ AT. Neither of the other pins covers it:
    #: `data_snapshot_hash` hashes the rows that came out, and `code_fingerprint` hashes the
    #: code that turned them into rows -- so a set built from the wrong revision is
    #: self-consistent in both, and every check passes. Recovering it from a ledger row's
    #: free-text notes, which is what today required, is not a pin.
    #:
    #: **Empty means "written before this field existed", not "matches"**, exactly as for
    #: `code_fingerprint`.
    corpus_rev: str = ""
    #: sha256 of the bytes of `qd_train.shards.SEQUENCE_INDEX_NAME`: which `(row_id,
    #: slot_name)` each written sequence is, in write order, and which were excluded and
    #: why. Pinned here so the index cannot be swapped for another set's -- a consumer that
    #: pairs labels to sequences by id is only as right as the file it pairs them from.
    #:
    #: **Empty means "written before this field existed"**; `ShardReader` then reports the
    #: set's slot coverage as `NotRun` and exposes no index rather than one it cannot trust.
    sequence_index_hash: str = ""
    #: What a span slot whose line starts collapse under BPE did when this set was written
    #: (``qd_train.shards.SPAN_COLLAPSE_POLICIES``). **Empty means refuse-any** -- the only
    #: rule before this field existed -- for every set but the ones a gap record names:
    #: GAP-V4-TRAIN-HEADER-OMITS-SPAN-COLLAPSE-POLICY lists train sets written refuse-gold
    #: before the field, whose recipe is the authority.
    span_collapse_policy: str = ""
    #: A report-only set: outside every gate population, scored only by a reader that asks
    #: for one. Gate paths refuse it (:meth:`require_gate_population`).
    report_only: bool = False
    #: sha256 of the ``exclusions.txt`` (``qd-prep containment``) whose identity keys left the
    #: train split before this set was written (``qd_train.exclusions.apply_exclusions``):
    #: Fable's v5 decontamination rule. **Empty means no exclusion was applied**, which is
    #: every set written before the field existed; a trainer whose rebuild applies a list
    #: refuses a set that names none, and the reverse (``tools/real_ft_run.py``).
    exclusions_sha256: str = ""
    #: The v5 contrast rows this train set carries (:class:`ContrastRows`). **None means the
    #: set carries none**, which is every set written before the field existed.
    contrast_rows: ContrastRows | None = None
    #: The prompt layout every sequence in this set was rendered in
    #: (``qd_data.render.PROMPT_FORMAT``; the writer stamps the renderer's). **1 means format
    #: 1**, the question before the context, which is every set written before the field
    #: existed: it is serialised and hashed only when it is not 1, so their headers still
    #: verify (the ``span_collapse_policy`` precedent). :meth:`require_prompt_format` is the
    #: reader's refusal of a set rendered in another format than the code reading it.
    prompt_format: int = 1
    #: What the set was written for (:data:`SHARD_PURPOSES`). **Empty means a training set**,
    #: which is every set written before the field existed: it is serialised and hashed only
    #: when non-empty, so their headers still verify (the ``report_only`` contract), and it is
    #: covered, so it cannot be edited out to pass a parity set off as a training set.
    #: :func:`assert_shard_trainable` refuses a marked set unless the reader admits that
    #: purpose, and refuses an unmarked set to a reader that admits one.
    purpose: str = ""
    #: sha256 of ``loss_weight.npy``, the per-sequence loss weights (ruling D4, 2026-12-04; int32
    #: milli-units, written by :func:`qd_train.shards.encode_loss_weights`, read by the Rust
    #: trainer). **Empty means the set carries none**, every sequence at weight 1.0, which is every
    #: set written before the field existed: it is serialised and hashed only when set, so their
    #: headers still verify, and it is covered, so it cannot be edited out of a weighted set.
    loss_weight_sha256: str = ""
    #: The context window the sequences were fitted to (lane T's ``qd-window-rows`` pre-pass,
    #: ruling R8): exactly ``{path, tokens, truncated_rows, tokens_cut_total,
    #: prepass_summary_sha256}``. **None means the set records none**, which is every set written
    #: before the field existed: serialised and hashed only when set, tagged and last, so their
    #: headers still verify. Byte for byte ``qd_train::shards::WindowProvenance`` (Rust).
    window: dict[str, Any] | None = None
    #: Model architecture family contract (:data:`SHARD_MODEL_ARCHITECTURES`). **Empty means
    #: legacy/unspecified** (treated as hybrid GDN for SAFETY-2), which is every set written
    #: before the field existed: it is serialised and hashed only when non-empty, so earlier
    #: headers verify unchanged. ``"dense"`` marks pure dense causal-LM shards with no GDN
    #: recurrent state.
    model_architecture: str = ""

    def require_gate_population(self, *, where: str) -> None:
        """Refuse a set that is not a gate population: report-only, any span rule but
        refuse-any, or a set written for a purpose other than training. Every gate metric
        reads its val set through this."""
        if (
            self.report_only
            or self.span_collapse_policy not in ("", "refuse-any")
            or self.purpose
        ):
            raise ShardContractViolation(
                f"{where}: this shard set is not a gate population (report_only="
                f"{self.report_only}, span_collapse_policy="
                f"{self.span_collapse_policy or 'refuse-any'}, purpose="
                f"{self.purpose or 'train'}). A gate scores the population it was measured "
                "on; a report-only or purpose-marked set is read by its own scorer only."
            )

    def require_prompt_format(self, *, where: str) -> None:
        """Refuse a set whose sequences were rendered in another prompt format than the one
        ``qd_data.render`` writes now.

        A model trained or scored on these tokens would see one layout here and another from
        every prompt the current code renders -- the needle and OOD suites, serving -- and no
        loss curve shows it. :func:`assert_shard_trainable`'s ``code_fingerprint`` check
        usually refuses the same set too (``render.py`` is in the fingerprint), but it is
        ``NotRun`` on a header without a fingerprint and waived by ``allow_stale_code``; this
        is the format itself, and nothing waives it.
        """
        if self.prompt_format != PROMPT_FORMAT:
            raise ShardContractViolation(
                f"{where}: this shard set was rendered in prompt_format {self.prompt_format}, "
                f"and qd_data.render writes prompt_format {PROMPT_FORMAT}. Its sequences are "
                "another layout than every prompt this code renders; rebuild the set with this "
                "code, or read it with the code that wrote it."
            )

    def __post_init__(self) -> None:
        if self.code_fingerprint_version not in KNOWN_FINGERPRINT_VERSIONS:
            raise ShardContractViolation(
                f"code_fingerprint_version {self.code_fingerprint_version!r} is not a rule "
                f"this reader knows (one of {list(KNOWN_FINGERPRINT_VERSIONS)})"
            )
        if self.format != SHARD_FORMAT:
            raise ShardContractViolation(f"format {self.format!r}, expected {SHARD_FORMAT!r}")
        if (
            not isinstance(self.model_architecture, str)
            or self.model_architecture not in SHARD_MODEL_ARCHITECTURES
        ):
            raise ShardContractViolation(
                f"model_architecture {self.model_architecture!r} is not one of "
                f"{list(SHARD_MODEL_ARCHITECTURES)}"
            )
        if self.packed and self.model_architecture != "dense":
            raise ShardContractViolation(
                "packed=True is refused. docs/plan-corrections.md SAFETY-2: packing is "
                "unsupported for the hybrid — a GDN layer carries recurrent state along the "
                "sequence, so two examples in one row bleed state across the boundary and no "
                "attention mask expresses a reset. The failure is silent; loss still falls."
            )
        if self.split not in SPLITS:
            raise ShardContractViolation(f"split {self.split!r} not one of {SPLITS}")
        if self.dtype != TOKEN_DTYPE:
            raise ShardContractViolation(
                f"dtype {self.dtype!r}: token ids are stored as {TOKEN_DTYPE}. uint16 cannot "
                "hold a pre-remap id from a 248,320-token vocabulary"
            )
        for name in ("data_snapshot_hash", "tokenizer_hash", "remap_hash"):
            if not getattr(self, name):
                raise ShardContractViolation(
                    f"{name} is required. Without it the trainer cannot tell whether these "
                    "shards were built from the data, tokenizer and remap it is about to use"
                )
        for name in ("vocab_size", "n_sequences", "total_tokens", "max_seq_len"):
            if getattr(self, name) <= 0:
                raise ShardContractViolation(f"{name} must be positive, got {getattr(self, name)}")
        if not self.buckets:
            raise ShardContractViolation("at least one bucket boundary is required")
        if list(self.buckets) != sorted(set(self.buckets)):
            raise ShardContractViolation(
                f"buckets must be strictly increasing and unique, got {self.buckets}"
            )
        if self.buckets[-1] < self.max_seq_len:
            raise ShardContractViolation(
                f"largest bucket {self.buckets[-1]} is below max_seq_len {self.max_seq_len}: "
                "a sequence that fits no bucket would be dropped or truncated silently"
            )
        if self.total_tokens < self.n_sequences:
            raise ShardContractViolation(
                f"total_tokens {self.total_tokens} < n_sequences {self.n_sequences}: at least "
                "one sequence is empty"
            )
        if self.span_collapse_policy not in ("", "refuse-any", "refuse-gold"):
            raise ShardContractViolation(
                f"span_collapse_policy {self.span_collapse_policy!r} is not refuse-any or "
                "refuse-gold"
            )
        if self.report_only and self.split != "val":
            raise ShardContractViolation(
                f"report_only on split {self.split!r}: only a val set may be report-only"
            )
        if self.exclusions_sha256 and (
            len(self.exclusions_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.exclusions_sha256)
        ):
            raise ShardContractViolation(
                f"exclusions_sha256 {self.exclusions_sha256!r} is not a lower-case sha256"
            )
        if self.exclusions_sha256 and self.split != "train":
            raise ShardContractViolation(
                f"exclusions_sha256 on split {self.split!r}: the exclusion removes train rows "
                "only, so only a train set (gold or replay) names it"
            )
        if self.contrast_rows is not None and self.split != "train":
            raise ShardContractViolation(
                f"contrast_rows on split {self.split!r}: contrast rows are train rows only"
            )
        if (
            isinstance(self.prompt_format, bool)
            or not isinstance(self.prompt_format, int)
            or self.prompt_format < 1
        ):
            raise ShardContractViolation(
                f"prompt_format {self.prompt_format!r} is not a positive int"
            )
        if not isinstance(self.purpose, str) or self.purpose not in SHARD_PURPOSES:
            raise ShardContractViolation(
                f"purpose {self.purpose!r} is not one of {list(SHARD_PURPOSES)}"
            )
        if self.loss_weight_sha256 and (
            len(self.loss_weight_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.loss_weight_sha256)
        ):
            raise ShardContractViolation(
                f"loss_weight_sha256 {self.loss_weight_sha256!r} is not a lower-case sha256"
            )
        if self.loss_weight_sha256 and self.split != "train":
            raise ShardContractViolation(
                f"loss_weight_sha256 on split {self.split!r}: only a train set carries loss "
                "weights, because a gate scores the population as it was measured"
            )
        if self.window is not None:
            self._check_window()

    def _check_window(self) -> None:
        """The ``window`` record's own refusals, each the Rust reader's."""
        w = self.window
        keys = ("path", "tokens", "truncated_rows", "tokens_cut_total", "prepass_summary_sha256")
        if not isinstance(w, dict) or set(w) != set(keys):
            raise ShardContractViolation(
                f"window is {w!r}; a header states it as {{{', '.join(keys)}}}"
            )
        for k in ("tokens", "truncated_rows", "tokens_cut_total"):
            if isinstance(w[k], bool) or not isinstance(w[k], int) or w[k] < 0:
                raise ShardContractViolation(f"window.{k} is {w[k]!r}, not a non-negative integer")
        for k in ("path", "prepass_summary_sha256"):
            if not isinstance(w[k], str):
                raise ShardContractViolation(f"window.{k} is {w[k]!r}, not a string")
        want = {"train": "train", "val": "eval"}.get(self.split)
        if want is None:
            raise ShardContractViolation(
                f"window on split {self.split!r}: only a train or val set records the window "
                "it was fitted to"
            )
        if w["path"] != want:
            raise ShardContractViolation(
                f"window.path {w['path']!r} on a {self.split!r} set: a {self.split} set is cut "
                f"at the registration's {want!r} window (ruling R8)"
            )
        if w["tokens"] < 2:
            raise ShardContractViolation(
                f"window.tokens {w['tokens']} holds no prompt token and answer token"
            )
        if self.max_seq_len > w["tokens"]:
            raise ShardContractViolation(
                f"max_seq_len {self.max_seq_len} is over window.tokens {w['tokens']}: a sequence "
                "wider than the window it records was fitted to was never cut to it"
            )
        if w["tokens_cut_total"] < w["truncated_rows"]:
            raise ShardContractViolation(
                f"window.tokens_cut_total {w['tokens_cut_total']} is below "
                f"window.truncated_rows {w['truncated_rows']}: every cut row lost at least one "
                "token"
            )
        digest = w["prepass_summary_sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ShardContractViolation(
                f"window.prepass_summary_sha256 {digest!r} is not a lower-case sha256"
            )

    def shard_hash(self) -> str:
        return _sha256_hex(
            SHARD_FORMAT.encode(),
            self.split.encode(),
            self.data_snapshot_hash.encode(),
            self.tokenizer_hash.encode(),
            self.remap_hash.encode(),
            json.dumps(
                {
                    "vocab_size": self.vocab_size,
                    "n_sequences": self.n_sequences,
                    "total_tokens": self.total_tokens,
                    "max_seq_len": self.max_seq_len,
                    "buckets": list(self.buckets),
                },
                sort_keys=True,
            ).encode(),
            # Covered, so the fingerprint cannot be edited out of a header to make a stale
            # shard set look current -- `from_json` recomputes this and refuses a mismatch.
            #
            # Contributes NOTHING when empty, which is what keeps every header written
            # before this field verifying: their `shard_hash` was computed without it, and
            # an absent fingerprint must hash to what it hashed to then. A new set always
            # has a non-empty fingerprint (`code_fingerprint()` refuses to return an empty
            # map), so this branch cannot be reached by anything written from here on.
            *(
                (json.dumps(self.code_fingerprint, sort_keys=True).encode(),)
                if self.code_fingerprint
                else ()
            ),
            # Same contract, same reason: covered so it cannot be edited out, and
            # contributing nothing when empty so every header written before this field
            # still verifies against the hash it was written with.
            *((self.corpus_rev.encode(),) if self.corpus_rev else ()),
            # Same contract again. Tagged, unlike the two above: it is a hex digest that
            # sits after an optional field, and an untagged digest in that position could
            # be read as the field before it by a header that omits one of them.
            *(
                (b"sequence_index_hash:" + self.sequence_index_hash.encode(),)
                if self.sequence_index_hash
                else ()
            ),
            # Same contract, tagged: absent (refuse-any, not report-only) hashes to nothing,
            # so every header written before these fields still verifies.
            *(
                (b"span_collapse_policy:" + self.span_collapse_policy.encode(),)
                if self.span_collapse_policy not in ("", "refuse-any")
                else ()
            ),
            *((b"report_only:true",) if self.report_only else ()),
            # Same contract, tagged: absent (no exclusion) hashes to nothing, so every header
            # written before the field still verifies.
            *(
                (b"exclusions_sha256:" + self.exclusions_sha256.encode(),)
                if self.exclusions_sha256
                else ()
            ),
            # Same contract, tagged: absent (no contrast rows) hashes to nothing, so every
            # header written before the field still verifies.
            *(
                (
                    b"contrast_rows:"
                    + json.dumps(self.contrast_rows.to_json(), sort_keys=True).encode(),
                )
                if self.contrast_rows is not None
                else ()
            ),
            # Same contract, tagged: format 1 (every set written before the field) hashes to
            # nothing, so every v4 header still verifies against the hash it was written with.
            *(
                (b"prompt_format:" + str(self.prompt_format).encode(),)
                if self.prompt_format != 1
                else ()
            ),
            # Same contract, tagged: rule 1 (every earlier header) hashes to nothing.
            *(
                (b"code_fingerprint_version:" + str(self.code_fingerprint_version).encode(),)
                if self.code_fingerprint_version != 1
                else ()
            ),
            # Same contract, tagged and last: a training set (empty) hashes to nothing, so
            # every header written before the field still verifies.
            *((b"purpose:" + self.purpose.encode(),) if self.purpose else ()),
            # Same contract, tagged and after purpose (the Rust reader's order): a set without
            # loss weights (empty) hashes to nothing.
            *(
                (b"loss_weight_sha256:" + self.loss_weight_sha256.encode(),)
                if self.loss_weight_sha256
                else ()
            ),
            # Same contract, tagged and last (the Rust reader's order): a set written without a
            # window (None) hashes to nothing.
            *(
                (b"window:" + json.dumps(self.window, sort_keys=True).encode(),)
                if self.window is not None
                else ()
            ),
            # Same contract, tagged and last: empty (legacy) hashes to nothing, so every header
            # written before the field still verifies.
            *(
                (b"model_architecture:" + self.model_architecture.encode(),)
                if self.model_architecture
                else ()
            ),
            # Same contract, tagged and last (v7): unpacked (False) hashes to nothing so every
            # archived v4/v5/v6 unpacked header still verifies unchanged, while packed=True
            # produces a distinct hash and toggling packed in header.json fails verification.
            *((b"packed:true",) if self.packed else ()),
        )

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "format": self.format,
            "split": self.split,
            "data_snapshot_hash": self.data_snapshot_hash,
            "tokenizer_hash": self.tokenizer_hash,
            "remap_hash": self.remap_hash,
            "vocab_size": self.vocab_size,
            "n_sequences": self.n_sequences,
            "total_tokens": self.total_tokens,
            "max_seq_len": self.max_seq_len,
            "buckets": list(self.buckets),
            "packed": self.packed,
            "dtype": self.dtype,
            "created_at": self.created_at or datetime.now(UTC).isoformat(),
            "code_fingerprint": dict(sorted(self.code_fingerprint.items())),
            "corpus_rev": self.corpus_rev,
            "sequence_index_hash": self.sequence_index_hash,
        }
        # Only when not the default, so a default set's header.json is byte-shaped as before.
        if self.span_collapse_policy not in ("", "refuse-any"):
            out["span_collapse_policy"] = self.span_collapse_policy
        if self.report_only:
            out["report_only"] = True
        if self.exclusions_sha256:
            out["exclusions_sha256"] = self.exclusions_sha256
        if self.contrast_rows is not None:
            out["contrast_rows"] = self.contrast_rows.to_json()
        if self.prompt_format != 1:
            out["prompt_format"] = self.prompt_format
        if self.code_fingerprint_version != 1:
            out["code_fingerprint_version"] = self.code_fingerprint_version
        if self.purpose:
            out["purpose"] = self.purpose
        if self.loss_weight_sha256:
            out["loss_weight_sha256"] = self.loss_weight_sha256
        if self.window is not None:
            out["window"] = dict(self.window)
        if self.model_architecture:
            out["model_architecture"] = self.model_architecture
        out["shard_hash"] = self.shard_hash()
        return out

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> Self:
        if not isinstance(raw.get("report_only", False), bool):
            raise ShardContractViolation(
                f"report_only is {raw['report_only']!r}; a header states it as a JSON boolean"
            )
        prompt_format = raw.get("prompt_format", 1)
        if isinstance(prompt_format, bool) or not isinstance(prompt_format, int):
            # Not coerced: `int("2")`, `int(2.0)` and `int(True)` would each read a header
            # that does not state a format as one that does.
            raise ShardContractViolation(
                f"prompt_format is {prompt_format!r}; a header states it as a JSON integer"
            )
        fp_version = raw.get("code_fingerprint_version", 1)
        if isinstance(fp_version, bool) or not isinstance(fp_version, int):
            raise ShardContractViolation(
                f"code_fingerprint_version is {fp_version!r}; a header states it as a JSON integer"
            )
        purpose = raw.get("purpose", "")
        if not isinstance(purpose, str):
            # Not coerced: str(None) or str(1) would read a header that states no purpose as
            # one that does.
            raise ShardContractViolation(
                f"purpose is {purpose!r}; a header states it as a JSON string"
            )
        model_architecture = raw.get("model_architecture", "")
        if not isinstance(model_architecture, str):
            raise ShardContractViolation(
                f"model_architecture is {model_architecture!r}; a header states it as a JSON string"
            )
        header = cls(
            split=raw["split"],
            data_snapshot_hash=raw["data_snapshot_hash"],
            tokenizer_hash=raw["tokenizer_hash"],
            remap_hash=raw["remap_hash"],
            vocab_size=int(raw["vocab_size"]),
            n_sequences=int(raw["n_sequences"]),
            total_tokens=int(raw["total_tokens"]),
            max_seq_len=int(raw["max_seq_len"]),
            buckets=tuple(int(b) for b in raw["buckets"]),
            packed=bool(raw.get("packed", False)),
            dtype=raw.get("dtype", TOKEN_DTYPE),
            format=raw.get("format", SHARD_FORMAT),
            created_at=raw.get("created_at", ""),
            code_fingerprint={
                str(k): str(v) for k, v in (raw.get("code_fingerprint") or {}).items()
            },
            corpus_rev=str(raw.get("corpus_rev", "")),
            sequence_index_hash=str(raw.get("sequence_index_hash", "")),
            span_collapse_policy=str(raw.get("span_collapse_policy", "")),
            report_only=raw.get("report_only", False) is True,
            exclusions_sha256=str(raw.get("exclusions_sha256", "")),
            contrast_rows=(
                ContrastRows.from_json(raw["contrast_rows"]) if "contrast_rows" in raw else None
            ),
            prompt_format=prompt_format,
            code_fingerprint_version=fp_version,
            purpose=purpose,
            loss_weight_sha256=str(raw.get("loss_weight_sha256", "")),
            window=raw.get("window"),
            model_architecture=model_architecture,
        )
        recorded = raw.get("shard_hash")
        if not isinstance(recorded, str) or not recorded:
            raise ShardContractViolation(
                "header.json carries no shard_hash, so nothing says it is the header that was "
                "written"
            )
        if recorded != header.shard_hash():
            raise ShardContractViolation(
                f"shard_hash on disk is {recorded!r} but the header hashes to "
                f"{header.shard_hash()!r}; the artifact was modified after it was written"
            )
        retired = RETIRED_SHARD_SETS.get(header.shard_hash()) or RETIRED_DATA_SNAPSHOTS.get(
            header.data_snapshot_hash
        )
        if retired is not None:
            raise ShardContractViolation(
                f"shard set {header.shard_hash()} (data snapshot {header.data_snapshot_hash}) "
                f"is {retired}: it holds MMLU test/dev and "
                "CLINC test items, and no process may read it (rule 3). The files stay on disk "
                "for the ledger rows that cite their hashes; see "
                "AUDIT/x5-v5r-retire-2026-10-22/retirement.json."
            )
        return header


#: Supervision kinds. `SLOT_LM` is CPT — next-token over the whole sequence, no slot.
#:
#: It is a *known* kind, so a batch carrying it earns a named refusal rather than the
#: generic "unknown slot kind" one, but it may **not** appear in `Batch.slot_kind`: a batch
#: carrying the slot channel is an FT batch, and an LM row inside one has no gold letter for
#: its `target_index` to name. `Batch._check_supervision` refuses it and says why;
#: `GAP-TRAINER-FT-SLOT-LM-ROW-UNDEFINED`.
SLOT_LM: Final[int] = 0
SLOT_CHOICE: Final[int] = 1
SLOT_SCORE: Final[int] = 2
SLOT_SPAN: Final[int] = 3
_SLOT_KINDS: Final[frozenset[int]] = frozenset({SLOT_LM, SLOT_CHOICE, SLOT_SCORE, SLOT_SPAN})

#: Real tokens a `Batch` row must carry. Two, not one: every objective in this contract
#: supervises a position by its **next** token, so a one-token row has no supervised
#: position at all. See `Batch`'s docstring and
#: `GAP-TRAINER-CPT-REFUSES-LENGTH-ONE-ROWS`. Written as a name rather than a literal `2`
#: because `qd_train.shards._tokenize_checked` states the same floor at write time and the
#: two are one decision.
_MIN_ROW_TOKENS: Final[int] = 2

#: `span_target` for a row that is not a span slot. Not a position.
NO_SPAN: Final[int] = -1

#: `span_target` for a span row whose gold answer is **abstain** — distinct from `NO_SPAN`,
#: which means "this row is not a span at all".
#:
#: The runtime can already express this: `qd-runtime/src/answer.rs:64` sizes the pointer head
#: at `context.line_count() + RESERVED_NOUL_ROWS`, and that extra row is the abstention. Until
#: this sentinel existed the training side had no counterpart, so an unanswerable span could
#: not be encoded at all — and because `qa.answerability` is one of the two held-out families
#: (`qd_data.config.DEFAULT_HELD_OUT_FAMILIES`), the span slot is the *only* place a model
#: would learn to abstain on this corpus. The runtime could say "no evidence"; training could
#: never teach it to. `GAP-S4-ABSTAINING-SPAN-HAS-NO-ENCODING`.
SPAN_ABSTAIN: Final[int] = -2


@dataclass(frozen=True, slots=True)
class Batch:
    """One padded batch: what S4's reader yields and the trainer consumes.

    Defined here rather than in either lane because it is the seam between them, and a seam
    described in two prompts is a seam two lanes implement differently.

    `tokens` is `int32[B, L]` already remapped — new ids, not source ids. `lengths` is the
    real token count per row, so the trainer masks loss rather than training on padding.
    `index` is the batch's deterministic position in the epoch, which is what makes S5's
    bit-exact resume possible: the order is a pure function of `(seed, epoch, batch_tokens)`
    and the shard set — `ShardReader._plan` mixes all four into its `SeedSequence` — never of
    hidden iterator state. The `seed` there is the plan seed, which `tools/real_ft_run.py`'s
    epoch arm sets from `DataConfig().seed` unless `--batch-order seed` makes it the training
    seed.

    All four, stated because this docstring used to say `(seed, epoch)` and
    `run_control.Checkpoint` was written from that sentence: it carried the seed and the
    schedule and neither of the other two. Measured on 2026-09-20, a resume whose
    `batch_tokens` differed by one token produced the same number of batches with the same
    indices, so every check passed and the run trained to completion on a different order.
    An index identifies a position *within* an order; it does not identify the order.
    `Checkpoint.consumed_digest` is what identifies the order.

    # Supervision, and why a letter is not enough

    The first version of this type carried only `tokens` and `lengths`, on the assumption that
    a training example is a sequence whose final token *is* the answer. That holds for `choice`
    and `score`, which decode to a letter. **It does not hold for `span`.**

    `qd_data.render._slot_suffix` gives a `SpanSlot` an empty letter alphabet on purpose — a
    span is a *position*, decoded by a pointer head over line-start tokens, not a vocabulary
    token. The only letter in its option set is `noul`. So under the original type the sole
    gold token available to a span slot was the abstain letter, and **the span head could only
    ever have been trained to abstain** — silently, with a loss curve that looked fine, on the
    slot the plan's headline example (`evidence`) depends on. Found by the S4 lane, which
    escalated it rather than routing around it; `GAP-S4-SPAN-GOLD-HAS-NO-BATCH-CHANNEL`.

    The three supervision fields are all-or-nothing:

    * **CPT**: all three `None`. The objective is next-token over the sequence.
    * **FT**: `slot_kind` and `target_index` required. `span_target` required exactly when some
      row is `SLOT_SPAN`, and `NO_SPAN` on every row that is not.

    There is no third case, and the two settlements below both follow from that.

    `target_index[i]` is the position whose **next** token is the gold letter, so it is
    strictly less than `lengths[i] - 1`. For a span row it identifies the query position the
    pointer head reads from; the gold positions are in `span_target[i]`.

    # Two rows this type used to permit and the trainer then refused

    A constructor that accepts what its only consumer rejects is a contract with two
    readings, and this type exists precisely so there is one. Both of these were opened as
    gaps by the trainer lane against *this* file, and both are settled here rather than in a
    comment on the loop:

    **`SLOT_LM` cannot appear in `slot_kind`** — `GAP-TRAINER-FT-SLOT-LM-ROW-UNDEFINED`.
    `SLOT_LM` is the CPT kind, *"next-token over the whole sequence, no slot"*, and the CPT
    case above is all three fields `None`. So a batch carrying `slot_kind` is an FT batch by
    the taxonomy's own terms, and an LM row inside one has no gold letter — its
    `target_index`, defined as *"the position whose next token is the gold letter"*, names
    nothing. Two readings were available (an LM row deliberately mixed into fine-tuning,
    versus a mislabelled choice/score row) and **both leave the loss curve looking fine**.
    The deciding evidence is that this contract has no don't-care sentinel for
    `target_index`: `span_target` got `NO_SPAN` the moment a row needed to say "not me", and
    the absence of the equivalent here is what says an LM row was never meant to be
    expressible. `qd_train.shards.slot_kind_of` agrees by construction — it returns
    `SLOT_CHOICE`, `SLOT_SCORE` or `SLOT_SPAN` and raises on anything else, so nothing in
    the repo ever writes one.

    **A row must carry at least two real tokens** —
    `GAP-TRAINER-CPT-REFUSES-LENGTH-ONE-ROWS`. Under CPT, position `p` is supervised only
    when `p < lengths - 1`; under FT, `target_index` must lie in `[0, lengths - 1)`, an empty
    range at `lengths == 1`. So a one-token row supervises nothing under *either* objective
    while still being loaded, padded and paid for — the same shape of error as training on
    padding, in the opposite direction. FT already refused it as a side effect of the
    `target_index` range check, and `qd_train.shards._tokenize_checked` refuses it at write
    time (`ids.size < 2`), where the message can name the source row; only this constructor
    permitted it, and only for CPT. Stating it once here makes the constructor and both
    consumers agree.
    """

    tokens: np.ndarray
    lengths: np.ndarray
    bucket: int
    index: int
    slot_kind: np.ndarray | None = None
    target_index: np.ndarray | None = None
    span_target: np.ndarray | None = None
    line_starts: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.tokens.ndim != 2:
            raise ShardContractViolation(f"tokens must be 2-D [B, L], got {self.tokens.shape}")
        if self.tokens.dtype != np.int32:
            raise ShardContractViolation(
                f"tokens must be int32 (post-remap ids), got {self.tokens.dtype}"
            )
        if self.lengths.ndim != 1 or self.lengths.size != self.tokens.shape[0]:
            raise ShardContractViolation(
                f"lengths must be 1-D with one entry per row: {self.lengths.shape} vs "
                f"{self.tokens.shape}"
            )
        if self.lengths.size == 0:
            raise ShardContractViolation("an empty batch is not a batch")
        if int(self.lengths.min()) <= 0:
            raise ShardContractViolation("every row must carry at least one real token")
        if int(self.lengths.min()) < _MIN_ROW_TOKENS:
            short = np.flatnonzero(self.lengths < _MIN_ROW_TOKENS)
            raise ShardContractViolation(
                f"row(s) {short.tolist()[:16]} carry "
                f"{self.lengths[short].tolist()[:16]} real token(s); every row needs at least "
                f"{_MIN_ROW_TOKENS}. CPT supervises position p only when p < lengths-1, and "
                "FT's target_index must lie in [0, lengths-1) -- an empty range here -- so a "
                "one-token row supervises nothing under either objective while still being "
                "loaded, padded and paid for. qd_train.shards._tokenize_checked refuses these "
                "at write time, where the message can name the source row"
            )
        if int(self.lengths.max()) > self.tokens.shape[1]:
            raise ShardContractViolation(
                f"length {int(self.lengths.max())} exceeds the padded width "
                f"{self.tokens.shape[1]}: a row claims more tokens than it has"
            )
        if self.index < 0:
            raise ShardContractViolation(f"index must be non-negative, got {self.index}")
        self._check_supervision()

    def _check_supervision(self) -> None:
        present = [f is not None for f in (self.slot_kind, self.target_index)]
        if not any(present):
            if self.span_target is not None:
                raise ShardContractViolation(
                    "span_target without slot_kind/target_index: nothing says which rows are "
                    "spans, so the pointer loss would be applied to whatever happened to be there"
                )
            return  # CPT: next-token over the sequence, no slot supervision
        if not all(present):
            raise ShardContractViolation(
                "slot_kind and target_index are all-or-nothing: a batch carrying one without "
                "the other supervises a position whose kind is unknown"
            )

        b = self.tokens.shape[0]
        kinds = self.slot_kind
        idx = self.target_index
        assert kinds is not None and idx is not None  # narrowed by the checks above
        if kinds.shape != (b,) or idx.shape != (b,):
            raise ShardContractViolation(
                f"slot_kind {kinds.shape} and target_index {idx.shape} must both be [{b}]"
            )
        unknown = sorted({int(k) for k in kinds.tolist()} - _SLOT_KINDS)
        if unknown:
            raise ShardContractViolation(
                f"unknown slot kind(s) {unknown}; expected {sorted(_SLOT_KINDS)}"
            )
        lm_rows = np.flatnonzero(kinds == SLOT_LM)
        if lm_rows.size:
            raise ShardContractViolation(
                f"row(s) {lm_rows.tolist()[:16]} carry SLOT_LM in a batch that also carries the "
                "slot channel. SLOT_LM is the CPT kind -- next-token over the whole sequence, "
                "no slot -- and the contract's CPT case is all three supervision fields None, "
                "so a batch with slot_kind is an FT batch. Such a row has no gold letter, so "
                "its target_index names nothing: it is either an LM row meant to be mixed into "
                "fine-tuning, for which this contract has no target_index don't-care sentinel, "
                "or a mislabelled choice/score row. The two train different objectives and both "
                "leave the loss curve looking fine, so the writer says which rather than the "
                "trainer guessing. GAP-TRAINER-FT-SLOT-LM-ROW-UNDEFINED"
            )
        # The supervised position's NEXT token is the gold letter, so it cannot be the last one.
        if int(idx.min()) < 0 or bool(np.any(idx >= self.lengths - 1)):
            bad = int(np.flatnonzero((idx < 0) | (idx >= self.lengths - 1))[0])
            raise ShardContractViolation(
                f"target_index[{bad}]={int(idx[bad])} is not in [0, lengths[{bad}]-1) with "
                f"lengths[{bad}]={int(self.lengths[bad])}: the supervised position's next token "
                "is the gold, so the last position supervises nothing"
            )

        is_span = kinds == SLOT_SPAN
        if not bool(is_span.any()):
            # Checked here rather than in `_check_line_starts`, which is only reached once a
            # span row exists — putting it there made it unreachable, and the test for it
            # passed vacuously until the test itself was run.
            if self.line_starts is not None:
                raise ShardContractViolation(
                    "line_starts without any SLOT_SPAN row: the candidate set is only "
                    "meaningful for a pointer head"
                )
            if self.span_target is not None and bool(np.any(self.span_target != NO_SPAN)):
                raise ShardContractViolation(
                    "span_target carries positions but no row is SLOT_SPAN"
                )
            return
        if self.span_target is None:
            raise ShardContractViolation(
                f"{int(is_span.sum())} row(s) are SLOT_SPAN but span_target is absent. A span "
                "answer is a position, not a letter — without this channel the only gold "
                "available is the noul letter, and the span head learns to abstain always"
            )
        if self.span_target.shape != (b, 2):
            raise ShardContractViolation(
                f"span_target must be [{b}, 2] (start, end), got {self.span_target.shape}"
            )
        starts, ends = self.span_target[:, 0], self.span_target[:, 1]
        if bool(np.any(self.span_target[~is_span] != NO_SPAN)):
            raise ShardContractViolation(
                f"a non-span row carries a span position; non-span rows must be {NO_SPAN}"
            )

        # A span row either points at evidence or abstains. Half of each is a row whose gold
        # nobody can read: it would train the start head on a position and the end head on the
        # abstain row, for the same answer.
        abstaining = is_span & (starts == SPAN_ABSTAIN) & (ends == SPAN_ABSTAIN)
        half = is_span & ((starts == SPAN_ABSTAIN) != (ends == SPAN_ABSTAIN))
        if bool(half.any()):
            bad = int(np.flatnonzero(half)[0])
            raise ShardContractViolation(
                f"span_target[{bad}] is ({int(starts[bad])}, {int(ends[bad])}): a span row "
                f"abstains in both positions or neither, never one"
            )
        pointing = is_span & ~abstaining

        if bool(np.any(starts[pointing] < 0)) or bool(np.any(ends[pointing] < 0)):
            raise ShardContractViolation(
                f"a SLOT_SPAN row must carry real start/end positions, or {SPAN_ABSTAIN} "
                f"(SPAN_ABSTAIN) in both to abstain"
            )
        if bool(np.any(starts[pointing] > ends[pointing])):
            bad = int(np.flatnonzero(pointing & (starts > ends))[0])
            raise ShardContractViolation(
                f"span_target[{bad}] is ({int(starts[bad])}, {int(ends[bad])}): start is after end"
            )
        if bool(np.any(ends[pointing] >= self.lengths[pointing])):
            bad = int(np.flatnonzero(pointing & (ends >= self.lengths))[0])
            raise ShardContractViolation(
                f"span_target[{bad}] ends at {int(ends[bad])} but that row holds "
                f"{int(self.lengths[bad])} tokens: the span points past the sequence"
            )

        self._check_line_starts(is_span, pointing, starts, ends)

    def _check_line_starts(
        self,
        is_span: np.ndarray,
        pointing: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
    ) -> None:
        """The pointer head's candidate set, and the invariant that makes a gold checkable.

        `docs/schema-api.md` decodes a span as a *pointer head over line-start tokens*, so the
        candidates are not "every position" — and training over every position while serving
        over line starts is a train/serve mismatch that no loss curve shows.

        The invariant worth having is the last one below: **a span gold must land on a
        line-start token.** A line→token mapping is several conversions deep (gold line → line
        start in the escaped region → character offset → token index), and a mapping that is
        wrong by a line or by an escape still yields a plausible in-range token. Requiring the
        gold to coincide with a candidate is what turns that from plausible into checked.
        """
        b = self.tokens.shape[0]
        if self.line_starts is None:
            raise ShardContractViolation(
                f"{int(is_span.sum())} row(s) are SLOT_SPAN but line_starts is absent. The "
                "pointer head ranges over line-start tokens; without the candidate set the "
                "trainer would either score every position — a train/serve mismatch against "
                "qd-runtime — or re-derive line starts beside qd_data.render, which is how the "
                "same span label comes to point at two different lines"
            )
        if self.line_starts.dtype != np.bool_:
            raise ShardContractViolation(
                f"line_starts must be a bool mask, got {self.line_starts.dtype}"
            )
        if self.line_starts.shape != self.tokens.shape:
            raise ShardContractViolation(
                f"line_starts must be [{b}, {self.tokens.shape[1]}] like tokens, got "
                f"{self.line_starts.shape}"
            )

        for i in np.flatnonzero(is_span):
            row, n = self.line_starts[i], int(self.lengths[i])
            if bool(row[n:].any()):
                raise ShardContractViolation(
                    f"line_starts[{i}] marks a candidate at or past position {n}, which is "
                    "padding: the pointer head would be free to answer with a padded position"
                )
            if not bool(row[:n].any()):
                raise ShardContractViolation(
                    f"line_starts[{i}] marks no candidate in {n} real token(s); a sequence has "
                    "at least one line, so an empty candidate set is a mapping failure"
                )

        for i in np.flatnonzero(pointing):
            row = self.line_starts[i]
            for name, pos in (("start", int(starts[i])), ("end", int(ends[i]))):
                if not bool(row[pos]):
                    raise ShardContractViolation(
                        f"span_target[{i}] {name}={pos} is not a line-start token. The gold must "
                        "coincide with a candidate the pointer head can actually select — a "
                        "line→token mapping that is off by a line still lands on a plausible "
                        "in-range token, and this is the check that separates the two"
                    )

    @property
    def padding_fraction(self) -> float:
        """Padded positions in this batch that carry no token."""
        total = self.tokens.size
        return (total - int(self.lengths.sum())) / total


# --- shared functions both the writer and the sampler must agree on -------------------------


def bucket_for(length: int, buckets: Sequence[int]) -> int:
    """Index of the smallest bucket that fits `length`.

    One implementation, imported by the writer and by the sampler. Two implementations that
    disagree at a boundary give a padding-waste number measured against a bucketing nobody
    trains with — and the disagreement is invisible because both are individually plausible.
    """
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    for i, b in enumerate(buckets):
        if length <= b:
            return i
    raise ValueError(
        f"length {length} exceeds the largest bucket {buckets[-1]}; a sequence that fits no "
        "bucket must be refused at write time, not truncated at read time"
    )


def assign_buckets(lengths: Sequence[int], buckets: Sequence[int]) -> list[int]:
    """`bucket_for` over many lengths."""
    return [bucket_for(int(n), buckets) for n in lengths]


def line_start_indices(text: str | bytes) -> tuple[int, ...]:
    """Indices at which each line begins: 0-based indices, for 1-based line numbers.

    **The one statement of "where does a line begin" on the Python side**, for the same
    reason [`bucket_for`] is the one statement of "which bucket is this length in". A span
    slot's pointer head ranges over exactly these positions, so a second implementation
    that disagrees does not fail — it relabels every span by a constant, and
    `docs/hardening.md` §1 records that as systematic and invisible in accuracy.

    The rule is `crates/qd-runtime/src/context.rs`'s, which owns it for the whole system:

    * `\\n` terminates a line;
    * a trailing `\\n` does **not** open an empty final line;
    * `\\r` is ordinary content, never a second terminator (CRLF is where byte offsets and
      line numbers diverge, so a bare CR is not allowed to silently become one);
    * and an **empty input has no lines at all** — `Context::line_count` (context.rs:167)
      special-cases it to `0`, and `answer.rs:64` sizes the pointer head at
      `line_count + RESERVED_NOUL_ROWS`, so an empty context serves the abstain row alone.

    That last rule is the one the two Python implementations disagreed on. `\\n` is one
    byte and one character, so the *grid* is the same whichever unit is counted: this
    returns character indices for a `str` and byte indices for `bytes`, and the number of
    lines is the same either way. S4 wants characters, because a tokenizer's offset
    mapping is expressed in them; rung 0's `qd_train.byte_context` wants bytes, because
    its model's positions *are* bytes.
    """
    if isinstance(text, str):
        newline: str | int = "\n"
    elif isinstance(text, bytes | bytearray):
        newline = 0x0A
    else:
        raise TypeError(
            f"line_start_indices takes str or bytes, got {type(text).__name__}. A "
            "sequence of anything else has no line rule, and coercing one here is how a "
            "caller comes to count lines in something that is not text."
        )
    if not text:
        return ()
    last = len(text) - 1
    out = [0]
    for i, ch in enumerate(text):
        if ch == newline and i != last:
            out.append(i + 1)
    return tuple(out)


def padding_waste(lengths: Sequence[int], buckets: Sequence[int]) -> TriState:
    """Fraction of padded positions that carry no token, against the S4 gate.

    Returns `NotRun` on an empty input rather than a vacuous pass: a waste figure over zero
    sequences is `0/0`, and reporting that as 0% waste would let an empty shard set clear the
    gate. Python's `all([])` being `True` is the same trap one level down.
    """
    if not lengths:
        return NotRun(
            reason="no sequences: padding waste over an empty shard set is 0/0, and reporting "
            "it as 0% would let an empty set pass the gate"
        )
    real = 0
    padded = 0
    for n in lengths:
        real += int(n)
        padded += int(buckets[bucket_for(int(n), buckets)])
    waste = (padded - real) / padded
    return Ran(
        passed=waste <= MAX_PADDING_WASTE,
        value=round(waste, 6),
        n=len(lengths),
        n_total=len(lengths),
        detail=(
            f"{padded - real} padding of {padded} positions ({waste:.2%}) over "
            f"{len(lengths)} sequences; gate is <= {MAX_PADDING_WASTE:.0%}. buckets={list(buckets)}"
        ),
    )


def assert_remap_covers(token_ids: np.ndarray, remap: RemapTable) -> None:
    """Every id in `token_ids` survives `remap`, or raise naming the first that does not.

    The cross-lane check between S2 and S4. Each lane is individually correct — S2 keeps the
    tokens it measured, S4 tokenizes the corpus it was given — and the system is still broken
    if those two corpora are not the same one. That is the exact shape of the two contract
    failures this module's docstring opens with, so it is asserted here rather than assumed.
    """
    remap.encode(np.asarray(token_ids).reshape(-1))


def _not_covered_note(recorded: dict[str, str]) -> str:
    """``; not_covered: [a.py, b.py]`` for a rule that fingerprints fewer modules than the
    current one, else empty. A pass over a narrower list is a pass about those modules only."""
    modules = uncovered_modules(recorded)
    return f"; not_covered: [{', '.join(modules)}]" if modules else ""


def _shard_code_not_covered_check(header: ShardHeader) -> TriState:
    """The current rule's modules this header's recorded fingerprint cannot vouch for: a set
    difference over what it recorded (``uncovered_modules``), plus any listed module whose
    recorded digest is not the code loaded now, so a drifted set read with ``allow_stale_code``
    is marked too.

    ``Ran`` whose ``value`` is the comma-joined list ("" when nothing is uncovered), so a
    ledger row can carry it. ``passed`` is True because the question is answered, not because
    the answer is empty: read ``value``. A header with no fingerprint cannot say, and is
    ``NotRun`` for the same reason ``shard_code_current`` is.
    """
    if not header.code_fingerprint:
        return NotRun(
            reason="the header carries no code_fingerprint, so which modules it covers is unknown"
        )
    modules = uncovered_modules(header.code_fingerprint)
    return Ran(
        passed=True,
        value=",".join(modules),
        detail=f"not_covered: [{', '.join(modules)}]",
    )


def _shard_code_check(header: ShardHeader, *, path: Path) -> TriState:
    """Whether the ``qd_data`` that is loaded now is the ``qd_data`` that wrote this set.

    Tri-state rather than a boolean because there are three answers and the middle one is
    the reason this function exists in a repository with rule 5. A header written before
    `code_fingerprint` existed cannot answer the question, and reporting that as a pass
    would make "this set is current" and "nobody looked" the same string in a ledger row.
    """
    if not header.code_fingerprint:
        return NotRun(
            reason=(
                f"{path}: this shard set's header carries no code_fingerprint, so it was "
                "written before the generating code was pinned. Whether qd_data has "
                "changed since cannot be decided from it -- regenerate the set to find "
                "out, or read it knowing the question is open."
            )
        )
    version = header.code_fingerprint_version
    v1 = version == 1
    # The rule the header records picks the list it is verified over (a v2 header over rule
    # 2's frozen list, so rule 3's additions are not "added since"); never a module count.
    current = code_fingerprint() if v1 else shard_code_fingerprint(rule=version)
    rule = (
        "v1 rule, every qd_data module, header predates the shard-content list"
        if v1
        else f"v{version} rule, shard-content modules"
    )
    drift = describe_drift(header.code_fingerprint, current)
    if not drift:
        return Ran(
            passed=True,
            value=len(current),
            detail=(
                f"{len(current)} qd_data module(s) hash as they did when this shard set "
                f"was written ({rule}){_not_covered_note(header.code_fingerprint)}"
            ),
        )
    return Ran(
        passed=False,
        value=len(current),
        detail=(
            f"{path}: qd_data has changed since this shard set was written ({rule}) -- {drift}. "
            "The corpus, tokenizer and remap hashes all still match, because none of them "
            "covers the code that turns the corpus into rows: this set's labels were "
            "produced by code that is no longer what would run. Regenerate the shard set, "
            "or pass allow_stale_code=True to read it deliberately."
        ),
    )


def _shard_rev_check(header: ShardHeader, *, path: Path, expect_rev: str | None) -> TriState:
    """Whether this shard set was built from the revision the caller is about to assume.

    The third pin, and the one neither of the others can stand in for. ``data_snapshot_hash``
    hashes the rows that came *out*; ``code_fingerprint`` hashes the code that turned them
    into rows. A set built from the **wrong revision** is self-consistent in both -- the
    rows really are the hash of those rows, and the code really is the code that ran -- so
    every check passes and the corpus is still not the one the caller means.

    It matters because ``tools/real_ft_run.py`` does not read labels out of the shard set:
    it RECONSTRUCTS them from the repository at ``--rev`` and pairs them with the set's
    sequences. Today a mismatch was caught only because it happened to move the row COUNT,
    321 against 341. A revision that changes which rows exist without changing how many
    produces no refusal at all, and every label lands on the wrong sequence.

    Three answers, and the middle one is why this is a ``TriState``:

    * the caller named no revision -- nothing was compared, and that is not a pass;
    * the header carries none -- written before the field existed, so the question cannot
      be decided from it;
    * both present -- compared, and a mismatch is a refusal.
    """
    if not header.corpus_rev:
        return NotRun(
            reason=(
                f"{path}: this shard set's header carries no corpus_rev, so the revision "
                "its corpus was read at is not recorded anywhere except, if you are lucky, "
                "a ledger row's free-text notes. Regenerate the set to pin it."
            )
        )
    if not expect_rev:
        return NotRun(
            reason=(
                f"{path}: the header pins corpus_rev={header.corpus_rev}, and this caller "
                "named no revision to check it against. The set says what it was built "
                "from; nobody said what it was supposed to be built from."
            )
        )
    if header.corpus_rev == expect_rev:
        return Ran(
            passed=True,
            value=header.corpus_rev,
            detail=(
                f"this shard set was built from {header.corpus_rev}, which is the revision "
                "this run reads its labels at"
            ),
        )
    return Ran(
        passed=False,
        value=header.corpus_rev,
        detail=(
            f"{path}: this shard set was built from {header.corpus_rev} and this run reads "
            f"its labels from {expect_rev}. The corpus, tokenizer, remap and code hashes all "
            "still match, because none of them covers WHICH REVISION was read: the labels "
            "would be reconstructed from a different tree than the sequences came from, and "
            "a revision that changes which rows exist without changing how many produces no "
            "other symptom. Regenerate the set at this revision, or read it deliberately "
            "with allow_rev_mismatch=True."
        ),
    )


def assert_shard_trainable(
    header: ShardHeader,
    *,
    config: DataConfig,
    path: Path,
    repo_root: Path,
    allow_stale_code: bool = False,
    expect_rev: str | None = None,
    allow_rev_mismatch: bool = False,
    admit_purpose: str | None = None,
) -> dict[str, TriState]:
    """Rule 3 at the shard boundary. Refuses a held-out split, loudly.

    **The purpose question (Fable's ruling 3).** A set whose header names a ``purpose`` (a
    parity set) is refused unless ``admit_purpose`` names that purpose, and a training set
    (no purpose) is refused to a reader that passed ``admit_purpose``: a parity run may not
    quietly consume the training set, and no reader that keeps weights reaches a parity set by
    omission. ``None`` is every existing caller, which therefore refuses every marked set.

    `open_training_data` guards manifests, but the trainer reads *shards*. Without this the
    held-out check is satisfied on paper and bypassed by indirection: nothing stops a shard set
    built from the held-out manifest being opened by a training process.

    **Two questions, and this used to ask only one.** The split check below reads
    `header.split` — what the shard set *says about itself*. It does not read where the shard
    set *is*. Measured before `repo_root` was threaded here: a shard set at
    `data/heldout/shards-train` whose header honestly declares `split="train"` was refused by
    [`qd_train.data_access.assert_path_not_held_out`] and **admitted** here, `passed=True`. The
    two doors disagreed, and the trainer goes through this one.

    `ShardReader` had taken a `repo_root` since it was written and passed it nowhere — the
    parameter for the check existed, and the check did not. Both questions are asked now, the
    path one first, and the location is the one a header cannot lie about.

    `repo_root` is required rather than optional on purpose. An optional root would let a
    caller omit it and get a pass that skipped the path check, which is the shape
    `assert_path_not_held_out` refuses an empty `held_out_roots` for, one level up.

    **The third question: is this shard set's code still the loaded code?** The three
    hashes above pin the corpus, the tokenizer and the remap, and between the corpus and
    the rows sits `qd_data`, which nothing pinned. A shard set therefore stayed "current"
    through any edit to the module that decides which label attaches to which row. See
    [`qd_data.fingerprint`] for the measured incident.

    `allow_stale_code` is the deliberate exception, named after
    `write_shards(allow_contradictions=...)` and `build_optimizer(allow_frozen_moments=...)`
    and for their reason: reading a stale set on purpose is a real thing to want -- to
    inventory it, to compare it against its successor, to reproduce an old row -- and it
    must be said out loud rather than reachable by forgetting. It does not silence the
    check, which is reported either way; it only declines to raise on it.
    """
    code_check = _shard_code_check(header, path=path)
    if isinstance(code_check, Ran) and not code_check.passed and not allow_stale_code:
        raise ShardContractViolation(str(code_check.detail))
    rev_check = _shard_rev_check(header, path=path, expect_rev=expect_rev)
    if isinstance(rev_check, Ran) and not rev_check.passed and not allow_rev_mismatch:
        raise ShardContractViolation(str(rev_check.detail))

    assert_path_not_held_out(path, config=config, repo_root=repo_root)
    if header.split == "heldout":
        raise ShardContractViolation(
            f"{path}: this shard set's split is 'heldout'. Rule 3 — held-out data is never read "
            "by a training process. The shards are derived from a manifest the same rule "
            "already refused; reading them here would bypass that check by indirection."
        )
    if header.split not in ("train", "val"):
        raise ShardContractViolation(
            f"{path}: split {header.split!r} is not a trainable split"
        )
    if admit_purpose is not None and admit_purpose not in SHARD_PURPOSES[1:]:
        raise ShardContractViolation(
            f"admit_purpose {admit_purpose!r} is not one of {list(SHARD_PURPOSES[1:])}"
        )
    if header.purpose and header.purpose != admit_purpose:
        raise ShardContractViolation(
            f"{path}: this shard set was written for purpose {header.purpose!r} (Fable's ruling "
            "3: built under v6's data rules but outside the v6 training mixture), and this "
            f"reader admits {admit_purpose!r}. Only a reader that names the purpose opens it."
        )
    if admit_purpose is not None and not header.purpose:
        raise ShardContractViolation(
            f"{path}: this reader admits only purpose {admit_purpose!r} sets, and this is a "
            "training set (no purpose); a purpose run does not read the training set"
        )
    return {
        "shard_purpose_admitted": Ran(
            passed=True,
            value=header.purpose or "train",
            detail=f"admit_purpose={admit_purpose!r}",
        ),
        # Recorded, not merely performed: a check whose only trace is the absence of an
        # exception is indistinguishable from a check that was never wired in. That is how
        # this one came to be missing for as long as it was.
        "shard_rev_matches": rev_check,
        "shard_path_not_held_out": Ran(passed=True, value=str(path)),
        "shard_split_trainable": Ran(passed=True, value=header.split),
        "shard_provenance_pinned": Ran(
            passed=True,
            value=header.shard_hash(),
            detail=(
                f"data_snapshot_hash={header.data_snapshot_hash[:16]}… "
                f"tokenizer_hash={header.tokenizer_hash[:16]}… "
                f"remap_hash={header.remap_hash[:16]}…"
            ),
        ),
        "shard_not_packed": Ran(
            passed=not header.packed,
            value=header.packed,
            detail=(
                "SAFETY-2: packed dense shard (refused on hybrid GDN bases)"
                if header.packed
                else "SAFETY-2: packing is unsupported for the hybrid; the header cannot be "
                "constructed with packed=True"
            ),
        ),
        "held_out_families_configured": Ran(
            passed=True, value=len(config.held_out_families),
            detail=f"{sorted(config.held_out_families)}",
        ),
        "shard_code_current": code_check,
        "shard_code_not_covered": _shard_code_not_covered_check(header),
    }
