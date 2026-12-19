"""Near-duplicate removal, run across pool **and** held-out **before** the split.

``docs/hardening.md`` section 2, in full, because both the rule and its stated
reason constrain the implementation:

    **Repo-level split, never row-level.** Keep the repo name on every row from the
    pull onward. **Repo-level is not sufficient by itself.** Vendored trees, forks
    and copied files put the same code in two repos. MinHash dedupe at 0.8 Jaccard
    runs **across pool and held-out before splitting**.

Running it after the split would be a different and much weaker check: it would
find duplicates *within* train and *within* held-out and leave every cross-split
pair -- the only ones that leak -- in place. :func:`dedupe` therefore takes one
undifferentiated collection of rows and has no notion of splits at all; the
splitter runs on its output.

Two things about *what* is compared were wrong in the obvious implementation and
are worth stating, because both were found by running it:

**The unit is a content unit, not an example.** One ``bigcode/commitpackft`` row
produces three examples -- commit intent, language id, change scope -- from the same
file. Comparing examples makes those three exact duplicates of one another, and a
naive dedupe deletes two thirds of the mixture while reporting a clean pass. A
content unit is ``(identity_key, digest(dedupe_text))``; every example sharing one
is one node, and a dropped unit takes all its examples with it.

**Only *cross-repo* duplicates are dropped.** The hazard named above is a file that
appears in two repositories, because that is the one a repo-level split cannot
separate. Two near-identical rows inside one repository always land on the same side
of the split, so dropping them removes data without removing any leak -- and for
``rajpurkar/squad_v2`` it removes almost everything, since several questions share
one passage and sit at Jaccard ~0.85 by construction. Within-repo near-duplicates
are therefore **counted and reported**, never silently deleted; the count is in the
manifest so the redundancy is visible rather than assumed away.

**Which of a cross-repo pair survives is deterministic**, and ``config.dedupe_keep_rule``
says how. v5's rule (``lexical``, the default) keeps the lexicographically smallest unit key
in each connected component, whatever its split -- so a train copy whose key sorts first
removes its val twin, and no later exclusion can bring that twin back
(GAP-QD-DATA-DEDUPE-KEEP-RULE-LEXICAL-SPLIT-BLIND-2026-10-03). v6's rule (``split_priority``)
keeps the unit its split protects most -- held-out, then val, then train -- and only among
equals the smallest key. A unit's split is the most protected split of any of its rows
(``qd_data.split.planned_split``): one file can carry a held-out-family example beside
trained ones, and then the unit is held-out evidence. Either way the survivor is a pure
function of the component; "whichever came first" would depend on iteration order and would
move ``data_snapshot_hash`` between runs over the same corpus.

**Every stage reports a tri-state.** A candidate-pair set that hit its bound is
``NotRun`` with the bound in the reason, never a clean dedupe over a partial pair
list. That is the difference between "no near-duplicates" and "we stopped looking".

**Structured decision rows are deduped by exact content, not by MinHash** (Fable's
ruling, ``AUDIT/finalize-2026-10-03/dedupe-probe/RULING.md``). A row whose
``metadata[NEAR_DUPLICATE_POLICY_KEY]`` is :data:`EXACT_CONTENT` -- the structured Open-Jev
families -- shares ~2 KB of rule prose with its neighbours and carries its own facts as
compact JSON that whitespace shingles barely see, so MinHash at 0.8 paired *distinct
problems* (31-77% of the pairs it proposed had different gold answers) and its candidate
search overflowed its bound. Such a row is a duplicate only of a row with the same
``dedupe_text`` digest, in any repo, and it never enters the candidate search. The
report says so -- the rows searched, the rows scoped out by family, and the ruling -- so
a search over part of the corpus never reads as a search over all of it. A corpus with
no such row takes exactly the path above and reports exactly what it reported before.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import subprocess
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

from qd_train.tristate import NotRun, Ran, TriState

from .config import (
    DEDUPE_KEEP_LEXICAL,
    DEDUPE_KEEP_SPLIT_PRIORITY,
    DEFAULT_MAX_CANDIDATE_PAIRS,
    SPLITS,
    DataConfig,
)
from .minhash import (
    BandConfig,
    MinHasher,
    choose_bands,
    shingle,
)
from .rows import DataRow
from .schema import canonical_json

__all__ = [
    "DEFAULT_MAX_CANDIDATE_PAIRS",
    "EXACT_CONTENT",
    "FORBIDDEN_QUARANTINE_SEGMENTS",
    "INPUT_MAGIC_V4",
    "NEAR_DUPLICATE_POLICY_KEY",
    "NEAR_DUPLICATE_RULING",
    "OUTPUT_MAGIC_V4",
    "PREP_BIN_ENV",
    "QUARANTINE_SCHEMA",
    "ContentUnit",
    "DedupeEngineUnavailable",
    "DedupeReport",
    "DuplicateCluster",
    "ExactContentCluster",
    "band_config_for",
    "content_unit_key",
    "dedupe",
    "has_gold_conflict",
    "lsh_prefilter_note",
    "near_duplicate_policy",
    "prep_binary",
    "serialize_unit_label_digests",
    "text_digest",
    "unit_label_digests",
    "unit_split_ranks",
    "validate_quarantine_path",
]

PREP_BIN_ENV: Final[str] = "QD_PREP_BIN"
INPUT_MAGIC_V4: Final[bytes] = b"QDPDDIN4"
OUTPUT_MAGIC_V4: Final[bytes] = b"QDPDDOK4"
_MINHASH_MAGIC: Final[bytes] = b"QDPMHIN1"
QUARANTINE_SCHEMA: Final[str] = "qd-conflict-quarantine/v1"
FORBIDDEN_QUARANTINE_SEGMENTS: Final[tuple[str, ...]] = (
    "train",
    "val",
    "heldout",
    "held_out",
    "held-out",
    "eval",
    "splits",
)
_KEEP_CODES: Final[dict[str, int]] = {
    DEDUPE_KEEP_LEXICAL: 0,
    DEDUPE_KEEP_SPLIT_PRIORITY: 1,
}
_DEFAULT_TIMEOUT_S: Final[float] = 600.0
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
_BUILD_HINT: Final[str] = (
    "Build it with `cargo build --release -p qd-prep --bin qd-prep` and set "
    f"{PREP_BIN_ENV} to its path."
)


class DedupeEngineUnavailable(RuntimeError):
    """Raised when the canonical Rust ``qd-prep dedupe`` engine cannot run or returns an invalid
    reply. Deduplication always fails closed: Python never falls back to a local clustering loop.
    """


def prep_binary(binary: Path | None = None) -> Path:
    """Resolve the executable ``qd-prep`` binary, or fail closed."""
    if binary is not None:
        p = Path(binary)
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise DedupeEngineUnavailable(
                f"qd-prep binary {p} does not exist or is not executable. {_BUILD_HINT}"
            )
        return p

    named = os.environ.get(PREP_BIN_ENV, "").strip()
    if named:
        p = Path(named)
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise DedupeEngineUnavailable(
                f"{PREP_BIN_ENV}={named!r} does not exist or is not executable. {_BUILD_HINT}"
            )
        return p

    for candidate in (
        _REPO_ROOT / "target" / "release" / "qd-prep",
        _REPO_ROOT / "target" / "debug" / "qd-prep",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    found = shutil.which("qd-prep")
    if found:
        p = Path(found)
        if p.is_file() and os.access(p, os.X_OK):
            return p

    raise DedupeEngineUnavailable(
        f"qd-prep binary not found ({PREP_BIN_ENV} is unset and no built binary exists under "
        f"{_REPO_ROOT / 'target'}). {_BUILD_HINT}"
    )


def validate_quarantine_path(path: Path) -> None:
    """Refuse quarantine paths inside any training or evaluation split directory."""
    if not str(path):
        raise ValueError("quarantine_path must not be empty")
    for part in path.parent.parts:
        if part.lower() in FORBIDDEN_QUARANTINE_SEGMENTS:
            raise ValueError(
                f"quarantine_path {path} lies inside forbidden training/eval split directory "
                f"segment {part!r}"
            )

#: Row metadata naming how a row's duplicates are found. Absent: MinHash at
#: ``config.dedupe_threshold`` (the module docstring). Set by the rewriter of a source whose
#: family the ruling below scoped out, never by a caller after the fact.
NEAR_DUPLICATE_POLICY_KEY: Final[str] = "near_duplicate_policy"
#: The one policy value: the row is a duplicate only of a row with the same ``dedupe_text``
#: digest, in any repo, and it never enters the MinHash candidate search.
EXACT_CONTENT: Final[str] = "exact_content"
#: Why a row may carry :data:`EXACT_CONTENT`. Named in every report that scoped a row, so
#: the part of the corpus the near-duplicate search did not cover carries its reason.
NEAR_DUPLICATE_RULING: Final[str] = "AUDIT/finalize-2026-10-03/dedupe-probe/RULING.md"
_POLICIES: Final[frozenset[str]] = frozenset({EXACT_CONTENT})


def near_duplicate_policy(row: DataRow) -> str | None:
    """``row``'s policy: ``None`` (MinHash) or :data:`EXACT_CONTENT`.

    Any other value is refused: a misspelt policy read as "absent" would put a row the
    ruling scoped out back into the search, and one read as "exact" would scope out a
    row nobody ruled on.
    """
    value = row.metadata.get(NEAR_DUPLICATE_POLICY_KEY)
    if value is not None and value not in _POLICIES:
        raise ValueError(
            f"{row.row_id}: metadata[{NEAR_DUPLICATE_POLICY_KEY!r}] is {value!r}; the only "
            f"policy is {EXACT_CONTENT!r} ({NEAR_DUPLICATE_RULING}), or the key is absent"
        )
    return value


def band_config_for(config: DataConfig) -> BandConfig:
    """The banding dedupe and the split's re-derivation both search with: ``choose_bands`` at
    the config's threshold, carrying its LSH agreement prefilter when one is set."""
    banding = choose_bands(num_perm=config.num_perm, threshold=config.dedupe_threshold)
    if not config.lsh_min_agreement_permille:
        return banding
    return replace(banding, min_agreement_permille=config.lsh_min_agreement_permille)


def lsh_prefilter_note(band_config: BandConfig) -> str:
    """The clause a report adds when the search ran under the prefilter; empty without one, so
    a v5 report reads as it did."""
    if not band_config.min_agreement_permille:
        return ""
    return (
        f"; LSH prefilter: a banded pair was a candidate only when its signatures agreed on >= "
        f"{band_config.min_agreement_permille} per mille of {band_config.num_perm_used} "
        f"positions, which a pair at the threshold fails with probability "
        f"{band_config.prefilter_miss_at(band_config.threshold):.2e}"
    )


def text_digest(text: str) -> str:
    """The digest of compared text that :func:`content_unit_key` and the exact-content
    policy both key on."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def content_unit_key(row: DataRow) -> str:
    """``identity_key`` plus a digest of the compared text.

    Both halves are load-bearing. Without ``identity_key``, two files with identical
    boilerplate in one repo merge. Without the digest, two commits touching the same
    path merge into one unit and one of their texts is silently discarded.
    """
    return f"{row.identity_key}|{text_digest(row.dedupe_text)}"


@dataclass(frozen=True, slots=True)
class ContentUnit:
    """One distinct piece of compared content, and every example built from it."""

    key: str
    repo_key: str
    text: str
    row_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DuplicateCluster:
    """One connected component of the cross-repo near-duplicate graph."""

    #: Surviving unit key, or ``None`` when the component had conflicting gold labels for a
    #: shared ``(family_id, slot_name)`` and all members were dropped.
    kept_unit_key: str | None
    dropped_unit_keys: tuple[str, ...]
    #: Repos the component spans. Always more than one: same-repo edges are not
    #: unioned, so a single-repo component cannot exist here.
    repo_keys: tuple[str, ...]
    #: The lowest exact Jaccard on any confirmed edge in this component, so a cluster
    #: held together by a chain of 0.81 pairs is visible as such.
    min_edge_jaccard: float
    n_rows_dropped: int

    def to_json(self) -> dict[str, Any]:
        return {
            "kept_unit_key": self.kept_unit_key,
            "dropped_unit_keys": list(self.dropped_unit_keys),
            "repo_keys": list(self.repo_keys),
            "min_edge_jaccard": round(self.min_edge_jaccard, 6),
            "n_rows_dropped": self.n_rows_dropped,
        }


@dataclass(frozen=True, slots=True)
class ExactContentCluster:
    """Units of :data:`EXACT_CONTENT` rows with one ``dedupe_text`` digest: one problem.

    Unlike a :class:`DuplicateCluster` it may sit in one repo -- identical content is one
    problem wherever it sits -- and it may hold a MinHash unit (``minhash_unit_key``): an
    exact row whose text equals a searched row's is dropped in that row's favour, so the
    one owner of a searched text stays the MinHash path.
    """

    digest: str
    kept_unit_key: str | None
    minhash_unit_key: str | None
    dropped_unit_keys: tuple[str, ...]
    repo_keys: tuple[str, ...]
    n_rows_dropped: int

    def to_json(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "kept_unit_key": self.kept_unit_key,
            "minhash_unit_key": self.minhash_unit_key,
            "dropped_unit_keys": list(self.dropped_unit_keys),
            "repo_keys": list(self.repo_keys),
            "n_rows_dropped": self.n_rows_dropped,
        }


@dataclass(frozen=True, slots=True)
class DedupeReport:
    """What dedupe did, in enough detail to be re-derived."""

    kept: tuple[DataRow, ...]
    clusters: tuple[DuplicateCluster, ...]
    n_input_rows: int
    n_input_units: int
    n_dropped_rows: int
    n_dropped_units: int
    #: Confirmed near-duplicate pairs whose two units sit in different repos. This is
    #: the population a repo-level split alone cannot separate.
    n_cross_repo_pairs: int
    #: Confirmed pairs inside one repo. **Reported, not dropped** -- see the module
    #: docstring. A large number here is redundancy, not leakage.
    n_within_repo_pairs: int
    #: Units whose text exceeded the shingling bound and were compared on a prefix.
    n_truncated_for_shingling: int
    band_config: BandConfig
    threshold: float
    n_candidate_pairs: int
    #: ``Ran`` only when the candidate search completed within its bound.
    status: TriState
    #: Exactly which rows were removed. Carried rather than re-derived, so a caller
    #: auditing the drop does not have to reproduce the clustering to find out.
    dropped_row_ids: frozenset[str] = frozenset()
    #: Input rows the ruling scoped out of the MinHash search, by family, sorted. Empty for
    #: a corpus with no :data:`EXACT_CONTENT` row, which then reports exactly as before.
    exact_content_rows_by_family: tuple[tuple[str, int], ...] = ()
    exact_content_clusters: tuple[ExactContentCluster, ...] = ()
    #: The candidate-pair bound this search ran under. Reported only when it is not
    #: :data:`DEFAULT_MAX_CANDIDATE_PAIRS`, so a pass under a raised bound is distinguishable
    #: from a pass under the default and an unraised build's manifest is unchanged.
    max_candidate_pairs: int = DEFAULT_MAX_CANDIDATE_PAIRS
    #: ``config.dedupe_keep_rule``. Reported only when it is not v5's, as the bound is.
    keep_rule: str = DEDUPE_KEEP_LEXICAL
    #: ``config.dedupe_within_repo``. Reported only when ``True`` (v6 default), leaving v5
    #: manifests unchanged.
    dedupe_within_repo: bool = False
    #: Clusters (MinHash or exact-content) dropped whole because member units disagreed on gold
    #: labels for a shared ``(family_id, slot_name)``.
    n_conflicting_gold_clusters: int = 0
    n_conflicting_gold_dropped_units: int = 0
    n_conflicting_gold_dropped_rows: int = 0

    @property
    def n_exact_content_rows(self) -> int:
        return sum(n for _, n in self.exact_content_rows_by_family)

    @property
    def n_possible_unit_pairs(self) -> int:
        """``C(n_input_units, 2)`` -- every pair that could have been a duplicate.

        The denominator the candidate count needs. ``n_candidate_pairs`` alone reads
        as a finding; against this it reads as what it is, a filtered subset.
        """
        n = self.n_input_units
        return n * (n - 1) // 2

    @property
    def lsh_recall_at_threshold(self) -> float:
        """The banding's per-pair recall at :attr:`threshold`.

        ``GAP-DATA-LSH-RECALL-BOUND``: the report used to carry ``bands`` and
        ``rows_per_band`` and stop there, which told a reader the cause of the
        recall loss without telling them its size, and left "no near-duplicates
        found" reading as "no near-duplicates exist". Derived from the banding
        rather than stored, so it cannot disagree with the configuration that
        produced it.
        """
        return self.band_config.recall_at_threshold

    def to_json(self) -> dict[str, Any]:
        body = self._base_json()
        if self.max_candidate_pairs != DEFAULT_MAX_CANDIDATE_PAIRS:
            body["max_candidate_pairs"] = self.max_candidate_pairs
        if self.keep_rule != DEDUPE_KEEP_LEXICAL:
            body["dedupe_keep_rule"] = self.keep_rule
        if self.dedupe_within_repo:
            body["dedupe_within_repo"] = True
        if self.band_config.min_agreement_permille:
            body["lsh_min_agreement_permille"] = self.band_config.min_agreement_permille
        if self.exact_content_rows_by_family:
            # Only when a row was scoped out, so an unscoped corpus's manifest is unchanged.
            body["near_duplicate_scope"] = {
                "ruling": NEAR_DUPLICATE_RULING,
                "minhash_rows": self.n_input_rows - self.n_exact_content_rows,
                "exact_content_rows_by_family": dict(self.exact_content_rows_by_family),
            }
            body["exact_content_clusters"] = [c.to_json() for c in self.exact_content_clusters]
        return body

    def _base_json(self) -> dict[str, Any]:
        return {
            "n_input_rows": self.n_input_rows,
            "n_input_units": self.n_input_units,
            "n_kept_rows": len(self.kept),
            "n_dropped_rows": self.n_dropped_rows,
            "n_dropped_units": self.n_dropped_units,
            "n_conflicting_gold_clusters": self.n_conflicting_gold_clusters,
            "n_conflicting_gold_dropped_units": self.n_conflicting_gold_dropped_units,
            "n_conflicting_gold_dropped_rows": self.n_conflicting_gold_dropped_rows,
            "n_cross_repo_pairs": self.n_cross_repo_pairs,
            "n_within_repo_pairs": self.n_within_repo_pairs,
            "n_truncated_for_shingling": self.n_truncated_for_shingling,
            "threshold": self.threshold,
            "bands": self.band_config.bands,
            "rows_per_band": self.band_config.rows,
            "n_candidate_pairs": self.n_candidate_pairs,
            # Both numbers. A candidate count on its own reads as coverage.
            "n_possible_unit_pairs": self.n_possible_unit_pairs,
            "lsh_per_pair_recall_at_threshold": round(self.lsh_recall_at_threshold, 6),
            "clusters": [c.to_json() for c in self.clusters],
            "status": self.status.to_json(),
        }


def unit_split_ranks(
    rows: Sequence[DataRow], units: dict[str, ContentUnit], *, config: DataConfig
) -> dict[str, int]:
    """Each unit's split rank for the v6 keep rule: the index in :data:`SPLITS` (train 0, val
    1, heldout 2) of the most protected split any of its rows would be assigned
    (``qd_data.split.planned_split``). Rows of one unit share a repo and an identity, so they
    must share a repo split; a unit whose rows disagree is refused rather than ranked."""
    # qd_data.split imports this module (it splits a DedupeReport), so the rule's one owner is
    # imported where it is used rather than at the top.
    from .split import planned_split, repo_split_of

    by_id = {r.row_id: r for r in rows}
    ranks: dict[str, int] = {}
    for key, unit in units.items():
        members = [by_id[rid] for rid in unit.row_ids]
        repo_splits = {repo_split_of(m, config=config) for m in members}
        if len(repo_splits) > 1:
            raise ValueError(
                f"content unit {key!r} holds rows in repo splits {sorted(repo_splits)}: one "
                "text in one repo is on one side of the split, so a rewriter pinned its rows "
                "inconsistently"
            )
        ranks[key] = max(SPLITS.index(planned_split(m, config=config)) for m in members)
    return ranks


def unit_label_digests(
    rows: Sequence[DataRow], units: dict[str, ContentUnit]
) -> dict[str, tuple[tuple[bytes, bytes], ...]]:
    """Per-unit sorted unique ``(task_digest, gold_digest)`` 32-byte SHA-256 pairs.

    ``task_digest`` hashes length-prefixed ``(family_id, slot_name)`` so labels are compared only
    within matching tasks and distinct tasks sharing one source file remain valid. ``gold_digest``
    hashes the canonical JSON of ``(is_noul, value)`` for each :class:`GoldAnswer`.
    """
    by_id = {r.row_id: r for r in rows}
    digests: dict[str, tuple[tuple[bytes, bytes], ...]] = {}
    for key, unit in units.items():
        entries: set[tuple[bytes, bytes]] = set()
        for rid in unit.row_ids:
            row = by_id[rid]
            fam_b = row.family_id.encode("utf-8")
            for g in row.gold:
                slot_b = g.slot_name.encode("utf-8")
                task_digest = hashlib.sha256(
                    struct.pack("<Q", len(fam_b))
                    + fam_b
                    + struct.pack("<Q", len(slot_b))
                    + slot_b
                ).digest()
                val: Any = list(g.value) if isinstance(g.value, tuple) else g.value
                gold_digest = hashlib.sha256(
                    canonical_json({"is_noul": g.is_noul, "value": val}).encode("utf-8")
                ).digest()
                entries.add((task_digest, gold_digest))
        digests[key] = tuple(sorted(entries))
    return digests


def has_gold_conflict(
    members: Sequence[str],
    label_digests: dict[str, tuple[tuple[bytes, bytes], ...]],
) -> bool:
    """True iff any shared ``(family_id, slot_name)`` task digest across ``members`` maps to more
    than one distinct gold digest."""
    seen: dict[bytes, bytes] = {}
    for key in members:
        for task_digest, gold_digest in label_digests.get(key, ()):
            prev = seen.get(task_digest)
            if prev is None:
                seen[task_digest] = gold_digest
            elif prev != gold_digest:
                return True
    return False


def serialize_unit_label_digests(
    unit_keys: Sequence[str],
    label_digests: dict[str, tuple[tuple[bytes, bytes], ...]],
) -> bytes:
    """Serialize per-unit label digests for ``qd-prep dedupe``'s wire format:
    ``n_units x u32`` counts followed by each unit's ``(task_digest[32] | gold_digest[32])``."""
    per_unit = [label_digests.get(k, ()) for k in unit_keys]
    parts = [struct.pack(f"<{len(per_unit)}I", *(len(entries) for entries in per_unit))]
    for entries in per_unit:
        for task_digest, gold_digest in entries:
            parts.append(task_digest)
            parts.append(gold_digest)
    return b"".join(parts)


def _build_units(rows: tuple[DataRow, ...]) -> dict[str, ContentUnit]:
    grouped: dict[str, list[DataRow]] = {}
    for row in rows:
        grouped.setdefault(content_unit_key(row), []).append(row)
    units: dict[str, ContentUnit] = {}
    for key, members in grouped.items():
        repos = {m.repo_key for m in members}
        if len(repos) > 1:
            raise ValueError(
                f"content unit {key!r} spans repos {sorted(repos)}: the unit key is built "
                "from identity_key, which begins with the repo, so this means a rewriter "
                "emitted an identity_key that does not identify its repo"
            )
        units[key] = ContentUnit(
            key=key,
            repo_key=members[0].repo_key,
            text=members[0].dedupe_text,
            row_ids=tuple(sorted(m.row_id for m in members)),
        )
    return units


@dataclass(frozen=True, slots=True)
class _RustMinHashCluster:
    kept: str | None
    dropped: tuple[str, ...]
    min_edge_jaccard: float


@dataclass(frozen=True, slots=True)
class _RustExactCluster:
    digest: str
    kept: str | None
    minhash_owner: str | None
    dropped: tuple[str, ...]
    involved: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _RustDedupeOutcome:
    truncated: bool
    n_candidate_pairs: int
    n_cross_repo_pairs: int
    n_within_repo_pairs: int
    clusters: tuple[_RustMinHashCluster, ...]
    exact_clusters: tuple[_RustExactCluster, ...]


def _encode_v4_request(
    *,
    units: dict[str, ContentUnit],
    searched_keys: list[str],
    exact_keys: list[str],
    shingled: dict[str, frozenset[bytes]],
    ranks: dict[str, int] | None,
    label_digests: dict[str, tuple[tuple[bytes, bytes], ...]],
    band_config: BandConfig,
    config: DataConfig,
    max_pairs: int,
) -> bytes:
    """Encode a ``QDPDDIN4`` request for ``qd-prep dedupe``."""
    all_keys = searched_keys + exact_keys
    key_bytes = [k.encode("utf-8", "surrogatepass") for k in all_keys]
    repo_bytes = [units[k].repo_key.encode("utf-8", "surrogatepass") for k in all_keys]
    rank_bytes = bytes(ranks[k] if ranks is not None else 0 for k in all_keys)
    digest_bytes = b"".join(
        hashlib.blake2b(units[k].text.encode("utf-8"), digest_size=16).digest()
        for k in all_keys
    )
    hasher = MinHasher(num_perm=config.num_perm, seed=config.seed)
    n_total = len(all_keys)
    n_searched = len(searched_keys)
    n_exact = len(exact_keys)
    k_perm = len(hasher._a)

    parts: list[bytes] = [
        INPUT_MAGIC_V4,
        struct.pack(
            "<dIIIIBQQQ",
            config.dedupe_threshold,
            band_config.bands,
            band_config.rows,
            band_config.min_agreement_permille,
            _KEEP_CODES[config.dedupe_keep_rule],
            int(config.dedupe_within_repo),
            max_pairs,
            n_searched,
            n_exact,
        ),
        struct.pack(f"<{n_total}I", *map(len, key_bytes)),
        b"".join(key_bytes),
        struct.pack(f"<{n_total}I", *map(len, repo_bytes)),
        b"".join(repo_bytes),
        rank_bytes,
        digest_bytes,
        serialize_unit_label_digests(all_keys, label_digests),
        _MINHASH_MAGIC,
        struct.pack("<II", k_perm, len(hasher._key)),
        hasher._key,
        struct.pack(f"<{k_perm}Q", *hasher._a),
        struct.pack(f"<{k_perm}Q", *hasher._b),
        struct.pack("<Q", n_searched),
    ]
    for k in searched_keys:
        items = sorted(shingled[k])
        parts.append(struct.pack(f"<I{len(items)}I", len(items), *map(len, items)))
        parts.append(b"".join(items))
    return b"".join(parts)


def _decode_v4_reply(reply: bytes, all_keys: list[str]) -> _RustDedupeOutcome:
    """Decode a ``QDPDDOK4`` reply from ``qd-prep dedupe``."""
    try:
        if len(reply) < 8 + 1 + 4 * 8 or reply[:8] != OUTPUT_MAGIC_V4:
            raise DedupeEngineUnavailable(
                f"qd-prep dedupe returned unexpected reply magic {reply[:8]!r}; "
                f"expected {OUTPUT_MAGIC_V4!r}"
            )
        flag, n_cand, n_cross, n_within, n_clusters = struct.unpack_from("<BQQQQ", reply, 8)
        if flag not in (0, 1):
            raise DedupeEngineUnavailable(f"invalid truncated flag {flag} in qd-prep reply")
        at = 8 + 1 + 4 * 8
        clusters: list[_RustMinHashCluster] = []
        for _ in range(n_clusters):
            (has_kept,) = struct.unpack_from("<B", reply, at)
            at += 1
            if has_kept == 1:
                (kept_idx,) = struct.unpack_from("<I", reply, at)
                at += 4
                kept_key: str | None = all_keys[kept_idx]
            elif has_kept == 0:
                kept_key = None
            else:
                raise DedupeEngineUnavailable(f"invalid has_kept flag {has_kept}")
            (n_dropped,) = struct.unpack_from("<I", reply, at)
            at += 4
            dropped_idx = struct.unpack_from(f"<{n_dropped}I", reply, at)
            at += 4 * n_dropped
            (min_j,) = struct.unpack_from("<d", reply, at)
            at += 8
            clusters.append(
                _RustMinHashCluster(
                    kept=kept_key,
                    dropped=tuple(all_keys[i] for i in dropped_idx),
                    min_edge_jaccard=min_j,
                )
            )
        (n_exact,) = struct.unpack_from("<Q", reply, at)
        at += 8
        exact_clusters: list[_RustExactCluster] = []
        for _ in range(n_exact):
            digest_hex = reply[at : at + 16].hex()
            at += 16
            (has_kept,) = struct.unpack_from("<B", reply, at)
            at += 1
            if has_kept == 1:
                (kept_idx,) = struct.unpack_from("<I", reply, at)
                at += 4
                exact_kept: str | None = all_keys[kept_idx]
            elif has_kept == 0:
                exact_kept = None
            else:
                raise DedupeEngineUnavailable(f"invalid exact has_kept flag {has_kept}")
            (has_owner,) = struct.unpack_from("<B", reply, at)
            at += 1
            if has_owner == 1:
                (owner_idx,) = struct.unpack_from("<I", reply, at)
                at += 4
                minhash_owner: str | None = all_keys[owner_idx]
            elif has_owner == 0:
                minhash_owner = None
            else:
                raise DedupeEngineUnavailable(f"invalid has_minhash_owner flag {has_owner}")
            (n_dropped,) = struct.unpack_from("<I", reply, at)
            at += 4
            dropped_idx = struct.unpack_from(f"<{n_dropped}I", reply, at)
            at += 4 * n_dropped
            (n_involved,) = struct.unpack_from("<I", reply, at)
            at += 4
            involved_idx = struct.unpack_from(f"<{n_involved}I", reply, at)
            at += 4 * n_involved
            exact_clusters.append(
                _RustExactCluster(
                    digest=digest_hex,
                    kept=exact_kept,
                    minhash_owner=minhash_owner,
                    dropped=tuple(all_keys[i] for i in dropped_idx),
                    involved=tuple(all_keys[i] for i in involved_idx),
                )
            )
        if at != len(reply):
            raise DedupeEngineUnavailable(
                f"qd-prep dedupe reply has {len(reply) - at} trailing byte(s)"
            )
        return _RustDedupeOutcome(
            truncated=flag == 1,
            n_candidate_pairs=n_cand,
            n_cross_repo_pairs=n_cross,
            n_within_repo_pairs=n_within,
            clusters=tuple(clusters),
            exact_clusters=tuple(exact_clusters),
        )
    except (struct.error, IndexError) as exc:
        raise DedupeEngineUnavailable(f"malformed qd-prep dedupe reply: {exc}") from exc


def _invoke_qd_prep_dedupe(
    request_bytes: bytes,
    all_keys: list[str],
    *,
    binary: Path | None = None,
    quarantine_path: Path | None = None,
) -> _RustDedupeOutcome:
    """Invoke the canonical Rust ``qd-prep dedupe`` engine and fail closed on any error."""
    exe = prep_binary(binary)
    with tempfile.TemporaryDirectory(prefix="qd-dedupe-") as tmp_dir:
        tmp = Path(tmp_dir)
        req_path = tmp / "request.bin"
        out_path = tmp / "reply.bin"
        req_path.write_bytes(request_bytes)
        cmd = [str(exe), "dedupe", "--input", str(req_path), "--output", str(out_path)]
        if quarantine_path is not None:
            cmd.extend(["--quarantine", str(quarantine_path)])
        try:
            done = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=_DEFAULT_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DedupeEngineUnavailable(f"failed to execute {exe}: {exc}") from exc
        if done.returncode != 0:
            err = done.stderr.strip() or f"exit status {done.returncode}"
            if "exact-content unit " in err and "already decided" in err:
                raise ValueError(err)
            if "quarantine path " in err:
                raise ValueError(err)
            raise DedupeEngineUnavailable(
                f"qd-prep dedupe exited with code {done.returncode}: {err}"
            )
        if not out_path.is_file():
            raise DedupeEngineUnavailable("qd-prep dedupe exited 0 without writing an output file")
        reply = out_path.read_bytes()
    return _decode_v4_reply(reply, all_keys)


def dedupe(
    rows: list[DataRow] | tuple[DataRow, ...],
    *,
    config: DataConfig,
    max_candidate_pairs: int | None = None,
    binary: Path | None = None,
    quarantine_path: Path | None = None,
) -> DedupeReport:
    """MinHash-LSH near-duplicate removal at ``config.dedupe_threshold``, delegated exclusively
    to the canonical Rust ``qd-prep dedupe`` engine (fails closed if ``qd-prep`` is unavailable).

    Takes **all** rows -- pool and held-out together -- and returns the survivors.
    There is deliberately no split argument: see the module docstring. The candidate
    bound is ``config.max_candidate_pairs`` unless ``max_candidate_pairs`` names one.
    When ``quarantine_path`` is provided (strictly outside training/eval split directories),
    every dropped gold-label conflict group is emitted as structured JSONL to that path.
    """
    bound = config.max_candidate_pairs if max_candidate_pairs is None else max_candidate_pairs
    if bound < 1:
        raise ValueError(f"max_candidate_pairs must be >= 1, got {bound}")
    if quarantine_path is not None:
        quarantine_path = Path(quarantine_path)
        validate_quarantine_path(quarantine_path)
    rows = tuple(rows)
    ids = [r.row_id for r in rows]
    if len(set(ids)) != len(ids):
        dupes = sorted(i for i, c in Counter(ids).items() if c > 1)
        raise ValueError(
            f"duplicate row_id(s) {dupes[:5]} ({len(dupes)} total): row ids key every "
            "downstream map, so a collision would silently drop a row rather than dedupe it"
        )

    band_config = band_config_for(config)

    if not rows:
        if quarantine_path is not None:
            quarantine_path.parent.mkdir(parents=True, exist_ok=True)
            quarantine_path.write_bytes(b"")
        return DedupeReport(
            kept=(), clusters=(), n_input_rows=0, n_input_units=0, n_dropped_rows=0,
            n_dropped_units=0, n_cross_repo_pairs=0, n_within_repo_pairs=0,
            n_truncated_for_shingling=0, band_config=band_config,
            threshold=config.dedupe_threshold, n_candidate_pairs=0,
            status=NotRun(
                reason="dedupe received zero rows; nothing was compared, so nothing was cleared"
            ),
            max_candidate_pairs=bound,
            keep_rule=config.dedupe_keep_rule,
            dedupe_within_repo=config.dedupe_within_repo,
        )

    policies = {r.row_id: near_duplicate_policy(r) for r in rows}
    units = _build_units(rows)
    exact_keys: set[str] = set()
    for key, unit in units.items():
        unit_policies = {policies[rid] for rid in unit.row_ids}
        if len(unit_policies) > 1:
            raise ValueError(
                f"content unit {key!r} holds rows with policies "
                f"{sorted(str(p) for p in unit_policies)}: one text is either searched for "
                "near-duplicates or scoped out, never both"
            )
        if unit_policies == {EXACT_CONTENT}:
            exact_keys.add(key)

    searched_keys = sorted(k for k in units if k not in exact_keys)
    exact_unit_keys = sorted(exact_keys)
    all_keys = searched_keys + exact_unit_keys

    ranks = (
        unit_split_ranks(rows, units, config=config)
        if config.dedupe_keep_rule == DEDUPE_KEEP_SPLIT_PRIORITY
        else None
    )
    label_digests = unit_label_digests(rows, units)

    shingled: dict[str, frozenset[bytes]] = {}
    n_truncated = 0
    for key in searched_keys:
        sh = shingle(units[key].text, k=config.shingle_size)
        if not sh.shingles:
            # DataRow.__post_init__ refuses empty dedupe_text, so this is unreachable
            # for a validly constructed row. Refuse loudly rather than skip silently.
            raise ValueError(
                f"content unit {key!r} produced no shingles from non-empty text; "
                "it would be invisible to dedupe"
            )
        n_truncated += int(sh.truncated)
        shingled[key] = sh.shingles

    req_bytes = _encode_v4_request(
        units=units,
        searched_keys=searched_keys,
        exact_keys=exact_unit_keys,
        shingled=shingled,
        ranks=ranks,
        label_digests=label_digests,
        band_config=band_config,
        config=config,
        max_pairs=bound,
    )
    outcome = _invoke_qd_prep_dedupe(
        req_bytes,
        all_keys,
        binary=binary,
        quarantine_path=quarantine_path,
    )

    clusters: list[DuplicateCluster] = []
    dropped_units: set[str] = set()
    dropped_rows: set[str] = set()
    conflicting_clusters = 0
    conflicting_units: set[str] = set()
    conflicting_rows: set[str] = set()

    for rc in outcome.clusters:
        members = (
            rc.dropped
            if rc.kept is None
            else tuple(sorted((*rc.dropped, rc.kept)))
        )
        rows_dropped = [rid for k in rc.dropped for rid in units[k].row_ids]
        if rc.kept is None:
            conflicting_clusters += 1
            conflicting_units.update(rc.dropped)
            conflicting_rows.update(rows_dropped)
        clusters.append(
            DuplicateCluster(
                kept_unit_key=rc.kept,
                dropped_unit_keys=rc.dropped,
                repo_keys=tuple(sorted({units[k].repo_key for k in members})),
                min_edge_jaccard=rc.min_edge_jaccard,
                n_rows_dropped=len(rows_dropped),
            )
        )
        dropped_units.update(rc.dropped)
        dropped_rows.update(rows_dropped)

    # The MinHash path's own counts, before the exact path adds to the sets: its detail below
    # states what MinHash did, and the scope note states the rest.
    n_minhash_dropped_rows, n_minhash_dropped_units = len(dropped_rows), len(dropped_units)

    exact_clusters: list[ExactContentCluster] = []
    exact_rows_dropped: set[str] = set()
    for ec in outcome.exact_clusters:
        rows_dropped = [rid for k in ec.dropped for rid in units[k].row_ids]
        if ec.kept is None and ec.minhash_owner is None:
            conflicting_clusters += 1
            conflicting_units.update(ec.dropped)
            conflicting_rows.update(rows_dropped)
        exact_clusters.append(
            ExactContentCluster(
                digest=ec.digest,
                kept_unit_key=ec.kept,
                minhash_unit_key=ec.minhash_owner,
                dropped_unit_keys=ec.dropped,
                repo_keys=tuple(sorted({units[k].repo_key for k in ec.involved})),
                n_rows_dropped=len(rows_dropped),
            )
        )
        dropped_units.update(ec.dropped)
        dropped_rows.update(rows_dropped)
        exact_rows_dropped.update(rows_dropped)

    exact_by_family = tuple(
        sorted(Counter(r.family_id for r in rows if policies[r.row_id] == EXACT_CONTENT).items())
    )
    n_exact_rows = sum(n for _, n in exact_by_family)
    scope_note = (
        ""
        if not exact_by_family
        else (
            f"; scoped out by {NEAR_DUPLICATE_RULING}: {n_exact_rows} rows of "
            + ", ".join(f"{fam} ({n})" for fam, n in exact_by_family)
            + f" are deduped by exact content digest ({len(exact_rows_dropped)} dropped) and "
            f"were NOT searched for near-duplicates, so the search covered "
            f"{len(rows) - n_exact_rows} of {len(rows)} rows"
        )
    )
    scope_note += lsh_prefilter_note(band_config)
    if ranks is not None:
        scope_note += (
            "; keep rule split_priority: each component kept its held-out, else val, else "
            "train member, the smallest key among equals"
        )

    kept = tuple(r for r in rows if r.row_id not in dropped_rows)

    if outcome.truncated:
        status: TriState = NotRun(
            reason=(
                f"candidate-pair search hit its bound of {bound}; the pair "
                "list is partial, so the surviving rows are not a verified deduplicated set"
                + scope_note
            )
        )
    else:
        n_units = len(searched_keys)
        n_possible = n_units * (n_units - 1) // 2
        recall = band_config.recall_at_threshold
        within_action = "merged" if config.dedupe_within_repo else "kept"
        status = Ran(
            passed=True,
            value=len(dropped_rows),
            n=min(outcome.n_candidate_pairs, n_possible),
            n_total=n_possible,
            detail=(
                f"{n_minhash_dropped_rows} of {len(rows)} rows dropped across "
                f"{n_minhash_dropped_units} content units at Jaccard >= "
                f"{config.dedupe_threshold}; {outcome.n_cross_repo_pairs} confirmed pairs "
                f"crossed a repo boundary and would have survived a repo-level split alone; "
                f"{outcome.n_within_repo_pairs} confirmed pairs were within one repo and were "
                f"{within_action}. "
                f"LSH is a probabilistic candidate generator, not an exhaustive "
                f"search: banding b={band_config.bands}, r={band_config.rows} proposes "
                f"a pair at J={config.dedupe_threshold} with probability "
                f"{recall:.4f}, so {outcome.n_candidate_pairs} of {n_possible} possible unit "
                f"pairs were compared exactly and the confirmed-pair counts are a lower "
                f"bound, not a complete enumeration"
                + scope_note
            ),
        )

    return DedupeReport(
        kept=kept,
        clusters=tuple(clusters),
        n_input_rows=len(rows),
        n_input_units=len(units),
        n_dropped_rows=len(dropped_rows),
        n_dropped_units=len(dropped_units),
        n_cross_repo_pairs=outcome.n_cross_repo_pairs,
        n_within_repo_pairs=outcome.n_within_repo_pairs,
        n_truncated_for_shingling=n_truncated,
        band_config=band_config,
        threshold=config.dedupe_threshold,
        n_candidate_pairs=outcome.n_candidate_pairs,
        status=status,
        dropped_row_ids=frozenset(dropped_rows),
        max_candidate_pairs=bound,
        exact_content_rows_by_family=exact_by_family,
        exact_content_clusters=tuple(exact_clusters),
        keep_rule=config.dedupe_keep_rule,
        dedupe_within_repo=config.dedupe_within_repo,
        n_conflicting_gold_clusters=conflicting_clusters,
        n_conflicting_gold_dropped_units=len(conflicting_units),
        n_conflicting_gold_dropped_rows=len(conflicting_rows),
    )
