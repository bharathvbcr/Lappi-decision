"""Repo-level splitting, and the leakage checks that prove it held.

``docs/hardening.md`` section 2 gives the rule and its limit in the same breath:
*"Repo-level split, never row-level"* and *"repo-level is not sufficient by
itself"*. This module implements the first and **refuses to run without** the
second: :func:`split` takes a :class:`~qd_data.dedupe.DedupeReport`, not a bare row
list, so it is not possible to split a corpus that was never deduped. A caller who
wants to skip dedupe has to construct a report saying dedupe did not run, and that
report's ``NotRun`` status propagates into the split's own status and from there
into the manifest.

**There are two holdouts and they are different mechanisms.** Conflating them is
the subtle error this module is written to avoid:

``repo_split`` -- the *natural held-out set*
    A three-way assignment over ``repo_key``. Content the model never saw. This is
    the boundary near-duplicates must not cross, and it is what the shipping gate's
    paired margin is measured on.

``family holdout`` -- the *two held-out task families*
    Rows whose ``family_id`` is held out go to the held-out shard **whatever their
    repo says**. What is withheld here is the *question shape*, not the content:
    ``docs/schema-api.md`` asks that these families go to ``noul``, which tests
    abstention on an unasked question. Their content may legitimately overlap
    training content -- a commitpackft row can feed a training family and a held-out
    family at once -- so applying the near-duplicate check across this boundary
    would flag the design as a defect. That overlap is not harmless, though: it
    is exactly what made replay drawn from training shards hit held-out content
    (GAP-PORTED-HELDOUT-FAMILY-CONTENT-OVERLAPS-TRAIN). :func:`task_holdout_content_disjoint`
    reports it, by exact key, and fails the split status while it exists when
    ``DataConfig.refuse_task_holdout_content_overlap`` is set.

So the near-duplicate and identity checks run over ``repo_split``, a separate
check asserts no held-out family identifier appears in a training shard, and
another asserts no training row shares source content with a held-out family.

The repo assignment is a keyed hash, not a shuffle:

* it is a pure function of ``(repo_key, seed)``, so adding a repo to the corpus does
  not move any other repo across a boundary -- a shuffle-and-slice would reshuffle
  everything and silently invalidate every earlier comparison;
* it is stable across processes and platforms, for the reason
  ``qd_data.render.DeterministicRng`` gives.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Any, Final

from qd_train.tristate import NotRun, Ran, TriState, aggregate

from .config import DEFAULT_MAX_CANDIDATE_PAIRS, SPLITS, DataConfig
from .dedupe import (
    EXACT_CONTENT,
    NEAR_DUPLICATE_RULING,
    DedupeReport,
    band_config_for,
    lsh_prefilter_note,
    near_duplicate_policy,
    text_digest,
)
from .minhash import (
    SHINGLE_WHITESPACE,
    MinHasher,
    candidate_pairs,
    exact_jaccard,
    shingle,
    shingle_many,
)
from .rows import DataRow
from .sources import PINNED_SPLIT_KEY

__all__ = [
    "CLUSTER_KEY_METADATA",
    "COMMITPACKFT_CONTENT_DISJOINT_PAIRS",
    "COMMITPACKFT_HELD_OUT_FAMILY",
    "COMMITPACKFT_LANGUAGE_ID_REPO_FRACTION",
    "COMMITPACKFT_REPO_FAMILIES",
    "COMMITPACKFT_TRAINED_FAMILIES",
    "CONTENT_DISJOINT_FAMILIES",
    "HELD_OUT",
    "SQUAD_ANSWERABILITY_TITLE_FRACTION",
    "SQUAD_TITLE_FAMILIES",
    "TRAINING_SPLITS",
    "SplitAssignment",
    "SplitReport",
    "assign_repo",
    "canonical_repo_key",
    "commitpackft_repo_families",
    "composed_file_blocks",
    "content_disjoint_families",
    "planned_split",
    "repo_split_of",
    "split",
    "squad_title_family",
    "squad_title_repo_key",
    "task_holdout_content_disjoint",
    "task_holdout_overlap",
]

HELD_OUT: Final[str] = "heldout"

#: The splits a training process may read. ``val`` is a training-time split: it
#: selects hyperparameters, so it is not held out in the sense rule 3 means.
TRAINING_SPLITS: Final[frozenset[str]] = frozenset({"train", "val"})


#: SQuAD v2 feeds two families: ``qa.answerability`` (held out) and ``qa.answer_span``
#: (trained). Over the same rows, a span gold is ``noul`` exactly when the question is
#: unanswerable, so training span on a question's context teaches the held-out family's
#: answer for that context (GAP-DATA-SQUAD-SPAN-NOUL-LEAKS-HELD-OUT-ANSWERABILITY). User
#: decision 2026-09-29, option (a): partition SQuAD by ARTICLE TITLE, so each family draws
#: from its own titles and no title, passage, question or identity feeds both.
SQUAD_TITLE_FAMILIES: Final[tuple[str, str]] = ("qa.answerability", "qa.answer_span")

#: Share of SQuAD titles that go to ``qa.answerability``. The held-out family only has to
#: measure abstention, so it takes the smaller share and the trained span family keeps most
#: titles. A choice, not a measurement; moving it re-partitions the held-out set, which
#: rule 2 permits only by a human decision.
SQUAD_ANSWERABILITY_TITLE_FRACTION: Final[float] = 0.2

#: ``bigcode/commitpackft`` feeds three families: ``code.language_id`` (held out) and
#: ``code.commit_intent`` / ``code.change_scope`` (trained). Over the same repositories,
#: training rows share file paths (``identity_key``) and file contents (``dedupe_text``) with
#: the held-out ``code.language_id`` rows (M12, GAP-PORTED-HELDOUT-FAMILY-CONTENT-OVERLAPS-TRAIN).
#: Partitioning by repository (``repo_key``, never commit or row) keeps held-out and trained
#: commitpackft families content-disjoint while still allowing ``code.commit_intent`` and
#: ``code.change_scope`` to share repositories (Q13,
#: ``AUDIT/harden-2026-10-17/fable-rulings-2026-10-18b.md``).
COMMITPACKFT_HELD_OUT_FAMILY: Final[str] = "code.language_id"
COMMITPACKFT_TRAINED_FAMILIES: Final[tuple[str, ...]] = (
    "code.commit_intent",
    "code.change_scope",
)
COMMITPACKFT_REPO_FAMILIES: Final[tuple[str, ...]] = (
    COMMITPACKFT_HELD_OUT_FAMILY,
    *COMMITPACKFT_TRAINED_FAMILIES,
)

#: Share of ``bigcode/commitpackft`` repositories that go to ``code.language_id`` (proposed 0.2,
#: matching :data:`SQUAD_ANSWERABILITY_TITLE_FRACTION` and Q13 in
#: ``AUDIT/harden-2026-10-17/fable-rulings-2026-10-18b.md``). The held-out family only measures
#: abstention, so it takes the smaller share and the trained families keep 0.8 of repositories.
#: A choice, not a measurement; moving it re-partitions the held-out set, which rule 2 permits
#: only by a human decision.
COMMITPACKFT_LANGUAGE_ID_REPO_FRACTION: Final[float] = 0.2

#: ``bigcode/commitpackft`` family pairs that must share no content: ``code.language_id`` against
#: each trained commitpackft family, while ``code.commit_intent`` and ``code.change_scope`` may
#: still share repositories.
COMMITPACKFT_CONTENT_DISJOINT_PAIRS: Final[tuple[frozenset[str], ...]] = tuple(
    frozenset((COMMITPACKFT_HELD_OUT_FAMILY, family))
    for family in COMMITPACKFT_TRAINED_FAMILIES
)

#: Families that must share no content: no ``repo_key``, ``identity_key`` or context in
#: common. The general rule (module docstring) lets a held-out family overlap training
#: content; these are the exceptions where the overlap leaks held-out content or labels.
CONTENT_DISJOINT_FAMILIES: Final[tuple[frozenset[str], ...]] = (
    frozenset(SQUAD_TITLE_FAMILIES),
    *COMMITPACKFT_CONTENT_DISJOINT_PAIRS,
)


#: ``DataRow.metadata`` key holding ``qd-mutate``'s ``cluster_key``: the source function's
#: identity, computed from the parsed node (``qd_mutate::cluster``). Mutated, cosmetic and clean
#: rows of one function share it. A row carrying it is checked by it; a row without one (every
#: family that is not a mutant row) is checked by ``identity_key`` alone, and counted.
CLUSTER_KEY_METADATA: Final[str] = "cluster_key"


def cluster_key_of(row: DataRow) -> str | None:
    """``row``'s ``cluster_key``, ``None`` when it carries none.

    A key that is present and blank is refused: it would put every such row in one cluster, or
    in none, and either reads as a check that passed.
    """
    key = row.metadata.get(CLUSTER_KEY_METADATA)
    if key is None:
        return None
    if not key.strip():
        raise ValueError(f"{row.row_id}: metadata[{CLUSTER_KEY_METADATA!r}] is blank")
    return key


def _unit_interval(material: str) -> float:
    digest = hashlib.blake2b(material.encode(), digest_size=8).digest()
    # Uniform in [0, 1) with 53 bits of resolution, the mantissa of a float64.
    return (int.from_bytes(digest, "big") >> 11) / float(1 << 53)


def squad_title_family(title: str, *, seed: int) -> str:
    """Which of :data:`SQUAD_TITLE_FAMILIES` may draw from this SQuAD article title.

    A keyed hash of the title, like :func:`assign_repo`: a pure function of
    ``(title, seed)``, so adding articles never moves an existing one between families.
    """
    if not title.strip():
        raise ValueError(
            "empty SQuAD title: the partition unit is the article, and a row without one "
            "cannot be kept out of the other family"
        )
    u = _unit_interval(f"qd_data.split.squad_title_family.v1|{seed}|{title}")
    return SQUAD_TITLE_FAMILIES[0] if u < SQUAD_ANSWERABILITY_TITLE_FRACTION else (
        SQUAD_TITLE_FAMILIES[1]
    )


def commitpackft_repo_families(repo_key: str, *, seed: int) -> tuple[str, ...]:
    """Which ``bigcode/commitpackft`` families may draw from ``repo_key``.

    A keyed hash of ``(repo_key, seed)``, modeled on :func:`squad_title_family`: a pure
    function of ``(repo_key, seed)``, so adding repositories never moves an existing one
    between the held-out group (``("code.language_id",)``) and the trained group
    (``("code.commit_intent", "code.change_scope")``). Partitioning operates at the
    repository level (never commit or row), because multiple commits in one repository
    share file paths (``identity_key``) and file contents (``dedupe_text``).
    """
    if not repo_key.strip():
        raise ValueError(
            "empty repo_key: the commitpackft partition unit is the repository, and a row "
            "without one cannot be kept out of the other family group"
        )
    u = _unit_interval(f"qd_data.split.commitpackft_repo_families.v1|{seed}|{repo_key}")
    if u < COMMITPACKFT_LANGUAGE_ID_REPO_FRACTION:
        return (COMMITPACKFT_HELD_OUT_FAMILY,)
    return COMMITPACKFT_TRAINED_FAMILIES


def squad_title_repo_key(title: str) -> str:
    """The split unit of every row drawn from one SQuAD article: its ``repo_key``.

    The article, not the question: SQuAD asks many questions of one paragraph, and a
    row-level split would put questions about one passage on both sides. One spelling,
    used by ``qd_data.mixture.rewrite_squad`` and by the ``code.defect_class`` noul rows
    built from the same paragraphs, so the two land in one split and dedupe treats them as
    one repository's rows rather than as a cross-repo duplicate to drop.
    """
    return f"squad-title:{title}"


def canonical_repo_key(repo_key: str) -> str:
    """Canonical repository key for disjointness checks.

    Strips synthetic decision prefixes (such as ``<family>-<split>:`` or
    ``decision:commit-type:``) and commit suffixes (``@<sha>``) when the wrapped
    identifier is a canonical ``owner/repo`` repository slug, so synthetic wrappers
    cannot hide same-repository split leaks. Non-repository keys (such as MMLU
    subjects, CSQA concepts, SQuAD titles, CLINC intents, or synthetic template keys)
    are returned unchanged.
    """
    if repo_key.startswith("squad-title:"):
        return repo_key
    tail = repo_key.rsplit(":", 1)[-1]
    base = tail.split("@", 1)[0]
    parts = base.split("/")
    if len(parts) == 2 and all(parts) and not any(ch.isspace() for ch in base):
        return base
    return repo_key


def assign_repo(
    repo_key: str, *, seed: int, train_fraction: float, val_fraction: float
) -> str:
    """Deterministically place one repo in ``train``, ``val`` or ``heldout``."""
    if not repo_key.strip():
        raise ValueError(
            "empty repo_key: a row with no split unit cannot be assigned, and defaulting "
            "it to its own group would put near-identical rows on both sides"
        )
    if not 0.0 < train_fraction < 1.0 or not 0.0 < val_fraction < 1.0:
        raise ValueError(
            f"fractions must be in (0, 1), got train={train_fraction}, val={val_fraction}"
        )
    if train_fraction + val_fraction >= 1.0:
        raise ValueError(
            f"train ({train_fraction}) + val ({val_fraction}) leaves no held-out repos"
        )
    u = _unit_interval(f"qd_data.split.v1|{seed}|{repo_key}")
    if u < train_fraction:
        return "train"
    if u < train_fraction + val_fraction:
        return "val"
    return HELD_OUT


def repo_split_of(row: DataRow, *, config: DataConfig) -> str:
    """``row``'s content-boundary split: its pinned split, else its repo's hash.

    A source that pins splits (``Source.pinned_splits``, e.g. cais/mmlu: test and dev train,
    validation val; or repository-backed decision pools like ``lappi/own-commits``) decides the
    content boundary by its upstream split, not by the repo hash -- hashing MMLU validation
    subjects into train is the bug this closes. For repository-backed sources ``repo_key`` is
    the canonical repository slug without a split suffix, so :func:`split`'s ``repo_disjoint``
    check validates that every row sharing a ``repo_key`` resolves to one split and fails when
    a pinned pool puts one repository into multiple splits. A value outside SPLITS is refused
    loudly, never defaulted.
    """
    if not row.repo_key.strip():
        raise ValueError(
            f"{row.row_id}: empty repo_key: a row with no split unit cannot be assigned"
        )
    pinned = row.metadata.get(PINNED_SPLIT_KEY)
    if pinned is not None:
        if pinned not in SPLITS:
            raise ValueError(
                f"{row.row_id}: metadata[{PINNED_SPLIT_KEY!r}] is {pinned!r}, which is not one "
                f"of {SPLITS}"
            )
        return pinned
    return assign_repo(
        row.repo_key,
        seed=config.seed,
        train_fraction=config.train_fraction,
        val_fraction=config.val_fraction,
    )


def planned_split(row: DataRow, *, config: DataConfig) -> str:
    """The split :func:`split` gives ``row`` if it survives dedupe: its family's hold-out, else
    :func:`repo_split_of`. The one owner of that rule; ``split`` assigns with it, dedupe's v6
    keep rule ranks with it and ``qd_train.exclusions.split_before_dedupe`` delegates to it."""
    if config.is_held_out_family(row.family_id):
        return HELD_OUT
    return repo_split_of(row, config=config)


@dataclass(frozen=True, slots=True)
class SplitAssignment:
    """Where a row landed, and by which of the two mechanisms."""

    row_id: str
    #: The final shard the row is written to.
    split: str
    #: What the repo hash said, before any family override. The leakage checks use
    #: this, because it is the content boundary.
    repo_split: str
    repo_key: str
    family_id: str
    #: ``"repo_hash"`` or ``"family_holdout"``.
    reason: str

    def to_json(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "split": self.split,
            "repo_split": self.repo_split,
            "repo_key": self.repo_key,
            "family_id": self.family_id,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class SplitReport:
    assignments: tuple[SplitAssignment, ...]
    rows_by_split: dict[str, tuple[DataRow, ...]]
    repo_disjoint: TriState
    identity_disjoint: TriState
    near_duplicate_disjoint: TriState
    held_out_families_absent_from_training: TriState
    dedupe_status: TriState
    #: :data:`CONTENT_DISJOINT_FAMILIES` share no repo_key, identity_key or context.
    content_disjoint_families: TriState
    #: No row the ruling scoped out of the near-duplicate search (``EXACT_CONTENT``) shares
    #: its content digest with a row on another side of the split: that ruling's leak
    #: definition. ``None`` when no row was scoped out, and then absent from every report.
    exact_content_disjoint: TriState | None = None
    #: No row in a training shard shares source content (``identity_key``, ``cluster_key`` or
    #: ``dedupe_text`` digest) with a row of a held-out task family
    #: (:func:`task_holdout_content_disjoint`). ``NotRun`` when there is no held-out-family row
    #: or no training row, and then absent from the status.
    task_holdout_content_disjoint: TriState | None = None
    #: ``DataConfig.refuse_task_holdout_content_overlap``: whether the check above feeds
    #: :attr:`status`. It is reported either way.
    refuse_task_holdout_content_overlap: bool = True
    #: No file block of a composed (multi-file) row near-duplicates a file block of a row on
    #: the other side of the repo split (:func:`_composed_file_near_duplicates`). ``None`` when
    #: no row is composed, and then absent from every report, so a corpus without composed rows
    #: reports, and hashes, as it did.
    composed_file_near_duplicate_disjoint: TriState | None = None
    #: No ``cluster_key`` appears under two repo splits: every row of one source function is in
    #: one split. ``None`` when no row carries a key, and then absent from every report.
    #: ``cluster_key_rows`` and ``identity_fallback_rows`` carry both counts, so a keyed corpus
    #: with unkeyed mutant rows in it is visible rather than read as covered.
    cluster_key_disjoint: TriState | None = None
    cluster_key_rows: int = 0
    identity_fallback_rows: int = 0
    #: The near-duplicate re-derivation's candidate bound; reported only when it is not
    #: :data:`~qd_data.config.DEFAULT_MAX_CANDIDATE_PAIRS`, as dedupe's is.
    max_candidate_pairs: int = DEFAULT_MAX_CANDIDATE_PAIRS

    @property
    def status(self) -> TriState:
        """One tri-state over every post-condition, including dedupe's own.

        ``aggregate`` returns ``NotRun`` if any input did not run, so a split built on
        a dedupe pass that hit its bound cannot report clean.
        """
        return aggregate(
            {
                "dedupe": self.dedupe_status,
                "repo_disjoint": self.repo_disjoint,
                "identity_disjoint": self.identity_disjoint,
                "near_duplicate_disjoint": self.near_duplicate_disjoint,
                "held_out_families_absent_from_training": (
                    self.held_out_families_absent_from_training
                ),
                # Only when it ran: its NotRun means no group had two families present,
                # i.e. nothing that could share content -- not a check that failed to run.
                **(
                    {"content_disjoint_families": self.content_disjoint_families}
                    if isinstance(self.content_disjoint_families, Ran)
                    else {}
                ),
                **(
                    {"cluster_key_disjoint": self.cluster_key_disjoint}
                    if self.cluster_key_disjoint is not None
                    else {}
                ),
                **(
                    {"exact_content_disjoint": self.exact_content_disjoint}
                    if self.exact_content_disjoint is not None
                    else {}
                ),
                # Only when it ran, as content_disjoint_families: a NotRun here means there was
                # no held-out-family row or no training row to compare, nothing that could leak.
                **(
                    {"task_holdout_content_disjoint": self.task_holdout_content_disjoint}
                    if self.refuse_task_holdout_content_overlap
                    and isinstance(self.task_holdout_content_disjoint, Ran)
                    else {}
                ),
                **(
                    {
                        "composed_file_near_duplicate_disjoint": (
                            self.composed_file_near_duplicate_disjoint
                        )
                    }
                    if self.composed_file_near_duplicate_disjoint is not None
                    else {}
                ),
            },
            name="split",
        )

    def counts(self) -> dict[str, int]:
        return {s: len(self.rows_by_split.get(s, ())) for s in SPLITS}

    def holdout_breakdown(self) -> dict[str, int]:
        """How the held-out shard was populated. Two populations, counted apart."""
        out = {"natural_repo_holdout": 0, "family_holdout": 0}
        for a in self.assignments:
            if a.split != HELD_OUT:
                continue
            key = "family_holdout" if a.reason == "family_holdout" else "natural_repo_holdout"
            out[key] += 1
        return out

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "counts": self.counts(),
            "holdout_breakdown": self.holdout_breakdown(),
            "repo_disjoint": self.repo_disjoint.to_json(),
            "identity_disjoint": self.identity_disjoint.to_json(),
            "near_duplicate_disjoint": self.near_duplicate_disjoint.to_json(),
            "held_out_families_absent_from_training": (
                self.held_out_families_absent_from_training.to_json()
            ),
            "dedupe_status": self.dedupe_status.to_json(),
            "content_disjoint_families": self.content_disjoint_families.to_json(),
        }
        if self.cluster_key_disjoint is not None:
            body["cluster_key_disjoint"] = self.cluster_key_disjoint.to_json()
            body["cluster_key_rows"] = self.cluster_key_rows
            body["identity_fallback_rows"] = self.identity_fallback_rows
        if self.task_holdout_content_disjoint is not None:
            body["task_holdout_content_disjoint"] = self.task_holdout_content_disjoint.to_json()
        if self.exact_content_disjoint is not None:
            body["exact_content_disjoint"] = self.exact_content_disjoint.to_json()
        if self.composed_file_near_duplicate_disjoint is not None:
            body["composed_file_near_duplicate_disjoint"] = (
                self.composed_file_near_duplicate_disjoint.to_json()
            )
        if self.max_candidate_pairs != DEFAULT_MAX_CANDIDATE_PAIRS:
            body["max_candidate_pairs"] = self.max_candidate_pairs
        body["status"] = self.status.to_json()
        return body


def _key_disjointness(
    assignments: tuple[SplitAssignment, ...],
    keys: dict[str, str],
    *,
    label: str,
) -> TriState:
    """Assert one key never appears under two ``repo_split`` values."""
    if not assignments:
        return NotRun(reason=f"{label}: no rows were assigned, so disjointness was not tested")
    where: dict[str, set[str]] = {}
    for a in assignments:
        where.setdefault(keys[a.row_id], set()).add(a.repo_split)
    straddling = sorted(k for k, s in where.items() if len(s) > 1)
    return Ran(
        passed=not straddling,
        value=len(straddling),
        n=len(where),
        n_total=len(where),
        detail=(
            ""
            if not straddling
            else f"{label}: {len(straddling)} key(s) appear in more than one repo split, "
            f"first five: {straddling[:5]}"
        ),
    )


def split(
    report: DedupeReport,
    *,
    config: DataConfig,
    max_candidate_pairs: int | None = None,
) -> SplitReport:
    """Assign every surviving row to ``train``, ``val`` or ``heldout``.

    Takes a :class:`~qd_data.dedupe.DedupeReport` rather than rows, so the ordering
    "dedupe across everything, *then* split" is enforced by the signature. The
    near-duplicate re-derivation's candidate bound is ``config.max_candidate_pairs``
    unless ``max_candidate_pairs`` names one -- the same bound dedupe reads, so a build
    that raised it for dedupe cannot truncate here on the old literal.
    """
    bound = config.max_candidate_pairs if max_candidate_pairs is None else max_candidate_pairs
    if bound < 1:
        raise ValueError(f"max_candidate_pairs must be >= 1, got {bound}")
    rows = report.kept
    assignments: list[SplitAssignment] = []
    for row in rows:
        repo_split = repo_split_of(row, config=config)
        held_by_family = config.is_held_out_family(row.family_id)
        assignments.append(
            SplitAssignment(
                row_id=row.row_id,
                split=planned_split(row, config=config),
                repo_split=repo_split,
                repo_key=row.repo_key,
                family_id=row.family_id,
                reason="family_holdout" if held_by_family else "repo_hash",
            )
        )

    by_id = {r.row_id: r for r in rows}
    rows_by_split: dict[str, list[DataRow]] = {s: [] for s in SPLITS}
    for a in assignments:
        rows_by_split[a.split].append(by_id[a.row_id])

    repo_ok = _key_disjointness(
        tuple(assignments),
        {r.row_id: canonical_repo_key(r.repo_key) for r in rows},
        label="repo_key",
    )
    identity_ok = _key_disjointness(
        tuple(assignments), {r.row_id: r.identity_key for r in rows}, label="identity_key"
    )
    clusters = {r.row_id: k for r in rows if (k := cluster_key_of(r)) is not None}
    cluster_ok = (
        _key_disjointness(
            tuple(a for a in assignments if a.row_id in clusters), clusters, label="cluster_key"
        )
        if clusters
        else None
    )
    nd_ok = _cross_split_near_duplicates(
        rows,
        repo_split_of={a.row_id: a.repo_split for a in assignments},
        config=config,
        max_candidate_pairs=bound,
    )
    fam_ok = _held_out_families_absent(assignments, config=config)

    return SplitReport(
        assignments=tuple(assignments),
        rows_by_split={s: tuple(v) for s, v in rows_by_split.items()},
        repo_disjoint=repo_ok,
        identity_disjoint=identity_ok,
        cluster_key_disjoint=cluster_ok,
        cluster_key_rows=len(clusters),
        identity_fallback_rows=len(rows) - len(clusters) if clusters else 0,
        near_duplicate_disjoint=nd_ok,
        held_out_families_absent_from_training=fam_ok,
        dedupe_status=report.status,
        content_disjoint_families=content_disjoint_families(
            rows,
            groups=(
                CONTENT_DISJOINT_FAMILIES
                if config.commitpackft_repo_partition
                else (frozenset(SQUAD_TITLE_FAMILIES),)
            ),
        ),
        task_holdout_content_disjoint=task_holdout_content_disjoint(
            rows, split_of={a.row_id: a.split for a in assignments}, config=config
        ),
        refuse_task_holdout_content_overlap=config.refuse_task_holdout_content_overlap,
        exact_content_disjoint=_exact_content_disjoint(
            rows, split_of={a.row_id: a.split for a in assignments}
        ),
        composed_file_near_duplicate_disjoint=_composed_file_near_duplicates(
            rows,
            repo_split_of={a.row_id: a.repo_split for a in assignments},
            config=config,
            max_candidate_pairs=bound,
        ),
        max_candidate_pairs=bound,
    )


def _exact_content_disjoint(
    rows: tuple[DataRow, ...], *, split_of: dict[str, str]
) -> TriState | None:
    """The ruling's leak check for rows it scoped out of the near-duplicate search.

    For every ``EXACT_CONTENT`` row, every row (scoped or not) with the same ``dedupe_text``
    digest must sit on the same side of the split. Independent of dedupe, which should have
    left one row per digest: a dedupe that let a duplicate through is caught here rather than
    trusted. Exhaustive -- a digest map, no bound -- so it either finds a crossing or there is
    none. ``None`` when no row was scoped out.

    It reads each row's **final** split (``SplitAssignment.split``: train, val or heldout,
    family holdout included), where :func:`_cross_split_near_duplicates` reads the
    ``repo_split``. That is deliberate, not a mismatch: the ruling defines this leak as the
    same content on two sides of the split the model is trained and measured on, and a
    family-held-out row is on the held-out side whatever its repo hash says.
    """
    scoped = [r for r in rows if near_duplicate_policy(r) == EXACT_CONTENT]
    if not scoped:
        return None
    wanted = {text_digest(r.dedupe_text) for r in scoped}
    sides: dict[str, dict[str, list[str]]] = {}
    for r in rows:
        d = text_digest(r.dedupe_text)
        if d in wanted:
            sides.setdefault(d, {}).setdefault(split_of[r.row_id], []).append(r.row_id)
    crossing = sorted(
        (d, by_split) for d, by_split in sides.items() if len(by_split) > 1
    )
    return Ran(
        passed=not crossing,
        value=len(crossing),
        n=len(scoped),
        n_total=len(scoped),
        detail=(
            f"{len(scoped)} rows scoped out by {NEAR_DUPLICATE_RULING}; every content digest "
            "among them sits on one side of the split"
            if not crossing
            else f"{len(crossing)} content digest(s) of scoped rows span splits: "
            + "; ".join(
                ", ".join(f"{s}: {sorted(ids)[:3]}" for s, ids in sorted(by_split.items()))
                for _, by_split in crossing[:5]
            )
        ),
    )


def content_disjoint_families(
    rows: tuple[DataRow, ...] | list[DataRow],
    *,
    groups: tuple[frozenset[str], ...] = CONTENT_DISJOINT_FAMILIES,
) -> TriState:
    """No :data:`CONTENT_DISJOINT_FAMILIES` group shares a repo_key, identity_key or context.

    ``NotRun`` when no group has rows from two or more of its families: disjointness
    between families that are not both present was not tested, and saying it passed would
    be the vacuous kind of pass.
    """
    tested = 0
    shared: list[str] = []
    for group in groups:
        members = [r for r in rows if r.family_id in group]
        if len({r.family_id for r in members}) < 2:
            continue
        tested += len(members)
        for label, key in (
            ("repo_key", lambda r: r.repo_key),
            ("identity_key", lambda r: r.identity_key),
            ("context", lambda r: r.request.context),
        ):
            families_of: dict[object, set[str]] = {}
            for r in members:
                families_of.setdefault(key(r), set()).add(r.family_id)
            both = [k for k, f in families_of.items() if len(f) > 1]
            if both:
                shared.append(
                    f"{sorted(group)} share {len(both)} {label}(s), e.g. {str(both[0])[:80]!r}"
                )
    if not tested:
        return NotRun(
            reason=(
                "no content-disjoint family group had rows from two of its families, so "
                "their disjointness was not tested"
            )
        )
    return Ran(
        passed=not shared,
        value=len(shared),
        n=tested,
        n_total=tested,
        detail="; ".join(shared),
    )


def _content_keys(row: DataRow) -> tuple[tuple[str, str], ...]:
    """The source-content keys a row carries: ``identity_key`` (repo + path [+ symbol]),
    ``cluster_key`` when present, and the digest of ``dedupe_text``. Two rows sharing any one
    were built from the same source content, whatever task they ask."""
    keys = [("identity_key", row.identity_key), ("content_digest", text_digest(row.dedupe_text))]
    cluster = cluster_key_of(row)
    if cluster is not None:
        keys.append(("cluster_key", cluster))
    return tuple(keys)


def task_holdout_overlap(
    rows: tuple[DataRow, ...] | list[DataRow],
    *,
    split_of: dict[str, str],
    config: DataConfig,
) -> dict[str, tuple[str, ...]]:
    """Training-shard rows that share source content with a held-out-family row.

    ``{row_id: kinds of key shared}`` for every row whose final split is in
    :data:`TRAINING_SPLITS`, whose family is not held out, and which shares an ``identity_key``,
    ``cluster_key`` or ``dedupe_text`` digest with a row of a held-out task family. The task
    holdout withholds the question shape; this is its content half
    (GAP-PORTED-HELDOUT-FAMILY-CONTENT-OVERLAPS-TRAIN). Exhaustive: key maps, no bound.
    """
    held: set[tuple[str, str]] = set()
    for r in rows:
        if config.is_held_out_family(r.family_id):
            held.update(_content_keys(r))
    overlap: dict[str, tuple[str, ...]] = {}
    for r in rows:
        if config.is_held_out_family(r.family_id) or split_of[r.row_id] not in TRAINING_SPLITS:
            continue
        shared = tuple(kind for kind, value in _content_keys(r) if (kind, value) in held)
        if shared:
            overlap[r.row_id] = shared
    return overlap


def task_holdout_content_disjoint(
    rows: tuple[DataRow, ...] | list[DataRow],
    *,
    split_of: dict[str, str],
    config: DataConfig,
) -> TriState:
    """No training-shard row shares source content with a held-out task family's rows.

    The family holdout holds out tasks, not content: a commitpackft row feeds trained families
    and the held-out ``code.language_id`` at once, and replay measured 222 of 234 such rows
    hitting held-out content (containment 0.65-0.84). ``identity_key`` is the key because every
    row carries it and a commitpackft one is ``repo::new_file``, so it covers the same commit
    and every other version of the file; the ``dedupe_text`` digest closes copies under another
    path. MinHash signatures are not used: the near-duplicate check is deliberately blind across
    this boundary, and for rows built from one source an exact key misses nothing a signature
    would find. ``NotRun`` when either side is empty.
    """
    held = [r for r in rows if config.is_held_out_family(r.family_id)]
    training = [
        r
        for r in rows
        if not config.is_held_out_family(r.family_id) and split_of[r.row_id] in TRAINING_SPLITS
    ]
    if not held or not training:
        return NotRun(
            reason=(
                "no held-out-family row, or no training row, so the content overlap between "
                f"the task holdout and training was not tested (held-out rows: {len(held)}, "
                f"training rows: {len(training)})"
            )
        )
    overlap = task_holdout_overlap(rows, split_of=split_of, config=config)
    return Ran(
        passed=not overlap,
        value=len(overlap),
        n=len(training),
        n_total=len(training),
        detail=(
            ""
            if not overlap
            else f"{len(overlap)} of {len(training)} training-shard rows share source content "
            f"with {len(held)} held-out-family rows (first five: {sorted(overlap)[:5]})"
        ),
    )


def _held_out_families_absent(
    assignments: list[SplitAssignment], *, config: DataConfig
) -> TriState:
    """``docs/hardening.md`` section 2: *a test asserts their identifiers appear in
    no training shard.* Here it is an assertion the pipeline itself makes."""
    if not assignments:
        return NotRun(
            reason="no rows were assigned, so no shard was inspected for held-out families"
        )
    training = [a for a in assignments if a.split in TRAINING_SPLITS]
    if not training:
        return NotRun(
            reason=(
                "no rows landed in a training shard, so the absence of a held-out family "
                "from one was not tested"
            )
        )
    offenders = sorted({a.family_id for a in training if config.is_held_out_family(a.family_id)})
    return Ran(
        passed=not offenders,
        value=len(offenders),
        n=len(training),
        n_total=len(training),
        detail=(
            ""
            if not offenders
            else f"held-out families present in a training shard: {offenders}"
        ),
    )


def _crossing_near_duplicates(
    texts: dict[str, str],
    *,
    split_of: dict[str, str],
    config: DataConfig,
    max_candidate_pairs: int,
    only_pairs_touching: frozenset[str] | None = None,
) -> tuple[set[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str, float]]] | None:
    """The one near-duplicate re-derivation both cross-split checks share: MinHash and band
    ``texts`` (``{unit id: text}``), and return ``(candidate pairs, those crossing a split,
    those confirmed at ``config.dedupe_threshold``)``, or ``None`` when the search hit its bound.
    ``only_pairs_touching`` restricts the crossing pairs to those with an end in that set of
    unit ids (the file-level check asks only about pairs with a composed side)."""
    hasher = MinHasher(num_perm=config.num_perm, seed=config.seed)
    uids = list(texts)
    # As in dedupe: whitespace through the module-level ``shingle`` (native_minhash's seam).
    shingled = (
        [shingle(texts[u], k=config.shingle_size) for u in uids]
        if config.shingle_mode == SHINGLE_WHITESPACE
        else shingle_many(
            [texts[u] for u in uids], k=config.shingle_size, mode=config.shingle_mode
        )
    )
    sh = {uid: s.shingles for uid, s in zip(uids, shingled, strict=True)}
    sigs = {uid: hasher.signature(s) for uid, s in sh.items()}
    cands, truncated = candidate_pairs(
        sigs, config=band_config_for(config), max_pairs=max_candidate_pairs
    )
    if truncated:
        return None
    crossing = [
        (a, b)
        for a, b in sorted(cands)
        if split_of[a] != split_of[b]
        and (only_pairs_touching is None or a in only_pairs_touching or b in only_pairs_touching)
    ]
    offenders = [
        (a, b, j)
        for a, b in crossing
        if (j := exact_jaccard(sh[a], sh[b])) >= config.dedupe_threshold
    ]
    return cands, crossing, offenders


#: The lines opening every file block of a multi-file diff: ``diff --git``, ``---``, ``+++``
#: (``qd_data.defect_class.COMPOSED_FILE_HEADER_LINES``, which this must equal; a test pins it).
_FILE_HEADER_LINES: Final[int] = 3
_FILE_BLOCK_START: Final[str] = "diff --git "


def composed_file_blocks(text: str) -> list[str]:
    """The per-file blocks of a multi-file diff, their ``diff --git`` / ``---`` / ``+++`` header
    lines and ``@@`` hunk headers dropped (the path and the line numbers are what two forks of
    one file may differ in; the code is what they share). ``[]`` unless the text holds at least
    two file blocks: one file is not composed, and whole-row dedupe already compares it."""
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if line.startswith(_FILE_BLOCK_START)]
    if len(starts) < 2:
        return []
    blocks: list[str] = []
    for begin, end in zip(starts, [*starts[1:], len(lines)], strict=True):
        body = [
            line for line in lines[begin + _FILE_HEADER_LINES : end] if not line.startswith("@@")
        ]
        joined = "\n".join(body)
        if joined.strip():
            blocks.append(joined)
    return blocks


def _composed_file_near_duplicates(
    rows: tuple[DataRow, ...],
    *,
    repo_split_of: dict[str, str],
    config: DataConfig,
    max_candidate_pairs: int,
) -> TriState | None:
    """Assert no file of a composed row near-duplicates a file on the other side of a repo split.

    A composed row holds 3 to 48 files of one split, so the whole-row checks never see a fork's
    copy of one of them (``GAP-COMPOSE-NEAR-DUP-FILES-ACROSS-SPLITS-UNCHECKED``). Each composed
    row's file blocks are units, as is every other row whole (a one-file diff is its own block),
    and a pair is an offender when it crosses a repo split, has a composed end, and is at least
    ``config.dedupe_threshold`` similar. Same derivation, bound and threshold as
    :func:`_cross_split_near_duplicates`, whose search this shares. ``None`` when no row is
    composed; ``NotRun`` when the search hit its bound, so a skipped scan never reads as clean.
    """
    texts: dict[str, str] = {}
    split_of: dict[str, str] = {}
    composed_units: set[str] = set()
    owner: dict[str, str] = {}
    for row in rows:
        blocks = composed_file_blocks(row.dedupe_text)
        units = (
            [(f"{row.row_id}#file{i}", b) for i, b in enumerate(blocks)]
            if blocks
            else [(row.row_id, row.dedupe_text)]
        )
        for uid, text in units:
            texts[uid] = text
            split_of[uid] = repo_split_of[row.row_id]
            owner[uid] = row.row_id
            if blocks:
                composed_units.add(uid)
    if not composed_units:
        return None
    found = _crossing_near_duplicates(
        texts,
        split_of=split_of,
        config=config,
        max_candidate_pairs=max_candidate_pairs,
        only_pairs_touching=frozenset(composed_units),
    )
    if found is None:
        return NotRun(
            reason=(
                f"composed-file near-duplicate search hit its bound of {max_candidate_pairs} "
                "candidate pairs; the absence of a crossing pair was not established"
            )
        )
    cands, crossing, offenders = found
    return Ran(
        passed=not offenders,
        value=len(offenders),
        n=len(texts),
        n_total=len(texts),
        detail=(
            f"signed {len(composed_units)} file blocks of composed rows and "
            f"{len(texts) - len(composed_units)} other rows; {len(cands)} candidate pairs, "
            f"{len(crossing)} of them crossing a repo "
            f"split with a composed end, none confirmed at threshold {config.dedupe_threshold}"
            if not offenders
            else "a composed row's file near-duplicates a file across a repo split: "
            + ", ".join(
                f"{owner[a]}~{owner[b]} ({a}~{b}, J={j:.3f})" for a, b, j in offenders[:5]
            )
        ),
    )


def _cross_split_near_duplicates(
    rows: tuple[DataRow, ...],
    *,
    repo_split_of: dict[str, str],
    config: DataConfig,
    max_candidate_pairs: int,
) -> TriState:
    """Re-derive near-duplicate pairs and assert none crosses a **repo** boundary.

    An independent second derivation on purpose. Trusting dedupe's own bookkeeping
    would mean a bug in dedupe reports itself as a clean split -- the same argument
    ``docs/hardening.md`` section 1 makes for re-deriving mutation spans from a
    textual diff rather than from the mutator.

    Rows the ruling scoped out (``EXACT_CONTENT``) are not searched here either. The result
    then covers the searched rows of all rows (``n`` of ``n_total``) and names the scoped
    families, so it never reads as a search of the whole split; their leak check is
    :func:`_exact_content_disjoint`.
    """
    all_rows = rows
    scoped = Counter(r.family_id for r in rows if near_duplicate_policy(r) == EXACT_CONTENT)
    rows = tuple(r for r in rows if near_duplicate_policy(r) != EXACT_CONTENT)
    scope_note = (
        ""
        if not scoped
        else (
            f"; {sum(scoped.values())} rows of "
            + ", ".join(f"{fam} ({n})" for fam, n in sorted(scoped.items()))
            + f" were not searched: exact content by {NEAR_DUPLICATE_RULING}, checked by "
            "exact_content_disjoint instead"
        )
    )
    if len(rows) < 2:
        return NotRun(
            reason=(
                f"cross-split near-duplicate check needs at least 2 rows, got {len(rows)}; "
                "with fewer there is no pair to cross a boundary"
            )
        )
    if len({repo_split_of[r.row_id] for r in rows}) < 2:
        return NotRun(
            reason=(
                "every row landed in one repo split, so no pair could cross a boundary; "
                "this is not evidence that the split separates near-duplicates"
            )
        )
    band_config = band_config_for(config)
    found = _crossing_near_duplicates(
        {r.row_id: r.dedupe_text for r in rows},
        split_of=repo_split_of,
        config=config,
        max_candidate_pairs=max_candidate_pairs,
    )
    if found is None:
        return NotRun(
            reason=(
                f"cross-split near-duplicate search hit its bound of {max_candidate_pairs} "
                "candidate pairs; the absence of a crossing pair was not established"
            )
        )
    cands, crossing, offenders = found
    # Coverage is the rows scanned, not the pairs found: reporting n=0/n_total=0 when
    # LSH proposes no candidate would make a complete scan of a clean corpus read
    # like a check that examined nothing.
    return Ran(
        passed=not offenders,
        value=len(offenders),
        n=len(rows),
        n_total=len(all_rows),
        detail=(
            f"scanned {len(rows)} rows; {len(cands)} candidate pairs, {len(crossing)} of "
            "them crossing a repo split, none confirmed at threshold "
            f"{config.dedupe_threshold}"
            if not offenders
            else "near-duplicate pairs span a repo split boundary: "
            + ", ".join(f"{a}~{b} (J={j:.3f})" for a, b, j in offenders[:5])
        )
        + lsh_prefilter_note(band_config)
        + scope_note,
    )

