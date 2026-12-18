"""The ledger: the decision record.

Two rules from the plan drive this module:

- "Every run writes to the protocol-hashed ledger before it is allowed to finish.
   A run whose row is missing is rerun, not remembered."
- "A run cannot exit 0 until its row is written. A deliberately broken run must
   produce a row that says so."

So the writer is a context manager that writes a row on *every* exit path,
including an exception and including SIGTERM. A run that dies without a row is the
one failure this module is built to make impossible.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import types
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, Literal, Self

from qd_data.fingerprint import code_fingerprint

from .eval_harness import DEFAULT_MAX_CLASS_SHARE, permutation_consistency_state
from .ood import OOD_CATEGORIES, ood_gate
from .run_control import CostEstimate, WallClockCap
from .span_null import (
    SPAN_END_TOP1_METRIC,
    SPAN_NULL_METRIC,
    SPAN_START_TOP1_METRIC,
    span_beats_null_state,
)
from .tristate import NotRun, Ran, TriState, aggregate, parse_tristate

__all__ = [
    "BYTE_IDENTITY_RECORD_PATH",
    "DEFAULT_DECISIONS_PATH",
    "DEFAULT_LEDGER_PATH",
    "NON_PROMOTING_RUN_KINDS",
    "NOT_APPLICABLE",
    "REQUIRED_DECISIONS",
    "SHARD_NOT_COVERED_METRIC",
    "VAL_SHARD_HASH_METRIC",
    "VAL_SHARD_NOT_COVERED_METRIC",
    "DecisionsRecordError",
    "ForkBranch",
    "ForkPoint",
    "HumanDecision",
    "JTrackRow",
    "Ledger",
    "LedgerChainError",
    "LedgerForkError",
    "LedgerRow",
    "OrphanStartedRow",
    "PromotionDecisions",
    "PromotionPopulation",
    "PromotionVerdict",
    "Protocol",
    "RunRecorder",
    "SuiteCounts",
    "SuiteFailure",
    "SuiteOutcome",
    "classify_ledger",
    "find_forks",
    "find_orphan_started_rows",
    "load_promotion_decisions",
    "main",
    "parse_cargo_test_output",
    "parse_command",
    "parse_pytest_output",
    "reconcile_orphan_started_rows",
    "record_build_run",
    "run_suite",
    "shard_coverage_state",
    "validate_jtrack_ledger",
    "verify_all_ledgers",
    "verify_no_fork",
]

REPO_ROOT = Path(__file__).resolve().parents[2]

# Where a lane's rows go unless it says otherwise. Named here rather than in each
# caller so two lanes cannot end up with two ledgers.
DEFAULT_LEDGER_PATH = REPO_ROOT / "ledger" / "runs.jsonl"

RunKind = Literal[
    "teacher", "lr_probe", "cpt", "prune_heal", "ft", "ablation",
    "eval", "calibration", "smoke", "throughput", "resume", "scale",
    "build",
]
#: ``started`` is the one non-terminal status: the row ``RunRecorder.__enter__`` appends before
#: any work, so a run SIGKILLed past its own handlers still leaves evidence that it began.
#: Every run ends in exactly one of the other three, which names the started row it ends.
Status = Literal["started", "completed", "killed", "failed"]
#: Who measured `LedgerRow.wall_clock_s`. "unrecorded" is for rows written before the field
#: existed and is never chosen by a run: a row either states a source or predates the idea.
WallClockSource = Literal["caller", "recorder", "unrecorded"]

_RUN_KINDS: frozenset[str] = frozenset(RunKind.__args__)  # type: ignore[attr-defined]
_STATUSES: frozenset[str] = frozenset(Status.__args__)  # type: ignore[attr-defined]

#: Every ``recipe.optimizer_recipe`` label a row may carry. One set with Rust's
#: ``qd_train::ledger::OPTIMIZER_RECIPE_LABELS`` and ``tools/real_ft_run.OPTIMIZER_RECIPES`` (a
#: test pins all three equal). A label outside it is refused whatever its spelling, so no
#: near-spelling of ``lora`` is a row no gate recognises as one.
OPTIMIZER_RECIPE_LABELS: frozenset[str] = frozenset({"bf16", "master", "kahan", "f32", "lora"})
LORA_LABEL = "lora"

_HEX64 = re.compile(r"[0-9a-f]{64}")
#: ``lora.param_groups`` as Rust's ``lora_ft_row`` writes it: ``name xN at lr_scale S``.
#: The scale is spelled as Rust's ``f64::from_str`` reads a finite number (no underscores).
_PARAM_GROUP = re.compile(
    r"(?P<name>.+) x[1-9][0-9]* at lr_scale "
    r"(?P<scale>[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)",
    re.DOTALL,
)
#: The evidence a completed ``lora`` row carries, under the names Rust's ``lora_ft_row`` writes
#: (digest metrics, then the seed and the group summary). The one name set: Fable's ruling
#: 2026-10-21 made it canonical over the reference driver's earlier ``init.*`` spelling, and
#: ``tools/lora_reference_run.py`` now writes these.
_LORA_RUST_DIGESTS: tuple[str, ...] = (
    "train.span_head_init_digest",
    "lora.d17_init_digest",
    "lora.a_init_digest",
    "lora.base_safetensors_sha256",
    "lora.dtype_map_sha256",
)
#: The cap a `build` row's cost is priced against. `CostEstimate` prices `projected_usd`
#: from the cap, and a build row is a local gate run whose rate is zero, so the number this
#: multiplies is zero whatever it is. It is stated rather than left implicit because a cap
#: is what makes the estimate constructible at all, and because a future build row on rented
#: hardware must inherit a real bound rather than a placeholder nobody chose.
BUILD_CAP_S: Final[float] = 3600.0

_WALL_CLOCK_SOURCES: frozenset[str] = frozenset(
    WallClockSource.__args__  # type: ignore[attr-defined]
)

# Run kinds whose row must state how their training loop ended, because they have one.
#
# Rule 8: *"Fewer than 3 seeds, a truncated schedule or a subsample is marked `quick` in
# the ledger and excluded from decisions."* `quick` is set by the caller, and until
# 2026-09-20 nothing checked it against evidence the row already carried. Measured on that
# date: three rows differing only in seed, every required gate and control passing, one of
# them honestly recording `train.termination == "wall_clock_cap"` -- a truncated schedule
# in rule 8's own words -- and all three saying `quick=False`. `promotion_verdict` returned
# `promoted=True`. The self-report was the whole of the enforcement.
#
# `train.termination` is written by `qd_train.trainer._train` and `byte_train.train_rung0`
# on every exit path, so for these kinds its absence is as much a defect as its value.
TRAINING_RUN_KINDS: frozenset[str] = frozenset({"cpt", "ft", "prune_heal"})

# Run kinds that may never promote a decision, whatever their gates say.
#
# `build` is here because its gates are *vacuous*, not satisfied: a lane that
# compiles the workspace and runs a test suite has nothing to say about
# `paired_margin_vs_linear`. Relying on `_fill_unreported` to leave them
# `not_run` would work today and would break the first time a build lane set a
# gate for an unrelated reason, so the refusal is stated on the run kind.
NON_PROMOTING_RUN_KINDS: frozenset[str] = frozenset({"build"})

# The marker a `build` row carries in the three protocol components that do not
# exist for it. Not a hash and not empty: a reader, a diff and a test can all
# tell it from a real value at a glance, which a plausible-looking filler could
# not. See `Protocol.for_build`.
NOT_APPLICABLE = "n/a:build"

# Protocol components a build run has no value for. `recipe_hash` and `seed`
# are deliberately absent from this list: those a build run *does* have.
_BUILD_NOT_APPLICABLE_FIELDS: tuple[str, ...] = (
    "data_snapshot_hash",
    "tokenizer_hash",
    "backbone_commit",
)

# The gates named in the plan's shipping decision. Every one must be present in a
# row and must be `ran` for that row to promote anything. A gate that is merely
# absent is treated as not-run, never as satisfied.
REQUIRED_GATES: tuple[str, ...] = (
    "paired_margin_vs_linear",
    "ood_abstain",
    "needle_hunk_recall",
    "permutation_consistency",
    "ece",
)
REQUIRED_CONTROLS: tuple[str, ...] = (
    "shuffled_label",
    "privileged_hunk",
    "degenerate_head",
    "transfer_gate",
)

#: The ``lifecycle.*`` metrics of the run-lifecycle protocol (docs/ledger-schema.md, "Run
#: lifecycle"). A ``started`` row carries all six; every row that ends a run carries
#: :data:`LIFECYCLE_STARTED_ROW`, the ``row_id`` of the started row it terminates.
LIFECYCLE_RUN_ID: Final[str] = "lifecycle.run_id"
LIFECYCLE_PID: Final[str] = "lifecycle.pid"
LIFECYCLE_HOST: Final[str] = "lifecycle.host"
LIFECYCLE_STARTED_AT: Final[str] = "lifecycle.started_at"
LIFECYCLE_REGISTRATION: Final[str] = "lifecycle.registration_id"
LIFECYCLE_CAP_S: Final[str] = "lifecycle.cap_s"
LIFECYCLE_STARTED_ROW: Final[str] = "lifecycle.started_row_id"
#: The instance rate the run was launched under (0.0 on a local device). It lets a reconciled
#: ``killed`` row price the run's upper bound from the started row alone.
LIFECYCLE_USD_PER_HOUR: Final[str] = "lifecycle.usd_per_hour"
#: Written on a reconciled ``killed`` row: bounds on a run whose end nobody saw.
LIFECYCLE_ELAPSED_UPPER_S: Final[str] = "lifecycle.elapsed_upper_bound_s"
LIFECYCLE_COST_UPPER_USD: Final[str] = "lifecycle.cost_upper_bound_usd"
#: The environment variable a launcher sets to name the preregistration a run belongs to, for
#: tools that construct their own ``RunRecorder``.
REGISTRATION_ID_ENV: Final[str] = "QD_REGISTRATION_ID"
#: How long past its stated cap a run with a started row and no terminal row is given before
#: it is read as gone even when its pid cannot be checked (another host). A run is killed at
#: its cap by its own guard; this is the slack for the guard's grace and the final write.
ORPHAN_GRACE_S: Final[float] = 900.0
#: The reason on every ``killed`` row ``reconcile_orphan_started_rows`` writes.
ORPHAN_REASON: Final[str] = (
    "no terminal row; process gone — SIGKILL or external kill (memguard?)"
)

# The open promotion questions only a human may answer (rule 2), as DATA a human edits.
# Nothing in code chooses a value here: the verdict reads the record and says what it read,
# with the file's sha256, so "which population was this judged on" is never an inference.
# docs/ledger-schema.md, section Promotion, documents the file and who edits it.
DEFAULT_DECISIONS_PATH = REPO_ROOT / "docs" / "promotion-decisions.json"
DECISIONS_SCHEMA: Final[str] = "qd.promotion-decisions.v1"
#: Every question the record must answer. A record missing one is refused, never read as
#: "no question here": an absent question is not a settled one.
REQUIRED_DECISIONS: tuple[str, ...] = (
    "promotion_population",
    "average_may_promote",
    "ece_population",
    "degenerate_head_floor",
    "privileged_hunk_pass_rule",
    "transfer_gate_definition",
    "paired_margin_population",
    "shuffled_label_seeds",
    "span_beats_null",
    "decision_record_before_results",
)
#: The two gates the human ruled in on 2026-10-17 (AUDIT/harden-2026-10-17/
#: human-ruling-2026-10-17.md, Q2). They are derived by the verdict, not written on a row's
#: ``gates``, and bind families first written on or after their ``binding_from``.
SPAN_BEATS_NULL: Final[str] = "span_beats_null"
DECISION_RECORD_BEFORE_RESULTS: Final[str] = "decision_record_before_results"
RULING_GATES: Final[tuple[str, ...]] = (SPAN_BEATS_NULL, DECISION_RECORD_BEFORE_RESULTS)
#: sha256 (over file contents) of every ``tools/span_refit_score.py`` that emits the span null
#: (campaign/span-refit-mac-preregistered.json amendment 2). A completed ``span-refit-*`` row
#: whose recipe pins one of these as ``script_sha256["span_refit_score.py"]`` must carry the
#: three metrics ``span_beats_null`` reads; rows under any other scorer sha predate the null and
#: are void for that gate, never re-read.
SPAN_REFIT_SPAN_NULL_SCORER_SHAS: Final[frozenset[str]] = frozenset({
    "8dc59bd4df5f14e4bd106982f3d40119bf33380268e54c87520b166d1f77b2ed",
})
SPAN_REFIT_TAG_PREFIX: Final[str] = "span-refit-"
SPAN_REFIT_VALIDITY_GATE: Final[str] = "span_refit.validity_gate"
#: Only arm (a) is exempt after its validity gate failed (an exact tag match).
SPAN_REFIT_ARM_A_TAG: Final[str] = "span-refit-a"
SPAN_REFIT_METRIC_NAMES: Final[tuple[str, str, str]] = (
    SPAN_START_TOP1_METRIC,
    SPAN_END_TOP1_METRIC,
    SPAN_NULL_METRIC,
)
_SPAN_REFIT_TAG: Final[re.Pattern[str]] = re.compile(r"span-refit-[a-e]")
#: The whitespace both languages trim (ASCII only: ``str.strip`` and Rust's ``trim`` disagree on
#: the rest) and the largest count a Rust ``u64`` holds.
_ASCII_WS: Final[str] = " \t\n\r\x0b\x0c"
_U64_MAX: Final[int] = 2**64 - 1


def _ascii_lower(s: str) -> str:
    """Rust's ``to_ascii_lowercase``: only A-Z fold, so both languages fold the same bytes."""
    return "".join(c.lower() if c.isascii() else c for c in s)


def _span_refit_tag_spelling_escapes(tag: str) -> bool:
    """A tag that folds (ASCII case, ASCII whitespace) to a ``span-refit-`` tag without being one
    of ``span-refit-a`` .. ``span-refit-e`` exactly."""
    return (
        _ascii_lower(tag.strip(_ASCII_WS)).startswith(SPAN_REFIT_TAG_PREFIX)
        and _SPAN_REFIT_TAG.fullmatch(tag) is None
    )


def _is_count(v: object, *, minimum: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and minimum <= v <= _U64_MAX
#: The metrics a ft/eval row carries naming the decision record it was launched under.
DECISION_RECORD_PATH: Final[str] = "decision_record.path"
DECISION_RECORD_BLOB: Final[str] = "decision_record.blob"
DECISION_RECORD_COMMIT: Final[str] = "decision_record.commit"
#: Run kinds whose rows are results the record must precede.
RESULT_RUN_KINDS: Final[frozenset[str]] = frozenset({"ft", "eval"})
#: A decisions record is a page of JSON; anything larger is not one.
MAX_DECISIONS_BYTES: Final[int] = 1 << 20

# How the verdict applies a DECIDED record (docs/ledger-schema.md, Promotion). The ledger is
# append-only, so rows keep what they measured, as built. The record changes how the verdict
# reads them:
# - An open decision leaves its gate or control exactly as the row recorded it.
# - A decided one is re-read from the row's own metrics.
# - A decided value this verdict does not know how to apply makes the gate or control not_run.
#   It never falls back to as built, so a ruling the code cannot apply cannot read as applied.
#: A control leaves the required set only when its decision is decided AND its value is a
#: string beginning with this word. Any other value keeps it required, as built.
RETIRED_VALUE_PREFIX: Final[str] = "retired"
#: Each control a decision may retire, with that decision.
RETIRABLE_CONTROLS: Final[Mapping[str, str]] = {
    "privileged_hunk": "privileged_hunk_pass_rule",
    "transfer_gate": "transfer_gate_definition",
}
#: The ece_population value (as a prefix) the verdict applies: ``ece`` per slot shape over the
#: decided promotion population's families, from each ``ece.family.<family>.choice.*`` metric.
ECE_OVER_THE_POPULATION: Final[str] = "the promotion population's letter rows"
#: The paired_margin_population value (as a prefix) the verdict applies: ``paired_margin_vs_linear``
#: from each ``paired_margin_vs_linear.choice.<family>`` metric of the decided promotion
#: population's families (tools/ft_linear_control.py writes them on the control row that
#: supplements the eval row); every other family is report-only.
PAIRED_MARGIN_OVER_THE_POPULATION: Final[str] = "the promotion population"
#: The per-family margin metric tools/ft_linear_control.py ``_family_margins`` writes.
PAIRED_MARGIN_FAMILY_PREFIX: Final[str] = "paired_margin_vs_linear.choice."
#: The degenerate_head_floor value (as a prefix) the verdict applies: the class-share half
#: alone, from each slot shape's ``degenerate_head.choice.<shape>.top_class_share`` metric.
DEGENERATE_SHARE_ONLY: Final[str] = "no predicted class above 0.95"
#: The suffix of the structured class-share metric tools/real_ft_run.py writes beside each
#: ``degenerate_head.choice.<shape>`` (rows from 2026-10-03 on; earlier rows lack it).
TOP_CLASS_SHARE_SUFFIX: Final[str] = ".top_class_share"
#: Gates whose ``n``/``n_total`` count outcomes, not coverage. That is their producers' stated
#: convention:
#: - permutation_consistency: ``n`` agreeing of ``n_total`` asked
#:   (eval_harness.permutation_consistency_state; tools/real_ft_run.py
#:   permutation_family_metrics);
#: - ood_abstain: ``n`` abstained of ``n_total`` suite cases (ood.ood_gate).
#: For these two, condition 7 reads coverage from :data:`DECODE_COVERAGE_METRIC`. Reading their
#: own counts as coverage refused every pass as a capped sample
#: (GAP-CONDITION-7-READ-OUTCOME-COUNTS-AS-COVERAGE-2026-10-03).
OUTCOME_COUNT_GATES: Final[tuple[str, ...]] = ("permutation_consistency", "ood_abstain")
#: Written on every score-val eval row by tools/real_ft_run.py: ``n`` val rows decoded of
#: ``n_total`` eligible.
DECODE_COVERAGE_METRIC: Final[str] = "val_rows_decoded"
_DECISION_STATUSES: frozenset[str] = frozenset({"open", "decided"})
_DECIDER_FIELDS: tuple[str, ...] = ("decided_by", "decided_on", "decision_ref")


class DecisionsRecordError(ValueError):
    """The human decisions record is missing or does not say what it must."""


@dataclass(frozen=True, slots=True)
class HumanDecision:
    """One question in the record, and what (if anything) a human has ruled on it."""

    name: str
    question: str
    gap: str
    status: str
    value: object
    source: str
    decided_by: str | None
    decided_on: str | None
    decision_ref: str | None
    #: ``promotion_population`` only: ``"all"`` or the family ids the population holds.
    families: str | tuple[str, ...] | None = None
    #: The two ruling gates only (:data:`RULING_GATES`): the first day a family's earliest
    #: ft/eval row may fall on for the gate to bind it. Earlier families report the gate
    #: not_run, "predates the ruling", and are not refused on it.
    binding_from: date | None = None

    def describe(self) -> str:
        return f"{self.name} ({self.gap}): {self.question}"


@dataclass(frozen=True, slots=True)
class PromotionPopulation:
    """The val population promotion is judged on, exactly as the record states it.

    ``status == "open"`` means no human has ruled and ``value`` is the population as built,
    cited in ``source``; ``"decided"`` carries who decided, when, and where it is written.
    """

    value: str
    families: str | tuple[str, ...]
    status: str
    gap: str
    source: str
    decided_by: str | None
    decided_on: str | None
    decision_ref: str | None
    record: str
    record_sha256: str

    def describe(self) -> str:
        families = self.families if isinstance(self.families, str) else ", ".join(self.families)
        who = (
            f"decided by {self.decided_by} on {self.decided_on} ({self.decision_ref})"
            if self.status == "decided" else f"open ({self.gap}); as built: {self.source}"
        )
        return (
            f"{self.value} [families: {families}] -- {who}; record {self.record} "
            f"sha256 {self.record_sha256[:16]}"
        )


@dataclass(frozen=True, slots=True)
class PromotionDecisions:
    """The whole record: every question by name, and the file it was read from."""

    path: Path
    sha256: str
    decisions: Mapping[str, HumanDecision]

    @property
    def population(self) -> PromotionPopulation:
        d = self.decisions["promotion_population"]
        if d.families is None:  # pragma: no cover - _parse_decision always sets it here
            raise DecisionsRecordError(f"{self.path}: promotion_population has no families")
        return PromotionPopulation(
            value=str(d.value), families=d.families, status=d.status, gap=d.gap,
            source=d.source, decided_by=d.decided_by, decided_on=d.decided_on,
            decision_ref=d.decision_ref, record=str(self.path), record_sha256=self.sha256,
        )

    def open(self) -> list[HumanDecision]:
        return [d for _, d in sorted(self.decisions.items()) if d.status == "open"]


def _decision_text(entry: Mapping[str, object], key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DecisionsRecordError(f"{where}: {key!r} must be a non-empty string")
    return value


def _parse_decision(name: str, entry: object, where: str) -> HumanDecision:
    if not isinstance(entry, dict):
        raise DecisionsRecordError(f"{where}: not a JSON object")
    question = _decision_text(entry, "question", where)
    gap = _decision_text(entry, "gap", where)
    if not gap.startswith("GAP-"):
        raise DecisionsRecordError(f"{where}: gap {gap!r} is not a GAP- id")
    status = entry.get("status")
    if status not in _DECISION_STATUSES:
        raise DecisionsRecordError(
            f"{where}: status {status!r} is not one of {sorted(_DECISION_STATUSES)}"
        )
    source = _decision_text(entry, "source", where)
    if "value" not in entry:
        raise DecisionsRecordError(f"{where}: no 'value'")
    deciders: dict[str, str | None] = {}
    for key in _DECIDER_FIELDS:
        if status == "decided":
            deciders[key] = _decision_text(entry, key, where)
        elif entry.get(key) is not None:
            raise DecisionsRecordError(
                f"{where}: status is 'open' but {key!r} is set; a ruling is recorded by "
                "setting status to 'decided', not by filling the fields of an open question"
            )
        else:
            deciders[key] = None
    if deciders["decided_on"] is not None:
        try:
            date.fromisoformat(deciders["decided_on"])
        except ValueError as exc:
            raise DecisionsRecordError(
                f"{where}: decided_on {deciders['decided_on']!r} is not YYYY-MM-DD"
            ) from exc
    value = entry["value"]
    families: str | tuple[str, ...] | None = None
    if name == "promotion_population":
        if not isinstance(value, str) or not value.strip():
            raise DecisionsRecordError(f"{where}: 'value' must name the population")
        stated = entry.get("families")
        if stated == "all":
            families = "all"
        elif (isinstance(stated, list) and stated
              and all(isinstance(f, str) and f for f in stated)):
            families = tuple(stated)
        else:
            raise DecisionsRecordError(
                f"{where}: 'families' must be \"all\" or a non-empty list of family ids, "
                f"got {stated!r}"
            )
    if name == "average_may_promote":
        if not isinstance(value, bool):
            raise DecisionsRecordError(f"{where}: 'value' must be true or false")
        if status == "open" and value:
            raise DecisionsRecordError(
                f"{where}: an open question cannot carry a yes; set status to 'decided' "
                "with who decided, when and where"
            )
    binding_from: date | None = None
    if name in RULING_GATES:
        raw = entry.get("binding_from")
        try:
            binding_from = date.fromisoformat(raw) if isinstance(raw, str) else None
        except ValueError:
            binding_from = None
        if binding_from is None:
            raise DecisionsRecordError(
                f"{where}: 'binding_from' must be a YYYY-MM-DD date, got {raw!r}; a ruling gate "
                "that does not say from when it binds cannot be told from one that never does"
            )
    return HumanDecision(
        name=name, question=question, gap=gap, status=str(status), value=value,
        source=source, decided_by=deciders["decided_by"], decided_on=deciders["decided_on"],
        decision_ref=deciders["decision_ref"], families=families, binding_from=binding_from,
    )


def load_promotion_decisions(path: Path | None = None) -> PromotionDecisions:
    """Read and validate the human decisions record, or raise :class:`DecisionsRecordError`.

    Validates shape only. Whether a ruling is right is the human's; whether it is RECORDED --
    a decided question names who, when and where -- is what this checks, so a half-filled
    edit is refused rather than read as a decision.
    """
    target = DEFAULT_DECISIONS_PATH if path is None else Path(path)
    try:
        size = target.stat().st_size
        if size > MAX_DECISIONS_BYTES:
            raise DecisionsRecordError(f"{target}: {size} bytes is not a decisions record")
        raw = target.read_bytes()
    except OSError as exc:
        raise DecisionsRecordError(f"{target}: {exc}") from exc
    try:
        record = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DecisionsRecordError(f"{target}: not JSON: {exc}") from exc
    if not isinstance(record, dict) or record.get("schema") != DECISIONS_SCHEMA:
        raise DecisionsRecordError(f"{target}: schema is not {DECISIONS_SCHEMA!r}")
    entries = record.get("decisions")
    if not isinstance(entries, dict):
        raise DecisionsRecordError(f"{target}: no 'decisions' object")
    missing = [name for name in REQUIRED_DECISIONS if name not in entries]
    if missing:
        raise DecisionsRecordError(
            f"{target}: no entry for {missing}; an absent question is not a settled one"
        )
    decisions = {
        str(name): _parse_decision(str(name), entry, f"{target} decisions.{name}")
        for name, entry in entries.items()
    }
    return PromotionDecisions(
        path=target, sha256=hashlib.sha256(raw).hexdigest(), decisions=decisions
    )


class LedgerChainError(RuntimeError):
    """The append-only chain does not verify."""


class LedgerForkError(RuntimeError):
    """Two ledger files hold rows claiming one predecessor.

    Distinct from :class:`LedgerChainError`, which is about a single file being internally
    broken. A fork is the case where **every file verifies** and the history is still wrong,
    so it cannot be found by verifying files one at a time.
    """


@dataclass(frozen=True, slots=True)
class ForkBranch:
    """One side of a fork: where the row is and what it is."""

    path: Path
    line_no: int
    row_id: str
    line_hash: str


@dataclass(frozen=True, slots=True)
class ForkPoint:
    """A predecessor claimed by more than one distinct row."""

    prev_row_hash: str | None
    branches: tuple[ForkBranch, ...]

    @property
    def is_root(self) -> bool:
        """Whether the two sides disagree from the very first line.

        A root fork means these files are not two versions of one history at all; a
        non-root fork means they shared a prefix and diverged, which is the rsync case.
        """
        return self.prev_row_hash is None

    def describe(self) -> str:
        where = "; ".join(
            f"{b.path.name}:{b.line_no} ({b.row_id})" for b in self.branches
        )
        after = "from the first line" if self.is_root else f"after {self.prev_row_hash[:16]}…"
        return f"{len(self.branches)} rows claim one predecessor {after}: {where}"


def find_forks(paths: Sequence[Path]) -> list[ForkPoint]:
    """Fork points across several ledger files, newest common ancestor first.

    ``Ledger.verify_chain`` walks one file and catches a history that was edited, reordered
    or truncated. It cannot catch the failure that happens when a ledger is *copied*: rsync
    makes a second file sharing a prefix, both sides append, and now two rows name the same
    predecessor. Both files verify. ``make gates`` stays green on both machines. Nothing
    reports anything, which is the whole problem --
    ``GAP-LEDGER-NO-STORY-FOR-A-CHAIN-FORKED-ACROSS-TWO-MACHINES``.

    This does not repair anything and must not: the rows keep the hashes they were written
    with, because a ledger whose entire premise is that you do not go back and fix it cannot
    be fixed by going back and fixing it. It makes the fork **visible**, which is the part
    that was missing. Reconciling two real branches is a human decision about which runs
    happened, and it needs to be taken knowing the fork is there.

    A line present identically in both files is the shared prefix, not a fork: branches are
    keyed by the hash of the line's own bytes, so an identical row on both sides counts once.
    """
    claims: dict[str | None, dict[str, ForkBranch]] = {}
    for path in paths:
        prev: str | None = None
        for i, line in enumerate(Ledger(path).raw_lines()):
            line_hash = hashlib.sha256(line).hexdigest()
            try:
                row_id = str(json.loads(line.decode("utf-8")).get("row_id", "?"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                row_id = "<unparseable>"
            # Keyed by the line's own hash: the same row in two files is one branch, not two.
            claims.setdefault(prev, {}).setdefault(
                line_hash, ForkBranch(path=path, line_no=i + 1, row_id=row_id, line_hash=line_hash)
            )
            prev = line_hash

    forks = [
        ForkPoint(prev_row_hash=prev, branches=tuple(branches.values()))
        for prev, branches in claims.items()
        if len(branches) > 1
    ]
    # Root fork last: it is the least informative ("these are unrelated files"), and a real
    # divergence deeper in the chain is the thing a reader needs to see first.
    return sorted(forks, key=lambda f: (f.is_root, f.branches[0].line_no))


def verify_no_fork(paths: Sequence[Path]) -> None:
    """Raise :class:`LedgerForkError` naming every fork point, or return silently."""
    forks = find_forks(paths)
    if not forks:
        return
    raise LedgerForkError(
        f"{len(forks)} fork point(s) across {len(paths)} ledger file(s). "
        + " | ".join(f.describe() for f in forks)
        + ". These rows keep their hashes: a fork is reconciled by deciding which runs "
        "happened, not by rewriting the chain."
    )


def _canonical(obj: Any) -> str:
    """Stable JSON for hashing: sorted keys, no incidental whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class Protocol:
    """The five components whose hash identifies a comparable run.

    Two rows are comparable only if their protocol hashes match. Three rows that
    differ *only* in `seed` are what a promotion needs.
    """

    data_snapshot_hash: str
    tokenizer_hash: str
    backbone_commit: str
    recipe_hash: str
    seed: int

    def __post_init__(self) -> None:
        for name in ("data_snapshot_hash", "tokenizer_hash", "backbone_commit", "recipe_hash"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v.strip():
                raise ValueError(
                    f"Protocol.{name} must be a non-empty string; got {v!r}. "
                    "An unidentified protocol makes every comparison against this row meaningless."
                )
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError(f"Protocol.seed must be int, got {type(self.seed).__name__}")

    def to_json(self) -> dict[str, Any]:
        return {
            "data_snapshot_hash": self.data_snapshot_hash,
            "tokenizer_hash": self.tokenizer_hash,
            "backbone_commit": self.backbone_commit,
            "recipe_hash": self.recipe_hash,
            "seed": self.seed,
        }

    def hash(self) -> str:
        return hashlib.sha256(_canonical(self.to_json()).encode("utf-8")).hexdigest()

    def hash_without_seed(self) -> str:
        """Identifies a seed *family*: the thing three rows must share to promote."""
        body = self.to_json()
        body.pop("seed")
        return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()

    @classmethod
    def for_build(
        cls,
        *,
        commands: Sequence[str],
        toolchain: str,
        seed: int = 0,
    ) -> Self:
        """The protocol of a `build` run: what it actually has, and nothing else.

        A lane that compiles the workspace and runs a test suite has no data
        snapshot, no tokenizer and no backbone. Those three components carry
        :data:`NOT_APPLICABLE`. Inventing a hash for them would put a fabricated
        value in the decision record and make the row look comparable to
        training rows it has nothing to do with.

        What a build run *does* have is a command set and a toolchain, and those
        identify it well enough to be worth hashing: two build rows are
        comparable exactly when they ran the same commands on the same
        toolchain. That hash goes in ``recipe_hash``, which is therefore a real
        value and not a marker.

        ``seed`` exists because the row schema has the field. It does not make
        three build rows a promotable family — :data:`NON_PROMOTING_RUN_KINDS`
        forecloses that regardless.
        """
        commands = tuple(commands)
        if not commands or any(not c.strip() for c in commands):
            raise ValueError(
                "a build protocol needs the commands it ran, each non-empty: they are the only "
                "thing identifying one build row from another."
            )
        if not toolchain.strip():
            raise ValueError("a build protocol needs its toolchain; two toolchains are two runs")
        recipe = _canonical({"commands": list(commands), "toolchain": toolchain})
        return cls(
            data_snapshot_hash=NOT_APPLICABLE,
            tokenizer_hash=NOT_APPLICABLE,
            backbone_commit=NOT_APPLICABLE,
            recipe_hash=hashlib.sha256(recipe.encode("utf-8")).hexdigest(),
            seed=seed,
        )

    def not_applicable_fields(self) -> tuple[str, ...]:
        """Which components carry :data:`NOT_APPLICABLE`, in declaration order."""
        return tuple(
            name
            for name in ("data_snapshot_hash", "tokenizer_hash", "backbone_commit", "recipe_hash")
            if getattr(self, name) == NOT_APPLICABLE
        )


@dataclass(frozen=True, slots=True)
class Environment:
    torch: str
    transformers_sha: str
    device: str
    host: str
    # Tri-states, not bools: on a host with no CUDA the dry run does not execute,
    # and "not checked" must not read the same as "confirmed present".
    fla_present: TriState = field(default_factory=lambda: NotRun(reason="fla dry run not executed"))
    causal_conv1d_present: TriState = field(
        default_factory=lambda: NotRun(reason="causal-conv1d dry run not executed")
    )

    def to_json(self) -> dict[str, Any]:
        return {
            "torch": self.torch,
            "transformers_sha": self.transformers_sha,
            "device": self.device,
            "host": self.host,
            "fla_present": self.fla_present.to_json(),
            "causal_conv1d_present": self.causal_conv1d_present.to_json(),
        }

    @classmethod
    def detect(cls, *, transformers_sha: str | None = None, device: str | None = None) -> Self:
        """The environment a row was produced in.

        ``device`` is the device the run **used**, and a caller that chose one must say so.
        Without it this method reports the best device the *host* offers, which is the same
        answer for every run on that host -- so a run deliberately placed on ``cpu`` for a
        comparison against ``mps`` produced two rows both claiming ``mps``, and the
        comparison was unfalsifiable from the ledger alone. Measured on this host before the
        parameter existed: three ``cpu`` runs and three ``mps`` runs, six rows, all saying
        ``device: "mps"``.

        Auto-detection remains the default because it is right for the caller that never
        chooses -- ``record_build_run`` compiles and runs a test suite, and "what this host
        is" is exactly what its row should carry.

        ``transformers_sha`` is **detected** when the caller does not pass one, for the
        same reason ``torch`` always was. The asymmetry was doing real damage: one of the two
        libraries whose version changes a result was auto-detected and always right, the
        other was a parameter defaulting to ``"unknown"`` and was right only when a caller
        remembered -- and only ``tools/real_tokenizer_pipeline.py`` did. Every ft row from
        ``tools/real_ft_run.py``, which is every training number this project has, says
        ``"unknown"`` while the Mac runs 5.12.1 and the GH200 runs 5.17.0.

        Args:
            transformers_sha: the transformers commit this run used, when the caller knows a
                sha rather than a version. Omitted, the installed version is detected.
            device: the device the run actually used, verbatim. ``None`` auto-detects the
                host's best device.
        """
        try:
            import torch as _torch

            torch_v = _torch.__version__
            if device is not None:
                detected = device
            elif _torch.cuda.is_available():
                detected = f"cuda:{_torch.cuda.device_count()}x{_torch.cuda.get_device_name(0)}"
            elif getattr(_torch.backends, "mps", None) and _torch.backends.mps.is_available():
                detected = "mps"
            else:
                detected = "cpu"
        except ImportError:
            torch_v = "not-installed"
            detected = device if device is not None else "cpu"
        if transformers_sha is None:
            try:
                import transformers as _transformers

                transformers_sha = f"transformers=={_transformers.__version__}"
            except ImportError:
                # Not "unknown": the question was asked and answered. A row that cannot tell
                # "absent" from "nobody looked" is the defect this change exists to fix, and
                # reproducing it one level down would be funny rather than acceptable.
                transformers_sha = "not-installed"
        return cls(
            torch=torch_v,
            transformers_sha=transformers_sha,
            device=detected,
            host=socket.gethostname(),
            fla_present=_probe_fla(),
            causal_conv1d_present=_probe_causal_conv1d(),
        )


def _tool_closure(tool_path: Path) -> dict[str, Path]:
    """The tool, and every module it imports from its own directory, transitively.

    Keyed ``"<dir>/<name>.py"`` so a tool and a package module of the same name cannot
    collide in the mapping.

    Only siblings: an import of ``qd_train`` is already covered by ``package_dir``, and an
    import of a third-party library is not this repository's source. Cycles terminate on
    ``seen`` -- ``tools/`` has none today, and a function that hung on one would be a worse
    failure than the one it is fixing.
    """
    directory = tool_path.resolve().parent
    seen: dict[str, Path] = {}
    queue = [tool_path.resolve()]
    while queue:
        current = queue.pop()
        key = f"{current.parent.name}/{current.name}"
        if key in seen:
            continue
        seen[key] = current
        tree = ast.parse(current.read_text(encoding="utf-8"), filename=str(current))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                # `node.level` non-zero is a relative import, which a tool run as a script
                # cannot have; `node.module` is None for `from . import x`.
                roots = [node.module.split(".")[0]] if node.module and not node.level else []
            elif isinstance(node, ast.Import):
                roots = [alias.name.split(".")[0] for alias in node.names]
            else:
                continue
            for root in roots:
                sibling = directory / f"{root}.py"
                if sibling.is_file():
                    queue.append(sibling.resolve())
    return seen


def what_ran(package_dir: Path, tool_path: Path) -> dict[str, str]:
    """``{source name: sha256}`` for a package's modules plus the tool that invoked them.

    A row's ``code_commit`` is ``"<sha>-dirty"`` for any uncommitted change at all. On the
    GH200 that one bit stood for 6894 insertions across 72 paths, on the rows that carry
    every training number this project has -- and because that box is synced by COPYING
    files into a clone pinned at an old commit, ``-dirty`` is its normal state rather than
    an exception. The suffix is present on every row and distinguishes nothing.

    Both arguments are required and neither has a default. A package with no tool records
    less than what ran, since the tool builds the plan, the supervision and the recipe; a
    default package would quietly answer for the wrong one when a fifth runner appears.

    **What to leave out.** Callers pass ``qd_train`` and not ``qd_data``: a shard header
    already carries ``qd_data``'s fingerprint and :meth:`ShardReader.open` checks it against
    sets on disk. Recording it here too would make a second owner of one answer, free to
    disagree with the first -- and the disagreement would surface as a shard-contract
    failure on a shard set that is fine. This is not an oversight to be tidied up.

    **What the tool drags in with it.** A runner imports from beside itself, and those
    modules decide what the row says. ``real_ft_run.py`` takes ``_letter_floor`` and
    ``_span_floor`` from ``ft_toy_run.py`` -- the floors every FT gate is measured against;
    both real runners take ``n_gpus_for_device`` from ``run_cost.py``, which decides
    ``n_gpus`` and therefore whether rule 4's human-yes gate can fire at all. Hashing the
    invoking file alone left every one of those invisible, which is the defect this function
    exists to close, in the function itself.

    So the closure is COMPUTED, not listed: the tool's imports of siblings in its own
    directory, followed transitively. A hand-kept list is the shape this repository spent
    2026-09-21 finding five times -- a complete enumeration written down once and then not
    maintained. Unrelated tools stay out, because a digest that moved when any tool in the
    tree changed would answer "something changed" so often that it answered nothing.
    """
    sources = dict(code_fingerprint(package_dir))
    for name, path in _tool_closure(tool_path).items():
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(sources.items()))


#: The metric `RunRecorder.__enter__` records :func:`what_ran_state` under. Named once, here
#: beside the writer, so a tool that READS the digest off a row imports the name instead of
#: retyping it -- a tool that spells it out is indistinguishable, to
#: `test_no_tool_still_records_the_digest_by_hand_after_the_work`, from one still recording
#: the digest by hand.
CODE_THAT_RAN: Final[str] = "code_that_ran"


def what_ran_state(package_dir: Path, tool_path: Path) -> Ran:
    """:func:`what_ran` as one recordable fact: a digest to compare, and the names to read.

    The digest is the value, because that is what answers "is this the same code". The
    detail names every source and its first seven hex digits, because "something changed"
    and "``trainer.py`` changed" are different answers and only the second ends an
    investigation.
    """
    sources = what_ran(package_dir, tool_path)
    joined = "\n".join(f"{name}:{digest}" for name, digest in sources.items())
    return Ran(
        passed=True,
        value=hashlib.sha256(joined.encode()).hexdigest(),
        # Both counts, because this IS the population: every module in the package plus the
        # tool, not a sample of them. A sample size without a population reads as full
        # coverage, which is exactly the claim here and so is stated rather than implied.
        n=len(sources),
        n_total=len(sources),
        detail=" ".join(f"{name}={digest[:7]}" for name, digest in sources.items()),
    )


#: Triton releases in this half-open range compute `chunk_bwd_dqkwg` incorrectly on Hopper,
#: and `flash-linear-attention` raises rather than returning wrong gradients. Measured on a
#: GH200 (sm_90) on 2026-09-20 with the pinned `triton==3.6.0`, which `torch==2.10.0+cu128`
#: requires exactly -- so on that box the two pins cannot both be satisfied.
#:
#: **Public, and the only copy.** `stack/verify_fast_path.py` carried an identical constant
#: and an identical `_version_tuple` beside it -- found by `devmap_clones` as an Exact
#: clone. Two copies of one measured fact is how the next measurement updates one of them:
#: if fla fixes this in 3.8 and only one range moves, the gate and the ledger disagree about
#: whether a run used the fast kernel, and nothing would say which was right.
TRITON_HOPPER_BAD_RANGE: Final[tuple[tuple[int, ...], tuple[int, ...]]] = ((3, 4, 0), (3, 7, 1))


def version_tuple(v: str) -> tuple[int, ...]:
    """Leading numeric components of a version string; `()` when there are none."""
    out: list[int] = []
    for part in v.split("+")[0].split("."):
        if not part.isdigit():
            break
        out.append(int(part))
    return tuple(out)


def _probe_fla() -> TriState:
    """Is `flash-linear-attention` importable, and can this device actually use it?

    `passed` answers the field's name -- presence. Usability goes in the detail, because
    present and usable are two quantities and this repository has been bitten by giving two
    quantities one name more than once.
    """
    try:
        import fla
    except ImportError as exc:
        return Ran(
            passed=False,
            detail=(
                f"flash-linear-attention is not importable ({exc.__class__.__name__}: {exc}); "
                "transformers falls back to its reference PyTorch gated-delta-rule, which is "
                "correct and much slower"
            ),
        )
    except Exception as exc:  # an import that raises anything at all is not usable
        return Ran(passed=False, detail=f"importing fla raised {type(exc).__name__}: {exc}")

    version = getattr(fla, "__version__", "unknown")
    try:
        import torch as _torch
        import triton as _triton
    except ImportError:
        return Ran(
            passed=True,
            detail=f"fla {version} importable; torch/triton absent so usability unchecked",
        )

    tv = version_tuple(getattr(_triton, "__version__", ""))
    lo, hi = TRITON_HOPPER_BAD_RANGE
    hopper = False
    if _torch.cuda.is_available():
        hopper = _torch.cuda.get_device_capability(0)[0] == 9
    if hopper and tv and lo <= tv < hi:
        return Ran(
            passed=True,
            detail=(
                f"fla {version} is importable but REFUSES on this device: triton "
                f"{_triton.__version__} on Hopper computes chunk_bwd_dqkwg incorrectly "
                f"(fla raises for triton in [{'.'.join(map(str, lo))}, {'.'.join(map(str, hi))})). "
                "Any run here used the reference PyTorch path, not this kernel."
            ),
        )
    return Ran(passed=True, detail=f"fla {version}, triton {getattr(_triton, '__version__', '?')}")


def _probe_causal_conv1d() -> TriState:
    """Is `causal-conv1d` importable **with** its compiled extension?

    The Python package importing proves nothing: the wheel that matters carries
    `causal_conv1d_cuda`, and without it `stack/README.md`'s "single most fragile step in
    the image" -- the from-source build -- is what produced the installed package.
    """
    try:
        import causal_conv1d
    except ImportError as exc:
        return Ran(passed=False, detail=f"causal-conv1d is not importable: {exc}")
    try:
        import causal_conv1d_cuda  # noqa: F401
    except ImportError as exc:
        return Ran(
            passed=False,
            detail=(
                f"causal_conv1d {getattr(causal_conv1d, '__version__', 'unknown')} imports but "
                f"its compiled extension does not ({exc}); the CUDA kernel is unavailable"
            ),
        )
    return Ran(
        passed=True,
        detail=(
            f"causal_conv1d {getattr(causal_conv1d, '__version__', 'unknown')} with its "
            "compiled causal_conv1d_cuda extension"
        ),
    )


@dataclass(slots=True)
class LedgerRow:
    row_id: str
    written_at: str
    prev_row_hash: str | None
    protocol: Protocol
    run_kind: str
    status: str
    quick: bool
    quick_reason: str | None
    code_commit: str
    env: Environment
    metrics: dict[str, TriState]
    noul_rate: TriState
    controls: dict[str, TriState]
    gates: dict[str, TriState]
    wall_clock_s: float
    cost_usd: float
    notes: str = ""
    #: Where `wall_clock_s` came from: ``"caller"`` if the run measured itself and handed
    #: the number over, ``"recorder"`` if the recorder's own block was the run and timed
    #: it, ``"unrecorded"`` for a row written before this field existed. Unlike
    #: `wall_clock_s`, this one carries a default, because the default is TRUE of such a
    #: row: it says nothing, and says so. Defaulting it to ``"recorder"`` instead would be
    #: an inference about 799 existing rows dressed up as a record of them.
    wall_clock_source: str = "unrecorded"
    #: The settings that produced `protocol.recipe_hash`, stored rather than only hashed.
    #:
    #: The hash makes two runs of different recipes incomparable, which is its job, and it
    #: makes neither of them readable. Every field a runner varies -- `train_subsample`,
    #: `epochs`, `batch_size`, `val_share`, `lr`, `span_weight`, `deterministic` -- went
    #: into the hash's input and was stored nowhere, so a row could not say which arm of a
    #: sweep it was. The concurrent lane recovered a three-point learning curve's labels on
    #: 2026-09-21 by re-hashing four candidate values against seven fields held at the
    #: launch command's values: correct, and it needs the launch command, which means the
    #: row was identified from the log rather than from itself.
    #:
    #: `None` for a row written before this field existed, and read back as `None` rather
    #: than `{}`: a row that says nothing about its recipe is not a row that ran without
    #: settings.
    recipe: Mapping[str, Any] | None = None
    #: The families the data build found with val rows and no train rows, as the producer's
    #: manifest block states it (``Manifest.val_without_train``: ``{"count", "families"}``;
    #: qd-prep's block also carries ``strata``). It lets a population reading that cannot run a
    #: family say the family had nothing to fit a control on, rather than only "absent" (Fable
    #: Q14 P2, GAP-W3B-LEDGER-POPULATION-GATE-READING-DOES-NOT-NAME-VAL-WITHOUT-TRAIN-2026-10-17).
    #: It excludes nothing. ``None`` is "not recorded" -- every row written before this field
    #: existed -- and is not the same claim as an empty block (no such family). Omitted from the
    #: line when ``None``, so every existing line re-serialises byte for byte.
    val_without_train: Mapping[str, Any] | None = None
    #: sha256 of the train manifest *file's bytes* the run's data came from. The protocol's
    #: ``data_snapshot_hash`` is a hash of the manifest's re-derived content, not of the file,
    #: so it cannot say the file a release is built from is the file the run read
    #: (GAP-QD-EXPORT-TRAIN-MANIFEST-BINDING-BLOCKS-RE-EXPORT-OF-EXISTING-MODELS-2026-10-18).
    #: It is deliberately not a ``Protocol`` field: that would change every existing protocol hash.
    #: ``None`` is "not recorded", never a pass; omitted from the line when ``None``.
    train_manifest_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.run_kind not in _RUN_KINDS:
            raise ValueError(f"run_kind {self.run_kind!r} not one of {sorted(_RUN_KINDS)}")
        if self.status not in _STATUSES:
            raise ValueError(f"status {self.status!r} not one of {sorted(_STATUSES)}")
        if self.quick and not (self.quick_reason or "").strip():
            raise ValueError(
                "quick=True requires quick_reason. A run excluded from decisions must say "
                "why it is excluded, or the exclusion looks arbitrary and gets argued away."
            )
        if not self.quick and self.quick_reason:
            raise ValueError("quick_reason set on a run not marked quick: state one or neither")
        if self.wall_clock_source not in _WALL_CLOCK_SOURCES:
            raise ValueError(
                f"wall_clock_source {self.wall_clock_source!r} not one of "
                f"{sorted(_WALL_CLOCK_SOURCES)}"
            )
        if not math.isfinite(self.wall_clock_s) or not math.isfinite(self.cost_usd):
            # `nan < 0` is False, so the comparison below waves NaN through. A duration
            # that is not a number is not a measurement, and a NaN here propagates into
            # every mean anyone computes over the ledger.
            raise ValueError("wall_clock_s and cost_usd are measured, finite quantities")
        if self.wall_clock_s < 0 or self.cost_usd < 0:
            raise ValueError("wall_clock_s and cost_usd are measured, non-negative quantities")
        self._validate_recipe(self.recipe)
        self._validate_val_without_train(self.val_without_train)
        self._validate_train_manifest_sha256(self.train_manifest_sha256)
        self._check_build_marker()

    def check_optimizer_label(self) -> None:
        """Rust's ``check_optimizer_label``, run by the two doors every row passes:
        :meth:`Ledger.append` before the write and :meth:`from_json` after the read (so ``rows()``
        and ``verify_chain()`` refuse a line a raw writer put there). It is not a constructor
        check, so a row object can still be built and inspected.

        ``recipe.optimizer_recipe``, when the recipe states one, is exactly one of
        :data:`OPTIMIZER_RECIPE_LABELS`. A ``completed`` row labelled ``lora`` carries its
        evidence: every digest metric a passed ``ran`` record holding a lowercase hex sha256,
        ``corpus.plan_seed`` an unsigned integer, a ``lora.param_groups`` summary and
        ``train_manifest_sha256``. A ``started`` marker, and a ``failed`` or ``killed``
        row, say a run did not finish: they are no LoRA result and stay writable."""
        if self.recipe is None or "optimizer_recipe" not in self.recipe:
            return
        label = self.recipe["optimizer_recipe"]
        if not isinstance(label, str) or label not in OPTIMIZER_RECIPE_LABELS:
            raise ValueError(
                f"recipe.optimizer_recipe {label!r} is not one of "
                f"{sorted(OPTIMIZER_RECIPE_LABELS)}"
            )
        if label != LORA_LABEL or self.status != "completed":
            return

        def ran_value(name: str) -> Any:
            m = self.metrics.get(name)
            if m is None:
                raise ValueError(
                    f"a completed row labelled 'lora' lacks metric {name}: only a lora row "
                    "writer builds one"
                )
            if not isinstance(m, Ran) or m.passed is not True:
                raise ValueError(
                    f"a completed row labelled 'lora' has metric {name} that is not a passed "
                    f"'ran' record ({type(m).__name__}): that is not evidence"
                )
            return m.value

        def hex_ok(name: str) -> None:
            v = ran_value(name)
            if not isinstance(v, str) or _HEX64.fullmatch(v) is None:
                raise ValueError(f"metric {name} of a lora row is not a lowercase hex sha256")

        for name in _LORA_RUST_DIGESTS:
            hex_ok(name)
        seed = ran_value("corpus.plan_seed")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("metric corpus.plan_seed of a lora row is not an unsigned integer")
        groups = ran_value("lora.param_groups")
        if not isinstance(groups, str) or not self._param_groups_ok(groups):
            raise ValueError(
                "metric lora.param_groups of a lora row is not a `name xN at lr_scale S` summary"
            )
        if self.train_manifest_sha256 is None:
            raise ValueError(
                "a completed row labelled 'lora' records no train_manifest_sha256: the "
                "release export refuses it"
            )

    def check_span_refit_span_null(self) -> None:
        """A completed span-refit row recorded under a scorer that emits the span null carries it.

        Run by the same two doors as :meth:`check_optimizer_label`. ``recipe.tag`` starting
        ``span-refit-`` and ``recipe.script_sha256["span_refit_score.py"]`` in
        :data:`SPAN_REFIT_SPAN_NULL_SCORER_SHAS` make the row one that was scored by the
        amendment-2 scorer; it must then hold ``val_span_start_top1_over_chance``,
        ``val_span_end_top1_over_chance`` and ``val_span_pointing_added_line_chance`` as ``ran``
        records over one pointing-row count. The one exception is arm (a)'s row after its
        validity gate failed, which records no span reading at all (every arm is void). A row
        under another scorer sha is not checked: it predates the null.
        """
        recipe = self.recipe
        if recipe is None or self.status != "completed":
            return
        tag = recipe.get("tag")
        scripts = recipe.get("script_sha256")
        if isinstance(tag, str) and _span_refit_tag_spelling_escapes(tag):
            raise ValueError(
                f"recipe.tag {tag!r} is a non-canonical spelling of a span-refit tag "
                "(span-refit-a .. span-refit-e exactly): refused so that it cannot escape the "
                "span-null scorer check"
            )
        pinned = scripts.get("span_refit_score.py") if isinstance(scripts, Mapping) else None
        if (
            isinstance(pinned, str)
            and pinned not in SPAN_REFIT_SPAN_NULL_SCORER_SHAS
            and _ascii_lower(pinned.strip(_ASCII_WS)) in SPAN_REFIT_SPAN_NULL_SCORER_SHAS
        ):
            raise ValueError(
                f"script_sha256['span_refit_score.py'] {pinned!r} differs from the span-null "
                "scorer sha only in case or whitespace: refused as non-canonical"
            )
        if pinned not in SPAN_REFIT_SPAN_NULL_SCORER_SHAS:
            return
        if not (isinstance(tag, str) and _SPAN_REFIT_TAG.fullmatch(tag)):
            raise ValueError(
                f"recipe.tag {tag!r} is not span-refit-a .. span-refit-e but the recipe pins the "
                "span-null scorer: a row scored by it carries its tag, and is refused otherwise "
                "so that it cannot escape the span-null scorer check"
            )
        gate = self.gates.get(SPAN_REFIT_VALIDITY_GATE)
        if tag == SPAN_REFIT_ARM_A_TAG and isinstance(gate, Ran) and gate.passed is False:
            return
        states = [self.metrics.get(n) for n in SPAN_REFIT_METRIC_NAMES]
        if all(isinstance(s, NotRun) for s in states):
            return  # nothing was measured (no pointing row): span_beats_null reads not_run
        totals: set[int] = set()
        for name, m in zip(SPAN_REFIT_METRIC_NAMES, states, strict=True):
            if not isinstance(m, Ran):
                raise ValueError(
                    f"a completed {tag} row recorded under a span-null scorer lacks {name} as a "
                    "'ran' metric: the scorer emits it (amendment 2), so a row without it was "
                    "not produced by that scorer"
                )
            total, hits, rate = m.n_total, m.n, m.value
            if not (
                _is_count(total, minimum=1)
                and _is_count(hits, minimum=0)
                and hits <= total
                and isinstance(rate, int | float)
                and not isinstance(rate, bool)
                and math.isfinite(rate)
                and 0.0 <= rate <= 1.0
            ):
                raise ValueError(
                    f"a completed {tag} row's {name} is not a ran reading over at least one "
                    f"pointing row (n={hits!r}, n_total={total!r}, value={rate!r}): the span-null "
                    "scorer states whole counts and a rate in [0, 1]"
                )
            totals.add(total)
        if len(totals) != 1:
            raise ValueError(
                f"a completed {tag} row's span top-1 and null do not state one pointing-row "
                f"count (n_total {sorted(totals)})"
            )

    @staticmethod
    def _param_groups_ok(summary: str) -> bool:
        for part in summary.split(", "):
            m = _PARAM_GROUP.fullmatch(part)
            if m is None:
                return False
            try:
                scale = float(m["scale"])
            except ValueError:
                return False
            if not math.isfinite(scale) or scale < 0:
                return False
        return True

    @staticmethod
    def _validate_val_without_train(block: Mapping[str, Any] | None) -> None:
        """A recorded block is a string-keyed mapping that survives the trip to JSON.

        The block's inner shape belongs to its producer (Python's manifest writes ``count`` and
        ``families``, qd-prep's adds ``strata``), so this checks only what the ledger itself
        needs: a mapping, ``families`` a mapping when present, and serialisable. ``None`` says
        "not recorded"."""
        if block is None:
            return
        if not isinstance(block, Mapping):
            raise ValueError(
                f"val_without_train={block!r} is not a mapping; pass None to say it is not recorded"
            )
        bad_keys = sorted(repr(k) for k in block if not isinstance(k, str))
        if bad_keys:
            raise ValueError(f"val_without_train keys must be strings; got {bad_keys}")
        if "families" in block and not isinstance(block["families"], Mapping):
            raise ValueError(
                f"val_without_train.families={block['families']!r} is not a mapping of family "
                "to its val row count"
            )
        try:
            _canonical(dict(block))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"val_without_train is not JSON-serialisable ({exc})") from exc

    @staticmethod
    def _validate_train_manifest_sha256(digest: str | None) -> None:
        if digest is None:
            return
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError(
                f"train_manifest_sha256={digest!r} is not a lowercase hex sha256; pass None to "
                "say the manifest file was not hashed"
            )

    def families_without_train(self) -> frozenset[str]:
        """The families this row's recorded block names as val-without-train. Empty when the
        row records none, which does not tell "no such family" from "not recorded": read
        ``val_without_train is None`` for that."""
        fams = (self.val_without_train or {}).get("families")
        return frozenset(fams) if isinstance(fams, Mapping) else frozenset()

    @staticmethod
    def _validate_recipe(recipe: Mapping[str, Any] | None) -> None:
        """A recorded recipe has to be one, and has to survive the trip to JSON.

        A static method with one owner because `RunRecorder.__init__` asks the same
        question hours earlier than the row does, and asking it there is the point: a
        recipe that cannot be serialised would otherwise be discovered at `json.dumps`
        time, after the run, with the row as the casualty -- the failure mode `cost` and
        `wall_clock_s` are both validated at construction to avoid.

        An empty one is refused for a different reason. `{}` recorded as *the recipe* says
        the run had no settings, which is never true of a run that has a `recipe_hash`;
        `None` is how a row says it does not record them.
        """
        if recipe is None:
            return
        if not isinstance(recipe, Mapping) or not recipe:
            raise ValueError(
                f"recipe={recipe!r} is not a non-empty mapping. A row whose recipe is "
                "empty claims the run had no settings, and a run with a recipe_hash always "
                "had some; pass None to say this row does not record them"
            )
        bad_keys = sorted(repr(k) for k in recipe if not isinstance(k, str))
        if bad_keys:
            raise ValueError(
                f"recipe keys must be strings; got {bad_keys}. JSON has no other kind, so "
                "a non-string key would be silently rewritten on the way into the row"
            )
        try:
            _canonical(dict(recipe))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"recipe is not JSON-serialisable ({exc}). It is written into the row, so "
                "a value that cannot be serialised loses the row, not just the recipe"
            ) from exc

    def _check_build_marker(self) -> None:
        """`NOT_APPLICABLE` belongs to `build` rows, and to all of them.

        Checked in both directions on purpose. A training row carrying the
        marker has a protocol that identifies nothing, so every comparison
        against it is unfalsifiable. A build row *not* carrying it claims a data
        snapshot, a tokenizer and a backbone it never had, which makes it look
        comparable to training rows it has nothing to do with. Either way the
        row is a decision record that says something untrue, which the schema
        can refuse rather than leave to a reader to notice.
        """
        marked = set(self.protocol.not_applicable_fields())
        if self.run_kind == "build":
            missing = [f for f in _BUILD_NOT_APPLICABLE_FIELDS if f not in marked]
            if missing:
                raise ValueError(
                    f"run_kind 'build' must carry {NOT_APPLICABLE!r} in {missing}: a build run has "
                    "no data snapshot, tokenizer or backbone, and a row that names one is "
                    "claiming to be comparable to training rows it has nothing to do with."
                )
        elif marked:
            raise ValueError(
                f"run_kind {self.run_kind!r} carries the build marker {NOT_APPLICABLE!r} in "
                f"{sorted(marked)}. Only a 'build' row may: a training row with an unidentified "
                "protocol component makes every comparison against it meaningless."
            )

    @property
    def protocol_hash(self) -> str:
        return self.protocol.hash()

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "row_id": self.row_id,
            "written_at": self.written_at,
            "prev_row_hash": self.prev_row_hash,
            "protocol_hash": self.protocol_hash,
            "protocol": self.protocol.to_json(),
            "run_kind": self.run_kind,
            "status": self.status,
            "quick": self.quick,
            "quick_reason": self.quick_reason,
            "code_commit": self.code_commit,
            "env": self.env.to_json(),
            "metrics": {k: v.to_json() for k, v in sorted(self.metrics.items())},
            "noul_rate": self.noul_rate.to_json(),
            "controls": {k: v.to_json() for k, v in sorted(self.controls.items())},
            "gates": {k: v.to_json() for k, v in sorted(self.gates.items())},
            "wall_clock_s": self.wall_clock_s,
            "wall_clock_source": self.wall_clock_source,
            "cost_usd": self.cost_usd,
            "notes": self.notes,
            "recipe": dict(self.recipe) if self.recipe is not None else None,
        }
        # Optional keys are written only when recorded, so a row that records neither is the
        # line it always was (and its successor's `prev_row_hash` is unchanged).
        if self.val_without_train is not None:
            out["val_without_train"] = dict(self.val_without_train)
        if self.train_manifest_sha256 is not None:
            out["train_manifest_sha256"] = self.train_manifest_sha256
        return out

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> Self:
        proto = Protocol(**raw["protocol"])
        stated = raw.get("protocol_hash")
        if stated is not None and stated != proto.hash():
            raise LedgerChainError(
                f"row {raw.get('row_id')}: stated protocol_hash {stated} does not match "
                f"the hash of the stated protocol components {proto.hash()}. "
                "The row was edited."
            )
        env_raw = dict(raw["env"])
        env = Environment(
            torch=env_raw["torch"],
            transformers_sha=env_raw["transformers_sha"],
            device=env_raw["device"],
            host=env_raw["host"],
            fla_present=parse_tristate(env_raw["fla_present"], field="env.fla_present"),
            causal_conv1d_present=parse_tristate(
                env_raw["causal_conv1d_present"], field="env.causal_conv1d_present"
            ),
        )
        row = cls(
            row_id=raw["row_id"],
            written_at=raw["written_at"],
            prev_row_hash=raw["prev_row_hash"],
            protocol=proto,
            run_kind=raw["run_kind"],
            status=raw["status"],
            quick=raw["quick"],
            quick_reason=raw.get("quick_reason"),
            code_commit=raw["code_commit"],
            env=env,
            metrics={k: parse_tristate(v, field=f"metrics.{k}") for k, v in raw["metrics"].items()},
            noul_rate=parse_tristate(raw["noul_rate"], field="noul_rate"),
            controls={
                k: parse_tristate(v, field=f"controls.{k}") for k, v in raw["controls"].items()
            },
            gates={k: parse_tristate(v, field=f"gates.{k}") for k, v in raw["gates"].items()},
            wall_clock_s=raw["wall_clock_s"],
            # `.get` rather than `[...]`: rows written before this field existed are valid
            # rows, and they read back as "unrecorded" rather than being assigned a source
            # nobody wrote down.
            wall_clock_source=raw.get("wall_clock_source", "unrecorded"),
            cost_usd=raw["cost_usd"],
            notes=raw.get("notes", ""),
            # Absent and null both mean the same thing and both read back as None: this row
            # does not record its recipe. Every row written before 2026-09-21 is in that
            # position, and none of them should read as having run with no settings.
            recipe=raw.get("recipe"),
            # Absent and null both read back as None ("not recorded").
            val_without_train=raw.get("val_without_train"),
            train_manifest_sha256=raw.get("train_manifest_sha256"),
        )
        row.check_optimizer_label()
        row.check_span_refit_span_null()
        return row


@dataclass(frozen=True, slots=True)
class PromotionVerdict:
    """Why a set of rows may or may not promote a decision. Refusals are itemized."""

    promoted: bool
    reasons: tuple[str, ...]
    rows: tuple[str, ...]
    #: The val population the gates were judged on, as the human decisions record states it
    #: (``docs/promotion-decisions.json``) -- read, never inferred. ``None`` only when the
    #: record could not be read, and then the verdict refuses saying so.
    promotion_population: PromotionPopulation | None = None
    #: ``"seeds"``: three rows differing only in seed. ``"avg"``: one average's eval row and
    #: the seeds it averaged (:meth:`Ledger.promotion_verdict_avg`).
    kind: str = "seeds"
    #: Every gate or control the decided record moved off the row's own state, with both
    #: readings, and every control the record retired. Empty while the record is all open.
    readings: tuple[str, ...] = ()

    def __str__(self) -> str:
        head = "PROMOTE" if self.promoted else "REFUSED"
        if self.kind != "seeds":
            head = f"{head} [{self.kind}]"
        population = (
            "  promotion_population: "
            + (self.promotion_population.describe() if self.promotion_population is not None
               else "UNKNOWN: the promotion decisions record could not be read")
        )
        body = "\n".join(f"  - {r}" for r in self.reasons)
        read = "\n".join(f"  * {r}" for r in self.readings)
        return (f"{head} ({len(self.rows)} row(s))\n{population}"
                + (f"\n{body}" if body else "")
                + (f"\n  read under the decisions record:\n{read}" if read else ""))


def _repo_relative(top: str, path: Path) -> str | None:
    """``path`` relative to the work tree ``top`` (``/``-separated), or ``None`` outside it.
    The file need not exist yet: its parent is resolved, so a symlinked temp dir still matches."""
    resolved = path.parent.resolve() / path.name
    try:
        return resolved.relative_to(Path(top).resolve()).as_posix()
    except ValueError:
        return None


def _dirty_paths(porcelain_z: str) -> list[str]:
    """Every path ``git status --porcelain=v1 -z`` names; a rename or copy names both ends."""
    out: list[str] = []
    fields = porcelain_z.split("\0")
    i = 0
    while i < len(fields):
        entry = fields[i]
        i += 1
        if len(entry) < 4:
            continue
        out.append(entry[3:])
        if entry[0] in "RC" and i < len(fields):
            out.append(fields[i])
            i += 1
    return out


def _git_commit(repo: Path, *, writing: Path | None = None) -> str:
    """HEAD, with a -dirty suffix when the tree is not clean.

    A number produced from an uncommitted tree cannot be reproduced from the
    commit it claims, so the row says so rather than implying reproducibility.

    ``writing`` is the ledger file the row is about to be appended to. That one path is not
    counted: a recorder's own ``started`` row creates or extends it, so without this every
    ``completed`` row in a repo ledger read ``-dirty`` from its own output
    (GAP-V5-BUILD-ROW-DIRTY-FROM-UNTRACKED-LEDGER-2026-10-03). Any other change, tracked or
    untracked, still marks the row. Mirrored by Rust ``qd_train::ledger::git_commit``.
    """
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        own = None
        if writing is not None:
            top = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
                capture_output=True, text=True, timeout=10, check=True,
            ).stdout.strip()
            own = _repo_relative(top, Path(writing))
        dirty = [p for p in _dirty_paths(status) if p != own]
        return f"{head}-dirty" if dirty else head
    except (subprocess.SubprocessError, OSError) as exc:
        return f"unknown({type(exc).__name__})"


class Ledger:
    """Append-only JSONL, with a hash chain over the exact bytes of each line."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # -- reading ---------------------------------------------------------

    def raw_lines(self) -> list[bytes]:
        if not self.path.exists():
            return []
        data = self.path.read_bytes()
        if not data:
            return []
        return [ln for ln in data.split(b"\n") if ln.strip()]

    def rows(self, *, include_started: bool = False) -> list[LedgerRow]:
        """The ledger's rows, one per run result.

        A ``started`` row is a run's lifecycle marker, not a result: it is what lets a SIGKILLed
        run be found (:func:`reconcile_orphan_started_rows`), and a reader counting runs, rows
        per seed or completed rows wants the rows that say how runs ended. They are left out
        unless ``include_started`` asks for them; the writers and the lifecycle and promotion
        readers do ask, so an orphan is never invisible to the code that must refuse on it.
        """
        parsed = [LedgerRow.from_json(json.loads(ln.decode("utf-8"))) for ln in self.raw_lines()]
        return parsed if include_started else [r for r in parsed if r.status != "started"]

    def last_line_hash(self) -> str | None:
        lines = self.raw_lines()
        return hashlib.sha256(lines[-1]).hexdigest() if lines else None

    def verify_chain(self) -> None:
        """Raise ``LedgerChainError`` naming the first break, or return silently."""
        prev_hash: str | None = None
        for i, line in enumerate(self.raw_lines()):
            try:
                obj = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise LedgerChainError(f"line {i + 1}: not valid JSON: {exc}") from exc
            stated = obj.get("prev_row_hash")
            if stated != prev_hash:
                raise LedgerChainError(
                    f"line {i + 1} (row {obj.get('row_id')}): prev_row_hash is {stated!r} but the "
                    f"previous line hashes to {prev_hash!r}. "
                    "History was edited, reordered, or truncated."
                )
            LedgerRow.from_json(obj)  # re-validates the protocol hash and every tri-state
            prev_hash = hashlib.sha256(line).hexdigest()

    # -- writing ---------------------------------------------------------

    def _take_write_lock(self, fd: int, timeout_s: float) -> None:
        """Block until this process owns the append, or refuse.

        O_APPEND makes each ``write`` atomic, so two writers cannot tear a line.
        It says nothing about the *chain*: ``prev_row_hash`` is read before the
        write, and a second writer that reads the same last line produces two
        rows claiming one predecessor. ``verify_chain`` then refuses the file
        from that point on, for good, on a log whose entire premise is that you
        do not go back and fix it. Measured on this repo before the lock:
        6 processes x 5 rows produced `line 2 (row w2-0): prev_row_hash is None
        but the previous line hashes to efbdd1ff...`
        (``test_concurrent_appends_do_not_break_the_chain``).

        The lock is advisory and process-wide via ``flock``; it binds writers
        that go through this method and nothing else. A hand-edited file is
        still caught, but by the chain, not by the lock.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise LedgerChainError(
                        f"could not take the write lock on {self.path} within {timeout_s:g}s; "
                        "another writer holds it. Refusing to append rather than racing it: "
                        "two writers that read the same last row produce a chain that never "
                        "verifies again."
                    ) from None
                time.sleep(0.005)

    def append(self, row: LedgerRow, *, lock_timeout_s: float = 60.0) -> LedgerRow:
        if lock_timeout_s <= 0:
            raise ValueError(f"lock_timeout_s must be positive, got {lock_timeout_s!r}")
        row.check_optimizer_label()
        row.check_span_refit_span_null()
        # O_APPEND so concurrent writers cannot interleave a partial line, and
        # fsync so a row survives the crash that a killed run is recording. The
        # flock covers read-predecessor-then-write, which O_APPEND does not.
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            self._take_write_lock(fd, lock_timeout_s)
            if any(r.row_id == row.row_id for r in self.rows(include_started=True)):
                raise ValueError(f"row_id {row.row_id} already present: the ledger is append-only")
            row.prev_row_hash = self.last_line_hash()
            line = _canonical(row.to_json()).encode("utf-8")
            os.write(fd, line + b"\n")
            os.fsync(fd)
        finally:
            # If the lock was never taken, unlocking fails harmlessly; closing
            # the descriptor releases it either way.
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        return row

    # -- promotion -------------------------------------------------------

    def promotion_verdict(
        self, seed_family: str, *, decisions_path: Path | None = None,
        byte_identity_path: Path | None = None,
    ) -> PromotionVerdict:
        """May the rows sharing this seed family promote a decision?

        Every condition in docs/ledger-schema.md, each refusal itemized.
        Condition 4 is the one that matters most: a `not_run` gate BLOCKS promotion.
        It does not pass it, and it does not quietly drop out of the conjunction.

        Condition 7 is coverage. A gate or control that states `n`/`n_total` and saw
        fewer than all eligible items refuses, rather than promoting on a capped
        sample. Unstated coverage (`n is None`) is not treated as partial.

        The verdict carries ``promotion_population`` as the human decisions record states it
        (``docs/promotion-decisions.json``, or ``decisions_path``). A record that cannot be
        read refuses: a verdict that cannot say which population it judged does not promote.
        """
        decisions, population, record_refusal = _read_decisions(decisions_path)
        all_rows = self.rows(include_started=True)
        # A started row some terminal row names is that run's beginning, not a second run: it
        # drops out. One nothing names stays, and refuses (`_row_refusals`: not 'completed'),
        # because a run that began and has no recorded end is exactly what must not promote.
        ended = terminated_started_ids(all_rows)
        candidates = [
            r for r in all_rows
            if r.protocol.hash_without_seed() == seed_family and r.row_id not in ended
        ]
        ids = tuple(r.row_id for r in candidates)
        reasons: list[str] = []

        if not candidates:
            return PromotionVerdict(
                False, (f"no rows for seed family {seed_family}", *record_refusal), (),
                population,
            )

        for r in candidates:
            reasons.extend(_row_refusals(r))
        reasons.extend(_base_pool_refusals(candidates))
        reasons.extend(
            _shard_not_covered_refusals(candidates, byte_identity_path=byte_identity_path)
        )

        units, join_refusals = _promotion_units(candidates)
        reasons.extend(join_refusals)

        seeds = {r.protocol.seed for r in candidates}
        if len(seeds) < PROMOTION_MIN_SEEDS:
            reasons.append(
                f"{len(seeds)} distinct seed(s) {sorted(seeds)}; promotion needs three rows "
                "differing only in seed"
            )

        unit_reasons, readings = _unit_refusals(units, decisions, across_seeds=True)
        reasons.extend(unit_reasons)
        ruling_reasons, ruling_readings = _ruling_refusals(
            candidates, [r for r in all_rows if r.protocol.hash_without_seed() == seed_family],
            units, decisions,
        )
        reasons.extend(ruling_reasons)
        readings = (*readings, *ruling_readings)
        reasons.extend(record_refusal)

        if reasons:
            return PromotionVerdict(False, tuple(reasons), ids, population, readings=readings)
        return PromotionVerdict(
            True,
            (
                f"{len(candidates)} completed rows, seeds {sorted(seeds)}, "
                "every gate and control ran and passed at complete coverage "
                f"(weakest stated: {_weakest_coverage(candidates)})",
            ),
            ids,
            population,
            readings=readings,
        )

    def promotion_verdict_avg(
        self, avg_row_id: str, *, input_ledgers: Sequence[Ledger] = (),
        decisions_path: Path | None = None, byte_identity_path: Path | None = None,
    ) -> PromotionVerdict:
        """May this AVERAGE of seeds' weights promote a decision? The ``avg`` kind.

        An average is one eval row (``real_ft_run.py --score-checkpoint AVG.safetensors``,
        recipe ``averaged``), not three rows differing in seed, so condition 3 is replaced --
        never dropped -- by checks on what it averaged:

        * its OWN full gate row: every required gate and control on the average's eval row,
          joined with the supplements naming it, ran and passed at complete coverage, under
          the same rules as one seed's unit (:func:`_unit_refusals`);
        * its inputs, the ft rows ``recipe.averaged.ft_row_ids`` names, read from this ledger
          and ``input_ledgers``: each completed, non-quick, and ended by ``steps_exhausted``
          (a full schedule); all of one ``recipe_hash``, ``data_snapshot_hash``,
          ``tokenizer_hash`` and ``backbone_commit``, the average's own snapshot among them;
          at least :data:`PROMOTION_MIN_SEEDS` distinct seeds, the ones the recipe names.

        Then the human: every question the decisions record still holds ``open`` refuses, and
        so does a recorded "no" on ``average_may_promote``. Whether an average can stand in
        for its seeds is the human's (rule 2), so no state of the ledger alone promotes one.
        """
        decisions, population, record_refusal = _read_decisions(decisions_path)
        rows = self.rows()
        found = [r for r in rows if r.row_id == avg_row_id]
        if len(found) != 1:
            return PromotionVerdict(
                False,
                (f"{len(found)} rows in {self.path} have id {avg_row_id!r}, not 1",
                 *record_refusal),
                (), population, "avg",
            )
        avg = found[0]
        averaged = (avg.recipe or {}).get(AVERAGED_RECIPE_KEY)
        if avg.run_kind != "eval" or not isinstance(averaged, Mapping):
            what = (f"is run_kind {avg.run_kind!r}, not 'eval'" if avg.run_kind != "eval"
                    else f"recipe carries no {AVERAGED_RECIPE_KEY!r} block")
            return PromotionVerdict(
                False,
                (f"{avg.row_id}: {what}; only an eval row real_ft_run.py --score-checkpoint "
                 "wrote for an average is an avg candidate", *record_refusal),
                (avg.row_id,), population, "avg",
            )
        ft_row_ids = averaged.get("ft_row_ids")
        named_seeds = averaged.get("seeds")
        if not (isinstance(ft_row_ids, list) and ft_row_ids
                and all(isinstance(x, str) and x for x in ft_row_ids)
                and isinstance(named_seeds, list)
                and all(isinstance(s, int) for s in named_seeds)):
            return PromotionVerdict(
                False,
                (f"{avg.row_id}: recipe.{AVERAGED_RECIPE_KEY} does not list its ft_row_ids and "
                 "seeds; an average whose inputs cannot be named cannot be shown clean",
                 *record_refusal),
                (avg.row_id,), population, "avg",
            )

        reasons: list[str] = list(_row_refusals(avg))
        pool: dict[str, LedgerRow] = {}
        for led in (self, *input_ledgers):
            for r in led.rows(include_started=True):
                pool.setdefault(r.row_id, r)
        read_from = ", ".join(str(led.path) for led in (self, *input_ledgers))
        inputs: list[LedgerRow] = []
        for row_id in ft_row_ids:
            r = pool.get(row_id)
            if r is None:
                reasons.append(
                    f"input ft row {row_id} is in none of the ledgers read ({read_from}); an "
                    "input that cannot be read cannot be shown to be a clean seed"
                )
                continue
            inputs.append(r)
            reasons.extend(_input_refusals(r))
        reasons.extend(
            _shard_not_covered_refusals([avg, *inputs], byte_identity_path=byte_identity_path)
        )
        if inputs:
            for name in ("recipe_hash", "data_snapshot_hash", "tokenizer_hash",
                         "backbone_commit"):
                values = {getattr(r.protocol, name) for r in inputs}
                if len(values) != 1:
                    reasons.append(
                        f"the inputs span {len(values)} {name} values; an average promotes "
                        "only over seeds of one recipe and one data snapshot"
                    )
                elif name != "recipe_hash" and getattr(avg.protocol, name) not in values:
                    reasons.append(
                        f"{avg.row_id}: {name} {getattr(avg.protocol, name)} is not its "
                        f"inputs' {next(iter(values))}; the average was scored on other data "
                        "than its seeds trained on"
                    )
            seeds = sorted({r.protocol.seed for r in inputs})
            if len(seeds) != len(inputs):
                reasons.append(
                    f"{len(inputs)} inputs hold only {len(seeds)} distinct seed(s) {seeds}; "
                    "one seed averaged twice is not two seeds"
                )
            if len(seeds) < PROMOTION_MIN_SEEDS:
                reasons.append(
                    f"{len(seeds)} distinct seed(s) {seeds} among the inputs; an average "
                    f"promotes only over at least {PROMOTION_MIN_SEEDS}"
                )
            if len(inputs) == len(ft_row_ids) and sorted(named_seeds) != seeds:
                reasons.append(
                    f"{avg.row_id}: recipe.{AVERAGED_RECIPE_KEY} names seeds "
                    f"{sorted(named_seeds)}; its inputs are seeds {seeds}"
                )

        supplements = [
            r for r in rows if (r.recipe or {}).get(SUPPLEMENT_KEY) == avg.row_id
        ]
        for s in supplements:
            reasons.extend(_row_refusals(s))
        units, join_refusals = _promotion_units([avg, *supplements])
        reasons.extend(join_refusals)
        unit_reasons, readings = _unit_refusals(units, decisions)
        reasons.extend(unit_reasons)
        family = [avg, *supplements, *inputs]
        started = [pool[str(v)] for r in family
                   if (v := _metric_value(r, LIFECYCLE_STARTED_ROW)) is not None
                   and str(v) in pool]
        ruling_reasons, ruling_readings = _ruling_refusals(
            family, [*family, *started], units, decisions)
        reasons.extend(ruling_reasons)
        readings = (*readings, *ruling_readings)

        reasons.extend(record_refusal)
        verdict_on_averages = ""
        if decisions is not None:
            for d in decisions.open():
                reasons.append(
                    f"open human decision {d.describe()} -- recorded in {decisions.path}; "
                    "until a human decides it, no average promotes"
                )
            ruling = decisions.decisions["average_may_promote"]
            if ruling.status == "decided" and ruling.value is False:
                reasons.append(
                    "the human decided that an average may not be the promoted artifact "
                    f"(average_may_promote, {ruling.gap}, ref: {ruling.decision_ref})"
                )
            verdict_on_averages = f"average_may_promote decided yes ({ruling.decision_ref})"

        ids = (avg.row_id, *(s.row_id for s in supplements), *(r.row_id for r in inputs))
        if reasons:
            return PromotionVerdict(False, tuple(reasons), ids, population, "avg",
                                    readings=readings)
        return PromotionVerdict(
            True,
            (
                f"{avg.row_id}: an average of seeds {sorted(named_seeds)} (ft rows "
                f"{', '.join(ft_row_ids)}), each completed, non-quick and run to its full "
                "schedule on one recipe and data snapshot; every gate and control on the "
                "average's own row ran and passed at complete coverage (weakest stated: "
                f"{_weakest_coverage([avg, *supplements])}); every human decision is recorded "
                f"and {verdict_on_averages}",
            ),
            ids,
            population,
            "avg",
            readings=readings,
        )


#: Rule 8's seed count: promotion reads at least this many seeds, as three rows differing only
#: in seed or as the inputs of one average.
PROMOTION_MIN_SEEDS: Final[int] = 3
#: The shuffled_label_seeds value (as a prefix) the verdict applies, on the seed-family verdict:
#: at least :data:`PROMOTION_MIN_SEEDS` distinct seeds carry a shuffled_label control that ran
#: and passed at complete coverage, and a control that ran and failed on any seed still blocks.
SHUFFLED_LABEL_ON_MIN_SEEDS: Final[str] = f"{PROMOTION_MIN_SEEDS}:"
#: The recipe key an averaged eval row carries (real_ft_run.py ``SCORED_CHECKPOINT_KEYS``):
#: its seeds, ft rows, manifest sha256 and source.
AVERAGED_RECIPE_KEY: Final[str] = "averaged"


def _read_decisions(
    path: Path | None,
) -> tuple[PromotionDecisions | None, PromotionPopulation | None, tuple[str, ...]]:
    """The decisions record, its population, and the refusal when it cannot be read."""
    try:
        decisions = load_promotion_decisions(path)
    except DecisionsRecordError as exc:
        return None, None, (
            f"the promotion decisions record could not be read ({exc}); a verdict that cannot "
            "say which population it judged does not promote",
        )
    return decisions, decisions.population, ()


#: The metric a row carries when the shard set it trained on was read with a ``not_covered``
#: verdict (``shard_code_not_covered``, qd_train.artifacts): the comma-joined modules the set's
#: fingerprint rule did not cover. Written by ``tools/real_ft_run.py``'s ``_recorder``.
SHARD_NOT_COVERED_METRIC: Final[str] = "shard.code_not_covered"
#: The same verdict for the val shard set, which promotion decisions are made on. One metric per
#: split, each judged against its own set's ``shard_hash`` (``recipe.shard_hash`` for train,
#: ``recipe.val_shard_hash`` for val).
VAL_SHARD_NOT_COVERED_METRIC: Final[str] = "shard.val_code_not_covered"
#: The val set's ``shard_hash`` as a row metric, for rows whose recipe does not name it (an ft
#: row's recipe carries ``shard_hash`` only, and adding a key would move its recipe_hash).
#: ``open_val_reader`` records it beside :data:`VAL_SHARD_NOT_COVERED_METRIC`; the byte-identity
#: lift reads it when ``recipe.val_shard_hash`` is absent.
VAL_SHARD_HASH_METRIC: Final[str] = "shard.val_shard_hash"
#: ``(metric, recipe key naming that split's shard_hash, split, metric naming it)``.
_NOT_COVERED_SPLITS: Final[tuple[tuple[str, str, str, str | None], ...]] = (
    (SHARD_NOT_COVERED_METRIC, "shard_hash", "train", None),
    (VAL_SHARD_NOT_COVERED_METRIC, "val_shard_hash", "val", VAL_SHARD_HASH_METRIC),
)


def shard_coverage_state(checks: Mapping[str, TriState]) -> TriState:
    """The row metric for one shard set's coverage, from a reader's ``checks``.

    The reader's own ``shard_code_not_covered`` verdict. A reader that recorded none yields a
    ``NotRun`` saying so, never nothing: an absent metric reads as "covered", and every ft-row
    writer takes this one function so none of them can leave the metric off.
    """
    state = checks.get("shard_code_not_covered")
    if state is None:
        return NotRun(reason="the shard reader recorded no shard_code_not_covered verdict")
    return state


def _split_shard_hash(r: LedgerRow, hash_key: str, hash_metric: str | None) -> str | None:
    """The shard_hash a row records for one split: its recipe key, else the hash metric. Two
    sources that disagree name no set (``None``), so nothing lifts."""
    from_recipe = (r.recipe or {}).get(hash_key)
    from_recipe = from_recipe if isinstance(from_recipe, str) else None
    state = r.metrics.get(hash_metric) if hash_metric else None
    from_metric = state.value if isinstance(state, Ran) and isinstance(state.value, str) else None
    if from_recipe and from_metric and from_recipe != from_metric:
        return None
    return from_recipe or from_metric
#: Where byte-identity records live (Fable, 2026-10-23: a set whose fingerprint rule did not cover
#: every shard-content module is report-only until a rebuild under the current rule has been
#: compared byte for byte against it). One JSON object, ``{"records": [{"shard_hash": <64 hex>,
#: "identical": true, "audit": <path of the evidence>}, ...]}``.
BYTE_IDENTITY_RECORD_PATH: Final[Path] = (
    REPO_ROOT / "AUDIT" / "x6-fingerprint-list-2026-10-23" / "byte_identity.json"
)


def _cited_file_exists(audit: str, record_dir: Path) -> bool:
    """Whether an ``audit`` citation names an existing file inside the repository (or, for a
    record kept outside it, beside the record). Absolute paths and ``..`` are refused: a
    citation is a repo path, not a way to point at anything on disk."""
    cited = Path(audit.strip())
    if not audit.strip() or cited.is_absolute() or ".." in cited.parts:
        return False
    return any((base / cited).is_file() for base in (REPO_ROOT, record_dir))


def _byte_identity_hashes(
    path: Path | None,
) -> tuple[frozenset[str], frozenset[str], str | None]:
    """``(lifting hashes, conflicting hashes, why the record could not be read)``.

    A hash lifts only through a record that says ``identical: true`` (a JSON true) and cites an
    existing file. A hash with records that disagree (``identical`` true on one and false on
    another) is CONFLICTING and lifts nothing, whichever came last: the file is evidence, and
    two readings of one set are not a verdict. A record that does not exist is no exemption,
    the safe reading; one that cannot be read refuses and says why.
    """
    target = BYTE_IDENTITY_RECORD_PATH if path is None else Path(path)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return frozenset(), frozenset(), None
    except (OSError, ValueError) as exc:
        return frozenset(), frozenset(), (
            f"the byte-identity record {target} could not be read ({exc})"
        )
    records = raw.get("records") if isinstance(raw, Mapping) else None
    if not isinstance(records, list):
        return frozenset(), frozenset(), f"the byte-identity record {target} has no 'records' list"
    said: dict[str, set[bool]] = {}
    lifting: set[str] = set()
    for rec in records:
        if not (isinstance(rec, Mapping) and isinstance(rec.get("shard_hash"), str)):
            continue
        identical = rec.get("identical")
        if isinstance(identical, bool):
            said.setdefault(rec["shard_hash"], set()).add(identical)
        if (
            identical is True
            and isinstance(rec.get("audit"), str)
            and _cited_file_exists(rec["audit"], target.parent)
        ):
            lifting.add(rec["shard_hash"])
    conflicting = frozenset(h for h, values in said.items() if len(values) > 1)
    return frozenset(lifting - conflicting), conflicting, None


def _shard_not_covered_refusals(
    rows: Sequence[LedgerRow], *, byte_identity_path: Path | None = None
) -> list[str]:
    """A row trained on a set whose verdict carried ``not_covered`` does not promote, unless
    the set has an AUDIT byte-identity record (``identical: true``, naming the evidence).

    The set's fingerprint rule did not hash every module that shapes shard bytes, so its
    ``shard_code_current`` pass says nothing about those modules. Only a rebuild under the
    current rule that reproduces the set byte for byte shows they did not matter; until then
    the set is report-only. A row that carries the metric as ``NotRun`` could not say which
    modules were uncovered and refuses too.
    """
    flagged: list[tuple[LedgerRow, str, str, str, str | None]] = []
    for r in rows:
        for metric, hash_key, split, hash_metric in _NOT_COVERED_SPLITS:
            state = r.metrics.get(metric)
            if state is None:
                continue
            if isinstance(state, NotRun):
                why = f"its coverage verdict did not run ({state.reason})"
            elif state.value:
                why = f"not_covered: [{state.value}]"
            else:
                continue
            flagged.append((r, hash_key, split, why, _split_shard_hash(r, hash_key, hash_metric)))
    if not flagged:
        return []
    identical, conflicting, unreadable = _byte_identity_hashes(byte_identity_path)
    refusals: list[str] = [unreadable] if unreadable else []
    for r, hash_key, split, why, shard_hash in flagged:
        if isinstance(shard_hash, str) and shard_hash in conflicting:
            refusals.append(
                f"{r.row_id}: its {split} shard set's code fingerprint did not cover every "
                f"shard-content module ({why}) and its {hash_key} {shard_hash[:16]} has "
                "byte-identity records that disagree (identical true and false); no record "
                "wins silently, so the set stays report-only until the record is reconciled"
            )
            continue
        if isinstance(shard_hash, str) and shard_hash in identical:
            continue
        refusals.append(
            f"{r.row_id}: its {split} shard set's code fingerprint did not cover every "
            f"shard-content module ({why}); report-only until an AUDIT byte-identity record "
            f"(identical: true) exists for that set's {hash_key} {str(shard_hash)[:16]}"
        )
    return refusals


#: Family id of the quantised arm (campaign/lora-2b-q8-preregistered.json) and the recipe keys
#: its rows carry: ``recipe["family"]`` and ``recipe["base"]["format"]`` / ``["file_sha256"]``.
LORA_2B_Q8_FAMILY: Final[str] = "lora-2b-q8"


def _base_pool_refusals(rows: Sequence[LedgerRow]) -> list[str]:
    """Rows pool only when (family id, base.format, base-file sha256) agree.

    The pool key a promotion reads is ``Protocol.hash_without_seed``, whose ``recipe_hash`` is
    whatever the writer hashed; a q8 row and a bf16 row of an otherwise equal protocol would
    pool if a writer left the base out of it. This reader does not rely on the writer: a
    ``lora-2b-q8`` row without a base format and base-file sha256 is refused, and so is a pool
    whose rows differ in the triple (a row stating none differs from one that states them).
    """
    refusals: list[str] = []
    triples: dict[tuple[Any, Any, Any], list[str]] = {}
    for r in rows:
        recipe = r.recipe or {}
        raw_base = recipe.get("base")
        base: Mapping[str, Any] = raw_base if isinstance(raw_base, Mapping) else {}
        family, fmt, sha = recipe.get("family"), base.get("format"), base.get("file_sha256")
        if family == LORA_2B_Q8_FAMILY and not (
            isinstance(fmt, str) and fmt.strip() and isinstance(sha, str) and _HEX64.fullmatch(sha)
        ):
            refusals.append(
                f"{r.row_id}: a {LORA_2B_Q8_FAMILY} row must record recipe.base.format and "
                "recipe.base.file_sha256 (a lowercase hex sha256): without them it cannot be "
                "told from a bf16 row"
            )
        triples.setdefault((family, fmt, sha), []).append(r.row_id)
    if len(triples) > 1:
        refusals.append(
            "rows of one seed family differ in (family, recipe.base.format, "
            f"recipe.base.file_sha256): {sorted(map(str, triples))}; a quantised row is never "
            "pooled with a bf16 row"
        )
    return refusals


def _row_refusals(r: LedgerRow) -> list[str]:
    """Conditions 1, 2, 6 and rule 8's truncated schedule, on one row."""
    reasons: list[str] = []
    if r.status != "completed":
        reasons.append(f"{r.row_id}: status is {r.status!r}, not 'completed'")
    if r.quick:
        reasons.append(
            f"{r.row_id}: marked quick ({r.quick_reason}); quick runs cannot promote"
        )
    # Rule 8's "truncated schedule", derived rather than taken on trust. A run the
    # cap stopped did not finish its schedule, whatever `quick` says about it.
    termination = r.metrics.get("train.termination")
    if isinstance(termination, NotRun):
        reasons.append(
            f"{r.row_id}: train.termination did not run ({termination.reason}); a schedule "
            "nobody can show finished is a truncated one under rule 8"
        )
    elif termination is not None and termination.value == "wall_clock_cap":
        reasons.append(
            f"{r.row_id}: train.termination is 'wall_clock_cap'; the wall-clock cap "
            "stopped this run before its schedule finished, which rule 8 calls a "
            "truncated schedule. quick runs cannot promote, and this is one whether "
            f"or not the row says so (quick={r.quick})"
        )
    elif termination is None and r.run_kind in TRAINING_RUN_KINDS:
        reasons.append(
            f"{r.row_id}: run_kind {r.run_kind!r} trains, but the row carries no "
            "train.termination; a run that does not say how it ended cannot be "
            "shown to have finished its schedule, and an absent answer is not a "
            "passed one"
        )
    if r.run_kind in NON_PROMOTING_RUN_KINDS:
        # Stated on the run kind, not inferred from empty gates. A build
        # row's gates are vacuous rather than failed, and a conjunction
        # over vacuous inputs is the shape that quietly comes out true.
        reasons.append(
            f"{r.row_id}: run_kind {r.run_kind!r} never promotes a decision; its gates "
            "are vacuous, not satisfied"
        )
    return reasons


def _input_refusals(r: LedgerRow) -> list[str]:
    """An average's input must be a non-quick ft row that ran its whole schedule."""
    reasons: list[str] = []
    if r.run_kind != "ft":
        reasons.append(f"input {r.row_id} is run_kind {r.run_kind!r}, not 'ft'")
    if r.status != "completed":
        reasons.append(f"input {r.row_id}: status is {r.status!r}, not 'completed'")
    if r.quick:
        reasons.append(
            f"input {r.row_id} is quick ({r.quick_reason}); a quick run cannot be an "
            "average's input"
        )
    termination = r.metrics.get("train.termination")
    if termination is None:
        reasons.append(
            f"input {r.row_id} carries no train.termination; a run that does not say how it "
            "ended cannot be shown to have run its full schedule"
        )
    elif isinstance(termination, NotRun) or termination.value != "steps_exhausted":
        reasons.append(
            f"input {r.row_id}: train.termination is "
            f"{'not_run' if isinstance(termination, NotRun) else termination.value!r}, not "
            "'steps_exhausted'; it did not run its full schedule"
        )
    return reasons


def _brief(state: TriState | None) -> str:
    """One gate or control state in a few words, for a line naming two readings."""
    if state is None:
        return "absent"
    if isinstance(state, NotRun):
        return f"not_run ({state.reason})"
    value = state.value
    shown = f" {value:.4g}" if isinstance(value, float) else ""
    return f"{'PASS' if state.passed else 'FAIL'}{shown} [{state.coverage_str()}]"


def _counts(row: LedgerRow, name: str) -> tuple[int, int] | str:
    """A metric's ``n`` and ``n_total``, or why the row cannot supply them."""
    m = row.metrics.get(name)
    if m is None:
        return f"{name} is absent from row {row.row_id}"
    if isinstance(m, NotRun):
        return f"{name} did not run on row {row.row_id} ({m.reason})"
    n, n_total = m.n, m.n_total
    if n is None or n_total is None:
        return f"{name} on row {row.row_id} states no counts"
    return int(n), int(n_total)


def _population_families(decisions: PromotionDecisions | None) -> tuple[str, ...] | None:
    """The decided promotion population's families; None while it is open or ``all``."""
    if decisions is None:
        return None
    d = decisions.decisions["promotion_population"]
    if d.status != "decided" or not isinstance(d.families, tuple):
        return None
    return d.families


def _population_permutation(row: LedgerRow, families: tuple[str, ...]) -> TriState:
    """``permutation_consistency`` over the population: its families' agree/asked counts
    summed, through the gate's own function."""
    agree = asked = 0
    for family in families:
        c = _counts(row, f"permutation_consistency.family.{family}")
        if isinstance(c, str):
            return NotRun(reason=f"permutation_consistency over the promotion population: {c}")
        agree, asked = agree + c[0], asked + c[1]
    state = permutation_consistency_state(agree=agree, asked=asked, total=asked)
    if not isinstance(state, Ran):
        return state
    # The family metrics carry agree/asked only, so the rows each family excluded for having
    # fewer than two live options are not known here; the gate's own detail would print 0.
    return replace(state, detail=(
        f"over the promotion population ({', '.join(families)}): the choice head agreed with "
        f"itself across a derangement on {agree} of {asked} rows ({state.value:.1%}) against "
        f"the gate's floor; rows with fewer than two live options were excluded per family by "
        "the producer and are not restated by the family metrics"))


def _population_ood(row: LedgerRow, families: tuple[str, ...]) -> TriState:
    """``ood_abstain`` with its in-distribution half over the population. The suite half is
    out-of-distribution by construction, so it is every OOD category, as built."""
    ood_abstained = ood_total = 0
    for category in OOD_CATEGORIES:
        c = _counts(row, f"ood_abstain.{category}")
        if isinstance(c, str):
            return NotRun(reason=f"ood_abstain's suite half: {c}")
        ood_abstained, ood_total = ood_abstained + c[0], ood_total + c[1]
    in_abstained = in_total = 0
    for family in families:
        c = _counts(row, f"ood_abstain.in_distribution.family.{family}")
        if isinstance(c, str):
            return NotRun(reason=f"ood_abstain's in-distribution half over the population: {c}")
        in_abstained, in_total = in_abstained + c[0], in_total + c[1]
    return ood_gate(ood_abstained=ood_abstained, ood_total=ood_total,
                    in_abstained=in_abstained, in_total=in_total)


def _population_ece(row: LedgerRow, families: tuple[str, ...]) -> TriState:
    """``ece`` per slot shape over the population: every ``ece.family.<f>.choice.*`` state."""
    parts: dict[str, TriState] = {}
    for family in families:
        prefix = f"ece.family.{family}.choice."
        found = {k: v for k, v in row.metrics.items() if k.startswith(prefix)}
        if not found:
            return NotRun(
                reason=f"ece over the promotion population: no {prefix}* metric on row {row.row_id}"
            )
        parts.update(found)
    return aggregate(parts, name="ece over the promotion population")


def _share_only_degenerate(row: LedgerRow) -> TriState:
    """``degenerate_head``'s class-share half alone, per slot shape, from the structured
    ``.top_class_share`` metric. Absent on rows written before 2026-10-03: not_run, never a
    number recovered from detail text."""
    shapes = sorted(
        k for k in row.metrics
        if k.startswith("degenerate_head.choice.") and not k.endswith(TOP_CLASS_SHARE_SUFFIX)
    )
    if not shapes:
        return NotRun(reason=f"no degenerate_head.choice.* metric on row {row.row_id}")
    parts: dict[str, TriState] = {}
    for shape in shapes:
        name = shape + TOP_CLASS_SHARE_SUFFIX
        m = row.metrics.get(name)
        if m is None:
            return NotRun(
                reason=f"{name} is absent from row {row.row_id}: the class share is structured "
                "only on rows tools/real_ft_run.py wrote from 2026-10-03 on"
            )
        if isinstance(m, NotRun):
            return NotRun(reason=f"{name} did not run on row {row.row_id} ({m.reason})")
        if not isinstance(m.value, (int, float)):
            return NotRun(reason=f"{name} on row {row.row_id} carries no numeric share")
        share = float(m.value)
        parts[shape] = Ran(
            passed=share <= DEFAULT_MAX_CLASS_SHARE, value=share, n=m.n, n_total=m.n_total,
            detail=f"top predicted class share {share:.3f} vs max {DEFAULT_MAX_CLASS_SHARE}",
        )
    return aggregate(parts, name="degenerate_head (class share only)")


def _decode_coverage_refusal(row: LedgerRow) -> str | None:
    """Condition 7 for an outcome-count gate: why the row's decode coverage does not show that
    every eligible val row was scored, or None when it does."""
    m = row.metrics.get(DECODE_COVERAGE_METRIC)
    if m is None:
        return (f"its coverage cannot be read: {DECODE_COVERAGE_METRIC} is absent from row "
                f"{row.row_id}, and this gate's own counts are outcomes, not coverage")
    if isinstance(m, NotRun):
        return f"its coverage cannot be read: {DECODE_COVERAGE_METRIC} did not run ({m.reason})"
    if m.n is None:
        return f"its coverage cannot be read: {DECODE_COVERAGE_METRIC} states no counts"
    if not m.is_complete_coverage:
        return (f"{DECODE_COVERAGE_METRIC} is only {m.coverage_str()}; a capped sample is not "
                "complete coverage and does not promote")
    return None


def _record_rule(decisions: PromotionDecisions, name: str, rule: str) -> str:
    return f"record {decisions.sha256[:12]}, {name} = {rule}"


def _val_without_train_cause(unit: Sequence[LedgerRow], family: str) -> str:
    """The sentence naming why a family cannot have been scored, when a row of the unit records
    it as a family with val rows and no train rows (``LedgerRow.val_without_train``); empty
    when none does, which also covers rows that do not record the block."""
    named = [r.row_id for r in unit if family in r.families_without_train()]
    if not named:
        return ""
    return (f"; cause: {family} is recorded as a family with val rows and no train rows "
            f"(val_without_train on rows {', '.join(named)}), so it had nothing to fit a "
            "control on")


def _population_paired_margin(
    unit: Sequence[LedgerRow], families: tuple[str, ...]
) -> TriState:
    """``paired_margin_vs_linear`` over the population: each family's
    ``paired_margin_vs_linear.choice.<family>`` metric, joined across the unit's rows (the
    control row that supplements the eval row carries them). A family whose metric is absent
    or did not run makes the gate not_run; any family that ran and failed fails it; a capped
    sample on any family is what the gate reports, so condition 7 still refuses it."""
    states: list[Ran] = []
    for family in families:
        name = PAIRED_MARGIN_FAMILY_PREFIX + family
        m = _joined(None, [r.metrics.get(name) for r in unit])
        where = ", ".join(r.row_id for r in unit)
        cause = _val_without_train_cause(unit, family)
        if m is None:
            return NotRun(reason=f"paired_margin_vs_linear over the promotion population: "
                          f"{name} is absent from rows {where}{cause}")
        if isinstance(m, NotRun):
            return NotRun(reason=f"paired_margin_vs_linear over the promotion population: "
                          f"{name} did not run on rows {where} ({m.reason}){cause}")
        states.append(m)
    chosen = _joined(None, list(states))
    if not isinstance(chosen, Ran):  # pragma: no cover - families is non-empty, all Ran
        return NotRun(reason="paired_margin_vs_linear over the promotion population: no family")
    shown = "; ".join(f"{f} {_brief(s)}" for f, s in zip(families, states, strict=True))
    return replace(chosen, detail=(
        f"over the promotion population ({', '.join(families)}): {shown}; every other "
        "family is report-only"))


def _judged_gate(
    gate: str, unit: Sequence[LedgerRow], as_built: TriState | None,
    decisions: PromotionDecisions | None,
) -> tuple[TriState | None, str | None]:
    """The gate as the verdict judges it, and the line naming both readings when the decided
    record moved it."""
    if decisions is None:
        return as_built, None
    row = unit[0]
    families = _population_families(decisions)
    derived: TriState
    if (gate == "paired_margin_vs_linear"
            and decisions.decisions["paired_margin_population"].status == "decided"):
        d = decisions.decisions["paired_margin_population"]
        if not (isinstance(d.value, str)
                and d.value.startswith(PAIRED_MARGIN_OVER_THE_POPULATION)):
            derived = NotRun(reason=f"paired_margin_population is decided as {d.value!r}, a "
                             "value this verdict does not know how to apply")
        elif families is None:
            derived = NotRun(reason="paired_margin_population is decided over the promotion "
                             "population, and promotion_population is not decided to a list "
                             "of families")
        else:
            derived = _population_paired_margin(unit, families)
        rule = _record_rule(decisions, "paired_margin_population",
                            "per family over the population")
    elif gate in ("permutation_consistency", "ood_abstain") and families is not None:
        derived = (_population_permutation(row, families) if gate == "permutation_consistency"
                   else _population_ood(row, families))
        rule = _record_rule(decisions, "promotion_population", ", ".join(families))
    elif gate == "ece" and decisions.decisions["ece_population"].status == "decided":
        d = decisions.decisions["ece_population"]
        if not (isinstance(d.value, str) and d.value.startswith(ECE_OVER_THE_POPULATION)):
            derived = NotRun(reason=f"ece_population is decided as {d.value!r}, a value this "
                             "verdict does not know how to apply")
        elif families is None:
            derived = NotRun(reason="ece_population is decided over the promotion population, "
                             "and promotion_population is not decided to a list of families")
        else:
            derived = _population_ece(row, families)
        rule = _record_rule(decisions, "ece_population", "per shape over the population")
    else:
        return as_built, None
    return derived, (f"gate {gate!r}: as built {_brief(as_built)}; under {rule}: "
                     f"{_brief(derived)}")


def _judged_control(
    ctl: str, row: LedgerRow, as_built: TriState | None, decisions: PromotionDecisions | None
) -> tuple[TriState | None, str | None]:
    """The control as the verdict judges it; see :func:`_judged_gate`."""
    if decisions is None or ctl != "degenerate_head":
        return as_built, None
    d = decisions.decisions["degenerate_head_floor"]
    if d.status != "decided":
        return as_built, None
    derived = (
        _share_only_degenerate(row)
        if isinstance(d.value, str) and d.value.startswith(DEGENERATE_SHARE_ONLY)
        else NotRun(reason=f"degenerate_head_floor is decided as {d.value!r}, a value this "
                    "verdict does not know how to apply")
    )
    rule = _record_rule(decisions, "degenerate_head_floor", "class share only")
    return derived, f"control {ctl!r}: as built {_brief(as_built)}; under {rule}: {_brief(derived)}"


def _required_controls(decisions: PromotionDecisions | None) -> tuple[tuple[str, ...], list[str]]:
    """REQUIRED_CONTROLS less every control its decision retires, and a line for each."""
    required: list[str] = []
    retired: list[str] = []
    for ctl in REQUIRED_CONTROLS:
        name = RETIRABLE_CONTROLS.get(ctl)
        d = decisions.decisions[name] if decisions is not None and name is not None else None
        if (d is not None and decisions is not None and d.status == "decided"
                and isinstance(d.value, str) and d.value.startswith(RETIRED_VALUE_PREFIX)):
            retired.append(
                f"control {ctl!r} is not required: {name} is decided as retired "
                f"(record {decisions.sha256[:12]}, {d.gap})"
            )
            continue
        required.append(ctl)
    return tuple(required), retired


def _shuffled_label_rule(decisions: PromotionDecisions | None) -> int | NotRun | None:
    """How shuffled_label_seeds says to read the shuffled_label control across a seed family:
    ``None`` while the decision is open (every seed, as built), the seed count when decided to
    a value this verdict applies, and a NotRun naming the value when it cannot apply it."""
    if decisions is None:
        return None
    d = decisions.decisions["shuffled_label_seeds"]
    if d.status != "decided":
        return None
    if isinstance(d.value, str) and d.value.startswith(SHUFFLED_LABEL_ON_MIN_SEEDS):
        return PROMOTION_MIN_SEEDS
    return NotRun(reason=f"shuffled_label_seeds is decided as {d.value!r}, a value this verdict "
                  "does not know how to apply")


def _unit_refusals(
    units: list[tuple[LedgerRow, list[LedgerRow]]], decisions: PromotionDecisions | None,
    *, across_seeds: bool = False,
) -> tuple[list[str], tuple[str, ...]]:
    """Conditions 4, 5 and 7 on each unit: every required gate and control, joined, ran and
    passed at complete coverage, each read under the decisions record (``RETIRED_VALUE_PREFIX``
    and the rules beside it). Returns the refusals and the readings the record moved.

    ``across_seeds`` is the seed-family verdict: there a decided ``shuffled_label_seeds`` reads
    the shuffled_label control across the units' seeds rather than on each unit. The ``avg``
    verdict judges one row, which has no seeds to count, so its row keeps the control as
    built."""
    reasons: list[str] = []
    controls, readings = _required_controls(decisions)
    shuffled_rule = _shuffled_label_rule(decisions) if across_seeds else None
    shuffled_passed: set[int] = set()
    shuffled_uncounted: list[str] = []
    for r, sups in units:
        label = r.row_id + "".join(f" + {s.row_id}" for s in sups)
        for gate in REQUIRED_GATES:
            g, moved = _judged_gate(
                gate, [r, *sups], _joined(r.gates.get(gate), [s.gates.get(gate) for s in sups]),
                decisions,
            )
            if moved is not None:
                readings.append(f"{label}: {moved}")
            under = " (read under the decisions record)" if moved is not None else ""
            if g is None:
                reasons.append(
                    f"{label}: gate {gate!r} absent; an absent gate is not a passed gate"
                )
            elif isinstance(g, NotRun):
                reasons.append(
                    f"{label}: gate {gate!r} did not run{under} ({g.reason}); "
                    "this blocks promotion"
                )
            elif not g.passed:
                reasons.append(
                    f"{label}: gate {gate!r} ran and FAILED{under} [{g.coverage_str()}]"
                )
            elif gate in OUTCOME_COUNT_GATES:
                short = _decode_coverage_refusal(r)
                if short is not None:
                    reasons.append(f"{label}: gate {gate!r} passed, but {short}")
            elif _states_partial_coverage(g):
                reasons.append(
                    f"{label}: gate {gate!r} passed on only {g.coverage_str()} of the "
                    "eligible population; a capped sample is not complete coverage "
                    "and does not promote"
                )

        for ctl in controls:
            c, moved = _judged_control(
                ctl, r, _joined(r.controls.get(ctl), [s.controls.get(ctl) for s in sups]),
                decisions,
            )
            if (ctl == "shuffled_label" and isinstance(shuffled_rule, NotRun)
                    and decisions is not None):
                rule = _record_rule(decisions, "shuffled_label_seeds", "as decided")
                c, moved = shuffled_rule, (f"control {ctl!r}: as built {_brief(c)}; under "
                                           f"{rule}: {_brief(shuffled_rule)}")
            elif ctl == "shuffled_label" and isinstance(shuffled_rule, int):
                # Counted across the family below. Only a ran-and-FAILED control refuses here.
                if isinstance(c, Ran) and not c.passed:
                    reasons.append(
                        f"{label}: control {ctl!r} ran and FAILED [{c.coverage_str()}]; under "
                        "shuffled_label_seeds a failure on any seed still blocks promotion"
                    )
                elif isinstance(c, Ran) and not _states_partial_coverage(c):
                    shuffled_passed.add(r.protocol.seed)
                else:
                    shuffled_uncounted.append(f"seed {r.protocol.seed} ({label}): {_brief(c)}")
                continue
            if moved is not None:
                readings.append(f"{label}: {moved}")
            under = " (read under the decisions record)" if moved is not None else ""
            if c is None:
                reasons.append(f"{label}: control {ctl!r} absent")
            elif isinstance(c, NotRun):
                reasons.append(f"{label}: control {ctl!r} did not run{under} ({c.reason})")
            elif not c.passed:
                reasons.append(
                    f"{label}: control {ctl!r} ran and FAILED{under} [{c.coverage_str()}]"
                )
            elif _states_partial_coverage(c):
                reasons.append(
                    f"{label}: control {ctl!r} passed on only {c.coverage_str()} of the "
                    "eligible population; a capped sample is not complete coverage "
                    "and does not promote"
                )
    if isinstance(shuffled_rule, int) and decisions is not None:
        seeds = sorted(shuffled_passed)
        rule = _record_rule(decisions, "shuffled_label_seeds",
                            f"at least {shuffled_rule} seeds")
        readings.append(
            f"control 'shuffled_label': as built required on every seed; under {rule}: ran and "
            f"passed at complete coverage on {len(seeds)} seed(s) {seeds}"
            + (f"; not counted: {'; '.join(shuffled_uncounted)}" if shuffled_uncounted else "")
        )
        if len(seeds) < shuffled_rule:
            reasons.append(
                f"control 'shuffled_label' ran and passed at complete coverage on {len(seeds)} "
                f"seed(s) {seeds}; under {rule} at least {shuffled_rule} must, and a control "
                "that did not run never counts as passed"
            )
    return reasons, tuple(readings)


def _git_out(cwd: Path, *args: str) -> str | None:
    """Stdout of ``git -C cwd args``, stripped; ``None`` when git cannot answer.

    ``None`` and ``""`` are different answers (``status --porcelain`` is ``""`` when clean), so
    a caller that needs "git could not be read" tests ``is None``.
    """
    try:
        return subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def decision_record_evidence(path: Path | None = None) -> dict[str, TriState]:
    """What a ft/eval row records about the decision record it is launched under.

    Three tri-states: the record's repo-relative path, its git blob, and the commit that last
    changed it, all read at ``HEAD`` -- and only when the working copy matches ``HEAD``. A
    record with uncommitted edits, or one git cannot read, is ``not_run`` for all three: results
    cannot be judged under a record that has not been committed.
    """
    target = Path(DEFAULT_DECISIONS_PATH if path is None else path).resolve()

    def refused(why: str) -> dict[str, TriState]:
        reason = f"decision record {target}: {why}"
        return {n: NotRun(reason=reason)
                for n in (DECISION_RECORD_PATH, DECISION_RECORD_BLOB, DECISION_RECORD_COMMIT)}

    top = _git_out(target.parent, "rev-parse", "--show-toplevel")
    if not top:
        return refused("not inside a git work tree, so no commit can order it before results")
    try:
        rel = str(target.relative_to(Path(top).resolve()))
    except ValueError:
        return refused("is outside the work tree git reports")
    dirty = _git_out(Path(top), "status", "--porcelain", "--", rel)
    if dirty is None or dirty:
        return refused("has uncommitted changes (or git could not say): results must be judged "
                       "under a COMMITTED record")
    blob = _git_out(Path(top), "rev-parse", f"HEAD:{rel}")
    commit = _git_out(Path(top), "log", "-n1", "--format=%H", "HEAD", "--", rel)
    if not blob or not commit:
        return refused("git could not name its blob and commit at HEAD")
    return {
        DECISION_RECORD_PATH: Ran(passed=True, value=rel),
        DECISION_RECORD_BLOB: Ran(passed=True, value=blob),
        DECISION_RECORD_COMMIT: Ran(passed=True, value=commit),
    }


def _utc(stamp: str) -> datetime:
    when = datetime.fromisoformat(stamp)
    return when if when.tzinfo is not None else when.replace(tzinfo=UTC)


def decision_record_before_results_state(
    results: Sequence[LedgerRow], timeline: Sequence[LedgerRow], record_path: Path,
) -> TriState:
    """``decision_record_before_results``, from the ledger and git alone.

    ``results`` are the family's ft/eval rows; ``timeline`` the family's rows including the
    started rows that were superseded, whose earliest ``written_at`` is when the family's
    first result could have existed. Each result row names the record it was launched under
    (:func:`decision_record_evidence`). ``Ran`` and passed only when, for every record named:
    git holds that blob at that commit, the commit's committer time is strictly before the
    earliest row (whole seconds, so a commit made inside the same second does not pass), and the
    record the verdict is reading is that same blob. ``Ran`` and failed when one of those is
    contradicted; ``not_run`` when a row names no record or git cannot be read -- which blocks.

    A committer date is whatever git was told; this orders the record before the results
    against git's own history, which is what a reviewer can check, not against a trusted clock.
    """
    results = [r for r in results if r.run_kind in RESULT_RUN_KINDS]
    if not results:
        return NotRun(reason="the family has no ft/eval row to order a decision record before")
    names = (DECISION_RECORD_PATH, DECISION_RECORD_BLOB, DECISION_RECORD_COMMIT)
    unrecorded = [r for r in results if not all(isinstance(r.metrics.get(n), Ran) for n in names)]
    if unrecorded:
        first = next((s for r in unrecorded for n in names
                      if isinstance(s := r.metrics.get(n), NotRun)), None)
        return NotRun(reason=(
            f"{len(unrecorded)} of {len(results)} ft/eval row(s) "
            f"({', '.join(r.row_id[:8] for r in unrecorded[:5])}) do not record the decision "
            "record they were launched under"
            + (f": {first.reason}" if first is not None else "")
        ))
    claims = {
        tuple(str(r.metrics[n].value) for n in names)  # type: ignore[union-attr]
        for r in results
    }
    top = _git_out(record_path.resolve().parent, "rev-parse", "--show-toplevel")
    if not top:
        return NotRun(reason=f"{record_path} is not inside a git work tree; the record's "
                      "commit time cannot be read")
    repo = Path(top)
    earliest = min(_utc(r.written_at) for r in timeline)
    floor_s = int(earliest.timestamp())
    current = _git_out(repo, "hash-object", str(record_path.resolve()))
    if current is None:
        return NotRun(reason=f"git could not hash the record at {record_path}")
    for path, blob, commit in sorted(claims):
        held = _git_out(repo, "rev-parse", f"{commit}:{path}")
        stamp = _git_out(repo, "show", "-s", "--format=%ct", commit)
        if not held or not stamp or not stamp.isdigit():
            return NotRun(reason=f"git cannot read {path} at commit {commit[:12]}, which the "
                          "rows name; the ordering cannot be checked")
        if held != blob:
            return Ran(passed=False, value=0, detail=(
                f"rows say {path} was blob {blob[:12]} at {commit[:12]}, but that commit holds "
                f"{held[:12]}: the rows misstate the record they were judged under"))
        if int(stamp) >= floor_s:
            return Ran(passed=False, value=0, detail=(
                f"the decision record {path} was committed ({commit[:12]}, "
                f"{datetime.fromtimestamp(int(stamp), UTC).isoformat()}) at or after the "
                f"family's earliest row ({earliest.isoformat()}): a gate's record must be "
                "committed before the results it judges"))
        if current != blob:
            return Ran(passed=False, value=0, detail=(
                f"the record being read ({current[:12]}) is not the blob these rows were "
                f"judged under ({blob[:12]}): it changed after the results"))
    return Ran(passed=True, value=1, detail=(
        f"{len(claims)} record version(s), each committed before the family's earliest row "
        f"({earliest.isoformat()}) and unchanged since"))


def _unit_metric(unit: Sequence[LedgerRow], name: str) -> TriState | None:
    """A metric of one promotion unit: its eval row's own, else the first supplement's."""
    for r in unit:
        state = r.metrics.get(name)
        if state is not None:
            return state
    return None


def _ruling_refusals(
    candidates: Sequence[LedgerRow], timeline: Sequence[LedgerRow],
    units: Sequence[tuple[LedgerRow, list[LedgerRow]]], decisions: PromotionDecisions | None,
) -> tuple[list[str], list[str]]:
    """The two gates ruled in on 2026-10-17, as ``(refusals, readings)``.

    A family binds when its earliest row is on or after the gate's ``binding_from``. An older
    family reads the gate ``not_run`` -- "predates the <date> ruling" -- as a reading only: the
    ruling binds from the next registration, so it is not a requirement on a family that
    could not have known it. A bound family refuses on ``not_run`` exactly as it does for any
    required gate.
    """
    reasons: list[str] = []
    readings: list[str] = []
    if decisions is None or not timeline:
        return reasons, readings
    earliest = min(_utc(r.written_at) for r in timeline)
    for name in RULING_GATES:
        d = decisions.decisions[name]
        if d.status != "decided" or d.binding_from is None:
            readings.append(f"gate {name!r}: not applied; the record leaves it open")
            continue
        if earliest.date() < d.binding_from:
            readings.append(
                f"gate {name!r}: not_run (predates the {d.decided_on} ruling: the family's "
                f"earliest row is {earliest.date().isoformat()}, the gate binds from "
                f"{d.binding_from.isoformat()}); not a requirement on this family"
            )
            continue
        if name == DECISION_RECORD_BEFORE_RESULTS:
            states = [(
                "family",
                decision_record_before_results_state(candidates, timeline, decisions.path),
            )]
        else:
            states = [
                (
                    r.row_id + "".join(f" + {s.row_id}" for s in sups),
                    span_beats_null_state(
                        _unit_metric([r, *sups], SPAN_START_TOP1_METRIC),
                        _unit_metric([r, *sups], SPAN_END_TOP1_METRIC),
                        _unit_metric([r, *sups], SPAN_NULL_METRIC),
                    ),
                )
                for r, sups in units
            ]
        for label, state in states:
            readings.append(f"{label}: gate {name!r}: {_brief(state)}")
            if isinstance(state, NotRun):
                reasons.append(f"{label}: gate {name!r} did not run ({state.reason}); "
                               "this blocks promotion")
            elif not state.passed:
                reasons.append(f"{label}: gate {name!r} ran and FAILED ({state.detail})")
    return reasons, readings


def _weakest_coverage(rows: Sequence[LedgerRow]) -> str:
    """The weakest stated coverage among the rows' gates and controls, for a PROMOTE."""
    stated = [
        t
        for r in rows
        for t in (*r.gates.values(), *r.controls.values())
        if isinstance(t, Ran) and t.n is not None
    ]
    return (
        min(stated, key=lambda t: (t.n or 0) / (t.n_total or 1)).coverage_str()
        if stated
        else "coverage unstated"
    )


#: The recipe key by which a row says it SUPPLEMENTS an eval row. tools/ft_linear_control.py
#: measures paired_margin_vs_linear after the eval, from its verdict file, and writes it on
#: a row of its own -- the ledger is append-only, so the eval row cannot be amended -- naming
#: the eval row it paired. Approved by the human on 2026-09-30 on a Fable recommendation:
#: promotion reads an eval row and its supplements as one unit. Before that, the eval row
#: (margin not_run) and its control row (every other gate not_run) blocked each other, and
#: no FT seed family could promote at all.
SUPPLEMENT_KEY: Final[str] = "eval_row_id"


def _promotion_units(
    candidates: list[LedgerRow],
) -> tuple[list[tuple[LedgerRow, list[LedgerRow]]], list[str]]:
    """``(units, refusals)``: each non-supplement row with the supplements naming it.

    Refused rather than dropped: a supplement naming a row outside this family (so its
    evidence would vanish), one at another seed, and one naming another supplement. A
    refused supplement joins nothing, so whatever it measured stays unmeasured.
    """
    by_id = {r.row_id: r for r in candidates}
    attached: dict[str, list[LedgerRow]] = {}
    refusals: list[str] = []
    for r in candidates:
        named = (r.recipe or {}).get(SUPPLEMENT_KEY)
        if named is None:
            continue
        target = by_id.get(str(named))
        if target is None:
            refusals.append(
                f"{r.row_id}: supplements eval row {named}, which is not in this seed family; "
                "its measurements join nothing"
            )
        elif target.protocol.seed != r.protocol.seed:
            refusals.append(
                f"{r.row_id}: supplements {named} at seed {target.protocol.seed}, but is "
                f"itself seed {r.protocol.seed}"
            )
        elif (target.recipe or {}).get(SUPPLEMENT_KEY) is not None:
            refusals.append(f"{r.row_id}: supplements {named}, which is itself a supplement")
        else:
            attached.setdefault(target.row_id, []).append(r)
    units = [
        (r, attached.get(r.row_id, []))
        for r in candidates
        if (r.recipe or {}).get(SUPPLEMENT_KEY) is None
    ]
    return units, refusals


def _joined(own: TriState | None, supplied: list[TriState | None]) -> TriState | None:
    """One state for a unit: what was measured beats what was not, and any measured
    failure fails it. Two passes join to the one with the weaker coverage, so a capped
    sample on either side still refuses."""
    measured = [t for t in (own, *supplied) if isinstance(t, Ran)]
    if not measured:
        return own if own is not None else next((t for t in supplied if t is not None), None)
    failed = [t for t in measured if not t.passed]
    if failed:
        return failed[0]
    partial = [t for t in measured if _states_partial_coverage(t)]
    return partial[0] if partial else measured[0]


def _states_partial_coverage(result: Ran) -> bool:
    """True when a result states its coverage and that coverage is short of the population.

    Unstated coverage (``n is None``) is not partial. Many gates are a single
    observation with no population to sample, and refusing those would make
    promotion unreachable. ``Ran.is_complete_coverage`` answers False for unstated
    coverage, which is the right answer to "did this see everything?" and the wrong
    condition to refuse on, so the two questions stay separate.
    """
    return result.n is not None and not result.is_complete_coverage


def _is_measured_duration(wall_clock_s: float) -> bool:
    """Whether a number is a duration somebody measured.

    Asked in two places -- at construction, and by ``measured()`` -- and stated once
    because the subtlety is not the bound. ``nan < 0`` is False, so a bare bound check
    admits NaN, and a NaN duration carries into ``cost_usd`` as a NaN price that passes
    every finiteness check downstream because it was never finite to begin with.
    """
    return math.isfinite(wall_clock_s) and wall_clock_s >= 0


class RunRecorder:
    """Context manager guaranteeing a row on every exit path.

    A run that raises writes ``status='failed'``. A run killed by SIGTERM/SIGINT
    writes ``status='killed'``. A run that completes writes ``status='completed'``.
    There is no path out of the ``with`` block that leaves the ledger silent —
    which is the point: "a run whose row is missing is rerun, not remembered",
    and an unwritten row is indistinguishable from a run that never happened.

    ``wall_clock_s`` is required and has no default, because no default is right.
    ``None`` means "this ``with`` block contains the run, time it yourself"; a number
    means "I measured the run, record this". The recorder cannot tell the two apart from
    the inside — a recorder entered after the work times the reporting, and reports
    microseconds for a run that took minutes. 346 of the first 799 rows written to this
    ledger carried a ``wall_clock_s`` under 0.1s for exactly that reason, and ``cost_usd``
    is derived from the same number, so those rows priced GPU time at zero.

    One tool can need both answers and a third. ``tools/real_ft_run.py`` passes ``None``
    from ``_train``, whose block contains ``train_ft``; and a measured decode elapsed from
    ``_record_verdict``, which describes work that finished before the recorder existed.
    Its verdict row must NOT repeat the parent's duration: 186 ft rows and 162 verdict rows
    each claiming the same seconds would sum to twice the GPU time actually spent, which is
    a worse defect than the one this argument fixes.
    """

    def __init__(
        self,
        ledger: Ledger,
        *,
        protocol: Protocol,
        run_kind: RunKind,
        repo: str | os.PathLike[str],
        env: Environment | None = None,
        wall_clock_s: float | None,
        cost: CostEstimate | None,
        quick: bool = False,
        quick_reason: str | None = None,
        notes: str = "",
        recipe: Mapping[str, Any] | None = None,
        entry_point: str | os.PathLike[str] | None = None,
        registration_id: str | None = None,
        run_cap_s: float | None = None,
        decision_record_path: str | os.PathLike[str] | None = None,
        train_manifest_sha256: str | None = None,
        val_without_train: Mapping[str, Any] | None = None,
    ) -> None:
        if run_kind not in _RUN_KINDS:
            raise ValueError(f"run_kind {run_kind!r} not one of {sorted(_RUN_KINDS)}")
        if wall_clock_s is not None and not _is_measured_duration(wall_clock_s):
            # Refused here rather than in `_finish`, which runs only once the GPU time has
            # already been spent -- and which would take the row down with it.
            raise ValueError(
                f"wall_clock_s={wall_clock_s!r} is not a measured duration: pass a finite, "
                "non-negative number of seconds, or None if this recorder's block contains "
                "the run and should be timed itself"
            )
        self.ledger = ledger
        self.protocol = protocol
        self.run_kind = run_kind
        self.repo = Path(repo)
        self.env = env or Environment.detect()
        self.quick = quick
        self.quick_reason = quick_reason
        self.cost = cost
        self.wall_clock_s = wall_clock_s
        self.notes = notes
        # Validated here rather than at `_finish`, for the same reason `cost` and
        # `wall_clock_s` are: a recipe that cannot be serialised would otherwise be found
        # once the run was over, and would take the row with it.
        LedgerRow._validate_recipe(recipe)
        self.recipe = recipe
        # What the terminal row records about the train manifest the run read
        # (`LedgerRow.train_manifest_sha256`, `.val_without_train`). Validated here for the
        # same reason as `recipe`: refused at construction, not once the run is spent.
        LedgerRow._validate_train_manifest_sha256(train_manifest_sha256)
        LedgerRow._validate_val_without_train(val_without_train)
        self.train_manifest_sha256 = train_manifest_sha256
        self.val_without_train = val_without_train
        if cost is None and self.env.device not in CostEstimate.LOCAL_DEVICES:
            # The GH200 case, made impossible rather than discouraged: 13 rung 0 rows
            # recorded cost_usd 0.0 for real GPU hours because nothing required a rate.
            # `cost=None` is how a local run says "nothing is billed here"; on hardware paid
            # for by the hour it is an omission, and an omission that reads as $0.00 is
            # indistinguishable from a measured zero. Refused at construction, because
            # refusing in `_finish` would refuse once the hour had already been spent and
            # would take the row down with it.
            raise ValueError(
                f"device {self.env.device!r} is not one of "
                f"{sorted(CostEstimate.LOCAL_DEVICES)}, so this run is billed by the hour "
                "and its row cannot omit the cost. Pass the CostEstimate the run was gated "
                "on (RunControl.cost), or CostEstimate.for_device(...) -- which prices a "
                "local device at zero and refuses to invent a rate for anything else"
            )

        # The invoking tool, so `__enter__` can pin the code BEFORE the work starts.
        # Every tool used to record `code_that_ran` at the end of its training block, which
        # meant a run that died never recorded it: `_on_signal` writes the row immediately,
        # and the digest was not among the metrics yet. That is
        # GAP-LEDGER-A-KILLED-RUN-LOSES-ITS-PROVENANCE, found on a real row --
        # gh200-commitpackft-2026-09-22.jsonl, an ft run terminated by SIGTERM with
        # `code_that_ran: None`. Precisely the runs that ended abnormally, whose
        # circumstances most need pinning, were the ones pinned only by `code_commit` --
        # which on the rented box is a permanently `-dirty` string that distinguishes
        # nothing. The digest never depends on the outcome, so there was never a reason to
        # compute it late.
        self.entry_point = None if entry_point is None else Path(entry_point)

        # What the `started` row says the run was entitled to: the cap it was launched under
        # (the `CostEstimate`'s own cap unless the caller states another) and the
        # preregistration it belongs to. Stated here, validated here, because the row they
        # land on is written before any work and cannot be corrected after.
        if run_cap_s is not None and not (math.isfinite(run_cap_s) and run_cap_s > 0):
            raise ValueError(
                f"run_cap_s must be a positive finite number of seconds, got {run_cap_s!r}")
        self.run_cap_s: float | None = (
            run_cap_s if run_cap_s is not None
            else (None if cost is None else float(cost.cap.cap_s))
        )
        self.registration_id = (
            registration_id if registration_id is not None
            else os.environ.get(REGISTRATION_ID_ENV) or None
        )
        self.started_row: LedgerRow | None = None
        #: The decision record a ft/eval row is stamped as launched under; the repo's own
        #: unless the caller names the record it is judged under.
        self.decision_record_path = (
            None if decision_record_path is None else Path(decision_record_path)
        )

        self.metrics: dict[str, TriState] = {}
        self.controls: dict[str, TriState] = {}
        self.gates: dict[str, TriState] = {}
        self.noul_rate: TriState = NotRun(reason="noul rate not computed by this run")

        self._t0 = 0.0
        self._killed = False
        self._prev_handlers: dict[int, Any] = {}
        self.row: LedgerRow | None = None

    # -- recording -------------------------------------------------------

    def metric(self, name: str, value: TriState) -> None:
        self.metrics[name] = value

    def control(self, name: str, value: TriState) -> None:
        self.controls[name] = value

    def gate(self, name: str, value: TriState) -> None:
        self.gates[name] = value

    def measured(self, wall_clock_s: float) -> None:
        """State the duration this run measured, from **inside** the block.

        ``wall_clock_s`` is a constructor argument because most callers know the duration
        before the recorder exists -- they time the work, then open a recorder to report it.
        A recorder that WRAPS its work cannot do that, and wrapping is the only arrangement
        in which a killed run still writes a row: the guarantee in this class's docstring is
        a property of the block, so work done outside it is work whose death goes
        unrecorded.

        The two paths then differ exactly as they should. A run that reaches this line
        reports the duration it measured, under ``wall_clock_source="caller"`` -- the same
        quantity it would have passed to the constructor, so rows do not change meaning. A
        run that dies first falls back to the recorder's own lifetime under ``"recorder"``,
        which is what it was billed for, and the two are distinguishable in the row by that
        field alone.

        Refused after the row is written, where it changes nothing; refused a second time,
        because a recorder told twice keeps only the last, which is how a per-seed duration
        silently becomes one seed's.
        """
        if self.row is not None:
            raise ValueError(
                "measured() after the row is written changes nothing: the duration is read "
                "at _finish, which has already run"
            )
        if not _is_measured_duration(wall_clock_s):
            raise ValueError(
                f"wall_clock_s={wall_clock_s!r} is not a measured duration: pass a finite, "
                "non-negative number of seconds"
            )
        if self.wall_clock_s is not None:
            raise ValueError(
                f"this run's duration was already stated as {self.wall_clock_s!r}s. A "
                "recorder that is told twice records only the last figure, which is how a "
                "loop's total becomes its final iteration's"
            )
        self.wall_clock_s = float(wall_clock_s)

    def _fill_unreported(self) -> None:
        """Anything the run never reported is `not_run`, explicitly.

        Without this, a gate the run forgot is simply absent, and a reader has to
        infer whether it was skipped or passed. Absence is made explicit here so
        promotion sees a `NotRun` and refuses, rather than seeing nothing.
        """
        for gate in REQUIRED_GATES:
            self.gates.setdefault(
                gate, NotRun(reason=f"gate {gate!r} was never evaluated by this run")
            )
        for ctl in REQUIRED_CONTROLS:
            self.controls.setdefault(
                ctl, NotRun(reason=f"control {ctl!r} was never evaluated by this run")
            )

    def _quick_if_truncated(self) -> None:
        """Rule 8's "truncated schedule", from the row's own evidence, at the moment it is written.

        A training loop's recorder is built BEFORE the loop runs -- it has to be, to write a
        row for a run that dies -- so the caller cannot know yet whether the schedule will
        finish, and the flag it passes can only say what was known at launch. The loop
        records ``train.termination`` inside the block, so this is the first point at which
        the answer exists. ``promotion_verdict`` already derives the same fact at read time;
        this puts it in the row as well, so every reader of ``quick`` sees it and the
        campaign's go/no-go (which reads ``quick``) cannot promote a capped run.

        Only ever sets ``quick``; it never clears it (rule 2). Anything but a ``Ran``
        ``steps_exhausted`` counts as truncated -- a ``NotRun`` termination is a schedule
        nobody can show finished. A training row with no termination at all is left to
        ``promotion_verdict``, which already refuses it, and to ``status``.
        """
        if self.run_kind not in TRAINING_RUN_KINDS:
            return
        termination = self.metrics.get("train.termination")
        if termination is None:
            return
        if isinstance(termination, Ran) and termination.value == "steps_exhausted":
            return
        said = termination.value if isinstance(termination, Ran) else "not_run"
        reason = (
            f"train.termination is {said!r}, not 'steps_exhausted': the schedule did not run "
            "to its end, which rule 8 calls a truncated schedule"
        )
        self.quick = True
        self.quick_reason = f"{self.quick_reason}; {reason}" if self.quick_reason else reason

    # -- lifecycle -------------------------------------------------------

    def _on_signal(self, signum: int, frame: types.FrameType | None) -> None:
        self._killed = True
        self._finish("killed", f"received {signal.Signals(signum).name}")
        # Restore and re-raise so the process still dies the way the caller expects.
        for sig, handler in self._prev_handlers.items():
            signal.signal(sig, handler)
        os.kill(os.getpid(), signum)

    def __enter__(self) -> Self:
        self._t0 = time.monotonic()
        # FIRST, before the digest and before the handlers: SIGKILL cannot be caught, so the
        # signal path below can never be the whole answer to "a killed run writes a row".
        # memguard SIGTERMs a process over 32 GiB and SIGKILLs it 10 s later; a run that was
        # busy in a long native call never reaches `_on_signal`, and left nothing at all
        # (GAP-MAC-A-SIGKILLED-RUN-LEAVES-NO-ROW). This row is what `reconcile_orphan_started_rows`
        # finds. If it cannot be written the run does not start: a run that could not say
        # it began could not say it ended either.
        self.started_row = self.ledger.append(self._started_row())
        self.metric(
            LIFECYCLE_STARTED_ROW,
            Ran(passed=True, value=self.started_row.row_id,
                detail="the `started` row this row terminates"),
        )
        if self.run_kind in RESULT_RUN_KINDS:
            # The decision record this run is launched under, read now and not at the end: the
            # ordering gate (`decision_record_before_results`) asks whether that record was
            # committed before the results, and "now" is the last moment that is certainly so.
            for name, state in decision_record_evidence(self.decision_record_path).items():
                self.metric(name, state)
        if self.entry_point is not None:
            # First, before the handlers are even installed. A digest computed here is on
            # the row whether the block completes, raises, or is killed mid-step.
            self.metric(
                CODE_THAT_RAN,
                what_ran_state(self.repo / "python" / "qd_train", self.entry_point),
            )
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                self._prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._on_signal)
            except ValueError:
                # Not on the main thread; the with-block's finally still writes a row.
                pass
        return self

    def _started_row(self) -> LedgerRow:
        """The row appended before any work: who is running, since when, under what cap.

        A row of its own status, ``started``, with the evidence in ``lifecycle.*`` metrics (so
        the row schema is unchanged). It carries no gates or controls: it asserts nothing about
        results, and promotion ignores it once a terminal row names it and refuses on it while
        none does.
        """
        run_id = str(uuid.uuid4())
        started_at = datetime.now(UTC).isoformat()

        def stated(value: float | int | str | None, what: str) -> TriState:
            if value is None:
                return NotRun(reason=f"{what} was not supplied to this run's recorder")
            return Ran(passed=True, value=value)

        return LedgerRow(
            row_id=str(uuid.uuid4()),
            written_at=started_at,
            prev_row_hash=None,  # set by Ledger.append
            protocol=self.protocol,
            run_kind=self.run_kind,
            status="started",
            # What the run was started as: a run constructed quick says so from its first row
            # (a registration that requires every row quick reads this one too). Truncation
            # marks the terminal row quick later; the started row cannot know it yet.
            quick=self.quick,
            quick_reason=self.quick_reason if self.quick else None,
            code_commit=_git_commit(self.repo, writing=self.ledger.path),
            env=self.env,
            metrics={
                LIFECYCLE_RUN_ID: Ran(passed=True, value=run_id),
                LIFECYCLE_PID: Ran(passed=True, value=os.getpid()),
                LIFECYCLE_HOST: Ran(passed=True, value=socket.gethostname()),
                LIFECYCLE_STARTED_AT: Ran(passed=True, value=started_at),
                LIFECYCLE_REGISTRATION: stated(self.registration_id, "a registration id"),
                LIFECYCLE_CAP_S: stated(self.run_cap_s, "an intended cap"),
                LIFECYCLE_USD_PER_HOUR: Ran(
                    passed=True,
                    value=0.0 if self.cost is None else self.cost.usd_per_hour,
                ),
            },
            noul_rate=NotRun(reason="a started row measures nothing"),
            controls={},
            gates={},
            wall_clock_s=0.0,
            wall_clock_source="unrecorded",
            cost_usd=0.0,
            notes="started; no terminal row yet",
            recipe=self.recipe,
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> bool:
        for sig, handler in self._prev_handlers.items():
            # The same ValueError __enter__ tolerates: off the main thread the
            # restore is refused, which is no reason to fail an exit that still
            # has a row to write.
            with contextlib.suppress(ValueError):
                signal.signal(sig, handler)
        if self.row is not None:
            return False  # already written by the signal path
        if exc_type is None:
            self._finish("completed", "")
        elif issubclass(exc_type, KeyboardInterrupt):
            self._finish("killed", "KeyboardInterrupt")
        else:
            self._finish("failed", f"{exc_type.__name__}: {exc}")
        return False  # never suppress

    def _finish(self, status: Status, detail: str) -> None:
        if self.row is not None:
            return
        self._fill_unreported()
        self._quick_if_truncated()
        # `self.wall_clock_s` is the caller saying it measured the run itself. Only the
        # caller can know: a recorder entered after the work times the reporting, not the
        # run, and cannot tell the difference from the inside.
        wall = (
            self.wall_clock_s
            if self.wall_clock_s is not None
            else max(0.0, time.monotonic() - self._t0)
        )
        note = self.notes if not detail else (f"{self.notes} | {detail}" if self.notes else detail)
        self.row = self.ledger.append(
            LedgerRow(
                row_id=str(uuid.uuid4()),
                written_at=datetime.now(UTC).isoformat(),
                prev_row_hash=None,  # set by Ledger.append
                protocol=self.protocol,
                run_kind=self.run_kind,
                status=status,
                quick=self.quick,
                quick_reason=self.quick_reason,
                code_commit=_git_commit(self.repo, writing=self.ledger.path),
                env=self.env,
                metrics=self.metrics,
                noul_rate=self.noul_rate,
                controls=self.controls,
                gates=self.gates,
                wall_clock_s=wall,
                wall_clock_source="recorder" if self.wall_clock_s is None else "caller",
                # From the same object that gated the launch, not a duplicate float beside
                # it. trainer.py already computed exactly this and put it in TrainResult
                # rather than the row, so the correct number existed and was discarded.
                cost_usd=0.0 if self.cost is None else self.cost.cost_for(wall),
                notes=note,
                recipe=self.recipe,
                val_without_train=self.val_without_train,
                train_manifest_sha256=self.train_manifest_sha256,
            )
        )


# ---------------------------------------------------------------------------
# Run lifecycle: a started row, a terminal row, and the reconciliation between them.
#
# `RunRecorder` writes a row on every exit a process can observe. SIGKILL is not one: it
# cannot be caught, and memguard (which SIGTERMs a process over 32 GiB and SIGKILLs it 10 s
# later, leaving no log) uses it. So the recorder writes a `started` row first, every row
# that ends a run names it (`lifecycle.started_row_id`), and the ledger is therefore able to
# say which runs began and never ended. `reconcile_orphan_started_rows` is the only writer of
# the row for a run that cannot write its own.
# ---------------------------------------------------------------------------

#: ``(pid, host) -> alive``. ``None`` is "cannot tell" (a pid on another host): never read as
#: alive and never as dead.
Liveness = Callable[[int, str], bool | None]


def process_liveness(pid: int, host: str) -> bool | None:
    """Whether ``pid`` is alive on this host; ``None`` for a pid on any other host."""
    if host != socket.gethostname():
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # it exists, and is somebody else's
    return True


def _metric_value(row: LedgerRow, name: str) -> float | int | str | None:
    state = row.metrics.get(name)
    return state.value if isinstance(state, Ran) else None


def terminated_started_ids(rows: Sequence[LedgerRow]) -> frozenset[str]:
    """The ``row_id`` of every started row that some other row names as the one it ends."""
    return frozenset(
        str(v)
        for r in rows
        if r.status != "started" and (v := _metric_value(r, LIFECYCLE_STARTED_ROW)) is not None
    )


@dataclass(frozen=True, slots=True)
class OrphanStartedRow:
    """A ``started`` row with no terminal row, and what is known about the process."""

    row: LedgerRow
    pid: int | None
    host: str | None
    age_s: float
    cap_s: float | None
    #: ``"gone"`` (reconcile writes a killed row), ``"in_flight"`` (pid alive), or
    #: ``"unverifiable"`` (another host, still inside its cap + grace).
    verdict: str
    why: str


def find_orphan_started_rows(
    rows: Sequence[LedgerRow], now: datetime, liveness: Liveness,
    *, grace_s: float = ORPHAN_GRACE_S,
) -> list[OrphanStartedRow]:
    """Every started row nothing terminates, judged ``gone``, ``in_flight`` or ``unverifiable``.

    ``gone`` is a dead pid on this host, or a pid that cannot be checked and a run older than
    its stated cap plus ``grace_s``. A live pid is never ``gone`` however old: a recycled pid
    would otherwise make a long-dead run read as running for ever, but writing a killed row
    under a live process would be worse, so an overdue live pid says so in ``why`` and stays
    ``in_flight`` for a human to read.
    """
    if grace_s < 0 or not math.isfinite(grace_s):
        raise ValueError(f"grace_s must be a non-negative finite number, got {grace_s!r}")
    done = terminated_started_ids(rows)
    out: list[OrphanStartedRow] = []
    for r in rows:
        if r.status != "started" or r.row_id in done:
            continue
        raw_pid = _metric_value(r, LIFECYCLE_PID)
        pid = int(raw_pid) if isinstance(raw_pid, int | float) and not isinstance(raw_pid, bool) \
            else None
        host = _metric_value(r, LIFECYCLE_HOST)
        host = host if isinstance(host, str) else None
        raw_cap = _metric_value(r, LIFECYCLE_CAP_S)
        cap = float(raw_cap) if isinstance(raw_cap, int | float) else None
        began = datetime.fromisoformat(r.written_at)
        age = max(0.0, (now - began).total_seconds())
        alive = None if pid is None or host is None else liveness(pid, host)
        overdue = cap is not None and age > cap + grace_s
        if alive is False:
            verdict, why = "gone", f"pid {pid} on {host} is not running"
        elif alive is True:
            verdict = "in_flight"
            why = f"pid {pid} on {host} is alive" + (
                f", but {age:.0f}s old against a cap of {cap:g}s: a recycled pid, or an overdue run"
                if overdue else ""
            )
        elif overdue:
            verdict = "gone"
            why = (f"pid {pid} on {host} cannot be checked from here and the run is "
                   f"{age:.0f}s old against a cap of {cap:g}s (+{grace_s:g}s grace)")
        else:
            verdict = "unverifiable"
            why = f"pid {pid} on {host} cannot be checked from here and the run is inside its cap"
        out.append(OrphanStartedRow(r, pid, host, age, cap, verdict, why))
    return out


def _killed_row_for(orphan: OrphanStartedRow) -> LedgerRow:
    """The terminal row for a run that could not write one: ``killed``, every gate not_run."""
    started = orphan.row
    unwritten = NotRun(reason=ORPHAN_REASON)
    elapsed = orphan.age_s if orphan.cap_s is None else min(orphan.age_s, orphan.cap_s)
    rate = _metric_value(started, LIFECYCLE_USD_PER_HOUR)
    metrics: dict[str, TriState] = {
        LIFECYCLE_STARTED_ROW: Ran(passed=True, value=started.row_id,
                                   detail="the `started` row this row terminates"),
        LIFECYCLE_ELAPSED_UPPER_S: Ran(
            passed=True, value=elapsed,
            detail="an UPPER bound on the run's duration (its end was not observed), not a "
                   "measurement: the lesser of its age and its cap"),
    }
    if isinstance(rate, int | float):
        metrics[LIFECYCLE_COST_UPPER_USD] = Ran(
            passed=True, value=rate * elapsed / 3600.0,
            detail="an UPPER bound on what the run cost, not a measurement; `cost_usd` on "
                   "this row is 0.0 because nothing was measured")
    return LedgerRow(
        row_id=str(uuid.uuid4()),
        written_at=datetime.now(UTC).isoformat(),
        prev_row_hash=None,  # set by Ledger.append
        protocol=started.protocol,
        run_kind=started.run_kind,
        status="killed",
        quick=True,
        quick_reason=ORPHAN_REASON,
        code_commit=started.code_commit,
        env=started.env,
        metrics=metrics,
        noul_rate=unwritten,
        controls={c: unwritten for c in REQUIRED_CONTROLS},
        gates={g: unwritten for g in REQUIRED_GATES},
        wall_clock_s=0.0,
        wall_clock_source="unrecorded",
        cost_usd=0.0,
        notes=f"{ORPHAN_REASON} | {orphan.why} | reconciled from started row {started.row_id}",
        recipe=started.recipe,
    )


def reconcile_orphan_started_rows(
    ledger: Ledger, now: datetime, liveness: Liveness = process_liveness,
    *, grace_s: float = ORPHAN_GRACE_S,
) -> list[LedgerRow]:
    """Append a ``killed`` row for every started row whose process is gone; return them.

    Append-only: nothing already written is touched, so the chain verifies after. Idempotent:
    the killed row names the started row it terminates, so a second pass finds nothing. The
    read-judge-append runs under a lock of its own beside the ledger, so two reconcilers
    cannot both write one run's row. Only ``gone`` runs are written; ``in_flight`` and
    ``unverifiable`` ones are left for :func:`find_orphan_started_rows` to report.
    """
    lock_path = ledger.path.with_name(ledger.path.name + ".reconcile.lock")
    fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT, 0o644)
    written: list[LedgerRow] = []
    try:
        ledger._take_write_lock(fd, 60.0)
        for orphan in find_orphan_started_rows(
            ledger.rows(include_started=True), now, liveness, grace_s=grace_s
        ):
            if orphan.verdict == "gone":
                written.append(ledger.append(_killed_row_for(orphan)))
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    return written



# ---------------------------------------------------------------------------
# The recording path.
#
# `run_kind: "build"` made an honest row possible. It did not make one easy, and
# the measured result was that nobody wrote one: `ledger/` stayed empty while
# four lanes printed command output into their handoffs and flagged that repo
# rule 5 was unsatisfied. Between the run kind and a written row sat a Protocol,
# an Environment, a Ledger, a RunRecorder, two harnesses' output formats, and a
# judgement call about what a suite that never launched should look like. Every
# one of those is a place to get it wrong, and all of them together are more
# work than pasting a terminal line.
#
# So the path below is one command. Everything here exists to make the honest
# row the cheap one.
# ---------------------------------------------------------------------------


class SuiteFailure(RuntimeError):
    """At least one recorded suite ran and failed. Carried into the row's notes."""


# A suite gets this long before it is killed and recorded as not-run. Bounded
# because an unbounded wait turns "the ledger records every run" into "the lane
# hangs and records nothing".
DEFAULT_SUITE_TIMEOUT_S = 1800.0

# Captured output is capped and the *tail* is kept: every harness here prints its
# summary last. Without a cap a runaway suite's output is an unbounded allocation
# inside the thing whose job is to survive the run.
MAX_CAPTURED_OUTPUT_BYTES = 8 * 1024 * 1024

# How much of the output tail a row's `detail` may carry. The row is a record,
# not a log; the full output belongs to the terminal that produced it.
MAX_DETAIL_CHARS = 240


@dataclass(frozen=True, slots=True)
class SuiteCounts:
    """What a harness said it did, in the three buckets a coverage pair needs.

    ``ran_ok`` and ``ran_failed`` executed. ``not_run`` was collected and did
    not: skipped, ignored, deselected, filtered out. Keeping that third bucket
    separate is the whole point — it is the difference between ``344/344`` and
    ``12/344``, and a run whose collection silently shrank shows up as the
    second rather than as a smaller, cleaner-looking pass count.
    """

    ran_ok: int
    ran_failed: int
    not_run: int
    # False when the harness said it stopped before reaching the end of the run.
    # The tests in binaries cargo never built, or in files pytest never reached
    # after `-x`, are not `ignored` and not `skipped` — the harness does not
    # mention them at all. Summing what it printed then yields n == n_total for a
    # run that covered a fraction of the suite. Found on the first real row, not
    # by reasoning: `coverage=301/301` against a 347-test baseline.
    collection_complete: bool = True

    def __post_init__(self) -> None:
        for name in ("ran_ok", "ran_failed", "not_run"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(f"SuiteCounts.{name} must be a non-negative int, got {v!r}")
        if not isinstance(self.collection_complete, bool):
            raise TypeError("SuiteCounts.collection_complete must be bool")

    @property
    def n(self) -> int:
        """Tests that executed."""
        return self.ran_ok + self.ran_failed

    @property
    def n_total(self) -> int:
        """Tests that were collected."""
        return self.n + self.not_run

    def as_tristate(self, *, exit_code: int, detail: str = "") -> Ran:
        """A suite that reported counts. ``passed`` needs both signals.

        A harness can exit non-zero having reported zero failures — a collection
        error, a plugin that blew up during teardown, a linker failure after the
        tests themselves were fine. Trusting the counts alone would record that
        as green, so the exit code has a veto.

        When the run was cut short, the counts survive and the **coverage pair
        does not**. ``n``/``n_total`` is a claim about the whole eligible
        population, and nobody measured that population: the harness stopped
        before it knew. ``Ran`` carries the pair together or not at all, so
        dropping it is exactly right — ``is_complete_coverage`` then answers
        False and ``coverage_str()`` says "coverage unstated", which is the
        truth. Keeping ``value`` keeps what *was* measured.
        """
        passed = exit_code == 0 and self.ran_failed == 0
        if self.collection_complete:
            return Ran(
                passed=passed,
                value=self.ran_ok,
                n=self.n,
                n_total=self.n_total,
                detail=detail[:MAX_DETAIL_CHARS],
            )
        note = (
            f"run aborted before the end: {self.n} test(s) reported, total eligible never "
            f"established, so coverage is unstated rather than {self.n}/{self.n_total}"
        )
        return Ran(
            passed=passed,
            value=self.ran_ok,
            detail=f"{note}. {detail}"[:MAX_DETAIL_CHARS],
        )


# `cargo test` prints one of these per test binary, not one per invocation, and
# the last one is usually the doc-tests' `0 passed`. A parser that reads only the
# final line reports zero for a green workspace — wrong in the direction that
# looks harmless, which is the direction nobody re-checks.
_CARGO_RESULT_RE = re.compile(
    r"^test result:\s+\S+\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;"
    r"\s+(\d+)\s+measured;\s+(\d+)\s+filtered out",
    re.MULTILINE,
)

# pytest's summary line, with or without the `=` banner: "1104 passed, 7 skipped
# in 29.02s". Matched by requiring a duration on the same line, so a count that
# happens to appear in a test's own output is not mistaken for the summary.
_PYTEST_DURATION_RE = re.compile(r"\bin\s+\d+(?:\.\d+)?s\b")
_PYTEST_TOKEN_RE = re.compile(
    r"(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b"
)

# Each harness's own announcement that it stopped early. Detected rather than
# inferred: a count that looks small and a run that was cut short are different
# facts, and only the harness knows which one happened.
_CARGO_ABORT_RE = re.compile(
    r"^error: (test failed, to rerun pass|could not compile|build failed)", re.MULTILINE
)
_PYTEST_ABORT_RE = re.compile(r"stopping after \d+ failures?|Interrupted:", re.IGNORECASE)


def parse_cargo_test_output(text: str) -> SuiteCounts | None:
    """Sum every `test result:` line, or return ``None`` if there were none.

    ``None`` rather than zeroes: an empty workspace really can report zero of
    everything, so a parser that returns zeroes when it simply did not recognise
    the output has manufactured a measurement its caller cannot distinguish from
    a real one. A compile failure produces no summary at all, and that is the
    case this distinction exists for.
    """
    matches = _CARGO_RESULT_RE.findall(text)
    if not matches:
        return None
    ran_ok = ran_failed = not_run = 0
    for passed, failed, ignored, _measured, filtered in matches:
        ran_ok += int(passed)
        ran_failed += int(failed)
        # `ignored` and `filtered out` were collected and did not execute.
        # `measured` is a bench figure, not a test, and is counted nowhere.
        not_run += int(ignored) + int(filtered)
    return SuiteCounts(
        ran_ok=ran_ok,
        ran_failed=ran_failed,
        not_run=not_run,
        # cargo's default is fail-fast: it stops after the first failing test
        # binary and never builds the rest, so the tests in them appear in no
        # summary line at all.
        collection_complete=_CARGO_ABORT_RE.search(text) is None,
    )


def parse_pytest_output(text: str) -> SuiteCounts | None:
    """The last summary line pytest printed, or ``None``.

    ``xpassed`` and ``xfailed`` executed, so they count as run. ``deselected``
    and ``skipped`` were collected and did not, so they widen ``n_total`` — a
    `-k` filter is then visible in the row instead of shrinking the denominator
    out of sight.
    """
    candidate: str | None = None
    for line in text.splitlines():
        if _PYTEST_DURATION_RE.search(line) and _PYTEST_TOKEN_RE.search(line):
            candidate = line
    if candidate is None:
        return None
    ran_ok = ran_failed = not_run = 0
    for count, word in _PYTEST_TOKEN_RE.findall(candidate):
        value = int(count)
        if word in ("passed", "xpassed", "xfailed"):
            ran_ok += value
        elif word in ("failed", "error", "errors"):
            ran_failed += value
        else:  # skipped, deselected
            not_run += value
    return SuiteCounts(
        ran_ok=ran_ok,
        ran_failed=ran_failed,
        not_run=not_run,
        # `-x` and a collection error both leave the rest of the suite
        # unmentioned rather than reported as skipped.
        collection_complete=_PYTEST_ABORT_RE.search(text) is None,
    )


SUITE_PARSERS: dict[str, Callable[[str], SuiteCounts | None]] = {
    "cargo": parse_cargo_test_output,
    "pytest": parse_pytest_output,
}


def _parse_counts(text: str, parser: str) -> SuiteCounts | None:
    if parser == "auto":
        for fn in SUITE_PARSERS.values():
            counts = fn(text)
            if counts is not None:
                return counts
        return None
    try:
        return SUITE_PARSERS[parser](text)
    except KeyError:
        raise ValueError(
            f"unknown parser {parser!r}; known: {['auto', *sorted(SUITE_PARSERS)]}"
        ) from None


# Shell operators, as shlex tokenizes them when `punctuation_chars` is on.
_SHELL_OPERATORS = frozenset({"|", "||", "&", "&&", ";", ";;", "<", ">", ">>", "<<", "(", ")"})


def parse_command(text: str) -> tuple[str, ...]:
    """Split a command string into argv, refusing anything that needs a shell.

    Suites are run without a shell, so a pipeline here would not pipe: `cargo
    test --workspace | tail -5` would hand cargo `|` as a test-name filter and
    cargo would exit 0 having run nothing. That is a green row for a run that
    did not happen, which is the precise failure this module exists to prevent —
    and it is the same trap this repo's own harness notes call out ("never pipe
    a command whose exit code you need"). Refused loudly instead.
    """
    lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        argv = tuple(lexer)
    except ValueError as exc:  # unbalanced quotes
        raise ValueError(f"could not split command {text!r}: {exc}") from exc
    if not argv:
        raise ValueError("empty command: a suite needs something to run")
    operators = [tok for tok in argv if tok in _SHELL_OPERATORS]
    if operators:
        raise ValueError(
            f"command {text!r} contains the shell pipeline/redirect operator(s) "
            f"{operators}, and suites are run without a shell. A pipeline would swallow the "
            "exit code and a redirect would hide the output this recorder parses; either way "
            "the row would describe a run that did not happen. Record the bare command."
        )
    return argv


@dataclass(frozen=True, slots=True)
class SuiteOutcome:
    """One suite, as run. ``result`` is what goes into the row."""

    name: str
    command: tuple[str, ...]
    exit_code: int | None
    duration_s: float
    result: TriState
    output_tail: str


def run_suite(
    name: str,
    command: Sequence[str],
    *,
    cwd: str | os.PathLike[str],
    timeout_s: float = DEFAULT_SUITE_TIMEOUT_S,
    parser: str = "auto",
    max_output_bytes: int = MAX_CAPTURED_OUTPUT_BYTES,
) -> SuiteOutcome:
    """Run one suite and classify what came back. Four outcomes, deliberately.

    * **could not be launched** -> ``NotRun``. No binary, no result. Recording a
      zero here is how a missing toolchain becomes a clean sweep.
    * **timed out** -> ``NotRun``. A suite that was cut off produced no result;
      it did not produce a bad one.
    * **counts parsed** -> ``Ran``, with the coverage pair and the exit code's
      veto (see :meth:`SuiteCounts.as_tristate`).
    * **no counts** -> it depends on the exit code, and the asymmetry is the
      point. Non-zero with no summary is a command that ran and failed — a
      compile error is a real failure and calling it "not run" would let a
      broken build sit in the record as "nothing was measured here". Zero with
      no summary is the dangerous shape: pytest exits 0 on "no tests ran" under
      some configurations, so a pass with no counts cannot be told from a suite
      that collected nothing, and it is recorded as ``NotRun``.
    """
    command = tuple(command)
    if not command:
        raise ValueError(f"suite {name!r} has no command")
    if timeout_s <= 0:
        raise ValueError(f"suite {name!r}: timeout_s must be positive, got {timeout_s!r}")
    if max_output_bytes <= 0:
        raise ValueError(f"suite {name!r}: max_output_bytes must be positive")
    if parser != "auto" and parser not in SUITE_PARSERS:
        raise ValueError(f"unknown parser {parser!r}; known: {['auto', *sorted(SUITE_PARSERS)]}")

    t0 = time.monotonic()
    try:
        # argv, never a shell: see parse_command for why that is load-bearing. Its own
        # session, so a timeout can kill the suite's whole process group: `cargo test`'s
        # binaries are its children, and killing cargo alone left them running with the
        # output pipe open.
        proc = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        return SuiteOutcome(
            name=name,
            command=command,
            exit_code=None,
            duration_s=time.monotonic() - t0,
            result=NotRun(
                reason=f"suite {name!r} could not be launched ({command[0]!r}): "
                f"{type(exc).__name__}: {exc}"
            ),
            output_tail="",
        )

    chunks: list[bytes] = []

    def _drain() -> None:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                return
            chunks.append(chunk)
            if sum(len(c) for c in chunks) > max_output_bytes:
                tail = b"".join(chunks)[-max_output_bytes:]
                chunks.clear()
                chunks.append(tail)

    reader = threading.Thread(target=_drain, name=f"suite-{name}-reader", daemon=True)
    reader.start()

    def _kill_group() -> None:
        # The group id is the leader's pid (start_new_session). Only processes this call
        # started are in it; a child that left the group on purpose is not reached.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        # A process that ignores SIGKILL is the kernel's problem, not the
        # ledger's; the row already says the suite did not finish.
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=30)

    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group()
    except BaseException:
        # Its own session no longer receives the terminal's Ctrl-C, so an interrupt here
        # must take the suite down with it rather than leave it running unowned.
        _kill_group()
        raise
    reader.join(timeout=30)
    # Closing the pipe under a reader still blocked in read() raised ValueError in that
    # thread. A reader still alive here is a daemon holding a pipe some process outside
    # the group kept open; it is left to exit with the interpreter.
    if proc.stdout is not None and not reader.is_alive():
        proc.stdout.close()

    duration = time.monotonic() - t0
    text = b"".join(chunks).decode("utf-8", errors="replace")
    tail = text[-MAX_DETAIL_CHARS:]

    if timed_out:
        return SuiteOutcome(
            name=name,
            command=command,
            exit_code=proc.returncode,
            duration_s=duration,
            result=NotRun(
                reason=f"suite {name!r} timed out after {timeout_s:g}s and was killed; "
                "a suite that was cut off has no result"
            ),
            output_tail=tail,
        )

    exit_code = proc.returncode
    counts = _parse_counts(text, parser)
    if counts is not None:
        result: TriState = counts.as_tristate(
            exit_code=exit_code, detail=f"exit {exit_code}; {' '.join(command)}"
        )
    elif exit_code == 0:
        result = NotRun(
            reason=f"suite {name!r} exited 0 but its output held no parsable test summary "
            f"(parser {parser!r}); a pass with no counts cannot be told from a suite that "
            "collected nothing"
        )
    else:
        result = Ran(
            passed=False,
            detail=f"exit {exit_code}; no parsable test summary (parser {parser!r}) — "
            f"tail: {tail}"[:MAX_DETAIL_CHARS],
        )
    return SuiteOutcome(
        name=name,
        command=command,
        exit_code=exit_code,
        duration_s=duration,
        result=result,
        output_tail=tail,
    )


def record_build_run(
    *,
    ledger: Ledger,
    repo: str | os.PathLike[str],
    suites: Sequence[tuple[str, Sequence[str]]],
    toolchain: str,
    cwd: str | os.PathLike[str] | None = None,
    env: Environment | None = None,
    timeout_s: float = DEFAULT_SUITE_TIMEOUT_S,
    parser: str = "auto",
    quick: bool = False,
    quick_reason: str | None = None,
    notes: str = "",
) -> LedgerRow:
    """Run the suites, write one `build` row, and hand back the row to cite.

    The row is written on every exit path, including a suite that fails: a
    failed verification that leaves no row is indistinguishable from one that
    was never attempted, and this module exists to make that impossible. A
    failing suite therefore produces ``status='failed'`` and a returned row, not
    an exception — the caller decides what to do about the exit code, and the
    CLI below exits non-zero.
    """
    resolved = tuple((name, tuple(command)) for name, command in suites)
    if not resolved:
        raise ValueError("a build row records at least one suite; a row with none records nothing")
    names = [name for name, _ in resolved]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(
            f"duplicate suite name(s) {duplicates}: one metric key per suite, or the second "
            "result silently replaces the first"
        )
    for name, command in resolved:
        if not name.strip():
            raise ValueError("every suite needs a name; it becomes the metric key")
        if not command:
            raise ValueError(f"suite {name!r} has no command")

    commands = [shlex.join(command) for _, command in resolved]
    protocol = Protocol.for_build(commands=commands, toolchain=toolchain)
    recorder = RunRecorder(
        ledger,
        protocol=protocol,
        run_kind="build",
        repo=repo,
        env=env,
        # This recorder's block contains the suites, so its own lifetime IS the run's.
        wall_clock_s=None,
        # A build row is `make gates` on the machine the work is already being done on, so
        # the honest answer is a priced zero rather than an omitted one: `for_device`
        # returns zero for cpu and refuses to invent a rate for anything else, so if this
        # ever runs somewhere rented it fails loudly instead of recording $0.00.
        cost=CostEstimate.for_device(cap=WallClockCap(cap_s=BUILD_CAP_S), device="cpu"),
        # The same two things `Protocol.for_build` hashed. A build row's whole identity is
        # which commands ran on which toolchain, and until now the row carried the hash of
        # that and not the commands -- so "did the gates run the suite I think they did"
        # could only be answered by re-hashing candidates.
        recipe={"commands": commands, "toolchain": toolchain},
        quick=quick,
        quick_reason=quick_reason,
        notes=notes,
    )
    outcomes: list[SuiteOutcome] = []
    try:
        with recorder as rec:
            for name, command in resolved:
                outcome = run_suite(
                    name,
                    command,
                    cwd=cwd if cwd is not None else repo,
                    timeout_s=timeout_s,
                    parser=parser,
                )
                outcomes.append(outcome)
                rec.metric(f"suite.{name}", outcome.result)
            failed = [
                o.name for o in outcomes if isinstance(o.result, Ran) and not o.result.passed
            ]
            if failed:
                raise SuiteFailure(f"suite(s) ran and failed: {', '.join(failed)}")
    except SuiteFailure:
        # Swallowed on purpose: the failure is now *in the row*, which is the
        # record that matters. Re-raising would make the caller choose between
        # handling it and losing the row id it needs to cite.
        pass
    row = recorder.row
    if row is None:  # pragma: no cover - RunRecorder guarantees a row on every path
        raise LedgerChainError("RunRecorder exited without writing a row")
    return row


# ---------------------------------------------------------------------------
# CLI: the one command a lane runs.
# ---------------------------------------------------------------------------

# Exit codes are three, not two, for the same reason the tri-state is three: a
# suite that could not run must not leave the same trace as one that ran and
# passed, and `$?` is a trace.
EXIT_OK = 0
EXIT_SUITE_FAILED = 1
EXIT_SUITE_NOT_RUN = 3


def _split_suite_argument(raw: str) -> tuple[str, tuple[str, ...]]:
    name, sep, command = raw.partition("=")
    if not sep or not name.strip() or not command.strip():
        raise ValueError(f"--suite expects NAME=COMMAND, got {raw!r}")
    return name.strip(), parse_command(command)


def _cmd_record(args: argparse.Namespace) -> int:
    suites = [_split_suite_argument(raw) for raw in args.suite]
    ledger = Ledger(args.ledger)
    row = record_build_run(
        ledger=ledger,
        repo=args.repo,
        suites=suites,
        toolchain=args.toolchain,
        cwd=args.cwd or args.repo,
        timeout_s=args.timeout,
        parser=args.parser,
        quick=args.quick,
        quick_reason=args.quick_reason,
        notes=args.notes,
    )

    print(f"run_kind=build status={row.status} code_commit={row.code_commit}", file=sys.stderr)
    print(f"protocol_hash={row.protocol_hash}", file=sys.stderr)
    print(f"wall_clock_s={row.wall_clock_s:.2f} ledger={ledger.path}", file=sys.stderr)
    exit_code = EXIT_OK
    for name, _ in suites:
        result = row.metrics[f"suite.{name}"]
        if isinstance(result, NotRun):
            print(f"  suite.{name}: NOT RUN — {result.reason}", file=sys.stderr)
            exit_code = max(exit_code, EXIT_SUITE_NOT_RUN)
        else:
            verdict = "passed" if result.passed else "FAILED"
            print(
                f"  suite.{name}: {verdict} value={result.value} "
                f"coverage={result.coverage_str()}",
                file=sys.stderr,
            )
            if not result.passed:
                exit_code = EXIT_SUITE_FAILED
    # The row id, alone, on stdout: `ID=$(... record ...)` has to work.
    print(row.row_id)
    return exit_code


def _validate_sha256_field(key: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, str):
        if not _HEX64.fullmatch(value):
            raise ValueError(f"{key} must be 64 lowercase hex digits, got {value!r}")
        return
    if isinstance(value, Mapping):
        for sub_key, sub_val in value.items():
            if not isinstance(sub_key, str):
                raise ValueError(f"{key} map keys must be strings, got {sub_key!r}")
            if not isinstance(sub_val, str) or not _HEX64.fullmatch(sub_val):
                raise ValueError(
                    f"{key}[{sub_key!r}] must be 64 lowercase hex digits, got {sub_val!r}"
                )
        return
    raise ValueError(f"{key} must be a 64-hex string or mapping of strings, got {type(value)}")


@dataclass(frozen=True)
class JTrackRow:
    """Typed schema for J-track Rust/Colab ``append_row`` ledger rows (no ``protocol`` block).

    J-track ledgers record structured per-event rows keyed by ``kind`` (rather than the
    hash-chained ``LedgerRow`` format). This validator enforces the structural invariants
    shared by all committed J-track rows: non-empty ``kind``, absence of ``protocol``,
    valid ISO-8601 ``ts_utc``/``written_at`` when present, boolean ``quick`` when present,
    valid ``registration`` pin when present, and lowercase 64-hex digests on every
    ``*_sha256`` field.
    """

    kind: str
    ts_utc: str | None = None
    family: str | None = None
    run_id: str | None = None
    status: str | None = None
    quick: bool | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Self:
        if not isinstance(raw, Mapping):
            raise ValueError(f"J-track row must be a JSON object, got {type(raw).__name__}")
        if "protocol" in raw:
            raise ValueError("row carries 'protocol' and belongs to LedgerRow, not JTrackRow")
        kind = raw.get("kind")
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError(f"J-track row requires non-empty string 'kind', got {kind!r}")

        ts_utc = raw.get("ts_utc")
        if ts_utc is not None:
            if not isinstance(ts_utc, str) or not ts_utc.strip():
                raise ValueError(f"J-track row 'ts_utc' must be a non-empty string, got {ts_utc!r}")
            try:
                datetime.fromisoformat(ts_utc.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(
                    f"J-track row 'ts_utc' is not valid ISO-8601: {ts_utc!r}"
                ) from exc

        written_at = raw.get("written_at")
        if written_at is not None:
            if not isinstance(written_at, str) or not written_at.strip():
                raise ValueError(f"J-track row 'written_at' must be a string, got {written_at!r}")
            try:
                datetime.fromisoformat(written_at.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(
                    f"J-track row 'written_at' is not valid ISO-8601: {written_at!r}"
                ) from exc

        quick = raw.get("quick")
        if quick is not None and not isinstance(quick, bool):
            raise ValueError(f"J-track row 'quick' must be a bool, got {quick!r}")

        for opt_str_key in ("family", "run_id", "status"):
            val = raw.get(opt_str_key)
            if val is not None and (not isinstance(val, str) or not val.strip()):
                raise ValueError(
                    f"J-track row {opt_str_key!r} must be a non-empty string, got {val!r}"
                )

        reg = raw.get("registration")
        if reg is not None:
            if not isinstance(reg, Mapping):
                raise ValueError(f"J-track row 'registration' must be a mapping, got {reg!r}")
            reg_path = reg.get("path")
            reg_sha = reg.get("sha256")
            if not isinstance(reg_path, str) or not reg_path.strip():
                raise ValueError(
                    f"J-track row 'registration.path' must be a non-empty string, got {reg_path!r}"
                )
            if not isinstance(reg_sha, str) or not _HEX64.fullmatch(reg_sha):
                raise ValueError(
                    f"J-track row 'registration.sha256' must be 64 lowercase hex digits, "
                    f"got {reg_sha!r}"
                )

        for key, val in raw.items():
            if not isinstance(key, str):
                raise ValueError(f"J-track row keys must be strings, got {key!r}")
            if key.endswith("_sha256"):
                _validate_sha256_field(key, val)

        return cls(
            kind=kind,
            ts_utc=ts_utc,
            family=raw.get("family"),
            run_id=raw.get("run_id"),
            status=raw.get("status"),
            quick=quick,
            raw=dict(raw),
        )


def classify_ledger(path: Path) -> Literal["ledger_row", "jtrack"]:
    """Classify a JSONL ledger file as ``ledger_row`` or ``jtrack``.

    Refuses empty files, invalid JSON lines, and mixed-schema files where some rows
    carry ``protocol`` and others do not.
    """
    raw_lines = [ln for ln in path.read_bytes().splitlines() if ln.strip()]
    if not raw_lines:
        raise LedgerChainError(f"{path}: ledger file is empty")
    seen_protocol: bool | None = None
    for idx, raw_line in enumerate(raw_lines, start=1):
        try:
            obj = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LedgerChainError(f"{path}: line {idx}: not valid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise LedgerChainError(f"{path}: line {idx}: expected JSON object")
        has_protocol = "protocol" in obj
        if seen_protocol is None:
            seen_protocol = has_protocol
        elif seen_protocol != has_protocol:
            raise LedgerChainError(
                f"{path}: line {idx}: mixed LedgerRow and J-track schemas in one file"
            )
    return "ledger_row" if seen_protocol else "jtrack"


def validate_jtrack_ledger(path: Path) -> list[JTrackRow]:
    """Parse and validate every row of a J-track JSONL ledger file."""
    raw_lines = [ln for ln in path.read_bytes().splitlines() if ln.strip()]
    if not raw_lines:
        raise LedgerChainError(f"{path}: J-track ledger file is empty")
    rows: list[JTrackRow] = []
    for idx, raw_line in enumerate(raw_lines, start=1):
        try:
            obj = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LedgerChainError(f"{path}: line {idx}: not valid JSON: {exc}") from exc
        try:
            rows.append(JTrackRow.from_json(obj))
        except ValueError as exc:
            raise LedgerChainError(f"{path}: line {idx}: invalid J-track row: {exc}") from exc
    return rows


def verify_all_ledgers(ledger_dir: Path) -> tuple[int, int, int]:
    """Verify every ``*.jsonl`` ledger file under ``ledger_dir``.

    Returns ``(ledger_row_files, jtrack_files, total_rows)``.
    Raises ``LedgerChainError`` on the first broken chain or invalid row.
    """
    files = sorted(ledger_dir.glob("*.jsonl"))
    if not files:
        raise LedgerChainError(f"{ledger_dir}: no *.jsonl ledger files found")
    ledger_row_files = 0
    jtrack_files = 0
    total_rows = 0
    for path in files:
        schema = classify_ledger(path)
        if schema == "ledger_row":
            led = Ledger(path)
            led.verify_chain()
            ledger_row_files += 1
            total_rows += len(led.raw_lines())
        else:
            rows = validate_jtrack_ledger(path)
            jtrack_files += 1
            total_rows += len(rows)
    return ledger_row_files, jtrack_files, total_rows


def _verify_single_ledger(path: Path) -> int:
    try:
        schema = classify_ledger(path)
    except LedgerChainError as exc:
        print(f"SCHEMA ERROR in {path}: {exc}", file=sys.stderr)
        return 1
    if schema == "jtrack":
        try:
            rows = validate_jtrack_ledger(path)
        except LedgerChainError as exc:
            print(f"J-TRACK SCHEMA BROKEN in {path}: {exc}", file=sys.stderr)
            return 1
        print(f"j-track schema verifies: {len(rows)} row(s) in {path}")
        return 0
    ledger = Ledger(path)
    count = len(ledger.raw_lines())
    try:
        ledger.verify_chain()
    except LedgerChainError as exc:
        print(f"CHAIN BROKEN in {ledger.path} ({count} line(s)): {exc}", file=sys.stderr)
        return 1
    print(f"chain verifies: {count} row(s) in {ledger.path}")
    # A verified chain says nothing about runs that began and left no end: those are the
    # rows a SIGKILL never wrote. Gone ones FAIL this gate until `reconcile` records them;
    # ones that cannot be checked from here are NotRun, never a pass.
    orphans = find_orphan_started_rows(
        ledger.rows(include_started=True), datetime.now(UTC), process_liveness)
    gone = [o for o in orphans if o.verdict == "gone"]
    unknown = [o for o in orphans if o.verdict == "unverifiable"]
    for o in orphans:
        print(f"  started row {o.row.row_id} ({o.row.run_kind}, seed {o.row.protocol.seed}) "
              f"has no terminal row: {o.verdict}: {o.why}", file=sys.stderr)
    if gone:
        print(f"ORPHANED RUNS in {ledger.path}: {len(gone)} started row(s) whose process is "
              "gone and that no row terminates. Record them with "
              f"`python -m qd_train.ledger reconcile --ledger {ledger.path}`.", file=sys.stderr)
        return 1
    if unknown:
        print(f"NotRun: {len(unknown)} started row(s) cannot be checked from this host; "
              "that is not a pass.", file=sys.stderr)
        return EXIT_SUITE_NOT_RUN
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    if getattr(args, "all", False):
        ledger_dir: Path = args.ledger_dir
        if not ledger_dir.is_dir():
            print(
                f"NotRun: ledger-verify - directory {ledger_dir} does not exist.",
                file=sys.stderr,
            )
            return EXIT_SUITE_NOT_RUN
        files = sorted(ledger_dir.glob("*.jsonl"))
        if not files:
            print(f"NotRun: ledger-verify - no *.jsonl files under {ledger_dir}.", file=sys.stderr)
            return EXIT_SUITE_NOT_RUN
        worst = 0
        lr_count = 0
        jt_count = 0
        for path in files:
            rc = _verify_single_ledger(path)
            if rc == 1:
                worst = 1
            elif rc == EXIT_SUITE_NOT_RUN and worst == 0:
                worst = EXIT_SUITE_NOT_RUN
            if rc == 0:
                if classify_ledger(path) == "ledger_row":
                    lr_count += 1
                else:
                    jt_count += 1
        if worst == 0:
            print(
                f"all ledgers verify: {lr_count} LedgerRow + {jt_count} J-track "
                f"= {lr_count + jt_count} file(s) under {ledger_dir}"
            )
        return worst
    return _verify_single_ledger(args.ledger)


def _cmd_reconcile(args: argparse.Namespace) -> int:
    written = reconcile_orphan_started_rows(Ledger(args.ledger), datetime.now(UTC))
    for row in written:
        print(row.row_id)
    print(f"reconciled {len(written)} orphaned started row(s) in {args.ledger}", file=sys.stderr)
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    ledger = Ledger(args.ledger)
    for row in ledger.rows(include_started=True):
        if row.row_id == args.row_id:
            print(json.dumps(row.to_json(), indent=2, sort_keys=True))
            return 0
    print(f"no row {args.row_id!r} in {ledger.path}", file=sys.stderr)
    return 1


def _cmd_verdict(args: argparse.Namespace) -> int:
    ledger = Ledger(args.ledger)
    if args.kind == "avg":
        if args.row_id is None:
            print("--kind avg needs --row-id: the average's own eval row", file=sys.stderr)
            return 2
        verdict = ledger.promotion_verdict_avg(
            args.row_id, input_ledgers=[Ledger(p) for p in args.input_ledger],
            decisions_path=args.decisions,
        )
        print(str(verdict))
        return 0 if verdict.promoted else 1
    if args.input_ledger:
        print("--input-ledger is for --kind avg: a seed family is read from --ledger",
              file=sys.stderr)
        return 2
    family = args.seed_family
    if family is None:
        match = [r for r in ledger.rows() if r.row_id == args.row_id]
        if not match:
            print(f"no row {args.row_id!r} in {ledger.path}", file=sys.stderr)
            return 1
        family = match[0].protocol.hash_without_seed()
    verdict = ledger.promotion_verdict(family, decisions_path=args.decisions)
    print(str(verdict))
    return 0 if verdict.promoted else 1


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qd_train.ledger",
        description=(
            "The decision record. `record` runs a build-and-test verification and writes the "
            "row its numbers cite (repo rule 5)."
        ),
    )
    # `--ledger` hangs off every subcommand rather than off the top level, so
    # `record --ledger X` works. An option that is only legal before the verb is
    # an option people get wrong, and argparse rejects it with a usage dump that
    # reads like the command itself was wrong.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--ledger", type=Path, default=DEFAULT_LEDGER_PATH, help="JSONL path (default: %(default)s)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", parents=[common], help="run suites and write one `build` row")
    rec.add_argument(
        "--suite",
        action="append",
        required=True,
        metavar="NAME=COMMAND",
        help="a suite to run; repeatable. COMMAND is argv, not a shell line: no pipes, no "
        "redirects. NAME becomes the metric key `suite.NAME`.",
    )
    rec.add_argument(
        "--toolchain",
        required=True,
        help="what ran the suites, e.g. 'cargo 1.98.0 / python 3.14.7'. Hashed with the "
        "commands into recipe_hash: two build rows are comparable exactly when both match.",
    )
    rec.add_argument("--repo", type=Path, default=REPO_ROOT, help="repo whose HEAD the row records")
    rec.add_argument("--cwd", type=Path, default=None, help="where to run the suites")
    rec.add_argument(
        "--timeout", type=float, default=DEFAULT_SUITE_TIMEOUT_S, help="per-suite seconds"
    )
    rec.add_argument("--parser", choices=["auto", *sorted(SUITE_PARSERS)], default="auto")
    rec.add_argument(
        "--quick",
        action="store_true",
        help="this run was truncated or subsampled; requires --quick-reason",
    )
    rec.add_argument("--quick-reason", default=None)
    rec.add_argument("--notes", default="")
    rec.set_defaults(func=_cmd_record)

    ver = sub.add_parser(
        "verify", parents=[common], help="recompute the hash chain and report the first break"
    )
    ver.add_argument(
        "--all",
        action="store_true",
        help="verify every *.jsonl ledger file under --ledger-dir (both LedgerRow and J-track)",
    )
    ver.add_argument(
        "--ledger-dir",
        type=Path,
        default=REPO_ROOT / "ledger",
        help="directory to scan with --all (default: %(default)s)",
    )
    ver.set_defaults(func=_cmd_verify)

    rec_orphans = sub.add_parser(
        "reconcile", parents=[common],
        help="append a killed row for every started row whose process is gone",
    )
    rec_orphans.set_defaults(func=_cmd_reconcile)

    show = sub.add_parser("show", parents=[common], help="print one row by id")
    show.add_argument("--row-id", required=True)
    show.set_defaults(func=_cmd_show)

    verdict = sub.add_parser(
        "verdict", parents=[common], help="may a seed family promote a decision?"
    )
    group = verdict.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed-family", default=None, help="protocol hash without seed")
    group.add_argument(
        "--row-id", default=None,
        help="use this row's seed family; with --kind avg, the average's own eval row",
    )
    verdict.add_argument(
        "--kind", choices=("seeds", "avg"), default="seeds",
        help="seeds: three rows differing only in seed (default); avg: one averaged eval row "
        "and the ft rows it averaged",
    )
    verdict.add_argument(
        "--input-ledger", type=Path, action="append", default=[],
        help="--kind avg: a ledger holding the averaged ft rows; repeatable",
    )
    verdict.add_argument(
        "--decisions", type=Path, default=None,
        help="the human decisions record (default: docs/promotion-decisions.json)",
    )
    verdict.set_defaults(func=_cmd_verdict)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (ValueError, LedgerChainError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
