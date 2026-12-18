"""qd-mutate's labelled examples, converted into byte-space decisions for rung 0.

This is the seam between ``crates/qd-mutate`` (Rust, emits JSONL) and
:mod:`qd_train.byte_decider`. Every cross-language seam in this repo has produced a
"one name, two quantities" defect -- five of them so far -- so the conversions this module
performs are named, individually tested, and refuse rather than round.

## The three conversions, and which one is dangerous

**1. Wire field names.** ``LineSpan`` serialises as ``{start_line, end_line}``, not
``{start, end}``. ``crates/qd-mutate/src/span.rs`` says why at length: ``qd-runtime``'s
``SpanValue`` declares those two names with ``deny_unknown_fields``, so a row spelled
``{"start": ...}`` fails to deserialise on all three surfaces. :func:`parse_line_span`
accepts only the wire spelling.

**2. 1-based inclusive lines to 0-based offsets.** ``span`` is 1-based, inclusive on both
ends, over ``after`` -- the *post*-mutation text. Line ``k`` begins at the byte after the
``(k-1)``-th newline, which is ``line_starts(after)[k - 1]``. Mechanical, and tested.

**3. The phantom final line. This is the dangerous one.**

``span.rs``::

    pub fn total_lines(text: &str) -> u32 { line_of(text, text.len()) }

and ``line_of`` is *newline count plus one*. Its docstring is explicit: **"A file ending in
`\\n` has a phantom final line."** So qd-mutate believes ``b"a\\n"`` has **two** lines, while
:func:`qd_train.byte_context.line_starts` reports **one** -- because the second one has no
bytes and begins at ``len(text)``, one past the end.

That line is reachable, not hypothetical: ``span_from_byte_range`` computes
``line_of(text, start)``, and an edit appended at the very end of a file that ends in a
newline lands exactly there. A consumer that silently mapped it to the last real line would
train the span head to point at the wrong line every time an edit was appended at EOF, and
the loss would fall while doing it.

:func:`span_start_offset` raises :class:`PhantomFinalLine`. The example is dropped and
counted, never repaired.

## What is *not* an abstention

``clean`` is a real class, not an abstention -- the model must be able to say "this change
is fine". The **span** of a clean example is ``None``, and *that* is a genuine ``noul``:
``generate.rs`` says clean "points at nothing because nothing was found". So a clean example
supervises the choice slot with a real label and the span slot with an abstention, which is
the shape that teaches the span head when to abstain at all.

## Rule 3's door for rung 0

:func:`read_examples` is where a rung 0 corpus becomes trainable rows, so it is a door in
the sense ``CLAUDE.md`` rule 3 means: *"held-out data and the two task-holdout families are
never read by a training process. A path check in qd-train refuses them."* The S4 path has
two such doors and both carry the check -- ``qd_train.shards.write_shards`` through
``open_training_data`` for the manifest, and ``qd_train.artifacts.assert_shard_trainable``
for the shard, the second added precisely because *"without this the held-out check is
satisfied on paper and bypassed by indirection"*.

Rung 0 does not go through either. It reads a qd-mutate JSONL directly, so measured against
this module before the check was added, ``data/heldout/mutate.jsonl`` was refused by
``assert_path_not_held_out`` and **admitted** by ``read_examples``, which turned it into
trainable ``ByteDecision``s. :func:`read_examples` now calls the same function the other two
doors call -- not a second implementation of the rule, which is how two doors come to
disagree about what "held out" means.

``config`` and ``repo_root`` are **required** keyword arguments. An optional check defaults
to off, and ``qd_data.config.DataConfig`` already refuses an empty ``held_out_roots`` on the
same reasoning: a check with nothing to refuse is the check disabled, not the check passing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from qd_data.caller_records import assert_no_caller_records, jsonl_lines
from qd_data.config import DataConfig

from .byte_context import EncodedContext, SpanOutsideWindow, encode_context, line_starts
from .data_access import assert_path_not_held_out

__all__ = [
    "CLEAN",
    "CONTEXT_AFTER",
    "CONTEXT_DIFF",
    "CONTEXT_DIFF_UNMARKED",
    "CONTEXT_SOURCES",
    "MUTATION_CLASSES",
    "ByteDecision",
    "EmptyDiffContext",
    "LineSpan",
    "MalformedExample",
    "MutateExample",
    "PhantomFinalLine",
    "SpanOutsideDiff",
    "contrastive_pairs",
    "diff_offset_of_after_line",
    "is_void_diff",
    "mutate_total_lines",
    "pair_key",
    "parse_example",
    "parse_line_span",
    "read_example_objects",
    "read_examples",
    "refuse_leaky_diff_corpus",
    "span_end_offset",
    "span_start_offset",
    "to_decision",
    "unmarked_diff_context",
]

#: ``MutationClass`` in ``crates/qd-mutate/src/ops.rs``, which carries
#: ``#[serde(rename_all = "lowercase")]``. Order is the declaration order, which is what an
#: option list must be stable against; ``test_mutate_adapter.py`` reads ops.rs and fails if
#: either the set or the spelling moves.
MUTATION_CLASSES: Final[tuple[str, ...]] = ("stub", "logic", "cosmetic", "clean")
CLEAN: Final[str] = "clean"

#: What the choice slot is allowed to read. after is the post-image and was the only
#: option until 2026-09-22; diff is the unified diff, which is what the plan says the
#: model reads -- needle.py quotes it: the model reads a diff to 8K in one prefill. The
#: choice is part of the RECIPE, because two runs that read different bytes are not one
#: protocol measured twice and must not hash alike.
CONTEXT_AFTER: Final[str] = "after"
CONTEXT_DIFF: Final[str] = "diff"
#: Unmarked hunk context: strips unified-diff ``@@`` headers, drops ``-`` lines, and removes
#: leading ``+`` / `` `` markers from new-side lines so the span head cannot read ``+``
#: diff-marker leakage (AUDIT/span-in-diff.md).
CONTEXT_DIFF_UNMARKED: Final[str] = "diff_unmarked"
CONTEXT_SOURCES: Final[tuple[str, ...]] = (
    CONTEXT_AFTER,
    CONTEXT_DIFF,
    CONTEXT_DIFF_UNMARKED,
)

#: The question put to the choice slot. Bytes, because the model reads bytes.
DEFAULT_QUESTION: Final[bytes] = b"What kind of change is this?"


class MalformedExample(ValueError):
    """A qd-mutate row that cannot be trusted. Never repaired, only rejected."""


class PhantomFinalLine(ValueError):
    """The span points at qd-mutate's phantom final line, which holds no bytes.

    See this module's docstring. Raised rather than clamped to the last real line.
    """


def is_void_diff(diff: bytes | str | None) -> bool:
    """Whether this diff would encode to a context carrying no evidence.

    One predicate, called by both the per-row refusal in :func:`to_decision` and the
    corpus pre-flight in :func:`refuse_leaky_diff_corpus`. They asked the same question
    two ways for one commit -- ``not diff`` against ``not str(diff).strip()`` -- which
    meant a whitespace-only diff was refused by the boundary check and encoded by the
    row check, so which answer you got depended on which door you came in.
    """
    if diff is None:
        return True
    raw = diff if isinstance(diff, bytes) else diff.encode("utf-8", errors="surrogatepass")
    return not raw.strip()


class EmptyDiffContext(ValueError):
    """Diff mode was asked to encode a row whose diff is absent or empty.

    Its own type rather than a :class:`MalformedExample`, because ``decisions_of``
    counts refusals by exception name and these two must not share a line. A malformed
    row is a data error in one row; this is a statement about the whole corpus -- on a
    corpus where only ``clean`` rows have empty diffs, every one of these refusals is
    the leak announcing itself, and a count of them merged into "malformed" would read
    as noise instead of as a protocol that cannot run.
    """


class SpanOutsideDiff(ValueError):
    """The span's line exists in ``after`` but is represented in no hunk of the diff.

    Its own type rather than a :class:`MalformedExample` for the reason
    :class:`EmptyDiffContext` has one: ``decisions_of`` counts refusals by exception name,
    and this is not a broken row. It is a row whose change the diff summarises without
    reproducing the line the span points at -- which happens whenever a span reaches past
    the unified diff's context window. Counted separately so a corpus where it is common
    reads as "this corpus cannot supervise spans in diff space" rather than as data rot.
    """


#: A unified-diff hunk header, new-side only. ``diffspan::unified`` emits nothing else:
#: measured over both corpora -- 41728 and 50177 diffs -- every header matched this, every
#: line began with one of ``@ +- `` or a space, no diff carried an empty line or a
#: ``\ No newline at end of file`` marker, and every diff ended in a newline. The parser
#: below is strict because that is what the data supports; a lenient one would guess.
_HUNK_HEADER: Final[re.Pattern[bytes]] = re.compile(
    rb"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@"
)


def unmarked_diff_context(diff: bytes) -> tuple[bytes, dict[int, int]]:
    """Render a unified diff as unmarked post-image hunk lines and map ``after_line -> offset``.

    Removes the ``+`` diff-marker leakage documented in ``AUDIT/span-in-diff.md``:
    - ``@@`` hunk headers set the new-side line counter and are omitted from the context.
    - ``-`` lines (pre-image only) are omitted.
    - ``+`` and `` `` lines have their 1-byte diff marker stripped and are emitted verbatim,
      recording ``line_offsets[new_line] = offset`` in the unmarked output.

    Raises :class:`EmptyDiffContext` on void diffs and :class:`MalformedExample` on malformed
    hunk headers or lines outside a hunk.
    """
    if not diff.strip():
        raise EmptyDiffContext("an empty diff represents no line of the post-image")

    out_parts: list[bytes] = []
    line_offsets: dict[int, int] = {}
    out_offset = 0
    raw_offset = 0
    new_line: int | None = None
    for line in diff.split(b"\n"):
        width = len(line) + 1
        lead = line[:1]
        if lead == b"@":
            header = _HUNK_HEADER.match(line)
            if header is None:
                raise MalformedExample(
                    f"unparseable hunk header {line[:60]!r}"
                )
            new_line = int(header.group(1))
        elif lead in (b"+", b" "):
            if new_line is None:
                raise MalformedExample(
                    f"diff line {line[:60]!r} precedes any hunk header"
                )
            unmarked = line[1:] + b"\n"
            line_offsets[new_line] = out_offset
            out_parts.append(unmarked)
            out_offset += len(unmarked)
            new_line += 1
        elif lead == b"-":
            if new_line is None:
                raise MalformedExample(
                    f"diff line {line[:60]!r} precedes any hunk header"
                )
        elif not line:
            if raw_offset < len(diff):
                raise MalformedExample(
                    "a blank line inside a unified diff is ambiguous; refusing"
                )
        else:
            raise MalformedExample(
                f"unexpected diff line prefix {lead!r} in {line[:60]!r}"
            )
        raw_offset += width

    if not out_parts:
        raise EmptyDiffContext("diff carried no post-image lines after stripping markers")
    return b"".join(out_parts), line_offsets


def diff_offset_of_after_line(diff: bytes, after_line: int) -> int:
    """Byte offset in ``diff`` of the line representing ``after`` line ``after_line``.

    The span head points at a line of the text the model reads. In ``after`` mode that text
    IS the post-image, so a span line is a line of it. In diff mode the model reads the
    unified diff, where the same source line appears as a ``+`` or context line at an
    unrelated offset -- which is why span supervision was suppressed in diff mode rather
    than pointed at the wrong text. This is the conversion that was missing.

    Walks the new-side line counter exactly as the format defines it: a hunk header sets
    it, ``+`` and context lines consume one each, ``-`` lines consume none because they are
    not in ``after``. Raises :class:`SpanOutsideDiff` when no hunk represents the line, and
    :class:`MalformedExample` on a line the format does not allow -- never a best guess,
    because a mis-mapped span trains the pointer on a line that is merely nearby, and a
    falling loss on a fabricated target looks exactly like learning.
    """
    if after_line < 1:
        raise MalformedExample(f"after_line is 1-based, got {after_line}")
    if not diff.strip():
        raise EmptyDiffContext("an empty diff represents no line of the post-image")

    offset = 0
    new_line: int | None = None
    for line in diff.split(b"\n"):
        width = len(line) + 1  # the newline split() removed
        lead = line[:1]
        if lead == b"@":
            header = _HUNK_HEADER.match(line)
            if header is None:
                raise MalformedExample(
                    f"unparseable hunk header {line[:60]!r}: the new-side start is what "
                    "positions every following line, so a header this cannot read makes "
                    "every offset after it wrong rather than merely unknown"
                )
            new_line = int(header.group(1))
        elif lead in (b"+", b" "):
            if new_line is None:
                raise MalformedExample(
                    f"diff line {line[:60]!r} precedes any hunk header, so there is no "
                    "new-side line number it could carry"
                )
            if new_line == after_line:
                return offset
            new_line += 1
        elif lead == b"-":
            if new_line is None:
                raise MalformedExample(
                    f"diff line {line[:60]!r} precedes any hunk header"
                )
        elif not line:
            # Only ever the empty string after the final newline: `split` yields one, and
            # neither corpus contains a blank line inside a diff. Anything else reaching
            # here would be a dialect this parser has not been measured against.
            if offset < len(diff):
                raise MalformedExample(
                    "a blank line inside a unified diff is ambiguous between a context "
                    "line and a separator, and neither corpus contains one; refusing "
                    "rather than picking a reading"
                )
        else:
            raise MalformedExample(
                f"diff line {line[:60]!r} begins with {lead!r}, which is not one of "
                "'+', '-', ' ' or '@'. A parser that skipped it would silently shift "
                "every line number after it"
            )
        offset += width

    raise SpanOutsideDiff(
        f"after line {after_line} is represented in no hunk of this diff, so there is no "
        "line of the text the model reads for the span head to point at"
    )


@dataclass(frozen=True, slots=True)
class LineSpan:
    """1-based, inclusive on both ends, over the post-mutation text."""

    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        if self.start_line < 1:
            raise MalformedExample(f"start_line is 1-based, got {self.start_line}")
        if self.end_line < self.start_line:
            raise MalformedExample(
                f"end_line {self.end_line} precedes start_line {self.start_line}; "
                "a span is inclusive on both ends, so this is not an empty span but a broken one"
            )

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1


def parse_line_span(raw: object, *, where: str) -> LineSpan:
    """Accept only ``{start_line, end_line}``. See conversion 1 in the module docstring."""
    if not isinstance(raw, dict):
        raise MalformedExample(f"{where}: span must be an object, got {type(raw).__name__}")
    missing = {"start_line", "end_line"} - set(raw)
    if missing:
        extra = set(raw) - {"start_line", "end_line"}
        hint = ""
        if extra & {"start", "end"}:
            hint = (
                " -- this row uses {start, end}, which qd-runtime's SpanValue refuses under "
                "deny_unknown_fields; the wire spelling is {start_line, end_line}"
            )
        raise MalformedExample(f"{where}: span is missing {sorted(missing)}{hint}")
    for key in ("start_line", "end_line"):
        if not isinstance(raw[key], int) or isinstance(raw[key], bool):
            raise MalformedExample(f"{where}: span.{key} must be an int, got {raw[key]!r}")
    return LineSpan(start_line=raw["start_line"], end_line=raw["end_line"])


@dataclass(frozen=True, slots=True)
class MutateExample:
    """One row of qd-mutate's JSONL, with only the fields this lane consumes.

    Unconsumed fields (``node_kind``, ``detail``, ``normalization`` ...) are not
    carried. That is deliberate: a field this module stores but never reads would invite a
    downstream consumer to read it *through* here and couple to a shape nothing checks.
    """

    example_id: str
    repo: str
    path: str
    symbol: str
    arity: int
    language: str
    mutation_class: str
    after: bytes
    span: LineSpan | None
    silent: bool
    hunk_constrained: bool
    seed: int
    #: The unified diff qd-mutate computed. Carried since 2026-09-22 and not
    #: before: the choice slot asks what kind of change this is, and the model was
    #: shown only the file the change produced. For 54 percent of the commitpackft
    #: corpus that image holds no evidence a change happened -- a renamed local is
    #: an ordinary identifier, an edited comment an ordinary comment, a changed
    #: constant an ordinary constant, and clean is the absence of a change. Same
    #: control, same rows: post-image 55.8 percent, unified diff 93.8 percent.
    #: GAP-RUNG0-CHOICE-SEES-THE-POST-IMAGE-NOT-THE-DIFF.
    diff: bytes | None = None

    def __post_init__(self) -> None:
        if self.mutation_class not in MUTATION_CLASSES:
            raise MalformedExample(
                f"{self.example_id}: class {self.mutation_class!r} is not one of "
                f"{MUTATION_CLASSES}"
            )
        if self.mutation_class == CLEAN and self.span is not None:
            raise MalformedExample(
                f"{self.example_id}: a clean example points at nothing, but carries a span"
            )
        if self.mutation_class != CLEAN and self.span is None:
            raise MalformedExample(
                f"{self.example_id}: class {self.mutation_class!r} has no span; an unlocated "
                "mutation cannot supervise the span slot and must not be silently demoted to noul"
            )


def refuse_leaky_diff_corpus(
    objs: Sequence[dict[str, Any]], *, context_source: str
) -> dict[str, int]:
    """In diff mode, refuse a corpus in which an empty context names a class.

    ``to_decision`` already refuses such a row one at a time, which is fail-closed but
    diagnoses one row when the problem is the corpus. This is the boundary check: it runs
    before a byte of training and reports the SHAPE -- which classes, how many -- so a
    rented GPU does not spend forty minutes parsing its way to the same refusal.

    Returns the empty-diff count per class, which is empty in ``after`` mode and on a
    repaired corpus. Raises :class:`EmptyDiffContext` otherwise.
    """
    if context_source != CONTEXT_DIFF:
        return {}
    census: dict[str, int] = {}
    seen: dict[str, int] = {}
    for obj in objs:
        cls = str(obj.get("class", "?"))
        seen[cls] = seen.get(cls, 0) + 1
        raw = obj.get("diff")
        if is_void_diff(None if raw is None else str(raw)):
            census[cls] = census.get(cls, 0) + 1
    if not census:
        return census
    # A class every one of whose rows has an empty diff is perfectly separable by the
    # length of the context alone. Named explicitly, because "some rows are empty" and
    # "this class IS the empty ones" are different severities and the second is the one
    # that makes every number downstream meaningless.
    total = sum(census.values())
    detail = ", ".join(
        f"{cls} {n}/{seen[cls]}" + (" (ALL of them)" if n == seen[cls] else "")
        for cls, n in sorted(census.items())
    )
    raise EmptyDiffContext(
        f"diff mode was asked to read a corpus with {total} empty diff(s): {detail}. "
        "A class whose every row has an empty context is answerable from the length of "
        "the input, so a model trained here would be measured on the leak and not on the "
        "change. qd-mutate writes `diff: String::new()` for every clean row because the "
        "pool carries no before-image to diff against; repair that and regenerate, or "
        "run with --context-source after."
    )


def parse_example(obj: dict[str, Any]) -> MutateExample:
    """Parse one qd-mutate row. Missing required fields are an error, never a default."""

    def need(key: str) -> Any:
        if key not in obj:
            raise MalformedExample(f"row is missing required field {key!r}")
        return obj[key]

    ident = need("function")
    if not isinstance(ident, dict):
        raise MalformedExample("function must be an object")
    for key in ("repo", "path", "symbol", "arity"):
        if key not in ident:
            raise MalformedExample(f"function is missing {key!r}")

    after = need("after")
    if not isinstance(after, str):
        raise MalformedExample(f"after must be a string, got {type(after).__name__}")

    example_id = str(need("id"))
    span_raw = obj.get("span")
    span = None if span_raw is None else parse_line_span(span_raw, where=example_id)
    diff_raw = obj.get("diff")

    return MutateExample(
        example_id=example_id,
        repo=str(ident["repo"]),
        path=str(ident["path"]),
        symbol=str(ident["symbol"]),
        arity=int(ident["arity"]),
        language=str(need("language")),
        mutation_class=str(need("class")),
        # qd-mutate normalises CRLF to LF before mutating, so `after` is LF-only and UTF-8.
        after=after.encode("utf-8"),
        span=span,
        silent=bool(need("silent")),
        hunk_constrained=bool(need("hunk_constrained")),
        seed=int(need("seed")),
        # Optional rather than required: rows written before qd-mutate emitted a
        # diff still parse, and a caller that asks to encode one gets a refusal
        # naming the row instead of a silently empty context.
        diff=None if diff_raw is None else str(diff_raw).encode("utf-8"),
    )


def read_example_objects(
    path: Path, *, config: DataConfig, repo_root: Path, manifest: Path | None = None
) -> list[dict[str, Any]]:
    """Every row of a pre-generated corpus as a raw object, through the same door.

    Rung 0's tools do not consume :class:`MutateExample`: ``decisions_of`` needs the raw
    row, because it reads ``function.path`` and ``operator``, both of which
    ``MutateExample`` deliberately refuses to carry. So all three of them -- the runner,
    ``rung0_linear_control`` and ``fit_linear_control`` -- read the JSONL with a bare
    ``json.loads`` comprehension and never reached :func:`read_examples`.

    That is the failure this module's own docstring names: *"without this the held-out check
    is satisfied on paper and bypassed by indirection"*. ``tools/rung0_real_run.py`` states
    in its docstring that ``read_examples`` is rung 0's held-out door, and for the
    ``--examples`` path -- the path every real run uses -- it was not one. Measured
    2026-09-22: a corpus under ``data/heldout/`` was read, split and trained on with no
    refusal at all.

    The door is the first statement of this function for the same reason it is the first
    statement of :func:`read_examples`: the intent to read is what is checked, so the
    refusal does not depend on whether the file exists.

    Raises:
        qd_data.errors.HeldOutViolation: ``path`` is at or under a configured held-out root,
            or any of its segments is a held-out marker.
        MalformedExample: a line that is not JSON, named by line number.
    """
    assert_path_not_held_out(Path(path), config=config, repo_root=Path(repo_root))
    assert_no_caller_records(path)
    # The manifest and the rows must be one corpus: ``manifest`` if given, else the
    # ``manifest.json`` beside the file (qd_data.defect_class.check_examples_manifest, the one
    # owner of the check; M18). Imported here because defect_class imports this module.
    from qd_data.defect_class import DefectCorpusError, check_examples_manifest

    try:
        check_examples_manifest(Path(path), manifest)
    except DefectCorpusError as exc:
        raise MalformedExample(str(exc)) from exc
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(jsonl_lines(path), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise MalformedExample(f"{path}:{lineno}: not JSON: {e}") from e
        if not isinstance(obj, dict):
            raise MalformedExample(
                f"{path}:{lineno}: a corpus row is an object, got {type(obj).__name__}"
            )
        rows.append(obj)
    return rows


def read_examples(
    path: Path, *, config: DataConfig, repo_root: Path
) -> Iterator[MutateExample]:
    """Stream a JSONL file. A bad line names its line number and stops the read.

    Stops rather than skips: a corpus with silently dropped rows has a coverage number nobody
    can reconstruct, which is the failure `n`/`n_total` exists to prevent.

    Rule 3 is enforced **before** the file is opened, by
    :func:`qd_train.data_access.assert_path_not_held_out` -- the same function the manifest
    and shard doors call. Checking the intent to read rather than the read itself is what
    makes the refusal independent of whether the path exists; see this module's docstring for
    why rung 0 needs a door of its own at all.

    Raises:
        qd_data.errors.HeldOutViolation: ``path`` is at or under a configured held-out root,
            or any of its segments is a held-out marker.
    """
    assert_path_not_held_out(Path(path), config=config, repo_root=Path(repo_root))
    assert_no_caller_records(path)
    with closing(jsonl_lines(path)) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise MalformedExample(f"{path}:{lineno}: not JSON: {e}") from e
            try:
                yield parse_example(obj)
            except MalformedExample as e:
                raise MalformedExample(f"{path}:{lineno}: {e}") from e


def mutate_total_lines(raw: bytes) -> int:
    """Line count under **qd-mutate's** convention: newline count plus one.

    Deliberately not the same as ``len(line_starts(raw))``. The difference is the phantom
    final line, and naming both conventions separately is what keeps the gap visible instead
    of letting one silently stand in for the other.
    """
    return raw.count(b"\n") + 1


def _span_offset(after: bytes, span: LineSpan, which: str) -> int:
    """Byte offset in ``after`` where ``span.<which>_line`` begins.

    Both ends go through here so they cannot drift: the phantom-final-line check in
    particular has to run on whichever line is being resolved, and a copy of it that only
    ever guarded ``start_line`` would let an end pointer address the phantom.
    """
    if not after:
        raise MalformedExample("an empty post-mutation text has no lines to point at")

    line = span.start_line if which == "start" else span.end_line
    total = mutate_total_lines(after)
    if span.start_line > total:
        raise MalformedExample(
            f"start_line {span.start_line} is past the end of a {total}-line file"
        )
    if span.end_line > total:
        raise MalformedExample(
            f"end_line {span.end_line} is past the end of a {total}-line file"
        )

    starts = line_starts(after)
    if line > len(starts):
        raise PhantomFinalLine(
            f"{which}_line {line} is qd-mutate's phantom final line: the file ends "
            f"in a newline, so qd-mutate counts {total} lines while only {len(starts)} hold "
            "bytes. The phantom begins one past the end and cannot be pointed at."
        )
    return starts[line - 1]


def span_start_offset(after: bytes, span: LineSpan) -> int:
    """Byte offset in ``after`` where ``span.start_line`` begins.

    Raises :class:`PhantomFinalLine` when the span points at the line qd-mutate counts and
    byte space cannot represent. See conversion 3 in the module docstring.
    """
    return _span_offset(after, span, "start")


def span_end_offset(after: bytes, span: LineSpan) -> int:
    """Byte offset in ``after`` where ``span.end_line`` begins.

    The **end line's start offset**, not the end of the span: the pointer head selects a
    line start for each of its two pointers, so both quantities are line-start offsets.
    """
    return _span_offset(after, span, "end")


@dataclass(frozen=True, slots=True)
class ByteDecision:
    """One example in the shape :mod:`qd_train.byte_decider` consumes."""

    example_id: str
    context: EncodedContext
    question: bytes
    options: tuple[bytes, ...]
    #: Index into ``options``. ``clean`` is a real option here, never an abstention.
    gold_option: int
    #: Index into ``context.starts``, or ``None`` for a genuine span abstention.
    gold_span_line: int | None
    #: Index into ``context.starts`` for the span's **last** line, or ``None`` when
    #: ``gold_span_line`` is. ``SpanPointerHead`` trains two pointers; giving the end one
    #: the start line would be a fabricated target that still produces a falling loss.
    gold_span_end_line: int | None
    hunk_constrained: bool

    def __post_init__(self) -> None:
        if not 0 <= self.gold_option < len(self.options):
            raise MalformedExample(
                f"{self.example_id}: gold_option {self.gold_option} is outside "
                f"{len(self.options)} options"
            )
        if (self.gold_span_line is None) != (self.gold_span_end_line is None):
            raise MalformedExample(
                f"{self.example_id}: gold_span_line and gold_span_end_line are one fact -- a "
                "span either abstains or points -- and exactly one of them is None"
            )
        for name, value in (
            ("gold_span_line", self.gold_span_line),
            ("gold_span_end_line", self.gold_span_end_line),
        ):
            if value is not None and not 0 <= value < len(self.context.starts):
                raise MalformedExample(
                    f"{self.example_id}: {name} {value} is outside the "
                    f"{len(self.context.starts)} lines of the encoded context"
                )
        if (
            self.gold_span_line is not None
            and self.gold_span_end_line is not None
            and self.gold_span_end_line < self.gold_span_line
        ):
            raise MalformedExample(
                f"{self.example_id}: the span ends at line {self.gold_span_end_line} and "
                f"starts at {self.gold_span_line}; an end before its start is not a span"
            )

    @property
    def span_is_noul(self) -> bool:
        return self.gold_span_line is None

    @property
    def span_abstain_row(self) -> int:
        """Row the span head's abstention occupies: one past the last line.

        Mirrors ``answer.rs``'s ``span_rows = line_count + RESERVED_NOUL_ROWS`` with the
        abstention last, which is the same layout ``byte_decider.abstain_column`` produces
        for a choice slot.
        """
        return len(self.context.starts)


def to_decision(
    example: MutateExample,
    *,
    max_context_bytes: int,
    question: bytes = DEFAULT_QUESTION,
    options: tuple[str, ...] = MUTATION_CLASSES,
    context_source: str = CONTEXT_AFTER,
    span_in_diff: bool = False,
) -> ByteDecision:
    """Convert one example. Raises rather than returning a degraded decision.

    Truncation keeps the tail of ``after``, so a span in the dropped head is a
    :class:`SpanOutsideWindow` refusal: the span head must not be taught to point at whatever
    truncation happened to leave behind.

    ``span_in_diff`` resolves the span through :func:`diff_offset_of_after_line` in diff
    mode instead of dropping it. It is off by default, and deliberately: with it the span
    head is supervised and its gradient reaches the trunk, so a diff run with it is a
    different protocol from the 120-plus diff rows already in the ledger, which trained with
    the span head given nothing. Defaulting it on would silently make those rows
    incomparable with every row after it.
    """
    if example.mutation_class not in options:
        raise MalformedExample(
            f"{example.example_id}: class {example.mutation_class!r} is not in the option "
            f"set {options}; a gold answer outside the options is an unanswerable example"
        )

    if context_source not in CONTEXT_SOURCES:
        raise MalformedExample(
            f"{example.example_id}: context_source {context_source!r} is not one of "
            f"{CONTEXT_SOURCES}"
        )
    # Missing and empty are refused by the SAME branch, because they are the same
    # failure seen from two directions. qd-mutate writes `diff: String::new()` for
    # every `clean` row, so on the commitpackft corpus `diff == ""` holds for exactly
    # the 8,450 clean rows and for no other row -- an exact biconditional, measured
    # over all 50,178 (AUDIT/after-vs-diff-leak.log). Encoding that is not a degraded
    # example: it hands the choice head the label, which it can read off the LENGTH of
    # its input without looking at a byte. Letting it through would make every diff-mode
    # number a measurement of the leak.
    if context_source in (CONTEXT_DIFF, CONTEXT_DIFF_UNMARKED) and is_void_diff(example.diff):
        raise EmptyDiffContext(
            f"{example.example_id}: asked to encode the diff, but the row carries "
            f"{'none' if example.diff is None else 'an empty one'}. On this corpus an "
            "empty diff means `clean` and nothing else, so encoding it would teach the "
            "choice head to answer from the size of its context. Repair the row's "
            "representation -- a clean example is the agent's own commit diff, which "
            "needs the pool to carry the before-image -- rather than encoding a void."
        )

    unmarked_offsets: dict[int, int] | None = None
    if context_source == CONTEXT_AFTER:
        source = example.after
    elif context_source == CONTEXT_DIFF_UNMARKED:
        assert example.diff is not None
        source, unmarked_offsets = unmarked_diff_context(example.diff)
    else:
        source = example.diff
    assert source is not None  # refused above when the diff is missing
    context = encode_context(source, max_bytes=max_context_bytes)
    dropped = len(source) - context.n_bytes_kept

    gold_span_line: int | None = None
    gold_span_end_line: int | None = None
    # Span offsets are into `after`. Encoding the diff moves every byte, so without
    # `span_in_diff` the span head is given NOTHING rather than a pointer into the wrong
    # text -- a mislabelled span is worse than an absent one, and `clean` rows already
    # travel this path with no span at all. With it (or in `diff_unmarked` mode), the two
    # ends are resolved into the context's own byte space first and everything downstream is
    # unchanged: the same truncation check, the same `check_span`, the same two pointers.
    resolving_span = example.span is not None and (
        context_source in (CONTEXT_AFTER, CONTEXT_DIFF_UNMARKED) or span_in_diff
    )
    if resolving_span:
        assert example.span is not None  # the condition above
        if context_source == CONTEXT_DIFF:
            full_offset = diff_offset_of_after_line(source, example.span.start_line)
        elif context_source == CONTEXT_DIFF_UNMARKED:
            assert unmarked_offsets is not None
            if example.span.start_line not in unmarked_offsets:
                raise SpanOutsideDiff(
                    f"{example.example_id}: start_line {example.span.start_line} is not "
                    "represented in the unmarked diff context"
                )
            full_offset = unmarked_offsets[example.span.start_line]
        else:
            full_offset = span_start_offset(source, example.span)
        if full_offset < dropped:
            raise SpanOutsideWindow(
                f"{example.example_id}: the span starts at byte {full_offset}, but truncation "
                f"dropped the first {dropped} bytes ({context.coverage()} kept)"
            )
        gold_span_line = context.check_span(full_offset - dropped)
        # The end line is inside the window whenever the start is, because truncation keeps
        # the tail -- but it is resolved rather than assumed, so a future head-keeping
        # truncation fails here instead of mislabelling the end pointer. In diff space it
        # is not even assumed to be later than the start: a hunk can represent the span's
        # last line before its first only if the diff is malformed, and resolving it
        # separately is what would catch that rather than hide it.
        if context_source == CONTEXT_DIFF:
            end_offset = diff_offset_of_after_line(source, example.span.end_line)
        elif context_source == CONTEXT_DIFF_UNMARKED:
            assert unmarked_offsets is not None
            if example.span.end_line not in unmarked_offsets:
                raise SpanOutsideDiff(
                    f"{example.example_id}: end_line {example.span.end_line} is not "
                    "represented in the unmarked diff context"
                )
            end_offset = unmarked_offsets[example.span.end_line]
        else:
            end_offset = span_end_offset(source, example.span)
        if end_offset < dropped:
            raise SpanOutsideWindow(
                f"{example.example_id}: the span ends at byte {end_offset}, but truncation "
                f"dropped the first {dropped} bytes ({context.coverage()} kept)"
            )
        gold_span_end_line = context.check_span(end_offset - dropped)

    return ByteDecision(
        example_id=example.example_id,
        context=context,
        question=question,
        options=tuple(o.encode("utf-8") for o in options),
        gold_option=options.index(example.mutation_class),
        gold_span_line=gold_span_line,
        gold_span_end_line=gold_span_end_line,
        hunk_constrained=example.hunk_constrained,
    )


def pair_key(example: MutateExample) -> str:
    """The identity two contrastive examples share.

    Matches ``FunctionIdentity``'s own ``Display`` in ``pool.rs``: ``repo:path:symbol/arity``.
    Arity is part of it because two overloads of a name are different functions, and pairing
    across them would produce a "pair" whose two halves share no code.
    """
    return f"{example.repo}:{example.path}:{example.symbol}/{example.arity}"


def contrastive_pairs(
    examples: Iterable[MutateExample],
) -> list[tuple[MutateExample, MutateExample]]:
    """Pair each mutated example with a clean one from the same function.

    Nimble's result (``AUDIT/prior-art-jev-nimble-2026-09-19.md``) is that paired examples
    differing in one fact carry far more signal than independent ones. Here the pair is
    stronger than Nimble's: both halves are the *same function*, one mutated and one not, and
    the label is a property of the tree-sitter edit rather than something a second model had
    to verify.

    A function with no clean counterpart yields no pair. Unpaired examples are still usable
    for training -- this returns pairs, and the caller decides -- but the count of pairs is
    the number to report, because reporting rows would overstate the contrastive signal.
    """
    by_key: dict[str, list[MutateExample]] = {}
    for ex in examples:
        by_key.setdefault(pair_key(ex), []).append(ex)

    pairs: list[tuple[MutateExample, MutateExample]] = []
    for group in by_key.values():
        cleans = [e for e in group if e.mutation_class == CLEAN]
        mutated = [e for e in group if e.mutation_class != CLEAN]
        if not cleans or not mutated:
            continue
        # One clean anchors the group; pairing every clean with every mutation would
        # multiply the same context and inflate any count taken over pairs.
        anchor = min(cleans, key=lambda e: e.example_id)
        pairs.extend((m, anchor) for m in sorted(mutated, key=lambda e: e.example_id))
    return pairs
