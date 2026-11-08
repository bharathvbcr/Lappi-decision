"""The content guard that keeps an app's caller records out of training (CLAUDE.md rule 3).

Apps write what they saw and chose around a decision to
``.../Lappi/heldout/caller-records/<app>/<day>.jsonl`` (``docs/caller-contract.md``). The path
layer of the door (a ``heldout`` segment) refuses that store; a *copy* placed anywhere else carries
no marker. This module reads the bytes: any line whose parsed ``"record"`` starts with
``lappi.caller_record`` refuses the whole file, wherever it lives and whatever it is called.

**One rule, three implementations, one oracle.** ``crates/qd-train/src/held_out.rs`` (layer 5) and
``crates/qd-prep/src/heldout.rs`` mirror this module, and all three run every case of
``fixtures/caller/guard-cases.json``; a behaviour change is a change to that file first. The three
verdicts:

* ``record``: a line is a caller record when it is JSONL whose TOP-LEVEL ``"record"`` key
  (any of them, so a duplicated key cannot hide one) holds a string starting with the prefix, or
  a JSON array holding such an object. A line that parses and is not that is clean, however
  much text it quotes: a document that mentions the format, a nested ``record`` key, source
  code. Only a line that does NOT parse (a BOM, damage) and starts, in column 0 after an optional
  BOM, with ``{`` or ``[`` is read as text, and only the adjacency ``"record"`` ``:``
  ``"lappi.caller_record`` counts, so a Rust or Python line that merely contains both strings is
  clean. This only ever narrows admission.
* ``unscannable``: the bytes cannot be read as lines of text, so they are refused, not passed. A
  gzip, zstd or UTF-16 (BOM) magic, a file longer than the byte budget, a bare ``\\r`` (one not
  followed by ``\\n``: the readers split on it in text mode and not otherwise, so a record could
  sit behind it), any other character ``str.splitlines()`` splits on that a reader could honour
  (``\\x0b``, ``\\x0c``, ``\\x1c``-``\\x1e``, anywhere in a line: a raw control character is
  not legal JSON, so no row holds one; and ``\\x85``, U+2028 and U+2029 OUTSIDE a JSON string: a
  raw U+2028 inside a string value is legal JSON and legitimate data, so it is passed), or a path
  that is neither a regular file nor a directory (a FIFO, a device has no stable bytes to scan).
  A check that could not run is never the same result as a check that passed.
* ``clean``: everything else.

**A line over the line bound is refused, never skipped.** The bound (8 MiB, the readers' own
per-line bound; the contract's record cap is 64 KiB, and the real v6 pool holds a 7,085,024-byte
row) is on the line's content in BYTES (not characters), without its ``\\n`` or ``\\r\\n``, so a
record of exactly the bound is scanned and one byte more is refused as ``unscannable``, naming the file and the line (``line N is longer than the B-byte line bound``).
Skipping it (the rule until 2026-11-08, GAP-POOL-GUARD-OVERLONG-LINE-UNSCANNED-PYTHON-AND-RUST)
left a place to hide a record. A line is read in one piece of at most bound + 2 bytes, so refusing
one never reads an unbounded line into memory.

**A training member with more than one hard link is refused** (``st_nlink > 1``, checked on the
opened descriptor by :func:`refuse_multiply_linked`). A hardlink into held-out data is an ordinary
second name in a training directory, invisible to every path layer (card ft-c5ea3e71, item 8).

**A line is what ends in ``\\n``, with an optional preceding ``\\r`` stripped.** Every reader on
the way to training splits that way (:func:`jsonl_lines`, :func:`split_jsonl_text`); the
separator refusal above is defence in depth for a reader that does not.

There is no sniff of the first byte: a file whose first line is garbage, a comment, a JSON string
or an array is scanned like any other.

Where it is called: every place a pool or source file is opened for rows on the way to shards
(``qd_data.loaders.read_jsonl``, ``qd_data.decisions.load_decision_pool``, the
``qd_data.defect_class`` readers,
``qd_train.mutate_adapter``, ``tools/real_tokenizer_pipeline.py``). A missing path or a
directory has no bytes to scan and is left to the read that follows, which refuses it by name;
any other non-regular path is refused as unscannable.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO, Final

from .errors import HeldOutViolation

__all__ = [
    "CALLER_RECORD_PREFIX",
    "MAX_GUARD_BYTES",
    "MAX_GUARD_LINE_BYTES",
    "CallerRecordRefusal",
    "assert_no_caller_records",
    "assert_single_link",
    "is_caller_record_line",
    "jsonl_lines",
    "refuse_multiply_linked",
    "scan_stream",
    "split_jsonl_text",
]

#: ``qd_runtime::caller_record::RECORD``. A prefix, so a later version is refused too.
CALLER_RECORD_PREFIX: Final[str] = "lappi.caller_record"
#: A longer line is refused (``unscannable``), not skipped. The contract writes no record over
#: 64 KiB.
MAX_GUARD_LINE_BYTES: Final[int] = 8 << 20
#: A file longer than this is refused as unscanned. Mirrors the Rust guards.
MAX_GUARD_BYTES: Final[int] = 8 << 30

_UNSCANNABLE_MAGIC: Final[tuple[tuple[bytes, str], ...]] = (
    (b"\x1f\x8b", "gzip"),
    (b"\x28\xb5\x2f\xfd", "zstd"),
    (b"\xff\xfe", "UTF-16 (little-endian BOM)"),
    (b"\xfe\xff", "UTF-16 (big-endian BOM)"),
)
_BOM: Final[bytes] = b"\xef\xbb\xbf"
#: A damaged line is a record only when the key and the prefix sit next to each other.
_ADJACENT: Final[re.Pattern[bytes]] = re.compile(
    rb'"record"[ \t\r\n]*:[ \t\r\n]*"' + re.escape(CALLER_RECORD_PREFIX.encode("ascii"))
)


class _Pairs(list[tuple[str, object]]):
    """A parsed JSON object with every key kept, duplicates included."""


class CallerRecordRefusal(ValueError):
    """A file the door refuses: a caller record, or bytes the guard could not scan.

    ``verdict`` is ``"record"`` or ``"unscannable"``, the oracle's two refusing words.
    """

    def __init__(self, verdict: str, detail: str) -> None:
        super().__init__(detail)
        self.verdict = verdict


def _pairs_record(pairs: _Pairs) -> bool:
    return any(
        key == "record" and isinstance(value, str) and value.startswith(CALLER_RECORD_PREFIX)
        for key, value in pairs
    )


def is_caller_record_line(line: bytes) -> bool:
    """Whether one line (without its terminator) is a caller record. See the module docstring.

    The line bound is not applied here: :func:`scan_stream` refuses a line over it before this
    is asked, so a line this function reads is never one that was skipped.
    """
    line = line.removesuffix(b"\n").removesuffix(b"\r")
    try:
        obj = json.loads(line.decode("utf-8"), object_pairs_hook=_Pairs)
    except (ValueError, RecursionError):
        # Not parseable (a BOM, damage, invalid UTF-8): read as text, narrowly.
        head = line.removeprefix(_BOM)
        return head[:1] in (b"{", b"[") and _ADJACENT.search(line) is not None
    if isinstance(obj, _Pairs):
        return _pairs_record(obj)
    if isinstance(obj, list):
        return any(isinstance(e, _Pairs) and _pairs_record(e) for e in obj)
    return False


def _bare_cr(chunk: bytes) -> tuple[bool, bool]:
    """Whether ``chunk`` holds a ``\\r`` not followed by ``\\n``, and whether it ends in one."""
    for i in range(len(chunk) - 1):
        if chunk[i] == 13 and chunk[i + 1] != 10:
            return True, False
    return False, chunk.endswith(b"\r")


def _refuse_bare_cr(label: str, line_no: int) -> CallerRecordRefusal:
    return CallerRecordRefusal(
        "unscannable",
        f"{label}: line {line_no} holds a bare carriage return; the readers split lines "
        "differently (text mode on '\\r', '\\n' only) so a record could sit behind it. Refused "
        "rather than passed as clean (CLAUDE.md rule 3)",
    )


#: A raw control character ``str.splitlines()`` splits on. Not legal inside a JSON string either,
#: so it is refused wherever it sits.
_CONTROL_BREAK: Final[re.Pattern[bytes]] = re.compile(rb"[\x0b\x0c\x1c-\x1e]")
_CONTROL_BYTES: Final[bytes] = b"\x0b\x0c\x1c\x1d\x1e"
#: U+0085, U+2028, U+2029 in UTF-8. Legal inside a JSON string, a line break outside one.
_UNICODE_BREAKS: Final[tuple[bytes, ...]] = (b"\xc2\x85", b"\xe2\x80\xa8", b"\xe2\x80\xa9")
_ESCAPED_BYTE: Final[re.Pattern[bytes]] = re.compile(rb"\\.", re.DOTALL)


class _BreakScan:
    """Finds a ``str.splitlines()`` separator the guard does not split on, in one line.

    Fed the line in chunks (an over-long line is read in pieces) and keeps the JSON string state
    across them: a backslash escapes the byte after it, a quote toggles the string. The common
    case (no candidate byte sequence in the chunk) costs a few C-level scans; the byte walk runs
    only on a chunk that holds U+0085, U+2028 or U+2029.
    """

    __slots__ = ("escaped", "in_string", "tail")

    def __init__(self) -> None:
        self.in_string = False
        self.escaped = False
        #: The last two bytes of the previous chunk, so a sequence split across chunks is seen.
        self.tail = b""

    def feed(self, chunk: bytes) -> str | None:
        """What separator ``chunk`` holds outside a JSON string (control characters: anywhere)."""
        control = _CONTROL_BREAK.search(chunk)
        if control is not None:
            return f"control character U+{control.group()[0]:04X}"
        buf = self.tail + chunk
        found = None
        if any(brk in buf for brk in _UNICODE_BREAKS):
            found = self._walk(buf, len(self.tail))
        else:
            self._advance(chunk)
        self.tail = buf[-2:]
        return found

    def _advance(self, chunk: bytes) -> None:
        if self.escaped and chunk:
            chunk = chunk[1:]
            self.escaped = False
        rest = _ESCAPED_BYTE.sub(b"", chunk)
        if rest.endswith(b"\\"):
            self.escaped = True
            rest = rest[:-1]
        if rest.count(b'"') & 1:
            self.in_string = not self.in_string

    def _walk(self, buf: bytes, start: int) -> str | None:
        for i in range(start, len(buf)):
            b = buf[i]
            if not self.in_string:
                if b == 0x85 and i >= 1 and buf[i - 1] == 0xC2:
                    return "U+0085"
                if b in (0xA8, 0xA9) and i >= 2 and buf[i - 2 : i] == b"\xe2\x80":
                    return "U+2028" if b == 0xA8 else "U+2029"
            if self.escaped:
                self.escaped = False
            elif b == 0x5C:
                self.escaped = True
            elif b == 0x22:
                self.in_string = not self.in_string
        return None


def _maybe_break(line: bytes) -> bool:
    """The cheap test a line must pass before :class:`_BreakScan` walks it (C-level scans only)."""
    return len(line.translate(None, _CONTROL_BYTES)) != len(line) or any(
        brk in line for brk in _UNICODE_BREAKS
    )


def _refuse_foreign_break(label: str, line_no: int, what: str) -> CallerRecordRefusal:
    return CallerRecordRefusal(
        "unscannable",
        f"{label}: line {line_no} holds {what}, which str.splitlines() splits on and the "
        "guard does not; a reader that did could read a record behind it. Refused rather than "
        "passed as clean (CLAUDE.md rule 3)",
    )


def _refuse_overlong(label: str, line_no: int, line_bytes: int) -> CallerRecordRefusal:
    """The refusal text is the oracle's: ``line N is longer than the B-byte line bound``."""
    return CallerRecordRefusal(
        "unscannable",
        f"{label}: line {line_no} is longer than the {line_bytes}-byte line bound of the "
        "caller-record guard, so it was not scanned (the contract writes no record over 64 KiB, "
        "and a skipped line is a place to hide one). Refused rather than passed as clean "
        "(CLAUDE.md rule 3)",
    )


def refuse_multiply_linked(st: os.stat_result, path: Path | str) -> None:
    """Refuse a regular file whose link count is above one (``st_nlink > 1``).

    Fable's ruling on the held-out residual (card ft-c5ea3e71, item 8): a hardlink into held-out
    data is an ordinary second name in a training directory, so no path-based layer and no
    ``(st_dev, st_ino)`` identity sees it. A training member with more than one name is refused.
    Nothing is relinked or removed. ``st`` is the caller's own stat: from an OPENED descriptor
    where there is one (a name added after a path check is then seen), else from
    :func:`assert_single_link`. A directory is skipped (its link count is above one by
    construction), and so is anything that is not a regular file: that refusal is the caller's.
    """
    if stat.S_ISREG(st.st_mode) and st.st_nlink > 1:
        raise HeldOutViolation(
            expected="a training member with one name (st_nlink == 1)",
            actual=f"st_nlink = {st.st_nlink}: {path}",
            detail=(
                "CLAUDE.md rule 3: a file with more than one hard link may be a second name for "
                "held-out data, which no path check can see. It is refused, not relinked. Copy "
                "the bytes to a file of its own to train on it."
            ),
        )


def assert_single_link(path: Path | str) -> None:
    """:func:`refuse_multiply_linked` on ``path``'s target (a symlink is followed to it).

    A path that does not exist or cannot be stat-ed has no link count to read and is left to the
    read that follows, which names it.
    """
    try:
        st = Path(path).stat()
    except OSError:
        return
    refuse_multiply_linked(st, path)


def split_jsonl_text(text: str) -> list[str]:
    """``text`` as the guard splits it: on ``\\n`` alone, a preceding ``\\r`` stripped.

    The canonical split for a JSONL reader that holds the whole text. Not ``str.splitlines()``
    (which also splits on ``\\r``, ``\\x0b``, ``\\x0c``, ``\\x1c``-``\\x1e``, U+0085, U+2028 and
    U+2029, so a row whose string value holds one is cut in two and a record can be hidden
    behind one) and not a universal-newline read (which splits on a bare ``\\r``). Terminators
    are dropped, and a final ``\\n`` does not open an empty last line.
    """
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def jsonl_lines(path: Path | str) -> Iterator[str]:
    """Each line of a UTF-8 JSONL file, split exactly as the guard splits it, streaming.

    A line keeps its ``\\n`` and a ``\\r\\n`` ending reads as ``\\n``, which is what a
    universal-newline text read yielded before, so a row-byte bound sees the same length. A bare
    ``\\r`` is data here (the guard refuses a file that holds one). The one iterator every
    JSONL reader on the way to training uses; a reader that opens the file itself in text mode
    splits on more than the guard does.
    """
    with Path(path).open(encoding="utf-8", newline="\n") as fh:
        for line in fh:
            yield line[:-2] + "\n" if line.endswith("\r\n") else line


def scan_stream(
    fh: BinaryIO,
    *,
    label: str,
    max_bytes: int = MAX_GUARD_BYTES,
    line_bytes: int = MAX_GUARD_LINE_BYTES,
) -> None:
    """Scan a binary stream, raising :class:`CallerRecordRefusal` unless it is clean."""
    start = fh.tell()
    head = fh.read(4)
    fh.seek(start)
    for magic, name in _UNSCANNABLE_MAGIC:
        if head.startswith(magic):
            raise CallerRecordRefusal(
                "unscannable",
                f"{label}: {name} bytes cannot be scanned for caller records, so the file is "
                "refused rather than passed as clean (CLAUDE.md rule 3)",
            )
    total = 0
    line_no = 0
    # Room for the content, a '\r' and a '\n': a record of exactly `line_bytes` is scanned. A line
    # is read in one piece of at most this many bytes, so memory is bounded by the line bound
    # whatever the file holds; a longer line is refused below, never read on.
    read_cap = line_bytes + 2
    while True:
        line = fh.readline(read_cap)
        if not line:
            return
        line_no += 1
        total += len(line)
        # A trailing CRLF's '\r' is not bare; the rest of the line may hold none.
        bare, carry = _bare_cr(line)
        if bare:
            raise _refuse_bare_cr(label, line_no)
        # A line is walked only when a C-level scan finds a candidate.
        foreign = _BreakScan().feed(line) if _maybe_break(line) else None
        if foreign is not None:
            raise _refuse_foreign_break(label, line_no, foreign)
        if not line.endswith(b"\n") and len(line) == read_cap:
            raise _refuse_overlong(label, line_no, line_bytes)
        if carry:
            # A lone '\r' ended the last line of the stream.
            raise _refuse_bare_cr(label, line_no)
        # The bound is on the content in BYTES, without its '\n' or '\r\n'.
        if len(line.removesuffix(b"\n").removesuffix(b"\r")) > line_bytes:
            raise _refuse_overlong(label, line_no, line_bytes)
        if is_caller_record_line(line):
            raise CallerRecordRefusal(
                "record",
                f"{label}: line {line_no} is a caller record ({CALLER_RECORD_PREFIX}). Caller "
                "records are never training data wherever the file lives; the whole file is "
                "refused (CLAUDE.md rule 3, docs/caller-contract.md)",
            )
        if total > max_bytes:
            raise CallerRecordRefusal(
                "unscannable",
                f"{label}: longer than the {max_bytes}-byte budget of the caller-record guard, "
                "so it was not fully scanned; refused rather than passed as clean",
            )


def assert_no_caller_records(
    path: Path | str,
    *,
    max_bytes: int = MAX_GUARD_BYTES,
    line_bytes: int = MAX_GUARD_LINE_BYTES,
) -> None:
    """Refuse ``path`` if it holds a caller record or cannot be scanned."""
    p = Path(path)
    try:
        mode = p.stat().st_mode
    except FileNotFoundError:
        return
    if stat.S_ISDIR(mode):
        return
    if not stat.S_ISREG(mode):
        raise CallerRecordRefusal(
            "unscannable",
            f"{p}: not a regular file (a FIFO, a device or a socket has no stable bytes to "
            "scan), so it is refused rather than passed as clean (CLAUDE.md rule 3)",
        )
    with p.open("rb") as fh:
        # On the opened descriptor, not the path: a name added between the stat above and this
        # open cannot slip past, and a symlink is followed to the file that is really read.
        refuse_multiply_linked(os.fstat(fh.fileno()), p)
        scan_stream(fh, label=str(p), max_bytes=max_bytes, line_bytes=line_bytes)
