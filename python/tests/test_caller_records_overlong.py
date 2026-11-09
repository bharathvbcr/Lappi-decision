"""An over-long pool line is refused by the caller-record guard, never skipped.

GAP-POOL-GUARD-OVERLONG-LINE-UNSCANNED-PYTHON-AND-RUST-2026-10-17: a line longer than the line
bound used to be drained unparsed, so a record could hide behind one. The rule now: a line whose
content (terminator and one trailing ``\\r`` removed) is longer than ``line_bytes`` BYTES is
``unscannable``, naming the file and the 1-based line number. The same cases run in
``crates/qd-prep/src/heldout.rs`` and ``crates/qd-train/tests/overlong_line_refusal.rs`` from
``fixtures/caller/guard-cases.json`` (the cases that carry ``expect_reason``).
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qd_data.caller_records import (
    MAX_GUARD_LINE_BYTES,
    CallerRecordRefusal,
    assert_no_caller_records,
    scan_stream,
)

REPO = Path(__file__).resolve().parents[2]
ORACLE = json.loads((REPO / "fixtures/caller/guard-cases.json").read_text(encoding="utf-8"))
OVERLONG = [c for c in ORACLE["cases"] if c.get("expect_reason") in ("overlong", "bare_cr")]
REASONS = {
    "overlong": "is longer than the {line_bytes}-byte line bound",
    "bare_cr": "holds a bare carriage return",
}


def _bytes(case: dict) -> bytes:
    if "text" in case:
        return case["text"].encode("utf-8")
    g = case["gen"]
    eol = g.get("eol", "\n")
    if "record_padded_to" in g:
        head = '{"record":"lappi.caller_record","pad":"'
        return (head + "x" * (g["record_padded_to"] - len(head) - 2) + '"}' + eol).encode()
    core = '{"pad":"' + "x" * (g["filler_line"] - 10) + '"}' + eol
    return (g.get("first", "") + core + g.get("then", "")).encode("utf-8")


def test_the_fixture_carries_the_boundary_cases_the_ruling_names() -> None:
    names = " | ".join(c["name"] for c in ORACLE["cases"])
    needles = ("exactly the bound", "one byte over", "crlf", "no newline", "multi-byte")
    assert "empty file" in names
    for needle in needles:
        assert needle in names, needle
    assert len(OVERLONG) >= 8


@pytest.mark.parametrize("case", OVERLONG, ids=[c["name"] for c in OVERLONG])
def test_an_overlong_line_is_refused_naming_the_file_and_the_line(case: dict) -> None:
    with pytest.raises(CallerRecordRefusal) as err:
        scan_stream(io.BytesIO(_bytes(case)), label="pool.jsonl", line_bytes=case["line_bytes"])
    assert err.value.verdict == "unscannable"
    msg = str(err.value)
    assert msg.startswith("pool.jsonl: "), msg
    want = f"line {case['expect_line']} " + REASONS[case["expect_reason"]].format(
        line_bytes=case["line_bytes"]
    )
    assert want in msg


def test_a_file_on_disk_is_refused_one_byte_over_the_default_bound(tmp_path: Path) -> None:
    ok = tmp_path / "at_bound.jsonl"
    over = tmp_path / "over_bound.jsonl"
    pad = MAX_GUARD_LINE_BYTES - 10
    ok.write_bytes(b'{"a":1}\n{"pad":"' + b"x" * pad + b'"}\n')
    over.write_bytes(b'{"a":1}\n{"pad":"' + b"x" * (pad + 1) + b'"}\n')
    assert_no_caller_records(ok)
    with pytest.raises(CallerRecordRefusal) as err:
        assert_no_caller_records(over)
    assert str(over) in str(err.value)
    assert f"line 2 is longer than the {MAX_GUARD_LINE_BYTES}-byte line bound" in str(err.value)


class _CountingStream(io.RawIOBase):
    """An endless line of ``x``: reading it all would never finish and never fit in memory.

    Seekable (as every file ``scan_stream`` is given is: it reads the magic and seeks back), so
    the bound under test is the guard's, not a pipe's."""

    def __init__(self) -> None:
        self.served = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return 0

    def seek(self, offset: int, whence: int = 0) -> int:
        return 0

    def readinto(self, buffer) -> int:
        n = len(buffer)
        buffer[:n] = b"x" * n
        self.served += n
        return n


def test_refusing_an_endless_line_reads_a_bounded_prefix_only() -> None:
    raw = _CountingStream()
    stream = io.BufferedReader(raw, buffer_size=1 << 16)
    with pytest.raises(CallerRecordRefusal) as err:
        scan_stream(stream, label="endless", line_bytes=1000, max_bytes=1 << 40)
    assert "line 1 is longer than the 1000-byte line bound" in str(err.value)
    assert raw.served <= 1 << 18, raw.served


def test_a_record_behind_an_overlong_line_is_refused_not_scanned_past() -> None:
    record = b'{"record":"lappi.caller_record","record_version":1,"kind":"decision"}\n'
    data = b'{"pad":"' + b"x" * 300 + b'"}\n' + record
    with pytest.raises(CallerRecordRefusal) as err:
        scan_stream(io.BytesIO(data), label="x", line_bytes=100)
    assert err.value.verdict == "unscannable"


def test_the_three_guards_and_the_readers_share_one_line_bound() -> None:
    """Fable's ruling 2: 8 MiB is ONE bound. The real v6 pool's longest row is 7,085,024 bytes."""
    import re

    def const(path: str, name: str) -> int:
        text = (REPO / path).read_text(encoding="utf-8")
        match = re.search(rf"const {name}: usize = (\d+) << (\d+);", text)
        assert match is not None, f"{path}: no {name}"
        return int(match.group(1)) << int(match.group(2))

    readers = const("crates/qd-prep/src/decisions.rs", "MAX_LINE_BYTES")
    assert readers == MAX_GUARD_LINE_BYTES == 8 << 20
    assert const("crates/qd-prep/src/heldout.rs", "MAX_GUARD_LINE_BYTES") == readers
    assert const("crates/qd-train/src/held_out.rs", "MAX_GUARD_LINE_BYTES") == readers
    assert readers > 7_085_024
