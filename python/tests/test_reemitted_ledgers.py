"""Three ledgers were written by plain O_APPEND writers and carried no chain fields, so lane X's
verifier read them as broken: the two prefix ledgers (v2/lora-merge commits f9b71904 and
e846b045, written by tools/lora_merge_probe.py's append_ledger) and lane B's 12-04 ledger
(written by qd-metal-letter-parity's raw append). They were re-emitted on
lappi-v2/integration-score through the chained flat writer (``Ledger.append_flat``), one row at a
time in the original order, each row's object unchanged. The original bytes are kept under
AUDIT/lappi-v2-2026-12-04/int2/ledger-original/ with their sha256 in SHA256SUMS.

These tests pin that the re-emit changed nothing but the chain: removing ``prev_row_hash`` from
every re-emitted line and serialising each row as its original writer did reproduces the archived
bytes, by sha256. The Python probe wrote ``json.dumps(row, sort_keys=True)``; the Rust comparator
wrote serde_json's compact form of a sorted map.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qd_train.ledger import Ledger, classify_ledger, is_flat_job_row

REPO = Path(__file__).resolve().parents[2]
ARCHIVE = REPO / "AUDIT/lappi-v2-2026-12-04/int2/ledger-original"

#: How each original writer serialised a row.
PYTHON_PROBE = {"sort_keys": True}
RUST_COMPACT = {"sort_keys": True, "separators": (",", ":"), "ensure_ascii": False}

#: file name -> (sha256 of the original, unchained bytes; rows; the original writer's form)
REEMITTED: dict[str, tuple[str, int, dict[str, object]]] = {
    "lora-merge-probe-2026-11-29.jsonl": (
        "fe0cf02aec944500c5bd62be4a9fcbb88c5c064bfad8cf8e2999842b160bd526",
        3,
        PYTHON_PROBE,
    ),
    "qd-metal-kernel-parity-2026-11-29.jsonl": (
        "b02e188bc8630038f762e1bdd9523b9ebd52b1e5f37dce155e333e2c2fc94dbe",
        3,
        PYTHON_PROBE,
    ),
    "qd-metal-merge-serve-2026-12-04.jsonl": (
        "8e9b21f68560385db38505aa098d7817cbf548be38d5bdcf10f28a508c45214a",
        4,
        RUST_COMPACT,
    ),
}


def _strip_chain(data: bytes, form: dict[str, object]) -> bytes:
    out = []
    for line in (ln for ln in data.split(b"\n") if ln.strip()):
        obj = json.loads(line)
        assert is_flat_job_row(obj) and "prev_row_hash" in obj
        del obj["prev_row_hash"]
        out.append(json.dumps(obj, **form) + "\n")  # type: ignore[arg-type]
    return "".join(out).encode("utf-8")


@pytest.mark.parametrize("name", sorted(REEMITTED))
def test_the_archived_original_is_the_pinned_bytes(name: str) -> None:
    sha, _rows, _form = REEMITTED[name]
    assert hashlib.sha256((ARCHIVE / name).read_bytes()).hexdigest() == sha
    sums = (ARCHIVE / "SHA256SUMS").read_text(encoding="utf-8").split()
    assert sums[sums.index(name) - 1] == sha


@pytest.mark.parametrize("name", sorted(REEMITTED))
def test_the_reemitted_ledger_verifies_as_a_chain(name: str) -> None:
    _sha, rows, _form = REEMITTED[name]
    state = classify_ledger(REPO / "ledger" / name)
    assert (state.kind, state.rows) == ("verified", rows), state.detail


@pytest.mark.parametrize("name", sorted(REEMITTED))
def test_stripping_the_chain_reproduces_the_archived_bytes(name: str) -> None:
    sha, _rows, form = REEMITTED[name]
    stripped = _strip_chain((REPO / "ledger" / name).read_bytes(), form)
    assert hashlib.sha256(stripped).hexdigest() == sha


def test_a_reemit_that_changed_a_value_does_not_reproduce(tmp_path: Path) -> None:
    name = "lora-merge-probe-2026-11-29.jsonl"
    rows = [json.loads(ln) for ln in (ARCHIVE / name).read_bytes().split(b"\n") if ln.strip()]
    rows[1]["kind"] = rows[1]["kind"] + "-edited"
    led = Ledger(tmp_path / name)
    for row in rows:
        led.append_flat(row)
    assert classify_ledger(led.path).kind == "verified"
    stripped = _strip_chain(led.path.read_bytes(), PYTHON_PROBE)
    assert hashlib.sha256(stripped).hexdigest() != REEMITTED[name][0]
