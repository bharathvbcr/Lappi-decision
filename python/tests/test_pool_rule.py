"""The Python twin of ``qd_train::pool_rule`` (INT1 item f): pinned to the Rust functions by
the one shared case table, ``crates/qd-train/tests/fixtures/pool_rule_cases.json``, which
``crates/qd-train/tests/pool_rule.rs`` reads too. Synthetic strings only."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from qd_data.licences import AdapterVisibility, parse_visibility
from qd_train.pool_rule import (
    RunTarget,
    check_mac_only,
    entry_is_vani_agreed,
    is_vani_agreed,
    this_host,
)

REPO = Path(__file__).resolve().parents[2]
CASES = json.loads(
    (REPO / "crates/qd-train/tests/fixtures/pool_rule_cases.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize(("raw", "want"), CASES["is_vani_agreed"])
def test_is_vani_agreed_matches_the_shared_table(raw: str, want: bool) -> None:
    assert is_vani_agreed(raw) is want


@pytest.mark.parametrize(("fields", "want"), CASES["entry_is_vani_agreed"])
def test_entry_is_vani_agreed_matches_the_shared_table(fields: list, want: bool) -> None:
    assert entry_is_vani_agreed(*fields) is want


def _read(raw: object) -> str:
    try:
        return parse_visibility(raw).value
    except ValueError:
        return "error"


@pytest.mark.parametrize(("raw", "want"), CASES["parse_visibility"])
def test_parse_visibility_matches_the_shared_table(raw: object, want: str) -> None:
    assert _read(raw) == want


def test_an_absent_visibility_reads_as_the_table_says() -> None:
    # The Python reader sees an absent field as None (``raw.get("adapter_visibility")``).
    assert _read(None) == CASES["parse_visibility_absent"]


@pytest.mark.parametrize(("platform", "want"), CASES["this_host"]["python_platform"])
def test_this_host_maps_the_platform_as_the_table_says(platform: str, want: str) -> None:
    assert this_host(platform).value == want


def test_this_host_is_this_interpreters_platform() -> None:
    want = RunTarget.MAC if sys.platform == "darwin" else RunTarget.CLOUD
    assert this_host() is want


def test_the_rule_refuses_off_the_mac_and_a_public_adapter_for_vani_rows() -> None:
    vani = [("vani-agreed", "vani-agreed", None)]
    refusal = check_mac_only(vani, "private", RunTarget.CLOUD)
    assert refusal is not None and "only on the Mac" in refusal
    assert check_mac_only(vani, "private", RunTarget.MAC) is None
    assert check_mac_only(vani, None, RunTarget.MAC) is not None, "absent reads as public"
    assert check_mac_only(vani, "public", RunTarget.MAC) is not None
    assert check_mac_only(vani, "internal", RunTarget.MAC) is not None
    synth = [("lappi/synth-career", "synthetic-by-rule", None)]
    for target in RunTarget:
        assert check_mac_only(synth, None, target) is None
    with pytest.raises(TypeError):
        check_mac_only(vani, "private", "mac")  # type: ignore[arg-type]
    assert parse_visibility("private") is AdapterVisibility.PRIVATE


#: A call of the door: its name followed by an opening parenthesis.
_DOOR_CALL = re.compile(r"\bopen_training_data\(")


def test_no_production_door_caller_passes_a_literal_mac() -> None:
    """Every production caller of the door passes ``this_host()``, so no literal can state the
    Mac on another host. Tests may name targets; production sources may not."""
    sources = [
        *sorted((REPO / "python").rglob("*.py")),
        *sorted((REPO / "tools").rglob("*.py")),
    ]
    scanned = 0
    for path in sources:
        if "tests" in path.relative_to(REPO).parts or path.name == "pool_rule.py":
            continue
        text = path.read_text(encoding="utf-8")
        if not _DOOR_CALL.search(text) or "def open_training_data(" in text:
            continue
        scanned += 1
        assert "RunTarget.MAC" not in text, f"{path} calls the door and names RunTarget.MAC"
        assert "run_target=this_host()" in text, f"{path} calls the door without this_host()"
    assert scanned >= 3, f"only {scanned} door-calling sources were scanned"
