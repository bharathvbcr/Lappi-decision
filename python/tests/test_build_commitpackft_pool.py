"""Integration tests for ``tools/build_commitpackft_pool.py`` and ``qd-prep sanitize``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))

import build_commitpackft_pool as bcp  # noqa: E402

from qd_data.sanitize import SanitizerUnavailable  # noqa: E402


def _row(
    commit: str,
    old_contents: str,
    new_contents: str,
    *,
    path: str = "app.py",
    lang: str = "python",
) -> dict[str, object]:
    return {
        "commit": commit,
        "repos": "acme/demo",
        "old_file": path,
        "new_file": path,
        "old_contents": old_contents,
        "new_contents": new_contents,
        "subject": "fix bug",
        "message": "fix bug",
        "lang": lang,
        "license": "mit",
    }


def test_commitpackft_pool_redacts_header_emails_preserves_hunks_and_rejects_secrets(
    tmp_path: Path, qd_prep: Path
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    old_py = (
        "# Copyright 2026 Alice <alice@example.com>\n"
        "# Support: +1 (415) 555-1234\n"
        "from dataclasses import dataclass\n"
        "\n"
        "@dataclass\n"
        "class Box:\n"
        "    value: int = 1\n"
    )
    new_py = (
        "# Copyright 2026 Alice <alice@example.com>\n"
        "# Support: +1 (415) 555-1234\n"
        "from dataclasses import dataclass\n"
        "\n"
        "@dataclass\n"
        "class Box:\n"
        "    value: int = 2\n"
    )
    secret_old = "KEY = 'none'\n"
    secret_new = "KEY = 'ghp_1234567890abcdef1234'\n"
    broken_old = "def broken(:\n    # owner@example.com\n    return 1\n"
    broken_new = "def broken(:\n    # owner@example.com\n    return 2\n"

    rows = [
        _row("c1", old_py, new_py),
        _row("c2", secret_old, secret_new),
        _row("c3", broken_old, broken_new),
    ]
    (src / "python.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    out_path = tmp_path / "out" / "pool.jsonl"
    manifest = bcp.build(src, out_path, max_records=None)

    assert manifest["records"] == 1, manifest
    assert manifest["dropped_by_reason"]["sanitize:secret_like"] == 1
    assert manifest["dropped_by_reason"]["sanitize:parse_failed"] == 1
    assert manifest["sanitization"]["redacted_records"] == 1
    assert manifest["sanitization"]["emails_redacted"] == 2
    assert manifest["sanitization"]["phones_redacted"] == 2

    written = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(written) == 1
    rec = written[0]
    assert rec["id"] == "c1:app.py"
    assert "[EMAIL]" in rec["source"] and "alice@example.com" not in rec["source"]
    assert "[PHONE]" in rec["source"] and "415" not in rec["source"]
    assert "@dataclass" in rec["source"]
    assert "[EMAIL]" in rec["prior_source"] and "alice@example.com" not in rec["prior_source"]
    # Line 7 is the only changed line; line counts stayed unchanged so the hunk span stays (7, 7).
    assert rec["hunks"] == [{"start_line": 7, "end_line": 7}]
    assert rec["source"].splitlines()[6] == "    value: int = 2"
    assert rec["prior_source"].splitlines()[6] == "    value: int = 1"


def test_commitpackft_pool_fails_loudly_when_qd_prep_binary_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "python.jsonl").write_text(
        json.dumps(_row("c1", "x = 1\n", "x = 2\n")) + "\n", encoding="utf-8"
    )
    out_path = tmp_path / "out" / "pool.jsonl"

    monkeypatch.delenv("QD_PREP_BIN", raising=False)
    with pytest.raises(SanitizerUnavailable, match="QD_PREP_BIN is unset"):
        bcp.build(src, out_path, max_records=None)
    assert not out_path.exists()

    monkeypatch.setenv("QD_PREP_BIN", "/nonexistent/qd-prep")
    with pytest.raises(SanitizerUnavailable, match="not an absolute path to an executable"):
        bcp.build(src, out_path, max_records=None)
    assert not out_path.exists()
