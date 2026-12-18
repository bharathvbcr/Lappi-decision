"""Shared parity oracle and Python ingestion tests for reject-on-match secret and PII screening.

The oracle is ``fixtures/caller/code-screen-cases.json``. Rust's
``crates/qd-prep/src/code_screen.rs`` runs the exact same cases and must agree on every verdict.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

import build_commitpackft_pool as cp_builder  # noqa: E402

from qd_data.code_screen import SECRET_PREFIXES, screen_code, screen_code_fields  # noqa: E402
from qd_data.pool_builder import build_pool  # noqa: E402

ORACLE = json.loads((REPO / "fixtures/caller/code-screen-cases.json").read_text(encoding="utf-8"))


def _case_text(case: dict[str, object]) -> str:
    if "text" in case:
        return str(case["text"])
    parts = case["parts"]
    assert isinstance(parts, list)
    return "".join(str(p) for p in parts)


@pytest.mark.parametrize("case", ORACLE["cases"], ids=[c["name"] for c in ORACLE["cases"]])
def test_every_oracle_case_matches_its_verdict(case: dict[str, object]) -> None:
    text = _case_text(case)
    got = screen_code(text) or "clean"
    assert got == case["expect"], f"case={case['name']!r} text={text!r}"


def test_oracle_covers_all_twelve_secret_prefixes_and_code_decorators() -> None:
    assembled = [_case_text(c) for c in ORACLE["cases"]]
    for prefix in SECRET_PREFIXES:
        assert any(prefix in t for t in assembled), f"missing prefix {prefix!r} in oracle"
    joined = "\n".join(assembled)
    assert "@MainActor" in joined
    assert "@dataclass" in joined


def test_pool_builder_drops_secrets_and_pii_and_keeps_clean_code_byte_identical(
    tmp_path: Path,
) -> None:
    clean_swift = "@MainActor\nfinal class AppState {\n    func tick() -> Int { 1 }\n}\n"
    clean_py = "@dataclass\nclass Point:\n    x: int\n"
    (tmp_path / "clean.swift").write_text(clean_swift, encoding="utf-8")
    (tmp_path / "clean.py").write_text(clean_py, encoding="utf-8")
    (tmp_path / "secret.py").write_text(
        'TOKEN = "' + "ghp_" + '0123456789abcdef"\n', encoding="utf-8"
    )
    (tmp_path / "email.py").write_text("# owner: alice@example.com\nx = 1\n", encoding="utf-8")
    (tmp_path / "phone.py").write_text('SUPPORT = "(415) 555-1234"\n', encoding="utf-8")

    report = build_pool(tmp_path, repo="demo/repo", licence="MIT")
    by_path = {r.path: r.source for r in report.records}
    assert by_path == {"clean.swift": clean_swift, "clean.py": clean_py}
    assert report.skipped["secret_like"] == 1
    assert report.skipped["pii_email"] == 1
    assert report.skipped["pii_phone"] == 1


def _cp_row(commit: str, old_contents: str, new_contents: str) -> dict[str, str]:
    return {
        "commit": commit,
        "repos": "example/demo",
        "old_file": "src/a.py",
        "new_file": "src/a.py",
        "old_contents": old_contents,
        "new_contents": new_contents,
        "subject": "update",
        "message": "update\n",
        "lang": "Python",
        "license": "mit",
    }


def test_build_commitpackft_pool_screens_both_old_and_new_contents(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    clean_old = "@dataclass\nclass A:\n    x: int = 1\n"
    clean_new = "@dataclass\nclass A:\n    x: int = 2\n"
    rows = [
        _cp_row("c1", clean_old, clean_new),
        # Secret hidden only in old_contents (removed in new_contents)
        _cp_row("c2", 'KEY = "' + "AK" + 'IA0123456789ab"\n', "KEY = os.environ['KEY']\n"),
        # Email in new_contents
        _cp_row("c3", "x = 1\n", "# contact bob@company.org\nx = 2\n"),
        # Phone in old_contents
        _cp_row("c4", "TEL = '+44 20 7946 0958'\n", "TEL = ''\n"),
    ]
    (src_dir / "python.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    out_path = tmp_path / "pool.jsonl"
    report = cp_builder.build(src_dir, out_path, max_records=None)

    assert report["records"] == 1
    dropped = report["dropped_by_reason"]
    assert isinstance(dropped, dict)
    assert dropped["secret_like"] == 1
    assert dropped["pii_email"] == 1
    assert dropped["pii_phone"] == 1

    emitted = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(emitted) == 1
    assert emitted[0]["source"] == clean_new
    assert emitted[0]["prior_source"] == clean_old
    assert emitted[0]["hunks"] == [{"start_line": 3, "end_line": 3}]


def test_screen_code_fields_checks_all_arguments() -> None:
    assert screen_code_fields("clean", "alice@example.com") == "pii_email"
    assert screen_code_fields("clean", "@MainActor\nfunc a() {}") is None
