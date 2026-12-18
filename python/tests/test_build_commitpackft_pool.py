"""Upstream content and record-ID deduplication in ``tools/build_commitpackft_pool.py``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))

import build_commitpackft_pool as builder  # noqa: E402


def _raw_row(
    *,
    commit: str,
    repo: str,
    path: str,
    old_contents: str,
    new_contents: str,
) -> dict[str, str]:
    return {
        "commit": commit,
        "repos": repo,
        "old_file": path,
        "new_file": path,
        "old_contents": old_contents,
        "new_contents": new_contents,
        "subject": "fix bug",
        "message": "fix bug\n",
        "lang": "Python",
        "license": "mit",
    }


def test_build_commitpackft_pool_deduplicates_record_ids_and_content(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    rows = [
        _raw_row(
            commit="aaa111",
            repo="org/one",
            path="a.py",
            old_contents="def f():\n    return 1\n",
            new_contents="def f():\n    return 2\n",
        ),
        # Duplicate record ID (same commit + new_file) with different content.
        _raw_row(
            commit="aaa111",
            repo="org/one",
            path="a.py",
            old_contents="def g():\n    return 10\n",
            new_contents="def g():\n    return 20\n",
        ),
        # Distinct commit/path/repo, identical (new_contents, old_contents) -> content dedupe.
        _raw_row(
            commit="bbb222",
            repo="org/two",
            path="copy.py",
            old_contents="def f():\n    return 1\n",
            new_contents="def f():\n    return 2\n",
        ),
        # Distinct commit and content -> kept.
        _raw_row(
            commit="ccc333",
            repo="org/one",
            path="unique.py",
            old_contents="def h():\n    return 3\n",
            new_contents="def h():\n    return 4\n",
        ),
    ]
    (src / "python.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows),
        encoding="utf-8",
    )

    out = tmp_path / "pool.jsonl"
    manifest = builder.build(src, out, max_records=None)
    emitted = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]

    assert [r["id"] for r in emitted] == ["aaa111:a.py", "ccc333:unique.py"]
    assert manifest["records"] == 2
    assert manifest["dropped_by_reason"]["duplicate record id"] == 1
    assert manifest["dropped_by_reason"]["duplicate content (sha256)"] == 1
