# ruff: noqa: E501, PTH118, PTH123
"""Read-only measurement for card ft-c5ea3e71 items 4 and 8 (lane wB, 2026-11-08).

Walks the given roots with lstat only (never opens a file for writing, never relinks), and
prints JSON: per root, regular files seen, regular files with st_nlink > 1 (count and up to 10
example paths), and, with --lines, the longest line in bytes of each *.jsonl file read in
bounded 1 MiB chunks. A root that does not exist or cannot be walked is reported, never counted
as clean.

    python3 -I measure_nlink_and_lines.py [--lines] ROOT [ROOT ...]
"""

from __future__ import annotations

import json
import os
import stat
import sys

CHUNK = 1 << 20


def longest_line(path: str) -> int:
    longest = cur = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            start = 0
            while True:
                i = chunk.find(b"\n", start)
                if i < 0:
                    cur += len(chunk) - start
                    break
                cur += i - start
                longest = max(longest, cur)
                cur = 0
                start = i + 1
    return max(longest, cur)


def walk(root: str, lines: bool) -> dict[str, object]:
    out: dict[str, object] = {"root": root, "exists": os.path.lexists(root)}
    if not out["exists"]:
        return out
    regular = multi = symlinks = 0
    examples: list[dict[str, object]] = []
    errors: list[str] = []
    jsonl: list[dict[str, object]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=lambda e: errors.append(str(e))):
        if ".git" in dirnames:
            dirnames.remove(".git")
        for name in filenames:
            p = os.path.join(dirpath, name)
            try:
                st = os.lstat(p)
            except OSError as e:
                errors.append(f"{p}: {e}")
                continue
            if stat.S_ISLNK(st.st_mode):
                symlinks += 1
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            regular += 1
            if st.st_nlink > 1:
                multi += 1
                if len(examples) < 10:
                    examples.append({"path": p, "nlink": st.st_nlink, "ino": st.st_ino})
            if lines and name.endswith((".jsonl", ".json", ".txt", ".csv", ".md", ".yaml", ".toml")):
                try:
                    jsonl.append({"path": p, "longest_line_bytes": longest_line(p)})
                except OSError as e:
                    errors.append(f"{p}: {e}")
    out.update(regular_files=regular, symlinks=symlinks, nlink_gt1=multi, nlink_examples=examples, errors=errors[:10], error_count=len(errors))
    if lines:
        jsonl.sort(key=lambda r: -int(r["longest_line_bytes"]))  # type: ignore[call-overload]
        out["jsonl_files"] = len(jsonl)
        out["jsonl_over_1MiB_line"] = [r for r in jsonl if int(r["longest_line_bytes"]) > CHUNK]  # type: ignore[call-overload]
        out["jsonl_longest_5"] = jsonl[:5]
    return out


def main(argv: list[str]) -> int:
    lines = "--lines" in argv
    roots = [a for a in argv if a != "--lines"]
    if not roots:
        print("usage: measure_nlink_and_lines.py [--lines] ROOT...", file=sys.stderr)
        return 2
    print(json.dumps([walk(r, lines) for r in roots], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
