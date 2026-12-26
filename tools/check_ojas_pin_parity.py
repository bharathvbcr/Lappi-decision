#!/usr/bin/env python3
"""Verify ojas revision parity across Lappi-decision/upstream.lock.json and ojas-cuda pins.

Checks:
1. Lappi-decision/upstream.lock.json declares a valid 40-char lowercase hex ojas revision.
2. If --ojas-dir is provided (or ../ojas exists) and is a git checkout, its HEAD matches.
3. If --ojas-cuda-dir is provided (or ../ojas-cuda exists), both ojas-cuda/OJAS_PIN and
   ojas-cuda/qd-train-cuda/OJAS_PIN are valid 40-char lowercase hex SHAs and match
   upstream.lock.json exactly. Pass --require-ojas-cuda to fail if the sibling is absent.

A sibling that is not there is reported as NOT COMPARED, never as agreement.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def validate_sha(value: str, label: str) -> str:
    sha = value.strip()
    if not SHA_RE.match(sha):
        raise ValueError(f"{label} must be a 40-character lowercase hex commit SHA, got {sha!r}")
    return sha


def read_lock_sha(lock_path: Path) -> str:
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    ojas = data.get("ojas")
    if not isinstance(ojas, dict) or not isinstance(ojas.get("revision"), str):
        raise ValueError(f"{lock_path}: missing string field ojas.revision")
    return validate_sha(ojas["revision"], f"{lock_path} (ojas.revision)")


def read_pin_file(path: Path, label: str) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1:
        raise ValueError(f"{label} ({path}) must contain a single line, found {len(lines)}")
    return validate_sha(lines[0], label)


def check_parity(
    lock_path: Path,
    ojas_dir: Path | None = None,
    ojas_cuda_dir: Path | None = None,
    require_ojas_cuda: bool = False,
) -> list[str]:
    errors: list[str] = []
    try:
        lappi_sha = read_lock_sha(lock_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [str(exc)]

    if ojas_dir is not None and (ojas_dir / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(ojas_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            errors.append(f"failed to read git HEAD from {ojas_dir}: {res.stderr.strip()}")
        else:
            ojas_head = res.stdout.strip()
            if ojas_head != lappi_sha:
                errors.append(
                    f"ojas checkout HEAD ({ojas_head}) disagrees with {lock_path} ({lappi_sha})"
                )

    if ojas_cuda_dir is not None and ojas_cuda_dir.is_dir():
        for rel, label in [
            ("OJAS_PIN", "ojas-cuda/OJAS_PIN"),
            ("qd-train-cuda/OJAS_PIN", "ojas-cuda/qd-train-cuda/OJAS_PIN"),
        ]:
            pin_path = ojas_cuda_dir / rel
            if not pin_path.is_file():
                errors.append(f"missing {label} at {pin_path}")
                continue
            try:
                pin_sha = read_pin_file(pin_path, label)
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
                continue
            if pin_sha != lappi_sha:
                errors.append(
                    f"{label} ({pin_sha}) disagrees with {lock_path} ({lappi_sha})"
                )
    elif require_ojas_cuda:
        errors.append(f"required ojas-cuda directory not found: {ojas_cuda_dir}")

    return errors


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock",
        type=Path,
        default=repo_root / "upstream.lock.json",
        help="Path to Lappi-decision/upstream.lock.json",
    )
    parser.add_argument(
        "--ojas-dir",
        type=Path,
        default=repo_root.parent / "ojas",
        help="Optional sibling ojas checkout to verify HEAD against",
    )
    parser.add_argument(
        "--ojas-cuda-dir",
        type=Path,
        default=repo_root.parent / "ojas-cuda",
        help="Optional sibling ojas-cuda checkout to verify OJAS_PIN and qd-train-cuda/OJAS_PIN",
    )
    parser.add_argument(
        "--require-ojas-cuda",
        action="store_true",
        help="Fail if --ojas-cuda-dir is absent",
    )
    args = parser.parse_args(argv)

    errors = check_parity(
        lock_path=args.lock,
        ojas_dir=args.ojas_dir,
        ojas_cuda_dir=args.ojas_cuda_dir,
        require_ojas_cuda=args.require_ojas_cuda,
    )
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    lappi_sha = read_lock_sha(args.lock)
    compared: list[str] = []
    absent: list[str] = []
    if (args.ojas_dir / ".git").exists():
        compared.append("ojas checkout HEAD")
    else:
        absent.append(f"ojas checkout HEAD (no git checkout at {args.ojas_dir})")
    if args.ojas_cuda_dir.is_dir():
        compared.extend(["ojas-cuda/OJAS_PIN", "ojas-cuda/qd-train-cuda/OJAS_PIN"])
    else:
        absent.append(f"ojas-cuda pins (no directory at {args.ojas_cuda_dir})")
    if compared:
        print(f"ojas pin parity OK ({lappi_sha}): {', '.join(compared)}")
    for what in absent:
        print(f"NOT COMPARED with {lappi_sha}: {what}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
