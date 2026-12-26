"""Unit tests for tools/check_ojas_pin_parity.py."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_ojas_pin_parity as parity  # noqa: E402

SHA_A = "a" * 40
SHA_B = "b" * 40


class TestOjasPinParity(unittest.TestCase):
    def _write_lock(self, root: Path, sha: str) -> Path:
        lock = root / "upstream.lock.json"
        payload = {
            "schema_version": 1,
            "ojas": {"url": "https://example/ojas.git", "revision": sha},
        }
        lock.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        return lock

    def _write_cuda_pins(self, cuda_dir: Path, root_sha: str, trainer_sha: str) -> None:
        (cuda_dir / "qd-train-cuda").mkdir(parents=True, exist_ok=True)
        (cuda_dir / "OJAS_PIN").write_text(f"{root_sha}\n", encoding="utf-8")
        (cuda_dir / "qd-train-cuda" / "OJAS_PIN").write_text(f"{trainer_sha}\n", encoding="utf-8")

    def test_passes_when_all_three_pins_agree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = self._write_lock(root, SHA_A)
            cuda = root / "ojas-cuda"
            self._write_cuda_pins(cuda, SHA_A, SHA_A)
            errors = parity.check_parity(lock, ojas_cuda_dir=cuda, require_ojas_cuda=True)
            self.assertEqual(errors, [])

    def test_fails_when_root_ojas_pin_disagrees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = self._write_lock(root, SHA_A)
            cuda = root / "ojas-cuda"
            self._write_cuda_pins(cuda, SHA_B, SHA_A)
            errors = parity.check_parity(lock, ojas_cuda_dir=cuda, require_ojas_cuda=True)
            self.assertTrue(any("ojas-cuda/OJAS_PIN" in e for e in errors), errors)

    def test_fails_when_trainer_ojas_pin_disagrees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = self._write_lock(root, SHA_A)
            cuda = root / "ojas-cuda"
            self._write_cuda_pins(cuda, SHA_A, SHA_B)
            errors = parity.check_parity(lock, ojas_cuda_dir=cuda, require_ojas_cuda=True)
            self.assertTrue(any("qd-train-cuda/OJAS_PIN" in e for e in errors), errors)

    def test_fails_on_invalid_sha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = self._write_lock(root, "not-a-sha")
            errors = parity.check_parity(lock)
            self.assertTrue(errors)

    def _main(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = parity.main(list(argv))
        return code, out.getvalue()

    def test_absent_siblings_are_reported_as_not_compared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = self._write_lock(root, SHA_A)
            (root / "ojas").mkdir()  # a directory, but no git checkout
            code, out = self._main(
                "--lock", str(lock),
                "--ojas-dir", str(root / "ojas"),
                "--ojas-cuda-dir", str(root / "ojas-cuda"),
            )
            self.assertEqual(code, 0)
            self.assertNotIn("OK", out)
            self.assertEqual(out.count("NOT COMPARED"), 2, out)

    def test_ok_names_only_what_was_compared(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "ojas"
            git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(
                [*git, "-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "x"],
                check=True,
            )
            head = subprocess.run(
                [*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
            ).stdout.strip()
            lock = self._write_lock(root, head)
            code, out = self._main(
                "--lock", str(lock),
                "--ojas-dir", str(repo),
                "--ojas-cuda-dir", str(root / "ojas-cuda"),
            )
            self.assertEqual(code, 0)
            ok, absent = out.splitlines()
            self.assertIn("OK", ok)
            self.assertNotIn("OJAS_PIN", ok)
            self.assertIn("NOT COMPARED", absent)


if __name__ == "__main__":
    unittest.main()
