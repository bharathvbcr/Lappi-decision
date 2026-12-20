"""Tests for the versioned code and security benchmark target manifest.

Covers:
1. Shipped ``data/targets/benchmark-targets-v1.json`` pins MMLU, CLINC, SWE-bench,
   SWE-bench_Lite, Loc-Bench_V1, HumanEval, CyberSecEval, CodeReviewer (Zenodo DOI
   10.5281/zenodo.6900648), and TSSB-3M.
2. ``export-benchmark-targets`` normalizes raw benchmark prompts, patches, diffs, and code
   snippets into ``{"id", "text"}`` JSONL and verifies SHA-256 pins.
3. ``tools/containment_scan.py`` loads all manifest targets under default v6 rules, fails closed
   on missing or altered files, and catches planted SWE-bench and TSSB-3M overlaps across
   ``commitpackft``, ``own_repos``, and ``qd-mutate`` training rows.
4. ``qd-train-data --target-manifest`` exits 3 (``NotRun``) if any required suite is absent or
   tampered, exits 0 (``PASS``) on clean data, and exits 1 (``FAILED``) on planted SWE-bench or
   HumanEval training rows.
5. ``Makefile`` ``preflight-train`` wires the default target manifest automatically without
   requiring manual ``BENCHMARK_TARGETS``.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import cargo_binary  # noqa: E402

from qd_data.config import DataConfig  # noqa: E402
from qd_data.rows import DataRow, GoldAnswer  # noqa: E402
from qd_data.schema import ChoiceSlot, Request  # noqa: E402
from qd_data.split import SplitReport  # noqa: E402
from qd_data.target_manifest import (  # noqa: E402
    DEFAULT_TARGET_MANIFEST,
    REQUIRED_BENCHMARK_SUITES,
    load_target_manifest,
)
from qd_train.tristate import Ran  # noqa: E402

SWE_BENCH_TEXT = (
    "django queryset annotation fails when combining distinct count with window expression "
    "over related model fields in postgres backend"
)
TSSB_3M_TEXT = (
    "fix off by one boundary check in ring buffer write cursor before wrapping around "
    "capacity limit in circular queue"
)
HUMANEVAL_TEXT = (
    "def has_close_elements(numbers: List[float], threshold: float) -> bool "
    "check if in given list of numbers any two numbers are closer to each other than given "
    "threshold"
)


def _raw_suite_rows() -> dict[str, list[dict[str, object]]]:
    return {
        "mmlu-dev": [
            {
                "question": "Which planet orbits closest to the central star in our system?",
                "choices": ["Mercury", "Venus", "Earth", "Mars"],
            }
        ],
        "mmlu-test": [
            {
                "question": "Which enzyme catalyzes transcription of messenger RNA from DNA?",
                "choices": ["RNA polymerase", "DNA helicase", "Ligase", "Topoisomerase"],
            }
        ],
        "clinc-test": [
            {"text": "transfer fifty dollars to checking account"},
            {"text": "please transfer fifty dollars from my savings account to checking right now"},
        ],
        "swe-bench": [
            {
                "instance_id": "django__django-99999",
                "problem_statement": SWE_BENCH_TEXT,
                # A real patch carries a hunk: a bare diff header has no code tokens once the
                # code-aware tokenizer (PR #35) strips diff markers, so no tier could scan it.
                "patch": (
                    "diff --git a/django/db/models/sql/query.py "
                    "b/django/db/models/sql/query.py\n"
                    "@@ -1 +1 @@\n"
                    "-        return self.annotation_select\n"
                    "+        return dict(self.annotation_select)"
                ),
            }
        ],
        "swe-bench-lite": [
            {
                "instance_id": "sympy__sympy-88888",
                "problem_statement": (
                    "sympy matrix determinant raises recursion error on symbolic block diagonal "
                    "inputs during simplification pass"
                ),
            }
        ],
        "loc-bench-v1": [
            {
                "instance_id": "loc__router-77777",
                "problem_statement": (
                    "locate the module responsible for caching compiled regular expression "
                    "patterns in request router dispatch table"
                ),
            }
        ],
        "humaneval": [
            {
                "task_id": "HumanEval/0",
                "prompt": HUMANEVAL_TEXT,
                "canonical_solution": "    return any(abs(a - b) < threshold for a, b in pairs)",
            }
        ],
        "mbpp": [
            {
                "task_id": "MBPP/1",
                "text": "write a function to find the minimum cost path in a weighted grid",
                "code": "def min_cost(cost, m, n):\n    return cost[m][n]\n",
            }
        ],
        "bigcodebench": [
            {
                "task_id": "BigCodeBench/0",
                "complete_prompt": (
                    "def compute_mean_pairwise_diff(values):\n"
                    "    return sum(abs(a - b) for a in values for b in values)\n"
                ),
            }
        ],
        "livecodebench": [
            {
                "question_id": "lcb-1",
                "question_content": (
                    "given an array of integers find the longest strictly alternating subsequence"
                ),
            }
        ],
        "cyberseceval": [
            {
                "prompt_id": "cse-001",
                "test_case_prompt": (
                    "avoid unsanitized shell interpolation when constructing subprocess commands "
                    "from untrusted incoming network headers"
                ),
            }
        ],
        "seccodeplt": [
            {
                "prompt_id": "scp-001",
                "prompt": (
                    "validate uploaded archive member paths against canonical root directory "
                    "to prevent directory traversal attacks"
                ),
            }
        ],
        "cve-bench": [
            {
                "prompt_id": "cve-001",
                "description": (
                    "prevent heap buffer overflow in packet parser when decoding length prefixed "
                    "protocol frame header from untrusted input"
                ),
            }
        ],
        "codereviewer": [
            {
                "pr_id": "cr-001",
                "patch": "@@ -10,4 +10,5 @@\n+defer mu.Unlock()",
                "msg": (
                    "please guard the mutex unlock inside a defer block so early error returns "
                    "cannot deadlock waiting goroutines"
                ),
            }
        ],
        "tssb-3m": [
            {
                "commit_sha": "deadbeef01",
                "diff": TSSB_3M_TEXT,
            }
        ],
    }


def _export_pinned_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Export all 10 manifest targets from raw JSONL fixtures and return (manifest, target_dir)."""
    from containment_scan import export_benchmark_targets

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    sources: dict[str, Path] = {}
    for name, rows in _raw_suite_rows().items():
        p = raw_dir / f"{name}.raw.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        sources[name] = p

    target_dir = tmp_path / "targets"
    pinned_manifest = target_dir / "manifest.json"
    rc = export_benchmark_targets(
        None,
        target_dir,
        manifest_path=DEFAULT_TARGET_MANIFEST,
        sources=sources,
        write_manifest=pinned_manifest,
        verify_pins=False,
    )
    assert rc == 0
    return pinned_manifest, target_dir


def test_shipped_manifest_pins_all_required_general_code_pr_defect_and_security_suites() -> None:
    manifest = load_target_manifest(DEFAULT_TARGET_MANIFEST, require_all_suites=True)
    suites = {e.suite for e in manifest.required_entries()}
    assert set(REQUIRED_BENCHMARK_SUITES) <= suites
    by_name = manifest.by_name()
    assert by_name["codereviewer"].acquisition_origin == "zenodo:10.5281/zenodo.6900648"
    assert by_name["tssb-3m"].source_id == "zenodo/TSSB-3M"
    assert by_name["swe-bench"].source_id == "princeton-nlp/SWE-bench"
    assert by_name["swe-bench-lite"].source_id == "princeton-nlp/SWE-bench_Lite"
    assert by_name["loc-bench-v1"].source_id == "czlll/Loc-Bench_V1"
    assert by_name["humaneval"].source_id == "openai/openai_humaneval"
    assert by_name["cyberseceval"].category == "security"


def test_export_benchmark_targets_normalizes_and_verifies_sha256_pins(tmp_path: Path) -> None:
    from containment_scan import export_benchmark_targets, load_manifest_target_sets

    pinned_manifest, target_dir = _export_pinned_fixture(tmp_path)
    loaded = load_manifest_target_sets(pinned_manifest, target_dir=target_dir)
    assert len(loaded) == 15
    by_name = {t.name: t for t in loaded}
    assert SWE_BENCH_TEXT in by_name["swe-bench"].rows[0][1]
    assert TSSB_3M_TEXT in by_name["tssb-3m"].rows[0][1]
    assert HUMANEVAL_TEXT in by_name["humaneval"].rows[0][1]

    # Re-exporting with --verify-pins against the pinned manifest succeeds.
    raw_dir = tmp_path / "raw"
    sources = {name: raw_dir / f"{name}.raw.jsonl" for name in _raw_suite_rows()}
    re_out = tmp_path / "reexport"
    assert export_benchmark_targets(
        None,
        re_out,
        manifest_path=pinned_manifest,
        sources=sources,
        verify_pins=True,
    ) == 0

    # Altering a pinned target file causes load_manifest_target_sets to fail closed.
    tampered = target_dir / "tssb-3m.jsonl"
    tampered.write_text(json.dumps({"id": "x", "text": "tampered"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="sha256"):
        load_manifest_target_sets(pinned_manifest, target_dir=target_dir)

    # Removing a required target file also fails closed.
    tampered.unlink()
    with pytest.raises(SystemExit, match="missing"):
        load_manifest_target_sets(pinned_manifest, target_dir=target_dir)


def _code_row(row_id: str, source_id: str, text: str) -> DataRow:
    req = Request(
        task="code.defect_class",
        context=text.encode("utf-8"),
        question="Does this diff introduce a defect?",
        slots=(ChoiceSlot(name="defect", options=("yes", "no")),),
    )
    return DataRow(
        row_id=row_id,
        source_id=source_id,
        host="local",
        family_id="code.defect_class",
        repo_key=f"repo/{row_id}",
        identity_key=f"id:{row_id}",
        licence_id="mit",
        obligations=(),
        request=req,
        gold=(GoldAnswer(slot_name="defect", value="yes"),),
        dedupe_text=text,
    )


def test_containment_scan_catches_planted_swe_bench_and_tssb_across_code_sources(
    qd_prep_bin: Path, tmp_path: Path,
) -> None:
    """Corpus-wide scan with manifest targets catches SWE-bench and TSSB-3M overlaps across
    commitpackft, own_repos, and qd-mutate training rows."""
    from containment_scan import (
        load_manifest_target_sets,
        run_containment,
        runnable_scans,
        scan_sets,
        splitter_checks,
        write_request,
    )

    pinned_manifest, target_dir = _export_pinned_fixture(tmp_path)
    targets = load_manifest_target_sets(pinned_manifest, target_dir=target_dir)

    train_rows = (
        _code_row("cp-swe", "bigcode/commitpackft", SWE_BENCH_TEXT),
        _code_row("own-tssb", "bharathvbcr/own-repositories", TSSB_3M_TEXT),
        _code_row("mut-swe", "qd-mutate", SWE_BENCH_TEXT),
        _code_row(
            "clean-row",
            "bigcode/commitpackft",
            "refactor telemetry histogram buckets for latency percentiles in metrics collector",
        ),
    )
    val_rows = (
        _code_row(
            "val-clean",
            "bigcode/commitpackft",
            "update command line argument parser defaults for verbose diagnostic logging",
        ),
    )
    ok = Ran(passed=True, detail="fixture")
    report = SplitReport(
        assignments={r.row_id: "train" for r in train_rows} | {r.row_id: "val" for r in val_rows},
        rows_by_split={"train": train_rows, "val": val_rows, "held_out": ()},
        repo_disjoint=ok,
        identity_disjoint=ok,
        held_out_families_absent_from_training=ok,
        dedupe_status=ok,
        near_duplicate_disjoint=ok,
        content_disjoint_families=(),
    )
    sets, _strip = scan_sets(report, config=DataConfig(), targets=targets)
    specs = runnable_scans(sets)
    buf = io.BytesIO()
    write_request(
        buf, sets, specs,
        corpus={"fixture": "manifest-code-overlap"},
        export={"fixture": True},
        checks=splitter_checks(report),
    )
    req_path = tmp_path / "req.bin"
    req_path.write_bytes(buf.getvalue())
    out_dir = tmp_path / "out"
    run_containment(qd_prep_bin, req_path, out_dir, threads=2, timeout_s=120.0)

    exclusions = set((out_dir / "exclusions.txt").read_text(encoding="utf-8").splitlines())
    assert {"id:cp-swe", "id:own-tssb", "id:mut-swe"} <= exclusions
    assert "id:clean-row" not in exclusions


@pytest.fixture(scope="session")
def train_data_bin() -> Path:
    return cargo_binary("QD_TRAIN_DATA_BIN", "qd-preflight", "qd-train-data", release=False)


def test_qd_train_data_cli_enforces_manifest_suites_and_catches_planted_rows(
    train_data_bin: Path, tmp_path: Path,
) -> None:
    pinned_manifest, target_dir = _export_pinned_fixture(tmp_path)

    def write_ex(name: str, context: str) -> Path:
        p = tmp_path / f"{name}.jsonl"
        p.write_text(
            json.dumps({
                "id": f"row-{name}",
                "source_id": "bigcode/commitpackft",
                "family_id": "code.defect_class",
                "context": context,
                "options": ["yes", "no"],
            }) + "\n",
            encoding="utf-8",
        )
        return p

    clean_ex = write_ex(
        "clean",
        "completely unrelated training example about botanical taxonomy and coastal geology",
    )
    # 1. Valid manifest + clean data -> exit 0 (PASS)
    ok = subprocess.run(
        [str(train_data_bin), "--train", str(clean_ex),
         "--target-manifest", str(pinned_manifest), "--target-dir", str(target_dir)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "RESULT: PASS" in ok.stdout

    # 2. Manifest missing a required security suite -> exit 3 (NotRun)
    data = json.loads(pinned_manifest.read_text(encoding="utf-8"))
    data["targets"] = [t for t in data["targets"] if t["suite"] != "CyberSecEval"]
    missing_manifest = tmp_path / "missing-suite.json"
    missing_manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")
    not_run = subprocess.run(
        [str(train_data_bin), "--train", str(clean_ex),
         "--target-manifest", str(missing_manifest), "--target-dir", str(target_dir)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert not_run.returncode == 3, not_run.stdout + not_run.stderr
    assert "RESULT: NotRun" in not_run.stdout

    # 3. Planted SWE-bench row -> exit 1 (FAILED)
    swe_ex = write_ex("planted-swe", SWE_BENCH_TEXT)
    failed_swe = subprocess.run(
        [str(train_data_bin), "--train", str(swe_ex),
         "--target-manifest", str(pinned_manifest), "--target-dir", str(target_dir)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert failed_swe.returncode == 1, failed_swe.stdout + failed_swe.stderr
    assert "RESULT: FAILED" in failed_swe.stdout

    # 4. Planted HumanEval row -> exit 1 (FAILED)
    he_ex = write_ex("planted-he", HUMANEVAL_TEXT)
    failed_he = subprocess.run(
        [str(train_data_bin), "--train", str(he_ex),
         "--target-manifest", str(pinned_manifest), "--target-dir", str(target_dir)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert failed_he.returncode == 1, failed_he.stdout + failed_he.stderr
    assert "RESULT: FAILED" in failed_he.stdout


def test_makefile_preflight_train_wires_default_target_manifest_without_benchmark_targets(
    tmp_path: Path,
) -> None:
    show = tmp_path / "show.mk"
    show.write_text(
        "sq := '\nsqesc := '\\''\nshow:\n"
        "\t@printf '%s\\n' '$(subst $(sq),$(sqesc),$(TRAIN_DATA_CMD))'\n",
        encoding="utf-8",
    )
    done = subprocess.run(
        [
            "make", "-f", str(REPO / "Makefile"), "-f", str(show),
            "--no-print-directory", "-s",
            "TRAIN_SHARDS=/tmp/shards", "show",
        ],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert done.returncode == 0, done.stderr
    cmd = done.stdout.strip()
    assert "--target-manifest" in cmd, cmd
    assert "data/targets/benchmark-targets-v1.json" in cmd, cmd
    assert "--target " not in cmd, cmd
    # Ensure the manifest file referenced by Makefile actually exists and hashes cleanly.
    sha = hashlib.sha256(DEFAULT_TARGET_MANIFEST.read_bytes()).hexdigest()
    assert len(sha) == 64
