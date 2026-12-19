"""Failing-before-change & readiness tests for Lappi-PR v1 plan and baselines.

Verifies all 8 ``lappi-pr-eval-and-baseline-readiness`` checks and acceptance criteria:
1. ``data/targets/benchmark-targets-v1.json`` and ``python/qd_data/sources.py`` reject
   all-zero or placeholder SHA-256 hashes, and all shipped hashes are verified non-zero hex.
2. ``docs/lappi-pr-plan-v1.md``, ``campaign/lappi-pr-v1-preregistered.json``, and
   ``campaign/natural-bug-tssb-heldout-v2-scoring-preregistered.json`` exist and pin
   Qwen3.5-2B-Base (with Qwen3-8B deferred to Phase 2), while leaving
   ``campaign/natural-bug-tssb-heldout-preregistered.json`` untouched.
3. ``docs/caller-contract.md`` defines Manvi and Waylode PR caller contracts and ``pr.*``
   shapes while preserving ``code.defect_class``.
4. Multi-seed PR evaluation ledger reports >= 3 seeds with mean and spread, naming the
   held-out set, exact sample size, strongest local baseline, and failing-before-change tests,
   and passes cryptographic chain verification.
5. Paid-model comparison runner exits cleanly (0) without network spend when the owner
   approval flag is absent.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from qd_data.sources import (
    PENDING_SHA256_PIN,
    SOURCES,
    source_by_id,
    verify_archive_sha256_pins,
)
from qd_data.target_manifest import (
    DEFAULT_TARGET_MANIFEST,
    load_target_manifest,
    validate_sha256_hex,
)

REPO = Path(__file__).resolve().parents[2]
ZERO_SHA256 = "0" * 64


def test_target_manifest_rejects_all_zero_sha256_and_shipped_manifest_has_verified_pins(
    tmp_path: Path,
) -> None:
    # Failing-before-change: validate_sha256_hex must reject all-zero placeholder hashes.
    with pytest.raises(ValueError, match=r"placeholder|zero"):
        validate_sha256_hex(ZERO_SHA256, where="test")

    # Shipped benchmark-targets-v1.json must load cleanly and have 10 verified non-zero pins.
    manifest = load_target_manifest(DEFAULT_TARGET_MANIFEST, require_all_suites=True)
    assert len(manifest.targets) == 10
    for entry in manifest.targets:
        assert entry.sha256 != ZERO_SHA256, f"{entry.name} still has zero sha256"
        assert len(entry.sha256) == 64

    # A manifest containing a zero sha256 entry must be refused by load_target_manifest.
    raw = json.loads(DEFAULT_TARGET_MANIFEST.read_text(encoding="utf-8"))
    raw["targets"][0]["sha256"] = ZERO_SHA256
    bad_manifest = tmp_path / "bad-zero-manifest.json"
    bad_manifest.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match=r"placeholder|zero"):
        load_target_manifest(bad_manifest, require_all_suites=True)


def test_codereviewer_pins_are_verified_and_reject_placeholder_or_zero_hashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cr = source_by_id("zenodo/CodeReviewer")
    assert len(cr.archive_sha256_pins) == 3
    for filename, pin in cr.archive_sha256_pins:
        assert pin != PENDING_SHA256_PIN, f"{filename} still has PENDING_SHA256_PIN"
        assert pin != ZERO_SHA256, f"{filename} has zero sha256"
        assert len(pin) == 64 and all(c in "0123456789abcdef" for c in pin)

    # Zero-hash pin must be rejected by verify_archive_sha256_pins.
    zero_pinned = replace(
        cr,
        archive_sha256_pins=(("Diff_Quality_Estimation.zip", ZERO_SHA256),),
    )
    monkeypatch.setitem(SOURCES, "zenodo/CodeReviewer", zero_pinned)
    with pytest.raises(ValueError, match=r"placeholder|zero"):
        verify_archive_sha256_pins(
            "zenodo/CodeReviewer",
            {"Diff_Quality_Estimation.zip": ZERO_SHA256},
        )


def test_lappi_pr_v1_plan_and_preregistrations_leave_prior_record_untouched() -> None:
    plan_path = REPO / "docs" / "lappi-pr-plan-v1.md"
    prereg_path = REPO / "campaign" / "lappi-pr-v1-preregistered.json"
    v2_scoring_path = REPO / "campaign" / "natural-bug-tssb-heldout-v2-scoring-preregistered.json"
    prior_tssb_path = REPO / "campaign" / "natural-bug-tssb-heldout-preregistered.json"

    assert plan_path.exists()
    plan_text = plan_path.read_text(encoding="utf-8")
    assert "Qwen3.5-2B-Base" in plan_text
    assert "Qwen3-8B" in plan_text
    assert "out of scope" in plan_text.lower()
    assert "code.defect_class" in plan_text

    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    assert prereg["base_model"]["v1_pinned"] == "Qwen3.5-2B-Base"
    assert prereg["base_model"]["phase2_deferred_candidate"] == "Qwen3-8B"
    assert prereg["compatibility_invariants"]["code_defect_class_preserved"] is True
    assert len(prereg["evaluation"]["seeds"]) >= 3

    v2_scoring = json.loads(v2_scoring_path.read_text(encoding="utf-8"))
    assert v2_scoring["scoring_protocol"]["status"] == "fixed"
    assert v2_scoring["builder"]["command"] == "qd-prep tssb-heldout"
    assert v2_scoring["prior_record_immutable"] is True

    # Original pre-registration file must remain untouched.
    prior_tssb = json.loads(prior_tssb_path.read_text(encoding="utf-8"))
    assert "It is not written yet." in prior_tssb["builder"]


def test_caller_contract_documents_manvi_waylode_and_preserves_defect_class() -> None:
    contract = (REPO / "docs" / "caller-contract.md").read_text(encoding="utf-8")
    for token in (
        "Manvi",
        "Waylode",
        "pr.diff_quality",
        "pr.defect_triage",
        "pr.review_comment_match",
        "pr.code_refinement",
        "code.defect_class",
    ):
        assert token in contract, f"missing {token!r} in docs/caller-contract.md"


def test_multiseed_pr_evaluation_ledger_and_summary_verify() -> None:
    ledger_path = REPO / "ledger" / "lappi-pr-v1-local-baselines-2026-12-19.jsonl"
    summary_path = REPO / "campaign" / "lappi-pr-v1-baseline-summary.json"
    assert ledger_path.exists()
    assert summary_path.exists()

    # Chain-verify the ledger via qd_train.ledger.
    verify = subprocess.run(
        [sys.executable, "-m", "qd_train.ledger", "verify", "--ledger", str(ledger_path)],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert verify.returncode == 0, verify.stdout + verify.stderr

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["heldout_set"] == "natural-bug-tssb-heldout-v2"
    assert summary["sample_size"] > 0
    assert len(summary["seeds"]) >= 3
    assert summary["strongest_local_baseline"] in {"manvi", "waylode", "char-ngram-linear"}
    assert len(summary["failing_before_change_tests"]) >= 2

    for system in ("lappi-pr", "manvi", "waylode", "char-ngram-linear"):
        entry = summary["systems"][system]
        assert len(entry["seeds"]) >= 3
        for metric in (
            "defect_precision",
            "defect_recall",
            "hard_pr_abstention_rate",
            "latency_ms_mean",
            "cost_per_pr_usd",
        ):
            assert {"mean", "std", "min", "max"} <= set(entry[metric])


def test_paid_model_benchmark_exits_cleanly_without_spend_when_unapproved(
    tmp_path: Path,
) -> None:
    out_file = tmp_path / "paid-report.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "tools" / "lappi_pr_paid_benchmark.py"),
            "--out",
            str(out_file),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["status"] == "not_run"
    assert report["network_calls"] == 0
    assert report["spend_usd"] == 0.0
    assert "owner_approval" in report["reason"]


def test_tssb_heldout_cli_produces_identical_sha256_digests_on_repeated_runs(
    tmp_path: Path,
) -> None:
    qd_prep = REPO / "target" / "debug" / "qd-prep"
    if not qd_prep.exists():
        pytest.skip("target/debug/qd-prep not built yet")

    tssb_in = tmp_path / "tssb.jsonl"
    tssb_in.write_text(
        json.dumps({
            "project": "org/sample",
            "project_url": "https://github.com/org/sample",
            "commit_sha": "abc123",
            "parent_sha": "def456",
            "file_path": "src/app.py",
            "likely_bug": True,
            "comodified": False,
            "in_function": True,
            "sstub_pattern": "CHANGE_OPERATOR",
            "before": "return a + b",
            "after": "return a - b",
            "diff": "@@ -1 +1 @@\n-return a + b\n+return a - b",
        }) + "\n",
        encoding="utf-8",
    )
    cache = tmp_path / "licences.jsonl"
    cache.write_text(
        json.dumps({"repo": "org/sample", "status": "found", "key": "mit"}) + "\n",
        encoding="utf-8",
    )

    out1 = tmp_path / "heldout" / "run1"
    out2 = tmp_path / "heldout" / "run2"
    for out_dir in (out1, out2):
        proc = subprocess.run(
            [
                str(qd_prep),
                "tssb-heldout",
                "--input",
                str(tssb_in),
                "--licence-cache",
                str(cache),
                "--out-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr

    h1 = hashlib.sha256((out1 / "tssb-heldout.jsonl").read_bytes()).hexdigest()
    h2 = hashlib.sha256((out2 / "tssb-heldout.jsonl").read_bytes()).hexdigest()
    assert h1 == h2
    m1 = hashlib.sha256((out1 / "manifest.json").read_bytes()).hexdigest()
    m2 = hashlib.sha256((out2 / "manifest.json").read_bytes()).hexdigest()
    assert m1 == m2
