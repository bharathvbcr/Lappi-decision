"""Acceptance and failing-before-change tests for the Lappi-PR dual-backbone ablation."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import cargo_binary  # noqa: E402

from qd_data.sources import (  # noqa: E402
    PENDING_SHA256_PIN,
    source_by_id,
    verify_archive_sha256_pins,
)
from qd_data.target_manifest import (  # noqa: E402
    DEFAULT_TARGET_MANIFEST,
    load_target_manifest,
    validate_sha256_hex,
)
from qd_train.lappi_pr_ablation import (  # noqa: E402
    DEFAULT_PREREG_PATH,
    DEFAULT_SEEDS,
    OFFLINE_ARMS,
    REQUIRED_METRICS,
    PaidBaselineConfig,
    run_ablation,
    validate_ablation_inputs,
    validate_ledger_entry_payload,
)
from qd_train.ledger import Ledger  # noqa: E402

ZERO_SHA256 = "0" * 64
CANONICAL_TSSB_PREREG = REPO / "campaign" / "natural-bug-tssb-heldout-preregistered.json"
CANONICAL_TSSB_PREREG_SHA256 = (
    "f339e0c30750c3a55f6326e89bdfa8afef2775d94d98198e37b2c0b922f8f420"
)
ABLATION_LEDGER = REPO / "ledger" / "lappi-pr-backbone-ablation-v1.jsonl"
PROPOSAL_DOC = REPO / "docs" / "lappi-pr-contract-proposal.md"


@pytest.fixture(scope="session")
def qd_prep_bin() -> Path:
    return cargo_binary("QD_PREP_BIN", "qd-prep", "qd-prep", release=False)


def test_zero_sha256_placeholders_fail_validation_and_shipped_pins_verify() -> None:
    """Failing-before-change: zero SHA-256 placeholders fail validation; pinned targets pass."""
    with pytest.raises(ValueError, match="all-zero sha256 placeholder"):
        validate_sha256_hex(ZERO_SHA256, where="test-target")

    # Shipped benchmark-targets-v1.json has all 10 targets pinned and verifiable on disk.
    manifest = load_target_manifest(DEFAULT_TARGET_MANIFEST, require_all_suites=True)
    assert len(manifest.targets) == 10
    targets_dir = DEFAULT_TARGET_MANIFEST.parent
    for entry in manifest.targets:
        assert entry.sha256 != ZERO_SHA256
        target_file = targets_dir / entry.file
        assert target_file.is_file(), f"missing pinned target file {target_file}"
        actual_sha = hashlib.sha256(target_file.read_bytes()).hexdigest()
        assert actual_sha == entry.sha256, f"sha256 mismatch for {entry.file}"

    # All 3 zenodo/CodeReviewer archives are pinned to real SHA-256 digests matching fixtures.
    cr = source_by_id("zenodo/CodeReviewer")
    assert len(cr.archive_sha256_pins) == 3
    actual_cr: dict[str, str] = {}
    for fname, expected in cr.archive_sha256_pins:
        assert expected != PENDING_SHA256_PIN
        assert expected != ZERO_SHA256
        archive_path = REPO / "fixtures" / "codereviewer" / fname
        assert archive_path.is_file(), f"missing CodeReviewer archive {archive_path}"
        actual_cr[fname] = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    verify_archive_sha256_pins("zenodo/CodeReviewer", actual_cr)


def test_qd_prep_tssb_heldout_refuses_zero_sha_and_builds_deterministically(
    qd_prep_bin: Path, tmp_path: Path
) -> None:
    """Failing-before-change check: qd-prep tssb-heldout rejects zero SHA-256 and builds cleanly."""
    src_in = REPO / "fixtures" / "tssb_heldout" / "tssb-3m-sample.jsonl"
    lic_cache = REPO / "fixtures" / "tssb_heldout" / "licence-cache.jsonl"
    in_sha = hashlib.sha256(src_in.read_bytes()).hexdigest()
    lic_sha = hashlib.sha256(lic_cache.read_bytes()).hexdigest()

    # Zero SHA-256 placeholder must fail closed.
    bad_out = tmp_path / "heldout" / "bad"
    bad = subprocess.run(
        [
            str(qd_prep_bin),
            "tssb-heldout",
            "--input",
            str(src_in),
            "--input-sha256",
            ZERO_SHA256,
            "--licence-cache",
            str(lic_cache),
            "--licence-cache-sha256",
            lic_sha,
            "--out-dir",
            str(bad_out),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert bad.returncode != 0
    assert "all-zero sha256 placeholder" in bad.stderr

    # Valid pinned inputs succeed and emit fixed scoring protocol manifest.
    good_out = tmp_path / "heldout" / "tssb-v1"
    good = subprocess.run(
        [
            str(qd_prep_bin),
            "tssb-heldout",
            "--input",
            str(src_in),
            "--input-sha256",
            in_sha,
            "--licence-cache",
            str(lic_cache),
            "--licence-cache-sha256",
            lic_sha,
            "--seed",
            "20261006",
            "--out-dir",
            str(good_out),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert good.returncode == 0, good.stderr
    manifest = json.loads((good_out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "qd-tssb-heldout/v1"
    assert manifest["scoring_protocol"]["version"] == "tssb-scoring/v1"
    assert manifest["counts"]["survivors"] == 24
    expected_out_sha = manifest["outputs"]["heldout_sha256"]
    actual_out_sha = hashlib.sha256((good_out / "tssb-heldout.jsonl").read_bytes()).hexdigest()
    assert actual_out_sha == expected_out_sha


def test_ablation_harness_requires_seeds_sample_size_and_spread_before_ledger_write() -> None:
    """Failing-before-change check: harness refuses missing seeds, sample size, or spread."""
    with pytest.raises(ValueError, match="seeds list is required"):
        validate_ablation_inputs(seeds=None, heldout_set_name="tssb-3m", sample_size=24)
    with pytest.raises(ValueError, match="at least 3 explicit seeds"):
        validate_ablation_inputs(seeds=[1, 2], heldout_set_name="tssb-3m", sample_size=24)
    with pytest.raises(ValueError, match="distinct"):
        validate_ablation_inputs(seeds=[1, 1, 2], heldout_set_name="tssb-3m", sample_size=24)
    with pytest.raises(ValueError, match="positive integer"):
        validate_ablation_inputs(seeds=DEFAULT_SEEDS, heldout_set_name="tssb-3m", sample_size=0)
    with pytest.raises(ValueError, match="does not match"):
        validate_ablation_inputs(
            seeds=DEFAULT_SEEDS,
            heldout_set_name="tssb-3m",
            sample_size=10,
            actual_row_count=24,
        )

    # Ledger entry payload without spread calculations is refused.
    with pytest.raises(ValueError, match="missing 'spread'"):
        validate_ledger_entry_payload(
            {
                "seeds": list(DEFAULT_SEEDS),
                "heldout_set_name": "tssb-3m-heldout-v1",
                "sample_size": 24,
            }
        )

    # Partial spread missing a required metric is refused.
    with pytest.raises(ValueError, match="missing spread entry"):
        validate_ledger_entry_payload(
            {
                "seeds": list(DEFAULT_SEEDS),
                "heldout_set_name": "tssb-3m-heldout-v1",
                "sample_size": 24,
                "spread": {"precision": {"mean": 0.8, "std": 0.01, "min": 0.79, "max": 0.81}},
            }
        )


def test_paid_model_baseline_skipped_by_default_and_gated_on_owner_approval(
    tmp_path: Path,
) -> None:
    """Paid-model legs stay skipped at $0.00 by default and refuse opt-in without approval ref."""
    with pytest.raises(ValueError, match="owner-approval-ref"):
        PaidBaselineConfig(allow_paid_baselines=True, owner_approval_ref=None).validate()

    out_ledger = tmp_path / "ablation.jsonl"
    report = run_ablation(
        heldout_dir=REPO / "fixtures" / "heldout" / "tssb-3m-v1",
        ledger_path=out_ledger,
        prereg_path=DEFAULT_PREREG_PATH,
        repo_root=REPO,
    )
    assert report.paid_baseline.executed is False
    assert report.paid_baseline.api_calls == 0
    assert report.paid_baseline.api_cost_usd == 0.0
    assert report.paid_baseline.status == "skipped_requires_owner_approval"


def test_committed_ablation_ledger_prereg_and_proposal_meet_acceptance_criteria() -> None:
    """Verify committed ledger, unchanged prior pre-registration, and proposal doc."""
    # Prior canonical pre-registration remains byte-identical.
    actual_prereg_sha = hashlib.sha256(CANONICAL_TSSB_PREREG.read_bytes()).hexdigest()
    assert actual_prereg_sha == CANONICAL_TSSB_PREREG_SHA256

    # New versioned pre-registration exists and parses.
    prereg = json.loads(DEFAULT_PREREG_PATH.read_text(encoding="utf-8"))
    assert prereg["schema"] == "qd-lappi-pr-ablation-prereg/v1"
    assert len(prereg["seeds"]) >= 3

    # Committed ledger verifies and contains completed multi-seed rows for all 4 arms.
    ledger = Ledger(ABLATION_LEDGER)
    rows = ledger.rows()
    completed = [r for r in rows if r.status == "completed"]
    arms_recorded = {r.recipe["arm"] for r in completed if r.recipe}
    assert arms_recorded == set(OFFLINE_ARMS)
    for row in completed:
        assert row.recipe is not None
        assert len(row.recipe["seeds"]) >= 3
        assert row.recipe["paid_api_cost_usd"] == 0.0
        for metric in REQUIRED_METRICS:
            assert f"ablation.{metric}.mean" in row.metrics
            assert f"ablation.{metric}.std" in row.metrics
            assert f"ablation.{metric}.min" in row.metrics
            assert f"ablation.{metric}.max" in row.metrics

    # Proposal doc exists with Go / No-Go criteria and pr.* contract.
    doc_text = PROPOSAL_DOC.read_text(encoding="utf-8")
    assert "Go / No-Go Criteria" in doc_text
    assert "Qwen3.5-2B-Base" in doc_text
    assert "Qwen3-8B" in doc_text
    assert "Manvi" in doc_text
    assert "Waylode" in doc_text
    assert "pr.diff_quality" in doc_text
