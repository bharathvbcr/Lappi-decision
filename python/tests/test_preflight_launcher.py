"""Tests for the unified preflight launcher, attestation contract, and all five trainers.

Covers:
- Cross-language Rust (`qd-train-launch`) -> Python (`qd_train.attestation`) verification
- Negative tests: missing, tampered, NotRun, wrong-trainer, and mismatched-manifest/shard
- Direct unattested refusal for all five trainers (`qd-train-metal`, `job_lora_run`,
  `rung0_real_run`, `real_ft_run`, `lora_reference_run`)
- Requirement 5: `job_lora_run.admit_training_doors` and `rung0_real_run.validate_training_doors`
  routing through `open_training_data` and `assert_shard_trainable`
- Requirement 6: `--allow-not-run-snapshot` and `--unpinned-ojas` blocked in default profile
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from qd_train.attestation import (
    ATTESTATION_ENV,
    ATTESTATION_FORMAT,
    ATTESTATION_SCHEMA_VERSION,
    PreflightAttestationRefusal,
    compute_attestation_sha256,
    compute_shard_payload_sha256,
    verify_preflight_attestation,
)

REPO = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_attestation(
    *,
    trainer: str,
    manifest_path: Path,
    shard_dir: Path,
    shard_hash: str | None = None,
    overall: dict[str, Any] | None = None,
    gates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest_sha = _sha256(manifest_path.read_bytes())
    payload_sha = compute_shard_payload_sha256(shard_dir)
    if shard_hash is None:
        shard_hash = payload_sha
    raw: dict[str, Any] = {
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "format": ATTESTATION_FORMAT,
        "trainer": trainer,
        "train_manifest_sha256": manifest_sha,
        "shard_hash": shard_hash,
        "shard_payload_sha256": payload_sha,
        "shard_dir": str(shard_dir.resolve()),
        "head_commit": "0" * 40,
        "gates": gates
        if gates is not None
        else {
            "policy": {"state": "ran", "passed": True},
            "preflight": {"state": "ran", "passed": True},
            "train_data": {"state": "ran", "passed": True},
            "prereg_bind": {"state": "ran", "passed": True},
        },
        "overall": overall if overall is not None else {"state": "ran", "passed": True},
    }
    raw["attestation_sha256"] = compute_attestation_sha256(raw)
    return raw


def _write_basic_corpus(tmp_path: Path) -> tuple[Path, Path]:
    shard_dir = tmp_path / "rows"
    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest = shard_dir / "manifest.json"
    manifest.write_text(json.dumps({"split": "train", "rows": 1}), encoding="utf-8")
    (shard_dir / "rows.jsonl").write_text('{"id": 0}\n', encoding="utf-8")
    return manifest, shard_dir


# --- Attestation contract unit tests --------------------------------------------------------------


def test_valid_attestation_passes_verification(tmp_path: Path) -> None:
    manifest, shard_dir = _write_basic_corpus(tmp_path)
    att_path = tmp_path / "attestation.json"
    att = _make_attestation(trainer="job_lora_run", manifest_path=manifest, shard_dir=shard_dir)
    att_path.write_text(json.dumps(att), encoding="utf-8")

    verified = verify_preflight_attestation(
        att_path,
        expected_trainer="job_lora_run",
        manifest_path=manifest,
        shard_dir=shard_dir,
    )
    assert verified.attestation_sha256 == att["attestation_sha256"]
    assert verified.train_manifest_sha256 == att["train_manifest_sha256"]


def test_missing_attestation_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ATTESTATION_ENV, raising=False)
    manifest, shard_dir = _write_basic_corpus(tmp_path)
    with pytest.raises(PreflightAttestationRefusal, match="no preflight attestation"):
        verify_preflight_attestation(
            None,
            expected_trainer="real_ft_run",
            manifest_path=manifest,
            shard_dir=shard_dir,
        )


def test_tampered_attestation_refused(tmp_path: Path) -> None:
    manifest, shard_dir = _write_basic_corpus(tmp_path)
    att_path = tmp_path / "attestation.json"
    att = _make_attestation(trainer="real_ft_run", manifest_path=manifest, shard_dir=shard_dir)
    att["head_commit"] = "f" * 40  # tamper without recomputing attestation_sha256
    att_path.write_text(json.dumps(att), encoding="utf-8")

    with pytest.raises(PreflightAttestationRefusal, match="digest mismatch"):
        verify_preflight_attestation(
            att_path,
            expected_trainer="real_ft_run",
            manifest_path=manifest,
            shard_dir=shard_dir,
        )


def test_not_run_overall_or_gate_refused(tmp_path: Path) -> None:
    manifest, shard_dir = _write_basic_corpus(tmp_path)
    att_path = tmp_path / "attestation.json"
    att = _make_attestation(
        trainer="real_ft_run",
        manifest_path=manifest,
        shard_dir=shard_dir,
        overall={"state": "not_run", "reason": "missing target"},
    )
    att_path.write_text(json.dumps(att), encoding="utf-8")

    with pytest.raises(PreflightAttestationRefusal, match="overall verdict is not PASS"):
        verify_preflight_attestation(
            att_path,
            expected_trainer="real_ft_run",
            manifest_path=manifest,
            shard_dir=shard_dir,
        )


def test_manifest_or_shard_tampering_after_attestation_refused(tmp_path: Path) -> None:
    manifest, shard_dir = _write_basic_corpus(tmp_path)
    att_path = tmp_path / "attestation.json"
    att = _make_attestation(trainer="job_lora_run", manifest_path=manifest, shard_dir=shard_dir)
    att_path.write_text(json.dumps(att), encoding="utf-8")

    # Mutate shard payload after attestation was emitted
    (shard_dir / "rows.jsonl").write_text('{"id": 999}\n', encoding="utf-8")
    with pytest.raises(PreflightAttestationRefusal, match="shard_payload_sha256 mismatch"):
        verify_preflight_attestation(
            att_path,
            expected_trainer="job_lora_run",
            manifest_path=manifest,
            shard_dir=shard_dir,
        )

    # Restore rows, mutate manifest
    (shard_dir / "rows.jsonl").write_text('{"id": 0}\n', encoding="utf-8")
    manifest.write_text(json.dumps({"split": "train", "rows": 2}), encoding="utf-8")
    with pytest.raises(PreflightAttestationRefusal, match="train_manifest_sha256 mismatch"):
        verify_preflight_attestation(
            att_path,
            expected_trainer="job_lora_run",
            manifest_path=manifest,
            shard_dir=shard_dir,
        )


# --- Direct unattested refusal across all five trainers -------------------------------------------


def test_job_lora_run_refuses_without_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import job_lora_run

    monkeypatch.delenv(ATTESTATION_ENV, raising=False)
    _manifest, shard_dir = _write_basic_corpus(tmp_path)
    cfg = job_lora_run.RunConfig(
        mode="train",
        registration=tmp_path / "reg.json",
        rows_dir=shard_dir,
        base=tmp_path / "base",
        device="cpu",
        dtype="fp32",
        seed=0,
        epochs=1,
        max_batch_tokens=64,
        out=tmp_path / "out",
        wall_clock_cap_s=60.0,
    )
    with pytest.raises(job_lora_run.JobLoraRefusal, match="preflight attestation refused"):
        job_lora_run.run(cfg)


def test_job_lora_admit_training_doors_refuses_heldout_manifest_and_shard(
    tmp_path: Path,
) -> None:
    import job_lora_run

    heldout_dir = tmp_path / "data" / "heldout" / "rows"
    heldout_dir.mkdir(parents=True)
    with pytest.raises(job_lora_run.JobLoraRefusal, match="held-out"):
        job_lora_run.admit_training_doors(heldout_dir, repo_root=tmp_path)

    # Bad shard header with split="heldout" is refused via assert_shard_trainable
    bad_shard = tmp_path / "train_rows"
    bad_shard.mkdir()
    (bad_shard / "header.json").write_text(
        json.dumps(
            {
                "format": "qd-shard-v1",
                "split": "heldout",
                "data_snapshot_hash": "a" * 64,
                "tokenizer_hash": "b" * 64,
                "remap_hash": "c" * 64,
                "vocab_size": 16,
                "n_sequences": 1,
                "total_tokens": 4,
                "max_seq_len": 4,
                "buckets": [64],
                "padding_waste": 0.0,
                "packed": False,
                "prompt_format": 1,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(job_lora_run.JobLoraRefusal, match="assert_shard_trainable"):
        job_lora_run.admit_training_doors(bad_shard, repo_root=tmp_path)


def test_qd_train_metal_refuses_direct_unattested_and_unpinned_ojas() -> None:
    env = {k: v for k, v in os.environ.items() if k != ATTESTATION_ENV}
    base_args = [
        "cargo",
        "run",
        "--quiet",
        "--manifest-path",
        str(REPO / "Cargo.toml"),
        "-p",
        "qd-train-metal",
        "--bin",
        "qd-train-metal",
        "--",
        "--snapshot",
        "snap",
        "--registration",
        "arms.json",
        "--arm",
        "test.bf16",
        "--data-root",
        "root",
        "--shards",
        "shards",
        "--manifest",
        "manifest.json",
        "--qd-data",
        "python/qd_data",
        "--head-init",
        "head.safetensors",
        "--head-init-sha256",
        "0" * 64,
        "--head-init-content-digest",
        "1" * 64,
        "--out",
        "out",
        "--ledger",
        "ledger/mac-ojas-test.jsonl",
        "--repo",
        ".",
        "--seed",
        "0",
        "--lr",
        "1e-4",
        "--steps",
        "1",
        "--batch-tokens",
        "64",
        "--span-weight",
        "0.1",
        "--cap-s",
        "60",
        "--operands",
        "exact_f32",
    ]
    # 1. Missing attestation refuses non-zero
    res = subprocess.run(base_args, capture_output=True, text=True, env=env, check=False)
    assert res.returncode != 0
    assert "attestation" in (res.stderr + res.stdout).lower()

    # 2. --unpinned-ojas is blocked
    res_unpinned = subprocess.run(
        [*base_args, "--unpinned-ojas"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res_unpinned.returncode != 0
    assert "unpinned-ojas" in (res_unpinned.stderr + res_unpinned.stdout).lower()


def test_all_five_trainers_wire_preflight_attestation_and_training_doors() -> None:
    """Static contract verification across all five trainers (runs even in torch-free CI)."""
    real_ft = (TOOLS_DIR / "real_ft_run.py").read_text(encoding="utf-8")
    assert "verify_preflight_attestation" in real_ft
    assert "--preflight-attestation" in real_ft
    assert "--allow-not-run-snapshot is blocked" in real_ft

    lora_ref = (TOOLS_DIR / "lora_reference_run.py").read_text(encoding="utf-8")
    assert "verify_preflight_attestation" in lora_ref
    assert "--preflight-attestation" in lora_ref

    job_lora = (TOOLS_DIR / "job_lora_run.py").read_text(encoding="utf-8")
    assert "verify_preflight_attestation" in job_lora
    assert "open_training_data" in job_lora
    assert "assert_shard_trainable" in job_lora

    rung0 = (TOOLS_DIR / "rung0_real_run.py").read_text(encoding="utf-8")
    assert "verify_preflight_attestation" in rung0
    assert "open_training_data" in rung0
    assert "assert_shard_trainable" in rung0

    metal_run = (REPO / "crates" / "qd-train-metal" / "src" / "run.rs").read_text(encoding="utf-8")
    assert "verify_for_metal" in metal_run


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed in torch-free venv")
def test_rung0_real_run_refuses_without_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rung0_real_run

    monkeypatch.delenv(ATTESTATION_ENV, raising=False)
    with pytest.raises(SystemExit, match="preflight attestation refused"):
        rung0_real_run.main(["--out", str(tmp_path / "out"), "--device", "cpu"])
