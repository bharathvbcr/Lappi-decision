"""Tests for the shared training preflight gate, shard admission, and trainer wiring.

Portable and torch-free so this suite runs in GitHub Actions CI (`qd-gate-run --profile ci`)
as well as locally.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

from qd_data.config import DataConfig  # noqa: E402
from qd_data.errors import HeldOutViolation  # noqa: E402
from qd_data.fingerprint import FINGERPRINT_VERSION, shard_code_fingerprint  # noqa: E402
from qd_data.manifest import Manifest  # noqa: E402
from qd_train.artifacts import ShardContractViolation, ShardHeader  # noqa: E402
from qd_train.data_access import (  # noqa: E402
    PreflightRefusal,
    admit_shard_directory,
    run_training_preflight,
)
from qd_train.pool_rule import RunTarget  # noqa: E402
from qd_train.tristate import Ran  # noqa: E402


def _write_script(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _passing_bins(tmp_path: Path) -> dict[str, Path]:
    return {
        "train_data_bin": _write_script(tmp_path, "qd-train-data", "echo 'RESULT: PASS'\nexit 0"),
        "preflight_bin": _write_script(tmp_path, "qd-preflight", "echo 'preflight ok'\nexit 0"),
        "prereg_bind_bin": _write_script(tmp_path, "qd-prereg-bind", "echo 'RESULT: PASS'\nexit 0"),
    }


def _make_manifest_and_shard(tmp_path: Path) -> tuple[Path, Path]:
    cfg = DataConfig()
    manifest = Manifest(
        split="train",
        entries=(),
        config_fingerprint=cfg.fingerprint(),
        admitted_source_ids=(),
        refused_sources={},
        held_out_families=cfg.held_out_families,
        licence_histogram={},
        obligations={},
        host_histogram={},
        mixture_json={},
        dedupe_json={},
        split_json={},
        status=Ran(passed=True, value=0, n=0, n_total=0, detail="ok"),
        provenance={"builder": "test_trainer_preflight_gate"},
    )
    manifest_path = tmp_path / "train.json"
    manifest.write(manifest_path)

    shard_dir = tmp_path / "shards" / "train"
    shard_dir.mkdir(parents=True)
    header = ShardHeader(
        split="train",
        data_snapshot_hash=manifest.snapshot_hash(),
        tokenizer_hash="a" * 64,
        remap_hash="b" * 64,
        vocab_size=256,
        buckets=(128,),
        n_sequences=1,
        total_tokens=16,
        max_seq_len=16,
        code_fingerprint=shard_code_fingerprint(REPO / "python" / "qd_data"),
        code_fingerprint_version=FINGERPRINT_VERSION,
    )
    raw_header = header.to_json()
    raw_header["shard_hash"] = header.shard_hash()
    (shard_dir / "header.json").write_text(json.dumps(raw_header), encoding="utf-8")
    payload = shard_dir / "b128_tokens.npy"
    payload.write_bytes(b"valid-payload-bytes")
    import hashlib

    sha = hashlib.sha256(b"valid-payload-bytes").hexdigest()
    (shard_dir / "sequence_index.json").write_text(
        json.dumps({"b128": {"tokens_sha256": sha}}),
        encoding="utf-8",
    )
    return manifest_path, shard_dir


# --- shared run_training_preflight tests ----------------------------------------------------------


def test_run_training_preflight_passes_when_all_gates_pass(tmp_path: Path) -> None:
    bins = _passing_bins(tmp_path)
    result = run_training_preflight(
        train_shards=tmp_path / "shards",
        benchmark_targets=("val=/tmp/val.jsonl",),
        repo_root=tmp_path,
        run_target=RunTarget.MAC,
        manifest=tmp_path / "train.json",
        prereg=tmp_path / "prereg.json",
        **bins,
    )
    assert result.train_data_exit == 0
    assert result.preflight_exit == 0
    assert result.prereg_bind_exit == 0


def test_run_training_preflight_refuses_empty_or_malformed_targets(tmp_path: Path) -> None:
    bins = _passing_bins(tmp_path)
    with pytest.raises(PreflightRefusal, match="NOT_RUN"):
        run_training_preflight(
            train_shards=tmp_path / "shards",
            benchmark_targets=(),
            repo_root=tmp_path,
            **bins,
        )
    with pytest.raises(PreflightRefusal, match="malformed benchmark target"):
        run_training_preflight(
            train_shards=tmp_path / "shards",
            benchmark_targets=("missing_equals_sign",),
            repo_root=tmp_path,
            **bins,
        )


def test_run_training_preflight_refuses_missing_binary(tmp_path: Path) -> None:
    bins = _passing_bins(tmp_path)
    bins["train_data_bin"] = tmp_path / "does-not-exist"
    with pytest.raises(PreflightRefusal, match="NOT_RUN"):
        run_training_preflight(
            train_shards=tmp_path / "shards",
            benchmark_targets=("val=/tmp/val.jsonl",),
            repo_root=tmp_path,
            **bins,
        )


@pytest.mark.parametrize(
    ("script_body", "expected"),
    [
        ("echo 'RESULT: FAILED'\nexit 1", "FAILED"),
        ("echo 'RESULT: NOT_RUN'\nexit 3", "NOT_RUN"),
        ("echo 'silent success'\nexit 0", "RESULT: PASS"),
    ],
)
def test_run_training_preflight_refuses_train_data_non_pass(
    tmp_path: Path, script_body: str, expected: str
) -> None:
    bins = _passing_bins(tmp_path)
    bins["train_data_bin"] = _write_script(tmp_path, "td-bad", script_body)
    with pytest.raises(PreflightRefusal, match=expected):
        run_training_preflight(
            train_shards=tmp_path / "shards",
            benchmark_targets=("val=/tmp/val.jsonl",),
            repo_root=tmp_path,
            **bins,
        )


@pytest.mark.parametrize(("code", "expected"), [(1, "FAILED"), (2, "NOT_RUN"), (3, "NOT_RUN")])
def test_run_training_preflight_refuses_qd_preflight_non_pass(
    tmp_path: Path, code: int, expected: str
) -> None:
    bins = _passing_bins(tmp_path)
    bins["preflight_bin"] = _write_script(tmp_path, "pf-bad", f"exit {code}")
    with pytest.raises(PreflightRefusal, match=expected):
        run_training_preflight(
            train_shards=tmp_path / "shards",
            benchmark_targets=("val=/tmp/val.jsonl",),
            repo_root=tmp_path,
            **bins,
        )


def test_run_training_preflight_refuses_prereg_bind_failure_or_missing_prereg(
    tmp_path: Path,
) -> None:
    bins = _passing_bins(tmp_path)
    bins["prereg_bind_bin"] = _write_script(
        tmp_path, "pb-fail", "echo 'RESULT: FAILED'\nexit 1"
    )
    with pytest.raises(PreflightRefusal, match="FAILED"):
        run_training_preflight(
            train_shards=tmp_path / "shards",
            benchmark_targets=("val=/tmp/val.jsonl",),
            repo_root=tmp_path,
            prereg=tmp_path / "prereg.json",
            **bins,
        )
    with pytest.raises(PreflightRefusal, match="NOT_RUN"):
        run_training_preflight(
            train_shards=tmp_path / "shards",
            benchmark_targets=("val=/tmp/val.jsonl",),
            repo_root=tmp_path,
            prereg=None,
            require_prereg=True,
            **bins,
        )


# --- shared admit_shard_directory tests -----------------------------------------------------------


def test_admit_shard_directory_admits_valid_and_refuses_manifestless_heldout_tampered(
    tmp_path: Path,
) -> None:
    manifest_path, shard_dir = _make_manifest_and_shard(tmp_path)
    cfg = DataConfig()

    data, header = admit_shard_directory(
        shard_dir,
        manifest=manifest_path,
        config=cfg,
        repo_root=tmp_path,
        run_target=RunTarget.MAC,
    )
    assert header.split == "train"
    assert data.data_snapshot_hash == header.data_snapshot_hash

    # Manifest-less shard directory is refused.
    with pytest.raises(HeldOutViolation, match="manifest-less"):
        admit_shard_directory(
            shard_dir,
            manifest=None,
            config=cfg,
            repo_root=tmp_path,
            run_target=RunTarget.MAC,
        )

    # Held-out path is refused.
    heldout_dir = tmp_path / "data" / "heldout" / "shards"
    heldout_dir.mkdir(parents=True)
    with pytest.raises(HeldOutViolation):
        admit_shard_directory(
            heldout_dir,
            manifest=manifest_path,
            config=cfg,
            repo_root=tmp_path,
            run_target=RunTarget.MAC,
        )

    # Tampered payload file is refused.
    (shard_dir / "b128_tokens.npy").write_bytes(b"TAMPERED-BYTES")
    with pytest.raises(ShardContractViolation, match="tampered shard payload"):
        admit_shard_directory(
            shard_dir,
            manifest=manifest_path,
            config=cfg,
            repo_root=tmp_path,
            run_target=RunTarget.MAC,
        )

    # Restore payload and tamper with header shard_hash -> refused.
    (shard_dir / "b128_tokens.npy").write_bytes(b"valid-payload-bytes")
    raw = json.loads((shard_dir / "header.json").read_text(encoding="utf-8"))
    raw["shard_hash"] = "0" * 64
    (shard_dir / "header.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ShardContractViolation, match="shard_hash"):
        admit_shard_directory(
            shard_dir,
            manifest=manifest_path,
            config=cfg,
            repo_root=tmp_path,
            run_target=RunTarget.MAC,
        )


# --- trainer wiring & bypass restriction tests ----------------------------------------------------


def test_job_lora_run_admit_training_inputs_enforces_preflight_and_shard_door(
    tmp_path: Path,
) -> None:
    import job_lora_run as drv

    bins = _passing_bins(tmp_path)
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    base_cfg = drv.RunConfig(
        mode="train",
        registration=tmp_path / "reg.json",
        rows_dir=rows_dir,
        base=tmp_path / "base",
        device="cpu",
        dtype="fp32",
        seed=0,
        epochs=1,
        max_batch_tokens=1024,
        out=tmp_path / "out",
        wall_clock_cap_s=60.0,
        preflight_targets=("val=/tmp/val.jsonl",),
        train_data_bin=bins["train_data_bin"],
        preflight_bin=bins["preflight_bin"],
        prereg_bind_bin=bins["prereg_bind_bin"],
    )
    # Passing preflight admits.
    drv.admit_training_inputs(base_cfg)

    # Missing preflight target refuses before training.
    no_target = drv.RunConfig(**{**base_cfg.__dict__, "preflight_targets": ()})
    with pytest.raises(drv.JobLoraRefusal, match="NOT_RUN"):
        drv.admit_training_inputs(no_target)

    # Raw shard directory without train_manifest refuses via admit_shard_directory.
    _, shard_dir = _make_manifest_and_shard(tmp_path)
    manifestless_shards = drv.RunConfig(**{**base_cfg.__dict__, "shard_dir": shard_dir})
    with pytest.raises(drv.JobLoraRefusal, match="manifest-less"):
        drv.admit_training_inputs(manifestless_shards)


def test_all_five_trainers_wire_shared_preflight_and_restrictions() -> None:
    real_ft = (REPO / "tools" / "real_ft_run.py").read_text(encoding="utf-8")
    assert "run_training_preflight(" in real_ft
    assert "def check_allow_not_run_snapshot_allowed(" in real_ft
    assert "check_allow_not_run_snapshot_allowed(" in real_ft
    # Preflight runs before ShardReader in real_ft_run.main.
    real_ft_main = real_ft[real_ft.index("def main(") :]
    assert real_ft_main.index("run_training_preflight(") < real_ft_main.index(
        "reader = ShardReader("
    )

    lora_ref = (REPO / "tools" / "lora_reference_run.py").read_text(encoding="utf-8")
    assert "run_training_preflight(" in lora_ref
    assert "require_prereg=True" in lora_ref

    job_lora = (REPO / "tools" / "job_lora_run.py").read_text(encoding="utf-8")
    assert "admit_shard_directory(" in job_lora
    assert "run_training_preflight(" in job_lora

    rung0 = (REPO / "tools" / "rung0_real_run.py").read_text(encoding="utf-8")
    assert "admit_shard_directory(" in rung0
    assert "open_training_data(" in rung0
    assert "run_training_preflight(" in rung0
    assert rung0.index("run_training_preflight(") < rung0.index("examples = read_example_objects(")

    metal_args = (REPO / "crates" / "qd-train-metal" / "src" / "args.rs").read_text(
        encoding="utf-8"
    )
    assert "pub const PROMOTABLE" in metal_args
    assert "if promotable && unpinned_ojas" in metal_args

    metal_run = (REPO / "crates" / "qd-train-metal" / "src" / "run.rs").read_text(
        encoding="utf-8"
    )
    assert "run_training_preflight(&gate)?" in metal_run
    assert metal_run.index("run_training_preflight(&gate)?") < metal_run.index(
        "open_train_plans("
    )


def test_real_ft_allow_not_run_snapshot_policy_rejects_promotable() -> None:
    """Verify real_ft_run's promotable refusal helper without requiring torch."""
    source = (REPO / "tools" / "real_ft_run.py").read_text(encoding="utf-8")
    # Extract and execute the standalone helper function cleanly.
    start = source.index("def check_allow_not_run_snapshot_allowed(")
    end = source.index("\ndef check_snapshot_admitted(", start)
    ns: dict[str, object] = {"PreflightRefusal": PreflightRefusal}
    exec(source[start:end], ns)
    check_fn = ns["check_allow_not_run_snapshot_allowed"]
    assert callable(check_fn)

    # Promotable run (quick=False) with allow_not_run_snapshot=True must be refused.
    with pytest.raises(PreflightRefusal, match="promotable"):
        check_fn(allow_not_run_snapshot=True, quick=False)
    # Non-promotable (--quick) or flag off is permitted by this check.
    check_fn(allow_not_run_snapshot=True, quick=True)
    check_fn(allow_not_run_snapshot=False, quick=False)


def test_env_var_fallback_works_and_fails_closed_when_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bins = _passing_bins(tmp_path)
    monkeypatch.setenv("QD_TRAIN_DATA_BIN", str(bins["train_data_bin"]))
    monkeypatch.setenv("QD_PREFLIGHT_BIN", str(bins["preflight_bin"]))
    monkeypatch.setenv("QD_PREREG_BIND_BIN", str(bins["prereg_bind_bin"]))
    res = run_training_preflight(
        train_shards=tmp_path / "shards",
        benchmark_targets=("val=/tmp/val.jsonl",),
        repo_root=tmp_path,
        prereg=tmp_path / "prereg.json",
    )
    assert res.train_data_exit == 0
    assert res.preflight_exit == 0
    assert res.prereg_bind_exit == 0

    monkeypatch.setenv("QD_TRAIN_DATA_BIN", str(tmp_path / "nonexistent"))
    with pytest.raises(PreflightRefusal, match="NOT_RUN"):
        run_training_preflight(
            train_shards=tmp_path / "shards",
            benchmark_targets=("val=/tmp/val.jsonl",),
            repo_root=tmp_path,
        )
    assert os.environ.get("QD_TRAIN_DATA_BIN") is not None


def _recording_preflight_bins(tmp_path: Path) -> tuple[dict[str, Path], Path]:
    log = tmp_path / "qd-preflight.argv"
    bins = _passing_bins(tmp_path)
    bins["preflight_bin"] = _write_script(
        tmp_path,
        "qd-preflight-record",
        f'printf "%s\\n" "$@" > "{log}"\necho "preflight ok"\nexit 0',
    )
    return bins, log


def test_run_training_preflight_derives_mac_hardware_target_and_forwards_typed_inputs(
    tmp_path: Path,
) -> None:
    bins, log = _recording_preflight_bins(tmp_path)
    artifacts = tmp_path / "artifacts.json"
    model_cfg = tmp_path / "snapshot"

    result = run_training_preflight(
        train_shards=tmp_path / "shards",
        benchmark_targets=("val=/tmp/val.jsonl",),
        repo_root=tmp_path,
        run_target=RunTarget.MAC,
        artifacts=artifacts,
        model_config=model_cfg,
        **bins,
    )
    assert result.preflight_exit == 0
    argv = log.read_text(encoding="utf-8").splitlines()
    assert argv == [
        "--require-all",
        "--hardware-target",
        "mac",
        "--artifacts",
        str(artifacts),
        "--root",
        str(tmp_path),
        "--model-config",
        str(model_cfg),
    ]

    # Explicit hardware_target="cuda" overrides RunTarget.MAC auto-derivation.
    run_training_preflight(
        train_shards=tmp_path / "shards",
        benchmark_targets=("val=/tmp/val.jsonl",),
        repo_root=tmp_path,
        run_target=RunTarget.MAC,
        hardware_target="cuda",
        **bins,
    )
    argv_cuda = log.read_text(encoding="utf-8").splitlines()
    assert argv_cuda == ["--require-all", "--hardware-target", "cuda"]


def test_run_training_preflight_preserves_cuda_gate_on_cloud_and_refuses_unknown_target(
    tmp_path: Path,
) -> None:
    bins, log = _recording_preflight_bins(tmp_path)
    artifacts = tmp_path / "artifacts.json"
    model_cfg = tmp_path / "snapshot"

    result = run_training_preflight(
        train_shards=tmp_path / "shards",
        benchmark_targets=("val=/tmp/val.jsonl",),
        repo_root=tmp_path,
        run_target=RunTarget.CLOUD,
        artifacts=artifacts,
        model_config=model_cfg,
        **bins,
    )
    assert result.preflight_exit == 0
    argv = log.read_text(encoding="utf-8").splitlines()
    assert "--hardware-target" not in argv
    assert argv == [
        "--require-all",
        "--artifacts",
        str(artifacts),
        "--root",
        str(tmp_path),
        "--model-config",
        str(model_cfg),
    ]

    with pytest.raises(PreflightRefusal, match="unknown hardware_target"):
        run_training_preflight(
            train_shards=tmp_path / "shards",
            benchmark_targets=("val=/tmp/val.jsonl",),
            repo_root=tmp_path,
            run_target=RunTarget.MAC,
            hardware_target="tpu",
            **bins,
        )


def test_real_ft_run_forwards_mac_mps_preflight_flags(tmp_path: Path) -> None:
    """Confirm real_ft_run wires --preflight-artifacts and forwards Mac MPS preflight flags."""
    source = (REPO / "tools" / "real_ft_run.py").read_text(encoding="utf-8")
    assert '"--preflight-artifacts"' in source
    real_ft_main = source[source.index("def main(") :]
    call_start = real_ft_main.index("run_training_preflight(")
    call_end = real_ft_main.index("reader = ShardReader(", call_start)
    call_src = real_ft_main[call_start:call_end]
    assert "hardware_target=" in call_src
    assert "artifacts=args.preflight_artifacts" in call_src
    assert "model_config=args.real_backbone" in call_src

    # Execute the standalone hardware-target resolver without requiring torch.
    start = source.index("def resolve_preflight_hardware_target(")
    end = source.index("\ndef check_allow_not_run_snapshot_allowed(", start)
    ns: dict[str, object] = {"RunTarget": RunTarget, "Sequence": tuple}
    exec("from __future__ import annotations\n" + source[start:end], ns)
    resolve_fn = ns["resolve_preflight_hardware_target"]
    assert callable(resolve_fn)

    assert resolve_fn(run_target=RunTarget.MAC, devices=["mps"]) == "mac"
    assert resolve_fn(run_target=RunTarget.MAC, devices=None) == "mac"
    assert resolve_fn(run_target=RunTarget.MAC, devices=["cuda"]) == "cuda"
    assert resolve_fn(run_target=RunTarget.CLOUD, devices=["cuda"]) == "cuda"
    assert resolve_fn(run_target=RunTarget.CLOUD, devices=None) is None
    assert resolve_fn(run_target=RunTarget.CLOUD, devices=["cpu"]) == "cpu"

    # End-to-end check with run_training_preflight using the resolved Mac MPS hardware target.
    bins, log = _recording_preflight_bins(tmp_path)
    artifacts = tmp_path / "artifacts.json"
    model_cfg = tmp_path / "qwen35-snapshot"
    hw = resolve_fn(run_target=RunTarget.MAC, devices=["mps"])
    run_training_preflight(
        train_shards=tmp_path / "shards",
        benchmark_targets=("val=/tmp/val.jsonl",),
        repo_root=tmp_path,
        run_target=RunTarget.MAC,
        hardware_target=hw,
        artifacts=artifacts,
        model_config=model_cfg,
        **bins,
    )
    argv = log.read_text(encoding="utf-8").splitlines()
    assert argv == [
        "--require-all",
        "--hardware-target",
        "mac",
        "--artifacts",
        str(artifacts),
        "--root",
        str(tmp_path),
        "--model-config",
        str(model_cfg),
    ]

