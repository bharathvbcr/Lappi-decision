"""Tests for CUDA determinism, CUBLAS_WORKSPACE_CONFIG validation, TF32 enforcement, and
scorer environment metadata in ``tools/job_lora_run.py`` and ``tools/job_lora_score.py``.

Uses a lightweight fake ``torch`` module so the contract is verified even on hosts without PyTorch.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import job_lora_run as drv  # noqa: E402
import job_lora_score as sc  # noqa: E402


def _make_fake_torch(*, accept_deterministic: bool = True) -> types.ModuleType:
    torch_mod = types.ModuleType("torch")
    state = {
        "deterministic": False,
        "precision": "high",
        "cuda_matmul_tf32": True,
        "cudnn_tf32": True,
        "cudnn_deterministic": False,
        "cudnn_benchmark": True,
    }

    matmul = types.SimpleNamespace(allow_tf32=True)
    cuda_backend = types.SimpleNamespace(matmul=matmul)
    cudnn_backend = types.SimpleNamespace(
        allow_tf32=True, deterministic=False, benchmark=True
    )
    backends = types.SimpleNamespace(cuda=cuda_backend, cudnn=cudnn_backend)

    def use_deterministic_algorithms(flag: bool) -> None:
        if accept_deterministic:
            state["deterministic"] = bool(flag)

    def are_deterministic_algorithms_enabled() -> bool:
        return bool(state["deterministic"])

    def set_float32_matmul_precision(prec: str) -> None:
        state["precision"] = prec

    def get_float32_matmul_precision() -> str:
        return str(state["precision"])

    torch_mod.__version__ = "2.6.0+fake"
    torch_mod.version = types.SimpleNamespace(cuda="12.4")
    torch_mod.cuda = types.SimpleNamespace(get_device_name=lambda _idx: "Fake-GPU")
    torch_mod.backends = backends
    torch_mod.use_deterministic_algorithms = use_deterministic_algorithms
    torch_mod.are_deterministic_algorithms_enabled = are_deterministic_algorithms_enabled
    torch_mod.set_float32_matmul_precision = set_float32_matmul_precision
    torch_mod.get_float32_matmul_precision = get_float32_matmul_precision
    return torch_mod


def test_validate_cublas_workspace_config_accepts_valid_and_refuses_invalid(monkeypatch):
    for valid in (":4096:8", ":16:8"):
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", valid)
        assert drv.validate_cublas_workspace_config() == valid

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(drv.JobLoraRefusal, match="CUBLAS_WORKSPACE_CONFIG"):
        drv.validate_cublas_workspace_config()

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":1024:4")
    with pytest.raises(drv.JobLoraRefusal, match="CUBLAS_WORKSPACE_CONFIG"):
        drv.validate_cublas_workspace_config()


def test_configure_determinism_cuda_enforces_tf32_off_and_cublas(monkeypatch):
    fake_torch = _make_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    det, tf32 = drv.configure_determinism("cuda")
    assert det == {
        "deterministic_algorithms": True,
        "cublas_workspace_config": ":4096:8",
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
    }
    assert tf32 == {
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "float32_matmul_precision": "highest",
    }
    assert fake_torch.are_deterministic_algorithms_enabled() is True
    assert fake_torch.backends.cudnn.deterministic is True
    assert fake_torch.backends.cudnn.benchmark is False


def test_configure_determinism_cuda_refuses_missing_cublas_config(monkeypatch):
    fake_torch = _make_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

    with pytest.raises(drv.JobLoraRefusal, match="CUBLAS_WORKSPACE_CONFIG"):
        drv.configure_determinism("cuda")


def test_configure_determinism_cpu_enables_algorithms_without_cublas(monkeypatch):
    fake_torch = _make_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

    det, tf32 = drv.configure_determinism("cpu")
    assert det == {
        "deterministic_algorithms": True,
        "cublas_workspace_config": None,
        "cudnn_deterministic": None,
        "cudnn_benchmark": None,
    }
    assert tf32 is None


def test_configure_determinism_refuses_when_readback_is_false(monkeypatch):
    fake_torch = _make_fake_torch(accept_deterministic=False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(drv.JobLoraRefusal, match="did not take effect"):
        drv.configure_determinism("cpu")


def test_driver_and_scorer_environment_record_determinism_and_precision(monkeypatch):
    fake_torch = _make_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    drv.configure_determinism("cuda")

    drv_env = drv.environment("cuda")
    assert drv_env["deterministic_algorithms"] is True
    assert drv_env["cublas_workspace_config"] == ":16:8"
    assert drv_env["tf32"] == {
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "float32_matmul_precision": "highest",
    }

    sc_env = sc.environment("cuda", "bf16")
    assert sc_env["format"] == sc.ENV_FORMAT
    assert sc_env["device"] == "cuda"
    assert sc_env["dtype"] == "bf16"
    assert sc_env["deterministic_algorithms"] is True
    assert sc_env["cublas_workspace_config"] == ":16:8"
    assert sc_env["float32_matmul_precision"] == "highest"
    assert sc_env["cuda_matmul_allow_tf32"] is False
    assert sc_env["cudnn_allow_tf32"] is False
    assert sc_env["cudnn_deterministic"] is True
    assert sc_env["cudnn_benchmark"] is False
