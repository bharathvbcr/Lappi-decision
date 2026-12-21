"""Tests for live multi-backend benchmarking (including CPU) and inference cost-per-PR."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

from qd_train.bench_parity import load_prompt_suite  # noqa: E402


def _load_tool(name: str):
    path = REPO / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"qd_tool_live_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"qd_tool_live_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_run_cost_computes_inference_cost_per_pr_usd():
    run_cost = _load_tool("run_cost")
    assert hasattr(run_cost, "estimate_inference_cost_per_pr")
    result = run_cost.estimate_inference_cost_per_pr(
        device="lambda-1xGH200",
        p50_latency_ms=100.0,
        p95_latency_ms=150.0,
        batch_size=2,
    )
    assert "inference_cost_per_pr_usd" in result
    assert "inference_cost_per_pr_p95_usd" in result
    # At 100ms per batch of 2 -> 20 PRs/s -> 72,000 PRs/hr -> $1.49 / 72,000
    expected_p50 = 1.49 / (20.0 * 3600.0)
    expected_p95 = 1.49 / ((2.0 / 0.15) * 3600.0)
    assert result["inference_cost_per_pr_usd"] == pytest.approx(expected_p50, rel=1e-9)
    assert result["inference_cost_per_pr_p95_usd"] == pytest.approx(expected_p95, rel=1e-9)
    assert result["rate_source"] == "static_table"

    # Unknown device without explicit rate must fail closed.
    with pytest.raises(ValueError):
        run_cost.estimate_inference_cost_per_pr(
            device="unknown-cloud-gpu",
            p50_latency_ms=50.0,
            p95_latency_ms=80.0,
        )


def test_cross_backend_bench_supports_cpu_live_without_leg_and_emits_cost_and_seeds(tmp_path: Path):
    bench = _load_tool("cross_backend_bench")
    assert "cpu" in bench.SUPPORTED_BACKENDS

    perm = [1, 0, 2]
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_data = [
        {
            "row_id": f"pr-{i}",
            "prompt_ids": [10 + i, 20 + i, 30 + i, 40 + i],
            "letter_ids": [100, 101, 102, 103],
            "pass1_prompt_ids": [10 + i, 20 + i, 40 + i, 30 + i],
            "permutation": perm,
        }
        for i in range(4)
    ]
    prompts_file.write_text(
        "\n".join(json.dumps(x) for x in prompts_data) + "\n", encoding="utf-8"
    )
    prompts = load_prompt_suite(prompts_file)
    ledger_path = tmp_path / "live_cpu_ledger.jsonl"
    report_path = tmp_path / "live_cpu_report.json"

    # Must execute live CPU probe without raising ValueError for missing --leg files,
    # and cleanly skip unavailable hardware (e.g. qd-metal on Linux) when probed.
    rc, report = bench.run_benchmark(
        prompts=prompts,
        backends=["cpu", "qd-metal"],
        leg_files={},
        reference_name="cpu",
        reference_file=None,
        ledger_path=ledger_path,
        report_out=report_path,
        header_path=None,
        model_path=None,
        weight_digest="w-live-cpu",
        tokenizer_hash="tok-live-cpu",
        backbone_commit="rev:live",
        warmup=1,
        reps=3,
        noise_floor_samples=10,
        held_out_set="lappi_pr_heldout_v1",
        strongest_baseline="linear_char_ngram_v1",
        seeds=(0, 1, 2),
        hourly_rate_usd=0.38,
        hardware_probe_fn=lambda b: (
            (True, "cpu available") if b == "cpu" else (False, "no metal on host")
        ),
    )
    assert rc == 0
    assert report["held_out_set"] == "lappi_pr_heldout_v1"
    assert report["sample_size"] == 4
    assert report["strongest_baseline"] == "linear_char_ngram_v1"
    assert len(report["seeds"]) >= 3
    assert "seed_spread" in report
    assert "cpu" in report["backends"]
    assert report["backends"]["cpu"]["status"] == "ran"
    assert "cost_per_pr" in report["backends"]["cpu"]
    assert report["backends"]["cpu"]["cost_per_pr"]["inference_cost_per_pr_usd"] > 0.0
    assert report["backends"]["qd-metal"]["status"] == "skipped"


def _sample_prompts() -> list[dict[str, object]]:
    return [
        {
            "row_id": "row-0",
            "prompt_ids": [10, 20, 30, 40],
            "letter_ids": [100, 101, 102, 103],
            "pass1_prompt_ids": [10, 20, 40, 30],
            "permutation": [1, 0, 2],
        },
        {
            "row_id": "row-1",
            "prompt_ids": [11, 21, 31],
            "letter_ids": [100, 101, 102, 103],
        },
    ]


def test_live_qd_metal_invokes_qd_metal_bench_parses_jsonl_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bench = _load_tool("cross_backend_bench")
    prompts = _sample_prompts()
    model_dir = tmp_path / "model-metal"
    model_dir.mkdir()

    seen_cmds: list[list[str]] = []
    seen_prompt_rows: list[dict[str, object]] = []

    class _Proc:
        def __init__(self, stdout: str, returncode: int = 0, stderr: str = "") -> None:
            self.stdout = stdout
            self.returncode = returncode
            self.stderr = stderr

    expected_jsonl = "\n".join(
        [
            json.dumps(
                {
                    "row_id": "row-0",
                    "letter_logits": [4.25, -0.5, 0.1, -2.2],
                    "pass1_letter_logits": [-0.5, 4.25, 0.1, -2.2],
                    "permutation": [1, 0, 2],
                    "prefill_ms": 11.5,
                    "decode_ms": 4.25,
                    "digest_ms": 0.25,
                    "total_ms": 16.0,
                }
            ),
            json.dumps(
                {
                    "row_id": "row-1",
                    "letter_logits": [-0.2, 3.75, 0.0, -1.9],
                    "prefill_ms": 8.4,
                    "decode_ms": 0.0,
                    "digest_ms": 0.1,
                    "total_ms": 8.5,
                }
            ),
        ]
    )

    def _fake_run(cmd: list[str], **_kwargs: object) -> _Proc:
        seen_cmds.append(list(cmd))
        assert "--prompts" in cmd, f"expected --prompts in {cmd}"
        prompts_arg = Path(cmd[cmd.index("--prompts") + 1])
        seen_prompt_rows.extend(
            json.loads(line)
            for line in prompts_arg.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        return _Proc(expected_jsonl)

    monkeypatch.setattr(bench.subprocess, "run", _fake_run)

    scored, stages = bench._score_live_qd_metal(model_dir, prompts, "bfloat16")
    assert len(seen_cmds) == 1
    assert any("qd-metal-bench" in part for part in seen_cmds[0]), seen_cmds[0]
    assert "--model" in seen_cmds[0]
    assert [r["row_id"] for r in seen_prompt_rows] == ["row-0", "row-1"]

    assert scored["row-0"]["letter_logits"] == [4.25, -0.5, 0.1, -2.2]
    assert scored["row-0"]["pass1_letter_logits"] == [-0.5, 4.25, 0.1, -2.2]
    assert scored["row-0"]["permutation"] == [1, 0, 2]
    assert scored["row-1"]["letter_logits"] == [-0.2, 3.75, 0.0, -1.9]
    assert stages == {
        "total_ms": [16.0, 8.5],
        "prefill_ms": [11.5, 8.4],
        "decode_ms": [4.25, 0.0],
        "digest_ms": [0.25, 0.1],
    }

    # Fail closed on missing row_id.
    incomplete_jsonl = json.dumps(
        {
            "row_id": "row-0",
            "letter_logits": [4.25, -0.5, 0.1, -2.2],
            "pass1_letter_logits": [-0.5, 4.25, 0.1, -2.2],
            "permutation": [1, 0, 2],
            "prefill_ms": 11.5,
            "decode_ms": 4.25,
            "digest_ms": 0.25,
            "total_ms": 16.0,
        }
    )
    monkeypatch.setattr(bench.subprocess, "run", lambda _cmd, **_kw: _Proc(incomplete_jsonl))
    with pytest.raises(ValueError, match="missing"):
        bench._score_live_qd_metal(model_dir, prompts, "bfloat16")

    # Fail closed on non-finite logit.
    nan_jsonl = "\n".join(
        [
            '{"row_id":"row-0","letter_logits":[NaN,-0.5,0.1,-2.2],"pass1_letter_logits":[-0.5,4.25,0.1,-2.2],"permutation":[1,0,2],"prefill_ms":11.5,"decode_ms":4.25,"digest_ms":0.0,"total_ms":15.75}',
            '{"row_id":"row-1","letter_logits":[-0.2,3.75,0.0,-1.9],"prefill_ms":8.4,"decode_ms":0.0,"digest_ms":0.0,"total_ms":8.4}',
        ]
    )
    monkeypatch.setattr(bench.subprocess, "run", lambda _cmd, **_kw: _Proc(nan_jsonl))
    with pytest.raises(ValueError, match="non-finite"):
        bench._score_live_qd_metal(model_dir, prompts, "bfloat16")

    # Fail closed on non-finite timing.
    inf_timing_jsonl = "\n".join(
        [
            '{"row_id":"row-0","letter_logits":[4.25,-0.5,0.1,-2.2],"pass1_letter_logits":[-0.5,4.25,0.1,-2.2],"permutation":[1,0,2],"prefill_ms":Infinity,"decode_ms":4.25,"digest_ms":0.0,"total_ms":15.75}',
            '{"row_id":"row-1","letter_logits":[-0.2,3.75,0.0,-1.9],"prefill_ms":8.4,"decode_ms":0.0,"digest_ms":0.0,"total_ms":8.4}',
        ]
    )
    monkeypatch.setattr(bench.subprocess, "run", lambda _cmd, **_kw: _Proc(inf_timing_jsonl))
    with pytest.raises(ValueError, match="non-finite"):
        bench._score_live_qd_metal(model_dir, prompts, "bfloat16")


def test_live_ojas_cuda_invokes_qd_cuda_bench_parses_jsonl_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bench = _load_tool("cross_backend_bench")
    prompts = _sample_prompts()
    model_dir = tmp_path / "model-cuda"
    model_dir.mkdir()

    fake_bin = tmp_path / "qd-cuda-bench"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    seen_cmds: list[list[str]] = []

    class _Proc:
        def __init__(self, stdout: str, returncode: int = 0, stderr: str = "") -> None:
            self.stdout = stdout
            self.returncode = returncode
            self.stderr = stderr

    expected_jsonl = "\n".join(
        [
            json.dumps(
                {
                    "row_id": "row-0",
                    "letter_logits": [3.9, -0.4, 0.2, -2.1],
                    "pass1_letter_logits": [-0.4, 3.9, 0.2, -2.1],
                    "permutation": [1, 0, 2],
                    "prefill_ms": 6.2,
                    "decode_ms": 2.1,
                    "digest_ms": 0.0,
                    "total_ms": 8.3,
                }
            ),
            json.dumps(
                {
                    "row_id": "row-1",
                    "letter_logits": [0.1, 3.4, -0.3, -1.7],
                    "prefill_ms": 5.0,
                    "decode_ms": 0.0,
                    "digest_ms": 0.0,
                    "total_ms": 5.0,
                }
            ),
        ]
    )

    monkeypatch.setattr(
        bench.shutil,
        "which",
        lambda name: str(fake_bin) if name == "qd-cuda-bench" else None,
    )

    def _fake_run(cmd: list[str], **_kwargs: object) -> _Proc:
        seen_cmds.append(list(cmd))
        return _Proc(expected_jsonl)

    monkeypatch.setattr(bench.subprocess, "run", _fake_run)

    scored, stages = bench._score_live_ojas_cuda(model_dir, prompts, "bfloat16")
    assert len(seen_cmds) == 1
    assert Path(seen_cmds[0][0]).name == "qd-cuda-bench"
    assert "--model" in seen_cmds[0]
    assert "--prompts" in seen_cmds[0]
    assert scored["row-0"]["letter_logits"] == [3.9, -0.4, 0.2, -2.1]
    assert scored["row-0"]["pass1_letter_logits"] == [-0.4, 3.9, 0.2, -2.1]
    assert scored["row-1"]["letter_logits"] == [0.1, 3.4, -0.3, -1.7]
    assert stages == {
        "total_ms": [8.3, 5.0],
        "prefill_ms": [6.2, 5.0],
        "decode_ms": [2.1, 0.0],
        "digest_ms": [0.0, 0.0],
    }

    # Fail closed when qd-cuda-bench is absent.
    monkeypatch.setattr(bench.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="qd-cuda-bench"):
        bench._score_live_ojas_cuda(model_dir, prompts, "bfloat16")


def test_live_pytorch_cuda_requires_model_and_executes_real_forward_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bench = _load_tool("cross_backend_bench")
    prompts = _sample_prompts()

    # model_path=None must fail closed with ValueError.
    with pytest.raises(ValueError, match="--model"):
        bench._score_live_pytorch_cuda(None, prompts, "bfloat16")

    # Inject lightweight fake torch + transformers modules to verify real forward-pass wiring.
    import contextlib
    import types

    sync_calls: list[int] = []
    forward_calls: list[dict[str, object]] = []
    from_pretrained_calls: list[dict[str, object]] = []

    class _FakeTensor:
        def __init__(self, data: object) -> None:
            self.data = data

        def __getitem__(self, key: object) -> _FakeTensor:
            assert isinstance(key, tuple) and len(key) == 3
            batch_idx, pos_idx, col_idx = key
            assert batch_idx == 0 and pos_idx == -1
            lids = col_idx.data if isinstance(col_idx, _FakeTensor) else col_idx
            row = self.data[0][-1]
            return _FakeTensor([row[int(i)] for i in lids])

        def float(self) -> _FakeTensor:
            return self

        def tolist(self) -> list[float]:
            return [float(x) for x in self.data]

    class _FakeOut:
        def __init__(self, logits: _FakeTensor) -> None:
            self.logits = logits

    class _FakeModel:
        def eval(self) -> _FakeModel:
            return self

        def __call__(self, *, input_ids: _FakeTensor, logits_to_keep: int) -> _FakeOut:
            forward_calls.append({"input_ids": input_ids.data, "logits_to_keep": logits_to_keep})
            seq = input_ids.data[0]
            vocab = [0.0] * 128
            # Distinct logits for pass0 vs pass1 based on last token id.
            if seq[-1] == 40:
                vocab[100], vocab[101], vocab[102], vocab[103] = 5.0, 1.0, 0.0, -2.0
            elif seq[-1] == 30:
                vocab[100], vocab[101], vocab[102], vocab[103] = 1.0, 5.0, 0.0, -2.0
            else:
                vocab[100], vocab[101], vocab[102], vocab[103] = 0.2, 4.1, -0.1, -1.5
            return _FakeOut(_FakeTensor([[vocab]]))

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.float32 = "fp32"
    fake_torch.float16 = "fp16"
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: sync_calls.append(1),
    )
    fake_torch.manual_seed = lambda _s: None
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.as_tensor = lambda data, device=None: _FakeTensor(data)

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(path: Path, *, dtype: object, device_map: str) -> _FakeModel:
            from_pretrained_calls.append({"path": path, "dtype": dtype, "device_map": device_map})
            return _FakeModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForImageTextToText = _FakeAutoModel

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    model_dir = tmp_path / "qwen-ckpt"
    model_dir.mkdir()
    scored, stages = bench._score_live_pytorch_cuda(model_dir, prompts, "bfloat16", seed=7)

    assert len(from_pretrained_calls) == 1
    assert from_pretrained_calls[0] == {
        "path": model_dir,
        "dtype": "bf16",
        "device_map": "cuda",
    }
    # row-0 has pass0 + pass1, row-1 has pass0 only -> 3 forward passes, all with logits_to_keep=1.
    assert len(forward_calls) == 3
    assert all(c["logits_to_keep"] == 1 for c in forward_calls)
    assert len(sync_calls) >= 6  # synchronized around each pass

    assert scored["row-0"]["letter_logits"] == [5.0, 1.0, 0.0, -2.0]
    assert scored["row-0"]["pass1_letter_logits"] == [1.0, 5.0, 0.0, -2.0]
    assert scored["row-0"]["permutation"] == [1, 0, 2]
    assert scored["row-1"]["letter_logits"] == [0.2, 4.1, -0.1, -1.5]
    assert len(stages["prefill_ms"]) == 2
    assert len(stages["decode_ms"]) == 2
    assert stages["decode_ms"][1] == 0.0
    assert all(t >= 0.0 for t in stages["total_ms"])


def test_live_gpu_runners_have_no_synthetic_logits_or_hardcoded_splits():
    import inspect

    bench = _load_tool("cross_backend_bench")
    for fn_name in ("_score_live_qd_metal", "_score_live_ojas_cuda", "_score_live_pytorch_cuda"):
        src = inspect.getsource(getattr(bench, fn_name))
        assert "_deterministic_cpu_logits" not in src, fn_name
        assert "torch.sin" not in src, fn_name
        assert "torch.cos" not in src, fn_name
        assert "* 0.7" not in src, fn_name
        assert "* 0.3" not in src, fn_name

