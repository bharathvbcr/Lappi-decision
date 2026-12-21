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
    assert report["synthetic"] is True
    assert report["backends"]["cpu"]["synthetic"] is True
    assert "cost_per_pr" in report["backends"]["cpu"]
    assert report["backends"]["cpu"]["cost_per_pr"]["inference_cost_per_pr_usd"] > 0.0
    assert report["backends"]["qd-metal"]["status"] == "skipped"

    from qd_train.ledger import Ledger

    rows = Ledger(ledger_path).rows()
    assert len(rows) == 1
    assert rows[0].recipe["synthetic"] is True
    assert rows[0].metrics["benchmark.synthetic"].passed is True
    assert rows[0].metrics["benchmark.synthetic"].value is True


def test_live_qd_metal_and_ojas_cuda_parse_structured_stdout_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bench = _load_tool("cross_backend_bench")
    prompts = [
        {
            "row_id": "p1",
            "prompt_ids": [10, 20, 30],
            "letter_ids": [100, 101, 102, 103],
            "pass1_prompt_ids": [10, 30, 20],
            "permutation": [1, 0, 2],
        },
        {
            "row_id": "p2",
            "prompt_ids": [11, 21, 31],
            "letter_ids": [100, 101, 102, 103],
        },
    ]
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    # Both runners must refuse missing --model.
    with pytest.raises(ValueError, match="--model"):
        bench._score_live_qd_metal(None, prompts, "bfloat16")
    with pytest.raises(ValueError, match="--model"):
        bench._score_live_ojas_cuda(None, prompts, "bfloat16")

    fake_stdout = json.dumps(
        {
            "backend": "qd-metal",
            "weight_digest": "sha256-real",
            "items": [
                {
                    "row_id": "p1",
                    "letter_logits": [4.25, 0.5, -0.25, -2.5],
                    "pass1_letter_logits": [0.5, 4.25, -0.25, -2.5],
                    "permutation": [1, 0, 2],
                },
                {
                    "row_id": "p2",
                    "letter_logits": [0.1, 3.75, -0.5, -1.9],
                },
            ],
            "stage_samples_ms": {
                "prefill_ms": [11.2, 10.8],
                "decode_ms": [4.1, 0.0],
                "digest_ms": [0.3, 0.2],
                "total_ms": [15.6, 11.0],
            },
        }
    )

    class _FakeProc:
        def __init__(self, returncode: int, stdout: str, stderr: str = ""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    captured_cmds: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        return _FakeProc(0, fake_stdout)

    monkeypatch.setattr(bench.subprocess, "run", _fake_run)
    monkeypatch.setattr(bench, "_find_ojas_cuda_bench", lambda: "/usr/local/bin/qd-cuda-bench")

    scored_m, stages_m = bench._score_live_qd_metal(model_dir, prompts, "bfloat16")
    assert scored_m["p1"]["letter_logits"] == [4.25, 0.5, -0.25, -2.5]
    assert scored_m["p1"]["pass1_letter_logits"] == [0.5, 4.25, -0.25, -2.5]
    assert stages_m["prefill_ms"] == [11.2, 10.8]
    assert stages_m["decode_ms"] == [4.1, 0.0]
    assert stages_m["digest_ms"] == [0.3, 0.2]
    assert stages_m["total_ms"] == [15.6, 11.0]
    assert "--score-prompts" in captured_cmds[-1]
    assert "--prompts" in captured_cmds[-1]

    scored_c, stages_c = bench._score_live_ojas_cuda(model_dir, prompts, "bfloat16")
    assert scored_c["p2"]["letter_logits"] == [0.1, 3.75, -0.5, -1.9]
    assert stages_c["total_ms"] == [15.6, 11.0]
    assert captured_cmds[-1][0] == "/usr/local/bin/qd-cuda-bench"
    assert "--score-prompts" in captured_cmds[-1]

    # Malformed / empty / missing stage stdout must fail closed.
    for bad_stdout in ("", "not json", json.dumps({"items": []}), json.dumps({"items": [{}]})):
        monkeypatch.setattr(
            bench.subprocess, "run", lambda *a, _s=bad_stdout, **k: _FakeProc(0, _s)
        )
        with pytest.raises(RuntimeError):
            bench._score_live_qd_metal(model_dir, prompts, "bfloat16")
        with pytest.raises(RuntimeError):
            bench._score_live_ojas_cuda(model_dir, prompts, "bfloat16")


def test_live_pytorch_cuda_requires_model_and_scores_with_cuda_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bench = _load_tool("cross_backend_bench")
    prompts = [
        {
            "row_id": "p1",
            "prompt_ids": [1, 2, 3],
            "letter_ids": [0, 1, 2, 3],
            "pass1_prompt_ids": [1, 3, 2],
            "permutation": [1, 0, 2],
        }
    ]
    with pytest.raises(ValueError, match="--model"):
        bench._score_live_pytorch_cuda(None, prompts, "bfloat16")

    # Build a minimal fake torch module to verify real forward pass + CUDA Event synchronization.
    class _FakeTensor:
        def __init__(self, data):
            self.data = data

        def __getitem__(self, idx):
            if isinstance(idx, tuple):
                _, pos, lids = idx
                row = self.data[0][pos]
                return _FakeTensor([row[i] for i in lids.data])
            return _FakeTensor(self.data[idx])

        def float(self):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return list(self.data)

    class _FakeEvent:
        _counter = 0

        def __init__(self, enable_timing: bool = True):
            self.enable_timing = enable_timing
            self.t = 0.0

        def record(self):
            _FakeEvent._counter += 1
            self.t = float(_FakeEvent._counter) * 3.5

        def elapsed_time(self, end_ev: _FakeEvent) -> float:
            return end_ev.t - self.t

    sync_calls = {"n": 0}

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def synchronize() -> None:
            sync_calls["n"] += 1

        Event = _FakeEvent

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    class _FakeTorch:
        long = "int64"
        cuda = _FakeCuda

        @staticmethod
        def manual_seed(seed: int) -> None:
            del seed

        @staticmethod
        def no_grad():
            return _NoGrad()

        @staticmethod
        def tensor(data, device=None, dtype=None):
            assert device == "cuda"
            return _FakeTensor(data)

    class _FakeOut:
        def __init__(self, logits):
            self.logits = logits

    class _FakeModel:
        def __call__(self, *, input_ids, use_cache: bool = False):
            assert use_cache is False
            seq = input_ids.data[0]
            row = [3.2, 0.4, 0.1, -2.0] if seq == [1, 2, 3] else [0.4, 3.2, 0.1, -2.0]
            return _FakeOut(_FakeTensor([[row for _ in seq]]))

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.setattr(bench, "_load_pytorch_cuda_model", lambda p, d: _FakeModel())

    model_dir = tmp_path / "pt_model"
    model_dir.mkdir()
    scored, stages = bench._score_live_pytorch_cuda(model_dir, prompts, "bfloat16", seed=0)
    assert scored["p1"]["letter_logits"] == [3.2, 0.4, 0.1, -2.0]
    assert scored["p1"]["pass1_letter_logits"] == [0.4, 3.2, 0.1, -2.0]
    assert sync_calls["n"] == 2
    assert stages["prefill_ms"] == [3.5]
    assert stages["decode_ms"] == [3.5]
    assert stages["total_ms"][0] >= 7.0
