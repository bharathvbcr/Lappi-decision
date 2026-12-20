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
