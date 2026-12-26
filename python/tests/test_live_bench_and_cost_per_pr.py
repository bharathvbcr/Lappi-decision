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
from qd_train.ledger import Ledger  # noqa: E402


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

    rows = Ledger(ledger_path).rows()
    assert len(rows) == 1
    assert rows[0].recipe["synthetic"] is True
    assert rows[0].recipe["synthetic_backends"] == ["cpu"]
    assert rows[0].metrics["benchmark.synthetic"].passed is True
    assert rows[0].metrics["benchmark.synthetic"].value is True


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


class _Proc:
    def __init__(self, stdout: str, returncode: int = 0, stderr: str = "") -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr


def _sample_leg(backend: str) -> dict[str, object]:
    """A well-formed scoring CLI leg for ``_sample_prompts`` at reps=3."""
    return {
        "backend": backend,
        "weight_digest": f"sha256-{backend}",
        "items": [
            {
                "row_id": "row-0",
                "letter_logits": [4.25, -0.5, 0.1, -2.2],
                "pass1_letter_logits": [-0.5, 4.25, 0.1, -2.2],
                "permutation": [1, 0, 2],
            },
            {"row_id": "row-1", "letter_logits": [-0.2, 3.75, 0.0, -1.9]},
        ],
        "stage_samples_ms": {
            "total_ms": [16.0, 15.5, 15.75],
            "prefill_ms": [11.5, 11.25, 11.0],
            "decode_ms": [4.5, 4.25, 4.75],
            "digest_ms": [0.0, 0.0, 0.0],
        },
    }


@pytest.mark.parametrize("backend", ["qd-metal", "ojas-cuda"])
def test_live_cli_backend_runs_one_process_and_parses_the_leg(tmp_path: Path, backend: str):
    bench = _load_tool("cross_backend_bench")
    seen_cmds: list[list[str]] = []
    seen_rows: list[str] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> _Proc:
        seen_cmds.append(list(cmd))
        suite = Path(cmd[cmd.index("--prompts") + 1]).read_text(encoding="utf-8")
        seen_rows.extend(json.loads(line)["row_id"] for line in suite.splitlines())
        return _Proc(json.dumps(_sample_leg(backend)))

    scored, stages, digest = bench._score_live_cli_backend(
        backend,
        tmp_path / "scoring-cli",
        _sample_prompts(),
        model_path=tmp_path / "model",
        warmup=2,
        reps=3,
        subprocess_run=_fake_run,
    )
    assert len(seen_cmds) == 1, "warmup and reps belong to one process with one model load"
    assert seen_cmds[0][seen_cmds[0].index("--snapshot") + 1] == str(tmp_path / "model")
    assert seen_cmds[0][seen_cmds[0].index("--warmup") + 1] == "2"
    assert seen_cmds[0][seen_cmds[0].index("--reps") + 1] == "3"
    assert seen_rows == ["row-0", "row-1"]
    assert digest == f"sha256-{backend}"
    assert scored["row-0"]["letter_logits"] == [4.25, -0.5, 0.1, -2.2]
    assert scored["row-0"]["pass1_letter_logits"] == [-0.5, 4.25, 0.1, -2.2]
    assert scored["row-0"]["permutation"] == [1, 0, 2]
    assert scored["row-1"]["letter_logits"] == [-0.2, 3.75, 0.0, -1.9]
    assert stages == _sample_leg(backend)["stage_samples_ms"]


def _drop_row(leg):
    leg["items"].pop()


def _duplicate_row(leg):
    leg["items"].append(leg["items"][0])


def _nan_logit(leg):
    leg["items"][0]["letter_logits"][0] = float("nan")


def _short_logits(leg):
    leg["items"][1]["letter_logits"].pop()


def _missing_pass1(leg):
    del leg["items"][0]["pass1_letter_logits"]


def _inf_timing(leg):
    leg["stage_samples_ms"]["prefill_ms"][0] = float("inf")


def _negative_timing(leg):
    leg["stage_samples_ms"]["decode_ms"][1] = -0.5


def _short_stage(leg):
    leg["stage_samples_ms"]["total_ms"].pop()


def _missing_stage(leg):
    del leg["stage_samples_ms"]["decode_ms"]


def _missing_stages(leg):
    del leg["stage_samples_ms"]


def _missing_digest(leg):
    del leg["weight_digest"]


def _wrong_backend(leg):
    leg["backend"] = "mlx"


@pytest.mark.parametrize(
    ("corrupt", "match"),
    [
        (_drop_row, "missing row_id 'row-1'"),
        (_duplicate_row, "duplicate row_id"),
        (_nan_logit, "non-finite"),
        (_short_logits, "length 4"),
        (_missing_pass1, "pass1_letter_logits"),
        (_inf_timing, "non-finite"),
        (_negative_timing, "negative"),
        (_short_stage, "length 3"),
        (_missing_stage, "decode_ms"),
        (_missing_stages, "stage_samples_ms"),
        (_missing_digest, "weight_digest"),
        (_wrong_backend, "reports backend 'mlx'"),
    ],
)
def test_live_cli_backend_refuses_bad_output(tmp_path: Path, corrupt, match: str):
    bench = _load_tool("cross_backend_bench")
    leg = _sample_leg("qd-metal")
    corrupt(leg)
    with pytest.raises(ValueError, match=match):
        bench._score_live_cli_backend(
            "qd-metal",
            tmp_path / "qd-metal-score",
            _sample_prompts(),
            model_path=None,
            warmup=0,
            reps=3,
            subprocess_run=lambda _cmd, **_kw: _Proc(json.dumps(leg)),
        )


@pytest.mark.parametrize(
    "proc",
    [
        _Proc("", returncode=2, stderr="NOT RUN: no device"),
        _Proc(""),
        _Proc("[]"),
        _Proc('{"backend": "ojas-cuda"}'),
    ],
)
def test_live_cli_backend_refuses_a_failed_or_empty_process(tmp_path: Path, proc: _Proc):
    bench = _load_tool("cross_backend_bench")
    with pytest.raises(RuntimeError, match="qd-cuda-bench"):
        bench._score_live_cli_backend(
            "ojas-cuda",
            tmp_path / "qd-cuda-bench",
            _sample_prompts(),
            model_path=tmp_path / "model",
            warmup=0,
            reps=3,
            subprocess_run=lambda _cmd, **_kw: proc,
        )


def test_qd_cuda_bench_is_discovered_in_the_crates_own_target_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bench = _load_tool("cross_backend_bench")
    monkeypatch.setattr(bench, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(bench.shutil, "which", lambda _name: None)
    assert bench._discover_cli_binary(None, ("qd-cuda-bench",)) is None

    built = tmp_path / "repo" / "crates" / "qd-cuda" / "target" / "release" / "qd-cuda-bench"
    built.parent.mkdir(parents=True)
    built.write_text("#!/bin/sh\n", encoding="utf-8")
    built.chmod(0o755)
    assert bench._discover_cli_binary(None, ("qd-cuda-bench",)) == built


def test_live_gpu_runners_have_no_synthetic_logits_or_hardcoded_splits():
    import inspect

    bench = _load_tool("cross_backend_bench")
    for fn_name in ("_score_live_cli_backend", "_score_live_pytorch_cuda"):
        src = inspect.getsource(getattr(bench, fn_name))
        assert "_deterministic_cpu_logits" not in src, fn_name
        assert "torch.sin" not in src, fn_name
        assert "torch.cos" not in src, fn_name
        assert "* 0.7" not in src, fn_name
        assert "* 0.3" not in src, fn_name


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (None, "AutoModelForImageTextToText"),
        ({"text_config": {}}, "AutoModelForImageTextToText"),
        (
            {"architectures": ["Qwen3_5ForConditionalGeneration"]},
            "AutoModelForImageTextToText",
        ),
        ({"architectures": ["Qwen3ForCausalLM"]}, "AutoModelForCausalLM"),
    ],
)
def test_pytorch_cuda_picks_the_auto_class_from_config(tmp_path: Path, config, expected: str):
    bench = _load_tool("cross_backend_bench")
    if config is not None:
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert bench._hf_auto_class_name(tmp_path) == expected
