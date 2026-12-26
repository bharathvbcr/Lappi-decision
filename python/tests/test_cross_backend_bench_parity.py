"""Tests for the unified cross-backend benchmark and numerical parity suite."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from qd_train.bench_parity import (
    DEFAULT_BENCH_REPS,
    DEFAULT_BENCH_WARMUP,
    PINNED_CUDA_TORCH_VERSION,
    ParityBudgets,
    calibrate_logits,
    compute_latency_stats,
    cuda_preflight_gate,
    evaluate_cross_backend_parity,
    evaluate_two_pass_decision,
    load_prompt_suite,
    measure_noise_floor,
    metal_exact_numerics_metadata,
)
from qd_train.ledger import Ledger
from qd_train.tristate import NotRun, Ran

REPO = Path(__file__).resolve().parents[2]


def _load_tool(name: str):
    path = REPO / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"qd_tool_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"qd_tool_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_latency_stats_and_bootstrap_ci_are_deterministic_and_complete():
    samples = [
        12.1, 11.8, 12.4, 12.0, 12.9, 11.9, 12.2, 12.5,
        11.7, 13.4, 12.3, 12.1, 12.0, 12.6, 12.2,
    ]
    s1 = compute_latency_stats(samples, bootstrap_iters=1000, seed=7)
    s2 = compute_latency_stats(samples, bootstrap_iters=1000, seed=7)
    assert s1 == s2
    assert s1["n"] == 15
    assert s1["min"] <= s1["median"] <= s1["p95"]
    assert s1["iqr"] >= 0.0
    assert s1["min"] <= s1["ci95_low"] <= s1["median"] <= s1["ci95_high"] <= s1["p95"]
    assert DEFAULT_BENCH_REPS > 7
    assert DEFAULT_BENCH_WARMUP >= 3

    with pytest.raises(ValueError):
        compute_latency_stats([])
    with pytest.raises(ValueError):
        compute_latency_stats([1.0, float("nan")])


def test_noise_floor_measurement_is_non_negative_and_ordered():
    nf = measure_noise_floor(samples=15, target_sleep_ms=0.01)
    assert nf["samples"] == 15
    assert 0.0 <= nf["min_ms"] <= nf["median_ms"] <= nf["p95_ms"]
    assert nf["iqr_ms"] >= 0.0


def test_calibrate_and_two_pass_abstention_match_qd_runtime_contract():
    # Option 0 clearly wins on pass 0; permutation swaps options 0 and 1 on pass 1.
    p0 = [4.0, 0.5, 0.2, -1.0, -2.0]  # row 4 is NOUL
    p1_agree = [0.5, 4.0, 0.2, -1.0, -2.0]
    p1_disagree = [4.0, 0.5, 0.2, -1.0, -2.0]
    perm = [1, 0, 2, 3]

    cal = calibrate_logits(p0, temperature=1.0, noul_margin=0.10)
    assert cal.top == 0
    assert not cal.abstained
    assert cal.margin > 0.8

    agree, abstained, choice = evaluate_two_pass_decision(
        p0, p1_agree, perm, temperature=1.0, noul_margin=0.10
    )
    assert agree is True
    assert abstained is False
    assert choice == 0

    agree_bad, abstained_bad, choice_bad = evaluate_two_pass_decision(
        p0, p1_disagree, perm, temperature=1.0, noul_margin=0.10
    )
    assert agree_bad is False
    assert abstained_bad is True
    assert choice_bad is None

    # Tight margin below noul_margin must abstain even when passes agree.
    tight_p0 = [1.05, 1.00, 0.0, 0.0, -5.0]
    tight_p1 = [1.00, 1.05, 0.0, 0.0, -5.0]
    agree_t, abstained_t, choice_t = evaluate_two_pass_decision(
        tight_p0, tight_p1, perm, temperature=1.0, noul_margin=0.20
    )
    assert agree_t is True
    assert abstained_t is True
    assert choice_t is None


def test_cross_backend_parity_passes_aligned_fails_drifted_and_not_runs_without_ref():
    perm = [1, 0, 2, 3]
    ref = {
        "row-1": {
            "letter_logits": [3.5, 0.4, 0.1, -0.5, -2.0],
            "pass1_letter_logits": [0.4, 3.5, 0.1, -0.5, -2.0],
            "permutation": perm,
        },
        "row-2": {
            "letter_logits": [0.2, 3.0, 0.1, -0.2, -1.5],
            "pass1_letter_logits": [3.0, 0.2, 0.1, -0.2, -1.5],
            "permutation": perm,
        },
    }
    aligned = {
        "row-1": {
            "letter_logits": [3.505, 0.398, 0.102, -0.501, -2.002],
            "pass1_letter_logits": [0.398, 3.505, 0.102, -0.501, -2.002],
            "permutation": perm,
        },
        "row-2": {
            "letter_logits": [0.201, 2.996, 0.101, -0.201, -1.498],
            "pass1_letter_logits": [2.996, 0.201, 0.101, -0.201, -1.498],
            "permutation": perm,
        },
    }
    gates_ok = evaluate_cross_backend_parity(
        aligned, ref, noul_margin=0.10, metal_exact_involved=True
    )
    assert isinstance(gates_ok["parity.max_abs_logsoftmax_diff"], Ran)
    assert gates_ok["parity.max_abs_logsoftmax_diff"].passed is True
    assert gates_ok["parity.argmax_agreement"].passed is True
    assert gates_ok["parity.two_pass_permutation_agreement"].passed is True
    assert gates_ok["parity.noul_margin_abstention_flip_rate"].passed is True
    assert gates_ok["parity.subnormal_sensitivity"].value["metal_exact_involved"] is True

    # Drifted leg (simulating 4-bit quantization drift flipping argmax and abstention).
    drifted = {
        "row-1": {
            "letter_logits": [1.0, 2.5, 0.1, -0.5, -2.0],
            "pass1_letter_logits": [1.0, 2.5, 0.1, -0.5, -2.0],
            "permutation": perm,
        },
        "row-2": {
            "letter_logits": [0.2, 3.0, 0.1, -0.2, -1.5],
            "pass1_letter_logits": [3.0, 0.2, 0.1, -0.2, -1.5],
            "permutation": perm,
        },
    }
    gates_bad = evaluate_cross_backend_parity(
        drifted, ref, noul_margin=0.10, budgets=ParityBudgets()
    )
    assert isinstance(gates_bad["parity.argmax_agreement"], Ran)
    assert gates_bad["parity.argmax_agreement"].passed is False
    assert gates_bad["parity.noul_margin_abstention_flip_rate"].passed is False

    # Missing reference leg must return NotRun for every gate, never a pass.
    gates_missing = evaluate_cross_backend_parity(aligned, None, noul_margin=0.10)
    assert all(isinstance(v, NotRun) for v in gates_missing.values())


def test_metal_exact_numerics_metadata_records_subnormal_ftz_and_exact_ops():
    meta = metal_exact_numerics_metadata()
    assert meta["subnormal_mode"] == "flush_to_zero"
    assert meta["subnormals_flushed_to_zero"] is True
    assert "linear_forward" in meta["exact_ops"]
    assert "conv2d_forward" in meta["exact_ops"]
    assert "subnormal" in meta["caveat"].lower()


def test_cuda_preflight_gate_fails_closed_on_unpinned_torch_and_missing_gdn():
    # Unpinned torch (Colab audit 2.14.1+cu130 vs repo pin 2.11.0+cu128) must fail closed.
    ok, checks, err = cuda_preflight_gate(
        expected_torch_version=PINNED_CUDA_TORCH_VERSION,
        torch_version_fn=lambda: "2.14.1+cu130",
        verify_fast_path_fn=lambda **_: Ran(passed=True, value=24, detail="fast path confirmed"),
    )
    assert ok is False
    assert "2.14.1+cu130" in err
    assert isinstance(checks["preflight.torch_pin"], Ran)
    assert checks["preflight.torch_pin"].passed is False

    # Missing GDN fast path (NotRun) must fail closed even when torch matches.
    ok2, checks2, err2 = cuda_preflight_gate(
        expected_torch_version=PINNED_CUDA_TORCH_VERSION,
        torch_version_fn=lambda: PINNED_CUDA_TORCH_VERSION,
        verify_fast_path_fn=lambda **_: NotRun(reason="chunk_gated_delta_rule: MISSING"),
    )
    assert ok2 is False
    assert "NotRun" in err2
    assert isinstance(checks2["preflight.gdn_fast_path"], NotRun)

    # Both pinned torch and confirmed fast path pass.
    ok3, checks3, err3 = cuda_preflight_gate(
        expected_torch_version=PINNED_CUDA_TORCH_VERSION,
        torch_version_fn=lambda: PINNED_CUDA_TORCH_VERSION,
        verify_fast_path_fn=lambda **_: Ran(passed=True, value=24, detail="fast path confirmed"),
    )
    assert ok3 is True
    assert err3 == ""
    assert checks3["preflight.torch_pin"].passed is True
    assert checks3["preflight.gdn_fast_path"].passed is True


def test_unified_runner_end_to_end_and_refuses_random_tokens_or_bad_preflight(tmp_path: Path):
    runner = _load_tool("cross_backend_bench")

    # 1. Refuses random token streams.
    bad_prompts = tmp_path / "random.jsonl"
    bad_row = {
        "row_id": "r0",
        "prompt_ids": [1, 2],
        "letter_ids": [10, 11],
        "random_tokens": True,
    }
    bad_prompts.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="random token streams are refused"):
        load_prompt_suite(bad_prompts)

    # 2. Fixed deterministic prompt suite across qd-metal, ojas-cuda, and mlx legs.
    perm = [1, 0, 2]
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_data = [
        {
            "row_id": "p1",
            "prompt_ids": [10, 20, 30],
            "letter_ids": [100, 101, 102, 103],
            "permutation": perm,
        },
        {
            "row_id": "p2",
            "prompt_ids": [11, 21, 31],
            "letter_ids": [100, 101, 102, 103],
            "permutation": perm,
        },
    ]
    prompts_file.write_text(
        "\n".join(json.dumps(x) for x in prompts_data) + "\n", encoding="utf-8"
    )
    prompts = load_prompt_suite(prompts_file)

    def _write_leg(
        name: str,
        delta: float,
        base_ms: float,
        *,
        include_cuda_preflight: bool = True,
    ) -> Path:
        p = tmp_path / f"{name}.json"
        leg: dict[str, object] = {
            "backend": name,
            "weight_digest": f"sha256-{name}-fixed",
            "items": [
                {
                    "row_id": "p1",
                    "letter_logits": [3.0 + delta, 0.2, 0.1, -2.0],
                    "pass1_letter_logits": [0.2, 3.0 + delta, 0.1, -2.0],
                    "permutation": perm,
                },
                {
                    "row_id": "p2",
                    "letter_logits": [0.1, 2.8 + delta, 0.0, -1.8],
                    "pass1_letter_logits": [2.8 + delta, 0.1, 0.0, -1.8],
                    "permutation": perm,
                },
            ],
            "stage_samples_ms": {
                "total_ms": [base_ms + 0.1 * i for i in range(15)],
                "prefill_ms": [base_ms * 0.7 + 0.05 * i for i in range(15)],
                "decode_ms": [base_ms * 0.25 + 0.03 * i for i in range(15)],
                "digest_ms": [base_ms * 0.05 + 0.01 * i for i in range(15)],
            },
        }
        if include_cuda_preflight and name in ("ojas-cuda", "pytorch-cuda"):
            leg["preflight"] = {
                "preflight.torch_pin": Ran(
                    passed=True,
                    value=PINNED_CUDA_TORCH_VERSION,
                    detail="pinned torch verified",
                ).to_json(),
                "preflight.gdn_fast_path": Ran(
                    passed=True,
                    value=24,
                    detail="GDN fast-path verified",
                ).to_json(),
            }
        p.write_text(json.dumps(leg), encoding="utf-8")
        return p

    legs = {
        "qd-metal": _write_leg("qd-metal", 0.002, 14.0),
        "ojas-cuda": _write_leg("ojas-cuda", 0.0, 9.0),
        "mlx": _write_leg("mlx", -0.003, 16.0),
    }

    # 3. Live CUDA preflight refusal writes NO ledger row.
    refused_ledger = tmp_path / "refused.jsonl"
    rc_pf, rep_pf = runner.run_benchmark(
        prompts=prompts,
        backends=["pytorch-cuda"],
        leg_files={},
        reference_name=None,
        reference_file=None,
        ledger_path=refused_ledger,
        report_out=None,
        header_path=None,
        model_path=None,
        weight_digest="w0",
        tokenizer_hash="t0",
        backbone_commit="c0",
        torch_version_fn=lambda: "2.14.1+cu130",
        verify_fast_path_fn=lambda **_: NotRun(reason="missing GDN"),
    )
    assert rc_pf == 2
    assert rep_pf["ledger_written"] is False
    assert not refused_ledger.exists()

    # 4. Full cross-backend run produces one comparable report + verified ledger row.
    ledger_path = tmp_path / "unified.jsonl"
    report_path = tmp_path / "report.json"
    rc, report = runner.run_benchmark(
        prompts=prompts,
        backends=["qd-metal", "ojas-cuda", "mlx"],
        leg_files=legs,
        reference_name="ojas-cuda",
        reference_file=None,
        ledger_path=ledger_path,
        report_out=report_path,
        header_path=None,
        model_path=None,
        weight_digest="w0",
        tokenizer_hash="tok-fixed",
        backbone_commit="rev:vocab248320",
        noise_floor_samples=10,
    )
    assert rc == 0
    assert report["status"] == "completed"
    assert report_path.exists()
    assert set(report["backends"].keys()) == {"qd-metal", "ojas-cuda", "mlx"}
    for b in ("qd-metal", "ojas-cuda", "mlx"):
        tot = report["backends"][b]["latency_ms"]["total_ms"]
        assert {"min", "median", "p95", "iqr", "ci95_low", "ci95_high"}.issubset(tot.keys())
        assert report["backends"][b]["parity"]["parity.argmax_agreement"]["passed"] is True
        assert (
            report["backends"][b]["parity"]["parity.noul_margin_abstention_flip_rate"]["passed"]
            is True
        )

        # A recorded leg is one measurement: it must not report a spread over three seeds.
        assert report["backends"][b]["seed_spread_ms"]["n_seeds"] == 1

    # Ledger chain verification succeeds (raises on broken chain).
    Ledger(ledger_path).verify_chain()
    assert len(Ledger(ledger_path).rows()) == 1

    # Historical ledger row remains parseable (backward compatibility).
    hist = REPO / "ledger" / "mac-teacher-4bit-vs-bf16-2026-09-30.jsonl"
    hist_rows = Ledger(hist).rows()
    assert len(hist_rows) == 1
    assert hist_rows[0].row_id == "6248e98d-0a27-4dcf-9208-51f477478a77"


def _make_prompt_suite(tmp_path: Path) -> list[dict[str, object]]:
    perm = [1, 0, 2]
    prompts_file = tmp_path / "suite.jsonl"
    prompts_data = [
        {
            "row_id": "p1",
            "prompt_ids": [10, 20, 30],
            "pass1_prompt_ids": [10, 20, 31],
            "letter_ids": [100, 101, 102, 103],
            "permutation": perm,
        },
        {
            "row_id": "p2",
            "prompt_ids": [11, 21, 31],
            "pass1_prompt_ids": [11, 21, 32],
            "letter_ids": [100, 101, 102, 103],
            "permutation": perm,
        },
    ]
    prompts_file.write_text(
        "\n".join(json.dumps(x) for x in prompts_data) + "\n", encoding="utf-8"
    )
    return load_prompt_suite(prompts_file)


def test_cuda_leg_preflight_provenance_enforced(tmp_path: Path):
    runner = _load_tool("cross_backend_bench")
    prompts = _make_prompt_suite(tmp_path)
    perm = [1, 0, 2]
    base_items = [
        {
            "row_id": "p1",
            "letter_logits": [3.0, 0.2, 0.1, -2.0],
            "pass1_letter_logits": [0.2, 3.0, 0.1, -2.0],
            "permutation": perm,
        },
        {
            "row_id": "p2",
            "letter_logits": [0.1, 2.8, 0.0, -1.8],
            "pass1_letter_logits": [2.8, 0.1, 0.0, -1.8],
            "permutation": perm,
        },
    ]
    base_stages = {
        "total_ms": [10.0, 10.2, 10.1],
        "prefill_ms": [6.0, 6.1, 6.0],
        "decode_ms": [4.0, 4.1, 4.1],
        "digest_ms": [0.0, 0.0, 0.0],
    }

    bad_cases: list[tuple[str, object]] = [
        ("missing_preflight", None),
        (
            "gdn_not_run",
            {
                "torch_pin": Ran(passed=True, value=PINNED_CUDA_TORCH_VERSION).to_json(),
                "gdn_fast_path": NotRun(reason="missing fla").to_json(),
            },
        ),
        (
            "wrong_torch_version",
            {
                "torch_pin": Ran(passed=True, value="2.14.1+cu130").to_json(),
                "gdn_fast_path": Ran(passed=True, value=24).to_json(),
            },
        ),
        (
            "failed_torch_pin",
            {
                "torch_pin": Ran(
                    passed=False, value=PINNED_CUDA_TORCH_VERSION, detail="bad"
                ).to_json(),
                "gdn_fast_path": Ran(passed=True, value=24).to_json(),
            },
        ),
    ]

    for label, pf in bad_cases:
        leg_path = tmp_path / f"ojas-cuda-{label}.json"
        payload: dict[str, object] = {
            "backend": "ojas-cuda",
            "weight_digest": "w-cuda",
            "items": base_items,
            "stage_samples_ms": base_stages,
        }
        if pf is not None:
            payload["preflight"] = pf
        leg_path.write_text(json.dumps(payload), encoding="utf-8")

        ledger_path = tmp_path / f"ledger-{label}.jsonl"
        rc, rep = runner.run_benchmark(
            prompts=prompts,
            backends=["ojas-cuda"],
            leg_files={"ojas-cuda": leg_path},
            reference_name="ojas-cuda",
            reference_file=None,
            ledger_path=ledger_path,
            report_out=None,
            header_path=None,
            model_path=None,
            weight_digest="w0",
            tokenizer_hash="t0",
            backbone_commit="c0",
            noise_floor_samples=5,
        )
        assert rc == 2, label
        assert rep["status"] == "preflight_refused", label
        assert rep["ledger_written"] is False, label
        assert not ledger_path.exists(), label

    # JSONL CUDA leg (inherently lacks preflight) must also be refused with exit code 2.
    jsonl_cuda = tmp_path / "pytorch-cuda.jsonl"
    jsonl_cuda.write_text("\n".join(json.dumps(x) for x in base_items) + "\n", encoding="utf-8")
    jsonl_ledger = tmp_path / "ledger-jsonl-cuda.jsonl"
    rc_jsonl, rep_jsonl = runner.run_benchmark(
        prompts=prompts,
        backends=["pytorch-cuda"],
        leg_files={"pytorch-cuda": jsonl_cuda},
        reference_name="pytorch-cuda",
        reference_file=None,
        ledger_path=jsonl_ledger,
        report_out=None,
        header_path=None,
        model_path=None,
        weight_digest="w0",
        tokenizer_hash="t0",
        backbone_commit="c0",
        noise_floor_samples=5,
    )
    assert rc_jsonl == 2
    assert rep_jsonl["ledger_written"] is False
    assert not jsonl_ledger.exists()


def test_missing_stage_samples_refuses_throughput_and_supports_parity_only(tmp_path: Path):
    runner = _load_tool("cross_backend_bench")
    prompts = _make_prompt_suite(tmp_path)
    perm = [1, 0, 2]
    items = [
        {
            "row_id": "p1",
            "letter_logits": [3.0, 0.2, 0.1, -2.0],
            "pass1_letter_logits": [0.2, 3.0, 0.1, -2.0],
            "permutation": perm,
        },
        {
            "row_id": "p2",
            "letter_logits": [0.1, 2.8, 0.0, -1.8],
            "pass1_letter_logits": [2.8, 0.1, 0.0, -1.8],
            "permutation": perm,
        },
    ]

    # Case 1: JSON leg with stage_samples_ms omitted/None.
    json_leg = tmp_path / "qd-metal-notiming.json"
    json_leg.write_text(
        json.dumps(
            {
                "backend": "qd-metal",
                "weight_digest": "w-metal",
                "items": items,
                "stage_samples_ms": None,
            }
        ),
        encoding="utf-8",
    )
    # Case 2: JSONL leg (no stage_samples_ms).
    jsonl_leg = tmp_path / "mlx-notiming.jsonl"
    jsonl_leg.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    # Default mode (not parity_only) must refuse throughput ledger emission with exit code 2.
    refused_ledger = tmp_path / "refused-throughput.jsonl"
    rc, rep = runner.run_benchmark(
        prompts=prompts,
        backends=["qd-metal", "mlx"],
        leg_files={"qd-metal": json_leg, "mlx": jsonl_leg},
        reference_name="mlx",
        reference_file=None,
        ledger_path=refused_ledger,
        report_out=None,
        header_path=None,
        model_path=None,
        weight_digest="w0",
        tokenizer_hash="t0",
        backbone_commit="c0",
        noise_floor_samples=5,
    )
    assert rc == 2
    assert rep["status"] == "timing_absent_refused"
    assert rep["ledger_written"] is False
    assert not refused_ledger.exists()
    for b in ("qd-metal", "mlx"):
        assert rep["backends"][b]["timing_source"] == "absent"
        assert rep["backends"][b]["latency_ms"]["total_ms"]["state"] == "not_run"
        assert rep["backends"][b]["latency_ms"]["prefill_ms"]["state"] == "not_run"
        assert rep["backends"][b]["cost_per_pr"]["state"] == "not_run"

    # parity_only=True writes an `eval` ledger row (never `throughput`) with NotRun latency.
    parity_ledger = tmp_path / "parity-only.jsonl"
    rc_po, rep_po = runner.run_benchmark(
        prompts=prompts,
        backends=["qd-metal", "mlx"],
        leg_files={"qd-metal": json_leg, "mlx": jsonl_leg},
        reference_name="mlx",
        reference_file=None,
        ledger_path=parity_ledger,
        report_out=None,
        header_path=None,
        model_path=None,
        weight_digest="w0",
        tokenizer_hash="t0",
        backbone_commit="c0",
        parity_only=True,
        noise_floor_samples=5,
    )
    assert rc_po == 0
    assert rep_po["ledger_written"] is True
    assert rep_po["run_kind"] == "eval"
    Ledger(parity_ledger).verify_chain()
    rows = Ledger(parity_ledger).rows()
    assert len(rows) == 1
    assert rows[0].run_kind == "eval"
    assert isinstance(rows[0].metrics["backend.qd-metal.total_ms"], NotRun)
    assert isinstance(rows[0].metrics["backend.mlx.total_ms"], NotRun)
    assert rows[0].metrics["backend.qd-metal.timing_source"].value == "absent"
    for b in ("qd-metal", "mlx"):
        assert isinstance(rows[0].metrics[f"backend.{b}.cost_per_pr"], NotRun)
        assert rep_po["backends"][b]["cost_per_pr"]["state"] == "not_run"


def test_live_qd_metal_and_ojas_cuda_cli_adapters_and_missing_cli_refusal(tmp_path: Path):
    runner = _load_tool("cross_backend_bench")
    prompts = _make_prompt_suite(tmp_path)
    perm = [1, 0, 2]

    # 1. Missing ojas-cuda CLI returns exit 2 with NotRun preflight check (no crash).
    missing_ledger = tmp_path / "missing-cli.jsonl"
    rc_miss, rep_miss = runner.run_benchmark(
        prompts=prompts,
        backends=["ojas-cuda"],
        leg_files={},
        reference_name=None,
        reference_file=None,
        ledger_path=missing_ledger,
        report_out=None,
        header_path=None,
        model_path=None,
        weight_digest="w0",
        tokenizer_hash="t0",
        backbone_commit="c0",
        ojas_cuda_bin=tmp_path / "nonexistent-ojas-cuda-score",
        torch_version_fn=lambda: PINNED_CUDA_TORCH_VERSION,
        verify_fast_path_fn=lambda **_: Ran(passed=True, value=24, detail="ok"),
        noise_floor_samples=5,
    )
    assert rc_miss == 2
    assert rep_miss["status"] == "preflight_refused"
    assert rep_miss["ledger_written"] is False
    assert rep_miss["preflight"]["preflight.ojas_cuda_cli"]["state"] == "not_run"
    assert not missing_ledger.exists()

    # 2. Live qd-metal + live ojas-cuda with mocked subprocess CLI boundary.
    seen_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    def _fake_subprocess_run(cmd: list[str], **_kwargs: object) -> _FakeProc:
        seen_cmds.append(list(cmd))
        bin_name = Path(cmd[0]).name
        is_metal = "metal" in bin_name
        delta = 0.002 if is_metal else 0.0
        base_ms = 14.0 if is_metal else 9.0
        out = {
            "backend": "qd-metal" if is_metal else "ojas-cuda",
            "weight_digest": f"sha256-live-{bin_name}",
            "items": [
                {
                    "row_id": "p1",
                    "letter_logits": [3.0 + delta, 0.2, 0.1, -2.0],
                    "pass1_letter_logits": [0.2, 3.0 + delta, 0.1, -2.0],
                    "permutation": perm,
                },
                {
                    "row_id": "p2",
                    "letter_logits": [0.1, 2.8 + delta, 0.0, -1.8],
                    "pass1_letter_logits": [2.8 + delta, 0.1, 0.0, -1.8],
                    "permutation": perm,
                },
            ],
            "stage_samples_ms": {
                "total_ms": [base_ms, base_ms + 0.1, base_ms + 0.2],
                "prefill_ms": [base_ms * 0.6, base_ms * 0.6 + 0.05, base_ms * 0.6 + 0.1],
                "decode_ms": [base_ms * 0.4, base_ms * 0.4 + 0.05, base_ms * 0.4 + 0.1],
                "digest_ms": [0.0, 0.0, 0.0],
            },
        }
        return _FakeProc(json.dumps(out))

    live_ledger = tmp_path / "live-cli.jsonl"
    rc_live, rep_live = runner.run_benchmark(
        prompts=prompts,
        backends=["qd-metal", "ojas-cuda"],
        leg_files={},
        reference_name="ojas-cuda",
        reference_file=None,
        ledger_path=live_ledger,
        report_out=None,
        header_path=None,
        model_path=tmp_path / "snapshot",
        weight_digest="w0",
        tokenizer_hash="t0",
        backbone_commit="c0",
        warmup=1,
        reps=3,
        qd_metal_bin=tmp_path / "qd-metal-score",
        ojas_cuda_bin=tmp_path / "ojas-cuda-score",
        torch_version_fn=lambda: PINNED_CUDA_TORCH_VERSION,
        verify_fast_path_fn=lambda **_: Ran(passed=True, value=24, detail="ok"),
        subprocess_run=_fake_subprocess_run,
        noise_floor_samples=5,
    )
    assert rc_live == 0
    assert rep_live["synthetic"] is False
    assert Ledger(live_ledger).rows()[0].recipe["synthetic"] is False
    assert rep_live["ledger_written"] is True
    assert rep_live["run_kind"] == "throughput"
    assert len(seen_cmds) == 2
    for cmd in seen_cmds:
        assert "--prompts" in cmd
        assert "--warmup" in cmd
        assert "--reps" in cmd
        assert "--snapshot" in cmd
    for b in ("qd-metal", "ojas-cuda"):
        assert rep_live["backends"][b]["timing_source"] == "live"
        assert rep_live["backends"][b]["latency_ms"]["total_ms"]["n"] == 3
        # Three seeds are requested by default, but one process made one measurement.
        assert rep_live["backends"][b]["seed_spread_ms"]["n_seeds"] == 1
    Ledger(live_ledger).verify_chain()


def test_live_pytorch_cuda_adapter_enforces_preflight_logits_to_keep_and_sync(tmp_path: Path):
    runner = _load_tool("cross_backend_bench")
    prompts = _make_prompt_suite(tmp_path)

    class _FakeTensor:
        def __init__(self, data: list[float]) -> None:
            self._data = data

        def float(self) -> _FakeTensor:
            return self

        def tolist(self) -> list[float]:
            return list(self._data)

    class _FakeLogits:
        def __init__(self, row_map: dict[int, float]) -> None:
            self._row_map = row_map

        def __getitem__(self, idx: tuple[object, object, _FakeTensor]) -> _FakeTensor:
            _, _, lids = idx
            return _FakeTensor([self._row_map[int(i)] for i in lids.tolist()])

    class _FakeOut:
        def __init__(self, row_map: dict[int, float]) -> None:
            self.logits = _FakeLogits(row_map)

    forward_calls: list[dict[str, object]] = []
    from_pretrained_calls: list[dict[str, object]] = []
    sync_count = 0

    class _FakeModel:
        def eval(self) -> _FakeModel:
            return self

        def __call__(self, *, input_ids: _FakeTensor, logits_to_keep: int) -> _FakeOut:
            forward_calls.append(
                {"input_ids": input_ids.tolist(), "logits_to_keep": logits_to_keep}
            )
            seq = input_ids.tolist()[0]
            # Deterministic logits keyed by last token id so pass0 and pass1 agree under perm.
            last_tok = seq[-1]
            if last_tok == 30:
                return _FakeOut({100: 3.0, 101: 0.2, 102: 0.1, 103: -2.0})
            if last_tok == 31 and seq[0] == 10:
                return _FakeOut({100: 0.2, 101: 3.0, 102: 0.1, 103: -2.0})
            if last_tok == 31 and seq[0] == 11:
                return _FakeOut({100: 0.1, 101: 2.8, 102: 0.0, 103: -1.8})
            return _FakeOut({100: 2.8, 101: 0.1, 102: 0.0, 103: -1.8})

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def synchronize() -> None:
            nonlocal sync_count
            sync_count += 1

    class _FakeTorch:
        bfloat16 = "bf16"
        float32 = "fp32"
        float16 = "fp16"
        cuda = _FakeCuda()

        @staticmethod
        def no_grad() -> _NoGrad:
            return _NoGrad()

        @staticmethod
        def as_tensor(data: object, device: str = "cpu") -> _FakeTensor:
            assert device == "cuda"
            return _FakeTensor(data)  # type: ignore[arg-type]

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(source: object, *, dtype: object, device_map: str) -> _FakeModel:
            from_pretrained_calls.append(
                {"source": source, "dtype": dtype, "device_map": device_map}
            )
            return _FakeModel()

    class _FakeTransformers:
        AutoModelForImageTextToText = _FakeAutoModel

    # 1. Failing preflight must prevent any model load or GPU call.
    refused_ledger = tmp_path / "pt-refused.jsonl"
    rc_bad, rep_bad = runner.run_benchmark(
        prompts=prompts,
        backends=["pytorch-cuda"],
        leg_files={},
        reference_name="pytorch-cuda",
        reference_file=None,
        ledger_path=refused_ledger,
        report_out=None,
        header_path=None,
        model_path=tmp_path / "hf-ckpt",
        weight_digest="w-pt",
        tokenizer_hash="t0",
        backbone_commit="c0",
        warmup=1,
        reps=2,
        torch_version_fn=lambda: "2.14.1+cu130",
        verify_fast_path_fn=lambda **_: Ran(passed=True, value=24, detail="ok"),
        torch_module=_FakeTorch,
        transformers_module=_FakeTransformers,
        noise_floor_samples=5,
    )
    assert rc_bad == 2
    assert rep_bad["ledger_written"] is False
    assert len(from_pretrained_calls) == 0

    # Without a local snapshot the run is refused; it must not fall back to downloading model_id.
    rc_nomodel, rep_nomodel = runner.run_benchmark(
        prompts=prompts,
        backends=["pytorch-cuda"],
        leg_files={},
        reference_name="pytorch-cuda",
        reference_file=None,
        ledger_path=refused_ledger,
        report_out=None,
        header_path=None,
        model_path=None,
        weight_digest="w-pt",
        tokenizer_hash="t0",
        backbone_commit="c0",
        torch_version_fn=lambda: PINNED_CUDA_TORCH_VERSION,
        verify_fast_path_fn=lambda **_: Ran(passed=True, value=24, detail="ok"),
        torch_module=_FakeTorch,
        transformers_module=_FakeTransformers,
        noise_floor_samples=5,
    )
    assert rc_nomodel == 2
    assert "--model" in rep_nomodel["error"]
    assert not refused_ledger.exists()
    assert len(from_pretrained_calls) == 0
    with pytest.raises(ValueError, match="--model"):
        runner._score_live_pytorch_cuda(None, prompts)

    # 2. Passing preflight executes live pytorch-cuda with logits_to_keep=1 and synchronize().
    ok_ledger = tmp_path / "pt-live.jsonl"
    rc_ok, rep_ok = runner.run_benchmark(
        prompts=prompts,
        backends=["pytorch-cuda"],
        leg_files={},
        reference_name="pytorch-cuda",
        reference_file=None,
        ledger_path=ok_ledger,
        report_out=None,
        header_path=None,
        model_path=tmp_path / "hf-ckpt",
        weight_digest="w-pt",
        tokenizer_hash="t0",
        backbone_commit="c0",
        warmup=1,
        reps=2,
        torch_version_fn=lambda: PINNED_CUDA_TORCH_VERSION,
        verify_fast_path_fn=lambda **_: Ran(passed=True, value=24, detail="ok"),
        torch_module=_FakeTorch,
        transformers_module=_FakeTransformers,
        noise_floor_samples=5,
    )
    assert rc_ok == 0
    assert rep_ok["ledger_written"] is True
    assert rep_ok["run_kind"] == "throughput"
    assert len(from_pretrained_calls) == 1
    assert from_pretrained_calls[0]["device_map"] == "cuda"
    assert all(c["logits_to_keep"] == 1 for c in forward_calls)
    # 1 warmup * 2 passes + 2 reps * 2 prompts * 2 passes = 10 forward calls, 2 syncs each = 20.
    assert len(forward_calls) == 10
    assert sync_count == 20
    assert rep_ok["backends"]["pytorch-cuda"]["timing_source"] == "live"
    assert rep_ok["backends"]["pytorch-cuda"]["latency_ms"]["total_ms"]["n"] == 2
    assert rep_ok["backends"]["pytorch-cuda"]["seed_spread_ms"]["n_seeds"] == 1
    Ledger(ok_ledger).verify_chain()


def test_unavailable_qd_metal_is_skipped_by_the_default_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """No Metal host and no --qd-metal-bin: qd-metal is NotRun and the cpu leg still runs."""
    runner = _load_tool("cross_backend_bench")
    prompts = _make_prompt_suite(tmp_path)
    monkeypatch.setattr(
        runner,
        "probe_backend_hardware",
        lambda b: (b == "cpu", "host CPU available" if b == "cpu" else "no metal on host"),
    )
    ledger_path = tmp_path / "skipped-metal.jsonl"
    rc, rep = runner.run_benchmark(
        prompts=prompts,
        backends=["cpu", "qd-metal"],
        leg_files={},
        reference_name="cpu",
        reference_file=None,
        ledger_path=ledger_path,
        report_out=None,
        header_path=None,
        model_path=None,
        weight_digest="w0",
        tokenizer_hash="t0",
        backbone_commit="c0",
        warmup=0,
        reps=2,
        noise_floor_samples=5,
    )
    assert rc == 0
    assert rep["backends"]["cpu"]["status"] == "ran"
    assert rep["backends"]["qd-metal"] == {
        "status": "skipped",
        "available": False,
        "reason": "no metal on host",
    }
    rows = Ledger(ledger_path).rows()
    assert isinstance(rows[0].metrics["backend.qd-metal.hardware_probe"], NotRun)


def test_cuda_leg_preflight_enforcement_refuses_missing_or_invalid(tmp_path: Path):
    runner = _load_tool("cross_backend_bench")
    prompts = [
        {
            "row_id": "p1",
            "prompt_ids": [10, 20, 30],
            "letter_ids": [100, 101, 102, 103],
        }
    ]
    base_leg = {
        "weight_digest": "sha256-cuda",
        "items": [{"row_id": "p1", "letter_logits": [3.0, 0.2, 0.1, -2.0]}],
        "stage_samples_ms": {
            "total_ms": [9.0, 9.1, 9.2],
            "prefill_ms": [6.5, 6.6, 6.7],
            "decode_ms": [2.0, 2.0, 2.0],
            "digest_ms": [0.5, 0.5, 0.5],
        },
    }

    cases = [
        ("ojas-cuda", "missing_preflight", None),
        (
            "pytorch-cuda",
            "gdn_not_run",
            {
                "preflight.torch_pin": {
                    "state": "ran",
                    "passed": True,
                    "value": PINNED_CUDA_TORCH_VERSION,
                },
                "preflight.gdn_fast_path": {
                    "state": "not_run",
                    "reason": "fla not installed",
                },
            },
        ),
        (
            "ojas-cuda",
            "wrong_torch_pin",
            {
                "preflight.torch_pin": {
                    "state": "ran",
                    "passed": True,
                    "value": "2.14.1+cu130",
                },
                "preflight.gdn_fast_path": {
                    "state": "ran",
                    "passed": True,
                    "value": 24,
                },
            },
        ),
        (
            "pytorch-cuda",
            "torch_pin_failed",
            {
                "preflight.torch_pin": {
                    "state": "ran",
                    "passed": False,
                    "value": PINNED_CUDA_TORCH_VERSION,
                    "detail": "mismatch",
                },
                "preflight.gdn_fast_path": {
                    "state": "ran",
                    "passed": True,
                    "value": 24,
                },
            },
        ),
    ]

    for backend, label, preflight in cases:
        leg = dict(base_leg, backend=backend)
        if preflight is not None:
            leg["preflight"] = preflight
        leg_path = tmp_path / f"{backend}_{label}.json"
        leg_path.write_text(json.dumps(leg), encoding="utf-8")
        ledger_path = tmp_path / f"ledger_{backend}_{label}.jsonl"

        rc, rep = runner.run_benchmark(
            prompts=prompts,
            backends=[backend],
            leg_files={backend: leg_path},
            reference_name=backend,
            reference_file=None,
            ledger_path=ledger_path,
            report_out=None,
            header_path=None,
            model_path=None,
            weight_digest="w0",
            tokenizer_hash="t0",
            backbone_commit="c0",
            noise_floor_samples=5,
        )
        assert rc == 2, f"expected exit 2 for {backend}/{label}, got {rc}: {rep}"
        assert rep["status"] == "preflight_refused"
        assert rep["ledger_written"] is False
        assert not ledger_path.exists()
