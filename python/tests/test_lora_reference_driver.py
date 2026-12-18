"""The LoRA reference arm's driver, ``tools/lora_reference_run.py`` (tiny model, CPU, no download).

The pre-registration's bound (d') compares the ojas leg with this arm step by step, so what is
pinned here is what that comparison leans on: the loss log has one line per step, the checkpoint is
the ``lora-merged`` layout ``tools/ckpt_average.py`` reads, the same seed gives the same bits, the
base never moves, held-out paths and unregistered device/dtype pairs are refused before anything is
read, and every row is quick.

Torch-gated. Run with the ml venv::

    PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python /Users/bharath/.venvs/ml/bin/python \\
        --with pytest --with hypothesis python -m pytest \\
        python/tests/test_lora_reference_driver.py -o addopts= -q
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="torch is an optional 'mac' extra, not in .venv")
pytest.importorskip("transformers", reason="transformers is an optional 'mac' extra")
pytest.importorskip("safetensors", reason="safetensors is an optional 'mac' extra")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))

import ckpt_average  # noqa: E402
import lora_reference_run as drv  # noqa: E402
import test_backbone as tb  # noqa: E402
import test_real_ft_rungd_flags as rg  # noqa: E402
from test_real_ft_family_metrics import _tokenizer_json  # noqa: E402

from qd_data.config import DataConfig  # noqa: E402
from qd_data.errors import HeldOutViolation  # noqa: E402
from qd_train import lora  # noqa: E402
from qd_train.artifacts import ShardContractViolation  # noqa: E402
from qd_train.ledger import Ledger  # noqa: E402
from qd_train.pool_rule import this_host  # noqa: E402
from qd_train.run_control import Checkpoint  # noqa: E402

STEPS = 3


@dataclasses.dataclass(frozen=True)
class Env:
    out: Path
    snapshot: Path
    tokenizer: Path


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Env:
    out = tmp_path_factory.mktemp("lora-driver-corpus")
    rg._write_corpus(out, 48)
    snapshot = out / "tiny-snapshot-h64"
    tb._write_tiny_snapshot(snapshot, vocab=rg.TINY_VOCAB, hidden=rg.TINY_HIDDEN)
    return Env(out=out, snapshot=snapshot, tokenizer=_tokenizer_json(out / "tokenizer.json"))


@pytest.fixture(autouse=True)
def tiny_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """``spec_from_checkpoint``'s measured spec describes the 2B; the tiny tower is loaded with its
    own, the one replacement ``test_real_ft_scoring_step`` makes. Nothing else is patched."""
    real = drv.load_text_tower
    spec = tb._tiny_spec(rg.TINY_VOCAB, rg.TINY_HIDDEN)
    monkeypatch.setattr(drv, "load_text_tower", lambda *a, **k: real(*a, **{**k, "spec": spec}))
    monkeypatch.setattr(drv, "spec_from_checkpoint", lambda _path: spec)


def _cfg(env: Env, work: Path, **over) -> drv.LoraRunConfig:
    base = dict(
        out=env.out, backbone=env.snapshot, tokenizer_json=env.tokenizer,
        span_head_init=rg.H64_FILE, span_head_init_manifest=rg.H64_MANIFEST,
        manifest=env.out / "data" / "pool" / "train.json",
        ledger=work / "ledger.jsonl", loss_log=work / "loss.jsonl",
        checkpoint=work / "ckpt" / "lora.json", seed=0, device="cpu", dtype="fp32",
        max_steps=STEPS, wall_clock_cap_s=600.0, expect_rev=rg.REV,
    )
    base.update(over)
    return drv.LoraRunConfig(**base)


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _weights(path: Path, *subtrees: str):
    weights, _ = Checkpoint.read_weights(path, subtrees=subtrees)
    return weights


def _tensor(ref) -> torch.Tensor:
    return torch.frombuffer(bytearray(ref.data), dtype=getattr(torch, ref.dtype)).reshape(ref.shape)


# 1 -------------------------------------------------------------------------------------------


def test_a_tiny_run_writes_one_loss_line_per_step_and_one_ledger_row(env, tmp_path):
    result = drv.run(_cfg(env, tmp_path))
    log = _lines(tmp_path / "loss.jsonl")
    assert result.optimizer_steps == STEPS and result.termination == "steps_exhausted"
    assert [line["step"] for line in log] == list(range(STEPS))
    schedule = lora.lora_schedule(STEPS)
    for i, line in enumerate(log):
        assert set(line) == {
            "step", "lr", "loss_total", "loss_choice_17way", "loss_span", "loss_vocab_ce",
            "grad_norm", "batch_index",
        }
        assert line["lr"] == schedule.lr_at(i)
        assert line["grad_norm"] > 0.0 and line["loss_total"] > 0.0
    assert any(line["loss_vocab_ce"] is not None for line in log)
    assert not (tmp_path / "loss.jsonl.partial").exists()
    (row,) = Ledger(tmp_path / "ledger.jsonl").rows()
    assert row.row_id == result.row_id and row.status == "completed"
    assert row.recipe["optimizer_recipe"] == "lora" and row.run_kind == "ft"
    assert row.metrics["train.optimizer_steps"].value == STEPS


def test_the_row_carries_the_seven_digests(env, tmp_path):
    result = drv.run(_cfg(env, tmp_path))
    (row,) = Ledger(tmp_path / "ledger.jsonl").rows()
    cfg = _cfg(env, tmp_path)
    dig = result.digests
    assert dig["span_head_init_content_digest"] == rg.H64_DIGEST
    assert dig["d17_init_digest"] == lora.d17_init_digest(rg.TINY_HIDDEN)
    stored = lora.stored_dtypes(cfg.backbone)
    assert dig["dtype_map_sha256"] == stored.dtype_map_sha256
    assert dig["base_safetensors_sha256"] == stored.safetensors_sha256
    for metric, key in (
        # The Rust names (Fable's ruling 2026-10-21: qd_train::ledger::lora_ft_row's set).
        ("train.span_head_init_digest", "span_head_init_content_digest"),
        ("lora.d17_init_digest", "d17_init_digest"),
        ("lora.a_init_digest", "lora_a_digest"),
        ("init.base_snapshot", "base_snapshot"),
        ("lora.base_safetensors_sha256", "base_safetensors_sha256"),
        ("lora.dtype_map_sha256", "dtype_map_sha256"),
        ("corpus.plan_seed", "plan_seed"),
        ("corpus.train_shard_hash", "train_shard_hash"),
    ):
        assert row.metrics[metric].value == dig[key], metric
    # No init.* spelling of the five digests survives: one name set, the Rust one.
    old = {"init.span_head_digest", "init.d17_digest", "init.lora_a_digest",
           "init.base_safetensors_sha256", "init.dtype_map_sha256"}
    assert not old & set(row.metrics)
    assert isinstance(row.metrics["corpus.plan_seed"].value, int)
    assert row.metrics["lora.param_groups"].value.startswith("lora x")
    # The row records the train manifest file's sha256, and the driver's own gate accepts it.
    manifest = cfg.manifest
    assert row.train_manifest_sha256 == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert dig["train_manifest_sha256"] == row.train_manifest_sha256
    row.check_optimizer_label()


def test_a_manifest_that_changes_while_it_is_read_is_refused(tmp_path):
    manifest = tmp_path / "train.json"
    manifest.write_bytes(b"one")

    def read():
        manifest.write_bytes(b"two")
        return "read"

    with pytest.raises(drv.LoraDriverRefusal, match="changed between the hash and the read"):
        drv.read_with_manifest_sha256(manifest, read)
    manifest.write_bytes(b"one")
    value, digest = drv.read_with_manifest_sha256(manifest, lambda: "read")
    assert value == "read" and digest == hashlib.sha256(b"one").hexdigest()
    with pytest.raises(drv.LoraDriverRefusal, match="cannot hash the train manifest"):
        drv.read_with_manifest_sha256(tmp_path / "absent.json", lambda: "read")


def test_the_a_digest_moves_with_the_seed(env, tmp_path):
    a0 = drv.run(_cfg(env, tmp_path / "a", seed=0)).digests["lora_a_digest"]
    a1 = drv.run(_cfg(env, tmp_path / "b", seed=1)).digests["lora_a_digest"]
    assert a0 != a1


# 2 -------------------------------------------------------------------------------------------


def test_the_checkpoint_round_trips_through_ckpt_averages_lora_merged_reader(env, tmp_path):
    runs = [
        drv.run(_cfg(env, tmp_path / f"s{s}", seed=s, ledger=tmp_path / "ledger.jsonl"))
        for s in (0, 1)
    ]
    paths = [r.checkpoint for r in runs]
    out = tmp_path / "avg" / "m.safetensors"
    # Two inputs need the span-head proof ckpt_average now demands: take seed 0's head, with the
    # two ft rows read from the ledger.
    assert ckpt_average.main([
        *map(str, paths), "--out", str(out), "--from", "lora-merged", "--span-head-seed", "0",
        "--ft-ledger", str(tmp_path / "ledger.jsonl"), "--ft-row-ids", *(r.row_id for r in runs),
    ]) == 0
    from safetensors.torch import load_file

    averaged = load_file(str(out))
    manifest = json.loads(ckpt_average.manifest_path(out).read_text(encoding="utf-8"))
    assert manifest["from"] == "lora-merged"
    assert manifest["lora"]["r"] == lora.LORA_RANK and manifest["lora"]["d17"] is True
    assert manifest["lora"]["adapted_modules"] > 0

    states = [_weights(p, "tower", "lora_A", "lora_B", "d17", "span_head") for p in paths]
    scaling = lora.LORA_ALPHA / lora.LORA_RANK
    modules = sorted(states[0]["lora_A"])
    for module in modules:
        merged = []
        for st in states:
            w = _tensor(st["tower"][f"{module}.weight"]).to(torch.float32)
            a, b = _tensor(st["lora_A"][module]), _tensor(st["lora_B"][module])
            assert a.dtype == b.dtype == torch.float32
            merged.append(w + scaling * (b @ a))  # W + (alpha/r) B A
        want = torch.stack([m.to(torch.float64) for m in merged]).mean(0).to(torch.float32)
        assert torch.equal(averaged[f"tower.{module}.weight"], want), module
    assert "d17.delta" in averaged and averaged["d17.delta"].shape[0] == lora.D17_ROWS
    # B moved (the adapters trained), so the merge is not the base.
    assert any(float(_tensor(states[0]["lora_B"][m]).abs().max()) > 0 for m in modules)


def test_the_checkpoint_tower_is_the_dense_base_under_the_dense_names(env, tmp_path):
    result = drv.run(_cfg(env, tmp_path))
    tower = _weights(result.checkpoint, "tower")["tower"]
    assert not [k for k in tower if ".base." in k or "lora_" in k]
    assert "layers.0.mlp.gate_proj.weight" in tower


# 3 -------------------------------------------------------------------------------------------


def _forbid(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("a held-out run reached the shard reader or the tower")

    monkeypatch.setattr(drv, "ShardReader", boom)
    monkeypatch.setattr(drv, "load_text_tower", boom)


@pytest.mark.parametrize(
    "where",
    [REPO / "data" / "heldout" / "corpus", Path("/x/heldout/corpus"), Path("/x/held_out/c")],
)
def test_a_held_out_path_is_refused_before_any_tensor_is_read(env, tmp_path, monkeypatch, where):
    _forbid(monkeypatch)
    with pytest.raises(HeldOutViolation):
        drv.run(_cfg(env, tmp_path, out=where))


def test_a_held_out_ledger_or_checkpoint_path_is_refused_too(env, tmp_path, monkeypatch):
    _forbid(monkeypatch)
    with pytest.raises(HeldOutViolation):
        drv.run(_cfg(env, tmp_path, checkpoint=REPO / "data" / "heldout" / "lora.json"))
    with pytest.raises(HeldOutViolation):
        drv.run(_cfg(env, tmp_path, backbone=Path("/tmp/heldout/snapshot")))


# 4 -------------------------------------------------------------------------------------------


# ("cuda", "bf16") was in this list until the owner admitted the CUDA leg (2026-11-18, the box
# campaign path). It is now refused by the pre-registration rule below unless the run binds to a
# box registration; every other CUDA dtype is still refused here.
@pytest.mark.parametrize(
    ("device", "dtype"),
    [("cpu", "bf16"), ("mps", "fp32"), ("cuda", "fp32"), ("cuda", "fp16"), ("cpu", "fp16")],
)
def test_a_bad_device_dtype_pair_is_refused_before_anything_is_read(
    env, tmp_path, monkeypatch, device, dtype
):
    _forbid(monkeypatch)
    with pytest.raises(drv.LoraDriverRefusal, match="not one of"):
        drv.run(_cfg(env, tmp_path, device=device, dtype=dtype))
    assert not (tmp_path / "ledger.jsonl").exists()


def test_cuda_under_the_mac_only_default_registration_is_refused_before_anything_is_read(
    env, tmp_path, monkeypatch
):
    _forbid(monkeypatch)
    with pytest.raises(drv.LoraDriverRefusal, match="Mac rows only"):
        drv.run(_cfg(env, tmp_path, device="cuda", dtype="bf16"))
    assert not (tmp_path / "ledger.jsonl").exists()


@pytest.mark.parametrize(("device", "dtype"), drv.DEVICE_DTYPES)
@pytest.mark.parametrize("name", ["lora-2b-box.draft.json", "next-box-2026-11-18.DRAFT.json"])
def test_no_device_binds_to_a_draft_registration(env, tmp_path, monkeypatch, device, dtype, name):
    _forbid(monkeypatch)
    with pytest.raises(drv.LoraDriverRefusal, match="is a draft"):
        drv.run(_cfg(env, tmp_path, device=device, dtype=dtype, prereg=tmp_path / name))
    assert not (tmp_path / "ledger.jsonl").exists()


def test_cuda_under_a_named_registration_passes_the_entry_checks(env, tmp_path):
    parity = REPO / "AUDIT" / "ojas-train-readiness-2026-11-09" / "parity-preregistered-v2.json"
    cfg = _cfg(env, tmp_path, device="cuda", dtype="bf16", prereg=parity)
    drv.check_device_dtype(cfg.device, cfg.dtype)
    drv.check_prereg_admits_device(cfg)


def test_a_cuda_row_is_still_quick_but_not_for_its_device(env, tmp_path):
    parity = REPO / "AUDIT" / "ojas-train-readiness-2026-11-09" / "parity-preregistered-v2.json"
    cuda = drv.quick_reasons(
        _cfg(env, tmp_path, device="cuda", dtype="bf16", prereg=parity), plan_batches=STEPS
    )
    assert any("one seed" in r for r in cuda)
    assert any("never a promotion run" in r for r in cuda)
    assert any("not a LoRA-2B registered row" in r for r in cuda)
    assert not any("not a campaign device" in r for r in cuda)
    for device, dtype in (("cpu", "fp32"), ("mps", "bf16")):
        reasons = drv.quick_reasons(_cfg(env, tmp_path, device=device, dtype=dtype), STEPS)
        assert any("not a campaign device" in r for r in reasons), device


_FLA = "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule"
_REF = "transformers.models.qwen3_5.modeling_qwen3_5.torch_chunk_gated_delta_rule"


def test_cuda_on_the_torch_reference_gdn_kernel_is_refused_and_cpu_mps_record_it():
    with pytest.raises(drv.LoraDriverRefusal, match="torch reference on cuda"):
        drv.check_linear_attention_kernels("cuda", {"chunk_gated_delta_rule": _REF})
    assert drv.check_linear_attention_kernels("cuda", {"chunk_gated_delta_rule": _FLA}) == {
        "chunk_gated_delta_rule": _FLA
    }
    for device in ("cpu", "mps"):
        assert drv.check_linear_attention_kernels(device, {"chunk_gated_delta_rule": _REF}) == {
            "chunk_gated_delta_rule": _REF
        }


def test_the_row_records_the_linear_attention_kernels_the_tower_bound(env, tmp_path):
    drv.run(_cfg(env, tmp_path))
    (row,) = Ledger(tmp_path / "ledger.jsonl").rows()
    metric = row.metrics["train.linear_attention_kernels"]
    assert metric.passed is True
    kernels = json.loads(metric.value)
    assert "chunk_gated_delta_rule" in kernels, kernels
    assert all(isinstance(v, str) and v for v in kernels.values()), kernels


# 5 -------------------------------------------------------------------------------------------


def test_two_runs_at_one_seed_are_bit_identical_on_cpu(env, tmp_path):
    one = drv.run(_cfg(env, tmp_path / "one", seed=2))
    two = drv.run(_cfg(env, tmp_path / "two", seed=2))
    log_one = (tmp_path / "one" / "loss.jsonl").read_bytes()
    assert log_one == (tmp_path / "two" / "loss.jsonl").read_bytes()
    assert one.digests == two.digests
    keys = ("tower", "lora_A", "lora_B", "d17", "span_head")
    a, b = _weights(one.checkpoint, *keys), _weights(two.checkpoint, *keys)
    for tree in keys:
        assert {k: v.digest() for k, v in a[tree].items()} == {
            k: v.digest() for k, v in b[tree].items()
        }, tree
    other = drv.run(_cfg(env, tmp_path / "three", seed=3))
    assert (tmp_path / "three" / "loss.jsonl").read_bytes() != log_one
    assert other.digests["lora_a_digest"] != one.digests["lora_a_digest"]


# 6 -------------------------------------------------------------------------------------------


def test_the_base_is_bit_identical_after_training(env, tmp_path):
    from safetensors import safe_open

    result = drv.run(_cfg(env, tmp_path))
    tower = _weights(result.checkpoint, "tower")["tower"]
    checked = 0
    with safe_open(str(env.snapshot / "model.safetensors"), framework="pt") as handle:
        for name in handle.keys():  # noqa: SIM118 - safe_open's handle is not a mapping
            short = name.removeprefix("model.language_model.")
            if short == "embed_tokens.weight":
                continue  # sliced to the shard set's vocabulary; its rows are checked by remap
            assert short in tower, short
            assert torch.equal(_tensor(tower[short]), handle.get_tensor(name)), short
            checked += 1
    assert checked > 20


# 7 -------------------------------------------------------------------------------------------


def test_every_row_is_quick_and_cannot_promote(env, tmp_path):
    drv.run(_cfg(env, tmp_path))
    ledger = Ledger(tmp_path / "ledger.jsonl")
    rows = ledger.rows()
    assert rows
    for row in rows:
        assert row.quick is True and row.quick_reason
        assert "one seed" in row.quick_reason and "never a promotion run" in row.quick_reason
        verdict = ledger.promotion_verdict(row.protocol.hash_without_seed())
        assert verdict.promoted is False
        assert any("quick" in reason for reason in verdict.reasons)


# bounded, fail closed -------------------------------------------------------------------------


def test_a_run_the_cap_stops_writes_its_row_and_nothing_that_looks_finished(env, tmp_path):
    with pytest.raises(drv.RunIncomplete, match="wall_clock_cap"):
        drv.run(_cfg(env, tmp_path, wall_clock_cap_s=1e-9))
    assert not (tmp_path / "ckpt" / "lora.json").exists()
    assert not (tmp_path / "loss.jsonl").exists()
    (row,) = Ledger(tmp_path / "ledger.jsonl").rows()
    assert row.quick and row.metrics["train.termination"].value == "wall_clock_cap"


def test_bounds_and_existing_outputs_are_refused(env, tmp_path):
    for over, match in (
        ({"max_steps": 0}, "at least 1"),
        ({"max_steps": 10_000}, "past the epoch"),
        ({"wall_clock_cap_s": 0.0}, "wall-clock-cap"),
        ({"wall_clock_cap_s": 1e12}, "wall-clock-cap"),
        ({"seed": -1}, "seed"),
    ):
        with pytest.raises(drv.LoraDriverRefusal, match=match):
            drv.run(_cfg(env, tmp_path, **over))
    drv.run(_cfg(env, tmp_path))
    with pytest.raises(drv.LoraDriverRefusal, match="already exists"):
        drv.run(_cfg(env, tmp_path))


def test_a_wrong_pinned_base_sha_is_refused_before_the_tower_loads(env, tmp_path, monkeypatch):
    monkeypatch.setattr(drv, "load_text_tower", lambda *a, **k: pytest.fail("loaded"))
    with pytest.raises(drv.LoraDriverRefusal, match="safetensors sha256"):
        drv.run(_cfg(env, tmp_path, expect_base_sha256="0" * 64))


# the MPS bf16 leg, on the tiny model (skipped where MPS is absent) ---


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device on this host")
def test_the_mps_bf16_leg_runs_with_a_bf16_base_f32_stored_tensors_and_f32_adapters(env, tmp_path):
    from safetensors.torch import load_file, save_file

    snap = tmp_path / "snap-bf16"
    snap.mkdir()
    for f in env.snapshot.iterdir():
        if f.name != "model.safetensors":
            (snap / f.name).write_bytes(f.read_bytes())
    stored = load_file(str(env.snapshot / "model.safetensors"))
    keep = ("linear_attn.A_log", "linear_attn.norm.weight")
    save_file(
        {k: (v if k.endswith(keep) else v.to(torch.bfloat16)).contiguous()
         for k, v in stored.items()},
        str(snap / "model.safetensors"),
    )
    result = drv.run(_cfg(env, tmp_path, backbone=snap, device="mps", dtype="bf16"))
    assert result.optimizer_steps == STEPS
    assert all(line["loss_total"] == line["loss_total"] for line in _lines(tmp_path / "loss.jsonl"))
    states = _weights(result.checkpoint, "tower", "lora_A", "lora_B")
    tower = states["tower"]
    assert tower["layers.0.mlp.gate_proj.weight"].dtype == "bfloat16"
    a_log = next(k for k in tower if k.endswith("linear_attn.A_log"))
    assert tower[a_log].dtype == "float32"
    assert {r.dtype for r in states["lora_A"].values()} == {"float32"}


# v6 data rules and the pre-registration binding (card ft-3b8126cd, lane W2-2) ---------------------
#
# Both are checked by validate_inputs, the one pre-read entry point. The binding calls
# qd-prereg-bind as a subprocess; no tiny fixture matches the real pre-registration's shard
# hash, so every test below reaches the same call with a fake binary named by
# QD_PREREG_BIND_BIN (or LoraRunConfig.prereg_bind_bin), never a skip flag.


def _fake_bind(where: Path, *, code: int, result: str | None, sleep_s: float = 0.0) -> Path:
    """A stand-in qd-prereg-bind: logs its argv, optionally sleeps, prints a RESULT line."""
    where.mkdir(parents=True, exist_ok=True)
    script = where / "qd-prereg-bind"
    tail = f"echo 'RESULT: {result}'\n" if result is not None else ""
    script.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$@" > "{where / "argv.txt"}"\n'
        + (f"sleep {sleep_s}\n" if sleep_s else "")
        + "echo 'one line of report'\n"
        + tail
        + f"exit {code}\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


@pytest.fixture(autouse=True)
def passing_prereg_bind(tmp_path_factory, monkeypatch) -> Path:
    """Every test but the binding's own runs against a binary that passes."""
    script = _fake_bind(tmp_path_factory.mktemp("bind-pass"), code=0, result="PASS")
    monkeypatch.setenv("QD_PREREG_BIND_BIN", str(script))
    return script


def _nothing_opened(monkeypatch) -> None:
    _forbid(monkeypatch)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("a tensor file was read"))


def test_a_v5_rule_config_is_refused_before_any_tensor_is_read(env, tmp_path, monkeypatch):
    """Q15: on the tree before this change the driver ran under any DataConfig it was handed."""
    _nothing_opened(monkeypatch)
    monkeypatch.setattr(drv, "DataConfig", lambda: DataConfig.legacy_v5())
    with pytest.raises(drv.LegacyDataRulesRefusal, match="v5"):
        drv.run(_cfg(env, tmp_path))
    assert not (tmp_path / "ledger.jsonl").exists()


def test_a_v6_config_passes_validation_and_is_returned_as_v6(env, tmp_path):
    config = drv.validate_inputs(_cfg(env, tmp_path))
    assert config == drv.data_rules(DataConfig(), v6=True)
    assert config.benchmark_eval_splits_are_targets is True


@pytest.mark.parametrize(
    ("code", "result", "needle"),
    [
        (1, "FAILED", "FAILED"),
        (3, "NOT_RUN", "NOT_RUN"),
        (2, None, "usage"),
        (0, None, "RESULT"),
        (0, "FAILED", "RESULT"),
        (0, "NOT_RUN", "RESULT"),
        (7, "PASS", "exit"),
    ],
    ids=["failed", "not-run", "bad-usage", "exit0-no-result", "exit0-says-failed",
         "exit0-says-not-run", "odd-exit-with-pass-line"],
)
def test_a_prereg_bind_that_does_not_pass_refuses_before_any_tensor_is_read(
    env, tmp_path, monkeypatch, code, result, needle
):
    _nothing_opened(monkeypatch)
    bind = _fake_bind(tmp_path / "bind", code=code, result=result)
    monkeypatch.setenv("QD_PREREG_BIND_BIN", str(bind))
    with pytest.raises(drv.PreregBindRefusal, match=needle):
        drv.run(_cfg(env, tmp_path))
    assert not (tmp_path / "ledger.jsonl").exists()


def test_a_prereg_bind_that_passes_is_called_with_the_prereg_and_the_train_shard_set(
    env, tmp_path, monkeypatch
):
    bind = _fake_bind(tmp_path / "bind", code=0, result="PASS")
    monkeypatch.setenv("QD_PREREG_BIND_BIN", str(bind))
    drv.run(_cfg(env, tmp_path))
    argv = (tmp_path / "bind" / "argv.txt").read_text(encoding="utf-8").splitlines()
    assert argv[argv.index("--prereg") + 1] == str(REPO / "campaign" / "lora-2b-preregistered.json")
    assert argv[argv.index("--shard-dir") + 1] == str(env.out / "shards" / "train")
    assert argv[argv.index("--repo") + 1] == str(REPO)


def _manifest_copy(env: Env, work: Path, name: str, **fields) -> Path:
    """The fixture's train manifest with top-level ``fields`` replaced, written under ``work``."""
    raw = json.loads((env.out / "data" / "pool" / "train.json").read_text(encoding="utf-8"))
    raw.update(fields)
    path = work / name
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_a_not_run_snapshot_is_refused_at_the_manifest_door(env, tmp_path, monkeypatch):
    """The ojas leg's door (``open_training_manifest``) refuses a not_run snapshot; this leg's does
    too, so neither leg of a parity check opens what the other would refuse."""
    _nothing_opened(monkeypatch)
    bind = _fake_bind(tmp_path / "bind", code=0, result="PASS")
    monkeypatch.setenv("QD_PREREG_BIND_BIN", str(bind))
    not_run = _manifest_copy(
        env, tmp_path, "not-run.json",
        status={"state": "not_run", "reason": "the near-duplicate search hit its bound"},
    )
    with pytest.raises(HeldOutViolation, match="not_run"):
        drv.run(_cfg(env, tmp_path, manifest=not_run))
    assert not (tmp_path / "ledger.jsonl").exists()


def test_a_manifest_the_shards_were_not_built_from_is_refused(env, tmp_path):
    """A ran manifest of another snapshot is refused: the row's train_manifest_sha256 would
    describe a set this run did not read."""
    header = drv.ShardReader(
        env.out / "shards" / "train",
        manifest=env.out / "data" / "pool" / "train.json",
        config=DataConfig(),
        repo_root=env.out,
    ).header
    other = tmp_path / "other.json"
    other.write_text(
        (env.out / "data" / "pool" / "train.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(drv.LoraDriverRefusal, match="was not built from"):
        drv.check_shards_bound_to_manifest(
            dataclasses.replace(header, data_snapshot_hash="0" * 64),
            drv.open_training_data(
                other, config=DataConfig(), repo_root=env.out, run_target=this_host()
            ).manifest,
            where=other,
        )
    with pytest.raises(drv.LoraDriverRefusal, match="was not built from"):
        drv.check_shards_bound_to_manifest(
            dataclasses.replace(header, split="val"),
            drv.open_training_data(
                other, config=DataConfig(), repo_root=env.out, run_target=this_host()
            ).manifest,
            where=other,
        )
    drv.check_shards_bound_to_manifest(
        header,
        drv.open_training_data(
            other, config=DataConfig(), repo_root=env.out, run_target=this_host()
        ).manifest,
        where=other,
    )


_REQUIRED_ARGV = [
    "--out", "o", "--backbone", "b", "--tokenizer-json", "t", "--span-head-init", "s",
    "--span-head-init-manifest", "m", "--manifest", "j", "--ledger", "l", "--loss-log", "x",
    "--checkpoint", "c", "--seed", "0", "--device", "cpu", "--dtype", "fp32",
    "--max-steps", "1", "--wall-clock-cap-s", "1",
]


def test_the_default_prereg_is_still_the_lora_2b_registration():
    """--prereg is optional and its default is the file every run was bound to before it existed."""
    lora_2b = REPO / "campaign" / "lora-2b-preregistered.json"
    assert lora_2b == drv.PREREG_PATH
    assert drv.parse_args(_REQUIRED_ARGV).prereg == lora_2b
    assert drv.LoraRunConfig(**{
        f.name: None for f in dataclasses.fields(drv.LoraRunConfig)
        if f.default is dataclasses.MISSING
    }).prereg == lora_2b


def test_a_named_prereg_reaches_the_binder_the_recipe_and_the_quick_reason(
    env, tmp_path, monkeypatch
):
    bind = _fake_bind(tmp_path / "bind", code=0, result="PASS")
    monkeypatch.setenv("QD_PREREG_BIND_BIN", str(bind))
    parity = REPO / "AUDIT" / "ojas-train-readiness-2026-11-09" / "parity-preregistered.json"
    assert drv.parse_args([*_REQUIRED_ARGV, "--prereg", str(parity)]).prereg == parity
    drv.run(_cfg(env, tmp_path, prereg=parity))
    argv = (tmp_path / "bind" / "argv.txt").read_text(encoding="utf-8").splitlines()
    assert argv[argv.index("--prereg") + 1] == str(parity)
    row = _lines(tmp_path / "ledger.jsonl")[-1]
    label = "AUDIT/ojas-train-readiness-2026-11-09/parity-preregistered.json"
    assert row["recipe"]["preregistration"] == label
    assert f"bound to {label}, not campaign/lora-2b-preregistered.json" in row["quick_reason"]


def test_a_default_run_records_the_lora_2b_registration_and_no_parity_reason(
    env, tmp_path, monkeypatch
):
    bind = _fake_bind(tmp_path / "bind", code=0, result="PASS")
    monkeypatch.setenv("QD_PREREG_BIND_BIN", str(bind))
    drv.run(_cfg(env, tmp_path))
    row = _lines(tmp_path / "ledger.jsonl")[-1]
    assert row["recipe"]["preregistration"] == "campaign/lora-2b-preregistered.json"
    assert "bound to" not in row["quick_reason"]


def test_a_prereg_bind_that_hangs_is_refused_at_its_bound(env, tmp_path, monkeypatch):
    _nothing_opened(monkeypatch)
    bind = _fake_bind(tmp_path / "bind", code=0, result="PASS", sleep_s=30)
    monkeypatch.setenv("QD_PREREG_BIND_BIN", str(bind))
    monkeypatch.setattr(drv, "PREREG_BIND_TIMEOUT_S", 0.5)
    with pytest.raises(drv.PreregBindRefusal, match="timed out"):
        drv.run(_cfg(env, tmp_path))


def test_a_missing_prereg_bind_binary_is_not_run_and_refuses(env, tmp_path, monkeypatch):
    _nothing_opened(monkeypatch)
    monkeypatch.setenv("QD_PREREG_BIND_BIN", str(tmp_path / "no-such-binary"))
    with pytest.raises(drv.PreregBindRefusal, match="NOT_RUN"):
        drv.run(_cfg(env, tmp_path))
    monkeypatch.delenv("QD_PREREG_BIND_BIN")
    with pytest.raises(drv.PreregBindRefusal, match="QD_PREREG_BIND_BIN is unset"):
        drv.run(_cfg(env, tmp_path))


def test_the_prereg_bind_field_beats_the_environment(env, tmp_path, monkeypatch):
    _nothing_opened(monkeypatch)
    failing = _fake_bind(tmp_path / "bad", code=1, result="FAILED")
    with pytest.raises(drv.PreregBindRefusal, match="FAILED"):
        drv.run(_cfg(env, tmp_path, prereg_bind_bin=failing))


# -- --purpose parity (Fable's ruling 3) -------------------------------------------------------


def test_a_purpose_is_refused_with_the_campaign_prereg_and_must_be_known(env, tmp_path):
    with pytest.raises(drv.LoraDriverRefusal, match="never a LoRA-2B registered row"):
        drv.check_purpose(_cfg(env, tmp_path, purpose="parity"))
    parity = REPO / "AUDIT" / "ojas-train-readiness-2026-11-09" / "parity-preregistered.json"
    with pytest.raises(drv.LoraDriverRefusal, match="is not one of"):
        drv.check_purpose(_cfg(env, tmp_path, purpose="train", prereg=parity))
    drv.check_purpose(_cfg(env, tmp_path, purpose="parity", prereg=parity))
    drv.check_purpose(_cfg(env, tmp_path))
    assert drv.parse_args([*_REQUIRED_ARGV, "--purpose", "parity"]).purpose == "parity"
    assert drv.parse_args(_REQUIRED_ARGV).purpose is None
    with pytest.raises(SystemExit):
        drv.parse_args([*_REQUIRED_ARGV, "--purpose", "train"])


def test_a_parity_run_refuses_the_training_shard_set_before_any_tensor(
    env, tmp_path, monkeypatch
):
    bind = _fake_bind(tmp_path / "bind", code=0, result="PASS")
    monkeypatch.setenv("QD_PREREG_BIND_BIN", str(bind))
    parity = REPO / "AUDIT" / "ojas-train-readiness-2026-11-09" / "parity-preregistered.json"
    with pytest.raises(ShardContractViolation, match=r"training set \(no purpose\)"):
        drv.run(_cfg(env, tmp_path, purpose="parity", prereg=parity))
    assert not (tmp_path / "ledger.jsonl").exists(), "refused before any row"
