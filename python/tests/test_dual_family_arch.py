"""Tests for the dual-family architecture contract (qwen3_5_hybrid + qwen3_dense)
and fail-closed dense-only gate across Python modules and Makefile targets."""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from qd_data.config import DataConfig
from qd_train.arch import (
    DENSE_TEXT_PREFIX,
    LM_HEAD_KEY,
    MODEL_FAMILY_QWEN3_5_HYBRID,
    MODEL_FAMILY_QWEN3_DENSE,
    ArchitectureRefused,
    infer_model_family_from_id,
    validate_dense_config,
)
from qd_train.artifacts import (
    ShardContractViolation,
    ShardHeader,
    assert_shard_trainable,
)
from qd_train.memory import (
    ADAMW_BF16,
    ADAMW_MASTER,
    CheckpointRefused,
    ModelSpec,
    estimate_scoring,
    estimate_step,
    spec_from_checkpoint,
)

REPO = Path(__file__).resolve().parents[2]


def _write_safetensors_header(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Write a minimal valid safetensors file with zeroed bytes matching shapes/dtypes."""
    itemsize = {"BF16": 2, "F32": 4, "F16": 2}
    header: dict[str, object] = {}
    cursor = 0
    for name, (dtype, shape) in tensors.items():
        nbytes = int(np.prod(shape, dtype=np.int64)) * itemsize[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + nbytes]}
        cursor += nbytes
    raw = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        fh.write(b"\x00" * cursor)


def _qwen3_dense_config(*, tied: bool = False) -> dict[str, object]:
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
        "tie_word_embeddings": tied,
    }


def _make_dense_snapshot(root: Path, *, tied: bool = False) -> Path:
    snap = root / "models--Qwen--Qwen3-8B" / "snapshots" / "deadbeef"
    snap.mkdir(parents=True)
    cfg = _qwen3_dense_config(tied=tied)
    (snap / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors: dict[str, tuple[str, list[int]]] = {
        "model.embed_tokens.weight": ("BF16", [256, 64]),
        "model.norm.weight": ("BF16", [64]),
    }
    for i in range(2):
        tensors[f"model.layers.{i}.self_attn.q_proj.weight"] = ("BF16", [64, 64])
        tensors[f"model.layers.{i}.self_attn.k_proj.weight"] = ("BF16", [32, 64])
        tensors[f"model.layers.{i}.self_attn.v_proj.weight"] = ("BF16", [32, 64])
        tensors[f"model.layers.{i}.self_attn.o_proj.weight"] = ("BF16", [64, 64])
        tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = ("BF16", [128, 64])
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = ("BF16", [128, 64])
        tensors[f"model.layers.{i}.mlp.down_proj.weight"] = ("BF16", [64, 128])
        tensors[f"model.layers.{i}.input_layernorm.weight"] = ("BF16", [64])
        tensors[f"model.layers.{i}.post_attention_layernorm.weight"] = ("BF16", [64])
    if not tied:
        tensors["lm_head.weight"] = ("BF16", [256, 64])
    _write_safetensors_header(snap / "model.safetensors", tensors)
    return snap


# --- 1. Fail-closed dense-only gate ----------------------------------------------------------


def test_validate_dense_config_accepts_hybrid_and_dense() -> None:
    hybrid = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {"model_type": "qwen3_5_text"},
    }
    assert validate_dense_config(hybrid) == MODEL_FAMILY_QWEN3_5_HYBRID
    assert validate_dense_config(_qwen3_dense_config()) == MODEL_FAMILY_QWEN3_DENSE


@pytest.mark.parametrize(
    "bad_cfg",
    [
        {"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"]},
        {"model_type": "qwen3", "architectures": ["Qwen3MoeForCausalLM"]},
        {"model_type": "qwen3", "num_experts": 128},
        {"model_type": "qwen3", "num_experts_per_tok": 8},
        {"model_type": "qwen3", "moe_intermediate_size": 768},
        {"model_type": "qwen3", "decoder_sparse_step": 1},
        {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "num_experts": 64}},
        {"model_type": "qwen3", "text_config": {"model_type": "qwen3"}},
        {"architectures": ["Qwen3ForCausalLM"]},
        {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
    ],
)
def test_validate_dense_config_rejects_moe_sparse_and_unknown(bad_cfg: dict[str, object]) -> None:
    with pytest.raises(ArchitectureRefused):
        validate_dense_config(bad_cfg)


def test_infer_model_family_from_id() -> None:
    assert infer_model_family_from_id("Qwen/Qwen3.5-2B-Base") == MODEL_FAMILY_QWEN3_5_HYBRID
    assert infer_model_family_from_id("Qwen/Qwen3-8B") == MODEL_FAMILY_QWEN3_DENSE
    for bad in (
        "Qwen/Qwen3-30B-A3B",
        "Qwen/Qwen3-235B-A22B",
        "Qwen/Qwen3-MoE",
        "meta-llama/Llama-3",
    ):
        with pytest.raises(ArchitectureRefused):
            infer_model_family_from_id(bad)


def test_load_text_tower_refuses_moe_before_torch_or_gpu(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from qd_train.backbone import BackboneContractViolation, load_text_tower

    snap = tmp_path / "moe-snap"
    snap.mkdir()
    (snap / "config.json").write_text(
        json.dumps({"model_type": "qwen3_moe", "num_experts": 128}), encoding="utf-8"
    )
    with pytest.raises(BackboneContractViolation, match="sparse/MoE"):
        load_text_tower(
            snap,
            gradient_checkpointing=True,
            optimizer=ADAMW_BF16,
            attn_implementation="sdpa",
            dtype="bf16",
        )


# --- 2. ModelSpec and spec_from_checkpoint for pure dense Qwen 3 -----------------------------


def test_spec_from_checkpoint_pure_dense_untied_and_budgeting(tmp_path: Path) -> None:
    snap = _make_dense_snapshot(tmp_path, tied=False)
    spec = spec_from_checkpoint(snap)
    assert spec.model_family == MODEL_FAMILY_QWEN3_DENSE
    assert spec.n_full_attention_layers == 2
    assert spec.n_linear_attention_layers == 0
    assert spec.linear_heads == 0
    assert spec.linear_head_dim == 0
    assert spec.linear_value_heads == 0
    assert spec.linear_value_head_dim == 0
    assert spec.recurrent_state_bytes == 0
    assert not spec.tied_embedding
    assert spec.vocab_size == 256
    assert spec.params_embedding == 256 * 64

    # Untied dense remap budgets BOTH embed_tokens.weight and lm_head.weight.
    remapped = spec.trainable_params(vocab_size=64)
    assert remapped == spec.params_total - 2 * (256 * 64) + 2 * (64 * 64)

    fp = estimate_step(spec, rows=1, width=128, optimizer=ADAMW_MASTER, vocab_size=64)
    assert fp.recurrent_state_bytes == 0
    assert fp.trainable_params == remapped
    assert fp.total_bytes > 0

    scoring = estimate_scoring(
        spec, rows=1, width=128, param_dtype="bf16", activation_dtype="bf16", vocab_size=64
    )
    assert scoring.recurrent_state_bytes == 0
    assert scoring.total_bytes > 0


def test_spec_from_checkpoint_rejects_moe(tmp_path: Path) -> None:
    snap = _make_dense_snapshot(tmp_path, tied=False)
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    cfg["num_experts"] = 128
    (snap / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(CheckpointRefused, match="sparse/MoE"):
        spec_from_checkpoint(snap)


def test_model_spec_rejects_nonzero_linear_fields_when_no_linear_layers() -> None:
    with pytest.raises(ValueError, match="must be 0"):
        ModelSpec(
            name="bad-dense",
            hidden_size=64,
            intermediate_size=128,
            n_full_attention_layers=2,
            n_linear_attention_layers=0,
            q_heads=4,
            kv_heads=2,
            head_dim=16,
            attn_output_gate=False,
            linear_heads=4,
            linear_head_dim=0,
            linear_value_heads=0,
            linear_value_head_dim=0,
            vocab_size=256,
            params_total=100_000,
            params_embedding=16_384,
            tied_embedding=False,
            recurrent_state_bytes=0,
            model_family=MODEL_FAMILY_QWEN3_DENSE,
        )


# --- 3. Backbone dense helpers & untied lm_head_weight ---------------------------------------


def test_backbone_dense_prefix_spec_verify_and_untied_head(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from qd_train.backbone import (
        BackboneContractViolation,
        TextTower,
        _text_tensors,
        _verify_spec_describes,
    )

    snap = _make_dense_snapshot(tmp_path, tied=False)
    spec = spec_from_checkpoint(snap)
    full = {
        "model.embed_tokens.weight": (snap / "model.safetensors", (256, 64)),
        "lm_head.weight": (snap / "model.safetensors", (256, 64)),
    }
    dense_idx = _text_tensors(full, snap, prefix=DENSE_TEXT_PREFIX)
    assert set(dense_idx) == {"embed_tokens.weight"}
    assert LM_HEAD_KEY in full

    fake_layer = SimpleNamespace(
        self_attn=SimpleNamespace(q_proj=SimpleNamespace(weight=np.zeros((64, 64))))
    )
    fake_model = SimpleNamespace(
        layers=[fake_layer, fake_layer],
        get_input_embeddings=lambda: SimpleNamespace(weight="embed_w"),
    )
    fake_cfg = SimpleNamespace(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    _verify_spec_describes(
        spec, model=fake_model, config=fake_cfg, tied=False, family=MODEL_FAMILY_QWEN3_DENSE
    )

    # Mismatched family is refused.
    with pytest.raises(BackboneContractViolation, match="model_family"):
        _verify_spec_describes(
            spec,
            model=fake_model,
            config=fake_cfg,
            tied=False,
            family=MODEL_FAMILY_QWEN3_5_HYBRID,
        )

    # TextTower.lm_head_weight dispatches to untied_lm_head when present.
    fp = estimate_step(spec, rows=1, width=16, optimizer=ADAMW_BF16)
    tower_untied = TextTower(
        model=fake_model,
        snapshot=snap,
        spec=spec,
        n_tensors_loaded=2,
        vocab_size=256,
        hidden_size=64,
        gradient_checkpointing=True,
        dtype="bf16",
        device="cpu",
        attn_implementation="sdpa",
        optimizer=ADAMW_BF16,
        footprint=fp,
        untied_lm_head=SimpleNamespace(weight="untied_head_w"),
    )
    assert tower_untied.lm_head_weight == "untied_head_w"
    tower_tied = TextTower(
        model=fake_model,
        snapshot=snap,
        spec=spec,
        n_tensors_loaded=1,
        vocab_size=256,
        hidden_size=64,
        gradient_checkpointing=True,
        dtype="bf16",
        device="cpu",
        attn_implementation="sdpa",
        optimizer=ADAMW_BF16,
        footprint=fp,
        untied_lm_head=None,
    )
    assert tower_tied.lm_head_weight == "embed_w"


# --- 4. ShardHeader dual-family contract & legacy hash preservation --------------------------


def _make_header(**overrides: object) -> ShardHeader:
    kwargs: dict[str, object] = {
        "split": "train",
        "data_snapshot_hash": "a" * 64,
        "tokenizer_hash": "b" * 64,
        "remap_hash": "c" * 64,
        "vocab_size": 1000,
        "n_sequences": 4,
        "total_tokens": 32,
        "max_seq_len": 16,
        "buckets": (16,),
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    kwargs.update(overrides)
    return ShardHeader(**kwargs)  # type: ignore[arg-type]


def test_shard_header_dual_family_packing_hash_and_parity(tmp_path: Path) -> None:
    legacy = _make_header()
    legacy_json = legacy.to_json()
    assert "model_architecture" not in legacy_json
    assert ShardHeader.from_json(legacy_json).shard_hash() == legacy.shard_hash()

    # packed=True refused on legacy and hybrid, allowed on qwen3_dense.
    with pytest.raises(ShardContractViolation, match="SAFETY-2"):
        _make_header(packed=True)
    with pytest.raises(ShardContractViolation, match="SAFETY-2"):
        _make_header(packed=True, model_architecture="qwen3_5_hybrid")

    dense_packed = _make_header(packed=True, model_architecture="qwen3_dense")
    dense_json = dense_packed.to_json()
    assert dense_json["model_architecture"] == "qwen3_dense"
    assert dense_json["packed"] is True
    assert dense_packed.shard_hash() != legacy.shard_hash()
    assert ShardHeader.from_json(dense_json) == dense_packed

    # Unknown architecture refused.
    with pytest.raises(ShardContractViolation, match="model_architecture"):
        _make_header(model_architecture="qwen3_moe")

    # Cross-architecture parity in assert_shard_trainable.
    cfg = DataConfig()
    shard_dir = tmp_path / "shards" / "train"
    shard_dir.mkdir(parents=True)
    assert_shard_trainable(
        legacy,
        config=cfg,
        path=shard_dir,
        repo_root=tmp_path,
        expect_model_architecture="qwen3_5_hybrid",
    )
    with pytest.raises(ShardContractViolation, match="cross-architecture"):
        assert_shard_trainable(
            legacy,
            config=cfg,
            path=shard_dir,
            repo_root=tmp_path,
            expect_model_architecture="qwen3_dense",
        )
    assert_shard_trainable(
        dense_packed,
        config=cfg,
        path=shard_dir,
        repo_root=tmp_path,
        expect_model_architecture="qwen3_dense",
    )
    with pytest.raises(ShardContractViolation, match="cross-architecture"):
        assert_shard_trainable(
            dense_packed,
            config=cfg,
            path=shard_dir,
            repo_root=tmp_path,
            expect_model_architecture="qwen3_5_hybrid",
        )


# --- 5. real_tokenizer_pipeline model parameterization ---------------------------------------


def test_real_tokenizer_pipeline_model_parameterization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(REPO / "tools"))
    import real_tokenizer_pipeline as rtp

    assert rtp.model_ref_path("Qwen/Qwen3-8B").parts[-3:] == (
        "models--Qwen--Qwen3-8B",
        "refs",
        "main",
    )
    fake_tok = SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1})
    h_hybrid = rtp.RealTokenizer(tok=fake_tok, _memo={}, model="Qwen/Qwen3.5-2B-Base").hash()
    h_dense = rtp.RealTokenizer(tok=fake_tok, _memo={}, model="Qwen/Qwen3-8B").hash()
    assert h_hybrid != h_dense


# --- 6. Makefile GPU_MODEL parameterization --------------------------------------------------


def test_makefile_gpu_model_parameterization() -> None:
    done = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-f",
            str(REPO / "Makefile"),
            "gpu-pins",
            "GPU_WINDOW=1",
            "GPU_UNAME_S=Darwin",
            "GPU_UNAME_M=arm64",
            "GPU_METAL_PROBE=true",
            "GPU_MODEL=Qwen/Qwen3-8B",
            "GPU_SNAPSHOTS=/nonexistent/qwen3-8b/snapshots",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0
    assert "Error 3" in done.stderr
    assert "no Qwen3-8B snapshot under /nonexistent/qwen3-8b/snapshots." in done.stdout
