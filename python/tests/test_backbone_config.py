"""Torch-free tests for ``qd_train.backbone`` Qwen 3 dense indexing and fail-closed config checks.

These run in the base repo venv without ``torch`` or ``transformers`` so that fail-closed
refusals and Qwen 3 dense prefix/shape indexing are always exercised by ``pytest``.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from qd_train.backbone import (
    BackboneContractViolation,
    load_text_tower,
    text_tensor_index,
    validate_backbone_config,
)
from qd_train.memory import ADAMW_BF16

QWEN3_8B_CONFIG: dict[str, object] = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 12288,
    "max_position_embeddings": 40960,
    "max_window_layers": 36,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-6,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.51.0",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
}

QWEN35_HYBRID_CONFIG: dict[str, object] = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "tie_word_embeddings": True,
    "text_config": {
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "attn_output_gate": True,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 16,
        "linear_value_head_dim": 128,
        "vocab_size": 248320,
        "mamba_ssm_dtype": "float32",
        "layer_types": ["linear_attention"] * 18 + ["full_attention"] * 6,
    },
}


def _write_header_only(path: Path, tensors: dict[str, list[int]]) -> None:
    header = {
        name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}
        for name, shape in tensors.items()
    }
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _write_qwen3_8b_fixture(
    dirpath: Path, *, config_overrides: dict[str, object] | None = None
) -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    cfg = dict(QWEN3_8B_CONFIG)
    if config_overrides:
        cfg.update(config_overrides)
    (dirpath / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_header_only(
        dirpath / "model.safetensors",
        {
            "model.embed_tokens.weight": [151936, 4096],
            "model.layers.0.self_attn.q_proj.weight": [4096, 4096],
            "model.layers.0.self_attn.k_proj.weight": [1024, 4096],
            "model.layers.0.self_attn.v_proj.weight": [1024, 4096],
            "model.layers.0.self_attn.o_proj.weight": [4096, 4096],
            "model.layers.0.self_attn.q_norm.weight": [128],
            "model.layers.0.self_attn.k_norm.weight": [128],
            "model.norm.weight": [4096],
            "lm_head.weight": [151936, 4096],
        },
    )
    return dirpath


def test_qwen3_8b_dense_fixture_validates_and_indexes_model_prefix_and_ungated_q_proj(tmp_path):
    snap = _write_qwen3_8b_fixture(tmp_path / "qwen3_8b")
    family, raw_config = validate_backbone_config(snap)
    assert family == "qwen3"
    assert raw_config["head_dim"] == 128
    assert raw_config["tie_word_embeddings"] is False

    index = text_tensor_index(snap)
    assert "embed_tokens.weight" in index
    assert "layers.0.self_attn.q_proj.weight" in index
    assert "norm.weight" in index
    # lm_head.weight is an untied output head, not under model.*
    assert "lm_head.weight" not in index
    # Ungated q_proj is [num_attention_heads * head_dim, hidden_size] = [32 * 128, 4096]
    assert index["layers.0.self_attn.q_proj.weight"][1] == (4096, 4096)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("num_experts", 128),
        ("moe_intermediate_size", 768),
        ("decoder_sparse_step", 1),
        ("unknown_future_knob", "unexpected"),
    ],
)
def test_backbone_refuses_moe_and_unknown_keys_fail_closed(tmp_path, key, value):
    # Qwen 3 dense: refused by validate_backbone_config and load_text_tower (before torch import)
    dense_snap = _write_qwen3_8b_fixture(tmp_path / "dense", config_overrides={key: value})
    with pytest.raises(BackboneContractViolation, match=key):
        validate_backbone_config(dense_snap)
    with pytest.raises(BackboneContractViolation, match=key):
        load_text_tower(
            dense_snap,
            gradient_checkpointing=True,
            optimizer=ADAMW_BF16,
            attn_implementation="sdpa",
            width=64,
        )

    # Qwen 3.5 hybrid: refused when injected into text_config
    hybrid_text = tmp_path / "hybrid_text"
    hybrid_text.mkdir(parents=True)
    cfg_text = json.loads(json.dumps(QWEN35_HYBRID_CONFIG))
    cfg_text["text_config"][key] = value
    (hybrid_text / "config.json").write_text(json.dumps(cfg_text), encoding="utf-8")
    with pytest.raises(BackboneContractViolation, match=key):
        validate_backbone_config(hybrid_text)

    # Qwen 3.5 hybrid: refused when injected at top level
    hybrid_top = tmp_path / "hybrid_top"
    hybrid_top.mkdir(parents=True)
    cfg_top = json.loads(json.dumps(QWEN35_HYBRID_CONFIG))
    cfg_top[key] = value
    (hybrid_top / "config.json").write_text(json.dumps(cfg_top), encoding="utf-8")
    with pytest.raises(BackboneContractViolation, match=key):
        validate_backbone_config(hybrid_top)
