"""Unified Qwen 3 (dense) & Qwen 3.5 (hybrid) config IR and fail-closed allowlist tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from qd_train import memory
from qd_train.qwen_config import (
    FLAT_TEXT_PREFIX,
    QWEN_ROOT_INERT,
    QWEN_ROOT_READ,
    QWEN_ROPE_KEYS,
    QWEN_TEXT_INERT,
    QWEN_TEXT_READ,
    WRAPPED_TEXT_PREFIX,
    ConfigRefused,
    parse_qwen_config,
)

QWEN3_8B_CONFIG: dict = {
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
    "rms_norm_eps": 1e-06,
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

QWEN35_2B_CONFIG: dict = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "tie_word_embeddings": True,
    "text_config": {
        "attention_bias": False,
        "attn_output_gate": True,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ]
        * 6,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "linear_value_head_dim": 128,
        "mlp_only_layers": [],
        "model_type": "qwen3_5_text",
        "num_attention_heads": 8,
        "num_hidden_layers": 24,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "tie_word_embeddings": True,
        "vocab_size": 248320,
    },
}


def test_parse_qwen3_8b_dense_canonical_ir() -> None:
    cfg = parse_qwen_config(json.dumps(QWEN3_8B_CONFIG))
    assert cfg.model_type == "qwen3"
    assert cfg.tower_prefix == FLAT_TEXT_PREFIX
    assert cfg.attn_output_gate is False
    assert cfg.tie_word_embeddings is False
    assert cfg.zero_centered_rmsnorm is False
    assert cfg.has_gdn is False
    assert cfg.is_pure_dense is True
    assert cfg.n_linear_attention_layers == 0
    assert cfg.n_full_attention_layers == 36
    assert cfg.rotary_dim == 128
    assert cfg.rope_theta == 1_000_000.0


def test_parse_qwen35_2b_hybrid_canonical_ir() -> None:
    cfg = parse_qwen_config(json.dumps(QWEN35_2B_CONFIG))
    assert cfg.model_type == "qwen3_5_text"
    assert cfg.tower_prefix == WRAPPED_TEXT_PREFIX
    assert cfg.attn_output_gate is True
    assert cfg.tie_word_embeddings is True
    assert cfg.zero_centered_rmsnorm is True
    assert cfg.has_gdn is True
    assert cfg.is_pure_dense is False
    assert cfg.n_linear_attention_layers == 18
    assert cfg.n_full_attention_layers == 6
    assert cfg.rotary_dim == 64
    assert cfg.rope_theta == 10_000_000.0


@pytest.mark.parametrize(
    "bad_key",
    [
        "num_experts",
        "moe_intermediate_size",
        "decoder_sparse_step",
        "num_experts_per_tok",
        "unknown_future_knob",
    ],
)
def test_fail_closed_refusal_across_all_python_parsers(
    tmp_path: Path, bad_key: str
) -> None:
    # 1. qwen_config.parse_qwen_config (both Qwen 3 dense and Qwen 3.5 hybrid)
    dense = dict(QWEN3_8B_CONFIG)
    dense[bad_key] = 8
    with pytest.raises(ConfigRefused, match=bad_key):
        parse_qwen_config(json.dumps(dense))

    hybrid = json.loads(json.dumps(QWEN35_2B_CONFIG))
    hybrid["text_config"][bad_key] = 8
    with pytest.raises(ConfigRefused, match=bad_key):
        parse_qwen_config(json.dumps(hybrid))

    # 2. memory.spec_from_checkpoint
    ckpt = tmp_path / f"ckpt_{bad_key}"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps(dense))
    with pytest.raises(ValueError, match=bad_key):
        memory.spec_from_checkpoint(ckpt)

    # 3. backbone.text_tensor_index and backbone.load_text_tower (when torch is installed)
    try:
        from qd_train import backbone
    except ModuleNotFoundError:
        backbone = None
    if backbone is not None:
        from qd_train.memory import ADAMW_FP32

        # The backbone's refusals are its own typed BackboneContractViolation (not a ValueError),
        # carrying the shared allowlist's message.
        with pytest.raises(backbone.BackboneContractViolation, match=bad_key):
            backbone.text_tensor_index(ckpt)
        with pytest.raises(backbone.BackboneContractViolation, match=bad_key):
            backbone.load_text_tower(
                ckpt,
                gradient_checkpointing=True,
                optimizer=ADAMW_FP32,
                attn_implementation="eager",
                dtype="fp32",
            )


def _write_header_only_safetensors(path: Path, shapes: dict[str, list[int]]) -> None:
    header: dict[str, dict[str, object]] = {}
    offset = 0
    for name, shape in shapes.items():
        n = 1
        for d in shape:
            n *= d
        nbytes = n * 2  # BF16
        header[name] = {
            "dtype": "BF16",
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(len(hdr_bytes).to_bytes(8, "little") + hdr_bytes)


def test_memory_spec_and_budget_for_qwen3_8b_dense(tmp_path: Path) -> None:
    ckpt = tmp_path / "qwen3_8b"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps(QWEN3_8B_CONFIG))
    shard1_shapes: dict[str, list[int]] = {
        "model.embed_tokens.weight": [151936, 4096],
        "model.norm.weight": [4096],
    }
    for i in range(18):
        p = f"model.layers.{i}."
        shard1_shapes[f"{p}input_layernorm.weight"] = [4096]
        shard1_shapes[f"{p}post_attention_layernorm.weight"] = [4096]
        shard1_shapes[f"{p}self_attn.q_proj.weight"] = [4096, 4096]
        shard1_shapes[f"{p}self_attn.k_proj.weight"] = [1024, 4096]
        shard1_shapes[f"{p}self_attn.v_proj.weight"] = [1024, 4096]
        shard1_shapes[f"{p}self_attn.o_proj.weight"] = [4096, 4096]
        shard1_shapes[f"{p}self_attn.q_norm.weight"] = [128]
        shard1_shapes[f"{p}self_attn.k_norm.weight"] = [128]
        shard1_shapes[f"{p}mlp.gate_proj.weight"] = [12288, 4096]
        shard1_shapes[f"{p}mlp.up_proj.weight"] = [12288, 4096]
        shard1_shapes[f"{p}mlp.down_proj.weight"] = [4096, 12288]

    shard2_shapes: dict[str, list[int]] = {
        "lm_head.weight": [151936, 4096],
    }
    for i in range(18, 36):
        p = f"model.layers.{i}."
        shard2_shapes[f"{p}input_layernorm.weight"] = [4096]
        shard2_shapes[f"{p}post_attention_layernorm.weight"] = [4096]
        shard2_shapes[f"{p}self_attn.q_proj.weight"] = [4096, 4096]
        shard2_shapes[f"{p}self_attn.k_proj.weight"] = [1024, 4096]
        shard2_shapes[f"{p}self_attn.v_proj.weight"] = [1024, 4096]
        shard2_shapes[f"{p}self_attn.o_proj.weight"] = [4096, 4096]
        shard2_shapes[f"{p}self_attn.q_norm.weight"] = [128]
        shard2_shapes[f"{p}self_attn.k_norm.weight"] = [128]
        shard2_shapes[f"{p}mlp.gate_proj.weight"] = [12288, 4096]
        shard2_shapes[f"{p}mlp.up_proj.weight"] = [12288, 4096]
        shard2_shapes[f"{p}mlp.down_proj.weight"] = [4096, 12288]

    _write_header_only_safetensors(
        ckpt / "model-00001-of-00002.safetensors", shard1_shapes
    )
    _write_header_only_safetensors(
        ckpt / "model-00002-of-00002.safetensors", shard2_shapes
    )

    spec = memory.spec_from_checkpoint(ckpt)
    assert spec.model_type == "qwen3"
    assert spec.tower_prefix == "model."
    assert spec.n_linear_attention_layers == 0
    assert spec.n_full_attention_layers == 36
    assert spec.tied_embedding is False
    assert spec.zero_centered_rmsnorm is False
    assert spec.params_total == memory.QWEN3_8B_TEXT.params_total

    # Pure dense activation model must work with 0 GDN layers.
    assert memory.ActivationModel(recompute="full").elements_per_token(spec) > 0
    assert memory.ActivationModel(recompute="none").elements_per_token(spec) > 0


def _extract_rust_str_array(source: str, const_name: str) -> frozenset[str]:
    m = re.search(
        rf"(?:pub(?:\([^)]*\))?\s+)?const\s+{const_name}:\s*&\[&str\]\s*=\s*&\[(.*?)\];",
        source,
        flags=re.DOTALL,
    )
    if m is not None:
        return frozenset(re.findall(r'"([^"]+)"', m.group(1)))
    m_pair = re.search(
        rf"(?:pub(?:\([^)]*\))?\s+)?const\s+{const_name}:\s*&\[\(&str,\s*&str\)\]\s*=\s*&\[(.*?)\];",
        source,
        flags=re.DOTALL,
    )
    assert m_pair is not None, f"constant {const_name} not found"
    return frozenset(re.findall(r'\(\s*"([^"]+)"', m_pair.group(1)))


def test_cross_language_allowlist_parity() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    layout_rs = (repo_root / "crates" / "qd-export" / "src" / "layout.rs").read_text()

    assert _extract_rust_str_array(layout_rs, "QWEN_ROOT_READ") == QWEN_ROOT_READ
    assert _extract_rust_str_array(layout_rs, "QWEN_ROOT_INERT") == QWEN_ROOT_INERT
    assert _extract_rust_str_array(layout_rs, "QWEN_TEXT_READ") == QWEN_TEXT_READ
    assert _extract_rust_str_array(layout_rs, "QWEN_TEXT_INERT") == QWEN_TEXT_INERT
    assert _extract_rust_str_array(layout_rs, "QWEN_ROPE_KEYS") == QWEN_ROPE_KEYS

    ojas_spec = repo_root.parent / "ojas" / "ojas-model" / "src" / "qwen35" / "spec.rs"
    if ojas_spec.is_file():
        spec_rs = ojas_spec.read_text()
        assert (
            _extract_rust_str_array(spec_rs, "QWEN_ROOT_READ")
            | _extract_rust_str_array(spec_rs, "QWEN_ROOT_INERT")
            == QWEN_ROOT_READ | QWEN_ROOT_INERT
        )
        assert (
            _extract_rust_str_array(spec_rs, "QWEN_TEXT_READ")
            | _extract_rust_str_array(spec_rs, "QWEN_TEXT_INERT")
            == QWEN_TEXT_READ | QWEN_TEXT_INERT
        )
        assert _extract_rust_str_array(spec_rs, "QWEN_ROPE_KEYS") == QWEN_ROPE_KEYS