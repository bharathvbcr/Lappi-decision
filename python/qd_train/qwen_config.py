"""Shared fail-closed Hugging Face ``config.json`` parser and capability IR for Qwen 3 / 3.5.

This module is the Python counterpart of ``ojas_model::qwen35::parse_hf_qwen_config`` and
``qd_export::layout::Layout::from_config_json``. All six config parsers across ``ojas`` and
``Lappi-decision`` enforce the exact same allowlist so any unknown key -- including sparse MoE
keys (``num_experts``, ``moe_intermediate_size``, ``decoder_sparse_step``,
``num_experts_per_tok``) -- is refused by name rather than silently ignored.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

__all__ = [
    "FLAT_TEXT_PREFIX",
    "LM_HEAD_TENSOR",
    "QWEN_MAX_HIDDEN_LAYERS",
    "QWEN_RESERVED_TOKEN_KEYS",
    "QWEN_ROOT_INERT",
    "QWEN_ROOT_READ",
    "QWEN_ROPE_KEYS",
    "QWEN_TEXT_INERT",
    "QWEN_TEXT_READ",
    "WRAPPED_TEXT_PREFIX",
    "ConfigRefused",
    "QwenDecoderConfig",
    "parse_qwen_config",
    "parse_qwen_config_file",
]

WRAPPED_TEXT_PREFIX: Final[str] = "model.language_model."
FLAT_TEXT_PREFIX: Final[str] = "model."
LM_HEAD_TENSOR: Final[str] = "lm_head.weight"
QWEN_MAX_HIDDEN_LAYERS: Final[int] = 1024

# Exact mirror of ojas-model/src/qwen35/spec.rs allowlist tables.
QWEN_ROOT_READ: Final[frozenset[str]] = frozenset(
    {
        "image_token_id",
        "model_type",
        "text_config",
        "tie_word_embeddings",
        "video_token_id",
        "vision_end_token_id",
        "vision_start_token_id",
    }
)

QWEN_ROOT_INERT: Final[frozenset[str]] = frozenset(
    {
        "architectures",
        "dtype",
        "torch_dtype",
        "transformers_version",
        "vision_config",
    }
)

QWEN_TEXT_READ: Final[frozenset[str]] = frozenset(
    {
        "attention_bias",
        "attention_dropout",
        "attn_output_gate",
        "full_attention_interval",
        "head_dim",
        "hidden_act",
        "hidden_size",
        "intermediate_size",
        "layer_types",
        "linear_conv_kernel_dim",
        "linear_key_head_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_value_head_dim",
        "mamba_ssm_dtype",
        "max_position_embeddings",
        "mlp_only_layers",
        "model_type",
        "num_attention_heads",
        "num_hidden_layers",
        "num_key_value_heads",
        "partial_rotary_factor",
        "rms_norm_eps",
        "rope_parameters",
        "rope_scaling",
        "rope_theta",
        "rope_type",
        "sliding_window",
        "tie_word_embeddings",
        "use_sliding_window",
        "vocab_size",
    }
)

QWEN_TEXT_INERT: Final[frozenset[str]] = frozenset(
    {
        "architectures",
        "bos_token_id",
        "dtype",
        "eos_token_id",
        "initializer_range",
        "max_window_layers",
        "mtp_num_hidden_layers",
        "mtp_use_dedicated_embeddings",
        "pad_token_id",
        "torch_dtype",
        "transformers_version",
        "use_cache",
    }
)

QWEN_ROPE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "mrope_interleaved",
        "mrope_section",
        "partial_rotary_factor",
        "rope_theta",
        "rope_type",
    }
)

QWEN_RESERVED_TOKEN_KEYS: Final[tuple[str, ...]] = (
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
)

_STATE_DTYPE_BYTES: Final[Mapping[str, int]] = {
    "float32": 4,
    "bfloat16": 2,
    "float16": 2,
}


class ConfigRefused(ValueError):
    """Raised when a Hugging Face ``config.json`` violates the fail-closed Qwen 3 / 3.5 contract."""


@dataclass(frozen=True, slots=True)
class QwenDecoderConfig:
    """Canonical capability-driven decoder IR for Qwen 3 dense and Qwen 3.5 hybrid models."""

    model_type: str
    tower_prefix: str
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    layer_types: tuple[str, ...]
    q_heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    rms_norm_eps: float
    attn_output_gate: bool
    tie_word_embeddings: bool
    zero_centered_rmsnorm: bool
    gdn_key_heads: int
    gdn_value_heads: int
    gdn_key_dim: int
    gdn_value_dim: int
    conv_kernel: int
    mamba_ssm_dtype: str | None
    max_position_embeddings: int | None
    mrope_section: tuple[int, ...] | None
    mrope_interleaved: bool | None
    reserved_token_ids: tuple[tuple[str, int], ...]

    @property
    def n_layers(self) -> int:
        return len(self.layer_types)

    @property
    def n_full_attention_layers(self) -> int:
        return self.layer_types.count("full_attention")

    @property
    def n_linear_attention_layers(self) -> int:
        return self.layer_types.count("linear_attention")

    @property
    def has_gdn(self) -> bool:
        return self.n_linear_attention_layers > 0

    @property
    def is_pure_dense(self) -> bool:
        return not self.has_gdn and not self.attn_output_gate and not self.zero_centered_rmsnorm

    @property
    def shard_model_architecture(self) -> str:
        """Canonical shard-header ``model_architecture`` value (``"dense"`` or ``"hybrid_gdn"``)."""
        return "dense" if self.is_pure_dense else "hybrid_gdn"

    @property
    def recurrent_state_bytes(self) -> int:
        if not self.has_gdn:
            return 0
        dtype = self.mamba_ssm_dtype or "float32"
        return _STATE_DTYPE_BYTES[dtype]


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ConfigRefused(f"config.json has duplicate key {k!r}")
        out[k] = v
    return out


def _refuse_unknown_keys(
    obj: Mapping[str, Any], allowed: frozenset[str], where: str
) -> None:
    for key in obj:
        if key not in allowed:
            raise ConfigRefused(
                f"{where}.{key} is not a supported key; refusing rather than ignoring it"
            )


def _pos_int(obj: Mapping[str, Any], key: str, where: str) -> int:
    if key not in obj:
        raise ConfigRefused(f"{where}.{key} is missing")
    v = obj[key]
    if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
        raise ConfigRefused(f"{where}.{key} must be a positive integer, got {v!r}")
    return v


def _num(v: Any, path: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConfigRefused(f"{path} must be a number, got {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise ConfigRefused(f"{path} must be finite, got {v!r}")
    return f


def parse_qwen_config_file(
    path: Path,
    *,
    allow_untied_qwen35: bool = False,
    require_model_type: bool = True,
    require_rope_and_norm: bool = True,
    require_explicit_qwen35_fields: bool = False,
    defer_tie_check: bool = False,
) -> QwenDecoderConfig:
    """Read and validate a ``config.json`` file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigRefused(f"{path}: config.json is unreadable: {exc}") from exc
    try:
        return parse_qwen_config(
            text,
            allow_untied_qwen35=allow_untied_qwen35,
            require_model_type=require_model_type,
            require_rope_and_norm=require_rope_and_norm,
            require_explicit_qwen35_fields=require_explicit_qwen35_fields,
            defer_tie_check=defer_tie_check,
        )
    except ConfigRefused as exc:
        raise ConfigRefused(f"{path}: {exc}") from exc


def parse_qwen_config(
    text: str,
    *,
    allow_untied_qwen35: bool = False,
    require_model_type: bool = True,
    require_rope_and_norm: bool = True,
    require_explicit_qwen35_fields: bool = False,
    defer_tie_check: bool = False,
) -> QwenDecoderConfig:
    """Parse and validate a Qwen 3 dense or Qwen 3.5 hybrid ``config.json`` string."""
    try:
        root = json.loads(text, object_pairs_hook=_no_duplicate_keys_hook)
    except json.JSONDecodeError as exc:
        raise ConfigRefused(f"config.json is not valid JSON: {exc}") from exc
    if not isinstance(root, dict):
        raise ConfigRefused("config.json root is not an object")

    has_wrapper = "text_config" in root
    reserved: list[tuple[str, int]] = []
    if has_wrapper:
        _refuse_unknown_keys(root, QWEN_ROOT_READ | QWEN_ROOT_INERT, "config")
        root_mt = root.get("model_type")
        if root_mt != "qwen3_5" and not (root_mt is None and not require_model_type):
            raise ConfigRefused(
                f"config.model_type is {root_mt!r}; "
                "expected 'qwen3_5' with a text_config"
            )
        tc = root["text_config"]
        if not isinstance(tc, dict):
            raise ConfigRefused("config.text_config is not an object")
        tower_prefix = WRAPPED_TEXT_PREFIX
        for key in QWEN_RESERVED_TOKEN_KEYS:
            if key in root and root[key] is not None:
                v = root[key]
                if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                    raise ConfigRefused(f"config.{key} must be a non-negative integer, got {v!r}")
                reserved.append((key, v))
        where = "text_config"
    else:
        tc = root
        tower_prefix = FLAT_TEXT_PREFIX
        where = "config"

    _refuse_unknown_keys(tc, QWEN_TEXT_READ | QWEN_TEXT_INERT, where)

    model_type = tc.get("model_type")
    if model_type == "qwen3":
        if has_wrapper:
            raise ConfigRefused("text_config.model_type 'qwen3' cannot be wrapped in qwen3_5")
        is_qwen3_dense = True
    elif model_type == "qwen3_5_text":
        is_qwen3_dense = False
    elif model_type is None and not require_model_type and has_wrapper:
        model_type = "qwen3_5_text"
        is_qwen3_dense = False
    else:
        raise ConfigRefused(
            f"{where}.model_type is {model_type!r}; expected 'qwen3' or 'qwen3_5_text'"
        )

    # Fixed semantic invariants
    if "hidden_act" in tc and tc["hidden_act"] != "silu":
        raise ConfigRefused(
            f"{where}.hidden_act is {tc['hidden_act']!r}; only 'silu' is implemented"
        )
    if "attention_bias" in tc and tc["attention_bias"] is not False:
        raise ConfigRefused(
            f"{where}.attention_bias is {tc['attention_bias']!r}; only False is implemented"
        )
    if (
        "attention_dropout" in tc
        and _num(tc["attention_dropout"], f"{where}.attention_dropout") != 0.0
    ):
        raise ConfigRefused(
            f"{where}.attention_dropout is {tc['attention_dropout']!r}; only 0.0 is implemented"
        )
    if "use_sliding_window" in tc and tc["use_sliding_window"] is not False:
        raise ConfigRefused(
            f"{where}.use_sliding_window is {tc['use_sliding_window']!r}; "
            "sliding window attention is not implemented"
        )
    if (
        "sliding_window" in tc
        and tc["sliding_window"] is not None
        and (not is_qwen3_dense or tc.get("use_sliding_window") is not False)
    ):
        raise ConfigRefused(
            f"{where}.sliding_window is {tc['sliding_window']!r}; "
            "sliding window attention is not implemented"
        )
    if "mlp_only_layers" in tc:
        mol = tc["mlp_only_layers"]
        if not isinstance(mol, list) or len(mol) != 0:
            raise ConfigRefused(
                f"{where}.mlp_only_layers is {mol!r}; every layer must have a mixer"
            )
    if "rope_scaling" in tc and tc["rope_scaling"] is not None:
        raise ConfigRefused(
            f"{where}.rope_scaling is {tc['rope_scaling']!r}; only plain RoPE is implemented"
        )

    # Capability flags
    if "attn_output_gate" in tc:
        aog = tc["attn_output_gate"]
        if not isinstance(aog, bool):
            raise ConfigRefused(f"{where}.attn_output_gate must be a bool, got {aog!r}")
        if not is_qwen3_dense and not aog:
            raise ConfigRefused(
                f"{where}.attn_output_gate is False; qwen3_5 requires True"
            )
        if is_qwen3_dense and aog:
            raise ConfigRefused(
                f"{where}.attn_output_gate is True; qwen3 dense requires False"
            )
        attn_output_gate = aog
    elif require_explicit_qwen35_fields and not is_qwen3_dense:
        raise ConfigRefused(f"{where}.attn_output_gate is missing")
    else:
        attn_output_gate = not is_qwen3_dense

    zero_centered_rmsnorm = not is_qwen3_dense

    tie_root = root.get("tie_word_embeddings") if has_wrapper else None
    tie_tc = tc.get("tie_word_embeddings")
    if defer_tie_check:
        if isinstance(tie_root, bool):
            tie_word_embeddings = tie_root
        elif isinstance(tie_tc, bool):
            tie_word_embeddings = tie_tc
        else:
            tie_word_embeddings = not is_qwen3_dense
    else:
        if tie_root is not None and not isinstance(tie_root, bool):
            raise ConfigRefused(f"config.tie_word_embeddings must be a bool, got {tie_root!r}")
        if tie_tc is not None and not isinstance(tie_tc, bool):
            raise ConfigRefused(f"{where}.tie_word_embeddings must be a bool, got {tie_tc!r}")
        if tie_root is not None and tie_tc is not None and tie_root != tie_tc:
            raise ConfigRefused(
                f"config.tie_word_embeddings ({tie_root}) is contradictory with "
                f"{where}.tie_word_embeddings ({tie_tc})"
            )
        if tie_root is not None:
            tie_word_embeddings = tie_root
        elif tie_tc is not None:
            tie_word_embeddings = tie_tc
        else:
            tie_word_embeddings = not is_qwen3_dense

        if not is_qwen3_dense and not tie_word_embeddings and not allow_untied_qwen35:
            raise ConfigRefused(
                "tie_word_embeddings is False; qwen3_5 does not implement an untied LM head"
            )

    hidden = _pos_int(tc, "hidden_size", where)
    intermediate = _pos_int(tc, "intermediate_size", where)
    vocab = _pos_int(tc, "vocab_size", where)
    q_heads = _pos_int(tc, "num_attention_heads", where)
    kv_heads = _pos_int(tc, "num_key_value_heads", where)
    if q_heads % kv_heads != 0:
        raise ConfigRefused(
            f"{where}.num_attention_heads ({q_heads}) is not a multiple of "
            f"num_key_value_heads ({kv_heads})"
        )
    if "head_dim" in tc:
        head_dim = _pos_int(tc, "head_dim", where)
    elif is_qwen3_dense and hidden % q_heads == 0:
        head_dim = hidden // q_heads
    else:
        raise ConfigRefused(f"{where}.head_dim is missing")

    # Layer schedule
    interval = (
        _pos_int(tc, "full_attention_interval", where)
        if "full_attention_interval" in tc
        else None
    )
    if "layer_types" in tc:
        raw_lt = tc["layer_types"]
        if not isinstance(raw_lt, list) or not raw_lt:
            raise ConfigRefused(f"{where}.layer_types must be a non-empty list")
        for i, entry in enumerate(raw_lt):
            if entry not in ("linear_attention", "full_attention"):
                raise ConfigRefused(
                    f"{where}.layer_types[{i}] names an unsupported layer kind {entry!r}, "
                    "not 'linear_attention'/'full_attention'"
                )
        layer_types = tuple(raw_lt)
    else:
        n_layers = _pos_int(tc, "num_hidden_layers", where)
        if n_layers > QWEN_MAX_HIDDEN_LAYERS:
            raise ConfigRefused(
                f"{where}.num_hidden_layers ({n_layers}) exceeds maximum {QWEN_MAX_HIDDEN_LAYERS}"
            )
        if is_qwen3_dense:
            layer_types = ("full_attention",) * n_layers
        else:
            if interval is None:
                raise ConfigRefused(
                    f"{where}: neither layer_types nor full_attention_interval is set"
                )
            layer_types = tuple(
                "full_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(n_layers)
            )

    if len(layer_types) > QWEN_MAX_HIDDEN_LAYERS:
        raise ConfigRefused(
            f"{where}.layer_types has {len(layer_types)} entries, "
            f"exceeding {QWEN_MAX_HIDDEN_LAYERS}"
        )
    if "num_hidden_layers" in tc:
        n_layers = _pos_int(tc, "num_hidden_layers", where)
        if len(layer_types) != n_layers:
            raise ConfigRefused(
                f"{where}.layer_types has {len(layer_types)} entries "
                f"for num_hidden_layers {n_layers}"
            )
    if interval is not None and not is_qwen3_dense:
        for i, lt in enumerate(layer_types):
            expected = "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            if lt != expected:
                raise ConfigRefused(
                    f"{where}.layer_types[{i}] is {lt!r}, disagrees with "
                    f"full_attention_interval {interval}"
                )

    has_gdn = "linear_attention" in layer_types
    if is_qwen3_dense and has_gdn:
        raise ConfigRefused("model_type 'qwen3' cannot declare linear_attention layers")

    if has_gdn:
        gdn_key_heads = _pos_int(tc, "linear_num_key_heads", where)
        gdn_value_heads = _pos_int(tc, "linear_num_value_heads", where)
        if gdn_value_heads % gdn_key_heads != 0:
            raise ConfigRefused(
                f"{where}.linear_num_value_heads ({gdn_value_heads}) must be a multiple of "
                f"linear_num_key_heads ({gdn_key_heads})"
            )
        gdn_key_dim = _pos_int(tc, "linear_key_head_dim", where)
        gdn_value_dim = _pos_int(tc, "linear_value_head_dim", where)
        conv_kernel = (
            _pos_int(tc, "linear_conv_kernel_dim", where)
            if require_rope_and_norm or "linear_conv_kernel_dim" in tc
            else 4
        )
        if require_explicit_qwen35_fields and "mamba_ssm_dtype" not in tc:
            raise ConfigRefused(f"{where}.mamba_ssm_dtype is missing")
        mamba_ssm_dtype = tc.get("mamba_ssm_dtype", "float32")
        if mamba_ssm_dtype not in _STATE_DTYPE_BYTES:
            raise ConfigRefused(
                f"{where}.mamba_ssm_dtype is {mamba_ssm_dtype!r}; "
                f"expected one of {sorted(_STATE_DTYPE_BYTES)}"
            )
    else:
        gdn_key_heads = 0
        gdn_value_heads = 0
        gdn_key_dim = 0
        gdn_value_dim = 0
        conv_kernel = 0
        mamba_ssm_dtype = None

    # RoPE parameters
    rope_obj = tc.get("rope_parameters")
    mrope_section: tuple[int, ...] | None = None
    mrope_interleaved: bool | None = None
    if rope_obj is not None:
        if not isinstance(rope_obj, dict):
            raise ConfigRefused(f"{where}.rope_parameters is not an object")
        _refuse_unknown_keys(rope_obj, QWEN_ROPE_KEYS, f"{where}.rope_parameters")
        if "rope_type" in rope_obj and rope_obj["rope_type"] != "default":
            raise ConfigRefused(
                f"{where}.rope_parameters.rope_type is {rope_obj['rope_type']!r}; "
                "only 'default' is implemented"
            )
        if "mrope_section" in rope_obj:
            sec = rope_obj["mrope_section"]
            if (
                not isinstance(sec, list)
                or not sec
                or any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in sec)
            ):
                raise ConfigRefused(f"{where}.rope_parameters.mrope_section must be positive ints")
            mrope_section = tuple(sec)
        if "mrope_interleaved" in rope_obj:
            mi = rope_obj["mrope_interleaved"]
            if not isinstance(mi, bool):
                raise ConfigRefused(
                    f"{where}.rope_parameters.mrope_interleaved must be a bool, got {mi!r}"
                )
            mrope_interleaved = mi
    if "rope_type" in tc and tc["rope_type"] != "default":
        raise ConfigRefused(
            f"{where}.rope_type is {tc['rope_type']!r}; only 'default' is implemented"
        )

    raw_theta = (
        rope_obj.get("rope_theta")
        if isinstance(rope_obj, dict) and "rope_theta" in rope_obj
        else tc.get("rope_theta")
    )
    if raw_theta is None:
        if require_rope_and_norm:
            raise ConfigRefused(f"{where}: rope_theta is missing")
        rope_theta = 1_000_000.0 if is_qwen3_dense else 10_000_000.0
    else:
        rope_theta = _num(raw_theta, f"{where}.rope_theta")
        if rope_theta <= 0.0:
            raise ConfigRefused(f"{where}.rope_theta must be positive, got {rope_theta}")

    raw_prf = (
        rope_obj.get("partial_rotary_factor")
        if isinstance(rope_obj, dict) and "partial_rotary_factor" in rope_obj
        else tc.get("partial_rotary_factor")
    )
    if raw_prf is None:
        if is_qwen3_dense:
            partial_rotary_factor = 1.0
        elif not require_rope_and_norm:
            partial_rotary_factor = 0.25
        else:
            raise ConfigRefused(f"{where}: partial_rotary_factor is missing")
    else:
        partial_rotary_factor = _num(raw_prf, f"{where}.partial_rotary_factor")
    rotary_f = head_dim * partial_rotary_factor
    if rotary_f <= 0.0 or rotary_f > head_dim or rotary_f != math.trunc(rotary_f):
        raise ConfigRefused(
            f"{where}: head_dim ({head_dim}) * partial_rotary_factor ({partial_rotary_factor}) = "
            f"{rotary_f} is not a positive whole number <= head_dim"
        )
    rotary_dim = int(rotary_f)
    if rotary_dim % 2 != 0:
        raise ConfigRefused(f"{where}: rotary_dim ({rotary_dim}) must be even")

    if "rms_norm_eps" not in tc:
        if require_rope_and_norm:
            raise ConfigRefused(f"{where}.rms_norm_eps is missing")
        rms_norm_eps = 1e-6
    else:
        rms_norm_eps = _num(tc["rms_norm_eps"], f"{where}.rms_norm_eps")
        if rms_norm_eps <= 0.0:
            raise ConfigRefused(f"{where}.rms_norm_eps must be positive, got {rms_norm_eps}")

    max_pos: int | None = None
    if "max_position_embeddings" in tc and tc["max_position_embeddings"] is not None:
        max_pos = _pos_int(tc, "max_position_embeddings", where)

    return QwenDecoderConfig(
        model_type=model_type,
        tower_prefix=tower_prefix,
        hidden_size=hidden,
        intermediate_size=intermediate,
        vocab_size=vocab,
        layer_types=layer_types,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        attn_output_gate=attn_output_gate,
        tie_word_embeddings=tie_word_embeddings,
        zero_centered_rmsnorm=zero_centered_rmsnorm,
        gdn_key_heads=gdn_key_heads,
        gdn_value_heads=gdn_value_heads,
        gdn_key_dim=gdn_key_dim,
        gdn_value_dim=gdn_value_dim,
        conv_kernel=conv_kernel,
        mamba_ssm_dtype=mamba_ssm_dtype,
        max_position_embeddings=max_pos,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        reserved_token_ids=tuple(reserved),
    )
