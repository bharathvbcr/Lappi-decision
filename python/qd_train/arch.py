"""Fail-closed dense-only model architecture contract shared across Python modules.

Supports exactly two dense model families:
- ``qwen3_5_hybrid``: Qwen 3.5 hybrid GDN + full-attention conditional-generation checkpoints
  (e.g., ``Qwen/Qwen3.5-2B-Base``) with nested ``text_config``.
- ``qwen3_dense``: Pure dense Qwen 3 causal-LM checkpoints (e.g., ``Qwen/Qwen3-8B``) with flat
  top-level config fields.

Any sparse or Mixture-of-Experts (MoE) configuration -- whether declared via ``model_type``,
``architectures``, ``num_experts``, ``num_experts_per_tok``, ``moe_intermediate_size``, or
``decoder_sparse_step`` -- is refused fail-closed before any GPU allocation or weight loading.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

__all__ = [
    "DENSE_TEXT_PREFIX",
    "HYBRID_TEXT_PREFIX",
    "LM_HEAD_KEY",
    "MODEL_FAMILY_QWEN3_5_HYBRID",
    "MODEL_FAMILY_QWEN3_DENSE",
    "SUPPORTED_MODEL_FAMILIES",
    "ArchitectureRefused",
    "infer_model_family_from_id",
    "validate_dense_config",
    "validate_dense_config_file",
]

MODEL_FAMILY_QWEN3_5_HYBRID: Final[str] = "qwen3_5_hybrid"
MODEL_FAMILY_QWEN3_DENSE: Final[str] = "qwen3_dense"
SUPPORTED_MODEL_FAMILIES: Final[tuple[str, ...]] = (
    MODEL_FAMILY_QWEN3_5_HYBRID,
    MODEL_FAMILY_QWEN3_DENSE,
)

HYBRID_TEXT_PREFIX: Final[str] = "model.language_model."
DENSE_TEXT_PREFIX: Final[str] = "model."
LM_HEAD_KEY: Final[str] = "lm_head.weight"

_HYBRID_MODEL_TYPES: Final[frozenset[str]] = frozenset({"qwen3_5", "qwen3_5_text"})
_DENSE_MODEL_TYPES: Final[frozenset[str]] = frozenset({"qwen3"})
_HYBRID_ARCHITECTURES: Final[frozenset[str]] = frozenset(
    {"Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM", "Qwen3_5TextModel"}
)
_DENSE_ARCHITECTURES: Final[frozenset[str]] = frozenset({"Qwen3ForCausalLM", "Qwen3Model"})
_MOE_FIELDS: Final[tuple[str, ...]] = (
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "decoder_sparse_step",
)


class ArchitectureRefused(ValueError):
    """Raised when a model config is sparse/MoE, unknown, or structurally inconsistent."""


def _is_positive_int_or_float(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    if isinstance(value, float):
        return value > 0.0
    return False


def _reject_moe_fields(obj: Mapping[str, Any], *, scope: str, where: str) -> None:
    for field in _MOE_FIELDS:
        if field not in obj:
            continue
        value = obj[field]
        if value is None:
            continue
        if _is_positive_int_or_float(value):
            raise ArchitectureRefused(
                f"{where}: sparse/MoE config refused ({scope}.{field}={value!r}); "
                "only dense Qwen3 and Qwen3.5 models are supported"
            )
        if not (isinstance(value, int) and not isinstance(value, bool) and value == 0):
            raise ArchitectureRefused(
                f"{where}: invalid sparse/MoE indicator {scope}.{field}={value!r}; "
                "failing closed"
            )


def _check_architectures(
    obj: Mapping[str, Any],
    *,
    allowed: frozenset[str],
    family: str,
    where: str,
) -> None:
    archs = obj.get("architectures")
    if archs is None:
        return
    if not isinstance(archs, list) or not archs or not all(isinstance(a, str) for a in archs):
        raise ArchitectureRefused(
            f"{where}: architectures must be a non-empty list of strings, got {archs!r}"
        )
    for arch in archs:
        lower = arch.lower()
        if "moe" in lower or "sparse" in lower:
            raise ArchitectureRefused(
                f"{where}: sparse/MoE architecture {arch!r} is refused; "
                "only dense Qwen3 and Qwen3.5 models are supported"
            )
        if arch not in allowed:
            raise ArchitectureRefused(
                f"{where}: architecture {arch!r} is not permitted for family {family!r} "
                f"(allowed: {sorted(allowed)})"
            )


def validate_dense_config(
    config: Mapping[str, Any],
    *,
    where: str = "config.json",
    allow_legacy_nested_hybrid: bool = False,
) -> str:
    """Validate a parsed ``config.json`` dict fail-closed and return its model family.

    Inspects ``model_type``, ``architectures``, ``num_experts``, ``num_experts_per_tok``,
    ``moe_intermediate_size``, and ``decoder_sparse_step`` on both top-level and nested
    ``text_config`` objects.
    """
    if not isinstance(config, Mapping):
        raise ArchitectureRefused(
            f"{where}: config.json must be a JSON object, got {type(config).__name__}"
        )

    _reject_moe_fields(config, scope="config", where=where)
    text_cfg = config.get("text_config")
    if text_cfg is not None:
        if not isinstance(text_cfg, Mapping):
            raise ArchitectureRefused(
                f"{where}: text_config must be a JSON object, got {type(text_cfg).__name__}"
            )
        _reject_moe_fields(text_cfg, scope="text_config", where=where)

    model_type = config.get("model_type")
    if (
        allow_legacy_nested_hybrid
        and model_type is None
        and config.get("architectures") is None
        and isinstance(text_cfg, Mapping)
    ):
        sub_type = text_cfg.get("model_type")
        if sub_type is not None and (
            not isinstance(sub_type, str) or sub_type not in _HYBRID_MODEL_TYPES
        ):
            raise ArchitectureRefused(
                f"{where}: unsupported text_config.model_type {sub_type!r}; "
                "only dense Qwen3 and Qwen3.5 models are supported"
            )
        _check_architectures(
            text_cfg,
            allowed=_HYBRID_ARCHITECTURES,
            family=MODEL_FAMILY_QWEN3_5_HYBRID,
            where=where,
        )
        return MODEL_FAMILY_QWEN3_5_HYBRID

    if not isinstance(model_type, str) or not model_type.strip():
        raise ArchitectureRefused(
            f"{where}: config.json missing string model_type; failing closed"
        )
    if "moe" in model_type.lower() or "sparse" in model_type.lower():
        raise ArchitectureRefused(
            f"{where}: sparse/MoE model_type {model_type!r} is refused; "
            "only dense Qwen3 and Qwen3.5 models are supported"
        )

    if model_type in _HYBRID_MODEL_TYPES:
        family = MODEL_FAMILY_QWEN3_5_HYBRID
        allowed_archs = _HYBRID_ARCHITECTURES
        if isinstance(text_cfg, Mapping):
            sub_type = text_cfg.get("model_type")
            if sub_type is not None:
                if not isinstance(sub_type, str):
                    raise ArchitectureRefused(
                        f"{where}: text_config.model_type must be a string, got {sub_type!r}"
                    )
                if "moe" in sub_type.lower() or "sparse" in sub_type.lower():
                    raise ArchitectureRefused(
                        f"{where}: sparse/MoE text_config.model_type {sub_type!r} is refused"
                    )
                if sub_type not in _HYBRID_MODEL_TYPES:
                    raise ArchitectureRefused(
                        f"{where}: text_config.model_type {sub_type!r} is incompatible with "
                        f"family {family!r}"
                    )
    elif model_type in _DENSE_MODEL_TYPES:
        family = MODEL_FAMILY_QWEN3_DENSE
        allowed_archs = _DENSE_ARCHITECTURES
        if text_cfg is not None:
            raise ArchitectureRefused(
                f"{where}: pure dense qwen3 config must be flat (unexpected text_config)"
            )
    else:
        raise ArchitectureRefused(
            f"{where}: unsupported model_type {model_type!r}; expected one of "
            f"{sorted(_HYBRID_MODEL_TYPES | _DENSE_MODEL_TYPES)}"
        )

    _check_architectures(config, allowed=allowed_archs, family=family, where=where)
    if isinstance(text_cfg, Mapping):
        _check_architectures(text_cfg, allowed=allowed_archs, family=family, where=where)

    return family


def validate_dense_config_file(path: Path) -> tuple[str, dict[str, Any]]:
    """Read and validate a ``config.json`` file, returning ``(family, parsed_config)``."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArchitectureRefused(f"{path}: unreadable config.json: {exc}") from exc
    if not isinstance(raw, dict):
        raise ArchitectureRefused(f"{path}: config.json must be a JSON object")
    family = validate_dense_config(raw, where=str(path))
    return family, raw


def infer_model_family_from_id(model_id: str) -> str:
    """Infer model family from a HuggingFace model identifier, failing closed on MoE/unknown."""
    lower = model_id.lower()
    if "moe" in lower or "-a3b" in lower or "-a22b" in lower or "sparse" in lower:
        raise ArchitectureRefused(
            f"model {model_id!r} appears to be a sparse/MoE model and is refused by the "
            "dense-only gate"
        )
    if "qwen3.5" in lower or "qwen3_5" in lower:
        return MODEL_FAMILY_QWEN3_5_HYBRID
    if "qwen3" in lower:
        return MODEL_FAMILY_QWEN3_DENSE
    raise ArchitectureRefused(
        f"cannot determine dense model family for {model_id!r}; expected Qwen3.5 or dense Qwen3"
    )
