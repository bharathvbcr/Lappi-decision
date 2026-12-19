"""The real Qwen3.5-2B text tower: constructed from the checkpoint, remapped, checkpointed.

Nothing in this repository had ever constructed the model it exists to train. The only
``from_pretrained`` was ``stack/verify_fast_path.py:174``, a readiness gate; every caller of
[`qd_train.fused_ce.fused_linear_cross_entropy`] built a toy model inside the caller, and
``tools/real_ft_run.py`` says so in as many words -- *"what this tool supplies is a randomly-
initialised backbone"*. This module is the backbone, and it is the canonical owner: a second
construction of the text tower somewhere else is a second set of assumptions about which 320
tensors are the model.

## Which 320 tensors, and why the text-only config wins

The checkpoint's top-level config is ``Qwen3_5ForConditionalGeneration``. Its tensors divide
into exactly three prefixes -- ``model.language_model.`` (320), ``model.visual.`` (297) and
``mtp.`` (15) -- and only the first is trained here.

There were two honest ways to get it. Load the whole conditional-generation model and take
``.model.language_model``, or build a ``Qwen3_5TextModel`` from ``config.text_config`` and
load the text tensors into it. **The second is what this module does, because the key sets
are a bijection and that is a checkable claim rather than an argument.** Measured 2026-09-20
against transformers 5.12.1 and snapshot ``b1485b2f``: ``Qwen3_5TextModel(text_config)`` has
320 ``state_dict`` entries, the checkpoint has 320 ``model.language_model.*`` tensors, and
with the prefix stripped there are **0 keys missing, 0 extra and 0 shape mismatches**. The
first route would allocate the vision tower's 331,416,576 parameters and the MTP block's
60,828,160 -- 785 MB of bf16 -- in order to drop them, and would let a load succeed while
quietly holding a model this repository never trains.

[`load_text_tower`] re-checks the bijection on every load rather than trusting this
paragraph. A snapshot whose key set differs is refused, with both differences named: that is
the check that catches a re-download, a different revision, or a transformers upgrade that
renames a tensor. The alternative -- ``strict=False`` -- is how a model trains with randomly
initialised layers and a loss curve that looks merely disappointing.

## The head is the embedding, and it is not created twice

``Qwen3_5TextModel.get_output_embeddings()`` returns ``None``: a base tower has no LM head,
and the checkpoint has no ``lm_head`` key either, because ``tie_word_embeddings`` is true.
[`load_text_tower`] checks both rather than assuming them, and refuses a checkpoint whose
head is untied (Qwen3.5-9B-Base's is): its ``lm_head`` would otherwise be dropped on load
and the embedding trained in its place.
So the output head **is** ``embed_tokens.weight``, ``[V, H]`` -- which is exactly the
``weight`` argument [`qd_train.fused_ce.fused_linear_cross_entropy`] takes, untransposed.
This module therefore never constructs an ``nn.Linear`` head. Constructing one would double
the 508,559,360-parameter embedding that [`qd_train.remap`] exists to shrink, and the two
copies would then drift apart under training with nothing reporting it.

That is also why the remap is applied through [`qd_train.remap.apply_remap_to_model`] rather
than by slicing here: it already detects the tie by two independent signals and says which
one it believed. On this model it takes the ``out_head is None`` branch, which is correct
and is *not* the same as "there was no tie" -- the tie is total, because there is one tensor.
[`remap_text_tower`] then verifies the slice **in both directions over every kept row**,
because a tied embedding sliced wrong trains the wrong rows and no loss curve shows it.

## Gradient checkpointing is a decision, not a default

Without it one row of the 34,522-token bucket needs 108.15 GB against a 96 GB GH200; with
per-layer checkpointing that bucket fits at 8 rows. It did not exist anywhere in this
repository, and a rented GH200 is running.

So ``gradient_checkpointing`` is a **required** keyword on [`load_text_tower`] -- there is
no default to forget -- and turning it off emits a [`GradientCheckpointingDisabled`] warning
carrying the arithmetic. Enabling it is *verified* rather than assumed: transformers 5.12.1
implements it by way of ``GradientCheckpointingLayer.__call__``, gated on
``self.gradient_checkpointing and self.training``, and ``modeling_qwen3_5.py`` contains no
``_gradient_checkpointing_func`` call of its own. That is a mechanism inherited from a base
class, which a future version can drop while ``supports_gradient_checkpointing`` stays
``True``. [`load_text_tower`] reads the flag back off every decoder layer and refuses when
any of them did not take it.

Measurement, not belief: [`saved_activation_bytes`] counts what the autograd graph actually
retains, via ``torch.autograd.graph.saved_tensors_hooks``. It is exact, it needs no CUDA,
and it is the quantity checkpointing reduces. On an 8-layer tiny tower at ``[2, 128]``,
measured on this host: **1074 saved tensors / 32,463,552 bytes off, 14 tensors / 724,224
bytes on** -- a 97.8% reduction. ``test_backbone.py`` re-measures it rather than quoting it.

## The optimizer precision is still unmade, and this module keeps it that way

``python/qd_train/memory.py`` computes all four cells of the fp32-master / vocabulary grid
and hardcodes none. Neither does this: [`load_text_tower`] takes an
[`qd_train.memory.OptimizerSpec`] with **no default**, so every caller states which recipe
its budget describes. A default here would silently pick one of the four and report it as
the number.

## What this module does not do

It does not open training data. Rule 3's door is on the data path --
[`qd_train.artifacts.assert_shard_trainable`] and
[`qd_train.data_access.assert_path_not_held_out`] -- and [`QwenDecisionStep`] receives
``Batch`` objects that a reader already took through it. Adding a third check here over a
path this module never reads would be a check that cannot fire, which is worse than none.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from .artifacts import Batch, RemapTable

try:
    from .fused_ce import fused_linear_cross_entropy
    from .heads import SpanPointerHead, plan_span_batch
except ModuleNotFoundError as exc:  # pragma: no cover - torch-free config/index inspection only
    # Only a missing torch makes this module torch-free; any other missing module is a broken
    # install and must not import quietly with the training entry points set to None.
    if exc.name != "torch":
        raise
    fused_linear_cross_entropy = None  # type: ignore[assignment]
    SpanPointerHead = None  # type: ignore[assignment,misc]
    plan_span_batch = None  # type: ignore[assignment]
from .memory import (
    BYTES_PER_ELEMENT,
    DENSE_TEXT_PREFIX,
    FLAT_TEXT_PREFIX,
    QWEN3_5_2B_TEXT,
    TEXT_PREFIX,
    ActivationModel,
    CheckpointRefused,
    ModelSpec,
    OptimizerSpec,
    StepFootprint,
    checkpoint_tensor_index,
    estimate_scoring,
    estimate_step,
    head_is_tied,
    validate_config_keys,
    validate_dense_model_config,
)
from .optim import DEFAULT_BETA2, apply_lr, build_optimizer, layerwise_param_groups
from .qwen_config import (
    LM_HEAD_TENSOR,
    ConfigRefused,
    parse_qwen_config_file,
)
from .remap import RemapApplication, apply_remap_to_model
from .trainer import TRAIN_ATTENTION_MASKS, ScoreSupervision, Supervision

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

__all__ = [
    "DENSE_TEXT_PREFIX",
    "FLAT_TEXT_PREFIX",
    "MAX_TEXT_TENSORS",
    "TEXT_PREFIX",
    "BackboneContractViolation",
    "GradientCheckpointingDisabled",
    "NoulWeight",
    "QwenDecisionStep",
    "TextTower",
    "coral_ordinal_loss",
    "footprint_at",
    "load_text_tower",
    "noul_weight_mask",
    "remap_text_tower",
    "revive_tensors",
    "saved_activation_bytes",
    "text_tensor_index",
    "validate_backbone_config",
]

#: A bound on the header scan. The real checkpoint has 320 text tensors; anything an order
#: of magnitude past that is a different model, and an unbounded loop over a header this
#: code did not write is the fan-out ``CLAUDE.md`` asks to bound.
MAX_TEXT_TENSORS: Final[int] = 4096
_HEAD_PREFIX: Final[str] = "lm_head."


class BackboneContractViolation(Exception):
    """The checkpoint, the model class and this module do not agree about the text tower."""


class GradientCheckpointingDisabled(UserWarning):
    """Raised as a warning when a tower is built without per-layer gradient checkpointing.

    A warning class of its own so a caller that genuinely wants it off can silence exactly
    this and stay loud about everything else -- and so a test can assert it was emitted.
    """


def coral_ordinal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cumulative CORAL-style ordinal binary cross-entropy loss for ``SLOT_SCORE``.

    ``logits`` has shape ``[N, K + 1]`` over ``K`` ordered score levels ``0..K-1`` followed
    by the ``noul`` abstention row at index ``K``. ``targets`` has shape ``[N]`` with integer
    class indices in ``0..K``:

    * For an ordinal gold ``y < K``: cumulative targets are ``1`` for ``j <= y`` and ``0``
      for ``j > y``, with the ``noul`` target set to ``0``.
    * For ``noul`` (``y == K``): all ``K`` ordinal cumulative targets are ``0`` and the
      ``noul`` target is ``1``.
    """
    import torch
    import torch.nn.functional as F

    if logits.ndim != 2 or logits.shape[1] < 2:
        raise BackboneContractViolation(
            f"coral_ordinal_loss expects [N, K + 1] logits with K >= 1, got {tuple(logits.shape)}"
        )
    n, cols = logits.shape
    if targets.shape != (n,):
        raise BackboneContractViolation(
            f"coral_ordinal_loss targets must have shape ({n},), got {tuple(targets.shape)}"
        )
    if n == 0:
        raise BackboneContractViolation("coral_ordinal_loss requires at least one row")
    k = cols - 1
    if bool((targets < 0).any()) or bool((targets > k).any()):
        raise BackboneContractViolation(f"coral_ordinal_loss targets must lie in 0..{k}")
    is_noul = targets == k
    col_idx = torch.arange(k, device=logits.device).unsqueeze(0)
    ord_targets = (col_idx <= targets.unsqueeze(1)) & (~is_noul.unsqueeze(1))
    cum_targets = torch.cat([ord_targets, is_noul.unsqueeze(1)], dim=1).to(dtype=torch.float32)
    per_row = F.binary_cross_entropy_with_logits(
        logits.float(), cum_targets, reduction="none"
    ).mean(dim=1)
    if weights is not None:
        if weights.shape != (n,):
            raise BackboneContractViolation(
                f"coral_ordinal_loss weights must have shape ({n},), got {tuple(weights.shape)}"
            )
        w = weights.float()
        return (per_row * w).sum() / w.sum().clamp_min(1e-12)
    return per_row.mean()


# --- reading the checkpoint's own header ---------------------------------------------------


def _checkpoint_index(snapshot: Path) -> dict[str, tuple[Path, tuple[int, ...]]]:
    """``qd_train.memory.checkpoint_tensor_index``, refused in this module's terms."""
    try:
        return checkpoint_tensor_index(snapshot)
    except CheckpointRefused as exc:
        raise BackboneContractViolation(str(exc)) from exc


def _text_prefix_for_config(raw_config: Mapping[str, Any]) -> str:
    """``TEXT_PREFIX`` for nested configs, ``FLAT_TEXT_PREFIX`` for flat causal-LM configs."""
    return TEXT_PREFIX if isinstance(raw_config.get("text_config"), Mapping) else FLAT_TEXT_PREFIX


def _layer_types(config: Any) -> list[str]:
    """Per-layer attention kinds; pure dense configs omit ``layer_types`` (all full attention)."""
    types = getattr(config, "layer_types", None)
    if types:
        return list(types)
    return ["full_attention"] * int(config.num_hidden_layers)


def validate_backbone_config(snapshot: Path) -> tuple[str, dict[str, Any]]:
    """Read and validate ``snapshot / 'config.json'`` fail-closed before loading weights.

    Returns ``(family, raw_config)`` where ``family`` is ``"qwen3"`` or ``"qwen3_5"``.
    Raises :class:`BackboneContractViolation` on unknown keys, sparse MoE keys
    (``num_experts``, ``moe_intermediate_size``, ``decoder_sparse_step``), or unsupported
    architectures.
    """
    snapshot = Path(snapshot)
    try:
        raw_config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        family = validate_config_keys(raw_config, where=str(snapshot))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, CheckpointRefused) as exc:
        raise BackboneContractViolation(str(exc)) from exc
    return family, raw_config


def text_tensor_index(
    snapshot: Path, *, prefix: str | None = None
) -> dict[str, tuple[Path, tuple[int, ...]]]:
    """Every text-tower tensor in ``snapshot``, keyed by its name with its text prefix gone.

    When ``config.json`` is present in ``snapshot``, it is validated through the shared
    fail-closed allowlist ([`qd_train.qwen_config.parse_qwen_config_file`]) first, resolving
    the tower prefix (``"model.language_model."`` for wrapped Qwen 3.5 or ``"model."`` for
    flat Qwen 3 / Qwen 3.5 text configs) and refusing unknown or sparse MoE keys.

    The value carries the shard it lives in and its shape, so a caller can check the shape
    the file states against the shape the model wants without loading either.

    Names are returned *without* the prefix because that is the form
    ``Qwen3_5TextModel.state_dict()`` and ``Qwen3Model.state_dict()`` use; keeping the raw
    name would make every comparison downstream restate the prefix, and a restated constant
    is one that can drift. When ``prefix`` is omitted, inspects ``config.json`` (if present)
    to select [`DENSE_TEXT_PREFIX`] (``"model."``) for pure dense ``"qwen3"`` checkpoints and
    [`TEXT_PREFIX`] (``"model.language_model."``) for Qwen 3.5 hybrid checkpoints.
    """
    snapshot = Path(snapshot)
    if prefix is None:
        prefix = TEXT_PREFIX
        cfg_path = snapshot / "config.json"
        if cfg_path.is_file():
            try:
                prefix = parse_qwen_config_file(cfg_path).tower_prefix
            except ConfigRefused as exc:
                raise BackboneContractViolation(str(exc)) from exc
    return _text_tensors(_checkpoint_index(snapshot), snapshot, prefix=prefix)


def _text_tensors(
    full: Mapping[str, tuple[Path, tuple[int, ...]]],
    snapshot: Path,
    *,
    prefix: str = TEXT_PREFIX,
) -> dict[str, tuple[Path, tuple[int, ...]]]:
    index: dict[str, tuple[Path, tuple[int, ...]]] = {}
    for name, (shard, shape) in full.items():
        if not name.startswith(prefix):
            continue
        if len(index) >= MAX_TEXT_TENSORS:
            raise BackboneContractViolation(
                f"{snapshot}: more than {MAX_TEXT_TENSORS} tensors under {prefix!r}. "
                "The real checkpoint has at most a few hundred; this is a different model."
            )
        index[name[len(prefix) :]] = (shard, shape)
    if not index:
        raise BackboneContractViolation(
            f"{snapshot}: no tensor is named {prefix!r}*. Either this is not a "
            "supported Qwen checkpoint, or the text tower is stored under a "
            "prefix this module has not seen. Refusing rather than loading nothing."
        )
    return index


# --- the tower -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextTower:
    """A loaded text tower and every number a ledger row wants about the load.

    ``model`` is a ``Qwen3_5TextModel``. It is typed as ``Any`` because transformers is the
    optional ``mac`` extra and importing the class at module scope would make this file
    unimportable in the repo venv, where the torch-free half of the suite runs.
    """

    model: Any
    snapshot: Path
    spec: ModelSpec
    n_tensors_loaded: int
    vocab_size: int
    hidden_size: int
    gradient_checkpointing: bool
    dtype: str
    device: str
    #: Which attention kernel ran, resolved rather than assumed. Until it was passed, this
    #: was whatever ``transformers`` picked: `sdpa` on both hosts today, but the two hosts
    #: are on different versions (5.12.1 here, 5.17.0 on the GH200) and a library upgrade or
    #: an installed `flash_attn` moves it without moving anything a ledger row records.
    attn_implementation: str
    optimizer: OptimizerSpec
    footprint: StepFootprint
    remap: RemapApplication | None = None
    #: Decoder layers that run WITHOUT activation checkpointing although
    #: ``gradient_checkpointing`` is on -- selective checkpointing, read back off the layers.
    #: Empty, the default, is every layer checkpointed: the policy every earlier run used.
    checkpoint_skip_layers: tuple[int, ...] = ()
    #: The kernels the linear-attention layers actually bound, read off transformers' own
    #: dispatch rather than assumed: fla's Triton ``chunk_gated_delta_rule`` or the torch
    #: reference fallback, which transformers itself puts at more than an order of magnitude
    #: slower. A row that does not say which ran cannot be compared with one that does.
    linear_attention_kernels: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: ``False`` for a tower that will only be scored: its [`footprint`] is the scoring one
    #: (weights + no-grad activations + the logit slab) and a [`QwenDecisionStep`] over it
    #: builds no optimizer. ``optimizer`` is still validated at load, and still names the
    #: recipe the weights were trained under; it is never built.
    training: bool = True
    #: Separate untied output head (``torch.nn.Linear(hidden_size, vocab_size, bias=False)``)
    #: for dense checkpoints whose ``lm_head.weight`` is not tied to ``embed_tokens.weight``
    #: (such as Qwen3-8B). ``None`` for tied towers where the embedding *is* the output head.
    output_head: Any = None

    @property
    def lm_head_weight(self) -> torch.Tensor:
        """``[V, H]`` -- the untied ``lm_head.weight`` when present, else the tied embedding.

        Handed straight to [`qd_train.fused_ce.fused_linear_cross_entropy`] as its
        ``weight``.
        """
        if self.output_head is not None:
            return self.output_head.weight
        return self.model.get_input_embeddings().weight

    def to_json(self) -> dict[str, Any]:
        return {
            "snapshot": str(self.snapshot),
            "model": self.spec.name,
            "n_tensors_loaded": self.n_tensors_loaded,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "gradient_checkpointing": self.gradient_checkpointing,
            "dtype": self.dtype,
            "device": self.device,
            "trainable_params": self.footprint.trainable_params,
            "footprint_total_bytes": self.footprint.total_bytes,
            "footprint_provenance": self.footprint.provenance,
            "remap": None if self.remap is None else self.remap.to_json(),
            "linear_attention_kernels": dict(self.linear_attention_kernels),
            # Only when scoring, so a training tower describes itself as it always did.
            **({} if self.training else {"training": False}),
            # Only when on, so a tower checkpointed everywhere describes itself as before.
            **(
                {"checkpoint_skip_layers": list(self.checkpoint_skip_layers)}
                if self.checkpoint_skip_layers else {}
            ),
        }


def _evenly_spaced(n: int, pool: list[int]) -> list[int]:
    """``n`` of ``pool``: the centre of each of ``n`` equal strata."""
    return [pool[(2 * i + 1) * len(pool) // (2 * n)] for i in range(n)] if n else []


def uncheckpointed_layers(n_skip: int, layer_types: list[str]) -> tuple[int, ...]:
    """The ``n_skip`` decoder layers selective checkpointing leaves un-checkpointed.

    Full-attention layers first, then linear-attention layers, each evenly spaced within its
    kind -- a pure function of ``n_skip`` and the config's ``layer_types``, so a recipe that
    records ``n_skip`` names the layers too. Full-attention first because that is where the
    recompute is dearest per byte kept: measured on the GH200 at 4 x 8,441 tokens
    (2026-10-01, tools/perf_step.py), leaving a full-attention layer un-checkpointed saved
    about 31 ms/step for 4.3 GiB, a linear-attention layer about 10 ms for 3.5 GiB.
    """
    if not isinstance(n_skip, int) or isinstance(n_skip, bool) or n_skip < 0:
        raise ValueError(f"n_skip must be a non-negative int, got {n_skip!r}")
    if n_skip > len(layer_types):
        raise ValueError(f"cannot skip {n_skip} of {len(layer_types)} layers")
    full = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    rest = [i for i, t in enumerate(layer_types) if t != "full_attention"]
    if n_skip <= len(full):
        return tuple(sorted(_evenly_spaced(n_skip, full)))
    return tuple(sorted(full + _evenly_spaced(n_skip - len(full), rest)))


def activation_model(
    *, gradient_checkpointing: bool, skip_layers: tuple[int, ...], layer_types: list[str]
) -> ActivationModel:
    """The one place a tower's checkpointing policy becomes ``memory.ActivationModel``."""
    if not gradient_checkpointing:
        if skip_layers:
            raise BackboneContractViolation(
                "checkpoint_skip_layers names layers to leave un-checkpointed, and with "
                "gradient_checkpointing off every layer already is; refusing the pair"
            )
        return ActivationModel(recompute="none")
    kinds = [layer_types[i] for i in skip_layers]
    unknown = sorted({k for k in kinds} - {"linear_attention", "full_attention"})
    if unknown:
        raise BackboneContractViolation(
            f"layer kind(s) {unknown} have no activation model; the budget cannot price them"
        )
    return ActivationModel(
        recompute="full",
        retained_linear_layers=kinds.count("linear_attention"),
        retained_full_layers=kinds.count("full_attention"),
    )


def _verify_checkpointing_took(
    model: Any, *, enabled: bool, skip_layers: tuple[int, ...] = ()
) -> None:
    """Read the flag back off every decoder layer. Refuse a request that did not take.

    transformers 5.12.1 implements checkpointing in ``GradientCheckpointingLayer.__call__``,
    which ``Qwen3_5DecoderLayer`` inherits; ``modeling_qwen3_5.py`` has no call of its own.
    A version that drops the base class would leave ``supports_gradient_checkpointing`` true,
    ``gradient_checkpointing_enable()`` silent, and every activation retained -- an OOM on
    the rented card, hours in, with the flag reading ``True`` the whole time.
    """
    layers = getattr(model, "layers", None)
    if layers is None:
        raise BackboneContractViolation(
            f"{type(model).__name__} exposes no `.layers`, so whether gradient checkpointing "
            "took effect cannot be read back. Refusing: an unverified checkpointing flag is "
            "the one that costs a rented card."
        )
    skip = set(skip_layers)
    out_of_range = sorted(i for i in skip if not 0 <= i < len(layers))
    if out_of_range:
        raise BackboneContractViolation(
            f"checkpoint_skip_layers {out_of_range} name no layer of {len(layers)}"
        )
    # Per layer: a selective request is verified layer by layer, so one that reached the
    # wrong layers fails here exactly as one that reached none does.
    disagreed = [
        i for i, layer in enumerate(layers)
        if bool(layer.gradient_checkpointing) != (enabled and i not in skip)
    ]
    if disagreed:
        raise BackboneContractViolation(
            f"gradient_checkpointing was requested {enabled} "
            f"(un-checkpointed: {sorted(skip)}) but layer(s) "
            f"{disagreed[:16]} of {len(layers)} report the opposite. "
            "transformers implements this through "
            "GradientCheckpointingLayer.__call__, which Qwen3_5DecoderLayer inherits rather "
            "than defines; a version that changed that would fail exactly here. The flag was "
            "not believed, which is why this is an error and not a log line."
        )


def _verify_spec_describes(spec: ModelSpec, *, model: Any, config: Any, tied: bool) -> None:
    """Refuse a memory spec that describes a different model than the one just loaded.

    ``spec`` defaults to [`qd_train.memory.QWEN3_5_2B_TEXT`], which is right for the real
    checkpoint and wrong for anything else. Without this check a caller loading any other
    tower would receive a ``StepFootprint`` describing the 2B model -- a budget that reads
    exactly like a checked one and refers to a model nobody loaded.

    Every architecture number the arithmetic is built on is compared: hidden and MLP sizes,
    layer counts, attention and linear-attention heads (key *and* value, which differ on the
    4B and 9B), whether the query carries a gate (read off ``q_proj``'s shape, because
    transformers 5.12.1's config does not carry the flag), the vocabulary, and whether the
    head is the embedding (``tied``, decided from the config and the storage by
    [`qd_train.memory.head_is_tied`]). The comparison used to be four numbers, so a
    2B-shaped head count on a 4B tower passed. ``params_total`` is not re-derived here --
    ``ModelSpec`` documents it as measured from the checkpoint, and recomputing it would be
    the second opinion that module deliberately refuses to hold.
    """
    layer_types = _layer_types(config)
    n_full = sum(1 for t in layer_types if t == "full_attention")
    n_linear = sum(1 for t in layer_types if t == "linear_attention")
    q_heads = int(config.num_attention_heads)
    raw_head_dim = getattr(config, "head_dim", None)
    head_dim = int(raw_head_dim) if raw_head_dim is not None else int(config.hidden_size) // q_heads
    observed: dict[str, object] = {
        "hidden_size": int(config.hidden_size),
        "intermediate_size": int(config.intermediate_size),
        "vocab_size": int(config.vocab_size),
        "n_full_attention_layers": n_full,
        "n_linear_attention_layers": n_linear,
        "q_heads": q_heads,
        "kv_heads": int(config.num_key_value_heads),
        "head_dim": head_dim,
        "linear_heads": int(config.linear_num_key_heads) if n_linear else 0,
        "linear_head_dim": int(config.linear_key_head_dim) if n_linear else 0,
        "linear_value_heads": int(config.linear_num_value_heads) if n_linear else 0,
        "linear_value_head_dim": int(config.linear_value_head_dim) if n_linear else 0,
        "tied_embedding": tied,
    }
    if n_full:
        first_full = layer_types.index("full_attention")
        q_rows = int(model.layers[first_full].self_attn.q_proj.weight.shape[0])
        observed["attn_output_gate"] = q_rows == 2 * q_heads * head_dim
    disagreements = {
        field: (getattr(spec, field), value)
        for field, value in observed.items()
        if getattr(spec, field) != value
    }
    if disagreements:
        detail = ", ".join(
            f"{field}: spec says {want}, this model is {got}"
            for field, (want, got) in sorted(disagreements.items())
        )
        raise BackboneContractViolation(
            f"the memory spec {spec.name!r} does not describe the tower that was loaded "
            f"({detail}). The footprint would be arithmetic about a different model, which "
            "is indistinguishable in a report from a budget that was checked. Pass a "
            "ModelSpec matching this checkpoint."
        )


def load_text_tower(
    snapshot: str | Path,
    *,
    gradient_checkpointing: bool,
    optimizer: OptimizerSpec,
    attn_implementation: str,
    device: str = "cpu",
    dtype: str = "bf16",
    rows: int = 1,
    width: int = 34_522,
    spec: ModelSpec = QWEN3_5_2B_TEXT,
    config_overrides: Mapping[str, Any] | None = None,
    checkpoint_skip_layers: int = 0,
    keep_stored_dtype: Collection[str] = (),
    training: bool = True,
) -> TextTower:
    """Build the text tower from ``snapshot`` and load exactly its 320 text tensors.

    Args:
        snapshot: the local checkpoint directory -- the one whose hash is ``backbone_commit``
            in the ledger rows.
        gradient_checkpointing: **required**. There is no default because off is what every
            caller gets by accident, and off is 108.15 GB for one row of the widest bucket.
            ``False`` warns [`GradientCheckpointingDisabled`] rather than passing quietly.
        optimizer: **required**, and deliberately without a default: the fp32-master choice
            is unmade (see ``memory.py``), and defaulting it here would pick one of the four
            cells and report it as the answer.
        attn_implementation: **required**, for the third time on this function and the same
            reason. Without it the kernel is whatever ``transformers`` resolves
            ``config._attn_implementation`` to, which depends on the library version and on
            what happens to be installed -- ``sdpa`` on both of this project's hosts today,
            which run 5.12.1 and 5.17.0. A default here would be this module deciding the
            arithmetic and not recording that it had. Passed through to the config, so an
            unsupported name is refused by transformers rather than silently ignored.
        device: where the weights land. ``"cpu"`` by default, because the machine that can
            load this checkpoint is not necessarily the machine that can train on it.
        dtype: element type for the loaded weights, named as ``memory.BYTES_PER_ELEMENT``
            names them.
        rows, width: the batch shape the returned ``footprint`` describes. The default width
            is the widest real bucket, so a caller that supplies neither gets the arithmetic
            for the case that actually binds rather than for a comfortable one.
        checkpoint_skip_layers: selective checkpointing. With ``gradient_checkpointing``
            on, this many decoder layers ([`uncheckpointed_layers`]) run without it and keep
            their activations, buying back their recompute for memory the budget prices
            (``memory.ActivationModel.retained_*_layers``). Every layer's flag is read back,
            as for the all-or-nothing case. ``0``, the default, checkpoints every layer.
            Recompute replays the same kernels on the same inputs, so under
            ``torch.use_deterministic_algorithms`` the trajectory is unchanged by this.
        config_overrides: applied to the text config before construction. Present so a test
            can build a tiny tower through this same function; a production caller passes
            nothing.
        keep_stored_dtype: text-tower tensor names (without ``TEXT_PREFIX``) that stay in the
            dtype the checkpoint stores them in instead of being cast to ``dtype``. Empty by
            default, which is the v5/v6 load byte for byte. Qwen3.5-2B stores exactly 36 F32
            tensors (``linear_attn.A_log`` and ``linear_attn.norm.weight`` in each of 18 GDN
            layers); the LoRA-2B recipe keeps them f32-resident (ruling 2a), and the torch
            reference arm passes them here to match ojas's loader. A name the checkpoint does
            not hold is refused.

    Returns:
        A [`TextTower`] carrying the model and what the load measured.

    Raises:
        training: ``False`` for a tower that will only be scored. The loaded tower is the same;
            its footprint is [`memory.estimate_scoring`]'s (no gradient, optimizer state or
            master copy) and [`QwenDecisionStep`] builds no optimizer over it. ``optimizer``
            is still required and validated, and never built.
        BackboneContractViolation: if the snapshot's text key set and the model class's
            ``state_dict`` key set are not identical, in either direction or in any shape.
    """
    # `torch.optim.AdamW` keeps `exp_avg` and `exp_avg_sq` in the PARAMETER's dtype and holds
    # no fp32 master copy, which `memory.OptimizerSpec`'s docstring states and nothing
    # enforced. Passing ADAMW_FP32 (state_bytes=4) for a bf16 tower budgeted 16 B/param
    # against the 8 B/param torch actually allocates -- 28.04 GiB predicted, 14.02 GiB
    # measured on a GH200. Over-budgeting never crashes, which is why it survived; a
    # footprint that does not describe the run cannot decide whether the next one fits.
    # A compensated spec (qd_train.optim.KahanBf16AdamW) keeps fp32 moments over bf16 weights
    # by construction, so the parameter-dtype rule below does not describe it; what it needs
    # is a bf16 tower, the only dtype it keeps a compensation for.
    if optimizer.compensation_bytes and dtype != "bf16":
        raise BackboneContractViolation(
            f"optimizer spec {optimizer.name!r} keeps a bf16 compensation buffer, but this "
            f"tower loads as {dtype}. KahanBf16AdamW compensates bf16 weights only."
        )
    if not (optimizer.keeps_fp32_master or optimizer.compensation_bytes):
        state_should_be = BYTES_PER_ELEMENT[dtype]
        if optimizer.state_bytes != state_should_be:
            raise BackboneContractViolation(
                f"optimizer spec {optimizer.name!r} keeps {optimizer.state_bytes}-byte states "
                f"but this tower's parameters are {dtype} ({state_should_be} bytes each), and "
                "torch.optim.AdamW keeps exp_avg and exp_avg_sq in the parameter's own dtype "
                "with no fp32 master. The budget would describe a layout nothing builds. Pass "
                f"a spec whose state_bytes is {state_should_be} (ADAMW_BF16 for bf16, "
                "ADAMW_FP32 for fp32), or a spec with keeps_fp32_master=True, which "
                "qd_train.optim.MasterWeightAdamW now implements -- and which is the "
                "numerically correct choice for a long run, measured: at beta2=0.999 a bf16 "
                "exp_avg_sq settles at 0.5 against a true 1.0 after 383 steps and cannot "
                "recover when the gradient scale changes (tools/moment_precision.py). It "
                "costs 16 B/param against 8. That is a recipe decision, not a default to "
                "inherit, which is why nothing here picks it for you."
            )

    snapshot = Path(snapshot)
    if not snapshot.is_dir():
        raise BackboneContractViolation(f"{snapshot} is not a directory")
    try:
        # The tie is checked below against the checkpoint's storage (`head_is_tied`), which
        # names the contradiction or the untied head it found; a config-only refusal here would
        # pre-empt that with a diagnosis that cannot see the storage. Every other allowlist and
        # shape check still runs here.
        parsed_cfg = parse_qwen_config_file(snapshot / "config.json", defer_tie_check=True)
    except ConfigRefused as exc:
        raise BackboneContractViolation(str(exc)) from exc

    try:
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig
        if parsed_cfg.model_type == "qwen3":
            from transformers.models.qwen3 import Qwen3Model as _TowerCls
        else:
            from transformers.models.qwen3_5 import Qwen3_5TextModel as _TowerCls
    except ImportError as exc:  # pragma: no cover - exercised only in a torch-free env
        raise RuntimeError(
            "load_text_tower needs torch, transformers and safetensors, which are the "
            f"optional `mac` extra (pip install -e '.[mac]'): {exc}"
        ) from exc

    torch_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }.get(dtype)
    if torch_dtype is None:
        raise BackboneContractViolation(
            f"dtype={dtype!r} is not one this module loads; known: bf16, fp16, fp32. "
            "Guessing an element size would put an unchecked number in the budget."
        )

    try:
        raw_config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
        if not isinstance(raw_config, Mapping):
            raise BackboneContractViolation(f"{snapshot}: config.json must be a JSON object")
        validate_dense_model_config(raw_config, where=str(snapshot))
    except (OSError, json.JSONDecodeError, CheckpointRefused) as exc:
        raise BackboneContractViolation(str(exc)) from exc

    text_prefix = parsed_cfg.tower_prefix
    is_dense_qwen3 = parsed_cfg.model_type == "qwen3"
    model_cls: Any = _TowerCls
    full_config = AutoConfig.from_pretrained(snapshot)
    if is_dense_qwen3:
        text_config = full_config
    else:
        text_config = getattr(full_config, "text_config", None)
        if text_config is None:
            if text_prefix == FLAT_TEXT_PREFIX:
                text_config = full_config
            else:
                raise BackboneContractViolation(
                    f"{snapshot}: the config has no `text_config`. This module builds the text "
                    f"tower of a conditional-generation checkpoint; {type(full_config).__name__} "
                    "does not carry one."
                )
    for key, value in (config_overrides or {}).items():
        setattr(text_config, key, value)
    # Before either construction below, so the skeleton whose state_dict is compared against
    # the checkpoint is built the same way as the model that gets the weights. transformers
    # validates the name here and raises on one it does not implement.
    text_config._attn_implementation = attn_implementation

    full_index = _checkpoint_index(snapshot)
    index = _text_tensors(full_index, snapshot, prefix=text_prefix)
    # Check tie_word_embeddings against the checkpoint's stored lm_head.* tensors.
    try:
        tied = head_is_tied(raw_config, full_index, where=str(snapshot))
    except CheckpointRefused as exc:
        raise BackboneContractViolation(str(exc)) from exc
    if not tied and not is_dense_qwen3:
        raise BackboneContractViolation(
            f"{snapshot}: the output head is untied from the embedding (config and storage "
            "agree). This module trains the embedding as the head for qwen3_5 checkpoints and "
            "has no untied head to load the checkpoint's into; loading it would silently "
            "replace that head."
        )
    if is_dense_qwen3:
        unexpected_prefixes = sorted(
            name for name in full_index if not name.startswith((text_prefix, _HEAD_PREFIX))
        )
        if unexpected_prefixes:
            raise BackboneContractViolation(
                f"{snapshot}: dense Qwen3 checkpoint contains {len(unexpected_prefixes)} tensor(s) "
                f"outside {text_prefix!r} and {_HEAD_PREFIX!r} (first: {unexpected_prefixes[:8]}). "
                "Refusing rather than silently dropping tensors."
            )
    with torch.device("meta"):
        skeleton = model_cls(text_config)
    wanted = {name: tuple(t.shape) for name, t in skeleton.state_dict().items()}

    missing = sorted(set(wanted) - set(index))
    extra = sorted(set(index) - set(wanted))
    mismatched = [
        (name, wanted[name], index[name][1])
        for name in sorted(set(wanted) & set(index))
        if wanted[name] != index[name][1]
    ]
    if missing or extra or mismatched:
        raise BackboneContractViolation(
            f"{snapshot}: the checkpoint's {text_prefix!r} tensors and "
            f"{type(skeleton).__name__}'s state_dict are not the same set.\n"
            f"  wanted by the model, absent from the checkpoint ({len(missing)}): "
            f"{missing[:8]}\n"
            f"  in the checkpoint, unwanted by the model ({len(extra)}): {extra[:8]}\n"
            f"  present in both with different shapes ({len(mismatched)}): {mismatched[:8]}\n"
            "Loading the intersection would leave the rest randomly initialised, which is a "
            "model that trains and never says it is not the checkpoint."
        )

    head_tensors: dict[str, tuple[Path, tuple[int, ...]]] = {}
    if not tied:
        head_tensors = {
            name: entry for name, entry in full_index.items() if name.startswith(_HEAD_PREFIX)
        }
        expected_head_shape = (int(text_config.vocab_size), int(text_config.hidden_size))
        if set(head_tensors) != {LM_HEAD_TENSOR}:
            raise BackboneContractViolation(
                f"{snapshot}: untied dense checkpoint must store exactly {LM_HEAD_TENSOR!r} under "
                f"{_HEAD_PREFIX!r}, found {sorted(head_tensors)}."
            )
        actual_head_shape = head_tensors[LM_HEAD_TENSOR][1]
        if actual_head_shape != expected_head_shape:
            raise BackboneContractViolation(
                f"{snapshot}: {LM_HEAD_TENSOR!r} has shape {actual_head_shape}, expected "
                f"{expected_head_shape}."
            )

    kept = frozenset(keep_stored_dtype)
    valid_kept = set(index) | ({LM_HEAD_TENSOR} if not tied else set())
    unknown_kept = sorted(kept - valid_kept)
    if unknown_kept:
        raise BackboneContractViolation(
            f"{snapshot}: keep_stored_dtype names tensors the checkpoint does not hold: "
            f"{unknown_kept[:8]}"
        )
    model = model_cls(text_config).to(dtype=torch_dtype)
    state: dict[str, torch.Tensor] = {}
    by_shard: dict[Path, list[str]] = {}
    for short, (shard, _shape) in index.items():
        by_shard.setdefault(shard, []).append(short)
    for shard, names in by_shard.items():
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for short in names:
                stored = handle.get_tensor(text_prefix + short)
                state[short] = stored if short in kept else stored.to(torch_dtype)
    # load_state_dict copies into the parameter's existing dtype, so a kept tensor needs its
    # parameter re-typed first or the copy would cast it straight back.
    for short in kept & set(index):
        param = model.get_parameter(short)
        param.data = param.data.to(state[short].dtype)

    incompatible = model.load_state_dict(state, strict=True)
    if getattr(incompatible, "missing_keys", ()) or getattr(incompatible, "unexpected_keys", ()):
        raise BackboneContractViolation(  # pragma: no cover - strict=True raises first
            f"load_state_dict(strict=True) still reported {incompatible}"
        )
    model = model.to(device=device)

    output_head: Any = None
    if not tied:
        head_shard, _head_shape = head_tensors["lm_head.weight"]
        with safe_open(head_shard, framework="pt", device="cpu") as handle:
            stored_head = handle.get_tensor("lm_head.weight")
        head_weight = stored_head if "lm_head.weight" in kept else stored_head.to(torch_dtype)
        output_head = torch.nn.Linear(
            int(text_config.hidden_size),
            int(text_config.vocab_size),
            bias=False,
            dtype=head_weight.dtype,
        )
        output_head.load_state_dict({"weight": head_weight}, strict=True)
        output_head = output_head.to(device=device)

    model.train()
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.gradient_checkpointing_disable()
        warnings.warn(
            "gradient checkpointing is OFF for this text tower: every layer's activations "
            "are retained. Computed by qd_train.memory for the 2B at a 13,787-token remapped "
            "vocabulary, one row of the 34,522-token bucket needs 108.15 GB without it and "
            "25.85 GB with it; a 96 GB GH200 therefore admits 0 rows of that bucket off and "
            "8 rows on (87.33 GB). Off is what a caller gets by accident, so it is a "
            "warning and not a log line.",
            GradientCheckpointingDisabled,
            stacklevel=2,
        )
    layer_types = _layer_types(text_config)
    skip_layers = uncheckpointed_layers(checkpoint_skip_layers, layer_types)
    if skip_layers and not gradient_checkpointing:
        raise BackboneContractViolation(
            f"checkpoint_skip_layers={checkpoint_skip_layers} needs gradient_checkpointing "
            "on: it names the layers to leave out of a checkpointed stack"
        )
    for i in skip_layers:
        # GradientCheckpointingLayer.__call__ checkpoints iff `self.gradient_checkpointing
        # and self.training`; the flag is per layer, and it is read back below.
        model.layers[i].gradient_checkpointing = False
    _verify_checkpointing_took(
        model, enabled=gradient_checkpointing, skip_layers=skip_layers
    )

    embedding = model.get_input_embeddings().weight
    _verify_spec_describes(spec, model=model, config=text_config, tied=tied)
    footprint = _footprint(
        spec,
        rows=rows,
        width=width,
        training=training,
        optimizer=optimizer,
        dtype=dtype,
        activations=activation_model(
            gradient_checkpointing=gradient_checkpointing,
            skip_layers=skip_layers,
            layer_types=layer_types,
        ),
        vocab_size=int(embedding.shape[0]),
    )
    return TextTower(
        model=model,
        snapshot=snapshot,
        spec=spec,
        n_tensors_loaded=len(state) + (1 if output_head is not None else 0),
        vocab_size=int(embedding.shape[0]),
        hidden_size=int(embedding.shape[1]),
        gradient_checkpointing=gradient_checkpointing,
        dtype=dtype,
        # What the model resolved, not what was asked for. They agree today; asking the
        # model is what keeps the row true on the day they stop agreeing.
        attn_implementation=str(model.config._attn_implementation),
        device=str(device),
        optimizer=optimizer,
        footprint=footprint,
        checkpoint_skip_layers=skip_layers,
        linear_attention_kernels=linear_attention_kernels(model) if parsed_cfg.has_gdn else {},
        training=training,
        output_head=output_head,
    )


#: The linear-attention kernels, by the name a ``Qwen3_5GatedDeltaNet`` holds each under in
#: transformers 5.12 (an instance attribute, ``None`` when the package did not import), and
#: the module-level function transformers 5.17 dispatches through instead
#: (``use_kernel_func_from_hub_with_fallback``, which binds the optimised package's
#: function at import and the module's own torch reference otherwise).
_LINEAR_ATTENTION_KERNELS: Final = (
    ("chunk_gated_delta_rule", "torch_chunk_gated_delta_rule"),
    ("recurrent_gated_delta_rule", "torch_recurrent_gated_delta_rule"),
    ("causal_conv1d_fn", "causal_conv1d_fn"),
    ("causal_conv1d_update", "causal_conv1d_update"),
)
_REFERENCE_PREFIX: Final = "transformers.models.qwen3_5.modeling_qwen3_5."


def _bound_name(fn: Any) -> str:
    """The function ``fn`` actually runs: through a 5.17 dispatch wrapper to what it bound."""
    if fn is None:
        # 5.12 sets the attribute to None when the package did not import, and then runs
        # its own torch code inline -- the reference path, said as such.
        return f"{_REFERENCE_PREFIX}<inline torch fallback>"
    code = getattr(fn, "__code__", None)
    cells = dict(zip(getattr(code, "co_freevars", ()), getattr(fn, "__closure__", None) or (),
                     strict=False))
    if "implementation" in cells:
        fn = cells["implementation"].cell_contents
    return f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', '?')}"


def linear_attention_kernels(model: Any) -> dict[str, str]:
    """``{kernel: the function that runs}``, read off the loaded model and transformers.

    Returns ``{}`` for pure dense models with no linear-attention layers. For hybrid GDN
    models, reads the layer's own attribute when it has one (5.12), else the module's
    dispatch binding (5.17). A version that does neither yields ``"unreadable: ..."`` for
    that kernel rather than a guess, so a row says it does not know instead of claiming fla.
    """
    layer = next(
        (getattr(lyr, "linear_attn", None) for lyr in getattr(model, "layers", ())
         if getattr(lyr, "linear_attn", None) is not None),
        None,
    )
    cfg = getattr(model, "config", None)
    if layer is None and cfg is not None and "linear_attention" not in _layer_types(cfg):
        return {}
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    except ImportError as exc:  # pragma: no cover - load_text_tower imported it already
        return {"modeling_qwen3_5": f"unreadable: {exc}"}
    out: dict[str, str] = {}
    for attr, module_fn in _LINEAR_ATTENTION_KERNELS:
        if layer is not None and hasattr(layer, attr):
            out[attr] = _bound_name(getattr(layer, attr))
        elif hasattr(mq, module_fn):
            out[attr] = _bound_name(getattr(mq, module_fn))
        else:
            out[attr] = "unreadable: neither the layer nor modeling_qwen3_5 names it"
    return out


def linear_attention_on_reference_path(kernels: Mapping[str, str]) -> list[str]:
    """The kernels bound to transformers' own torch reference, not an optimised package."""
    return sorted(name for name, bound in kernels.items() if bound.startswith(_REFERENCE_PREFIX))


# --- the remap ------------------------------------------------------------------------------


def _footprint(
    spec: ModelSpec,
    *,
    rows: int,
    width: int,
    training: bool,
    optimizer: OptimizerSpec,
    dtype: str,
    activations: ActivationModel,
    vocab_size: int,
) -> StepFootprint:
    """The one place a tower's step is priced: training's (``estimate_step``) or scoring's
    (``estimate_scoring``), by the tower's own purpose. ``footprint_at`` and the load both
    come here, so the two cannot disagree about which arithmetic a tower gets."""
    if not training:
        return estimate_scoring(
            spec, rows=rows, width=width, param_dtype=dtype, activation_dtype=dtype,
            activations=activations, vocab_size=vocab_size,
        )
    return estimate_step(
        spec,
        rows=rows,
        width=width,
        # The tower's own optimizer spec, carried rather than reconstructed: rebuilding it
        # from the footprint's byte totals would hardcode AdamW's two fp32 states and
        # silently re-budget an SGD run as an AdamW one.
        optimizer=optimizer,
        param_dtype=dtype,
        grad_dtype=dtype,
        activation_dtype=dtype,
        activations=activations,
        vocab_size=vocab_size,
    )


def footprint_at(
    tower: TextTower, *, rows: int, width: int, vocab_size: int | None = None
) -> StepFootprint:
    """The footprint of this tower's step at a ``rows x width`` batch: training's, or
    scoring's when the tower was loaded with ``training=False``.

    The one place a loaded tower's step is priced, so a caller budgeting several batch
    shapes uses the arithmetic the load recorded. ``vocab_size`` defaults to the tower's own.
    """
    return _footprint(
        tower.spec,
        rows=rows,
        width=width,
        training=tower.training,
        optimizer=tower.optimizer,
        dtype=tower.dtype,
        activations=activation_model(
            gradient_checkpointing=tower.gradient_checkpointing,
            skip_layers=tower.checkpoint_skip_layers,
            layer_types=_layer_types(tower.model.config),
        ),
        vocab_size=tower.vocab_size if vocab_size is None else vocab_size,
    )


def remap_text_tower(tower: TextTower, remap: RemapTable) -> TextTower:
    """Slice the tied embedding to ``remap``'s vocabulary, and verify every kept row.

    The slicing itself is [`qd_train.remap.apply_remap_to_model`] -- this does not
    reimplement it. What is added here is the check that function cannot make: it verifies
    shapes, the tie and the row *count*, and nothing verifies the row *contents*.

    Both directions, over every kept row, not a sample:

    * forward -- ``new[j] == old[new_to_old[j]]`` for all ``j`` in the new vocabulary;
    * reverse -- ``new[old_to_new[o]] == old[o]`` for every old id the table kept.

    The reverse is implied by the forward when the table really is an inverse pair, and
    ``RemapTable`` validates that. Checking it anyway is what catches the case where the two
    statements of the mapping have drifted apart, which is the failure that trains the wrong
    rows with a loss curve that looks entirely normal.
    """
    import torch

    embedding = tower.model.get_input_embeddings()
    original = embedding.weight.detach().clone()
    original_head = (
        tower.output_head.weight.detach().clone() if tower.output_head is not None else None
    )
    application = apply_remap_to_model(tower.model, remap)

    sliced = tower.model.get_input_embeddings().weight.detach()
    new_to_old = torch.as_tensor(
        np.asarray(remap.new_to_old, dtype=np.int64), device=sliced.device
    )
    expected = original.index_select(0, new_to_old.to(original.device)).to(sliced.device)
    if not torch.equal(sliced, expected):
        wrong = torch.nonzero((sliced != expected).any(dim=1)).flatten()
        raise BackboneContractViolation(
            f"the remapped embedding disagrees with the checkpoint on {wrong.numel()} of "
            f"{sliced.shape[0]} row(s); first at new id {int(wrong[0])}, which should be old "
            f"id {int(new_to_old[int(wrong[0])])}. The embedding is tied to the output head, "
            "so a row in the wrong place trains one token and scores another, and no loss "
            "curve shows it."
        )

    old_to_new = np.asarray(remap.old_to_new)
    kept_old = np.flatnonzero(old_to_new >= 0).astype(np.int64)
    kept_new = old_to_new[kept_old].astype(np.int64)
    reverse_ok = torch.equal(
        sliced.index_select(0, torch.as_tensor(kept_new, device=sliced.device)),
        original.index_select(0, torch.as_tensor(kept_old, device=original.device)).to(
            sliced.device
        ),
    )
    if not reverse_ok:
        raise BackboneContractViolation(
            "old_to_new and new_to_old disagree about where a kept row landed: the forward "
            "direction verified and the reverse did not. The two statements of one mapping "
            "have drifted."
        )

    new_head: Any = None
    if original_head is not None:
        head_device = original_head.device
        head_expected = original_head.index_select(0, new_to_old.to(head_device))
        new_head = torch.nn.Linear(
            int(original_head.shape[1]),
            application.new_vocab_size,
            bias=False,
            device=head_device,
            dtype=original_head.dtype,
        )
        with torch.no_grad():
            new_head.weight.copy_(head_expected)
        sliced_head = new_head.weight.detach()
        if not torch.equal(sliced_head, head_expected):
            raise BackboneContractViolation(
                "the remapped untied lm_head disagrees with the checkpoint rows."
            )
        head_reverse_ok = torch.equal(
            sliced_head.index_select(0, torch.as_tensor(kept_new, device=head_device)),
            original_head.index_select(0, torch.as_tensor(kept_old, device=head_device)),
        )
        if not head_reverse_ok:
            raise BackboneContractViolation(
                "old_to_new and new_to_old disagree about where a kept lm_head row landed."
            )

    footprint = footprint_at(
        tower, rows=tower.footprint.rows, width=tower.footprint.width,
        vocab_size=application.new_vocab_size,
    )
    # `replace`, so every field the remap does not touch -- attention kernel, checkpointing
    # policy, the linear-attention binding -- is carried rather than re-listed. A field list
    # spelled out here silently dropped any field added after it was written.
    return dataclasses.replace(
        tower,
        vocab_size=application.new_vocab_size,
        footprint=footprint,
        remap=application,
        output_head=new_head,
    )


# --- measuring what checkpointing actually did -----------------------------------------------


def saved_activation_bytes(
    model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> tuple[int, int]:
    """``(n_tensors, n_bytes)`` the autograd graph retains for one forward pass.

    This is the quantity gradient checkpointing reduces, measured rather than inferred:
    ``saved_tensors_hooks`` sees every tensor the graph packs for backward. It works on CPU,
    which matters because ``torch.mps`` exposes no peak-memory API at all (``remap.py``
    records that as ``GAP-S2-MPS-NO-PEAK-MEMORY-API``) and no CUDA device is available here.

    Tensors are counted by identity, so one tensor saved by two nodes counts once. The
    forward runs under ``torch.enable_grad`` and the graph is discarded afterwards; nothing
    is stepped and no gradient is left behind.
    """
    import torch

    seen: dict[int, int] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        if isinstance(t, torch.Tensor):
            seen[id(t)] = t.numel() * t.element_size()
        return t

    def unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        model(input_ids=input_ids, attention_mask=attention_mask)
    return len(seen), sum(seen.values())


# --- the step ---------------------------------------------------------------------------------


def revive_tensors(entries: Mapping[str, Any], *, where: str) -> dict[str, Any]:
    """A checkpoint's ``{name: TensorRef}`` as ``{name: torch.Tensor}``, byte for byte.

    The one place a saved tensor becomes a torch tensor, for both [`QwenDecisionStep.load_state`]
    (resume) and [`QwenDecisionStep.load_weights`] (evaluation).
    """
    import torch

    from .run_control import TensorRef

    out: dict[str, Any] = {}
    for name, ref in entries.items():
        if not isinstance(ref, TensorRef):
            raise BackboneContractViolation(
                f"{where}[{name!r}] is a {type(ref).__name__}, not a TensorRef. A "
                "checkpoint body that lost its tensors on the way through is not a "
                "checkpoint with fewer tensors."
            )
        dtype = getattr(torch, ref.dtype)
        out[name] = (
            torch.frombuffer(bytearray(ref.data), dtype=dtype).reshape(ref.shape).clone()
        )
    return out


def _group_recipe(group: Mapping[str, Any]) -> tuple[Any, ...]:
    """What of a parameter group is recipe rather than state: betas, lr_scale, name."""
    betas = group.get("betas")
    return (
        None if betas is None else tuple(float(b) for b in betas),
        float(group.get("lr_scale", 1.0)),
        group.get("name"),
    )


def noul_weight_mask(
    supervision: Supervision, rows_in_scope: np.ndarray, noul_id: int
) -> np.ndarray:
    """``bool[B, L-1]``: the letter positions ``--noul-weight`` multiplies.

    A position is weighted when the letter channel supervises it, its target is the noul
    letter, and its row is in the weight's scope (``rows_in_scope[r]``: the row's family is
    ``code.defect_class``, reading R5). The one owner of the rule: the step weights exactly
    these positions and ``tools/real_ft_run.noul_weight_plan`` counts exactly these. A span
    row is never one -- ``ft_supervision`` keeps span rows out of the letter mask, so the
    span channel's abstain row is not weighted by construction.
    """
    rows = np.asarray(rows_in_scope)
    if rows.dtype != np.bool_ or rows.shape != (supervision.mask.shape[0],):
        raise BackboneContractViolation(
            f"rows_in_scope must be bool[{supervision.mask.shape[0]}], one flag per row, got "
            f"{rows.dtype}{list(rows.shape)}"
        )
    return supervision.mask & (supervision.targets == int(noul_id)) & rows[:, None]


@dataclass(frozen=True, slots=True)
class NoulWeight:
    """``--noul-weight``: the letter cross-entropy at noul-gold positions of in-scope rows,
    multiplied by ``weight`` (v5's ``arm_noul_weight``; scope ``code.defect_class``, R5).

    ``rows_by_index`` maps a batch's ``index`` as the training loop sees it to which of its
    rows are in scope -- built by ``tools/real_ft_run._train`` with the same enumeration its
    batch source re-indexes with. A batch it does not know is refused, never trained
    unweighted: an unknown index means the plan and the loop disagree about the data.

    The letter loss stays ``sum(w_i * ce_i)`` over the count of supervised positions
    (``fused_linear_cross_entropy``'s ``weights``), so ``weight`` is a pure multiplier on
    those rows' pull and every other row's pull is unchanged; the loss's mass rises with it
    and is not renormalised.
    """

    weight: float
    scope: str
    noul_id: int
    rows_by_index: Mapping[int, np.ndarray]

    def __post_init__(self) -> None:
        w = self.weight
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not (
            np.isfinite(w) and w > 0.0
        ):
            raise ValueError(
                f"the noul weight must be finite and positive, got {w!r}: zero or less would "
                "remove or invert the pull of the rows it names"
            )
        if not isinstance(self.scope, str) or not self.scope:
            raise ValueError(f"the noul weight's scope must be a family id, got {self.scope!r}")

    def positions(self, batch: Batch, supervision: Supervision) -> np.ndarray:
        """``bool[B, L-1]``: the positions of ``batch`` this weight multiplies."""
        rows = self.rows_by_index.get(int(batch.index))
        if rows is None:
            raise BackboneContractViolation(
                f"--noul-weight has no scope for batch index {batch.index}: the plan it was "
                "built from and the batches the loop is training on disagree. Training it "
                "unweighted would drop the weight from part of the run without a trace."
            )
        n = int(batch.tokens.shape[0])
        if np.asarray(rows).shape != (n,):
            raise BackboneContractViolation(
                f"--noul-weight's scope for batch index {batch.index} names "
                f"{np.asarray(rows).shape[0] if np.asarray(rows).ndim else 0} rows and the batch "
                f"has {n} rows"
            )
        return noul_weight_mask(supervision, rows, self.noul_id)

    def position_weights(self, batch: Batch, supervision: Supervision) -> np.ndarray | None:
        """``float64[B, L-1]`` per-position weights, or ``None`` when no position of this
        batch is weighted -- the unweighted cross-entropy, run exactly as without the flag."""
        return self.weights_for(self.positions(batch, supervision))

    def weights_for(self, mask: np.ndarray) -> np.ndarray | None:
        """:meth:`position_weights` for a mask :meth:`positions` already computed."""
        if not mask.any():
            return None
        out = np.ones(mask.shape, dtype=np.float64)
        out[mask] = float(self.weight)
        return out

    def to_json(self) -> dict[str, Any]:
        """What a checkpoint records about the weight, so a resume cannot change it."""
        return {"weight": float(self.weight), "scope": self.scope}


class QwenDecisionStep:
    """A [`qd_train.trainer.SpanScoringStep`] over the real text tower.

    This is the binding the repository did not have: ``trainer._train`` drives a
    ``TrainStep``, ``heads.SpanPointerHead.forward`` wants ``hidden`` ``[K, L, H]``, and
    until now nothing produced that ``hidden`` from real weights.

    Two contracts exist in this repository and only one of them is here.
    ``byte_train.Rung0Step.accumulate`` takes a ``BatchPlan`` and returns ``Rung0Losses``;
    it belongs to the from-scratch byte decider and ``tools/rung0_toy_run.py`` drives it.
    ``train_ft`` drives *this* one -- ``accumulate(batch, supervision) -> float`` -- which
    DevMap confirms: ``train_ft`` -> ``_train`` -> ``TrainStep``, with no edge to
    ``Rung0Step`` anywhere.

    ``accumulate_span`` is defined, so ``_train`` routes span batches here rather than
    refusing them; a step without it makes the loop refuse a ``SLOT_SPAN`` batch, which is
    the behaviour ``SpanScoringStep`` exists to make explicit.
    """

    def __init__(
        self,
        tower: TextTower,
        *,
        seed: int,
        lr: float,
        total_steps: int,
        span_weight: float = 1.0,
        max_grad_norm: float = 1.0,
        max_width: int = 34_522,
        allow_frozen_moments: bool = False,
        lower_layers_n: int = 0,
        lower_lr_scale: float = 1.0,
        beta2: float = DEFAULT_BETA2,
        span_channel_off: bool = False,
        fused_adamw: bool = False,
        train_attention_mask: str = "padding",
        noul_weight: NoulWeight | None = None,
        prompt_format: int = 1,
        score_letter_ids: Sequence[int] | None = None,
    ) -> None:
        import torch
        from torch import nn

        # The prompt layout the rows this step trains on were rendered in: the train shard
        # header's ``prompt_format`` (``qd_data.render.PROMPT_FORMAT`` at the build). 1 is every
        # layout before v5's context-first format 2, and is what a step built without it says.
        if isinstance(prompt_format, bool) or not isinstance(prompt_format, int) or (
            prompt_format < 1
        ):
            raise ValueError(f"prompt_format must be an int >= 1, got {prompt_format!r}")
        if train_attention_mask not in TRAIN_ATTENTION_MASKS:
            raise ValueError(
                f"train_attention_mask must be one of {TRAIN_ATTENTION_MASKS}, got "
                f"{train_attention_mask!r}"
            )

        if not lr > 0.0:
            raise ValueError(f"lr must be positive, got {lr}")
        # `span_channel_off` is the one way to a zero weight, and it takes exactly zero: the
        # shuffled-label control (tools/real_ft_run.py --shuffled-label) trains on permuted
        # choice golds and must not let the REAL span gold pull the shared tower toward the
        # defect. Its row records span_weight 0.0 beside the control's own recipe key, so a
        # span loss in its log reads as unweighted rather than as trained.
        if span_channel_off:
            if span_weight != 0.0:
                raise ValueError(
                    f"span_channel_off takes span_weight 0.0 exactly, got {span_weight}"
                )
        elif not span_weight > 0.0:
            raise ValueError(
                f"span_weight must be positive, got {span_weight}; zero would train the span "
                "head on nothing while its loss still appeared in the log"
            )
        if not max_grad_norm > 0.0:
            raise ValueError(f"max_grad_norm must be positive, got {max_grad_norm}")
        if max_width < 2:
            raise ValueError(f"max_width must be at least 2, got {max_width}")

        # Before anything random is drawn. This class builds a randomly-initialised
        # SpanPointerHead, and until this line nothing in it was seeded at all -- so the
        # `seed` in the ledger's protocol, in `_checkpoint_name` and in every ledger row
        # this step ever wrote determined the training stream (and, only where the epoch arm
        # passes it to the planner -- tools/real_ft_run.py --batch-order seed -- the batch
        # order) and not the parameters the run started from. Two runs at one seed opened at
        # different losses, and the channel whose head is random (span) scattered while the
        # channel whose head is pretrained (letter) did not. The stand-in branch,
        # `real_ft_run.RealFtStep.__init__`, has
        # always called this on its first line; the real branch never did, and every GH200
        # measurement to date ran on the real branch.
        #
        # The global stream rather than a `torch.Generator`, matching the stand-in: torch's
        # module initialisers do not take a generator, and a second mechanism beside the one
        # that already works would be two owners of one guarantee. Seeding here also fixes
        # the stream the training forward passes draw from, because construction is the last
        # thing that happens before the loop.
        torch.manual_seed(seed)
        self.seed = int(seed)
        self.tower = tower
        self.device = tower.device
        self.span_weight = float(span_weight)
        self.prompt_format = prompt_format
        self.max_grad_norm = float(max_grad_norm)
        self.max_width = int(max_width)
        #: What the TRAINING forward attends with: ``"padding"`` (the mask from
        #: ``Batch.lengths``, every row so far) or ``"none"`` (``is_causal`` only, on SDPA's
        #: flash backend alone -- see :meth:`training_attention`). Scoring always masks.
        self.train_attention_mask = train_attention_mask
        # float32, deliberately, even when the tower is bf16: the head is two [H, H]
        # projections and two [H] vectors -- 33.57 MB at H=2048, against a 2.8 GB tower --
        # and its loss is a softmax over a candidate set that can run to hundreds of lines.
        # Computing that logsumexp with 8 bits of mantissa is where the abstain row stops
        # being a genuine competitor. `accumulate_span` casts `hidden` to match.
        self.span_head = SpanPointerHead(tower.hidden_size).to(
            device=tower.model.get_input_embeddings().weight.device,
            dtype=torch.float32,
        )
        self._nn = nn
        self._torch = torch
        # Built from the tower's OWN spec rather than hardcoded. `load_text_tower` validates
        # that spec against the tower's dtype and then this line ignored it, constructing a
        # plain AdamW whatever the caller asked for -- so a run could pass
        # keeps_fp32_master=True, have it accepted, and train with bf16 moments anyway. A
        # spec that is checked and then discarded is worse than no spec: it reads as a
        # guarantee.
        # `total_steps` travels with the spec because the spec alone cannot answer whether
        # this optimizer is fit for this run: a bf16 second moment is correct for 383 steps
        # and broken for 384, and the step that knows the dtype has never been the one that
        # knows the schedule. Passing it here is what closes that gap.
        #
        # `lower_layers_n > 0` is the layer-wise split (RSI-Jev fit.py; see
        # `qd_train.optim.layerwise_param_groups`): the tower's first `lower_layers_n`
        # decoder layers train at `lower_lr_scale` times the schedule. Zero, the default,
        # builds exactly the single-group optimizer this class always built.
        if not tower.training and (lower_layers_n or fused_adamw or allow_frozen_moments):
            raise ValueError(
                "a scoring step (a tower loaded with training=False) builds no optimizer, so "
                "lower_layers_n, fused_adamw and allow_frozen_moments would be discarded "
                "while a recipe recorded them"
            )
        if lower_layers_n < 0:
            raise ValueError(f"lower_layers_n must not be negative, got {lower_layers_n}")
        if not lower_layers_n and lower_lr_scale != 1.0:
            raise ValueError(
                f"lower_lr_scale={lower_lr_scale} was given with lower_layers_n=0, so it "
                "would scale no layer while a recipe recorded it"
            )
        extra_params = [
            *(tower.output_head.parameters() if tower.output_head is not None else ()),
            *self.span_head.parameters(),
        ]
        params: list[Any] = (
            layerwise_param_groups(
                tower.model.named_parameters(),
                lower_layers_n=lower_layers_n,
                lower_lr_scale=lower_lr_scale,
                extra=extra_params,
            )
            if lower_layers_n
            else list(self.parameters())
        )
        #: ``None`` on a scoring step: no optimizer object, no fp32 master copy, no moments.
        #: Everything that needs one goes through [`_require_optimizer`].
        self.optimizer: Any = (
            build_optimizer(
                params,
                spec=tower.optimizer,
                lr=lr,
                total_steps=total_steps,
                allow_frozen_moments=allow_frozen_moments,
                beta2=beta2,
                fused=fused_adamw,
            )
            if tower.training
            else None
        )
        #: Component losses per micro-batch. ``TrainResult.loss_log`` carries the combined
        #: number only, and a falling total with a flat span term is a model that learned
        #: the letter and nothing about *where*.
        self.letter_log: list[float] = []
        self.span_log: list[float] = []
        #: ``--noul-weight`` (v5 ``arm_noul_weight``): ``None`` is every run before it, and
        #: runs no weighting op. ``noul_weighted_positions`` counts the letter positions it
        #: actually multiplied, which the caller checks against the plan's count.
        self.noul_weight = noul_weight
        self.noul_weighted_positions = 0
        if score_letter_ids is not None:
            ids = tuple(int(i) for i in score_letter_ids)
            if len(ids) < 2 or len(set(ids)) != len(ids):
                raise ValueError(
                    "score_letter_ids must hold at least 2 distinct token ids "
                    "(ordered score levels followed by noul)"
                )
            self.score_letter_ids: tuple[int, ...] | None = ids
        else:
            self.score_letter_ids = None

    def parameters(self) -> list[torch.nn.Parameter]:
        head_params = (
            list(self.tower.output_head.parameters())
            if self.tower.output_head is not None
            else []
        )
        return [*self.tower.model.parameters(), *head_params, *self.span_head.parameters()]

    def _require_optimizer(self, what: str) -> None:
        """Refuse ``what`` on a scoring step, which has weights to load and nothing to train."""
        if self.optimizer is None:
            raise BackboneContractViolation(
                f"{what} needs an optimizer and this is a scoring step (its tower was loaded "
                "with training=False): it holds no optimizer state and no master copy. Load "
                "the tower with training=True to train, resume or checkpoint it."
            )

    # -- forward ---------------------------------------------------------------------------

    def hidden(self, batch: Batch, *, padding_mask: bool = True) -> torch.Tensor:
        """``[B, L, H]`` -- the tower's last hidden state for this batch.

        The attention mask comes from ``Batch.lengths`` rather than from a padding-token
        comparison: a padding id that also occurs in real text would make the second method
        mask real positions, and ``lengths`` is the channel that states the answer.

        ``padding_mask=False`` is the training forward under ``train_attention_mask="none"``
        and nothing else: every scoring caller (``_decode``, ``_evaluate``, replay's prior)
        takes the default. Batches are right-padded and attention and the GDN recurrence are
        causal, so a real position never reads a pad either way; what changes is the SDPA
        kernel (an explicit mask rules flash out), which is why it is a Tier-B switch.
        """
        torch = self._torch
        width = int(batch.tokens.shape[1])
        if width > self.max_width:
            raise ValueError(
                f"a batch {width} wide reached a step bounded at {self.max_width}. Clipping "
                "it would move every row's target_index, so it is refused instead."
            )
        weight = self.tower.lm_head_weight
        ids = torch.as_tensor(batch.tokens.astype(np.int64), device=weight.device)
        if not padding_mask:
            return self.tower.model(input_ids=ids, attention_mask=None).last_hidden_state
        lengths = torch.as_tensor(
            np.asarray(batch.lengths).astype(np.int64), device=weight.device
        )
        mask = (
            torch.arange(width, device=weight.device).unsqueeze(0) < lengths.unsqueeze(1)
        ).to(torch.int64)
        out = self.tower.model(input_ids=ids, attention_mask=mask)
        return out.last_hidden_state

    def training_attention(self) -> contextlib.AbstractContextManager[None]:
        """The context a training forward AND its backward run in.

        ``"padding"``: no restriction, exactly as every row so far. ``"none"``: SDPA's flash
        backend only. On CUDA an explicit mask rules flash out, so a shape flash cannot take
        then raises rather than quietly running on mem-efficient -- the speed (and the kernel
        the Tier-B screen measured) is the whole point of the switch, and a silent fallback
        would record ``none`` over a run that did not get it. The backward is inside too,
        because gradient checkpointing recomputes the forward there.
        """
        if self.train_attention_mask == "padding":
            return contextlib.nullcontext()
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel([SDPBackend.FLASH_ATTENTION])

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """``[..., V]`` logits from ``[..., H]`` hidden states, against the tied embedding.

        `RealFtStep` carries an `nn.Linear` under this name and `tools/real_ft_run.py`
        calls `step.lm_head(hidden)` on whichever step it was given, so the real step
        answers it too. There is no second weight to reach for: the tied embedding **is**
        the output head, which is why this is a method over `tower.lm_head_weight` rather
        than a module of its own.

        This materialises the full ``[..., V]`` slab, which is exactly what
        `fused_linear_cross_entropy` exists to avoid during training. It is here for
        evaluation, where the logits are the thing being inspected; `accumulate` does not
        call it.
        """
        return self._torch.nn.functional.linear(
            hidden.to(self.tower.lm_head_weight.dtype), self.tower.lm_head_weight
        )

    def _score_coral_loss(self, hidden: torch.Tensor, score: ScoreSupervision) -> torch.Tensor:
        """Cumulative CORAL ordinal loss over ``SLOT_SCORE`` rows."""
        if self.score_letter_ids is None:
            raise BackboneContractViolation(
                "batch carries SLOT_SCORE rows (ScoreSupervision) but QwenDecisionStep was "
                "constructed without score_letter_ids; pass the ordered score token ids "
                "ending with noul"
            )
        torch = self._torch
        weight = self.tower.lm_head_weight
        id_to_col = {tok: col for col, tok in enumerate(self.score_letter_ids)}
        mapped = []
        for tok in score.target_token.tolist():
            if int(tok) not in id_to_col:
                raise BackboneContractViolation(
                    f"SLOT_SCORE target token {int(tok)} is not in score_letter_ids "
                    f"{self.score_letter_ids}"
                )
            mapped.append(id_to_col[int(tok)])
        rows = torch.as_tensor(score.rows.astype(np.int64), device=weight.device)
        query_idx = torch.as_tensor(score.query_index.astype(np.int64), device=weight.device)
        h = hidden[rows, query_idx].float()
        cols = torch.as_tensor(self.score_letter_ids, dtype=torch.int64, device=weight.device)
        w = weight[cols].float()
        logits = torch.nn.functional.linear(h, w)
        targets = torch.as_tensor(mapped, dtype=torch.int64, device=weight.device)
        return coral_ordinal_loss(logits, targets)

    def _letter_loss(
        self, hidden: torch.Tensor, supervision: Supervision,
        *, weights: np.ndarray | None = None,
    ) -> torch.Tensor | None:
        """``None`` when the batch is all-span: its letter and score channels are empty.

        ``weights`` is the per-position weight of a training batch (:meth:`_noul_weights`);
        without it this is the unweighted cross-entropy, which is what the post-training
        floor comparison (``tools/real_ft_run._evaluate``) measures on purpose: a floor is
        an entropy of the gold letter, and a weighted loss is not comparable to it.
        """
        choice_loss: torch.Tensor | None = None
        if supervision.n_supervised > 0:
            torch = self._torch
            weight = self.tower.lm_head_weight
            choice_loss = fused_linear_cross_entropy(
                hidden[:, :-1],
                weight,
                torch.as_tensor(
                    supervision.targets.astype(np.int64), device=weight.device
                ),
                mask=torch.as_tensor(supervision.mask.copy(), device=weight.device),
                weights=(
                    None if weights is None else torch.as_tensor(weights, device=weight.device)
                ),
            )
        score_loss: torch.Tensor | None = None
        if supervision.score is not None:
            score_loss = self._score_coral_loss(hidden, supervision.score)
        if choice_loss is None:
            return score_loss
        if score_loss is None:
            return choice_loss
        n_choice = supervision.n_supervised
        n_score = supervision.score.n_scores  # type: ignore[union-attr]
        return (choice_loss * n_choice + score_loss * n_score) / (n_choice + n_score)

    def _noul_weights(self, batch: Batch, supervision: Supervision) -> np.ndarray | None:
        """This training batch's per-position weights under ``--noul-weight``, or ``None``
        (no flag, or no weighted position in the batch: the unweighted path either way)."""
        if self.noul_weight is None or supervision.n_supervised == 0:
            return None
        mask = self.noul_weight.positions(batch, supervision)
        self.noul_weighted_positions += int(mask.sum())
        return self.noul_weight.weights_for(mask)

    # -- TrainStep -------------------------------------------------------------------------

    def accumulate(self, batch: Batch, supervision: Supervision) -> float:
        self._require_optimizer("accumulate")
        with self.training_attention():
            loss = self._letter_loss(
                self.hidden(batch, padding_mask=self.train_attention_mask == "padding"),
                supervision,
                weights=self._noul_weights(batch, supervision),
            )
            if loss is None:  # pragma: no cover - `_refuse_unsupervised_rows` refuses first
                raise RuntimeError(
                    "a span-free batch reached accumulate with no supervised token"
                )
            loss.backward()
        value = float(loss.detach())
        self.letter_log.append(value)
        self.span_log.append(0.0)
        return value

    def accumulate_span(self, batch: Batch, supervision: Supervision) -> float:
        self._require_optimizer("accumulate_span")
        span = supervision.span
        if span is None:  # pragma: no cover - `_train` only routes here when span is set
            raise RuntimeError(
                "accumulate_span was handed a supervision with no span channel"
            )
        torch = self._torch
        with self.training_attention():
            hidden = self.hidden(batch, padding_mask=self.train_attention_mask == "padding")
            plan = plan_span_batch(span, device=hidden.device)
            rows = torch.as_tensor(span.rows.astype(np.int64), device=hidden.device)
            # float32 for the pointer softmax. The head's scores are a bilinear form over
            # hidden states and its loss is a cross-entropy over a candidate set that can
            # run to hundreds of lines; in bf16 the logsumexp of that is computed with 8
            # bits of mantissa, and the abstain row competes with every line in it. The
            # head's own parameters are float32 for the same reason -- see __init__.
            span_loss = self.span_head.loss(hidden[rows].float(), plan)
            # The span rows are outside the letter mask, so no weight reaches the span
            # channel or its abstain row; only this batch's letter rows can be weighted.
            letter = self._letter_loss(
                hidden, supervision, weights=self._noul_weights(batch, supervision)
            )
            total = (
                self.span_weight * span_loss
                if letter is None
                else letter + self.span_weight * span_loss
            )
            total.backward()
        self.letter_log.append(0.0 if letter is None else float(letter.detach()))
        self.span_log.append(float(span_loss.detach()))
        return float(total.detach())

    def apply(self, *, lr: float) -> None:
        self._require_optimizer("apply")
        # `apply_lr` rather than `group["lr"] = lr`, which flattened a layer-wise split back
        # to one rate at the first step. It refuses a non-positive lr, as this did.
        apply_lr(self.optimizer, lr)
        # Bounded before the step: an unclipped gradient is how a run ends with NaN
        # parameters and a loss log that stops rather than says why.
        self._nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    # -- checkpointing ----------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        """The step's state as JSON values and [`qd_train.run_control.TensorRef`]s.

        ``TrainStep.state`` is documented "JSON-serialisable", and
        ``byte_train._portable`` honours that by writing every tensor out as a list of
        floats -- 46.5 bytes per parameter, measured at rung 0. At this model's size that is
        roughly 93 GB of decimal text per checkpoint, and non-finite values cannot be
        written at all.

        ``TensorRef`` is the repository's answer to that and it is **not** reimplemented
        here: ``Checkpoint.write`` splits these out into a safetensors sidecar bounded by
        ``MAX_SIDECAR_BYTES``, and ``Checkpoint.read`` rejoins them against a per-tensor
        digest. Writing a private sidecar beside that would be a second convention for one
        thing, and the two would drift on exactly the question of which file is the weights.

        ``_train`` calls this at the end of **every** run and at each checkpoint interval,
        not only when a checkpoint was asked for, so this has to be cheap enough to be
        called unconditionally. It is: the tensors are detached and copied to host memory,
        which is the same work the sidecar would do anyway.
        """
        self._require_optimizer("state")
        import torch

        from .run_control import TensorRef

        def refs(module: Any) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for name, tensor in module.state_dict().items():
                host = tensor.detach().to("cpu").contiguous()
                # Reinterpreted as bytes rather than rendered as numbers: `TensorRef`
                # documents that a round trip through `float` is not the identity on every
                # bit pattern, and bfloat16 has no numpy dtype to render through at all.
                # Verified bit-exact on this host for bfloat16, float16, float32 and int64.
                out[name] = TensorRef(
                    dtype=str(host.dtype).removeprefix("torch."),
                    shape=tuple(host.shape),
                    data=host.reshape(-1).view(torch.uint8).numpy().tobytes(),
                )
            return out

        return {
            "tower": refs(self.tower.model),
            **(
                {"lm_head": refs(self.tower.output_head)}
                if self.tower.output_head is not None
                else {}
            ),
            "span_head": refs(self.span_head),
            # The optimizer, because a checkpoint without it is not one. This module's own
            # `run_control` says so in its header -- "a resume from weights alone restarts
            # Adam's moments from zero and does not reproduce the trajectory, which is the
            # property S5 rests on" -- and `MAX_SIDECAR_BYTES` was derived from "weights and
            # optimizer state in fp32". Everything was sized for this and nothing put it
            # here, so every resume silently re-entered warm-up on a trained model.
            # Measured on a tiny tower: 12 steps taken as 6+6 across a written checkpoint
            # diverged from the uninterrupted 12 at 5 of 12 losses.
            "optimizer": self._optimizer_refs(),
            "micro_batches": len(self.letter_log),
            # Both channels, per micro-batch, as float.hex -- the same exact encoding
            # `run_control.LossLog` uses for the combined loss beside them in the checkpoint
            # body. The ledger row carries only the combined log's digest, so without these
            # a later run could match on the total and never be compared channel by channel.
            "channel_log": {
                "letter": [float(x).hex() for x in self.letter_log],
                "span": [float(x).hex() for x in self.span_log],
            },
            "span_weight": self.span_weight,
            "vocab_size": self.tower.vocab_size,
            # Only under --noul-weight, so every other checkpoint body is what it was. A
            # resume compares it (load_state): the weight is part of the objective, and the
            # trainer's own resume checks (seed, schedule, consumed digest) cannot see it.
            **({} if self.noul_weight is None else {"noul_weight": self.noul_weight.to_json()}),
            # Only when it is not 1, so every v4 checkpoint body is what it was. The checkpoint
            # states the prompt layout its weights were trained under: tools/ckpt_average.py
            # reads it off each input (and refuses to average two layouts), and a resume
            # compares it (load_state).
            **({} if self.prompt_format == 1 else {"prompt_format": self.prompt_format}),
        }

    #: Where ``torch.optim.Optimizer.state_dict()`` keys a dict by parameter INDEX rather
    #: than by name. Everything else in an optimizer state is string-keyed, and the
    #: checkpoint body refuses a non-string key outright, so exactly this sub-tree is
    #: stringified on the way out and restored on the way back.
    _INT_KEYED: Final[str] = "state"

    def _optimizer_refs(self) -> dict[str, Any]:
        """The optimizer's ``state_dict`` as JSON values and [`TensorRef`].

        Shape-agnostic on purpose: ``torch.optim.AdamW`` returns ``{"state": ...,
        "param_groups": ...}`` and [`qd_train.optim.MasterWeightAdamW`] returns ``{"inner":
        ..., "masters": ...}``, and a walker that recurses handles both without either
        being named here. The one structural fact it does encode is [`_INT_KEYED`].
        """
        torch = self._torch

        from .run_control import TensorRef

        def convert(value: Any, *, numeric_keys: bool) -> Any:
            if isinstance(value, torch.Tensor):
                host = value.detach().to("cpu").contiguous()
                return TensorRef(
                    dtype=str(host.dtype).removeprefix("torch."),
                    shape=tuple(host.shape),
                    data=host.reshape(-1).view(torch.uint8).numpy().tobytes(),
                )
            if isinstance(value, dict):
                return {
                    str(key): convert(item, numeric_keys=key == self._INT_KEYED)
                    for key, item in value.items()
                }
            if isinstance(value, (list, tuple)):
                return [convert(item, numeric_keys=numeric_keys) for item in value]
            return value

        return convert(self.optimizer.state_dict(), numeric_keys=False)

    def _revive_optimizer(self, body: Any) -> Any:
        """The inverse of [`_optimizer_refs`], including the integer keys."""
        import torch

        from .run_control import TensorRef

        def convert(value: Any, *, numeric_keys: bool) -> Any:
            if isinstance(value, TensorRef):
                dtype = getattr(torch, value.dtype)
                return (
                    torch.frombuffer(bytearray(value.data), dtype=dtype)
                    .reshape(value.shape)
                    .clone()
                )
            if isinstance(value, dict):
                return {
                    (int(key) if numeric_keys and key.lstrip("-").isdigit() else key):
                    convert(item, numeric_keys=key == self._INT_KEYED)
                    for key, item in value.items()
                }
            if isinstance(value, list):
                return [convert(item, numeric_keys=numeric_keys) for item in value]
            return value

        return convert(body, numeric_keys=False)

    def load_weights(self, state: Mapping[str, Any]) -> None:
        """Restore only the trained weights -- ``tower`` and ``span_head`` -- for evaluation.

        What [`Checkpoint.read_weights`] returns: no optimizer state, so this step can be
        scored and cannot be resumed. The tensors are cast to this step's own dtype by
        ``load_state_dict``, which is how a bf16-trained checkpoint is scored in fp32.
        ``vocab_size`` and ``span_weight`` must match: a different remap renumbers every row,
        and a different span weight is a different trained objective than the one named.
        """
        required = {"tower", "span_head", "span_weight", "vocab_size"}
        if self.tower.output_head is not None:
            required.add("lm_head")
        missing = required - set(state)
        if missing:
            raise BackboneContractViolation(
                f"these weights are missing {sorted(missing)}; they were not read from a "
                "checkpoint QwenDecisionStep.state wrote"
            )
        if self.tower.output_head is None and "lm_head" in state:
            raise BackboneContractViolation(
                "the checkpoint carries an untied 'lm_head' but this tower has a tied output head"
            )
        if int(state["vocab_size"]) != self.tower.vocab_size:
            raise BackboneContractViolation(
                f"the checkpoint was written at vocab_size={state['vocab_size']} and this "
                f"tower is {self.tower.vocab_size}. A different remap renumbers every row."
            )
        if float(state["span_weight"]) != float(self.span_weight):
            raise BackboneContractViolation(
                f"the checkpoint was trained at span_weight={state['span_weight']} and this "
                f"step was built with {self.span_weight}; pass the weight it was trained with"
            )
        self.tower.model.load_state_dict(
            revive_tensors(state["tower"], where="tower"), strict=True
        )
        if self.tower.output_head is not None:
            self.tower.output_head.load_state_dict(
                revive_tensors(state["lm_head"], where="lm_head"), strict=True
            )
        self.span_head.load_state_dict(
            revive_tensors(state["span_head"], where="span_head"), strict=True
        )

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Revive what [`state`] produced. The digests were already checked by ``Checkpoint``."""
        self._require_optimizer("load_state")
        required = {"tower", "span_head", "span_weight", "vocab_size", "optimizer"}
        if self.tower.output_head is not None:
            required.add("lm_head")
        missing = required - set(state)
        if missing:
            raise BackboneContractViolation(
                f"this checkpoint state is missing {sorted(missing)}; it was not written by "
                "QwenDecisionStep.state and restoring from it would guess at the rest. "
                "'optimizer' is in that set deliberately: a state carrying only weights "
                "loads without complaint and resumes a run whose moments are zero, which "
                "looks like a working resume and is not one."
            )
        # Unexpected keys are refused too, not ignored. `state` writes exactly the six keys
        # checked here, and anything else was written by a wrapper this step is not inside:
        # a checkpoint taken under `qd_train.replay.PriorKLReplay` carries "replay", and
        # resuming it into a bare step would silently drop the replay term mid-run -- the
        # training source's consumed_digest never sees replay batches, so no other check
        # would notice.
        # --noul-weight is part of the objective: a checkpoint taken with it resumes only into
        # a step built with the same weight and scope, and one taken without it only into a
        # step without it. Checked before the unexpected-key refusal so the message names it.
        theirs_noul = state.get("noul_weight")
        mine_noul = None if self.noul_weight is None else self.noul_weight.to_json()
        if theirs_noul != mine_noul:
            raise BackboneContractViolation(
                f"the checkpoint's noul_weight is {theirs_noul!r} and this step's is "
                f"{mine_noul!r}. Resuming would train the rest of the run on a different "
                "letter objective than the part before the checkpoint."
            )
        # The prompt layout, on the same terms: absent is 1, every checkpoint before v5's
        # format 2. A resume across layouts would train the rest of the run on rows rendered
        # differently from the part before the checkpoint.
        theirs_format = state.get("prompt_format", 1)
        if theirs_format != self.prompt_format or isinstance(theirs_format, bool):
            raise BackboneContractViolation(
                f"the checkpoint was trained on prompt format {theirs_format!r} and this step "
                f"on {self.prompt_format}. Resuming would train the rest of the run on rows "
                "rendered in another layout than the part before the checkpoint."
            )
        unexpected = set(state) - {
            "tower", "span_head", "span_weight", "vocab_size", "optimizer", "micro_batches",
            "channel_log", *(() if self.tower.output_head is None else ("lm_head",)),
            *(() if mine_noul is None else ("noul_weight",)),
            *(() if self.prompt_format == 1 else ("prompt_format",)),
        }
        if unexpected:
            raise BackboneContractViolation(
                f"this checkpoint state carries {sorted(unexpected)}, which "
                "QwenDecisionStep.state never writes. It was taken under a wrapper (e.g. "
                "replay) this run does not have; resuming it here would continue a different "
                "objective without saying so."
            )
        # The optimizer's own recipe, checked before anything is loaded. torch's
        # `load_state_dict` overwrites each group's hyperparameters with the saved ones, so a
        # checkpoint taken at beta2=0.95 or with a layer-wise split, resumed by a run built
        # without them, would silently train on the checkpoint's recipe while the ledger row
        # recorded this run's.
        revived_optimizer = self._revive_optimizer(state["optimizer"])
        saved_groups = (revived_optimizer.get("inner") or revived_optimizer).get("param_groups")
        mine = [_group_recipe(g) for g in self.optimizer.param_groups]
        theirs = [_group_recipe(g) for g in saved_groups or []]
        if mine != theirs:
            raise BackboneContractViolation(
                f"the checkpoint's optimizer groups are {theirs} and this step's are {mine} "
                "(betas, lr_scale, name). Resuming would train on the checkpoint's recipe "
                "under this run's ledger row; pass the flags the checkpoint was taken with."
            )
        if int(state["vocab_size"]) != self.tower.vocab_size:
            raise BackboneContractViolation(
                f"the checkpoint was written at vocab_size={state['vocab_size']} and this "
                f"tower is {self.tower.vocab_size}. A different remap renumbers every row."
            )

        self.tower.model.load_state_dict(
            revive_tensors(state["tower"], where="tower"), strict=True
        )
        if self.tower.output_head is not None:
            self.tower.output_head.load_state_dict(
                revive_tensors(state["lm_head"], where="lm_head"), strict=True
            )
        self.span_head.load_state_dict(
            revive_tensors(state["span_head"], where="span_head"), strict=True
        )
        # After the parameters, never before: `torch.optim.Optimizer.load_state_dict` casts
        # each restored state tensor to the dtype and device of the parameter it belongs to,
        # so loading it against parameters that are about to be replaced would cast against
        # the wrong ones. The two halves are also restored together or not at all --
        # `MasterWeightAdamW.load_state_dict` refuses a partial state for the same reason.
        self.optimizer.load_state_dict(revived_optimizer)
        self.span_weight = float(state["span_weight"])
        # Optional on the way in: checkpoints written before the channel log existed
        # resume as they always did, with the logs starting empty. One that carries it
        # continues it, so a resumed run's checkpoint holds the whole trajectory.
        channel_log = state.get("channel_log")
        if channel_log is not None:
            letter = [float.fromhex(x) for x in channel_log["letter"]]
            span = [float.fromhex(x) for x in channel_log["span"]]
            if len(letter) != len(span) or (
                "micro_batches" in state and len(letter) != int(state["micro_batches"])
            ):
                raise BackboneContractViolation(
                    f"the checkpoint's channel log has {len(letter)} letter and {len(span)} "
                    f"span entries for {state.get('micro_batches')} micro-batches; the two "
                    "logs are parallel by construction, so this one was not written by state()"
                )
            self.letter_log = letter
            self.span_log = span
