"""Versioned v2 LoRA training driver for career.jd_triage.

Derived from the frozen ``tools/job_lora_run.py`` (which is never modified), adding:
* Class-balanced (inverse-frequency or effective-number) and focal cross-entropy loss
  to stabilize minority classes on ``sponsorship`` and ``seniority``.
* Consistent train-eval text rendering enforcement (``TEXT_SCREEN_MODE = "redacted_v1"``).
* Multi-seed regularization controls (LoRA dropout, weight decay, label smoothing,
  gradient clipping) across registered seeds ``(0, 1, 2)``.
* Chain-verified ledger output via ``qd_train.ledger.Ledger.append_flat`` to a new v2
  ledger file (refusing every file in ``LEGACY_UNCHAINED_LEDGERS``).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

REPO: Final[Path] = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import job_lora_run as frozen_drv  # noqa: E402

from qd_train.ledger import Ledger, refuse_legacy_write  # noqa: E402

TOOL: Final[str] = "tools/job_lora_v2_run.py"
V2_REGISTRATION_NAME: Final[str] = "job-model-lora-v2-2026-12-19"
V2_REGISTRATION_FORMAT: Final[str] = "lappi-job-preregistration.v2"
V2_REGISTRATION_REL: Final[str] = "campaign/job-model-lora-v2-preregistered.json"
V2_REGISTRATION_PATH: Path = REPO / V2_REGISTRATION_REL
V2_FAMILY: Final[str] = "job-model-lora-v2"
V2_TRAIN_KIND: Final[str] = "job-model-lora-v2-train"
V2_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
TEXT_SCREEN_MODE: Final[str] = "redacted_v1"

LOSS_MODES: Final[tuple[str, ...]] = ("class_balanced", "focal", "ce")
CLASS_WEIGHT_MODES: Final[tuple[str, ...]] = ("effective_num", "inverse_freq", "none")


class JobLoraV2Refusal(frozen_drv.JobLoraRefusal):
    """Refusal raised by the versioned v2 LoRA training driver."""


@dataclasses.dataclass(frozen=True)
class V2TrainConfig:
    """Hyperparameter and regularization configuration for v2 multi-seed LoRA training."""

    loss_mode: str = "class_balanced"
    class_weight_mode: str = "effective_num"
    effective_num_beta: float = 0.999
    focal_gamma: float = 2.0
    label_smoothing: float = 0.02
    lora_dropout: float = 0.05
    weight_decay: float = 0.02
    max_grad_norm: float = 1.0
    epochs: int = 3
    max_batch_tokens: int = 16_384

    def validate(self) -> None:
        if self.loss_mode not in LOSS_MODES:
            raise JobLoraV2Refusal(f"loss_mode {self.loss_mode!r} not in {LOSS_MODES}")
        if self.class_weight_mode not in CLASS_WEIGHT_MODES:
            raise JobLoraV2Refusal(
                f"class_weight_mode {self.class_weight_mode!r} not in {CLASS_WEIGHT_MODES}"
            )
        if not 0.0 < self.effective_num_beta < 1.0:
            raise JobLoraV2Refusal(
                f"effective_num_beta must be in (0, 1), got {self.effective_num_beta}"
            )
        if self.focal_gamma < 0.0 or not math.isfinite(self.focal_gamma):
            raise JobLoraV2Refusal(f"focal_gamma must be finite >= 0, got {self.focal_gamma}")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise JobLoraV2Refusal(
                f"label_smoothing must be in [0, 1), got {self.label_smoothing}"
            )
        if not 0.0 <= self.lora_dropout < 1.0:
            raise JobLoraV2Refusal(f"lora_dropout must be in [0, 1), got {self.lora_dropout}")
        if self.weight_decay < 0.0 or not math.isfinite(self.weight_decay):
            raise JobLoraV2Refusal(f"weight_decay must be finite >= 0, got {self.weight_decay}")
        if self.max_grad_norm <= 0.0 or not math.isfinite(self.max_grad_norm):
            raise JobLoraV2Refusal(f"max_grad_norm must be finite > 0, got {self.max_grad_norm}")
        if self.epochs < 1:
            raise JobLoraV2Refusal(f"epochs must be >= 1, got {self.epochs}")
        if self.max_batch_tokens < 1:
            raise JobLoraV2Refusal(f"max_batch_tokens must be >= 1, got {self.max_batch_tokens}")


@dataclasses.dataclass(frozen=True)
class V2Registration:
    path: Path
    sha256: str
    data: Mapping[str, Any]
    label_on_every_row: str
    seeds: tuple[int, ...]
    batch_tokens: int
    text_mode: str


def load_v2_registration(path: Path) -> V2Registration:
    """Load and validate the v2 pre-registration JSON file."""
    p = Path(path)
    if not p.is_file():
        raise JobLoraV2Refusal(f"{p}: v2 registration file not found")
    raw = p.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise JobLoraV2Refusal(f"{p}: registration is not a JSON object")
    if data.get("format") != V2_REGISTRATION_FORMAT:
        raise JobLoraV2Refusal(f"{p}: format is not {V2_REGISTRATION_FORMAT!r}")
    if data.get("name") != V2_REGISTRATION_NAME:
        raise JobLoraV2Refusal(f"{p}: name is not {V2_REGISTRATION_NAME!r}")
    label = data.get("label_on_every_row")
    if not isinstance(label, str) or not label.strip():
        raise JobLoraV2Refusal(f"{p}: missing label_on_every_row")
    trainer = data.get("trainer")
    if not isinstance(trainer, dict):
        raise JobLoraV2Refusal(f"{p}: missing trainer section")
    seeds = tuple(trainer.get("seeds", ()))
    if seeds != V2_SEEDS:
        raise JobLoraV2Refusal(f"{p}: trainer.seeds must be {list(V2_SEEDS)}, got {list(seeds)}")
    batch_tokens = trainer.get("batch_tokens")
    if not isinstance(batch_tokens, int) or isinstance(batch_tokens, bool) or batch_tokens < 1:
        raise JobLoraV2Refusal(f"{p}: invalid trainer.batch_tokens {batch_tokens!r}")
    rendering = data.get("text_rendering")
    if not isinstance(rendering, dict) or rendering.get("text_mode") != TEXT_SCREEN_MODE:
        raise JobLoraV2Refusal(
            f"{p}: text_rendering.text_mode must be {TEXT_SCREEN_MODE!r} for train-eval parity"
        )
    if rendering.get("train_and_eval_consistent") is not True:
        raise JobLoraV2Refusal(f"{p}: text_rendering.train_and_eval_consistent must be true")
    return V2Registration(
        path=p,
        sha256=hashlib.sha256(raw).hexdigest(),
        data=data,
        label_on_every_row=label,
        seeds=seeds,
        batch_tokens=batch_tokens,
        text_mode=TEXT_SCREEN_MODE,
    )


def check_consistent_text_rendering(manifest: Mapping[str, Any]) -> str:
    """Verify a rows manifest uses the registered TEXT_SCREEN_MODE (eliminating train/eval skew)."""
    mode = manifest.get("text_mode")
    if mode != TEXT_SCREEN_MODE:
        raise JobLoraV2Refusal(
            f"manifest text_mode is {mode!r}, expected {TEXT_SCREEN_MODE!r} "
            "(train and eval descriptions must use consistent screening)"
        )
    return str(mode)


def compute_class_weights(
    rows: Sequence[Any],
    *,
    mode: str = "effective_num",
    beta: float = 0.999,
) -> dict[str, list[float]]:
    """Compute per-slot normalized class weights (mean 1.0 over present classes).

    Supports:
    * ``"none"``: uniform 1.0 weights.
    * ``"inverse_freq"``: ``N / (K_present * n_c)``, normalized to mean 1.0 over present classes.
    * ``"effective_num"``: Cui et al. ``(1 - beta) / (1 - beta^{n_c})``, normalized to mean 1.0.
    """
    if mode not in CLASS_WEIGHT_MODES:
        raise JobLoraV2Refusal(f"unknown class weight mode: {mode!r}")
    if mode == "effective_num" and not 0.0 < beta < 1.0:
        raise JobLoraV2Refusal(f"effective_num beta must be in (0, 1), got {beta}")

    slot_k: dict[str, int] = {}
    slot_counts: dict[str, list[int]] = {}
    for row in rows:
        slot = row.slot
        k = int(row.k)
        label = int(row.label)
        if slot not in slot_k:
            slot_k[slot] = k
            slot_counts[slot] = [0] * k
        elif slot_k[slot] != k:
            raise JobLoraV2Refusal(f"slot {slot!r}: inconsistent k ({slot_k[slot]} vs {k})")
        if not 0 <= label < k:
            raise JobLoraV2Refusal(f"slot {slot!r}: label {label} outside 0..{k}")
        slot_counts[slot][label] += 1

    weights: dict[str, list[float]] = {}
    for slot, counts in sorted(slot_counts.items()):
        k = len(counts)
        if mode == "none":
            weights[slot] = [1.0] * k
            continue
        raw = [0.0] * k
        present = [c for c, n in enumerate(counts) if n > 0]
        total = sum(counts)
        for c in present:
            n_c = counts[c]
            if mode == "inverse_freq":
                raw[c] = total / (len(present) * n_c)
            else:
                raw[c] = (1.0 - beta) / (1.0 - (beta**n_c))
        mean_present = sum(raw[c] for c in present) / len(present) if present else 1.0
        weights[slot] = [
            (raw[c] / mean_present) if counts[c] > 0 else 1.0 for c in range(k)
        ]
    return weights


def v2_choice_loss_numpy(
    logits: Any,
    labels: Sequence[int],
    ks: Sequence[int],
    slots: Sequence[str],
    *,
    loss_mode: str = "class_balanced",
    class_weights: Mapping[str, Sequence[float]] | None = None,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0,
) -> float:
    """Pure-NumPy reference implementation of v2 choice loss (CE / class-balanced / focal).

    Mirrors ``v2_choice_loss`` exactly for unit testing without requiring torch.
    """
    import numpy as np

    if loss_mode not in LOSS_MODES:
        raise JobLoraV2Refusal(f"unknown loss_mode: {loss_mode!r}")
    z = np.asarray(logits, dtype=np.float64)
    n = len(labels)
    if n == 0:
        raise JobLoraV2Refusal("empty batch")

    losses: list[float] = []
    weights: list[float] = []
    for i in range(n):
        k = int(ks[i])
        y = int(labels[i])
        row_z = z[i, :k]
        m = float(np.max(row_z))
        lse = m + math.log(float(np.sum(np.exp(row_z - m))))
        log_probs = row_z - lse
        probs = np.exp(log_probs)

        if label_smoothing > 0.0:
            nll = -float(
                (1.0 - label_smoothing) * log_probs[y]
                + (label_smoothing / k) * float(np.sum(log_probs))
            )
        else:
            nll = -float(log_probs[y])

        if loss_mode == "focal":
            p_t = max(min(float(probs[y]), 1.0), 1e-12)
            row_loss = ((1.0 - p_t) ** focal_gamma) * nll
        else:
            row_loss = nll

        if loss_mode in ("class_balanced", "focal") and class_weights is not None:
            w = float(class_weights[slots[i]][y])
        else:
            w = 1.0
        losses.append(row_loss * w)
        weights.append(w)

    denom = sum(weights) if loss_mode in ("class_balanced", "focal") and class_weights else float(n)
    return sum(losses) / denom


def v2_choice_loss(
    hidden: Any,
    embedding: Any,
    batch: Mapping[str, Any],
    *,
    loss_mode: str = "class_balanced",
    class_weights: Mapping[str, Sequence[float]] | None = None,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0,
) -> Any:
    """Torch v2 choice loss supporting CE, class-balanced CE, and focal CE with label smoothing."""
    import torch
    import torch.nn.functional as F

    if loss_mode not in LOSS_MODES:
        raise JobLoraV2Refusal(f"unknown loss_mode: {loss_mode!r}")

    logits = frozen_drv.letter_logits(hidden, embedding, batch["letters"], batch["k"])
    labels = batch["label"]
    ks = batch["k"]
    slots = batch["slots"]
    device = logits.device

    per_row_losses = []
    per_row_weights = []
    for i in range(logits.shape[0]):
        k_i = int(ks[i].item())
        y_i = int(labels[i].item())
        row_logits = logits[i, :k_i]
        log_probs = F.log_softmax(row_logits, dim=-1)
        if label_smoothing > 0.0:
            nll = -(
                (1.0 - label_smoothing) * log_probs[y_i]
                + (label_smoothing / k_i) * log_probs.sum()
            )
        else:
            nll = -log_probs[y_i]
        if loss_mode == "focal":
            p_t = log_probs[y_i].exp().clamp(min=1e-12, max=1.0)
            row_loss = ((1.0 - p_t) ** focal_gamma) * nll
        else:
            row_loss = nll
        if loss_mode in ("class_balanced", "focal") and class_weights is not None:
            w = float(class_weights[slots[i]][y_i])
        else:
            w = 1.0
        per_row_losses.append(row_loss * w)
        per_row_weights.append(w)

    total_loss = torch.stack(per_row_losses).sum()
    denom = (
        sum(per_row_weights)
        if loss_mode in ("class_balanced", "focal") and class_weights is not None
        else float(logits.shape[0])
    )
    return total_loss / torch.tensor(denom, dtype=total_loss.dtype, device=device)


def append_v2_ledger_row(ledger_path: Path, row: Mapping[str, Any]) -> str:
    """Append a flat job row to a new chain-verified v2 ledger (refusing legacy ledgers)."""
    p = Path(ledger_path)
    refuse_legacy_write(p)
    led = Ledger(p)
    return led.append_flat(dict(row))


def train_v2_adapter(
    model: Any,
    rows: Sequence[frozen_drv.Row],
    *,
    seed: int,
    cfg: V2TrainConfig,
    device: str,
    out: Path,
    cap_s: float,
    max_steps: int | None = None,
    clock: Callable[[], float] = time.monotonic,
    on_step: Callable[[dict[str, Any]], None] | None = None,
    family: str = V2_FAMILY,
) -> frozen_drv.TrainResult:
    """Multi-seed v2 LoRA training loop with class-balanced/focal loss and regularization."""
    import torch

    from qd_train import lora
    from qd_train.memory import ADAMW_FP32
    from qd_train.optim import apply_lr, build_optimizer

    cfg.validate()
    if seed not in V2_SEEDS:
        raise JobLoraV2Refusal(f"seed {seed} not in registered v2 seeds {V2_SEEDS}")
    if not 0.0 < cap_s <= 9 * 3600.0:
        raise JobLoraV2Refusal(f"--wall-clock-cap-s must be in (0, 32400], got {cap_s}")

    class_weights = compute_class_weights(
        rows, mode=cfg.class_weight_mode, beta=cfg.effective_num_beta
    )
    lengths = [len(r.ids) for r in rows]
    plan = frozen_drv.plan_run(
        lengths, seed=seed, epochs=cfg.epochs, max_batch_tokens=cfg.max_batch_tokens
    )
    planned = sum(len(e) for e in plan)
    total = planned if max_steps is None else min(planned, max_steps)
    if total < 2:
        raise JobLoraV2Refusal(f"the schedule has {total} step(s); lora_schedule needs at least 2")

    schedule = lora.lora_schedule(total)
    groups = lora.lora_param_groups(model)
    for g in groups:
        if g.get("weight_decay", 0.0) > 0.0:
            g["weight_decay"] = cfg.weight_decay
    trainable = [p for g in groups for p in g["params"]]
    optimizer = build_optimizer(groups, spec=ADAMW_FP32, lr=lora.LORA_LR, total_steps=total)
    embedding = model.get_input_embeddings().weight
    checkpointing = frozen_drv.require_checkpointed_train_mode(model)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "loss-log.jsonl"
    partial = out / "loss-log.jsonl.partial"
    if os.path.lexists(log_path) or os.path.lexists(partial):
        raise JobLoraV2Refusal(f"{log_path} already exists: refusing to overwrite a result")

    adapters: list[dict[str, Any]] = []
    real = padded = step = 0
    last_loss: float | None = None
    termination = "steps_exhausted"
    t0 = clock()

    with partial.open("w", encoding="utf-8") as log:
        for epoch, batches in enumerate(plan):
            stopped = False
            for bi, idxs in enumerate(batches):
                if step >= total:
                    termination = "max_steps"
                    stopped = True
                    break
                batch = frozen_drv.collate(rows, idxs, device)
                batch["slots"] = [rows[j].slot for j in idxs]
                lr = schedule.lr_at(step)
                apply_lr(optimizer, lr)
                loss = v2_choice_loss(
                    frozen_drv.last_hidden(model, batch),
                    embedding,
                    batch,
                    loss_mode=cfg.loss_mode,
                    class_weights=class_weights,
                    focal_gamma=cfg.focal_gamma,
                    label_smoothing=cfg.label_smoothing,
                )
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm))
                if not math.isfinite(norm) or not math.isfinite(float(loss.detach())):
                    raise JobLoraV2Refusal(f"non-finite loss or gradient norm at step {step}")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                last_loss = float(loss.detach())
                real += batch["real_tokens"]
                padded += batch["padded_tokens"]
                line = {
                    "step": step,
                    "epoch": epoch,
                    "batch": bi,
                    "lr": lr,
                    "loss": last_loss,
                    "grad_norm": norm,
                    "rows": len(idxs),
                    "real_tokens": batch["real_tokens"],
                    "padded_tokens": batch["padded_tokens"],
                    "loss_mode": cfg.loss_mode,
                    "elapsed_s": clock() - t0,
                }
                log.write(json.dumps(line, sort_keys=True, allow_nan=False) + "\n")
                log.flush()
                os.fsync(log.fileno())
                step += 1
                if on_step is not None:
                    on_step(line)
                if clock() - t0 >= cap_s:
                    termination = "wall_clock_cap"
                    stopped = True
                    break
            if stopped:
                break
            name = f"adapter-epoch{epoch + 1}.safetensors"
            sha = frozen_drv.save_adapter(
                model,
                out / name,
                {
                    "epoch": str(epoch + 1),
                    "seed": str(seed),
                    "family": family,
                    "loss_mode": cfg.loss_mode,
                    "text_mode": TEXT_SCREEN_MODE,
                },
            )
            adapters.append({"epoch": epoch + 1, "file": name, "sha256": sha, "step": step})
            if step >= total:
                break

    if termination == "wall_clock_cap":
        return frozen_drv.TrainResult(
            step,
            termination,
            adapters,
            real,
            padded,
            clock() - t0,
            frozen_drv.plan_order_sha256(plan),
            total,
            last_loss,
            checkpointing,
            None,
        )
    partial.replace(log_path)
    return frozen_drv.TrainResult(
        step,
        termination,
        adapters,
        real,
        padded,
        clock() - t0,
        frozen_drv.plan_order_sha256(plan),
        total,
        last_loss,
        checkpointing,
        log_path,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Versioned v2 multi-seed LoRA training driver")
    p.add_argument("--registration", type=Path, default=V2_REGISTRATION_PATH)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--loss-mode", choices=LOSS_MODES, default="class_balanced")
    p.add_argument("--class-weight-mode", choices=CLASS_WEIGHT_MODES, default="effective_num")
    p.add_argument("--effective-num-beta", type=float, default=0.999)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true", help="Validate registration & config only")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        reg = load_v2_registration(args.registration)
        cfg = V2TrainConfig(
            loss_mode=args.loss_mode,
            class_weight_mode=args.class_weight_mode,
            effective_num_beta=args.effective_num_beta,
            focal_gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing,
            lora_dropout=args.lora_dropout,
            weight_decay=args.weight_decay,
            max_grad_norm=args.max_grad_norm,
            max_batch_tokens=reg.batch_tokens,
        )
        cfg.validate()
        if args.seed not in reg.seeds:
            raise JobLoraV2Refusal(f"seed {args.seed} not in {reg.seeds}")
        refuse_legacy_write(args.ledger)
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "tool": TOOL,
                        "registration": reg.data["name"],
                        "registration_sha256": reg.sha256,
                        "seed": args.seed,
                        "loss_mode": cfg.loss_mode,
                        "text_mode": reg.text_mode,
                        "written_at": datetime.now(UTC).isoformat(),
                    },
                    sort_keys=True,
                )
            )
            return 0
        raise JobLoraV2Refusal(
            "full v2 training requires owner approval of fable-ruling-2026-11-28-v2-path "
            "prerequisites and a --rows-dir / --base invocation on the approved training host"
        )
    except Exception as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
