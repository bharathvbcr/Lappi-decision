"""The CUDA LoRA driver for the J5 quick arm (registration job-model-j5-lora-quick-2026-11-19).

Reads a ``qd-j5-colab-rows.v1`` directory (the Mac exporter's projection of redacted train rows
plus the
synthetic floor), trains LoRA r16/alpha16 on Qwen3.5-2B-Base with the readout arm d was scored
with (final-norm state at the last prompt token, dotted with the tied embedding rows of the slot's
K option letters, softmax over K, cross-entropy against the label), and writes per-epoch adapters,
a loss log and one flat ledger row.

It is **not** ``tools/lora_reference_run.py`` (the v1 bound-d' oracle, untouched). It reuses its
``check_linear_attention_kernels``, ``qd_train.lora``'s ``attach_lora``, ``lora_param_groups``,
``lora_schedule`` and ``qd_train.backbone.load_text_tower``.

Modes
-----
* ``train``: the registered arm (or, under a ``synthetic-only`` rows directory, the 50-step smoke
  with ``--max-steps``).
* ``smoke-parity``: no training. The base's final-norm last-position vector for every row, written
  as f32 little-endian ``vec.f32`` ``[n, hidden]`` with an ``index.json``; GDN rule ``published``
  (rule 9). It reads only a ``parity-floor`` rows directory (``qd-heads j5-export --parity-floor``:
  each floor row's bare context, cut as the J4 floor features were cut, in their feature order), and
  a ``parity-floor`` directory is read by no other mode: its ids are not slot prompts.
* ``smoke-logits``: load an adapter (sha256 pinned) and write per-row letter logits ``logits.f32``.
* ``compare-parity`` / ``compare-logits``: Mac-side comparison of two such directories (no model).

Ledger
------
Every row is quick (rule 8) and carries the registration's ``label_on_every_row`` verbatim. Rows
are flat JSON objects with ``family`` and ``kind`` like the job-model ledgers
(``ledger/job-model-j4-*.jsonl``), appended with O_APPEND and fsync: ``qd_train.ledger.RunKind``
is a closed set that cannot name ``job-model-j5-quick-train``.
A ``started`` row is appended first, so a run that is SIGKILLed still leaves evidence it began; the
terminal row (completed, killed or failed) names it.

Run (Colab VM, after tools/j5_colab_setup.sh)::

    python tools/job_lora_run.py --mode train \
        --registration campaign/job-model-j5-lora-quick-preregistered.json \
        --rows-dir rows --base /path/to/Qwen3.5-2B-Base --device cuda --dtype bf16 --seed 0 \
        --out out/seed0 --wall-clock-cap-s 18000
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import platform
import random
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

REPO: Final[Path] = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

TOOL: Final[str] = "tools/job_lora_run.py"
FAMILY: Final[str] = "job-model-j5-quick"
EXCEPTION_ID: Final[str] = "EXC-2026-11-19-J5-COLAB-TRAIN-ROWS"
REGISTRATION_NAME: Final[str] = "job-model-j5-lora-quick-2026-11-19"
REGISTRATION_FORMAT: Final[str] = "lappi-job-preregistration.v1"
REGISTRATION_REL: Final[str] = "campaign/job-model-j5-lora-quick-preregistered.json"
#: The one registration this driver binds to. Tests repoint it; nothing else does.
REGISTRATION_PATH: Path = REPO / REGISTRATION_REL
#: Committed registrations whose arm has stopped, by repo-relative path, with where the stop is
#: recorded. Every model mode refuses them (rule 2: a stop is reported, not worked around).
STOPPED_REGISTRATIONS: Final[Mapping[str, str]] = {
    REGISTRATION_REL: (
        "stopped at smoke step 2 (any fixed-probe top-1 flip): "
        "ledger/job-model-j5-quick-2026-11-19.jsonl kind job-model-j5-quick-smoke-verdict"
    ),
}
ROWS_FORMAT: Final[str] = "qd-j5-colab-rows.v1"
RUN_TARGET: Final[str] = f"cloud-train-rows:{EXCEPTION_ID}"
ROWS_SCOPES: Final[tuple[str, ...]] = ("train", "synthetic-only", "parity-floor")
#: The scopes whose rows must all be synthetic (neither opens a pool file on the Mac).
SYNTHETIC_SCOPES: Final[tuple[str, ...]] = ("synthetic-only", "parity-floor")
SLOTS: Final[tuple[str, ...]] = (
    "career.jd_role_fit",
    "career.jd_sponsorship",
    "career.jd_work_mode",
    "career.jd_seniority",
)
SOURCES: Final[tuple[str, ...]] = ("real", "synthetic")
ROW_KEYS: Final[frozenset[str]] = frozenset({"i", "slot", "source", "ids", "label", "k", "letters"})
MODES: Final[tuple[str, ...]] = (
    "train",
    "smoke-parity",
    "smoke-logits",
    "compare-parity",
    "compare-logits",
)
DEVICES: Final[tuple[str, ...]] = ("cuda", "mps", "cpu")
DTYPES: Final[tuple[str, ...]] = ("bf16", "fp32")
#: Registration hardware_and_budget.wall_clock_cap: 5 h per seed; the smoke has its own 1 h cap.
MAX_CAP_TRAIN_S: Final[float] = 5 * 3600.0
MAX_CAP_SMOKE_S: Final[float] = 3600.0
#: Bounds on what a rows file may hold, so a bad export cannot exhaust memory before a refusal.
MAX_ROWS: Final[int] = 1_000_000
MAX_ROW_TOKENS: Final[int] = 4096
MAX_OPTIONS: Final[int] = 16
#: Rows are shuffled, then length-sorted inside windows of this many, packed, and the batches are
#: shuffled: bounded padding without a length-ordered epoch.
SHUFFLE_WINDOW: Final[int] = 512
ATTN_IMPLEMENTATION: Final[str] = "sdpa"
PAD_ID: Final[int] = 0
SHA256_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")

# J3's fixed probe (crates/qd-span-extract/src/posting_arm.rs): slot order and rows per slot,
# including the reserved row.
PROBE_SLOTS: Final[tuple[str, ...]] = ("role_fit", "sponsorship", "work_mode", "seniority")
PROBE_SLOT_ROWS: Final[tuple[int, ...]] = (6, 5, 5, 6)
PROBE_BIAS_DIM: Final[int] = 1_000_000_003
#: The rule every parity row names (rule 9): the published gated-delta rule, not nanolab's default.
GDN_RULE: Final[str] = "published"

PARITY_FORMAT: Final[str] = "qd-j5-parity-vectors.v1"
LOGITS_FORMAT: Final[str] = "qd-j5-letter-logits.v1"


class JobLoraRefusal(ValueError):
    """The run was asked for something this driver refuses, before any work was paid for."""


class RunTerminated(BaseException):
    """SIGTERM arrived; the terminal row is written as killed and the signal is re-raised."""


# --- small helpers -------------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise JobLoraRefusal(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _loads(text: str, where: str) -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=lambda c: (_ for _ in ()).throw(JobLoraRefusal(f"{where}: {c} in JSON")),
        )
    except json.JSONDecodeError as exc:
        raise JobLoraRefusal(f"{where}: not valid JSON: {exc}") from exc


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def append_row(ledger: Path, row: Mapping[str, Any]) -> None:
    """One line, O_APPEND, fsync: never read-modify-write (a concurrent writer's row survives)."""
    line = json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    Path(ledger).parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(ledger, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


# --- the registration door ------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Registration:
    path: Path
    sha256: str
    data: Mapping[str, Any]
    label: str
    seeds: tuple[int, ...]
    epochs: int
    batch_tokens: int

    @property
    def pins(self) -> dict[str, str]:
        rows = self.data["rows"]
        return {
            "agreed_rows_sha256": rows["train_real"]["rows_sha256"],
            "pool_report_sha256": rows["train_real"]["pool_report_sha256"],
            "floor_rows_sha256": rows["train_synthetic"]["rows_sha256"],
            "base_safetensors_sha256": self.data["base"]["safetensors_sha256"],
        }


def _looks_like_draft(path: Path, data: Mapping[str, Any]) -> bool:
    status = data.get("status")
    return (
        ".draft." in path.name.lower()
        or data.get("draft") is True
        or (isinstance(status, str) and status.strip().lower().startswith("draft"))
    )


def load_registration(path: Path) -> Registration:
    """The registration is exactly ``REGISTRATION_PATH``, non-draft, and names this exception."""
    path = Path(path)
    if ".draft." in path.name.lower():
        raise JobLoraRefusal(
            f"--registration {path.name} is a draft: a run binds to a registration"
        )
    try:
        rel = path.resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        rel = None
    if rel in STOPPED_REGISTRATIONS:
        raise JobLoraRefusal(
            f"--registration {rel}: the arm is {STOPPED_REGISTRATIONS[rel]}; "
            "a stopped arm does not run again (rule 2)"
        )
    if path.resolve() != REGISTRATION_PATH.resolve():
        raise JobLoraRefusal(
            f"--registration {path} is not exactly {REGISTRATION_PATH}: "
            "this driver binds to one file"
        )
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise JobLoraRefusal(f"--registration {path}: unreadable: {exc}") from exc
    data = _loads(text, str(path))
    if not isinstance(data, dict):
        raise JobLoraRefusal(f"{path}: not a JSON object")
    if _looks_like_draft(path, data):
        raise JobLoraRefusal(f"{path} is a draft (status/draft field): not a registration")
    if data.get("format") != REGISTRATION_FORMAT or data.get("name") != REGISTRATION_NAME:
        raise JobLoraRefusal(
            f"{path}: format/name are not {REGISTRATION_FORMAT!r}/{REGISTRATION_NAME!r}"
        )
    if data.get("exception") != EXCEPTION_ID:
        raise JobLoraRefusal(f"{path}: exception is not {EXCEPTION_ID!r}")
    label = data.get("label_on_every_row")
    if not isinstance(label, str) or not label.strip():
        raise JobLoraRefusal(f"{path}: label_on_every_row is missing")
    try:
        trainer = data["trainer"]
        seeds = tuple(trainer["seeds"])
        schedule = trainer["schedule"]
        epochs = int(re.search(r"(\d+)\s+epochs", schedule).group(1))  # type: ignore[union-attr]
        batch_tokens = int(
            re.search(r"batch at most ([\d,]+) tokens", schedule).group(1).replace(",", "")  # type: ignore[union-attr]
        )
        reg = Registration(
            path=path,
            sha256=hashlib.sha256(raw).hexdigest(),
            data=data,
            label=label,
            seeds=seeds,
            epochs=epochs,
            batch_tokens=batch_tokens,
        )
        pins = reg.pins
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise JobLoraRefusal(
            f"{path}: the registration lacks a field this driver reads: {exc!r}"
        ) from exc
    if not seeds or not all(_is_int(s) for s in seeds):
        raise JobLoraRefusal(f"{path}: trainer.seeds is not a list of integers")
    for name, value in pins.items():
        if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
            raise JobLoraRefusal(f"{path}: pin {name} is not a sha256")
    return reg


# --- the rows door --------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Row:
    i: int
    slot: str
    source: str
    ids: tuple[int, ...]
    label: int
    k: int
    letters: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class RowsAdmission:
    directory: Path
    manifest: Mapping[str, Any]
    manifest_sha256: str
    scope: str
    rows: tuple[Row, ...]


def parse_row(obj: Any, expect_i: int, where: str) -> Row:
    if not isinstance(obj, dict) or set(obj) != ROW_KEYS:
        keys = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
        raise JobLoraRefusal(f"{where}: keys are {keys}, not exactly {sorted(ROW_KEYS)}")
    if not _is_int(obj["i"]) or obj["i"] != expect_i:
        raise JobLoraRefusal(f"{where}: i is {obj['i']!r}, the ordinal is {expect_i}")
    if obj["slot"] not in SLOTS:
        raise JobLoraRefusal(
            f"{where}: slot {obj['slot']!r} is not one of the four career.jd slots"
        )
    if obj["source"] not in SOURCES:
        raise JobLoraRefusal(f"{where}: source {obj['source']!r} is not real or synthetic")
    ids, letters = obj["ids"], obj["letters"]
    for name, arr in (("ids", ids), ("letters", letters)):
        if not isinstance(arr, list) or not all(_is_int(v) and 0 <= v < 2**32 for v in arr):
            raise JobLoraRefusal(f"{where}: {name} is not a list of u32")
    if not 1 <= len(ids) <= MAX_ROW_TOKENS:
        raise JobLoraRefusal(f"{where}: {len(ids)} ids, outside 1..{MAX_ROW_TOKENS}")
    k, label = obj["k"], obj["label"]
    if not _is_int(k) or not 2 <= k <= MAX_OPTIONS or len(letters) != k:
        raise JobLoraRefusal(
            f"{where}: k={k!r} with {len(letters)} letters (need 2..{MAX_OPTIONS})"
        )
    if len(set(letters)) != k:
        raise JobLoraRefusal(f"{where}: option letters are not distinct")
    if not _is_int(label) or not 0 <= label < k:
        raise JobLoraRefusal(f"{where}: label {label!r} is not an index below k={k}")
    return Row(expect_i, obj["slot"], obj["source"], tuple(ids), label, k, tuple(letters))


def admit_rows(rows_dir: Path, reg: Registration) -> RowsAdmission:
    """Verify the export before a token is read: manifest, exception, pins, file sha256s."""
    rows_dir = Path(rows_dir)
    manifest_path = rows_dir / "manifest.json"
    if not manifest_path.is_file():
        raise JobLoraRefusal(f"{rows_dir}: no manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    manifest = _loads(manifest_bytes.decode("utf-8"), str(manifest_path))
    if not isinstance(manifest, dict):
        raise JobLoraRefusal(f"{manifest_path}: not a JSON object")
    if manifest.get("format") != ROWS_FORMAT:
        raise JobLoraRefusal(f"manifest format is {manifest.get('format')!r}, not {ROWS_FORMAT!r}")
    if manifest.get("exception") != EXCEPTION_ID:
        raise JobLoraRefusal(
            f"manifest exception is {manifest.get('exception')!r}, not {EXCEPTION_ID!r}"
        )
    if manifest.get("registration") != REGISTRATION_REL:
        raise JobLoraRefusal(f"manifest registration is {manifest.get('registration')!r}")
    if manifest.get("registration_sha256") != reg.sha256:
        raise JobLoraRefusal("manifest registration_sha256 is not the registration file's sha256")
    if manifest.get("split") != "train" or manifest.get("redacted") is not True:
        raise JobLoraRefusal("manifest must state split 'train' and redacted true")
    if manifest.get("run_target") != RUN_TARGET:
        raise JobLoraRefusal(
            f"manifest run_target is {manifest.get('run_target')!r}, not {RUN_TARGET!r}"
        )
    scope = manifest.get("rows_scope")
    if scope not in ROWS_SCOPES:
        raise JobLoraRefusal(f"manifest rows_scope {scope!r} is not one of {list(ROWS_SCOPES)}")
    pins = manifest.get("pins")
    if not isinstance(pins, dict):
        raise JobLoraRefusal("manifest has no pins object")
    for name, want in reg.pins.items():
        if pins.get(name) != want:
            raise JobLoraRefusal(
                f"manifest pin {name} is {pins.get(name)!r}, the registration's is {want}"
            )
    tok = pins.get("tokenizer_json_sha256")
    if not isinstance(tok, str) or not SHA256_RE.fullmatch(tok):
        raise JobLoraRefusal("manifest pins.tokenizer_json_sha256 is not a sha256")
    if not isinstance(manifest.get("code_commit"), str) or not manifest["code_commit"]:
        raise JobLoraRefusal("manifest has no code_commit")
    files = manifest.get("files")
    if not isinstance(files, list) or [
        f.get("name") if isinstance(f, dict) else None for f in files
    ] != ["rows.jsonl"]:
        raise JobLoraRefusal(
            "manifest files must list exactly rows.jsonl (nothing else is uploaded)"
        )
    present = sorted(p.name for p in rows_dir.iterdir())
    if present != ["manifest.json", "rows.jsonl"]:
        raise JobLoraRefusal(
            f"{rows_dir} holds {present}, not exactly manifest.json and rows.jsonl"
        )
    entry = files[0]
    rows_path = rows_dir / "rows.jsonl"
    if (
        not SHA256_RE.fullmatch(str(entry.get("sha256")))
        or file_sha256(rows_path) != entry["sha256"]
    ):
        raise JobLoraRefusal("rows.jsonl sha256 does not match the manifest")
    if not _is_int(entry.get("bytes")) or rows_path.stat().st_size != entry["bytes"]:
        raise JobLoraRefusal("rows.jsonl size does not match the manifest")
    rows: list[Row] = []
    with rows_path.open(encoding="utf-8") as handle:
        for n, line in enumerate(handle):
            if n >= MAX_ROWS:
                raise JobLoraRefusal(f"rows.jsonl holds more than {MAX_ROWS} rows")
            rows.append(parse_row(_loads(line, f"rows.jsonl:{n + 1}"), n, f"rows.jsonl:{n + 1}"))
    if not rows:
        raise JobLoraRefusal("rows.jsonl holds no rows")
    counts = manifest.get("counts")
    want_counts = {
        "rows": len(rows),
        "by_slot": {
            s: sum(r.slot == s for r in rows) for s in SLOTS if any(r.slot == s for r in rows)
        },
        "by_source": {s: sum(r.source == s for r in rows) for s in SOURCES},
        "max_len": max(len(r.ids) for r in rows),
    }
    if not isinstance(counts, dict) or {k: counts.get(k) for k in want_counts} != want_counts:
        raise JobLoraRefusal(
            f"manifest counts {counts!r} do not match the rows read {want_counts!r}"
        )
    if scope in SYNTHETIC_SCOPES and any(r.source != "synthetic" for r in rows):
        raise JobLoraRefusal(f"rows_scope {scope} but a row's source is not synthetic")
    return RowsAdmission(
        rows_dir, manifest, hashlib.sha256(manifest_bytes).hexdigest(), scope, tuple(rows)
    )


def check_rows_fit_vocab(rows: Sequence[Row], vocab_size: int) -> None:
    for r in rows:
        top = max(max(r.ids), max(r.letters))
        if top >= vocab_size:
            raise JobLoraRefusal(
                f"row {r.i}: token id {top} is outside the model's vocab {vocab_size}"
            )


def check_base(base: Path, pin: str) -> Any:
    """The snapshot's safetensors sha256 equals the manifest pin (refused before the load)."""
    from qd_train import lora

    stored = lora.stored_dtypes(Path(base))
    if stored.safetensors_sha256 != pin:
        raise JobLoraRefusal(
            f"the snapshot's safetensors sha256 is {stored.safetensors_sha256}, "
            f"not the pinned {pin}"
        )
    return stored


# --- batching -------------------------------------------------------------------------------------


def _rng(seed: int, epoch: int) -> random.Random:
    digest = hashlib.sha256(f"j5-quick:{seed}:{epoch}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def pack(order: Sequence[int], lengths: Sequence[int], max_batch_tokens: int) -> list[list[int]]:
    """Greedy packing of ``order`` (ascending length) so rows x widest stays within the budget."""
    batches: list[list[int]] = []
    current: list[int] = []
    for idx in order:
        if lengths[idx] > max_batch_tokens:
            raise JobLoraRefusal(
                f"a {lengths[idx]}-token row exceeds --max-batch-tokens {max_batch_tokens}"
            )
        width = max(lengths[idx], max((lengths[j] for j in current), default=0))
        if current and (len(current) + 1) * width > max_batch_tokens:
            batches.append(current)
            current = []
        current.append(idx)
    if current:
        batches.append(current)
    return batches


def plan_epoch(
    lengths: Sequence[int], *, seed: int, epoch: int, max_batch_tokens: int
) -> list[list[int]]:
    """One epoch's batches: a pure function of (lengths, seed, epoch, budget)."""
    rng = _rng(seed, epoch)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    batches: list[list[int]] = []
    for start in range(0, len(order), SHUFFLE_WINDOW):
        window = sorted(order[start : start + SHUFFLE_WINDOW], key=lambda j: lengths[j])
        batches.extend(pack(window, lengths, max_batch_tokens))
    rng.shuffle(batches)
    return batches


def plan_run(
    lengths: Sequence[int], *, seed: int, epochs: int, max_batch_tokens: int
) -> list[list[list[int]]]:
    return [
        plan_epoch(lengths, seed=seed, epoch=e, max_batch_tokens=max_batch_tokens)
        for e in range(epochs)
    ]


def plan_order_sha256(plan: Sequence[Sequence[Sequence[int]]]) -> str:
    return hashlib.sha256(json.dumps(plan, separators=(",", ":")).encode()).hexdigest()


# --- the readout ----------------------------------------------------------------------------------


def collate(rows: Sequence[Row], idxs: Sequence[int], device: str) -> dict[str, Any]:
    import torch

    batch = [rows[j] for j in idxs]
    width = max(len(r.ids) for r in batch)
    kmax = max(r.k for r in batch)
    ids = torch.full((len(batch), width), PAD_ID, dtype=torch.int64)
    mask = torch.zeros((len(batch), width), dtype=torch.int64)
    letters = torch.zeros((len(batch), kmax), dtype=torch.int64)
    for b, r in enumerate(batch):
        ids[b, : len(r.ids)] = torch.tensor(r.ids, dtype=torch.int64)
        mask[b, : len(r.ids)] = 1
        letters[b, : r.k] = torch.tensor(r.letters, dtype=torch.int64)
    return {
        "ids": ids.to(device),
        "mask": mask.to(device),
        "last": torch.tensor([len(r.ids) - 1 for r in batch], dtype=torch.int64, device=device),
        "letters": letters.to(device),
        "k": torch.tensor([r.k for r in batch], dtype=torch.int64, device=device),
        "label": torch.tensor([r.label for r in batch], dtype=torch.int64, device=device),
        "real_tokens": sum(len(r.ids) for r in batch),
        "padded_tokens": width * len(batch),
    }


def last_hidden(model: Any, batch: Mapping[str, Any]) -> Any:
    """Final-norm state at each row's last real position: ``[B, hidden]``."""
    import torch

    out = model(input_ids=batch["ids"], attention_mask=batch["mask"]).last_hidden_state
    return out[torch.arange(out.shape[0], device=out.device), batch["last"]]


def letter_logits(hidden: Any, embedding: Any, letters: Any, k: Any) -> Any:
    """Dot ``hidden`` with the embedding rows of each row's letters; positions past k are -inf."""
    import torch

    rows = embedding[letters].float()
    logits = torch.einsum("bkh,bh->bk", rows, hidden.float())
    valid = torch.arange(letters.shape[1], device=letters.device)[None, :] < k[:, None]
    return logits.masked_fill(~valid, float("-inf"))


def choice_loss(hidden: Any, embedding: Any, batch: Mapping[str, Any]) -> Any:
    import torch.nn.functional as F

    return F.cross_entropy(
        letter_logits(hidden, embedding, batch["letters"], batch["k"]), batch["label"]
    )


# --- the model ------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LoadedBase:
    tower: Any
    stored: Any
    kernels: dict[str, str]


def check_device_dtype(device: str, dtype: str) -> None:
    if device not in DEVICES or dtype not in DTYPES:
        raise JobLoraRefusal(
            f"--device {device!r} --dtype {dtype!r}: device in {DEVICES}, dtype in {DTYPES}"
        )
    if device == "cpu" and dtype == "bf16":
        raise JobLoraRefusal("cpu runs fp32 only")
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise JobLoraRefusal("--device cuda but torch.cuda.is_available() is False")
    if device == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise JobLoraRefusal("--device mps but MPS is not available")


def load_base(
    base: Path,
    *,
    device: str,
    dtype: str,
    width: int,
    spec_from_checkpoint: Callable[[Path], Any] | None = None,
) -> LoadedBase:
    """The frozen base (stored-F32 tensors kept), with the kernels it bound checked."""
    from qd_train import lora
    from qd_train.backbone import load_text_tower
    from qd_train.memory import ADAMW_BF16, ADAMW_FP32
    from qd_train.memory import spec_from_checkpoint as measured_spec

    stored = lora.stored_dtypes(Path(base))
    spec = (spec_from_checkpoint or measured_spec)(Path(base))
    tower = load_text_tower(
        Path(base),
        gradient_checkpointing=True,
        optimizer=ADAMW_BF16 if dtype == "bf16" else ADAMW_FP32,
        attn_implementation=ATTN_IMPLEMENTATION,
        device=device,
        dtype=dtype,
        rows=1,
        width=width,
        spec=spec,
        keep_stored_dtype=stored.f32_names,
        training=False,
    )
    return LoadedBase(tower, stored, check_kernels(device, tower.linear_attention_kernels))


def check_kernels(device: str, bound: Mapping[str, str]) -> dict[str, str]:
    """The kernels the tower bound; CUDA refuses the torch reference.
    The one check, imported from tools/lora_reference_run.py rather than copied."""
    from lora_reference_run import check_linear_attention_kernels

    return dict(check_linear_attention_kernels(device, bound))


def checkpointing_state(model: Any) -> dict[str, Any]:
    """Train mode and the per-layer checkpoint flags, read back (AUDIT/colab-bench caveat 7:
    HF checkpoints only in train mode, and from_pretrained leaves eval mode)."""
    layers = list(getattr(model, "layers", []))
    return {
        "training": bool(model.training),
        "layers": len(layers),
        "layers_checkpointed": sum(
            bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers
        ),
    }


def require_checkpointed_train_mode(model: Any) -> dict[str, Any]:
    state = checkpointing_state(model)
    if (
        not state["training"]
        or state["layers"] == 0
        or state["layers_checkpointed"] != state["layers"]
    ):
        raise JobLoraRefusal(
            f"gradient checkpointing is not live before step 0: {state} "
            "(needs train mode and every layer flagged)"
        )
    return state


def save_adapter(model: Any, path: Path, metadata: Mapping[str, str]) -> str:
    """Adapter-only safetensors (LoRA A/B, f32), written to a temp name then renamed; its sha256."""
    from safetensors.torch import save_file

    from qd_train import lora

    path = Path(path)
    if os.path.lexists(path):
        raise JobLoraRefusal(f"{path} already exists: refusing to overwrite a result")
    tensors = {name: p.detach().to("cpu").contiguous() for name, p in lora.lora_parameters(model)}
    if not tensors:
        raise JobLoraRefusal("the model carries no LoRA parameters to save")
    tmp = path.with_name(path.name + ".partial")
    save_file(tensors, str(tmp), metadata=dict(metadata))
    tmp.replace(path)
    return file_sha256(path)


def load_adapter(model: Any, path: Path, expect_sha256: str) -> None:
    from safetensors.torch import load_file

    from qd_train import lora

    if file_sha256(Path(path)) != expect_sha256:
        raise JobLoraRefusal(f"{path}: sha256 is not the pinned {expect_sha256}")
    saved = load_file(str(path))
    have = dict(lora.lora_parameters(model))
    if set(saved) != set(have):
        raise JobLoraRefusal(f"{path}: adapter keys differ from the model's LoRA parameters")
    import torch

    with torch.no_grad():
        for name, tensor in saved.items():
            if tuple(tensor.shape) != tuple(have[name].shape):
                raise JobLoraRefusal(f"{path}: {name} has shape {tuple(tensor.shape)}")
            have[name].copy_(tensor.to(have[name].device, have[name].dtype))


# --- training -------------------------------------------------------------------------------------


@dataclasses.dataclass
class TrainResult:
    steps: int
    termination: str
    adapters: list[dict[str, Any]]
    real_tokens: int
    padded_tokens: int
    train_wall_s: float
    plan_sha256: str
    total_steps: int
    final_loss: float | None
    checkpointing: dict[str, Any]
    loss_log: Path | None


def train_adapter(
    model: Any,
    rows: Sequence[Row],
    *,
    seed: int,
    epochs: int,
    max_batch_tokens: int,
    device: str,
    out: Path,
    cap_s: float,
    max_steps: int | None = None,
    clock: Callable[[], float] = time.monotonic,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> TrainResult:
    """The loop. ``model`` is the text tower with LoRA attached; only LoRA parameters train."""
    import torch

    from qd_train import lora
    from qd_train.memory import ADAMW_FP32
    from qd_train.optim import apply_lr, build_optimizer

    if not 0.0 < cap_s <= MAX_CAP_TRAIN_S:
        raise JobLoraRefusal(f"--wall-clock-cap-s must be in (0, {MAX_CAP_TRAIN_S}], got {cap_s}")
    lengths = [len(r.ids) for r in rows]
    plan = plan_run(lengths, seed=seed, epochs=epochs, max_batch_tokens=max_batch_tokens)
    planned = sum(len(e) for e in plan)
    total = planned if max_steps is None else min(planned, max_steps)
    if total < 2:
        raise JobLoraRefusal(f"the schedule has {total} step(s); lora_schedule needs at least 2")
    schedule = lora.lora_schedule(total)
    groups = lora.lora_param_groups(model)
    trainable = [p for g in groups for p in g["params"]]
    optimizer = build_optimizer(groups, spec=ADAMW_FP32, lr=lora.LORA_LR, total_steps=total)
    embedding = model.get_input_embeddings().weight
    checkpointing = require_checkpointed_train_mode(model)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "loss-log.jsonl"
    partial = out / "loss-log.jsonl.partial"
    if os.path.lexists(log_path) or os.path.lexists(partial):
        raise JobLoraRefusal(f"{log_path} already exists: refusing to overwrite a result")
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
                batch = collate(rows, idxs, device)
                lr = schedule.lr_at(step)
                apply_lr(optimizer, lr)
                loss = choice_loss(last_hidden(model, batch), embedding, batch)
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                if not math.isfinite(norm) or not math.isfinite(float(loss.detach())):
                    raise JobLoraRefusal(f"non-finite loss or gradient norm at step {step}")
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
            sha = save_adapter(
                model, out / name, {"epoch": str(epoch + 1), "seed": str(seed), "family": FAMILY}
            )
            adapters.append({"epoch": epoch + 1, "file": name, "sha256": sha, "step": step})
            if step >= total:
                break
    if termination == "max_steps" or (termination == "steps_exhausted" and step < planned):
        termination = "max_steps"
        name = f"adapter-step{step}.safetensors"
        if not adapters or adapters[-1]["step"] != step:
            sha = save_adapter(
                model, out / name, {"step": str(step), "seed": str(seed), "family": FAMILY}
            )
            adapters.append({"epoch": None, "file": name, "sha256": sha, "step": step})
    if termination == "wall_clock_cap":
        return TrainResult(
            step,
            termination,
            adapters,
            real,
            padded,
            clock() - t0,
            plan_order_sha256(plan),
            total,
            last_loss,
            checkpointing,
            None,
        )
    partial.replace(log_path)
    return TrainResult(
        step,
        termination,
        adapters,
        real,
        padded,
        clock() - t0,
        plan_order_sha256(plan),
        total,
        last_loss,
        checkpointing,
        log_path,
    )


# --- the probe, parity and logits comparisons -----------------------------------------------------


def probe_weights(slot: int, rows: int, hidden: int) -> tuple[Any, Any]:
    """J3's fixed probe, bit-exact with ``posting_arm::probe_weight``: f32 weights and biases."""
    import numpy as np

    d = np.arange(hidden, dtype=np.int64)[None, :]
    r = np.arange(rows, dtype=np.int64)[:, None]

    def weight(dim: Any) -> Any:
        u = (slot * 1_000_003 + r * 1_000_033 + dim) % 10_007
        return u.astype(np.float32) / np.float32(10_007.0) - np.float32(0.5)

    return weight(d), weight(np.full((1, 1), PROBE_BIAS_DIM, dtype=np.int64))[:, 0]


def probe_tops(vectors: Any) -> Any:
    """Top-1 per (vector, slot): f64 dot accumulated in order from the bias, one f32 round, ties to
    the lower row (``ChoiceHead::logits`` and ``posting_oracle.slot_top``)."""
    import numpy as np

    vectors = np.asarray(vectors, dtype=np.float32)
    hidden = vectors.shape[1]
    tops = np.zeros((vectors.shape[0], len(PROBE_SLOTS)), dtype=np.int64)
    for s, rows in enumerate(PROBE_SLOT_ROWS):
        w, b = probe_weights(s, rows, hidden)
        for n, vec in enumerate(vectors):
            terms = np.concatenate(
                [b.astype(np.float64)[:, None], w.astype(np.float64) * vec.astype(np.float64)],
                axis=1,
            )
            scores = np.cumsum(terms, axis=1)[:, -1].astype(np.float32)
            tops[n, s] = int(np.argmax(scores))
    return tops


def compare_vectors(vec_a: Any, vec_b: Any) -> dict[str, Any]:
    """Candidate ``vec_a`` against reference ``vec_b`` (both ``[n, hidden]``): row relative L2
    (||a-b|| / ||b||) and the fixed probe's top-1 flips counted per (row, slot)."""
    import numpy as np

    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] == 0:
        raise JobLoraRefusal(f"cannot compare vectors of shape {a.shape} and {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise JobLoraRefusal("a vector is non-finite")
    num = np.linalg.norm(a.astype(np.float64) - b.astype(np.float64), axis=1)
    den = np.linalg.norm(b.astype(np.float64), axis=1)
    rel = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.where(num > 0, np.inf, 0.0))
    flips = probe_tops(a) != probe_tops(b)
    return {
        "rows": int(a.shape[0]),
        "max_row_rel_l2": float(rel.max()),
        "mean_row_rel_l2": float(rel.mean()),
        "top1_flips": int(flips.sum()),
        "flipped_rows": int(flips.any(axis=1).sum()),
        "per_slot_flips": {s: int(flips[:, i].sum()) for i, s in enumerate(PROBE_SLOTS)},
        "stop_condition_met": bool(flips.any()),
        "probe": "posting_arm::probe_weight, reproduced in Python; pinned by bit tests",
    }


def compare_logits(logits_a: Any, logits_b: Any, k: Sequence[int]) -> dict[str, Any]:
    """Argmax flips between two ``[n, kmax]`` letter-logit arrays over each row's first k."""
    import numpy as np

    a, b = np.asarray(logits_a, dtype=np.float32), np.asarray(logits_b, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != len(k):
        raise JobLoraRefusal(
            f"cannot compare logits of shape {a.shape} and {b.shape} for {len(k)} rows"
        )
    flips = 0
    worst = 0.0
    for n, kn in enumerate(k):
        ra, rb = a[n, :kn], b[n, :kn]
        if not (np.isfinite(ra).all() and np.isfinite(rb).all()):
            raise JobLoraRefusal(f"row {n}: a valid letter logit is non-finite")
        flips += int(np.argmax(ra) != np.argmax(rb))
        worst = max(worst, float(np.abs(ra - rb).max()))
    return {"rows": int(a.shape[0]), "argmax_flips": flips, "max_abs_diff": worst}


def read_f32_matrix(path: Path, width: int) -> Any:
    import numpy as np

    size = Path(path).stat().st_size
    if width < 1 or size % (4 * width) != 0 or size == 0:
        raise JobLoraRefusal(f"{path}: {size} bytes is not a whole number of rows of {width} f32")
    return np.fromfile(path, dtype="<f4").reshape(-1, width)


def run_compare(mode: str, dir_a: Path, dir_b: Path) -> dict[str, Any]:
    name, fmt = (
        ("vec.f32", PARITY_FORMAT) if mode == "compare-parity" else ("logits.f32", LOGITS_FORMAT)
    )
    idx = []
    for d in (dir_a, dir_b):
        index = _loads((Path(d) / "index.json").read_text(encoding="utf-8"), str(d))
        if index.get("format") != fmt:
            raise JobLoraRefusal(f"{d}: index format is {index.get('format')!r}, not {fmt!r}")
        idx.append(index)
    if idx[0]["ordinals"] != idx[1]["ordinals"] or idx[0].get("rows_manifest_sha256") != idx[1].get(
        "rows_manifest_sha256"
    ):
        raise JobLoraRefusal("the two directories do not describe the same rows")
    width = idx[0]["hidden"] if mode == "compare-parity" else idx[0]["kmax"]
    a, b = (read_f32_matrix(Path(d) / name, width) for d in (dir_a, dir_b))
    if mode == "compare-parity":
        return compare_vectors(a, b)
    return compare_logits(a, b, idx[0]["k"])


# --- the smoke modes' forward ---------------------------------------------------------------------


def eval_batches(rows: Sequence[Row], max_batch_tokens: int) -> list[list[int]]:
    order = sorted(range(len(rows)), key=lambda j: (len(rows[j].ids), j))
    return pack(order, [len(r.ids) for r in rows], max_batch_tokens)


def forward_rows(
    model: Any,
    rows: Sequence[Row],
    *,
    device: str,
    max_batch_tokens: int,
    cap_s: float,
    want: str,
    clock: Callable[[], float] = time.monotonic,
) -> Any:
    """Eval-mode, no-grad forward in ordinal order; ``want`` is 'vectors' or 'logits'."""
    import numpy as np
    import torch

    model.eval()
    embedding = model.get_input_embeddings().weight
    kmax = max(r.k for r in rows)
    out: Any = None
    t0 = clock()
    with torch.no_grad():
        for idxs in eval_batches(rows, max_batch_tokens):
            if clock() - t0 >= cap_s:
                raise JobLoraRefusal(
                    f"wall-clock cap {cap_s}s reached before every row was forwarded"
                )
            batch = collate(rows, idxs, device)
            hidden = last_hidden(model, batch)
            vals = (
                hidden.float()
                if want == "vectors"
                else letter_logits(hidden, embedding, batch["letters"], batch["k"])
            )
            vals = vals.cpu().numpy()
            if out is None:
                out = np.full(
                    (len(rows), vals.shape[1] if want == "vectors" else kmax),
                    np.nan if want == "vectors" else -np.inf,
                    dtype=np.float32,
                )
            for b, j in enumerate(idxs):
                out[j, : vals.shape[1]] = vals[b]
    if want == "vectors" and not np.isfinite(out).all():
        raise JobLoraRefusal("a final-norm vector is non-finite")
    return out


# --- run orchestration ----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RunConfig:
    mode: str
    registration: Path
    rows_dir: Path
    base: Path
    device: str
    dtype: str
    seed: int
    epochs: int | None
    max_batch_tokens: int | None
    out: Path
    wall_clock_cap_s: float
    max_steps: int | None = None
    adapter: Path | None = None
    adapter_sha256: str | None = None
    reference_vec: Path | None = None


def check_config(cfg: RunConfig, reg: Registration, adm: RowsAdmission) -> list[str]:
    """Refusals that need no model; returns the departures from the registered schedule."""
    if cfg.mode not in MODES[:3]:
        raise JobLoraRefusal(f"mode {cfg.mode!r}")
    if not _is_int(cfg.seed) or cfg.seed not in reg.seeds:
        raise JobLoraRefusal(
            f"--seed {cfg.seed!r} is not one of the registered seeds {list(reg.seeds)}"
        )
    cap = (
        MAX_CAP_SMOKE_S
        if (cfg.mode != "train" or adm.scope == "synthetic-only")
        else MAX_CAP_TRAIN_S
    )
    if not 0.0 < cfg.wall_clock_cap_s <= cap:
        raise JobLoraRefusal(
            f"--wall-clock-cap-s must be in (0, {cap}] here, got {cfg.wall_clock_cap_s}"
        )
    if cfg.max_steps is not None and (
        cfg.mode != "train"
        or adm.scope != "synthetic-only"
        or not _is_int(cfg.max_steps)
        or cfg.max_steps < 2
    ):
        raise JobLoraRefusal(
            "--max-steps (>= 2) is admitted only for train mode over a synthetic-only rows "
            "directory"
        )
    if cfg.epochs is not None and (not _is_int(cfg.epochs) or cfg.epochs < 1):
        raise JobLoraRefusal(f"--epochs must be a positive integer, got {cfg.epochs!r}")
    if cfg.max_batch_tokens is not None and (
        not _is_int(cfg.max_batch_tokens) or cfg.max_batch_tokens < 1
    ):
        raise JobLoraRefusal(
            f"--max-batch-tokens must be a positive integer, got {cfg.max_batch_tokens!r}"
        )
    if cfg.mode == "smoke-logits" and (
        cfg.adapter is None or not cfg.adapter_sha256 or not SHA256_RE.fullmatch(cfg.adapter_sha256)
    ):
        raise JobLoraRefusal("smoke-logits needs --adapter and --adapter-sha256 (64 hex)")
    if cfg.mode != "smoke-logits" and (cfg.adapter is not None or cfg.adapter_sha256 is not None):
        raise JobLoraRefusal("--adapter is only for smoke-logits")
    if cfg.mode != "smoke-parity" and cfg.reference_vec is not None:
        raise JobLoraRefusal("--reference-vec is only for smoke-parity")
    if (cfg.mode == "smoke-parity") != (adm.scope == "parity-floor"):
        raise JobLoraRefusal(
            f"mode {cfg.mode} over rows_scope {adm.scope}: smoke-parity reads only a "
            "parity-floor rows directory, and a parity-floor directory (bare contexts, not slot "
            "prompts) is read by no other mode"
        )
    departures = []
    if cfg.epochs is not None and cfg.epochs != reg.epochs:
        departures.append(f"epochs {cfg.epochs} (registered {reg.epochs})")
    if cfg.max_batch_tokens is not None and cfg.max_batch_tokens != reg.batch_tokens:
        departures.append(
            f"max_batch_tokens {cfg.max_batch_tokens} (registered {reg.batch_tokens})"
        )
    if cfg.max_steps is not None:
        departures.append(f"max_steps {cfg.max_steps}: a truncated smoke schedule")
    if cfg.dtype != "bf16" or cfg.device != "cuda":
        departures.append(f"device/dtype {cfg.device}/{cfg.dtype} (registered: cuda bf16)")
    return departures


def check_out_fresh(out: Path) -> None:
    for name in ("loss-log.jsonl", "loss-log.jsonl.partial", "vec.f32", "logits.f32", "index.json"):
        if os.path.lexists(Path(out) / name):
            raise JobLoraRefusal(
                f"{Path(out) / name} already exists: refusing to overwrite a result"
            )
    for p in Path(out).glob("adapter-*.safetensors*") if Path(out).is_dir() else []:
        raise JobLoraRefusal(f"{p} already exists: refusing to overwrite a result")


def _git_commit() -> str:
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "not_run: no git checkout here (trainer_sha256 identifies the code)"


def environment(device: str) -> dict[str, Any]:
    import importlib.metadata as md

    import torch

    def ver(pkg: str) -> str:
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return "not installed"

    env: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device,
        **{
            p: ver(p)
            for p in (
                "transformers",
                "safetensors",
                "flash-linear-attention",
                "fla-core",
                "causal-conv1d",
                "numpy",
            )
        },
    }
    if device == "cuda":
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def base_row(
    cfg: RunConfig, reg: Registration, adm: RowsAdmission, kind: str, departures: list[str]
) -> dict[str, Any]:
    reasons = [
        "quick (rule 8): exploratory J5 arm; cannot promote",
        f"mode {cfg.mode}",
        f"rows_scope {adm.scope}",
        *departures,
    ]
    return {
        "family": FAMILY,
        "kind": kind,
        "quick": True,
        "quick_reason": "; ".join(reasons),
        "label": reg.label,
        "exception": EXCEPTION_ID,
        "registration": {"path": REGISTRATION_REL, "sha256": reg.sha256, "name": REGISTRATION_NAME},
        "rows_manifest_sha256": adm.manifest_sha256,
        "rows_scope": adm.scope,
        "rows": adm.manifest["counts"],
        "rows_files": adm.manifest["files"],
        "pins": adm.manifest["pins"],
        "seed": cfg.seed,
        "device": cfg.device,
        "dtype": cfg.dtype,
        "code": {
            "trainer_sha256": file_sha256(Path(__file__)),
            "commit": _git_commit(),
            "tool": TOOL,
        },
    }


def run(
    cfg: RunConfig, *, spec_from_checkpoint: Callable[[Path], Any] | None = None
) -> dict[str, Any]:
    """Admit, then run one mode. Returns the terminal row."""
    reg = load_registration(cfg.registration)
    adm = admit_rows(cfg.rows_dir, reg)
    departures = check_config(cfg, reg, adm)
    check_device_dtype(cfg.device, cfg.dtype)
    check_out_fresh(cfg.out)
    stored = check_base(cfg.base, adm.manifest["pins"]["base_safetensors_sha256"])
    epochs = cfg.epochs if cfg.epochs is not None else reg.epochs
    budget = cfg.max_batch_tokens if cfg.max_batch_tokens is not None else reg.batch_tokens
    rows = adm.rows
    widest = max(len(r.ids) for r in rows)
    if widest > budget:
        raise JobLoraRefusal(f"a {widest}-token row exceeds --max-batch-tokens {budget}")
    kind = {
        "train": "job-model-j5-quick-train",
        "smoke-parity": "job-model-j5-quick-smoke-parity",
        "smoke-logits": "job-model-j5-quick-smoke-logits",
    }[cfg.mode]
    ledger = cfg.out / "ledger.jsonl"
    cfg.out.mkdir(parents=True, exist_ok=True)
    head = base_row(cfg, reg, adm, kind, departures)
    run_id = str(uuid.uuid4())
    t0 = time.monotonic()
    started = {
        **head,
        "status": "started",
        "run_id": run_id,
        "ts_utc": datetime.now(UTC).isoformat(),
        "wall_clock_cap_s": cfg.wall_clock_cap_s,
        "environment": environment(cfg.device),
    }
    append_row(ledger, started)

    def terminal(status: str, extra: Mapping[str, Any]) -> dict[str, Any]:
        row = {
            **head,
            "status": status,
            "ends_run_id": run_id,
            "run_id": str(uuid.uuid4()),
            "ts_utc": datetime.now(UTC).isoformat(),
            "wall_s": time.monotonic() - t0,
            "environment": started["environment"],
            **extra,
        }
        append_row(ledger, row)
        return row

    def on_term(signum: int, frame: Any) -> None:
        raise RunTerminated(signal.Signals(signum).name)

    previous = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError):  # not the main thread: the except path still writes
            previous[sig] = signal.signal(sig, on_term)
    try:
        extra = _run_mode(cfg, reg, adm, stored, epochs, budget, spec_from_checkpoint)
    except RunTerminated as exc:
        terminal("killed", {"termination": f"signal {exc}"})
        raise
    except BaseException as exc:
        terminal("failed", {"error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    status = "killed" if extra.get("termination") == "wall_clock_cap" else "completed"
    return terminal(status, extra)


def _run_mode(
    cfg: RunConfig,
    reg: Registration,
    adm: RowsAdmission,
    stored: Any,
    epochs: int,
    budget: int,
    spec_from_checkpoint: Callable[[Path], Any] | None,
) -> dict[str, Any]:
    import torch

    from qd_train import lora

    rows = adm.rows
    widest = max(len(r.ids) for r in rows)
    loaded = load_base(
        cfg.base,
        device=cfg.device,
        dtype=cfg.dtype,
        width=widest,
        spec_from_checkpoint=spec_from_checkpoint,
    )
    model = loaded.tower.model
    check_rows_fit_vocab(rows, loaded.tower.vocab_size)
    common: dict[str, Any] = {
        "train.linear_attention_kernels": json.dumps(loaded.kernels, sort_keys=True),
        "base_safetensors_sha256": loaded.stored.safetensors_sha256,
        "dtype_map_sha256": loaded.stored.dtype_map_sha256,
        "attn_implementation": loaded.tower.attn_implementation,
        "batching": {"max_batch_tokens": budget, "shuffle_window": SHUFFLE_WINDOW},
    }
    if cfg.device == "cpu":
        torch.use_deterministic_algorithms(True)
    if cfg.mode == "smoke-parity":
        t0 = time.monotonic()
        vecs = forward_rows(
            model,
            rows,
            device=cfg.device,
            max_batch_tokens=budget,
            cap_s=cfg.wall_clock_cap_s,
            want="vectors",
        )
        vec_path = cfg.out / "vec.f32"
        vecs.astype("<f4").tofile(vec_path)
        index = {
            "format": PARITY_FORMAT,
            "n": len(rows),
            "hidden": int(vecs.shape[1]),
            "ordinals": [r.i for r in rows],
            "rows_manifest_sha256": adm.manifest_sha256,
            "rule": GDN_RULE,
            "dtype": cfg.dtype,
            "device": cfg.device,
        }
        (cfg.out / "index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
        extra = {
            **common,
            "rule": GDN_RULE,
            "vec_sha256": file_sha256(vec_path),
            "hidden": index["hidden"],
            "forward_wall_s": time.monotonic() - t0,
            "termination": "steps_exhausted",
            "vectors_are": "base final-norm hidden at each row's last prompt position (no adapter)",
        }
        if cfg.reference_vec is not None:
            ref = read_f32_matrix(cfg.reference_vec, index["hidden"])
            extra["compare_to_reference"] = {
                "reference_sha256": file_sha256(cfg.reference_vec),
                **compare_vectors(vecs, ref),
            }
        return extra
    torch.manual_seed(cfg.seed)
    adapter = lora.attach_lora(model, seed=cfg.seed)
    a_digest = lora.lora_a_digest(model)
    if a_digest != lora.lora_a_rule_digest(lora.adapted_in_features(model), seed=cfg.seed):
        raise JobLoraRefusal(
            f"the LoRA-A digest {a_digest} is not the registered rule's at seed {cfg.seed}"
        )
    common.update(
        {
            "lora_a_digest": a_digest,
            "lora": {
                "r": adapter.r,
                "alpha": adapter.alpha,
                "dropout": 0.0,
                "adapted_linears": len(adapter.module_names),
                "lr": lora.LORA_LR,
                "weight_decay": lora.LORA_WEIGHT_DECAY,
                "max_grad_norm": 1.0,
                "schedule": "qd_train.lora.lora_schedule",
            },
        }
    )
    if cfg.mode == "smoke-logits":
        assert cfg.adapter is not None and cfg.adapter_sha256 is not None
        load_adapter(model, cfg.adapter, cfg.adapter_sha256)
        logits = forward_rows(
            model,
            rows,
            device=cfg.device,
            max_batch_tokens=budget,
            cap_s=cfg.wall_clock_cap_s,
            want="logits",
        )
        path = cfg.out / "logits.f32"
        logits.astype("<f4").tofile(path)
        index = {
            "format": LOGITS_FORMAT,
            "n": len(rows),
            "kmax": int(logits.shape[1]),
            "k": [r.k for r in rows],
            "ordinals": [r.i for r in rows],
            "rows_manifest_sha256": adm.manifest_sha256,
            "adapter_sha256": cfg.adapter_sha256,
            "dtype": cfg.dtype,
            "device": cfg.device,
        }
        (cfg.out / "index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
        return {
            **common,
            "logits_sha256": file_sha256(path),
            "adapter_sha256": cfg.adapter_sha256,
            "termination": "steps_exhausted",
        }
    # load_text_tower leaves train mode on; train_adapter reads it back and refuses otherwise.
    model.train()
    result = train_adapter(
        model,
        rows,
        seed=cfg.seed,
        epochs=epochs,
        max_batch_tokens=budget,
        device=cfg.device,
        out=cfg.out,
        cap_s=cfg.wall_clock_cap_s,
        max_steps=cfg.max_steps,
    )
    return {
        **common,
        "termination": result.termination,
        "optimizer_steps": result.steps,
        "total_steps_planned": result.total_steps,
        "epochs": epochs,
        "adapters": result.adapters,
        "batch_plan_sha256": result.plan_sha256,
        "final_loss": result.final_loss,
        "gradient_checkpointing": {"requested": True, **result.checkpointing},
        "real_tokens": result.real_tokens,
        "padded_tokens": result.padded_tokens,
        "train_wall_s": result.train_wall_s,
        "tokens_per_s": result.real_tokens / result.train_wall_s
        if result.train_wall_s > 0
        else None,
        "padded_tokens_per_s": result.padded_tokens / result.train_wall_s
        if result.train_wall_s > 0
        else None,
        "loss_log": None
        if result.loss_log is None
        else {"file": result.loss_log.name, "sha256": file_sha256(result.loss_log)},
        "loss_log_partial": result.loss_log is None,
    }


# --- command line ---------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mode", choices=MODES, default="train")
    p.add_argument("--registration", type=Path)
    p.add_argument("--rows-dir", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--device", choices=DEVICES)
    p.add_argument("--dtype", choices=DTYPES)
    p.add_argument("--seed", type=int)
    p.add_argument("--epochs", type=int, default=None, help="default: the registration's")
    p.add_argument(
        "--max-batch-tokens", type=int, default=None, help="default: the registration's 16384"
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--wall-clock-cap-s", type=float)
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="synthetic-only smoke: stop after N optimizer steps",
    )
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--adapter-sha256", default=None)
    p.add_argument(
        "--reference-vec",
        type=Path,
        default=None,
        help="smoke-parity: f32 [n, hidden] reference to compare",
    )
    p.add_argument("--compare-a", type=Path)
    p.add_argument("--compare-b", type=Path)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = parse_args(argv)
    if a.mode.startswith("compare-"):
        if a.compare_a is None or a.compare_b is None:
            raise JobLoraRefusal("compare modes need --compare-a and --compare-b")
        print(json.dumps(run_compare(a.mode, a.compare_a, a.compare_b), indent=2, sort_keys=True))
        return 0
    missing = [
        n
        for n in (
            "registration",
            "rows_dir",
            "base",
            "device",
            "dtype",
            "seed",
            "out",
            "wall_clock_cap_s",
        )
        if getattr(a, n) is None
    ]
    if missing:
        raise JobLoraRefusal(f"missing required argument(s): {missing}")
    cfg = RunConfig(
        mode=a.mode,
        registration=a.registration,
        rows_dir=a.rows_dir,
        base=a.base,
        device=a.device,
        dtype=a.dtype,
        seed=a.seed,
        epochs=a.epochs,
        max_batch_tokens=a.max_batch_tokens,
        out=a.out,
        wall_clock_cap_s=a.wall_clock_cap_s,
        max_steps=a.max_steps,
        adapter=a.adapter,
        adapter_sha256=a.adapter_sha256,
        reference_vec=a.reference_vec,
    )
    row = run(cfg)
    print(json.dumps(row, indent=2, sort_keys=True))
    return 0 if row["status"] == "completed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
