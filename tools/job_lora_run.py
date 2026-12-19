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
(``ledger/job-model-j4-*.jsonl``), appended on the prev_row_hash chain by
``qd_train.ledger.Ledger.append_flat`` (``qd_train.ledger.RunKind`` is a closed set that cannot
name ``job-model-j5-quick-train``, so they are not LedgerRows).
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
QUICK2_NAME: Final[str] = "job-model-lora-quick2-2026-11-19"
QUICK2_REL: Final[str] = "campaign/job-model-lora-quick2-preregistered.json"
#: The successor's registration. Tests repoint it; nothing else does.
QUICK2_REGISTRATION_PATH: Path = REPO / QUICK2_REL
QUICK2_EXCEPTION_ID: Final[str] = "EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS"
#: Where the successor's record-only amendment pins the gate rows.
QUICK2_AMENDMENT: Final[str] = "amendment_2026_11_19_gate_readings_and_row_pins"
#: The gate adapter: 50 LoRA steps at seed 0 (gate.adapter).
QUICK2_GATE_STEPS: Final[int] = 50
QUICK2_GATE_SEED: Final[int] = 0
#: gate.rows.minimum: a slot with fewer rows is not_run, never pass.
QUICK2_MIN_ROWS_PER_SLOT: Final[int] = 500
#: gate.bound: flips <= floor(0.005 n), in integers flips * 200 <= n.
QUICK2_FLIP_DENOMINATOR: Final[int] = 200


@dataclasses.dataclass(frozen=True)
class Binding:
    """One row of the closed registration table."""

    name: str
    rel: str
    family: str
    kind_prefix: str
    #: The exception id the registration names.
    exception: str
    #: The scopes whose manifests state the exception and pass the cloud-train-rows door; the
    #: other scopes are synthetic and state none.
    in_force_scopes: tuple[str, ...]
    scopes: tuple[str, ...]
    #: The per-seed wall-clock cap of a train run (the registration's hardware_and_budget).
    train_cap_s: float
    #: Where the stop is recorded, for a stopped arm; every model mode refuses it.
    stopped: str | None = None


J5_BINDING: Final[Binding] = Binding(
    name=REGISTRATION_NAME,
    rel=REGISTRATION_REL,
    family=FAMILY,
    kind_prefix="job-model-j5-quick",
    exception=EXCEPTION_ID,
    in_force_scopes=("train", "synthetic-only", "parity-floor"),
    scopes=("train", "synthetic-only", "parity-floor"),
    train_cap_s=5 * 3600.0,
    stopped=(
        "stopped at smoke step 2 (any fixed-probe top-1 flip): "
        "ledger/job-model-j5-quick-2026-11-19.jsonl kind job-model-j5-quick-smoke-verdict"
    ),
)
QUICK2_BINDING: Final[Binding] = Binding(
    name=QUICK2_NAME,
    rel=QUICK2_REL,
    family="job-model-lora-quick2",
    kind_prefix="job-model-lora-quick2",
    exception=QUICK2_EXCEPTION_ID,
    # In force for train only, by amendment_2026_11_19_exception_in_force_and_training_readings.
    in_force_scopes=("train",),
    scopes=("synthetic-only", "gate-rows", "train"),
    train_cap_s=9 * 3600.0,
)
#: The successor's total train wall-clock cap and its projection rule
#: (amendment_2026_11_19_exception_in_force_and_training_readings.training_readings).
QUICK2_TOTAL_CAP_S: Final[float] = 27 * 3600.0
QUICK2_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
QUICK2_IN_FORCE_AMENDMENT: Final[str] = (
    "amendment_2026_11_19_exception_in_force_and_training_readings"
)
#: The closed table: a registration this driver runs is one of these files, nothing else.
REGISTRATIONS: Final[tuple[Binding, ...]] = (J5_BINDING, QUICK2_BINDING)
#: Committed registrations whose arm has stopped, by repo-relative path (from the table).
STOPPED_REGISTRATIONS: Final[Mapping[str, str]] = {
    b.rel: b.stopped for b in REGISTRATIONS if b.stopped is not None
}


def _bound_path(binding: Binding) -> Path:
    return REGISTRATION_PATH if binding is J5_BINDING else QUICK2_REGISTRATION_PATH
ROWS_FORMAT: Final[str] = "qd-j5-colab-rows.v1"
RUN_TARGET: Final[str] = f"cloud-train-rows:{EXCEPTION_ID}"
ROWS_SCOPES: Final[tuple[str, ...]] = ("train", "synthetic-only", "parity-floor", "gate-rows")
#: The scopes whose rows must all be synthetic (none opens a pool file on the Mac).
SYNTHETIC_SCOPES: Final[tuple[str, ...]] = ("synthetic-only", "parity-floor", "gate-rows")
SLOT_CONTRACTS_REL: Final[str] = "fixtures/caller/career-jd-slot-contracts.json"
SLOT_CONTRACTS_SCHEMA: Final[str] = "qd-career-slot-contracts.v1"


@dataclasses.dataclass(frozen=True)
class SlotContract:
    contract_id: str
    fixture_version: int
    fixture_file: str
    fixture_sha256: str
    families: tuple[str, ...]
    probe_slots: tuple[str, ...]
    probe_slot_rows: tuple[int, ...]


def _load_slot_contracts() -> tuple[dict[str, SlotContract], SlotContract]:
    raw = json.loads((REPO / SLOT_CONTRACTS_REL).read_text(encoding="utf-8"))
    if raw.get("schema") != SLOT_CONTRACTS_SCHEMA:
        raise ValueError(f"{SLOT_CONTRACTS_REL}: unexpected schema {raw.get('schema')!r}")
    contracts: dict[str, SlotContract] = {}
    for entry in raw["contracts"]:
        slots = entry["slots"]
        c = SlotContract(
            contract_id=entry["contract_id"],
            fixture_version=int(entry["fixture_version"]),
            fixture_file=entry["fixture_file"],
            fixture_sha256=entry["fixture_sha256"],
            families=tuple(s["family"] for s in slots),
            probe_slots=tuple(s["slot"] for s in slots),
            probe_slot_rows=tuple(int(s["probe_rows"]) for s in slots),
        )
        contracts[c.contract_id] = c
    default_id = raw["default_contract"]
    return contracts, contracts[default_id]


SLOT_CONTRACTS: Final[Mapping[str, SlotContract]]
DEFAULT_SLOT_CONTRACT: Final[SlotContract]
SLOT_CONTRACTS, DEFAULT_SLOT_CONTRACT = _load_slot_contracts()

SLOTS: Final[tuple[str, ...]] = DEFAULT_SLOT_CONTRACT.families
SOURCES: Final[tuple[str, ...]] = ("real", "synthetic")
ROW_KEYS: Final[frozenset[str]] = frozenset({"i", "slot", "source", "ids", "label", "k", "letters"})
MODES: Final[tuple[str, ...]] = (
    "train",
    "smoke-parity",
    "smoke-logits",
    "compare-parity",
    "compare-logits",
    "compare-gate",
    "project",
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
# including the reserved row. Derived from the default slot contract (v1-4slot).
PROBE_SLOTS: Final[tuple[str, ...]] = DEFAULT_SLOT_CONTRACT.probe_slots
PROBE_SLOT_ROWS: Final[tuple[int, ...]] = DEFAULT_SLOT_CONTRACT.probe_slot_rows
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
    """One chained line through the ledger's own writer (``Ledger.append_flat``): under its lock,
    O_APPEND, fsync, never read-modify-write, and with ``prev_row_hash`` set, so the file verifies
    as a chain (the lead's ruling of 2026-12-04: no new unchained ledger is written)."""
    from qd_train.ledger import Ledger

    Ledger(ledger).append_flat(row)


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
    binding: Binding = J5_BINDING
    #: The successor's gate pins (its amendment's gate_rows_pins), when present.
    gate: Mapping[str, Any] | None = None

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
    """One row of the closed table (``REGISTRATIONS``): exactly its bound file, non-draft, its name
    and its exception. A stopped row is refused by every model mode."""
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
    binding = next(
        (b for b in REGISTRATIONS if path.resolve() == _bound_path(b).resolve()), None
    )
    if binding is None:
        raise JobLoraRefusal(
            f"--registration {path} is not exactly {REGISTRATION_PATH} or "
            f"{QUICK2_REGISTRATION_PATH}: this driver binds to the files of its table"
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
    if data.get("format") != REGISTRATION_FORMAT or data.get("name") != binding.name:
        raise JobLoraRefusal(
            f"{path}: format/name are not {REGISTRATION_FORMAT!r}/{binding.name!r}"
        )
    if data.get("exception") != binding.exception:
        raise JobLoraRefusal(f"{path}: exception is not {binding.exception!r}")
    label = data.get("label_on_every_row")
    if not isinstance(label, str) or not label.strip():
        raise JobLoraRefusal(f"{path}: label_on_every_row is missing")
    gate = None
    if binding is QUICK2_BINDING:
        amendment = data.get(QUICK2_AMENDMENT)
        gate = amendment.get("gate_rows_pins") if isinstance(amendment, dict) else None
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
            binding=binding,
            gate=gate,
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


def slot_contract_by_id(contract_id: str) -> SlotContract:
    contract = SLOT_CONTRACTS.get(contract_id)
    if contract is None:
        raise JobLoraRefusal(
            f"unknown slot_contract {contract_id!r} (known: {sorted(SLOT_CONTRACTS)})"
        )
    return contract


def resolve_slot_contract(manifest: Mapping[str, Any]) -> SlotContract:
    raw_id = manifest.get("slot_contract")
    if raw_id is None:
        contract = DEFAULT_SLOT_CONTRACT
    elif isinstance(raw_id, str) and raw_id.strip():
        contract = slot_contract_by_id(raw_id)
    else:
        raise JobLoraRefusal(f"manifest slot_contract {raw_id!r} is not a non-empty string")
    raw_fv = manifest.get("fixture_version")
    if raw_fv is not None and (not _is_int(raw_fv) or raw_fv != contract.fixture_version):
        raise JobLoraRefusal(
            f"manifest fixture_version {raw_fv!r} does not match slot_contract "
            f"{contract.contract_id!r} (expected {contract.fixture_version})"
        )
    return contract


@dataclasses.dataclass(frozen=True)
class RowsAdmission:
    directory: Path
    manifest: Mapping[str, Any]
    manifest_sha256: str
    scope: str
    rows: tuple[Row, ...]
    contract: SlotContract = DEFAULT_SLOT_CONTRACT


def parse_row(
    obj: Any,
    expect_i: int,
    where: str,
    *,
    allowed_slots: Sequence[str] = SLOTS,
) -> Row:
    if not isinstance(obj, dict) or set(obj) != ROW_KEYS:
        keys = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
        raise JobLoraRefusal(f"{where}: keys are {keys}, not exactly {sorted(ROW_KEYS)}")
    if not _is_int(obj["i"]) or obj["i"] != expect_i:
        raise JobLoraRefusal(f"{where}: i is {obj['i']!r}, the ordinal is {expect_i}")
    if obj["slot"] not in allowed_slots:
        raise JobLoraRefusal(
            f"{where}: slot {obj['slot']!r} is outside the active slot contract "
            f"{list(allowed_slots)}"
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
    binding = reg.binding
    scope = manifest.get("rows_scope")
    if scope not in binding.scopes:
        raise JobLoraRefusal(
            f"manifest rows_scope {scope!r} is not one of {list(binding.scopes)} "
            f"({binding.name})"
        )
    # A scope outside in_force_scopes states no exception: its rows are synthetic only.
    in_force = scope in binding.in_force_scopes
    want_exception = binding.exception if in_force else None
    if manifest.get("exception") != want_exception:
        raise JobLoraRefusal(
            f"manifest exception is {manifest.get('exception')!r}, not {want_exception!r}"
        )
    if manifest.get("registration") != binding.rel:
        raise JobLoraRefusal(f"manifest registration is {manifest.get('registration')!r}")
    if manifest.get("registration_sha256") != reg.sha256:
        raise JobLoraRefusal("manifest registration_sha256 is not the registration file's sha256")
    if in_force:
        if manifest.get("split") != "train" or manifest.get("redacted") is not True:
            raise JobLoraRefusal("manifest must state split 'train' and redacted true")
        want_target = f"cloud-train-rows:{binding.exception}"
    else:
        if manifest.get("split") != "train" or manifest.get("synthetic") is not True:
            raise JobLoraRefusal("manifest must state split 'train' and synthetic true")
        want_target = "cloud"
    if manifest.get("run_target") != want_target:
        raise JobLoraRefusal(
            f"manifest run_target is {manifest.get('run_target')!r}, not {want_target!r}"
        )
    pins = manifest.get("pins")
    if not isinstance(pins, dict):
        raise JobLoraRefusal("manifest has no pins object")
    want_pins = dict(reg.pins)
    if not in_force:
        # No pool file is read: the pool pins are not the export's to state.
        want_pins.pop("agreed_rows_sha256")
        want_pins.pop("pool_report_sha256")
        for name in ("agreed_rows_sha256", "pool_report_sha256"):
            if name in pins:
                raise JobLoraRefusal(f"manifest pin {name} names a pool file; this arm reads none")
    if scope == "gate-rows":
        gate = reg.gate
        if not isinstance(gate, dict):
            raise JobLoraRefusal(
                f"{binding.rel} pins no gate rows ({QUICK2_AMENDMENT} is absent)"
            )
        want_pins["gate_rows_sha256"] = gate.get("floor_rows_jsonl_sha256")
        want_pins["gate_filtered_rows_sha256"] = gate.get("filtered_rows_sha256")
    for name, want in want_pins.items():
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
    contract = resolve_slot_contract(manifest)
    rows: list[Row] = []
    with rows_path.open(encoding="utf-8") as handle:
        for n, line in enumerate(handle):
            if n >= MAX_ROWS:
                raise JobLoraRefusal(f"rows.jsonl holds more than {MAX_ROWS} rows")
            rows.append(
                parse_row(
                    _loads(line, f"rows.jsonl:{n + 1}"),
                    n,
                    f"rows.jsonl:{n + 1}",
                    allowed_slots=contract.families,
                )
            )
    if not rows:
        raise JobLoraRefusal("rows.jsonl holds no rows")
    counts = manifest.get("counts")
    want_counts = {
        "rows": len(rows),
        "by_slot": {
            s: sum(r.slot == s for r in rows)
            for s in contract.families
            if any(r.slot == s for r in rows)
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
    if scope not in reg.binding.in_force_scopes and any(r.source != "synthetic" for r in rows):
        raise JobLoraRefusal(f"{reg.binding.name} reads synthetic rows only in {scope}")
    if scope == "gate-rows":
        pinned = (reg.gate or {}).get("n_slot_after_filter")
        got = {s: sum(r.slot == s for r in rows) for s in contract.families}
        if not isinstance(pinned, dict) or {s: pinned.get(s) for s in contract.families} != got:
            raise JobLoraRefusal(
                f"gate rows count {got} per slot, not the amendment's {pinned!r}"
            )
    return RowsAdmission(
        rows_dir,
        manifest,
        hashlib.sha256(manifest_bytes).hexdigest(),
        scope,
        tuple(rows),
        contract,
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


def _common(loaded: LoadedBase, budget: int) -> dict[str, Any]:
    return {
        "train.linear_attention_kernels": json.dumps(loaded.kernels, sort_keys=True),
        "base_safetensors_sha256": loaded.stored.safetensors_sha256,
        "dtype_map_sha256": loaded.stored.dtype_map_sha256,
        "attn_implementation": loaded.tower.attn_implementation,
        "batching": {"max_batch_tokens": budget, "shuffle_window": SHUFFLE_WINDOW},
    }


TF32_MODES: Final[tuple[str, ...]] = ("as-found", "off", "on")


def tf32_state() -> dict[str, Any]:
    import torch

    return {
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


#: Accepted values of ``CUBLAS_WORKSPACE_CONFIG`` required by cuBLAS for deterministic CUDA runs.
VALID_CUBLAS_WORKSPACE_CONFIGS: Final[tuple[str, ...]] = (":4096:8", ":16:8")


def validate_cublas_workspace_config() -> str:
    """Refuse CUDA runs whose ``CUBLAS_WORKSPACE_CONFIG`` is unset or unsupported."""
    val = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if val not in VALID_CUBLAS_WORKSPACE_CONFIGS:
        raise JobLoraRefusal(
            "CUBLAS_WORKSPACE_CONFIG must be one of "
            f"{VALID_CUBLAS_WORKSPACE_CONFIGS} for deterministic CUDA runs (got {val!r})"
        )
    return val


def configure_determinism(device: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Enable deterministic algorithms, validate ``CUBLAS_WORKSPACE_CONFIG``, and enforce TF32
    off across all CUDA driver modes. Returns ``(determinism_state, tf32_state_or_none)``."""
    import torch

    tf32: dict[str, Any] | None = None
    cublas_cfg: str | None = None
    if device == "cuda":
        cublas_cfg = validate_cublas_workspace_config()
        tf32 = set_tf32("off")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if not torch.are_deterministic_algorithms_enabled():
        raise JobLoraRefusal("torch.use_deterministic_algorithms(True) did not take effect")
    determinism: dict[str, Any] = {
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cublas_workspace_config": cublas_cfg,
        "cudnn_deterministic": (
            bool(torch.backends.cudnn.deterministic) if device == "cuda" else None
        ),
        "cudnn_benchmark": (
            bool(torch.backends.cudnn.benchmark) if device == "cuda" else None
        ),
    }
    return determinism, tf32


def set_tf32(mode: str) -> dict[str, Any]:
    """Set the TF32 flags (``as-found`` sets nothing) and read them back; a read-back that is not
    the asked state refuses."""
    import torch

    if mode not in TF32_MODES:
        raise JobLoraRefusal(f"tf32 mode {mode!r}")
    if mode != "as-found":
        on = mode == "on"
        torch.backends.cuda.matmul.allow_tf32 = on
        torch.backends.cudnn.allow_tf32 = on
        torch.set_float32_matmul_precision("high" if on else "highest")
    state = tf32_state()
    want = {"on": (True, True, "high"), "off": (False, False, "highest")}.get(mode)
    if want is not None and tuple(state.values()) != want:
        raise JobLoraRefusal(f"TF32 read-back {state} is not the asked {mode!r}")
    return state


#: What never selects the MPS scorer's dtype: the driver's own refusals and the ways a run is
#: stopped (amendment_2026_11_19_gate_readings_and_row_pins.scorer_dtype_reading.not_a_trigger).
NOT_A_DTYPE_TRIGGER: Final[tuple[type[BaseException], ...]] = (
    JobLoraRefusal,
    RunTerminated,
    KeyboardInterrupt,
    SystemExit,
)


def with_fp32_fallback(
    attempt: Callable[[str], Any], *, release: Callable[[], None] = lambda: None
) -> tuple[Any, str, dict[str, str] | None]:
    """``attempt("bf16")``; only if torch, transformers or the backend raises out of it, one
    ``attempt("fp32")``, recorded as a departure. An fp32 raise propagates: the arm stops."""
    try:
        return attempt("bf16"), "bf16", None
    except NOT_A_DTYPE_TRIGGER:
        raise
    except Exception as exc:  # the registered trigger: any library exception
        departure = {
            "bf16_exception": f"{type(exc).__name__}: {exc}"[:2000],
            "rule": f"{QUICK2_AMENDMENT}.scorer_dtype_reading",
        }
    release()
    return attempt("fp32"), "fp32", departure


def mps_gate_logits(
    cfg: RunConfig,
    adm: RowsAdmission,
    budget: int,
    spec_from_checkpoint: Callable[[Path], Any] | None,
) -> dict[str, Any]:
    """The score side of the quick2 gate: the same adapter and gate rows on MPS, bf16, with the
    registered fp32 fallback on a library exception only."""
    import gc

    import torch

    from qd_train import lora

    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"):
        raise JobLoraRefusal(
            "PYTORCH_ENABLE_MPS_FALLBACK is set: unsupported MPS ops would run on the CPU "
            "silently; unset it before the gate's MPS forward"
        )
    assert cfg.adapter is not None and cfg.adapter_sha256 is not None
    rows = adm.rows
    widest = max(len(r.ids) for r in rows)
    seen: dict[str, Any] = {}

    def attempt(dtype: str) -> Any:
        loaded = load_base(
            cfg.base,
            device=cfg.device,
            dtype=dtype,
            width=widest,
            spec_from_checkpoint=spec_from_checkpoint,
        )
        seen["common"] = _common(loaded, budget)
        model = loaded.tower.model
        check_rows_fit_vocab(rows, loaded.tower.vocab_size)
        torch.manual_seed(cfg.seed)
        lora.attach_lora(model, seed=cfg.seed)
        load_adapter(model, cfg.adapter, cfg.adapter_sha256)
        seen["model"] = model
        return forward_rows(
            model,
            rows,
            device=cfg.device,
            max_batch_tokens=budget,
            cap_s=cfg.wall_clock_cap_s,
            want="logits",
        )

    def release() -> None:
        seen.pop("model", None)
        gc.collect()
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    logits, used, departure = with_fp32_fallback(attempt, release=release)
    return {
        **seen["common"],
        **write_logits(cfg, adm, logits, used),
        "scorer_dtype": used,
        "scorer_dtype_departure": departure,
        "pytorch_enable_mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
    }


def write_logits(cfg: RunConfig, adm: RowsAdmission, logits: Any, dtype: str) -> dict[str, Any]:
    rows = adm.rows
    path = cfg.out / "logits.f32"
    logits.astype("<f4").tofile(path)
    index = {
        "format": LOGITS_FORMAT,
        "n": len(rows),
        "kmax": int(logits.shape[1]),
        "k": [r.k for r in rows],
        "slots": [r.slot for r in rows],
        "ordinals": [r.i for r in rows],
        "rows_manifest_sha256": adm.manifest_sha256,
        "adapter_sha256": cfg.adapter_sha256,
        "dtype": dtype,
        "device": cfg.device,
    }
    (cfg.out / "index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
    return {
        "logits_sha256": file_sha256(path),
        "adapter_sha256": cfg.adapter_sha256,
        "termination": "steps_exhausted",
    }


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
    max_cap_s: float = MAX_CAP_TRAIN_S,
    family: str = FAMILY,
) -> TrainResult:
    """The loop. ``model`` is the text tower with LoRA attached; only LoRA parameters train."""
    import torch

    from qd_train import lora
    from qd_train.memory import ADAMW_FP32
    from qd_train.optim import apply_lr, build_optimizer

    if not 0.0 < cap_s <= max_cap_s:
        raise JobLoraRefusal(f"--wall-clock-cap-s must be in (0, {max_cap_s}], got {cap_s}")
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
                model, out / name, {"epoch": str(epoch + 1), "seed": str(seed), "family": family}
            )
            adapters.append({"epoch": epoch + 1, "file": name, "sha256": sha, "step": step})
            if step >= total:
                break
    if termination == "max_steps" or (termination == "steps_exhausted" and step < planned):
        termination = "max_steps"
        name = f"adapter-step{step}.safetensors"
        if not adapters or adapters[-1]["step"] != step:
            sha = save_adapter(
                model, out / name, {"step": str(step), "seed": str(seed), "family": family}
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


def probe_tops(vectors: Any, *, contract: SlotContract = DEFAULT_SLOT_CONTRACT) -> Any:
    """Top-1 per (vector, slot): f64 dot accumulated in order from the bias, one f32 round, ties to
    the lower row (``ChoiceHead::logits`` and ``posting_oracle.slot_top``)."""
    import numpy as np

    vectors = np.asarray(vectors, dtype=np.float32)
    hidden = vectors.shape[1]
    tops = np.zeros((vectors.shape[0], len(contract.probe_slots)), dtype=np.int64)
    for s, rows in enumerate(contract.probe_slot_rows):
        w, b = probe_weights(s, rows, hidden)
        for n, vec in enumerate(vectors):
            terms = np.concatenate(
                [b.astype(np.float64)[:, None], w.astype(np.float64) * vec.astype(np.float64)],
                axis=1,
            )
            scores = np.cumsum(terms, axis=1)[:, -1].astype(np.float32)
            tops[n, s] = int(np.argmax(scores))
    return tops


def compare_vectors(
    vec_a: Any,
    vec_b: Any,
    *,
    contract: SlotContract = DEFAULT_SLOT_CONTRACT,
) -> dict[str, Any]:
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
    flips = probe_tops(a, contract=contract) != probe_tops(b, contract=contract)
    return {
        "rows": int(a.shape[0]),
        "max_row_rel_l2": float(rel.max()),
        "mean_row_rel_l2": float(rel.mean()),
        "top1_flips": int(flips.sum()),
        "flipped_rows": int(flips.any(axis=1).sum()),
        "per_slot_flips": {s: int(flips[:, i].sum()) for i, s in enumerate(contract.probe_slots)},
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


def gate_verdict(
    logits_cuda: Any,
    logits_mps: Any,
    k: Sequence[int],
    slots: Sequence[str],
    pinned_n: Mapping[str, Any],
    *,
    contract: SlotContract = DEFAULT_SLOT_CONTRACT,
) -> dict[str, Any]:
    """The quick2 gate: per slot, letter argmax over each row's first K, CUDA vs MPS. A slot passes
    iff flips * 200 <= n (gate.bound in integers) and n >= 500 (else not_run). A non-finite value
    among a row's first K, on either side, stops the arm. Pooled agreement is reported only."""
    import numpy as np

    a = np.asarray(logits_cuda, dtype=np.float32)
    b = np.asarray(logits_mps, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != len(k) or len(k) != len(slots):
        raise JobLoraRefusal(f"cannot compare logits of shape {a.shape} and {b.shape}")
    allowed = set(contract.families)
    unknown = sorted({sl for sl in slots if sl not in allowed})
    if unknown:
        raise JobLoraRefusal(
            f"gate_verdict: slot(s) {unknown} outside active contract {contract.contract_id!r}"
        )
    per: dict[str, dict[str, Any]] = {}
    non_finite: list[int] = []
    worst = 0.0
    for s in contract.families:
        idx = [n for n, sl in enumerate(slots) if sl == s]
        if len(idx) != pinned_n.get(s):
            raise JobLoraRefusal(
                f"{s}: {len(idx)} rows, not the amendment's n_slot {pinned_n.get(s)!r}"
            )
        flips = 0
        for n in idx:
            ra, rb = a[n, : k[n]], b[n, : k[n]]
            if not (np.isfinite(ra).all() and np.isfinite(rb).all()):
                non_finite.append(n)
                continue
            flips += int(np.argmax(ra) != np.argmax(rb))
            worst = max(worst, float(np.abs(ra - rb).max()))
        n_slot = len(idx)
        if n_slot < QUICK2_MIN_ROWS_PER_SLOT:
            verdict = "not_run"
        else:
            verdict = "pass" if flips * QUICK2_FLIP_DENOMINATOR <= n_slot else "fail"
        per[s] = {
            "n": n_slot,
            "flips": flips,
            "allowed_flips": n_slot // QUICK2_FLIP_DENOMINATOR,
            "agreement": (n_slot - flips) / n_slot if n_slot else None,
            "verdict": verdict,
        }
    total = sum(p["n"] for p in per.values())
    reasons = [f"{s}: {p['verdict']}" for s, p in per.items() if p["verdict"] != "pass"]
    if non_finite:
        reasons.append(
            f"non-finite letter logits on {len(non_finite)} row(s), first {non_finite[:8]}"
        )
    return {
        "per_slot": per,
        "pooled_agreement_reported_only": (total - sum(p["flips"] for p in per.values())) / total
        if total
        else None,
        "max_abs_diff_reported_only": worst,
        "non_finite_rows": len(non_finite),
        "gate": "pass" if not reasons else "stop",
        "stop_reasons": reasons,
        "bound": "per slot flips * 200 <= n (agreement >= 0.995); n < 500 is not_run",
    }


def run_compare_gate(
    registration: Path, dir_cuda: Path, dir_mps: Path, train_ledger: Path, ledger: Path
) -> dict[str, Any]:
    """Once: refuse unless both sides read the same gate rows with the adapter the quick2 train row
    wrote, then write one verdict row."""
    reg = load_registration(registration)
    if reg.binding is not QUICK2_BINDING or not isinstance(reg.gate, dict):
        raise JobLoraRefusal("compare-gate is the quick2 gate, with its amendment's pins")
    kind = f"{QUICK2_BINDING.kind_prefix}-gate-verdict"
    if Path(ledger).exists() and any(
        json.loads(line).get("kind") == kind
        for line in Path(ledger).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ):
        raise JobLoraRefusal(f"{ledger} already holds a {kind} row: the comparison runs once")
    idx = []
    for d, device in ((dir_cuda, "cuda"), (dir_mps, "mps")):
        index = _loads((Path(d) / "index.json").read_text(encoding="utf-8"), str(d))
        if index.get("format") != LOGITS_FORMAT or index.get("device") != device:
            raise JobLoraRefusal(f"{d}: not a {device} {LOGITS_FORMAT} directory")
        idx.append(index)
    a_idx, b_idx = idx
    for key in ("rows_manifest_sha256", "ordinals", "slots", "k", "adapter_sha256", "kmax"):
        if a_idx.get(key) != b_idx.get(key):
            raise JobLoraRefusal(f"the two sides differ in {key}")
    trains = [
        json.loads(line)
        for line in Path(train_ledger).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    done = [
        r
        for r in trains
        if r.get("kind") == f"{QUICK2_BINDING.kind_prefix}-train"
        and r.get("status") == "completed"
        and r.get("registration", {}).get("sha256") == reg.sha256
    ]
    if len(done) != 1 or not done[0].get("adapters"):
        raise JobLoraRefusal(f"{train_ledger}: not exactly one completed quick2 train row")
    adapter = done[0]["adapters"][-1]["sha256"]
    if a_idx["adapter_sha256"] != adapter:
        raise JobLoraRefusal("the logits were not made with the quick2 train row's adapter")
    a = read_f32_matrix(Path(dir_cuda) / "logits.f32", a_idx["kmax"])
    b = read_f32_matrix(Path(dir_mps) / "logits.f32", b_idx["kmax"])
    result = gate_verdict(a, b, a_idx["k"], a_idx["slots"], reg.gate["n_slot_after_filter"])
    row = {
        "family": QUICK2_BINDING.family,
        "kind": kind,
        "quick": True,
        "quick_reason": "quick (rule 8): the successor's synthetic gate; cannot promote",
        "label": reg.label,
        "exception": None,
        "registration": {"path": QUICK2_REL, "sha256": reg.sha256, "name": QUICK2_NAME},
        "cuda_logits_sha256": file_sha256(Path(dir_cuda) / "logits.f32"),
        "mps_logits_sha256": file_sha256(Path(dir_mps) / "logits.f32"),
        "mps_dtype": b_idx.get("dtype"),
        "rows_manifest_sha256": a_idx["rows_manifest_sha256"],
        "adapter_sha256": adapter,
        "cites_train_run_id": done[0].get("run_id"),
        "run_id": str(uuid.uuid4()),
        "ts_utc": datetime.now(UTC).isoformat(),
        **result,
    }
    append_row(Path(ledger), row)
    return row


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
    prior_ledger: Path | None = None
    preflight_attestation: Path | None = None
    shard_dir: Path | None = None
    train_manifest: Path | None = None
    preflight_targets: tuple[str, ...] = ()
    prereg: Path | None = None
    train_data_bin: Path | None = None
    preflight_bin: Path | None = None
    prereg_bind_bin: Path | None = None


def admit_training_inputs(cfg: RunConfig) -> None:
    """Enforce shard admission (``open_training_data`` + ``assert_shard_trainable``) and the
    shared training preflight gate (``qd-train-data`` + ``qd-preflight`` + ``qd-prereg-bind``)
    before reading training rows or loading any model/GPU.
    """
    from qd_data.config import DataConfig
    from qd_data.errors import HeldOutViolation
    from qd_train.artifacts import ShardContractViolation
    from qd_train.data_access import (
        PreflightRefusal,
        admit_shard_directory,
        run_training_preflight,
    )
    from qd_train.pool_rule import this_host

    config = DataConfig()
    # Never read a raw shard directory directly: if --shard-dir is given, or if --rows-dir
    # itself contains a shard header.json, route it through open_training_data and
    # assert_shard_trainable (failing closed on held-out, tampered, or manifest-less shards).
    effective_shard_dir = cfg.shard_dir
    if effective_shard_dir is None and (Path(cfg.rows_dir) / "header.json").is_file():
        effective_shard_dir = Path(cfg.rows_dir)
    if effective_shard_dir is not None or cfg.train_manifest is not None:
        target_shard_dir = (
            effective_shard_dir if effective_shard_dir is not None else Path(cfg.rows_dir)
        )
        try:
            admit_shard_directory(
                target_shard_dir,
                manifest=cfg.train_manifest,
                config=config,
                repo_root=REPO,
                run_target=this_host(),
            )
        except (HeldOutViolation, ShardContractViolation) as exc:
            raise JobLoraRefusal(str(exc)) from exc

    prereg_path = cfg.prereg
    if prereg_path is None and effective_shard_dir is not None:
        prereg_path = cfg.registration
    try:
        run_training_preflight(
            train_shards=effective_shard_dir if effective_shard_dir is not None else cfg.rows_dir,
            benchmark_targets=cfg.preflight_targets,
            repo_root=REPO,
            run_target=this_host(),
            manifest=cfg.train_manifest,
            prereg=prereg_path,
            shard_dir=effective_shard_dir,
            train_data_bin=cfg.train_data_bin,
            preflight_bin=cfg.preflight_bin,
            prereg_bind_bin=cfg.prereg_bind_bin,
        )
    except PreflightRefusal as exc:
        raise JobLoraRefusal(str(exc)) from exc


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
        else reg.binding.train_cap_s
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
    if reg.binding is QUICK2_BINDING:
        return check_quick2_config(cfg, adm, reg)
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


def check_quick2_config(cfg: RunConfig, adm: RowsAdmission, reg: Registration) -> list[str]:
    """The successor's synthetic gate: the 50-step gate adapter on CUDA over the J4 floor, and
    letter logits over the gate rows on CUDA or (the score side) MPS. bf16 on the command line;
    fp32 on MPS only through the registered fallback (``mps_logits_with_fallback``)."""
    if cfg.dtype != "bf16":
        raise JobLoraRefusal("job-model-lora-quick2 runs bf16 (an MPS fp32 is the fallback only)")
    if cfg.mode == "train" and adm.scope == "train":
        return check_quick2_train(cfg, reg, adm)
    if cfg.mode == "train":
        if adm.scope != "synthetic-only" or cfg.device != "cuda":
            raise JobLoraRefusal(
                "the quick2 gate adapter trains on CUDA over a synthetic-only (J4 floor) export"
            )
        if cfg.max_steps != QUICK2_GATE_STEPS or cfg.seed != QUICK2_GATE_SEED:
            raise JobLoraRefusal(
                f"the quick2 gate adapter is --max-steps {QUICK2_GATE_STEPS} at seed "
                f"{QUICK2_GATE_SEED} (gate.adapter)"
            )
        if cfg.epochs is not None or cfg.max_batch_tokens is not None:
            raise JobLoraRefusal("the quick2 gate adapter runs the registered schedule and budget")
        return []
    if cfg.mode == "smoke-logits":
        if adm.scope != "gate-rows" or cfg.device not in ("cuda", "mps"):
            raise JobLoraRefusal(
                "quick2 smoke-logits reads a gate-rows export on CUDA or MPS"
            )
        if cfg.max_batch_tokens is not None:
            raise JobLoraRefusal("the quick2 forwards use the registered 16,384-token budget")
        return []
    raise JobLoraRefusal(f"mode {cfg.mode} is not part of the quick2 gate")


def _ledger_rows(path: Path) -> list[dict[str, Any]]:
    return [
        _loads(line, f"{path}:{n + 1}")
        for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines())
        if line.strip()
    ]


def quick2_completed_seeds(rows: Sequence[Mapping[str, Any]], reg: Registration,
                           manifest_sha256: str) -> dict[int, Mapping[str, Any]]:
    """The completed quick2 train-scope rows of this registration and rows manifest, by seed."""
    out: dict[int, Mapping[str, Any]] = {}
    for r in rows:
        if (
            r.get("kind") == f"{QUICK2_BINDING.kind_prefix}-train"
            and r.get("status") == "completed"
            and r.get("rows_scope") == "train"
            and r.get("registration", {}).get("sha256") == reg.sha256
            and r.get("rows_manifest_sha256") == manifest_sha256
        ):
            if r.get("seed") in out:
                raise JobLoraRefusal(f"two completed quick2 train rows for seed {r.get('seed')}")
            out[r["seed"]] = r
    return out


def check_quick2_train(cfg: RunConfig, reg: Registration, adm: RowsAdmission) -> list[str]:
    """A quick2 seed over the train export (training_readings): CUDA, bf16, a registered seed, the
    registered schedule and budget, the 9 h cap; seeds 1 and 2 only after a 'continue' projection,
    in order, within the 27 h total."""
    if not isinstance(reg.data.get(QUICK2_IN_FORCE_AMENDMENT), dict):
        raise JobLoraRefusal(
            f"{QUICK2_EXCEPTION_ID} is not in force: {QUICK2_IN_FORCE_AMENDMENT} absent"
        )
    if cfg.device != "cuda" or cfg.seed not in QUICK2_SEEDS:
        raise JobLoraRefusal(f"a quick2 seed trains on CUDA at one of the seeds {QUICK2_SEEDS}")
    if cfg.epochs is not None or cfg.max_batch_tokens is not None or cfg.max_steps is not None:
        raise JobLoraRefusal("a quick2 seed runs the registered epochs, budget and full schedule")
    if not 0.0 < cfg.wall_clock_cap_s <= QUICK2_BINDING.train_cap_s:
        raise JobLoraRefusal(f"--wall-clock-cap-s must be in (0, {QUICK2_BINDING.train_cap_s}]")
    if cfg.seed == QUICK2_SEEDS[0]:
        if cfg.prior_ledger is not None:
            raise JobLoraRefusal("seed 0 has no prior seeds: --prior-ledger is for seeds 1 and 2")
        return []
    if cfg.prior_ledger is None:
        raise JobLoraRefusal(f"seed {cfg.seed} needs --prior-ledger (the quick2 ledger)")
    rows = _ledger_rows(cfg.prior_ledger)
    done = quick2_completed_seeds(rows, reg, adm.manifest_sha256)
    prior = [s for s in QUICK2_SEEDS if s < cfg.seed]
    if any(s not in done for s in prior) or cfg.seed in done:
        raise JobLoraRefusal(
            f"seed {cfg.seed} runs after completed seeds {prior} on the same rows manifest, once"
        )
    proj = [r for r in rows if r.get("kind") == f"{QUICK2_BINDING.kind_prefix}-projection"
            and r.get("registration", {}).get("sha256") == reg.sha256]
    if len(proj) != 1 or proj[0].get("verdict") != "continue":
        raise JobLoraRefusal("seeds 1 and 2 need exactly one 'continue' projection row")
    spent = sum(float(done[s]["train_wall_s"]) for s in prior)
    if spent + cfg.wall_clock_cap_s > QUICK2_TOTAL_CAP_S:
        raise JobLoraRefusal(
            f"prior train_wall_s {spent:.0f} s plus the asked cap exceeds the "
            f"{QUICK2_TOTAL_CAP_S:.0f} s total"
        )
    return []


def quick2_projection(registration: Path, rows_dir: Path, ledger: Path) -> dict[str, Any]:
    """After seed 0, on the Mac: P = 3 x W x N / R (training_readings.projection), one row."""
    reg = load_registration(registration)
    if reg.binding is not QUICK2_BINDING:
        raise JobLoraRefusal("project is the quick2 projection")
    adm = admit_rows(rows_dir, reg)
    if adm.scope != "train":
        raise JobLoraRefusal("the projection reads the quick2 train export")
    tokens = adm.manifest["counts"].get("tokens")
    if not _is_int(tokens) or tokens != sum(len(r.ids) for r in adm.rows):
        raise JobLoraRefusal("the train export's counts.tokens is not the sum of its id lengths")
    rows = _ledger_rows(ledger)
    kind = f"{QUICK2_BINDING.kind_prefix}-projection"
    if any(r.get("kind") == kind for r in rows):
        raise JobLoraRefusal(f"{ledger} already holds a projection row")
    seed0 = [r for r in rows if r.get("kind") == f"{QUICK2_BINDING.kind_prefix}-train"
             and r.get("rows_scope") == "train" and r.get("seed") == 0
             and r.get("status") in ("completed", "killed")
             and r.get("registration", {}).get("sha256") == reg.sha256
             and r.get("rows_manifest_sha256") == adm.manifest_sha256]
    if len(seed0) != 1:
        raise JobLoraRefusal("not exactly one terminal seed-0 train row on this rows manifest")
    s0 = seed0[0]
    n_total = 3 * tokens
    w = float(s0["train_wall_s"])
    r_tokens = int(s0["real_tokens"])
    if s0["status"] == "completed":
        if r_tokens != n_total:
            raise JobLoraRefusal(
                f"seed 0 completed with real_tokens {r_tokens}, not 3 x tokens {n_total}"
            )
        projected = 3 * w
        verdict = "stop" if projected > QUICK2_TOTAL_CAP_S else "continue"
    else:
        projected = 3 * w * n_total / max(r_tokens, 1)
        verdict = "stop"
    row = {
        "family": QUICK2_BINDING.family,
        "kind": kind,
        "quick": True,
        "label": reg.label,
        "registration": {"path": QUICK2_REL, "sha256": reg.sha256, "name": QUICK2_NAME},
        "rows_manifest_sha256": adm.manifest_sha256,
        "inputs": {"tokens_per_epoch": tokens, "N": n_total, "R": r_tokens, "W": w,
                   "seed0_status": s0["status"], "seed0_run_id": s0.get("run_id")},
        "projected_s": projected,
        "total_cap_s": QUICK2_TOTAL_CAP_S,
        "verdict": verdict,
        "rule": f"{QUICK2_IN_FORCE_AMENDMENT}.training_readings.projection",
        "run_id": str(uuid.uuid4()),
        "ts_utc": datetime.now(UTC).isoformat(),
    }
    append_row(Path(ledger), row)
    return row


def refuse_held_out_paths(*paths: Path) -> None:
    """Rule 3: a training run never reads or writes under a held-out path. The canonical check
    is qd_train.data_access's (configured roots and path-segment markers); this adapts its error."""
    from qd_data.config import DataConfig
    from qd_data.errors import HeldOutViolation
    from qd_train.data_access import assert_path_not_held_out

    for p in paths:
        try:
            assert_path_not_held_out(Path(p), config=DataConfig(), repo_root=REPO)
        except HeldOutViolation as exc:
            raise JobLoraRefusal(
                f"{p}: a held-out path; a training run never reads one ({exc})"
            ) from exc


def admit_training_doors(rows_dir: Path, *, repo_root: Path = REPO) -> None:
    """Route ``rows_dir`` through ``open_training_data`` and ``assert_shard_trainable``.

    Called after preflight attestation validation so the manifest and shard doors enforce Rule 3
    and provenance invariants before any training tensors are opened.
    """
    from qd_data.config import DataConfig
    from qd_data.errors import HeldOutViolation
    from qd_train.artifacts import ShardContractViolation, ShardHeader, assert_shard_trainable
    from qd_train.data_access import open_training_data
    from qd_train.pool_rule import this_host

    config = DataConfig()
    refuse_held_out_paths(rows_dir)

    manifest_path = Path(rows_dir) / "manifest.json"
    if manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise JobLoraRefusal(f"{manifest_path}: unreadable manifest ({exc})") from exc
        if isinstance(raw, dict) and "entries" in raw:
            try:
                open_training_data(
                    manifest_path, config=config, repo_root=repo_root, run_target=this_host()
                )
            except (HeldOutViolation, ValueError) as exc:
                raise JobLoraRefusal(
                    f"{manifest_path}: open_training_data refused ({exc})"
                ) from exc

    for candidate in (Path(rows_dir), Path(rows_dir) / "shards" / "train"):
        header_path = candidate / "header.json"
        if header_path.is_file():
            try:
                header = ShardHeader.from_json(json.loads(header_path.read_text(encoding="utf-8")))
                assert_shard_trainable(header, config=config, path=candidate, repo_root=repo_root)
            except (
                OSError,
                json.JSONDecodeError,
                ValueError,
                HeldOutViolation,
                ShardContractViolation,
            ) as exc:
                raise JobLoraRefusal(
                    f"{candidate}: assert_shard_trainable refused ({exc})"
                ) from exc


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
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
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
        env["tf32"] = tf32_state()
    return env


def base_row(
    cfg: RunConfig,
    reg: Registration,
    adm: RowsAdmission,
    kind: str,
    departures: list[str],
    *,
    preflight_attestation_sha256: str = "",
) -> dict[str, Any]:
    b = reg.binding
    reasons = [
        f"quick (rule 8): exploratory {b.name}; cannot promote",
        f"mode {cfg.mode}",
        f"rows_scope {adm.scope}",
        *departures,
    ]
    return {
        "family": b.family,
        "kind": kind,
        "quick": True,
        "quick_reason": "; ".join(reasons),
        "label": reg.label,
        "exception": b.exception if adm.scope in b.in_force_scopes else None,
        "registration": {"path": b.rel, "sha256": reg.sha256, "name": b.name},
        "rows_manifest_sha256": adm.manifest_sha256,
        "preflight_attestation_sha256": preflight_attestation_sha256,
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
    from qd_train.attestation import PreflightAttestationRefusal, verify_preflight_attestation

    try:
        attestation = verify_preflight_attestation(
            cfg.preflight_attestation,
            expected_trainer="job_lora_run",
            manifest_path=cfg.rows_dir / "manifest.json",
            shard_dir=cfg.rows_dir,
        )
        attestation_sha256 = attestation.attestation_sha256
    except PreflightAttestationRefusal as exc:
        raise JobLoraRefusal(f"preflight attestation refused: {exc}") from exc

    if cfg.mode == "train":
        refuse_held_out_paths(cfg.rows_dir, cfg.out, *(p for p in [cfg.prior_ledger] if p))
        admit_training_doors(cfg.rows_dir)
        admit_training_inputs(cfg)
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
    kind = f"{reg.binding.kind_prefix}-{cfg.mode}"
    ledger = cfg.out / "ledger.jsonl"
    cfg.out.mkdir(parents=True, exist_ok=True)
    head = base_row(
        cfg, reg, adm, kind, departures, preflight_attestation_sha256=attestation_sha256
    )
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
    quick2 = reg.binding is QUICK2_BINDING
    # Enforce deterministic algorithms on all devices, and validate CUBLAS_WORKSPACE_CONFIG +
    # disable TF32 (with read-back) across all CUDA driver modes before step 0.
    determinism, tf32 = configure_determinism(cfg.device)
    if quick2 and cfg.mode == "smoke-logits" and cfg.device == "mps":
        return mps_gate_logits(cfg, adm, budget, spec_from_checkpoint)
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
    common = _common(loaded, budget)
    common["determinism"] = determinism
    if tf32 is not None:
        common["tf32"] = tf32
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
        return {**common, **write_logits(cfg, adm, logits, cfg.dtype)}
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
        max_cap_s=reg.binding.train_cap_s,
        family=reg.binding.family,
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
    p.add_argument("--train-ledger", type=Path, help="compare-gate: the quick2 train run's ledger")
    p.add_argument("--ledger", type=Path, help="compare-gate / project: where its one row goes")
    p.add_argument(
        "--prior-ledger", type=Path, default=None,
        help="quick2 seeds 1 and 2: the ledger holding the prior seeds and the projection",
    )
    p.add_argument(
        "--preflight-attestation", type=Path, default=None,
        help="path to the preflight attestation JSON emitted by qd-train-launch "
        "(or set QD_PREFLIGHT_ATTESTATION)",
    )
    p.add_argument(
        "--shard-dir", type=Path, default=None,
        help="optional shard directory admitted via open_training_data and assert_shard_trainable",
    )
    p.add_argument(
        "--train-manifest", type=Path, default=None,
        help="train manifest paired with --shard-dir (required when reading shards)",
    )
    p.add_argument(
        "--preflight-target", action="append", default=[], metavar="NAME=FILE",
        help="benchmark target passed to qd-train-data --target NAME=FILE (repeatable)",
    )
    p.add_argument(
        "--prereg", type=Path, default=None,
        help="preregistration JSON bound via qd-prereg-bind before training",
    )
    p.add_argument("--train-data-bin", type=Path, default=None)
    p.add_argument("--preflight-bin", type=Path, default=None)
    p.add_argument("--prereg-bind-bin", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = parse_args(argv)
    if a.mode == "project":
        missing = [n for n in ("registration", "rows_dir", "ledger") if getattr(a, n) is None]
        if missing:
            raise JobLoraRefusal(f"project needs {missing}")
        row = quick2_projection(a.registration, a.rows_dir, a.ledger)
        print(json.dumps(row, indent=2, sort_keys=True))
        return 0 if row["verdict"] == "continue" else 5
    if a.mode == "compare-gate":
        need = ("registration", "compare_a", "compare_b", "train_ledger", "ledger")
        missing = [n for n in need if getattr(a, n) is None]
        if missing:
            raise JobLoraRefusal(f"compare-gate needs {missing}")
        row = run_compare_gate(a.registration, a.compare_a, a.compare_b, a.train_ledger, a.ledger)
        print(json.dumps(row, indent=2, sort_keys=True))
        return 0 if row["gate"] == "pass" else 4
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
        prior_ledger=a.prior_ledger,
        preflight_attestation=a.preflight_attestation,
        shard_dir=a.shard_dir,
        train_manifest=a.train_manifest,
        preflight_targets=tuple(a.preflight_target),
        prereg=a.prereg,
        train_data_bin=a.train_data_bin,
        preflight_bin=a.preflight_bin,
        prereg_bind_bin=a.prereg_bind_bin,
    )
    row = run(cfg)
    print(json.dumps(row, indent=2, sort_keys=True))
    return 0 if row["status"] == "completed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
