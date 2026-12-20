"""The Mac-side scorer for the job-model-lora-quick2 arm: the label-free MPS forward.

One adapter, one rows directory, one output directory. It loads the frozen base in bf16 on MPS,
attaches the seed's LoRA and loads the sha256-pinned adapter, forwards ``qd-quick2-eval-rows.v1``
rows (val or a held-out set, rendered by ``qd-heads quick2-render``) with no gradient and no
optimizer, and writes per-row letter logits. Labels never reach it: the rows carry none, and the
join with labels happens in Rust after the forward.

It is **not** ``tools/job_lora_run.py`` (frozen: run rows pin that file's sha256) and adds no mode
to it. It imports that driver's loader, adapter and readout pieces so the forward is the torch path
the gate bounded (``mps_gate_logits``), and owns only what the driver cannot give a label-free row:
the row type, the collation and the no-grad loop (the driver's ``forward_rows`` calls its own
``collate``, which reads ``row.label``).

Registered readings (``amendment_2026_11_19_exception_in_force_and_training_readings.
scoring_readings``): MPS only, bf16 only, no fp32 fallback (``with_fp32_fallback`` is never
called); the rows and output directories sit under a held-out path segment, which every training
producer refuses (``qd_train.data_access.assert_path_not_held_out`` must raise for them). There is
no flag for a device, a dtype or a fallback.

Run (Mac, under the lock)::

    bash tools/mac_heavy.sh quick2-score /Users/bharath/.venvs/ml/bin/python \
        tools/job_lora_score.py --registration \
        campaign/job-model-lora-quick2-preregistered.json --rows-dir <rows> \
        --base <snapshot> --adapter <adapter> --adapter-sha256 <sha> --seed 0 --out <out>
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

REPO: Final[Path] = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import job_lora_run as drv  # noqa: E402

TOOL: Final[str] = "tools/job_lora_score.py"
ROWS_FORMAT: Final[str] = "qd-quick2-eval-rows.v1"
LOGITS_FORMAT: Final[str] = "qd-quick2-letter-logits.v1"
ENV_FORMAT: Final[str] = "qd-quick2-score-env.v1"
CHECKPOINT_FORMAT: Final[str] = "qd-quick2-score-checkpoint.v1"
CHECKPOINT_META: Final[str] = "checkpoint.json"
CHECKPOINT_LOGITS: Final[str] = "logits.f32"
CHECKPOINT_DONE: Final[str] = "done.bin"
CHECKPOINT_FILES: Final[tuple[str, ...]] = (CHECKPOINT_META, CHECKPOINT_LOGITS, CHECKPOINT_DONE)
EVAL_ROW_KEYS: Final[frozenset[str]] = frozenset({"i", "slot", "ids", "k", "letters"})
#: The registered scoring path: MPS, bf16, nothing else.
DEVICE: Final[str] = "mps"
DTYPE: Final[str] = "bf16"
#: Bounds: a rows file cannot exhaust memory before a refusal, and a forward cannot run unbounded.
MAX_EVAL_ROWS: Final[int] = 100_000
MAX_CAP_S: Final[float] = 12 * 3600.0
DEFAULT_CAP_S: Final[float] = 2 * 3600.0
DEFAULT_SHARD_ROWS: Final[int] = 4_000
PER_SHARD_CAP_S: Final[float] = 14_400.0
OUT_FILES: Final[tuple[str, ...]] = ("logits.f32", "index.json", "env.json")

V2_NAME: Final[str] = "job-model-lora-v2-2026-12-19"
V2_REL: Final[str] = "campaign/job-model-lora-v2-preregistered.json"
V2_FORMAT: Final[str] = "lappi-job-preregistration.v2"
V2_REGISTRATION_PATH: Path = REPO / V2_REL
V2_SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
V2_SCORING_SECTION: Final[str] = "scoring_readings"
V2_BINDING: Final[drv.Binding] = drv.Binding(
    name=V2_NAME,
    rel=V2_REL,
    family="job-model-lora-v2",
    kind_prefix="job-model-lora-v2",
    exception="PENDING-OWNER-APPROVAL-V2-LORA",
    in_force_scopes=(),
    scopes=("train", "eval"),
    train_cap_s=9 * 3600.0,
)
SCORING_BINDINGS: Final[tuple[drv.Binding, ...]] = (drv.QUICK2_BINDING, V2_BINDING)


class ScoreRefusal(drv.JobLoraRefusal):
    """A refusal of this scorer (the driver's refusal type, so one handler covers both)."""


@dataclasses.dataclass(frozen=True)
class EvalRow:
    """One label-free eval row. There is no label field, and none is defaulted."""

    i: int
    slot: str
    ids: tuple[int, ...]
    k: int
    letters: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class EvalAdmission:
    directory: Path
    manifest: Mapping[str, Any]
    manifest_sha256: str
    rows: tuple[EvalRow, ...]
    contract: drv.SlotContract = drv.DEFAULT_SLOT_CONTRACT


@dataclasses.dataclass(frozen=True)
class ScoreConfig:
    registration: Path
    rows_dir: Path
    base: Path
    adapter: Path
    adapter_sha256: str
    seed: int
    out: Path
    wall_clock_cap_s: float = DEFAULT_CAP_S
    shard_index: int = 0
    shard_count: int = 1
    checkpoint_dir: Path | None = None
    checkpoint_every_batches: int = 1


def select_shard_rows(
    rows: Sequence[EvalRow], shard_index: int, shard_count: int
) -> tuple[EvalRow, ...]:
    """Partition `rows` into `shard_count` contiguous chunks and return chunk `shard_index`."""
    if shard_count < 1 or not (0 <= shard_index < shard_count):
        raise ScoreRefusal(
            f"invalid shard specification: shard_index={shard_index}, shard_count={shard_count}"
        )
    if shard_count == 1:
        return tuple(rows)
    n = len(rows)
    base, rem = divmod(n, shard_count)
    start = shard_index * base + min(shard_index, rem)
    end = start + base + (1 if shard_index < rem else 0)
    return tuple(rows[start:end])


def merge_shard_outputs(shard_dirs: Sequence[Path], out_dir: Path) -> dict[str, Any]:
    """Losslessly merge sharded `logits.f32` + `index.json` outputs into a single result dir."""
    import numpy as np

    if not shard_dirs:
        raise ScoreRefusal("merge_shard_outputs requires at least one shard directory")
    require_held_out_path(*shard_dirs, out_dir)
    for name in OUT_FILES:
        if os.path.lexists(out_dir / name):
            raise ScoreRefusal(f"{out_dir / name} already exists: refusing to overwrite a result")

    indices: list[dict[str, Any]] = []
    arrays: list[np.ndarray] = []
    for d in shard_dirs:
        idx = json.loads((d / "index.json").read_text(encoding="utf-8"))
        kmax = int(idx["kmax"])
        n = int(idx["n"])
        arr = np.fromfile(d / "logits.f32", dtype="<f4").reshape(n, kmax)
        indices.append(idx)
        arrays.append(arr)

    first = indices[0]
    for idx in indices[1:]:
        for key in (
            "format",
            "kmax",
            "rows_manifest_sha256",
            "adapter_sha256",
            "seed",
            "dtype",
            "device",
        ):
            if idx[key] != first[key]:
                raise ScoreRefusal(f"shard mismatch on {key}: {idx[key]!r} != {first[key]!r}")

    merged_logits = np.concatenate(arrays, axis=0)
    merged_ordinals = [o for idx in indices for o in idx["ordinals"]]
    merged_k = [k for idx in indices for k in idx["k"]]
    merged_slots = [s for idx in indices for s in idx["slots"]]
    if merged_ordinals != list(range(len(merged_ordinals))):
        raise ScoreRefusal("merged shard ordinals are not contiguous 0..N-1")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "logits.f32"
    merged_logits.astype("<f4").tofile(path)
    merged_index = {
        "format": first["format"],
        "n": len(merged_ordinals),
        "kmax": int(first["kmax"]),
        "k": merged_k,
        "slots": merged_slots,
        "ordinals": merged_ordinals,
        "rows_manifest_sha256": first["rows_manifest_sha256"],
        "adapter_sha256": first["adapter_sha256"],
        "seed": first["seed"],
        "dtype": first["dtype"],
        "device": first["device"],
        "forward_wall_s": sum(float(idx["forward_wall_s"]) for idx in indices),
        "merged_shards": len(shard_dirs),
    }
    (out_dir / "index.json").write_text(json.dumps(merged_index, sort_keys=True), encoding="utf-8")
    (out_dir / "env.json").write_text(
        (shard_dirs[0] / "env.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    return {**merged_index, "logits_sha256": drv.file_sha256(path)}


def require_held_out_path(*paths: Path) -> None:
    """A path under a held-out segment, by a positive test, and one the canonical check
    (qd_train.data_access.assert_path_not_held_out) refuses. The canonical check raises when its
    own configuration is empty (it is then disabled, not passing), so a raise alone is not
    evidence: the marker segment is tested directly, a '..' (which can move the files out from
    under the marker) is refused, and an empty root list is refused."""
    from qd_data.config import DataConfig
    from qd_data.errors import HeldOutViolation
    from qd_train.data_access import assert_path_not_held_out

    config = DataConfig()
    if not config.held_out_roots:
        raise ScoreRefusal("held_out_roots is empty: the held-out path check is disabled")
    markers = {m.casefold() for m in config.held_out_path_markers}
    for p in map(Path, paths):
        if ".." in p.parts:
            raise ScoreRefusal(
                f"{p}: a '..' segment; a held-out marker before it would not mark where the "
                "files land"
            )
        if not any(seg.casefold() in markers for seg in p.parts):
            raise ScoreRefusal(
                f"{p}: not under a held-out path segment; val and held-out rows and logits live "
                "under one so that every training producer refuses them"
            )
        try:
            assert_path_not_held_out(p, config=config, repo_root=REPO)
        except HeldOutViolation:
            continue
        raise ScoreRefusal(
            f"{p}: the canonical held-out check would let a training process open it"
        )


def parse_eval_row(
    obj: Any,
    expect_i: int,
    where: str,
    *,
    allowed_slots: Sequence[str] = drv.SLOTS,
) -> EvalRow:
    if not isinstance(obj, dict) or set(obj) != EVAL_ROW_KEYS:
        keys = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
        raise ScoreRefusal(f"{where}: keys are {keys}, not exactly {sorted(EVAL_ROW_KEYS)}")
    if not drv._is_int(obj["i"]) or obj["i"] != expect_i:
        raise ScoreRefusal(f"{where}: i is {obj['i']!r}, the ordinal is {expect_i}")
    if obj["slot"] not in allowed_slots:
        raise ScoreRefusal(
            f"{where}: slot {obj['slot']!r} is outside the active slot contract "
            f"{list(allowed_slots)}"
        )
    ids, letters = obj["ids"], obj["letters"]
    for name, arr in (("ids", ids), ("letters", letters)):
        if not isinstance(arr, list) or not all(drv._is_int(v) and 0 <= v < 2**32 for v in arr):
            raise ScoreRefusal(f"{where}: {name} is not a list of u32")
    if not 1 <= len(ids) <= drv.MAX_ROW_TOKENS:
        raise ScoreRefusal(f"{where}: {len(ids)} ids, outside 1..{drv.MAX_ROW_TOKENS}")
    k = obj["k"]
    if not drv._is_int(k) or not 2 <= k <= drv.MAX_OPTIONS or len(letters) != k:
        raise ScoreRefusal(
            f"{where}: k={k!r} with {len(letters)} letters (need 2..{drv.MAX_OPTIONS})"
        )
    if len(set(letters)) != k:
        raise ScoreRefusal(f"{where}: option letters are not distinct")
    return EvalRow(expect_i, obj["slot"], tuple(ids), k, tuple(letters))


def admit_eval_rows(rows_dir: Path, reg: drv.Registration) -> EvalAdmission:
    """Verify an eval rows directory before a token is read: held-out path, manifest, registration
    binding, the file's sha256, no extra file, and every row's keys (none is a label)."""
    rows_dir = Path(rows_dir)
    require_held_out_path(rows_dir)
    manifest_path = rows_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ScoreRefusal(f"{rows_dir}: no manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    manifest = drv._loads(manifest_bytes.decode("utf-8"), str(manifest_path))
    if not isinstance(manifest, dict) or manifest.get("format") != ROWS_FORMAT:
        raise ScoreRefusal(f"{manifest_path}: format is not {ROWS_FORMAT!r}")
    if manifest.get("rows_scope") != "eval":
        raise ScoreRefusal(f"manifest rows_scope is {manifest.get('rows_scope')!r}, not 'eval'")
    if manifest.get("registration") != reg.binding.rel:
        raise ScoreRefusal(f"manifest registration is {manifest.get('registration')!r}")
    if manifest.get("registration_sha256") != reg.sha256:
        raise ScoreRefusal("manifest registration_sha256 is not the registration file's sha256")
    pins = manifest.get("pins")
    base_pin = pins.get("base_safetensors_sha256") if isinstance(pins, dict) else None
    if not isinstance(base_pin, str) or not drv.SHA256_RE.fullmatch(base_pin):
        raise ScoreRefusal("manifest pins.base_safetensors_sha256 is not a sha256")
    files = manifest.get("files")
    if not isinstance(files, list) or len(files) != 1 or files[0].get("name") != "rows.jsonl":
        raise ScoreRefusal("manifest files must list exactly rows.jsonl")
    on_disk = sorted(p.name for p in rows_dir.iterdir())
    if on_disk != ["manifest.json", "rows.jsonl"]:
        raise ScoreRefusal(f"{rows_dir} holds {on_disk}, not exactly manifest.json and rows.jsonl")
    rows_path = rows_dir / "rows.jsonl"
    if drv.file_sha256(rows_path) != files[0].get("sha256"):
        raise ScoreRefusal("rows.jsonl does not hash to its manifest entry")
    try:
        contract = drv.resolve_slot_contract(manifest)
    except drv.JobLoraRefusal as exc:
        raise ScoreRefusal(str(exc)) from exc
    rows: list[EvalRow] = []
    for n, line in enumerate(rows_path.read_text(encoding="utf-8").splitlines()):
        if len(rows) >= MAX_EVAL_ROWS:
            raise ScoreRefusal(f"more than {MAX_EVAL_ROWS} rows")
        where = f"rows.jsonl:{n + 1}"
        rows.append(
            parse_eval_row(
                drv._loads(line, where),
                n,
                where,
                allowed_slots=contract.families,
            )
        )
    if not rows or manifest.get("counts", {}).get("rows") != len(rows):
        raise ScoreRefusal("manifest counts.rows is not the number of rows")
    return EvalAdmission(
        rows_dir,
        manifest,
        hashlib.sha256(manifest_bytes).hexdigest(),
        tuple(rows),
        contract,
    )


def collate_eval(rows: Sequence[EvalRow], idxs: Sequence[int], device: str) -> dict[str, Any]:
    """The driver's collation without a label: ids, mask, last position, letters, k."""
    import torch

    batch = [rows[j] for j in idxs]
    width = max(len(r.ids) for r in batch)
    kmax = max(r.k for r in batch)
    ids = torch.full((len(batch), width), drv.PAD_ID, dtype=torch.int64)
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
    }


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def _write_checkpoint(
    checkpoint_dir: Path,
    out: Any,
    done: Any,
    rows: Sequence[EvalRow],
    binding: Mapping[str, Any],
    elapsed_wall_s: float,
) -> dict[str, Any]:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logits_path = checkpoint_dir / CHECKPOINT_LOGITS
    done_path = checkpoint_dir / CHECKPOINT_DONE
    meta_path = checkpoint_dir / CHECKPOINT_META
    _write_atomic(logits_path, out.astype("<f4").tobytes())
    _write_atomic(done_path, done.astype("u1").tobytes())
    meta: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "n": len(rows),
        "kmax": int(out.shape[1]),
        "k": [r.k for r in rows],
        "rows_manifest_sha256": binding.get("rows_manifest_sha256"),
        "adapter_sha256": binding.get("adapter_sha256"),
        "seed": binding.get("seed"),
        "device": binding.get("device"),
        "dtype": binding.get("dtype"),
        "completed_rows": int(done.sum()),
        "logits_sha256": drv.file_sha256(logits_path),
        "done_sha256": drv.file_sha256(done_path),
        "elapsed_wall_s": float(elapsed_wall_s),
    }
    _write_atomic(meta_path, json.dumps(meta, sort_keys=True).encode("utf-8"))
    return meta


def _load_checkpoint(
    checkpoint_dir: Path,
    rows: Sequence[EvalRow],
    kmax: int,
    binding: Mapping[str, Any],
) -> tuple[Any, Any, float] | None:
    import numpy as np

    present = [name for name in CHECKPOINT_FILES if os.path.lexists(checkpoint_dir / name)]
    if not present:
        return None
    if len(present) != len(CHECKPOINT_FILES):
        raise ScoreRefusal(
            f"{checkpoint_dir}: incomplete checkpoint "
            f"(found {present}, need {list(CHECKPOINT_FILES)})"
        )
    meta_path = checkpoint_dir / CHECKPOINT_META
    logits_path = checkpoint_dir / CHECKPOINT_LOGITS
    done_path = checkpoint_dir / CHECKPOINT_DONE
    meta = drv._loads(meta_path.read_text(encoding="utf-8"), str(meta_path))
    if not isinstance(meta, dict) or meta.get("format") != CHECKPOINT_FORMAT:
        raise ScoreRefusal(f"{meta_path}: format is not {CHECKPOINT_FORMAT!r}")
    if (
        meta.get("n") != len(rows)
        or meta.get("kmax") != kmax
        or meta.get("k") != [r.k for r in rows]
    ):
        raise ScoreRefusal(f"{meta_path}: checkpoint row shape does not match current shard")
    for field in ("rows_manifest_sha256", "adapter_sha256", "seed", "device", "dtype"):
        if meta.get(field) != binding.get(field):
            raise ScoreRefusal(f"{meta_path}: checkpoint {field} does not match current shard")
    if drv.file_sha256(logits_path) != meta.get("logits_sha256"):
        raise ScoreRefusal(f"{logits_path}: checkpoint logits digest mismatch")
    if drv.file_sha256(done_path) != meta.get("done_sha256"):
        raise ScoreRefusal(f"{done_path}: checkpoint done mask digest mismatch")
    logits_raw = logits_path.read_bytes()
    if len(logits_raw) != len(rows) * kmax * 4:
        raise ScoreRefusal(f"{logits_path}: unexpected byte size {len(logits_raw)}")
    done_raw = done_path.read_bytes()
    if len(done_raw) != len(rows):
        raise ScoreRefusal(f"{done_path}: unexpected byte size {len(done_raw)}")
    out = (
        np.frombuffer(logits_raw, dtype="<f4")
        .reshape(len(rows), kmax)
        .astype(np.float32, copy=True)
    )
    done = np.frombuffer(done_raw, dtype=np.uint8).copy()
    if not np.isin(done, (0, 1)).all():
        raise ScoreRefusal(f"{done_path}: invalid done mask values")
    if int(done.sum()) != meta.get("completed_rows"):
        raise ScoreRefusal(f"{meta_path}: completed_rows does not match done mask")
    for j, r in enumerate(rows):
        if done[j] and (
            not np.isfinite(out[j, : r.k]).all() or not np.isneginf(out[j, r.k :]).all()
        ):
            raise ScoreRefusal(f"{logits_path}: row {r.i}: corrupted checkpoint logits")
    elapsed = meta.get("elapsed_wall_s", 0.0)
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or elapsed < 0.0:
        raise ScoreRefusal(f"{meta_path}: invalid elapsed_wall_s")
    return out, done, float(elapsed)


def score_rows(
    model: Any,
    rows: Sequence[EvalRow],
    *,
    device: str,
    max_batch_tokens: int,
    cap_s: float,
    clock: Callable[[], float] = time.monotonic,
    checkpoint_dir: Path | None = None,
    checkpoint_every_batches: int = 1,
    checkpoint_binding: Mapping[str, Any] | None = None,
) -> Any:
    """Eval-mode, no-grad letter logits [n, kmax] in ordinal order, -inf past each row's k. The
    driver's forward_rows(want="logits") with its own collation: batching (eval_batches),
    last-position state (last_hidden) and readout (letter_logits) are the driver's. A non-finite
    value among a row's first k is refused. When ``checkpoint_dir`` is given, verified partial
    progress is persisted every ``checkpoint_every_batches`` batches and resumed on retry."""
    import numpy as np
    import torch

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        require_held_out_path(checkpoint_dir)
        if not drv._is_int(checkpoint_every_batches) or checkpoint_every_batches < 1:
            raise ScoreRefusal("checkpoint_every_batches must be a positive integer")

    model.eval()
    embedding = model.get_input_embeddings().weight
    kmax = max(r.k for r in rows)
    binding = dict(checkpoint_binding) if checkpoint_binding is not None else {"device": device}
    prior_elapsed = 0.0
    if checkpoint_dir is not None:
        loaded_ckpt = _load_checkpoint(checkpoint_dir, rows, kmax, binding)
        if loaded_ckpt is not None:
            out, done, prior_elapsed = loaded_ckpt
        else:
            out = np.full((len(rows), kmax), -np.inf, dtype=np.float32)
            done = np.zeros(len(rows), dtype=np.uint8)
    else:
        out = np.full((len(rows), kmax), -np.inf, dtype=np.float32)
        done = np.zeros(len(rows), dtype=np.uint8)

    t0 = clock()
    batches_since_ckpt = 0
    dirty = False
    with torch.no_grad():
        for idxs in drv.eval_batches(rows, max_batch_tokens):  # type: ignore[arg-type]
            if checkpoint_dir is not None and all(done[j] for j in idxs):
                continue
            if clock() - t0 >= cap_s:
                if checkpoint_dir is not None and dirty:
                    _write_checkpoint(
                        checkpoint_dir,
                        out,
                        done,
                        rows,
                        binding,
                        prior_elapsed + max(0.0, clock() - t0),
                    )
                raise ScoreRefusal(
                    f"wall-clock cap {cap_s}s reached before every row was forwarded"
                )
            batch = collate_eval(rows, idxs, device)
            hidden = drv.last_hidden(model, batch)
            vals = drv.letter_logits(hidden, embedding, batch["letters"], batch["k"])
            vals = vals.cpu().numpy()
            for b, j in enumerate(idxs):
                r = rows[j]
                row_vals = vals[b]
                if not np.isfinite(row_vals[: r.k]).all():
                    raise ScoreRefusal(
                        f"row {r.i}: a non-finite letter logit among the first {r.k}"
                    )
                out[j, : vals.shape[1]] = row_vals
                done[j] = 1
            if checkpoint_dir is not None:
                dirty = True
                batches_since_ckpt += 1
                if batches_since_ckpt >= checkpoint_every_batches:
                    _write_checkpoint(
                        checkpoint_dir,
                        out,
                        done,
                        rows,
                        binding,
                        prior_elapsed + max(0.0, clock() - t0),
                    )
                    batches_since_ckpt = 0
                    dirty = False
    if checkpoint_dir is not None and dirty:
        _write_checkpoint(
            checkpoint_dir,
            out,
            done,
            rows,
            binding,
            prior_elapsed + max(0.0, clock() - t0),
        )
    for j, r in enumerate(rows):
        if not np.isfinite(out[j, : r.k]).all():
            raise ScoreRefusal(f"row {r.i}: a non-finite letter logit among the first {r.k}")
    return out


def check_scoring_environment() -> None:
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"):
        raise ScoreRefusal(
            "PYTORCH_ENABLE_MPS_FALLBACK is set: unsupported MPS ops would run on the CPU "
            "silently; unset it"
        )


def environment(device: str, dtype: str) -> dict[str, Any]:
    """What must not change between the val forwards and a held-out read (no host name)."""
    import importlib.metadata as md

    import torch

    def ver(pkg: str) -> str | None:
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    return {
        "format": ENV_FORMAT,
        "device": device,
        "dtype": dtype,
        "fp32_fallback": False,
        "torch": torch.__version__,
        "transformers": ver("transformers"),
        "safetensors": ver("safetensors"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scorer_sha256": drv.file_sha256(Path(__file__)),
        "driver_sha256": drv.file_sha256(Path(drv.__file__)),
        "pytorch_enable_mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def load_scoring_registration(path: Path) -> drv.Registration:
    """Load a scoring registration for either quick2 or the versioned v2 LoRA arm.

    Delegates quick2 (and any other v1 registration) to frozen ``job_lora_run.load_registration``
    so stopped arms remain refused; validates ``lappi-job-preregistration.v2`` directly against
    ``V2_BINDING`` without modifying the frozen driver.
    """
    p = Path(path)
    if not p.is_file():
        raise ScoreRefusal(f"{p}: registration file not found")
    raw = p.read_bytes()
    data = drv._loads(raw.decode("utf-8"), str(p))
    if isinstance(data, dict) and data.get("format") == V2_FORMAT and data.get("name") == V2_NAME:
        if p.resolve() != V2_REGISTRATION_PATH.resolve():
            raise ScoreRefusal(
                f"{p}: not the bound v2 registration path {V2_REGISTRATION_PATH}"
            )
        if not isinstance(data.get(V2_SCORING_SECTION), dict):
            raise ScoreRefusal(f"{V2_SCORING_SECTION} is absent from v2 registration")
        label = data.get("label_on_every_row")
        if not isinstance(label, str) or not label.strip():
            raise ScoreRefusal(f"{p}: missing label_on_every_row")
        trainer = data.get("trainer")
        if not isinstance(trainer, dict):
            raise ScoreRefusal(f"{p}: missing trainer section")
        seeds = tuple(trainer.get("seeds", ()))
        if seeds != V2_SEEDS:
            raise ScoreRefusal(f"{p}: trainer.seeds must be {list(V2_SEEDS)}")
        epochs = trainer.get("epochs")
        batch_tokens = trainer.get("batch_tokens")
        if not drv._is_int(epochs) or epochs < 1:
            raise ScoreRefusal(f"{p}: invalid trainer.epochs {epochs!r}")
        if not drv._is_int(batch_tokens) or batch_tokens < 1:
            raise ScoreRefusal(f"{p}: invalid trainer.batch_tokens {batch_tokens!r}")
        return drv.Registration(
            path=p,
            sha256=hashlib.sha256(raw).hexdigest(),
            data=data,
            label=label,
            seeds=seeds,
            epochs=epochs,
            batch_tokens=batch_tokens,
            binding=V2_BINDING,
        )
    reg = drv.load_registration(p)
    if reg.binding is not drv.QUICK2_BINDING:
        raise ScoreRefusal("this scorer accepts only the quick2 or v2 LoRA registrations")
    if not isinstance(reg.data.get(drv.QUICK2_IN_FORCE_AMENDMENT), dict):
        raise ScoreRefusal(f"{drv.QUICK2_IN_FORCE_AMENDMENT} is absent: the scoring readings")
    return reg


def run_score(
    cfg: ScoreConfig,
    *,
    device: str,
    dtype: str,
    spec_from_checkpoint: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    """Admit, load, forward, write once. device and dtype are not flags: main passes mps and
    bf16, and only a test passes anything else."""
    import torch

    from qd_train import lora

    check_scoring_environment()
    reg = load_scoring_registration(cfg.registration)
    if cfg.seed not in reg.seeds:
        raise ScoreRefusal(f"seed {cfg.seed} is not one of {reg.seeds}")
    if not 0.0 < cfg.wall_clock_cap_s <= MAX_CAP_S:
        raise ScoreRefusal(f"--wall-clock-cap-s must be in (0, {MAX_CAP_S}]")
    if not drv.SHA256_RE.fullmatch(cfg.adapter_sha256):
        raise ScoreRefusal("--adapter-sha256 is not a sha256")
    if cfg.checkpoint_dir is not None:
        require_held_out_path(cfg.rows_dir, cfg.out, cfg.checkpoint_dir)
        if cfg.checkpoint_dir.resolve() == cfg.out.resolve():
            raise ScoreRefusal("checkpoint_dir must be distinct from out")
        if not drv._is_int(cfg.checkpoint_every_batches) or cfg.checkpoint_every_batches < 1:
            raise ScoreRefusal("--checkpoint-every-batches must be a positive integer")
    else:
        require_held_out_path(cfg.rows_dir, cfg.out)
    adm = admit_eval_rows(cfg.rows_dir, reg)
    drv.check_device_dtype(device, dtype)
    for name in OUT_FILES:
        if os.path.lexists(cfg.out / name):
            raise ScoreRefusal(f"{cfg.out / name} already exists: refusing to overwrite a result")
    drv.check_base(cfg.base, adm.manifest["pins"]["base_safetensors_sha256"])
    rows = select_shard_rows(adm.rows, cfg.shard_index, cfg.shard_count)
    if not rows:
        raise ScoreRefusal(
            f"shard {cfg.shard_index}/{cfg.shard_count} selected 0 rows"
        )
    budget = reg.batch_tokens
    widest = max(len(r.ids) for r in rows)
    if widest > budget:
        raise ScoreRefusal(f"a {widest}-token row exceeds the registered {budget}-token batch")
    loaded = drv.load_base(
        cfg.base,
        device=device,
        dtype=dtype,
        width=widest,
        spec_from_checkpoint=spec_from_checkpoint,
    )
    model = loaded.tower.model
    drv.check_rows_fit_vocab(rows, loaded.tower.vocab_size)  # type: ignore[arg-type]
    torch.manual_seed(cfg.seed)
    lora.attach_lora(model, seed=cfg.seed)
    drv.load_adapter(model, cfg.adapter, cfg.adapter_sha256)
    t0 = time.monotonic()
    ckpt_binding = {
        "rows_manifest_sha256": adm.manifest_sha256,
        "adapter_sha256": cfg.adapter_sha256,
        "seed": cfg.seed,
        "device": device,
        "dtype": dtype,
    }
    logits = score_rows(
        model,
        rows,
        device=device,
        max_batch_tokens=budget,
        cap_s=cfg.wall_clock_cap_s,
        checkpoint_dir=cfg.checkpoint_dir,
        checkpoint_every_batches=cfg.checkpoint_every_batches,
        checkpoint_binding=ckpt_binding,
    )
    wall = time.monotonic() - t0
    cfg.out.mkdir(parents=True, exist_ok=True)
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
        "seed": cfg.seed,
        "dtype": dtype,
        "device": device,
        "forward_wall_s": wall,
    }
    (cfg.out / "index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
    env = environment(device, dtype)
    (cfg.out / "env.json").write_text(json.dumps(env, sort_keys=True), encoding="utf-8")
    return {**index, "logits_sha256": drv.file_sha256(path)}


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="quick2 label-free MPS scorer (bf16, no fallback)")
    p.add_argument("--registration", type=Path, required=True)
    p.add_argument("--rows-dir", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--adapter-sha256", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wall-clock-cap-s", type=float, default=DEFAULT_CAP_S)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--checkpoint-every-batches", type=int, default=1)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        row = run_score(
            ScoreConfig(
                registration=args.registration,
                rows_dir=args.rows_dir,
                base=args.base,
                adapter=args.adapter,
                adapter_sha256=args.adapter_sha256,
                seed=args.seed,
                out=args.out,
                wall_clock_cap_s=args.wall_clock_cap_s,
                shard_index=args.shard_index,
                shard_count=args.shard_count,
                checkpoint_dir=args.checkpoint_dir,
                checkpoint_every_batches=args.checkpoint_every_batches,
            ),
            device=DEVICE,
            dtype=DTYPE,
        )
    except drv.JobLoraRefusal as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {"rows": row["n"], "seed": row["seed"], "logits_sha256": row["logits_sha256"]},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
