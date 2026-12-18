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
PARITY_FORMAT: Final[str] = "qd-quick2-parity-gate.v1"
EVAL_ROW_KEYS: Final[frozenset[str]] = frozenset({"i", "slot", "ids", "k", "letters"})
#: The registered scoring path: MPS, bf16, nothing else by default.
DEVICE: Final[str] = "mps"
DTYPE: Final[str] = "bf16"
#: Registered scorer backends and their fixed devices (always bf16; no fp32 fallback).
BACKENDS: Final[tuple[str, ...]] = ("mps-reference", "mlx-metal", "cuda-fla")
DEFAULT_BACKEND: Final[str] = "mps-reference"
BACKEND_DEVICE: Final[Mapping[str, str]] = {
    "mps-reference": "mps",
    "mlx-metal": "mlx",
    "cuda-fla": "cuda",
}
#: Owner sign-off marker required in an AUDIT ruling file before enabling off-Mac CUDA scoring.
CUDA_SIGNOFF_MARKER: Final[str] = "OWNER_SIGNOFF: cuda-fla"
#: Mandatory pre-freeze val parity gate defaults (364 val rows, registered bf16 tolerance).
VAL_PARITY_ROWS: Final[int] = 364
DEFAULT_BF16_PARITY_TOL: Final[float] = 0.6
MAX_PARITY_TOL: Final[float] = 1.0
#: Bounds: a rows file cannot exhaust memory before a refusal, and a forward cannot run unbounded.
MAX_EVAL_ROWS: Final[int] = 100_000
MAX_CAP_S: Final[float] = 4 * 3600.0
DEFAULT_CAP_S: Final[float] = 2 * 3600.0
OUT_FILES: Final[tuple[str, ...]] = ("logits.f32", "index.json", "env.json")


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
    backend: str = DEFAULT_BACKEND
    owner_ruling: Path | None = None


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


def parse_eval_row(obj: Any, expect_i: int, where: str) -> EvalRow:
    if not isinstance(obj, dict) or set(obj) != EVAL_ROW_KEYS:
        keys = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
        raise ScoreRefusal(f"{where}: keys are {keys}, not exactly {sorted(EVAL_ROW_KEYS)}")
    if not drv._is_int(obj["i"]) or obj["i"] != expect_i:
        raise ScoreRefusal(f"{where}: i is {obj['i']!r}, the ordinal is {expect_i}")
    if obj["slot"] not in drv.SLOTS:
        raise ScoreRefusal(f"{where}: slot {obj['slot']!r} is not one of the four career.jd slots")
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
    rows: list[EvalRow] = []
    for n, line in enumerate(rows_path.read_text(encoding="utf-8").splitlines()):
        if len(rows) >= MAX_EVAL_ROWS:
            raise ScoreRefusal(f"more than {MAX_EVAL_ROWS} rows")
        where = f"rows.jsonl:{n + 1}"
        rows.append(parse_eval_row(drv._loads(line, where), n, where))
    if not rows or manifest.get("counts", {}).get("rows") != len(rows):
        raise ScoreRefusal("manifest counts.rows is not the number of rows")
    return EvalAdmission(
        rows_dir, manifest, hashlib.sha256(manifest_bytes).hexdigest(), tuple(rows)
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


def score_rows(
    model: Any,
    rows: Sequence[EvalRow],
    *,
    device: str,
    max_batch_tokens: int,
    cap_s: float,
    clock: Callable[[], float] = time.monotonic,
) -> Any:
    """Eval-mode, no-grad letter logits [n, kmax] in ordinal order, -inf past each row's k. The
    driver's forward_rows(want="logits") with its own collation: batching (eval_batches),
    last-position state (last_hidden) and readout (letter_logits) are the driver's. A non-finite
    value among a row's first k is refused."""
    import numpy as np
    import torch

    model.eval()
    embedding = model.get_input_embeddings().weight
    kmax = max(r.k for r in rows)
    out = np.full((len(rows), kmax), -np.inf, dtype=np.float32)
    t0 = clock()
    with torch.no_grad():
        for idxs in drv.eval_batches(rows, max_batch_tokens):  # type: ignore[arg-type]
            if clock() - t0 >= cap_s:
                raise ScoreRefusal(
                    f"wall-clock cap {cap_s}s reached before every row was forwarded"
                )
            batch = collate_eval(rows, idxs, device)
            hidden = drv.last_hidden(model, batch)
            vals = drv.letter_logits(hidden, embedding, batch["letters"], batch["k"])
            vals = vals.cpu().numpy()
            for b, j in enumerate(idxs):
                out[j, : vals.shape[1]] = vals[b]
    for j, r in enumerate(rows):
        if not np.isfinite(out[j, : r.k]).all():
            raise ScoreRefusal(f"row {r.i}: a non-finite letter logit among the first {r.k}")
    return out


def check_scoring_environment(backend: str = DEFAULT_BACKEND) -> None:
    if backend not in BACKENDS:
        raise ScoreRefusal(f"unknown backend {backend!r}: must be one of {BACKENDS}")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"):
        raise ScoreRefusal(
            "PYTORCH_ENABLE_MPS_FALLBACK is set: unsupported MPS ops would run on the CPU "
            "silently; unset it"
        )


def check_cuda_governance(owner_ruling: Path | None) -> str:
    """Off-Mac CUDA held-out scoring requires an explicit owner governance sign-off file."""
    if owner_ruling is None:
        raise ScoreRefusal(
            "backend 'cuda-fla' requires --owner-ruling with explicit owner governance sign-off "
            "(held-out reads are restricted to local Mac execution by default)"
        )
    path = Path(owner_ruling)
    if not path.is_file():
        raise ScoreRefusal(f"--owner-ruling {path} does not exist")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ScoreRefusal(f"--owner-ruling {path} is not UTF-8") from exc
    approved = CUDA_SIGNOFF_MARKER in text
    if not approved:
        try:
            doc = json.loads(text)
            approved = (
                isinstance(doc, dict)
                and doc.get("backend") == "cuda-fla"
                and doc.get("approved_by") == "owner"
                and doc.get("status") == "approved"
            )
        except json.JSONDecodeError:
            approved = False
    if not approved:
        raise ScoreRefusal(
            f"--owner-ruling {path} lacks explicit owner sign-off ({CUDA_SIGNOFF_MARKER!r} or "
            "approved cuda-fla JSON ruling)"
        )
    return hashlib.sha256(raw).hexdigest()


def check_cuda_kernels(bound: Mapping[str, str]) -> dict[str, str]:
    """Verify both causal_conv1d and flash-linear-attention kernels bound on CUDA."""
    from qd_train.backbone import linear_attention_on_reference_path

    kernels = dict(bound)
    slow = set(linear_attention_on_reference_path(kernels))
    required = ("chunk_gated_delta_rule", "causal_conv1d_fn")
    missing = [name for name in required if name in slow or name not in kernels]
    if missing:
        raise ScoreRefusal(
            f"cuda-fla requires fused linear-attention kernels for {required}; "
            f"reference or missing: {missing} (bound={kernels})"
        )
    return kernels


def _device_metadata(device: str, backend: str) -> dict[str, Any]:
    """Backend-specific device metadata (never includes host name)."""
    if backend == "mlx-metal" or device == "mlx":
        try:
            import mlx.core as mx

            metal_ok = bool(mx.metal.is_available())
            info = mx.metal.device_info() if metal_ok and hasattr(mx.metal, "device_info") else {}
            name = info.get("device_name") if isinstance(info, Mapping) else None
            return {"metal_available": metal_ok, "metal_device_name": name}
        except Exception:
            return {"metal_available": False, "metal_device_name": None}
    if device == "cuda":
        import torch

        avail = bool(torch.cuda.is_available())
        return {
            "cuda_available": avail,
            "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0) if avail else None,
            "tf32": drv.tf32_state(),
        }
    if device == "mps":
        import torch

        avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        return {"mps_available": avail}
    return {"cpu": True}


def environment(
    device: str,
    dtype: str,
    *,
    backend: str = DEFAULT_BACKEND,
    kernels: Mapping[str, str] | None = None,
    owner_ruling_sha256: str | None = None,
) -> dict[str, Any]:
    """What must not change between the val forwards and a held-out read (no host name)."""
    import importlib.metadata as md

    def ver(pkg: str) -> str | None:
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    torch_ver: str | None
    try:
        import torch

        torch_ver = torch.__version__
    except ImportError:
        torch_ver = ver("torch")

    return {
        "format": ENV_FORMAT,
        "backend": backend,
        "device": device,
        "dtype": dtype,
        "fp32_fallback": False,
        "torch": torch_ver,
        "transformers": ver("transformers"),
        "safetensors": ver("safetensors"),
        "kernel_packages": {
            "causal-conv1d": ver("causal-conv1d"),
            "flash-linear-attention": ver("flash-linear-attention"),
            "fla-core": ver("fla-core"),
            "mlx": ver("mlx"),
            "mlx-lm": ver("mlx-lm"),
        },
        "linear_attention_kernels": dict(sorted((kernels or {}).items())),
        "device_metadata": _device_metadata(device, backend),
        "owner_ruling_sha256": owner_ruling_sha256,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scorer_sha256": drv.file_sha256(Path(__file__)),
        "driver_sha256": drv.file_sha256(Path(drv.__file__)),
        "pytorch_enable_mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
    }


def _load_adapter_numpy(adapter: Path, expected_sha256: str) -> dict[str, tuple[Any, Any]]:
    """Verify adapter sha256 and load paired (lora_A, lora_B) numpy arrays by module path."""
    from safetensors.numpy import load_file

    path = Path(adapter)
    if not path.is_file():
        raise ScoreRefusal(f"adapter file {path} does not exist")
    got = drv.file_sha256(path)
    if got != expected_sha256:
        raise ScoreRefusal(f"{path}: sha256 is not the pinned {expected_sha256} (got {got})")
    tensors = load_file(str(path))
    if not tensors:
        raise ScoreRefusal(f"{path}: adapter safetensors is empty")
    by_prefix: dict[str, dict[str, Any]] = {}
    for key, arr in tensors.items():
        if key.endswith(".lora_A.weight"):
            prefix = key[: -len(".lora_A.weight")]
            by_prefix.setdefault(prefix, {})["A"] = arr
        elif key.endswith(".lora_B.weight"):
            prefix = key[: -len(".lora_B.weight")]
            by_prefix.setdefault(prefix, {})["B"] = arr
        else:
            raise ScoreRefusal(f"{path}: unexpected adapter tensor key {key!r}")
    paired: dict[str, tuple[Any, Any]] = {}
    for prefix, pair in by_prefix.items():
        if "A" not in pair or "B" not in pair:
            raise ScoreRefusal(f"{path}: incomplete LoRA pair for {prefix!r}")
        paired[prefix] = (pair["A"], pair["B"])
    return paired


def _resolve_mlx_parent(root: Any, dotted: str) -> tuple[Any, str | int]:
    """Walk an MLX module tree (supporting list/tuple layer containers) to (parent, leaf_key)."""
    parts = dotted.split(".")
    cur = root
    for part in parts[:-1]:
        if isinstance(cur, (list, tuple)):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError) as exc:
                raise ScoreRefusal(f"MLX module path {dotted!r}: invalid index {part!r}") from exc
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            raise ScoreRefusal(f"MLX module path {dotted!r}: missing attribute {part!r}")
    leaf = parts[-1]
    if isinstance(cur, (list, tuple)):
        try:
            return cur, int(leaf)
        except ValueError as exc:
            raise ScoreRefusal(f"MLX module path {dotted!r}: invalid leaf index {leaf!r}") from exc
    if not hasattr(cur, leaf):
        raise ScoreRefusal(f"MLX module path {dotted!r}: missing leaf {leaf!r}")
    return cur, leaf


def _attach_mlx_lora(inner: Any, paired: Mapping[str, tuple[Any, Any]], mx: Any) -> int:
    """Wrap every target MLX linear with an f32 LoRA branch matching qd_train.lora.LoRALinear."""
    from qd_train.lora import LORA_ALPHA, LORA_RANK

    scaling = float(LORA_ALPHA) / float(LORA_RANK)

    class _MlxLoRALinear:
        def __init__(self, base: Any, a_arr: Any, b_arr: Any) -> None:
            self.base = base
            self.lora_a = mx.array(a_arr.astype("float32"))
            self.lora_b = mx.array(b_arr.astype("float32"))

        def __call__(self, x: Any) -> Any:
            result = self.base(x)
            xf = x.astype(mx.float32)
            update = ((xf @ self.lora_a.T) @ self.lora_b.T) * scaling
            return result + update.astype(result.dtype)

    wrapped = 0
    for prefix, (a_arr, b_arr) in paired.items():
        parent, leaf = _resolve_mlx_parent(inner, prefix)
        target = parent[leaf] if isinstance(leaf, int) else getattr(parent, leaf)
        if not hasattr(target, "weight"):
            raise ScoreRefusal(f"MLX module {prefix!r} has no weight attribute")
        out_dim, in_dim = tuple(target.weight.shape)
        if a_arr.ndim != 2 or b_arr.ndim != 2 or a_arr.shape[1] != in_dim:
            raise ScoreRefusal(
                f"MLX adapter shape mismatch at {prefix!r}: base=({out_dim}, {in_dim}), "
                f"A={a_arr.shape}, B={b_arr.shape}"
            )
        if b_arr.shape[0] != out_dim or b_arr.shape[1] != a_arr.shape[0]:
            raise ScoreRefusal(
                f"MLX adapter shape mismatch at {prefix!r}: base=({out_dim}, {in_dim}), "
                f"A={a_arr.shape}, B={b_arr.shape}"
            )
        wrapper = _MlxLoRALinear(target, a_arr, b_arr)
        if isinstance(leaf, int):
            parent[leaf] = wrapper
        else:
            setattr(parent, leaf, wrapper)
        wrapped += 1
    return wrapped


def score_mlx_metal(
    cfg: ScoreConfig,
    rows: Sequence[EvalRow],
    *,
    clock: Callable[[], float] = time.monotonic,
    mlx_loader: Callable[[str], tuple[Any, Any]] | None = None,
) -> tuple[Any, dict[str, str]]:
    """Score label-free rows using native Apple Silicon Metal/MLX fused linear-attention kernels."""
    import numpy as np

    try:
        import mlx.core as mx
    except ImportError as exc:
        raise ScoreRefusal(f"backend 'mlx-metal' requires mlx: {exc}") from exc
    if not mx.metal.is_available():
        raise ScoreRefusal(
            "backend 'mlx-metal' requires Apple Metal GPU; refusing silent CPU fallback"
        )
    if mlx_loader is None:
        try:
            from mlx_lm import load as mlx_load
        except ImportError as exc:
            raise ScoreRefusal(f"backend 'mlx-metal' requires mlx-lm: {exc}") from exc
        mlx_loader = mlx_load

    paired = _load_adapter_numpy(cfg.adapter, cfg.adapter_sha256)
    model, _tok = mlx_loader(str(cfg.base))
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    _attach_mlx_lora(inner, paired, mx)

    embed_weight = inner.embed_tokens.weight
    vocab_size = int(embed_weight.shape[0])
    drv.check_rows_fit_vocab(rows, vocab_size)  # type: ignore[arg-type]

    kmax = max(r.k for r in rows)
    out = np.full((len(rows), kmax), -np.inf, dtype=np.float32)
    t0 = clock()
    for j, r in enumerate(rows):
        if clock() - t0 >= cfg.wall_clock_cap_s:
            raise ScoreRefusal(
                f"wall-clock cap {cfg.wall_clock_cap_s}s reached before every row was forwarded"
            )
        h = inner(mx.array([list(r.ids)]))[:, -1, :]
        letter_rows = embed_weight[mx.array(list(r.letters))].astype(mx.float32)
        z = (h.astype(mx.float32) @ letter_rows.T)[0]
        mx.eval(z)
        vals = np.asarray(z.tolist(), dtype=np.float32)
        if vals.shape != (r.k,) or not np.isfinite(vals).all():
            raise ScoreRefusal(f"row {r.i}: a non-finite letter logit among the first {r.k}")
        out[j, : r.k] = vals

    kernels = {
        "causal_conv1d_fn": "mlx.metal.causal_conv1d",
        "chunk_gated_delta_rule": "mlx.metal.gated_delta_rule",
    }
    return out, kernels


def run_score(
    cfg: ScoreConfig,
    *,
    device: str | None = None,
    dtype: str | None = None,
    spec_from_checkpoint: Callable[[Path], Any] | None = None,
    mlx_loader: Callable[[str], tuple[Any, Any]] | None = None,
) -> dict[str, Any]:
    """Admit, load, forward, write once. device and dtype are not flags: main derives them from
    the registered backend (bf16 only, no fallback), and only a test passes anything else."""
    check_scoring_environment(cfg.backend)
    resolved_device = BACKEND_DEVICE[cfg.backend] if device is None else device
    resolved_dtype = DTYPE if dtype is None else dtype
    owner_ruling_sha256: str | None = None
    if cfg.backend == "cuda-fla":
        owner_ruling_sha256 = check_cuda_governance(cfg.owner_ruling)
    elif cfg.owner_ruling is not None:
        raise ScoreRefusal("--owner-ruling is only accepted with --backend cuda-fla")

    reg = drv.load_registration(cfg.registration)
    if reg.binding is not drv.QUICK2_BINDING:
        raise ScoreRefusal("this scorer is the quick2 arm's")
    if not isinstance(reg.data.get(drv.QUICK2_IN_FORCE_AMENDMENT), dict):
        raise ScoreRefusal(f"{drv.QUICK2_IN_FORCE_AMENDMENT} is absent: the scoring readings")
    if cfg.seed not in drv.QUICK2_SEEDS:
        raise ScoreRefusal(f"seed {cfg.seed} is not one of {drv.QUICK2_SEEDS}")
    if not 0.0 < cfg.wall_clock_cap_s <= MAX_CAP_S:
        raise ScoreRefusal(f"--wall-clock-cap-s must be in (0, {MAX_CAP_S}]")
    if not drv.SHA256_RE.fullmatch(cfg.adapter_sha256):
        raise ScoreRefusal("--adapter-sha256 is not a sha256")
    require_held_out_path(cfg.rows_dir, cfg.out)
    adm = admit_eval_rows(cfg.rows_dir, reg)
    if cfg.backend != "mlx-metal":
        drv.check_device_dtype(resolved_device, resolved_dtype)
    elif resolved_dtype != DTYPE:
        raise ScoreRefusal(f"backend 'mlx-metal' runs {DTYPE} only, got {resolved_dtype!r}")
    for name in OUT_FILES:
        if os.path.lexists(cfg.out / name):
            raise ScoreRefusal(f"{cfg.out / name} already exists: refusing to overwrite a result")
    drv.check_base(cfg.base, adm.manifest["pins"]["base_safetensors_sha256"])
    rows = adm.rows
    budget = reg.batch_tokens
    widest = max(len(r.ids) for r in rows)
    if widest > budget:
        raise ScoreRefusal(f"a {widest}-token row exceeds the registered {budget}-token batch")

    kernels: dict[str, str]
    if cfg.backend == "mlx-metal":
        t0 = time.monotonic()
        logits, kernels = score_mlx_metal(cfg, rows, mlx_loader=mlx_loader)
        wall = time.monotonic() - t0
    else:
        import torch

        from qd_train import lora

        if cfg.backend == "cuda-fla":
            drv.set_tf32("off")
        loaded = drv.load_base(
            cfg.base,
            device=resolved_device,
            dtype=resolved_dtype,
            width=widest,
            spec_from_checkpoint=spec_from_checkpoint,
        )
        kernels = (
            check_cuda_kernels(loaded.kernels)
            if cfg.backend == "cuda-fla"
            else dict(loaded.kernels)
        )
        model = loaded.tower.model
        drv.check_rows_fit_vocab(rows, loaded.tower.vocab_size)  # type: ignore[arg-type]
        torch.manual_seed(cfg.seed)
        lora.attach_lora(model, seed=cfg.seed)
        drv.load_adapter(model, cfg.adapter, cfg.adapter_sha256)
        t0 = time.monotonic()
        logits = score_rows(
            model,
            rows,
            device=resolved_device,
            max_batch_tokens=budget,
            cap_s=cfg.wall_clock_cap_s,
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
        "dtype": resolved_dtype,
        "device": resolved_device,
        "backend": cfg.backend,
        "forward_wall_s": wall,
    }
    (cfg.out / "index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
    env = environment(
        resolved_device,
        resolved_dtype,
        backend=cfg.backend,
        kernels=kernels,
        owner_ruling_sha256=owner_ruling_sha256,
    )
    (cfg.out / "env.json").write_text(json.dumps(env, sort_keys=True), encoding="utf-8")
    return {**index, "logits_sha256": drv.file_sha256(path)}


def run_parity_gate(
    reference_dir: Path,
    candidate_dir: Path,
    out_path: Path,
    *,
    expected_rows: int = VAL_PARITY_ROWS,
    max_abs_diff_tol: float = DEFAULT_BF16_PARITY_TOL,
) -> dict[str, Any]:
    """Mandatory pre-freeze val parity gate built on ``drv.compare_logits``.

    Verifies accelerated candidate logits against the MPS bf16 reference on all ``expected_rows``
    val rows with zero argmax flips and ``max_abs_diff <= max_abs_diff_tol``.
    """
    reference_dir = Path(reference_dir)
    candidate_dir = Path(candidate_dir)
    out_path = Path(out_path)
    require_held_out_path(reference_dir, candidate_dir, out_path)
    if os.path.lexists(out_path):
        raise ScoreRefusal(f"{out_path} already exists: refusing to overwrite a parity gate result")
    if expected_rows < 1:
        raise ScoreRefusal("expected_rows must be positive")
    if not 0.0 < max_abs_diff_tol <= MAX_PARITY_TOL:
        raise ScoreRefusal(f"max_abs_diff_tol must be in (0, {MAX_PARITY_TOL}]")

    def _read_dir(d: Path) -> tuple[dict[str, Any], dict[str, Any], str, str]:
        for fname in OUT_FILES:
            if not (d / fname).is_file():
                raise ScoreRefusal(f"{d}: missing {fname}")
        idx = drv._loads((d / "index.json").read_text(encoding="utf-8"), str(d / "index.json"))
        env = drv._loads((d / "env.json").read_text(encoding="utf-8"), str(d / "env.json"))
        if not isinstance(idx, dict) or idx.get("format") != LOGITS_FORMAT:
            raise ScoreRefusal(f"{d}: index.json format is not {LOGITS_FORMAT!r}")
        if not isinstance(env, dict) or env.get("format") != ENV_FORMAT:
            raise ScoreRefusal(f"{d}: env.json format is not {ENV_FORMAT!r}")
        return idx, env, drv.file_sha256(d / "logits.f32"), drv.file_sha256(d / "env.json")

    ref_idx, ref_env, ref_logits_sha, ref_env_sha = _read_dir(reference_dir)
    cand_idx, cand_env, cand_logits_sha, cand_env_sha = _read_dir(candidate_dir)

    if ref_idx.get("device") != DEVICE or ref_idx.get("dtype") != DTYPE:
        raise ScoreRefusal(
            f"reference {reference_dir} must be {DEVICE}/{DTYPE}, "
            f"got {ref_idx.get('device')!r}/{ref_idx.get('dtype')!r}"
        )
    ref_backend = ref_env.get("backend", DEFAULT_BACKEND)
    if ref_backend != DEFAULT_BACKEND:
        raise ScoreRefusal(
            f"reference {reference_dir} backend is {ref_backend!r}, expected {DEFAULT_BACKEND!r}"
        )
    cand_backend = cand_env.get("backend")
    if cand_backend not in BACKENDS or cand_backend == DEFAULT_BACKEND:
        raise ScoreRefusal(
            f"candidate {candidate_dir} must use an accelerated backend, got {cand_backend!r}"
        )
    if cand_idx.get("dtype") != DTYPE or cand_env.get("fp32_fallback") is not False:
        raise ScoreRefusal(f"candidate {candidate_dir} must run in {DTYPE} without fp32 fallback")

    for key in ("rows_manifest_sha256", "adapter_sha256", "seed", "ordinals", "slots", "k", "kmax"):
        if ref_idx.get(key) != cand_idx.get(key):
            raise ScoreRefusal(f"parity mismatch: reference and candidate differ in {key}")
    if ref_idx.get("n") != expected_rows:
        raise ScoreRefusal(
            f"parity gate requires {expected_rows} val rows, got {ref_idx.get('n')!r}"
        )

    ref_logits = drv.read_f32_matrix(reference_dir / "logits.f32", ref_idx["kmax"])
    cand_logits = drv.read_f32_matrix(candidate_dir / "logits.f32", cand_idx["kmax"])
    diff = drv.compare_logits(ref_logits, cand_logits, ref_idx["k"])
    passed = diff["argmax_flips"] == 0 and diff["max_abs_diff"] <= max_abs_diff_tol

    report = {
        "format": PARITY_FORMAT,
        "passed": passed,
        "rows": diff["rows"],
        "argmax_flips": diff["argmax_flips"],
        "max_abs_diff": diff["max_abs_diff"],
        "max_abs_diff_tol": max_abs_diff_tol,
        "rows_manifest_sha256": ref_idx["rows_manifest_sha256"],
        "adapter_sha256": ref_idx["adapter_sha256"],
        "seed": ref_idx["seed"],
        "reference_backend": ref_backend,
        "candidate_backend": cand_backend,
        "reference_logits_sha256": ref_logits_sha,
        "candidate_logits_sha256": cand_logits_sha,
        "reference_env_sha256": ref_env_sha,
        "candidate_env_sha256": cand_env_sha,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    if not passed:
        raise ScoreRefusal(
            f"val parity gate failed: argmax_flips={diff['argmax_flips']} (must be 0), "
            f"max_abs_diff={diff['max_abs_diff']:.6f} (tol={max_abs_diff_tol})"
        )
    return report


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="quick2 label-free scorer (bf16, no fallback)")
    p.add_argument("--registration", type=Path, required=True)
    p.add_argument("--rows-dir", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--adapter-sha256", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wall-clock-cap-s", type=float, default=DEFAULT_CAP_S)
    p.add_argument("--backend", choices=BACKENDS, default=DEFAULT_BACKEND)
    p.add_argument("--owner-ruling", type=Path, default=None)
    return p.parse_args(argv)


def parse_parity_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="job_lora_score.py parity",
        description="mandatory pre-freeze val parity gate against MPS bf16 reference logits",
    )
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expected-rows", type=int, default=VAL_PARITY_ROWS)
    p.add_argument("--max-abs-diff", type=float, default=DEFAULT_BF16_PARITY_TOL)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        if raw and raw[0] == "parity":
            pargs = parse_parity_args(raw[1:])
            report = run_parity_gate(
                pargs.reference,
                pargs.candidate,
                pargs.out,
                expected_rows=pargs.expected_rows,
                max_abs_diff_tol=pargs.max_abs_diff,
            )
            print(json.dumps(report, sort_keys=True))
            return 0
        args = parse_args(raw)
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
                backend=args.backend,
                owner_ruling=args.owner_ruling,
            ),
            device=BACKEND_DEVICE[args.backend],
            dtype=DTYPE,
        )
    except drv.JobLoraRefusal as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "rows": row["n"],
                "seed": row["seed"],
                "backend": row["backend"],
                "logits_sha256": row["logits_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
