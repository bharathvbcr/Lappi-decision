#!/usr/bin/env python3
"""The stand-alone CUDA attribution diagnostic.

Registration: campaign/cuda-fla-attribution-quick-preregistered.json.

Quick, no pass bar, trains nothing. On one CUDA device, one fp32 model load, it forwards the 4,041
J5 parity-floor rows (synthetic, admitted by their sha256 pin) under seven registered arms that
differ only in the TF32 flags and in which linear-attention kernels are rebound from fla /
causal-conv1d to transformers' own torch reference, and writes one final-norm vector file per arm.
Comparison happens on the Mac (``--mode compare``): arms against each other and against
features/2b/floor/vec.f32.

Every arm reads its kernel binding back before its forward; a read-back that is not the arm's
binding makes that arm ``failed``, never run on another binding. An arm the wall-clock cap cuts
is ``not_run``. The row parser, base load, forward and vector comparison are
tools/job_lora_run.py's, imported rather than copied; its stopped J5 registration is not consulted.

    python tools/cuda_attribution_run.py --mode run \\
        --registration campaign/cuda-fla-attribution-quick-preregistered.json \\
        --rows-dir ROWS --base SNAPSHOT --out OUT --wall-clock-cap-s 3000
    python tools/cuda_attribution_run.py --mode compare --out OUT --reference-vec VEC
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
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

import job_lora_run as drv  # noqa: E402

TOOL: Final[str] = "tools/cuda_attribution_run.py"
FAMILY: Final[str] = "cuda-fla-attribution-quick"
REGISTRATION_NAME: Final[str] = "cuda-fla-attribution-quick-2026-11-19"
REGISTRATION_FORMAT: Final[str] = "lappi-job-preregistration.v1"
REGISTRATION_REL: Final[str] = "campaign/cuda-fla-attribution-quick-preregistered.json"
#: The one registration this tool binds to. Tests repoint it; nothing else does.
REGISTRATION_PATH: Path = REPO / REGISTRATION_REL
VECTORS_FORMAT: Final[str] = "qd-cuda-attribution-vectors.v1"
KERNELS: Final[tuple[str, ...]] = (
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "recurrent_gated_delta_rule",
)
TF32_MODES: Final[tuple[str, ...]] = ("as-found", "off", "on")
DTYPE: Final[str] = "fp32"
MAX_BATCH_TOKENS: Final[int] = 16384


@dataclasses.dataclass(frozen=True)
class Arm:
    id: str
    tf32: str
    reference: frozenset[str]


#: The registered arms, in the registered order. The registration must list exactly these.
ARMS: Final[tuple[Arm, ...]] = (
    Arm("a1-as-found-fla", "as-found", frozenset()),
    Arm("a2-fla-tf32-off", "off", frozenset()),
    Arm("a3-fla-tf32-off-repeat", "off", frozenset()),
    Arm("a4-fla-tf32-on", "on", frozenset()),
    Arm("a5-reference-all-tf32-off", "off", frozenset(KERNELS)),
    Arm("a6-reference-chunk-tf32-off", "off", frozenset({"chunk_gated_delta_rule"})),
    Arm("a7-reference-conv-tf32-off", "off", frozenset({"causal_conv1d_fn"})),
)


class AttributionRefusal(ValueError):
    """Refused before any work was paid for, or an arm's binding is not its registered one."""


@dataclasses.dataclass(frozen=True)
class Registration:
    sha256: str
    label: str
    rows_sha256: str
    rows_n: int
    base_sha256: str


def load_registration(path: Path) -> Registration:
    """Exactly REGISTRATION_PATH, non-draft, this name, no exception, and exactly ARMS."""
    path = Path(path)
    if ".draft." in path.name.lower():
        raise AttributionRefusal(f"--registration {path.name} is a draft")
    if path.resolve() != REGISTRATION_PATH.resolve():
        raise AttributionRefusal(
            f"--registration {path} is not exactly {REGISTRATION_PATH}: this tool binds to one file"
        )
    raw = path.read_bytes()
    data = drv._loads(raw.decode("utf-8"), str(path))
    if not isinstance(data, dict):
        raise AttributionRefusal(f"{path}: not a JSON object")
    if drv._looks_like_draft(path, data):
        raise AttributionRefusal(f"{path} is a draft (status/draft field)")
    if data.get("format") != REGISTRATION_FORMAT or data.get("name") != REGISTRATION_NAME:
        raise AttributionRefusal(
            f"{path}: format/name are not {REGISTRATION_FORMAT!r}/{REGISTRATION_NAME!r}"
        )
    if data.get("exception") is not None:
        raise AttributionRefusal(f"{path}: names an exception; this diagnostic has none")
    try:
        arms = tuple(
            Arm(a["id"], a["tf32"].split(" ")[0], frozenset(a["kernels_on_reference"]))
            for a in data["arms"]
        )
        reg = Registration(
            sha256=hashlib.sha256(raw).hexdigest(),
            label=data["label_on_every_row"],
            rows_sha256=data["rows"]["rows_jsonl_sha256"],
            rows_n=data["rows"]["rows"],
            base_sha256=data["base"]["safetensors_sha256"],
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise AttributionRefusal(f"{path}: lacks a field this tool reads: {exc!r}") from exc
    if arms != ARMS:
        raise AttributionRefusal(f"{path}: arms are not this tool's registered arms")
    for name in ("rows_sha256", "base_sha256"):
        if not drv.SHA256_RE.fullmatch(str(getattr(reg, name))):
            raise AttributionRefusal(f"{path}: {name} is not a sha256")
    if not isinstance(reg.label, str) or not reg.label.strip() or not drv._is_int(reg.rows_n):
        raise AttributionRefusal(f"{path}: label or row count is missing")
    return reg


def admit_rows(rows_dir: Path, reg: Registration) -> tuple[drv.Row, ...]:
    """rows.jsonl by its sha256 pin and count, every row synthetic; nothing else is read."""
    rows_path = Path(rows_dir) / "rows.jsonl"
    if not rows_path.is_file():
        raise AttributionRefusal(f"{rows_dir}: no rows.jsonl")
    if drv.file_sha256(rows_path) != reg.rows_sha256:
        raise AttributionRefusal("rows.jsonl sha256 is not the registered pin")
    rows: list[drv.Row] = []
    with rows_path.open(encoding="utf-8") as handle:
        for n, line in enumerate(handle):
            where = f"rows.jsonl:{n + 1}"
            rows.append(drv.parse_row(drv._loads(line, where), n, where))
    if len(rows) != reg.rows_n:
        raise AttributionRefusal(f"rows.jsonl holds {len(rows)} rows, not {reg.rows_n}")
    if any(r.source != "synthetic" for r in rows):
        raise AttributionRefusal("a row's source is not synthetic")
    return tuple(rows)


def tf32_state() -> dict[str, Any]:
    import torch

    return {
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def set_tf32(mode: str) -> dict[str, Any]:
    """Set the registered TF32 flags (``as-found`` sets nothing) and read them back."""
    import torch

    if mode not in TF32_MODES:
        raise AttributionRefusal(f"tf32 mode {mode!r}")
    if mode != "as-found":
        on = mode == "on"
        torch.backends.cuda.matmul.allow_tf32 = on
        torch.backends.cudnn.allow_tf32 = on
        torch.set_float32_matmul_precision("high" if on else "highest")
    state = tf32_state()
    want = {"on": (True, True, "high"), "off": (False, False, "highest")}.get(mode)
    if want is not None and tuple(state.values()) != want:
        raise AttributionRefusal(f"TF32 read-back {state} is not the registered {mode!r}")
    return state


def module_functions() -> dict[str, str]:
    """``{kernel: the modeling_qwen3_5 global its forward calls}`` (qd_train.backbone's table)."""
    from qd_train.backbone import _LINEAR_ATTENTION_KERNELS

    table = dict(_LINEAR_ATTENTION_KERNELS)
    if set(table) != set(KERNELS):
        raise AttributionRefusal(f"backbone names kernels {sorted(table)}, not {list(KERNELS)}")
    return table


def bind_kernels(module: Any, originals: Mapping[str, Any], reference: frozenset[str]) -> None:
    """Rebind each kernel's module global: its unwrapped torch reference when the arm puts it on
    the reference, else the function bound at load."""
    for kernel, global_name in module_functions().items():
        fn = originals[global_name]
        setattr(module, global_name, inspect.unwrap(fn) if kernel in reference else fn)


def check_binding(bound: Mapping[str, str], reference: frozenset[str]) -> None:
    """The read-back is the arm's binding: exactly the arm's kernels on the reference path."""
    from qd_train.backbone import linear_attention_on_reference_path

    on_ref = set(linear_attention_on_reference_path(bound))
    unreadable = sorted(k for k, v in bound.items() if v.startswith("unreadable"))
    if unreadable or set(bound) != set(KERNELS) or on_ref != set(reference):
        raise AttributionRefusal(
            f"kernel read-back {dict(bound)} puts {sorted(on_ref)} on the reference; "
            f"the arm's binding is {sorted(reference)}"
        )


@dataclasses.dataclass(frozen=True)
class RunConfig:
    registration: Path
    rows_dir: Path
    base: Path
    device: str
    out: Path
    wall_clock_cap_s: float
    seed: int = 0


def run(
    cfg: RunConfig, *, spec_from_checkpoint: Callable[[Path], Any] | None = None
) -> dict[str, Any]:
    """Admit, load once, run every arm in order. Returns the terminal row."""
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    from qd_train.backbone import linear_attention_kernels

    t0 = time.monotonic()
    reg = load_registration(cfg.registration)
    rows = admit_rows(cfg.rows_dir, reg)
    if cfg.device not in ("cuda", "cpu"):
        raise AttributionRefusal(f"--device {cfg.device!r}: cuda (cpu for the tiny test model)")
    drv.check_device_dtype(cfg.device, DTYPE)
    if any((cfg.out / name).exists() for name in ("index.json", "ledger.jsonl")):
        raise AttributionRefusal(f"{cfg.out} already holds a result")
    drv.check_base(cfg.base, reg.base_sha256)
    cfg.out.mkdir(parents=True, exist_ok=True)
    ledger = cfg.out / "ledger.jsonl"
    head = {
        "family": FAMILY,
        "quick": True,
        "quick_reason": "quick (rule 8): diagnostic, no pass bar; cannot promote",
        "label": reg.label,
        "exception": None,
        "registration": {"path": REGISTRATION_REL, "sha256": reg.sha256, "name": REGISTRATION_NAME},
        "rows_jsonl_sha256": reg.rows_sha256,
        "rows": len(rows),
        "device": cfg.device,
        "dtype": DTYPE,
        "seed": cfg.seed,
        "rule": drv.GDN_RULE,
        "code": {
            "tool": TOOL,
            "tool_sha256": drv.file_sha256(Path(__file__)),
            "driver_sha256": drv.file_sha256(Path(drv.__file__)),
            "commit": drv._git_commit(),
        },
    }
    run_id = str(uuid.uuid4())
    tf32_at_start = tf32_state()
    drv.append_row(
        ledger,
        {
            **head,
            "kind": "cuda-attribution-started",
            "status": "started",
            "run_id": run_id,
            "ts_utc": datetime.now(UTC).isoformat(),
            "wall_clock_cap_s": cfg.wall_clock_cap_s,
            "environment": drv.environment(cfg.device),
            "tf32_as_found": tf32_at_start,
        },
    )
    torch.manual_seed(cfg.seed)
    widest = max(len(r.ids) for r in rows)
    loaded = drv.load_base(
        cfg.base, device=cfg.device, dtype=DTYPE, width=widest,
        spec_from_checkpoint=spec_from_checkpoint,
    )
    model = loaded.tower.model
    drv.check_rows_fit_vocab(rows, loaded.tower.vocab_size)
    globals_ = module_functions()
    originals = {g: getattr(mq, g) for g in globals_.values()}
    results: list[dict[str, Any]] = []
    try:
        for arm in ARMS:
            remaining = cfg.wall_clock_cap_s - (time.monotonic() - t0)
            row: dict[str, Any] = {
                **head,
                "kind": "cuda-attribution-arm",
                "arm": arm.id,
                "registered_tf32": arm.tf32,
                "registered_reference": sorted(arm.reference),
                "load_kernels": json.dumps(loaded.kernels, sort_keys=True),
                "run_id": str(uuid.uuid4()),
                "of_run_id": run_id,
            }
            if remaining <= 0:
                row.update(status="not_run", reason="wall-clock cap reached before the arm")
            else:
                try:
                    bind_kernels(mq, originals, arm.reference)
                    bound = linear_attention_kernels(model)
                    row["kernels"] = json.dumps(bound, sort_keys=True)
                    check_binding(bound, arm.reference)
                    row["tf32"] = set_tf32(arm.tf32)
                    a0 = time.monotonic()
                    vecs = drv.forward_rows(
                        model, rows, device=cfg.device, max_batch_tokens=MAX_BATCH_TOKENS,
                        cap_s=remaining, want="vectors",
                    )
                    path = cfg.out / f"vec-{arm.id}.f32"
                    vecs.astype("<f4").tofile(path)
                    row.update(
                        status="completed",
                        vec_sha256=drv.file_sha256(path),
                        hidden=int(vecs.shape[1]),
                        forward_wall_s=time.monotonic() - a0,
                    )
                except (AttributionRefusal, drv.JobLoraRefusal) as exc:
                    capped = "wall-clock cap" in str(exc)
                    row.update(status="not_run" if capped else "failed", reason=str(exc))
            row["ts_utc"] = datetime.now(UTC).isoformat()
            drv.append_row(ledger, row)
            results.append(row)
    finally:
        for g, fn in originals.items():
            setattr(mq, g, fn)
    done = [r for r in results if r["status"] == "completed"]
    index = {
        "format": VECTORS_FORMAT,
        "n": len(rows),
        "hidden": done[0]["hidden"] if done else None,
        "ordinals": [r.i for r in rows],
        "rows_jsonl_sha256": reg.rows_sha256,
        "arms": {r["arm"]: {"status": r["status"], "vec_sha256": r.get("vec_sha256")}
                 for r in results},
    }
    (cfg.out / "index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
    terminal = {
        **head,
        "kind": "cuda-attribution-ended",
        "status": "completed",
        "ends_run_id": run_id,
        "run_id": str(uuid.uuid4()),
        "ts_utc": datetime.now(UTC).isoformat(),
        "wall_s": time.monotonic() - t0,
        "arms": index["arms"],
        "index_sha256": drv.file_sha256(cfg.out / "index.json"),
    }
    drv.append_row(ledger, terminal)
    return terminal


def compare(out: Path, reference_vec: Path) -> dict[str, Any]:
    """Every pair of completed arms, and every completed arm against the reference file."""
    index = drv._loads((Path(out) / "index.json").read_text(encoding="utf-8"), str(out))
    if index.get("format") != VECTORS_FORMAT:
        raise AttributionRefusal(f"{out}: index format is {index.get('format')!r}")
    if index["ordinals"] != list(range(index["n"])):
        raise AttributionRefusal(f"{out}: ordinals are not 0..n-1")
    width = index["hidden"]
    vecs: dict[str, Any] = {}
    for arm in ARMS:
        entry = index["arms"].get(arm.id)
        if entry is None or entry["status"] != "completed":
            continue
        path = Path(out) / f"vec-{arm.id}.f32"
        if drv.file_sha256(path) != entry["vec_sha256"]:
            raise AttributionRefusal(f"{path}: sha256 is not the one the run recorded")
        vecs[arm.id] = drv.read_f32_matrix(path, width)
    ref = drv.read_f32_matrix(reference_vec, width)
    names = list(vecs)
    return {
        "reference": {"path": str(reference_vec), "sha256": drv.file_sha256(reference_vec)},
        "not_completed": {a: e["status"] for a, e in index["arms"].items()
                          if e["status"] != "completed"},
        "pairs": {f"{a} vs {b}": drv.compare_vectors(vecs[a], vecs[b])
                  for i, a in enumerate(names) for b in names[i + 1:]},
        "vs_reference": {a: drv.compare_vectors(v, ref) for a, v in vecs.items()},
    }


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mode", choices=("run", "compare"), required=True)
    p.add_argument("--registration", type=Path)
    p.add_argument("--rows-dir", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wall-clock-cap-s", type=float)
    p.add_argument("--reference-vec", type=Path)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = parse_args(argv)
    if a.mode == "compare":
        if a.reference_vec is None:
            raise AttributionRefusal("compare needs --reference-vec")
        print(json.dumps(compare(a.out, a.reference_vec), indent=2, sort_keys=True))
        return 0
    missing = [n for n in ("registration", "rows_dir", "base", "wall_clock_cap_s")
               if getattr(a, n) is None]
    if missing:
        raise AttributionRefusal(f"missing required argument(s): {missing}")
    row = run(RunConfig(a.registration, a.rows_dir, a.base, a.device, a.out, a.wall_clock_cap_s))
    print(json.dumps(row, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
