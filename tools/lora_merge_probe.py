"""The lora-merge probe (campaign/lora-merge-probe-2026-11-29-preregistered.json): does folding a
quick2 adapter into bf16 weights change the letter decisions the unmerged adapter makes?

Two arms on torch MPS bf16, one model loaded at a time:

* U: the base, `qd_train.lora.attach_lora(seed)`, the pinned adapter -- the quick2 scorer's path.
* M: the qd-merge-lora snapshot, no adapter.

Both forward the same rows through the scorer's own `score_rows` (the driver's batching,
last-position state and letter readout), so the only difference is where the update lives. On val,
arm U must reproduce the pinned quick2 val forward byte for byte before arm M is loaded: otherwise
this harness is not the scorer's and the probe stops. Labels are never read (gate rows carry one;
it is dropped at parse). Neither `tools/job_lora_run.py` nor `tools/job_lora_score.py` is
edited: both are pinned by sha256 in quick2's rows.

Every pin comes from the registration; there is no flag for an adapter, a bound, a device or a
dtype. Run (Mac, under the lock)::

    bash tools/mac_heavy.sh lora-merge-probe /Users/bharath/.venvs/ml/bin/python \
        tools/lora_merge_probe.py --base <snapshot> --code-commit <sha>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

REPO: Final[Path] = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

PROBE_REGISTRATION: Final[Path] = REPO / "campaign/lora-merge-probe-2026-11-29-preregistered.json"
PROBE_NAME: Final[str] = "lora-merge-probe-2026-11-29"
QUICK2_REGISTRATION: Final[Path] = REPO / "campaign/job-model-lora-quick2-preregistered.json"
LEDGER: Final[Path] = REPO / "ledger/lora-merge-probe-2026-11-29.jsonl"
FAMILY: Final[str] = "lora-merge-probe"
DEVICE: Final[str] = "mps"
DTYPE: Final[str] = "bf16"
SEED: Final[int] = 0
GATE_ROWS_FORMAT: Final[str] = "qd-j5-colab-rows.v1"
GATE_ROW_KEYS: Final[frozenset[str]] = frozenset(
    {"i", "k", "label", "letters", "slot", "source", "ids"}
)
VAL_OUT: Final[str] = "build/job-model-2026-11-09/heldout/lora-merge-probe-2026-11-29/val"
GATE_OUT: Final[str] = "build/job-model-2026-11-09/lora-merge-probe-2026-11-29/gate"
#: The pinned quick2 val forward of seed 0, epoch 3 (the frozen row's val_forwards).
PINNED_VAL: Final[str] = (
    "build/job-model-2026-11-09/heldout/quick2/val/logits/seed0-epoch3/logits.f32"
)
#: The bound, as a fraction in thousandths: flips <= floor(5 n / 1000) (agreement >= 0.995).
BOUND_PER_MILLE: Final[int] = 5


class ProbeRefusal(Exception):
    """The probe stops; nothing is reported as a verdict."""


# --- pure pieces (tested without torch) -----------------------------------------------------------


def flip_bound(n: int) -> int:
    """floor(0.005 n), in integers so no float rounding moves the bound."""
    if n < 0:
        raise ProbeRefusal(f"a slot of {n} rows")
    return (BOUND_PER_MILLE * n) // 1000


def argmax_first_k(logits: Any, ks: Sequence[int]) -> list[int]:
    """Per row, the argmax over the first k entries; ties go to the lower index."""
    out = []
    for row, k in zip(logits, ks, strict=True):
        vals = [float(v) for v in row[:k]]
        if len(vals) != k or k < 2:
            raise ProbeRefusal(f"a row with k={k} has {len(vals)} logits")
        best = 0
        for j in range(1, k):
            if vals[j] > vals[best]:
                best = j
        out.append(best)
    return out


def _log_softmax(vals: Sequence[float]) -> list[float]:
    import math

    top = max(vals)
    z = math.log(sum(math.exp(v - top) for v in vals)) + top
    return [v - z for v in vals]


def slot_reports(
    u: Any, m: Any, ks: Sequence[int], slots: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Per slot: n, flips between U's and M's argmax, the bound, whether it holds, and the max and
    mean |log_softmax(U) - log_softmax(M)| over each row's first k letters."""
    import math

    if not (len(u) == len(m) == len(ks) == len(slots)):
        raise ProbeRefusal("the two arms and the index disagree on the row count")
    au, am = argmax_first_k(u, ks), argmax_first_k(m, ks)
    acc: dict[str, dict[str, Any]] = {}
    for j, slot in enumerate(slots):
        k = ks[j]
        for arm, row in (("U", u[j]), ("M", m[j])):
            if not all(math.isfinite(float(v)) for v in row[:k]):
                raise ProbeRefusal(f"row {j}: arm {arm} has a non-finite letter logit")
        lu = _log_softmax([float(v) for v in u[j][:k]])
        lm = _log_softmax([float(v) for v in m[j][:k]])
        d = [abs(a - b) for a, b in zip(lu, lm, strict=True)]
        s = acc.setdefault(slot, {"n": 0, "flips": 0, "max_abs_dlogp": 0.0, "_sum": 0.0, "_cnt": 0})
        s["n"] += 1
        s["flips"] += int(au[j] != am[j])
        s["max_abs_dlogp"] = max(s["max_abs_dlogp"], max(d))
        s["_sum"] += sum(d)
        s["_cnt"] += len(d)
    out = {}
    for slot in sorted(acc):
        s = acc[slot]
        bound = flip_bound(s["n"])
        out[slot] = {
            "n": s["n"],
            "flips": s["flips"],
            "bound": bound,
            "within": s["flips"] <= bound,
            "max_abs_dlogp": s["max_abs_dlogp"],
            "mean_abs_dlogp": s["_sum"] / s["_cnt"],
        }
    return out


def verdict(
    per_set: Mapping[str, Mapping[str, Mapping[str, Any]]], expect_sets: Sequence[str]
) -> str:
    """'pass' only when every expected set is present and every slot in it holds its bound."""
    if sorted(per_set) != sorted(expect_sets):
        raise ProbeRefusal(f"sets {sorted(per_set)} are not the registered {sorted(expect_sets)}")
    ok = all(r["within"] for slots in per_set.values() for r in slots.values())
    return "pass" if ok else "fail"


def check_expected_counts(slots: Sequence[str], expected: Mapping[str, int], where: str) -> None:
    got: dict[str, int] = {}
    for s in slots:
        got[s] = got.get(s, 0) + 1
    if got != dict(expected):
        raise ProbeRefusal(f"{where}: rows by slot {got} are not the registered {dict(expected)}")


# --- I/O --------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_probe_registration(path: Path = PROBE_REGISTRATION) -> tuple[dict[str, Any], str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("name") != PROBE_NAME or data.get("format") != "lappi-probe-preregistration.v1":
        raise ProbeRefusal(f"{path}: not the {PROBE_NAME} registration")
    return data, sha256_file(path)


def admit_gate_rows(rows_dir: Path, reg: Mapping[str, Any]) -> list[Any]:
    """The quick2 synthetic gate rows as label-free eval rows: manifest format, the registered
    sha256, the registered counts; each row's label and source are dropped at parse."""
    import job_lora_score as js

    rows_dir = Path(rows_dir)
    manifest = json.loads((rows_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != GATE_ROWS_FORMAT or manifest.get("synthetic") is not True:
        raise ProbeRefusal(f"{rows_dir}: not synthetic {GATE_ROWS_FORMAT} rows")
    path = rows_dir / "rows.jsonl"
    if sha256_file(path) != reg["sets"]["gate"]["rows_sha256"]:
        raise ProbeRefusal(f"{path} is not the registered gate rows file")
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        obj = json.loads(line)
        if set(obj) != GATE_ROW_KEYS or obj.get("source") != "synthetic":
            raise ProbeRefusal(
                f"gate rows.jsonl:{n + 1}: keys {sorted(obj)} / source {obj.get('source')!r}"
            )
        eval_obj = {k: obj[k] for k in js.EVAL_ROW_KEYS}
        rows.append(js.parse_eval_row(eval_obj, n, f"gate rows.jsonl:{n + 1}"))
    check_expected_counts([r.slot for r in rows], reg["sets"]["gate"]["n_by_slot"], "gate")
    return rows


def append_ledger(row: Mapping[str, Any], ledger: Path = LEDGER) -> None:
    """One chained line through the ledger's own writer (``Ledger.append_flat``): under its lock,
    O_APPEND, fsync, never read-modify-write, with ``prev_row_hash`` set so the file verifies as
    a chain. The probe, the kernel-parity probe and the serve gate all write through here."""
    from qd_train.ledger import Ledger

    Ledger(ledger).append_flat(row)


def write_logits(out: Path, name: str, logits: Any, index: Mapping[str, Any]) -> str:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.logits.f32"
    if path.exists():
        raise ProbeRefusal(f"{path} exists: one run per set (no_rerun)")
    logits.astype("<f4").tofile(path)
    (out / f"{name}.index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
    return sha256_file(path)


def logits_index(probe: str, name: str, rows: Sequence[Any], arm: str, kmax: int) -> dict[str, Any]:
    """The index written beside an arm's logits: which rows, in which order, with which k."""
    return {
        "format": "qd-lora-merge-probe-logits.v1",
        "probe": probe,
        "set": name,
        "arm": arm,
        "n": len(rows),
        "kmax": kmax,
        "k": [r.k for r in rows],
        "slots": [r.slot for r in rows],
        "ordinals": [r.i for r in rows],
        "device": DEVICE,
        "dtype": DTYPE,
    }


def torch_logits(
    snapshot: Path,
    sets: Mapping[str, Sequence[Any]],
    *,
    adapter: tuple[Path, str, int] | None,
    budget: int,
    widest: int,
    cap: float,
    t_start: float,
    clock: Any = time.monotonic,
) -> dict[str, tuple[Any, float]]:
    """One model on MPS bf16 through the scorer's own load and score_rows: the base with the
    adapter attached (adapter = (file, sha256, seed), the scorer's attach_lora seed) or a snapshot
    alone. Returns per set (logits, wall seconds); frees the model before returning."""
    import job_lora_run as drv
    import job_lora_score as js
    import torch

    from qd_train import lora

    loaded = drv.load_base(snapshot, device=DEVICE, dtype=DTYPE, width=widest)
    model = loaded.tower.model
    for rows in sets.values():
        drv.check_rows_fit_vocab(rows, loaded.tower.vocab_size)
    if adapter is not None:
        path, sha, seed = adapter
        torch.manual_seed(seed)
        lora.attach_lora(model, seed=seed)
        drv.load_adapter(model, path, sha)
    out = {}
    for name, rows in sets.items():
        left = cap - (clock() - t_start)
        if left <= 0:
            raise ProbeRefusal("the registered wall-clock cap was reached")
        t0 = clock()
        logits = js.score_rows(model, rows, device=DEVICE, max_batch_tokens=budget, cap_s=left)
        out[name] = (logits, clock() - t0)
    del model, loaded
    torch.mps.empty_cache()
    return out


# --- the run -----------------------------------------------------------------------------------


def run(
    base: Path, code_commit: str, data_root: Path = REPO, clock: Any = time.monotonic
) -> dict[str, Any]:
    """data_root holds the gitignored build/ tree (rows, adapter, merged snapshot, outputs); the
    registrations, the ledger and the code are this checkout's."""
    import job_lora_run as drv
    import job_lora_score as js

    from qd_train import lora

    reg, reg_sha = load_probe_registration()
    js.check_scoring_environment()
    drv.check_device_dtype(DEVICE, DTYPE)
    q2 = drv.load_registration(QUICK2_REGISTRATION)
    budget = q2.batch_tokens
    t_start = clock()
    cap = float(reg["wall_clock_cap_s"])

    # Rows: val through the scorer's own admission, gate through the parser above.
    val_adm = js.admit_eval_rows(data_root / reg["sets"]["val"]["rows_dir"], q2)
    if val_adm.manifest_sha256 != reg["sets"]["val"]["manifest_sha256"]:
        raise ProbeRefusal("the val rows manifest is not the registered one")
    val_rows = list(val_adm.rows)
    check_expected_counts([r.slot for r in val_rows], reg["sets"]["val"]["n_by_slot"], "val")
    gate_rows = admit_gate_rows(data_root / reg["sets"]["gate"]["rows_dir"], reg)
    sets = {"val": val_rows, "gate": gate_rows}
    js.require_held_out_path(data_root / VAL_OUT)

    # Pins.
    drv.check_base(base, reg["base"]["safetensors_sha256"])
    merged_dir = data_root / reg["merged"]["dir"]
    lm_path = merged_dir / "lora-merge.json"
    if sha256_file(lm_path) != reg["merged"]["lora_merge_json_sha256"]:
        raise ProbeRefusal(f"{lm_path} is not the registered merge record")
    lm = json.loads(lm_path.read_text(encoding="utf-8"))
    if lm["adapter"]["sha256"] != reg["adapter"]["sha256"]:
        raise ProbeRefusal("the merge record names another adapter")
    if lm["base"]["safetensors_sha256"] != reg["base"]["safetensors_sha256"]:
        raise ProbeRefusal("the merge record names another base")
    if lm["output"]["model_sha256"] != reg["merged"]["model_sha256"]:
        raise ProbeRefusal("the merge record names another merged model")
    stored = lora.stored_dtypes(merged_dir)
    if stored.safetensors_sha256 != reg["merged"]["model_sha256"]:
        raise ProbeRefusal(
            f"the merged snapshot's safetensors sha256 is {stored.safetensors_sha256}"
        )
    adapter = data_root / reg["adapter"]["file"]
    widest = max(len(r.ids) for rows in sets.values() for r in rows)
    if widest > budget:
        raise ProbeRefusal(f"a {widest}-token row exceeds the {budget}-token batch")

    adapter_pin = (adapter, reg["adapter"]["sha256"], SEED)

    def forward(snapshot: Path, attach: bool) -> dict[str, tuple[Any, float]]:
        return torch_logits(
            snapshot,
            sets,
            adapter=adapter_pin if attach else None,
            budget=budget,
            widest=widest,
            cap=cap,
            t_start=t_start,
            clock=clock,
        )

    def index(name: str, rows: Sequence[Any], arm: str, kmax: int) -> dict[str, Any]:
        return logits_index(PROBE_NAME, name, rows, arm, kmax)

    outs = {"val": data_root / VAL_OUT, "gate": data_root / GATE_OUT}
    u = forward(base, attach=True)
    shas: dict[str, dict[str, str]] = {n: {} for n in sets}
    for name, (logits, _) in u.items():
        shas[name]["U"] = write_logits(
            outs[name], "U", logits, index(name, sets[name], "U", logits.shape[1])
        )
    pinned = data_root / PINNED_VAL
    want = reg["sets"]["val"]["harness_check"].split("sha256 ")[1].split(",")[0]
    harness = {
        "pinned": PINNED_VAL,
        "pinned_sha256": sha256_file(pinned),
        "registered_sha256": want,
        "U_val_sha256": shas["val"]["U"],
    }
    harness["holds"] = harness["pinned_sha256"] == want and shas["val"]["U"] == want
    common = {
        "family": FAMILY,
        "quick": True,
        "label": reg["label_on_every_row"],
        "registration": {
            "path": str(PROBE_REGISTRATION.relative_to(REPO)),
            "sha256": reg_sha,
            "name": PROBE_NAME,
        },
        "code_commit": code_commit,
        "probe_sha256": sha256_file(Path(__file__)),
        "scorer_sha256": sha256_file(Path(js.__file__)),
        "driver_sha256": sha256_file(Path(drv.__file__)),
        "adapter_sha256": reg["adapter"]["sha256"],
        "merged_model_sha256": reg["merged"]["model_sha256"],
    }
    if not harness["holds"]:
        row = {
            **common,
            "kind": "lora-merge-probe-stopped",
            "reason": (
                "harness check failed: arm U's val logits are not the pinned quick2 val forward"
            ),
            "harness_check": harness,
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        append_ledger(row)
        raise ProbeRefusal(row["reason"])

    m = forward(merged_dir, attach=False)
    per_set = {}
    for name, (logits, wall) in m.items():
        shas[name]["M"] = write_logits(
            outs[name], "M", logits, index(name, sets[name], "M", logits.shape[1])
        )
        ul = u[name][0]
        ks = [r.k for r in sets[name]]
        per_set[name] = slot_reports(ul, logits, ks, [r.slot for r in sets[name]])
        append_ledger(
            {
                **common,
                "kind": "lora-merge-probe-set",
                "set": name,
                "n": len(sets[name]),
                "logits_sha256": shas[name],
                "wall_s": {"U": u[name][1], "M": wall},
                "per_slot": per_set[name],
                "harness_check": harness if name == "val" else None,
                "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
    v = verdict(per_set, list(reg["sets"]))
    final = {
        **common,
        "kind": "lora-merge-probe-verdict",
        "verdict": v,
        "per_set": per_set,
        "harness_check": harness,
        "meaning": reg["meaning"][v],
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    append_ledger(final)
    return final


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="lora-merge probe (torch MPS bf16, registration-driven)"
    )
    p.add_argument("--base", type=Path, required=True, help="the base snapshot directory")
    p.add_argument("--code-commit", required=True, help="the commit this probe runs at")
    p.add_argument(
        "--data-root",
        type=Path,
        default=REPO,
        help="the checkout whose gitignored build/ holds the rows, adapter and merged snapshot",
    )
    a = p.parse_args(argv)
    try:
        out = run(a.base, a.code_commit, a.data_root.resolve())
    except ProbeRefusal as exc:
        print(f"lora-merge-probe: stopped: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps({"verdict": out["verdict"], "per_set": out["per_set"]}, indent=2, sort_keys=True)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
