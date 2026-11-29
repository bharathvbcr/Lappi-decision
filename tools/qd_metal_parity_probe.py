"""The qd-metal kernel-parity probe (campaign/qd-metal-kernel-parity-2026-11-29-preregistered.json):
on the same weights (the bf16-merged snapshot) and the same token ids, how far are qd-metal's served
letter decisions from the torch MPS bf16 scorer's, against the merge's own perturbation?

Arms (Fable's ruling, AUDIT/job-model-2026-11-09/qd-metal-letter-logits-2026-11-29/
fable-ruling-2026-11-29-parity-bounds.md):

* T and U: torch arms M and U of lora-merge-probe-2026-11-29, read from disk by pinned sha256, never
  rerun.
* Q: `qd-metal-letter-logits` on the merged snapshot, served readout; Qb: the same forward read out
  as torch does (descriptive).

C1 (Q vs T) is bounded on gate only, per slot flips <= floor(0.005 n); val is reported. The gap rule
reads the gate's row-weighted pooled mean |dlogp| of Q vs T against the registered constant. C2
(Q vs U) and the Qb comparisons are descriptive: no C2 number changes the merge verdict. Stops are
structural only (a pin, the row layout, a non-finite logit, a refusal, a death); a result past the
bound is a fail at any size.

This tool drives the binary (sha256-pinned) once per set, then compares; every pin is the
registration's. Run (Mac, under the lock)::

    bash tools/mac_heavy.sh qdm-kernel-parity /Users/bharath/.venvs/ml/bin/python \
        tools/qd_metal_parity_probe.py --bin <qd-metal-letter-logits> --code-commit <sha> \
        --data-root <checkout holding build/>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

REPO: Final[Path] = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lora_merge_probe as lmp  # noqa: E402

REGISTRATION: Final[Path] = REPO / "campaign/qd-metal-kernel-parity-2026-11-29-preregistered.json"
NAME: Final[str] = "qd-metal-kernel-parity-2026-11-29"
LEDGER: Final[Path] = REPO / "ledger/qd-metal-kernel-parity-2026-11-29.jsonl"
FAMILY: Final[str] = "qd-metal-kernel-parity"
SETS: Final[tuple[str, ...]] = ("val", "gate")
#: The bounded set (Fable's ruling 1): val is reported, unbounded.
BOUNDED_SET: Final[str] = "gate"
OUTCOMES: Final[tuple[str, ...]] = ("gap_below", "gap_at_or_above", "c1_fail")

ProbeRefusal = lmp.ProbeRefusal


# --- pure pieces (tested without a GPU) -------------------------------------------------------


def read_arm(
    directory: Path, arm: str, want_sha256: str
) -> tuple[list[list[float]], dict[str, Any]]:
    """An arm's [n, kmax] little-endian f32 letter logits and its index, refused unless the logits
    file hashes to its pin and its size is n x kmax."""
    import struct

    path = Path(directory) / f"{arm}.logits.f32"
    got = lmp.sha256_file(path)
    if got != want_sha256:
        raise ProbeRefusal(f"{path}: sha256 {got}, not the pinned {want_sha256}")
    index = json.loads((Path(directory) / f"{arm}.index.json").read_text(encoding="utf-8"))
    n, kmax = index.get("n"), index.get("kmax")
    if not isinstance(n, int) or not isinstance(kmax, int) or n < 1 or kmax < 2:
        raise ProbeRefusal(f"{path}: the index gives n={n!r}, kmax={kmax!r}")
    raw = path.read_bytes()
    if len(raw) != 4 * n * kmax:
        raise ProbeRefusal(f"{path}: {len(raw)} bytes for {n} x {kmax} f32")
    flat = struct.unpack(f"<{n * kmax}f", raw)
    return [list(flat[j * kmax : (j + 1) * kmax]) for j in range(n)], index


def check_same_layout(a: Mapping[str, Any], b: Mapping[str, Any], where: str) -> None:
    """Two arms' indexes name the same rows: count, k, slots and ordinals."""
    for key in ("n", "k", "slots", "ordinals"):
        if a.get(key) != b.get(key):
            raise ProbeRefusal(f"{where}: the arms' indexes differ on {key!r}")


def unbounded(per_slot: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """A per-slot report with no bound: flips and |dlogp| only."""
    return {s: {**r, "bound": None, "within": None} for s, r in per_slot.items()}


def pooled_mean(per_slot: Mapping[str, Mapping[str, Any]]) -> float:
    """The registered pooling: sum over slots of mean_abs_dlogp x n, over the summed n."""
    n = sum(int(r["n"]) for r in per_slot.values())
    if n < 1:
        raise ProbeRefusal("no rows to pool")
    return sum(float(r["mean_abs_dlogp"]) * int(r["n"]) for r in per_slot.values()) / n


def outcome(c1_gate: Mapping[str, Mapping[str, Any]], pooled: float, constant: float) -> str:
    """Fable's ruling 2: C1 fails when any gate slot is past its bound; otherwise the gap is
    compared with the merge's pinned perturbation constant."""
    if not c1_gate:
        raise ProbeRefusal("no gate slots")
    if not all(r["within"] for r in c1_gate.values()):
        return "c1_fail"
    return "gap_at_or_above" if pooled >= constant else "gap_below"


# --- the run ----------------------------------------------------------------------------------


def load_registration(path: Path = REGISTRATION) -> tuple[dict[str, Any], str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("name") != NAME or data.get("format") != "lappi-probe-preregistration.v1":
        raise ProbeRefusal(f"{path}: not the {NAME} registration")
    if set(data.get("meaning", {})) != set(OUTCOMES):
        raise ProbeRefusal(f"{path}: meaning must name exactly {OUTCOMES}")
    return data, lmp.sha256_file(path)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run(binary: Path, code_commit: str, data_root: Path) -> dict[str, Any]:
    reg, reg_sha = load_registration()
    pins = reg["pins"]
    if lmp.sha256_file(binary) != pins["binary_sha256"]:
        raise ProbeRefusal(f"{binary} is not the registered qd-metal-letter-logits build")
    # Every on-disk input is checked before the GPU opens.
    for name in SETS:
        s = reg["sets"][name]
        rows_dir = data_root / s["rows_dir"]
        if lmp.sha256_file(rows_dir / "manifest.json") != s["manifest_sha256"]:
            raise ProbeRefusal(f"{rows_dir}/manifest.json is not the registered manifest")
        if lmp.sha256_file(rows_dir / "rows.jsonl") != s["rows_sha256"]:
            raise ProbeRefusal(f"{rows_dir}/rows.jsonl is not the registered rows file")
        for arm in ("T", "U"):
            got = lmp.sha256_file(data_root / s[f"{arm}_logits"])
            if got != s[f"{arm}_sha256"]:
                raise ProbeRefusal(f"{name} arm {arm}: sha256 {got}, not the pinned one")
    common = {
        "family": FAMILY,
        "quick": True,
        "label": reg["label_on_every_row"],
        "registration": {
            "path": str(REGISTRATION.relative_to(REPO)),
            "sha256": reg_sha,
            "name": NAME,
        },
        "code_commit": code_commit,
        "probe_sha256": lmp.sha256_file(Path(__file__)),
        "binary_sha256": pins["binary_sha256"],
        "model_sha256": reg["weights"]["model_sha256"],
    }
    cap = float(reg["wall_clock_cap_s"])
    t_start = time.monotonic()
    per_set: dict[str, dict[str, Any]] = {}
    for name in SETS:
        s = reg["sets"][name]
        out = data_root / s["out"]
        left = cap - (time.monotonic() - t_start)
        if left <= 1:
            raise ProbeRefusal("the registered wall-clock cap was reached")
        argv = [
            str(binary),
            "--snapshot",
            str(data_root / reg["weights"]["snapshot"]),
            "--model-sha256",
            reg["weights"]["model_sha256"],
            "--rows",
            str(data_root / s["rows_dir"] / "rows.jsonl"),
            "--rows-sha256",
            s["rows_sha256"],
            "--set",
            name,
            "--arm",
            "Q",
            "--out",
            str(out),
            "--probe",
            NAME,
            "--wall-clock-cap-s",
            str(int(left)),
        ]
        t0 = time.monotonic()
        done = subprocess.run(argv, capture_output=True, text=True, timeout=left + 60, check=False)
        wall = time.monotonic() - t0
        if done.returncode != 0:
            row = {
                **common,
                "kind": "qd-metal-kernel-parity-stopped",
                "set": name,
                "reason": f"qd-metal-letter-logits exited {done.returncode}",
                "stderr_tail": done.stderr[-2000:],
                "ts_utc": now(),
            }
            lmp.append_ledger(row, LEDGER)
            raise ProbeRefusal(row["reason"] + ": " + done.stderr[-500:])
        summary = json.loads(done.stdout.strip().splitlines()[-1])
        q, qi = read_arm(out, "Q", summary["arms"]["Q"])
        qb, qbi = read_arm(out, "Q-bf16state", summary["arms"]["Q-bf16state"])
        t, ti = read_arm(data_root / s["T_logits"].rsplit("/", 1)[0], "M", s["T_sha256"])
        u, ui = read_arm(data_root / s["U_logits"].rsplit("/", 1)[0], "U", s["U_sha256"])
        for other, idx in (("Qb", qbi), ("T", ti), ("U", ui)):
            check_same_layout(qi, idx, f"{name} Q vs {other}")
        ks, slots = qi["k"], qi["slots"]
        lmp.check_expected_counts(slots, s["n_by_slot"], name)
        c1 = lmp.slot_reports(q, t, ks, slots)
        report = {
            "C1_Q_vs_T": c1 if name == BOUNDED_SET else unbounded(c1),
            "C2_Q_vs_U": unbounded(lmp.slot_reports(q, u, ks, slots)),
            "Qb_vs_T": unbounded(lmp.slot_reports(qb, t, ks, slots)),
            "Qb_vs_Q": unbounded(lmp.slot_reports(qb, q, ks, slots)),
        }
        per_set[name] = report
        lmp.append_ledger(
            {
                **common,
                "kind": "qd-metal-kernel-parity-set",
                "set": name,
                "n": qi["n"],
                "logits_sha256": {
                    "Q": summary["arms"]["Q"],
                    "Qb": summary["arms"]["Q-bf16state"],
                    "T": s["T_sha256"],
                    "U": s["U_sha256"],
                },
                "wall_s": wall,
                "load_s": summary["load_s"],
                "forward_s": summary["forward_s"],
                **report,
                "ts_utc": now(),
            },
            LEDGER,
        )
    gate_c1 = per_set[BOUNDED_SET]["C1_Q_vs_T"]
    pooled = pooled_mean(gate_c1)
    constant = float(reg["gap_rule"]["constant"])
    result = outcome(gate_c1, pooled, constant)
    final = {
        **common,
        "kind": "qd-metal-kernel-parity-verdict",
        "outcome": result,
        "gate_pooled_mean_abs_dlogp_Q_vs_T": pooled,
        "constant": constant,
        "meaning": reg["meaning"][result],
        "per_set": per_set,
        "ts_utc": now(),
    }
    lmp.append_ledger(final, LEDGER)
    return final


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="qd-metal kernel-parity probe (registration-driven)")
    p.add_argument("--bin", type=Path, required=True, help="the qd-metal-letter-logits binary")
    p.add_argument("--code-commit", required=True, help="the commit this probe runs at")
    p.add_argument("--data-root", type=Path, default=REPO, help="the checkout holding build/")
    a = p.parse_args(argv)
    try:
        out = run(a.bin.resolve(), a.code_commit, a.data_root.resolve())
    except ProbeRefusal as exc:
        print(f"qd-metal-kernel-parity: stopped: {exc}", file=sys.stderr)
        return 2
    keys = ("outcome", "gate_pooled_mean_abs_dlogp_Q_vs_T", "constant", "per_set")
    print(json.dumps({k: out[k] for k in keys}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
