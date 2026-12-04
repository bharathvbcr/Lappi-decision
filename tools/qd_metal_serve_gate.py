"""The qd-metal serve gate (campaign/qd-metal-serve-gate-2026-11-29-preregistered.json): for one
LoRA adapter, does its bf16-merged snapshot (qd-merge-lora) served by qd-metal give the letter
decisions the torch MPS bf16 scorer gives with the unmerged adapter?

The owner chose this form ("A, register the merged form", 2026-11-29); Fable ruled its bounds and
required it to be exercised now on adapters never merged or run on qd-metal
(AUDIT/job-model-2026-11-09/qd-metal-serve-gate-2026-11-29/fable-ruling-2026-11-29-serve-gate.md).
Per registered adapter, one model at a time:

1. qd-merge-lora (sha256-pinned) folds the adapter into the base; the merge record must name the
   registered adapter, base and alpha. An existing merged directory is refused.
2. U: the scorer's path (base + attach_lora(seed) + adapter, score_rows), val and gate. U's val
   logits must equal the arm's frozen quick2 val forward byte for byte, or the gate stops.
3. T (descriptive, val only): torch on the merged snapshot, to say whether a val flip is the
   merge's or the kernels'.
4. Q: qd-metal-letter-logits (sha256-pinned) on the merged snapshot, val and gate.

Q vs U is bounded on gate per slot (flips <= floor(0.005 n)); val is reported. Stops are structural
only (a pin, the harness check, the row layout, a non-finite logit, a refusal, a death). Labels are
never read. Run (Mac, under the lock)::

    bash tools/mac_heavy.sh qdm-serve-gate /Users/bharath/.venvs/ml/bin/python \
        tools/qd_metal_serve_gate.py --merge-bin <qd-merge-lora> --letters-bin \
        <qd-metal-letter-logits> --base <snapshot> --code-commit <sha> --data-root <checkout>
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
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lora_merge_probe as lmp  # noqa: E402
import qd_metal_parity_probe as kp  # noqa: E402

REGISTRATION: Final[Path] = REPO / "campaign/qd-metal-serve-gate-2026-11-29-preregistered.json"
NAME: Final[str] = "qd-metal-serve-gate-2026-11-29"
LEDGER: Final[Path] = REPO / "ledger/qd-metal-serve-gate-2026-11-29.jsonl"
FAMILY: Final[str] = "qd-metal-serve-gate"
SETS: Final[tuple[str, ...]] = ("val", "gate")
#: The bounded set (Fable's ruling 1): val is reported, unbounded.
BOUNDED_SET: Final[str] = "gate"
VERDICTS: Final[tuple[str, ...]] = ("pass", "fail")
MERGE_FORMAT: Final[str] = "qd-lora-merge.v1"

ProbeRefusal = lmp.ProbeRefusal


# --- pure pieces (tested without a GPU) -------------------------------------------------------


def compare(
    name: str,
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    ks: Sequence[int],
    slots: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Per slot flips and |dlogp| of a vs b; bounded only on the bounded set."""
    per_slot = lmp.slot_reports(a, b, ks, slots)
    return per_slot if name == BOUNDED_SET else kp.unbounded(per_slot)


def adapter_verdict(gate_q_vs_u: Mapping[str, Mapping[str, Any]]) -> str:
    """'pass' only when every gate slot of Q vs U holds its bound."""
    if not gate_q_vs_u:
        raise ProbeRefusal("no gate slots")
    return "pass" if all(r["within"] for r in gate_q_vs_u.values()) else "fail"


def overall_verdict(per_adapter: Mapping[str, str], registered: Sequence[str]) -> str:
    """'pass' only when every registered adapter has a verdict and each is 'pass'."""
    if sorted(per_adapter) != sorted(registered):
        raise ProbeRefusal(
            f"adapters {sorted(per_adapter)} are not the registered {sorted(registered)}"
        )
    return "pass" if all(v == "pass" for v in per_adapter.values()) else "fail"


def check_merge_record(
    record: Mapping[str, Any], adapter_sha: str, base_sha: str, alpha: int
) -> str:
    """The merge record must name the registered adapter, base and alpha; returns the merged
    model's sha256 as the record states it."""
    if record.get("format") != MERGE_FORMAT:
        raise ProbeRefusal(f"the merge record's format is {record.get('format')!r}")
    if record.get("adapter", {}).get("sha256") != adapter_sha:
        raise ProbeRefusal("the merge record names another adapter")
    if record.get("base", {}).get("safetensors_sha256") != base_sha:
        raise ProbeRefusal("the merge record names another base")
    if record.get("alpha") != alpha:
        raise ProbeRefusal(f"the merge record's alpha is {record.get('alpha')!r}, not {alpha}")
    return str(record["output"]["model_sha256"])


def check_fresh_dir(path: Path) -> None:
    """One merge per adapter under this registration: an existing output directory is refused."""
    if Path(path).exists():
        raise ProbeRefusal(f"{path} exists: one merge per adapter (no_rerun)")


def load_registration(path: Path = REGISTRATION) -> tuple[dict[str, Any], str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("name") != NAME or data.get("format") != "lappi-probe-preregistration.v1":
        raise ProbeRefusal(f"{path}: not the {NAME} registration")
    if set(data.get("meaning", {})) != set(VERDICTS):
        raise ProbeRefusal(f"{path}: meaning must name exactly {VERDICTS}")
    if not data.get("adapters"):
        raise ProbeRefusal(f"{path}: no adapters")
    return data, lmp.sha256_file(Path(path))


# --- the run ----------------------------------------------------------------------------------


def _letters(
    binary: Path,
    snapshot: Path,
    model_sha: str,
    rows: Path,
    rows_sha: str,
    name: str,
    out: Path,
    left: float,
) -> dict[str, Any]:
    argv = [
        str(binary),
        "--snapshot",
        str(snapshot),
        "--model-sha256",
        model_sha,
        "--rows",
        str(rows),
        "--rows-sha256",
        rows_sha,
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
    done = subprocess.run(argv, capture_output=True, text=True, timeout=left + 60, check=False)
    if done.returncode != 0:
        raise ProbeRefusal(
            f"qd-metal-letter-logits exited {done.returncode}: {done.stderr[-1500:]}"
        )
    return json.loads(done.stdout.strip().splitlines()[-1])


def run(
    merge_bin: Path, letters_bin: Path, base: Path, code_commit: str, data_root: Path
) -> dict[str, Any]:
    import job_lora_run as drv
    import job_lora_score as js

    from qd_train import lora

    reg, reg_sha = load_registration()
    pins = reg["pins"]
    if lmp.sha256_file(merge_bin) != pins["merge_binary_sha256"]:
        raise ProbeRefusal(f"{merge_bin} is not the registered qd-merge-lora build")
    if lmp.sha256_file(letters_bin) != pins["letters_binary_sha256"]:
        raise ProbeRefusal(f"{letters_bin} is not the registered qd-metal-letter-logits build")
    js.check_scoring_environment()
    drv.check_device_dtype(lmp.DEVICE, lmp.DTYPE)
    q2 = drv.load_registration(lmp.QUICK2_REGISTRATION)
    budget = q2.batch_tokens
    drv.check_base(base, reg["base"]["safetensors_sha256"])

    # Rows: val through the scorer's own admission, gate through the merge probe's parser.
    sv, sgate = reg["sets"]["val"], reg["sets"]["gate"]
    for s in (sv, sgate):
        rd = data_root / s["rows_dir"]
        if lmp.sha256_file(rd / "manifest.json") != s["manifest_sha256"]:
            raise ProbeRefusal(f"{rd}/manifest.json is not the registered manifest")
        if lmp.sha256_file(rd / "rows.jsonl") != s["rows_sha256"]:
            raise ProbeRefusal(f"{rd}/rows.jsonl is not the registered rows file")
    val_adm = js.admit_eval_rows(data_root / sv["rows_dir"], q2)
    val_rows = list(val_adm.rows)
    lmp.check_expected_counts([r.slot for r in val_rows], sv["n_by_slot"], "val")
    gate_rows = lmp.admit_gate_rows(data_root / sgate["rows_dir"], reg)
    sets = {"val": val_rows, "gate": gate_rows}
    widest = max(len(r.ids) for rows in sets.values() for r in rows)
    if widest > budget:
        raise ProbeRefusal(f"a {widest}-token row exceeds the {budget}-token batch")

    # Every adapter and its pinned val forward, before anything runs.
    adapters = reg["adapters"]
    for key, a in adapters.items():
        if lmp.sha256_file(data_root / a["file"]) != a["sha256"]:
            raise ProbeRefusal(f"{key}: the adapter file is not the registered one")
        if lmp.sha256_file(data_root / a["pinned_val_logits"]) != a["pinned_val_sha256"]:
            raise ProbeRefusal(f"{key}: the pinned val forward is not the registered one")
        check_fresh_dir(data_root / a["merged_dir"])
        js.require_held_out_path(data_root / a["out"]["val"])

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
        "gate_sha256": lmp.sha256_file(Path(__file__)),
        "merge_probe_sha256": lmp.sha256_file(Path(lmp.__file__)),
        "scorer_sha256": lmp.sha256_file(Path(js.__file__)),
        "driver_sha256": lmp.sha256_file(Path(drv.__file__)),
        "merge_binary_sha256": pins["merge_binary_sha256"],
        "letters_binary_sha256": pins["letters_binary_sha256"],
    }

    def stop(key: str, reason: str, **extra: Any) -> None:
        lmp.append_ledger(
            {
                **common,
                "kind": f"{FAMILY}-stopped",
                "adapter": key,
                "reason": reason,
                **extra,
                "ts_utc": kp.now(),
            },
            LEDGER,
        )
        raise ProbeRefusal(f"{key}: {reason}")

    cap = float(reg["wall_clock_cap_s"])
    t_start = time.monotonic()

    def left() -> float:
        rem = cap - (time.monotonic() - t_start)
        if rem <= 1:
            raise ProbeRefusal("the registered wall-clock cap was reached")
        return rem

    verdicts: dict[str, str] = {}
    reports: dict[str, Any] = {}
    for key, a in adapters.items():
        row = {**common, "adapter": key, "adapter_sha256": a["sha256"]}
        merged = data_root / a["merged_dir"]
        # 1. merge.
        t0 = time.monotonic()
        done = subprocess.run(
            [
                str(merge_bin),
                "--base-snapshot",
                str(base),
                "--adapter",
                str(data_root / a["file"]),
                "--base-sha256",
                reg["base"]["safetensors_sha256"],
                "--adapter-sha256",
                a["sha256"],
                "--rank",
                str(lora.LORA_RANK),
                "--alpha",
                str(reg["alpha"]),
                "--out",
                str(merged),
            ],
            capture_output=True,
            text=True,
            timeout=left() + 60,
            check=False,
        )
        merge_s = time.monotonic() - t0
        if done.returncode != 0:
            stop(key, f"qd-merge-lora exited {done.returncode}", stderr_tail=done.stderr[-2000:])
        record = json.loads((merged / "lora-merge.json").read_text(encoding="utf-8"))
        model_sha = check_merge_record(
            record, a["sha256"], reg["base"]["safetensors_sha256"], int(reg["alpha"])
        )
        stored = lora.stored_dtypes(merged)
        if stored.safetensors_sha256 != model_sha:
            stop(key, "the merged snapshot does not hash to its merge record")
        row["merged_model_sha256"] = model_sha
        row["lora_merge_json_sha256"] = lmp.sha256_file(merged / "lora-merge.json")

        # 2. U: the scorer's path, val and gate; the harness check before anything else runs.
        u = lmp.torch_logits(
            base,
            sets,
            adapter=(data_root / a["file"], a["sha256"], int(a["seed"])),
            budget=budget,
            widest=widest,
            cap=cap,
            t_start=t_start,
        )
        shas: dict[str, dict[str, str]] = {n: {} for n in SETS}
        outs = {n: data_root / a["out"][n] for n in SETS}
        for n, (logits, _) in u.items():
            shas[n]["U"] = lmp.write_logits(
                outs[n], "U", logits, lmp.logits_index(NAME, n, sets[n], "U", logits.shape[1])
            )
        harness = {
            "pinned": a["pinned_val_logits"],
            "pinned_sha256": a["pinned_val_sha256"],
            "U_val_sha256": shas["val"]["U"],
            "holds": shas["val"]["U"] == a["pinned_val_sha256"],
        }
        row["harness_check"] = harness
        if not harness["holds"]:
            stop(
                key,
                "harness check failed: U's val logits are not the frozen quick2 val forward",
                harness_check=harness,
            )

        # 3. T (descriptive): torch on the merged snapshot, val only.
        t = lmp.torch_logits(
            merged,
            {"val": val_rows},
            adapter=None,
            budget=budget,
            widest=widest,
            cap=cap,
            t_start=t_start,
        )
        tl = t["val"][0]
        shas["val"]["T"] = lmp.write_logits(
            outs["val"], "T", tl, lmp.logits_index(NAME, "val", val_rows, "T", tl.shape[1])
        )

        # 4. Q: qd-metal on the merged snapshot.
        per_set: dict[str, Any] = {}
        walls: dict[str, Any] = {
            "merge_s": merge_s,
            "U": {n: u[n][1] for n in SETS},
            "T_val": t["val"][1],
        }
        for n in SETS:
            s = reg["sets"][n]
            try:
                summary = _letters(
                    letters_bin,
                    merged,
                    model_sha,
                    data_root / s["rows_dir"] / "rows.jsonl",
                    s["rows_sha256"],
                    n,
                    outs[n],
                    left(),
                )
            except ProbeRefusal as exc:
                stop(key, f"{n}: {exc}")
            q, qi = kp.read_arm(outs[n], "Q", summary["arms"]["Q"])
            qb, qbi = kp.read_arm(outs[n], "Q-bf16state", summary["arms"]["Q-bf16state"])
            ul, ui = kp.read_arm(outs[n], "U", shas[n]["U"])
            for other, idx in (("Qb", qbi), ("U", ui)):
                kp.check_same_layout(qi, idx, f"{key} {n} Q vs {other}")
            ks, slots = qi["k"], qi["slots"]
            lmp.check_expected_counts(slots, s["n_by_slot"], n)
            rep = {
                "Q_vs_U": compare(n, q, ul, ks, slots),
                "Qb_vs_Q": kp.unbounded(lmp.slot_reports(qb, q, ks, slots)),
            }
            if n == "val":
                tt, ti = kp.read_arm(outs[n], "T", shas[n]["T"])
                kp.check_same_layout(qi, ti, f"{key} val Q vs T")
                rep["Q_vs_T"] = kp.unbounded(lmp.slot_reports(q, tt, ks, slots))
                rep["T_vs_U"] = kp.unbounded(lmp.slot_reports(tt, ul, ks, slots))
                aq, au, at = (lmp.argmax_first_k(x, ks) for x in (q, ul, tt))
                rep["val_flip_rows"] = [
                    {"row": j, "slot": slots[j], "k": ks[j], "Q": aq[j], "U": au[j], "T": at[j]}
                    for j in range(len(ks))
                    if aq[j] != au[j]
                ]
            shas[n]["Q"], shas[n]["Qb"] = summary["arms"]["Q"], summary["arms"]["Q-bf16state"]
            walls[f"Q_{n}"] = {"load_s": summary["load_s"], "forward_s": summary["forward_s"]}
            per_set[n] = rep
        v = adapter_verdict(per_set[BOUNDED_SET]["Q_vs_U"])
        verdicts[key] = v
        reports[key] = per_set
        lmp.append_ledger(
            {
                **row,
                "kind": f"{FAMILY}-adapter",
                "verdict": v,
                "logits_sha256": shas,
                "wall_s": walls,
                "per_set": per_set,
                "gate_pooled_mean_abs_dlogp_Q_vs_U": kp.pooled_mean(per_set["gate"]["Q_vs_U"]),
                "ts_utc": kp.now(),
            },
            LEDGER,
        )
    final_v = overall_verdict(verdicts, list(adapters))
    final = {
        **common,
        "kind": f"{FAMILY}-verdict",
        "verdict": final_v,
        "per_adapter": verdicts,
        "meaning": reg["meaning"][final_v],
        "ts_utc": kp.now(),
    }
    lmp.append_ledger(final, LEDGER)
    return {**final, "reports": reports}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="qd-metal serve gate (registration-driven)")
    p.add_argument("--merge-bin", type=Path, required=True, help="the qd-merge-lora binary")
    p.add_argument("--letters-bin", type=Path, required=True, help="qd-metal-letter-logits")
    p.add_argument("--base", type=Path, required=True, help="the base snapshot directory")
    p.add_argument("--code-commit", required=True, help="the commit this gate runs at")
    p.add_argument("--data-root", type=Path, default=REPO, help="the checkout holding build/")
    a = p.parse_args(argv)
    try:
        out = run(
            a.merge_bin.resolve(),
            a.letters_bin.resolve(),
            a.base.resolve(),
            a.code_commit,
            a.data_root.resolve(),
        )
    except ProbeRefusal as exc:
        print(f"qd-metal-serve-gate: stopped: {exc}", file=sys.stderr)
        return 2
    keys = ("verdict", "per_adapter", "reports")
    print(json.dumps({k: out[k] for k in keys}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
