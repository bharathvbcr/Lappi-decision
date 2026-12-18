"""Cross-language parity for canonical prompt consistency between Rust and Python.

Compares:
- Python ``qd_data.mixture.drop_contradictory_prompts`` / ``check_prompt_consistency``
- Rust ``qd-prep allocate`` (unified conflict-drop before cap sampling)
- Rust ``qd-train-data`` (``prompt_consistency`` tri-state preflight tier)

on one shared ``qd-decisions/v1`` ``examples.jsonl`` fixture, verifying that all three flag
the exact same contradictory prompt groups and that the allocated output passes both gates.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from conftest import cargo_binary

from qd_data.decisions import pool_data_config, rewrite_typed_decision
from qd_data.loaders import parse_typed_decision
from qd_data.mixture import check_prompt_consistency, drop_contradictory_prompts
from qd_data.sources import source_by_id


@pytest.fixture(scope="session")
def prep_bin() -> Path:
    return cargo_binary("QD_PREP_BIN", "qd-prep", "qd-prep", release=False)


@pytest.fixture(scope="session")
def train_data_bin() -> Path:
    return cargo_binary("QD_TRAIN_DATA_BIN", "qd-preflight", "qd-train-data", release=False)


def _row(
    example_id: str,
    *,
    family_id: str = "mnli.nli",
    source_id: str = "nyu-mll/multi_nli",
    stratum: str = "mnli.nli/fiction",
    split: str = "train",
    group_key: str,
    context: str,
    options: list[str],
    gold_option: str | None,
    gold_noul: bool = False,
) -> dict[str, object]:
    return {
        "id": example_id,
        "source_id": source_id,
        "family_id": family_id,
        "stratum": stratum,
        "split": split,
        "group_key": group_key,
        "licence": source_by_id(source_id).declared_licence,
        "context": f"Which option fits?\n\n{context}",
        "slot_name": "answer",
        "options": options,
        "gold_option": gold_option,
        "gold_noul": gold_noul,
        "label_basis": "hard",
    }


def _write_pool(pool_dir: Path, rows: list[dict[str, object]]) -> str:
    pool_dir.mkdir(parents=True, exist_ok=True)
    raw = "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows
    ).encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    (pool_dir / "examples.jsonl").write_bytes(raw)
    manifest = {
        "schema": "qd-decisions/v1",
        "mode": "build",
        "examples": len(rows),
        "examples_sha256": sha,
        "decontamination": {"excluded_total": 0},
    }
    (pool_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return sha


def test_rust_and_python_flag_identical_contradictory_prompt_groups(
    tmp_path: Path, prep_bin: Path, train_data_bin: Path
) -> None:
    opts = ["entailment", "contradiction", "neutral"]
    rows = [
        # Clean unique rows (option gold and noul gold).
        _row(
            "clean-1", group_key="g1", context="unique premise one",
            options=opts, gold_option="entailment",
        ),
        _row(
            "clean-2", group_key="g2", context="unique premise two",
            options=opts, gold_option=None, gold_noul=True,
        ),
        # Same prompt, same gold, different group_key -> duplicate, NOT a contradiction.
        _row(
            "dup-train", split="train", group_key="g-dup-1", context="agreed premise",
            options=opts, gold_option="neutral",
        ),
        _row(
            "dup-val", split="val", group_key="g-dup-2", context="agreed premise",
            options=opts, gold_option="neutral",
        ),
        # Contradiction 1: same prompt, different gold_option across different group_keys.
        _row(
            "c1-a", split="train", group_key="g-c1-a", context="conflicting premise one",
            options=opts, gold_option="entailment",
        ),
        _row(
            "c1-b", split="val", group_key="g-c1-b", context="conflicting premise one",
            options=opts, gold_option="contradiction",
        ),
        # Contradiction 2: same prompt, gold_option vs gold_noul.
        _row(
            "c2-a", split="train", group_key="g-c2-a", context="conflicting premise two",
            options=opts, gold_option="neutral",
        ),
        _row(
            "c2-b", split="train", group_key="g-c2-b", context="conflicting premise two",
            options=opts, gold_option=None, gold_noul=True,
        ),
        # Same context/options in a DIFFERENT family -> NOT a contradiction.
        _row(
            "other-fam",
            family_id="scirepeval.search_rel",
            source_id="allenai/scirepeval",
            stratum="scirepeval.search_rel/x",
            group_key="g-other",
            context="unique premise one",
            options=opts,
            gold_option="contradiction",
        ),
    ]

    # 1. Python reference: rewrite_typed_decision + drop_contradictory_prompts.
    cfg = pool_data_config()
    data_rows = [
        rewrite_typed_decision(
            parse_typed_decision(r, where=f"row:{i}"),
            family_id=str(r["family_id"]),
            index=i,
            config=cfg,
        )
        for i, r in enumerate(rows)
    ]
    py_drop = drop_contradictory_prompts(data_rows)
    py_dropped_ids = {rid.removeprefix("decision:") for rid in py_drop.dropped}
    assert py_dropped_ids == {"c1-a", "c1-b", "c2-a", "c2-b"}

    # 2. Rust qd-train-data preflight gate on the unallocated examples.jsonl.
    pool_dir = tmp_path / "in_pool"
    sha = _write_pool(pool_dir, rows)
    targets = tmp_path / "targets.jsonl"
    targets.write_text(
        json.dumps({
            "id": "t0",
            "text": (
                "lighthouse keepers counting migrating cranes over a frozen northern "
                "estuary at dawn"
            ),
        }) + "\n",
        encoding="utf-8",
    )
    gate_before = subprocess.run(
        [
            str(train_data_bin),
            "--train", str(pool_dir / "examples.jsonl"),
            "--target", f"bench={targets}",
        ],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert gate_before.returncode == 1, gate_before.stdout + gate_before.stderr
    pc_before_line = next(
        ln for ln in gate_before.stdout.splitlines() if ln.startswith("tier prompt_consistency:")
    )
    assert f"tier prompt_consistency: FAILED hits={len(py_dropped_ids)} " in pc_before_line, (
        pc_before_line
    )
    for row_id in py_dropped_ids:
        assert f'"{row_id}"' in pc_before_line, (row_id, pc_before_line)

    # 3. Rust qd-prep allocate drops the exact same conflicting groups before caps.
    alloc_cfg = tmp_path / "allocation.json"
    alloc_cfg.write_text(
        json.dumps({
            "schema": "qd-allocation-config/v1",
            "seed": 7,
            "val_cap_per_family": 100,
            "val_floor_per_family": 1,
            "val_cap_total": 1000,
            "pools": {"p": {"examples_sha256": sha, "draw": "capped"}},
            "train_caps": {"mnli.nli": 100, "scirepeval.search_rel": 100},
            "refused_licences": {},
            "stated_zero_train_families": {},
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_pool"
    alloc = subprocess.run(
        [
            str(prep_bin), "allocate",
            "--config", str(alloc_cfg),
            "--pool", f"p={pool_dir}",
            "--out", str(out_dir),
            "--threads", "1",
        ],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert alloc.returncode == 0, alloc.stderr
    out_rows = [
        json.loads(line)
        for line in (out_dir / "examples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out_ids = {r["id"] for r in out_rows}
    assert out_ids.isdisjoint(py_dropped_ids)
    assert {"clean-1", "clean-2", "dup-val", "other-fam"} == out_ids
    out_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert out_manifest["dedupe"]["conflicting_gold_duplicates_dropped"] == len(py_dropped_ids)

    # 4. Both Rust qd-train-data and Python check_prompt_consistency pass on the allocated output.
    gate_after = subprocess.run(
        [
            str(train_data_bin),
            "--train", str(out_dir / "examples.jsonl"),
            "--target", f"bench={targets}",
        ],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert gate_after.returncode == 0, gate_after.stdout + gate_after.stderr
    pc_after_line = next(
        ln for ln in gate_after.stdout.splitlines() if ln.startswith("tier prompt_consistency:")
    )
    assert pc_after_line.startswith("tier prompt_consistency: PASS hits=0 "), pc_after_line

    out_data_rows = [
        rewrite_typed_decision(
            parse_typed_decision(r, where=f"out:{i}"),
            family_id=str(r["family_id"]),
            index=i,
            config=cfg,
        )
        for i, r in enumerate(out_rows)
    ]
    py_verdict, py_named = check_prompt_consistency(out_data_rows)
    assert py_verdict.passed and not py_named
