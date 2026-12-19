"""Torch-free tests for the shared career JD slot-contract manifest across Python tools."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

import job_lora_run as drv  # noqa: E402
import job_lora_score as scorer  # noqa: E402

from qd_data.sources import DECISION_FAMILIES  # noqa: E402

V2_SHA256 = "0cf04ad791d67fb04bf4e1c5be9b3206f61cf356dddf0a3054c9a8b5a13be47d"
V3_SHA256 = "620c68db5e700a76b4400d14833a964dc97f1ff8d6879ee2fd9245dbf935b5d4"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_shared_manifest_matches_pinned_fixtures_and_sources() -> None:
    v1 = drv.SLOT_CONTRACTS["v1-4slot"]
    v2 = drv.SLOT_CONTRACTS["v2-5slot"]
    assert v1 == drv.DEFAULT_SLOT_CONTRACT
    assert v1.families == drv.SLOTS
    assert drv.PROBE_SLOTS == ("role_fit", "sponsorship", "work_mode", "seniority")
    assert drv.PROBE_SLOT_ROWS == (6, 5, 5, 6)

    assert v1.fixture_version == 2
    assert v1.fixture_sha256 == V2_SHA256
    assert _sha256(REPO / "fixtures/caller" / v1.fixture_file) == V2_SHA256

    assert v2.fixture_version == 3
    assert v2.fixture_sha256 == V3_SHA256
    v3_path = REPO / "fixtures/caller" / v2.fixture_file
    assert _sha256(v3_path) == V3_SHA256
    assert v2.families == (
        "career.jd_role_fit",
        "career.jd_sponsorship",
        "career.jd_work_mode",
        "career.jd_seniority",
        "career.jd_domain_fit",
    )
    assert v2.probe_slots == ("role_fit", "sponsorship", "work_mode", "seniority", "domain_fit")
    assert v2.probe_slot_rows == (6, 5, 5, 6, 5)

    v3_fixture = json.loads(v3_path.read_text(encoding="utf-8"))
    v3_questions = {f["task"]: f["question"] for f in v3_fixture["families"]}
    sources_questions = {fam: desc for fam, _src, desc in DECISION_FAMILIES}
    for fam in v2.families:
        assert fam in sources_questions
        assert sources_questions[fam] == v3_questions[fam]


def test_resolve_slot_contract_defaults_and_refuses_mismatches() -> None:
    assert drv.resolve_slot_contract({}).contract_id == "v1-4slot"
    v1_res = drv.resolve_slot_contract({"slot_contract": "v1-4slot", "fixture_version": 2})
    v2_res = drv.resolve_slot_contract({"slot_contract": "v2-5slot", "fixture_version": 3})
    assert v1_res.contract_id == "v1-4slot"
    assert v2_res.contract_id == "v2-5slot"

    with pytest.raises(drv.JobLoraRefusal, match="unknown slot_contract"):
        drv.resolve_slot_contract({"slot_contract": "v3-6slot"})
    with pytest.raises(drv.JobLoraRefusal, match="fixture_version"):
        drv.resolve_slot_contract({"slot_contract": "v2-5slot", "fixture_version": 2})


def test_parse_row_and_parse_eval_row_enforce_active_contract() -> None:
    v2 = drv.SLOT_CONTRACTS["v2-5slot"]
    domain_row = {
        "i": 0,
        "slot": "career.jd_domain_fit",
        "source": "synthetic",
        "ids": [1, 2, 3],
        "label": 0,
        "k": 4,
        "letters": [65, 66, 67, 68],
    }
    with pytest.raises(drv.JobLoraRefusal, match=r"career\.jd_domain_fit"):
        drv.parse_row(domain_row, 0, "row:1")

    parsed = drv.parse_row(domain_row, 0, "row:1", allowed_slots=v2.families)
    assert parsed.slot == "career.jd_domain_fit"

    sixth_row = dict(domain_row, slot="career.jd_sixth_slot")
    with pytest.raises(drv.JobLoraRefusal, match=r"career\.jd_sixth_slot"):
        drv.parse_row(sixth_row, 0, "row:1", allowed_slots=v2.families)

    eval_row = {
        "i": 0,
        "slot": "career.jd_domain_fit",
        "ids": [1, 2, 3],
        "k": 4,
        "letters": [65, 66, 67, 68],
    }
    with pytest.raises(scorer.ScoreRefusal, match=r"career\.jd_domain_fit"):
        scorer.parse_eval_row(eval_row, 0, "eval:1")

    parsed_eval = scorer.parse_eval_row(eval_row, 0, "eval:1", allowed_slots=v2.families)
    assert parsed_eval.slot == "career.jd_domain_fit"

    sixth_eval = dict(eval_row, slot="career.jd_sixth_slot")
    with pytest.raises(scorer.ScoreRefusal, match=r"career\.jd_sixth_slot"):
        scorer.parse_eval_row(sixth_eval, 0, "eval:1", allowed_slots=v2.families)


def test_probe_tops_compare_vectors_and_gate_verdict_v2_five_slots() -> None:
    v1 = drv.SLOT_CONTRACTS["v1-4slot"]
    v2 = drv.SLOT_CONTRACTS["v2-5slot"]
    vecs = np.array([[0.1, -0.2, 0.3, 0.4], [-0.5, 0.2, 0.1, -0.3]], dtype=np.float32)

    tops_v1 = drv.probe_tops(vecs, contract=v1)
    tops_v2 = drv.probe_tops(vecs, contract=v2)
    assert tops_v1.shape == (2, 4)
    assert tops_v2.shape == (2, 5)
    assert np.array_equal(tops_v1, tops_v2[:, :4])

    cmp_v2 = drv.compare_vectors(vecs, vecs, contract=v2)
    assert list(cmp_v2["per_slot_flips"]) == [
        "role_fit",
        "sponsorship",
        "work_mode",
        "seniority",
        "domain_fit",
    ]
    assert cmp_v2["stop_condition_met"] is False

    slots = list(v2.families)
    k = [5, 4, 4, 5, 4]
    logits = np.zeros((5, 5), dtype=np.float32)
    pinned = {s: 1 for s in v2.families}
    verdict = drv.gate_verdict(logits, logits, k, slots, pinned, contract=v2)
    assert set(verdict["per_slot"]) == set(v2.families)

    with pytest.raises(drv.JobLoraRefusal, match=r"career\.jd_domain_fit"):
        drv.gate_verdict(logits, logits, k, slots, pinned, contract=v1)


def test_admit_eval_rows_honors_v2_contract_and_refuses_violations(tmp_path: Path) -> None:
    reg = drv.Registration(
        path=drv.QUICK2_REGISTRATION_PATH,
        sha256="ab" * 32,
        data={},
        label="test",
        seeds=(0,),
        epochs=1,
        batch_tokens=2048,
        binding=drv.QUICK2_BINDING,
    )

    def _write_dir(
        name: str,
        slot_contract: str | None,
        fixture_version: int | None,
        slots: list[str],
    ) -> Path:
        rows_dir = tmp_path / "heldout" / name
        rows_dir.mkdir(parents=True)
        lines = [
            json.dumps(
                {
                    "i": idx,
                    "slot": slot,
                    "ids": [10, 20, 30],
                    "k": 4,
                    "letters": [65, 66, 67, 68],
                }
            )
            for idx, slot in enumerate(slots)
        ]
        rows_path = rows_dir / "rows.jsonl"
        rows_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest: dict[str, object] = {
            "format": scorer.ROWS_FORMAT,
            "rows_scope": "eval",
            "registration": reg.binding.rel,
            "registration_sha256": reg.sha256,
            "pins": {"base_safetensors_sha256": "cd" * 32},
            "files": [{"name": "rows.jsonl", "sha256": _sha256(rows_path)}],
            "counts": {"rows": len(slots)},
        }
        if slot_contract is not None:
            manifest["slot_contract"] = slot_contract
        if fixture_version is not None:
            manifest["fixture_version"] = fixture_version
        (rows_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return rows_dir

    v2_slots = list(drv.SLOT_CONTRACTS["v2-5slot"].families)
    v2_dir = _write_dir("v2-ok", "v2-5slot", 3, v2_slots)
    admitted = scorer.admit_eval_rows(v2_dir, reg)
    assert admitted.contract.contract_id == "v2-5slot"
    assert [r.slot for r in admitted.rows] == v2_slots

    v1_bad_dir = _write_dir("v1-has-domain", None, None, v2_slots)
    with pytest.raises(scorer.ScoreRefusal, match=r"career\.jd_domain_fit"):
        scorer.admit_eval_rows(v1_bad_dir, reg)

    v2_bad_dir = _write_dir("v2-has-sixth", "v2-5slot", 3, [*v2_slots, "career.jd_extra"])
    with pytest.raises(scorer.ScoreRefusal, match=r"career\.jd_extra"):
        scorer.admit_eval_rows(v2_bad_dir, reg)
