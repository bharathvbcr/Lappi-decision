"""Tests for the centralized JSON training policy contract (`docs/training-policy.json`).

Covers:
1. Every source in `qd_data.sources.SOURCES` (plus `vani-agreed`) is classified in
   `docs/training-policy.json`.
2. Every production rewriter in `mixture.py`, `general.py`, and `decisions.py` enforces
   visibility via `admit_licence_for`.
3. `build_mixture` invokes the Rust `qd-policy-check` binary before returning a passing
   `MixtureResult`, failing closed with `NotRun` if the binary is unavailable or with
   `Ran(passed=False)` on profile violations.
4. `Manifest` records `training_profile` and `training_policy_sha256` outside `hashed_body`
   without changing `data_snapshot_hash`.
5. Updating a policy JSON file changes its SHA-256 and updates both Python `build_mixture`
   and Rust `qd-release-check` verdicts consistently.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from qd_data.config import DataConfig
from qd_data.decisions import rewrite_typed_decision
from qd_data.dedupe import dedupe
from qd_data.defect_class import DEFECT_FAMILY_ID, DefectRow
from qd_data.errors import LicenceRefused
from qd_data.general import (
    CLINC_DOMAIN_FAMILY,
    ClincDomainMap,
    rewrite_clinc_two_stage,
    rewrite_csqa,
    rewrite_mmlu,
)
from qd_data.licences import AdapterVisibility
from qd_data.loaders import (
    ClincRow,
    CommitPackFtRow,
    CsqaRow,
    MmluRow,
    SquadRow,
    TypedDecisionRow,
)
from qd_data.manifest import Manifest, build_manifests, data_snapshot_hash
from qd_data.mixture import (
    build_mixture,
    rewrite_clinc,
    rewrite_commitpackft,
    rewrite_defect_class,
    rewrite_squad,
)
from qd_data.policy import (
    DEFAULT_POLICY_PATH,
    QD_POLICY_CHECK_BIN_ENV,
    evaluate_rows_with_rust,
    resolve_policy_check_bin,
)
from qd_data.rows import DataRow, GoldAnswer
from qd_data.schema import ChoiceSlot, Request
from qd_data.sources import SOURCES
from qd_data.split import split as split_rows
from qd_train.tristate import NotRun, Ran

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _release_check_bin() -> Path:
    for profile in ("release", "debug"):
        cand = REPO_ROOT / "target" / profile / "qd-release-check"
        if cand.is_file():
            return cand
    pytest.skip("qd-release-check binary not built")


def _commitpack_rows(licence: str = "mit", n: int = 4) -> list[CommitPackFtRow]:
    return [
        CommitPackFtRow(
            commit=f"c{i:04d}",
            repos=f"org/repo-{i}",
            old_file=f"src/f{i}.py",
            new_file=f"src/f{i}.py",
            old_contents=f"def f{i}():\n    return {i}\n",
            new_contents=f"def f{i}():\n    return {i + 1}\n",
            subject=f"increment return value in f{i}",
            message=f"increment return value in f{i}",
            lang="Python",
            licence=licence,
        )
        for i in range(n)
    ]


def _mmlu_rows(n: int = 4) -> list[MmluRow]:
    return [
        MmluRow(
            subject="abstract_algebra",
            question=f"What is {i} + 1?",
            choices=(str(i), str(i + 1), str(i + 2), str(i + 3)),
            answer_index=1,
            upstream_split="dev",
        )
        for i in range(n)
    ]


def _dummy_data_row(source_id: str, licence_id: str, row_id: str = "r1") -> DataRow:
    return DataRow(
        row_id=row_id,
        source_id=source_id,
        host="huggingface",
        family_id="code.language_id",
        repo_key="org/repo",
        identity_key="org/repo::f.py",
        licence_id=licence_id,
        obligations=(),
        request=Request(
            task="code.language_id",
            context=b"print(1)\n",
            question="which language?",
            slots=(ChoiceSlot(name="language", options=("Python", "Rust")),),
            route="generic",
            example_id=row_id,
        ),
        gold=(GoldAnswer(slot_name="language", value="Python"),),
        dedupe_text="print(1)\n",
    )


def test_policy_contract_classifies_every_registered_source() -> None:
    policy = json.loads(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))
    assert policy["schema_version"] == 1
    classified = set(policy["sources"].keys())
    expected = set(SOURCES.keys()) | {"vani-agreed"}
    missing = sorted(expected - classified)
    assert not missing, f"sources missing from docs/training-policy.json: {missing}"


def test_all_production_rewriters_enforce_visibility_via_admit_licence_for() -> None:
    cfg = DataConfig.legacy_v5()

    # 1. rewrite_commitpackft
    cp_sa = _commitpack_rows(licence="cc-by-sa-4.0", n=1)[0]
    with pytest.raises(LicenceRefused):
        rewrite_commitpackft(
            cp_sa,
            family_id="code.language_id",
            index=0,
            config=cfg,
            visibility=AdapterVisibility.PUBLIC,
        )
    assert (
        rewrite_commitpackft(
            cp_sa,
            family_id="code.language_id",
            index=0,
            config=cfg,
            visibility=AdapterVisibility.PRIVATE,
        ).licence_id
        == "cc-by-sa-4.0"
    )

    # 2. rewrite_squad (rajpurkar/squad_v2 is cc-by-sa-4.0)
    sq = SquadRow(
        qid="q1",
        title="Alpha",
        context="The sky is blue.",
        question="What colour is the sky?",
        answers=("blue",),
        answer_starts=(11,),
        is_impossible=False,
    )
    with pytest.raises(LicenceRefused):
        rewrite_squad(
            sq,
            family_id="qa.answerability",
            index=0,
            config=cfg,
            visibility=AdapterVisibility.PUBLIC,
        )

    # 3. rewrite_defect_class
    defect_sa = DefectRow(
        example_id="ex1",
        repo="org/repo",
        path="a.py",
        symbol="f",
        arity=0,
        language="python",
        operator="op",
        mutation_class="clean",
        diff="@@ -1 +1 @@\n-x = 1\n+x = 2\n",
        diff_span=None,
        span_refusal=None,
        licence="cc-by-sa-4.0",
        pool_id="p1",
    )
    with pytest.raises(LicenceRefused):
        rewrite_defect_class(
            defect_sa,
            family_id=DEFECT_FAMILY_ID,
            index=0,
            config=cfg,
            visibility=AdapterVisibility.PUBLIC,
        )
    assert (
        rewrite_defect_class(
            defect_sa,
            family_id=DEFECT_FAMILY_ID,
            index=0,
            config=cfg,
            visibility=AdapterVisibility.PRIVATE,
        ).licence_id
        == "cc-by-sa-4.0"
    )

    # 4. rewrite_clinc & rewrite_clinc_two_stage (clinc/clinc_oos is cc-by-3.0 -> allowed PUBLIC)
    clinc = ClincRow(utterance="check my balance", intent="balance", is_oos=False)
    vocab = [f"intent_{i}" for i in range(20)] + ["balance"]
    assert (
        rewrite_clinc(
            clinc,
            family_id="intent.in_scope",
            index=0,
            config=cfg,
            intent_vocabulary=vocab,
            visibility=AdapterVisibility.PUBLIC,
        ).licence_id
        == "cc-by-3.0"
    )
    domain_map = ClincDomainMap(
        domains={"banking": ("balance", "transfer"), "travel": ("flight", "hotel")},
    )
    assert (
        rewrite_clinc_two_stage(
            clinc,
            family_id=CLINC_DOMAIN_FAMILY,
            index=0,
            config=cfg,
            domain_map=domain_map,
            visibility=AdapterVisibility.PUBLIC,
        ).licence_id
        == "cc-by-3.0"
    )

    # 5. rewrite_mmlu & rewrite_csqa (mit -> allowed PUBLIC)
    assert (
        rewrite_mmlu(
            _mmlu_rows(1)[0],
            family_id="knowledge.multiple_choice",
            index=0,
            config=cfg,
            visibility=AdapterVisibility.PUBLIC,
        ).licence_id
        == "mit"
    )
    csqa = CsqaRow(
        qid="c1",
        question="Where do fish live?",
        concept="fish",
        labels=("A", "B", "C", "D", "E"),
        texts=("water", "trees", "clouds", "sand", "fire"),
        answer_key="A",
        upstream_split="train",
    )
    assert (
        rewrite_csqa(
            csqa,
            family_id="commonsense.multiple_choice",
            index=0,
            config=cfg,
            visibility=AdapterVisibility.PUBLIC,
        ).licence_id
        == "mit"
    )

    # 6. rewrite_typed_decision (refuses cc-by-sa-4.0 under PUBLIC)
    td_sa = TypedDecisionRow(
        example_id="td1",
        source_id="bigcode/commitpackft",
        family_id="openjev.routing",
        stratum="openjev.routing/s1",
        split="train",
        group_key="org/repo",
        licence="cc-by-sa-4.0",
        context="route this request",
        slot_name="route",
        options=("a", "b"),
        gold_option="a",
        gold_noul=False,
        label_basis="human",
    )
    with pytest.raises(LicenceRefused):
        rewrite_typed_decision(
            td_sa,
            family_id="openjev.routing",
            index=0,
            config=cfg,
            visibility=AdapterVisibility.PUBLIC,
        )


def test_build_mixture_pr_audit_public_accepts_clean_commitpackft() -> None:
    assert resolve_policy_check_bin() is not None, "build qd-policy-check first"
    cfg = DataConfig.legacy_v5()
    res = build_mixture(
        {"bigcode/commitpackft": _commitpack_rows("mit", n=4)},
        config=cfg,
        families=("code.language_id",),
        profile="pr-audit-public",
    )
    assert isinstance(res.status, Ran) and res.status.passed, res.status
    assert res.training_profile == "pr-audit-public"
    assert res.training_policy_sha256 == _sha256_file(DEFAULT_POLICY_PATH)


def test_build_mixture_pr_audit_public_rejects_disallowed_sources_and_licences() -> None:
    cfg = DataConfig.legacy_v5()

    # MMLU (general_reasoning) is rejected by Rust policy evaluator under pr-audit-public
    mmlu_res = build_mixture(
        {"cais/mmlu": _mmlu_rows(3)},
        config=cfg,
        families=("knowledge.multiple_choice",),
        profile="pr-audit-public",
    )
    assert isinstance(mmlu_res.status, Ran) and not mmlu_res.status.passed, mmlu_res.status
    assert mmlu_res.training_profile == "pr-audit-public"
    assert mmlu_res.training_policy_sha256 == _sha256_file(DEFAULT_POLICY_PATH)

    # cc-by-4.0 row in commitpackft passes Python admit_licence_for but is rejected by
    # Rust pr-audit-public's visibility_restricted_licences
    ccby_res = build_mixture(
        {"bigcode/commitpackft": _commitpack_rows("cc-by-4.0", n=2)},
        config=cfg,
        families=("code.language_id",),
        profile="pr-audit-public",
    )
    assert isinstance(ccby_res.status, Ran) and not ccby_res.status.passed, ccby_res.status

    # cc-by-sa-4.0 row in commitpackft is refused at Python admit_licence_for under PUBLIC
    ccbysa_res = build_mixture(
        {"bigcode/commitpackft": _commitpack_rows("cc-by-sa-4.0", n=2)},
        config=cfg,
        families=("code.language_id",),
        profile="pr-audit-public",
    )
    assert isinstance(ccbysa_res.status, NotRun), ccbysa_res.status

    # Direct Rust policy evaluation rejects HelpSteer2, lappi/synth-*, ToolACE, synthetic-by-rule
    for source_id, licence_id in (
        ("nvidia/HelpSteer2", "cc-by-4.0"),
        ("lappi/synth-career", "synthetic-by-rule"),
        ("Team-ACE/ToolACE", "apache-2.0"),
        ("qd-mutate/commitpackft", "synthetic-by-rule"),
    ):
        row = _dummy_data_row(source_id, licence_id)
        outcome = evaluate_rows_with_rust(
            rows=[row],
            licence_histogram={licence_id: 1},
            profile="pr-audit-public",
            visibility=AdapterVisibility.PUBLIC,
        )
        assert isinstance(outcome.status, Ran) and not outcome.status.passed, (
            source_id,
            licence_id,
            outcome,
        )


def test_build_mixture_fails_closed_with_not_run_when_binary_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = DataConfig.legacy_v5()
    missing_bin = tmp_path / "does-not-exist-qd-policy-check"

    res = build_mixture(
        {"bigcode/commitpackft": _commitpack_rows("mit", n=2)},
        config=cfg,
        families=("code.language_id",),
        profile="pr-audit-public",
        policy_check_bin=missing_bin,
    )
    assert isinstance(res.status, NotRun), f"expected NotRun, got {res.status}"
    assert "qd-policy-check" in res.status.reason

    # Also test via env var pointing to non-executable file
    non_exec = tmp_path / "not-executable"
    non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    non_exec.chmod(0o644)
    monkeypatch.setenv(QD_POLICY_CHECK_BIN_ENV, str(non_exec))
    res_env = build_mixture(
        {"bigcode/commitpackft": _commitpack_rows("mit", n=2)},
        config=cfg,
        families=("code.language_id",),
        profile="pr-audit-public",
    )
    assert isinstance(res_env.status, NotRun), f"expected NotRun, got {res_env.status}"


def test_manifest_records_profile_and_policy_sha256_outside_hashed_body(tmp_path: Path) -> None:
    cfg = DataConfig.legacy_v5()
    mix = build_mixture(
        {"bigcode/commitpackft": _commitpack_rows("mit", n=6)},
        config=cfg,
        families=("code.language_id",),
        profile="pr-audit-public",
    )
    assert isinstance(mix.status, Ran) and mix.status.passed
    dd = dedupe(mix.rows, config=cfg)
    sr = split_rows(dd, config=cfg)

    manifests_with = build_manifests(
        config=cfg,
        mixture=mix,
        dedupe_report=dd,
        split_report=sr,
        adapter_visibility="public",
    )
    manifests_without = build_manifests(
        config=cfg,
        mixture=mix,
        dedupe_report=dd,
        split_report=sr,
        adapter_visibility="public",
        training_profile="",
        training_policy_sha256=None,
    ) if False else {
        k: Manifest(
            split=m.split,
            entries=m.entries,
            config_fingerprint=m.config_fingerprint,
            admitted_source_ids=m.admitted_source_ids,
            refused_sources=m.refused_sources,
            held_out_families=m.held_out_families,
            licence_histogram=m.licence_histogram,
            obligations=m.obligations,
            host_histogram=m.host_histogram,
            mixture_json=m.mixture_json,
            dedupe_json=m.dedupe_json,
            split_json=m.split_json,
            status=m.status,
            provenance=m.provenance,
            val_without_train=m.val_without_train,
            adapter_visibility=m.adapter_visibility,
            training_profile=None,
            training_policy_sha256=None,
        )
        for k, m in manifests_with.items()
    }

    # Recording training_profile and training_policy_sha256 MUST NOT change data_snapshot_hash
    assert data_snapshot_hash(manifests_with) == data_snapshot_hash(manifests_without)
    for split_name, m in manifests_with.items():
        assert m.training_profile == "pr-audit-public"
        assert m.training_policy_sha256 == _sha256_file(DEFAULT_POLICY_PATH)
        assert m.snapshot_hash() == manifests_without[split_name].snapshot_hash()

    # Round-trip write/read preserves both fields
    train_path = tmp_path / "train.json"
    manifests_with["train"].write(train_path, allow_not_run=True)
    loaded = Manifest.read(train_path)
    assert loaded.training_profile == "pr-audit-public"
    assert loaded.training_policy_sha256 == _sha256_file(DEFAULT_POLICY_PATH)

    # Validation rejects malformed sha256 or empty profile
    with pytest.raises(ValueError, match="training_profile"):
        replace(manifests_with["train"], training_profile="  ")
    with pytest.raises(ValueError, match="training_policy_sha256"):
        replace(manifests_with["train"], training_policy_sha256="not-hex")


def test_policy_file_change_updates_sha256_and_both_python_and_rust_verdicts(
    tmp_path: Path,
) -> None:
    release_bin = _release_check_bin()
    cfg = DataConfig.legacy_v5()
    base_policy = json.loads(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))

    # Policy v1: custom profile allows knowledge_qa
    policy_v1 = json.loads(json.dumps(base_policy))
    policy_v1["profiles"]["custom-public"] = {
        "description": "Custom public profile for contract update test",
        "visibility": "public",
        "allowed_domains": ["code_audit", "knowledge_qa"],
        "allowed_provenances": ["human_verified"],
        "visibility_restricted_licences": ["cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0"],
    }
    policy_path = tmp_path / "training-policy.json"
    policy_path.write_text(json.dumps(policy_v1, indent=2) + "\n", encoding="utf-8")
    sha_v1 = _sha256_file(policy_path)

    mix_v1 = build_mixture(
        {"cais/mmlu": _mmlu_rows(4)},
        config=cfg,
        families=("knowledge.multiple_choice",),
        profile="custom-public",
        policy_path=policy_path,
    )
    assert isinstance(mix_v1.status, Ran) and mix_v1.status.passed, mix_v1.status
    assert mix_v1.training_policy_sha256 == sha_v1

    # Write a train manifest & release fixture and verify qd-release-check passes with policy_v1
    dd = dedupe(mix_v1.rows, config=cfg)
    sr = split_rows(dd, config=cfg)
    manifests = build_manifests(
        config=cfg,
        mixture=mix_v1,
        dedupe_report=dd,
        split_report=sr,
        adapter_visibility="public",
    )
    rel_dir = tmp_path / "release"
    rel_dir.mkdir()
    train_path = rel_dir / "train-manifest.json"
    manifests["train"].write(train_path, allow_not_run=True)
    train_sha = _sha256_file(train_path)
    rel_manifest = {
        "format": "qd-release.v2",
        "trained_families": ["knowledge.multiple_choice"],
        "excluded_families": [],
        "trained_slot_shapes": {"knowledge.multiple_choice": [["choice:4"]]},
        "expected_identity": {"weight_hash": "w", "calibration_hash": "c"},
        "adapter_visibility": "public",
        "train_manifest": {
            "path": str(train_path),
            "sha256": train_sha,
            "ledger_binding": {"verified": True, "train_manifest_sha256": "ab" * 32},
        },
    }
    (rel_dir / "release_manifest.json").write_text(json.dumps(rel_manifest), encoding="utf-8")
    results_path = tmp_path / "results.jsonl"
    results_path.write_text(
        json.dumps(
            {
                "kind": "header",
                "format": "qd-replay.v1",
                "weight_hash": "w",
                "calibration_hash": "c",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def _check_release() -> str:
        proc = subprocess.run(
            [
                str(release_bin),
                "check",
                "--release",
                str(rel_dir),
                "--results",
                str(results_path),
                "--min-answered",
                "1",
                "--repo",
                str(REPO_ROOT),
                "--profile",
                "custom-public",
                "--policy",
                str(policy_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            if "training_profile" in line:
                return line
        return proc.stdout + proc.stderr

    assert _check_release().startswith("Pass ")

    # Policy v2: remove general_reasoning from custom-public
    policy_v2 = json.loads(json.dumps(policy_v1))
    policy_v2["profiles"]["custom-public"]["allowed_domains"] = ["code_audit"]
    policy_path.write_text(json.dumps(policy_v2, indent=2) + "\n", encoding="utf-8")
    sha_v2 = _sha256_file(policy_path)
    assert sha_v2 != sha_v1

    # Both Python build_mixture and Rust qd-release-check now reject it
    mix_v2 = build_mixture(
        {"cais/mmlu": _mmlu_rows(4)},
        config=cfg,
        families=("knowledge.multiple_choice",),
        profile="custom-public",
        policy_path=policy_path,
    )
    assert isinstance(mix_v2.status, Ran) and not mix_v2.status.passed, mix_v2.status
    assert mix_v2.training_policy_sha256 == sha_v2
    assert _check_release().startswith("Fail ")


def test_security_corpora_tagged_security_domain_in_policy_contract() -> None:
    policy = json.loads(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))
    for source_id in (
        "microsoft/llmail-inject-challenge",
        "deepset/prompt-injections",
        "Lakera/gandalf_ignore_instructions",
    ):
        assert source_id in policy["sources"], f"missing {source_id}"
        assert policy["sources"][source_id]["domain"] == "security", (
            f"{source_id} must be tagged 'security', got {policy['sources'][source_id]['domain']!r}"
        )


def test_pr_audit_attribution_admits_cc_by_4_and_security() -> None:
    assert resolve_policy_check_bin() is not None, "build qd-policy-check first"

    # pr-audit-public still blocks cc-by-4.0 corpora
    for source_id in ("zenodo/CodeReviewer", "nebius/SWE-rebench"):
        res = evaluate_rows_with_rust(
            rows=[_dummy_data_row(source_id, "cc-by-4.0")],
            licence_histogram={"cc-by-4.0": 1},
            profile="pr-audit-public",
            visibility=AdapterVisibility.PUBLIC,
        )
        assert isinstance(res.status, Ran) and not res.status.passed, (source_id, res)

    # pr-audit-attribution admits cc-by-4.0 code_audit corpora and permissive security corpora
    admitted_rows = [
        _dummy_data_row("zenodo/CodeReviewer", "cc-by-4.0", row_id="cr1"),
        _dummy_data_row("nebius/SWE-rebench", "cc-by-4.0", row_id="swe1"),
        _dummy_data_row("bigcode/commitpackft", "mit", row_id="cp1"),
        _dummy_data_row("microsoft/llmail-inject-challenge", "mit", row_id="llm1"),
        _dummy_data_row("deepset/prompt-injections", "apache-2.0", row_id="ds1"),
        _dummy_data_row("Lakera/gandalf_ignore_instructions", "mit", row_id="gan1"),
    ]
    ok = evaluate_rows_with_rust(
        rows=admitted_rows,
        licence_histogram={"cc-by-4.0": 2, "mit": 3, "apache-2.0": 1},
        profile="pr-audit-attribution",
        visibility=AdapterVisibility.PUBLIC,
    )
    assert isinstance(ok.status, Ran) and ok.status.passed, ok

    # pr-audit-attribution still blocks share-alike, synthetic-by-rule, and non-audit domains
    for source_id, licence_id in (
        ("bigcode/commitpackft", "cc-by-sa-4.0"),
        ("lappi/synth-career", "synthetic-by-rule"),
        ("nvidia/HelpSteer2", "cc-by-4.0"),
        ("cais/mmlu", "mit"),
        ("Team-ACE/ToolACE", "apache-2.0"),
    ):
        denied = evaluate_rows_with_rust(
            rows=[_dummy_data_row(source_id, licence_id)],
            licence_histogram={licence_id: 1},
            profile="pr-audit-attribution",
            visibility=AdapterVisibility.PUBLIC,
        )
        assert isinstance(denied.status, Ran) and not denied.status.passed, (
            source_id,
            licence_id,
            denied,
        )

