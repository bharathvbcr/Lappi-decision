"""Tests for provenance/domain gates, the explicit ``audit`` profile, and surveyed corpora."""

from __future__ import annotations

import ast
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from data_fixtures import small_corpus

from qd_data.config import (
    AUDIT_DEFAULT_HELD_OUT_FAMILIES,
    DEFAULT_HELD_OUT_FAMILIES,
    DataConfig,
)
from qd_data.dedupe import dedupe
from qd_data.errors import LicenceRefused
from qd_data.licences import (
    AdapterVisibility,
    LicenceConfig,
    LicenceTier,
    admit_licence,
    admit_licence_for,
    classify,
    normalise_licence,
)
from qd_data.manifest import Manifest, build_manifests, data_snapshot_hash
from qd_data.mixture import build_mixture
from qd_data.sources import (
    AUDIT_ALLOWED_DOMAINS,
    AUDIT_ALLOWED_PROVENANCES,
    AUDIT_DOMAINS,
    AUDIT_PROFILE,
    AUDIT_TASK_FAMILIES,
    DEFAULT_PROFILE,
    PENDING_SHA256_PIN,
    SOURCES,
    Reachability,
    SourceDomain,
    SourceProvenance,
    admitted_sources,
    admitted_task_families,
    refusal_report,
    source_by_id,
    task_family_by_id,
    verify_archive_sha256_pins,
)
from qd_data.split import split

NON_AUDIT_SOURCES = frozenset({
    "cais/mmlu",
    "tau/commonsense_qa",
    "clinc/clinc_oos",
    "rajpurkar/squad_v2",
    "ZefanCai/Open-Jev-v1.1",
    "tasksource/procedural-typed-decisions",
    "LocalLLaMA/typed-decisions",
    "n4ze3m/typed-decisions-synth",
    "nvidia/HelpSteer2",
    "Mapika/decider/teacher_data",
    "google/boolq",
    "tals/vitaminc",
    "nyu-mll/multi_nli",
    "allenai/scirepeval",
    "nvidia/When2Call",
    "Team-ACE/ToolACE",
    "lappi/synth-email",
    "lappi/synth-jarvis",
    "lappi/synth-tools",
    "lappi/synth-route",
    "lappi/synth-career",
})


def test_every_registered_source_has_typed_domain_and_provenance() -> None:
    assert len(SOURCES) > 0
    for sid, source in SOURCES.items():
        assert isinstance(source.domain, SourceDomain), f"{sid} missing SourceDomain"
        assert isinstance(source.provenance, SourceProvenance), f"{sid} missing SourceProvenance"


def test_audit_profile_admits_pr_bugfix_security_and_excludes_21_non_audit_sources() -> None:
    assert len(NON_AUDIT_SOURCES) == 21
    cfg = DataConfig.audit()
    assert cfg.profile == AUDIT_PROFILE
    assert cfg.adapter_visibility is AdapterVisibility.PUBLIC
    assert cfg.allowed_domains == AUDIT_ALLOWED_DOMAINS
    assert cfg.allowed_provenances == AUDIT_ALLOWED_PROVENANCES
    assert cfg.held_out_families == AUDIT_DEFAULT_HELD_OUT_FAMILIES

    audit = admitted_sources(cfg.licence, profile=AUDIT_PROFILE)
    audit_ids = {s.source_id for s in audit}

    # Excludes all 21 non-audit general, career, email, tool-calling, and chat sources.
    assert audit_ids.isdisjoint(NON_AUDIT_SOURCES), sorted(audit_ids & NON_AUDIT_SOURCES)

    # Admits at least one PR review source and at least two security/bug-fix sources.
    pr_sources = [s for s in audit if "pr_review" in s.domains]
    sec_or_bugfix = [s for s in audit if {"security", "bug_fix"} & set(s.domains)]
    assert len(pr_sources) >= 1
    assert len(sec_or_bugfix) >= 2

    expected_audit = {
        "bigcode/commitpackft",
        "qd-mutate/commitpackft",
        "code-search-net/code_search_net",
        "lappi/own-commits",
        "bharathvbcr/own-repositories",
        "zenodo/CodeReviewer",
        "nebius/SWE-rebench",
        "microsoft/llmail-inject-challenge",
        "deepset/prompt-injections",
        "Lakera/gandalf_ignore_instructions",
    }
    assert expected_audit <= audit_ids

    # Every audit-admitted source carries an audit domain tag.
    for s in audit:
        assert set(s.domains) & AUDIT_DOMAINS, s.source_id

    # Audit task families are discoverable and admitted under the audit profile.
    admitted_fams = {
        f.family_id for f in admitted_task_families(cfg.licence, profile=AUDIT_PROFILE)
    }
    for fid in AUDIT_TASK_FAMILIES:
        assert task_family_by_id(fid).family_id == fid
        assert fid in admitted_fams


@pytest.mark.parametrize(
    "source_id",
    [
        "n4ze3m/typed-decisions-synth",
        "nvidia/HelpSteer2",
        "nvidia/When2Call",
        "Team-ACE/ToolACE",
        "lappi/synth-email",
        "lappi/synth-form",
        "google/code_x_glue_cc_defect_detection",
        "nuprl/AgentPack",
    ],
)
def test_audit_profile_refuses_general_chat_unverified_synth_cuda_and_gated(source_id: str) -> None:
    admitted_ids = {s.source_id for s in admitted_sources(profile=AUDIT_PROFILE)}
    assert source_id not in admitted_ids
    report = refusal_report(profile=AUDIT_PROFILE)
    assert source_id in report
    assert len(report[source_id]) >= 1


def test_gated_and_refused_sources_stay_refused_in_audit_profile() -> None:
    defect = source_by_id("google/code_x_glue_cc_defect_detection")
    assert defect.declared_licence == "c-uda"
    assert defect.licence_policy.tier is LicenceTier.NEEDS_HUMAN_CALL

    agentpack = source_by_id("nuprl/AgentPack")
    assert agentpack.reachability is Reachability.GATED

    refused = refusal_report(profile=AUDIT_PROFILE)
    assert "nuprl/AgentPack" in refused
    assert any("gated" in r for r in refused["nuprl/AgentPack"])
    assert "google/code_x_glue_cc_defect_detection" in refused
    assert any("c-uda" in r for r in refused["google/code_x_glue_cc_defect_detection"])
    assert "microsoft/CodeReviewer" in refused
    assert any("not present on the declared host" in r for r in refused["microsoft/CodeReviewer"])


def test_synthetic_by_rule_requires_explicit_human_opt_in() -> None:
    assert classify("synthetic-by-rule").tier is LicenceTier.NEEDS_HUMAN_CALL
    with pytest.raises(LicenceRefused):
        admit_licence("synthetic-by-rule")

    # Source-specific opt-in works via admitted_sources_by_human.
    src_cfg = LicenceConfig(admitted_sources_by_human={"lappi/synth-email": "human ruling"})
    assert (
        admit_licence(
            "synthetic-by-rule", config=src_cfg, source_id="lappi/synth-email"
        ).licence_id
        == "synthetic-by-rule"
    )
    with pytest.raises(LicenceRefused):
        admit_licence("synthetic-by-rule", config=src_cfg, source_id="lappi/synth-jarvis")

    # Licence-level opt-in works via admitted_by_human.
    lic_cfg = LicenceConfig(admitted_by_human={"synthetic-by-rule": "human ruling"})
    assert (
        admit_licence_for(
            "synthetic-by-rule", config=lic_cfg, visibility=AdapterVisibility.PUBLIC
        ).licence_id
        == "synthetic-by-rule"
    )


def test_zenodo_codereviewer_and_swe_rebench_metadata_and_pins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cr = source_by_id("zenodo/CodeReviewer")
    assert cr.host == "zenodo"
    assert cr.declared_licence == "cc-by-4.0"
    assert cr.reachability is Reachability.LOADABLE
    assert "10.5281/zenodo.6900648" in cr.evidence
    assert len(cr.archive_sha256_pins) == 3
    expected_archives = {
        "Diff_Quality_Estimation.zip",
        "Code_Refinement.zip",
        "Comment_Generation.zip",
    }
    assert {name for name, _ in cr.archive_sha256_pins} == expected_archives
    for filename, pin in cr.archive_sha256_pins:
        assert pin != PENDING_SHA256_PIN, f"{filename} still carries PENDING_SHA256_PIN"
        assert len(pin) == 64 and all(c in "0123456789abcdef" for c in pin), (
            f"{filename} pin {pin!r} is not a 64-char lowercase hex sha256"
        )
    verify_archive_sha256_pins("zenodo/CodeReviewer", dict(cr.archive_sha256_pins))

    # Pending human fetch approval placeholders still refuse conversion.
    pending_cr = replace(
        cr,
        archive_sha256_pins=(("Diff_Quality_Estimation.zip", PENDING_SHA256_PIN),),
    )
    monkeypatch.setitem(SOURCES, "zenodo/CodeReviewer", pending_cr)
    with pytest.raises(ValueError, match="awaiting explicit human fetch approval"):
        verify_archive_sha256_pins("zenodo/CodeReviewer", {})

    swe = source_by_id("nebius/SWE-rebench")
    assert swe.host == "huggingface"
    assert swe.declared_licence == "cc-by-4.0"
    assert swe.reachability is Reachability.LOADABLE
    assert swe.per_row_licence_field is True


def test_verify_archive_sha256_pins_accepts_matching_hex_and_refuses_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_sha = "a" * 64
    pinned = replace(
        source_by_id("zenodo/CodeReviewer"),
        archive_sha256_pins=(("Diff_Quality_Estimation.zip", good_sha),),
    )
    monkeypatch.setitem(SOURCES, "zenodo/CodeReviewer", pinned)

    verify_archive_sha256_pins("zenodo/CodeReviewer", {"Diff_Quality_Estimation.zip": good_sha})
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_archive_sha256_pins("zenodo/CodeReviewer", {"Diff_Quality_Estimation.zip": "b" * 64})
    with pytest.raises(ValueError, match="missing archive digest"):
        verify_archive_sha256_pins("zenodo/CodeReviewer", {})

    # All three CodeReviewer archives pass once explicit human fetch approval records 64-char pins.
    all_three = tuple(
        (fname, f"{idx + 1}" * 64)
        for idx, (fname, _) in enumerate(source_by_id("zenodo/CodeReviewer").archive_sha256_pins)
    )
    pinned_all = replace(source_by_id("zenodo/CodeReviewer"), archive_sha256_pins=all_three)
    monkeypatch.setitem(SOURCES, "zenodo/CodeReviewer", pinned_all)
    verify_archive_sha256_pins("zenodo/CodeReviewer", dict(all_three))


def test_zenodo_codereviewer_archive_sha256_pin_verification_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = source_by_id("zenodo/CodeReviewer")
    assert src.archive_sha256_pins
    # #84 recorded the three archive digests, so the registered pins are no longer pending.
    assert all(pin != PENDING_SHA256_PIN for _, pin in src.archive_sha256_pins)

    # A pending pin must still be refused before any fetch/conversion, on disk as in memory
    # (#84's own pattern: the source is swapped for a copy carrying the placeholder).
    pending = replace(src, archive_sha256_pins=tuple(
        (name, PENDING_SHA256_PIN) for name, _ in src.archive_sha256_pins
    ))
    with monkeypatch.context() as m:
        m.setitem(SOURCES, "zenodo/CodeReviewer", pending)
        with pytest.raises(ValueError, match="awaiting explicit human fetch approval"):
            verify_archive_sha256_pins("zenodo/CodeReviewer", tmp_path)

    # Recorded valid pins pass when files match and fail on tamper or absence.
    overrides: dict[str, str] = {}
    for name, _ in src.archive_sha256_pins:
        payload = f"archive-bytes-{name}".encode()
        (tmp_path / name).write_bytes(payload)
        overrides[name] = hashlib.sha256(payload).hexdigest()

    verified = verify_archive_sha256_pins("zenodo/CodeReviewer", tmp_path, pins_override=overrides)
    assert verified == overrides

    # Corrupting one archive fails verification.
    first_name = src.archive_sha256_pins[0][0]
    (tmp_path / first_name).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_archive_sha256_pins("zenodo/CodeReviewer", tmp_path, pins_override=overrides)


def test_data_config_audit_profile_and_default_fingerprint_stability() -> None:
    default_cfg = DataConfig()
    assert default_cfg.profile == DEFAULT_PROFILE
    assert default_cfg.held_out_families == DEFAULT_HELD_OUT_FAMILIES
    assert "profile" not in default_cfg.fingerprint()

    audit_cfg = DataConfig.audit()
    assert audit_cfg.profile == AUDIT_PROFILE
    assert audit_cfg.held_out_families == AUDIT_DEFAULT_HELD_OUT_FAMILIES
    assert audit_cfg.fingerprint()["profile"] == AUDIT_PROFILE
    assert "swe.bug_fix_review" in audit_cfg.training_families
    assert "security.prompt_injection" in audit_cfg.training_families
    assert "career.jd_role_fit" not in audit_cfg.training_families
    assert "qa.answerability" not in audit_cfg.training_families

    # Selecting a non-audit family as holdout in audit profile is refused.
    with pytest.raises(ValueError, match="not otherwise admitted"):
        DataConfig(
            profile=AUDIT_PROFILE,
            held_out_families=("code.language_id", "qa.answerability"),
        )

    # Unknown profile is refused.
    with pytest.raises(ValueError, match="unknown source profile"):
        DataConfig(profile="nonexistent")
    with pytest.raises(ValueError, match="unknown source profile"):
        admitted_sources(profile="nonexistent")

    # Audit task families resolve through task_family_by_id and admitted_task_families.
    assert task_family_by_id("pr.diff_quality").source_id == "zenodo/CodeReviewer"
    assert task_family_by_id("swe.bug_fix_review").source_id == "nebius/SWE-rebench"
    assert task_family_by_id("security.vuln_triage").source_id == "bigcode/commitpackft"
    assert task_family_by_id("security.severity_triage").source_id == "bigcode/commitpackft"
    audit_fams = {f.family_id for f in admitted_task_families(profile=AUDIT_PROFILE)}
    assert {
        "pr.diff_quality",
        "swe.bug_fix_review",
        "security.prompt_injection",
        "security.vuln_triage",
        "security.severity_triage",
    } <= audit_fams


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Apache License 2.0", "apache-2.0"),
        ('BSD 3-Clause "New" or "Revised" License', "bsd-3-clause"),
        ('BSD 2-Clause "Simplified" License', "bsd-2-clause"),
        ("BSD 3-Clause License", "bsd-3-clause"),
        ("ISC License", "isc"),
        ("CC0 1.0 Universal", "cc0-1.0"),
        ("Creative Commons Zero v1.0 Universal", "cc0-1.0"),
    ],
)
def test_swe_rebench_permissive_display_name_aliases_are_allowed(raw: str, expected: str) -> None:
    assert normalise_licence(raw) == expected
    policy = classify(raw)
    assert policy.licence_id == expected
    assert policy.tier is LicenceTier.ALLOW


@pytest.mark.parametrize(
    "raw",
    [
        "BSD License",
        "BSD",
        'BSD 4-Clause "Original" or "Old" License',
        "Mozilla Public License 2.0",
        "GPL-3.0",
    ],
)
def test_ambiguous_or_copyleft_display_names_remain_refused(raw: str) -> None:
    assert classify(raw).tier is LicenceTier.NEEDS_HUMAN_CALL


def test_public_adapter_visibility_still_blocks_share_alike_for_audit_builds() -> None:
    with pytest.raises(LicenceRefused):
        admit_licence_for("cc-by-sa-4.0", visibility=AdapterVisibility.PUBLIC)
    assert (
        admit_licence_for("cc-by-4.0", visibility=AdapterVisibility.PUBLIC).tier
        is LicenceTier.ALLOW
    )


def test_manifest_records_domain_provenance_and_opt_ins_outside_hashed_body(
    tmp_path: Path,
) -> None:
    corpus = small_corpus()
    legacy_cfg = DataConfig.legacy_v5()
    mixture = build_mixture(corpus, config=legacy_cfg)
    report = dedupe(list(mixture.rows), config=legacy_cfg)
    split_report = split(report, config=legacy_cfg)
    manifests = build_manifests(
        config=legacy_cfg, mixture=mixture, dedupe_report=report, split_report=split_report
    )
    train_m = manifests["train"]
    assert train_m.entries
    for entry in train_m.entries:
        src = source_by_id(entry.source_id)
        assert entry.domain == src.domain.value
        assert entry.provenance == src.provenance.value

    # domain/provenance and admitted_sources_by_human stay outside hashed_body().
    hashed = train_m.hashed_body()
    assert "admitted_sources_by_human" not in hashed
    for e_dict in hashed["entries"]:
        assert "domain" not in e_dict
        assert "provenance" not in e_dict

    # Round-trip through JSON preserves domain, provenance, and data_snapshot_hash.
    out_path = tmp_path / "train.json"
    train_m.write(out_path)
    loaded = Manifest.read(out_path)
    assert loaded.snapshot_hash() == train_m.snapshot_hash()
    assert data_snapshot_hash(manifests) == data_snapshot_hash({**manifests, "train": loaded})
    assert loaded.entries[0].domain == train_m.entries[0].domain
    assert loaded.entries[0].provenance == train_m.entries[0].provenance


def test_default_profile_excludes_audit_only_sources() -> None:
    default_ids = {s.source_id for s in admitted_sources(profile=DEFAULT_PROFILE)}
    for audit_only in (
        "zenodo/CodeReviewer",
        "nebius/SWE-rebench",
        "microsoft/llmail-inject-challenge",
        "deepset/prompt-injections",
        "Lakera/gandalf_ignore_instructions",
    ):
        assert audit_only not in default_ids


def test_production_rewriters_use_admit_licence_for_not_bare_admit_licence() -> None:
    """AST guard: production rewriters must enforce adapter_visibility via admit_licence_for."""
    pkg = Path(__file__).resolve().parents[1] / "qd_data"
    for name in ("mixture.py", "general.py", "decisions.py"):
        tree = ast.parse((pkg / name).read_text(encoding="utf-8"), filename=name)
        bare_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "admit_licence"
        ]
        assert bare_calls == [], f"{name} calls bare admit_licence at lines {bare_calls}"
