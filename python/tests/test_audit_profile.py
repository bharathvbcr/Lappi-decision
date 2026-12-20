"""Audit profile admission, domain tagging, archive sha256 pins, and SWE-rebench aliases."""

from __future__ import annotations

from dataclasses import replace

import pytest

from qd_data.config import (
    AUDIT_DEFAULT_HELD_OUT_FAMILIES,
    DEFAULT_HELD_OUT_FAMILIES,
    DataConfig,
)
from qd_data.errors import LicenceRefused
from qd_data.licences import (
    AdapterVisibility,
    LicenceTier,
    admit_licence_for,
    classify,
)
from qd_data.sources import (
    AUDIT_DOMAINS,
    AUDIT_PROFILE,
    DEFAULT_PROFILE,
    PENDING_SHA256_PIN,
    SOURCES,
    Reachability,
    admitted_sources,
    admitted_task_families,
    refusal_report,
    source_by_id,
    task_family_by_id,
    verify_archive_sha256_pins,
)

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


def test_audit_profile_admits_pr_bugfix_security_and_excludes_21_non_audit_sources() -> None:
    assert len(NON_AUDIT_SOURCES) == 21
    audit = admitted_sources(profile=AUDIT_PROFILE)
    audit_ids = {s.source_id for s in audit}

    # Excludes all 21 non-audit general, career, email, tool-calling, and chat sources.
    assert audit_ids.isdisjoint(NON_AUDIT_SOURCES), sorted(audit_ids & NON_AUDIT_SOURCES)

    # Admits at least one PR review source and at least two security/bug-fix sources.
    pr_sources = [s for s in audit if "pr_review" in s.domains]
    sec_or_bugfix = [s for s in audit if {"security", "bug_fix"} & set(s.domains)]
    assert len(pr_sources) >= 1
    assert len(sec_or_bugfix) >= 2

    assert {
        "zenodo/CodeReviewer",
        "nebius/SWE-rebench",
        "microsoft/llmail-inject-challenge",
        "deepset/prompt-injections",
        "Lakera/gandalf_ignore_instructions",
    } <= audit_ids

    # Every audit-admitted source carries an audit domain tag.
    for s in audit:
        assert set(s.domains) & AUDIT_DOMAINS, s.source_id


def test_zenodo_codereviewer_and_swe_rebench_metadata_and_pins() -> None:
    cr = source_by_id("zenodo/CodeReviewer")
    assert cr.host == "zenodo"
    assert cr.declared_licence == "cc-by-4.0"
    assert cr.reachability is Reachability.LOADABLE
    assert "10.5281/zenodo.6900648" in cr.evidence
    assert len(cr.archive_sha256_pins) == 3
    assert all(pin == PENDING_SHA256_PIN for _, pin in cr.archive_sha256_pins)

    # Pending human fetch approval pins refuse conversion.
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


def test_gated_and_refused_sources_stay_refused_in_audit_profile() -> None:
    refused = refusal_report(profile=AUDIT_PROFILE)
    assert "nuprl/AgentPack" in refused
    assert any("gated" in r for r in refused["nuprl/AgentPack"])
    assert "google/code_x_glue_cc_defect_detection" in refused
    assert any("c-uda" in r for r in refused["google/code_x_glue_cc_defect_detection"])
    assert "microsoft/CodeReviewer" in refused
    assert any("not present on the declared host" in r for r in refused["microsoft/CodeReviewer"])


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
