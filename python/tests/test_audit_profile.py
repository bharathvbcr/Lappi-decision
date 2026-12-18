"""Tests for provenance/domain gates, the explicit ``audit`` profile, and surveyed corpora."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pytest
from data_fixtures import small_corpus

from qd_data.config import AUDIT_DEFAULT_HELD_OUT_FAMILIES, DataConfig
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


def test_every_registered_source_has_typed_domain_and_provenance() -> None:
    assert len(SOURCES) > 0
    for sid, source in SOURCES.items():
        assert isinstance(source.domain, SourceDomain), f"{sid} missing SourceDomain"
        assert isinstance(source.provenance, SourceProvenance), f"{sid} missing SourceProvenance"


def test_audit_profile_admits_permissive_code_audit_and_security_corpora() -> None:
    cfg = DataConfig.audit()
    assert cfg.profile == AUDIT_PROFILE
    assert cfg.adapter_visibility is AdapterVisibility.PUBLIC
    assert cfg.allowed_domains == AUDIT_ALLOWED_DOMAINS
    assert cfg.allowed_provenances == AUDIT_ALLOWED_PROVENANCES
    assert cfg.held_out_families == AUDIT_DEFAULT_HELD_OUT_FAMILIES

    admitted_ids = {s.source_id for s in admitted_sources(cfg.licence, profile=AUDIT_PROFILE)}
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
    assert expected_audit <= admitted_ids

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


def test_cuda_and_agentpack_status_preserved() -> None:
    defect = source_by_id("google/code_x_glue_cc_defect_detection")
    assert defect.declared_licence == "c-uda"
    assert defect.licence_policy.tier is LicenceTier.NEEDS_HUMAN_CALL

    agentpack = source_by_id("nuprl/AgentPack")
    assert agentpack.reachability is Reachability.GATED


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


@pytest.mark.parametrize(
    ("raw", "expected_id"),
    [
        ("Apache License 2.0", "apache-2.0"),
        ('BSD 3-Clause "New" or "Revised" License', "bsd-3-clause"),
        ('BSD 2-Clause "Simplified" License', "bsd-2-clause"),
        ("ISC License", "isc"),
        ("Creative Commons Zero v1.0 Universal", "cc0-1.0"),
        ("CC0 1.0 Universal", "cc0-1.0"),
    ],
)
def test_swe_rebench_unambiguous_permissive_aliases_resolve_to_allow(
    raw: str, expected_id: str
) -> None:
    assert normalise_licence(raw) == expected_id
    policy = classify(raw)
    assert policy.licence_id == expected_id
    assert policy.tier is LicenceTier.ALLOW


@pytest.mark.parametrize(
    "ambiguous",
    ["BSD", "BSD License", 'BSD 4-Clause "Original" or "Old" License'],
)
def test_swe_rebench_ambiguous_licences_remain_refused(ambiguous: str) -> None:
    assert classify(ambiguous).tier is LicenceTier.NEEDS_HUMAN_CALL


def test_zenodo_codereviewer_archive_sha256_pin_verification(tmp_path: Path) -> None:
    src = source_by_id("zenodo/CodeReviewer")
    assert src.archive_sha256_pins
    assert all(pin == PENDING_SHA256_PIN for _, pin in src.archive_sha256_pins)

    # Default pending pins must be refused before any fetch/conversion.
    with pytest.raises(ValueError, match="not a recorded lowercase sha256"):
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
