"""End-to-end tests for domain, synthetic-provenance, and adapter visibility gates.

Covers:
- Typed ``SourceDomain`` and ``SourceProvenance`` on every registered ``Source``.
- Default PR/code-audit ``DataConfig`` excluding non-audit domains and unverified synthetic
  sources without explicit human opt-in.
- Refusal of ``cc-by-4.0``, ``cc-by-sa-3.0``, ``cc-by-sa-4.0``, and ``research-only`` during
  public-adapter mixture/rewriter builds, while permitting them for explicit private builds.
- ``synthetic-by-rule`` requiring explicit provenance admission rather than global ``ALLOW``.
- AST verification that zero production rewriters in ``mixture.py``, ``general.py``, or
  ``decisions.py`` call visibility-unaware ``admit_licence``.
- Manifest recording of per-entry ``domain`` and ``provenance`` plus ``admitted_sources_by_human``
  outside ``hashed_body`` (preserving legacy ``data_snapshot_hash`` digests).
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest
from data_fixtures import commitpackft_row, small_corpus

from qd_data.config import (
    DEFAULT_HELD_OUT_FAMILIES,
    DataConfig,
)
from qd_data.decisions import TypedDecisionRow, pool_data_config
from qd_data.dedupe import dedupe
from qd_data.errors import LicenceRefused
from qd_data.licences import (
    LICENCE_POLICY,
    AdapterVisibility,
    LicenceConfig,
    LicenceTier,
    admit_licence_for,
)
from qd_data.loaders import SourceUnavailableRefusal
from qd_data.manifest import Manifest, build_manifests
from qd_data.mixture import build_mixture
from qd_data.sources import (
    ALL_SOURCE_DOMAINS,
    ALL_SOURCE_PROVENANCES,
    PR_AUDIT_ALLOWED_DOMAINS,
    PR_AUDIT_ALLOWED_PROVENANCES,
    SOURCES,
    SourceDomain,
    SourceProvenance,
    admitted_sources,
    source_by_id,
)
from qd_data.split import split


def test_every_registered_source_has_typed_domain_and_provenance() -> None:
    for source_id, src in SOURCES.items():
        assert isinstance(src.domain, SourceDomain), source_id
        assert isinstance(src.provenance, SourceProvenance), source_id


def test_default_pr_audit_config_excludes_non_audit_and_unverified_synthetic() -> None:
    cfg = DataConfig()
    assert cfg == DataConfig.pr_audit()
    assert cfg.adapter_visibility is AdapterVisibility.PUBLIC
    assert cfg.allowed_domains == PR_AUDIT_ALLOWED_DOMAINS == frozenset({SourceDomain.CODE_AUDIT})
    assert cfg.allowed_provenances == PR_AUDIT_ALLOWED_PROVENANCES
    assert set(cfg.held_out_families) == set(DEFAULT_HELD_OUT_FAMILIES)

    admitted_ids = {
        s.source_id
        for s in admitted_sources(
            cfg.licence,
            visibility=cfg.adapter_visibility,
            allowed_domains=cfg.allowed_domains,
            allowed_provenances=cfg.allowed_provenances,
        )
    }
    # Code-audit, public-safe, non-synthetic sources are admitted by default.
    assert {
        "bigcode/commitpackft",
        "qd-mutate/commitpackft",
        "code-search-net/code_search_net",
        "lappi/own-commits",
        "bharathvbcr/own-repositories",
    } <= admitted_ids

    # Non-audit domains and unverified synthetic sources are excluded by default.
    for excluded in (
        "clinc/clinc_oos",
        "rajpurkar/squad_v2",
        "cais/mmlu",
        "nvidia/HelpSteer2",
        "n4ze3m/typed-decisions-synth",
        "Team-ACE/ToolACE",
        "Mapika/decider/teacher_data",
        "lappi/synth-tools",
        "lappi/synth-career",
        "tals/vitaminc",
    ):
        assert excluded not in admitted_ids, f"{excluded} must not be admitted by PR audit default"


def test_build_mixture_refuses_non_audit_domain_and_unverified_synthetic_by_default() -> None:
    cfg = DataConfig()
    clinc_rows = {"clinc/clinc_oos": [{"text": "set a timer", "intent": 0}]}
    with pytest.raises(SourceUnavailableRefusal, match="domain 'intent_routing'"):
        build_mixture(clinc_rows, config=cfg)

    synth_row = TypedDecisionRow(
        example_id="synth:tools:1",
        source_id="lappi/synth-tools",
        family_id="apps.tool_select",
        stratum="apps.tool_select/s/choice",
        group_key="g1",
        licence="synthetic-by-rule",
        split="train",
        context="Check arguments",
        slot_name="answer",
        options=("valid", "invalid"),
        gold_option="valid",
        gold_noul=False,
        label_basis="hard",
    )
    with pytest.raises((LicenceRefused, SourceUnavailableRefusal)):
        build_mixture({"lappi/synth-tools": [synth_row]}, config=cfg)


def test_public_mixture_refuses_cc_by_4_and_by_sa_at_rewrite_time() -> None:
    # A commitpackft row carrying cc-by-4.0 or cc-by-sa-* must be refused on a public build
    # by admit_licence_for during rewriting, even though the source is code_audit / human_curated.
    for restricted in ("cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0"):
        row = dataclasses.replace(commitpackft_row(1), licence=restricted)
        result = build_mixture(
            {"bigcode/commitpackft": [row]},
            config=DataConfig(adapter_visibility=AdapterVisibility.PUBLIC),
            families=["code.language_id"],
        )
        assert len(result.rows) == 0
        assert result.refusals["bigcode/commitpackft"][f"licence:{restricted}"] == 1

    # Under PRIVATE visibility, cc-by-4.0 and cc-by-sa-4.0 are admitted.
    for allowed_private in ("cc-by-4.0", "cc-by-sa-4.0"):
        row = dataclasses.replace(commitpackft_row(2), licence=allowed_private)
        result = build_mixture(
            {"bigcode/commitpackft": [row]},
            config=DataConfig(adapter_visibility=AdapterVisibility.PRIVATE),
            families=["code.language_id"],
        )
        assert len(result.rows) == 1
        assert result.rows[0].licence_id == allowed_private


def test_synthetic_by_rule_requires_opt_in_and_private_workflow_succeeds() -> None:
    assert LICENCE_POLICY["synthetic-by-rule"].tier is LicenceTier.NEEDS_HUMAN_CALL
    assert "synthetic-provenance" in LICENCE_POLICY["synthetic-by-rule"].obligations

    with pytest.raises(LicenceRefused, match="synthetic-by-rule"):
        admit_licence_for("synthetic-by-rule", visibility=AdapterVisibility.PRIVATE)

    synth_row = TypedDecisionRow(
        example_id="synth:tools:1",
        source_id="lappi/synth-tools",
        family_id="apps.tool_select",
        stratum="apps.tool_select/s/choice",
        group_key="g1",
        licence="synthetic-by-rule",
        split="train",
        context="Check tool arguments for safety",
        slot_name="answer",
        options=("valid", "invalid"),
        gold_option="valid",
        gold_noul=False,
        label_basis="hard",
    )
    # Explicit private opt-in admits lappi/synth-tools end-to-end.
    cfg = dataclasses.replace(
        DataConfig.legacy_v5(),
        adapter_visibility=AdapterVisibility.PRIVATE,
        allowed_domains=ALL_SOURCE_DOMAINS,
        allowed_provenances=ALL_SOURCE_PROVENANCES,
        licence=LicenceConfig(
            admitted_sources_by_human={
                "lappi/synth-tools": "approved for private internal evaluation"
            }
        ),
    )
    mixture = build_mixture(
        {"lappi/synth-tools": [synth_row]},
        config=cfg,
        families=["apps.tool_select"],
    )
    assert len(mixture.rows) == 1
    assert mixture.rows[0].licence_id == "synthetic-by-rule"

    # Existing pool_data_config() also succeeds for private pool workflows.
    pool_mix = build_mixture(
        {"lappi/synth-tools": [synth_row]},
        config=pool_data_config(),
        families=["apps.tool_select"],
    )
    assert len(pool_mix.rows) == 1


def test_zero_production_rewriters_call_visibility_unaware_admit_licence() -> None:
    qd_data_dir = Path(__file__).resolve().parents[1] / "qd_data"
    for filename in ("mixture.py", "general.py", "decisions.py"):
        tree = ast.parse((qd_data_dir / filename).read_text(encoding="utf-8"))
        direct_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id == "admit_licence")
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "admit_licence")
            )
        ]
        assert direct_calls == [], f"{filename} still calls admit_licence at lines {direct_calls}"


def test_manifest_records_domain_provenance_and_opt_ins_outside_hashed_body(
    tmp_path: Path,
) -> None:
    cfg = dataclasses.replace(
        DataConfig.legacy_v5(),
        licence=LicenceConfig(
            admitted_sources_by_human={"allenai/ai2_arc": "human reviewed opt-in"}
        ),
    )
    corpus = small_corpus(24)
    mixture = build_mixture(corpus, config=cfg)
    dedupe_report = dedupe(list(mixture.rows), config=cfg)
    split_report = split(dedupe_report, config=cfg)
    manifests = build_manifests(
        config=cfg,
        mixture=mixture,
        dedupe_report=dedupe_report,
        split_report=split_report,
        adapter_visibility="private",
    )
    train = manifests["train"]
    assert train.entries
    for entry in train.entries:
        src = source_by_id(entry.source_id)
        assert entry.domain == src.domain.value
        assert entry.provenance == src.provenance.value
        hashed = entry.hashed_body()
        assert "domain" not in hashed
        assert "provenance" not in hashed

    payload = train.to_json()
    assert payload["admitted_sources_by_human"] == {"allenai/ai2_arc": "human reviewed opt-in"}
    assert "admitted_sources_by_human" not in train.hashed_body()
    assert payload["entries"][0]["domain"] == train.entries[0].domain
    assert payload["entries"][0]["provenance"] == train.entries[0].provenance

    manifest_path = tmp_path / "train.json"
    train.write(manifest_path)
    round_tripped = Manifest.read(manifest_path)
    assert round_tripped.entries[0].domain == train.entries[0].domain
    assert round_tripped.entries[0].provenance == train.entries[0].provenance
    assert round_tripped.admitted_sources_by_human == train.admitted_sources_by_human
    assert round_tripped.snapshot_hash() == train.snapshot_hash()
