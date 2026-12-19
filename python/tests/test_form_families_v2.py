"""The registration-2 families (lane E's generator, ruling 2026-12-04 D1/D5), through the loader.

``form.field_select``, ``form.field_input``, ``career.skill_pick`` and
``career.bullet_relevance`` are produced by ``qd-prep synth --kind form``
(``crates/qd-prep/src/synth_form.rs``). They must be
registered here (family, source, description) or no pool row of theirs can be loaded; and a row
of each must render through the shard builder with its gold, abstain rows included.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_shards as ts

from qd_data.config import DataConfig
from qd_data.decisions import pool_data_config, rewrite_typed_decision
from qd_data.dedupe import dedupe
from qd_data.loaders import TypedDecisionRow
from qd_data.manifest import build_manifests
from qd_data.mixture import build_mixture
from qd_data.schema import ChoiceSlot
from qd_data.sources import DECISION_FAMILIES, TASK_FAMILIES, source_by_id
from qd_data.split import split
from qd_train.shards import write_shards

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "lappi/synth-form"
FAMILIES = {
    "form.field_select": ("option", ["Bachelor's degree", "Master's degree", "PhD"], 1),
    "form.field_input": ("answer", ["Seattle, WA", "Austin, TX", "Denver, CO"], 0),
    "career.skill_pick": ("skill", ["Rust", "Go", "Python"], 2),
    "career.bullet_relevance": ("relevance", ["relevant", "partial", "irrelevant"], 0),
}
#: Families whose rows can abstain (the generator's 'noul' rows).
ABSTAINS = ("form.field_input", "career.skill_pick")


def test_the_four_families_are_registered_to_the_form_source() -> None:
    by_family = {f: (s, d) for f, s, d in DECISION_FAMILIES}
    for family in FAMILIES:
        source, description = by_family[family]
        assert source == SOURCE
        assert description.strip() and description.endswith("?")
        assert TASK_FAMILIES[family].description == description
    assert len({by_family[f][1] for f in FAMILIES}) == len(FAMILIES), "descriptions are distinct"
    assert source_by_id(SOURCE).declared_licence == "synthetic-by-rule"


def test_the_registered_families_are_the_generators_families() -> None:
    """The Python registry and ``synth_form.rs`` name the same four families and one source."""
    rust = (ROOT / "crates/qd-prep/src/synth_form.rs").read_text()
    in_rust = set(re.findall(r'pub const \w+_FAMILY: &str = "([^"]+)";', rust))
    assert in_rust == set(FAMILIES)
    synth = (ROOT / "crates/qd-prep/src/synth.rs").read_text()
    assert f'pub const FORM_SOURCE: &str = "{SOURCE}";' in synth


def _row(family: str, i: int, *, noul: bool = False, split_name: str = "train") -> TypedDecisionRow:
    slot, options, gold = FAMILIES[family]
    return TypedDecisionRow(
        example_id=f"{family}:{split_name}{i}:{'noul' if noul else 'pick'}", source_id=SOURCE,
        family_id=family, stratum=f"{family}/{'noul' if noul else 'pick'}", split=split_name,
        group_key=f"g-{family}-{split_name}-{i}-{'n' if noul else 'p'}",
        licence="synthetic-by-rule",
        context=(
            f"Form field: field number {i} of {family}\n\n"
            f"Evidence {i} ({'no saved entry' if noul else 'saved entry'}): persona {i * 7919}."
        ),
        slot_name=slot, options=tuple(options),
        gold_option=None if noul else options[gold], gold_noul=noul, label_basis="by_construction",
    )


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_pool_row_becomes_a_choice_request_with_the_families_description(family: str) -> None:
    descriptions = {f: d for f, _, d in DECISION_FAMILIES}
    row = rewrite_typed_decision(
        _row(family, 0), family_id=family, index=0, config=pool_data_config()
    )
    (slot,) = row.request.slots
    assert isinstance(slot, ChoiceSlot)
    assert (slot.name, list(slot.options)) == (FAMILIES[family][0], FAMILIES[family][1])
    assert row.request.question == descriptions[family]
    assert row.gold[0].value == FAMILIES[family][1][FAMILIES[family][2]]
    noul = rewrite_typed_decision(
        _row(family, 1, noul=True), family_id=family, index=1,
        config=pool_data_config(),
    ) if family in ABSTAINS else None
    if noul is not None:
        assert noul.gold[0].is_noul and noul.gold[0].value is None


def test_every_family_renders_through_the_shard_builder_abstain_rows_included(
    tmp_path: Path,
) -> None:
    config = pool_data_config(DataConfig.legacy_v5())
    raw: list[TypedDecisionRow] = []
    for family in FAMILIES:
        for i in range(12):
            raw.append(_row(family, i))
            if family in ABSTAINS:
                raw.append(_row(family, i, noul=True))
        for i in range(4):
            raw.append(_row(family, i, split_name="val"))
    mixture = build_mixture({SOURCE: raw}, config=config, families=sorted(FAMILIES))
    report = dedupe(list(mixture.rows), config=config)
    split_report = split(report, config=config)
    manifests = build_manifests(
        config=config, mixture=mixture, dedupe_report=report, split_report=split_report,
    )
    path = tmp_path / "data" / "pool" / "train.json"
    # not_run: a handful of synthetic rows cannot show the near-duplicate split separates anything.
    manifests["train"].write(path, allow_not_run=True)
    train = tuple(split_report.rows_by_split["train"])
    assert {r.family_id for r in train} == set(FAMILIES)
    out = tmp_path / "shards"
    header = write_shards(
        path, train, out_dir=out, remap=ts.byte_remap(), tokenize=ts.byte_tokenize,
        token_offsets=ts.byte_offsets, config=config, repo_root=tmp_path,
        allow_not_run_snapshot=True, model_architecture="hybrid_gdn",
    )
    assert header.n_sequences == len(train)
    index = json.loads((out / "sequence_index.json").read_text())
    by_row = {r.row_id: r for r in train}
    kinds = {by_row[s["row_id"]].family_id for s in index["sequences"]}
    assert kinds == set(FAMILIES)
    assert any(r.gold[0].is_noul for r in train if r.family_id in ABSTAINS)
    assert int(np.load(out / "offsets.npy")[-1]) == header.total_tokens
