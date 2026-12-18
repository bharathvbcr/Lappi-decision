"""The seam: the pinned Python contract must equal the Rust source, field for field.

``python/qd_wire/contract.py`` is generated from ``crates/qd-runtime/src`` and never
hand-typed. These tests re-derive it and assert equality, so the day the XLANG-RS
lane renames ``backend`` or adds a refusal, a **Python** test fails naming it —
rather than Python silently parsing an envelope shape that no longer exists.

That is the whole lesson of ``GAP-RT-WIRE-CONTEXT-ENCODING`` and
``GAP-SCHEMA-LABEL-SET-HASH-TWO-MEANINGS``: a contract two lanes *read* drifts; a
contract two lanes *execute* cannot.

When the Rust tree is absent (an installed wheel, a partial checkout), the check is
recorded as ``NotRun`` with a reason and the test says so in its skip message. It
is never reported as a pass.
"""

from __future__ import annotations

import pytest

from qd_train.tristate import NotRun, Ran
from qd_wire import contract
from qd_wire.rust_source import (
    RustSourceMissing,
    derive_contract,
    extract_enum_variants,
    rust_src_dir,
    snake_case,
)


def _derived_or_not_run():
    """Re-derive the contract, or a ``NotRun`` naming why it could not be read."""
    try:
        src = rust_src_dir()
    except RustSourceMissing as exc:
        return NotRun(reason=str(exc))
    return derive_contract(src)


@pytest.fixture(scope="module")
def derived():
    result = _derived_or_not_run()
    if isinstance(result, NotRun):
        pytest.skip(f"NOT RUN — {result.reason}")
    return result


def test_the_rust_tree_is_reachable_or_the_check_is_recorded_as_not_run():
    """The tri-state itself: absence must not be indistinguishable from agreement."""
    result = _derived_or_not_run()
    if isinstance(result, NotRun):
        assert not hasattr(result, "passed"), (
            "NotRun grew a `passed` attribute; an unread contract would then render "
            "identically to one that matched"
        )
        pytest.skip(f"NOT RUN — {result.reason}")
    state = Ran(passed=True, detail="crates/qd-runtime/src was read and parsed")
    assert state.passed


def test_struct_fields_match_the_rust_definitions(derived):
    assert derived["structs"] == contract.STRUCT_FIELDS, (
        "python/qd_wire/contract.py::STRUCT_FIELDS no longer matches "
        "crates/qd-runtime/src/schema.rs. Regenerate with "
        "`PYTHONPATH=python python -m qd_wire.rust_source` and update the parser for "
        "whatever moved — this is the field-level drift the golden corpus exists to catch."
    )


def test_every_refusal_kind_and_its_fields_match(derived):
    assert derived["refusal_kinds"] == contract.REFUSAL_KINDS, (
        "the refusal vocabulary changed in crates/qd-runtime/src/refusal.rs. A caller "
        "branches on `refusal.kind`, so an added, removed or retyped variant is a "
        "wire change, not an internal one."
    )


def test_every_backend_error_kind_and_its_fields_match(derived):
    assert derived["backend_error_kinds"] == contract.BACKEND_ERROR_KINDS


def test_the_status_discriminant_and_its_three_variants_match(derived):
    assert derived["status_tags"] == contract.STATUS_TAGS


def test_the_scalar_tables_match(derived):
    assert tuple(derived["hash_kinds"]) == contract.HASH_KINDS
    assert tuple(derived["supported_schema_versions"]) == contract.SUPPORTED_SCHEMA_VERSIONS
    assert tuple(derived["slot_kinds"]) == contract.SLOT_KINDS
    assert tuple(derived["routes"]) == contract.ROUTES


def test_the_slot_name_cap_is_one_number_on_both_sides(derived):
    """The running pin for ``GAP-RT-SLOT-NAME-UNCAPPED``.

    A per-field cap is only a cap if every reader of the field enforces the same number. Before
    this, a slot name had no cap anywhere and ``wire::PayloadBudget.total()`` was documented as a
    lower bound because of it. The cap now exists on the request (``wire::parse_slot``), on the
    prompt (``render::slot_suffix``) and on both readers of the answer map
    (``schema.rs::deserialize_slot_map`` and ``qd_wire.answer.check_slot_name``).

    This test is what keeps them one number rather than four copies of one number, in the same way
    ``ESCAPE_WORST_CASE_GROWTH`` and ``HEX_ESCAPED`` are pinned: the Python value is re-derived
    from the Rust source on every run and compared, so editing the Rust constant alone fails here
    naming both values.
    """
    assert derived["max_slot_name_bytes"] == contract.MAX_SLOT_NAME_BYTES, (
        "crates/qd-runtime/src/schema.rs::MAX_SLOT_NAME_BYTES is "
        f"{derived['max_slot_name_bytes']} but qd_wire.contract pins "
        f"{contract.MAX_SLOT_NAME_BYTES}. Regenerate with "
        "`PYTHONPATH=python python -m qd_wire.rust_source`. Until they agree, the two lanes "
        "refuse different requests — GAP-RT-SLOT-NAME-UNCAPPED."
    )


def test_the_cap_extractor_cannot_answer_with_a_default(derived):
    """An extractor that returned 0 or None on a miss would make the pin above vacuous.

    The equality test cannot tell "both sides say 256" from "both sides say nothing", which is the
    failure mode that let ``GAP-RT-WIRE-CONTEXT-ENCODING`` survive two green suites. So the
    extractor must raise on a constant it cannot find, and the value must be a positive integer.
    """
    from qd_wire.rust_source import RustParseError, extract_const_usize

    assert isinstance(derived["max_slot_name_bytes"], int)
    assert derived["max_slot_name_bytes"] > 0

    with pytest.raises(RustParseError, match="not found"):
        extract_const_usize("// nothing here\n", "MAX_SLOT_NAME_BYTES")
    # A `usize` is required: the cap is a byte count and a `u32` or `&[u32]` spelling would be a
    # different declaration that this extractor must not silently accept.
    with pytest.raises(RustParseError, match="not found"):
        extract_const_usize("pub const MAX_SLOT_NAME_BYTES: u32 = 256;\n", "MAX_SLOT_NAME_BYTES")
    assert extract_const_usize("pub const X: usize = 1_572_864;\n", "X") == 1572864


def test_the_extractor_refuses_to_answer_with_nothing():
    """An extractor that returns ``{}`` on a parse failure would make every test above pass.

    Three distinct failure modes, because they take three different exits. A mutation
    run caught this: the "declaration not found" case alone left the *empty body* guard
    — the one that matters, since a body that parses to nothing is what a silent
    regex drift produces — completely unexercised.
    """
    from qd_wire.rust_source import RustParseError, extract_struct_fields

    with pytest.raises(RustParseError, match="declaration not found"):
        extract_enum_variants("// nothing here\n", "Refusal")

    with pytest.raises(RustParseError, match="parsed zero variants"):
        extract_enum_variants("pub enum Refusal {\n    // all gone\n}\n", "Refusal")

    with pytest.raises(RustParseError, match="parsed zero fields"):
        extract_struct_fields("pub struct AnswerEnvelope {\n}\n", "AnswerEnvelope")


def test_the_extractor_found_a_plausible_number_of_kinds(derived):
    """A parse that silently matched one variant would satisfy every equality above.

    ``docs/schema-api.md`` says the answer side leaves "refusal identifiers for the
    other 32 conditions" unspecified beyond its table of four, so a table of 36 is
    the number the document implies. The floor is asserted rather than the exact
    count, which would make every new refusal a two-line edit here.
    """
    assert len(derived["refusal_kinds"]) >= 30, derived["refusal_kinds"]
    assert len(derived["backend_error_kinds"]) >= 10, derived["backend_error_kinds"]


def test_serde_snake_case_is_reproduced_exactly():
    """The tag on the wire is serde's rename, not Python's idea of snake_case.

    ``ContextNotBase64`` is the case that separates the two: an implementation that
    splits before digit runs yields ``context_not_base_64`` and every refusal of
    that kind would be read as unknown.
    """
    assert snake_case("ContextNotBase64") == "context_not_base64"
    assert snake_case("ContextNotUtf8") == "context_not_utf8"
    assert snake_case("HashMismatch") == "hash_mismatch"
    assert snake_case("EmptySlots") == "empty_slots"
    assert snake_case("RegisteredRouteSpanUnsupported") == "registered_route_span_unsupported"


def test_kind_and_the_serde_tag_are_cross_checked_inside_the_rust(derived):
    """``Refusal::kind()`` and ``#[serde(rename_all)]`` are two declarations.

    :func:`derive_contract` refuses to build a table when they disagree, so reaching
    this assertion at all is the evidence. The table's keys are then known to be the
    strings that actually appear on the wire.
    """
    for kind in derived["refusal_kinds"]:
        assert kind == kind.lower()
        assert " " not in kind


# -- serde(skip): a field serde never writes or reads is not on the wire ------------------------
#
# The oracle answers "what is on the wire". A field marked with the both-directions
# `#[serde(skip)]` is neither serialized nor deserialized, so it is not part of the contract;
# every other serde field attribute leaves the field on the wire in at least one direction and it
# is kept. A field attribute the derivation cannot judge is a loud failure naming the struct and
# the field, never a silent keep or drop.


def _fields(body: str, name: str = "A") -> dict[str, str]:
    from qd_wire.rust_source import extract_struct_fields

    return extract_struct_fields(f"pub struct {name} {{\n{body}\n}}\n", name)


def test_a_serde_skip_field_is_not_on_the_wire():
    body = "    pub a: u32,\n    #[serde(skip)]\n    pub b: Option<Vec<f64>>,"
    assert _fields(body) == {"a": "u32"}


def test_serde_skip_is_read_in_a_combined_list_with_any_whitespace_and_on_the_fields_own_line():
    for attr in (
        "#[serde( skip )]",
        "#[serde(default, skip)]",
        "#[serde(skip,default)]",
        '#[serde(\n        rename = "x",\n        skip\n    )]',
    ):
        assert _fields(f"    pub a: u32,\n    {attr}\n    pub b: f64,") == {"a": "u32"}, attr
    assert _fields("    pub a: u32,\n    #[serde(skip)] pub b: f64,") == {"a": "u32"}


def test_one_directional_and_other_serde_attributes_keep_the_field():
    want = {"a": "u32", "b": "Option<f64>"}
    for attr in (
        '#[serde(skip_serializing_if = "Option::is_none")]',
        "#[serde(skip_serializing)]",
        "#[serde(skip_deserializing)]",
        "#[serde(default)]",
        '#[serde(rename = "skip")]',
        "#[serde(flatten)]",
        '#[serde(default, skip_serializing_if = "Option::is_none")]',
        '#[serde(deserialize_with = "skip")]',
    ):
        assert _fields(f"    pub a: u32,\n    {attr}\n    pub b: Option<f64>,") == want, attr


def test_a_field_with_several_attributes_is_dropped_only_when_one_of_them_is_skip():
    kept = "    #[serde(default)]\n    #[allow(dead_code)]\n    pub b: f64,"
    assert _fields("    pub a: u32,\n" + kept) == {"a": "u32", "b": "f64"}
    dropped = '    #[serde(default)]\n    #[serde(rename = "x", skip)]\n    pub b: f64,'
    assert _fields("    pub a: u32,\n" + dropped) == {"a": "u32"}


def test_skip_on_another_structs_field_in_the_same_file_does_not_touch_this_one():
    from qd_wire.rust_source import extract_struct_fields

    src = (
        "pub struct B {\n    pub x: u32,\n    #[serde(skip)]\n    pub b: f64,\n}\n"
        "pub struct A {\n    pub a: u32,\n    pub b: f64,\n}\n"
    )
    assert extract_struct_fields(src, "A") == {"a": "u32", "b": "f64"}
    assert extract_struct_fields(src, "B") == {"x": "u32"}


def test_a_field_attribute_the_derivation_cannot_judge_is_a_loud_failure_naming_struct_and_field():
    from qd_wire.rust_source import RustParseError

    for attr in (
        "#[serde(frobnicate)]",
        "#[serde(skip = 1)]",
        "#[serde]",
        "#[cfg(test)]",
        "#[cfg_attr(test, serde(skip))]",
        "#[serde(skip",
    ):
        with pytest.raises(RustParseError, match=r"struct A.*\bb\b"):
            _fields(f"    pub a: u32,\n    {attr}\n    pub b: f64,")


def test_the_real_slot_answer_is_its_five_wire_fields(derived):
    """Lane H's in-process `option_probabilities` (`#[serde(skip)]`) is not on the wire.

    The Rust side pins the same five keys on a serialized answer that carries probabilities:
    crates/qd-runtime/tests/jev_http.rs,
    `the_probability_sidecar_is_not_serialized_and_not_read_back`.
    """
    assert derived["structs"]["SlotAnswer"] == contract.STRUCT_FIELDS["SlotAnswer"]
    assert set(derived["structs"]["SlotAnswer"]) == {
        "value",
        "conformal_set",
        "score",
        "noul",
        "degraded",
    }


# -- serde(skip) on an enum variant's fields: the same rule as a struct's ------------------------
#
# A struct variant's fields (`Refusal::SlotNotDeclared { slot: String }`) are wire fields exactly as
# a struct's are, so they are judged by the same rule: only the bare both-directions
# `#[serde(skip)]` takes one off the wire, every other serde field attribute keeps it, and an
# attribute the derivation cannot judge is a loud failure naming the enum, the variant and the
# field. A variant-level `#[error(..)]` (thiserror's display text) is inert; any other
# variant-level attribute is loud, since a serde one there can rename or drop the variant's tag.


def _variants(body: str, name: str = "E") -> dict[str, dict[str, str]]:
    from qd_wire.rust_source import extract_enum_variants

    return extract_enum_variants(f"pub enum {name} {{\n{body}\n}}\n", name)


def test_a_serde_skip_field_of_a_variant_is_not_on_the_wire():
    body = "    V {\n        a: u32,\n        #[serde(skip)]\n        b: Option<Vec<f64>>,\n    },"
    assert _variants(body) == {"V": {"a": "u32"}}


def test_variant_skip_is_read_in_a_combined_list_with_any_whitespace_and_on_the_fields_own_line():
    for attr in (
        "#[serde( skip )]",
        "#[serde(default, skip)]",
        "#[serde(skip,default)]",
        '#[serde(\n            rename = "x",\n            skip\n        )]',
    ):
        body = f"    V {{\n        a: u32,\n        {attr}\n        b: f64,\n    }},"
        assert _variants(body) == {"V": {"a": "u32"}}, attr
    assert _variants("    V { a: u32, #[serde(skip)] b: f64 },") == {"V": {"a": "u32"}}


def test_one_directional_and_other_serde_attributes_keep_a_variant_field():
    want = {"V": {"a": "u32", "b": "Option<f64>"}}
    for attr in (
        '#[serde(skip_serializing_if = "Option::is_none")]',
        "#[serde(skip_serializing)]",
        "#[serde(skip_deserializing)]",
        "#[serde(default)]",
        '#[serde(rename = "skip")]',
        "#[serde(flatten)]",
        '#[serde(default, skip_serializing_if = "Option::is_none")]',
        '#[serde(deserialize_with = "skip")]',
        "#[allow(dead_code)]",
    ):
        body = f"    V {{\n        a: u32,\n        {attr}\n        b: Option<f64>,\n    }},"
        assert _variants(body) == want, attr
        assert _variants(f"    V {{ a: u32, {attr} b: Option<f64> }},") == want, attr


def test_a_variant_field_with_several_attributes_is_dropped_only_when_one_of_them_is_skip():
    head = "    V {\n        a: u32,\n        #[serde(default)]\n"
    kept = head + "        #[allow(dead_code)]\n        b: f64,\n    },"
    assert _variants(kept) == {"V": {"a": "u32", "b": "f64"}}
    dropped = head + '        #[serde(rename = "x", skip)]\n        b: f64,\n    },'
    assert _variants(dropped) == {"V": {"a": "u32"}}


def test_skip_on_another_variants_field_does_not_touch_this_one_and_unit_and_tuple_variants_stay():
    body = (
        '    #[error("w {x}, with a comma and [brackets]")]\n'
        "    W {\n        x: u32,\n        #[serde(skip)]\n        b: f64,\n    },\n"
        '    #[error("v")]\n'
        "    V { a: u32, b: f64 },\n"
        "    U,\n"
        "    T(Inner),"
    )
    assert _variants(body) == {
        "W": {"x": "u32"},
        "V": {"a": "u32", "b": "f64"},
        "U": {},
        "T": {"0": "Inner"},
    }


def test_a_variant_field_attribute_it_cannot_judge_is_loud_naming_enum_variant_and_field():
    from qd_wire.rust_source import RustParseError

    for attr in (
        "#[serde(frobnicate)]",
        "#[serde(skip = 1)]",
        "#[serde]",
        "#[cfg(test)]",
        "#[cfg_attr(test, serde(skip))]",
        "#[serde(skip",
    ):
        with pytest.raises(RustParseError, match=r"enum E::V.*\bb\b"):
            _variants(f"    V {{\n        a: u32,\n        {attr}\n        b: f64,\n    }},")


def test_a_variant_level_attribute_other_than_error_and_the_inert_ones_is_loud():
    from qd_wire.rust_source import RustParseError

    for attr in ('#[serde(rename = "x")]', "#[serde(skip)]", "#[cfg(test)]"):
        with pytest.raises(RustParseError, match=r"enum E.*\bV\b"):
            _variants(f"    {attr}\n    V {{ a: u32 }},\n    U,")
    with pytest.raises(RustParseError, match=r"enum E.*\bT\b"):
        _variants("    T(#[serde(skip)] Inner),")
