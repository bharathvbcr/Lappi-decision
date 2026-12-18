"""Tests for code.defect_class marker-free span context stripping (AUDIT/span-in-diff.md)."""

from __future__ import annotations

import pytest

from qd_data.config import DataConfig
from qd_data.defect_class import (
    CONTEXT_HEADER_LINES,
    DEFECT_FAMILY_ID,
    SPAN_SLOT,
    DefectRow,
    added_line_heuristic_hit_rate,
    strip_diff_markers_for_span,
)
from qd_data.mixture import rewrite_defect_class


def _sample_diff() -> tuple[str, tuple[int, int]]:
    diff = "\n".join(
        [
            "@@ -1,4 +1,4 @@",
            " def compute(x, y):",
            "-    return x + y",
            "+    return x - y",
            " # done",
        ]
    )
    # Line 3 in diff is "+    return x - y"
    return diff, (3, 3)


def test_strip_diff_markers_eliminates_plus_leakage_and_remaps_span() -> None:
    diff, span = _sample_diff()
    # On raw diff, the trivial '+' heuristic scores 100%.
    assert added_line_heuristic_hit_rate([diff], [span]) == 1.0

    stripped, new_span = strip_diff_markers_for_span(diff, span)
    assert new_span == (1, 1)
    assert stripped.splitlines()[1] == "    return x - y"
    assert not any(line.startswith(("+", "-", "@@")) for line in stripped.splitlines())
    # On marker-free context, the '+' heuristic drops to 0%.
    assert added_line_heuristic_hit_rate([stripped], [new_span]) == 0.0


def test_strip_diff_markers_refuses_deleted_only_span() -> None:
    diff, _ = _sample_diff()
    with pytest.raises(ValueError, match="no surviving post-image lines"):
        strip_diff_markers_for_span(diff, (2, 2))


def test_rewrite_defect_class_strip_span_diff_markers_option() -> None:
    diff, span = _sample_diff()
    raw = DefectRow(
        example_id="ex-1",
        pool_id="commit:a.py",
        repo="org/repo",
        path="a.py",
        language="python",
        symbol="compute",
        arity=2,
        mutation_class="logic",
        operator="change_op",
        diff=diff + "\n",
        diff_span=span,
        span_refusal=None,
        licence="mit",
    )
    cfg = DataConfig()

    # Default preserves legacy unified diff behavior.
    legacy = rewrite_defect_class(raw, family_id=DEFECT_FAMILY_ID, index=0, config=cfg)
    legacy_span = next(g for g in legacy.gold if g.slot_name == SPAN_SLOT).value
    legacy_ctx = legacy.request.context.decode("utf-8")
    assert legacy_span == (span[0] + CONTEXT_HEADER_LINES, span[1] + CONTEXT_HEADER_LINES)
    assert added_line_heuristic_hit_rate([legacy_ctx], [legacy_span]) == 1.0

    # Marker-free mode eliminates '+' leakage and remaps span coordinates with header offset.
    clean = rewrite_defect_class(
        raw,
        family_id=DEFECT_FAMILY_ID,
        index=0,
        config=cfg,
        strip_span_diff_markers=True,
    )
    clean_span = next(g for g in clean.gold if g.slot_name == SPAN_SLOT).value
    clean_ctx = clean.request.context.decode("utf-8")
    assert clean_span == (1 + CONTEXT_HEADER_LINES, 1 + CONTEXT_HEADER_LINES)
    assert clean_ctx.splitlines()[clean_span[0]] == "    return x - y"
    assert added_line_heuristic_hit_rate([clean_ctx], [clean_span]) == 0.0
