"""span_refit_extract's batch shapes stay bounded over a pass.

PyTorch MPS keeps per-shape state that ``torch.mps.empty_cache`` does not release, so a
pass that pads every batch to its own longest row (one new (rows, width) shape per batch)
grows phys_footprint by ~70 MiB a batch until mac_heavy kills it
(GAP-WSP-MPS-FOOTPRINT-CREEP-UNDER-MAC-HEAVY-2026-11-08). These tests pin the bound: widths
are rounded up to WIDTH_STEP and a batch never mixes widths, so a pass has at most two
shapes per width step however many distinct lengths it reads.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

STEP = 256  # the width step the 2026-11-08 probe measured parity at


def _padded(n: int) -> int:
    return -(-n // STEP) * STEP


def _plan(X, lengths: np.ndarray, batch_tokens: int = 8192, max_rows: int = 32):
    order = sorted(range(lengths.size), key=lambda i: (int(lengths[i]), i))
    return order, X.plan_batches(order, lengths, batch_tokens, max_rows)


def test_a_pass_over_many_lengths_has_at_most_two_shapes_per_width() -> None:
    pytest.importorskip("torch")
    import span_refit_extract as X

    rng = np.random.default_rng(20261108)
    lengths = rng.integers(40, 2085, size=5000)
    order, groups = _plan(X, lengths)

    assert [i for g in groups for i in g] == order, "every row exactly once, in order"
    shapes = {(len(g), _padded(max(int(lengths[i]) for i in g))) for g in groups}
    widths = {w for _, w in shapes}
    # The exact-width planner produced one shape per batch here (hundreds); the bound is
    # one full-batch shape and one tail shape per width step.
    assert len(shapes) <= 2 * len(widths), sorted(shapes)
    assert len(widths) <= -(-2084 // STEP)
    for g in groups:
        ws = {_padded(int(lengths[i])) for i in g}
        assert len(ws) == 1, f"a batch mixes padded widths {sorted(ws)}"
        w = ws.pop()
        assert len(g) <= min(32, 8192 // w)


def test_build_batch_pads_to_the_rounded_width() -> None:
    pytest.importorskip("torch")
    import span_refit_extract as X

    seqs = {0: np.arange(1, 300, dtype=np.int32), 1: np.arange(1, 260, dtype=np.int32)}
    n = len(seqs)
    reader = SimpleNamespace(
        sequence=lambda i: seqs[i],
        candidates=lambda i: np.asarray([0, 5], dtype=np.int64),
        _slot_kind=np.full(n, X.SLOT_SPAN),
        _target_index=np.zeros(n, dtype=np.int64),
        _span_target=np.zeros((n, 2), dtype=np.int64),
    )
    batch = X.build_batch(reader, [0, 1], index=3)
    assert batch.tokens.shape == (2, 512)
    assert batch.lengths.tolist() == [299, 259]


def test_a_row_wider_than_the_budget_is_refused() -> None:
    pytest.importorskip("torch")
    import span_refit_extract as X

    with pytest.raises(ValueError, match="pads to 2304"):
        X.plan_batches([0], np.asarray([2084]), 2084, 32)
    with pytest.raises(ValueError):
        X.padded_width(0)
