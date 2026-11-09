//! Batches of span rows that share one padded width.
//!
//! The port of `tools/span_refit_extract.py`'s `padded_width` and `plan_batches`
//! (GAP-WSP-MPS-FOOTPRINT-CREEP-UNDER-MAC-HEAVY-2026-11-08). Torch's MPS backend kept about
//! 70 MiB of state per distinct input shape, so exact-width padding grew a pass by one shape
//! per batch. Rounding widths up to [`WIDTH_STEP`] and never mixing widths in a batch bounds
//! a pass at two shapes per width step. Whether ojas's Metal pool has the same per-shape
//! growth is not known; the bound costs nothing, and the cache written here is laid out the
//! same either way (padding is causal-invisible: every layer is causal and the batch is
//! right-padded).

/// The width step, the one the 2026-11-08 probe measured parity at.
pub const WIDTH_STEP: usize = 256;

/// `length` rounded up to the next multiple of [`WIDTH_STEP`]. A zero length is refused.
pub fn padded_width(length: usize) -> Result<usize, String> {
    if length < 1 {
        return Err(format!(
            "a sequence must hold at least one token, got {length}"
        ));
    }
    length
        .div_ceil(WIDTH_STEP)
        .checked_mul(WIDTH_STEP)
        .ok_or_else(|| format!("a {length}-token sequence overflows its padded width"))
}

/// Group `pending` (shard sequence ids, in the caller's order) into batches that share one
/// padded width, each at most `batch_tokens` padded tokens and `max_rows` rows. A batch is
/// cut when the width changes, when one more row would pass `batch_tokens`, or at
/// `max_rows`. A row whose padded width alone passes `batch_tokens` is refused.
pub fn plan_batches(
    pending: &[usize],
    lengths: &[u64],
    batch_tokens: usize,
    max_rows: usize,
) -> Result<Vec<Vec<usize>>, String> {
    if max_rows < 1 {
        return Err("max_rows must be at least 1".into());
    }
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let mut cur_width = 0usize;
    for &i in pending {
        let len = *lengths
            .get(i)
            .ok_or_else(|| format!("row {i} is outside the {} lengths", lengths.len()))?;
        let len = usize::try_from(len).map_err(|_| format!("row {i}: length {len}"))?;
        let width = padded_width(len)?;
        if width > batch_tokens {
            return Err(format!(
                "row {i} pads to {width} tokens, above batch_tokens={batch_tokens}"
            ));
        }
        if !cur.is_empty()
            && (width != cur_width
                || (cur.len() + 1) * width > batch_tokens
                || cur.len() >= max_rows)
        {
            out.push(std::mem::take(&mut cur));
        }
        cur.push(i);
        cur_width = width;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// A deterministic spread of lengths (an LCG, so the test needs no RNG crate).
    fn lengths(n: usize) -> Vec<u64> {
        let mut x: u64 = 20_261_108;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                40 + (x >> 33) % (2085 - 40)
            })
            .collect()
    }

    #[test]
    fn a_pass_has_at_most_two_shapes_per_width_and_no_mixed_batch() {
        let lens = lengths(5000);
        let mut order: Vec<usize> = (0..lens.len()).collect();
        order.sort_by_key(|&i| (lens[i], i));
        let groups = plan_batches(&order, &lens, 8192, 32).unwrap();
        let flat: Vec<usize> = groups.iter().flatten().copied().collect();
        assert_eq!(flat, order, "every row exactly once, in order");
        let mut shapes = BTreeSet::new();
        let mut widths = BTreeSet::new();
        for g in &groups {
            let ws: BTreeSet<usize> = g
                .iter()
                .map(|&i| padded_width(lens[i] as usize).unwrap())
                .collect();
            assert_eq!(ws.len(), 1, "a batch mixes padded widths {ws:?}");
            let w = *ws.iter().next().unwrap();
            assert!(g.len() <= 32.min(8192 / w));
            shapes.insert((g.len(), w));
            widths.insert(w);
        }
        assert!(shapes.len() <= 2 * widths.len(), "{shapes:?}");
        assert!(widths.len() <= 2084usize.div_ceil(WIDTH_STEP));
    }

    #[test]
    fn widths_round_up_to_the_step() {
        assert_eq!(padded_width(1).unwrap(), 256);
        assert_eq!(padded_width(256).unwrap(), 256);
        assert_eq!(padded_width(299).unwrap(), 512);
        assert_eq!(padded_width(2084).unwrap(), 2304);
        assert!(padded_width(0).is_err());
    }

    #[test]
    fn a_row_wider_than_the_budget_is_refused() {
        let err = plan_batches(&[0], &[2084], 2084, 32).unwrap_err();
        assert!(err.contains("pads to 2304"), "{err}");
        assert!(plan_batches(&[0], &[10], 8192, 0).is_err());
        assert!(
            plan_batches(&[3], &[10], 8192, 4).is_err(),
            "an id outside the lengths"
        );
    }
}
