//! An ojas cache against a torch cache, under the thresholds of a pre-registration file
//! (`AUDIT/ojas-span-extract-2026-11-08/parity-preregistered.json`). The thresholds are read
//! from the file, never from the command line, so a run cannot move them (rule 2).
//!
//! Each check is tri-state: `not_run` (no common row to judge), `pass` or `fail`. The verdict
//! is `pass` only when every check ran and passed.

use qd_train::span_head::{SpanGold, SpanHead, SpanRowPlan};
use serde_json::{Value, json};

use crate::cache::{Cache, RowRecord};
use crate::heads::top;

/// Thresholds read from the pre-registration.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub decode_port_min: f64,
    pub max_row_rel_l2: f64,
    pub decisions_min: f64,
}

impl Bounds {
    pub fn from_prereg(v: &Value) -> Result<Self, String> {
        let f = |path: [&str; 2]| {
            v["checks"][path[0]][path[1]].as_f64().ok_or(format!(
                "the pre-registration has no checks.{}.{}",
                path[0], path[1]
            ))
        };
        Ok(Self {
            decode_port_min: f(["decode_port", "min_agreement"])?,
            max_row_rel_l2: f(["tower_features", "max_row_rel_l2"])?,
            decisions_min: f(["tower_decisions", "min_agreement"])?,
        })
    }
}

/// A plan that lays out `[hq; cands]` as `SpanHead::scores` reads it: the query at position 0
/// and `n` candidates at 1..=n. The scores depend only on the vectors, not on the positions.
fn cached_plan(n: usize) -> Result<SpanRowPlan, String> {
    let cands: Vec<u32> = (1..=n as u32).collect();
    SpanRowPlan::new(0, cands, SpanGold::Abstain).map_err(|e| e.to_string())
}

/// The (start, end) `head` decodes from cached features.
pub fn decode_cached(
    head: &SpanHead,
    hq: &[f32],
    cands: &[f32],
    n: usize,
) -> Result<(usize, usize), String> {
    let mut hidden = Vec::with_capacity(hq.len() + cands.len());
    hidden.extend_from_slice(hq);
    hidden.extend_from_slice(cands);
    top(head, &cached_plan(n)?, &hidden)
}

fn same_row(a: &RowRecord, b: &RowRecord) -> bool {
    (
        a.row_id.as_str(),
        a.length,
        a.n_candidates,
        a.gold_start,
        a.gold_end,
        a.abstaining,
    ) == (
        b.row_id.as_str(),
        b.length,
        b.n_candidates,
        b.gold_start,
        b.gold_end,
        b.abstaining,
    )
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i]
}

fn verdict(ran: bool, passed: bool) -> &'static str {
    match (ran, passed) {
        (false, _) => "not_run",
        (true, true) => "pass",
        (true, false) => "fail",
    }
}

/// Compare `ours` with `theirs`. `heads` (A0, A1), when given, also runs the decode-port
/// check on `theirs`' features; without them that check is `not_run`.
pub fn compare(
    ours: &Cache,
    theirs: &Cache,
    heads: Option<(&SpanHead, &SpanHead)>,
    b: Bounds,
) -> Result<Value, String> {
    if ours.hidden != theirs.hidden {
        return Err(format!(
            "hidden widths {} and {}",
            ours.hidden, theirs.hidden
        ));
    }
    let mine = ours.by_seq()?;
    let other = theirs.by_seq()?;
    let common: Vec<usize> = mine
        .keys()
        .filter(|s| other.contains_key(s))
        .copied()
        .collect();
    let mut identity_bad: Vec<usize> = Vec::new();
    let mut rel: Vec<f64> = Vec::new();
    let mut max_abs = 0f64;
    let mut worst: Option<(usize, f64)> = None;
    let (mut a0, mut a1) = (0usize, 0usize);
    let (mut port0, mut port1, mut ported) = (0usize, 0usize, 0usize);
    let mut a0_flips: Vec<Value> = Vec::new();
    let mut a1_flips: Vec<Value> = Vec::new();
    for &seq in &common {
        let (m, t) = (mine[&seq], other[&seq]);
        if !same_row(m, t) {
            identity_bad.push(seq);
            continue;
        }
        let (hq_m, hq_t) = (ours.hq(m.slot)?, theirs.hq(t.slot)?);
        let (c_m, c_t) = (ours.cands(m.slot)?, theirs.cands(t.slot)?);
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in hq_m.iter().chain(&c_m).zip(hq_t.iter().chain(&c_t)) {
            let d = f64::from(*x) - f64::from(*y);
            num += d * d;
            den += f64::from(*y) * f64::from(*y);
            max_abs = max_abs.max(d.abs());
        }
        let r = if den > 0.0 {
            (num / den).sqrt()
        } else {
            f64::INFINITY
        };
        if worst.is_none_or(|(_, w)| r > w) {
            worst = Some((seq, r));
        }
        rel.push(r);
        if m.live_top_a0 == t.live_top_a0 {
            a0 += 1
        } else {
            a0_flips.push(json!({"seq": seq, "ojas": [m.live_top_a0.0, m.live_top_a0.1], "torch": [t.live_top_a0.0, t.live_top_a0.1]}));
        }
        if m.live_top_a1 == t.live_top_a1 {
            a1 += 1
        } else {
            a1_flips.push(json!({"seq": seq, "ojas": [m.live_top_a1.0, m.live_top_a1.1], "torch": [t.live_top_a1.0, t.live_top_a1.1]}));
        }
    }
    if let Some((h0, h1)) = heads {
        for t in &theirs.rows {
            let (hq, c) = (theirs.hq(t.slot)?, theirs.cands(t.slot)?);
            ported += 1;
            port0 += usize::from(decode_cached(h0, &hq, &c, t.n_candidates)? == t.live_top_a0);
            port1 += usize::from(decode_cached(h1, &hq, &c, t.n_candidates)? == t.live_top_a1);
        }
    }
    let n = rel.len();
    let mut sorted = rel.clone();
    sorted.sort_by(f64::total_cmp);
    let frac = |k: usize, of: usize| {
        if of == 0 {
            f64::NAN
        } else {
            k as f64 / of as f64
        }
    };
    let identity_ran = !common.is_empty();
    let identity_ok = identity_bad.is_empty();
    let feat_ok = n > 0 && sorted.last().is_some_and(|&w| w <= b.max_row_rel_l2);
    let dec_ok = n > 0 && frac(a0, n) >= b.decisions_min && frac(a1, n) >= b.decisions_min;
    let port_ok = ported > 0
        && frac(port0, ported) >= b.decode_port_min
        && frac(port1, ported) >= b.decode_port_min;
    let checks = [
        (identity_ran, identity_ok),
        (ported > 0, port_ok),
        (n > 0, feat_ok),
        (n > 0, dec_ok),
    ];
    let overall = if checks.iter().all(|(r, p)| *r && *p) {
        "pass"
    } else if checks.iter().any(|(r, p)| *r && !*p) {
        "fail"
    } else {
        "not_run"
    };
    a0_flips.truncate(50);
    a1_flips.truncate(50);
    Ok(json!({
        "ours": ours.root.display().to_string(),
        "theirs": theirs.root.display().to_string(),
        "rows": {"ours": ours.rows.len(), "theirs": theirs.rows.len(), "common": common.len(),
                 "compared": n},
        "identity": {"verdict": verdict(identity_ran, identity_ok), "disagreeing_seqs": identity_bad},
        "decode_port": {
            "verdict": verdict(ported > 0, port_ok), "rows": ported,
            "a0_agreement": frac(port0, ported), "a1_agreement": frac(port1, ported),
            "min_agreement": b.decode_port_min,
        },
        "tower_features": {
            "verdict": verdict(n > 0, feat_ok),
            "row_rel_l2": {"median": quantile(&sorted, 0.5), "p99": quantile(&sorted, 0.99),
                           "max": sorted.last().copied().unwrap_or(f64::NAN),
                           "worst_seq": worst.map(|(s, _)| s)},
            "max_abs_element_diff": max_abs,
            "max_row_rel_l2": b.max_row_rel_l2,
        },
        "tower_decisions": {
            "verdict": verdict(n > 0, dec_ok),
            "a0_agreement": frac(a0, n), "a1_agreement": frac(a1, n),
            "a0_disagreements_first_50": a0_flips, "a1_disagreements_first_50": a1_flips,
            "min_agreement": b.decisions_min,
        },
        "verdict": overall,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::CacheWriter;
    use serde_json::Map;

    fn head(h: usize, abstain: f32) -> SpanHead {
        let mut id = vec![0.0; h * h];
        for i in 0..h {
            id[i * h + i] = 1.0;
        }
        SpanHead::new(h, id.clone(), id, vec![abstain; h], vec![abstain; h]).unwrap()
    }

    fn record(slot: usize, seq: usize, top: (usize, usize)) -> RowRecord {
        RowRecord {
            slot,
            seq,
            row_id: format!("r:{seq}"),
            slot_name: "s".into(),
            family: "f".into(),
            abstaining: false,
            gold_start: 0,
            gold_end: 1,
            n_candidates: 2,
            length: 9,
            live_top_a0: top,
            live_top_a1: top,
        }
    }

    fn cache(name: &str, scale: f32, tops: [(usize, usize); 2]) -> Cache {
        let root = std::env::temp_dir().join(format!("qd-span-cmp-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut w =
            CacheWriter::create(&root, &[5, 6], &[0, 2, 4], 2, Map::new(), Map::new()).unwrap();
        // Query [1, 0]; candidates [1, 0] and [0, 1]: candidate 0 wins under the identity head.
        for slot in 0..2 {
            w.put(slot, &[scale, 0.0], &[1.0, 0.0, 0.0, 1.0]).unwrap();
        }
        w.commit(&[record(0, 5, tops[0]), record(1, 6, tops[1])])
            .unwrap();
        Cache::open(&root).unwrap()
    }

    const B: Bounds = Bounds {
        decode_port_min: 0.999,
        max_row_rel_l2: 1e-3,
        decisions_min: 0.995,
    };

    #[test]
    fn identical_caches_pass_and_the_port_reproduces_the_live_tops() {
        let (t, o) = (cache("t1", 1.0, [(0, 0); 2]), cache("o1", 1.0, [(0, 0); 2]));
        let h = head(2, -10.0);
        let v = compare(&o, &t, Some((&h, &h)), B).unwrap();
        assert_eq!(v["verdict"], "pass", "{v}");
        assert_eq!(v["decode_port"]["a0_agreement"], 1.0);
    }

    #[test]
    fn drift_and_flips_fail_and_missing_heads_leave_the_port_not_run() {
        let t = cache("t2", 1.0, [(0, 0); 2]);
        let o = cache("o2", 1.1, [(0, 0), (2, 2)]);
        let v = compare(&o, &t, None, B).unwrap();
        assert_eq!(v["decode_port"]["verdict"], "not_run");
        assert_eq!(v["tower_features"]["verdict"], "fail", "{v}");
        assert_eq!(v["tower_decisions"]["verdict"], "fail");
        assert_eq!(v["tower_decisions"]["a0_agreement"], 0.5);
        assert_eq!(v["verdict"], "fail");
    }

    #[test]
    fn no_common_row_is_not_run_never_pass() {
        let t = cache("t3", 1.0, [(0, 0); 2]);
        let root = std::env::temp_dir().join(format!("qd-span-cmp-empty-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        CacheWriter::create(&root, &[5, 6], &[0, 2, 4], 2, Map::new(), Map::new()).unwrap();
        let o = Cache::open(&root).unwrap();
        let v = compare(&o, &t, None, B).unwrap();
        assert_eq!(v["verdict"], "not_run", "{v}");
        assert_eq!(v["identity"]["verdict"], "not_run");
    }
}
