//! The "ojas is ready" check for job-posting features.
//!
//! Thresholds come from the span pre-registration
//! (`AUDIT/ojas-span-extract-2026-11-08/parity-preregistered.json`), the tower relative-L2
//! bound only. Top-1 over the four choice slots is exact: one flip fails. A command-line
//! threshold is refused, so a run cannot loosen the bound. Fewer than [`MIN_ROWS`] compared
//! rows is not a pass. Zero rows is `not_run`, never `pass`.

use serde_json::{Value, json};

use crate::posting::{PostingCache, SLOTS};

/// Compared postings required for a pass. Not read from a file and not a flag.
pub const MIN_ROWS: usize = 500;

/// Relative L2 from `checks.tower_features.max_row_rel_l2`. No other number is consulted.
pub fn max_row_rel_l2(prereg: &Value) -> Result<f64, String> {
    prereg["checks"]["tower_features"]["max_row_rel_l2"]
        .as_f64()
        .filter(|x| x.is_finite() && *x >= 0.0)
        .ok_or_else(|| "the pre-registration has no checks.tower_features.max_row_rel_l2".into())
}

fn rel_l2(ojas: &[f32], torch: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in ojas.iter().zip(torch) {
        let d = f64::from(*x) - f64::from(*y);
        num += d * d;
        den += f64::from(*y) * f64::from(*y);
    }
    if den > 0.0 {
        (num / den).sqrt()
    } else {
        f64::INFINITY
    }
}

/// Judge `ours` against `theirs`.
///
/// `cli_threshold` is what a flag would have supplied. `Some` is an error, before any row is
/// judged, whether the number is looser or tighter than the pre-registration.
pub fn run_ready(
    ours: &PostingCache,
    theirs: &PostingCache,
    prereg: &Value,
    lock_revision: &str,
    ojas_sha: &str,
    cli_threshold: Option<f64>,
) -> Result<Value, String> {
    if cli_threshold.is_some() {
        return Err("a command-line threshold cannot replace the pre-registration".into());
    }
    let bound = max_row_rel_l2(prereg)?;
    if ours.hidden != theirs.hidden {
        return Err(format!(
            "hidden widths {} and {}",
            ours.hidden, theirs.hidden
        ));
    }
    let mut compared = 0usize;
    let mut over = 0usize;
    let mut flips = 0usize;
    let mut worst = 0f64;
    for row in &ours.rows {
        let Some(other) = theirs.rows.iter().find(|r| r.posting_id == row.posting_id) else {
            continue;
        };
        let a = ours.vector(row.seq)?;
        let b = theirs.vector(other.seq)?;
        let r = rel_l2(&a, &b);
        if r > worst {
            worst = r;
        }
        if r > bound {
            over += 1;
        }
        for (i, slot) in SLOTS.iter().enumerate() {
            let _ = (
                ours.slot_vector(row.seq, slot)?,
                theirs.slot_vector(other.seq, slot)?,
            );
            if row.tops[i] != other.tops[i] {
                flips += 1;
            }
        }
        compared += 1;
    }
    let sha_ok = !ojas_sha.is_empty() && ojas_sha == lock_revision;
    let verdict = if compared == 0 {
        "not_run"
    } else if sha_ok && compared >= MIN_ROWS && over == 0 && flips == 0 {
        "pass"
    } else {
        "fail"
    };
    Ok(json!({
        "verdict": verdict,
        "compared": compared,
        "min_rows": MIN_ROWS,
        "max_row_rel_l2": bound,
        "rows_over_bound": over,
        "top1_flips": flips,
        "worst_rel_l2": worst,
        "ojas_sha": ojas_sha,
        "lock_revision": lock_revision,
        "sha_matches_lock": sha_ok,
    }))
}

/// `lock` is `upstream.lock.json`. The revision it names is the only sha that can pass.
pub fn lock_revision(lock: &Value) -> Result<&str, String> {
    lock["ojas"]["revision"]
        .as_str()
        .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| "upstream.lock.json has no ojas.revision".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::posting::{self, SLOTS};
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("qd-ready-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn prereg() -> Value {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../AUDIT/ojas-span-extract-2026-11-08/parity-preregistered.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let v: Value = serde_json::from_str(&text).unwrap();
        let bound = max_row_rel_l2(&v).unwrap();
        assert!(
            (bound - 0.001).abs() < 1e-15,
            "the committed tower bound is 0.001, the file says {bound}"
        );
        v
    }

    fn rows(
        n: usize,
        alter: Option<usize>,
        flip: bool,
    ) -> (
        Vec<(String, Vec<f32>, [usize; 4])>,
        Vec<(String, Vec<f32>, [usize; 4])>,
    ) {
        let mut ours = Vec::new();
        let mut theirs = Vec::new();
        for i in 0..n {
            let id = format!("job-{i}");
            let torch = vec![0.25f32, -0.5, 0.75, 1.0];
            let mut ojas = torch.clone();
            if alter == Some(i) {
                ojas[0] = 50.0;
            }
            let mut top_o = [0usize, 1, 2, 3];
            let top_t = [0usize, 1, 2, 3];
            if flip && i == 0 {
                top_o[0] = 4;
            }
            ours.push((id.clone(), ojas, top_o));
            theirs.push((id, torch, top_t));
        }
        (ours, theirs)
    }

    fn caches(
        name: &str,
        n: usize,
        alter: Option<usize>,
        flip: bool,
    ) -> (PostingCache, PostingCache) {
        let (o, t) = rows(n, alter, flip);
        let o_rows: Vec<(&str, &[f32], [usize; 4])> = o
            .iter()
            .map(|(id, v, top)| (id.as_str(), v.as_slice(), *top))
            .collect();
        let t_rows: Vec<(&str, &[f32], [usize; 4])> = t
            .iter()
            .map(|(id, v, top)| (id.as_str(), v.as_slice(), *top))
            .collect();
        let root_o = scratch(&format!("{name}-ojas"));
        let root_t = scratch(&format!("{name}-torch"));
        posting::write(&root_o, 4, &o_rows).unwrap();
        posting::write(&root_t, 4, &t_rows).unwrap();
        (
            PostingCache::open(&root_o).unwrap(),
            PostingCache::open(&root_t).unwrap(),
        )
    }

    #[test]
    fn identical_features_over_500_rows_pass_and_the_bound_cannot_be_loosened() {
        let pre = prereg();
        let sha = "da2e81e43fa2160330bcbf3ab8db12ec4ed873d0";
        let (o, t) = caches("pass", 500, None, false);
        let report = run_ready(&o, &t, &pre, sha, sha, None).unwrap();
        assert_eq!(report["verdict"], "pass", "{report}");
        assert!(report["compared"].as_u64().unwrap() >= 500);
        assert_eq!(report["max_row_rel_l2"], max_row_rel_l2(&pre).unwrap());
        assert_eq!(report["top1_flips"], 0);
        for slot in SLOTS {
            let _ = o.slot_vector(0, slot).unwrap();
        }

        let (o, t) = caches("alter", 500, Some(3), false);
        let report = run_ready(&o, &t, &pre, sha, sha, None).unwrap();
        assert_eq!(report["verdict"], "fail", "{report}");
        assert!(report["rows_over_bound"].as_u64().unwrap() >= 1);

        let (o, t) = caches("short", 499, None, false);
        let report = run_ready(&o, &t, &pre, sha, sha, None).unwrap();
        assert_ne!(report["verdict"], "pass", "{report}");
        assert_eq!(report["compared"], 499);

        let (o, t) = caches("flip", 500, None, true);
        let report = run_ready(&o, &t, &pre, sha, sha, None).unwrap();
        assert_eq!(report["verdict"], "fail", "{report}");
        assert!(report["top1_flips"].as_u64().unwrap() >= 1);

        let (o, t) = caches("sha", 500, None, false);
        let report = run_ready(
            &o,
            &t,
            &pre,
            sha,
            "4123dfbe570794d9b498c2bb0614990dee285ec0",
            None,
        )
        .unwrap();
        assert_eq!(report["verdict"], "fail", "{report}");

        let (o, t) = caches("empty", 0, None, false);
        let report = run_ready(&o, &t, &pre, sha, sha, None).unwrap();
        assert_eq!(report["verdict"], "not_run", "{report}");

        let (o, t) = caches("flag", 500, None, false);
        let err = run_ready(&o, &t, &pre, sha, sha, Some(1.0)).unwrap_err();
        assert!(err.contains("command-line threshold"), "{err}");
    }
}
