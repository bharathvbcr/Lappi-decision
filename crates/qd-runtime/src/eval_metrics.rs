//! Shared selective-prediction and calibration metrics (Rust mirror of
//! `python/qd_train/eval_metrics.py`).
//!
//! Parity-pinned to `1e-12` against `fixtures/eval_metrics_golden.json` in
//! `crates/qd-runtime/tests/eval_metrics_parity.rs` and `python/tests/test_eval_metrics_parity.py`.
//!
//! Canonical ECE convention:
//! - `ece_ew` at `n_bins = 15` (`ece_ew15`) is the single canonical gated ECE metric across
//!   Python training tools, `qd-runtime`, and `qd-heads`.
//! - `ece_em` at `n_bins = 15` (`ece_em15`) is reported explicitly alongside `ece_ew15`.

use crate::calibration_fit::pairwise_sum;

type Result<T> = std::result::Result<T, String>;

macro_rules! ensure {
    ($cond:expr, $($arg:tt)+) => {
        if !$cond {
            return Err(format!($($arg)+));
        }
    };
}

/// Default bin count for `ece_ew15`, `ece_em15`, `mce`, and `classwise_ece`.
pub const DEFAULT_ECE_BINS: usize = 15;

/// Target selective risk levels for `coverage_at_risk`.
pub const SELECTIVE_RISK_TARGETS: [f64; 4] = [0.01, 0.02, 0.05, 0.10];

fn check_conf_correct(confidence: &[f64], correct: &[bool]) -> Result<()> {
    ensure!(
        !confidence.is_empty(),
        "confidence must be non-empty, got 0 rows"
    );
    ensure!(
        confidence.len() == correct.len(),
        "confidence/correct length mismatch: {} vs {}",
        confidence.len(),
        correct.len()
    );
    ensure!(
        confidence.iter().all(|c| c.is_finite()),
        "confidence contains a non-finite value"
    );
    Ok(())
}

fn check_probs_labels(probs: &[&[f64]], labels: &[usize]) -> Result<usize> {
    ensure!(!probs.is_empty(), "probs must be 2-D and non-empty");
    ensure!(
        probs.len() == labels.len(),
        "probs/labels length mismatch: {} vs {}",
        probs.len(),
        labels.len()
    );
    let n_classes = probs[0].len();
    ensure!(n_classes > 0, "probs must have at least 1 column");
    for (i, row) in probs.iter().enumerate() {
        ensure!(
            row.len() == n_classes,
            "ragged probs at row {i}: expected {n_classes} columns, got {}",
            row.len()
        );
        ensure!(
            row.iter().all(|p| p.is_finite()),
            "probs contain a non-finite value at row {i}"
        );
        ensure!(
            labels[i] < n_classes,
            "label {} at row {i} out of range for {n_classes} columns",
            labels[i]
        );
    }
    Ok(n_classes)
}

/// Equal-width binned ECE (`ece_ew15` at `n_bins = 15`) and populated bin count.
///
/// Right-closed bins over `[0, 1]`, matching `python/qd_train/eval_metrics.py::ece_ew_from_conf`.
pub fn ece_ew(confidence: &[f64], correct: &[bool], n_bins: usize) -> Result<(f64, usize)> {
    check_conf_correct(confidence, correct)?;
    ensure!(n_bins >= 1, "n_bins must be >= 1, got {n_bins}");

    let step = 1.0 / n_bins as f64;
    let interior: Vec<f64> = (1..n_bins).map(|i| i as f64 * step).collect();
    let mut members: Vec<Vec<f64>> = vec![Vec::new(); n_bins];
    let mut right = vec![0usize; n_bins];
    for (&c, &ok) in confidence.iter().zip(correct) {
        let bin = interior.partition_point(|edge| *edge < c).min(n_bins - 1);
        members[bin].push(c);
        right[bin] += usize::from(ok);
    }
    let total = confidence.len() as f64;
    let mut ece = 0.0;
    let mut populated = 0usize;
    for (bin, values) in members.iter().enumerate() {
        let count = values.len();
        if count == 0 {
            continue;
        }
        populated += 1;
        let accuracy = right[bin] as f64 / count as f64;
        let mean_confidence = pairwise_sum(values) / count as f64;
        ece += (count as f64 / total) * (accuracy - mean_confidence).abs();
    }
    Ok((ece, populated))
}

/// Equal-mass (quantile) binned ECE (`ece_em15` at `n_bins = 15`) and populated bin count.
///
/// Rows are sorted by `(confidence ascending, original_index ascending)`; bin `i` takes sorted
/// slice `floor(i * n / n_bins) .. floor((i + 1) * n / n_bins)`. Empty bins are skipped.
pub fn ece_em(confidence: &[f64], correct: &[bool], n_bins: usize) -> Result<(f64, usize)> {
    check_conf_correct(confidence, correct)?;
    ensure!(n_bins >= 1, "n_bins must be >= 1, got {n_bins}");

    let n = confidence.len();
    let mut rows: Vec<(f64, usize, bool)> = confidence
        .iter()
        .copied()
        .enumerate()
        .map(|(i, c)| (c, i, correct[i]))
        .collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut ece = 0.0;
    let mut populated = 0usize;
    for i in 0..n_bins {
        let lo = (i * n) / n_bins;
        let hi = ((i + 1) * n) / n_bins;
        if hi <= lo {
            continue;
        }
        populated += 1;
        let slice = &rows[lo..hi];
        let count = slice.len() as f64;
        let confs: Vec<f64> = slice.iter().map(|r| r.0).collect();
        let mean_conf = pairwise_sum(&confs) / count;
        let mean_acc = slice.iter().filter(|r| r.2).count() as f64 / count;
        ece += (count / n as f64) * (mean_acc - mean_conf).abs();
    }
    Ok((ece, populated))
}

/// Maximum Calibration Error (MCE) over equal-width bins, and populated bin count.
pub fn maximum_calibration_error(
    confidence: &[f64],
    correct: &[bool],
    n_bins: usize,
) -> Result<(f64, usize)> {
    check_conf_correct(confidence, correct)?;
    ensure!(n_bins >= 1, "n_bins must be >= 1, got {n_bins}");

    let step = 1.0 / n_bins as f64;
    let interior: Vec<f64> = (1..n_bins).map(|i| i as f64 * step).collect();
    let mut members: Vec<Vec<f64>> = vec![Vec::new(); n_bins];
    let mut right = vec![0usize; n_bins];
    for (&c, &ok) in confidence.iter().zip(correct) {
        let bin = interior.partition_point(|edge| *edge < c).min(n_bins - 1);
        members[bin].push(c);
        right[bin] += usize::from(ok);
    }
    let mut mce = 0.0_f64;
    let mut populated = 0usize;
    for (bin, values) in members.iter().enumerate() {
        let count = values.len();
        if count == 0 {
            continue;
        }
        populated += 1;
        let accuracy = right[bin] as f64 / count as f64;
        let mean_confidence = pairwise_sum(values) / count as f64;
        let gap = (accuracy - mean_confidence).abs();
        if gap > mce {
            mce = gap;
        }
    }
    Ok((mce, populated))
}

/// Multiclass Brier score: `mean_i sum_c (p_{i,c} - 1[c == y_i])^2`.
pub fn brier_score(probs: &[&[f64]], labels: &[usize]) -> Result<f64> {
    let _ = check_probs_labels(probs, labels)?;
    let row_scores: Vec<f64> = probs
        .iter()
        .zip(labels)
        .map(|(row, &y)| {
            row.iter()
                .enumerate()
                .map(|(c, &p)| {
                    let target = if c == y { 1.0 } else { 0.0 };
                    let diff = p - target;
                    diff * diff
                })
                .sum()
        })
        .collect();
    Ok(pairwise_sum(&row_scores) / probs.len() as f64)
}

/// Classwise ECE: mean over classes `c` of binary equal-width ECE on `p[:, c]` vs `y == c`.
pub fn classwise_ece(probs: &[&[f64]], labels: &[usize], n_bins: usize) -> Result<f64> {
    let n_classes = check_probs_labels(probs, labels)?;
    ensure!(n_bins >= 1, "n_bins must be >= 1, got {n_bins}");

    let mut total = 0.0;
    for c in 0..n_classes {
        let col_conf: Vec<f64> = probs.iter().map(|row| row[c]).collect();
        let col_ok: Vec<bool> = labels.iter().map(|&y| y == c).collect();
        let (ece_c, _) = ece_ew(&col_conf, &col_ok, n_bins)?;
        total += ece_c;
    }
    Ok(total / n_classes as f64)
}

/// Group `(confidence, correct)` by exact confidence descending: `(group_size, group_wrong)`.
fn descending_tie_groups(confidence: &[f64], correct: &[bool]) -> Vec<(usize, usize)> {
    let mut rows: Vec<(f64, bool)> = confidence
        .iter()
        .copied()
        .zip(correct.iter().copied())
        .collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut groups = Vec::new();
    let mut i = 0;
    while i < rows.len() {
        let c_val = rows[i].0;
        let mut j = i + 1;
        while j < rows.len() && rows[j].0 == c_val {
            j += 1;
        }
        let size = j - i;
        let wrong = rows[i..j].iter().filter(|r| !r.1).count();
        groups.push((size, wrong));
        i = j;
    }
    groups
}

/// Area Under the Risk-Coverage Curve (AURC), permutation-invariant under confidence ties.
pub fn aurc(confidence: &[f64], correct: &[bool]) -> Result<f64> {
    check_conf_correct(confidence, correct)?;
    let n = confidence.len();
    let groups = descending_tie_groups(confidence, correct);
    let mut cum_err = 0.0;
    let mut risk_sum = 0.0;
    let mut k = 0usize;
    for (size, wrong) in groups {
        let per_step_err = wrong as f64 / size as f64;
        for _ in 0..size {
            k += 1;
            cum_err += per_step_err;
            risk_sum += cum_err / k as f64;
        }
    }
    Ok(risk_sum / n as f64)
}

/// Excess AURC: `AURC - AURC_opt` using exact finite-sample optimal AURC.
pub fn e_aurc(confidence: &[f64], correct: &[bool]) -> Result<f64> {
    check_conf_correct(confidence, correct)?;
    let n = confidence.len();
    let a = aurc(confidence, correct)?;
    let total_wrong = correct.iter().filter(|&&ok| !ok).count();
    let n_right = n - total_wrong;
    let mut opt_sum = 0.0;
    for k in (n_right + 1)..=n {
        opt_sum += (k - n_right) as f64 / k as f64;
    }
    let opt = opt_sum / n as f64;
    let diff = a - opt;
    Ok(if diff < 0.0 && diff.abs() < 1e-15 {
        0.0
    } else {
        diff
    })
}

/// Maximum achievable coverage at selective risk `<= target_risk`.
pub fn coverage_at_risk(confidence: &[f64], correct: &[bool], target_risk: f64) -> Result<f64> {
    check_conf_correct(confidence, correct)?;
    ensure!(
        target_risk.is_finite() && (0.0..=1.0).contains(&target_risk),
        "target_risk must be finite and in [0, 1], got {target_risk}"
    );
    let n = confidence.len();
    let groups = descending_tie_groups(confidence, correct);
    let mut answered = 0usize;
    let mut wrong = 0usize;
    let mut best_answered = 0usize;
    for (size, group_wrong) in groups {
        answered += size;
        wrong += group_wrong;
        if (wrong as f64 / answered as f64) <= target_risk {
            best_answered = answered;
        }
    }
    Ok(best_answered as f64 / n as f64)
}
