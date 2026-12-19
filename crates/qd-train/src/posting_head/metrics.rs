//! Prediction, val macro-F1, temperature and thresholds (`head_recipe.prediction_and_ties`,
//! `.val_macro_f1`, `amendment_2026_11_14_j4_head_trainer.temperature` and `.thresholds`).
//!
//! Post-hoc probability calibration and dual-threshold abstain policies delegate directly to
//! `ojas-calibrate` so training, head fitting, and runtime serving share one deterministic math
//! engine.

pub use ojas_calibrate::{
    BinningStrategy, CalibrationReport, Calibrator, DecisionOutcome, DualThresholdObjective,
    DualThresholdPolicy, DualThresholdSolution, DualThresholdSolver, IsotonicCalibrator,
    PlattConfig, PlattScaler, ReliabilityBin, RiskCoveragePoint, TemperatureConfig,
    TemperatureScaler,
};
use ojas_core::Budget;

use super::mlp::Real;

fn calibration_budget(elements: usize) -> Budget {
    let bytes = (elements.saturating_mul(std::mem::size_of::<f64>()))
        .saturating_mul(16)
        .saturating_add(1 << 20);
    Budget::new(bytes as u64)
}

/// The first index of the largest value (fixture order breaks a tie).
pub fn argmax<F: Real>(z: &[F]) -> usize {
    let mut best = 0;
    for (i, &v) in z.iter().enumerate().skip(1) {
        if v > z[best] {
            best = i;
        }
    }
    best
}

#[derive(Clone, Debug, PartialEq)]
pub struct MacroF1 {
    /// Mean F1 over the options with at least one reference positive.
    pub value: f64,
    /// Per fixture option: its F1, or `None` when it has no reference positive (left out).
    pub per_option: Vec<Option<f64>>,
}

/// Unweighted mean F1 over options with a reference positive. `preds` and `refs` are fixture
/// option indices.
pub fn macro_f1(preds: &[usize], refs: &[usize], n_options: usize) -> MacroF1 {
    let mut tp = vec![0usize; n_options];
    let mut fp = vec![0usize; n_options];
    let mut pos = vec![0usize; n_options];
    for (&p, &r) in preds.iter().zip(refs) {
        pos[r] += 1;
        if p == r {
            tp[p] += 1;
        } else {
            fp[p] += 1;
        }
    }
    let per_option: Vec<Option<f64>> = (0..n_options)
        .map(|o| {
            (pos[o] > 0).then(|| {
                let fn_ = pos[o] - tp[o];
                let den = 2 * tp[o] + fp[o] + fn_;
                2.0 * tp[o] as f64 / den as f64
            })
        })
        .collect();
    let counted: Vec<f64> = per_option.iter().flatten().copied().collect();
    let value = if counted.is_empty() {
        f64::NAN
    } else {
        counted.iter().sum::<f64>() / counted.len() as f64
    };
    MacroF1 { value, per_option }
}

pub const BETA_LO: f64 = 0.05;
pub const BETA_HI: f64 = 20.0;
pub const BETA_WIDTH: f64 = 1e-6;
pub const BETA_BOUND_FLAG: f64 = 1e-5;

#[derive(Clone, Debug, PartialEq)]
pub struct Temperature {
    pub beta: f64,
    pub t: f64,
    pub at_bound: bool,
    /// Val rows used and rows left out because their reference option has no output.
    pub rows: usize,
    pub excluded: usize,
}

/// Fit inverse temperature `beta = 1/T` in `[BETA_LO, BETA_HI]` via `ojas-calibrate`'s
/// deterministic damped-Newton [`TemperatureScaler`]. `refs[i]` is the row's output, or `None`
/// when its option has no output (left out, counted).
pub fn fit_temperature(logits: &[Vec<f64>], refs: &[Option<usize>]) -> Result<Temperature, String> {
    let mut r = Vec::new();
    let mut num_classes: Option<usize> = None;
    let mut flat = Vec::new();
    for (l, o) in logits.iter().zip(refs) {
        if let Some(o) = o {
            match num_classes {
                None => num_classes = Some(l.len()),
                Some(k) if k != l.len() => {
                    return Err(format!(
                        "inconsistent logit width: expected {k}, got {}",
                        l.len()
                    ));
                }
                _ => {}
            }
            flat.extend_from_slice(l);
            r.push(*o);
        }
    }
    let excluded = refs.len() - r.len();
    if r.is_empty() {
        return Err("no val row for this slot: no temperature can be fit".into());
    }
    let k = num_classes.unwrap_or(0);
    if k < 2 {
        return Ok(Temperature {
            beta: 1.0,
            t: 1.0,
            at_bound: false,
            rows: r.len(),
            excluded,
        });
    }
    let cfg = TemperatureConfig {
        min_temperature: 1.0 / BETA_HI,
        max_temperature: 1.0 / BETA_LO,
        ..TemperatureConfig::default()
    };
    let budget = calibration_budget(flat.len() + k);
    let scaler = TemperatureScaler::fit_multiclass(&flat, k, &r, &cfg, &budget)
        .map_err(|e| format!("ojas-calibrate TemperatureScaler::fit_multiclass: {e}"))?;
    let t = scaler.temperature();
    let beta = 1.0 / t;
    Ok(Temperature {
        beta,
        t,
        at_bound: beta - BETA_LO <= BETA_BOUND_FLAG || BETA_HI - beta <= BETA_BOUND_FLAG,
        rows: r.len(),
        excluded,
    })
}

/// Probabilities over fixture options under inverse temperature `beta`, computed via
/// `ojas-calibrate`'s [`TemperatureScaler`]; options without an output get 0.
pub fn option_probs(z: &[f64], beta: f64, options: &[usize], n_options: usize) -> Vec<f64> {
    let mut p = vec![0.0; n_options];
    if z.is_empty() {
        return p;
    }
    if z.len() == 1 {
        if let Some(&o) = options.first() {
            p[o] = 1.0;
        }
        return p;
    }
    let scaler = TemperatureScaler::new(1.0 / beta).expect("option_probs requires positive beta");
    let budget = calibration_budget(z.len());
    let probs = scaler
        .calibrate_multiclass(z, z.len(), &budget)
        .expect("option_probs requires finite logits");
    for (&o, v) in options.iter().zip(probs) {
        p[o] = v;
    }
    p
}

/// Fit a binary Platt logistic calibrator through `ojas-calibrate`.
pub fn fit_platt(
    logits: &[f64],
    labels: &[bool],
    config: &PlattConfig,
) -> Result<PlattScaler, String> {
    let budget = calibration_budget(logits.len());
    PlattScaler::fit(logits, labels, config, &budget)
        .map_err(|e| format!("ojas-calibrate PlattScaler::fit: {e}"))
}

/// Fit a non-parametric PAVA isotonic calibrator through `ojas-calibrate`.
pub fn fit_isotonic(scores: &[f64], labels: &[bool]) -> Result<IsotonicCalibrator, String> {
    let budget = calibration_budget(scores.len() * 4);
    IsotonicCalibrator::fit(scores, labels, &budget)
        .map_err(|e| format!("ojas-calibrate IsotonicCalibrator::fit: {e}"))
}

/// Compute a multiclass [`CalibrationReport`] (ECE, MCE, Brier score, NLL, reliability bins)
/// through `ojas-calibrate`.
pub fn multiclass_calibration_report(
    probs: &[Vec<f64>],
    refs: &[usize],
    num_bins: usize,
    strategy: BinningStrategy,
) -> Result<CalibrationReport, String> {
    if probs.is_empty() {
        return Err("probs must be non-empty".into());
    }
    let k = probs[0].len();
    let mut flat = Vec::with_capacity(probs.len() * k);
    for row in probs {
        if row.len() != k {
            return Err(format!(
                "inconsistent prob width: expected {k}, got {}",
                row.len()
            ));
        }
        flat.extend_from_slice(row);
    }
    let budget = calibration_budget(flat.len() + probs.len() * 2 + num_bins);
    CalibrationReport::multiclass(&flat, k, refs, num_bins, strategy, &budget)
        .map_err(|e| format!("ojas-calibrate CalibrationReport::multiclass: {e}"))
}

/// Solve an optimal `(t_low, t_high)` selective-classification abstain band through
/// `ojas-calibrate`'s [`DualThresholdSolver`].
pub fn solve_dual_threshold(
    probs: &[f64],
    labels: &[bool],
    objective: &DualThresholdObjective,
) -> Result<DualThresholdSolution, String> {
    let budget = calibration_budget(probs.len() * 8 + objective.max_candidates * 4);
    DualThresholdSolver::solve(probs, labels, objective, &budget)
        .map_err(|e| format!("ojas-calibrate DualThresholdSolver::solve: {e}"))
}

/// Val positives a class needs before a threshold is fit (`metrics.decidability`).
pub const MIN_VAL_POSITIVES: usize = 100;

#[derive(Clone, Debug, PartialEq)]
pub struct OperatingPoint {
    pub threshold: f64,
    pub precision: f64,
    pub recall: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClassThreshold {
    pub option: usize,
    pub val_positives: usize,
    /// `None` is `precision_unattainable_on_val` (recall reported as 0).
    pub at_target: Option<OperatingPoint>,
    /// The highest precision over the candidates and the rows answered there; `None` when the
    /// option is never a top-1.
    pub highest_precision: Option<(f64, usize)>,
}

/// The threshold rule for one class at one target precision, evaluated through `ojas-calibrate`'s
/// [`DualThresholdPolicy`]. `probs[i]` are row i's probabilities over fixture options, `refs[i]`
/// its reference option.
pub fn class_threshold(
    probs: &[Vec<f64>],
    refs: &[usize],
    option: usize,
    target: f64,
) -> ClassThreshold {
    class_threshold_with_min_positives(probs, refs, option, target, MIN_VAL_POSITIVES)
}

/// Same operating-point rule as [`class_threshold`] with an explicit minimum validation positive
/// count.
pub fn class_threshold_with_min_positives(
    probs: &[Vec<f64>],
    refs: &[usize],
    option: usize,
    target: f64,
    min_val_positives: usize,
) -> ClassThreshold {
    let positives = refs.iter().filter(|&&r| r == option).count();
    let mut cand_probs = Vec::new();
    let mut cand_labels = Vec::new();
    for (p, &r) in probs.iter().zip(refs) {
        let mut best = 0;
        for (i, &v) in p.iter().enumerate().skip(1) {
            if v > p[best] {
                best = i;
            }
        }
        if best == option {
            cand_probs.push(p[best]);
            cand_labels.push(r == option);
        }
    }
    let mut cands = cand_probs.clone();
    cands.sort_by(f64::total_cmp);
    cands.dedup();
    let mut highest: Option<(f64, usize)> = None;
    let mut best: Option<OperatingPoint> = None;
    for &t in &cands {
        let Ok(policy) = DualThresholdPolicy::new(0.0, t) else {
            continue;
        };
        let Ok(pt) = policy.evaluate(&cand_probs, &cand_labels) else {
            continue;
        };
        let answered = pt.accepted_count;
        if answered == 0 {
            continue;
        }
        let correct = answered - pt.false_positives;
        let precision = correct as f64 / answered as f64;
        let recall = if positives == 0 {
            0.0
        } else {
            correct as f64 / positives as f64
        };
        highest = match highest {
            Some((hp, ha)) if hp > precision || (hp == precision && ha >= answered) => {
                Some((hp, ha))
            }
            _ => Some((precision, answered)),
        };
        if positives >= min_val_positives && precision >= target {
            best = match best {
                Some(b) if b.recall > recall || (b.recall == recall && b.threshold >= t) => Some(b),
                _ => Some(OperatingPoint {
                    threshold: t,
                    precision,
                    recall,
                }),
            };
        }
    }
    ClassThreshold {
        option,
        val_positives: positives,
        at_target: best,
        highest_precision: highest,
    }
}

/// Export fitted per-class operating thresholds into the `BTreeMap<String, f64>` shape consumed
/// by `qd-runtime::CalibrationEntry::class_thresholds` and `qd-calib-fit`.
///
/// Classes whose target precision was unattainable on validation (`at_target == None`) are
/// omitted. Keys are `option_names[t.option]` when provided, otherwise `t.option.to_string()`.
pub fn export_class_thresholds(
    thresholds: &[ClassThreshold],
    option_names: Option<&[String]>,
) -> std::collections::BTreeMap<String, f64> {
    let mut out = std::collections::BTreeMap::new();
    for ct in thresholds {
        let Some(op) = &ct.at_target else {
            continue;
        };
        let key = option_names
            .and_then(|names| names.get(ct.option))
            .cloned()
            .unwrap_or_else(|| ct.option.to_string());
        out.insert(key, op.threshold);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_calibrate::Calibrator;

    #[test]
    fn ojas_calibrate_helpers_round_trip() {
        let budget = calibration_budget(64);
        // PlattScaler
        let logits = [-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0];
        let labels = [false, false, false, false, true, true, true, true];
        let platt = fit_platt(&logits, &labels, &PlattConfig::default()).unwrap();
        let probs_platt = platt.calibrate(&[-2.0, 2.0], &budget).unwrap();
        assert!(
            probs_platt[0] < probs_platt[1]
                && (0.0..=1.0).contains(&probs_platt[0])
                && (0.0..=1.0).contains(&probs_platt[1])
        );
        let wrapped = Calibrator::Platt(platt);
        let json = wrapped.to_json();
        let restored = Calibrator::from_json(&json).unwrap();
        assert_eq!(restored, wrapped);

        // IsotonicCalibrator
        let scores = [0.1, 0.2, 0.35, 0.4, 0.6, 0.7, 0.85, 0.95];
        let iso = fit_isotonic(&scores, &labels).unwrap();
        let probs_iso = iso.calibrate(&[0.1, 0.95], &budget).unwrap();
        assert!(probs_iso[0] <= probs_iso[1]);

        // Multiclass CalibrationReport
        let probs = vec![
            vec![0.85, 0.15],
            vec![0.10, 0.90],
            vec![0.80, 0.20],
            vec![0.20, 0.80],
        ];
        let refs = [0usize, 1, 0, 1];
        let report =
            multiclass_calibration_report(&probs, &refs, 10, BinningStrategy::FixedWidth).unwrap();
        assert!(report.ece.is_finite() && report.ece >= 0.0);
        assert!(report.brier_score.is_finite() && report.brier_score >= 0.0);

        // DualThresholdSolver
        let sol =
            solve_dual_threshold(&scores, &labels, &DualThresholdObjective::default()).unwrap();
        assert!(sol.policy.t_low() <= sol.policy.t_high());
        assert!(sol.selected.coverage >= 0.0 && sol.selected.coverage <= 1.0);
    }

    #[test]
    fn export_class_thresholds_maps_attainable_classes_only() {
        let thresholds = vec![
            ClassThreshold {
                option: 0,
                val_positives: 120,
                at_target: Some(OperatingPoint {
                    threshold: 0.82,
                    precision: 0.91,
                    recall: 0.65,
                }),
                highest_precision: Some((0.95, 40)),
            },
            ClassThreshold {
                option: 1,
                val_positives: 40,
                at_target: None,
                highest_precision: Some((0.70, 10)),
            },
            ClassThreshold {
                option: 2,
                val_positives: 150,
                at_target: Some(OperatingPoint {
                    threshold: 0.91,
                    precision: 0.92,
                    recall: 0.50,
                }),
                highest_precision: Some((0.92, 80)),
            },
        ];

        let names = vec![
            "sponsors".to_string(),
            "no_sponsorship".to_string(),
            "citizenship_or_clearance_required".to_string(),
        ];
        let named = export_class_thresholds(&thresholds, Some(&names));
        assert_eq!(named.len(), 2);
        assert_eq!(named["sponsors"], 0.82);
        assert_eq!(named["citizenship_or_clearance_required"], 0.91);
        assert!(!named.contains_key("no_sponsorship"));

        let indexed = export_class_thresholds(&thresholds, None);
        assert_eq!(indexed.len(), 2);
        assert_eq!(indexed["0"], 0.82);
        assert_eq!(indexed["2"], 0.91);
    }
}
