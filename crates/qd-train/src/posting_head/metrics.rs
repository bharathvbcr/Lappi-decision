//! Prediction, val macro-F1, temperature and thresholds (`head_recipe.prediction_and_ties`,
//! `.val_macro_f1`, `amendment_2026_11_14_j4_head_trainer.temperature` and `.thresholds`).

use super::mlp::Real;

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

/// Mean NLL of `softmax(beta z)` at each row's reference output.
fn nll(logits: &[Vec<f64>], refs: &[usize], beta: f64) -> f64 {
    let mut s = 0.0;
    for (z, &r) in logits.iter().zip(refs) {
        let m = z.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(beta * v));
        let lse = m + z.iter().map(|&v| (beta * v - m).exp()).sum::<f64>().ln();
        s += lse - beta * z[r];
    }
    s / logits.len() as f64
}

/// Golden-section search for `beta = 1/T` in `[0.05, 20]` to an interval of width 1e-6.
/// `refs[i]` is the row's output, or `None` when its option has no output (left out, counted).
pub fn fit_temperature(logits: &[Vec<f64>], refs: &[Option<usize>]) -> Result<Temperature, String> {
    let mut z = Vec::new();
    let mut r = Vec::new();
    for (l, o) in logits.iter().zip(refs) {
        if let Some(o) = o {
            z.push(l.clone());
            r.push(*o);
        }
    }
    let excluded = refs.len() - r.len();
    if r.is_empty() {
        return Err("no val row for this slot: no temperature can be fit".into());
    }
    let inv_phi = (5.0f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (BETA_LO, BETA_HI);
    while b - a > BETA_WIDTH {
        let c = b - inv_phi * (b - a);
        let d = a + inv_phi * (b - a);
        if nll(&z, &r, c) < nll(&z, &r, d) {
            b = d;
        } else {
            a = c;
        }
    }
    let beta = 0.5 * (a + b);
    Ok(Temperature {
        beta,
        t: 1.0 / beta,
        at_bound: beta - BETA_LO <= BETA_BOUND_FLAG || BETA_HI - beta <= BETA_BOUND_FLAG,
        rows: r.len(),
        excluded,
    })
}

/// Probabilities over fixture options under temperature `beta`; options without an output get 0.
pub fn option_probs(z: &[f64], beta: f64, options: &[usize], n_options: usize) -> Vec<f64> {
    let m = z.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(beta * v));
    let e: Vec<f64> = z.iter().map(|&v| (beta * v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    let mut p = vec![0.0; n_options];
    for (&o, v) in options.iter().zip(&e) {
        p[o] = v / s;
    }
    p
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

/// The threshold rule for one class at one target precision. `probs[i]` are row i's
/// probabilities over fixture options, `refs[i]` its reference option.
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
    let top: Vec<(usize, f64)> = probs
        .iter()
        .map(|p| {
            let mut best = 0;
            for (i, &v) in p.iter().enumerate().skip(1) {
                if v > p[best] {
                    best = i;
                }
            }
            (best, p[best])
        })
        .collect();
    let positives = refs.iter().filter(|&&r| r == option).count();
    let mut cands: Vec<f64> = top
        .iter()
        .filter(|(o, _)| *o == option)
        .map(|(_, p)| *p)
        .collect();
    cands.sort_by(f64::total_cmp);
    cands.dedup();
    let mut highest: Option<(f64, usize)> = None;
    let mut best: Option<OperatingPoint> = None;
    for &t in &cands {
        let mut answered = 0usize;
        let mut correct = 0usize;
        for ((o, p), &r) in top.iter().zip(refs) {
            if *o == option && *p >= t {
                answered += 1;
                correct += usize::from(r == option);
            }
        }
        if answered == 0 {
            continue;
        }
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
