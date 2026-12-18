//! Per-row `loss_weight` (ruling D4, 2026-12-04) and the choice-only `noul` row, at the objective.
//!
//! * a letter row at weight 0.5 contributes exactly half the gradient (the hidden gradient, the
//!   provider's bank and D17's `d17.delta`) and half the D17 loss of the same row at 1.0;
//! * the batch mean divides by the row count, so a mixed batch is the weighted sum over N;
//! * a span row's head gradient and loss scale the same way;
//! * a weight that is zero, negative, non-finite or above the bound is refused, and so is a
//!   non-unit weight on a letter row the provider's single `row_scale` cannot weight (no D17);
//! * a `noul` letter row (the 17th D17 row) trains toward the abstain row.

mod common;

use common::{ToyBatch, ToyRow, ToySpan, ToySpanHead};
use qd_train::d17::{D17, D17_ROWS};
use qd_train::mock::ToyProvider;
use qd_train::objective::{FtBatch, LetterSpanObjective, LetterTarget};
use qd_train::run_control::ConsumedPrefix;
use qd_train::step::{BankMode, HiddenGrad, RowTargets, SequenceJob, StepProvider};
use qd_train::trainer::{ConsumedBatch, HostParams, MicroLoss, Objective, TrainError};

const V: usize = 40;
const H: usize = 8;

/// A `ToyBatch` with a weight per row.
struct Weighted {
    inner: ToyBatch,
    weights: Vec<f64>,
}

impl ConsumedBatch for Weighted {
    fn index(&self) -> u64 {
        self.inner.index()
    }

    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError> {
        self.inner.fold_into(prefix)
    }
}

impl FtBatch for Weighted {
    type Span = ToySpan;

    fn n_rows(&self) -> usize {
        self.inner.n_rows()
    }

    fn padded_width(&self) -> usize {
        self.inner.padded_width()
    }

    fn row_tokens(&self, row: usize) -> &[u32] {
        self.inner.row_tokens(row)
    }

    fn letter(&self, row: usize) -> Option<LetterTarget> {
        self.inner.letter(row)
    }

    fn span(&self, row: usize) -> Option<&ToySpan> {
        self.inner.span(row)
    }

    fn loss_weight(&self, row: usize) -> f64 {
        self.weights[row]
    }
}

fn ids() -> [u32; D17_ROWS] {
    std::array::from_fn(|k| (k * 2 + 1) as u32)
}

/// One letter row whose answer is D17 row `pick` (16 is noul), distinct tokens per `seed`.
fn letter_row(seed: u32, pick: usize) -> ToyRow {
    let tokens: Vec<u32> = vec![
        (seed * 3 + 1) % V as u32,
        (seed * 5 + 2) % V as u32,
        (seed * 7 + 3) % V as u32,
        ids()[pick],
    ];
    let target = tokens[3];
    ToyRow {
        tokens,
        letter: Some(LetterTarget {
            position: 2,
            target,
        }),
        span: None,
    }
}

fn batch(rows: Vec<ToyRow>, weights: &[f64]) -> Weighted {
    let width = rows.iter().map(|r| r.tokens.len()).max().unwrap_or(0);
    Weighted {
        inner: ToyBatch {
            index: 0,
            bucket: 4,
            width,
            rows,
        },
        weights: weights.to_vec(),
    }
}

type Obj = LetterSpanObjective<Weighted, ToySpanHead>;

fn objective(p: &ToyProvider, d17: bool) -> Obj {
    let o = LetterSpanObjective::new(ToySpanHead::new(H), 0.5).unwrap();
    if d17 {
        o.with_d17(D17::from_embedding(&p.values()[0], V, H, ids()).unwrap())
    } else {
        o
    }
}

/// Drive one planned batch through the provider exactly as the loop does.
fn drive(p: &mut ToyProvider, o: &mut Obj, b: &Weighted) -> Result<MicroLoss, TrainError> {
    let plan = o.plan(b)?;
    let mut sums = Vec::new();
    for (i, s) in plan.sequences.iter().enumerate() {
        let job = SequenceJob {
            tokens: &s.tokens,
            rows: RowTargets {
                positions: &s.positions,
                targets: &s.targets,
                scale: plan.row_scale,
            },
            hidden_at: &s.hidden_at,
        };
        let mode = if i == 0 {
            BankMode::Overwrite
        } else {
            BankMode::Add
        };
        let mut cb = |pos: &[u32], h: &[f32]| -> Result<Vec<f32>, qd_train::step::StepError> {
            o.hidden_grad(i, pos, h, H)
                .map_err(|e| qd_train::step::StepError::Contract(e.to_string()))
        };
        let ext: Option<&mut HiddenGrad<'_>> = if s.hidden_at.is_empty() {
            None
        } else {
            Some(&mut cb)
        };
        sums.push(p.accumulate(&job, mode, ext).unwrap());
    }
    o.close(&sums)
}

/// Every gradient the step produced: the provider's bank, then the objective's host entries.
fn grads(p: &ToyProvider, o: &mut Obj) -> Vec<Vec<f32>> {
    let mut g: Vec<Vec<f32>> = p.grads().iter().map(|s| s.to_vec()).collect();
    g.extend(
        o.host_ref()
            .unwrap()
            .grads()
            .into_iter()
            .flatten()
            .map(<[f32]>::to_vec),
    );
    g
}

fn run(rows: Vec<ToyRow>, weights: &[f64], d17: bool) -> (Vec<Vec<f32>>, MicroLoss) {
    let mut p = ToyProvider::new(V, H, 1, 11).unwrap();
    let mut o = objective(&p, d17);
    let loss = drive(&mut p, &mut o, &batch(rows, weights)).unwrap();
    (grads(&p, &mut o), loss)
}

fn channel(l: &MicroLoss, name: &str) -> f64 {
    l.channels
        .iter()
        .find(|(n, _)| n == name)
        .expect("channel")
        .1
}

fn max_abs(g: &[Vec<f32>]) -> f32 {
    g.iter().flatten().fold(0.0f32, |m, x| m.max(x.abs()))
}

fn assert_close(a: &[Vec<f32>], b: &[Vec<f32>], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: entry count");
    let scale = max_abs(b).max(f32::MIN_POSITIVE);
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.len(), y.len(), "{what}: entry length");
        for (u, v) in x.iter().zip(y) {
            assert!(
                (u - v).abs() <= tol * scale,
                "{what}: {u} vs {v} (scale {scale})"
            );
        }
    }
}

fn scaled(g: &[Vec<f32>], k: f32) -> Vec<Vec<f32>> {
    g.iter()
        .map(|e| e.iter().map(|x| x * k).collect())
        .collect()
}

#[test]
fn a_half_weight_row_contributes_exactly_half_the_gradient() {
    for pick in [0usize, 5, 16] {
        let (full, loss_full) = run(vec![letter_row(1, pick)], &[1.0], true);
        let (half, loss_half) = run(vec![letter_row(1, pick)], &[0.5], true);
        assert!(max_abs(&full) > 0.0, "the control has a gradient");
        assert_close(&half, &scaled(&full, 0.5), 1e-6, "half-weight gradient");
        // D17's own gradient is the entry the weight reaches exactly: bit for bit.
        let (d_full, d_half) = (full.last().unwrap(), half.last().unwrap());
        for (f, h) in d_full.iter().zip(d_half) {
            assert_eq!(
                (f * 0.5).to_bits(),
                h.to_bits(),
                "d17.delta gradient, pick {pick}"
            );
        }
        assert_eq!(
            (channel(&loss_full, "d17") * 0.5).to_bits(),
            channel(&loss_half, "d17").to_bits(),
            "the trained letter loss carries the weight, pick {pick}"
        );
    }
}

#[test]
fn the_batch_mean_divides_by_the_row_count_not_the_weight_sum() {
    let rows = || vec![letter_row(1, 3), letter_row(2, 9)];
    let (ga, _) = run(vec![letter_row(1, 3)], &[1.0], true);
    let (gb, _) = run(vec![letter_row(2, 9)], &[1.0], true);
    let (mixed, loss) = run(rows(), &[0.5, 2.0], true);
    let want: Vec<Vec<f32>> = ga
        .iter()
        .zip(&gb)
        .map(|(a, b)| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (0.5 * x + 2.0 * y) / 2.0)
                .collect()
        })
        .collect();
    assert_close(&mixed, &want, 1e-5, "mixed-weight gradient");
    let (_, la) = run(vec![letter_row(1, 3)], &[1.0], true);
    let (_, lb) = run(vec![letter_row(2, 9)], &[1.0], true);
    let want_loss = (0.5 * channel(&la, "d17") + 2.0 * channel(&lb, "d17")) / 2.0;
    assert!((channel(&loss, "d17") - want_loss).abs() <= 1e-9 * want_loss.abs());
}

#[test]
fn a_unit_weight_is_the_unweighted_objective_bit_for_bit() {
    let rows = || vec![letter_row(1, 3), letter_row(2, 9), letter_row(3, 16)];
    let (a, la) = run(rows(), &[1.0, 1.0, 1.0], true);
    let mut p = ToyProvider::new(V, H, 1, 11).unwrap();
    let mut o = objective(&p, true);
    let plain = batch(rows(), &[1.0, 1.0, 1.0]);
    let lb = drive(&mut p, &mut o, &plain).unwrap();
    let b = grads(&p, &mut o);
    assert_eq!(a, b);
    assert_eq!(la.total.to_bits(), lb.total.to_bits());
}

#[test]
fn a_span_rows_head_gradient_and_loss_scale_with_its_weight() {
    let span_row = || ToyRow {
        tokens: vec![1, 2, 3, 4, 5],
        letter: None,
        span: Some(ToySpan {
            candidates: vec![0, 2, 3],
            start: 1,
            end: 2,
        }),
    };
    let (full, loss_full) = run(vec![span_row()], &[1.0], false);
    let (half, loss_half) = run(vec![span_row()], &[0.5], false);
    assert!(max_abs(&full) > 0.0);
    assert_close(
        &half,
        &scaled(&full, 0.5),
        1e-6,
        "half-weight span gradient",
    );
    assert_eq!(
        (channel(&loss_full, "span") * 0.5).to_bits(),
        channel(&loss_half, "span").to_bits()
    );
}

#[test]
fn a_weight_the_objective_cannot_honour_is_refused_not_ignored() {
    for bad in [0.0, -0.5, f64::NAN, f64::INFINITY, 64.5] {
        let p = ToyProvider::new(V, H, 1, 11).unwrap();
        let mut o = objective(&p, true);
        let err = o
            .plan(&batch(vec![letter_row(1, 0)], &[bad]))
            .expect_err("a bad weight");
        assert!(err.to_string().contains("loss weight"), "{bad}: {err}");
    }
    // Without D17 the provider has one `row_scale` for every row: a non-unit weight cannot be
    // applied, so it is refused; a unit weight still plans.
    let p = ToyProvider::new(V, H, 1, 11).unwrap();
    let mut o = objective(&p, false);
    let err = o
        .plan(&batch(vec![letter_row(1, 0)], &[0.5]))
        .expect_err("no D17, weight 0.5");
    assert!(err.to_string().contains("D17"), "{err}");
    o.plan(&batch(vec![letter_row(1, 0)], &[1.0])).unwrap();
}

#[test]
fn a_noul_row_trains_toward_the_abstain_row() {
    let noul = D17_ROWS - 1;
    let mut p = ToyProvider::new(V, H, 1, 11).unwrap();
    let mut o = objective(&p, true);
    let b = batch(vec![letter_row(1, noul), letter_row(2, noul)], &[1.0, 1.0]);
    let before = channel(&drive(&mut p, &mut o, &b).unwrap(), "d17");
    // The abstain row's delta has a gradient, and a step along it lowers the noul loss.
    let delta = o.d17().unwrap().entries();
    assert_eq!(delta.len(), 1);
    {
        let mut host = o.host().unwrap().values_and_grads();
        let (values, grad) = host
            .iter_mut()
            .find(|(v, _)| v.len() == D17_ROWS * H)
            .expect("d17.delta");
        let g = grad.expect("d17.delta has a gradient").to_vec();
        let noul_row = &g[noul * H..(noul + 1) * H];
        assert!(
            noul_row.iter().any(|x| *x != 0.0),
            "the abstain row gets gradient"
        );
        for (v, g) in values.iter_mut().zip(&g) {
            *v -= 0.5 * g;
        }
    }
    let mut p2 = ToyProvider::new(V, H, 1, 11).unwrap();
    let after = channel(&drive(&mut p2, &mut o, &b).unwrap(), "d17");
    assert!(after < before, "noul loss {before} -> {after}");
}
