//! The MLP head: one hidden layer of width 256, ReLU, trained by AdamW on the weighted
//! cross-entropy (`head_recipe.mlp`, `amendment_2026_11_14_j4_head_trainer.mlp_generator`).
//!
//! Forward and backward are generic over [`Real`] (f32 for training, f64 for the gradient checks).
//! A batch's rows are split into fixed [`CHUNK_ROWS`]-row chunks whose partial sums are combined
//! in index order, so a step does not depend on the thread count. The optimizer step is
//! `qd_train::adamw::adamw_entry_step`, ojas-train's port of `torch.optim.AdamW`, with the L2 as
//! decoupled decay on the two weight matrices and none on the biases.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

use crate::adamw::{EntryState, adamw_entry_step};
use crate::np_random::{Pcg64, default_rng};
use crate::recipe::EntryHyper;

use super::data::Outputs;
use super::metrics::{argmax, macro_f1};

pub const HIDDEN: usize = 256;
pub const BATCH: usize = 256;
pub const MAX_EPOCHS: usize = 100;
pub const PATIENCE: usize = 10;
pub const BETA1: f64 = 0.9;
pub const BETA2: f64 = 0.999;
pub const EPS: f64 = 1e-8;
/// Rows per partial sum within a batch.
pub const CHUNK_ROWS: usize = 32;
/// The generator the ledger row names.
pub const GENERATOR: &str = "numpy-pcg64-default_rng";

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// f32 or f64.
pub trait Real:
    sealed::Sealed
    + Copy
    + PartialOrd
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
{
    const ZERO: Self;
    const ONE: Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn is_finite(self) -> bool;
}

impl Real for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn exp(self) -> Self {
        f32::exp(self)
    }
    fn ln(self) -> Self {
        f32::ln(self)
    }
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
}

impl Real for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn exp(self) -> Self {
        f64::exp(self)
    }
    fn ln(self) -> Self {
        f64::ln(self)
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
}

/// `W1` (`h x d`), `b1` (`h`), `W2` (`k x h`), `b2` (`k`), row-major as `torch.nn.Linear` holds
/// its weight (`out x in`).
#[derive(Clone, Debug, PartialEq)]
pub struct Params<F> {
    pub d: usize,
    pub h: usize,
    pub k: usize,
    pub w1: Vec<F>,
    pub b1: Vec<F>,
    pub w2: Vec<F>,
    pub b2: Vec<F>,
}

impl<F: Real> Params<F> {
    pub fn zeros(d: usize, h: usize, k: usize) -> Self {
        Self {
            d,
            h,
            k,
            w1: vec![F::ZERO; h * d],
            b1: vec![F::ZERO; h],
            w2: vec![F::ZERO; k * h],
            b2: vec![F::ZERO; k],
        }
    }

    /// The four tensors in draw order, by name.
    pub fn named(&self) -> [(&'static str, &[F]); 4] {
        [
            ("w1", &self.w1),
            ("b1", &self.b1),
            ("w2", &self.w2),
            ("b2", &self.b2),
        ]
    }

    fn add(&mut self, o: &Params<F>) {
        for (a, b) in [
            (&mut self.w1, &o.w1),
            (&mut self.b1, &o.b1),
            (&mut self.w2, &o.w2),
            (&mut self.b2, &o.b2),
        ] {
            for (x, y) in a.iter_mut().zip(b) {
                *x += *y;
            }
        }
    }

    fn scale(&mut self, s: F) {
        for t in [&mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2] {
            for v in t.iter_mut() {
                *v = *v * s;
            }
        }
    }
}

/// The registered initialisation: `default_rng([seed])`, draw order W1, b1, W2, b2, row-major;
/// `u = (next_u64 >> 11) * 2^-53`; value `(2u - 1) / sqrt(fan_in)` in f64, cast to f32. Returns
/// the generator, which then shuffles.
pub fn init(d: usize, h: usize, k: usize, seed: u64) -> (Params<f32>, Pcg64) {
    let mut rng = default_rng(&[seed]);
    let mut draw = |n: usize, fan_in: usize| -> Vec<f32> {
        let bound = (fan_in as f64).sqrt();
        (0..n)
            .map(|_| {
                let u = (rng.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
                ((2.0 * u - 1.0) / bound) as f32
            })
            .collect()
    };
    let w1 = draw(h * d, d);
    let b1 = draw(h, d);
    let w2 = draw(k * h, h);
    let b2 = draw(k, h);
    (
        Params {
            d,
            h,
            k,
            w1,
            b1,
            w2,
            b2,
        },
        rng,
    )
}

/// Logits of one row.
pub fn forward<F: Real>(p: &Params<F>, x: &[F]) -> Vec<F> {
    let (_, h, k) = (p.d, p.h, p.k);
    let a1 = hidden(p, x);
    let mut z = vec![F::ZERO; k];
    for (c, zc) in z.iter_mut().enumerate() {
        let mut acc = p.b2[c];
        for (wv, av) in p.w2[c * h..(c + 1) * h].iter().zip(&a1) {
            acc += *wv * relu(*av);
        }
        *zc = acc;
    }
    z
}

/// Pre-activations of the hidden layer.
pub fn hidden<F: Real>(p: &Params<F>, x: &[F]) -> Vec<F> {
    let d = p.d;
    (0..p.h)
        .map(|j| {
            let mut acc = F::ZERO;
            for (wv, xv) in p.w1[j * d..(j + 1) * d].iter().zip(x) {
                acc += *wv * *xv;
            }
            acc + p.b1[j]
        })
        .collect()
}

fn relu<F: Real>(v: F) -> F {
    if v > F::ZERO { v } else { F::ZERO }
}

/// Log-sum-exp and softmax of `z`, max-shifted.
pub fn softmax<F: Real>(z: &[F]) -> (F, Vec<F>) {
    let mut m = z[0];
    for &v in &z[1..] {
        if v > m {
            m = v;
        }
    }
    let e: Vec<F> = z.iter().map(|&v| (v - m).exp()).collect();
    let mut s = F::ZERO;
    for &v in &e {
        s += v;
    }
    (m + s.ln(), e.iter().map(|&v| v / s).collect())
}

/// The batch loss `sum_i w(y_i) CE_i / sum_i w(y_i)` over `rows` of `x` (`n x d`) and its
/// gradient.
pub fn loss_and_grad<F: Real>(
    p: &Params<F>,
    x: &[F],
    y: &[usize],
    class_w: &[F],
    rows: &[usize],
    threads: usize,
) -> (F, Params<F>) {
    let n_chunks = rows.len().div_ceil(CHUNK_ROWS);
    let threads = threads.clamp(1, n_chunks.max(1));
    let mut partials: Vec<Option<(F, F, Params<F>)>> = (0..n_chunks).map(|_| None).collect();
    std::thread::scope(|scope| {
        let per = n_chunks.div_ceil(threads);
        let mut rest: &mut [Option<(F, F, Params<F>)>] = &mut partials;
        let mut first = 0usize;
        while !rest.is_empty() {
            let take = per.min(rest.len());
            let (head, tail) = rest.split_at_mut(take);
            rest = tail;
            let start = first;
            first += take;
            scope.spawn(move || {
                for (j, out) in head.iter_mut().enumerate() {
                    let c = start + j;
                    let lo = c * CHUNK_ROWS;
                    let hi = (lo + CHUNK_ROWS).min(rows.len());
                    *out = Some(chunk(p, x, y, class_w, &rows[lo..hi]));
                }
            });
        }
    });
    let mut loss = F::ZERO;
    let mut wsum = F::ZERO;
    let mut g = Params::zeros(p.d, p.h, p.k);
    for part in partials {
        let (l, w, pg) = part.expect("every chunk was computed");
        loss += l;
        wsum += w;
        g.add(&pg);
    }
    let inv = F::ONE / wsum;
    g.scale(inv);
    (loss * inv, g)
}

/// One chunk's unnormalised loss, weight sum and gradient, rows in order.
fn chunk<F: Real>(
    p: &Params<F>,
    x: &[F],
    y: &[usize],
    class_w: &[F],
    rows: &[usize],
) -> (F, F, Params<F>) {
    let (d, h, k) = (p.d, p.h, p.k);
    let mut g = Params::zeros(d, h, k);
    let mut loss = F::ZERO;
    let mut wsum = F::ZERO;
    for &i in rows {
        let xi = &x[i * d..(i + 1) * d];
        let a1 = hidden(p, xi);
        let act: Vec<F> = a1.iter().map(|&v| relu(v)).collect();
        let mut z = vec![F::ZERO; k];
        for (c, zc) in z.iter_mut().enumerate() {
            let mut acc = p.b2[c];
            for (wv, av) in p.w2[c * h..(c + 1) * h].iter().zip(&act) {
                acc += *wv * *av;
            }
            *zc = acc;
        }
        let (lse, prob) = softmax(&z);
        let wi = class_w[y[i]];
        loss += wi * (lse - z[y[i]]);
        wsum += wi;
        let mut dh = vec![F::ZERO; h];
        for c in 0..k {
            let dz = wi * (prob[c] - if c == y[i] { F::ONE } else { F::ZERO });
            g.b2[c] += dz;
            let w2r = &p.w2[c * h..(c + 1) * h];
            let g2r = &mut g.w2[c * h..(c + 1) * h];
            for j in 0..h {
                g2r[j] += dz * act[j];
                dh[j] += dz * w2r[j];
            }
        }
        for j in 0..h {
            if a1[j] > F::ZERO {
                let da = dh[j];
                g.b1[j] += da;
                for (gv, xv) in g.w1[j * d..(j + 1) * d].iter_mut().zip(xi) {
                    *gv += da * *xv;
                }
            }
        }
    }
    (loss, wsum, g)
}

/// The AdamW state of the four tensors.
pub struct Optim {
    states: [EntryState; 4],
    rows: [EntryHyper; 4],
    lr: f64,
}

impl Optim {
    pub fn new(p: &Params<f32>, lr: f64, l2: f64) -> Self {
        let row = |name: &str, wd: f64| EntryHyper {
            name: name.to_owned(),
            lr_scale: 1.0,
            weight_decay: wd,
            eps: EPS,
            beta1: BETA1,
            beta2: BETA2,
        };
        Self {
            states: [
                EntryState::zeros(p.w1.len()),
                EntryState::zeros(p.b1.len()),
                EntryState::zeros(p.w2.len()),
                EntryState::zeros(p.b2.len()),
            ],
            rows: [row("w1", l2), row("b1", 0.0), row("w2", l2), row("b2", 0.0)],
            lr,
        }
    }

    pub fn step(&mut self, p: &mut Params<f32>, g: &Params<f32>) -> Result<(), String> {
        let tensors: [(&mut Vec<f32>, &Vec<f32>); 4] = [
            (&mut p.w1, &g.w1),
            (&mut p.b1, &g.b1),
            (&mut p.w2, &g.w2),
            (&mut p.b2, &g.b2),
        ];
        for (i, (param, grad)) in tensors.into_iter().enumerate() {
            adamw_entry_step(
                param,
                Some(grad),
                &mut self.states[i],
                &self.rows[i],
                self.lr,
                1.0,
            )
            .map_err(|e| format!("AdamW on {}: {e:?}", self.rows[i].name))?;
        }
        Ok(())
    }
}

/// The val rows an MLP selects its epoch on: standardised features (f32) and each row's
/// reference fixture option.
pub struct ValRows<'a> {
    pub x: &'a [f32],
    pub refs: &'a [usize],
}

pub struct MlpConfig {
    pub lr: f64,
    pub l2: f64,
    pub hidden: usize,
    pub batch: usize,
    pub max_epochs: usize,
    pub patience: usize,
}

impl MlpConfig {
    pub fn registered(lr: f64, l2: f64) -> Self {
        Self {
            lr,
            l2,
            hidden: HIDDEN,
            batch: BATCH,
            max_epochs: MAX_EPOCHS,
            patience: PATIENCE,
        }
    }
}

pub struct MlpFit {
    /// The kept (best-epoch) weights; `None` when the fit diverged.
    pub params: Option<Params<f32>>,
    pub kept_epoch: usize,
    pub val_macro_f1: f64,
    pub epochs_run: usize,
    pub diverged: bool,
}

/// Val macro-F1 of `p` over fixture options.
pub fn val_macro_f1(p: &Params<f32>, outputs: &Outputs, val: &ValRows<'_>) -> f64 {
    let d = p.d;
    let preds: Vec<usize> = val
        .x
        .chunks_exact(d)
        .map(|row| outputs.options[argmax(&forward(p, row))])
        .collect();
    macro_f1(&preds, val.refs, outputs.n_options).value
}

/// A head's train rows for the MLP: `x` is `n x d` standardised f32, `y` each row's output,
/// `class_w` one weight per output.
pub struct TrainRows<'a> {
    pub x: &'a [f32],
    pub y: &'a [usize],
    pub class_w: &'a [f64],
    pub outputs: &'a Outputs,
}

/// Train from the registered init under `seed`.
pub fn fit(
    train: &TrainRows<'_>,
    val: &ValRows<'_>,
    cfg: &MlpConfig,
    seed: u64,
    threads: usize,
) -> Result<MlpFit, String> {
    let (x, y, class_w, outputs) = (train.x, train.y, train.class_w, train.outputs);
    let k = outputs.options.len();
    let n = y.len();
    if n == 0 || k < 2 || x.len() % n != 0 {
        return Err(format!(
            "an MLP head needs rows and two outputs: {n} rows, {k} outputs"
        ));
    }
    let d = x.len() / n;
    if val.refs.is_empty() || val.x.len() != val.refs.len() * d {
        return Err("the MLP needs val rows of the train width".into());
    }
    let cw: Vec<f32> = class_w.iter().map(|&v| v as f32).collect();
    let (mut p, mut rng) = init(d, cfg.hidden, k, seed);
    let mut opt = Optim::new(&p, cfg.lr, cfg.l2);
    let ids: Vec<usize> = (0..n).collect();
    let mut best: Option<(Params<f32>, usize, f64)> = None;
    let mut epochs_run = 0;
    for epoch in 1..=cfg.max_epochs {
        let order = rng.permutation(&ids);
        for batch in order.chunks(cfg.batch) {
            let (loss, g) = loss_and_grad(&p, x, y, &cw, batch, threads);
            if !loss.is_finite()
                || g.named()
                    .iter()
                    .any(|(_, t)| t.iter().any(|v| !v.is_finite()))
            {
                return Ok(MlpFit {
                    params: None,
                    kept_epoch: 0,
                    val_macro_f1: f64::NAN,
                    epochs_run: epoch,
                    diverged: true,
                });
            }
            opt.step(&mut p, &g)?;
        }
        epochs_run = epoch;
        let f1 = val_macro_f1(&p, outputs, val);
        let improved = match &best {
            None => true,
            Some((_, _, b)) => f1 > *b,
        };
        if improved {
            best = Some((p.clone(), epoch, f1));
        }
        let best_epoch = best.as_ref().map_or(0, |b| b.1);
        if epoch - best_epoch >= cfg.patience {
            break;
        }
    }
    let (params, kept_epoch, f1) = best.ok_or("no epoch ran")?;
    Ok(MlpFit {
        params: Some(params),
        kept_epoch,
        val_macro_f1: f1,
        epochs_run,
        diverged: false,
    })
}
