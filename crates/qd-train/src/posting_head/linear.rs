//! The linear head: per-slot multinomial logistic regression on standardised features, fit by
//! [`super::lbfgs::minimize`] from zero (`head_recipe.objective` and `.linear`).
//!
//! Parameters are `W` (`k x d`, row-major) then `b` (`k`). The objective is
//! `sum_i w(y_i) CE_i / sum_i w(y_i) + (L2 / 2) ||W||_F^2`, the bias unpenalised, in f64. Rows are
//! summed in fixed [`CHUNK_ROWS`]-row chunks and the chunks combined in index order, so the value
//! and gradient do not depend on how many threads computed the chunks.

use super::data::Design;
use super::lbfgs::{Eval, Minimum, StopConfig, minimize};

/// Rows per partial sum.
pub const CHUNK_ROWS: usize = 256;

/// One chunk's value and gradient, filled by whichever thread computed it.
type Partial = Option<(f64, Vec<f64>)>;

/// The fitted parameters and how the fit stopped.
pub struct LinearFit {
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub minimum: Minimum,
}

/// Value and gradient of the objective at `theta = [W, b]`.
pub fn objective(
    design: &Design,
    row_weight: &[f64],
    l2: f64,
    theta: &[f64],
    threads: usize,
) -> Eval {
    let (k, d) = (design.k, design.d);
    let n_chunks = design.n.div_ceil(CHUNK_ROWS);
    let threads = threads.clamp(1, n_chunks.max(1));
    let mut partials: Vec<Partial> = (0..n_chunks).map(|_| None).collect();
    std::thread::scope(|scope| {
        let mut slots: Vec<&mut [Partial]> = Vec::new();
        let per = n_chunks.div_ceil(threads);
        let mut rest: &mut [Partial] = &mut partials;
        while !rest.is_empty() {
            let take = per.min(rest.len());
            let (head, tail) = rest.split_at_mut(take);
            slots.push(head);
            rest = tail;
        }
        let mut first = 0usize;
        for slot in slots {
            let start = first;
            first += slot.len();
            scope.spawn(move || {
                for (j, out) in slot.iter_mut().enumerate() {
                    *out = Some(chunk(design, row_weight, theta, start + j));
                }
            });
        }
    });
    let mut f = 0.0;
    let mut g = vec![0.0; k * d + k];
    for p in partials {
        let (pf, pg) = p.expect("every chunk was computed");
        f += pf;
        for (a, v) in g.iter_mut().zip(&pg) {
            *a += v;
        }
    }
    let wsum: f64 = row_weight.iter().sum();
    f /= wsum;
    for v in g.iter_mut() {
        *v /= wsum;
    }
    let w = &theta[..k * d];
    let mut pen = 0.0;
    for (i, wv) in w.iter().enumerate() {
        pen += wv * wv;
        g[i] += l2 * wv;
    }
    f += 0.5 * l2 * pen;
    Eval { f, g }
}

/// One chunk's weighted sum of cross-entropies and of their gradients, rows in order.
fn chunk(design: &Design, row_weight: &[f64], theta: &[f64], c: usize) -> (f64, Vec<f64>) {
    let (k, d) = (design.k, design.d);
    let (w, b) = theta.split_at(k * d);
    let lo = c * CHUNK_ROWS;
    let hi = (lo + CHUNK_ROWS).min(design.n);
    let mut f = 0.0;
    let mut g = vec![0.0; k * d + k];
    let mut z = vec![0.0; k];
    for i in lo..hi {
        let x = design.row(i);
        for (cls, zc) in z.iter_mut().enumerate() {
            *zc = b[cls] + super::lbfgs::dot(&w[cls * d..(cls + 1) * d], x);
        }
        let (lse, p) = softmax(&z);
        let y = design.y[i];
        let wi = row_weight[i];
        f += wi * (lse - z[y]);
        for cls in 0..k {
            let r = wi * (p[cls] - if cls == y { 1.0 } else { 0.0 });
            let gw = &mut g[cls * d..(cls + 1) * d];
            for (gv, xv) in gw.iter_mut().zip(x) {
                *gv += r * xv;
            }
            g[k * d + cls] += r;
        }
    }
    (f, g)
}

/// Log-sum-exp and the softmax of `z`, max-shifted.
pub fn softmax(z: &[f64]) -> (f64, Vec<f64>) {
    let m = z.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v));
    let e: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    (m + s.ln(), e.iter().map(|v| v / s).collect())
}

/// Fit from `W = 0, b = 0`.
pub fn fit(
    design: &Design,
    row_weight: &[f64],
    l2: f64,
    stop: StopConfig,
    threads: usize,
) -> Result<LinearFit, String> {
    if design.n == 0 || design.k < 2 {
        return Err(format!(
            "a linear head needs rows and two outputs: {} rows, {} outputs",
            design.n, design.k
        ));
    }
    if row_weight.len() != design.n {
        return Err("one weight per row".into());
    }
    let x0 = vec![0.0; design.k * design.d + design.k];
    let minimum = minimize(
        |theta| objective(design, row_weight, l2, theta, threads),
        x0,
        stop,
    )?;
    let (w, b) = minimum.x.split_at(design.k * design.d);
    Ok(LinearFit {
        w: w.to_vec(),
        b: b.to_vec(),
        minimum,
    })
}

/// Logits of every row of `x` (`n x d`, standardised) under `(w, b)` with `b.len()` outputs.
pub fn logits(x: &[f64], d: usize, w: &[f64], b: &[f64]) -> Vec<Vec<f64>> {
    x.chunks_exact(d)
        .map(|row| {
            (0..b.len())
                .map(|c| b[c] + super::lbfgs::dot(&w[c * d..(c + 1) * d], row))
                .collect()
        })
        .collect()
}
