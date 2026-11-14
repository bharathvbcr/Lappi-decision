//! Full-batch L-BFGS with a More-Thuente line search, as
//! `amendment_2026_11_14_j4_head_trainer.lbfgs` registers it.
//!
//! [`Dcsrch`] is a line-for-line port of scipy 1.18.0's `scipy.optimize._dcsrch` (MINPACK-2
//! `dcsrch` and `dcstep`), including its stage test (`g >= 0`) and its `<=` in `dcstep`'s first
//! case; `tests/posting_head.rs` holds its trial steps to scipy's on fixed one-dimensional
//! functions. [`minimize`] is the two-loop recursion around it, in f64, with every dot product
//! summed in index order so a fit is a pure function of its inputs.

/// What one objective evaluation returns: the value and the full gradient.
pub struct Eval {
    pub f: f64,
    pub g: Vec<f64>,
}

/// Registered stop rule and line-search constants. Tests may tighten `grad_tol` or lower
/// `max_updates`; the CLI passes [`StopConfig::REGISTERED`] only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StopConfig {
    pub grad_tol: f64,
    pub max_updates: usize,
    pub history: usize,
    pub max_evals_per_search: usize,
}

impl StopConfig {
    pub const REGISTERED: StopConfig = StopConfig {
        grad_tol: 1e-6,
        max_updates: 1_000,
        history: 10,
        max_evals_per_search: 20,
    };
}

pub const FTOL: f64 = 1e-4;
pub const GTOL: f64 = 0.9;
pub const XTOL: f64 = 1e-14;
pub const STPMIN: f64 = 0.0;
pub const STPMAX: f64 = 1e10;
/// A pair with `s'y <= PAIR_SKIP * y'y` is not stored.
pub const PAIR_SKIP: f64 = 1e-10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Max-abs gradient at or below the tolerance.
    Converged,
    IterationCap,
    LineSearchFailure,
}

impl StopReason {
    pub fn name(self) -> &'static str {
        match self {
            StopReason::Converged => "converged",
            StopReason::IterationCap => "iteration_cap",
            StopReason::LineSearchFailure => "line_search_failure",
        }
    }
}

pub struct Minimum {
    pub x: Vec<f64>,
    pub f: f64,
    pub g: Vec<f64>,
    pub reason: StopReason,
    /// L-BFGS updates taken (accepted line searches), not objective evaluations.
    pub updates: usize,
    pub evals: usize,
    pub max_abs_grad: f64,
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |acc, (x, y)| acc + x * y)
}

pub fn max_abs(g: &[f64]) -> f64 {
    g.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

/// The task a [`Dcsrch`] step leaves, as scipy's byte strings name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    /// Evaluate phi and phi' at the returned step.
    Fg,
    Convergence,
    Warning(&'static str),
    Error(&'static str),
}

/// scipy's `np.sign`: 0 for 0.
fn sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// MINPACK-2 `dcstep`, as scipy 1.18.0 ports it. Returns the new trial step.
#[allow(clippy::too_many_arguments)]
fn dcstep(
    stx: &mut f64,
    fx: &mut f64,
    dx: &mut f64,
    sty: &mut f64,
    fy: &mut f64,
    dy: &mut f64,
    stp: f64,
    fp: f64,
    dp: f64,
    brackt: &mut bool,
    stpmin: f64,
    stpmax: f64,
) -> f64 {
    let sgnd = sign(dp) * sign(*dx);
    let stpf;
    if fp > *fx {
        let theta = 3.0 * (*fx - fp) / (stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if stp < *stx {
            gamma = -gamma;
        }
        let p = (gamma - *dx) + theta;
        let q = ((gamma - *dx) + gamma) + dp;
        let r = p / q;
        let stpc = *stx + r * (stp - *stx);
        let stpq = *stx + ((*dx / ((*fx - fp) / (stp - *stx) + *dx)) / 2.0) * (stp - *stx);
        stpf = if (stpc - *stx).abs() <= (stpq - *stx).abs() {
            stpc
        } else {
            stpc + (stpq - stpc) / 2.0
        };
        *brackt = true;
    } else if sgnd < 0.0 {
        let theta = 3.0 * (*fx - fp) / (stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dx;
        let r = p / q;
        let stpc = stp + r * (*stx - stp);
        let stpq = stp + (dp / (dp - *dx)) * (*stx - stp);
        stpf = if (stpc - stp).abs() > (stpq - stp).abs() {
            stpc
        } else {
            stpq
        };
        *brackt = true;
    } else if dp.abs() < dx.abs() {
        let theta = 3.0 * (*fx - fp) / (stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).max(0.0).sqrt();
        if stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = (gamma + (*dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < 0.0 && gamma != 0.0 {
            stp + r * (*stx - stp)
        } else if stp > *stx {
            stpmax
        } else {
            stpmin
        };
        let stpq = stp + (dp / (dp - *dx)) * (*stx - stp);
        if *brackt {
            let mut f = if (stpc - stp).abs() < (stpq - stp).abs() {
                stpc
            } else {
                stpq
            };
            if stp > *stx {
                f = (stp + 0.66 * (*sty - stp)).min(f);
            } else {
                f = (stp + 0.66 * (*sty - stp)).max(f);
            }
            stpf = f;
        } else {
            let f = if (stpc - stp).abs() > (stpq - stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = f.clamp(stpmin, stpmax);
        }
    } else if *brackt {
        let theta = 3.0 * (fp - *fy) / (*sty - stp) + *dy + dp;
        let s = theta.abs().max(dy.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dy / s) * (dp / s)).sqrt();
        if stp > *sty {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dy;
        let r = p / q;
        stpf = stp + r * (*sty - stp);
    } else if stp > *stx {
        stpf = stpmax;
    } else {
        stpf = stpmin;
    }
    if fp > *fx {
        *sty = stp;
        *fy = fp;
        *dy = dp;
    } else {
        if sgnd < 0.0 {
            *sty = *stx;
            *fy = *fx;
            *dy = *dx;
        }
        *stx = stp;
        *fx = fp;
        *dx = dp;
    }
    stpf
}

/// scipy's `np.clip` for a scalar.
fn clip(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}

/// MINPACK-2 `dcsrch` as scipy 1.18.0's `DCSRCH._iterate`: a state machine driven by the caller.
pub struct Dcsrch {
    ftol: f64,
    gtol: f64,
    xtol: f64,
    stpmin: f64,
    stpmax: f64,
    started: bool,
    brackt: bool,
    stage: u8,
    ginit: f64,
    gtest: f64,
    gx: f64,
    gy: f64,
    finit: f64,
    fx: f64,
    fy: f64,
    stx: f64,
    sty: f64,
    stmin: f64,
    stmax: f64,
    width: f64,
    width1: f64,
}

impl Dcsrch {
    pub fn new(ftol: f64, gtol: f64, xtol: f64, stpmin: f64, stpmax: f64) -> Self {
        Self {
            ftol,
            gtol,
            xtol,
            stpmin,
            stpmax,
            started: false,
            brackt: false,
            stage: 1,
            ginit: 0.0,
            gtest: 0.0,
            gx: 0.0,
            gy: 0.0,
            finit: 0.0,
            fx: 0.0,
            fy: 0.0,
            stx: 0.0,
            sty: 0.0,
            stmin: 0.0,
            stmax: 0.0,
            width: 0.0,
            width1: 0.0,
        }
    }

    /// One call of `_iterate`: `(stp, f, g)` in, the next step and task out. The first call
    /// passes phi(0) and phi'(0) with the initial step.
    pub fn iterate(&mut self, stp: f64, f: f64, g: f64) -> (f64, Task) {
        const P5: f64 = 0.5;
        const P66: f64 = 0.66;
        const XTRAPL: f64 = 1.1;
        const XTRAPU: f64 = 4.0;
        if !self.started {
            let mut err = None;
            if stp < self.stpmin {
                err = Some("STP .LT. STPMIN");
            }
            if stp > self.stpmax {
                err = Some("STP .GT. STPMAX");
            }
            if g >= 0.0 {
                err = Some("INITIAL G .GE. ZERO");
            }
            if self.ftol < 0.0 {
                err = Some("FTOL .LT. ZERO");
            }
            if self.gtol < 0.0 {
                err = Some("GTOL .LT. ZERO");
            }
            if self.xtol < 0.0 {
                err = Some("XTOL .LT. ZERO");
            }
            if self.stpmin < 0.0 {
                err = Some("STPMIN .LT. ZERO");
            }
            if self.stpmax < self.stpmin {
                err = Some("STPMAX .LT. STPMIN");
            }
            if let Some(e) = err {
                return (stp, Task::Error(e));
            }
            self.started = true;
            self.brackt = false;
            self.stage = 1;
            self.finit = f;
            self.ginit = g;
            self.gtest = self.ftol * self.ginit;
            self.width = self.stpmax - self.stpmin;
            self.width1 = self.width / P5;
            self.stx = 0.0;
            self.fx = self.finit;
            self.gx = self.ginit;
            self.sty = 0.0;
            self.fy = self.finit;
            self.gy = self.ginit;
            self.stmin = 0.0;
            self.stmax = stp + XTRAPU * stp;
            return (stp, Task::Fg);
        }
        let ftest = self.finit + stp * self.gtest;
        if self.stage == 1 && f <= ftest && g >= 0.0 {
            self.stage = 2;
        }
        let mut task = Task::Fg;
        if self.brackt && (stp <= self.stmin || stp >= self.stmax) {
            task = Task::Warning("ROUNDING ERRORS PREVENT PROGRESS");
        }
        if self.brackt && self.stmax - self.stmin <= self.xtol * self.stmax {
            task = Task::Warning("XTOL TEST SATISFIED");
        }
        if stp == self.stpmax && f <= ftest && g <= self.gtest {
            task = Task::Warning("STP = STPMAX");
        }
        if stp == self.stpmin && (f > ftest || g >= self.gtest) {
            task = Task::Warning("STP = STPMIN");
        }
        if f <= ftest && g.abs() <= self.gtol * -self.ginit {
            task = Task::Convergence;
        }
        if task != Task::Fg {
            return (stp, task);
        }
        let mut stp = stp;
        if self.stage == 1 && f <= self.fx && f > ftest {
            let fm = f - stp * self.gtest;
            let mut fxm = self.fx - self.stx * self.gtest;
            let mut fym = self.fy - self.sty * self.gtest;
            let gm = g - self.gtest;
            let mut gxm = self.gx - self.gtest;
            let mut gym = self.gy - self.gtest;
            stp = dcstep(
                &mut self.stx,
                &mut fxm,
                &mut gxm,
                &mut self.sty,
                &mut fym,
                &mut gym,
                stp,
                fm,
                gm,
                &mut self.brackt,
                self.stmin,
                self.stmax,
            );
            self.fx = fxm + self.stx * self.gtest;
            self.fy = fym + self.sty * self.gtest;
            self.gx = gxm + self.gtest;
            self.gy = gym + self.gtest;
        } else {
            stp = dcstep(
                &mut self.stx,
                &mut self.fx,
                &mut self.gx,
                &mut self.sty,
                &mut self.fy,
                &mut self.gy,
                stp,
                f,
                g,
                &mut self.brackt,
                self.stmin,
                self.stmax,
            );
        }
        if self.brackt {
            if (self.sty - self.stx).abs() >= P66 * self.width1 {
                stp = self.stx + P5 * (self.sty - self.stx);
            }
            self.width1 = self.width;
            self.width = (self.sty - self.stx).abs();
        }
        if self.brackt {
            self.stmin = self.stx.min(self.sty);
            self.stmax = self.stx.max(self.sty);
        } else {
            self.stmin = stp + XTRAPL * (stp - self.stx);
            self.stmax = stp + XTRAPU * (stp - self.stx);
        }
        stp = clip(stp, self.stpmin, self.stpmax);
        if (self.brackt && (stp <= self.stmin || stp >= self.stmax))
            || (self.brackt && self.stmax - self.stmin <= self.xtol * self.stmax)
        {
            stp = self.stx;
        }
        (stp, Task::Fg)
    }
}

/// One line search's outcome.
pub enum Search {
    Accepted { stp: f64, x: Vec<f64>, at: Eval },
    Failed,
}

/// A search along `d` from `x` (value `f0`, directional derivative `g0d < 0`), first trial step
/// 1, at most `max_evals` objective evaluations. A warning, an error, the cap, or a non-finite
/// value or gradient at a trial point is a failure.
pub fn line_search<F>(
    objective: &mut F,
    x: &[f64],
    d: &[f64],
    f0: f64,
    g0d: f64,
    max_evals: usize,
    evals: &mut usize,
) -> Search
where
    F: FnMut(&[f64]) -> Eval,
{
    let mut ls = Dcsrch::new(FTOL, GTOL, XTOL, STPMIN, STPMAX);
    let (mut stp, task) = ls.iterate(1.0, f0, g0d);
    if task != Task::Fg {
        return Search::Failed;
    }
    let mut used = 0usize;
    loop {
        if used == max_evals {
            return Search::Failed;
        }
        let xt: Vec<f64> = x.iter().zip(d).map(|(a, b)| a + stp * b).collect();
        let at = objective(&xt);
        used += 1;
        *evals += 1;
        if !at.f.is_finite() || at.g.iter().any(|v| !v.is_finite()) {
            return Search::Failed;
        }
        let gd = dot(&at.g, d);
        let (next, task) = ls.iterate(stp, at.f, gd);
        match task {
            Task::Convergence => return Search::Accepted { stp, x: xt, at },
            Task::Fg => stp = next,
            Task::Warning(_) | Task::Error(_) => return Search::Failed,
        }
    }
}

/// Minimise from `x0` under `stop`. A non-finite value or gradient at `x0` is an error.
pub fn minimize<F>(mut objective: F, x0: Vec<f64>, stop: StopConfig) -> Result<Minimum, String>
where
    F: FnMut(&[f64]) -> Eval,
{
    let mut x = x0;
    let mut cur = objective(&x);
    let mut evals = 1usize;
    if !cur.f.is_finite() || cur.g.iter().any(|v| !v.is_finite()) {
        return Err("the objective is not finite at the starting point".into());
    }
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let mut updates = 0usize;
    let finish = |x: Vec<f64>, cur: Eval, reason, updates, evals| {
        let m = max_abs(&cur.g);
        Minimum {
            x,
            f: cur.f,
            g: cur.g,
            reason,
            updates,
            evals,
            max_abs_grad: m,
        }
    };
    loop {
        if max_abs(&cur.g) <= stop.grad_tol {
            return Ok(finish(x, cur, StopReason::Converged, updates, evals));
        }
        if updates >= stop.max_updates {
            return Ok(finish(x, cur, StopReason::IterationCap, updates, evals));
        }
        let mut d = two_loop(&cur.g, &s_hist, &y_hist);
        let mut gd = dot(&cur.g, &d);
        if gd >= 0.0 || gd.is_nan() || d.iter().any(|v| !v.is_finite()) {
            s_hist.clear();
            y_hist.clear();
            d = cur.g.iter().map(|v| -v).collect();
            gd = dot(&cur.g, &d);
        }
        match line_search(
            &mut objective,
            &x,
            &d,
            cur.f,
            gd,
            stop.max_evals_per_search,
            &mut evals,
        ) {
            Search::Failed => {
                return Ok(finish(
                    x,
                    cur,
                    StopReason::LineSearchFailure,
                    updates,
                    evals,
                ));
            }
            Search::Accepted { x: xn, at, .. } => {
                let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
                let y: Vec<f64> = at.g.iter().zip(&cur.g).map(|(a, b)| a - b).collect();
                let sy = dot(&s, &y);
                let yy = dot(&y, &y);
                if sy > PAIR_SKIP * yy {
                    if s_hist.len() == stop.history {
                        s_hist.remove(0);
                        y_hist.remove(0);
                    }
                    s_hist.push(s);
                    y_hist.push(y);
                }
                x = xn;
                cur = at;
                updates += 1;
            }
        }
    }
}

/// The two-loop recursion: `-H g`, with H0 = (s'y / y'y) I from the newest pair, I without one.
fn two_loop(g: &[f64], s: &[Vec<f64>], y: &[Vec<f64>]) -> Vec<f64> {
    let m = s.len();
    let mut q = g.to_vec();
    let mut alpha = vec![0.0; m];
    let rho: Vec<f64> = (0..m).map(|i| 1.0 / dot(&y[i], &s[i])).collect();
    for i in (0..m).rev() {
        alpha[i] = rho[i] * dot(&s[i], &q);
        for (qv, yv) in q.iter_mut().zip(&y[i]) {
            *qv -= alpha[i] * yv;
        }
    }
    let gamma = match m {
        0 => 1.0,
        _ => dot(&s[m - 1], &y[m - 1]) / dot(&y[m - 1], &y[m - 1]),
    };
    let mut r: Vec<f64> = q.iter().map(|v| gamma * v).collect();
    for i in 0..m {
        let beta = rho[i] * dot(&y[i], &r);
        for (rv, sv) in r.iter_mut().zip(&s[i]) {
            *rv += sv * (alpha[i] - beta);
        }
    }
    r.iter().map(|v| -v).collect()
}
