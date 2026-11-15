//! J4 posting-head oracle tests (`amendment_2026_11_14_j4_head_trainer.oracle`).
//!
//! Fixtures are `tests/fixtures/posting-head/`, written by `tools/posting_head_oracle.py` from
//! synthetic data only. Tolerances are the registered ones, restated in
//! `preregistration.json` and checked against the constants here.

use std::collections::BTreeMap;
use std::path::PathBuf;

use qd_train::np_random::default_rng;
use qd_train::posting_head::data::{
    Design, Outputs, Standardizer, Weighting, class_weights, row_weights,
};
use qd_train::posting_head::head_file::{self, HeadTensors};
use qd_train::posting_head::lbfgs::{
    Dcsrch, Eval, StopConfig, StopReason, Task, max_abs, minimize,
};
use qd_train::posting_head::linear;
use qd_train::posting_head::metrics::{class_threshold, fit_temperature, macro_f1, option_probs};
use qd_train::posting_head::mlp::{self, Optim, Params};
use serde_json::Value;

fn fixture(name: &str) -> Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/posting-head")
        .join(name);
    serde_json::from_slice(&std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
        .unwrap()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|b| f64::from_bits(b.as_u64().unwrap()))
        .collect()
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|b| f32::from_bits(u32::try_from(b.as_u64().unwrap()).unwrap()))
        .collect()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_u64().unwrap() as usize)
        .collect()
}

// Registered tolerances (amendment_2026_11_14_j4_head_trainer.oracle).
const TIGHT_STOP: f64 = 1e-10;
const PARAM_TOL: f64 = 1e-7;
const OBJ_REL: f64 = 1e-12;
const FD_H: f64 = 1e-6;
const FD_TOL: f64 = 1e-7;
const CLOSED_FORM_TOL: f64 = 1e-6;
const TORCH_F64_REL: f64 = 1e-12;
const TORCH_F32_OF_MAX: f64 = 1e-5;
const TORCH_F32_LOSS_REL: f64 = 1e-6;
const ADAMW_OF_MAX: f64 = 1e-5;

#[test]
fn the_preregistration_file_states_the_constants_the_tests_use() {
    let p = fixture("preregistration.json");
    let t = &p["tolerances"];
    for (key, want) in [
        ("tight_stop", TIGHT_STOP),
        ("param_abs", PARAM_TOL),
        ("objective_rel", OBJ_REL),
        ("fd_h", FD_H),
        ("fd_rel", FD_TOL),
        ("closed_form_abs", CLOSED_FORM_TOL),
        ("torch_f64_rel", TORCH_F64_REL),
        ("torch_f32_of_max", TORCH_F32_OF_MAX),
        ("torch_f32_loss_rel", TORCH_F32_LOSS_REL),
        ("adamw_of_max", ADAMW_OF_MAX),
    ] {
        assert_eq!(t[key].as_f64(), Some(want), "{key}");
    }
}

// ------------------------------------------------------------------------ line search ---

fn phi(name: &str, a: f64, beta: f64) -> (f64, f64) {
    match name {
        "mt1" => (
            -a / (a * a + beta),
            (a * a - beta) / ((a * a + beta) * (a * a + beta)),
        ),
        "mt2" => (
            (a + beta).powf(5.0) - 2.0 * (a + beta).powf(4.0),
            5.0 * (a + beta).powf(4.0) - 8.0 * (a + beta).powf(3.0),
        ),
        "quad" => ((a - beta) * (a - beta), 2.0 * (a - beta)),
        other => panic!("unknown phi {other}"),
    }
}

#[test]
fn the_line_search_takes_scipys_trial_steps() {
    let fx = fixture("dcsrch.json");
    for c in fx["cases"].as_array().unwrap() {
        let name = c["phi"].as_str().unwrap();
        let beta = c["beta"].as_f64().unwrap();
        let gtol = c["gtol"].as_f64().unwrap();
        let stp0 = c["stp0"].as_f64().unwrap();
        let want: Vec<f64> = c["trials"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let mut ls = Dcsrch::new(1e-4, gtol, 1e-14, 0.0, 1e10);
        let (f0, g0) = phi(name, 0.0, beta);
        let (mut stp, mut task) = ls.iterate(stp0, f0, g0);
        let mut trials = Vec::new();
        while task == Task::Fg && trials.len() < 100 {
            trials.push(stp);
            let (f, g) = phi(name, stp, beta);
            (stp, task) = ls.iterate(stp, f, g);
        }
        let label = format!("{name} gtol {gtol} stp0 {stp0}");
        assert_eq!(trials.len(), want.len(), "{label}: {trials:?} vs {want:?}");
        for (a, b) in trials.iter().zip(&want) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                "{label}: trial {a} vs scipy {b}"
            );
        }
        assert_eq!(c["task"].as_str(), Some("CONVERGENCE"), "{label}");
        assert_eq!(task, Task::Convergence, "{label}");
    }
}

// --------------------------------------------------------------------- linear (item 1) ---

struct Toy {
    design: Design,
    y: Vec<usize>,
}

fn linear_toy() -> (Value, Toy) {
    let fx = fixture("linear.json");
    let d = fx["d"].as_u64().unwrap() as usize;
    let k = fx["k"].as_u64().unwrap() as usize;
    let x = f64s(&fx["x_bits"]);
    let y = usizes(&fx["y"]);
    let design = Design::new(d, k, x, y.clone()).unwrap();
    (fx, Toy { design, y })
}

fn weighting(name: &str) -> Weighting {
    match name {
        "none" => Weighting::None,
        "inverse_frequency" => Weighting::InverseFrequency,
        other => panic!("weighting {other}"),
    }
}

fn centred(b: &[f64]) -> Vec<f64> {
    let m = b.iter().sum::<f64>() / b.len() as f64;
    b.iter().map(|v| v - m).collect()
}

#[test]
fn the_linear_head_reaches_scipys_optimum() {
    let (fx, toy) = linear_toy();
    let k = toy.design.k;
    for c in fx["cases"].as_array().unwrap() {
        let l2 = c["l2"].as_f64().unwrap();
        let wt = weighting(c["weighting"].as_str().unwrap());
        let cw = class_weights(&toy.y, k, wt).unwrap();
        assert_eq!(cw, f64s(&c["class_weights_bits"]), "class weights");
        let rw = row_weights(&toy.y, &cw);
        let f_ref = f64::from_bits(c["f_bits"].as_u64().unwrap());
        let w_ref = f64s(&c["w_bits"]);
        let b_ref = f64s(&c["b_centred_bits"]);
        let lam = c["lambda_min"].as_f64().unwrap();

        // "At a tightened stop of 1e-10" is a run configured at 1e-10 with an update cap of
        // 10,000, compared at whatever iterate it returns; reaching the stop is not asserted
        // (amendment_2026_11_14_j4_oracle_tight_stop.clarifies).
        let tight = StopConfig {
            grad_tol: TIGHT_STOP,
            max_updates: 10_000,
            ..StopConfig::REGISTERED
        };
        let fit = linear::fit(&toy.design, &rw, l2, tight, 2).unwrap();
        for (a, b) in fit.w.iter().zip(&w_ref) {
            assert!((a - b).abs() <= PARAM_TOL, "W {a} vs {b} (l2 {l2})");
        }
        for (a, b) in centred(&fit.b).iter().zip(&b_ref) {
            assert!((a - b).abs() <= PARAM_TOL, "b {a} vs {b} (l2 {l2})");
        }
        assert!((fit.minimum.f - f_ref).abs() <= OBJ_REL * f_ref.abs().max(1.0));

        let reg = linear::fit(&toy.design, &rw, l2, StopConfig::REGISTERED, 2).unwrap();
        assert_eq!(reg.minimum.reason, StopReason::Converged);

        // The three assertions amendment_2026_11_14_j4_oracle_tight_stop.added_assertions
        // registers, derived from the algorithm.
        assert_ne!(
            fit.minimum.reason,
            StopReason::IterationCap,
            "l2 {l2}: the tight run hit its cap"
        );
        assert!(
            fit.minimum.f <= reg.minimum.f,
            "l2 {l2}: tight objective {} above the registered-stop run's {}",
            fit.minimum.f,
            reg.minimum.f
        );
        assert!(
            fit.minimum.updates >= reg.minimum.updates,
            "l2 {l2}: update count"
        );
        // POST HOC regression guard (amendment_2026_11_14_j4_oracle_tight_stop.post_hoc_guard):
        // 1e-8 was chosen after reading the four tight-run gradients. Stricter than anything
        // registered; never cited as oracle evidence.
        assert!(
            fit.minimum.max_abs_grad <= 1e-8,
            "l2 {l2}: tight run stopped at max-abs gradient {:e}",
            fit.minimum.max_abs_grad
        );
        let gap = reg.minimum.f - f_ref;
        assert!(
            gap <= 28.0 * 1e-12 / lam + 1e-12,
            "registered-stop gap {gap} (lambda_min {lam})"
        );
    }
}

// -------------------------------------------------------------- finite differences (2) ---

fn uniform(rng: &mut qd_train::np_random::Pcg64) -> f64 {
    ((rng.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)) * 2.0 - 1.0
}

#[test]
fn the_linear_gradient_matches_central_differences() {
    let mut rng = default_rng(&[7]);
    let (n, d, k) = (40, 5, 3);
    let x: Vec<f64> = (0..n * d).map(|_| uniform(&mut rng)).collect();
    let y: Vec<usize> = (0..n).map(|i| (i * 7 + i / 3) % k).collect();
    let design = Design::new(d, k, x, y.clone()).unwrap();
    for wt in [Weighting::None, Weighting::InverseFrequency] {
        let rw = row_weights(&y, &class_weights(&y, k, wt).unwrap());
        let theta: Vec<f64> = (0..k * d + k).map(|_| 0.5 * uniform(&mut rng)).collect();
        let g = linear::objective(&design, &rw, 0.1, &theta, 1).g;
        for p in 0..theta.len() {
            let mut a = theta.clone();
            let mut b = theta.clone();
            a[p] += FD_H;
            b[p] -= FD_H;
            let fd = (linear::objective(&design, &rw, 0.1, &a, 1).f
                - linear::objective(&design, &rw, 0.1, &b, 1).f)
                / (2.0 * FD_H);
            assert!(
                (fd - g[p]).abs() <= FD_TOL * g[p].abs().max(1.0),
                "param {p}: fd {fd} vs {}",
                g[p]
            );
        }
    }
}

fn mlp_f64_case(seed: u64) -> Option<(Params<f64>, Vec<f64>, Vec<usize>)> {
    let mut rng = default_rng(&[seed]);
    let (n, d, h, k) = (20, 4, 6, 3);
    let mut p = Params::<f64>::zeros(d, h, k);
    for t in [&mut p.w1, &mut p.b1, &mut p.w2, &mut p.b2] {
        for v in t.iter_mut() {
            *v = uniform(&mut rng);
        }
    }
    let x: Vec<f64> = (0..n * d).map(|_| uniform(&mut rng)).collect();
    let y: Vec<usize> = (0..n).map(|i| (i * 5 + 1) % k).collect();
    let far = x.chunks_exact(d).all(|row| {
        mlp::hidden(&p, row)
            .iter()
            .all(|a| a.abs() >= 1e-3 + 2.0 * FD_H * 10.0)
    });
    far.then_some((p, x, y))
}

#[test]
fn the_mlp_gradient_matches_central_differences_in_f64() {
    let (p, x, y) = (0..1000)
        .find_map(mlp_f64_case)
        .expect("a seed with every pre-activation away from zero");
    let k = p.k;
    let rows: Vec<usize> = (0..y.len()).collect();
    for wt in [Weighting::None, Weighting::InverseFrequency] {
        let cw = class_weights(&y, k, wt).unwrap();
        let (_, g) = mlp::loss_and_grad(&p, &x, &y, &cw, &rows, 1);
        let names = ["w1", "b1", "w2", "b2"];
        for (ti, name) in names.iter().enumerate() {
            let len = p.named()[ti].1.len();
            for e in 0..len {
                let bump = |delta: f64| {
                    let mut q = p.clone();
                    let t = match ti {
                        0 => &mut q.w1,
                        1 => &mut q.b1,
                        2 => &mut q.w2,
                        _ => &mut q.b2,
                    };
                    t[e] += delta;
                    mlp::loss_and_grad(&q, &x, &y, &cw, &rows, 1).0
                };
                let fd = (bump(FD_H) - bump(-FD_H)) / (2.0 * FD_H);
                let gv = g.named()[ti].1[e];
                assert!(
                    (fd - gv).abs() <= FD_TOL * gv.abs().max(1.0),
                    "{name}[{e}]: fd {fd} vs {gv}"
                );
            }
        }
    }
}

// --------------------------------------------------------------- closed forms (item 3) ---

#[test]
fn an_intercept_only_head_reaches_the_class_frequencies() {
    let counts = [50usize, 30, 15, 5];
    let y: Vec<usize> = counts
        .iter()
        .enumerate()
        .flat_map(|(c, &n)| std::iter::repeat_n(c, n))
        .collect();
    let n = y.len();
    let raw = vec![0.0f32; n * 2];
    let st = Standardizer::fit(&raw, 2).unwrap();
    assert_eq!(st.std, vec![1.0, 1.0], "the std floor sets a zero std to 1");
    let design = Design::new(2, 4, st.apply(&raw).unwrap(), y.clone()).unwrap();
    for wt in [Weighting::None, Weighting::InverseFrequency] {
        let rw = row_weights(&y, &class_weights(&y, 4, wt).unwrap());
        let fit = linear::fit(&design, &rw, 1e-2, StopConfig::REGISTERED, 1).unwrap();
        assert_eq!(fit.minimum.reason, StopReason::Converged);
        assert!(fit.w.iter().all(|&v| v == 0.0), "W stays exactly 0");
        let (_, p) = linear::softmax(&fit.b);
        for c in 0..4 {
            let want = match wt {
                Weighting::None => counts[c] as f64 / n as f64,
                Weighting::InverseFrequency => 0.25,
            };
            assert!(
                (p[c] - want).abs() <= CLOSED_FORM_TOL,
                "{wt:?} class {c}: {}",
                p[c]
            );
        }
    }
}

// --------------------------------------------------------------- determinism (item 4) ---

fn bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn a_linear_fit_does_not_depend_on_threads_and_reports_its_cap() {
    let (_, toy) = linear_toy();
    let rw = row_weights(
        &toy.y,
        &class_weights(&toy.y, toy.design.k, Weighting::InverseFrequency).unwrap(),
    );
    let one = linear::fit(&toy.design, &rw, 1e-2, StopConfig::REGISTERED, 1).unwrap();
    let four = linear::fit(&toy.design, &rw, 1e-2, StopConfig::REGISTERED, 4).unwrap();
    assert_eq!(bytes(&one.w), bytes(&four.w));
    assert_eq!(bytes(&one.b), bytes(&four.b));
    assert_eq!(one.minimum.updates, four.minimum.updates);

    let capped = StopConfig {
        max_updates: 3,
        ..StopConfig::REGISTERED
    };
    let c = linear::fit(&toy.design, &rw, 1e-2, capped, 2).unwrap();
    assert_eq!(c.minimum.reason, StopReason::IterationCap);
    assert_eq!(c.minimum.reason.name(), "iteration_cap");
    assert_eq!(c.minimum.updates, 3);
}

#[test]
fn a_line_search_failure_returns_the_last_accepted_iterate() {
    let (_, toy) = linear_toy();
    let rw = vec![1.0; toy.design.n];
    let p = toy.design.k * toy.design.d + toy.design.k;
    let mut evals = 0usize;
    let failing = minimize(
        |t: &[f64]| {
            evals += 1;
            let e = linear::objective(&toy.design, &rw, 1e-2, t, 1);
            if evals > 6 {
                Eval {
                    f: f64::NAN,
                    g: e.g,
                }
            } else {
                e
            }
        },
        vec![0.0; p],
        StopConfig::REGISTERED,
    )
    .unwrap();
    assert_eq!(failing.reason, StopReason::LineSearchFailure);
    assert!(failing.updates >= 1);
    let reference = minimize(
        |t: &[f64]| linear::objective(&toy.design, &rw, 1e-2, t, 1),
        vec![0.0; p],
        StopConfig {
            max_updates: failing.updates,
            ..StopConfig::REGISTERED
        },
    )
    .unwrap();
    assert_eq!(bytes(&failing.x), bytes(&reference.x));
    assert_eq!(failing.f.to_bits(), reference.f.to_bits());
    assert_eq!(failing.max_abs_grad, max_abs(&reference.g));
}

#[test]
fn an_mlp_step_does_not_depend_on_threads() {
    let (p, _) = mlp::init(8, 16, 3, 0);
    let mut rng = default_rng(&[11]);
    let n = 100;
    let x: Vec<f32> = (0..n * 8).map(|_| uniform(&mut rng) as f32).collect();
    let y: Vec<usize> = (0..n).map(|i| i % 3).collect();
    let rows: Vec<usize> = (0..n).collect();
    let cw = [1.0f32, 2.0, 0.5];
    let (l1, g1) = mlp::loss_and_grad(&p, &x, &y, &cw, &rows, 1);
    let (l4, g4) = mlp::loss_and_grad(&p, &x, &y, &cw, &rows, 4);
    assert_eq!(l1.to_bits(), l4.to_bits());
    assert_eq!(g1, g4);
}

#[test]
fn the_mlp_init_is_the_registered_draw() {
    let (a, _) = mlp::init(5, 4, 3, 2);
    let (b, _) = mlp::init(5, 4, 3, 2);
    let (c, _) = mlp::init(5, 4, 3, 1);
    assert_eq!(a, b);
    assert_ne!(a, c);
    let mut rng = default_rng(&[2]);
    let u = (rng.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
    assert_eq!(a.w1[0], ((2.0 * u - 1.0) / 5f64.sqrt()) as f32);
    for (t, fan) in [(&a.w1, 5.0f64), (&a.b1, 5.0), (&a.w2, 4.0), (&a.b2, 4.0)] {
        assert!(t.iter().all(|&v| f64::from(v).abs() <= 1.0 / fan.sqrt()));
    }
}

// -------------------------------------------------------------- MLP vs torch (item 5) ---

fn torch_params(fx: &Value) -> Params<f64> {
    let (d, h, k) = (
        fx["d"].as_u64().unwrap() as usize,
        fx["h"].as_u64().unwrap() as usize,
        fx["k"].as_u64().unwrap() as usize,
    );
    let i = &fx["init_f64_bits"];
    Params {
        d,
        h,
        k,
        w1: f64s(&i["w1"]),
        b1: f64s(&i["b1"]),
        w2: f64s(&i["w2"]),
        b2: f64s(&i["b2"]),
    }
}

fn to_f32(p: &Params<f64>) -> Params<f32> {
    let c = |v: &Vec<f64>| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
    Params {
        d: p.d,
        h: p.h,
        k: p.k,
        w1: c(&p.w1),
        b1: c(&p.b1),
        w2: c(&p.w2),
        b2: c(&p.b2),
    }
}

#[test]
fn the_mlp_loss_and_gradients_match_torch() {
    let fx = fixture("mlp.json");
    let p64 = torch_params(&fx);
    let p32 = to_f32(&p64);
    let x64 = f64s(&fx["x_bits"]);
    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let y = usizes(&fx["y"]);
    let rows: Vec<usize> = (0..y.len()).collect();
    for c in fx["cases"].as_array().unwrap() {
        let cw64 = f64s(&c["class_weights_bits"]);
        let cw32: Vec<f32> = cw64.iter().map(|&v| v as f32).collect();
        let (l64, g64) = mlp::loss_and_grad(&p64, &x64, &y, &cw64, &rows, 1);
        let t64 = f64::from_bits(c["loss_f64_bits"].as_u64().unwrap());
        assert!((l64 - t64).abs() <= TORCH_F64_REL * t64.abs().max(1.0));
        let (l32, g32) = mlp::loss_and_grad(&p32, &x32, &y, &cw32, &rows, 1);
        let t32 = f64::from(f32::from_bits(c["loss_f32_bits"].as_u64().unwrap() as u32));
        assert!((f64::from(l32) - t32).abs() <= TORCH_F32_LOSS_REL * t32.abs().max(1.0));
        for (ti, (name, _)) in g64.named().iter().enumerate() {
            let want = f64s(&c["grads_f64_bits"][*name]);
            let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
            for (a, b) in g64.named()[ti].1.iter().zip(&want) {
                assert!(
                    (a - b).abs() <= TORCH_F64_REL * scale,
                    "{name} f64 {a} vs {b}"
                );
            }
            let want32 = f32s(&c["grads_f32_bits"][*name]);
            let max32 = want32
                .iter()
                .fold(0.0f64, |m, v| m.max(f64::from(*v).abs()));
            for (a, b) in g32.named()[ti].1.iter().zip(&want32) {
                assert!(
                    (f64::from(*a) - f64::from(*b)).abs() <= TORCH_F32_OF_MAX * max32,
                    "{name} f32 {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn five_adamw_steps_match_torch_with_decay_on_weights_only() {
    let fx = fixture("mlp.json");
    let mut p = to_f32(&torch_params(&fx));
    let x: Vec<f32> = f64s(&fx["x_bits"]).iter().map(|&v| v as f32).collect();
    let y = usizes(&fx["y"]);
    let a = &fx["adamw"];
    let mut opt = Optim::new(&p, a["lr"].as_f64().unwrap(), a["l2"].as_f64().unwrap());
    let cw = vec![1.0f32; p.k];
    for batch in a["batches"].as_array().unwrap() {
        let rows = usizes(batch);
        let (_, g) = mlp::loss_and_grad(&p, &x, &y, &cw, &rows, 1);
        opt.step(&mut p, &g).unwrap();
    }
    for (name, got) in p.named() {
        let want = f32s(&a["final_f32_bits"][name]);
        let max = want.iter().fold(0.0f64, |m, v| m.max(f64::from(*v).abs()));
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (f64::from(*g) - f64::from(*w)).abs() <= ADAMW_OF_MAX * max,
                "{name}: {g} vs {w}"
            );
        }
    }
}

// --------------------------------------------------------------------------- metrics ---

#[test]
fn macro_f1_counts_only_options_with_a_reference_positive() {
    // Option 3 has no reference positive and is left out; option 2 is never predicted: F1 0.
    let preds = [0, 0, 1, 1, 0, 3];
    let refs = [0, 1, 1, 1, 2, 0];
    let m = macro_f1(&preds, &refs, 4);
    let f0 = 2.0 / (2.0 + 2.0 + 1.0);
    let f1 = 4.0 / (4.0 + 0.0 + 1.0);
    assert_eq!(m.per_option, vec![Some(f0), Some(f1), Some(0.0), None]);
    assert!((m.value - (f0 + f1) / 3.0).abs() < 1e-15);
}

#[test]
fn an_option_without_an_output_gets_probability_zero_and_no_threshold_under_100_positives() {
    let p = option_probs(&[0.0, (2.0f64).ln()], 1.0, &[0, 2], 3);
    assert!((p[0] - 1.0 / 3.0).abs() < 1e-15 && p[1] == 0.0 && (p[2] - 2.0 / 3.0).abs() < 1e-15);
    let probs = vec![
        vec![0.9, 0.1],
        vec![0.8, 0.2],
        vec![0.6, 0.4],
        vec![0.3, 0.7],
    ];
    let refs = [0, 0, 1, 1];
    let t = class_threshold(&probs, &refs, 0, 0.9);
    assert_eq!(t.val_positives, 2);
    assert_eq!(
        t.at_target, None,
        "fewer than 100 val positives: precision_unattainable_on_val"
    );
    // Candidates 0.6 (2 of 3), 0.8 (2 of 2), 0.9 (1 of 1): the 1.0 tie goes to more rows.
    assert_eq!(t.highest_precision, Some((1.0, 2)));
}

#[test]
fn a_threshold_at_100_positives_takes_the_largest_recall_meeting_the_target() {
    let mut probs = Vec::new();
    let mut refs = Vec::new();
    for i in 0..200 {
        let p = 0.5 + 0.4 * (i as f64 / 200.0);
        probs.push(vec![p, 1.0 - p]);
        // The top 120 rows by probability are positives, the rest negatives.
        refs.push(usize::from(i < 80));
    }
    let t = class_threshold(&probs, &refs, 0, 0.9);
    let op = t.at_target.unwrap();
    assert_eq!(t.val_positives, 120);
    assert!(op.precision >= 0.9);
    assert_eq!(op.recall, 1.0);
    assert!((op.threshold - (0.5 + 0.4 * 80.0 / 200.0)).abs() < 1e-12 || op.precision == 1.0);
}

#[test]
fn the_temperature_minimises_val_nll_and_flags_a_bound() {
    let logits = vec![
        vec![2.0, 0.0],
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![2.0, 0.0],
    ];
    let refs = [Some(0), Some(1), Some(1), None];
    let t = fit_temperature(&logits, &refs).unwrap();
    assert_eq!((t.rows, t.excluded), (3, 1));
    let nll = |b: f64| {
        let mut s = 0.0;
        for (z, r) in logits.iter().zip(&refs).take(3) {
            let r = r.unwrap();
            let lse = ((b * z[0]).exp() + (b * z[1]).exp()).ln();
            s += lse - b * z[r];
        }
        s / 3.0
    };
    assert!(nll(t.beta) <= nll(t.beta + 1e-3) && nll(t.beta) <= nll(t.beta - 1e-3));
    assert!(!t.at_bound);
    let separable = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let s = fit_temperature(&separable, &[Some(0), Some(1)]).unwrap();
    assert!(s.at_bound && s.beta > 19.99);
    assert!(fit_temperature(&separable, &[None, None]).is_err());
}

// ------------------------------------------------------------------------- head file ---

#[test]
fn a_head_file_names_itself_and_is_read_only() {
    let dir = std::env::temp_dir().join(format!("qd-head-file-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("head.safetensors");
    let _ = std::fs::remove_file(&path);
    let st = Standardizer {
        mean: vec![0.5, -0.5],
        std: vec![1.0, 2.0],
    };
    let mut meta = BTreeMap::new();
    meta.insert("arm".to_owned(), "c_synth".to_owned());
    meta.insert("seed".to_owned(), "0".to_owned());
    let w = [1.0, 2.0, 3.0, 4.0];
    let b = [0.1, -0.1];
    let sha = head_file::write(
        &path,
        &HeadTensors::Linear { w: &w, b: &b, k: 2 },
        &st,
        &meta,
    )
    .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let digest: String = {
        use sha2::{Digest, Sha256};
        Sha256::digest(&bytes)
            .iter()
            .map(|v| format!("{v:02x}"))
            .collect()
    };
    assert_eq!(sha, digest);
    let text = String::from_utf8_lossy(&bytes[8..200]).into_owned();
    assert!(text.contains("\"arm\":\"c_synth\"") && text.contains("\"W\":{\"dtype\":\"F64\""));
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o444
    );
    let f = qd_export::safetensors::SafeTensorsFile::open(&path).unwrap();
    assert_eq!(f.tensors().len(), 4);
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn outputs_list_absent_options_and_refuse_unknown_ones() {
    let (o, y) = Outputs::from_labels(&[2, 0, 2], 4).unwrap();
    assert_eq!(o.options, vec![0, 2]);
    assert_eq!(o.absent, vec![1, 3]);
    assert_eq!(y, vec![1, 0, 1]);
    assert_eq!(o.output_of(2), Some(1));
    assert!(Outputs::from_labels(&[4], 4).is_err());
}

/// Timing probe for planning step 7, on synthetic rows of the 0.8B shape (no real feature, row
/// or label): one linear fit at the registered stop and three MLP epochs. Run by hand in
/// release: `cargo test --release -p qd-train --test posting_head -- --ignored --nocapture`.
#[test]
#[ignore = "timing probe on synthetic data; run by hand in release"]
fn time_a_linear_fit_and_three_mlp_epochs_at_the_0_8b_shape() {
    let (n, d, k) = (6_000usize, 1_024usize, 5usize);
    let mut rng = default_rng(&[99]);
    let means: Vec<f32> = (0..k * d).map(|_| 0.3 * uniform(&mut rng) as f32).collect();
    let y: Vec<usize> = (0..n).map(|i| (i * 7) % k).collect();
    let raw: Vec<f32> = (0..n * d)
        .map(|j| means[y[j / d] * d + j % d] + uniform(&mut rng) as f32)
        .collect();
    let st = Standardizer::fit(&raw, d).unwrap();
    let x64 = st.apply(&raw).unwrap();
    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let (outputs, yo) = Outputs::from_labels(&y, k).unwrap();
    let design = Design::new(d, k, x64, yo.clone()).unwrap();
    let threads = std::thread::available_parallelism()
        .map(|t| t.get().saturating_sub(1).clamp(1, 8))
        .unwrap_or(1);
    let rw = vec![1.0; n];
    let t0 = std::time::Instant::now();
    let lin = linear::fit(&design, &rw, 1e-2, StopConfig::REGISTERED, threads).unwrap();
    eprintln!(
        "linear: {:?} in {:?}, {} updates, {} evals, threads {threads}",
        lin.minimum.reason,
        t0.elapsed(),
        lin.minimum.updates,
        lin.minimum.evals
    );
    let val_x: Vec<f32> = x32[..200 * d].to_vec();
    let val_refs: Vec<usize> = y[..200].to_vec();
    let cw = vec![1.0; k];
    let cfg = mlp::MlpConfig {
        max_epochs: 3,
        ..mlp::MlpConfig::registered(1e-3, 1e-2)
    };
    let t1 = std::time::Instant::now();
    let fit = mlp::fit(
        &mlp::TrainRows {
            x: &x32,
            y: &yo,
            class_w: &cw,
            outputs: &outputs,
        },
        &mlp::ValRows {
            x: &val_x,
            refs: &val_refs,
        },
        &cfg,
        0,
        threads,
    )
    .unwrap();
    eprintln!(
        "mlp: {} epochs in {:?} ({:?} per epoch), threads {threads}",
        fit.epochs_run,
        t1.elapsed(),
        t1.elapsed() / fit.epochs_run as u32
    );
}
