//! The loop end to end on the CPU: `ToyProvider` (a real tiny model) under Lappi's letter +
//! span objective with a toy pointer head. What each test pins:
//!
//! * the provider's and the head's gradients are the loss's (central differences), so the
//!   loop tests below are not checking a tautology;
//! * one step of `train` is exactly the composed step: sequences into the bank with the
//!   batch-mean scales, clip over tower and head, AdamW per entry with Lappi's weight decay;
//! * two runs are the same bits; a resume of 6 + 6 steps is the uninterrupted 12;
//! * a non-finite loss or gradient stops the run before any moment moves;
//! * the wall-clock cap stops only between groups; a partial group, a backwards index, a
//!   layer-wise rate on a provider without one, another seed or shard digest on resume are
//!   refused.
//!
//! The consumed digest is ojas's cursor digest (ojas-train/src/lappi/run_control.rs:475,
//! `cursor_digest(epoch_link, shard_digest, seed, epoch, consumed_in_epoch)`, taken at
//! trainer.rs:1262-1270): it binds where the run is, not what the batches held, and a resume
//! checks that cursor (trainer.rs:1274-1283) and then skips to its index without reading the
//! skipped batches (trainer.rs:1284-1323). The tests below pin it against that function.

mod common;

use std::cell::Cell;
use std::path::{Path, PathBuf};

use common::{ToyBatch, ToyRow, ToySpan, ToySpanHead};
use qd_train::adamw::{Moments, adamw_update};
use qd_train::mock::{SplitMix, ToyProvider};
use qd_train::objective::{LetterSpanObjective, LetterTarget};
use qd_train::recipe::{self, LowerLayers, OptimizerRecipe};
use qd_train::run_control::{Clock, MonotonicClock, WallClockCap, cursor_digest};
use qd_train::schedule::LrSchedule;
use qd_train::step::{
    AdamWConfig, BankMode, HiddenGrad, RowTargets, SequenceJob, StepError, StepProvider,
};
use qd_train::trainer::{
    CheckpointPolicy, EpochSource, EtaRule, Hooks, LappiTrainConfig, MicroLoss, Objective,
    Progress, ResumeState, Termination, TrainError, TrainResult, parameters_digest, train,
    train_epochs,
};

const V: usize = 13;
const H: usize = 4;
const L: usize = 2;
const LR: f64 = 3e-2;

type Obj = LetterSpanObjective<ToyBatch, ToySpanHead>;

/// The toy shard set's content digest (any non-empty lower-hex sha256 stands in for one).
const TOY_SHARD_DIGEST: &str = "5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a";

fn batch(index: u64, seed: u64) -> ToyBatch {
    let mut rng = SplitMix::new(seed.wrapping_mul(7919).wrapping_add(index));
    let mut rows = Vec::new();
    let tok = |n: usize, rng: &mut SplitMix| -> Vec<u32> {
        (0..n).map(|_| (rng.next_u64() % V as u64) as u32).collect()
    };
    for _ in 0..2 {
        let n = 4 + (rng.next_u64() % 4) as usize;
        let tokens = tok(n, &mut rng);
        let letter = LetterTarget {
            position: (n - 2) as u32,
            target: tokens[n - 1],
        };
        rows.push(ToyRow {
            tokens,
            letter: Some(letter),
            span: None,
        });
    }
    let n = 6 + (rng.next_u64() % 3) as usize;
    let tokens = tok(n, &mut rng);
    let candidates = vec![0u32, 2, 3, (n - 1) as u32];
    let start = (rng.next_u64() % 5) as usize;
    let end = start.max((rng.next_u64() % 5) as usize);
    rows.push(ToyRow {
        tokens,
        letter: None,
        span: Some(ToySpan {
            candidates,
            start,
            end,
        }),
    });
    let width = rows.iter().map(|r| r.tokens.len()).max().unwrap();
    ToyBatch {
        index,
        bucket: 1,
        width,
        rows,
    }
}

fn batches(n: u64, seed: u64) -> Vec<Result<ToyBatch, TrainError>> {
    (0..n).map(|i| Ok(batch(i, seed))).collect()
}

fn config(total: u64) -> LappiTrainConfig {
    LappiTrainConfig::new(
        LrSchedule::real_ft(LR, total).unwrap(),
        OptimizerRecipe::adamw(LR)
            .with_beta2(recipe::DEFAULT_BETA2)
            .with_lower_layers(None),
        WallClockCap::new(3600.0).unwrap(),
    )
    .with_grad_accum(1)
    .with_max_grad_norm(recipe::MAX_GRAD_NORM)
    .with_epoch(0)
    .with_epochs(1)
    .with_seed(7)
    .with_checkpoint(None)
    .with_eta(None)
}

fn fresh() -> (ToyProvider, Obj) {
    (
        ToyProvider::new(V, H, L, 11).unwrap(),
        LetterSpanObjective::new(ToySpanHead::new(H), 0.75)
            .unwrap()
            // ojas 26f027f9: a checkpointed or resumed run binds its shard set's digest.
            .with_shard_digest(TOY_SHARD_DIGEST),
    )
}

fn run(
    p: &mut ToyProvider,
    o: &mut Obj,
    data: Vec<Result<ToyBatch, TrainError>>,
    cfg: &LappiTrainConfig,
) -> Result<TrainResult, TrainError> {
    train(
        p,
        o,
        data,
        cfg,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("qd-train-{tag}-{}", std::process::id()));
    if d.exists() {
        std::fs::remove_dir_all(&d).unwrap();
    }
    d
}

// ---- the gradients are the loss's ----------------------------------------------------------

#[test]
fn toy_provider_gradients_match_central_differences() {
    let mut p = ToyProvider::new(V, H, L, 3).unwrap();
    let tokens = [1u32, 5, 7, 2, 9, 4];
    let positions = [1u32, 4];
    let targets = [7u32, 4];
    let hidden_at = [0u32, 3];
    let c: Vec<f32> = (0..hidden_at.len() * H)
        .map(|i| 0.1 * (i as f32) - 0.3)
        .collect();
    let scale = 0.5f32;
    let job = SequenceJob {
        tokens: &tokens,
        rows: RowTargets {
            positions: &positions,
            targets: &targets,
            scale,
        },
        hidden_at: &hidden_at,
    };
    // total = scale * rows + sum_k c_k . x[hidden_at[k]]
    let total = |p: &ToyProvider| -> f64 {
        let x = p.hidden_states(&tokens);
        let ext: f64 = hidden_at
            .iter()
            .enumerate()
            .map(|(k, &pos)| {
                (0..H)
                    .map(|i| f64::from(c[k * H + i] * x[pos as usize][i]))
                    .sum::<f64>()
            })
            .sum();
        f64::from(scale) * p.row_loss(&job).unwrap() + ext
    };
    let cc = c.clone();
    let mut ext = move |_: &[u32], _: &[f32]| -> Result<Vec<f32>, StepError> { Ok(cc.clone()) };
    let ext_ref: &mut HiddenGrad<'_> = &mut ext;
    p.accumulate(&job, BankMode::Overwrite, Some(ext_ref))
        .unwrap();
    let grads = p.grads().to_vec();
    let mut checked = 0;
    for (e, ge) in grads.iter().enumerate() {
        for i in (0..ge.len()).step_by(3) {
            let g = f64::from(ge[i]);
            if g.abs() < 1e-3 {
                continue;
            }
            let eps = 1e-2f32;
            let x0 = p.values()[e][i];
            p.values_mut()[e][i] = x0 + eps;
            let up = total(&p);
            p.values_mut()[e][i] = x0 - eps;
            let down = total(&p);
            p.values_mut()[e][i] = x0;
            let fd = (up - down) / (2.0 * f64::from(eps));
            assert!(
                (fd - g).abs() <= 2e-2 * g.abs().max(1e-2),
                "entry {e}[{i}]: analytic {g} vs central {fd}"
            );
            checked += 1;
        }
    }
    assert!(checked > 20, "only {checked} gradients checked");
}

#[test]
fn the_toy_heads_gradients_match_central_differences() {
    let mut head = ToySpanHead::new(H);
    let span = ToySpan {
        candidates: vec![0, 2, 5],
        start: 1,
        end: 3,
    };
    let hidden: Vec<f32> = (0..3 * H).map(|i| (i as f32 * 0.37).sin()).collect();
    use qd_train::objective::SpanHead;
    let (loss, dh) = head
        .loss_and_grad(&span, &span.candidates, &hidden, H, 1.0)
        .unwrap();
    assert!((loss - head.row_loss(&span, &hidden, H)).abs() < 1e-9);
    for i in 0..hidden.len() {
        let mut up = hidden.clone();
        up[i] += 1e-3;
        let mut dn = hidden.clone();
        dn[i] -= 1e-3;
        let fd = (head.row_loss(&span, &up, H) - head.row_loss(&span, &dn, H)) / 2e-3;
        assert!(
            (fd - f64::from(dh[i])).abs() < 1e-3,
            "dh[{i}]: {} vs {fd}",
            dh[i]
        );
    }
    let gu = head.gu.clone();
    for (i, g) in gu.iter().enumerate() {
        let u0 = head.u[i];
        head.u[i] = u0 + 1e-3;
        let up = head.row_loss(&span, &hidden, H);
        head.u[i] = u0 - 1e-3;
        let dn = head.row_loss(&span, &hidden, H);
        head.u[i] = u0;
        assert!(((up - dn) / 2e-3 - f64::from(*g)).abs() < 1e-3);
    }
}

// ---- one step of the loop is the composed step ---------------------------------------------

/// One batch's gradients by hand, through the same public pieces the loop uses: plan, bank,
/// close, clip. The gradients are left in `p` and `o`. Returns the micro-batch loss, the clip
/// coefficient and the plan's row scale.
fn accumulate_by_hand(p: &mut ToyProvider, o: &mut Obj, b: &ToyBatch) -> (MicroLoss, f64, f32) {
    let plan = o.plan(b).unwrap();
    o.host().unwrap().zero_grads();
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
        let sum = if s.hidden_at.is_empty() {
            p.accumulate(&job, mode, None).unwrap()
        } else {
            let oo = &mut *o;
            let mut ext = |pos: &[u32], h: &[f32]| {
                oo.hidden_grad(i, pos, h, H)
                    .map_err(|e| StepError::Contract(e.to_string()))
            };
            p.accumulate(&job, mode, Some(&mut ext)).unwrap()
        };
        sums.push(sum);
    }
    let loss = o.close(&sums).unwrap();
    let tower_sq = p.grad_sq_norm().unwrap();
    let host_sq: f64 = o
        .host_ref()
        .unwrap()
        .grads()
        .into_iter()
        .flatten()
        .flatten()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum();
    let coef = recipe::clip_coefficient(tower_sq + host_sq, 1.0).unwrap();
    (loss, coef, plan.row_scale)
}

#[test]
fn one_loop_step_is_exactly_the_composed_step() {
    let b = batch(0, 5);
    // The composed step, by hand, through the same public pieces.
    let (mut p, mut o) = fresh();
    let (loss, coef, row_scale) = accumulate_by_hand(&mut p, &mut o, &b);
    assert_eq!(row_scale, 0.5, "two letter rows: 1/N");
    let lr = config(4).schedule.lr_at(0).unwrap();
    let hyper = AdamWConfig {
        lr,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        grad_scale: coef,
    };
    let n = p.parameters().len();
    p.adamw_step(&hyper, 1, &vec![1.0; n], &vec![0.01; n])
        .unwrap();
    let mut head_vals: Vec<Vec<f32>> = o
        .host_ref()
        .unwrap()
        .values()
        .iter()
        .map(|v| v.to_vec())
        .collect();
    let head_grads: Vec<Vec<f32>> = o
        .host_ref()
        .unwrap()
        .grads()
        .into_iter()
        .map(|g| g.expect("a span row reached the head").to_vec())
        .collect();
    for (v, g) in head_vals.iter_mut().zip(&head_grads) {
        let mut m = Moments::zeros(v.len());
        adamw_update(v, g, &mut m, &hyper, lr, 0.01, 1).unwrap();
    }

    // The loop.
    let (mut lp, mut lo) = fresh();
    let r = run(&mut lp, &mut lo, vec![Ok(b)], &config(4)).unwrap();
    assert_eq!(r.termination, Termination::DataExhausted);
    assert_eq!(r.optimizer_steps, 1);
    assert_eq!(r.loss_log.points()[0].loss.to_bits(), loss.total.to_bits());
    assert_eq!(r.steps[0].clip_coefficient.to_bits(), coef.to_bits());
    for (a, b) in lp.values().iter().zip(p.values()) {
        assert_eq!(a, b, "tower parameters after one step");
    }
    let looped: Vec<Vec<f32>> = lo
        .host_ref()
        .unwrap()
        .values()
        .iter()
        .map(|v| v.to_vec())
        .collect();
    assert_eq!(looped, head_vals, "head parameters after one step");
    // letter + 0.75 * span, and both channels logged.
    let ch = |name: &str| r.channel_log.iter().find(|(n, _)| n == name).unwrap().1[0];
    assert!((loss.total - (ch("letter") + 0.75 * ch("span"))).abs() < 1e-12);
    assert!(ch("letter") > 0.0 && ch("span") > 0.0);
    assert_eq!(r.counts.supervised_tokens, 2);
    assert_eq!(r.counts.span_rows, 1);
}

#[test]
fn weight_decay_reaches_every_entry_norms_included() {
    // With a zero gradient only the decay moves a weight, so after one step every entry --
    // norm.weight included -- has shrunk by exactly (1 - lr * 0.01): Lappi decays everything.
    let mut p = ToyProvider::new(V, H, L, 3).unwrap();
    let before = p.values().to_vec();
    let n = p.parameters().len();
    let tokens = [1u32, 2];
    let job = SequenceJob {
        tokens: &tokens,
        rows: RowTargets {
            positions: &[],
            targets: &[],
            scale: 0.0,
        },
        hidden_at: &[],
    };
    p.accumulate(&job, BankMode::Overwrite, None).unwrap();
    let hyper = AdamWConfig {
        lr: 0.5,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        grad_scale: 1.0,
    };
    p.adamw_step(
        &hyper,
        1,
        &vec![1.0; n],
        &recipe::weight_decays(p.parameters()),
    )
    .unwrap();
    let f = (1.0 - 0.5f64 * 0.01) as f32;
    for (e, (a, b)) in p.values().iter().zip(&before).enumerate() {
        for (x, y) in a.iter().zip(b) {
            assert_eq!(*x, y * f, "entry {} ({})", e, p.parameters()[e].name);
        }
    }
}

// ---- a host entry with no gradient is skipped, as torch skips a `None` grad -----------------
//
// torch zeroes with `zero_grad(set_to_none=True)`, and a letter-only batch never reaches the
// span head, so the head's grads stay `None` and AdamW skips it: no decay, no moment update, no
// step count. Its bias corrections then use its own count, not the model's. The rung (b)
// reference shows it: `tiny-published/manifest.json` `per_parameter` has `span_head.*` at 13
// AdamW steps and every tower entry at 20, over the 7 letter-only batches of 20.

/// `batch` without its span row: a letter-only batch.
fn letter_only(index: u64, seed: u64) -> ToyBatch {
    let mut b = batch(index, seed);
    b.rows.retain(|r| r.span.is_none());
    b.width = b.rows.iter().map(|r| r.tokens.len()).max().unwrap();
    b
}

fn head_values(o: &Obj) -> Vec<Vec<f32>> {
    o.host_ref()
        .unwrap()
        .values()
        .iter()
        .map(|v| v.to_vec())
        .collect()
}

#[test]
fn a_letter_only_step_leaves_the_span_head_bit_for_bit_where_it_was() {
    let init = head_values(&fresh().1);
    let (mut p, mut o) = fresh();
    let r = run(&mut p, &mut o, vec![Ok(letter_only(0, 5))], &config(4)).unwrap();
    assert_eq!(r.optimizer_steps, 1);
    assert_eq!(r.counts.span_rows, 0);
    assert_ne!(p.values(), fresh().0.values(), "the tower stepped");
    assert_eq!(
        head_values(&o),
        init,
        "the head moved on a step that never reached it"
    );
}

#[test]
fn under_grad_accum_a_group_steps_the_head_only_when_one_of_its_micro_batches_reached_it() {
    let mut cfg = config(2);
    cfg.grad_accum = 2;
    // Group 0 is letter-only then span: the head has a gradient and steps. Group 1 is two
    // letter-only batches: the head is skipped.
    let data = || {
        vec![
            Ok(letter_only(0, 5)),
            Ok(batch(1, 5)),
            Ok(letter_only(2, 5)),
            Ok(letter_only(3, 5)),
        ]
    };
    let (mut p, mut o) = fresh();
    assert_eq!(
        run(&mut p, &mut o, data(), &cfg).unwrap().optimizer_steps,
        2
    );
    let (mut p1, mut o1) = fresh();
    assert_eq!(
        run(&mut p1, &mut o1, data().into_iter().take(2).collect(), &cfg)
            .unwrap()
            .optimizer_steps,
        1
    );
    assert_ne!(
        head_values(&o1),
        head_values(&fresh().1),
        "the group with a span row stepped the head"
    );
    assert_eq!(
        head_values(&o),
        head_values(&o1),
        "the all-letter group left the head where it was"
    );
}

#[test]
fn the_heads_first_step_after_a_letter_only_step_bias_corrects_with_its_own_count_of_one() {
    let (l0, s1) = (letter_only(0, 5), batch(1, 5));
    // By hand: the loop takes the letter-only step, then the span step is composed by hand. The
    // tower is at its second step; the head takes its first, with fresh moments.
    let (mut p, mut o) = fresh();
    assert_eq!(
        run(&mut p, &mut o, vec![Ok(l0.clone())], &config(4))
            .unwrap()
            .optimizer_steps,
        1
    );
    let (_, coef, _) = accumulate_by_hand(&mut p, &mut o, &s1);
    let lr = config(4).schedule.lr_at(1).unwrap();
    let hyper = AdamWConfig {
        lr,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        grad_scale: coef,
    };
    let n = p.parameters().len();
    p.adamw_step(&hyper, 2, &vec![1.0; n], &vec![0.01; n])
        .unwrap();
    let mut want_head = head_values(&o);
    let head_grads: Vec<Vec<f32>> = o
        .host_ref()
        .unwrap()
        .grads()
        .into_iter()
        .map(|g| g.expect("the span row reached the head").to_vec())
        .collect();
    for (v, g) in want_head.iter_mut().zip(&head_grads) {
        let mut fresh_moments = Moments::zeros(v.len());
        adamw_update(v, g, &mut fresh_moments, &hyper, lr, 0.01, 1).unwrap();
    }

    let (mut lp, mut lo) = fresh();
    assert_eq!(
        run(&mut lp, &mut lo, vec![Ok(l0), Ok(s1)], &config(4))
            .unwrap()
            .optimizer_steps,
        2
    );
    assert_eq!(lp.values(), p.values(), "tower parameters after two steps");
    assert_eq!(
        head_values(&lo),
        want_head,
        "the head's one step, bias-corrected at t = 1"
    );
}

/// Twelve batches, every third one letter-only, so at the checkpoint (step 6) the head has
/// taken 4 steps to the tower's 6.
fn mixed_batches(n: u64, seed: u64) -> Vec<Result<ToyBatch, TrainError>> {
    (0..n)
        .map(|i| {
            Ok(if i % 3 == 1 {
                letter_only(i, seed)
            } else {
                batch(i, seed)
            })
        })
        .collect()
}

#[test]
fn a_resume_carries_each_host_entrys_own_step_count() {
    let dir = temp_dir("resume-host-steps");
    let full = {
        let (mut p, mut o) = fresh();
        let r = run(&mut p, &mut o, mixed_batches(12, 4), &config(12)).unwrap();
        assert_eq!(r.optimizer_steps, 12);
        parameters_digest(&mut p, o.host_ref()).unwrap()
    };
    let mut cfg = config(12);
    cfg.checkpoint = Some(CheckpointPolicy {
        dir: dir.clone(),
        every: 6,
    });
    let ckpt = {
        let (mut p, mut o) = fresh();
        run(&mut p, &mut o, mixed_batches(6, 4), &cfg)
            .unwrap()
            .final_checkpoint
            .unwrap()
    };
    let state = ResumeState::read(&ckpt).unwrap();
    assert_eq!(state.optimizer_step, 6);
    assert_eq!(
        state.host_state.iter().map(|s| s.steps).collect::<Vec<_>>(),
        vec![4, 4],
        "batches 1 and 4 were letter-only"
    );
    let (mut p, mut o) = fresh();
    let mut cfg2 = config(12);
    cfg2.checkpoint = None;
    train(
        &mut p,
        &mut o,
        mixed_batches(12, 4),
        &cfg2,
        &MonotonicClock::new(),
        Some(state),
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(parameters_digest(&mut p, o.host_ref()).unwrap(), full);

    // A host count past the checkpoint's optimizer step cannot be a real run's, and is refused.
    let mut bad = ResumeState::read(&ckpt).unwrap();
    bad.host_state[0].steps = 7;
    let (mut p, mut o) = fresh();
    let err = train(
        &mut p,
        &mut o,
        mixed_batches(12, 4),
        &cfg2,
        &MonotonicClock::new(),
        Some(bad),
        &mut Hooks::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("7 AdamW steps")),
        "{err}"
    );

    // A v1 checkpoint carries no host counts, so it is refused rather than resumed with a guess.
    let body = ckpt.join("trainer.json");
    let text = std::fs::read_to_string(&body).unwrap();
    assert!(text.contains(qd_train::trainer::CHECKPOINT_FORMAT));
    std::fs::write(
        &body,
        text.replace(
            qd_train::trainer::CHECKPOINT_FORMAT,
            "qd-train-checkpoint-v1",
        ),
    )
    .unwrap();
    let err = ResumeState::read(&ckpt).unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("not a qd-train-checkpoint-v2")),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

// ---- determinism and resume ---------------------------------------------------------------

#[test]
fn two_runs_are_the_same_bits() {
    let digest = || {
        let (mut p, mut o) = fresh();
        let r = run(&mut p, &mut o, batches(9, 1), &config(9)).unwrap();
        assert_eq!(r.termination, Termination::StepsExhausted);
        (
            r.loss_log_digest().unwrap(),
            r.consumed_digest.clone(),
            parameters_digest(&mut p, o.host_ref()).unwrap(),
        )
    };
    let a = digest();
    assert_eq!(a, digest());
    // The consumed digest is the cursor over (no epoch link, the shard digest, the seed, epoch 0,
    // nine batches) and nothing else (ojas run_control.rs:475, trainer.rs:1262-1270).
    let cfg = config(9);
    assert_eq!(
        a.1,
        cursor_digest(None, Some(TOY_SHARD_DIGEST), cfg.seed, 0, 9)
    );
    // Each input of the cursor is its own run: another seed, shard digest, epoch or count.
    let others = [
        cursor_digest(None, Some(TOY_SHARD_DIGEST), cfg.seed + 1, 0, 9),
        cursor_digest(None, Some(&"6b".repeat(32)), cfg.seed, 0, 9),
        cursor_digest(None, None, cfg.seed, 0, 9),
        cursor_digest(None, Some(TOY_SHARD_DIGEST), cfg.seed, 1, 9),
        cursor_digest(None, Some(TOY_SHARD_DIGEST), cfg.seed, 0, 8),
        cursor_digest(Some((&a.1, 9)), Some(TOY_SHARD_DIGEST), cfg.seed, 0, 9),
    ];
    for d in &others {
        assert_ne!(d, &a.1);
    }
    let mut reseeded = config(9);
    reseeded.seed += 1;
    let (mut p, mut o) = fresh();
    let r = run(&mut p, &mut o, batches(9, 1), &reseeded).unwrap();
    assert_eq!(r.consumed_digest, others[0]);
    // And the data matters to the run: another seed's batches train another model. The cursor
    // digest does not see batch contents, so this is carried by the loss log and the
    // parameters, not by `consumed_digest`.
    let (mut p, mut o) = fresh();
    let other = run(&mut p, &mut o, batches(9, 2), &config(9)).unwrap();
    assert_ne!(other.loss_log_digest().unwrap(), a.0);
    assert_ne!(parameters_digest(&mut p, o.host_ref()).unwrap(), a.2);
}

#[test]
fn a_resume_of_six_and_six_is_the_uninterrupted_twelve() {
    let dir = temp_dir("resume");
    let full = {
        let (mut p, mut o) = fresh();
        let r = run(&mut p, &mut o, batches(12, 3), &config(12)).unwrap();
        (r, parameters_digest(&mut p, o.host_ref()).unwrap())
    };
    assert_eq!(full.0.optimizer_steps, 12);

    // First half: the source ends after six batches; the final checkpoint is ckpt-00000006.
    let mut cfg = config(12);
    cfg.checkpoint = Some(CheckpointPolicy {
        dir: dir.clone(),
        every: 4,
    });
    let first = {
        let (mut p, mut o) = fresh();
        run(&mut p, &mut o, batches(6, 3), &cfg).unwrap()
    };
    assert_eq!(first.termination, Termination::DataExhausted);
    let ckpt = first.final_checkpoint.clone().unwrap();
    assert!(ckpt.ends_with("ckpt-00000006"));
    assert!(
        !dir.join("ckpt-00000004").exists(),
        "one resume point is kept"
    );

    // Second half: a fresh model, restored, fed the whole epoch from the start.
    let state = ResumeState::read(&ckpt).unwrap();
    let (mut p, mut o) = fresh();
    let mut cfg2 = config(12);
    cfg2.checkpoint = None;
    let second = train(
        &mut p,
        &mut o,
        batches(12, 3),
        &cfg2,
        &MonotonicClock::new(),
        Some(state),
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(second.optimizer_steps, 12);
    assert_eq!(
        second.loss_log_digest().unwrap(),
        full.0.loss_log_digest().unwrap()
    );
    assert_eq!(second.consumed_digest, full.0.consumed_digest);
    assert_eq!(
        second.consumed_digest,
        cursor_digest(None, Some(TOY_SHARD_DIGEST), cfg2.seed, 0, 12)
    );
    assert_eq!(parameters_digest(&mut p, o.host_ref()).unwrap(), full.1);
    // The checkpoint recorded the cursor at its own position, six batches in.
    assert_eq!(
        ResumeState::read(&ckpt).unwrap().consumed_digest,
        cursor_digest(None, Some(TOY_SHARD_DIGEST), cfg2.seed, 0, 6)
    );

    // What a resume proves is the cursor: the seed and the shard digest it was taken under
    // (ojas trainer.rs:1171-1184) and the cursor digest recomputed from them (trainer.rs:1274-1283).
    // A different batch before the resume point, at the same index, is no longer detected: the
    // resume skips to its index without reading what it skips (trainer.rs:1284-1323), so the
    // source's contents are bound only through the shard digest.
    // A different shard digest is refused before a step.
    let state = ResumeState::read(&ckpt).unwrap();
    let (mut p, _) = fresh();
    let mut o = LetterSpanObjective::new(ToySpanHead::new(H), 0.75)
        .unwrap()
        .with_shard_digest("6b".repeat(32));
    let err = train(
        &mut p,
        &mut o,
        batches(12, 3),
        &cfg2,
        &MonotonicClock::new(),
        Some(state),
        &mut Hooks::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("different token shard")),
        "{err}"
    );
    assert_eq!(p.step_count(), 0, "a refused resume trained");
    // A different seed is refused.
    let state = ResumeState::read(&ckpt).unwrap();
    let (mut p, mut o) = fresh();
    let mut cfg3 = cfg2.clone();
    cfg3.seed = 8;
    let err = train(
        &mut p,
        &mut o,
        batches(12, 3),
        &cfg3,
        &MonotonicClock::new(),
        Some(state),
        &mut Hooks::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("the batch order is a function of the seed")),
        "{err}"
    );
    // A position moved off the one its cursor digest was taken at is refused (the cursor check,
    // trainer.rs:1274-1283): the digest recorded at index 6 is not the cursor at index 5.
    let mut state = ResumeState::read(&ckpt).unwrap();
    state.next_index = 5;
    let (mut p, mut o) = fresh();
    let err = train(
        &mut p,
        &mut o,
        batches(12, 3),
        &cfg2,
        &MonotonicClock::new(),
        Some(state),
        &mut Hooks::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("the cursor digest at index 5")),
        "{err}"
    );
    // A tampered checkpoint is refused on read.
    let host = ckpt.join("host.f32");
    let mut bytes = std::fs::read(&host).unwrap();
    bytes[0] ^= 1;
    std::fs::write(&host, &bytes).unwrap();
    assert!(ResumeState::read(&ckpt).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

// ---- the non-finite kill --------------------------------------------------------------------

/// A provider that turns its `nth` accumulate call's loss into NaN, or poisons its gradient.
struct Poison {
    inner: ToyProvider,
    calls: u64,
    nth: u64,
    gradient: bool,
}

impl StepProvider for Poison {
    fn parameters(&self) -> &[qd_train::step::ParamSpec] {
        self.inner.parameters()
    }
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        let hit = self.calls == self.nth;
        self.calls += 1;
        let loss = self.inner.accumulate(job, mode, external)?;
        if hit && self.gradient {
            // A finite loss over a gradient that is not: what a broken kernel looks like.
            self.inner.grads_mut()[0][0] = f32::NAN;
            return Ok(loss);
        }
        Ok(if hit { f64::NAN } else { loss })
    }
    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        self.inner.grad_sq_norm()
    }
    fn supports_lr_scale(&self) -> bool {
        self.inner.supports_lr_scale()
    }
    fn adamw_step(
        &mut self,
        h: &AdamWConfig,
        s: u64,
        l: &[f64],
        w: &[f64],
    ) -> Result<(), StepError> {
        self.inner.adamw_step(h, s, l, w)
    }
    fn step_count(&self) -> u64 {
        self.inner.step_count()
    }
    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        self.inner.read_parameters()
    }
    fn describe(&self) -> String {
        "poisoned toy".into()
    }
    fn save_state(&mut self, d: &Path) -> Result<Vec<PathBuf>, StepError> {
        self.inner.save_state(d)
    }
    fn load_state(&mut self, d: &Path) -> Result<(), StepError> {
        self.inner.load_state(d)
    }
}

fn after_one_step() -> (Vec<Vec<f32>>, Vec<Moments>) {
    let (mut p, mut o) = fresh();
    let r = run(&mut p, &mut o, batches(1, 4), &config(4)).unwrap();
    assert_eq!(r.optimizer_steps, 1);
    (p.values().to_vec(), p.moments().to_vec())
}

#[test]
fn a_non_finite_loss_stops_the_run_before_any_moment_moves() {
    let (want_values, want_moments) = after_one_step();
    // Step 2's first sequence (call 3: each batch has three sequences) reports NaN.
    let (inner, mut o) = fresh();
    let mut p = Poison {
        inner,
        calls: 0,
        nth: 3,
        gradient: false,
    };
    let err = train(
        &mut p,
        &mut o,
        batches(4, 4),
        &config(4),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap_err();
    assert!(matches!(err, TrainError::NonFinite(_)), "{err}");
    assert_eq!(p.inner.step_count(), 1);
    assert_eq!(p.inner.values(), want_values.as_slice());
    assert_eq!(p.inner.moments(), want_moments.as_slice());
}

#[test]
fn a_non_finite_gradient_stops_the_run_before_any_moment_moves() {
    let (want_values, want_moments) = after_one_step();
    let (inner, mut o) = fresh();
    let mut p = Poison {
        inner,
        calls: 0,
        nth: 3,
        gradient: true,
    };
    let err = train(
        &mut p,
        &mut o,
        batches(4, 4),
        &config(4),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&err, TrainError::NonFinite(m) if m.contains("squared norm")),
        "{err}"
    );
    assert_eq!(p.inner.step_count(), 1);
    assert_eq!(p.inner.values(), want_values.as_slice());
    assert_eq!(p.inner.moments(), want_moments.as_slice());
}

// ---- the cap, groups, indices ---------------------------------------------------------------

struct Ticking(Cell<f64>);

impl Clock for Ticking {
    fn now_s(&self) -> f64 {
        let t = self.0.get();
        self.0.set(t + 1.0);
        t
    }
}

#[test]
fn the_cap_stops_the_loop_between_groups_only() {
    let mut cfg = config(20);
    cfg.cap = WallClockCap::new(9.0).unwrap();
    cfg.grad_accum = 2;
    let (mut p, mut o) = fresh();
    let clock = Ticking(Cell::new(0.0));
    let r = train(
        &mut p,
        &mut o,
        batches(40, 6),
        &cfg,
        &clock,
        None,
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(r.termination, Termination::WallClockCap);
    assert!(
        r.optimizer_steps > 0 && r.optimizer_steps < 20,
        "{} steps",
        r.optimizer_steps
    );
    assert_eq!(
        r.micro_batches,
        2 * r.optimizer_steps,
        "no group was cut in half"
    );
}

/// A clock that moves only when the test moves it.
struct Manual(Cell<f64>);

impl Clock for Manual {
    fn now_s(&self) -> f64 {
        self.0.get()
    }
}

/// Rung (d)'s rule on rung (d)'s numbers: 200 steps, cap 21,600 s, evaluated after step 10,
/// stop when `elapsed / 10 * 200 > 21600 - 900`. Each optimizer step costs `per_step` seconds.
fn eta_run(per_step: f64) -> (TrainResult, ToyProvider) {
    let mut cfg = config(200);
    cfg.cap = WallClockCap::new(21_600.0).unwrap();
    cfg.eta = Some(EtaRule {
        at_step: 10,
        margin_s: 900.0,
    });
    let (mut p, mut o) = fresh();
    let clock = Manual(Cell::new(1_000.0));
    let mut advance = |_: &qd_train::trainer::Progress| clock.0.set(clock.0.get() + per_step);
    let mut hooks = Hooks {
        on_progress: Some(&mut advance),
    };
    let r = train(
        &mut p,
        &mut o,
        batches(200, 3),
        &cfg,
        &clock,
        None,
        &mut hooks,
    )
    .unwrap();
    (r, p)
}

#[test]
fn the_eta_rule_stops_a_run_projected_past_the_cap_at_its_step_and_not_otherwise() {
    // 10 steps at 103.625 s (exact in binary) project to 20,725 s > 20,700 s: stop after step 10.
    let (r, p) = eta_run(103.625);
    assert_eq!(r.termination, Termination::EtaRule);
    assert_eq!(r.termination.as_str(), "eta_rule");
    assert!(!r.termination.finished());
    assert_eq!(
        (r.optimizer_steps, p.step_count()),
        (10, 10),
        "it stops after the step it projects from"
    );
    assert_eq!(r.eta_projected_s, Some(20_725.0));
    // Exactly at the line is not past it (`>`, not `>=`).
    let (r, _) = eta_run(103.5);
    assert_eq!(r.eta_projected_s, Some(20_700.0));
    assert_eq!(
        (r.termination, r.optimizer_steps),
        (Termination::StepsExhausted, 200)
    );
    // Comfortably inside: the run goes to its end, and the projection is recorded either way.
    let (r, _) = eta_run(60.0);
    assert_eq!(
        (r.termination, r.optimizer_steps),
        (Termination::StepsExhausted, 200)
    );
    assert_eq!(r.eta_projected_s, Some(12_000.0));
}

#[test]
fn an_eta_rule_that_could_not_mean_anything_is_refused_before_step_0() {
    for (at_step, margin_s) in [
        (0, 900.0),
        (200, 900.0),
        (500, 900.0),
        (10, 21_600.0),
        (10, f64::NAN),
        (10, -1.0),
    ] {
        let mut cfg = config(200);
        cfg.cap = WallClockCap::new(21_600.0).unwrap();
        cfg.eta = Some(EtaRule { at_step, margin_s });
        let (mut p, mut o) = fresh();
        let err = run(&mut p, &mut o, batches(200, 3), &cfg).unwrap_err();
        assert!(
            matches!(&err, TrainError::Refused(m) if m.contains("ETA rule")),
            "({at_step}, {margin_s}): {err}"
        );
        assert_eq!(p.step_count(), 0);
    }
}

#[test]
fn a_partial_group_at_the_end_of_the_data_is_refused() {
    let mut cfg = config(4);
    cfg.grad_accum = 2;
    let (mut p, mut o) = fresh();
    let err = run(&mut p, &mut o, batches(3, 1), &cfg).unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("accumulation group")),
        "{err}"
    );
    assert_eq!(
        p.step_count(),
        1,
        "the one full group was applied, the half one was not"
    );
}

#[test]
fn grad_accum_sums_gradients_and_means_the_loss() {
    let mut cfg = config(2);
    cfg.grad_accum = 2;
    let (mut p, mut o) = fresh();
    let r = run(&mut p, &mut o, batches(4, 1), &cfg).unwrap();
    assert_eq!((r.optimizer_steps, r.micro_batches), (2, 4));
    let letters = &r.channel_log.iter().find(|(n, _)| n == "letter").unwrap().1;
    assert_eq!(letters.len(), 4, "every micro-batch's channels are logged");
}

#[test]
fn indices_must_strictly_increase() {
    let (mut p, mut o) = fresh();
    let data = vec![Ok(batch(0, 1)), Ok(batch(2, 1)), Ok(batch(1, 1))];
    let err = run(&mut p, &mut o, data, &config(3)).unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("strictly increasing")),
        "{err}"
    );
}

#[test]
fn a_read_error_from_the_source_fails_the_run() {
    let (mut p, mut o) = fresh();
    let data = vec![
        Ok(batch(0, 1)),
        Err(TrainError::Io("shard read failed".into())),
    ];
    assert!(matches!(
        run(&mut p, &mut o, data, &config(3)),
        Err(TrainError::Io(_))
    ));
}

// ---- the layer-wise split ---------------------------------------------------------------------

#[test]
fn a_layer_wise_rate_is_refused_before_the_first_step_on_a_provider_without_one() {
    let mut cfg = config(3);
    cfg.optimizer.lower_layers = Some(LowerLayers {
        n: 1,
        lr_scale: 0.1,
    });
    let mut p = ToyProvider::new(V, H, L, 11).unwrap().without_lr_scale();
    let mut o = LetterSpanObjective::new(ToySpanHead::new(H), 0.75).unwrap();
    let before = p.values().to_vec();
    let err = run(&mut p, &mut o, batches(3, 1), &cfg).unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("per-entry learning rate")),
        "{err}"
    );
    assert_eq!(p.step_count(), 0);
    assert_eq!(p.values(), before.as_slice());
    // The same recipe on a provider that has one runs: after one step, layer 0 has moved by
    // AdamW at lr * 0.1 and layer 1 at lr, from the same bank and clip coefficient.
    let (mut q, mut o2) = fresh();
    let init = q.values().to_vec();
    let r = run(&mut q, &mut o2, batches(1, 1), &cfg).unwrap();
    assert_eq!(r.optimizer_steps, 1);
    let s = r.steps[0];
    let hyper = AdamWConfig {
        lr: s.lr,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        grad_scale: s.clip_coefficient,
    };
    for (entry, rate) in [(1usize, s.lr * 0.1), (2, s.lr), (0, s.lr)] {
        let mut want = init[entry].clone();
        let mut m = Moments::zeros(want.len());
        adamw_update(&mut want, &q.grads()[entry], &mut m, &hyper, rate, 0.01, 1).unwrap();
        assert_eq!(
            q.values()[entry],
            want,
            "{} at {rate:e}",
            q.parameters()[entry].name
        );
    }
}

#[test]
fn the_objective_refuses_rows_in_neither_or_both_channels_and_a_wrong_letter() {
    assert!(LetterSpanObjective::<ToyBatch, ToySpanHead>::new(ToySpanHead::new(H), 0.0).is_err());
    let (mut p, mut o) = fresh();
    let mut b = batch(0, 1);
    b.rows[0].letter = None;
    assert!(matches!(
        run(&mut p, &mut o, vec![Ok(b)], &config(2)),
        Err(TrainError::Refused(_))
    ));
    let (mut p, mut o) = fresh();
    let mut b = batch(0, 1);
    b.rows[0].letter.as_mut().unwrap().target = (b.rows[0].letter.unwrap().target + 1) % V as u32;
    assert!(matches!(
        run(&mut p, &mut o, vec![Ok(b)], &config(2)),
        Err(TrainError::Refused(_))
    ));
    let (mut p, mut o) = fresh();
    let mut b = batch(0, 1);
    b.rows[2].letter = Some(LetterTarget {
        position: 1,
        target: b.rows[2].tokens[2],
    });
    assert!(matches!(
        run(&mut p, &mut o, vec![Ok(b)], &config(2)),
        Err(TrainError::Refused(_))
    ));
}

#[test]
fn a_fresh_run_refuses_a_provider_that_has_already_stepped_and_a_mismatched_lr() {
    let (mut p, mut o) = fresh();
    run(&mut p, &mut o, batches(1, 1), &config(3)).unwrap();
    let (_, mut o2) = fresh();
    assert!(matches!(
        run(&mut p, &mut o2, batches(3, 1), &config(3)),
        Err(TrainError::Refused(_))
    ));
    let (mut p, mut o) = fresh();
    let mut cfg = config(3);
    cfg.optimizer.lr = LR * 2.0;
    assert!(matches!(
        run(&mut p, &mut o, batches(3, 1), &cfg),
        Err(TrainError::Refused(_))
    ));
}

// ---- a second epoch -------------------------------------------------------------------------
//
// What the two refusals `train` has always made protect, and so what every test below keeps:
//
// * "checkpoint is at epoch A but this call was given epoch B": a checkpoint's `next_index` and
//   consumed digest are positions in ONE epoch's batch order, and that order is a function of
//   (seed, epoch). Resuming at another epoch would skip and hash the wrong prefix. So `train`
//   still refuses any epoch mismatch; the only way into the next epoch is
//   `ResumeState::advance_to_epoch`, which proves the checkpoint consumed the whole epoch
//   (`next_index == epoch_batches`, a count the caller knows from the plan, the loop cannot
//   infer: a truncated source ends with `DataExhausted` too) and moves the position to
//   (epoch + 1, 0).
// * "a fresh run was handed a provider that has already taken N step(s)": a stepped model
//   carries moments and an AdamW count that a fresh loop would reset in its log and its
//   schedule (step 0, t = 1) while the weights and moments did not. Still refused, at any
//   epoch; a stepped provider is continued only through a `ResumeState`, which reloads it.

const EPOCH_LEN: u64 = 6;
const DATA_SEED: u64 = 7;

/// One epoch's batches. The order is drawn from (seed, epoch) as `plan_epoch` draws its own
/// (`default_rng([seed, epoch, ..])`), so two epochs are two orders of the same pool.
fn epoch_data(epoch: u64) -> Vec<Result<ToyBatch, TrainError>> {
    let pool: Vec<u64> = (0..EPOCH_LEN).collect();
    let order = qd_train::np_random::default_rng(&[DATA_SEED, epoch, 0x70]).permutation(&pool);
    order
        .iter()
        .enumerate()
        .map(|(position, &member)| {
            let seed = DATA_SEED + 100 * member;
            Ok(if member % 3 == 1 {
                letter_only(position as u64, seed)
            } else {
                batch(position as u64, seed)
            })
        })
        .collect()
}

fn epoch_config(epoch: u64, dir: Option<&Path>) -> LappiTrainConfig {
    let mut cfg = config(2 * EPOCH_LEN);
    cfg.epoch = epoch;
    cfg.epochs = 2;
    cfg.seed = DATA_SEED;
    cfg.checkpoint = dir.map(|d| CheckpointPolicy {
        dir: d.to_path_buf(),
        every: 4,
    });
    cfg
}

fn train_epoch(
    p: &mut ToyProvider,
    o: &mut Obj,
    epoch: u64,
    data: Vec<Result<ToyBatch, TrainError>>,
    dir: Option<&Path>,
    resume: Option<ResumeState>,
) -> Result<TrainResult, TrainError> {
    train(
        p,
        o,
        data,
        &epoch_config(epoch, dir),
        &MonotonicClock::new(),
        resume,
        &mut Hooks::default(),
    )
}

/// Epoch 0 to completion on a fresh model, returning its final checkpoint.
fn finish_epoch_zero(dir: &Path) -> (TrainResult, PathBuf) {
    let (mut p, mut o) = fresh();
    let r = train_epoch(&mut p, &mut o, 0, epoch_data(0), Some(dir), None).unwrap();
    assert_eq!(r.termination, Termination::DataExhausted);
    assert_eq!(r.optimizer_steps, EPOCH_LEN);
    let ckpt = r.final_checkpoint.clone().unwrap();
    (r, ckpt)
}

/// Every file of a checkpoint directory, by relative path.
fn checkpoint_bytes(ckpt: &Path) -> Vec<(String, Vec<u8>)> {
    fn walk(root: &Path, at: &Path, out: &mut Vec<(String, Vec<u8>)>) {
        let mut names: Vec<_> = std::fs::read_dir(at)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        names.sort();
        for path in names {
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                let rel = path
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                out.push((rel, std::fs::read(&path).unwrap()));
            }
        }
    }
    let mut out = Vec::new();
    walk(ckpt, ckpt, &mut out);
    out
}

/// Copy a checkpoint directory, file for file, to `to` (created).
fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let path = e.unwrap().path();
        let dest = to.join(path.file_name().unwrap());
        if path.is_dir() {
            copy_dir(&path, &dest);
        } else {
            std::fs::copy(&path, &dest).unwrap();
        }
    }
}

/// The entries of a checkpoint policy directory, sorted by name.
fn entries(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

fn file_name(p: &Path) -> String {
    p.file_name().unwrap().to_string_lossy().into_owned()
}

#[test]
fn a_call_for_epoch_one_from_epoch_zeros_checkpoint_is_refused_by_train_itself() {
    // Characterization of the refusal that stays: `train` never changes epoch on its own.
    let dir = temp_dir("epoch-direct");
    let (_, ckpt) = finish_epoch_zero(&dir);
    let (mut p, mut o) = fresh();
    let err = train_epoch(
        &mut p,
        &mut o,
        1,
        epoch_data(1),
        None,
        Some(ResumeState::read(&ckpt).unwrap()),
    )
    .unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("checkpoint is at epoch 0") && m.contains("advance_to_epoch")),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_second_epoch_continues_the_run_it_does_not_restart_it() {
    let dir = temp_dir("epoch-two");
    let (r0, ckpt) = finish_epoch_zero(&dir);
    let state = ResumeState::read(&ckpt)
        .unwrap()
        .advance_to_epoch(1, EPOCH_LEN)
        .unwrap();
    assert_eq!((state.epoch, state.next_index), (1, 0));
    let (mut p, mut o) = fresh();
    let r1 = train_epoch(&mut p, &mut o, 1, epoch_data(1), Some(&dir), Some(state)).unwrap();
    assert_eq!(r1.termination, Termination::StepsExhausted);

    // The global step count is carried: 6 + 6, no restart at 0, the provider's own count agrees.
    assert_eq!(r1.optimizer_steps, 2 * EPOCH_LEN);
    assert_eq!(p.step_count(), 2 * EPOCH_LEN);
    let steps: Vec<u64> = r1.steps.iter().map(|s| s.optimizer_step).collect();
    assert_eq!(steps, (0..2 * EPOCH_LEN).collect::<Vec<_>>());
    // The schedule continues at the right step: step s runs at lr_at(s), across the boundary.
    let schedule = epoch_config(1, None).schedule;
    for s in &r1.steps {
        assert_eq!(s.lr, schedule.lr_at(s.optimizer_step).unwrap());
    }
    // Epoch 0's records are untouched; the loss log is monotone in step, tags each point with
    // its epoch, and restarts the batch index (it is a position in the epoch).
    assert_eq!(&r1.steps[..6], &r0.steps[..]);
    let points = r1.loss_log.points();
    assert_eq!(points.len(), 12);
    assert!(
        points
            .windows(2)
            .all(|w| w[0].optimizer_step < w[1].optimizer_step)
    );
    assert!(points[..6].iter().all(|p| p.epoch == 0));
    assert!(points[6..].iter().all(|p| p.epoch == 1));
    assert_eq!(
        points[6..]
            .iter()
            .map(|p| p.batch_index)
            .collect::<Vec<_>>(),
        (0..EPOCH_LEN).collect::<Vec<_>>()
    );
    assert_eq!(&points[..6], r0.loss_log.points());
    // Moments and the head's per-entry counts rode along: the model is bit-for-bit the one a
    // single process trains on the same twelve batches (indices continued; the trainer's math
    // does not depend on the epoch).
    let continuous = {
        let (mut p, mut o) = fresh();
        let mut data = epoch_data(0);
        for (i, b) in epoch_data(1).into_iter().enumerate() {
            let mut b = b.unwrap();
            b.index = EPOCH_LEN + i as u64;
            data.push(Ok(b));
        }
        let r = train_epoch(&mut p, &mut o, 0, data, None, None).unwrap();
        (r, parameters_digest(&mut p, o.host_ref()).unwrap())
    };
    assert_eq!(
        parameters_digest(&mut p, o.host_ref()).unwrap(),
        continuous.1
    );
    assert_eq!(r1.steps, continuous.0.steps);

    // The consumed digest is chained, not reset: epoch 1's cursor carries epoch 0's digest and
    // count as its link (ojas trainer.rs:2543-2559, run_control.rs:475).
    let shard = Some(TOY_SHARD_DIGEST);
    assert_eq!(
        r0.consumed_digest,
        cursor_digest(None, shard, DATA_SEED, 0, EPOCH_LEN)
    );
    let chained = cursor_digest(
        Some((&r0.consumed_digest, EPOCH_LEN)),
        shard,
        DATA_SEED,
        1,
        EPOCH_LEN,
    );
    let alone = cursor_digest(None, shard, DATA_SEED, 1, EPOCH_LEN);
    assert_eq!(r1.consumed_digest, chained);
    assert_ne!(r1.consumed_digest, alone, "a reset digest");
    assert_ne!(r1.consumed_digest, r0.consumed_digest);
    assert_eq!(r1.consumed_n, 12);
    // Epoch 1's order is its own: a function of (seed, epoch).
    let order = |e: u64| -> Vec<u64> {
        epoch_data(e)
            .into_iter()
            .map(|b| b.unwrap().rows[0].tokens.len() as u64)
            .collect()
    };
    assert_ne!(order(0), order(1), "the two epochs share one order");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_kill_inside_the_second_epoch_resumes_to_the_uninterrupted_two_epoch_bytes() {
    let whole = temp_dir("epoch-whole");
    let torn = temp_dir("epoch-torn");
    let finish = |dir: &Path| -> (TrainResult, String, PathBuf) {
        let (_, ckpt) = finish_epoch_zero(dir);
        let state = ResumeState::read(&ckpt)
            .unwrap()
            .advance_to_epoch(1, EPOCH_LEN)
            .unwrap();
        let (mut p, mut o) = fresh();
        let r = train_epoch(&mut p, &mut o, 1, epoch_data(1), Some(dir), Some(state)).unwrap();
        let digest = parameters_digest(&mut p, o.host_ref()).unwrap();
        let ckpt = r.final_checkpoint.clone().unwrap();
        (r, digest, ckpt)
    };
    let (full, full_digest, full_ckpt) = finish(&whole);

    // The same, killed after 3 batches of epoch 1 (the source ends; the periodic checkpoint at
    // 4 steps and the end-of-run one at step 9 are what a SIGKILL leaves), then resumed from
    // the epoch-1 checkpoint on the whole epoch-1 source.
    let (_, ckpt0) = finish_epoch_zero(&torn);
    let state = ResumeState::read(&ckpt0)
        .unwrap()
        .advance_to_epoch(1, EPOCH_LEN)
        .unwrap();
    let mut first_half = epoch_data(1);
    first_half.truncate(3);
    let (mut p, mut o) = fresh();
    let killed = train_epoch(&mut p, &mut o, 1, first_half, Some(&torn), Some(state)).unwrap();
    assert_eq!(killed.termination, Termination::DataExhausted);
    assert_eq!(killed.optimizer_steps, EPOCH_LEN + 3);
    let mid = ResumeState::read(killed.final_checkpoint.as_ref().unwrap()).unwrap();
    assert_eq!((mid.epoch, mid.next_index, mid.optimizer_step), (1, 3, 9));
    // The resume below removes the checkpoint it resumed from once its own is durable (one
    // resume point per policy directory, ojas trainer.rs:2234-2253), so the refusals at the end
    // read a copy kept outside the policy directory, which no run deletes.
    let ckpt_in_policy = killed.final_checkpoint.clone().unwrap();
    let archive = temp_dir("epoch-torn-archive");
    let ckpt_mid = archive.join("ckpt-00000009");
    copy_dir(&ckpt_in_policy, &ckpt_mid);

    let (mut p, mut o) = fresh();
    let resumed = train_epoch(&mut p, &mut o, 1, epoch_data(1), Some(&torn), Some(mid)).unwrap();
    assert_eq!(resumed.optimizer_steps, 2 * EPOCH_LEN);
    assert_eq!(
        parameters_digest(&mut p, o.host_ref()).unwrap(),
        full_digest
    );
    assert_eq!(resumed.consumed_digest, full.consumed_digest);
    assert_eq!(resumed.loss_log, full.loss_log);
    assert_eq!(resumed.steps, full.steps);
    let want = checkpoint_bytes(&full_ckpt);
    let got = checkpoint_bytes(resumed.final_checkpoint.as_ref().unwrap());
    assert!(!want.is_empty());
    assert_eq!(got, want, "the final checkpoints differ byte for byte");
    assert!(
        !ckpt_in_policy.exists(),
        "the resumed-from checkpoint was kept"
    );
    assert!(!checkpoint_bytes(&ckpt_mid).is_empty());

    // The resume proves its cursor, chain included: a chain whose epoch-0 link was edited
    // recomputes to another cursor digest than the one recorded and is refused
    // (trainer.rs:1262-1283). Another epoch-1 order at the same indices is no longer refused:
    // the cursor digest does not see batch contents (run_control.rs:475) and the resume skips
    // to its index without reading the skipped batches (trainer.rs:1284-1323).
    let body = ckpt_mid.join("trainer.json");
    let text = std::fs::read_to_string(&body).unwrap();
    assert!(text.contains("\"epoch_link\""));
    let link = ResumeState::read(&ckpt_mid).unwrap();
    let digest = link.epoch_link.as_ref().unwrap().digest.clone();
    let forged = "0".repeat(digest.len());
    std::fs::write(&body, text.replace(&digest, &forged)).unwrap();
    let (mut p, mut o) = fresh();
    let err = train_epoch(
        &mut p,
        &mut o,
        1,
        epoch_data(1),
        None,
        Some(ResumeState::read(&ckpt_mid).unwrap()),
    );
    assert!(
        matches!(&err, Err(TrainError::Refused(m))
            if m.contains("the cursor digest at index 3") && m.contains("mismatched shard digest")),
        "{err:?}"
    );
    std::fs::remove_dir_all(&whole).unwrap();
    std::fs::remove_dir_all(&torn).unwrap();
    std::fs::remove_dir_all(&archive).unwrap();
}

#[test]
fn advancing_an_epoch_refuses_a_skip_a_step_back_an_unfinished_epoch_and_a_finished_schedule() {
    let dir = temp_dir("epoch-refuse");
    let (_, ckpt) = finish_epoch_zero(&dir);
    let at = || ResumeState::read(&ckpt).unwrap();
    let refused = |r: Result<ResumeState, TrainError>, needle: &str| {
        assert!(
            matches!(&r, Err(TrainError::Refused(m)) if m.contains(needle)),
            "wanted a refusal naming {needle:?}, got {:?}",
            r.map(|s| (s.epoch, s.next_index))
        );
    };
    // A skipped epoch (0 -> 2), the same epoch again, and going backwards.
    refused(at().advance_to_epoch(2, EPOCH_LEN), "epoch 1");
    refused(at().advance_to_epoch(0, EPOCH_LEN), "epoch 1");
    let one = at().advance_to_epoch(1, EPOCH_LEN).unwrap();
    refused(one.clone().advance_to_epoch(0, EPOCH_LEN), "epoch 2");
    // An epoch the checkpoint did not finish: 6 batches consumed of a 7-batch epoch, and a
    // zero-length epoch.
    refused(at().advance_to_epoch(1, EPOCH_LEN + 1), "consumed 6 of");
    refused(at().advance_to_epoch(1, EPOCH_LEN - 1), "consumed 6 of");
    refused(at().advance_to_epoch(1, 0), "at least one");
    // The schedule is spent: a state at its last step has no next epoch (epoch 2 of a
    // two-epoch schedule). `one` is at step 6 of 12; train it to 12, then try.
    let (mut p, mut o) = fresh();
    let r = train_epoch(&mut p, &mut o, 1, epoch_data(1), Some(&dir), Some(one)).unwrap();
    let done = ResumeState::read(r.final_checkpoint.as_ref().unwrap()).unwrap();
    assert_eq!(done.optimizer_step, 2 * EPOCH_LEN);
    refused(done.advance_to_epoch(2, EPOCH_LEN), "no steps left");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A checkpoint past epoch 0 exists only through `advance_to_epoch`, which always sets the link;
/// epoch 0's never has one. Either shape the other way round is a body no run wrote, refused at
/// read rather than left to surface later as a digest mismatch.
#[test]
fn a_checkpoint_whose_epoch_and_epoch_link_disagree_is_refused_at_read() {
    let dir = temp_dir("epoch-link-shape");
    let (_, ckpt) = finish_epoch_zero(&dir);
    let body = ckpt.join("trainer.json");
    let original = std::fs::read(&body).unwrap();
    let rewrite = |edit: &dyn Fn(&mut serde_json::Map<String, serde_json::Value>)| {
        let mut v: serde_json::Value = serde_json::from_slice(&original).unwrap();
        edit(v.as_object_mut().unwrap());
        std::fs::write(&body, serde_json::to_vec(&v).unwrap()).unwrap();
        ResumeState::read(&ckpt)
    };
    // The untouched body reads, so the refusals below are the edits'.
    rewrite(&|_| {}).unwrap();
    // Epoch 1 with no link: what a v2 body from before multi-epoch would claim.
    let err = rewrite(&|m| {
        m.insert("epoch".into(), serde_json::json!(1));
    })
    .unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("epoch_link")),
        "{err}"
    );
    // Epoch 0 with a link.
    let err = rewrite(&|m| {
        m.insert(
            "epoch_link".into(),
            serde_json::json!({"digest": "0".repeat(64), "n": 6}),
        );
    })
    .unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("epoch_link")),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_stepped_provider_with_no_resume_state_is_refused_at_any_epoch() {
    let dir = temp_dir("epoch-stepped");
    let (mut p, mut o) = fresh();
    train_epoch(&mut p, &mut o, 0, epoch_data(0), Some(&dir), None).unwrap();
    let (_, mut o2) = fresh();
    for epoch in [0, 1] {
        let err = train_epoch(&mut p, &mut o2, epoch, epoch_data(epoch), None, None).unwrap_err();
        assert!(
            matches!(&err, TrainError::Refused(m) if m.contains("already taken 6 step(s)")),
            "epoch {epoch}: {err}"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

// ---- the multi-epoch driver ----------------------------------------------------------------
//
// `train_epochs` is `train` once per epoch with `advance_to_epoch` between, over one schedule
// that covers every epoch. Each test below compares it with what the same epochs chained by hand
// give (the single-epoch tests above pin the hand chain itself).

const RUN_EPOCHS: u64 = 3;

fn run_config(epochs: u64, dir: Option<&Path>) -> LappiTrainConfig {
    let mut cfg = config(epochs.max(1) * EPOCH_LEN);
    cfg.epochs = epochs;
    cfg.seed = DATA_SEED;
    cfg.checkpoint = dir.map(|d| CheckpointPolicy {
        dir: d.to_path_buf(),
        every: 4,
    });
    cfg
}

type Source = Result<EpochSource<Vec<Result<ToyBatch, TrainError>>>, TrainError>;

fn epoch_source(epoch: u64) -> Source {
    Ok(EpochSource {
        batches: epoch_data(epoch),
        count: EPOCH_LEN,
    })
}

/// `epoch_source`, except that epoch `cut_epoch` has only its first `keep` batches: the process
/// died there, and what it left is its checkpoints.
fn killed_in(cut_epoch: u64, keep: usize) -> impl FnMut(u64) -> Source {
    move |e| {
        let mut s = epoch_source(e)?;
        if e == cut_epoch {
            s.batches.truncate(keep);
        }
        Ok(s)
    }
}

fn drive_with<F: FnMut(u64) -> Source>(
    p: &mut ToyProvider,
    o: &mut Obj,
    source: F,
    cfg: &LappiTrainConfig,
    clock: &dyn Clock,
    resume: Option<ResumeState>,
) -> Result<TrainResult, TrainError> {
    train_epochs(p, o, source, cfg, clock, resume, &mut Hooks::default())
}

fn drive(
    p: &mut ToyProvider,
    o: &mut Obj,
    cfg: &LappiTrainConfig,
    resume: Option<ResumeState>,
) -> Result<TrainResult, TrainError> {
    drive_with(p, o, epoch_source, cfg, &MonotonicClock::new(), resume)
}

/// One epoch under `cfg` (its `epochs` is the run's), on a fresh process.
fn one_epoch(
    cfg: &LappiTrainConfig,
    epoch: u64,
    resume: Option<ResumeState>,
) -> (TrainResult, String) {
    let (mut p, mut o) = fresh();
    let mut c = cfg.clone();
    c.epoch = epoch;
    let r = train(
        &mut p,
        &mut o,
        epoch_data(epoch),
        &c,
        &MonotonicClock::new(),
        resume,
        &mut Hooks::default(),
    )
    .unwrap();
    let digest = parameters_digest(&mut p, o.host_ref()).unwrap();
    (r, digest)
}

/// The same run chained by hand: one `train` per epoch, each on a fresh provider that reloads the
/// epoch-end checkpoint, `advance_to_epoch` between. The last epoch's result and the trained
/// parameters' digest.
fn chained_by_hand(epochs: u64, dir: &Path) -> (TrainResult, String) {
    let cfg = run_config(epochs, Some(dir));
    let mut resume = None;
    let mut last = None;
    for epoch in 0..epochs {
        let (r, digest) = one_epoch(&cfg, epoch, resume.take());
        if epoch + 1 < epochs {
            assert_eq!(r.termination, Termination::DataExhausted);
            resume = Some(
                ResumeState::read(r.final_checkpoint.as_ref().unwrap())
                    .unwrap()
                    .advance_to_epoch(epoch + 1, EPOCH_LEN)
                    .unwrap(),
            );
        }
        last = Some((r, digest));
    }
    last.unwrap()
}

#[test]
fn three_epochs_through_the_driver_are_three_epochs_chained_by_hand_to_the_byte() {
    let hand = temp_dir("drive-hand");
    let driven = temp_dir("drive-driven");
    let (want, want_digest) = chained_by_hand(RUN_EPOCHS, &hand);
    let (mut p, mut o) = fresh();
    let got = drive(&mut p, &mut o, &run_config(RUN_EPOCHS, Some(&driven)), None).unwrap();

    assert_eq!(got.termination, Termination::StepsExhausted);
    assert_eq!(got.optimizer_steps, RUN_EPOCHS * EPOCH_LEN);
    assert_eq!(got.micro_batches, RUN_EPOCHS * EPOCH_LEN);
    assert_eq!(p.step_count(), RUN_EPOCHS * EPOCH_LEN);
    assert_eq!(
        parameters_digest(&mut p, o.host_ref()).unwrap(),
        want_digest
    );
    assert_eq!(got.steps, want.steps);
    assert_eq!(got.loss_log, want.loss_log);
    assert_eq!(got.consumed_digest, want.consumed_digest);
    assert_eq!(got.consumed_n, RUN_EPOCHS * EPOCH_LEN);
    let epochs_of_points: Vec<u64> = got.loss_log.points().iter().map(|p| p.epoch).collect();
    assert_eq!(
        epochs_of_points,
        (0..RUN_EPOCHS)
            .flat_map(|e| std::iter::repeat_n(e, EPOCH_LEN as usize))
            .collect::<Vec<_>>()
    );
    let want_bytes = checkpoint_bytes(want.final_checkpoint.as_ref().unwrap());
    assert!(!want_bytes.is_empty());
    assert_eq!(
        checkpoint_bytes(got.final_checkpoint.as_ref().unwrap()),
        want_bytes,
        "the final checkpoints differ byte for byte"
    );
    // The checkpoint root holds one resume point: the epoch-end checkpoints the next epoch
    // superseded are gone. The by-hand chain keeps one too: each `train` that resumes from a
    // checkpoint in its own policy directory removes it once its own is durable (ojas
    // trainer.rs:2234-2253), so both roots hold only the final checkpoint.
    let kept = |d: &Path| -> Vec<std::ffi::OsString> {
        let mut names: Vec<_> = std::fs::read_dir(d)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    let last = format!("ckpt-{:08}", RUN_EPOCHS * EPOCH_LEN);
    assert_eq!(kept(&driven), vec![std::ffi::OsString::from(&last)]);
    assert_eq!(kept(&hand), vec![std::ffi::OsString::from(&last)]);
    std::fs::remove_dir_all(&hand).unwrap();
    std::fs::remove_dir_all(&driven).unwrap();
}

#[test]
fn one_epoch_through_the_driver_is_one_call_to_train_and_writes_the_same_checkpoint() {
    let direct = temp_dir("drive-one-direct");
    let driven = temp_dir("drive-one-driven");
    let (want, _) = one_epoch(&run_config(1, Some(&direct)), 0, None);
    let (mut p, mut o) = fresh();
    let got = drive(&mut p, &mut o, &run_config(1, Some(&driven)), None).unwrap();
    assert_eq!(got.steps, want.steps);
    assert_eq!(
        checkpoint_bytes(got.final_checkpoint.as_ref().unwrap()),
        checkpoint_bytes(want.final_checkpoint.as_ref().unwrap())
    );
    // A one-epoch checkpoint records no epoch count: its bytes are what they were before epochs.
    let body = std::fs::read_to_string(got.final_checkpoint.unwrap().join("trainer.json")).unwrap();
    assert!(!body.contains("\"epochs\""), "{body}");
    std::fs::remove_dir_all(&direct).unwrap();
    std::fs::remove_dir_all(&driven).unwrap();
}

#[test]
fn the_schedule_spans_every_epoch_and_ends_at_its_floor() {
    let dir = temp_dir("drive-lr");
    let (mut p, mut o) = fresh();
    let cfg = run_config(RUN_EPOCHS, Some(&dir));
    let r = drive(&mut p, &mut o, &cfg, None).unwrap();
    let total = RUN_EPOCHS * EPOCH_LEN;
    assert_eq!(cfg.schedule.total_steps(), total);
    for s in &r.steps {
        assert_eq!(s.lr, cfg.schedule.lr_at(s.optimizer_step).unwrap());
    }
    // One cosine, not one per epoch: after the warmup the rate only falls, across both epoch
    // boundaries, and the last step is at the floor rather than back at the peak.
    let warmup = cfg.schedule.warmup_steps() as usize;
    assert!(
        r.steps[warmup..].windows(2).all(|w| w[1].lr <= w[0].lr),
        "a restarted schedule rises at an epoch boundary"
    );
    let (peak, floor) = (cfg.schedule.peak_lr(), cfg.schedule.min_lr());
    let last = r.steps.last().unwrap().lr;
    assert!(
        last - floor < 0.01 * (peak - floor),
        "the last step's rate {last} is not the floor {floor}"
    );
    for e in 1..RUN_EPOCHS {
        let first_of_epoch = r.steps[(e * EPOCH_LEN) as usize].lr;
        assert!(
            first_of_epoch < 0.9 * peak,
            "epoch {e} restarts at {first_of_epoch}"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_cut_inside_epoch_two_resumes_to_the_uninterrupted_bytes() {
    let whole = temp_dir("drive-whole");
    let torn = temp_dir("drive-torn");
    let (mut p, mut o) = fresh();
    let full = drive(&mut p, &mut o, &run_config(RUN_EPOCHS, Some(&whole)), None).unwrap();
    let full_digest = parameters_digest(&mut p, o.host_ref()).unwrap();

    // Killed after 3 batches of the third epoch (the source ends); what is left is the
    // checkpoint of step 15, mid-epoch 2 (epoch numbers count from 0).
    let cfg = run_config(RUN_EPOCHS, Some(&torn));
    let (mut p, mut o) = fresh();
    let killed = drive_with(
        &mut p,
        &mut o,
        killed_in(2, 3),
        &cfg,
        &MonotonicClock::new(),
        None,
    )
    .unwrap();
    assert_eq!(killed.termination, Termination::DataExhausted);
    assert_eq!(killed.optimizer_steps, 2 * EPOCH_LEN + 3);
    let mid = ResumeState::read(killed.final_checkpoint.as_ref().unwrap()).unwrap();
    assert_eq!((mid.epoch, mid.next_index, mid.optimizer_step), (2, 3, 15));

    let (mut p, mut o) = fresh();
    let resumed = drive(&mut p, &mut o, &cfg, Some(mid)).unwrap();
    assert_eq!(resumed.termination, Termination::StepsExhausted);
    assert_eq!(resumed.optimizer_steps, RUN_EPOCHS * EPOCH_LEN);
    assert_eq!(
        parameters_digest(&mut p, o.host_ref()).unwrap(),
        full_digest
    );
    assert_eq!(resumed.steps, full.steps);
    assert_eq!(resumed.loss_log, full.loss_log);
    assert_eq!(resumed.consumed_digest, full.consumed_digest);
    assert_eq!(
        checkpoint_bytes(resumed.final_checkpoint.as_ref().unwrap()),
        checkpoint_bytes(full.final_checkpoint.as_ref().unwrap()),
        "the final checkpoints differ byte for byte"
    );
    std::fs::remove_dir_all(&whole).unwrap();
    std::fs::remove_dir_all(&torn).unwrap();
}

#[test]
fn a_cut_exactly_at_an_epochs_end_resumes_into_the_next_epoch() {
    let whole = temp_dir("drive-edge-whole");
    let cut = temp_dir("drive-edge-cut");
    let (mut p, mut o) = fresh();
    let full = drive(&mut p, &mut o, &run_config(RUN_EPOCHS, Some(&whole)), None).unwrap();

    // Epoch 0 of the three-epoch run, to its end and no further.
    let cfg = run_config(RUN_EPOCHS, Some(&cut));
    let (at_end, _) = one_epoch(&cfg, 0, None);
    let state = ResumeState::read(at_end.final_checkpoint.as_ref().unwrap()).unwrap();
    assert_eq!((state.epoch, state.next_index), (0, EPOCH_LEN));
    let (mut p, mut o) = fresh();
    let resumed = drive(&mut p, &mut o, &cfg, Some(state)).unwrap();
    assert_eq!(resumed.termination, Termination::StepsExhausted);
    assert_eq!(resumed.steps, full.steps);
    assert_eq!(resumed.consumed_digest, full.consumed_digest);
    assert_eq!(
        checkpoint_bytes(resumed.final_checkpoint.as_ref().unwrap()),
        checkpoint_bytes(full.final_checkpoint.as_ref().unwrap())
    );
    std::fs::remove_dir_all(&whole).unwrap();
    std::fs::remove_dir_all(&cut).unwrap();
}

#[test]
fn zero_epochs_and_the_unsupported_shapes_are_refused_before_anything_trains() {
    let dir = temp_dir("drive-refuse");
    let refuses = |cfg: LappiTrainConfig, needle: &str| {
        let (mut p, mut o) = fresh();
        let err = drive(&mut p, &mut o, &cfg, None).unwrap_err();
        assert!(
            matches!(&err, TrainError::Refused(m) if m.contains(needle)),
            "wanted {needle:?}, got {err}"
        );
        assert_eq!(p.step_count(), 0, "a refused run trained");
    };
    refuses(run_config(0, Some(&dir)), "at least one epoch");
    let mut shifted = run_config(2, Some(&dir));
    shifted.epoch = 1;
    refuses(shifted, "owns the epoch");
    let mut eta = run_config(2, Some(&dir));
    eta.eta = Some(EtaRule {
        at_step: 2,
        margin_s: 1.0,
    });
    refuses(eta, "ETA rule");
    refuses(run_config(2, None), "checkpoint policy");
    // `train` refuses the same count on its own.
    let (mut p, mut o) = fresh();
    let mut bad = run_config(1, None);
    bad.epochs = 0;
    assert!(matches!(
        run(&mut p, &mut o, epoch_data(0), &bad),
        Err(TrainError::Refused(m)) if m.contains("at least one epoch")
    ));
    assert!(!dir.exists());
}

#[test]
fn a_schedule_that_ends_before_the_last_epoch_is_refused_not_truncated() {
    let dir = temp_dir("drive-short");
    let mut cfg = run_config(RUN_EPOCHS, Some(&dir));
    cfg.schedule = LrSchedule::real_ft(LR, 2 * EPOCH_LEN).unwrap();
    let (mut p, mut o) = fresh();
    let err = drive(&mut p, &mut o, &cfg, None).unwrap_err();
    assert!(
        matches!(&err, TrainError::Refused(m) if m.contains("must cover every epoch")),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_checkpoint_of_another_epoch_count_is_refused() {
    let dir = temp_dir("drive-count");
    let cfg3 = run_config(RUN_EPOCHS, Some(&dir));
    // Killed in epoch 1 of a three-epoch run: epoch 0 whole, epoch 1 cut after 2 batches.
    let (end0, _) = one_epoch(&cfg3, 0, None);
    let start1 = ResumeState::read(end0.final_checkpoint.as_ref().unwrap())
        .unwrap()
        .advance_to_epoch(1, EPOCH_LEN)
        .unwrap();
    let (mut p, mut o) = fresh();
    let mut c1 = cfg3.clone();
    c1.epoch = 1;
    let mut cut = epoch_data(1);
    cut.truncate(2);
    let killed = train(
        &mut p,
        &mut o,
        cut,
        &c1,
        &MonotonicClock::new(),
        Some(start1),
        &mut Hooks::default(),
    )
    .unwrap();
    let ckpt = killed.final_checkpoint.clone().unwrap();
    let state = || ResumeState::read(&ckpt).unwrap();
    assert_eq!((state().epoch, state().epochs), (1, RUN_EPOCHS));
    let before = checkpoint_bytes(&ckpt);
    assert_eq!(entries(&dir), [file_name(&ckpt)]);

    // The same schedule, said to be a two- or a four-epoch run: refused.
    for other in [2, 4] {
        let mut cfg = cfg3.clone();
        cfg.epochs = other;
        let (mut p, mut o) = fresh();
        let err = drive(&mut p, &mut o, &cfg, Some(state())).unwrap_err();
        assert!(
            matches!(&err, TrainError::Refused(m)
                if m.contains("3 epoch(s)") && m.contains(&format!("has {other}"))),
            "{err}"
        );
        assert_eq!(p.step_count(), 0, "a refused resume trained");
        // A refused resume consumes nothing: the checkpoint is still the policy directory's one
        // resume point, byte for byte.
        assert_eq!(entries(&dir), [file_name(&ckpt)]);
        assert_eq!(
            checkpoint_bytes(&ckpt),
            before,
            "a refused resume changed the checkpoint"
        );
    }
    // Bodies no run wrote are refused at read: an `epochs` of 0 or 1 (a one-epoch run records
    // none), and an epoch past the recorded count.
    let body = ckpt.join("trainer.json");
    let original = std::fs::read(&body).unwrap();
    let edited = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut v: serde_json::Value = serde_json::from_slice(&original).unwrap();
        edit(&mut v);
        std::fs::write(&body, serde_json::to_vec(&v).unwrap()).unwrap();
        ResumeState::read(&ckpt)
    };
    for bad in [0u64, 1] {
        let r = edited(&|v| v["epochs"] = serde_json::json!(bad));
        assert!(
            matches!(&r, Err(TrainError::Refused(m)) if m.contains("\"epochs\"")),
            "epochs {bad}: {:?}",
            r.map(|s| s.epochs)
        );
    }
    let r = edited(&|v| {
        v["epoch"] = serde_json::json!(2);
        v["epochs"] = serde_json::json!(2);
    });
    assert!(
        matches!(&r, Err(TrainError::Refused(m)) if m.contains("epoch 2 of a run of 2")),
        "{:?}",
        r.map(|s| s.epochs)
    );
    std::fs::write(&body, &original).unwrap();
    // The last epoch has no successor to advance to.
    let mut last = state();
    last.epoch = RUN_EPOCHS - 1;
    last.next_index = EPOCH_LEN;
    assert!(matches!(
        last.advance_to_epoch(RUN_EPOCHS, EPOCH_LEN),
        Err(TrainError::Refused(m)) if m.contains("past its last")
    ));
    // ... and the count the checkpoint recorded resumes. Last, because that resume removes the
    // checkpoint it started from once its own is durable (one resume point per policy
    // directory, ojas trainer.rs:2234-2253).
    let (mut p, mut o) = fresh();
    let resumed = drive(&mut p, &mut o, &cfg3, Some(state())).unwrap();
    assert_eq!(resumed.optimizer_steps, RUN_EPOCHS * EPOCH_LEN);
    assert!(!ckpt.exists(), "the resumed-from checkpoint was kept");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// ojas ft-2ac45473's retention rule, from Lappi's side: a resumed run removes the checkpoint it
/// resumed from only once its own next checkpoint is durable. Until then the old one stays the
/// policy directory's resume point (a crash in between still has it); afterwards the newer one is
/// the only entry, and it loads.
#[test]
fn a_resume_removes_its_checkpoint_only_after_writing_a_newer_one() {
    let dir = temp_dir("retention");
    let mut cfg = config(12);
    cfg.checkpoint = Some(CheckpointPolicy {
        dir: dir.clone(),
        every: 4,
    });
    let first = {
        let (mut p, mut o) = fresh();
        run(&mut p, &mut o, batches(6, 3), &cfg).unwrap()
    };
    let from = first.final_checkpoint.clone().unwrap();
    assert_eq!(file_name(&from), "ckpt-00000006");
    assert_eq!(entries(&dir), ["ckpt-00000006"]);

    // What the policy directory holds at every optimizer step of the resumed run, taken before
    // that step's checkpoint (if any) is written.
    let seen = std::cell::RefCell::new(Vec::new());
    let mut look = |pr: &Progress| {
        seen.borrow_mut()
            .push((pr.record.optimizer_step, entries(&dir)));
    };
    let (mut p, mut o) = fresh();
    let resumed = train(
        &mut p,
        &mut o,
        batches(12, 3),
        &cfg,
        &MonotonicClock::new(),
        Some(ResumeState::read(&from).unwrap()),
        &mut Hooks {
            on_progress: Some(&mut look),
        },
    )
    .unwrap();
    let seen = seen.into_inner();
    assert_eq!(seen.len(), 6, "{seen:?}");
    // Not removed at resume time: the first step still sees it as the only resume point.
    assert_eq!(seen[0].1, ["ckpt-00000006"], "{seen:?}");
    // Never zero resume points, never two at a step boundary; the old one goes only after a newer
    // one exists, and does not come back.
    let mut gone = false;
    for (step, names) in &seen {
        assert_eq!(names.len(), 1, "step {step}: {names:?}");
        if names[0] == "ckpt-00000006" {
            assert!(!gone, "step {step}: the old checkpoint came back");
        } else {
            gone = true;
        }
    }
    assert!(
        gone,
        "the resumed run wrote no checkpoint before its last step: {seen:?}"
    );
    let newest = resumed.final_checkpoint.clone().unwrap();
    assert!(!from.exists(), "the resumed-from checkpoint survived");
    assert_eq!(entries(&dir), [file_name(&newest)]);
    assert_eq!(ResumeState::read(&newest).unwrap().optimizer_step, 12);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_wall_clock_cap_is_the_runs_and_an_epoch_boundary_is_never_an_error() {
    // Sweep the cap across the run, which puts the expiry inside every epoch and between them.
    // Whatever the cap, the run either finishes or stops with `WallClockCap` and a checkpoint
    // that resumes it; it never errors out because the time ran out between two epochs.
    let (mut stopped, mut finished) = (0, 0);
    for cap_s in (6..=160).step_by(2) {
        let dir = temp_dir(&format!("drive-cap-{cap_s}"));
        let mut cfg = run_config(RUN_EPOCHS, Some(&dir));
        cfg.cap = WallClockCap::new(f64::from(cap_s)).unwrap();
        let (mut p, mut o) = fresh();
        let r = drive_with(
            &mut p,
            &mut o,
            epoch_source,
            &cfg,
            &Ticking(Cell::new(0.0)),
            None,
        );
        let r = match r {
            Ok(r) => r,
            // Cap spent before the first step is `train`'s own refusal, for a cap this small.
            Err(e) => panic!("cap {cap_s}: {e}"),
        };
        match r.termination {
            Termination::WallClockCap => {
                stopped += 1;
                assert!(r.optimizer_steps < RUN_EPOCHS * EPOCH_LEN, "cap {cap_s}");
                let state = ResumeState::read(r.final_checkpoint.as_ref().unwrap()).unwrap();
                assert_eq!(state.optimizer_step, r.optimizer_steps, "cap {cap_s}");
            }
            Termination::StepsExhausted => {
                finished += 1;
                // The cap is the run's, not each epoch's: a run that finished took the time it
                // had, give or take the step in flight when the schedule ran out.
                assert!(
                    r.wall_clock_s < f64::from(cap_s) + 8.0,
                    "cap {cap_s}: finished at {} s",
                    r.wall_clock_s
                );
                assert_eq!(r.optimizer_steps, RUN_EPOCHS * EPOCH_LEN, "cap {cap_s}");
            }
            other => panic!("cap {cap_s}: {other:?}"),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
    assert!(
        stopped > 0 && finished > 0,
        "{stopped} stopped, {finished} finished"
    );
}

#[test]
fn a_call_that_takes_no_step_returns_the_checkpoint_it_resumed_from_rather_than_refusing_its_name()
{
    // A run killed after step 4 and resumed in place under a cap that is already spent takes no
    // step and has nothing to add: its resume point is the checkpoint it was handed. Before, the
    // end-of-run write met the same name and refused ("already exists"), which also broke a cap
    // that fired the moment an epoch began.
    let dir = temp_dir("resume-in-place");
    let cfg = run_config(1, Some(&dir));
    let (mut p, mut o) = fresh();
    let mut cut = epoch_data(0);
    cut.truncate(4);
    let killed = train(
        &mut p,
        &mut o,
        cut,
        &cfg,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();
    let ckpt = killed.final_checkpoint.clone().unwrap();
    let mut spent = cfg.clone();
    spent.cap = WallClockCap::new(0.5).unwrap();
    let (mut p, mut o) = fresh();
    let again = train(
        &mut p,
        &mut o,
        epoch_data(0),
        &spent,
        &Ticking(Cell::new(0.0)),
        Some(ResumeState::read(&ckpt).unwrap()),
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(again.termination, Termination::WallClockCap);
    assert_eq!(again.optimizer_steps, 4);
    assert_eq!(again.final_checkpoint.as_deref(), Some(ckpt.as_path()));
    std::fs::remove_dir_all(&dir).unwrap();
}
