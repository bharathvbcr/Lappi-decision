//! Integration tests for mandatory `shard_digest` enforcement on `LetterSpanObjective`
//! checkpoints and constant-time O(1) resume verification.

mod common;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use common::{ToyBatch, ToyRow, ToySpan, ToySpanHead};
use qd_train::mock::{SplitMix, ToyProvider};
use qd_train::objective::{LetterSpanObjective, LetterTarget};
use qd_train::recipe::{self, OptimizerRecipe};
use qd_train::run_control::{MonotonicClock, WallClockCap};
use qd_train::schedule::LrSchedule;
use qd_train::step::StepProvider;
use qd_train::trainer::NonFinitePolicy;
use qd_train::trainer::{
    CheckpointPolicy, Hooks, LappiTrainConfig, Objective, ResumeState, TrainError, train,
};

const V: usize = 13;
const H: usize = 4;
const L: usize = 2;
const LR: f64 = 3e-2;

type Obj = LetterSpanObjective<ToyBatch, ToySpanHead>;

static DIRS: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = DIRS.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "qd-train-shard-digest-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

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

fn config(total: u64, checkpoint: Option<CheckpointPolicy>) -> LappiTrainConfig {
    LappiTrainConfig {
        on_nonfinite: NonFinitePolicy::Abort,
        tokenizer_hash: [0; 32],
        git_sha: [0; 20],
        schedule: LrSchedule::real_ft(LR, total).unwrap(),
        cap: WallClockCap::new(3600.0).unwrap(),
        grad_accum: 1,
        optimizer: OptimizerRecipe {
            matrix_lr: None,
            lr: LR,
            beta2: recipe::DEFAULT_BETA2,
            lower_layers: None,
        },
        max_grad_norm: recipe::MAX_GRAD_NORM,
        epoch: 0,
        epochs: 1,
        seed: 7,
        checkpoint,
        eta: None,
    }
}

fn fresh(digest: Option<&str>) -> (ToyProvider, Obj) {
    let provider = ToyProvider::new(V, H, L, 11).unwrap();
    let obj = LetterSpanObjective::new(ToySpanHead::new(H), 0.75).unwrap();
    let obj = match digest {
        Some(d) => obj.with_shard_digest(d),
        None => obj,
    };
    (provider, obj)
}

#[test]
fn letter_span_objective_with_shard_digest_returns_configured_digest() {
    let plain =
        LetterSpanObjective::<ToyBatch, ToySpanHead>::new(ToySpanHead::new(H), 0.75).unwrap();
    assert_eq!(plain.shard_digest(), None);

    let digest = "12".repeat(32);
    let bound = LetterSpanObjective::<ToyBatch, ToySpanHead>::new(ToySpanHead::new(H), 0.75)
        .unwrap()
        .with_shard_digest(digest.clone());
    assert_eq!(bound.shard_digest(), Some(digest.as_str()));
}

#[test]
fn checkpointed_letter_span_refuses_missing_or_empty_shard_digest_before_mutating_weights() {
    let dir = temp_dir("missing-digest");
    let ckpt_dir = dir.join("ckpts");
    let cfg = config(
        4,
        Some(CheckpointPolicy {
            dir: ckpt_dir.clone(),
            every: 2,
        }),
    );

    for bad_digest in [None, Some("")] {
        let (mut p, mut o) = fresh(bad_digest);
        let initial_params = p.read_parameters().unwrap();
        let err = train(
            &mut p,
            &mut o,
            batches(4, 1),
            &cfg,
            &MonotonicClock::new(),
            None,
            &mut Hooks::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, TrainError::Refused(_)),
            "expected Refused for shard_digest={bad_digest:?}, got {err}"
        );
        assert_eq!(p.step_count(), 0);
        assert_eq!(p.read_parameters().unwrap(), initial_params);
        assert!(
            !ckpt_dir.exists(),
            "no checkpoint directory should be written"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn letter_span_resume_succeeds_with_matching_digest_and_refuses_swapped_shard() {
    let dir = temp_dir("resume-match-and-swap");
    let ckpt_dir = dir.join("ckpts");
    let digest_a = "aa".repeat(32);
    let digest_b = "bb".repeat(32);

    // Uninterrupted 6-step reference run with digest_a.
    let (mut p_full, mut o_full) = fresh(Some(&digest_a));
    let full = train(
        &mut p_full,
        &mut o_full,
        batches(6, 1),
        &config(6, None),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    // Part 1: 3 steps, checkpoint written at step 3 with digest_a.
    let (mut p1, mut o1) = fresh(Some(&digest_a));
    let part1 = train(
        &mut p1,
        &mut o1,
        batches(3, 1),
        &config(
            6,
            Some(CheckpointPolicy {
                dir: ckpt_dir.clone(),
                every: 3,
            }),
        ),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();
    let ckpt_path = part1.final_checkpoint.expect("checkpoint at step 3");
    let state = ResumeState::read(&ckpt_path).unwrap();
    assert_eq!(state.shard_digest.as_deref(), Some(digest_a.as_str()));

    // Resuming with missing or empty shard_digest must be refused before loading/mutating weights.
    for bad_digest in [None, Some("")] {
        let (mut p_bad, mut o_bad) = fresh(bad_digest);
        let initial_params = p_bad.read_parameters().unwrap();
        let err = train(
            &mut p_bad,
            &mut o_bad,
            batches(6, 1),
            &config(6, None),
            &MonotonicClock::new(),
            Some(state.clone()),
            &mut Hooks::default(),
        )
        .unwrap_err();
        assert!(matches!(err, TrainError::Refused(_)));
        assert_eq!(p_bad.step_count(), 0);
        assert_eq!(p_bad.read_parameters().unwrap(), initial_params);
    }

    // Resuming with a swapped/different shard_digest must be refused before the first step.
    let (mut p_swap, mut o_swap) = fresh(Some(&digest_b));
    let initial_swap_params = p_swap.read_parameters().unwrap();
    let err = train(
        &mut p_swap,
        &mut o_swap,
        batches(6, 1),
        &config(6, None),
        &MonotonicClock::new(),
        Some(state.clone()),
        &mut Hooks::default(),
    )
    .unwrap_err();
    assert!(
        matches!(err, TrainError::Refused(_)),
        "expected Refused on swapped shard, got {err}"
    );
    assert!(
        err.to_string().contains("shard_digest"),
        "expected shard_digest error, got: {err}"
    );
    assert_eq!(p_swap.step_count(), 0);
    assert_eq!(p_swap.read_parameters().unwrap(), initial_swap_params);

    // Resuming with the matching shard_digest succeeds and matches the uninterrupted run.
    let (mut p2, mut o2) = fresh(Some(&digest_a));
    let resumed = train(
        &mut p2,
        &mut o2,
        batches(6, 1),
        &config(6, None),
        &MonotonicClock::new(),
        Some(state),
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(resumed.consumed_digest, full.consumed_digest);
    assert_eq!(resumed.steps, full.steps);
    assert_eq!(
        p2.read_parameters().unwrap(),
        p_full.read_parameters().unwrap()
    );

    let _ = fs::remove_dir_all(&dir);
}
