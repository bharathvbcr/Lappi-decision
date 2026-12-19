//! Rung (b) on the GPU, on the Tape: Lappi's full fine-tune path (`provider::open_full`, ojas-model's
//! `TapeStepProvider` on `MetalBackend`, driven by ojas-train's loop) against L-oracle's torch
//! reference on tessl's tiny Qwen3.5 (`crates/qd-train/tests/fixtures/tiny-published`). The recipe
//! is F's at the tiny scale: lr 1e-5, layers 0-1 at 0.1x, span weight 1, clip 1.0,
//! `real_ft(1e-5, 20)`, one batch per step, the same 20 batches in the same order.
//!
//! This replaces the rung (b) file that drove ojas-qwen35's `Qwen35Step`, which ojas retired at
//! f678ba7 (`GAP-QD-TRAIN-METAL-TAPE-FULL-FT-AND-RUNG-AB-GPU-TESTS-2026-11-09`). The fixtures,
//! the reference and the **bars are that file's, unchanged**. They were written before any run
//! (`AUDIT/ojas-training-2026-10-01/fable-advice.md` Q3 rung (b); Amendment 2 (i) clarifies the
//! weights measure, main 931c320):
//!
//! * ExactF32 vs torch fp32: per-step loss <= 1e-5 relative on steps 0-5, and <= 1e-4 to step 20.
//!   Final weights: max|rust - ref| <= 1e-5 x the denominator. The denominator is the tensor's
//!   own max|ref| for a tower tensor, and the max over all `span_head.*` of max|ref| for a
//!   span-head tensor.
//! * Two Rust ExactF32 runs are bit-identical.
//! * Amendment 2 (iii): the same ExactF32 bars against the `max_grad_norm = 150` reference.
//!
//! **What the Tape changes.** The Bf16-operand arm (bf16 operands over f32 masters, loss <= 2^-8
//! of torch fp32) has no Tape counterpart. A Tape full fine-tune updates the base in place and
//! opens only an f32 base, so `open_full` refuses `Operands::Bf16`. The CPU test below holds that
//! refusal. The bf16 path the Tape does have is LoRA over a frozen bf16 base, and the 0.8B parity
//! check measures it (`AUDIT/ojas-train-readiness-2026-11-09/parity-preregistered-v2.json`).
//!
//! **The pre-flight here is nominal.** The provider refuses to open without a calibration
//! (`provider::open_full`). The tiny fixture's step is a few hundred kilobytes, so the points
//! below are a generous fixed upper bound, labelled as such, not a measurement. The real-model
//! rows use the measured ojas bench rows.
//!
//! GPU only: `#[ignore]`, named `gpu_*`, run serialized under `tools/mac_heavy.sh`:
//!
//! ```text
//! cargo test -p qd-train-metal --release --test gpu_rung_b -- --ignored --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

mod tiny_published;

use std::collections::BTreeMap;

use ojas_qwen35::Snapshot;
use qd_train::ft_data::{HostSpanHead, RealBatch};
use qd_train::objective::LetterSpanObjective;
use qd_train::recipe::{self, LowerLayers, OptimizerRecipe};
use qd_train::run_control::{MonotonicClock, WallClockCap};
use qd_train::schedule::LrSchedule;
use qd_train::step::StepProvider;
use qd_train::trainer::NonFinitePolicy;
use qd_train::trainer::{
    Hooks, HostParams, LappiTrainConfig, Termination, TrainError, TrainResult, train,
};
use qd_train_metal::args::{Operands, Preflight};
use qd_train_metal::provider;
use serde_json::Value;
use tiny_published::{Sequences, dir, init_head, json, tensors};

const TOWER_PREFIX: &str = "model.language_model.";

struct Run {
    result: TrainResult,
    /// Final weights under the reference's names.
    weights: BTreeMap<String, Vec<f32>>,
}

fn snapshot() -> Snapshot {
    Snapshot::from_files(&dir().join("config.json"), &dir().join("init.safetensors")).unwrap()
}

/// The plan's bucket widths, ascending, and the widest.
fn widths() -> (Vec<u64>, usize) {
    let mut w: Vec<u64> = json("batches/plan.json")["batches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b["width"].as_u64().unwrap())
        .collect();
    w.sort_unstable();
    w.dedup();
    let widest = *w.last().unwrap() as usize;
    (w, widest)
}

/// A nominal pre-flight for the tiny fixture: a fixed upper bound (64 MiB resident, 256 MiB at
/// the widest token count), not a measurement. See the module docs.
fn nominal_preflight() -> Preflight {
    Preflight {
        label: "tiny-published nominal upper bound (not measured)".to_owned(),
        resident_bytes: 64 << 20,
        points: vec![(16, 128 << 20), (4096, 256 << 20)],
        device_budget_bytes: 4 << 30,
    }
}

/// The reference's recipe, read from its manifest and checked against qd-train's constants.
fn recipe_lower() -> LowerLayers {
    let r = &json("manifest.json")["recipe"];
    assert_eq!(r["lr"].as_f64(), Some(1e-5));
    assert_eq!(r["span_weight"].as_f64(), Some(1.0));
    assert_eq!(r["max_grad_norm"].as_f64(), Some(recipe::MAX_GRAD_NORM));
    assert_eq!(r["train_attention_mask"], "none", "the step is unpadded");
    let s = &r["schedule"];
    let ours = LrSchedule::real_ft(1e-5, 20).unwrap();
    assert_eq!(s["total_steps"].as_u64(), Some(ours.total_steps()));
    assert_eq!(s["warmup_steps"].as_u64(), Some(ours.warmup_steps()));
    assert_eq!(
        s["min_lr"].as_f64().map(f64::to_bits),
        Some(ours.min_lr().to_bits())
    );
    assert_eq!(s["grad_accum"].as_u64(), Some(1));
    LowerLayers {
        n: r["lower_layers_n"].as_u64().unwrap() as usize,
        lr_scale: r["lower_layers_lr_scale"].as_f64().unwrap(),
    }
}

/// The clip of arm `arm`, read from its manifest entry.
fn arm_max_grad_norm(arm: &str) -> f64 {
    json("manifest.json")["arms"][arm]["max_grad_norm"]
        .as_f64()
        .unwrap_or_else(|| panic!("arm {arm}: max_grad_norm"))
}

fn run(lower: Option<LowerLayers>, max_grad_norm: f64) -> Result<Run, TrainError> {
    let (buckets, widest) = widths();
    let mut p = provider::open_full(
        &snapshot(),
        Operands::ExactF32,
        widest,
        &buckets,
        &nominal_preflight(),
    )
    .unwrap();
    let mut o: LetterSpanObjective<RealBatch, HostSpanHead> =
        LetterSpanObjective::new(HostSpanHead::new(init_head()).unwrap(), 1.0).unwrap();
    let cfg = LappiTrainConfig {
        on_nonfinite: NonFinitePolicy::Abort,
        tokenizer_hash: [0; 32],
        git_sha: [0; 20],
        schedule: LrSchedule::real_ft(1e-5, 20).unwrap(),
        cap: WallClockCap::new(3600.0).unwrap(),
        grad_accum: 1,
        optimizer: OptimizerRecipe {
            matrix_lr: None,
            lr: 1e-5,
            beta2: recipe::DEFAULT_BETA2,
            lower_layers: lower,
        },
        max_grad_norm,
        epoch: 0,
        epochs: 1,
        seed: 0,
        checkpoint: None,
        eta: None,
    };
    let source = Sequences::load().batches().into_iter().map(RealBatch::new);
    let result = train(
        &mut p,
        &mut o,
        source,
        &cfg,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )?;
    assert_eq!(result.termination, Termination::StepsExhausted);
    assert_eq!(result.optimizer_steps, 20);
    let mut weights = BTreeMap::new();
    for (spec, v) in p.parameters().to_vec().iter().zip(p.read_parameters()?) {
        // The Tape's table names carry the snapshot's tower prefix already.
        let name = if spec.name.starts_with(TOWER_PREFIX) {
            spec.name.clone()
        } else {
            format!("{TOWER_PREFIX}{}", spec.name)
        };
        weights.insert(name, v);
    }
    let head = o.head();
    for (spec, v) in head.entries().iter().zip(head.values()) {
        weights.insert(format!("span_head.{}", spec.name), v.to_vec());
    }
    Ok(Run { result, weights })
}

fn trajectory(arm: &str) -> Vec<Value> {
    json(&format!("{arm}/trajectory.json"))
        .as_array()
        .unwrap()
        .clone()
}

fn max_abs(v: &[f32]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(f64::from(x.abs())))
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0f64, |m, (x, y)| {
        m.max((f64::from(*x) - f64::from(*y)).abs())
    })
}

/// Per-step loss against `arm`'s trajectory: prints every step and returns the worst relative
/// difference on steps 0-5 and on all steps.
fn losses_vs(run: &Run, arm: &str) -> (f64, f64) {
    let t = trajectory(arm);
    assert_eq!(t.len(), run.result.steps.len());
    let (mut early, mut all) = (0.0f64, 0.0f64);
    for (s, (want, got)) in t.iter().zip(&run.result.steps).enumerate() {
        let w = want["loss_total"].as_f64().unwrap();
        let rel = (got.loss - w).abs() / w.abs();
        println!(
            "  step {s:2}: rust {:.9} {arm} {w:.9} rel {rel:.3e}",
            got.loss
        );
        if s <= 5 {
            early = early.max(rel);
        }
        all = all.max(rel);
    }
    (early, all)
}

/// Amendment 2 (i)'s final-weights measure against `<arm>/final.safetensors`. Prints every
/// tensor over its own max and over its displacement from the init; returns the worst gated
/// ratio and the tensor it is on.
fn final_weights(run: &Run, arm: &str) -> (f64, String) {
    let reference = tensors(&dir().join(format!("{arm}/final.safetensors")));
    let init = tensors(&dir().join("init.safetensors"));
    assert_eq!(
        reference.keys().collect::<Vec<_>>(),
        run.weights.keys().collect::<Vec<_>>(),
        "every reference tensor is compared, and nothing else"
    );
    let head_max = reference
        .iter()
        .filter(|(n, _)| n.starts_with("span_head."))
        .fold(0.0f64, |m, (_, (_, v))| m.max(max_abs(v)));
    let mut worst = (0.0f64, String::new());
    for (name, (_, want)) in &reference {
        let got = &run.weights[name];
        let d = max_diff(got, want);
        let own = max_abs(want);
        let disp = max_diff(want, &init[name].1);
        let denom = if name.starts_with("span_head.") {
            head_max
        } else {
            own
        };
        let gated = d / denom;
        println!(
            "  {name}: |rust-ref| {d:.3e}  /own max {:.3e}  /displacement {:.3e}  gated {gated:.3e}",
            d / own,
            if disp > 0.0 { d / disp } else { f64::INFINITY }
        );
        if gated > worst.0 {
            worst = (gated, name.clone());
        }
    }
    worst
}

fn bits(run: &Run) -> BTreeMap<&String, Vec<u32>> {
    run.weights
        .iter()
        .map(|(n, v)| (n, v.iter().map(|x| x.to_bits()).collect()))
        .collect()
}

/// CPU only, and run by `cargo test`: what the GPU tests read is checked before the GPU window.
/// The reference recipe is the one this file trains, and the span head in the init is the
/// tower's width.
#[test]
fn rung_b_recipe_and_head_are_the_ones_this_file_trains() {
    let lower = recipe_lower();
    assert_eq!((lower.n, lower.lr_scale), (2, 0.1));
    let cfg = json("config.json");
    assert_eq!(
        init_head().hidden_size() as u64,
        cfg["text_config"]["hidden_size"].as_u64().unwrap()
    );
    let m = json("manifest.json");
    assert_eq!(arm_max_grad_norm("fp32"), recipe::MAX_GRAD_NORM);
    assert_eq!(arm_max_grad_norm("fp32_clip150"), 150.0);
    let inactive = m["arms"]["fp32_clip150"]["clip_inactive_steps"]
        .as_array()
        .expect("clip_inactive_steps")
        .len();
    assert!(
        inactive > 0 && inactive < 20,
        "{inactive} of 20 steps unclipped"
    );
    // The span head steps only on a batch with a span row: torch skips its `None` grad, and the
    // trainer skips a host entry with no gradient.
    let with_span = json("batches/plan.json")["batches"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| !b["span_plan"].is_null())
        .count() as u64;
    assert_eq!(with_span, 13);
    for (name, row) in m["per_parameter"].as_object().unwrap() {
        let want = if name.starts_with("span_head.") {
            with_span
        } else {
            20
        };
        assert_eq!(row["adamw_steps_taken"].as_u64(), Some(want), "{name}");
    }
}

/// CPU only. The fixture opens in ojas-qwen35 at the span head's width, and its single
/// safetensors file is the one base the Tape provider loads.
#[test]
fn rung_b_fixture_is_tied_and_its_base_is_one_file() {
    let cfg = json("config.json");
    assert_eq!(cfg["text_config"]["tie_word_embeddings"], true);
    assert_eq!(cfg["tie_word_embeddings"], true, "the top-level flag");
    let snap = snapshot();
    assert_eq!(snap.config.hidden as usize, init_head().hidden_size());
    assert_eq!(
        provider::base_weights_file(&snap).unwrap(),
        dir().join("init.safetensors")
    );
}

/// CPU only: the refusal happens before a Metal device is opened. A Tape full fine-tune needs an
/// f32 base; the Bf16-operand arm of the retired `Qwen35Step` has no Tape counterpart.
#[test]
fn a_tape_full_fine_tune_refuses_bf16_operands() {
    let (buckets, widest) = widths();
    let err = provider::open_full(
        &snapshot(),
        Operands::Bf16,
        widest,
        &buckets,
        &nominal_preflight(),
    )
    .err()
    .expect("bf16 operands must be refused for a full fine-tune");
    let text = err.to_string();
    assert!(text.contains("f32 base"), "{text}");
}

#[test]
#[ignore = "GPU: opens a Metal runtime"]
fn gpu_rung_b_exact_f32_trains_as_torch_fp32_on_fs_recipe() {
    let lower = Some(recipe_lower());
    let a = run(lower, recipe::MAX_GRAD_NORM).expect("rung (b) on the Tape");
    println!("rung (b) Tape ExactF32 vs torch fp32, losses:");
    let (early, all) = losses_vs(&a, "fp32");
    println!("rung (b) Tape ExactF32 vs torch fp32, final weights (Amendment 2 measure):");
    let (worst, on) = final_weights(&a, "fp32");
    let b = run(lower, recipe::MAX_GRAD_NORM).unwrap();
    assert_eq!(bits(&a), bits(&b), "two Rust runs are bit-identical");
    assert_eq!(
        a.result.loss_log_digest().unwrap(),
        b.result.loss_log_digest().unwrap()
    );
    assert!(early <= 1e-5, "loss steps 0-5: {early:.3e} > 1e-5");
    assert!(all <= 1e-4, "loss steps 0-19: {all:.3e} > 1e-4");
    assert!(worst <= 1e-5, "final weights: {worst:.3e} > 1e-5 on {on}");
}

/// Amendment 2 (iii): the same ExactF32 bars against the `max_grad_norm = 150` reference, so the
/// composed step runs both clip branches. The per-step clip coefficients are printed beside the
/// reference's (report-only).
#[test]
#[ignore = "GPU: opens a Metal runtime"]
fn gpu_rung_b_exact_f32_clip_150_trains_as_torch_fp32_clip150() {
    let a =
        run(Some(recipe_lower()), arm_max_grad_norm("fp32_clip150")).expect("rung (b) on the Tape");
    println!("rung (b) Tape ExactF32 clip 150 vs torch fp32_clip150, losses:");
    let (early, all) = losses_vs(&a, "fp32_clip150");
    println!("clip coefficient per step (report-only):");
    for (s, (want, got)) in trajectory("fp32_clip150")
        .iter()
        .zip(&a.result.steps)
        .enumerate()
    {
        println!(
            "  step {s:2}: rust {:.9} fp32_clip150 {:.9} (active {})",
            got.clip_coefficient, want["clip_coef"], want["clip_active"]
        );
    }
    let (worst, on) = final_weights(&a, "fp32_clip150");
    assert!(early <= 1e-5, "loss steps 0-5: {early:.3e} > 1e-5");
    assert!(all <= 1e-4, "loss steps 0-19: {all:.3e} > 1e-4");
    assert!(worst <= 1e-5, "final weights: {worst:.3e} > 1e-5 on {on}");
}

/// SMOKE, not parity: one learning rate for every tensor, which is not the reference's recipe.
#[test]
#[ignore = "GPU: opens a Metal runtime"]
fn gpu_rung_b_single_group_smoke_completes_finite_and_repeats_bit_for_bit() {
    let a = run(None, recipe::MAX_GRAD_NORM).unwrap();
    assert!(
        a.result
            .steps
            .iter()
            .all(|s| s.loss.is_finite() && s.grad_norm.is_finite())
    );
    let b = run(None, recipe::MAX_GRAD_NORM).unwrap();
    assert_eq!(bits(&a), bits(&b), "two Rust runs are bit-identical");
    println!("single-group smoke vs the two-group torch fp32 reference (information only):");
    losses_vs(&a, "fp32");
    let (worst, on) = final_weights(&a, "fp32");
    println!("  worst gated ratio {worst:.3e} on {on} (a different recipe; no bar applies)");
}
