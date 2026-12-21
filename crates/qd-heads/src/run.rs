//! One arm's heads at one base: the full grid per slot with three seeds, grid-edge extension,
//! selection, temperature and thresholds, head files and ledger rows
//! (`head_recipe`, `arms.grid`, `amendment_2026_11_14_j4_head_trainer`).
//!
//! Each slot is fit into `heads/<base>/<arm>/<slot>.partial`, renamed into place, and only then
//! are its ledger rows appended; a finished slot directory is skipped on a rerun. Ledger rows
//! carry aggregates only; per-class numbers go to a mode-0444 report under the slot directory.

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use ojas_calibrate::{
    BinningStrategy, CalibrationReport, DualThresholdObjective, DualThresholdPolicy,
    DualThresholdSolver, TemperatureScaler,
};
use ojas_core::Budget;
use qd_prep::sha256::sha256_hex;
use qd_train::posting_head::data::{
    Design, Outputs, Standardizer, Weighting, class_weights, row_weights,
};
use qd_train::posting_head::head_file::{self, HeadTensors};
use qd_train::posting_head::lbfgs::StopConfig;
use qd_train::posting_head::linear;
use qd_train::posting_head::metrics::{
    Temperature, argmax, class_threshold, fit_temperature, macro_f1, option_probs,
};
use qd_train::posting_head::mlp::{self, MlpConfig, TrainRows, ValRows};
use serde_json::{Value, json};

use crate::gate::Admitted;
use crate::load::SlotRows;

pub const SEEDS: [u64; 3] = [0, 1, 2];
pub const L2_GRID: [f64; 4] = [1e-4, 1e-3, 1e-2, 1e-1];
pub const LR_GRID: [f64; 2] = [1e-3, 3e-4];
pub const L2_ABOVE: [f64; 2] = [1.0, 10.0];
pub const L2_BELOW: [f64; 2] = [1e-5, 1e-6];
pub const LR_ABOVE: [f64; 2] = [3e-3, 1e-2];
pub const LR_BELOW: [f64; 2] = [1e-4, 3e-5];
pub const TARGETS: [f64; 2] = [0.90, 0.80];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    Linear,
    Mlp { lr: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub family: Family,
    pub l2: f64,
    pub weighting: Weighting,
}

impl Config {
    pub fn label(&self) -> String {
        match self.family {
            Family::Linear => format!("linear_l2-{:e}_{}", self.l2, self.weighting.name()),
            Family::Mlp { lr } => {
                format!("mlp_lr-{lr:e}_l2-{:e}_{}", self.l2, self.weighting.name())
            }
        }
    }

    fn json(&self) -> Value {
        match self.family {
            Family::Linear => {
                json!({"family": "linear", "l2": self.l2, "weighting": self.weighting.name()})
            }
            Family::Mlp { lr } => json!({"family": "mlp", "lr": lr, "l2": self.l2,
                                         "weighting": self.weighting.name()}),
        }
    }
}

/// The registered grid: 8 linear and 16 MLP configurations.
pub fn grid() -> Vec<Config> {
    let mut out = Vec::new();
    for w in [Weighting::None, Weighting::InverseFrequency] {
        for l2 in L2_GRID {
            out.push(Config {
                family: Family::Linear,
                l2,
                weighting: w,
            });
            for lr in LR_GRID {
                out.push(Config {
                    family: Family::Mlp { lr },
                    l2,
                    weighting: w,
                });
            }
        }
    }
    out
}

/// One configuration's fits, one per seed.
pub struct Fitted {
    pub config: Config,
    pub seeds: Vec<SeedFit>,
    /// Mean val macro-F1 over seeds; `None` when any seed diverged.
    pub score: Option<f64>,
}

pub struct SeedFit {
    pub seed: u64,
    pub head_sha256: String,
    pub val_macro_f1: f64,
    pub logits_val: Vec<Vec<f64>>,
    pub record: Value,
}

/// The selection order of `head_recipe.prediction_and_ties`: higher val macro-F1, then linear
/// over MLP, the larger L2, no class weights, lr 3e-4. A tie these keys leave is refused.
pub fn select(fits: &[Fitted]) -> Result<usize, String> {
    let key = |f: &Fitted| -> (f64, u8, f64, u8, u8) {
        (
            f.score.unwrap_or(f64::NEG_INFINITY),
            u8::from(f.config.family == Family::Linear),
            f.config.l2,
            u8::from(f.config.weighting == Weighting::None),
            match f.config.family {
                Family::Mlp { lr: 3e-4 } => 1,
                _ => 0,
            },
        )
    };
    let mut best: Option<usize> = None;
    for (i, f) in fits.iter().enumerate() {
        if f.score.is_none() {
            continue;
        }
        best = match best {
            None => Some(i),
            Some(b) => {
                let (kb, ki) = (key(&fits[b]), key(f));
                match ki.partial_cmp(&kb) {
                    Some(std::cmp::Ordering::Greater) => Some(i),
                    Some(std::cmp::Ordering::Less) => Some(b),
                    _ => {
                        return Err(format!(
                            "{} and {} tie on every registered key",
                            fits[b].config.label(),
                            f.config.label()
                        ));
                    }
                }
            }
        };
    }
    best.ok_or_else(|| "no configuration was selectable (every one diverged)".into())
}

/// The axes and directions on which `best` sits at the edge of the values tried for its family:
/// `l2_above`, `l2_below`, `lr_above`, `lr_below`.
pub fn edges(best: &Config, tried: &[Config]) -> Vec<&'static str> {
    let same_family = |c: &&Config| {
        matches!(
            (c.family, best.family),
            (Family::Linear, Family::Linear) | (Family::Mlp { .. }, Family::Mlp { .. })
        )
    };
    let l2s: Vec<f64> = tried.iter().filter(same_family).map(|c| c.l2).collect();
    let mut out = Vec::new();
    if l2s.iter().all(|&v| v <= best.l2) {
        out.push("l2_above");
    }
    if l2s.iter().all(|&v| v >= best.l2) {
        out.push("l2_below");
    }
    if let Family::Mlp { lr } = best.family {
        let lrs: Vec<f64> = tried
            .iter()
            .filter_map(|c| match c.family {
                Family::Mlp { lr } => Some(lr),
                Family::Linear => None,
            })
            .collect();
        if lrs.iter().all(|&v| v <= lr) {
            out.push("lr_above");
        }
        if lrs.iter().all(|&v| v >= lr) {
            out.push("lr_below");
        }
    }
    out
}

/// The next extension step from `best`, if one is owed: `(axis, configs)`. At most two steps per
/// axis and direction, with the other axes at `best`'s values; class weighting and family do
/// not extend (`head_recipe.grid_edge_extension`).
pub fn next_extension(
    best: &Config,
    tried: &[Config],
    steps: &BTreeMap<String, usize>,
) -> Option<(String, Vec<Config>)> {
    for axis in edges(best, tried) {
        let n = *steps.get(axis).unwrap_or(&0);
        if n >= 2 {
            continue;
        }
        let value = match axis {
            "l2_above" => L2_ABOVE[n],
            "l2_below" => L2_BELOW[n],
            "lr_above" => LR_ABOVE[n],
            _ => LR_BELOW[n],
        };
        let c = if axis.starts_with("l2") {
            Config { l2: value, ..*best }
        } else {
            Config {
                family: Family::Mlp { lr: value },
                ..*best
            }
        };
        if tried.contains(&c) {
            continue;
        }
        return Some((axis.to_owned(), vec![c]));
    }
    None
}

/// What the run writes beside each number (`amendment_2026_11_14_j4_head_trainer.caveats`).
pub fn caveats(adm: &Admitted, slot: &SlotRows, pool_slot: &Value) -> Value {
    let draw = &adm.supplement_row["ours"]["supplement_draw"];
    let mut cap = String::new();
    if draw["at_4096_selected"] == 0 {
        cap = "cap length not exercised (supplement at_4096_selected 0)".to_owned();
        if let Some(r) = &adm.cap_parity_row
            && r["cap_parity"] == "pass"
        {
            cap.push_str(&format!(
                "; cap parity pass, {} compared, {}",
                r["ready_rs_fields"]["compared"],
                r["kind"].as_str().unwrap_or("")
            ));
        }
    }
    let cuts: BTreeMap<String, Value> = adm
        .caches
        .iter()
        .map(|c| {
            (
                c.role.dir().to_owned(),
                json!({"byte_cut": c.layout["j4"]["counts"]["distinct_byte_cut"],
                       "token_cut": c.layout["j4"]["counts"]["distinct_token_cut"]}),
            )
        })
        .collect();
    json!({
        "cap_length": cap,
        "floor": adm.floor_row["decontamination_note"],
        "text_mode": qd_prep::vani_pool::TEXT_SCREEN_MODE,
        "text": "redacted-train, redacted-eval (vani_pool::TEXT_SCREEN_MODE)",
        "pool_slot_redaction_changed": pool_slot["redaction_changed"],
        "pool_slot_refused_by_kind": pool_slot["refused_by_kind"],
        "cuts_distinct": cuts,
        "floor_header_share": adm.floor_row["header_share_per_slot"][&slot.slot],
        "rows_real": slot.n_real,
        "rows_floor": slot.n_floor,
        "val_cache_parity": "inferred: it rests on the shared binary; no val row was compared",
    })
}

fn sha_file(path: &Path) -> Result<String, String> {
    Ok(sha256_hex(
        &std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?,
    ))
}

/// Append one flat row onto the ledger's `prev_row_hash` chain ([`qd_train::ledger::append_flat`]:
/// under the ledger lock, O_APPEND, fsync), so a qd-heads ledger verifies as a chain (the lead's
/// ruling of 2026-12-04: no new unchained ledger is written). The ledger must already exist: this
/// writer never creates one. Returns the row as written, `prev_row_hash` included, so a caller
/// that hands the row on hands on the line's own content.
pub fn append_row(ledger: &Path, row: &Value) -> Result<Value, String> {
    std::fs::metadata(ledger).map_err(|e| format!("{}: {e}", ledger.display()))?;
    qd_train::ledger::append_flat(ledger, row).map_err(|e| format!("{}: {e}", ledger.display()))
}

pub struct Ctx<'a> {
    pub adm: &'a Admitted,
    pub ledger: &'a Path,
    pub out: &'a Path,
    pub trainer_sha256: String,
    pub code_commit: String,
    pub threads: usize,
}

struct Prepared {
    st: Standardizer,
    outputs: Outputs,
    y: Vec<usize>,
    design: Design,
    x32: Vec<f32>,
    val64: Vec<f64>,
    val32: Vec<f32>,
}

fn prepare(slot: &SlotRows, d: usize) -> Result<Prepared, String> {
    let st = Standardizer::fit(&slot.x, d)?;
    let (outputs, y) = Outputs::from_labels(&slot.labels, slot.n_options)?;
    let x64 = st.apply(&slot.x)?;
    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let val64 = st.apply(&slot.val_x)?;
    let val32 = val64.iter().map(|&v| v as f32).collect();
    let design = Design::new(d, outputs.options.len(), x64, y.clone())?;
    Ok(Prepared {
        st,
        outputs,
        y,
        design,
        x32,
        val64,
        val32,
    })
}

fn fit_config(
    ctx: &Ctx<'_>,
    slot: &SlotRows,
    p: &Prepared,
    config: Config,
    dir: &Path,
) -> Result<Fitted, String> {
    let d = p.design.d;
    let cw = class_weights(&p.y, p.outputs.options.len(), config.weighting)?;
    let mut seeds = Vec::new();
    let mut diverged = false;
    for seed in SEEDS {
        let mut meta = BTreeMap::new();
        meta.insert("arm".to_owned(), ctx.adm.arm.name().to_owned());
        meta.insert("base".to_owned(), ctx.adm.base.clone());
        meta.insert("slot".to_owned(), slot.slot.clone());
        meta.insert("config".to_owned(), config.json().to_string());
        meta.insert("seed".to_owned(), seed.to_string());
        meta.insert(
            "options".to_owned(),
            serde_json::to_string(&p.outputs.options).map_err(|e| e.to_string())?,
        );
        meta.insert("trainer_sha256".to_owned(), ctx.trainer_sha256.clone());
        meta.insert("code_commit".to_owned(), ctx.code_commit.clone());
        meta.insert(
            "cache_reports".to_owned(),
            json!(
                ctx.adm
                    .caches
                    .iter()
                    .map(|c| (c.role.dir(), &c.report_sha256))
                    .collect::<BTreeMap<_, _>>()
            )
            .to_string(),
        );
        let path = dir.join(format!("{}_seed{seed}.safetensors", config.label()));
        let (logits_val, f1, record, sha) = match config.family {
            Family::Linear => {
                let rw = row_weights(&p.y, &cw);
                let fit = linear::fit(
                    &p.design,
                    &rw,
                    config.l2,
                    StopConfig::REGISTERED,
                    ctx.threads,
                )?;
                let logits = linear::logits(&p.val64, d, &fit.w, &fit.b);
                let preds: Vec<usize> = logits
                    .iter()
                    .map(|z| p.outputs.options[argmax(z)])
                    .collect();
                let f1 = macro_f1(&preds, &slot.val_refs, slot.n_options).value;
                let sha = head_file::write(
                    &path,
                    &HeadTensors::Linear {
                        w: &fit.w,
                        b: &fit.b,
                        k: p.outputs.options.len(),
                    },
                    &p.st,
                    &meta,
                )?;
                let m = &fit.minimum;
                let rec = json!({"seed": seed, "stop_reason": m.reason.name(),
                    "converged": m.reason.name() == "converged", "iterations": m.updates,
                    "evals": m.evals, "final_max_abs_gradient": m.max_abs_grad,
                    "objective": m.f, "val_macro_f1": f1, "head_sha256": sha});
                (logits, f1, rec, sha)
            }
            Family::Mlp { lr } => {
                let cfg = MlpConfig::registered(lr, config.l2);
                let fit = mlp::fit(
                    &TrainRows {
                        x: &p.x32,
                        y: &p.y,
                        class_w: &cw,
                        outputs: &p.outputs,
                    },
                    &ValRows {
                        x: &p.val32,
                        refs: &slot.val_refs,
                    },
                    &cfg,
                    seed,
                    ctx.threads,
                )?;
                match fit.params {
                    None => {
                        diverged = true;
                        let rec =
                            json!({"seed": seed, "diverged": true, "epochs_run": fit.epochs_run});
                        (Vec::new(), f64::NAN, rec, String::new())
                    }
                    Some(params) => {
                        let logits: Vec<Vec<f64>> = p
                            .val32
                            .chunks_exact(d)
                            .map(|r| {
                                mlp::forward(&params, r)
                                    .iter()
                                    .map(|&v| f64::from(v))
                                    .collect()
                            })
                            .collect();
                        let sha =
                            head_file::write(&path, &HeadTensors::Mlp(&params), &p.st, &meta)?;
                        let rec = json!({"seed": seed, "diverged": false,
                            "kept_epoch": fit.kept_epoch, "epochs_run": fit.epochs_run,
                            "val_macro_f1": fit.val_macro_f1, "head_sha256": sha,
                            "generator": mlp::GENERATOR});
                        (logits, fit.val_macro_f1, rec, sha)
                    }
                }
            }
        };
        seeds.push(SeedFit {
            seed,
            head_sha256: sha,
            val_macro_f1: f1,
            logits_val,
            record,
        });
    }
    if config.family == Family::Linear {
        let w0 = seeds[0].record["objective"].clone();
        if seeds
            .iter()
            .any(|s| s.record["objective"] != w0 || s.logits_val != seeds[0].logits_val)
        {
            return Err(format!(
                "{}: linear fits across seeds are not bit-identical",
                config.label()
            ));
        }
    }
    let score =
        (!diverged).then(|| seeds.iter().map(|s| s.val_macro_f1).sum::<f64>() / seeds.len() as f64);
    Ok(Fitted {
        config,
        seeds,
        score,
    })
}

/// Fit one slot end to end. Returns the rows to append, in order.
pub fn run_slot(
    ctx: &Ctx<'_>,
    slot: &SlotRows,
    hidden: usize,
    pool_slot: &Value,
) -> Result<Vec<Value>, String> {
    let base = &ctx.adm.base;
    let arm = ctx.adm.arm.name();
    let final_dir = ctx.out.join(base).join(arm).join(&slot.slot);
    let partial = PathBuf::from(format!("{}.partial", final_dir.display()));
    if partial.exists() {
        return Err(format!(
            "{} exists from an interrupted run; remove it and rerun",
            partial.display()
        ));
    }
    std::fs::create_dir_all(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    let p = prepare(slot, hidden)?;
    let cav = caveats(ctx.adm, slot, pool_slot);
    let mut fits: Vec<Fitted> = Vec::new();
    for c in grid() {
        fits.push(fit_config(ctx, slot, &p, c, &partial)?);
    }
    let mut rows = Vec::new();
    let mut steps: BTreeMap<String, usize> = BTreeMap::new();
    loop {
        let best = fits[select(&fits)?].config;
        let tried: Vec<Config> = fits.iter().map(|f| f.config).collect();
        let Some((axis, configs)) = next_extension(&best, &tried, &steps) else {
            break;
        };
        *steps.entry(axis.clone()).or_insert(0) += 1;
        let mut ext = Vec::new();
        for c in configs {
            let f = fit_config(ctx, slot, &p, c, &partial)?;
            ext.push(json!({"config": c.json(), "val_macro_f1_mean": f.score,
                            "seeds": f.seeds.iter().map(|s| s.record.clone()).collect::<Vec<_>>()}));
            fits.push(f);
        }
        rows.push(
            json!({"kind": format!("job-model-j4-head-extension-{base}"), "arm": arm,
            "slot": slot.slot, "axis": axis, "step": steps[&axis], "from": best.json(),
            "fits": ext, "caveats": cav}),
        );
    }
    let chosen = select(&fits)?;
    let best = &fits[chosen];
    let tried: Vec<Config> = fits.iter().map(|f| f.config).collect();
    let edge_best = edges(&best.config, &tried);

    // Temperature and thresholds per seed head of the selected configuration.
    let mut per_seed = Vec::new();
    let mut per_class = Vec::new();
    for s in &best.seeds {
        let c = calibrate(
            &s.logits_val,
            &p.outputs.options,
            &slot.val_refs,
            slot.n_options,
        )?;
        per_class.push(json!({"seed": s.seed, "per_option_f1": c.per_option_f1,
            "thresholds": c.classes}));
        per_seed.push(json!({"seed": s.seed, "head_sha256": s.head_sha256,
            "temperature": c.temperature.t, "beta": c.temperature.beta,
            "temperature_at_bound": c.temperature.at_bound,
            "temperature_rows": c.temperature.rows,
            "temperature_excluded": c.temperature.excluded}));
    }
    let cw = class_weights(&p.y, p.outputs.options.len(), best.config.weighting)?;
    let report = json!({"format": "qd-j4-head-report.v1", "arm": arm, "base": base, "slot": slot.slot,
        "selected": best.config.json(), "class_weights_by_output": cw,
        "outputs": p.outputs.options, "per_seed": per_class,
        "note": "aggregates only: no per-row prediction, label or row id; classes by option index in fixture order"});
    let report_path = partial.join("report.json");
    std::fs::write(&report_path, format!("{report}\n")).map_err(|e| e.to_string())?;
    std::fs::set_permissions(&report_path, std::fs::Permissions::from_mode(0o444))
        .map_err(|e| e.to_string())?;
    let report_sha = sha_file(&report_path)?;
    std::fs::rename(&partial, &final_dir).map_err(|e| format!("{}: {e}", final_dir.display()))?;

    let fit_rows: Vec<Value> = fits
        .iter()
        .map(|f| {
            json!({"config": f.config.json(), "val_macro_f1_mean": f.score,
                        "diverged": f.score.is_none(),
                        "seeds": f.seeds.iter().map(|s| s.record.clone()).collect::<Vec<_>>()})
        })
        .collect();
    let common = json!({"arm": arm, "base": base, "slot": slot.slot,
        "trainer_sha256": ctx.trainer_sha256, "code_commit": ctx.code_commit,
        "binaries": ctx.adm.binaries, "rows_real": slot.n_real, "rows_floor": slot.n_floor,
        "val_rows": slot.val_refs.len(), "outputs_k": p.outputs.options.len(),
        "absent_options": p.outputs.absent, "matched_rows": slot.matched,
        "caveats": cav});
    let mut fits_row = common.clone();
    fits_row["kind"] = json!(format!("job-model-j4-head-fits-{base}"));
    fits_row["fits"] = json!(fit_rows);
    let mut sel_row = common;
    sel_row["kind"] = json!(format!("job-model-j4-head-selection-{base}"));
    sel_row["selected"] = best.config.json();
    sel_row["val_macro_f1_mean"] = json!(best.score);
    sel_row["edge_best"] = json!(edge_best);
    sel_row["per_seed"] = json!(per_seed);
    sel_row["report_path"] = json!(final_dir.join("report.json"));
    sel_row["report_sha256"] = json!(report_sha);
    let mut out = vec![fits_row];
    out.extend(rows);
    out.push(sel_row);
    Ok(out)
}

/// One head's val calibration: the temperature (`amendment_2026_11_14_j4_head_trainer.
/// temperature`), the class thresholds at [`TARGETS`], per-option F1, and `ojas-calibrate`
/// diagnostics ([`CalibrationReport`], [`TemperatureScaler`], and per-option
/// [`DualThresholdPolicy`] abstain bands). `options[j]` is the fixture option of logit `j`;
/// `val_refs` are fixture option indices. Shared by the heads and arm d, whose amendment names
/// this procedure ("the same procedure, not a head's value").
pub struct Calibration {
    pub temperature: Temperature,
    pub scaler: TemperatureScaler,
    pub report: Option<CalibrationReport>,
    pub dual_thresholds: Vec<DualThresholdPolicy>,
    pub macro_f1: f64,
    pub per_option_f1: Vec<Option<f64>>,
    pub classes: Vec<Value>,
}

pub fn calibrate(
    logits_val: &[Vec<f64>],
    options: &[usize],
    val_refs: &[usize],
    n_options: usize,
) -> Result<Calibration, String> {
    let refs: Vec<Option<usize>> = val_refs
        .iter()
        .map(|&o| options.iter().position(|&v| v == o))
        .collect();
    let t = fit_temperature(logits_val, &refs)?;
    let scaler = TemperatureScaler::new(t.t)
        .map_err(|e| format!("ojas-calibrate TemperatureScaler::new: {e}"))?;
    let probs: Vec<Vec<f64>> = logits_val
        .iter()
        .map(|z| option_probs(z, t.beta, options, n_options))
        .collect();
    let budget = Budget::new(
        ((logits_val.len() * n_options.max(2) + 256) * std::mem::size_of::<f64>() * 16 + (1 << 20))
            as u64,
    );
    let report = if !probs.is_empty() && n_options >= 2 {
        let flat: Vec<f64> = probs.iter().flat_map(|row| row.iter().copied()).collect();
        Some(
            CalibrationReport::multiclass(
                &flat,
                n_options,
                val_refs,
                15,
                BinningStrategy::FixedWidth,
                &budget,
            )
            .map_err(|e| format!("ojas-calibrate CalibrationReport::multiclass: {e}"))?,
        )
    } else {
        None
    };
    let mut classes = Vec::new();
    let mut dual_thresholds = Vec::with_capacity(n_options);
    for o in 0..n_options {
        if !probs.is_empty() {
            let opt_probs: Vec<f64> = probs.iter().map(|row| row[o]).collect();
            let opt_labels: Vec<bool> = val_refs.iter().map(|&r| r == o).collect();
            let sol = DualThresholdSolver::solve(
                &opt_probs,
                &opt_labels,
                &DualThresholdObjective::default(),
                &budget,
            )
            .map_err(|e| format!("ojas-calibrate DualThresholdSolver::solve: {e}"))?;
            dual_thresholds.push(sol.policy);
        }
        for target in TARGETS {
            let ct = class_threshold(&probs, val_refs, o, target);
            classes.push(json!({"option": o, "target": target, "val_positives": ct.val_positives,
                "at_target": ct.at_target.as_ref().map(|a| json!({"threshold": a.threshold,
                    "precision": a.precision, "recall": a.recall})),
                "precision_unattainable_on_val": ct.at_target.is_none(),
                "highest_val_precision": ct.highest_precision.map(|h| json!({"precision": h.0, "answered": h.1}))}));
        }
    }
    let preds: Vec<usize> = logits_val.iter().map(|z| options[argmax(z)]).collect();
    let m = macro_f1(&preds, val_refs, n_options);
    Ok(Calibration {
        temperature: t,
        scaler,
        report,
        dual_thresholds,
        macro_f1: m.value,
        per_option_f1: m.per_option,
        classes,
    })
}

/// Deterministically assign each row in a train+val pool to a stratified fold in `0..k_folds`
/// so cross-fitted out-of-fold validation preserves class balance and meets `MIN_POSITIVES = 100`
/// without touching any held-out split.
pub fn stratified_oof_folds(
    refs: &[usize],
    n_options: usize,
    k_folds: usize,
    seed: u64,
) -> Result<Vec<usize>, String> {
    if k_folds < 2 {
        return Err(format!("k_folds must be >= 2, got {k_folds}"));
    }
    if n_options < 2 {
        return Err(format!("n_options must be >= 2, got {n_options}"));
    }
    if refs.len() < k_folds {
        return Err(format!(
            "need at least {k_folds} rows for {k_folds}-fold OOF, got {}",
            refs.len()
        ));
    }
    let mut by_class: Vec<Vec<usize>> = vec![Vec::new(); n_options];
    for (idx, &y) in refs.iter().enumerate() {
        if y >= n_options {
            return Err(format!("row {idx}: label {y} outside 0..{n_options}"));
        }
        by_class[y].push(idx);
    }
    let mut rng = qd_train::np_random::default_rng(&[seed]);
    let mut folds = vec![0usize; refs.len()];
    for indices in &mut by_class {
        // Fisher-Yates shuffle using the deterministic PCG64 stream.
        for i in (1..indices.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            indices.swap(i, j);
        }
        for (pos, &row_idx) in indices.iter().enumerate() {
            folds[row_idx] = pos % k_folds;
        }
    }
    Ok(folds)
}

/// Count positives per option in a validation pool and refuse if any option falls below
/// `min_positives` (registered `MIN_POSITIVES = 100`).
pub fn validate_decidability(
    refs: &[usize],
    n_options: usize,
    min_positives: usize,
) -> Result<Vec<usize>, String> {
    let mut counts = vec![0usize; n_options];
    for (idx, &y) in refs.iter().enumerate() {
        if y >= n_options {
            return Err(format!("row {idx}: label {y} outside 0..{n_options}"));
        }
        counts[y] += 1;
    }
    let short: Vec<(usize, usize)> = counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c < min_positives)
        .map(|(o, &c)| (o, c))
        .collect();
    if !short.is_empty() {
        return Err(format!(
            "validation classes below MIN_POSITIVES={min_positives}: {short:?}"
        ));
    }
    Ok(counts)
}

/// Cross-fitted K-fold stratified out-of-fold calibration over `train+val` only.
pub struct OofCalibration {
    pub calibration: Calibration,
    pub k_folds: usize,
    pub min_positives: usize,
    pub class_counts: Vec<usize>,
}

/// Run stratified K-fold out-of-fold calibration on a `train+val` pool without touching any
/// held-out split. Enforces `MIN_POSITIVES` via [`validate_decidability`], partitions rows with
/// [`stratified_oof_folds`], cross-fits scalar temperatures across the `k_folds` folds to produce
/// out-of-fold calibrated probabilities, and computes per-class precision thresholds,
/// [`CalibrationReport`], and [`DualThresholdPolicy`] on those OOF probabilities.
///
/// The returned `calibration.temperature` and `calibration.scaler` are fit on the full `train+val`
/// pool for downstream held-out scoring.
pub fn calibrate_oof(
    logits_pool: &[Vec<f64>],
    options: &[usize],
    pool_refs: &[usize],
    n_options: usize,
    k_folds: usize,
    min_positives: usize,
    seed: u64,
) -> Result<OofCalibration, String> {
    if logits_pool.len() != pool_refs.len() {
        return Err(format!(
            "OOF logits ({}) and refs ({}) length mismatch",
            logits_pool.len(),
            pool_refs.len()
        ));
    }
    let class_counts = validate_decidability(pool_refs, n_options, min_positives)?;
    let folds = stratified_oof_folds(pool_refs, n_options, k_folds, seed)?;
    let refs_opt: Vec<Option<usize>> = pool_refs
        .iter()
        .map(|&o| options.iter().position(|&v| v == o))
        .collect();

    // Cross-fit scalar temperature on each k-1 fold and apply to the held-out fold.
    let mut oof_probs: Vec<Vec<f64>> = vec![Vec::new(); logits_pool.len()];
    for fold in 0..k_folds {
        let mut train_logits = Vec::new();
        let mut train_refs = Vec::new();
        for (i, &f) in folds.iter().enumerate() {
            if f != fold {
                train_logits.push(logits_pool[i].clone());
                train_refs.push(refs_opt[i]);
            }
        }
        let fold_t = fit_temperature(&train_logits, &train_refs)?;
        for (i, &f) in folds.iter().enumerate() {
            if f == fold {
                oof_probs[i] = option_probs(&logits_pool[i], fold_t.beta, options, n_options);
            }
        }
    }

    // Fit deployment temperature on the full train+val pool for held-out application.
    let t = fit_temperature(logits_pool, &refs_opt)?;
    let scaler = TemperatureScaler::new(t.t)
        .map_err(|e| format!("ojas-calibrate TemperatureScaler::new: {e}"))?;

    let budget = Budget::new(
        ((logits_pool.len() * n_options.max(2) + 256) * std::mem::size_of::<f64>() * 16 + (1 << 20))
            as u64,
    );
    let report = if !oof_probs.is_empty() && n_options >= 2 {
        let flat: Vec<f64> = oof_probs
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        Some(
            CalibrationReport::multiclass(
                &flat,
                n_options,
                pool_refs,
                15,
                BinningStrategy::FixedWidth,
                &budget,
            )
            .map_err(|e| format!("ojas-calibrate CalibrationReport::multiclass: {e}"))?,
        )
    } else {
        None
    };

    let mut classes = Vec::new();
    let mut dual_thresholds = Vec::with_capacity(n_options);
    for o in 0..n_options {
        if !oof_probs.is_empty() {
            let opt_probs: Vec<f64> = oof_probs.iter().map(|row| row[o]).collect();
            let opt_labels: Vec<bool> = pool_refs.iter().map(|&r| r == o).collect();
            let sol = DualThresholdSolver::solve(
                &opt_probs,
                &opt_labels,
                &DualThresholdObjective::default(),
                &budget,
            )
            .map_err(|e| format!("ojas-calibrate DualThresholdSolver::solve: {e}"))?;
            dual_thresholds.push(sol.policy);
        }
        for target in TARGETS {
            let ct = class_threshold(&oof_probs, pool_refs, o, target);
            classes.push(json!({"option": o, "target": target, "val_positives": ct.val_positives,
                "at_target": ct.at_target.as_ref().map(|a| json!({"threshold": a.threshold,
                    "precision": a.precision, "recall": a.recall})),
                "precision_unattainable_on_val": ct.at_target.is_none(),
                "highest_val_precision": ct.highest_precision.map(|h| json!({"precision": h.0, "answered": h.1}))}));
        }
    }
    let preds: Vec<usize> = logits_pool.iter().map(|z| options[argmax(z)]).collect();
    let m = macro_f1(&preds, pool_refs, n_options);

    Ok(OofCalibration {
        calibration: Calibration {
            temperature: t,
            scaler,
            report,
            dual_thresholds,
            macro_f1: m.value,
            per_option_f1: m.per_option,
            classes,
        },
        k_folds,
        min_positives,
        class_counts,
    })
}

/// The quick scipy cross-check's fixed configuration (`amendment_2026_11_14_j4_head_trainer.
/// oracle.quick_real_crosscheck`): arm c, role_fit, L2 1e-2, no class weights, train plus floor.
pub const CROSSCHECK_SLOT: &str = "role_fit";
pub const CROSSCHECK_L2: f64 = 1e-2;

/// Fit the cross-check configuration and export, mode 0444, what the scipy script needs: the
/// standardised train matrix (`x.f64`, `n x d` little-endian), output indices (`y.u32`), the
/// fitted `w.f64` and `b.f64`, and `meta.json`. Val is never exported. Returns the directory.
pub fn crosscheck_export(
    adm: &Admitted,
    slot: &SlotRows,
    hidden: usize,
    out: &Path,
    threads: usize,
) -> Result<PathBuf, String> {
    if adm.arm != crate::gate::Arm::C || slot.slot != CROSSCHECK_SLOT {
        return Err("the cross-check is registered for arm c, role_fit only".into());
    }
    let dir = out.join(&adm.base).join("crosscheck-c-role_fit");
    if dir.exists() {
        return Err(format!("{} exists; it is written once", dir.display()));
    }
    let p = prepare(slot, hidden)?;
    let cw = class_weights(&p.y, p.outputs.options.len(), Weighting::None)?;
    let rw = row_weights(&p.y, &cw);
    let fit = linear::fit(
        &p.design,
        &rw,
        CROSSCHECK_L2,
        StopConfig::REGISTERED,
        threads,
    )?;
    let partial = PathBuf::from(format!("{}.partial", dir.display()));
    std::fs::create_dir_all(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    let f64s = |v: &[f64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let y32: Vec<u8> = p.y.iter().flat_map(|&v| (v as u32).to_le_bytes()).collect();
    let mut files = serde_json::Map::new();
    for (name, bytes) in [
        ("x.f64", f64s(&p.design.x)),
        ("y.u32", y32),
        ("w.f64", f64s(&fit.w)),
        ("b.f64", f64s(&fit.b)),
    ] {
        let path = partial.join(name);
        std::fs::write(&path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        files.insert(name.to_owned(), json!(sha256_hex(&bytes)));
    }
    let m = &fit.minimum;
    let meta = json!({"format": "qd-j4-head-crosscheck-export.v1", "arm": "c", "slot": slot.slot,
        "base": adm.base, "l2": CROSSCHECK_L2, "weighting": "none", "n": p.design.n, "d": p.design.d,
        "k": p.design.k, "rows_real": slot.n_real, "rows_floor": slot.n_floor,
        "objective": m.f, "stop_reason": m.reason.name(), "iterations": m.updates,
        "final_max_abs_gradient": m.max_abs_grad, "files": files,
        "note": "train plus floor only; no val row; quick, enters no decision"});
    std::fs::write(partial.join("meta.json"), format!("{meta}\n")).map_err(|e| e.to_string())?;
    for name in ["x.f64", "y.u32", "w.f64", "b.f64", "meta.json"] {
        std::fs::set_permissions(partial.join(name), std::fs::Permissions::from_mode(0o444))
            .map_err(|e| e.to_string())?;
    }
    std::fs::rename(&partial, &dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(dir)
}

/// The amendment that registers the BINN readout arm. Arm c's export (which carries val) is
/// refused until it is committed in the pre-registration.
pub const BINN_AMENDMENT: &str = "amendment_2026_11_16_j4_binn_arm";

/// The BINN arm's feature export (Fable's BINN rulings, 2026-11-15): one directory per base, arm
/// and slot, written once, every file mode 0444. It is the only door from J4's private caches to
/// BINN, and it uses the heads' own standardisation so one owner does that arithmetic.
///
/// - `train.f32`: the standardised train rows (real then floor), `n x d`, little-endian f32,
///   exactly the `x32` the MLP heads train on.
/// - `train.y.u32`: each train row's output index into `meta.options`.
/// - `class_weights_inverse.f64`: `head_recipe`'s inverse-frequency weight per output.
/// - `mean.f64`, `std.f64`: the standardiser (ddof 0, std floor to 1), for the frozen readout.
/// - arm c only, `val.f32` (standardised with the train standardiser), `val.raw.f32` (the val
///   vectors as cached, for the held-out scorer's val proof) and `val.refs.u32` (each val
///   row's reference as a fixture option index; macro-F1 is `metrics::macro_f1` over
///   `n_options` with prediction `options[argmax]`).
///
/// `c_synth` exports the synthetic floor only and no val row: the development export allowed before
/// the amendment. No held-out row is ever read here. Rows are identified by index only.
pub fn binn_export(
    adm: &Admitted,
    slot: &SlotRows,
    hidden: usize,
    out: &Path,
) -> Result<PathBuf, String> {
    let with_val = match adm.arm {
        crate::gate::Arm::C => true,
        crate::gate::Arm::CSynth => false,
        other => {
            return Err(format!(
                "binn-export is registered for arm c and c_synth, not {}",
                other.name()
            ));
        }
    };
    if !with_val && slot.n_real != 0 {
        return Err(format!(
            "c_synth {} admitted {} real rows; the development export is floor only",
            slot.slot, slot.n_real
        ));
    }
    let dir = out.join(&adm.base).join(adm.arm.name()).join(&slot.slot);
    if dir.exists() {
        return Err(format!("{} exists; it is written once", dir.display()));
    }
    let p = prepare(slot, hidden)?;
    let k = p.outputs.options.len();
    let inverse = class_weights(&p.y, k, Weighting::InverseFrequency)?;
    let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let f64s = |v: &[f64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let u32s = |v: &[usize]| -> Result<Vec<u8>, String> {
        v.iter()
            .map(|&x| {
                u32::try_from(x)
                    .map(u32::to_le_bytes)
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|b| b.concat())
    };
    let mut payload: Vec<(&str, Vec<u8>)> = vec![
        ("train.f32", f32s(&p.x32)),
        ("train.y.u32", u32s(&p.y)?),
        ("class_weights_inverse.f64", f64s(&inverse)),
        ("mean.f64", f64s(&p.st.mean)),
        ("std.f64", f64s(&p.st.std)),
    ];
    let n_val = if with_val {
        if slot.val_refs.len() * hidden != p.val32.len() {
            return Err(format!(
                "{}: {} val refs for {} val values",
                slot.slot,
                slot.val_refs.len(),
                p.val32.len()
            ));
        }
        payload.push(("val.f32", f32s(&p.val32)));
        // The raw val vectors as cached, for the scorer's val proof: BINN standardises them with
        // mean.f64 and std.f64 and must reproduce the kept val logits byte for byte.
        payload.push(("val.raw.f32", f32s(&slot.val_x)));
        payload.push(("val.refs.u32", u32s(&slot.val_refs)?));
        slot.val_refs.len()
    } else {
        0
    };
    let partial = PathBuf::from(format!("{}.partial", dir.display()));
    if partial.exists() {
        return Err(format!(
            "{} exists from an interrupted export; inspect and remove it by hand",
            partial.display()
        ));
    }
    std::fs::create_dir_all(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    let mut files = serde_json::Map::new();
    for (name, bytes) in &payload {
        let path = partial.join(name);
        std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        files.insert((*name).to_owned(), json!(sha256_hex(bytes)));
    }
    let meta = json!({"format": "qd-j4-binn-export.v1", "arm": adm.arm.name(), "base": adm.base,
        "slot": slot.slot, "d": hidden, "n_train": p.y.len(), "rows_real": slot.n_real,
        "rows_floor": slot.n_floor, "n_val": n_val, "k": k, "n_options": slot.n_options,
        "options": p.outputs.options, "absent_options": p.outputs.absent,
        "standardisation": "qd_train::posting_head::data::Standardizer fit on these train rows (ddof 0, std below the floor set to 1); val uses the same",
        "y": "train.y.u32 holds output indices into options",
        "val_refs": "val.refs.u32 holds fixture option indices; macro-F1 is qd_train metrics::macro_f1 over n_options with prediction options[argmax]",
        "files": files,
        "note": if with_val { "arm c train and val for the BINN arm; no held-out row" }
                else { "c_synth floor rows only, no val: development export" }});
    std::fs::write(partial.join("meta.json"), format!("{meta}\n")).map_err(|e| e.to_string())?;
    for name in payload.iter().map(|(n, _)| *n).chain(["meta.json"]) {
        std::fs::set_permissions(partial.join(name), std::fs::Permissions::from_mode(0o444))
            .map_err(|e| e.to_string())?;
    }
    if let Some(parent) = dir.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::rename(&partial, &dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(dir)
}

/// The sha256 of the running binary, read at run time.
pub fn current_exe_sha256() -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    sha_file(&exe)
}
