//! The command line. Portable, and run before anything is read or opened: every refusal here
//! happens before the shard door, the snapshot and the GPU.
//!
//! Every value of the recipe is a required flag. The binary has no defaults of its own,
//! because a default here would be a recipe choice nobody made. The exception is what F's
//! recipe pins and this trainer cannot change: one `--epochs` count (default 1) of passes over the plan in the reader's order,
//! `grad_accum` 1, AdamW's betas, eps and weight decay, and the clip at 1.0 (qd-train's
//! `recipe`).
//!
//! **The layer-wise split** (`--lower-layers-n`, `--lower-layers-lr-scale`, together) is
//! accepted: ojas-qwen35's `OptimizerPlan` carries a learning-rate scale per entry into tessl's
//! `adamw_step_scaled` (Fable's board-sweep ruling 2h, 2026-10-12, retiring the lead's ruling 6
//! of 2026-10-01). The split is never folded into one rate or run as two updates.
//!
//! **Refused by name**, so a flag from `tools/real_ft_run.py` cannot be dropped silently:
//!
//! * `--passes`, `--max-width`, `--option-permutation-seed` and `--replay-shards`, real_ft's
//!   source transforms. F's epoch arm uses none of them: it trains `plan_all` with `passes=1`
//!   (`tools/real_ft_run.py` `_train(plan=plan_all, passes=1)` in the `--epoch` branch). Its
//!   `--max-width` filters only the probe and memorise arms' `plan_small`. F's flags
//!   (`campaign/f-v4-preregistered.json`) set no permutation seed and no replay. With one pass,
//!   `_train`'s re-indexing across passes is the identity, so the reader's own batch order is
//!   F's. A recipe that needs a transform is refused rather than run without it
//!   (`GAP-L-DATA-REAL-FT-SOURCE-TRANSFORMS-NOT-PORTED-2026-10-01`).
//! * The door's escape hatches (`--allow-stale-code`, `--allow-rev-mismatch`,
//!   `--allow-not-run-snapshot`). This binary trains only from a shard set that passes every
//!   check.
//!
//! **The LoRA recipe** (`--optimizer-recipe lora`) trains ojas-model's `TapeStepProvider::open_lora`
//! adapters with the D17 readout and the span head (`campaign/lora-2b-preregistered.json`
//! `recipe`). It needs the 17 answer rows' token ids in D17 order (sixteen option letters, then
//! noul): `--answer-ids ID,...` as given, or `--answer-ids-from-tokenizer FILE`, which derives
//! them by `tools/lora_reference_run.py`'s rule (`answer_ids`: each letter's id in the
//! tokenizer's vocabulary; this binary runs only under the identity remap, so the post-remap id
//! is that id). Exactly one of the two; it is refused without either before anything else is
//! checked. It refuses the
//! lower-layer split (D6 dropped it for LoRA) and, in this lane, `--resume` and
//! `--checkpoint-every`: the Tape's adapter checkpoint has not been run through this binary.
//!
//! **The device pre-flight** (`--preflight-label`, `--preflight-resident-bytes`,
//! `--preflight-points T:BYTES,T:BYTES[,...]`, `--device-budget-bytes`) is the calibration the
//! Tape provider plans its widest bucket against: measured step peaks, never a number of this
//! binary's choosing. The four come together; `run` refuses a run without them before the shard
//! door opens.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::Value;

use qd_train::ft_data::HeadInitPin;
use qd_train::identity::ArmSelection;
use qd_train::ledger::{
    LORA_OPTIMIZER_RECIPE, METAL_FULL_FT_OPTIMIZER_RECIPE, check_ledger_path, prompt_format_extra,
};
use qd_train::recipe::LowerLayers;
use qd_train::run_control::WallClockCap;
use qd_train::shards::SHARD_PURPOSES;
use qd_train::trainer::EtaRule;

/// The GEMM operand precision (ojas-qwen35's `Numerics`), which the recipe must name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operands {
    /// Exact f32 products: the tight arm.
    ExactF32,
    /// The frozen base stored bf16 (linears and table). It is not bf16 arithmetic: the Tape's
    /// activations are f32, and ojas-metal takes its bf16 TensorOps lane only when both operands
    /// are bf16-exact (`Lane::of`), so the base's GEMMs run on the exact-f32 lane over bf16
    /// values widened exactly, as torch's CPU fp32 arm widens the same bf16 checkpoint. It is
    /// not the analogue of torch's MPS bf16 arm, which runs bf16 activations through the tower
    /// (Fable's ruling on the 0.8B parity check, 2026-11-10).
    Bf16,
}

impl Operands {
    /// The name the row's recipe records (`FtRecipe::operands`).
    pub fn as_str(self) -> &'static str {
        match self {
            Operands::ExactF32 => "exact_f32",
            Operands::Bf16 => "bf16",
        }
    }
}

/// The Tape provider's pre-flight: measured step peaks (`peak(T) = c0 + c1 T` is fitted through
/// them), the bytes the frozen base holds resident, and the device budget the run may use.
#[derive(Debug, Clone, PartialEq)]
pub struct Preflight {
    /// What the points were measured on (it names the calibration in a refusal).
    pub label: String,
    pub resident_bytes: u64,
    /// `(tokens, peak device bytes)`, at least two.
    pub points: Vec<(u64, u64)>,
    pub device_budget_bytes: u64,
}

/// The LoRA recipe's own inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoraArgs {
    /// The 17 answer rows' token ids, in D17 order (sixteen letters, then noul).
    pub answer_ids: AnswerIds,
}

// The answer ids moved to `qd_train::answer_ids` (Lappi v2 lane G, 2026-12-04) so every device's
// trainer resolves them by one rule; re-exported under the names this crate always used.
pub use qd_train::answer_ids::{
    ANSWER_LETTERS, AnswerIds, MAX_TOKENIZER_BYTES, answer_ids_from_tokenizer_json,
};

/// One training run, as the command line states it.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainArgs {
    /// A Hugging Face snapshot directory (`config.json` and the weights). Its final component is
    /// the row's `backbone_snapshot`.
    pub snapshot: PathBuf,
    /// `--registration FILE --arm ID`: the registered arm whose training base the snapshot's
    /// weights file must be (`qd_train::identity`, checked before the device opens). Not recorded
    /// in the row or the recipe: a bf16 run's row is unchanged.
    pub arm: ArmSelection,
    /// The directory the held-out roots are anchored under (the v4 out directory).
    pub data_root: PathBuf,
    /// The train shard set.
    pub shards: PathBuf,
    /// The pool manifest the shard set was written from.
    pub manifest: PathBuf,
    /// `python/qd_data`, whose fingerprint the shard header pins.
    pub qd_data: PathBuf,
    /// The corpus revision the shard set must have been written at.
    pub expect_rev: Option<String>,
    /// The span head's initial weights (`span_head.*` or bare names, f32).
    pub head_init: PathBuf,
    /// What pins it (Amendment 2 (iv)): the file's sha256 and its content digest
    /// (`run_control._sidecar_digest` over `qd-tensor-ref-v1`), as its tracked manifest
    /// records them. The run refuses a file that matches either one alone, or neither.
    pub head_init_pin: HeadInitPin,
    /// A new or empty directory for the export, its manifest and any checkpoint.
    pub out: PathBuf,
    /// `ledger/mac-ojas-*.jsonl`.
    pub ledger: PathBuf,
    /// The repository whose commit the row records.
    pub repo: PathBuf,
    /// The protocol seed: the row's, the export's name's and the head init's.
    pub seed: u64,
    pub lr: f64,
    /// Optimizer steps **per epoch**: the first `steps` batches of each epoch's plan, one per
    /// step. The schedule runs over `steps * epochs`, as `real_ft_run.py`'s `batches * passes`.
    pub steps: u64,
    /// `--epochs`: how many passes (default 1). Epoch `e` is the plan drawn at (`--seed`, `e`);
    /// the schedule is one cosine over every epoch, not one per epoch.
    pub epochs: u64,
    pub batch_tokens: u64,
    pub span_weight: f64,
    pub cap_s: f64,
    pub eta: Option<EtaRule>,
    pub operands: Operands,
    pub checkpoint_every: Option<u64>,
    /// The cosine floor when `--min-lr` is given; otherwise `lr / 10` (`LrSchedule::real_ft`).
    /// v5's recipe ran `--min-lr 0`.
    pub min_lr: Option<f64>,
    /// A `ckpt-<step>` directory of an earlier run of this same recipe to resume from.
    pub resume: Option<PathBuf>,
    /// F's layer-wise split: decoder layers `0 .. n - 1` at `lr_scale` times the schedule.
    pub lower_layers: Option<LowerLayers>,
    /// `--unpinned-ojas`: run although the ojas checkout is not at the commit `upstream.lock.json`
    /// pins. Refused on `--promotable` runs; non-promotable runs still cannot bypass preflight.
    pub unpinned_ojas: bool,
    /// `--promotable`: declare this run promotable; refuses `--unpinned-ojas`.
    pub promotable: bool,
    /// Repeatable `--preflight-target NAME=FILE` passed to `qd-train-data`.
    pub preflight_targets: Vec<String>,
    /// `--preflight-artifacts FILE`: the pinned-artifact manifest `qd-preflight --artifacts`
    /// verifies, relative paths resolved against `--repo`. It binds on Metal as on CUDA, so a
    /// run without it is refused NOT_RUN at the shared preflight gate.
    pub preflight_artifacts: Option<PathBuf>,
    /// Optional `--prereg PATH` bound via `qd-prereg-bind` before training.
    pub prereg: Option<PathBuf>,
    /// Optional binary overrides for the shared preflight gate.
    pub train_data_bin: Option<PathBuf>,
    pub preflight_bin: Option<PathBuf>,
    pub prereg_bind_bin: Option<PathBuf>,
    /// `--optimizer-recipe lora`: the Tape LoRA recipe; `None` is the full fine-tune (`f32`).
    pub lora: Option<LoraArgs>,
    /// The device pre-flight (all four flags, or none; `run` refuses none).
    pub preflight: Option<Preflight>,
    /// `--purpose parity` (Fable's ruling 3): read a parity shard set, which every other
    /// reader refuses, and refuse the training set. `None` is a training run.
    pub purpose: Option<String>,
    /// `--preflight-attestation FILE`: signed/digest-bound preflight attestation emitted by
    /// `qd-train-launch`. Falls back to `QD_PREFLIGHT_ATTESTATION` if omitted.
    pub preflight_attestation: Option<PathBuf>,
}

impl TrainArgs {
    /// The seed the epoch plan is drawn at: the run's own `--seed`, as `real_ft_run.py
    /// --batch-order seed` does, so two seeds are two batch orders. (Rows before this change
    /// planned every seed at `DataConfig().seed`; the row's recipe now says `batch_order: seed`
    /// so they hash apart.) A resume refuses a checkpoint of another seed for the same reason.
    pub fn data_seed(&self) -> u64 {
        self.seed
    }

    /// What a checkpoint root records of this command line's recipe (`recipe.json` beside the
    /// `ckpt-*` directories): every setting that shapes the optimizer trajectory, which the
    /// checkpoint itself does not store. Precision is `f32`, the only one the provider opens.
    pub fn checkpoint_recipe(&self) -> Value {
        let mut recipe = serde_json::json!({
            "format": "qd-train-metal-recipe/v1",
            "precision": "f32",
            "operands": self.operands.as_str(),
            "seed": self.seed,
            "batch_order": "seed",
            "lr": self.lr,
            "min_lr": self.min_lr,
            "steps": self.steps,
            "batch_tokens": self.batch_tokens,
            "span_weight": self.span_weight,
            "lower_layers": self.lower_layers.map(|l| serde_json::json!({"n": l.n, "lr_scale": l.lr_scale})),
        });
        // Only a run of several epochs names its count, so a one-epoch run's recipe.json is what
        // it was before `--epochs` existed and its checkpoints still resume.
        if self.epochs > 1 {
            recipe["epochs"] = Value::from(self.epochs);
        }
        // Only a LoRA run names its recipe, so a full fine-tune's recipe.json is unchanged.
        if self.lora.is_some() {
            recipe["optimizer_recipe"] = Value::from(LORA_OPTIMIZER_RECIPE);
        }
        // Only a purpose run names it, so a training run's checkpoints still resume.
        if let Some(purpose) = &self.purpose {
            recipe["purpose"] = Value::from(purpose.clone());
        }
        recipe
    }

    /// Refuse a resume whose recipe is not the one `saved` (read from the checkpoint root's
    /// `recipe.json`) records. Absent (`Null`) is refused: a checkpoint without its recipe was
    /// not written by this binary, so what it was trained under cannot be stated.
    pub fn check_resume_recipe(&self, saved: &Value) -> Result<(), String> {
        let now = self.checkpoint_recipe();
        if *saved == now {
            return Ok(());
        }
        let differs: Vec<&str> = match (saved.as_object(), now.as_object()) {
            (Some(was), Some(is)) => is
                .iter()
                .filter(|(k, v)| was.get(*k) != Some(*v))
                .map(|(k, _)| k.as_str())
                .chain(
                    was.keys()
                        .filter(|k| !is.contains_key(*k))
                        .map(String::as_str),
                )
                .collect(),
            _ => vec!["recipe.json is missing or not an object"],
        };
        Err(format!(
            "the checkpoint was written under another recipe ({differs:?} differ): a resume \
             continues the same optimizer trajectory or it is refused"
        ))
    }

    /// The recipe keys this command line adds beyond the fixed ones, as `real_ft_run.py`
    /// names them: `batch_order` (always `"seed"`: the plan is drawn at `--seed`), `min_lr`
    /// when `--min-lr` was given, and the shard set's `prompt_format` when it is not 1. Each
    /// moves the recipe hash, so a row with another batch order or floor never pools with one
    /// that lacks the key.
    pub fn recipe_extra(&self, prompt_format: u64) -> BTreeMap<String, Value> {
        let mut extra = prompt_format_extra(prompt_format);
        extra.insert("batch_order".to_owned(), Value::from("seed"));
        if let Some(floor) = self.min_lr {
            extra.insert("min_lr".to_owned(), Value::from(floor));
        }
        // Only a purpose run names it, so a training run's recipe_hash is what it was.
        if let Some(purpose) = &self.purpose {
            extra.insert("purpose".to_owned(), Value::from(purpose.clone()));
        }
        extra
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ArgsError {
    /// The command line is malformed: an unknown or repeated flag, a missing value, a bad number.
    Usage(String),
    /// The command line asks for something this trainer refuses to run.
    Refused(String),
}

impl std::fmt::Display for ArgsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArgsError::Usage(m) => write!(f, "usage: {m}\n\n{USAGE}"),
            ArgsError::Refused(m) => write!(f, "refused: {m}"),
        }
    }
}

impl std::error::Error for ArgsError {}

pub const USAGE: &str = "qd-train-metal \
--snapshot DIR --registration FILE --arm ID --data-root DIR --shards DIR --manifest FILE --qd-data DIR [--expect-rev REV] \
--head-init FILE --head-init-sha256 HEX --head-init-content-digest HEX \
--out DIR --ledger ledger/mac-ojas-*.jsonl --repo DIR \
--seed N --lr X --steps N --batch-tokens N --span-weight X --cap-s X --operands exact_f32|bf16 \
[--epochs N] [--eta-at-step N --eta-margin-s X] [--checkpoint-every N] [--min-lr X] [--resume CKPT_DIR] \
[--lower-layers-n N --lower-layers-lr-scale X] [--optimizer-recipe f32|lora] \
[--answer-ids ID,...x17 | --answer-ids-from-tokenizer FILE] \
[--preflight-label S --preflight-resident-bytes N --preflight-points T:BYTES,T:BYTES --device-budget-bytes N] \
[--unpinned-ojas] [--promotable] [--purpose parity] \
[--preflight-target NAME=FILE ...] [--preflight-artifacts FILE] [--prereg FILE] \
[--train-data-bin PATH] [--preflight-bin PATH] [--prereg-bind-bin PATH]";

/// Flags that take no value.
pub const UNPINNED_OJAS: &str = "--unpinned-ojas";
pub const PROMOTABLE: &str = "--promotable";
/// Repeatable flag for `qd-train-data --target NAME=FILE`.
pub const PREFLIGHT_TARGET: &str = "--preflight-target";

const TAKES_VALUE: [&str; 43] = [
    "--preflight-attestation",
    "--preflight-artifacts",
    "--prereg",
    "--train-data-bin",
    "--preflight-bin",
    "--prereg-bind-bin",
    "--purpose",
    "--optimizer-recipe",
    "--answer-ids",
    "--answer-ids-from-tokenizer",
    "--preflight-label",
    "--preflight-resident-bytes",
    "--preflight-points",
    "--device-budget-bytes",
    "--epochs",
    "--head-init-sha256",
    "--head-init-content-digest",
    "--snapshot",
    "--registration",
    "--arm",
    "--data-root",
    "--shards",
    "--manifest",
    "--qd-data",
    "--expect-rev",
    "--head-init",
    "--out",
    "--ledger",
    "--repo",
    "--seed",
    "--lr",
    "--steps",
    "--batch-tokens",
    "--span-weight",
    "--cap-s",
    "--operands",
    "--eta-at-step",
    "--eta-margin-s",
    "--checkpoint-every",
    "--min-lr",
    "--resume",
    "--lower-layers-n",
    "--lower-layers-lr-scale",
];

fn refused_flag(flag: &str) -> Option<String> {
    match flag {
        "--passes" | "--max-width" | "--option-permutation-seed" | "--replay-shards" => {
            Some(format!(
                "{flag}: real_ft's source transforms are not ported. F's epoch arm uses none of them \
             (plan_all, passes=1, no permutation, no replay), so this trainer runs the reader's \
             batch order as is, and a recipe that needs one is refused rather than run without it"
            ))
        }
        "--allow-stale-code" | "--allow-rev-mismatch" | "--allow-not-run-snapshot" => {
            Some(format!(
                "{flag}: the shard door's escape hatches are not offered; this trainer reads only a \
             shard set that passes every check"
            ))
        }
        _ => None,
    }
}

fn number<T: std::str::FromStr>(flag: &str, raw: &str) -> Result<T, ArgsError> {
    raw.parse::<T>()
        .map_err(|_| ArgsError::Usage(format!("{flag} {raw:?} is not a valid number")))
}

/// Parse `args` (without the program name). Refuses before anything is read.
pub fn parse(args: &[String]) -> Result<TrainArgs, ArgsError> {
    let mut seen: Vec<(String, String)> = Vec::new();
    let mut preflight_targets: Vec<String> = Vec::new();
    let mut unpinned_ojas = false;
    let mut promotable = false;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_owned(), Some(v.to_owned())),
            _ => (arg.clone(), None),
        };
        if let Some(why) = refused_flag(&flag) {
            return Err(ArgsError::Refused(why));
        }
        if flag == "--help" || flag == "-h" {
            return Err(ArgsError::Usage("help requested".into()));
        }
        if flag == UNPINNED_OJAS {
            if inline.is_some() {
                return Err(ArgsError::Usage(format!("{UNPINNED_OJAS} takes no value")));
            }
            if unpinned_ojas {
                return Err(ArgsError::Usage(format!("{UNPINNED_OJAS} is given twice")));
            }
            unpinned_ojas = true;
            continue;
        }
        if flag == PROMOTABLE {
            if inline.is_some() {
                return Err(ArgsError::Usage(format!("{PROMOTABLE} takes no value")));
            }
            if promotable {
                return Err(ArgsError::Usage(format!("{PROMOTABLE} is given twice")));
            }
            promotable = true;
            continue;
        }
        if flag == PREFLIGHT_TARGET {
            let value = match inline {
                Some(v) => v,
                None => it
                    .next()
                    .cloned()
                    .ok_or_else(|| ArgsError::Usage(format!("{flag} needs a value")))?,
            };
            if value.is_empty() {
                return Err(ArgsError::Usage(format!("{flag} has an empty value")));
            }
            preflight_targets.push(value);
            continue;
        }
        if !TAKES_VALUE.contains(&flag.as_str()) {
            return Err(ArgsError::Usage(format!("unknown argument {arg:?}")));
        }
        let value = match inline {
            Some(v) => v,
            None => it
                .next()
                .cloned()
                .ok_or_else(|| ArgsError::Usage(format!("{flag} needs a value")))?,
        };
        if value.is_empty() {
            return Err(ArgsError::Usage(format!("{flag} has an empty value")));
        }
        if seen.iter().any(|(f, _)| *f == flag) {
            return Err(ArgsError::Usage(format!("{flag} is given twice")));
        }
        seen.push((flag, value));
    }
    let get = |flag: &str| {
        seen.iter()
            .find(|(f, _)| f == flag)
            .map(|(_, v)| v.as_str())
    };
    let req = |flag: &str| get(flag).ok_or_else(|| ArgsError::Usage(format!("{flag} is required")));
    let path = |flag: &str| req(flag).map(PathBuf::from);

    // The one purpose a reader may admit (`qd_train::shards::SHARD_PURPOSES` past the empty
    // training one): a closed vocabulary, as the header's.
    let purpose = match get("--purpose") {
        None => None,
        Some(p) if p != "train" && SHARD_PURPOSES.contains(&p) => Some(p.to_owned()),
        Some(other) => {
            return Err(ArgsError::Usage(format!(
                "--purpose {other:?} is not one of {:?}",
                &SHARD_PURPOSES[1..]
            )));
        }
    };

    let lora = match get("--optimizer-recipe") {
        None | Some(METAL_FULL_FT_OPTIMIZER_RECIPE) => {
            if get("--answer-ids").is_some() || get("--answer-ids-from-tokenizer").is_some() {
                return Err(ArgsError::Usage(
                    "--answer-ids and --answer-ids-from-tokenizer are the LoRA recipe's D17 \
                     readout; give one with --optimizer-recipe lora"
                        .into(),
                ));
            }
            None
        }
        Some(LORA_OPTIMIZER_RECIPE) => {
            let answer_ids = match (get("--answer-ids"), get("--answer-ids-from-tokenizer")) {
                (Some(raw), None) => AnswerIds::Given(answer_ids(raw)?),
                (None, Some(file)) => AnswerIds::FromTokenizer(PathBuf::from(file)),
                (Some(_), Some(_)) => {
                    return Err(ArgsError::Usage(
                        "--answer-ids and --answer-ids-from-tokenizer: give one, not both".into(),
                    ));
                }
                (None, None) => {
                    return Err(ArgsError::Refused(format!(
                        "--optimizer-recipe {LORA_OPTIMIZER_RECIPE} needs --answer-ids or \
                         --answer-ids-from-tokenizer: the D17 readout trains the 17 answer rows of \
                         the tied embedding (sixteen letters, then noul), and a run without them \
                         would train a different objective from the torch reference arm's"
                    )));
                }
            };
            Some(LoraArgs { answer_ids })
        }
        Some(other) => {
            return Err(ArgsError::Usage(format!(
                "--optimizer-recipe {other:?}: {METAL_FULL_FT_OPTIMIZER_RECIPE:?} or \
                 {LORA_OPTIMIZER_RECIPE:?}"
            )));
        }
    };
    if lora.is_some() {
        for flag in ["--lower-layers-n", "--lower-layers-lr-scale"] {
            if get(flag).is_some() {
                return Err(ArgsError::Refused(format!(
                    "{flag}: the LoRA recipe has no lower-layer split (D6 dropped the 0.1x split \
                     for LoRA)"
                )));
            }
        }
        for flag in ["--resume", "--checkpoint-every"] {
            if get(flag).is_some() {
                return Err(ArgsError::Refused(format!(
                    "{flag} under --optimizer-recipe {LORA_OPTIMIZER_RECIPE}: the Tape adapter \
                     checkpoint (docs/adapter-checkpoint.md) has not been run through this binary, \
                     so a LoRA run here neither checkpoints nor resumes"
                )));
            }
        }
    }
    let preflight = parse_preflight(&get)?;
    let lr: f64 = number("--lr", req("--lr")?)?;
    if !(lr.is_finite() && lr > 0.0) {
        return Err(ArgsError::Usage(format!(
            "--lr {lr} must be positive and finite"
        )));
    }
    let steps: u64 = number("--steps", req("--steps")?)?;
    if steps == 0 {
        return Err(ArgsError::Usage("--steps must be at least 1".into()));
    }
    let epochs: u64 = match get("--epochs") {
        None => 1,
        Some(raw) => number("--epochs", raw)?,
    };
    if epochs == 0 {
        return Err(ArgsError::Usage("--epochs must be at least 1".into()));
    }
    let total_steps = steps.checked_mul(epochs).ok_or_else(|| {
        ArgsError::Usage(format!("--steps {steps} x --epochs {epochs} overflows"))
    })?;
    let batch_tokens: u64 = number("--batch-tokens", req("--batch-tokens")?)?;
    if batch_tokens == 0 {
        return Err(ArgsError::Usage("--batch-tokens must be at least 1".into()));
    }
    let span_weight: f64 = number("--span-weight", req("--span-weight")?)?;
    if !(span_weight.is_finite() && span_weight > 0.0) {
        return Err(ArgsError::Usage(format!(
            "--span-weight {span_weight} must be positive and finite"
        )));
    }
    let cap_s: f64 = number("--cap-s", req("--cap-s")?)?;
    WallClockCap::new(cap_s).map_err(|e| ArgsError::Usage(format!("--cap-s: {e}")))?;
    let operands = match req("--operands")? {
        "exact_f32" => Operands::ExactF32,
        "bf16" => Operands::Bf16,
        other => {
            return Err(ArgsError::Usage(format!(
                "--operands {other:?}: exact_f32 or bf16"
            )));
        }
    };
    let eta = match (get("--eta-at-step"), get("--eta-margin-s")) {
        (None, None) => None,
        (Some(_), Some(_)) if epochs > 1 => {
            return Err(ArgsError::Refused(
                "--eta-at-step: the ETA rule projects one process's steps against one cap and is \
                 not defined across epochs; drop it or run --epochs 1"
                    .into(),
            ));
        }
        (Some(s), Some(m)) => {
            let rule = EtaRule {
                at_step: number("--eta-at-step", s)?,
                margin_s: number("--eta-margin-s", m)?,
            };
            rule.validate(total_steps, cap_s)
                .map_err(|e| ArgsError::Usage(e.to_string()))?;
            Some(rule)
        }
        _ => {
            return Err(ArgsError::Usage(
                "--eta-at-step and --eta-margin-s come together".into(),
            ));
        }
    };
    let checkpoint_every = match get("--checkpoint-every") {
        None => None,
        Some(raw) => {
            let n: u64 = number("--checkpoint-every", raw)?;
            if n == 0 {
                return Err(ArgsError::Usage(
                    "--checkpoint-every must be at least 1".into(),
                ));
            }
            Some(n)
        }
    };
    if epochs > 1 && checkpoint_every.is_none() {
        return Err(ArgsError::Refused(
            "--epochs above 1 needs --checkpoint-every: the epoch-end checkpoint is how the model \
             and the optimizer's moments cross into the next epoch"
                .into(),
        ));
    }
    let min_lr = match get("--min-lr") {
        None => None,
        Some(raw) => {
            let floor: f64 = number("--min-lr", raw)?;
            if !(floor.is_finite() && floor >= 0.0 && floor <= lr) {
                return Err(ArgsError::Usage(format!(
                    "--min-lr {floor} must be finite, at least 0 and at most --lr {lr}"
                )));
            }
            Some(floor)
        }
    };
    // The LoRA recipe's schedule is D6's: warmup max(1, steps / 20), cosine to 0
    // (`python/qd_train/lora.py` `lora_schedule`, which the torch arm trains under). Without a
    // floor this binary's schedule is `LrSchedule::real_ft`, whose floor is lr / 10, so a LoRA
    // run takes 0 and refuses any other floor rather than training another schedule.
    let min_lr = match (lora.is_some(), min_lr) {
        (false, given) => given,
        (true, None) => Some(0.0),
        (true, Some(0.0)) => Some(0.0),
        (true, Some(floor)) => {
            return Err(ArgsError::Refused(format!(
                "--min-lr {floor} under --optimizer-recipe {LORA_OPTIMIZER_RECIPE}: the LoRA \
                 recipe's cosine runs to 0 (python/qd_train/lora.py lora_schedule), so a floor \
                 above 0 would train another schedule than the torch reference arm's"
            )));
        }
    };
    let lower_layers = match (get("--lower-layers-n"), get("--lower-layers-lr-scale")) {
        (None, None) => None,
        (Some(n), Some(scale)) => {
            let n: usize = number("--lower-layers-n", n)?;
            let lr_scale: f64 = number("--lower-layers-lr-scale", scale)?;
            if n == 0 {
                return Err(ArgsError::Usage(
                    "--lower-layers-n must be at least 1; zero is the plain optimizer, so give no split".into(),
                ));
            }
            if !(lr_scale.is_finite() && lr_scale > 0.0) {
                return Err(ArgsError::Usage(format!(
                    "--lower-layers-lr-scale {lr_scale} must be finite and positive"
                )));
            }
            Some(LowerLayers { n, lr_scale })
        }
        _ => {
            return Err(ArgsError::Usage(
                "--lower-layers-n and --lower-layers-lr-scale come together".into(),
            ));
        }
    };
    let ledger = path("--ledger")?;
    check_ledger_path(&ledger).map_err(|e| ArgsError::Refused(e.to_string()))?;
    let sha256_hex = |flag: &str| -> Result<String, ArgsError> {
        let v = req(flag)?;
        if v.len() == 64 && v.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            Ok(v.to_owned())
        } else {
            Err(ArgsError::Usage(format!(
                "{flag} {v:?} is not 64 lowercase hex characters"
            )))
        }
    };
    let head_init_pin = HeadInitPin {
        sha256: sha256_hex("--head-init-sha256")?,
        content_digest: sha256_hex("--head-init-content-digest")?,
    };
    if promotable && unpinned_ojas {
        return Err(ArgsError::Refused(
            "--unpinned-ojas is forbidden on promotable runs (--promotable): promotable runs \
             must use the pinned ojas commit in upstream.lock.json and may never bypass preflight"
                .into(),
        ));
    }
    Ok(TrainArgs {
        snapshot: path("--snapshot")?,
        arm: ArmSelection {
            registration: path("--registration")?,
            arm: req("--arm")?.to_owned(),
        },
        data_root: path("--data-root")?,
        shards: path("--shards")?,
        manifest: path("--manifest")?,
        qd_data: path("--qd-data")?,
        expect_rev: get("--expect-rev").map(str::to_owned),
        head_init: path("--head-init")?,
        head_init_pin,
        out: path("--out")?,
        ledger,
        repo: path("--repo")?,
        seed: number("--seed", req("--seed")?)?,
        lr,
        steps,
        epochs,
        batch_tokens,
        span_weight,
        cap_s,
        eta,
        operands,
        checkpoint_every,
        min_lr,
        resume: get("--resume").map(PathBuf::from),
        lower_layers,
        unpinned_ojas,
        promotable,
        preflight_targets,
        preflight_artifacts: get("--preflight-artifacts").map(PathBuf::from),
        prereg: get("--prereg").map(PathBuf::from),
        train_data_bin: get("--train-data-bin").map(PathBuf::from),
        preflight_bin: get("--preflight-bin").map(PathBuf::from),
        prereg_bind_bin: get("--prereg-bind-bin").map(PathBuf::from),
        lora,
        preflight,
        purpose,
        preflight_attestation: get("--preflight-attestation").map(PathBuf::from),
    })
}

/// `--answer-ids`: exactly 17 comma-separated token ids, all distinct
/// (`qd_train::answer_ids::parse_answer_id_list`).
fn answer_ids(raw: &str) -> Result<[u32; 17], ArgsError> {
    qd_train::answer_ids::parse_answer_id_list(raw).map_err(ArgsError::Usage)
}

/// The four pre-flight flags: all of them, or none.
fn parse_preflight<'a>(
    get: &impl Fn(&str) -> Option<&'a str>,
) -> Result<Option<Preflight>, ArgsError> {
    let flags = [
        "--preflight-label",
        "--preflight-resident-bytes",
        "--preflight-points",
        "--device-budget-bytes",
    ];
    let given: Vec<Option<&str>> = flags.iter().map(|f| get(f)).collect();
    if given.iter().all(Option::is_none) {
        return Ok(None);
    }
    let [Some(label), Some(resident), Some(points), Some(budget)] = given[..] else {
        return Err(ArgsError::Usage(format!("{flags:?} come together")));
    };
    let points = points
        .split(',')
        .map(|p| {
            let (t, b) = p.split_once(':').ok_or_else(|| {
                ArgsError::Usage(format!("--preflight-points {p:?} is not TOKENS:BYTES"))
            })?;
            Ok((
                number::<u64>("--preflight-points", t)?,
                number::<u64>("--preflight-points", b)?,
            ))
        })
        .collect::<Result<Vec<(u64, u64)>, ArgsError>>()?;
    if points.len() < 2 {
        return Err(ArgsError::Usage(
            "--preflight-points needs at least two measured points".into(),
        ));
    }
    let device_budget_bytes: u64 = number("--device-budget-bytes", budget)?;
    if device_budget_bytes == 0 {
        return Err(ArgsError::Usage(
            "--device-budget-bytes must be positive".into(),
        ));
    }
    Ok(Some(Preflight {
        label: label.to_owned(),
        resident_bytes: number("--preflight-resident-bytes", resident)?,
        points,
        device_budget_bytes,
    }))
}
