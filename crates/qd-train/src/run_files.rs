//! What a Rust trainer run does around its provider, shared by every device's trainer
//! (`qd-train-metal`, `qd-train-cuda`): the run's error type, the output directory, the train
//! shard set through the held-out door with every epoch's plan drawn before a device opens, the
//! train manifest's digest, the shard-coverage metric, and the per-step files a run writes.
//!
//! Moved here unchanged from `qd-train-metal`'s `run` module (Lappi v2 lane G, 2026-12-04) so
//! the CUDA trainer does not carry a second copy of the door; `qd_train_metal::run` re-exports
//! every name, so its callers and tests are unchanged.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::files::OsFiles;
use crate::held_out::DataConfig;
use crate::ledger;
use crate::shards::{Plan, ShardHeader, ShardOpen, ShardReader};
use crate::trainer::TrainResult;
use crate::tristate::TriState;

/// The file beside a run's `ckpt-*` directories that records the recipe they were trained under.
pub const RECIPE_FILE: &str = "recipe.json";

/// The per-step loss log a run writes into `--out`.
pub const LOSS_LOG_FILE: &str = "loss_log.jsonl";
/// The batches a run trained, one line per optimizer step, in `--out`.
pub const PLAN_FILE: &str = "plan.jsonl";

#[derive(Debug)]
pub enum RunError {
    Refused(String),
    Failed(String),
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunError::Refused(m) => write!(f, "refused: {m}"),
            RunError::Failed(m) => write!(f, "failed: {m}"),
        }
    }
}

impl std::error::Error for RunError {}

/// `Err(RunError::Refused(m))`.
pub fn refused<T>(m: impl Into<String>) -> Result<T, RunError> {
    Err(RunError::Refused(m.into()))
}

/// A `map_err` adapter: `what: e` as [`RunError::Failed`].
pub fn failed<E: std::fmt::Display>(what: &'static str) -> impl FnOnce(E) -> RunError {
    move |e| RunError::Failed(format!("{what}: {e}"))
}

/// A new or empty `out`: created when absent, refused when it holds anything.
pub fn check_out_dir(out: &Path) -> Result<(), RunError> {
    match fs::read_dir(out) {
        Ok(mut entries) => {
            if entries.next().is_some() {
                return refused(format!(
                    "{} is not empty; a run writes into a new directory",
                    out.display()
                ));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir_all(out).map_err(|e| RunError::Failed(format!("{}: {e}", out.display())))
        }
        Err(e) => Err(RunError::Failed(format!("{}: {e}", out.display()))),
    }
}

/// sha256 of the file at `path`'s bytes, lowercase hex (Python's `data_access._file_sha256`).
fn file_sha256_hex(path: &Path) -> Result<String, RunError> {
    sha256_file_hex(path).map_err(|e| {
        RunError::Refused(format!(
            "{}: cannot hash the train manifest: {e}",
            path.display()
        ))
    })
}

/// sha256 of the file at `path`'s bytes, lowercase hex, streamed (a base checkpoint is not read
/// into memory to be hashed).
pub fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let digest = qd_export::safetensors::sha256_file(path).map_err(|e| e.to_string())?;
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

/// Run `read` (the one thing that opens the train manifest) between two hashes of the manifest
/// file's bytes, as `data_access.open_training_data` does, and return what it read with the
/// digest. A file whose bytes changed in between is refused: the digest a row records must be
/// the file `read` read.
pub fn read_with_manifest_sha256<T>(
    manifest: &Path,
    read: impl FnOnce() -> Result<T, RunError>,
) -> Result<(T, String), RunError> {
    let before = file_sha256_hex(manifest)?;
    let value = read()?;
    if file_sha256_hex(manifest)? != before {
        return refused(format!(
            "{}: the manifest's bytes changed between the hash and the read, refusing, so a \
             recorded train_manifest_sha256 is the file read",
            manifest.display()
        ));
    }
    Ok((value, before))
}

/// The metric names a row carries for its train shard set's code-fingerprint coverage. The same
/// name `tools/real_ft_run.py` writes (`qd_train.ledger.SHARD_NOT_COVERED_METRIC`), which
/// `Ledger.promotion_verdict` reads: a row on a set whose fingerprint rule did not cover every
/// shard-content module (or that drifted and was read with `allow_stale_code`) does not promote
/// without a byte-identity record.
pub const SHARD_NOT_COVERED_METRIC: &str = "shard.code_not_covered";

/// The coverage metrics for the train set `reader` opened through the door: the door's
/// `shard_code_not_covered` verdict, copied. A reader that holds no such verdict records a
/// `not_run` with that reason, never nothing: an absent metric would read as "covered" and a
/// row written from it could promote.
pub fn shard_coverage_metrics(reader: &ShardReader) -> Vec<(String, TriState)> {
    let state = reader
        .check("shard_code_not_covered")
        .cloned()
        .unwrap_or_else(|| {
            TriState::not_run("the shard reader recorded no shard_code_not_covered verdict")
        });
    vec![(SHARD_NOT_COVERED_METRIC.to_owned(), state)]
}

/// The optional row fields this run records: the train manifest file's sha256.
pub fn row_extras(train_manifest_sha256: &str) -> ledger::RowExtras {
    ledger::RowExtras {
        train_manifest_sha256: Some(train_manifest_sha256.to_owned()),
        ..ledger::RowExtras::default()
    }
}

/// One JSON line per optimizer step: the step's record and every objective channel's value at it.
pub fn loss_log_lines(result: &TrainResult) -> Result<Vec<String>, RunError> {
    let mut out = Vec::with_capacity(result.steps.len());
    for (i, r) in result.steps.iter().enumerate() {
        let mut line = serde_json::json!({
            "step": r.optimizer_step,
            "lr": r.lr,
            "loss_total": r.loss,
            "grad_norm": r.grad_norm,
            "clip_coefficient": r.clip_coefficient,
        });
        for (name, values) in &result.channel_log {
            let v = values.get(i).ok_or_else(|| {
                RunError::Failed(format!(
                    "channel {name} has {} values for {} steps",
                    values.len(),
                    result.steps.len()
                ))
            })?;
            line[format!("loss_{name}")] = serde_json::Value::from(*v);
        }
        out.push(line.to_string());
    }
    Ok(out)
}

/// One JSON line per planned step: its index, bucket width and sequence ids.
pub fn plan_lines(plans: &[Plan], epoch: u64) -> Vec<String> {
    plans
        .iter()
        .enumerate()
        .map(|(i, p)| {
            serde_json::json!({"epoch": epoch, "step": i, "width": p.width, "rows": p.rows})
                .to_string()
        })
        .collect()
}

/// `lines`, newline-terminated, to `path`.
pub fn write_lines(path: &Path, lines: &[String]) -> Result<(), RunError> {
    let mut text = lines.join("\n");
    text.push('\n');
    fs::write(path, text).map_err(|e| RunError::Failed(format!("{}: {e}", path.display())))
}

/// Where a run's train shard set comes from, as its command line names it.
#[derive(Debug, Clone)]
pub struct TrainDoor {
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
    /// `--purpose`: the one non-training purpose a reader may admit, or `None`.
    pub purpose: Option<String>,
    /// Where this run trains, as the door reads it; a trainer passes
    /// [`RunTarget::this_host`](crate::pool_rule::RunTarget::this_host).
    pub run_target: crate::pool_rule::RunTarget,
}

/// The train shard set opened through the door and every epoch's plan, drawn before a device
/// opens.
pub struct TrainPlans {
    pub reader: ShardReader,
    /// sha256 of the train manifest file's bytes, the file the door read.
    pub manifest_sha256: String,
    pub header: ShardHeader,
    /// Batches in epoch 0's plan (all of them, not only the ones trained).
    pub epoch_batches: usize,
    /// The widest bucket any trained batch of any epoch is padded to.
    pub width: u64,
    /// `plan.jsonl`'s lines: every trained batch of every epoch.
    pub planned: Vec<String>,
    /// The trained batches of each epoch: the first `steps` of its plan.
    pub epochs: Vec<Vec<Plan>>,
    /// `steps * epochs`.
    pub total_steps: u64,
}

/// Open `door`'s train shard set through the held-out door with no escape hatch, refuse any split
/// but `train`, and draw every epoch's plan (`reader.plan(batch_tokens, seed, e)` for `e` in
/// `0..epochs`), so a short epoch refuses before the device opens, not after the earlier epochs
/// have trained. Epoch `e`'s order is a function of (`seed`, `e`).
pub fn open_train_plans(
    door: &TrainDoor,
    batch_tokens: u64,
    seed: u64,
    steps: u64,
    epochs: u64,
) -> Result<TrainPlans, RunError> {
    let config = DataConfig::default();
    let mut opts = ShardOpen::new(
        config,
        door.data_root.clone(),
        door.qd_data.clone(),
        door.run_target.clone(),
    );
    opts.expect_rev = door.expect_rev.clone();
    opts.admit_purpose = door.purpose.clone();
    opts.files = Arc::new(OsFiles);
    let (reader, manifest_sha256) = read_with_manifest_sha256(&door.manifest, || {
        ShardReader::open(&door.shards, &door.manifest, &opts)
            .map_err(|e| RunError::Refused(format!("the shard door: {e}")))
    })?;
    let header = reader.header().clone();
    if header.split != "train" {
        return refused(format!(
            "{} is the {:?} split; training reads only train",
            door.shards.display(),
            header.split
        ));
    }
    let n = usize::try_from(steps).map_err(|e| RunError::Refused(format!("--steps: {e}")))?;
    let mut epoch_batches = 0usize;
    let mut width = 0u64;
    let mut planned: Vec<String> = Vec::new();
    let mut trained: Vec<Vec<Plan>> = Vec::new();
    for epoch in 0..epochs {
        let mut plans = reader
            .plan(batch_tokens, seed, epoch)
            .map_err(failed("the epoch plan"))?;
        if plans.len() < n {
            return refused(format!(
                "epoch {epoch} has {} batches at batch_tokens {}; {} steps of one batch each do \
                 not fit",
                plans.len(),
                batch_tokens,
                steps
            ));
        }
        if epoch == 0 {
            epoch_batches = plans.len();
        }
        plans.truncate(n);
        planned.extend(plan_lines(&plans, epoch));
        width = plans
            .iter()
            .map(|p| p.width as u64)
            .max()
            .unwrap_or(0)
            .max(width);
        trained.push(plans);
    }
    let total_steps = steps
        .checked_mul(epochs)
        .ok_or_else(|| RunError::Refused(format!("--steps x --epochs {epochs} overflows")))?;
    Ok(TrainPlans {
        reader,
        manifest_sha256,
        header,
        epoch_batches,
        width,
        planned,
        epochs: trained,
        total_steps,
    })
}
