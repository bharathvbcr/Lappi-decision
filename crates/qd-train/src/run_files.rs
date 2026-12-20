//! What a Rust trainer run does around its provider, shared by every device's trainer
//! (`qd-train-metal`, `qd-train-cuda`): the run's error type, the output directory, the train
//! shard set through the held-out door with every epoch's plan drawn before a device opens, the
//! train manifest's digest, the shard-coverage metric, and the per-step files a run writes.
//!
//! Moved here unchanged from `qd-train-metal`'s `run` module (Lappi v2 lane G, 2026-12-04) so
//! the CUDA trainer does not carry a second copy of the door; `qd_train_metal::run` re-exports
//! every name, so its callers and tests are unchanged.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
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

/// Environment variables checked when locating preflight binaries without explicit paths.
pub const TRAIN_DATA_BIN_ENV: &str = "QD_TRAIN_DATA_BIN";
pub const PREFLIGHT_BIN_ENV: &str = "QD_PREFLIGHT_BIN";
pub const PREREG_BIND_BIN_ENV: &str = "QD_PREREG_BIND_BIN";

/// Inputs to the shared Rust training preflight gate (`qd-train-data`, `qd-preflight`, and
/// optionally `qd-prereg-bind`), run before opening training shards or initializing any device.
#[derive(Debug, Clone)]
pub struct PreflightGate {
    pub train_shards: PathBuf,
    pub manifest: Option<PathBuf>,
    pub examples: Option<PathBuf>,
    pub run_target: Option<String>,
    pub benchmark_targets: Vec<String>,
    pub repo_root: PathBuf,
    pub prereg: Option<PathBuf>,
    pub shard_dir: Option<PathBuf>,
    pub require_prereg: bool,
    pub require_all_preflight: bool,
    /// `qd-preflight --hardware-target` (`cuda`, `mac` or `cpu`). `None` passes no flag, which
    /// is `qd-preflight`'s CUDA gate; `qd-preflight` itself refuses a value it does not know.
    pub hardware_target: Option<String>,
    /// `qd-preflight --artifacts`, resolved against `repo_root` (`--root`). Under
    /// `--require-all` an absent manifest is NOT_RUN on every hardware target.
    pub artifacts: Option<PathBuf>,
    /// `qd-preflight --model-config`: the checkpoint `config.json` or snapshot directory the
    /// dense-only check reads. Absent is NOT_RUN under `--require-all`.
    pub model_config: Option<PathBuf>,
    pub train_data_bin: Option<PathBuf>,
    pub preflight_bin: Option<PathBuf>,
    pub prereg_bind_bin: Option<PathBuf>,
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find_on_path(name: &str) -> Option<PathBuf> {
    let paths = env::var_os("PATH")?;
    for dir in env::split_paths(&paths) {
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn resolve_preflight_binary(
    name: &str,
    explicit: Option<&Path>,
    env_var: &str,
    repo_root: &Path,
) -> Result<PathBuf, RunError> {
    if let Some(path) = explicit {
        if !is_executable_file(path) {
            return refused(format!(
                "NOT_RUN: {name} binary is not executable: {}",
                path.display()
            ));
        }
        return Ok(path.to_path_buf());
    }
    if let Some(raw) = env::var_os(env_var).filter(|v| !v.is_empty()) {
        let path = PathBuf::from(raw);
        if !is_executable_file(&path) {
            return refused(format!(
                "NOT_RUN: {env_var}={} is not an executable file for {name}",
                path.display()
            ));
        }
        return Ok(path);
    }
    for rel in [
        Path::new("target").join("release").join(name),
        Path::new("target").join("debug").join(name),
    ] {
        let candidate = repo_root.join(rel);
        if is_executable_file(&candidate) {
            return Ok(candidate);
        }
    }
    if let Some(found) = find_on_path(name) {
        return Ok(found);
    }
    refused(format!(
        "NOT_RUN: {name} binary not found (checked explicit override, ${env_var}, \
         {}/target/{{release,debug}}/{name}, and PATH)",
        repo_root.display()
    ))
}

fn run_preflight_cmd(
    name: &str,
    cmd: &mut Command,
    require_result_pass: bool,
    not_run_codes: &[i32],
) -> Result<(), RunError> {
    let output = cmd
        .output()
        .map_err(|e| RunError::Refused(format!("NOT_RUN: {name} could not be launched: {e}")))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let last = stdout
        .lines()
        .map(str::trim)
        .rfind(|l| !l.is_empty())
        .unwrap_or("");
    let code = output.status.code().unwrap_or(-1);
    if output.status.success() && (!require_result_pass || last == "RESULT: PASS") {
        return Ok(());
    }
    let verdict = if not_run_codes.contains(&code) {
        "NOT_RUN"
    } else if code == 1 {
        "FAILED"
    } else if code == 2 {
        "usage error"
    } else {
        "unexpected exit"
    };
    let mut msg = format!("{verdict}: {name} exit {code}");
    if require_result_pass {
        msg.push_str(&format!(", last line {last:?} (RESULT: PASS is required)"));
    }
    let combined = [stdout.trim(), stderr.trim()]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    if !combined.is_empty() {
        msg.push('\n');
        msg.push_str(&combined);
    }
    Err(RunError::Refused(msg))
}

/// Run the shared training preflight gate (`qd-train-data`, `qd-preflight`, and optional
/// `qd-prereg-bind`) before reading training data or opening a device.
///
/// Fails closed on any missing binary, missing/malformed benchmark target, `FAILED` verdict,
/// `NOT_RUN` verdict, or missing `RESULT: PASS` line.
pub fn run_training_preflight(gate: &PreflightGate) -> Result<(), RunError> {
    if gate.benchmark_targets.is_empty() {
        return refused(
            "NOT_RUN: benchmark_targets is empty; qd-train-data requires at least one \
             --target NAME=FILE benchmark set",
        );
    }
    for item in &gate.benchmark_targets {
        match item.split_once('=') {
            Some((name, path)) if !name.trim().is_empty() && !path.trim().is_empty() => {}
            _ => {
                return refused(format!(
                    "NOT_RUN: malformed benchmark target {item:?}; expected NAME=FILE"
                ));
            }
        }
    }

    let td_bin = resolve_preflight_binary(
        "qd-train-data",
        gate.train_data_bin.as_deref(),
        TRAIN_DATA_BIN_ENV,
        &gate.repo_root,
    )?;
    let mut td_cmd = Command::new(&td_bin);
    td_cmd.arg("--train").arg(&gate.train_shards);
    if let Some(examples) = &gate.examples {
        td_cmd.arg("--examples").arg(examples);
    }
    if let Some(manifest) = &gate.manifest {
        td_cmd.arg("--manifest").arg(manifest);
    }
    if let Some(run_target) = &gate.run_target {
        td_cmd.arg("--run-target").arg(run_target);
    }
    for target in &gate.benchmark_targets {
        td_cmd.arg("--target").arg(target);
    }
    run_preflight_cmd("qd-train-data", &mut td_cmd, true, &[3])?;

    let pf_bin = resolve_preflight_binary(
        "qd-preflight",
        gate.preflight_bin.as_deref(),
        PREFLIGHT_BIN_ENV,
        &gate.repo_root,
    )?;
    let mut pf_cmd = Command::new(&pf_bin);
    if gate.require_all_preflight {
        pf_cmd.arg("--require-all");
    }
    if let Some(target) = &gate.hardware_target {
        pf_cmd.arg("--hardware-target").arg(target);
    }
    if let Some(artifacts) = &gate.artifacts {
        pf_cmd
            .arg("--artifacts")
            .arg(artifacts)
            .arg("--root")
            .arg(&gate.repo_root);
    }
    if let Some(model_config) = &gate.model_config {
        pf_cmd.arg("--model-config").arg(model_config);
    }
    run_preflight_cmd("qd-preflight", &mut pf_cmd, false, &[2, 3])?;

    if gate.require_prereg && gate.prereg.is_none() {
        return refused(
            "NOT_RUN: prereg path is required for qd-prereg-bind; refusing to train unbound",
        );
    }
    if let Some(prereg) = &gate.prereg {
        let pb_bin = resolve_preflight_binary(
            "qd-prereg-bind",
            gate.prereg_bind_bin.as_deref(),
            PREREG_BIND_BIN_ENV,
            &gate.repo_root,
        )?;
        let shard_dir = gate.shard_dir.as_deref().unwrap_or(&gate.train_shards);
        let mut pb_cmd = Command::new(&pb_bin);
        pb_cmd
            .arg("--prereg")
            .arg(prereg)
            .arg("--shard-dir")
            .arg(shard_dir)
            .arg("--repo")
            .arg(&gate.repo_root);
        run_preflight_cmd("qd-prereg-bind", &mut pb_cmd, true, &[3])?;
    }
    Ok(())
}

#[cfg(test)]
mod preflight_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn write_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
        let mut perms = fs::metadata(&p).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&p, perms).unwrap();
        p
    }

    fn base_gate(dir: &Path) -> PreflightGate {
        let td = write_script(dir, "qd-train-data", "echo 'RESULT: PASS'\nexit 0");
        let pf = write_script(dir, "qd-preflight", "echo 'preflight ok'\nexit 0");
        let pb = write_script(dir, "qd-prereg-bind", "echo 'RESULT: PASS'\nexit 0");
        PreflightGate {
            train_shards: dir.join("shards"),
            manifest: Some(dir.join("train.json")),
            examples: None,
            run_target: Some("mac".to_owned()),
            benchmark_targets: vec!["val=/tmp/val.jsonl".to_owned()],
            repo_root: dir.to_path_buf(),
            prereg: Some(dir.join("prereg.json")),
            shard_dir: None,
            require_prereg: false,
            require_all_preflight: true,
            hardware_target: None,
            artifacts: None,
            model_config: None,
            train_data_bin: Some(td),
            preflight_bin: Some(pf),
            prereg_bind_bin: Some(pb),
        }
    }

    #[test]
    fn preflight_passes_when_all_gates_pass() {
        let dir = env::temp_dir().join(format!("qd-pf-pass-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let gate = base_gate(&dir);
        assert!(run_training_preflight(&gate).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn preflight_refuses_empty_benchmark_targets() {
        let dir = env::temp_dir().join(format!("qd-pf-notarget-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut gate = base_gate(&dir);
        gate.benchmark_targets.clear();
        let err = run_training_preflight(&gate).unwrap_err();
        assert!(matches!(err, RunError::Refused(m) if m.contains("NOT_RUN")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn preflight_refuses_train_data_failed_and_not_run() {
        let dir = env::temp_dir().join(format!("qd-pf-td-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut gate = base_gate(&dir);
        gate.train_data_bin = Some(write_script(
            &dir,
            "td-fail",
            "echo 'RESULT: FAILED'\nexit 1",
        ));
        let err = run_training_preflight(&gate).unwrap_err();
        assert!(matches!(err, RunError::Refused(m) if m.contains("FAILED")));

        gate.train_data_bin = Some(write_script(
            &dir,
            "td-notrun",
            "echo 'RESULT: NOT_RUN'\nexit 3",
        ));
        let err = run_training_preflight(&gate).unwrap_err();
        assert!(matches!(err, RunError::Refused(m) if m.contains("NOT_RUN")));

        gate.train_data_bin = Some(write_script(&dir, "td-nomarker", "echo 'ok'\nexit 0"));
        let err = run_training_preflight(&gate).unwrap_err();
        assert!(matches!(err, RunError::Refused(m) if m.contains("RESULT: PASS")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn preflight_refuses_missing_binary_and_preflight_not_run() {
        let dir = env::temp_dir().join(format!("qd-pf-miss-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut gate = base_gate(&dir);
        gate.train_data_bin = Some(dir.join("nonexistent-bin"));
        let err = run_training_preflight(&gate).unwrap_err();
        assert!(matches!(err, RunError::Refused(m) if m.contains("NOT_RUN")));

        let mut gate2 = base_gate(&dir);
        gate2.preflight_bin = Some(write_script(&dir, "pf-notrun", "exit 2"));
        let err = run_training_preflight(&gate2).unwrap_err();
        assert!(matches!(err, RunError::Refused(m) if m.contains("NOT_RUN")));

        let mut gate3 = base_gate(&dir);
        gate3.prereg_bind_bin = Some(write_script(
            &dir,
            "pb-fail",
            "echo 'RESULT: FAILED'\nexit 1",
        ));
        let err = run_training_preflight(&gate3).unwrap_err();
        assert!(matches!(err, RunError::Refused(m) if m.contains("FAILED")));

        let mut gate4 = base_gate(&dir);
        gate4.require_prereg = true;
        gate4.prereg = None;
        let err = run_training_preflight(&gate4).unwrap_err();
        assert!(matches!(err, RunError::Refused(m) if m.contains("NOT_RUN")));
        let _ = fs::remove_dir_all(&dir);
    }

    /// A `qd-preflight` that writes the argv it was handed, one argument per line, and passes.
    fn recording_preflight(dir: &Path) -> (PathBuf, PathBuf) {
        let argv = dir.join("qd-preflight.argv");
        let bin = write_script(
            dir,
            "pf-record",
            &format!(
                "for a in \"$@\"; do printf '%s\\n' \"$a\"; done > '{}'\nexit 0",
                argv.display()
            ),
        );
        (bin, argv)
    }

    #[test]
    fn preflight_hands_qd_preflight_only_require_all_when_no_target_is_named() {
        let dir = env::temp_dir().join(format!("qd-pf-argv-none-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut gate = base_gate(&dir);
        let (bin, argv) = recording_preflight(&dir);
        gate.preflight_bin = Some(bin);
        run_training_preflight(&gate).unwrap();
        assert_eq!(fs::read_to_string(&argv).unwrap(), "--require-all\n");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn preflight_hands_qd_preflight_the_hardware_target_artifacts_and_model_config() {
        let dir = env::temp_dir().join(format!("qd-pf-argv-mac-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut gate = base_gate(&dir);
        let (bin, argv) = recording_preflight(&dir);
        gate.preflight_bin = Some(bin);
        gate.hardware_target = Some("mac".to_owned());
        gate.artifacts = Some(dir.join("artifacts.json"));
        gate.model_config = Some(dir.join("snapshot"));
        run_training_preflight(&gate).unwrap();
        let expected = format!(
            "--require-all\n--hardware-target\nmac\n--artifacts\n{}\n--root\n{}\n\
             --model-config\n{}\n",
            dir.join("artifacts.json").display(),
            dir.display(),
            dir.join("snapshot").display()
        );
        assert_eq!(fs::read_to_string(&argv).unwrap(), expected);
        let _ = fs::remove_dir_all(&dir);
    }
}
