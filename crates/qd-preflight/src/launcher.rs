//! Unified preflight launcher (`qd-train-launch`) and portable CI gate runner.
//!
//! Runs `policy`, `qd-preflight`, `qd-train-data`, and byte-level `qd-prereg-bind` in one
//! fail-closed sequence, preserves native tri-state exit codes (`0` PASS, `1` FAILED, `3`
//! NOT_RUN), emits a digest-bound `PreflightAttestation`, and spawns the target trainer.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

use crate::artifacts::{check_artifacts, sha256_file};
use crate::attestation::{ATTESTATION_ENV, PreflightAttestation, VALID_TRAINERS};
use crate::cuda;
use crate::pin;
use crate::pool_policy::RunTarget;
use crate::prereg_bind::{
    BindInputs, ShardVerifyError, bind, compute_dir_payload_sha256, verify_shard_dir_bytes,
};
use crate::train_data::{DEFAULT_N, DEFAULT_THRESHOLD, FORBIDDEN_FAMILIES, Inputs, check};
use crate::tristate::{TriState, aggregate};

/// Bypass flags blocked in the launcher's default profile so unverified snapshots and unpinned
/// builds cannot receive a passing attestation.
pub const BLOCKED_DEFAULT_FLAGS: &[&str] = &[
    "--allow-not-run-snapshot",
    "--unpinned-ojas",
    "--allow-stale-code",
    "--allow-rev-mismatch",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareTarget {
    Cuda,
    Mac,
    Cpu,
}

impl HardwareTarget {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "cuda" => Ok(Self::Cuda),
            "mac" => Ok(Self::Mac),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "unknown --hardware-target {other:?} (expected cuda, mac, or cpu)"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrainLaunchConfig {
    pub trainer: String,
    pub repo: PathBuf,
    pub manifest: PathBuf,
    pub shard_dir: PathBuf,
    pub prereg: PathBuf,
    pub model_config: Option<PathBuf>,
    pub target_manifest: Option<PathBuf>,
    pub target_dir: Option<PathBuf>,
    pub targets: Vec<(String, PathBuf)>,
    pub examples: Option<PathBuf>,
    pub run_target: Option<RunTarget>,
    pub profile: Option<String>,
    pub policy_path: Option<PathBuf>,
    pub artifacts: Option<PathBuf>,
    pub min_devices: usize,
    pub min_memory_gib: Option<f64>,
    pub hardware_target: HardwareTarget,
    pub attestation_out: PathBuf,
    pub trainer_bin: Option<PathBuf>,
    pub trainer_args: Vec<String>,
    pub dry_run: bool,
    pub ojas_dir: Option<PathBuf>,
    pub pin_lock: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LaunchOutcome {
    pub trainer: String,
    pub gates: BTreeMap<String, TriState>,
    pub overall: TriState,
    pub exit_code: u8,
    pub attestation_path: Option<String>,
    pub attestation_sha256: Option<String>,
}

pub fn tristate_exit_code(t: &TriState) -> u8 {
    match t {
        TriState::Ran { passed: true, .. } => 0,
        TriState::Ran { passed: false, .. } => 1,
        TriState::NotRun { .. } => 3,
    }
}

fn find_blocked_flag(args: &[String]) -> Option<String> {
    for arg in args {
        for &blocked in BLOCKED_DEFAULT_FLAGS {
            if arg == blocked || arg.starts_with(&format!("{blocked}=")) {
                return Some(arg.clone());
            }
        }
    }
    None
}

/// Gate 1 (`policy`): validate trainer name, block bypass flags, and verify ojas pin for Metal.
pub fn evaluate_policy(cfg: &TrainLaunchConfig) -> TriState {
    if !VALID_TRAINERS.contains(&cfg.trainer.as_str()) {
        return TriState::fail(format!(
            "unknown trainer {:?}; expected one of {:?}",
            cfg.trainer, VALID_TRAINERS
        ));
    }
    if let Some(flag) = find_blocked_flag(&cfg.trainer_args) {
        return TriState::fail(format!(
            "bypass flag {flag:?} is blocked in the default launcher profile; unverified \
             snapshots and unpinned builds cannot receive a passing attestation"
        ));
    }
    if cfg.trainer == "qd-train-metal" {
        let lock = cfg
            .pin_lock
            .clone()
            .unwrap_or_else(|| cfg.repo.join("upstream.lock.json"));
        let ojas = cfg
            .ojas_dir
            .clone()
            .unwrap_or_else(|| cfg.repo.join("../ojas"));
        match pin::check_ojas_at_door(&lock, &ojas, false) {
            Ok(_) => {}
            Err(why) => {
                if why.contains("unreadable")
                    || why.contains("not a git")
                    || why.contains("No such")
                {
                    return TriState::not_run(format!("ojas pin check could not run: {why}"));
                }
                return TriState::fail(format!("ojas pin check failed: {why}"));
            }
        }
    }
    TriState::pass(format!(
        "trainer {:?} admitted under default strict profile (no bypass flags)",
        cfg.trainer
    ))
}

fn check_cuda_device_count(probe: Option<&cuda::CudaProbe>, want: usize) -> TriState {
    match probe {
        None => TriState::not_run(format!(
            "no CUDA probe succeeded, so device count could not be compared against {want}"
        )),
        Some(p) if p.devices.len() < want => TriState::fail(format!(
            "this job requires {want} device(s); the driver reports {}",
            p.devices.len()
        )),
        Some(p) => TriState::pass(format!(
            "{} device(s) available, {want} required",
            p.devices.len()
        )),
    }
}

fn check_cuda_device_memory(probe: Option<&cuda::CudaProbe>, want: Option<f64>) -> TriState {
    let Some(want) = want else {
        return TriState::not_run(
            "no --min-memory-gib was given, so no device's memory was compared",
        );
    };
    if !want.is_finite() || want <= 0.0 {
        return TriState::fail(format!(
            "--min-memory-gib must be a positive, finite number of GiB; got {want}"
        ));
    }
    match probe {
        None => TriState::not_run(format!(
            "no CUDA probe succeeded, so device memory could not be compared against {want:.1} GiB"
        )),
        Some(p) if p.devices.is_empty() => TriState::fail(format!(
            "the driver reports zero devices, so nothing can hold {want:.1} GiB"
        )),
        Some(p) => {
            let short: Vec<String> = p
                .devices
                .iter()
                .filter(|d| d.total_mem_gib < want)
                .map(|d| {
                    format!(
                        "device {} ({}) has {:.1} GiB",
                        d.index, d.name, d.total_mem_gib
                    )
                })
                .collect();
            if short.is_empty() {
                TriState::pass(format!(
                    "all {} CUDA device(s) hold at least {want:.1} GiB",
                    p.devices.len()
                ))
            } else {
                TriState::fail(format!(
                    "{} of {} device(s) below {want:.1} GiB: {}",
                    short.len(),
                    p.devices.len(),
                    short.join("; ")
                ))
            }
        }
    }
}

/// Gate 2 (`preflight`): run `qd-preflight` hardware and artifact verification.
pub fn evaluate_hw_preflight(cfg: &TrainLaunchConfig) -> TriState {
    let artifact_state = check_artifacts(cfg.artifacts.as_deref(), &cfg.repo);
    match cfg.hardware_target {
        HardwareTarget::Cuda => {
            let (cuda_state, probe) = cuda::check_cuda();
            let device_state = check_cuda_device_count(probe.as_ref(), cfg.min_devices);
            let memory_state = check_cuda_device_memory(probe.as_ref(), cfg.min_memory_gib);
            let parts = [
                ("cuda_driver", cuda_state),
                ("device_count", device_state),
                ("device_memory", memory_state),
                ("artifacts", artifact_state),
            ];
            aggregate("qd-preflight", &parts)
        }
        HardwareTarget::Mac | HardwareTarget::Cpu => {
            let parts = [("artifacts", artifact_state)];
            aggregate("qd-preflight", &parts)
        }
    }
}

fn git_head(repo: &Path) -> Result<String, String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-parse", "HEAD"])
        .output()
        .map_err(|e| format!("git rev-parse HEAD: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git rev-parse HEAD failed with status {}",
            out.status
        ));
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if sha.is_empty() {
        return Err("git rev-parse HEAD returned empty output".to_owned());
    }
    Ok(sha)
}

/// Execute all preflight gates in fail-closed order and emit a signed attestation only on PASS.
pub fn run_preflight_and_attest(cfg: &TrainLaunchConfig) -> LaunchOutcome {
    let policy_state = evaluate_policy(cfg);
    let preflight_state = evaluate_hw_preflight(cfg);

    let td_inputs = Inputs {
        train: cfg.shard_dir.clone(),
        examples: cfg.examples.clone(),
        manifest: Some(cfg.manifest.clone()),
        target_manifest: cfg.target_manifest.clone(),
        target_dir: cfg.target_dir.clone(),
        targets: cfg.targets.clone(),
        forbid_families: FORBIDDEN_FAMILIES.iter().map(|s| (*s).to_owned()).collect(),
        n: DEFAULT_N,
        threshold: DEFAULT_THRESHOLD,
        threads: std::thread::available_parallelism().map_or(1, |p| p.get().min(16)),
        run_target: cfg.run_target.clone(),
        profile: cfg.profile.clone(),
        policy_path: cfg.policy_path.clone(),
    };
    let train_data_verdict = check(&td_inputs);
    let train_data_state = train_data_verdict.overall.clone();

    let prereg_path = if cfg.prereg.is_absolute() {
        cfg.prereg.clone()
    } else {
        cfg.repo.join(&cfg.prereg)
    };
    let (_prereg_checks, prereg_state) = bind(&BindInputs {
        prereg: prereg_path,
        repo: cfg.repo.clone(),
        shard_dir: cfg.shard_dir.clone(),
        head: None,
        model_config: cfg.model_config.clone(),
    });

    let mut gates = BTreeMap::new();
    gates.insert("policy".to_owned(), policy_state.clone());
    gates.insert("preflight".to_owned(), preflight_state.clone());
    gates.insert("train_data".to_owned(), train_data_state.clone());
    gates.insert("prereg_bind".to_owned(), prereg_state.clone());

    let parts = [
        ("policy", policy_state),
        ("preflight", preflight_state),
        ("train_data", train_data_state),
        ("prereg_bind", prereg_state),
    ];
    let overall = aggregate("qd-train-launch", &parts);
    let exit_code = tristate_exit_code(&overall);

    if !overall.is_pass() {
        return LaunchOutcome {
            trainer: cfg.trainer.clone(),
            gates,
            overall,
            exit_code,
            attestation_path: None,
            attestation_sha256: None,
        };
    }

    let manifest_sha = match sha256_file(&cfg.manifest) {
        Ok(s) => s,
        Err(e) => {
            let overall = TriState::not_run(format!("cannot hash manifest: {e}"));
            return LaunchOutcome {
                trainer: cfg.trainer.clone(),
                gates,
                exit_code: tristate_exit_code(&overall),
                overall,
                attestation_path: None,
                attestation_sha256: None,
            };
        }
    };
    let canon_shard = match fs::canonicalize(&cfg.shard_dir) {
        Ok(p) => p,
        Err(e) => {
            let overall = TriState::not_run(format!("cannot canonicalize shard dir: {e}"));
            return LaunchOutcome {
                trainer: cfg.trainer.clone(),
                gates,
                exit_code: tristate_exit_code(&overall),
                overall,
                attestation_path: None,
                attestation_sha256: None,
            };
        }
    };
    let (shard_hash, shard_payload_sha) = if canon_shard.join("header.json").is_file() {
        match verify_shard_dir_bytes(&canon_shard) {
            Ok(v) => (v.shard_hash, v.shard_payload_sha256),
            Err(ShardVerifyError::NotRun(r)) => {
                let overall = TriState::not_run(r);
                return LaunchOutcome {
                    trainer: cfg.trainer.clone(),
                    gates,
                    exit_code: tristate_exit_code(&overall),
                    overall,
                    attestation_path: None,
                    attestation_sha256: None,
                };
            }
            Err(ShardVerifyError::Failed(d)) => {
                let overall = TriState::fail(d);
                return LaunchOutcome {
                    trainer: cfg.trainer.clone(),
                    gates,
                    exit_code: tristate_exit_code(&overall),
                    overall,
                    attestation_path: None,
                    attestation_sha256: None,
                };
            }
        }
    } else {
        match compute_dir_payload_sha256(&canon_shard) {
            Ok(p) => (p.clone(), p),
            Err(e) => {
                let overall = TriState::not_run(e);
                return LaunchOutcome {
                    trainer: cfg.trainer.clone(),
                    gates,
                    exit_code: tristate_exit_code(&overall),
                    overall,
                    attestation_path: None,
                    attestation_sha256: None,
                };
            }
        }
    };
    let head = match git_head(&cfg.repo) {
        Ok(h) => h,
        Err(e) => {
            let overall = TriState::not_run(format!("cannot resolve git HEAD: {e}"));
            return LaunchOutcome {
                trainer: cfg.trainer.clone(),
                gates,
                exit_code: tristate_exit_code(&overall),
                overall,
                attestation_path: None,
                attestation_sha256: None,
            };
        }
    };

    let att = match PreflightAttestation::build(
        cfg.trainer.clone(),
        manifest_sha,
        shard_hash,
        shard_payload_sha,
        canon_shard.to_string_lossy().into_owned(),
        head,
        gates.clone(),
        overall.clone(),
    ) {
        Ok(a) => a,
        Err(e) => {
            let overall = TriState::fail(format!("failed to build attestation: {e}"));
            return LaunchOutcome {
                trainer: cfg.trainer.clone(),
                gates,
                exit_code: tristate_exit_code(&overall),
                overall,
                attestation_path: None,
                attestation_sha256: None,
            };
        }
    };

    if let Err(e) = att.write_to(&cfg.attestation_out) {
        let overall = TriState::fail(format!("failed to write attestation: {e}"));
        return LaunchOutcome {
            trainer: cfg.trainer.clone(),
            gates,
            exit_code: tristate_exit_code(&overall),
            overall,
            attestation_path: None,
            attestation_sha256: None,
        };
    }

    LaunchOutcome {
        trainer: cfg.trainer.clone(),
        gates,
        overall,
        exit_code: 0,
        attestation_path: Some(cfg.attestation_out.to_string_lossy().into_owned()),
        attestation_sha256: Some(att.attestation_sha256),
    }
}

fn default_python(repo: &Path) -> PathBuf {
    let venv_py = repo.join(".venv/bin/python");
    if venv_py.is_file() {
        venv_py
    } else {
        PathBuf::from("python3")
    }
}

/// Spawn the target trainer with `--preflight-attestation` and `QD_PREFLIGHT_ATTESTATION`.
pub fn spawn_trainer(cfg: &TrainLaunchConfig, attestation_path: &Path) -> Result<i32, String> {
    let mut cmd = match cfg.trainer.as_str() {
        "real_ft_run" | "lora_reference_run" | "job_lora_run" | "rung0_real_run" => {
            let py = cfg
                .trainer_bin
                .clone()
                .unwrap_or_else(|| default_python(&cfg.repo));
            let script = cfg.repo.join("tools").join(format!("{}.py", cfg.trainer));
            let mut c = Command::new(py);
            c.arg(script);
            c
        }
        "qd-train-metal" => {
            if let Some(bin) = &cfg.trainer_bin {
                Command::new(bin)
            } else {
                let mut c = Command::new("cargo");
                c.args([
                    "run",
                    "--quiet",
                    "--manifest-path",
                    &cfg.repo.join("Cargo.toml").to_string_lossy(),
                    "-p",
                    "qd-train-metal",
                    "--bin",
                    "qd-train-metal",
                    "--",
                ]);
                c
            }
        }
        other => return Err(format!("unsupported trainer {other:?}")),
    };
    cmd.args(&cfg.trainer_args);
    cmd.arg("--preflight-attestation");
    cmd.arg(attestation_path);
    cmd.env(ATTESTATION_ENV, attestation_path);
    let status = cmd
        .status()
        .map_err(|e| format!("failed to spawn trainer {:?}: {e}", cfg.trainer))?;
    Ok(status.code().unwrap_or(1))
}

// --- CI profile ---------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CiConfig {
    pub repo: PathBuf,
    pub gates: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CiReport {
    pub profile: String,
    pub gates: BTreeMap<String, TriState>,
    pub overall: TriState,
    pub exit_code: u8,
}

pub const DEFAULT_CI_GATES: &[&str] = &["fmt", "clippy", "rust-test", "python-lint", "python-test"];

fn tool_exists(bin: &str) -> bool {
    if Path::new(bin).is_file() {
        return true;
    }
    Command::new("sh")
        .args(["-c", &format!("command -v {bin} >/dev/null 2>&1")])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn run_cmd(program: &str, args: &[&str], cwd: &Path) -> TriState {
    match Command::new(program).args(args).current_dir(cwd).output() {
        Ok(out) if out.status.success() => TriState::pass(format!("{program} passed")),
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            let tail = if !stderr.trim().is_empty() {
                stderr.trim().to_owned()
            } else {
                stdout.trim().to_owned()
            };
            let snippet: String = tail
                .chars()
                .rev()
                .take(600)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            TriState::fail(format!(
                "{program} exited {}: {snippet}",
                out.status.code().unwrap_or(1)
            ))
        }
        Err(e) => TriState::not_run(format!("could not execute {program}: {e}")),
    }
}

fn run_ci_gate(name: &str, repo: &Path) -> TriState {
    let manifest = repo.join("Cargo.toml");
    let manifest_str = manifest.to_string_lossy().into_owned();
    let venv_ruff = repo.join(".venv/bin/ruff");
    let venv_py = repo.join(".venv/bin/python");
    match name {
        "fmt" => {
            if !tool_exists("cargo") {
                return TriState::not_run("cargo is not on PATH");
            }
            let members = ["qd-preflight", "qd-train-metal"];
            for m in members {
                let s = run_cmd(
                    "cargo",
                    &["fmt", "--manifest-path", &manifest_str, "--check", "-p", m],
                    repo,
                );
                if !s.is_pass() {
                    return s;
                }
            }
            TriState::pass("cargo fmt --check passed for launcher & metal trainer crates")
        }
        "clippy" => {
            if !tool_exists("cargo") {
                return TriState::not_run("cargo is not on PATH");
            }
            run_cmd(
                "cargo",
                &[
                    "clippy",
                    "--no-deps",
                    "--manifest-path",
                    &manifest_str,
                    "-p",
                    "qd-preflight",
                    "-p",
                    "qd-train-metal",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
                repo,
            )
        }
        "rust-test" => {
            if !tool_exists("cargo") {
                return TriState::not_run("cargo is not on PATH");
            }
            run_cmd(
                "cargo",
                &[
                    "test",
                    "--manifest-path",
                    &manifest_str,
                    "-p",
                    "qd-preflight",
                    "-p",
                    "qd-train-metal",
                ],
                repo,
            )
        }
        "python-lint" => {
            if !venv_ruff.is_file() {
                return TriState::not_run(format!("ruff not installed at {}", venv_ruff.display()));
            }
            let ruff_str = venv_ruff.to_string_lossy().into_owned();
            let pyproj = repo.join("pyproject.toml").to_string_lossy().into_owned();
            run_cmd(
                &ruff_str,
                &[
                    "check",
                    "--config",
                    &pyproj,
                    "python/qd_train/attestation.py",
                    "python/tests/test_preflight_launcher.py",
                    "python/tests/test_preflight_targets.py",
                    "python/tests/test_fmt_gate.py",
                    "tools/job_lora_run.py",
                    "tools/rung0_real_run.py",
                    "tools/lora_reference_run.py",
                ],
                repo,
            )
        }
        "python-test" => {
            if !venv_py.is_file() {
                return TriState::not_run(format!(
                    "project python venv missing at {}",
                    venv_py.display()
                ));
            }
            let py_str = venv_py.to_string_lossy().into_owned();
            run_cmd(
                &py_str,
                &[
                    "-m",
                    "pytest",
                    "python/tests/test_preflight_launcher.py",
                    "python/tests/test_preflight_targets.py",
                    "python/tests/test_fmt_gate.py",
                    "python/tests/test_job_lora_run.py",
                    "python/tests/test_rung0_real_run.py",
                    "python/tests/test_lora_reference_driver.py",
                    "-q",
                ],
                repo,
            )
        }
        other => TriState::fail(format!("unknown CI gate {other:?}")),
    }
}

pub fn run_ci_profile(cfg: &CiConfig) -> CiReport {
    let selected: Vec<String> = if cfg.gates.is_empty() {
        DEFAULT_CI_GATES.iter().map(|s| (*s).to_owned()).collect()
    } else {
        cfg.gates.clone()
    };
    let mut results = BTreeMap::new();
    let mut parts = Vec::with_capacity(selected.len());
    for g in &selected {
        let state = run_ci_gate(g, &cfg.repo);
        results.insert(g.clone(), state.clone());
        parts.push((g.as_str(), state));
    }
    let overall = aggregate("qd-train-launch-ci", &parts);
    let exit_code = tristate_exit_code(&overall);
    CiReport {
        profile: "ci".to_owned(),
        gates: results,
        overall,
        exit_code,
    }
}
