//! `qd-gate-run`: native Rust gate orchestrator with named profiles (`ci` and `local`),
//! exact tri-state exit codes (`0` PASS, `1` FAILED, `3` NotRun), and structured JSON summary.
//!
//! GNU Make collapses every non-zero recipe exit status (`1` FAILED and `3` NotRun) to `2`.
//! Running gates through `qd-gate-run` preserves the exact tri-state exit code natively and
//! separates portable CI gates (`--profile ci`) from host-dependent local gates
//! (`--profile local`: `pin` requiring sibling `../ojas`, `check-specs` requiring `devcouncil`,
//! and `torch-pytest` requiring an ML environment).

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde::Serialize;

/// Native tri-state exit codes matching `docs/ledger-schema.md` and `Makefile`.
pub const EXIT_PASS: u8 = 0;
pub const EXIT_FAILED: u8 = 1;
pub const EXIT_USAGE: u8 = 2;
pub const EXIT_NOT_RUN: u8 = 3;
/// `qd_train.ledger verify-all`'s status when nothing is broken or unrun but a pinned legacy
/// ledger is present (`LEGACY` in the Makefile): not a pass, not a failure.
const LEDGER_EXIT_LEGACY_UNCHAINED: i32 = 4;

/// Portable crates that have zero sibling (`ojas`/`tessl`) compile-time dependencies.
pub const PORTABLE_CRATES: &[&str] = &[
    "qd-lang",
    "qd-runtime",
    "qd-prep",
    "qd-mutate",
    "qd-preflight",
];

/// Portable crates whose full test suites are self-contained on Linux CI (no sibling
/// checkouts such as `apps/Vani`, `ojas`, or `tessl`, and no macOS-specific pins).
/// `qd-export` is exercised via `qd-preflight`'s `release_check_train_manifest` suite
/// and checked by `clippy --lib --bins` and `fmt`.
pub const PORTABLE_TEST_CRATES: &[&str] = &["qd-lang", "qd-preflight"];

/// Portable Python test modules that are self-contained on Linux CI (no macOS-only
/// `tools/mac_heavy.sh` / BSD `stat` dependencies, no sibling `../ojas` checkouts, and no
/// multi-minute release Rust builds). `Profile::Local` runs the entire `python/tests` suite.
pub const PORTABLE_PYTEST_TARGETS: &[&str] = &[
    "python/tests/test_artifacts.py",
    "python/tests/test_cargo_workspace_exclude.py",
    "python/tests/test_conftest_binaries.py",
    "python/tests/test_data_access.py",
    "python/tests/test_declared_dependencies.py",
    "python/tests/test_fmt_gate.py",
    "python/tests/test_ledger.py",
    "python/tests/test_ledger_provenance.py",
    "python/tests/test_ledger_row_schema.py",
    "python/tests/test_lint_gate.py",
    "python/tests/test_pin_gate.py",
    "python/tests/test_preflight_targets.py",
    "python/tests/test_qd_python_resolver_pinned.py",
    "python/tests/test_release_check_flags_wiring.py",
    "python/tests/test_release_replay_flow.py",
    "python/tests/test_shards.py",
    "python/tests/test_torch_free_collection.py",
    "python/tests/test_trainer_preflight_gate.py",
    "python/tests/test_wire_answer_parser.py",
    "python/tests/test_wire_contract_matches_rust.py",
    "python/tests/test_wire_gap_pins.py",
    "python/tests/test_wire_schema.py",
];

/// Portable crates for `rustfmt --check` (includes `qd-export`, which is portable for formatting).
pub const PORTABLE_FMT_CRATES: &[&str] = &[
    "qd-export",
    "qd-lang",
    "qd-mutate",
    "qd-preflight",
    "qd-prep",
    "qd-runtime",
];

/// All workspace members for full local `rustfmt --check` (never `--all`, which would follow
/// path dependencies into sibling checkouts).
pub const ALL_FMT_CRATES: &[&str] = &[
    "qd-export",
    "qd-heads",
    "qd-lang",
    "qd-metal",
    "qd-mutate",
    "qd-preflight",
    "qd-prep",
    "qd-runtime",
    "qd-span-extract",
    "qd-train",
    "qd-train-metal",
];

/// Gate execution profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    /// Portable checks that run on standard CI runners without external host tools or siblings.
    Ci,
    /// Full local checks including `pin` (sibling `../ojas`), `check-specs` (`devcouncil`),
    /// and `torch-pytest` (ML venv).
    Local,
}

impl Profile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "ci" => Ok(Self::Ci),
            "local" => Ok(Self::Local),
            other => Err(format!(
                "unknown profile {other:?}; expected 'ci' or 'local'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ci => "ci",
            Self::Local => "local",
        }
    }

    /// Ordered gate names executed by this profile.
    pub fn gates(self) -> &'static [&'static str] {
        match self {
            Self::Ci => &[
                "lint",
                "fmt",
                "clippy",
                "cargo-test",
                "pytest",
                "ledger-verify",
            ],
            Self::Local => &[
                "lint",
                "fmt",
                "clippy",
                "pin",
                "check-specs",
                "cargo-test",
                "pytest",
                "torch-pytest",
                "ledger-verify",
            ],
        }
    }
}

/// Tri-state outcome of a single gate or the overall profile run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum GateStatus {
    #[serde(rename = "PASS")]
    Pass,
    #[serde(rename = "FAILED")]
    Failed,
    #[serde(rename = "NotRun")]
    NotRun,
    /// `ledger-verify` only, and only under [`RunConfig::accept_legacy_unchained`]: every ledger
    /// verified except the closed, byte-pinned legacy table, which has no chain to verify. Not a
    /// pass and never labelled one; it does not fail the run.
    #[serde(rename = "LEGACY-UNCHAINED")]
    LegacyUnchained,
}

impl GateStatus {
    pub fn exit_code(self) -> u8 {
        match self {
            Self::Pass => EXIT_PASS,
            Self::Failed => EXIT_FAILED,
            Self::NotRun => EXIT_NOT_RUN,
            Self::LegacyUnchained => EXIT_PASS,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Failed => "FAILED",
            Self::NotRun => "NotRun",
            Self::LegacyUnchained => "LEGACY-UNCHAINED",
        }
    }
}

/// Result of a single gate execution.
#[derive(Debug, Clone, Serialize)]
pub struct GateResult {
    pub name: String,
    pub status: GateStatus,
    pub exit_code: u8,
    pub duration_ms: u64,
    pub detail: String,
}

/// Structured JSON summary emitted by `qd-gate-run`.
#[derive(Debug, Clone, Serialize)]
pub struct GateSummary {
    pub schema_version: u32,
    pub profile: String,
    pub overall: GateStatus,
    pub exit_code: u8,
    pub gates: Vec<GateResult>,
}

/// Configuration for a `qd-gate-run` invocation.
#[derive(Debug, Clone)]
pub struct RunConfig {
    pub profile: Profile,
    pub repo: PathBuf,
    /// Optional explicit list of gates to run (overrides profile gate list when non-empty).
    pub gates: Vec<String>,
    /// Print pure JSON to stdout without human progress banners.
    pub json_only: bool,
    pub venv: PathBuf,
    pub py: PathBuf,
    pub ruff: Option<PathBuf>,
    pub ml_venv: Option<PathBuf>,
    pub uv: Option<PathBuf>,
    pub ojas_dir: PathBuf,
    pub pin_lock: PathBuf,
    pub pin_audit: PathBuf,
    pub ledger_dir: PathBuf,
    pub ledger_file: Option<PathBuf>,
    /// Report `verify-all`'s legacy-unchained result (exit 4) as
    /// [`GateStatus::LegacyUnchained`] instead of `NotRun`. Off by default.
    pub accept_legacy_unchained: bool,
    pub extra_pytest_args: Vec<String>,
}

impl RunConfig {
    /// Discover paths from CLI overrides, environment variables, and `PATH` — never
    /// hardcoded machine-local `/Users/...` paths.
    pub fn from_repo(repo: PathBuf, profile: Profile) -> Self {
        let venv = env::var_os("VENV")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| repo.join(".venv"));
        let py = env::var_os("PY")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| venv.join("bin/python"));
        let ruff = env::var_os("RUFF")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                let venv_ruff = venv.join("bin/ruff");
                if is_executable(&venv_ruff) {
                    Some(venv_ruff)
                } else {
                    find_on_path("ruff")
                }
            });
        let ml_venv = env::var_os("ML_VENV")
            .or_else(|| env::var_os("QD_ML_VENV"))
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let uv = env::var_os("UV")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| find_on_path("uv"));
        let ojas_dir = env::var_os("OJAS_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| repo.join("../ojas"));
        let pin_lock = env::var_os("PIN_LOCK")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| repo.join("upstream.lock.json"));
        let pin_audit = env::var_os("PIN_AUDIT")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| repo.join("AUDIT"));
        let ledger_dir = repo.join("ledger");

        Self {
            profile,
            repo,
            gates: Vec::new(),
            json_only: false,
            venv,
            py,
            ruff,
            ml_venv,
            uv,
            ojas_dir,
            pin_lock,
            pin_audit,
            ledger_dir,
            ledger_file: None,
            accept_legacy_unchained: false,
            extra_pytest_args: Vec::new(),
        }
    }
}

/// Locate an executable on `PATH`.
pub fn find_on_path(binary: &str) -> Option<PathBuf> {
    let candidate = Path::new(binary);
    if candidate.components().count() > 1 {
        return is_executable(candidate).then(|| candidate.to_path_buf());
    }
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let full = dir.join(binary);
        if is_executable(&full) {
            return Some(full);
        }
    }
    None
}

fn is_executable(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Aggregate per-gate statuses into the overall profile status.
///
/// Rules:
/// - Empty gate list -> `NotRun` (never a vacuous pass).
/// - Any `Failed` -> `Failed` (`Failed` outranks `NotRun`).
/// - Otherwise any `NotRun` -> `NotRun` (`NotRun` never maps to `Pass`).
/// - Otherwise any `LegacyUnchained` -> `LegacyUnchained` (exits 0, but is not called a pass).
/// - Otherwise -> `Pass`.
pub fn aggregate_statuses(results: &[GateResult]) -> GateStatus {
    if results.is_empty() {
        return GateStatus::NotRun;
    }
    if results.iter().any(|r| r.status == GateStatus::Failed) {
        return GateStatus::Failed;
    }
    if results.iter().any(|r| r.status == GateStatus::NotRun) {
        return GateStatus::NotRun;
    }
    if results
        .iter()
        .any(|r| r.status == GateStatus::LegacyUnchained)
    {
        return GateStatus::LegacyUnchained;
    }
    GateStatus::Pass
}

fn run_subprocess(cmd: &mut Command, quiet: bool) -> Result<i32, String> {
    cmd.stdin(Stdio::null());
    if quiet {
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
    } else {
        cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit());
    }
    let status = cmd.status().map_err(|e| format!("failed to spawn: {e}"))?;
    Ok(status.code().unwrap_or(1))
}

fn check_tool_succeeds(program: &Path, args: &[&str]) -> bool {
    Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn run_lint(cfg: &RunConfig) -> (GateStatus, u8, String) {
    let Some(ruff) = cfg.ruff.as_ref().filter(|p| is_executable(p)) else {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            format!(
                "ruff not found in {} or on PATH; nothing was linted",
                cfg.venv.display()
            ),
        );
    };
    let mut cmd = Command::new(ruff);
    cmd.arg("check")
        .arg("--config")
        .arg(cfg.repo.join("pyproject.toml"))
        .arg(&cfg.repo);
    match run_subprocess(&mut cmd, cfg.json_only) {
        Ok(0) => (
            GateStatus::Pass,
            EXIT_PASS,
            format!("ruff check clean ({})", ruff.display()),
        ),
        Ok(code) => (
            GateStatus::Failed,
            EXIT_FAILED,
            format!("ruff check failed (exit {code})"),
        ),
        Err(e) => (GateStatus::NotRun, EXIT_NOT_RUN, e),
    }
}

fn run_fmt(cfg: &RunConfig) -> (GateStatus, u8, String) {
    let Some(cargo) = find_on_path("cargo") else {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "cargo is not on PATH, so no Rust formatting was checked".to_owned(),
        );
    };
    if !check_tool_succeeds(&cargo, &["fmt", "--version"]) {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "cargo is present but rustfmt component is not installed".to_owned(),
        );
    }
    let members = match cfg.profile {
        Profile::Ci => PORTABLE_FMT_CRATES,
        Profile::Local => ALL_FMT_CRATES,
    };
    let manifest = cfg.repo.join("Cargo.toml");
    let mut failed_members = Vec::new();
    for member in members {
        let mut cmd = Command::new(&cargo);
        cmd.arg("fmt")
            .arg("--manifest-path")
            .arg(&manifest)
            .arg("--check")
            .arg("-p")
            .arg(member);
        match run_subprocess(&mut cmd, cfg.json_only) {
            Ok(0) => {}
            Ok(_) => failed_members.push(*member),
            Err(e) => return (GateStatus::NotRun, EXIT_NOT_RUN, e),
        }
    }
    if failed_members.is_empty() {
        (
            GateStatus::Pass,
            EXIT_PASS,
            format!("cargo fmt --check passed for {} crate(s)", members.len()),
        )
    } else {
        (
            GateStatus::Failed,
            EXIT_FAILED,
            format!(
                "cargo fmt --check failed for: {}",
                failed_members.join(", ")
            ),
        )
    }
}

fn run_clippy(cfg: &RunConfig) -> (GateStatus, u8, String) {
    let Some(cargo) = find_on_path("cargo") else {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "cargo is not on PATH, so no Rust clippy check ran".to_owned(),
        );
    };
    if !check_tool_succeeds(&cargo, &["clippy", "--version"]) {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "cargo is present but clippy component is not installed".to_owned(),
        );
    }
    let manifest = cfg.repo.join("Cargo.toml");
    match cfg.profile {
        Profile::Ci => {
            let mut cmd = Command::new(&cargo);
            cmd.arg("clippy").arg("--manifest-path").arg(&manifest);
            for member in PORTABLE_CRATES {
                cmd.arg("-p").arg(member);
            }
            cmd.args(["--all-targets", "--", "-D", "warnings"]);
            match run_subprocess(&mut cmd, cfg.json_only) {
                Ok(0) => {}
                Ok(code) => {
                    return (
                        GateStatus::Failed,
                        EXIT_FAILED,
                        format!("cargo clippy failed on portable crates (exit {code})"),
                    );
                }
                Err(e) => return (GateStatus::NotRun, EXIT_NOT_RUN, e),
            }
            let mut export_cmd = Command::new(&cargo);
            export_cmd
                .arg("clippy")
                .arg("--manifest-path")
                .arg(&manifest)
                .args(["-p", "qd-export", "--lib", "--bins", "--", "-D", "warnings"]);
            match run_subprocess(&mut export_cmd, cfg.json_only) {
                Ok(0) => (
                    GateStatus::Pass,
                    EXIT_PASS,
                    "cargo clippy --all-targets -D warnings passed on portable crates".to_owned(),
                ),
                Ok(code) => (
                    GateStatus::Failed,
                    EXIT_FAILED,
                    format!("cargo clippy failed on qd-export (exit {code})"),
                ),
                Err(e) => (GateStatus::NotRun, EXIT_NOT_RUN, e),
            }
        }
        Profile::Local => {
            let mut cmd = Command::new(&cargo);
            cmd.arg("clippy")
                .arg("--manifest-path")
                .arg(&manifest)
                .args(["--all-targets", "--", "-D", "warnings"]);
            match run_subprocess(&mut cmd, cfg.json_only) {
                Ok(0) => (
                    GateStatus::Pass,
                    EXIT_PASS,
                    "cargo clippy --all-targets -D warnings passed".to_owned(),
                ),
                Ok(code) => (
                    GateStatus::Failed,
                    EXIT_FAILED,
                    format!("cargo clippy failed (exit {code})"),
                ),
                Err(e) => (GateStatus::NotRun, EXIT_NOT_RUN, e),
            }
        }
    }
}

fn run_cargo_test(cfg: &RunConfig) -> (GateStatus, u8, String) {
    let Some(cargo) = find_on_path("cargo") else {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "cargo is not on PATH, so no Rust test was executed".to_owned(),
        );
    };
    let manifest = cfg.repo.join("Cargo.toml");
    let mut cmd = Command::new(&cargo);
    cmd.arg("test").arg("--manifest-path").arg(&manifest);
    match cfg.profile {
        Profile::Ci => {
            for member in PORTABLE_TEST_CRATES {
                cmd.arg("-p").arg(member);
            }
        }
        Profile::Local => {
            cmd.arg("--workspace");
        }
    }
    match run_subprocess(&mut cmd, cfg.json_only) {
        Ok(0) => (GateStatus::Pass, EXIT_PASS, "cargo test passed".to_owned()),
        Ok(code) => (
            GateStatus::Failed,
            EXIT_FAILED,
            format!("cargo test failed (exit {code})"),
        ),
        Err(e) => (GateStatus::NotRun, EXIT_NOT_RUN, e),
    }
}

fn run_pytest(cfg: &RunConfig) -> (GateStatus, u8, String) {
    if !is_executable(&cfg.py) {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            format!(
                "no Python interpreter at {}; the project venv is missing",
                cfg.py.display()
            ),
        );
    }
    if !check_tool_succeeds(&cfg.py, &["-m", "pytest", "--version"]) {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            format!("pytest is not installed in {}", cfg.venv.display()),
        );
    }
    let mut cmd = Command::new(&cfg.py);
    cmd.env("PYTHONDONTWRITEBYTECODE", "1")
        .args(["-m", "pytest"]);
    match cfg.profile {
        Profile::Ci => {
            for target in PORTABLE_PYTEST_TARGETS {
                cmd.arg(cfg.repo.join(target));
            }
        }
        Profile::Local => {
            cmd.arg(cfg.repo.join("python/tests"));
        }
    }
    cmd.arg("-o").arg("addopts=");
    for arg in &cfg.extra_pytest_args {
        cmd.arg(arg);
    }
    match run_subprocess(&mut cmd, cfg.json_only) {
        Ok(0) => (GateStatus::Pass, EXIT_PASS, "pytest passed".to_owned()),
        Ok(code) => (
            GateStatus::Failed,
            EXIT_FAILED,
            format!("pytest failed (exit {code})"),
        ),
        Err(e) => (GateStatus::NotRun, EXIT_NOT_RUN, e),
    }
}

fn run_ledger_verify(cfg: &RunConfig) -> (GateStatus, u8, String) {
    if !is_executable(&cfg.py) {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            format!(
                "no Python interpreter at {}; ledger verification did not run",
                cfg.py.display()
            ),
        );
    }
    let mut cmd = Command::new(&cfg.py);
    cmd.env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONPATH", cfg.repo.join("python"))
        .args(["-m", "qd_train.ledger"]);
    if let Some(file) = &cfg.ledger_file {
        if !file.is_file() {
            return (
                GateStatus::NotRun,
                EXIT_NOT_RUN,
                format!(
                    "no ledger at {}; an absent ledger is not a verified one",
                    file.display()
                ),
            );
        }
        cmd.arg("verify").arg("--ledger").arg(file);
    } else {
        if !cfg.ledger_dir.is_dir() {
            return (
                GateStatus::NotRun,
                EXIT_NOT_RUN,
                format!(
                    "ledger directory {} does not exist",
                    cfg.ledger_dir.display()
                ),
            );
        }
        // Main's sweep (the lead's ruling of 2026-12-04): every *.jsonl, each pinned legacy
        // file named and reported as legacy-unchained (exit 4).
        cmd.arg("verify-all").arg("--dir").arg(&cfg.ledger_dir);
    }
    match run_subprocess(&mut cmd, cfg.json_only) {
        Ok(0) => (
            GateStatus::Pass,
            EXIT_PASS,
            "all committed ledgers verified".to_owned(),
        ),
        // The same state, with the caller having accepted it by flag. The row keeps exit 4 and
        // its own label.
        Ok(LEDGER_EXIT_LEGACY_UNCHAINED) if cfg.accept_legacy_unchained => (
            GateStatus::LegacyUnchained,
            LEDGER_EXIT_LEGACY_UNCHAINED as u8,
            "pinned legacy ledger(s) present and accepted by --accept-legacy-unchained; they are \
             not chain-verified. Every other ledger verified"
                .to_owned(),
        ),
        // A pinned legacy ledger is present: not chain-verified, so not a pass, and not a
        // failure (the Makefile's LEGACY handling in `gates`).
        Ok(LEDGER_EXIT_LEGACY_UNCHAINED) => (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "ledger-verify: legacy unchained ledger(s) present (exit 4); not chain-verified, not a pass"
                .to_owned(),
        ),
        Ok(code) if code == i32::from(EXIT_NOT_RUN) => (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "ledger-verify reported NotRun (unverifiable ledger state)".to_owned(),
        ),
        Ok(code) => (
            GateStatus::Failed,
            EXIT_FAILED,
            format!("ledger-verify failed (exit {code})"),
        ),
        Err(e) => (GateStatus::NotRun, EXIT_NOT_RUN, e),
    }
}

fn run_pin(cfg: &RunConfig) -> (GateStatus, u8, String) {
    let Some(cargo) = find_on_path("cargo") else {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "cargo is not on PATH, so the sibling commit was not compared".to_owned(),
        );
    };
    let mut cmd = Command::new(&cargo);
    cmd.args(["run", "--quiet", "--manifest-path"])
        .arg(cfg.repo.join("Cargo.toml"))
        .args(["-p", "qd-preflight", "--bin", "qd-pin", "--", "--lock"])
        .arg(&cfg.pin_lock)
        .arg("--sibling")
        .arg(&cfg.ojas_dir)
        .arg("--audit-dir")
        .arg(&cfg.pin_audit)
        .args(["--key", "ojas"]);
    match run_subprocess(&mut cmd, cfg.json_only) {
        Ok(0) => (
            GateStatus::Pass,
            EXIT_PASS,
            "sibling ojas pin matches upstream.lock.json".to_owned(),
        ),
        Ok(code) if code == i32::from(EXIT_NOT_RUN) => (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "sibling ojas or lock unreadable (NotRun)".to_owned(),
        ),
        Ok(code) => (
            GateStatus::Failed,
            EXIT_FAILED,
            format!("sibling ojas pin failed (exit {code})"),
        ),
        Err(e) => (GateStatus::NotRun, EXIT_NOT_RUN, e),
    }
}

fn run_check_specs(cfg: &RunConfig) -> (GateStatus, u8, String) {
    let Some(devcouncil) = find_on_path("devcouncil") else {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "devcouncil is not on PATH, so no spec was validated".to_owned(),
        );
    };
    let mut cmd = Command::new(devcouncil);
    cmd.current_dir(&cfg.repo)
        .args(["spec", "validate", "--all", "--strict"]);
    match run_subprocess(&mut cmd, cfg.json_only) {
        Ok(0) => (
            GateStatus::Pass,
            EXIT_PASS,
            "devcouncil spec validate --all --strict passed".to_owned(),
        ),
        Ok(code) => (
            GateStatus::Failed,
            EXIT_FAILED,
            format!("devcouncil spec validate failed (exit {code})"),
        ),
        Err(e) => (GateStatus::NotRun, EXIT_NOT_RUN, e),
    }
}

fn run_torch_pytest(cfg: &RunConfig) -> (GateStatus, u8, String) {
    let Some(uv) = cfg.uv.as_ref().filter(|p| is_executable(p)) else {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "uv not found on PATH or UV; torch-pytest did not run".to_owned(),
        );
    };
    let Some(ml_venv) = cfg.ml_venv.as_ref() else {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            "ML_VENV is not set; torch-pytest did not run".to_owned(),
        );
    };
    let ml_py = ml_venv.join("bin/python");
    if !is_executable(&ml_py) {
        return (
            GateStatus::NotRun,
            EXIT_NOT_RUN,
            format!(
                "no interpreter at {}; torch-pytest did not run",
                ml_py.display()
            ),
        );
    }
    let mut cmd = Command::new(uv);
    cmd.env("PYTHONDONTWRITEBYTECODE", "1")
        .args(["run", "--no-project", "--python"])
        .arg(&ml_py)
        .args([
            "--with",
            "pytest",
            "--with",
            "hypothesis",
            "--with",
            "datasketch",
            "python",
            "-m",
            "pytest",
        ])
        .arg(cfg.repo.join("python/tests"))
        .args(["-o", "addopts="]);
    match run_subprocess(&mut cmd, cfg.json_only) {
        Ok(0) => (
            GateStatus::Pass,
            EXIT_PASS,
            "torch-pytest passed".to_owned(),
        ),
        Ok(code) => (
            GateStatus::Failed,
            EXIT_FAILED,
            format!("torch-pytest failed (exit {code})"),
        ),
        Err(e) => (GateStatus::NotRun, EXIT_NOT_RUN, e),
    }
}

/// Run a single named gate.
pub fn run_gate(name: &str, cfg: &RunConfig) -> GateResult {
    let start = Instant::now();
    if !cfg.json_only {
        println!("\n======== {name} ========");
    }
    let (status, exit_code, detail) = match name {
        "lint" => run_lint(cfg),
        "fmt" => run_fmt(cfg),
        "clippy" => run_clippy(cfg),
        "cargo-test" => run_cargo_test(cfg),
        "pytest" => run_pytest(cfg),
        "ledger-verify" => run_ledger_verify(cfg),
        "pin" => run_pin(cfg),
        "check-specs" => run_check_specs(cfg),
        "torch-pytest" => run_torch_pytest(cfg),
        other => (
            GateStatus::Failed,
            EXIT_FAILED,
            format!("unknown gate {other:?}"),
        ),
    };
    if !cfg.json_only && status == GateStatus::NotRun {
        println!("NotRun: {name} - {detail}");
    }
    GateResult {
        name: name.to_owned(),
        status,
        exit_code,
        duration_ms: start.elapsed().as_millis() as u64,
        detail,
    }
}

/// Execute all gates in the profile (or explicit gate list) and return the summary.
pub fn execute(cfg: &RunConfig) -> GateSummary {
    let gate_names: Vec<String> = if cfg.gates.is_empty() {
        cfg.profile
            .gates()
            .iter()
            .map(|s| (*s).to_owned())
            .collect()
    } else {
        cfg.gates.clone()
    };
    let mut results = Vec::with_capacity(gate_names.len());
    for name in &gate_names {
        results.push(run_gate(name, cfg));
    }
    let overall = aggregate_statuses(&results);
    GateSummary {
        schema_version: 1,
        profile: cfg.profile.as_str().to_owned(),
        overall,
        exit_code: overall.exit_code(),
        gates: results,
    }
}

/// Render human-readable summary plus JSON summary (or pure JSON when `json_only` is true).
pub fn format_summary(summary: &GateSummary, json_only: bool) -> String {
    let json_text = serde_json::to_string_pretty(summary).unwrap_or_else(|_| "{}".to_owned());
    if json_only {
        return format!("{json_text}\n");
    }
    let mut out = String::new();
    out.push_str(&format!(
        "\n======== gate summary (profile: {}) ========\n",
        summary.profile
    ));
    for g in &summary.gates {
        let label = match g.status {
            GateStatus::Pass => "PASS".to_owned(),
            GateStatus::NotRun => "NotRun".to_owned(),
            GateStatus::LegacyUnchained => "LEGACY-UNCHAINED (not chain-verified)".to_owned(),
            GateStatus::Failed => format!("FAILED (exit {})", g.exit_code),
        };
        out.push_str(&format!("  {:<15} {label}\n", g.name));
    }
    match summary.overall {
        GateStatus::Pass => {
            out.push_str("\nRESULT: PASS - every gate ran and passed.\n");
        }
        GateStatus::Failed => {
            out.push_str("\nRESULT: FAILED - at least one gate ran and failed.\n");
        }
        GateStatus::LegacyUnchained => {
            out.push_str(
                "\nRESULT: LEGACY-UNCHAINED - every other gate ran and passed. ledger-verify found \
                 only the\npinned legacy ledgers unchained, accepted by --accept-legacy-unchained. \
                 Those ledgers are\nnot chain-verified.\n",
            );
        }
        GateStatus::NotRun => {
            out.push_str(
                "\nRESULT: NotRun - nothing failed, but a gate could not run.\n\
                 This is not a pass. An unexamined gate is not a clean one.\n",
            );
        }
    }
    out.push_str("\n======== json summary ========\n");
    out.push_str(&json_text);
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(name: &str, status: GateStatus) -> GateResult {
        GateResult {
            name: name.to_owned(),
            status,
            exit_code: status.exit_code(),
            duration_ms: 1,
            detail: "test".to_owned(),
        }
    }

    #[test]
    fn profiles_separate_portable_ci_from_host_dependent_local_gates() {
        let ci = Profile::Ci.gates();
        let local = Profile::Local.gates();
        for host_only in ["pin", "check-specs", "torch-pytest"] {
            assert!(!ci.contains(&host_only), "ci must not run {host_only}");
            assert!(local.contains(&host_only), "local must run {host_only}");
        }
        for portable in [
            "lint",
            "fmt",
            "clippy",
            "cargo-test",
            "pytest",
            "ledger-verify",
        ] {
            assert!(ci.contains(&portable), "ci must run {portable}");
            assert!(local.contains(&portable), "local must run {portable}");
        }
    }

    #[test]
    fn aggregate_preserves_tristate_and_failed_outranks_notrun() {
        assert_eq!(aggregate_statuses(&[]), GateStatus::NotRun);
        assert_eq!(
            aggregate_statuses(&[mk("a", GateStatus::Pass), mk("b", GateStatus::Pass)]),
            GateStatus::Pass
        );
        assert_eq!(
            aggregate_statuses(&[mk("a", GateStatus::Pass), mk("b", GateStatus::NotRun)]),
            GateStatus::NotRun
        );
        assert_eq!(
            aggregate_statuses(&[mk("a", GateStatus::NotRun), mk("b", GateStatus::Failed)]),
            GateStatus::Failed
        );
        assert_eq!(GateStatus::Pass.exit_code(), 0);
        assert_eq!(GateStatus::Failed.exit_code(), 1);
        assert_eq!(GateStatus::NotRun.exit_code(), 3);
    }

    #[test]
    fn legacy_unchained_exits_0_but_never_hides_a_notrun_or_a_failure() {
        use GateStatus::{Failed, LegacyUnchained, NotRun, Pass};
        let agg = |s: &[GateStatus]| {
            aggregate_statuses(&s.iter().map(|&s| mk("g", s)).collect::<Vec<_>>())
        };
        assert_eq!(agg(&[Pass, LegacyUnchained]), LegacyUnchained);
        assert_eq!(agg(&[LegacyUnchained, NotRun]), NotRun);
        assert_eq!(agg(&[LegacyUnchained, Failed]), Failed);
        assert_eq!(LegacyUnchained.exit_code(), 0);
        assert_eq!(LegacyUnchained.label(), "LEGACY-UNCHAINED");
    }

    /// A stand-in interpreter that exits with `code`, so each `verify-all` status is exercised.
    #[cfg(unix)]
    fn ledger_gate(code: i32, accept: bool) -> GateSummary {
        use std::os::unix::fs::PermissionsExt;
        let dir = env::temp_dir().join(format!(
            "qd-gate-run-ledger-{}-{code}-{accept}",
            std::process::id()
        ));
        std::fs::create_dir_all(dir.join("ledger")).unwrap();
        let py = dir.join("python");
        std::fs::write(&py, format!("#!/bin/sh\nexit {code}\n")).unwrap();
        std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut cfg = RunConfig::from_repo(dir.clone(), Profile::Ci);
        cfg.py = py;
        cfg.gates = vec!["ledger-verify".to_owned()];
        cfg.json_only = true;
        cfg.accept_legacy_unchained = accept;
        let summary = execute(&cfg);
        std::fs::remove_dir_all(&dir).unwrap();
        summary
    }

    #[cfg(unix)]
    #[test]
    fn the_flag_changes_only_the_legacy_unchained_exit() {
        let status = |code, accept| {
            let s = ledger_gate(code, accept);
            (s.overall, s.exit_code)
        };
        assert_eq!(status(4, false), (GateStatus::NotRun, 3));
        assert_eq!(status(4, true), (GateStatus::LegacyUnchained, 0));
        for accept in [false, true] {
            assert_eq!(status(0, accept), (GateStatus::Pass, 0));
            assert_eq!(status(1, accept), (GateStatus::Failed, 1));
            assert_eq!(status(2, accept), (GateStatus::Failed, 1));
            assert_eq!(status(3, accept), (GateStatus::NotRun, 3));
        }
        let accepted = ledger_gate(4, true);
        assert_eq!(accepted.gates[0].exit_code, 4);
        let text = format_summary(&accepted, false);
        assert!(text.contains("RESULT: LEGACY-UNCHAINED"), "{text}");
        assert!(!text.contains("PASS"), "{text}");
    }

    #[test]
    fn missing_tool_returns_exit_code_3_not_run() {
        let mut cfg = RunConfig::from_repo(PathBuf::from("/nonexistent-repo"), Profile::Ci);
        cfg.ruff = None;
        cfg.py = PathBuf::from("/nonexistent/python");
        cfg.gates = vec!["lint".to_owned(), "pytest".to_owned()];
        cfg.json_only = true;

        let summary = execute(&cfg);
        assert_eq!(summary.overall, GateStatus::NotRun);
        assert_eq!(summary.exit_code, EXIT_NOT_RUN);
        let rendered = format_summary(&summary, true);
        let parsed: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(parsed["overall"], "NotRun");
        assert_eq!(parsed["exit_code"], 3);
    }

    #[test]
    fn portable_pytest_targets_all_exist() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("repo root");
        assert!(!PORTABLE_PYTEST_TARGETS.is_empty());
        for rel in PORTABLE_PYTEST_TARGETS {
            let full = repo.join(rel);
            assert!(
                full.is_file(),
                "PORTABLE_PYTEST_TARGETS entry does not exist: {}",
                full.display()
            );
        }
    }

    #[test]
    fn unknown_gate_returns_exit_code_1_failed() {
        let mut cfg = RunConfig::from_repo(PathBuf::from("."), Profile::Ci);
        cfg.gates = vec!["no-such-gate".to_owned()];
        cfg.json_only = true;

        let summary = execute(&cfg);
        assert_eq!(summary.overall, GateStatus::Failed);
        assert_eq!(summary.exit_code, EXIT_FAILED);
    }
}
