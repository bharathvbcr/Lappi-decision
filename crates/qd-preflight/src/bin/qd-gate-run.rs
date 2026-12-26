//! `qd-gate-run` CLI binary: runs quality gates in named profiles (`ci` and `local`),
//! preserves native tri-state exit codes (`0` PASS, `1` FAILED, `3` NotRun), and prints
//! a structured JSON summary.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use qd_preflight::gate_run::{EXIT_USAGE, Profile, RunConfig, execute, format_summary};

#[derive(Parser, Debug)]
#[command(
    name = "qd-gate-run",
    about = "Run Lappi quality gates in portable (ci) or full (local) profiles with exact 0/1/3 exit codes"
)]
struct Args {
    /// Gate profile to execute: `ci` (portable) or `local` (includes host-dependent gates).
    #[arg(long, default_value = "ci")]
    profile: String,

    /// Repository root directory.
    #[arg(long, default_value = ".")]
    repo: PathBuf,

    /// Run only the named gate(s) instead of the full profile (repeatable).
    #[arg(long = "gate")]
    gates: Vec<String>,

    /// Emit only the structured JSON summary to stdout.
    #[arg(long)]
    json: bool,

    /// Override project virtualenv path (defaults to $VENV or <repo>/.venv).
    #[arg(long)]
    venv: Option<PathBuf>,

    /// Override Python interpreter path (defaults to $PY or <venv>/bin/python).
    #[arg(long)]
    py: Option<PathBuf>,

    /// Override ruff executable path (defaults to $RUFF, <venv>/bin/ruff, or PATH).
    #[arg(long)]
    ruff: Option<PathBuf>,

    /// Override ML virtualenv path for torch-pytest (defaults to $ML_VENV).
    #[arg(long)]
    ml_venv: Option<PathBuf>,

    /// Override uv executable path (defaults to $UV or PATH).
    #[arg(long)]
    uv: Option<PathBuf>,

    /// Override sibling ojas checkout directory for `pin` (defaults to $OJAS_DIR or ../ojas).
    #[arg(long)]
    ojas_dir: Option<PathBuf>,

    /// Override single ledger file for `ledger-verify` (when omitted, verifies all ledgers under ledger/).
    #[arg(long)]
    ledger: Option<PathBuf>,

    /// Let the run exit 0 when the only thing `ledger-verify` could not verify is the closed,
    /// byte-pinned legacy table (LEGACY_UNCHAINED_LEDGERS). It is still reported as
    /// LEGACY-UNCHAINED, not PASS. Without this flag that state is NotRun (exit 3).
    #[arg(long)]
    accept_legacy_unchained: bool,

    /// Extra arguments forwarded to pytest (repeatable).
    #[arg(long = "pytest-arg", allow_hyphen_values = true)]
    pytest_args: Vec<String>,
}

fn main() -> ExitCode {
    let args = Args::parse();
    let profile = match Profile::parse(&args.profile) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("qd-gate-run: {e}");
            return ExitCode::from(EXIT_USAGE);
        }
    };

    let repo = args.repo.canonicalize().unwrap_or(args.repo);
    let mut cfg = RunConfig::from_repo(repo, profile);
    cfg.gates = args.gates;
    cfg.json_only = args.json;
    if let Some(venv) = args.venv {
        cfg.venv = venv.clone();
        if args.py.is_none() {
            cfg.py = venv.join("bin/python");
        }
        if args.ruff.is_none() {
            let candidate = venv.join("bin/ruff");
            cfg.ruff = if candidate.is_file() {
                Some(candidate)
            } else {
                None
            };
        }
    }
    if let Some(py) = args.py {
        cfg.py = py;
    }
    if let Some(ruff) = args.ruff {
        cfg.ruff = Some(ruff);
    }
    if let Some(ml_venv) = args.ml_venv {
        cfg.ml_venv = Some(ml_venv);
    }
    if let Some(uv) = args.uv {
        cfg.uv = Some(uv);
    }
    if let Some(ojas_dir) = args.ojas_dir {
        cfg.ojas_dir = ojas_dir;
    }
    if let Some(ledger) = args.ledger {
        cfg.ledger_file = Some(ledger);
    }
    cfg.accept_legacy_unchained = args.accept_legacy_unchained;
    cfg.extra_pytest_args = args.pytest_args;

    let summary = execute(&cfg);
    print!("{}", format_summary(&summary, cfg.json_only));
    ExitCode::from(summary.exit_code)
}
