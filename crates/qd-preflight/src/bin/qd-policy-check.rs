//! `qd-policy-check`: evaluate a manifest (file or stdin `-`) against a training profile in the
//! shared JSON policy contract (`docs/training-policy.json`).
//!
//! Exit codes:
//! - 0: PASS (every row satisfied the selected profile)
//! - 1: FAILED (profile violation, unknown/missing profile, unregistered source, or bad manifest)
//! - 2: CLI usage error
//! - 3: NOT_RUN (policy file or manifest could not be read, or policy JSON is malformed)

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use serde_json::{Value, json};

use qd_preflight::pool_policy::{
    DEFAULT_POLICY_REL_PATH, PolicyContract, Visibility, evaluate_manifest_profile,
};

#[derive(Parser, Debug)]
#[command(
    name = "qd-policy-check",
    about = "Evaluate a training manifest against a named profile in the shared policy contract"
)]
struct Args {
    /// Path to the versioned training policy JSON file.
    #[arg(long, default_value = DEFAULT_POLICY_REL_PATH)]
    policy: PathBuf,

    /// Name of the training profile to evaluate (e.g. pr-audit-public).
    #[arg(long)]
    profile: String,

    /// Path to the manifest JSON file, or '-' to read from stdin.
    #[arg(long)]
    manifest: PathBuf,

    /// Optional extra visibility constraint ('public' or 'private').
    #[arg(long)]
    visibility: Option<String>,
}

fn main() -> ExitCode {
    let args = Args::parse();

    let extra_visibility = match args.visibility.as_deref() {
        None => None,
        Some("public") => Some(Visibility::Public),
        Some("private") => Some(Visibility::Private),
        Some(other) => {
            let payload = json!({
                "passed": false,
                "status": "failed",
                "profile": args.profile,
                "policy_sha256": Value::Null,
                "detail": format!("--visibility must be 'public' or 'private', got {other:?}"),
            });
            println!("{payload}");
            return ExitCode::from(1);
        }
    };

    let contract = match PolicyContract::load(&args.policy) {
        Ok(c) => c,
        Err(e) => {
            let payload = json!({
                "passed": false,
                "status": "not_run",
                "profile": args.profile,
                "policy_sha256": Value::Null,
                "detail": format!("cannot load policy contract {}: {e}", args.policy.display()),
            });
            println!("{payload}");
            return ExitCode::from(3);
        }
    };

    let manifest_bytes = if args.manifest.as_os_str() == "-" {
        let mut buf = Vec::new();
        match std::io::stdin().read_to_end(&mut buf) {
            Ok(_) => buf,
            Err(e) => {
                let payload = json!({
                    "passed": false,
                    "status": "not_run",
                    "profile": args.profile,
                    "policy_sha256": contract.sha256,
                    "detail": format!("cannot read manifest from stdin: {e}"),
                });
                println!("{payload}");
                return ExitCode::from(3);
            }
        }
    } else {
        match std::fs::read(&args.manifest) {
            Ok(b) => b,
            Err(e) => {
                let payload = json!({
                    "passed": false,
                    "status": "not_run",
                    "profile": args.profile,
                    "policy_sha256": contract.sha256,
                    "detail": format!("cannot read manifest {}: {e}", args.manifest.display()),
                });
                println!("{payload}");
                return ExitCode::from(3);
            }
        }
    };

    let doc: Value = match serde_json::from_slice(&manifest_bytes) {
        Ok(v) => v,
        Err(e) => {
            let payload = json!({
                "passed": false,
                "status": "failed",
                "profile": args.profile,
                "policy_sha256": contract.sha256,
                "detail": format!("manifest is not valid JSON: {e}"),
            });
            println!("{payload}");
            return ExitCode::from(1);
        }
    };

    match evaluate_manifest_profile(&contract, &args.profile, &doc, extra_visibility) {
        Ok(findings) => {
            let passed = findings.is_clean();
            let payload = json!({
                "passed": passed,
                "status": if passed { "pass" } else { "failed" },
                "profile": findings.profile,
                "policy_sha256": findings.policy_sha256,
                "effective_visibility": match findings.effective_visibility {
                    Visibility::Public => "public",
                    Visibility::Private => "private",
                },
                "rows": findings.rows,
                "violations": findings.total_violations(),
                "sample_ids": findings.sample_ids(),
                "detail": findings.describe(),
            });
            println!("{payload}");
            if passed {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(e) => {
            let payload = json!({
                "passed": false,
                "status": "failed",
                "profile": args.profile,
                "policy_sha256": contract.sha256,
                "detail": e.to_string(),
            });
            println!("{payload}");
            ExitCode::from(1)
        }
    }
}
