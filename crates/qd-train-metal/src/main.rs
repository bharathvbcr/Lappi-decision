//! `qd-train-metal`: one fine-tune run on this Mac's GPU. See the library docs for what it runs
//! and what it refuses; `--help` prints the flags.
//!
//! Exit codes: 0 the run finished and its row was written; 2 the command line was refused or
//! malformed (nothing was read or opened); 1 the run was refused or failed after that (no row
//! was written).

use std::process::ExitCode;

#[cfg(target_os = "macos")]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match qd_train_metal::args::parse(&args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("qd-train-metal: {e}");
            return ExitCode::from(2);
        }
    };
    match qd_train_metal::run::run(&parsed) {
        Ok(s) => {
            let export = match (&s.export, &s.masters) {
                (Some(e), Some(m)) => format!(
                    "export {} (sha256 {}); masters {}",
                    e.weights.display(),
                    e.safetensors_sha256,
                    m.weights.display()
                ),
                _ => "no export (LoRA)".to_owned(),
            };
            println!(
                "qd-train-metal: {} after {} optimizer steps; row {} in {}; {export}; attestation {}",
                s.termination.as_str(),
                s.optimizer_steps,
                s.row_id,
                parsed.ledger.display(),
                s.preflight_attestation_sha256,
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("qd-train-metal: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match qd_train_metal::args::parse(&args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("qd-train-metal: {e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = qd_train_metal::attestation::verify_for_metal(&parsed) {
        eprintln!("qd-train-metal: {e}");
        return ExitCode::from(1);
    }
    eprintln!(
        "qd-train-metal: refused: the step runs on tessl's Metal kernels, which build only on macOS"
    );
    ExitCode::from(1)
}
