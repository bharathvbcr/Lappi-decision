//! `qd-heads fit --base 0.8b --arm c --build-root … --ledger … --prereg … --out …`
//!
//! Flags are the registered six only: no per-cache path, tolerance, cap, history, batch or seed
//! flag. Stdout names finished slots and the ledger row kinds written; no head number is printed
//! (numbers live in ledger rows with their caveats).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "qd-heads", about = "J4 head trainer")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Export the quick scipy cross-check (arm c, role_fit, L2 1e-2, no class weights, train plus
    /// floor; never val) through the same gate. Prints the export directory only.
    CrosscheckExport {
        #[arg(long)]
        base: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Run the gate only (layouts, reports, ledgers, pre-registration): no vector, row or label
    /// is read and no number is printed. Prints the admitted roles and binaries, or the refusal.
    Check {
        #[arg(long)]
        base: String,
        #[arg(long)]
        arm: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
    },
    /// Fit one arm's heads at one base, every slot, the full registered grid.
    Fit {
        #[arg(long)]
        base: String,
        #[arg(long)]
        arm: String,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

#[cfg(target_os = "macos")]
fn fit(
    base: &str,
    arm: &str,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
    out: &std::path::Path,
) -> Result<(), String> {
    use qd_heads::gate::{Arm, Inputs, admit, read_ledger};
    use qd_heads::{load, run};
    use qd_prep::heldout::refuse_training_input;
    use qd_prep::sha256::sha256_hex;

    refuse_training_input(out, "--out")?;
    let arm = Arm::parse(arm)?;
    let adm = admit(&Inputs {
        build_root,
        ledger,
        prereg,
        base,
        arm,
    })
    .map_err(|r| format!("refused: {r}"))?;
    let code_commit = qd_heads::clean_head(&adm.repo_root)?;
    let trainer_sha256 = run::current_exe_sha256()?;
    let loaded = load::load(&adm)?;
    let pool_report = match arm.pool() {
        Some(_) => {
            let p = build_root.join("pool-v2").join("report.json");
            let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            if sha256_hex(&bytes) != adm.pool_report_sha256 {
                return Err("the pool report differs from its pin".into());
            }
            serde_json::from_slice(&bytes).map_err(|e| format!("pool report: {e}"))?
        }
        None => serde_json::Value::Null,
    };
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1).clamp(1, 8))
        .unwrap_or(1);
    let ctx = run::Ctx {
        adm: &adm,
        ledger,
        out,
        trainer_sha256,
        code_commit,
        threads,
    };
    let pool_name = arm.pool().unwrap_or("");
    for slot in &loaded.slots {
        let done = out.join(base).join(arm.name()).join(&slot.slot);
        if done.exists() {
            let sha =
                sha256_hex(&std::fs::read(done.join("report.json")).map_err(|e| e.to_string())?);
            let have = read_ledger(ledger)
                .map_err(|r| r.to_string())?
                .iter()
                .any(|r| {
                    r["kind"] == format!("job-model-j4-head-selection-{base}")
                        && r["arm"] == arm.name()
                        && r["slot"] == slot.slot.as_str()
                        && r["report_sha256"] == sha.as_str()
                });
            if !have {
                return Err(format!(
                    "{} is finished but has no selection row; refusing to guess",
                    done.display()
                ));
            }
            println!("{} {}: already done", arm.name(), slot.slot);
            continue;
        }
        let pool_slot = &pool_report["pools"][pool_name]["slots"][&slot.slot];
        let rows = run::run_slot(&ctx, slot, loaded.hidden, pool_slot)?;
        for r in &rows {
            run::append_row(ledger, r)?;
        }
        let kinds: Vec<&str> = rows.iter().filter_map(|r| r["kind"].as_str()).collect();
        println!("{} {}: wrote {}", arm.name(), slot.slot, kinds.join(", "));
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let r: Result<(), String> = match cli.cmd {
        #[cfg(target_os = "macos")]
        Cmd::CrosscheckExport {
            base,
            build_root,
            ledger,
            prereg,
            out,
        } => (|| {
            use qd_heads::gate::{Arm, Inputs, admit};
            qd_prep::heldout::refuse_training_input(&out, "--out")?;
            let adm = admit(&Inputs {
                build_root: &build_root,
                ledger: &ledger,
                prereg: &prereg,
                base: &base,
                arm: Arm::C,
            })
            .map_err(|r| format!("refused: {r}"))?;
            let loaded = qd_heads::load::load(&adm)?;
            let slot = loaded
                .slots
                .iter()
                .find(|s| s.slot == qd_heads::run::CROSSCHECK_SLOT)
                .ok_or("no role_fit slot")?;
            let threads = std::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(1).clamp(1, 8))
                .unwrap_or(1);
            let dir = qd_heads::run::crosscheck_export(&adm, slot, loaded.hidden, &out, threads)?;
            println!("exported {}", dir.display());
            Ok(())
        })(),
        #[cfg(not(target_os = "macos"))]
        Cmd::CrosscheckExport { .. } => Err("qd-heads runs on macOS only".into()),
        #[cfg(target_os = "macos")]
        Cmd::Check {
            base,
            arm,
            build_root,
            ledger,
            prereg,
        } => qd_heads::gate::Arm::parse(&arm).and_then(|arm| {
            let a = qd_heads::gate::admit(&qd_heads::gate::Inputs {
                build_root: &build_root,
                ledger: &ledger,
                prereg: &prereg,
                base: &base,
                arm,
            })
            .map_err(|r| format!("refused: {r}"))?;
            let roles: Vec<String> = a
                .caches
                .iter()
                .map(|c| format!("{}={}", c.role.dir(), &c.binary_sha256[..8]))
                .collect();
            println!("admitted {} {}: {}", base, arm.name(), roles.join(" "));
            Ok(())
        }),
        #[cfg(not(target_os = "macos"))]
        Cmd::Check { .. } => Err("qd-heads runs on macOS only".into()),
        #[cfg(target_os = "macos")]
        Cmd::Fit {
            base,
            arm,
            build_root,
            ledger,
            prereg,
            out,
        } => fit(&base, &arm, &build_root, &ledger, &prereg, &out),
        #[cfg(not(target_os = "macos"))]
        Cmd::Fit { .. } => Err("qd-heads runs on macOS only".into()),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("qd-heads: {e}");
            ExitCode::from(2)
        }
    }
}
