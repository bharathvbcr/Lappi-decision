//! `qd-export-checkpoint` — a trainer checkpoint's LoRA adapter and D17 -> the one adapter file
//! `qd-merge-lora` reads, and a manifest pinning it (`qd_export::checkpoint_export`).
//!
//! ```text
//! qd-export-checkpoint --checkpoint OUT/checkpoints/ckpt-120 --ledger ledger/mac-ojas-<run>.jsonl \
//!                      --row-id ROW --registration REGISTRATION.json --arm ARM --out EXPORT
//! qd-merge-lora --base-snapshot SNAPSHOT --adapter EXPORT/adapter.safetensors \
//!               --export-manifest EXPORT/export-manifest.json --export-manifest-sha256 HEX --out MERGED
//! ```
//!
//! Exit codes: 0 written; 2 refused (nothing is left behind); 1 the filesystem failed.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use qd_export::RefusalKind;
use qd_export::checkpoint_export::{CheckpointExportRequest, export_checkpoint};
use qd_export::identity::ArmSelection;

#[derive(Parser, Debug)]
#[command(
    name = "qd-export-checkpoint",
    version,
    about = "Export a trainer checkpoint's LoRA factors and D17 as one adapter file plus a manifest"
)]
struct Cli {
    /// One ckpt-<step> directory the trainer wrote.
    #[arg(long, value_name = "DIR")]
    checkpoint: PathBuf,
    /// The training ledger holding the run's ft row.
    #[arg(long, value_name = "JSONL")]
    ledger: PathBuf,
    /// That row's row_id.
    #[arg(long, value_name = "ID")]
    row_id: String,
    /// The arm registration (`lappi-arm-registration.v1`) naming the checkpoint's training base.
    #[arg(long, value_name = "JSON")]
    registration: PathBuf,
    /// The registered arm the checkpoint was trained as.
    #[arg(long, value_name = "ID")]
    arm: String,
    /// The directory to create. It must not exist.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let req = CheckpointExportRequest {
        checkpoint: cli.checkpoint,
        ledger: cli.ledger,
        row_id: cli.row_id,
        arm: ArmSelection {
            registration: cli.registration,
            arm: cli.arm,
        },
        out: cli.out,
    };
    match export_checkpoint(&req) {
        Ok(s) => {
            println!("export: {}", s.out.display());
            println!("checkpoint layout: {}", s.layout.name());
            println!(
                "rank {} alpha {}: {} factors, D17 [17, {}]",
                s.rank, s.alpha, s.factors, s.hidden
            );
            println!("{}  adapter.safetensors", s.adapter_sha256);
            println!("{}  export-manifest.json", s.manifest_sha256);
            println!("base safetensors sha256: {}", s.base_sha256);
            println!("d17 data sha256: {}", s.d17_content_sha256);
            println!("dropped host entries: {} {:?}", s.dropped.len(), s.dropped);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("qd-export-checkpoint: refused: {e}");
            if e.kind == RefusalKind::Io {
                ExitCode::from(1)
            } else {
                ExitCode::from(2)
            }
        }
    }
}
