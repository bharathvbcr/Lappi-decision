//! `qd-merge-lora` — a base snapshot plus one LoRA adapter -> a snapshot whose target linears hold
//! the adapter folded in (`qd_export::lora_merge`).
//!
//! ```text
//! qd-merge-lora --base-snapshot SNAPSHOT --adapter adapter-epoch3.safetensors \
//!               --train-ledger ledger/<train>.jsonl --train-run-id RUN --epoch 3 --out MERGED
//! qd-merge-lora --base-snapshot SNAPSHOT --adapter adapter-epoch3.safetensors \
//!               --base-sha256 HEX --adapter-sha256 HEX --rank 16 --alpha 16 --out MERGED
//! qd-merge-lora --base-snapshot SNAPSHOT --adapter EXPORT/adapter.safetensors \
//!               --export-manifest EXPORT/export-manifest.json --export-manifest-sha256 HEX \
//!               --registration REGISTRATION.json --arm ARM --out MERGED
//! ```
//!
//! The pins (base shard sha256, adapter sha256, rank, alpha) come from the adapter's train ledger
//! row, or from a checkpoint export's manifest (`--export-manifest`, `qd-export-checkpoint`); a
//! pin also given by hand must equal the source's. With neither, all four are given.
//!
//! Exit codes: 0 written; 2 refused (nothing is left behind); 1 the filesystem failed.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use qd_export::checkpoint_export::read_export_pins;
use qd_export::lora_merge::{
    AdapterPins, ExportManifestRef, GivenPins, MergeRequest, PinSource, TrainRowRef, merge_lora,
    pins_from_train_row, read_train_row,
};
use qd_export::{Refusal, RefusalKind};

#[derive(Parser, Debug)]
#[command(
    name = "qd-merge-lora",
    version,
    about = "Fold one LoRA adapter into a base snapshot's target linears"
)]
struct Cli {
    /// The base Hugging Face snapshot directory (config.json, tokenizer, one weight shard).
    #[arg(long, value_name = "DIR")]
    base_snapshot: PathBuf,

    /// The adapter-only safetensors file (<module>.lora_A.weight / <module>.lora_B.weight, F32).
    #[arg(long, value_name = "PATH")]
    adapter: PathBuf,

    /// The ledger holding the adapter's train row (`tools/job_lora_run.py` writes it).
    #[arg(long, value_name = "JSONL", requires_all = ["train_run_id", "epoch"])]
    train_ledger: Option<PathBuf>,

    /// The train row's run_id.
    #[arg(long, value_name = "ID", requires = "train_ledger")]
    train_run_id: Option<String>,

    /// The epoch whose adapter is merged (its entry in the row's `adapters`).
    #[arg(long, value_name = "N", requires = "train_ledger")]
    epoch: Option<u32>,

    /// A checkpoint export's manifest (`qd-export-checkpoint`): the pins are its, and the merge
    /// re-checks them and the adapter's D17 data against it. Not with a train row.
    #[arg(
        long,
        value_name = "JSON",
        requires = "export_manifest_sha256",
        conflicts_with = "train_ledger"
    )]
    export_manifest: Option<PathBuf>,

    /// The export manifest's sha256 (64 hex, lower case).
    #[arg(long, value_name = "HEX", requires = "export_manifest")]
    export_manifest_sha256: Option<String>,

    /// The base shard's sha256 (64 hex, lower case).
    #[arg(long, value_name = "HEX")]
    base_sha256: Option<String>,

    /// The adapter's sha256 (64 hex, lower case).
    #[arg(long, value_name = "HEX")]
    adapter_sha256: Option<String>,

    /// The LoRA rank every factor pair must have.
    #[arg(long, value_name = "N")]
    rank: Option<usize>,

    /// LoRA alpha; the scaling is alpha / rank.
    #[arg(long, value_name = "N")]
    alpha: Option<u32>,

    /// An arm registration (`lappi-arm-registration.v1`): the base must be the arm's, and an
    /// adapter without the export's identity header is refused for a non-source arm.
    #[arg(long, value_name = "JSON", requires = "arm")]
    registration: Option<PathBuf>,

    /// The registered arm the merge is bound to.
    #[arg(long, value_name = "ID", requires = "registration")]
    arm: Option<String>,

    /// The merged snapshot directory to create. It must not exist.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
}

fn request(cli: Cli) -> Result<MergeRequest, Refusal> {
    let given = GivenPins {
        base_sha256: cli.base_sha256,
        adapter_sha256: cli.adapter_sha256,
        rank: cli.rank,
        alpha: cli.alpha,
    };
    let export = match (cli.export_manifest, cli.export_manifest_sha256) {
        (Some(path), Some(sha256)) => Some(ExportManifestRef { path, sha256 }),
        _ => None,
    };
    let (pins, pins_from) = match (cli.train_ledger, cli.train_run_id, cli.epoch, export) {
        (Some(ledger), Some(run_id), Some(epoch), None) => {
            let row = read_train_row(&ledger, &run_id)?;
            let from_row = pins_from_train_row(&row, epoch)?;
            (
                given.resolve(Some(&from_row))?,
                Some(PinSource::TrainRow(TrainRowRef {
                    ledger,
                    run_id,
                    epoch,
                })),
            )
        }
        (None, None, None, Some(m)) => {
            let p = read_export_pins(&m)?;
            let from_export = AdapterPins {
                base_sha256: p.base_sha256,
                adapter_sha256: p.adapter_sha256,
                rank: p.rank,
                alpha: p.alpha,
            };
            (
                given.resolve(Some(&from_export))?,
                Some(PinSource::ExportManifest(m)),
            )
        }
        (None, None, None, None) => (given.resolve(None)?, None),
        _ => {
            return Err(Refusal::new(
                RefusalKind::Adapter,
                "the pins come from a train row or an export manifest, never both",
            ));
        }
    };
    Ok(MergeRequest {
        base_snapshot: cli.base_snapshot,
        base_sha256: pins.base_sha256,
        adapter: cli.adapter,
        adapter_sha256: pins.adapter_sha256,
        rank: pins.rank,
        alpha: pins.alpha,
        pins_from,
        arm: match (cli.registration, cli.arm) {
            (Some(registration), Some(arm)) => {
                Some(qd_export::identity::ArmSelection { registration, arm })
            }
            _ => None,
        },
        out: cli.out,
    })
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match request(cli).and_then(|req| merge_lora(&req)) {
        Ok(s) => {
            println!("merged snapshot: {}", s.out.display());
            println!(
                "rank {} alpha {} scaling {}: {} tensors merged, {} copied",
                s.rank,
                s.alpha,
                s.scaling,
                s.merged.len(),
                s.copied
            );
            let worst = s
                .merged
                .iter()
                .max_by(|a, b| a.delta_rel_l2_error.total_cmp(&b.delta_rel_l2_error));
            let mean = if s.merged.is_empty() {
                0.0
            } else {
                s.merged.iter().map(|m| m.delta_rel_l2_error).sum::<f64>() / s.merged.len() as f64
            };
            println!("update lost to the output dtype (relative L2): mean {mean:.4}");
            if let Some(m) = worst {
                println!("  worst {:.4} on {}", m.delta_rel_l2_error, m.name);
            }
            println!("base safetensors sha256: {}", s.base_safetensors_sha256);
            println!("adapter sha256: {}", s.adapter_sha256);
            println!("{}  model.safetensors", s.model_sha256);
            for (name, sha) in &s.files {
                println!("{sha}  {name}");
            }
            match &s.d17 {
                Some(d) => {
                    println!("{}  d17.safetensors", d.file_sha256);
                    println!(
                        "d17: [17, {}] F32, data sha256 {} (named in the tower's header)",
                        d.hidden, d.content_sha256
                    );
                }
                None => println!("d17: none (the adapter carries no d17.delta)"),
            }
            println!(
                "release manifest: release_manifest.json (qd-lora-merged-release.v1), verified"
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("qd-merge-lora: refused: {e}");
            if e.kind == RefusalKind::Io {
                ExitCode::from(1)
            } else {
                ExitCode::from(2)
            }
        }
    }
}
