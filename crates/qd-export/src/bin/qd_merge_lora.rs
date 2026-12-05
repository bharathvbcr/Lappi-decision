//! `qd-merge-lora` — a base snapshot plus one LoRA adapter -> a snapshot whose target linears hold
//! the adapter folded in (`qd_export::lora_merge`).
//!
//! ```text
//! qd-merge-lora --base-snapshot SNAPSHOT --adapter adapter-epoch3.safetensors \
//!               --adapter-sha256 HEX --alpha 16 --out MERGED
//! ```
//!
//! Exit codes: 0 written; 2 refused (nothing is left behind); 1 the filesystem failed.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use qd_export::RefusalKind;
use qd_export::lora_merge::{MergeRequest, merge_lora};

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

    /// The adapter's sha256 (64 hex, lower case), as its ledger row records it.
    #[arg(long, value_name = "HEX")]
    adapter_sha256: String,

    /// LoRA alpha; the scaling is alpha / rank. The trainer's is 16 (qd_train.lora.LORA_ALPHA).
    #[arg(long, value_name = "N")]
    alpha: u32,

    /// The merged snapshot directory to create. It must not exist.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let req = MergeRequest {
        base_snapshot: cli.base_snapshot,
        adapter: cli.adapter,
        adapter_sha256: cli.adapter_sha256,
        alpha: cli.alpha,
        out: cli.out,
    };
    match merge_lora(&req) {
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
