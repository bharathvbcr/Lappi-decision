//! `qd-export` — write a release directory from an averaged checkpoint.
//!
//! ```text
//! qd-export --source AVG.safetensors --base-snapshot SNAP --tokenizer-sha256 HEX \
//!           --expect-vocab-size 248320 --train-manifest TRAIN.json --out RELEASE \
//!           [--calibration TABLE.json] [--source-manifest AVG.safetensors.manifest.json] \
//!           [--allow-extra NAME=REASON]... [--averaged-head-preregistration PATH --ft-ledger PATH] \
//!           [--adapter-visibility public|private]
//! ```
//!
//! Exit codes: 0 a release was written; 2 the export was refused (nothing is left behind);
//! 1 the filesystem failed.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use qd_export::{
    AdapterVisibility, AllowedExtra, ExcludedFamily, ExportRequest, RefusalKind, export,
};

#[derive(Parser, Debug)]
#[command(
    name = "qd-export",
    version,
    about = "Export an averaged tower.*/span_head.* checkpoint to the release directory qd-metal loads"
)]
struct Cli {
    /// The averaged checkpoint written by tools/ckpt_average.py.
    #[arg(long, value_name = "PATH")]
    source: PathBuf,

    /// Its manifest. Defaults to <source>.manifest.json, where ckpt_average writes it.
    #[arg(long, value_name = "PATH")]
    source_manifest: Option<PathBuf>,

    /// The base model snapshot (Qwen3.5 hybrid or pure dense Qwen 3): config.json and the four
    /// tokenizer files are copied from it after passing the dense-only architecture gate.
    #[arg(long, value_name = "DIR")]
    base_snapshot: PathBuf,

    /// SHA-256 the snapshot's tokenizer.json must have (hex). It is the tokenizer_hash the
    /// serving backend reports.
    #[arg(long, value_name = "HEX")]
    tokenizer_sha256: String,

    /// The vocabulary the release must have: config.json, the embedding and the source manifest
    /// must all say it (e.g. 248320 for Qwen3.5-2B-Base, 151936 for Qwen3-8B).
    #[arg(long, value_name = "ROWS")]
    expect_vocab_size: usize,

    /// A calibration table (qd_runtime CalibrationTable JSON) to pass through, hash-recorded.
    #[arg(long, value_name = "PATH")]
    calibration: Option<PathBuf>,

    /// The fit's own report for that table (qd-calib-fit report.json). Required with --calibration:
    /// the export is refused unless every (family, slot shape) the train manifest records has an
    /// entry whose recorded check ran and passed.
    #[arg(long, value_name = "PATH")]
    calibration_report: Option<PathBuf>,

    /// Do not admit a trained family, with the reason (recorded in the manifest). The only way
    /// past the calibration gate for a family. Repeatable.
    #[arg(long, value_name = "FAMILY=REASON", value_parser = ExcludedFamily::parse)]
    exclude_family: Vec<ExcludedFamily>,

    /// Why this release has no table. Required, and only allowed, without --calibration.
    #[arg(long, value_name = "TEXT")]
    uncalibrated_reason: Option<String>,

    /// The train split's data manifest the tower was trained from (python/qd_data/manifest.py,
    /// split "train"; data/pool/train.json for v4). Its family set is recorded as
    /// trained_families, and the runtime refuses every other task. Required: a release that
    /// cannot say what it trained admits nothing.
    #[arg(long, value_name = "PATH")]
    train_manifest: PathBuf,

    /// Drop a source tensor the release would not carry, with the reason, e.g.
    /// `tower.rotary_emb.inv_freq=recomputed from config`. Repeatable. Every other extra tensor
    /// is refused.
    #[arg(long, value_name = "NAME=REASON", value_parser = AllowedExtra::parse)]
    allow_extra: Vec<AllowedExtra>,

    /// The pre-registration naming the averaged span head as a primary row
    /// (campaign/v6-averaging-preregistered.json). Without it, an averaged head is exported but
    /// qd-metal will not serve it: a weight average of independently initialised heads is a blend.
    /// Refused unless the source manifest says span_head_source.mode is "averaged".
    #[arg(long, value_name = "PATH")]
    averaged_head_preregistration: Option<PathBuf>,

    /// The ft ledger (JSON lines) holding the completed ft rows named by the source manifest.
    /// Required with --averaged-head-preregistration: the export verifies from the rows'
    /// recipe.span_head_init that every seed shared one head init. When given, it also binds the
    /// train manifest: every ft row the weights came from must record a train_manifest_sha256
    /// equal to the manifest's file sha256 (absent or different is refused). Without it the
    /// release records ledger_binding.verified=false, and qd-release-check fails such a release.
    #[arg(long, value_name = "PATH")]
    ft_ledger: Option<PathBuf>,

    /// Who may receive these weights: `public` or `private`, recorded in the release manifest.
    /// Not stating it records `public`; `private` is only ever what you say here, and is refused
    /// unless the train manifest says `private` too (qd-release-check reads a release as public
    /// unless both do). Gate 4 refuses a public release trained on a BY-SA, research-only or
    /// vani-agreed row.
    #[arg(long, value_name = "public|private", value_parser = parse_visibility, default_value = "public")]
    adapter_visibility: AdapterVisibility,

    /// The release directory to create. It must not exist.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
}

fn parse_visibility(raw: &str) -> Result<AdapterVisibility, String> {
    AdapterVisibility::parse(raw)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let req = ExportRequest {
        source: cli.source,
        source_manifest: cli.source_manifest,
        base_snapshot: cli.base_snapshot,
        tokenizer_sha256: cli.tokenizer_sha256,
        expect_vocab_size: cli.expect_vocab_size,
        calibration: cli.calibration,
        calibration_report: cli.calibration_report,
        exclude_families: cli.exclude_family,
        uncalibrated_reason: cli.uncalibrated_reason,
        train_manifest: cli.train_manifest,
        allow_extra: cli.allow_extra,
        averaged_head_preregistration: cli.averaged_head_preregistration,
        ft_ledger: cli.ft_ledger,
        adapter_visibility: cli.adapter_visibility,
        out: cli.out,
    };
    match export(&req) {
        Ok(s) => {
            println!("release: {}", s.out.display());
            println!(
                "tower: {} tensors rounded to bf16 (round to nearest, ties to even), {} copied",
                s.rounded, s.copied
            );
            for d in &s.dropped {
                println!("dropped: {} ({})", d.name, d.reason);
            }
            println!("weight_hash: {}", s.weight_hash);
            println!("tokenizer_hash: {}", s.tokenizer_hash);
            match &s.calibration_hash {
                Some(h) => println!("calibration_hash: {h}"),
                None => println!("calibration_hash: none (no table passed)"),
            }
            println!("trained_families: {}", s.trained_families.join(", "));
            for (name, sha) in &s.files {
                println!("{sha}  {name}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("qd-export: refused: {e}");
            if e.kind == RefusalKind::Io {
                ExitCode::from(1)
            } else {
                ExitCode::from(2)
            }
        }
    }
}
