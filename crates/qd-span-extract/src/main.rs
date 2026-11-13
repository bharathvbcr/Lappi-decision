//! `qd-span-extract extract` caches span features on the ojas tower. `posting-extract` caches
//! one final-norm vector per rendered job posting. `compare` and `ready` judge an ojas cache
//! against a torch cache under a pre-registration's thresholds.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use qd_span_extract::cache::Cache;
use qd_span_extract::compare::{Bounds, compare};
use qd_span_extract::heads;
use qd_span_extract::posting::PostingCache;
use qd_span_extract::ready::{self, run_ready};

#[derive(Parser)]
#[command(about = "Span features of a Lappi tower on ojas's Metal forward")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Cache span features of the averaged tower over the reference cache's rows.
    Extract {
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        split: String,
        /// The torch cache whose row order this pass takes.
        #[arg(long)]
        reference: PathBuf,
        /// An evenly strided subset of the reference order, this many rows.
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        out: PathBuf,
        /// The data-snapshot manifest the shard set was built from.
        #[arg(long)]
        manifest: PathBuf,
        /// The qd_data sources the shard header's fingerprint is checked against.
        #[arg(long)]
        qd_data: PathBuf,
        /// The backbone snapshot's config.json.
        #[arg(long)]
        config: PathBuf,
        #[arg(long, default_value_t = 8192)]
        batch_tokens: usize,
        #[arg(long, default_value_t = 32)]
        max_rows: usize,
        /// Cap on Metal device allocations, GiB.
        #[arg(long, default_value_t = 20)]
        device_gib: u64,
        /// Cap on host tensors the load stages, GiB.
        #[arg(long, default_value_t = 12)]
        host_gib: u64,
        /// Admit a data-snapshot manifest whose status is not_run, deliberately (the shard
        /// door's allow_not_run_snapshot). Recorded in the cache's layout identity.
        #[arg(long)]
        allow_not_run_snapshot: bool,
    },
    /// Compare an ojas cache with a torch cache; writes a JSON report and exits 0 only on pass.
    Compare {
        #[arg(long)]
        ours: PathBuf,
        #[arg(long)]
        theirs: PathBuf,
        /// The parity pre-registration holding the thresholds.
        #[arg(long)]
        parity_prereg: PathBuf,
        /// The campaign pre-registration naming the averaged tower and seed 1's checkpoint, for
        /// the decode-port check. Without it that check is not run.
        #[arg(long)]
        heads_prereg: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Judge posting features against a torch cache. Thresholds come from the pre-registration.
    /// There is no flag for a relative-L2 bound, an agreement floor, or a row floor.
    Ready {
        #[arg(long)]
        ours: PathBuf,
        #[arg(long)]
        theirs: PathBuf,
        /// The span parity pre-registration. Its tower relative-L2 bound is the only threshold.
        #[arg(long)]
        parity_prereg: PathBuf,
        /// `upstream.lock.json`. The ojas sha must equal `ojas.revision`.
        #[arg(long)]
        lock: PathBuf,
        /// The ojas revision the features were extracted with.
        #[arg(long)]
        ojas_sha: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// One final-norm vector per rendered job posting. Writes the posting cache.
    /// There is no flag for a relative-L2 bound, an agreement floor, or a row floor.
    PostingExtract {
        /// Job-event snapshot jsonl.
        #[arg(long)]
        snapshot: PathBuf,
        /// The backbone snapshot's config.json.
        #[arg(long)]
        config: PathBuf,
        /// The text tower's safetensors shard.
        #[arg(long)]
        weights: PathBuf,
        /// tokenizer.json. Encoded with no BOS/EOS.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Strided postings to write. A ready pass still requires at least 500 compared rows.
        #[arg(long)]
        limit: usize,
        #[arg(long)]
        out: PathBuf,
        /// The ojas checkout this binary was compiled against.
        #[arg(long)]
        ojas_checkout: PathBuf,
        #[arg(long, default_value_t = 8192)]
        batch_tokens: usize,
        #[arg(long, default_value_t = 8)]
        max_rows: usize,
        /// Cap on Metal device allocations, GiB.
        #[arg(long, default_value_t = 20)]
        device_gib: u64,
        /// Cap on host tensors the load stages, GiB.
        #[arg(long, default_value_t = 12)]
        host_gib: u64,
    },
}

fn gib(n: u64) -> Result<u64, String> {
    n.checked_mul(1 << 30)
        .filter(|&b| b > 0)
        .ok_or(format!("{n} GiB"))
}

fn run(cli: Cli) -> Result<bool, String> {
    match cli.cmd {
        #[cfg(target_os = "macos")]
        Cmd::Extract {
            prereg,
            split,
            reference,
            limit,
            out,
            manifest,
            qd_data,
            config,
            batch_tokens,
            max_rows,
            device_gib,
            host_gib,
            allow_not_run_snapshot,
        } => {
            let a = qd_span_extract::extract::ExtractArgs {
                prereg,
                split,
                reference,
                limit,
                out,
                manifest,
                qd_data,
                config,
                batch_tokens,
                max_rows,
                device_bytes: gib(device_gib)?,
                host_bytes: gib(host_gib)?,
                allow_not_run_snapshot,
            };
            qd_span_extract::extract::run(&a)?;
            Ok(true)
        }
        #[cfg(not(target_os = "macos"))]
        Cmd::Extract { .. } => Err("extract needs Metal: macOS only".into()),
        Cmd::Compare {
            ours,
            theirs,
            parity_prereg,
            heads_prereg,
            out,
        } => {
            let pre: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&parity_prereg)
                    .map_err(|e| format!("{}: {e}", parity_prereg.display()))?,
            )
            .map_err(|e| e.to_string())?;
            let bounds = Bounds::from_prereg(&pre)?;
            let (ours, theirs) = (Cache::open(&ours)?, Cache::open(&theirs)?);
            let loaded = match heads_prereg {
                None => None,
                Some(p) => {
                    let v: serde_json::Value = serde_json::from_str(
                        &std::fs::read_to_string(&p)
                            .map_err(|e| format!("{}: {e}", p.display()))?,
                    )
                    .map_err(|e| e.to_string())?;
                    let path = |k: &str| {
                        v["inputs"][k]["path"]
                            .as_str()
                            .map(PathBuf::from)
                            .ok_or(format!("{}: no inputs.{k}.path", p.display()))
                    };
                    let avg = path("averaged_tower")?;
                    let file = qd_export::safetensors::SafeTensorsFile::open(&avg)
                        .map_err(|e| format!("{}: {e}", avg.display()))?;
                    let a0 = heads::averaged_head(&file, &avg.display().to_string(), ours.hidden)?;
                    let (a1, _) =
                        heads::checkpoint_head(&path("seed1_checkpoint")?, 1, ours.hidden)?;
                    Some((a0, a1))
                }
            };
            let report = compare(&ours, &theirs, loaded.as_ref().map(|(a, b)| (a, b)), bounds)?;
            let mut report = report;
            report["parity_prereg"] = serde_json::json!(parity_prereg.display().to_string());
            std::fs::write(
                &out,
                format!(
                    "{}\n",
                    serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                ),
            )
            .map_err(|e| format!("{}: {e}", out.display()))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
            Ok(report["verdict"] == "pass")
        }
        Cmd::Ready {
            ours,
            theirs,
            parity_prereg,
            lock,
            ojas_sha,
            out,
        } => {
            let pre: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&parity_prereg)
                    .map_err(|e| format!("{}: {e}", parity_prereg.display()))?,
            )
            .map_err(|e| e.to_string())?;
            let lock_v: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&lock).map_err(|e| format!("{}: {e}", lock.display()))?,
            )
            .map_err(|e| e.to_string())?;
            let revision = ready::lock_revision(&lock_v)?.to_owned();
            let report = run_ready(
                &PostingCache::open(&ours)?,
                &PostingCache::open(&theirs)?,
                &pre,
                &revision,
                &ojas_sha,
                None,
            )?;
            std::fs::write(
                &out,
                format!(
                    "{}\n",
                    serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                ),
            )
            .map_err(|e| format!("{}: {e}", out.display()))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
            Ok(report["verdict"] == "pass")
        }
        #[cfg(target_os = "macos")]
        Cmd::PostingExtract {
            snapshot,
            config,
            weights,
            tokenizer,
            limit,
            out,
            ojas_checkout,
            batch_tokens,
            max_rows,
            device_gib,
            host_gib,
        } => {
            let a = qd_span_extract::posting_forward::PostingExtractArgs {
                snapshot,
                config,
                weights,
                tokenizer,
                limit,
                out,
                ojas_checkout,
                batch_tokens,
                max_rows,
                device_bytes: gib(device_gib)?,
                host_bytes: gib(host_gib)?,
            };
            qd_span_extract::posting_forward::run(&a)?;
            Ok(true)
        }
        #[cfg(not(target_os = "macos"))]
        Cmd::PostingExtract { .. } => Err("posting extract needs Metal: macOS only".into()),
    }
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("qd-span-extract: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_has_no_threshold_flag() {
        for flag in [
            "--threshold",
            "--max-rel-l2",
            "--max-row-rel-l2",
            "--min-agreement",
            "--min-rows",
        ] {
            let err = match Cli::try_parse_from([
                "qd-span-extract",
                "ready",
                flag,
                "1",
                "--ours",
                "a",
                "--theirs",
                "b",
                "--parity-prereg",
                "c",
                "--lock",
                "d",
                "--ojas-sha",
                "e",
                "--out",
                "f",
            ]) {
                Err(e) => e,
                Ok(_) => panic!("{flag} was accepted"),
            };
            let text = err.to_string();
            assert!(
                text.contains("unexpected") || text.contains("unrecognized"),
                "{flag}: {text}"
            );
        }
    }

    #[test]
    fn posting_extract_has_no_threshold_flag() {
        for flag in ["--threshold", "--max-rel-l2", "--min-rows"] {
            let err = match Cli::try_parse_from([
                "qd-span-extract",
                "posting-extract",
                flag,
                "1",
                "--snapshot",
                "a",
                "--config",
                "b",
                "--weights",
                "c",
                "--tokenizer",
                "d",
                "--limit",
                "500",
                "--out",
                "e",
                "--ojas-checkout",
                "f",
            ]) {
                Err(e) => e,
                Ok(_) => panic!("{flag} was accepted"),
            };
            let text = err.to_string();
            assert!(
                text.contains("unexpected") || text.contains("unrecognized"),
                "{flag}: {text}"
            );
        }
    }
}
