//! `qd-train-launch`: unified preflight launcher and portable CI gate runner.
//!
//! Exit codes (native tri-state, never collapsing `NOT_RUN` to `PASS`):
//! - `0`: PASS (or child trainer exited 0)
//! - `1`: FAILED (or child trainer exited non-zero)
//! - `2`: invalid command line
//! - `3`: NOT_RUN (a required gate could not run)

use std::path::PathBuf;
use std::process::ExitCode;

use qd_preflight::launcher::{
    CiConfig, HardwareTarget, TrainLaunchConfig, run_ci_profile, run_preflight_and_attest,
    spawn_trainer,
};
use qd_preflight::pool_policy::RunTarget;
use qd_preflight::train_data::parse_target;

fn usage(msg: &str) -> ExitCode {
    eprintln!("qd-train-launch: {msg}");
    eprintln!(
        "usage:\n  \
         qd-train-launch train --trainer NAME --manifest FILE --shard-dir DIR --prereg FILE \
         --target NAME=FILE [--target ...] [--repo DIR] [--examples FILE] \
         [--run-target mac|cloud|...] [--artifacts FILE] [--hardware-target cuda|mac|cpu] \
         [--min-devices N] [--min-memory-gib F] [--attestation-out FILE] [--trainer-bin PATH] \
         [--ojas-dir DIR] [--pin-lock FILE] [--dry-run] [--json] [-- TRAINER_ARGS...]\n  \
         qd-train-launch ci [--repo DIR] [--gate NAME ...] [--json]"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(sub) = args.first().map(String::as_str) else {
        return usage("expected subcommand `train` or `ci`");
    };
    match sub {
        "train" => run_train(&args[1..]),
        "ci" => run_ci(&args[1..]),
        other => usage(&format!("unknown subcommand {other:?}")),
    }
}

fn run_train(args: &[String]) -> ExitCode {
    let mut trainer: Option<String> = None;
    let mut repo = PathBuf::from(".");
    let mut manifest: Option<PathBuf> = None;
    let mut shard_dir: Option<PathBuf> = None;
    let mut prereg: Option<PathBuf> = None;
    let mut model_config: Option<PathBuf> = None;
    let mut target_manifest: Option<PathBuf> = None;
    let mut target_dir: Option<PathBuf> = None;
    let mut targets: Vec<(String, PathBuf)> = Vec::new();
    let mut examples: Option<PathBuf> = None;
    let mut run_target: Option<RunTarget> = None;
    let mut profile: Option<String> = None;
    let mut policy_path: Option<PathBuf> = None;
    let mut artifacts: Option<PathBuf> = None;
    let mut min_devices: usize = 1;
    let mut min_memory_gib: Option<f64> = None;
    let mut hardware_target: Option<HardwareTarget> = None;
    let mut attestation_out: Option<PathBuf> = None;
    let mut trainer_bin: Option<PathBuf> = None;
    let mut ojas_dir: Option<PathBuf> = None;
    let mut pin_lock: Option<PathBuf> = None;
    let mut dry_run = false;
    let mut json_out = false;
    let mut trainer_args: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--" {
            trainer_args = args[i + 1..].to_vec();
            break;
        }
        match flag {
            "--dry-run" => {
                dry_run = true;
                i += 1;
                continue;
            }
            "--json" => {
                json_out = true;
                i += 1;
                continue;
            }
            _ => {}
        }
        let Some(val) = args.get(i + 1) else {
            return usage(&format!("{flag} needs a value"));
        };
        match flag {
            "--trainer" => trainer = Some(val.clone()),
            "--repo" => repo = PathBuf::from(val),
            "--manifest" => manifest = Some(PathBuf::from(val)),
            "--shard-dir" => shard_dir = Some(PathBuf::from(val)),
            "--prereg" => prereg = Some(PathBuf::from(val)),
            "--model-config" => model_config = Some(PathBuf::from(val)),
            "--target-manifest" => target_manifest = Some(PathBuf::from(val)),
            "--target-dir" => target_dir = Some(PathBuf::from(val)),
            "--target" => match parse_target(val) {
                Ok(t) => targets.push(t),
                Err(e) => return usage(&e),
            },
            "--examples" => examples = Some(PathBuf::from(val)),
            "--run-target" => match RunTarget::parse(val) {
                Ok(rt) => run_target = Some(rt),
                Err(e) => return usage(&e.to_string()),
            },
            "--profile" => profile = Some(val.clone()),
            "--policy" => policy_path = Some(PathBuf::from(val)),
            "--artifacts" => artifacts = Some(PathBuf::from(val)),
            "--min-devices" => match val.parse() {
                Ok(n) => min_devices = n,
                Err(e) => return usage(&format!("--min-devices {val:?}: {e}")),
            },
            "--min-memory-gib" => match val.parse() {
                Ok(v) => min_memory_gib = Some(v),
                Err(e) => return usage(&format!("--min-memory-gib {val:?}: {e}")),
            },
            "--hardware-target" => match HardwareTarget::parse(val) {
                Ok(h) => hardware_target = Some(h),
                Err(e) => return usage(&e),
            },
            "--attestation-out" => attestation_out = Some(PathBuf::from(val)),
            "--trainer-bin" => trainer_bin = Some(PathBuf::from(val)),
            "--ojas-dir" => ojas_dir = Some(PathBuf::from(val)),
            "--pin-lock" => pin_lock = Some(PathBuf::from(val)),
            other => return usage(&format!("unknown argument {other:?}")),
        }
        i += 2;
    }

    let Some(trainer) = trainer else {
        return usage("--trainer is required");
    };
    let Some(manifest) = manifest else {
        return usage("--manifest is required");
    };
    let Some(shard_dir) = shard_dir else {
        return usage("--shard-dir is required");
    };
    let Some(prereg) = prereg else {
        return usage("--prereg is required");
    };
    let hw = hardware_target.unwrap_or(match run_target {
        Some(RunTarget::Mac) => HardwareTarget::Mac,
        _ => HardwareTarget::Cuda,
    });
    let attestation_out = attestation_out.unwrap_or_else(|| {
        std::env::temp_dir().join(format!(
            "qd-preflight-attestation-{}-{}.json",
            trainer,
            std::process::id()
        ))
    });

    let cfg = TrainLaunchConfig {
        trainer,
        repo,
        manifest,
        shard_dir,
        prereg,
        model_config,
        target_manifest,
        target_dir,
        targets,
        examples,
        run_target,
        profile,
        policy_path,
        artifacts,
        min_devices,
        min_memory_gib,
        hardware_target: hw,
        attestation_out: attestation_out.clone(),
        trainer_bin,
        trainer_args,
        dry_run,
        ojas_dir,
        pin_lock,
    };

    let outcome = run_preflight_and_attest(&cfg);
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&outcome).unwrap_or_default()
        );
    } else {
        for (name, state) in &outcome.gates {
            println!("{name:12} {state:?}");
        }
        if let Some(digest) = &outcome.attestation_sha256 {
            println!("ATTESTATION_SHA256: {digest}");
        }
        println!(
            "RESULT: {}",
            match outcome.exit_code {
                0 => "PASS",
                3 => "NOT_RUN",
                _ => "FAILED",
            }
        );
    }

    if outcome.exit_code != 0 {
        return ExitCode::from(outcome.exit_code);
    }
    if cfg.dry_run {
        return ExitCode::SUCCESS;
    }

    match spawn_trainer(&cfg, &attestation_out) {
        Ok(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        Err(e) => {
            eprintln!("qd-train-launch: {e}");
            ExitCode::from(1)
        }
    }
}

fn run_ci(args: &[String]) -> ExitCode {
    let mut repo = PathBuf::from(".");
    let mut gates = Vec::new();
    let mut json_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json_out = true;
                i += 1;
            }
            "--repo" => {
                let Some(val) = args.get(i + 1) else {
                    return usage("--repo needs a value");
                };
                repo = PathBuf::from(val);
                i += 2;
            }
            "--gate" => {
                let Some(val) = args.get(i + 1) else {
                    return usage("--gate needs a value");
                };
                gates.push(val.clone());
                i += 2;
            }
            other => return usage(&format!("unknown ci argument {other:?}")),
        }
    }
    let report = run_ci_profile(&CiConfig { repo, gates });
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        for (name, state) in &report.gates {
            println!("{name:14} {state:?}");
        }
        println!(
            "RESULT: {}",
            match report.exit_code {
                0 => "PASS",
                3 => "NOT_RUN",
                _ => "FAILED",
            }
        );
    }
    ExitCode::from(report.exit_code)
}
