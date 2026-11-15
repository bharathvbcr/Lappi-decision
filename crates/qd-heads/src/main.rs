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
    /// Arm d: zero-shot first-letter option logits on Qwen3.5-2B-Base for one split, once.
    /// `--split test` is refused until the frozen row names this binary. Prints counts only.
    ZeroShot {
        #[arg(long)]
        split: String,
        /// vani_header_verified or bare_unverified; held to the files under <build-root>/arm-d.
        #[arg(long)]
        context_branch: String,
        /// The 2B snapshot directory (config.json, tokenizer.json, the one weights file).
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
    },
    /// Arm a on val, once: the agreed pool's majority floor per slot (the regex floor is
    /// not_run). Reads no feature cache. Prints the ledger row kinds only.
    Floors {
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
    },
    /// Arm a's frozen row (step 11), from this binary's four val rows.
    FloorsFreeze {
        #[arg(long)]
        ledger: PathBuf,
    },
    /// Arm d's frozen row (step 11), from this binary's four val rows.
    ZeroShotFreeze {
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
    },
    /// Arm d's bridge: posting-features in this binary on the cap-rows fixture and the 2B val
    /// lines, compared by vec.f32 sha256 with B2's caches; writes the arm-d bridge row.
    BridgeFeatures {
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        build_root: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        prereg: PathBuf,
        #[arg(long)]
        ojas_checkout: PathBuf,
        #[arg(long)]
        tessl_checkout: PathBuf,
    },
    /// The 17 letter ids and their tied embedding rows (f32, little-endian) for the torch
    /// oracle check. Model weights only: nothing private.
    LetterRows {
        #[arg(long)]
        snapshot: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

#[cfg(target_os = "macos")]
fn tower_args(snap: &qd_heads::arm_d::Snapshot) -> qd_span_extract::posting_forward::TowerArgs<'_> {
    use qd_heads::zero_shot::{BATCH_TOKENS, DEVICE_GIB, HOST_GIB, MAX_ROWS};
    qd_span_extract::posting_forward::TowerArgs {
        config: &snap.config,
        weights: &snap.weights,
        batch_tokens: BATCH_TOKENS,
        max_rows: MAX_ROWS,
        device_bytes: DEVICE_GIB << 30,
        host_bytes: HOST_GIB << 30,
    }
}

#[cfg(target_os = "macos")]
fn features_row(ledger: &std::path::Path) -> Result<serde_json::Value, String> {
    let rows = qd_heads::gate::read_ledger(ledger).map_err(|r| r.to_string())?;
    let val: Vec<&serde_json::Value> = rows
        .iter()
        .filter(|r| r["kind"] == "job-model-j4-features-2b" && r["split"] == "val")
        .collect();
    match val.as_slice() {
        [r] => Ok((*r).clone()),
        other => Err(format!(
            "{} 2B val features rows; exactly one is required",
            other.len()
        )),
    }
}

#[cfg(target_os = "macos")]
fn zero_shot(
    split: &str,
    context_branch: &str,
    snapshot: &std::path::Path,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
) -> Result<(), String> {
    use qd_heads::arm_d::{Inputs, Model, Snapshot, Split, run};
    let snap = Snapshot::in_dir(snapshot);
    let split = Split::parse(split)?;
    let repo = prereg
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("--prereg is not campaign/<file> in a repo")?;
    let code_commit = qd_heads::clean_head(repo)?;
    let exe = qd_heads::run::current_exe_sha256()?;
    let t = tower_args(&snap);
    let forward = |rows: &[&[u32]]| qd_span_extract::posting_forward::forward_last(&t, rows);
    let letter = |prefix: &str, ids: &[u32], hidden: usize| {
        qd_heads::zero_shot::letter_rows(&snap.weights, prefix, ids, hidden)
    };
    let rows = run(
        &Inputs {
            build_root,
            ledger,
            prereg,
            snapshot: &snap,
            split,
            context_branch,
        },
        &Model {
            forward: &forward,
            rows: &letter,
        },
        &exe,
        &code_commit,
    )?;
    let kinds: Vec<&str> = rows.iter().filter_map(|r| r["kind"].as_str()).collect();
    println!("arm d {}: wrote {}", split.name(), kinds.join(", "));
    Ok(())
}

#[cfg(target_os = "macos")]
fn bridge_features(
    snapshot: &std::path::Path,
    build_root: &std::path::Path,
    ledger: &std::path::Path,
    prereg: &std::path::Path,
    ojas: &std::path::Path,
    tessl: &std::path::Path,
) -> Result<(), String> {
    use std::collections::BTreeMap;

    use qd_span_extract::posting_features::{FeaturesArgs, Split, TextSource, run};
    let snap = qd_heads::arm_d::Snapshot::in_dir(snapshot);
    let rows = qd_heads::gate::read_ledger(ledger).map_err(|r| r.to_string())?;
    if rows
        .iter()
        .any(|r| r["kind"] == qd_heads::zero_shot::BRIDGE_KIND)
    {
        return Err("an arm d bridge row exists".into());
    }
    let feat = features_row(ledger)?;
    let b2 = feat["build"]["binary_sha256"]
        .as_str()
        .ok_or("the 2B val features row names no binary")?
        .to_owned();
    let prereg_v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(prereg).map_err(|e| format!("--prereg: {e}"))?)
            .map_err(|e| format!("--prereg: {e}"))?;
    let cap_report =
        prereg_v["amendment_2026_11_14_j4_cap_parity"]["rows"]["pins"]["report_json_sha256"]
            .as_str()
            .ok_or("no cap-rows report pin")?
            .to_owned();
    let pairs_report = feat["identity"]["report_sha256"]
        .as_str()
        .ok_or("the 2B val features row names no report")?
        .to_owned();
    let repo = prereg
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("--prereg is not campaign/<file> in a repo")?;
    let code_commit = qd_heads::clean_head(repo)?;
    let exe = qd_heads::run::current_exe_sha256()?;
    let feats = build_root.join("features").join("2b");
    let out = feats.join("arm-d-bridge");
    if out.exists() {
        return Err(format!("{} exists; look at it first", out.display()));
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut ours = BTreeMap::new();
    let mut theirs = BTreeMap::new();
    for (name, split, input, report) in [
        (
            "cap-parity",
            Split::Train,
            build_root.join("cap-rows"),
            cap_report.as_str(),
        ),
        (
            "val",
            Split::Val,
            build_root.join("pairs"),
            pairs_report.as_str(),
        ),
    ] {
        let dir = out.join(name);
        let summary = run(&FeaturesArgs {
            split,
            source: TextSource::Real,
            input_dir: &input,
            report_sha256: report,
            tokenizer: &snap.tokenizer,
            tower: tower_args(&snap),
            ojas_checkout: ojas,
            tessl_checkout: tessl,
            out_dir: &dir,
        })?;
        println!("bridge {name}: {summary}");
        ours.insert(name.to_owned(), dir);
        theirs.insert(name.to_owned(), feats.join(name));
    }
    let mut row = qd_heads::arm_d::bridge_row(&ours, &theirs, &exe, &b2)?;
    row["code_commit"] = serde_json::json!(code_commit);
    qd_heads::run::append_row(ledger, &row)?;
    println!("bridge verdict {}", row["verdict"].as_str().unwrap_or(""));
    Ok(())
}

#[cfg(target_os = "macos")]
fn letter_rows_export(
    snapshot: &std::path::Path,
    ledger: &std::path::Path,
    out: &std::path::Path,
) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let snap = qd_heads::arm_d::Snapshot::in_dir(snapshot);
    if out.exists() {
        return Err(format!("{} exists", out.display()));
    }
    let feat = features_row(ledger)?;
    let prefix = feat["identity"]["tower_prefix"]
        .as_str()
        .ok_or("the 2B val features row names no tower prefix")?;
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&snap.config).map_err(|e| format!("config: {e}"))?)
            .map_err(|e| format!("config: {e}"))?;
    let hidden = config["text_config"]["hidden_size"]
        .as_u64()
        .or_else(|| config["hidden_size"].as_u64())
        .ok_or("the config states no hidden_size")? as usize;
    let tok = tokenizers::Tokenizer::from_file(&snap.tokenizer)
        .map_err(|_| "the tokenizer does not load".to_owned())?;
    let ids = qd_heads::zero_shot::letter_ids(&tok)?;
    let rows = qd_heads::zero_shot::letter_rows(&snap.weights, prefix, &ids, hidden)?;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut bytes = Vec::with_capacity(rows.len() * hidden * 4);
    for r in &rows {
        for x in r {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    }
    let meta = serde_json::json!({"format": "qd-j4-arm-d-letter-rows.v1", "letters": "ABCDEFGHIJKLMNOPZ",
        "ids": ids, "hidden": hidden, "tensor": format!("{prefix}embed_tokens.weight"),
        "weights_sha256": feat["identity"]["weights_sha256"],
        "binary_sha256": qd_heads::run::current_exe_sha256()?});
    for (name, body) in [
        ("rows.f32", bytes),
        ("meta.json", format!("{meta}\n").into_bytes()),
    ] {
        let p = out.join(name);
        std::fs::write(&p, body).map_err(|e| format!("{}: {e}", p.display()))?;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o444))
            .map_err(|e| format!("{}: {e}", p.display()))?;
    }
    println!("letter rows: {} ids, hidden {hidden}", ids.len());
    Ok(())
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
        #[cfg(target_os = "macos")]
        Cmd::ZeroShot {
            split,
            context_branch,
            snapshot,
            build_root,
            ledger,
            prereg,
        } => zero_shot(
            &split,
            &context_branch,
            &snapshot,
            &build_root,
            &ledger,
            &prereg,
        ),
        #[cfg(target_os = "macos")]
        Cmd::ZeroShotFreeze { build_root, ledger } => qd_heads::run::current_exe_sha256()
            .and_then(|exe| qd_heads::arm_d::freeze(&ledger, &build_root, &exe))
            .map(|_| println!("arm d frozen row written")),
        #[cfg(target_os = "macos")]
        Cmd::BridgeFeatures {
            snapshot,
            build_root,
            ledger,
            prereg,
            ojas_checkout,
            tessl_checkout,
        } => bridge_features(
            &snapshot,
            &build_root,
            &ledger,
            &prereg,
            &ojas_checkout,
            &tessl_checkout,
        ),
        #[cfg(target_os = "macos")]
        Cmd::LetterRows {
            snapshot,
            ledger,
            out,
        } => letter_rows_export(&snapshot, &ledger, &out),
        #[cfg(target_os = "macos")]
        Cmd::Floors {
            build_root,
            ledger,
            prereg,
        } => (|| {
            let repo = prereg
                .parent()
                .and_then(std::path::Path::parent)
                .ok_or("--prereg is not campaign/<file> in a repo")?;
            let code_commit = qd_heads::clean_head(repo)?;
            let exe = qd_heads::run::current_exe_sha256()?;
            let rows = qd_heads::floors::run_val(
                &qd_heads::floors::Inputs {
                    build_root: &build_root,
                    ledger: &ledger,
                    prereg: &prereg,
                },
                &exe,
                &code_commit,
            )?;
            println!(
                "arm a val: wrote {} {} rows; {}",
                rows.len(),
                qd_heads::floors::VAL_KIND,
                qd_heads::floors::REGEX_FLOOR
            );
            Ok(())
        })(),
        #[cfg(target_os = "macos")]
        Cmd::FloorsFreeze { ledger } => qd_heads::run::current_exe_sha256()
            .and_then(|exe| qd_heads::floors::freeze(&ledger, &exe))
            .map(|_| println!("arm a frozen row written")),
        #[cfg(not(target_os = "macos"))]
        Cmd::Floors { .. } | Cmd::FloorsFreeze { .. } => Err("qd-heads runs on macOS only".into()),
        #[cfg(not(target_os = "macos"))]
        Cmd::ZeroShot { .. }
        | Cmd::ZeroShotFreeze { .. }
        | Cmd::BridgeFeatures { .. }
        | Cmd::LetterRows { .. } => Err("qd-heads runs on macOS only".into()),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("qd-heads: {e}");
            ExitCode::from(2)
        }
    }
}
