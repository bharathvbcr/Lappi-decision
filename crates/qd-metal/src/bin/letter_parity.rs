//! The letter-parity comparator: one arm's letter logits against a reference arm's on the same rows,
//! with the definitions on [`qd_metal::letter_rows::ParityStats`], and an optional ledger row.
//!
//! ```text
//! qd-metal-letter-parity --arm-index <A.index.json> --arm-logits <A.logits.f32> [--arm-sha256 <hex>] \
//!     --ref-index <index.json> --ref-logits <logits.f32> --ref-sha256 <hex> \
//!     [--run-summary <json the letter-logits harness printed>] [--letters-bin <path>] \
//!     [--ledger ledger/<name>.jsonl --label <text>]
//! ```
//!
//! CPU only: it reads two logits files and prints one JSON object. With `--ledger` it appends that
//! object as one chained flat line through [`qd_train::ledger::append_flat`] (the lock, O_APPEND,
//! fsync and `prev_row_hash` have one owner) to a `ledger/*.jsonl` file that is not `runs.jsonl`
//! and not a qd-metal or trainer ledger. Exit 0 printed (and appended), 2 refused.

#[cfg(target_os = "macos")]
mod metal {
    use std::path::{Path, PathBuf};
    use std::process::ExitCode;
    use std::time::SystemTime;

    use qd_metal::letter_rows::{compare_arms, read_arm};
    use serde_json::{Value, json};

    struct Args {
        arm_index: PathBuf,
        arm_logits: PathBuf,
        arm_sha256: Option<String>,
        ref_index: PathBuf,
        ref_logits: PathBuf,
        ref_sha256: String,
        run_summary: Option<PathBuf>,
        letters_bin: Option<PathBuf>,
        ledger: Option<PathBuf>,
        label: Option<String>,
    }

    const KNOWN: [&str; 10] = [
        "--arm-index",
        "--arm-logits",
        "--arm-sha256",
        "--ref-index",
        "--ref-logits",
        "--ref-sha256",
        "--run-summary",
        "--letters-bin",
        "--ledger",
        "--label",
    ];
    /// A run summary larger than this is refused.
    const MAX_SUMMARY_BYTES: u64 = 1 << 20;

    fn parse_args() -> Result<Args, String> {
        let mut m = std::collections::BTreeMap::new();
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            if !KNOWN.contains(&flag.as_str()) {
                return Err(format!("unknown argument {flag:?}"));
            }
            let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
            if m.insert(flag.clone(), v).is_some() {
                return Err(format!("{flag} was given twice"));
            }
        }
        let mut take = |f: &str| m.remove(f);
        let need = |v: Option<String>, f: &str| v.ok_or_else(|| format!("{f} is required"));
        let args = Args {
            arm_index: need(take("--arm-index"), "--arm-index")?.into(),
            arm_logits: need(take("--arm-logits"), "--arm-logits")?.into(),
            arm_sha256: take("--arm-sha256"),
            ref_index: need(take("--ref-index"), "--ref-index")?.into(),
            ref_logits: need(take("--ref-logits"), "--ref-logits")?.into(),
            ref_sha256: need(take("--ref-sha256"), "--ref-sha256")?,
            run_summary: take("--run-summary").map(PathBuf::from),
            letters_bin: take("--letters-bin").map(PathBuf::from),
            ledger: take("--ledger").map(PathBuf::from),
            label: take("--label"),
        };
        if args.ledger.is_some() != args.label.is_some() {
            return Err("--ledger and --label go together".into());
        }
        Ok(args)
    }

    /// Where a row may go: `ledger/<name>.jsonl`, never `runs.jsonl`, a qd-metal (`mac-qd-metal-*`) or
    /// trainer (`mac-ojas-*`) ledger, whose rows have their own schema.
    fn check_ledger(path: &Path) -> Result<(), String> {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let parent = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("");
        if parent != "ledger" || !name.ends_with(".jsonl") || name.len() <= ".jsonl".len() {
            return Err(format!("{}: not ledger/<name>.jsonl", path.display()));
        }
        if name == "runs.jsonl"
            || name.starts_with("mac-qd-metal-")
            || name.starts_with("mac-ojas-")
        {
            return Err(format!(
                "{}: that ledger has its own row schema",
                path.display()
            ));
        }
        Ok(())
    }

    fn sha_file(p: &Path) -> Result<String, String> {
        let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        Ok(qd_runtime::hex(&qd_runtime::sha256(&b)))
    }

    fn run(a: &Args) -> Result<Value, String> {
        if let Some(l) = &a.ledger {
            check_ledger(l)?;
        }
        let arm = read_arm(&a.arm_index, &a.arm_logits, a.arm_sha256.as_deref())?;
        let reference = read_arm(&a.ref_index, &a.ref_logits, Some(&a.ref_sha256))?;
        let report = compare_arms(&arm, &reference)?;
        let summary: Value = match &a.run_summary {
            Some(p) => {
                let b = qd_prep::files::read_bounded(p, MAX_SUMMARY_BYTES, "the run summary")?;
                serde_json::from_slice(&b).map_err(|e| format!("{}: not JSON: {e}", p.display()))?
            }
            None => Value::Null,
        };
        let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
        let now = qd_train::ledger::isoformat_utc(SystemTime::now()).map_err(|e| e.to_string())?;
        let tessl = qd_metal::ledger::tessl_dir();
        Ok(json!({
            "kind": "qd-metal-letter-parity",
            "quick": true,
            "label": a.label,
            "ts_utc": now,
            "comparator_sha256": sha_file(&exe)?,
            "letters_binary_sha256": a.letters_bin.as_deref().map(sha_file).transpose()?,
            "code_commit": qd_train::ledger::git_commit(&qd_metal::ledger::build_repo(), a.ledger.as_deref()),
            "tessl_dir": tessl.display().to_string(),
            "arm": {"index": a.arm_index.display().to_string(), "format": arm.format, "logits_sha256": arm.logits_sha256},
            "reference": {"index": a.ref_index.display().to_string(), "format": reference.format, "logits_sha256": reference.logits_sha256},
            "parity": report.to_json(),
            "run": summary,
        }))
    }

    pub fn main() -> ExitCode {
        let result = parse_args().and_then(|a| {
            let row = run(&a)?;
            if let Some(l) = &a.ledger {
                qd_train::ledger::append_flat(l, &row)
                    .map_err(|e| format!("{}: {e}", l.display()))?;
            }
            Ok(row)
        });
        match result {
            Ok(row) => {
                println!("{row}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("qd-metal-letter-parity: refused: {e}");
                ExitCode::from(2)
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    metal::main()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("error: qd-metal-letter-parity requires macOS / Metal");
    std::process::exit(1);
}
