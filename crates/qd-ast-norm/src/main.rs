//! `qd-ast-norm`: offline CLI for tree-sitter AST canonicalization and lexical fallback.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use qd_ast_norm::{
    COVERED_CODE_FAMILIES, NORMALIZATION_PIPELINE_MODE, containment, grammar_versions,
    is_ast_normalized_family, normalize_with_hint,
};
use serde::{Deserialize, Serialize};

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Tree-sitter AST canonicalizer and lexical fallback normalizer"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Emit JSON metadata (normalization mode and pinned tree-sitter grammar versions).
    Metadata,
    /// Normalize JSONL records (`{"id", "text", "lang"?}`) from stdin or `--input`.
    Normalize {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long)]
        lang: Option<String>,
    },
    /// Scan candidate JSONL against target JSONL with AST canonicalization + lexical fallback.
    Scan {
        #[arg(long)]
        candidates: PathBuf,
        #[arg(long)]
        targets: PathBuf,
        #[arg(long, default_value_t = 8)]
        n: usize,
        #[arg(long, default_value_t = 0.5)]
        threshold: f64,
    },
}

#[derive(Deserialize)]
struct InputRow {
    id: String,
    text: String,
    #[serde(default)]
    lang: Option<String>,
    #[serde(default)]
    family: Option<String>,
}

#[derive(Serialize)]
struct OutputRow {
    id: String,
    text: String,
    mode: String,
    language: Option<String>,
    token_count: usize,
}

#[derive(Serialize)]
struct ScanHit {
    candidate_id: String,
    target_id: String,
    score: f64,
    candidate_mode: String,
    target_mode: String,
}

fn read_jsonl(path: &PathBuf) -> Result<Vec<InputRow>, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: InputRow = serde_json::from_str(line)
            .map_err(|e| format!("{}:{}: {e}", path.display(), idx + 1))?;
        rows.push(row);
    }
    Ok(rows)
}

fn run(args: Args) -> Result<(), String> {
    match args.command {
        Command::Metadata => {
            let doc = serde_json::json!({
                "mode": NORMALIZATION_PIPELINE_MODE,
                "grammar_versions": grammar_versions(),
                "languages": ["rust", "go", "python", "typescript", "swift"],
                "covered_families": COVERED_CODE_FAMILIES,
            });
            println!("{doc}");
            Ok(())
        }
        Command::Normalize { input, lang } => {
            let stdout = io::stdout();
            let mut out = io::BufWriter::new(stdout.lock());
            let process_line =
                |line: &str, out: &mut io::BufWriter<io::StdoutLock<'_>>| -> Result<(), String> {
                    if line.trim().is_empty() {
                        return Ok(());
                    }
                    let row: InputRow =
                        serde_json::from_str(line).map_err(|e| format!("invalid JSON: {e}"))?;
                    let rec = if let Some(fam) = row.family.as_deref()
                        && !is_ast_normalized_family(fam)
                    {
                        let token_count = row.text.split_whitespace().count();
                        OutputRow {
                            id: row.id,
                            text: row.text,
                            mode: "passthrough".to_string(),
                            language: None,
                            token_count,
                        }
                    } else {
                        let hint = row.lang.as_deref().or(lang.as_deref());
                        let norm = normalize_with_hint(&row.text, hint);
                        OutputRow {
                            id: row.id,
                            text: norm.canonical_text,
                            mode: norm.mode.as_str().to_string(),
                            language: norm.language.map(|l| l.as_str().to_string()),
                            token_count: norm.tokens.len(),
                        }
                    };
                    serde_json::to_writer(&mut *out, &rec).map_err(|e| e.to_string())?;
                    out.write_all(b"\n").map_err(|e| e.to_string())?;
                    Ok(())
                };
            if let Some(path) = input {
                let raw =
                    fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                for line in raw.lines() {
                    process_line(line, &mut out)?;
                }
            } else {
                let stdin = io::stdin();
                for line in stdin.lock().lines() {
                    let line = line.map_err(|e| e.to_string())?;
                    process_line(&line, &mut out)?;
                }
            }
            out.flush().map_err(|e| e.to_string())?;
            Ok(())
        }
        Command::Scan {
            candidates,
            targets,
            n,
            threshold,
        } => {
            let cand_rows = read_jsonl(&candidates)?;
            let tgt_rows = read_jsonl(&targets)?;
            let norm_targets: Vec<_> = tgt_rows
                .iter()
                .map(|r| {
                    (
                        r.id.as_str(),
                        normalize_with_hint(&r.text, r.lang.as_deref()),
                    )
                })
                .collect();
            let mut hits = Vec::new();
            for c in &cand_rows {
                let nc = normalize_with_hint(&c.text, c.lang.as_deref());
                for (tid, nt) in &norm_targets {
                    let score = containment(&nc.tokens, &nt.tokens, n);
                    if score >= threshold {
                        hits.push(ScanHit {
                            candidate_id: c.id.clone(),
                            target_id: (*tid).to_string(),
                            score,
                            candidate_mode: nc.mode.as_str().to_string(),
                            target_mode: nt.mode.as_str().to_string(),
                        });
                    }
                }
            }
            let doc = serde_json::json!({
                "mode": NORMALIZATION_PIPELINE_MODE,
                "grammar_versions": grammar_versions(),
                "n": n,
                "threshold": threshold,
                "hits": hits,
            });
            println!("{doc}");
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("qd-ast-norm: {err}");
            ExitCode::FAILURE
        }
    }
}
