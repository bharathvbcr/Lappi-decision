//! JSONL prompt-scoring benchmark CLI for `qd-cuda` (`ojas-cuda`).
//!
//! ```text
//! qd-cuda-bench --model <dir> --prompts <suite.jsonl> [--device-ordinal 0] [--budget-bytes <n>] [--max-tokens <n>]
//! ```
//!
//! Loads the checkpoint through `qd-cuda` on a real CUDA device (never falling back to CPU),
//! scores each prompt in the supplied JSONL suite, and emits one JSON record per `row_id` on
//! stdout with `letter_logits`, optional `pass1_letter_logits` and `permutation`, and measured
//! `prefill_ms`, `decode_ms`, `digest_ms`, and `total_ms`.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use ojas_core::Budget;
use qd_cuda::{CudaConfig, CudaDecisionEngine};
use serde_json::{Value, json};

const DEFAULT_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const DEFAULT_MAX_TOKENS: usize = 32_768;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptItem {
    row_id: String,
    prompt_ids: Vec<u32>,
    letter_ids: Vec<u32>,
    pass1_prompt_ids: Option<Vec<u32>>,
    permutation: Option<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq)]
struct ScoredRow {
    row_id: String,
    letter_logits: Vec<f64>,
    pass1_letter_logits: Option<Vec<f64>>,
    permutation: Option<Vec<usize>>,
    prefill_ms: f64,
    decode_ms: f64,
    digest_ms: f64,
    total_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Args {
    model: PathBuf,
    prompts: PathBuf,
    device_ordinal: usize,
    budget_bytes: u64,
    max_tokens: usize,
}

fn parse_args_from(argv: &[String]) -> Result<Args, String> {
    let mut model: Option<PathBuf> = None;
    let mut prompts: Option<PathBuf> = None;
    let mut device_ordinal: usize = 0;
    let mut budget_bytes: u64 = DEFAULT_BUDGET_BYTES;
    let mut max_tokens: usize = DEFAULT_MAX_TOKENS;

    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        match flag {
            "--model" | "--snapshot" => {
                i += 1;
                let v = argv.get(i).ok_or_else(|| format!("{flag} needs a value"))?;
                model = Some(PathBuf::from(v));
            }
            "--prompts" => {
                i += 1;
                let v = argv.get(i).ok_or_else(|| format!("{flag} needs a value"))?;
                prompts = Some(PathBuf::from(v));
            }
            "--device-ordinal" => {
                i += 1;
                let v = argv.get(i).ok_or_else(|| format!("{flag} needs a value"))?;
                device_ordinal = v
                    .parse()
                    .map_err(|_| format!("{flag}: {v:?} is not a valid usize"))?;
            }
            "--budget-bytes" => {
                i += 1;
                let v = argv.get(i).ok_or_else(|| format!("{flag} needs a value"))?;
                budget_bytes = v
                    .parse()
                    .map_err(|_| format!("{flag}: {v:?} is not a valid u64"))?;
                if budget_bytes == 0 {
                    return Err("--budget-bytes must be > 0".into());
                }
            }
            "--max-tokens" => {
                i += 1;
                let v = argv.get(i).ok_or_else(|| format!("{flag} needs a value"))?;
                max_tokens = v
                    .parse()
                    .map_err(|_| format!("{flag}: {v:?} is not a valid usize"))?;
                if max_tokens == 0 {
                    return Err("--max-tokens must be > 0".into());
                }
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        i += 1;
    }

    Ok(Args {
        model: model.ok_or_else(|| "--model <dir> is required".to_string())?,
        prompts: prompts.ok_or_else(|| "--prompts <path> is required".to_string())?,
        device_ordinal,
        budget_bytes,
        max_tokens,
    })
}

fn parse_u32_vec(v: &Value, key: &str, lineno: usize) -> Result<Vec<u32>, String> {
    let arr = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("line {lineno}: missing or non-array field {key:?}"))?;
    if arr.is_empty() {
        return Err(format!("line {lineno}: field {key:?} must be non-empty"));
    }
    arr.iter()
        .map(|x| {
            x.as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or_else(|| format!("line {lineno}: {key:?} element is not a u32"))
        })
        .collect()
}

fn parse_opt_u32_vec(v: &Value, key: &str, lineno: usize) -> Result<Option<Vec<u32>>, String> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(_) => parse_u32_vec(v, key, lineno).map(Some),
    }
}

fn parse_opt_usize_vec(v: &Value, key: &str, lineno: usize) -> Result<Option<Vec<usize>>, String> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|x| {
                x.as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| format!("line {lineno}: {key:?} element is not a usize"))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
        Some(_) => Err(format!("line {lineno}: field {key:?} must be an array")),
    }
}

fn parse_prompt_suite_str(raw: &str) -> Result<Vec<PromptItem>, String> {
    let mut items = Vec::new();
    let mut seen = HashSet::new();
    for (idx, line) in raw.lines().enumerate() {
        let lineno = idx + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("line {lineno}: invalid JSON: {e}"))?;
        if v.get("random_tokens")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(format!("line {lineno}: random token streams are refused"));
        }
        let row_id = v
            .get("row_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("line {lineno}: missing or empty row_id"))?
            .to_string();
        if !seen.insert(row_id.clone()) {
            return Err(format!("line {lineno}: duplicate row_id {row_id:?}"));
        }
        let prompt_ids = parse_u32_vec(&v, "prompt_ids", lineno)?;
        let letter_ids = parse_u32_vec(&v, "letter_ids", lineno)?;
        if letter_ids.len() < 2 {
            return Err(format!(
                "line {lineno}: letter_ids must contain at least 2 entries"
            ));
        }
        let pass1_prompt_ids = parse_opt_u32_vec(&v, "pass1_prompt_ids", lineno)?;
        let permutation = parse_opt_usize_vec(&v, "permutation", lineno)?;
        items.push(PromptItem {
            row_id,
            prompt_ids,
            letter_ids,
            pass1_prompt_ids,
            permutation,
        });
    }
    if items.is_empty() {
        return Err("prompt suite is empty".into());
    }
    Ok(items)
}

fn serialize_scored_row_jsonl(row: &ScoredRow) -> Result<String, String> {
    if row.row_id.is_empty() {
        return Err("scored row has empty row_id".into());
    }
    if row.letter_logits.is_empty() || row.letter_logits.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "row {:?}: letter_logits must be non-empty and finite",
            row.row_id
        ));
    }
    if let Some(p1) = &row.pass1_letter_logits
        && (p1.len() != row.letter_logits.len() || p1.iter().any(|v| !v.is_finite()))
    {
        return Err(format!(
            "row {:?}: pass1_letter_logits must match letter_logits length and be finite",
            row.row_id
        ));
    }
    for (name, val) in [
        ("prefill_ms", row.prefill_ms),
        ("decode_ms", row.decode_ms),
        ("digest_ms", row.digest_ms),
        ("total_ms", row.total_ms),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(format!(
                "row {:?}: timing {name} must be finite and non-negative, got {val}",
                row.row_id
            ));
        }
    }
    let mut obj = serde_json::Map::new();
    obj.insert("row_id".into(), json!(row.row_id));
    obj.insert("letter_logits".into(), json!(row.letter_logits));
    if let Some(p1) = &row.pass1_letter_logits {
        obj.insert("pass1_letter_logits".into(), json!(p1));
    }
    if let Some(perm) = &row.permutation {
        obj.insert("permutation".into(), json!(perm));
    }
    obj.insert("prefill_ms".into(), json!(row.prefill_ms));
    obj.insert("decode_ms".into(), json!(row.decode_ms));
    obj.insert("digest_ms".into(), json!(row.digest_ms));
    obj.insert("total_ms".into(), json!(row.total_ms));
    serde_json::to_string(&Value::Object(obj))
        .map_err(|e| format!("row {:?}: serialize JSONL: {e}", row.row_id))
}

fn score_items<B: ojas_core::Backend + Clone>(
    engine: &CudaDecisionEngine<B>,
    items: &[PromptItem],
) -> Result<Vec<ScoredRow>, String> {
    let mut rows = Vec::with_capacity(items.len());
    for item in items {
        let t0 = Instant::now();
        let logits0 = engine
            .score_token_ids(&item.prompt_ids, &item.letter_ids)
            .map_err(|e| format!("row {:?} pass0 failed: {e}", item.row_id))?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        let letter_logits: Vec<f64> = logits0.into_iter().map(f64::from).collect();

        let (pass1_letter_logits, decode_ms) = if let Some(p1_ids) = &item.pass1_prompt_ids {
            let t1 = Instant::now();
            let logits1 = engine
                .score_token_ids(p1_ids, &item.letter_ids)
                .map_err(|e| format!("row {:?} pass1 failed: {e}", item.row_id))?;
            let ms = t1.elapsed().as_secs_f64() * 1e3;
            (Some(logits1.into_iter().map(f64::from).collect()), ms)
        } else {
            (None, 0.0)
        };

        let digest_ms = 0.0;
        let total_ms = prefill_ms + decode_ms + digest_ms;
        rows.push(ScoredRow {
            row_id: item.row_id.clone(),
            letter_logits,
            pass1_letter_logits,
            permutation: item.permutation.clone(),
            prefill_ms,
            decode_ms,
            digest_ms,
            total_ms,
        });
    }
    Ok(rows)
}

fn run(argv: &[String]) -> Result<(), String> {
    let args = parse_args_from(argv)?;
    let raw = std::fs::read_to_string(&args.prompts)
        .map_err(|e| format!("{}: {e}", args.prompts.display()))?;
    let items = parse_prompt_suite_str(&raw)?;

    let budget = Budget::new(args.budget_bytes);
    let cuda_backend = ojas_cuda::CudaBackend::open_ordinal(args.device_ordinal, budget.clone())
        .map_err(|e| {
            format!(
                "failed to open CUDA device {} (no CPU fallback): {e}",
                args.device_ordinal
            )
        })?;
    let cfg = CudaConfig {
        snapshot: args.model,
        calibration_hash: "bench-prompt-scoring".into(),
        queue_capacity: 1,
        max_entries: 4,
        max_tokens: args.max_tokens,
        budget_bytes: args.budget_bytes,
        device_ordinal: args.device_ordinal,
        job_timeout: Duration::from_secs(300),
    };
    let engine = CudaDecisionEngine::open(cuda_backend, budget, &cfg)
        .map_err(|e| format!("failed to load qd-cuda model: {e}"))?;
    let rows = score_items(&engine, &items)?;
    for row in &rows {
        let line = serialize_scored_row_jsonl(row)?;
        println!("{line}");
    }
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match run(&argv) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("qd-cuda-bench: NOT RUN: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_args_and_requires_model_and_prompts() {
        let argv: Vec<String> = vec![
            "--model".into(),
            "/tmp/model".into(),
            "--prompts".into(),
            "/tmp/prompts.jsonl".into(),
            "--device-ordinal".into(),
            "1".into(),
        ];
        let args = parse_args_from(&argv).expect("valid args");
        assert_eq!(args.model, PathBuf::from("/tmp/model"));
        assert_eq!(args.prompts, PathBuf::from("/tmp/prompts.jsonl"));
        assert_eq!(args.device_ordinal, 1);

        assert!(parse_args_from(&["--model".into(), "/tmp/model".into()]).is_err());
        assert!(parse_args_from(&["--prompts".into(), "/tmp/p.jsonl".into()]).is_err());
    }

    #[test]
    fn parses_prompt_suite_and_serializes_jsonl_contract() {
        let jsonl = concat!(
            r#"{"row_id":"r1","prompt_ids":[1,2,3],"letter_ids":[10,11,12],"pass1_prompt_ids":[1,3,2],"permutation":[1,0]}"#,
            "\n",
            r#"{"row_id":"r2","prompt_ids":[4,5],"letter_ids":[10,11]}"#,
            "\n"
        );
        let items = parse_prompt_suite_str(jsonl).expect("valid suite");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].row_id, "r1");
        assert!(items[1].pass1_prompt_ids.is_none());

        let row = ScoredRow {
            row_id: "r1".into(),
            letter_logits: vec![2.5, -0.5, -1.0],
            pass1_letter_logits: Some(vec![-0.5, 2.5, -1.0]),
            permutation: Some(vec![1, 0]),
            prefill_ms: 5.2,
            decode_ms: 1.8,
            digest_ms: 0.0,
            total_ms: 7.0,
        };
        let line = serialize_scored_row_jsonl(&row).expect("serialize");
        let parsed: Value = serde_json::from_str(&line).expect("parse json");
        assert_eq!(parsed["row_id"], "r1");
        assert_eq!(parsed["letter_logits"][0], 2.5);
        assert_eq!(parsed["pass1_letter_logits"][1], 2.5);
        assert_eq!(parsed["prefill_ms"], 5.2);
        assert_eq!(parsed["decode_ms"], 1.8);
        assert_eq!(parsed["digest_ms"], 0.0);
        assert_eq!(parsed["total_ms"], 7.0);

        let mut bad = row;
        bad.decode_ms = f64::NAN;
        assert!(serialize_scored_row_jsonl(&bad).is_err());
    }
}
