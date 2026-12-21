//! Prompt-suite scoring benchmark binary for `qd-cuda` (`ojas-cuda` backend).
//!
//! ```text
//! cargo run --release --manifest-path crates/qd-cuda/Cargo.toml --features cuda \
//!     --bin qd-cuda-bench -- --score-prompts --model <snapshot-dir> --prompts <prompts.jsonl>
//! ```
//!
//! Fails closed (exit code 2) when `feature = "cuda"` is disabled, no NVIDIA CUDA device is
//! present, the checkpoint is invalid/quantized, or the prompt suite is malformed. Never falls
//! back to CPU.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use qd_cuda::{CudaBackend, CudaConfig};
use qd_runtime::backend::DecisionBackend;
use serde_json::{Value, json};

const DEFAULT_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const DEFAULT_MAX_TOKENS: usize = 32_768;

struct PromptItem {
    row_id: String,
    prompt_ids: Vec<u32>,
    letter_ids: Vec<u32>,
    pass1_prompt_ids: Option<Vec<u32>>,
    permutation: Option<Vec<usize>>,
}

struct CliArgs {
    model: PathBuf,
    prompts: PathBuf,
    device_ordinal: usize,
    budget_bytes: u64,
    max_tokens: usize,
}

fn parse_u32_array(obj: &Value, key: &str, line: usize) -> Result<Vec<u32>, String> {
    let arr = obj
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("line {line}: missing or non-array {key:?}"))?;
    if arr.is_empty() {
        return Err(format!("line {line}: {key:?} must not be empty"));
    }
    arr.iter()
        .enumerate()
        .map(|(idx, v)| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| format!("line {line}: {key}[{idx}] is not a valid u32"))
        })
        .collect()
}

fn parse_prompt_suite(path: &Path) -> Result<Vec<PromptItem>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read prompts {}: {e}", path.display()))?;
    let mut items = Vec::new();
    let mut seen = HashSet::new();
    for (idx, line) in raw.lines().enumerate() {
        let lineno = idx + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let obj: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("{}:{lineno}: invalid JSON: {e}", path.display()))?;
        if obj
            .get("random_tokens")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(format!(
                "{}:{lineno}: random token streams are refused",
                path.display()
            ));
        }
        let row_id = obj
            .get("row_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("{}:{lineno}: missing non-empty row_id", path.display()))?
            .to_string();
        if !seen.insert(row_id.clone()) {
            return Err(format!(
                "{}:{lineno}: duplicate row_id {row_id:?}",
                path.display()
            ));
        }
        let prompt_ids = parse_u32_array(&obj, "prompt_ids", lineno)?;
        let letter_ids = parse_u32_array(&obj, "letter_ids", lineno)?;
        let pass1_prompt_ids = if obj.get("pass1_prompt_ids").is_some_and(|v| !v.is_null()) {
            Some(parse_u32_array(&obj, "pass1_prompt_ids", lineno)?)
        } else {
            None
        };
        let permutation = if let Some(arr) = obj.get("permutation").and_then(Value::as_array) {
            let mut perm = Vec::with_capacity(arr.len());
            for (p_idx, v) in arr.iter().enumerate() {
                let n = v
                    .as_u64()
                    .and_then(|u| usize::try_from(u).ok())
                    .ok_or_else(|| {
                        format!("line {lineno}: permutation[{p_idx}] is not a non-negative int")
                    })?;
                perm.push(n);
            }
            Some(perm)
        } else {
            None
        };
        items.push(PromptItem {
            row_id,
            prompt_ids,
            letter_ids,
            pass1_prompt_ids,
            permutation,
        });
    }
    if items.is_empty() {
        return Err(format!("{}: prompt suite is empty", path.display()));
    }
    Ok(items)
}

fn parse_args(argv: &[String]) -> Result<CliArgs, String> {
    let mut model: Option<PathBuf> = None;
    let mut prompts: Option<PathBuf> = None;
    let mut device_ordinal: usize = 0;
    let mut budget_bytes: u64 = DEFAULT_BUDGET_BYTES;
    let mut max_tokens: usize = DEFAULT_MAX_TOKENS;

    let mut it = argv.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--score-prompts" => {}
            "--model" => {
                let v = it.next().ok_or("--model requires a path")?;
                model = Some(PathBuf::from(v));
            }
            "--prompts" => {
                let v = it.next().ok_or("--prompts requires a path")?;
                prompts = Some(PathBuf::from(v));
            }
            "--device" => {
                let v = it.next().ok_or("--device requires an ordinal")?;
                device_ordinal = v
                    .parse()
                    .map_err(|_| format!("--device: {v:?} is not a valid ordinal"))?;
            }
            "--budget-bytes" => {
                let v = it.next().ok_or("--budget-bytes requires a byte count")?;
                budget_bytes = v
                    .parse()
                    .map_err(|_| format!("--budget-bytes: {v:?} is not a valid u64"))?;
            }
            "--max-tokens" => {
                let v = it.next().ok_or("--max-tokens requires a token count")?;
                max_tokens = v
                    .parse()
                    .map_err(|_| format!("--max-tokens: {v:?} is not a valid usize"))?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }

    Ok(CliArgs {
        model: model.ok_or("--model <snapshot-dir> is required")?,
        prompts: prompts.ok_or("--prompts <prompts.jsonl> is required")?,
        device_ordinal,
        budget_bytes,
        max_tokens,
    })
}

fn run(argv: &[String]) -> Result<String, String> {
    let args = parse_args(argv)?;
    let prompts = parse_prompt_suite(&args.prompts)?;

    let cfg = CudaConfig {
        snapshot: args.model,
        calibration_hash: "bench-raw-logits".to_string(),
        queue_capacity: 4,
        max_entries: 16,
        max_tokens: args.max_tokens,
        budget_bytes: args.budget_bytes,
        device_ordinal: args.device_ordinal,
        job_timeout: Duration::from_secs(300),
    };
    let backend = CudaBackend::open(cfg).map_err(|e| e.to_string())?;
    let weight_digest = backend.identity().weight_hash.clone();

    let mut out_items = Vec::with_capacity(prompts.len());
    let mut prefill_ms = Vec::with_capacity(prompts.len());
    let mut decode_ms = Vec::with_capacity(prompts.len());
    let mut digest_ms = Vec::with_capacity(prompts.len());
    let mut total_ms = Vec::with_capacity(prompts.len());

    for item in &prompts {
        let t0 = Instant::now();
        let logits0 = backend
            .score_token_ids(&item.prompt_ids, &item.letter_ids)
            .map_err(|e| format!("row {}: pass0 scoring failed: {e}", item.row_id))?;
        let p_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut rec = json!({
            "row_id": item.row_id,
            "letter_logits": logits0,
        });

        let d_ms = if let Some(ref pass1_ids) = item.pass1_prompt_ids {
            let t1 = Instant::now();
            let logits1 = backend
                .score_token_ids(pass1_ids, &item.letter_ids)
                .map_err(|e| format!("row {}: pass1 scoring failed: {e}", item.row_id))?;
            let ms = t1.elapsed().as_secs_f64() * 1e3;
            rec["pass1_letter_logits"] = json!(logits1);
            if let Some(ref perm) = item.permutation {
                rec["permutation"] = json!(perm);
            }
            ms
        } else {
            0.0
        };

        let dig_ms = 0.0f64;
        prefill_ms.push(p_ms);
        decode_ms.push(d_ms);
        digest_ms.push(dig_ms);
        total_ms.push(p_ms + d_ms + dig_ms);
        out_items.push(rec);
    }

    let payload = json!({
        "backend": "ojas-cuda",
        "weight_digest": weight_digest,
        "items": out_items,
        "stage_samples_ms": {
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "digest_ms": digest_ms,
            "total_ms": total_ms,
        }
    });
    serde_json::to_string(&payload).map_err(|e| format!("failed to serialize output JSON: {e}"))
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match run(&argv) {
        Ok(json_out) => {
            println!("{json_out}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("qd-cuda-bench: NOT RUN: {err}");
            ExitCode::from(2)
        }
    }
}
