//! JSONL fixed-prompt-suite scoring CLI over `ojas-cuda`, for `tools/cross_backend_bench.py`.
//!
//! ```text
//! qd-cuda-bench --snapshot <dir> --prompts <suite.jsonl> [--warmup 3] [--reps 15]
//!               [--device-ordinal 0] [--budget-bytes <n>] [--max-tokens <n>]
//! ```
//!
//! Same contract as `qd-metal-score`: loads the checkpoint once on a real CUDA device (never
//! falling back to CPU), runs `--warmup` passes over the first prompt, then `--reps` rounds over
//! the whole suite, and prints one JSON leg with per-item logits and `stage_samples_ms`.
//!
//! Each stage holds one sample per rep, summed over the suite: `prefill_ms` is the pass over
//! `prompt_ids`, `decode_ms` the pass over `pass1_prompt_ids` where a row has one, and
//! `digest_ms` is always 0 because nothing is hashed per pass.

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
const DEFAULT_WARMUP: usize = 3;
const DEFAULT_REPS: usize = 15;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PromptItem {
    row_id: String,
    prompt_ids: Vec<u32>,
    letter_ids: Vec<u32>,
    pass1_prompt_ids: Option<Vec<u32>>,
    permutation: Option<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq)]
struct ScoredItem {
    row_id: String,
    letter_logits: Vec<f64>,
    pass1_letter_logits: Option<Vec<f64>>,
    permutation: Option<Vec<usize>>,
}

/// One sample per rep in every stage.
#[derive(Debug, Clone, Default, PartialEq)]
struct StageSamplesMs {
    total_ms: Vec<f64>,
    prefill_ms: Vec<f64>,
    decode_ms: Vec<f64>,
    digest_ms: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Args {
    model: PathBuf,
    prompts: PathBuf,
    device_ordinal: usize,
    budget_bytes: u64,
    max_tokens: usize,
    warmup: usize,
    reps: usize,
}

fn parse_args_from(argv: &[String]) -> Result<Args, String> {
    let mut model: Option<PathBuf> = None;
    let mut prompts: Option<PathBuf> = None;
    let mut device_ordinal: usize = 0;
    let mut budget_bytes: u64 = DEFAULT_BUDGET_BYTES;
    let mut max_tokens: usize = DEFAULT_MAX_TOKENS;
    let mut warmup: usize = DEFAULT_WARMUP;
    let mut reps: usize = DEFAULT_REPS;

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
            "--warmup" => {
                i += 1;
                let v = argv.get(i).ok_or_else(|| format!("{flag} needs a value"))?;
                warmup = v
                    .parse()
                    .map_err(|_| format!("{flag}: {v:?} is not a non-negative integer"))?;
            }
            "--reps" => {
                i += 1;
                let v = argv.get(i).ok_or_else(|| format!("{flag} needs a value"))?;
                reps = v
                    .parse()
                    .map_err(|_| format!("{flag}: {v:?} is not a positive integer"))?;
                if reps == 0 {
                    return Err("--reps must be >= 1".into());
                }
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        i += 1;
    }

    Ok(Args {
        model: model.ok_or_else(|| "--snapshot <dir> is required".to_string())?,
        prompts: prompts.ok_or_else(|| "--prompts <path> is required".to_string())?,
        device_ordinal,
        budget_bytes,
        max_tokens,
        warmup,
        reps,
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

fn build_leg_json(weight_digest: &str, items: &[ScoredItem], stages: &StageSamplesMs) -> Value {
    let json_items: Vec<Value> = items
        .iter()
        .map(|it| {
            let mut obj = serde_json::Map::new();
            obj.insert("row_id".into(), json!(it.row_id));
            obj.insert("letter_logits".into(), json!(it.letter_logits));
            if let Some(p1) = &it.pass1_letter_logits {
                obj.insert("pass1_letter_logits".into(), json!(p1));
            }
            if let Some(perm) = &it.permutation {
                obj.insert("permutation".into(), json!(perm));
            }
            Value::Object(obj)
        })
        .collect();
    json!({
        "backend": "ojas-cuda",
        "weight_digest": weight_digest,
        "items": json_items,
        "stage_samples_ms": {
            "total_ms": stages.total_ms,
            "prefill_ms": stages.prefill_ms,
            "decode_ms": stages.decode_ms,
            "digest_ms": stages.digest_ms,
        }
    })
}

/// Score one prompt, returning its logits and the wall time of each pass in milliseconds.
///
/// `score_token_ids` downloads its result, so each pass ends after the device has finished.
fn score_item<B: ojas_core::Backend + Clone>(
    engine: &mut CudaDecisionEngine<B>,
    item: &PromptItem,
) -> Result<(ScoredItem, f64, f64), String> {
    let mut pass = |name: &str, ids: &[u32]| -> Result<(Vec<f64>, f64), String> {
        let t0 = Instant::now();
        let logits = engine
            .score_token_ids(ids, &item.letter_ids)
            .map_err(|e| format!("row {:?} {name} failed: {e}", item.row_id))?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((logits.into_iter().map(f64::from).collect(), ms))
    };
    let (letter_logits, prefill_ms) = pass("pass0", &item.prompt_ids)?;
    let (pass1_letter_logits, decode_ms) = match &item.pass1_prompt_ids {
        Some(ids) => {
            let (logits, ms) = pass("pass1", ids)?;
            (Some(logits), ms)
        }
        None => (None, 0.0),
    };
    Ok((
        ScoredItem {
            row_id: item.row_id.clone(),
            letter_logits,
            pass1_letter_logits,
            permutation: item.permutation.clone(),
        },
        prefill_ms,
        decode_ms,
    ))
}

/// Warm up on the first prompt, then time `reps` rounds over the suite on one loaded engine.
fn score_suite<B: ojas_core::Backend + Clone>(
    engine: &mut CudaDecisionEngine<B>,
    items: &[PromptItem],
    warmup: usize,
    reps: usize,
) -> Result<(Vec<ScoredItem>, StageSamplesMs), String> {
    let first = items.first().ok_or("prompt suite is empty")?;
    for _ in 0..warmup {
        score_item(engine, first)?;
    }
    let mut stages = StageSamplesMs::default();
    let mut scored = Vec::new();
    for _ in 0..reps {
        scored.clear();
        let (mut prefill, mut decode) = (0.0f64, 0.0f64);
        for item in items {
            let (row, p0, p1) = score_item(engine, item)?;
            scored.push(row);
            prefill += p0;
            decode += p1;
        }
        stages.prefill_ms.push(prefill);
        stages.decode_ms.push(decode);
        stages.digest_ms.push(0.0);
        stages.total_ms.push(prefill + decode);
    }
    Ok((scored, stages))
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
        max_entries: 1,
        max_tokens: args.max_tokens,
        budget_bytes: args.budget_bytes,
        device_ordinal: args.device_ordinal,
        job_timeout: Duration::from_secs(300),
    };
    let mut engine = CudaDecisionEngine::open(cuda_backend, budget, &cfg)
        .map_err(|e| format!("failed to load qd-cuda model: {e}"))?;
    let (scored, stages) = score_suite(&mut engine, &items, args.warmup, args.reps)?;

    // qd-cuda's weight_hash covers tensor names, dtypes and shapes, not their bytes, so it
    // cannot tell two checkpoints of one architecture apart. Label it as what it is.
    let digest = format!("tensor-manifest-sha256:{}", engine.identity().weight_hash);
    let rendered = serde_json::to_string_pretty(&build_leg_json(&digest, &scored, &stages))
        .map_err(|e| format!("serialize leg json: {e}"))?;
    println!("{rendered}");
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
        assert_eq!((args.warmup, args.reps), (DEFAULT_WARMUP, DEFAULT_REPS));

        // The exact flags `tools/cross_backend_bench.py` passes.
        let runner: Vec<String> = [
            "--prompts",
            "/tmp/p.jsonl",
            "--warmup",
            "0",
            "--reps",
            "2",
            "--snapshot",
            "/tmp/model",
        ]
        .map(String::from)
        .to_vec();
        let args = parse_args_from(&runner).expect("runner args");
        assert_eq!((args.warmup, args.reps), (0, 2));
        assert_eq!(args.model, PathBuf::from("/tmp/model"));
        let zero_reps = [&runner[..], &["--reps".into(), "0".into()]].concat();
        assert!(parse_args_from(&zero_reps).is_err());

        assert!(parse_args_from(&["--model".into(), "/tmp/model".into()]).is_err());
        assert!(parse_args_from(&["--prompts".into(), "/tmp/p.jsonl".into()]).is_err());
    }

    #[test]
    fn parses_prompt_suite_and_builds_the_leg_contract() {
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

        let dup = format!("{jsonl}{jsonl}");
        let err = parse_prompt_suite_str(&dup).unwrap_err();
        assert!(err.contains("duplicate row_id"), "{err}");

        let scored = [ScoredItem {
            row_id: "r1".into(),
            letter_logits: vec![2.5, -0.5, -1.0],
            pass1_letter_logits: Some(vec![-0.5, 2.5, -1.0]),
            permutation: Some(vec![1, 0]),
        }];
        let stages = StageSamplesMs {
            total_ms: vec![7.0],
            prefill_ms: vec![5.25],
            decode_ms: vec![1.75],
            digest_ms: vec![0.0],
        };
        let leg = build_leg_json("d", &scored, &stages);
        assert_eq!(leg["backend"], "ojas-cuda");
        assert_eq!(leg["weight_digest"], "d");
        assert_eq!(leg["items"][0]["row_id"], "r1");
        assert_eq!(leg["items"][0]["pass1_letter_logits"][1], 2.5);
        assert_eq!(leg["stage_samples_ms"]["decode_ms"][0], 1.75);
    }
}
