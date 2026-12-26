//! JSONL fixed-prompt-suite scoring CLI for `tools/cross_backend_bench.py`.
//!
//! Loads a deterministic typed-decision prompt suite JSONL (`row_id`, `prompt_ids`, `letter_ids`,
//! optional `pass1_prompt_ids` and `permutation`), runs `Model::prefill` and `Model::score`
//! across `--warmup` and `--reps` rounds on Apple Silicon Metal, and emits a single JSON leg
//! object with per-item logits and real `stage_samples_ms`.
//!
//! ```text
//! qd-metal-score --prompts <suite.jsonl> [--snapshot <dir>] [--warmup 3] [--reps 15] [--out <leg.json>]
//! ```

#[cfg(any(target_os = "macos", test))]
mod contract {
    use serde_json::{Value, json};
    use std::collections::HashSet;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct PromptItem {
        pub row_id: String,
        pub prompt_ids: Vec<u32>,
        pub letter_ids: Vec<u32>,
        pub pass1_prompt_ids: Option<Vec<u32>>,
        pub permutation: Option<Vec<usize>>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct ScoredItem {
        pub row_id: String,
        pub letter_logits: Vec<f64>,
        pub pass1_letter_logits: Option<Vec<f64>>,
        pub permutation: Option<Vec<usize>>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct StageSamplesMs {
        pub total_ms: Vec<f64>,
        pub prefill_ms: Vec<f64>,
        pub decode_ms: Vec<f64>,
        pub digest_ms: Vec<f64>,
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

    fn parse_opt_usize_vec(
        v: &Value,
        key: &str,
        lineno: usize,
    ) -> Result<Option<Vec<usize>>, String> {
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

    pub fn parse_prompt_suite_str(raw: &str) -> Result<Vec<PromptItem>, String> {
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

    pub fn build_leg_json(
        backend: &str,
        weight_digest: &str,
        items: &[ScoredItem],
        stages: &StageSamplesMs,
    ) -> Value {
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
            "backend": backend,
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
}

#[cfg(target_os = "macos")]
mod imp {
    use std::path::PathBuf;
    use std::process::ExitCode;
    use std::time::Instant;

    use qd_metal::model::Model;
    use qd_metal::{MetalError, Result};

    use crate::contract::{
        PromptItem, ScoredItem, StageSamplesMs, build_leg_json, parse_prompt_suite_str,
    };

    const DEFAULT_WARMUP: usize = 3;
    const DEFAULT_REPS: usize = 15;

    struct Args {
        prompts: PathBuf,
        snapshot: Option<PathBuf>,
        out: Option<PathBuf>,
        warmup: usize,
        reps: usize,
    }

    fn parse_args() -> std::result::Result<Args, String> {
        let mut prompts = None;
        let mut snapshot = None;
        let mut out = None;
        let mut warmup = DEFAULT_WARMUP;
        let mut reps = DEFAULT_REPS;
        let mut it = std::env::args().skip(1);
        while let Some(a) = it.next() {
            let mut val = || it.next().ok_or_else(|| format!("{a} needs a value"));
            match a.as_str() {
                "--prompts" => prompts = Some(PathBuf::from(val()?)),
                "--snapshot" | "--model" => snapshot = Some(PathBuf::from(val()?)),
                "--out" => out = Some(PathBuf::from(val()?)),
                "--warmup" => {
                    let s = val()?;
                    warmup = s
                        .parse()
                        .map_err(|_| format!("--warmup: {s:?} is not a non-negative integer"))?;
                }
                "--reps" => {
                    let s = val()?;
                    reps = s
                        .parse()
                        .map_err(|_| format!("--reps: {s:?} is not a positive integer"))?;
                    if reps == 0 {
                        return Err("--reps must be >= 1".into());
                    }
                }
                other => return Err(format!("unknown argument {other:?}")),
            }
        }
        Ok(Args {
            prompts: prompts.ok_or("--prompts <path> is required")?,
            snapshot,
            out,
            warmup,
            reps,
        })
    }

    fn score_prompt_once(model: &Model, item: &PromptItem) -> Result<(ScoredItem, f64, f64)> {
        let last0 = u32::try_from(item.prompt_ids.len() - 1)
            .map_err(|_| MetalError::Input("prompt_ids length exceeds u32".into()))?;
        let t0 = Instant::now();
        let (out0, _state0) = model.prefill(&item.prompt_ids)?;
        let scores0 = model.score(&out0, &[last0], &item.letter_ids)?;
        let p0_ms = t0.elapsed().as_secs_f64() * 1e3;
        if let Some(bad) = scores0.logits.iter().find(|x| !x.is_finite()) {
            return Err(MetalError::Gpu(format!(
                "row {}: non-finite pass0 logit {bad}",
                item.row_id
            )));
        }
        let letter_logits: Vec<f64> = scores0.logits.iter().map(|&v| f64::from(v)).collect();

        let (pass1_letter_logits, p1_ms) = if let Some(p1_ids) = &item.pass1_prompt_ids {
            let last1 = u32::try_from(p1_ids.len() - 1)
                .map_err(|_| MetalError::Input("pass1_prompt_ids length exceeds u32".into()))?;
            let t1 = Instant::now();
            let (out1, _state1) = model.prefill(p1_ids)?;
            let scores1 = model.score(&out1, &[last1], &item.letter_ids)?;
            let ms = t1.elapsed().as_secs_f64() * 1e3;
            if let Some(bad) = scores1.logits.iter().find(|x| !x.is_finite()) {
                return Err(MetalError::Gpu(format!(
                    "row {}: non-finite pass1 logit {bad}",
                    item.row_id
                )));
            }
            (
                Some(scores1.logits.iter().map(|&v| f64::from(v)).collect()),
                ms,
            )
        } else {
            (None, 0.0)
        };

        Ok((
            ScoredItem {
                row_id: item.row_id.clone(),
                letter_logits,
                pass1_letter_logits,
                permutation: item.permutation.clone(),
            },
            p0_ms,
            p1_ms,
        ))
    }

    fn run() -> Result<()> {
        let args = parse_args().map_err(MetalError::Input)?;
        let raw = std::fs::read_to_string(&args.prompts)
            .map_err(|e| MetalError::Input(format!("{}: {e}", args.prompts.display())))?;
        let prompts = parse_prompt_suite_str(&raw).map_err(MetalError::Input)?;

        let snapshot = qd_metal::config::resolve_snapshot(args.snapshot.as_deref())?;
        let rt = tessl::GpuRuntime::new().map_err(MetalError::Gpu)?;
        rt.set_async_encode(true).map_err(MetalError::Gpu)?;
        let model = Model::load(&rt, &snapshot)?;

        for _ in 0..args.warmup {
            let _ = score_prompt_once(&model, &prompts[0])?;
        }

        let mut total_ms = Vec::with_capacity(args.reps);
        let mut prefill_ms = Vec::with_capacity(args.reps);
        let mut decode_ms = Vec::with_capacity(args.reps);
        let mut digest_ms = Vec::with_capacity(args.reps);
        let mut last_scored = Vec::with_capacity(prompts.len());

        for _ in 0..args.reps {
            let mut round_scored = Vec::with_capacity(prompts.len());
            let mut round_prefill = 0.0f64;
            let mut round_decode = 0.0f64;
            for item in &prompts {
                let (scored, p0, p1) = score_prompt_once(&model, item)?;
                round_scored.push(scored);
                round_prefill += p0;
                round_decode += p1;
            }
            prefill_ms.push(round_prefill);
            decode_ms.push(round_decode);
            total_ms.push(round_prefill + round_decode);
            digest_ms.push(0.0);
            last_scored = round_scored;
        }

        let stages = StageSamplesMs {
            total_ms,
            prefill_ms,
            decode_ms,
            digest_ms,
        };
        let payload = build_leg_json("qd-metal", model.weight_hash(), &last_scored, &stages);
        let rendered = serde_json::to_string_pretty(&payload)
            .map_err(|e| MetalError::Input(format!("serialize leg json: {e}")))?;

        if let Some(out_path) = &args.out {
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| MetalError::Input(format!("{}: {e}", parent.display())))?;
            }
            std::fs::write(out_path, format!("{rendered}\n"))
                .map_err(|e| MetalError::Input(format!("{}: {e}", out_path.display())))?;
        } else {
            println!("{rendered}");
        }
        Ok(())
    }

    pub fn main() -> ExitCode {
        match run() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("qd-metal-score: NOT RUN: {e}");
                ExitCode::from(2)
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    imp::main()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("qd-metal-score: refused: tessl Metal kernels build only on macOS");
    std::process::ExitCode::from(2)
}

#[cfg(test)]
mod tests {
    use super::contract::{ScoredItem, StageSamplesMs, build_leg_json, parse_prompt_suite_str};

    #[test]
    fn parses_valid_prompt_suite_and_refuses_random_tokens() {
        let jsonl = concat!(
            r#"{"row_id":"p1","prompt_ids":[10,20,30],"letter_ids":[100,101,102],"pass1_prompt_ids":[10,20,31],"permutation":[1,0]}"#,
            "\n",
            r#"{"row_id":"p2","prompt_ids":[11,21],"letter_ids":[100,101]}"#,
            "\n"
        );
        let items = parse_prompt_suite_str(jsonl).expect("valid prompt suite");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].row_id, "p1");
        assert_eq!(
            items[0].pass1_prompt_ids.as_deref(),
            Some(&[10, 20, 31][..])
        );
        assert_eq!(items[0].permutation.as_deref(), Some(&[1, 0][..]));
        assert!(items[1].pass1_prompt_ids.is_none());

        let bad = r#"{"row_id":"r0","prompt_ids":[1,2],"letter_ids":[10,11],"random_tokens":true}"#;
        let err = parse_prompt_suite_str(bad).unwrap_err();
        assert!(err.contains("random token streams are refused"), "{err}");

        let dup = format!("{jsonl}{jsonl}");
        let err = parse_prompt_suite_str(&dup).unwrap_err();
        assert!(err.contains("duplicate row_id"), "{err}");
    }

    #[test]
    fn builds_cross_backend_leg_json_with_real_stage_samples() {
        let items = vec![ScoredItem {
            row_id: "p1".into(),
            letter_logits: vec![3.0, 0.2, -1.5],
            pass1_letter_logits: Some(vec![0.2, 3.0, -1.5]),
            permutation: Some(vec![1, 0]),
        }];
        let stages = StageSamplesMs {
            total_ms: vec![12.5, 12.1],
            prefill_ms: vec![7.0, 6.8],
            decode_ms: vec![5.5, 5.3],
            digest_ms: vec![0.0, 0.0],
        };
        let val = build_leg_json("qd-metal", "sha256-metal-test", &items, &stages);
        assert_eq!(val["backend"], "qd-metal");
        assert_eq!(val["weight_digest"], "sha256-metal-test");
        assert_eq!(val["items"][0]["row_id"], "p1");
        assert_eq!(
            val["stage_samples_ms"]["total_ms"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }
}
