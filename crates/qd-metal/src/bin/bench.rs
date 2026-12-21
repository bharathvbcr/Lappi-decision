//! Prefill throughput of qd-metal on the real 2B weights, and the latency of one decision.
//!
//! ```text
//! cargo run --release -p qd-metal --bin qd-metal-bench                 # T = 1024, 2048, 8192
//! cargo run --release -p qd-metal --bin qd-metal-bench -- 1024 4096    # chosen T
//! cargo run --release -p qd-metal --bin qd-metal-bench -- --decision T=512,2048,8192 k=4 \
//!     --ledger ledger/mac-qd-metal-<date>.jsonl                        # writes a quick row
//! cargo run --release -p qd-metal --bin qd-metal-bench -- --prompts suite.jsonl --model <dir>
//! ```
//!
//! `--decision` is `qd_metal::decision`: prefill + 2 read-only passes + 3 state digests +
//! readback, interleaved over `--arms` (default and only arm `product`; an A/B adds an arm per
//! flag it varies), min-of-7 and median, `tessl::infer_trace` counts, one `throughput` row.
//! Exit 0 when the row says completed and every sample agreed bit for bit, 1 when it records a
//! failed check, 2 when it could not run.
//!
//! The rest of this header is the prefill-only mode, which prints and writes no row.
//!
//! **This runs on the GPU.** What is timed is what `MetalBackend::prefill` + one answer does:
//! host embedding gather, all layers with the prefix state kept (conv, GDN, KV), final norm and
//! the 17 answer rows at the last position only — no full-vocabulary LM head. Wall clock from
//! the first host write to the scores being read back, median of `ITERS` after `WARMUP`.
//! A run whose scores are not finite is refused before anything is timed.
//!
//! The token ids are this file's own source, tokenized and repeated to length: throughput does
//! not depend on which tokens, and the bench then needs nothing outside the crate and snapshot.

#[cfg(any(target_os = "macos", test))]
mod prompt_score_contract {
    use std::collections::HashSet;

    use serde_json::{Value, json};

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct PromptItem {
        pub row_id: String,
        pub prompt_ids: Vec<u32>,
        pub letter_ids: Vec<u32>,
        pub pass1_prompt_ids: Option<Vec<u32>>,
        pub permutation: Option<Vec<usize>>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct ScoredRow {
        pub row_id: String,
        pub letter_logits: Vec<f64>,
        pub pass1_letter_logits: Option<Vec<f64>>,
        pub permutation: Option<Vec<usize>>,
        pub prefill_ms: f64,
        pub decode_ms: f64,
        pub digest_ms: f64,
        pub total_ms: f64,
    }

    fn parse_u32_vec(v: &Value, key: &str, lineno: usize) -> std::result::Result<Vec<u32>, String> {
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

    fn parse_opt_u32_vec(
        v: &Value,
        key: &str,
        lineno: usize,
    ) -> std::result::Result<Option<Vec<u32>>, String> {
        match v.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(_) => parse_u32_vec(v, key, lineno).map(Some),
        }
    }

    fn parse_opt_usize_vec(
        v: &Value,
        key: &str,
        lineno: usize,
    ) -> std::result::Result<Option<Vec<usize>>, String> {
        match v.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Array(arr)) => arr
                .iter()
                .map(|x| {
                    x.as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| format!("line {lineno}: {key:?} element is not a usize"))
                })
                .collect::<std::result::Result<Vec<_>, _>>()
                .map(Some),
            Some(_) => Err(format!("line {lineno}: field {key:?} must be an array")),
        }
    }

    pub fn parse_prompt_suite_str(raw: &str) -> std::result::Result<Vec<PromptItem>, String> {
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

    pub fn serialize_scored_row_jsonl(row: &ScoredRow) -> std::result::Result<String, String> {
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
}

#[cfg(target_os = "macos")]
mod imp {
    use std::process::ExitCode;
    use std::time::Instant;

    use qd_metal::model::Model;
    use qd_metal::tokenizer::QwenTokenizer;
    use qd_metal::{MetalError, Result};

    const WARMUP: usize = qd_metal::decision::DEFAULT_WARMUP;
    const ITERS: usize = qd_metal::decision::DEFAULT_ITERS;
    const DEFAULT_T: [usize; 3] = [1024, 2048, 8192];

    fn run() -> Result<()> {
        let mut ts = Vec::new();
        let mut warmup = WARMUP;
        let mut iters = ITERS;
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            match a.as_str() {
                "--warmup" => {
                    let v = args
                        .next()
                        .ok_or_else(|| MetalError::Input("--warmup needs a value".into()))?;
                    warmup = v.parse().map_err(|_| {
                        MetalError::Input(format!("--warmup: {v:?} is not a count"))
                    })?;
                }
                "--iters" => {
                    let v = args
                        .next()
                        .ok_or_else(|| MetalError::Input("--iters needs a value".into()))?;
                    iters = v
                        .parse()
                        .map_err(|_| MetalError::Input(format!("--iters: {v:?} is not a count")))?;
                    if iters == 0 {
                        return Err(MetalError::Input("--iters must be positive".into()));
                    }
                }
                _ => {
                    let t: usize = a.parse().map_err(|_| {
                        MetalError::Input(format!("expected a token count, got {a:?}"))
                    })?;
                    if t == 0 {
                        return Err(MetalError::Input("T must be positive".into()));
                    }
                    ts.push(t);
                }
            }
        }
        if ts.is_empty() {
            ts = DEFAULT_T.to_vec();
        }
        let snapshot = qd_metal::config::resolve_snapshot(None)?;
        let tok = QwenTokenizer::load(&snapshot.join("tokenizer.json"))?;
        let base = tok.encode(include_str!("../model.rs"))?;
        if base.is_empty() {
            return Err(MetalError::Input("no tokens to repeat".into()));
        }

        let rt = tessl::GpuRuntime::new().map_err(MetalError::Gpu)?;
        rt.set_async_encode(true).map_err(MetalError::Gpu)?;
        println!("device: {}", rt.device_name());
        let t0 = Instant::now();
        let model = Model::load(&rt, &snapshot)?;
        println!("weights loaded in {:.1} s", t0.elapsed().as_secs_f64());
        let letters = tok.letter_ids().to_vec();

        let nf = qd_metal::decision::measure_noise_floor_ms(
            qd_metal::decision::DEFAULT_NOISE_FLOOR_SAMPLES,
        );
        println!(
            "host noise floor ({} samples): min {:.4} ms, median {:.4} ms, p95 {:.4} ms, iqr {:.4} ms",
            nf.samples, nf.min_ms, nf.median_ms, nf.p95_ms, nf.iqr_ms
        );
        println!(
            "{:>6} {:>10} {:>10} {:>10} {:>10} {:>19} {:>10} {:>10} {:>10}",
            "T",
            "median ms",
            "min ms",
            "p95 ms",
            "iqr ms",
            "ci95 ms",
            "tok/s",
            "launches",
            "state MB"
        );
        for &t in &ts {
            let ids: Vec<u32> = base.iter().copied().cycle().take(t).collect();
            let last = u32::try_from(t - 1).map_err(|_| MetalError::Input("T too large".into()))?;
            let once = || -> Result<(f64, usize)> {
                let start = Instant::now();
                let (out, state) = model.prefill(&ids)?;
                let scores = model.score(&out, &[last], &letters)?;
                let ms = start.elapsed().as_secs_f64() * 1e3;
                if let Some(bad) = scores.logits.iter().find(|x| !x.is_finite()) {
                    return Err(MetalError::Gpu(format!(
                        "T={t}: non-finite answer logit {bad}"
                    )));
                }
                Ok((ms, state.nbytes()))
            };
            rt.take_dispatch_count();
            let (_, state_bytes) = once()?;
            let launches = rt.take_dispatch_count();
            for _ in 1..warmup {
                once()?;
            }
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                samples.push(once()?.0);
            }
            let min = qd_metal::decision::min(&samples);
            let med = qd_metal::decision::median(&samples);
            let p95 = qd_metal::decision::p95(&samples);
            let iqr = qd_metal::decision::iqr(&samples);
            let (ci_lo, ci_hi) = qd_metal::decision::bootstrap_median_ci95(
                &samples,
                qd_metal::decision::DEFAULT_BOOTSTRAP_RESAMPLES,
                0,
            );
            println!(
                "{t:>6} {med:>10.2} {min:>10.2} {p95:>10.2} {iqr:>10.2} [{ci_lo:>7.2}, {ci_hi:>7.2}] {:>10.0} {launches:>10} {:>10.1}",
                t as f64 / med * 1e3,
                state_bytes as f64 / 1e6
            );
        }
        println!(
            "timed: embed gather + {} layers (state kept) + final norm + 17 answer rows at the last \
             position; median of {iters} after {warmup} warm-up",
            model.config().n_layers()
        );
        Ok(())
    }

    /// `--decision`: returns whether the row records completed with every arm bit-identical.
    fn run_decision(argv: &[String]) -> Result<bool> {
        use qd_metal::decision::{self, RowTarget};
        use qd_metal::ledger::{Provenance, TreeState};

        let started = Instant::now();
        let args = decision::parse_args(argv)?;
        let snapshot = qd_metal::config::resolve_snapshot(args.snapshot.as_deref())?;
        let tok = QwenTokenizer::load(&snapshot.join("tokenizer.json"))?;
        let answers = tok.answer_ids(args.k + 1)?;
        // Everything that can be refused on the host is refused before the GPU opens.
        let prompts = args
            .ts
            .iter()
            .map(|&t| decision::build_prompt(&tok, t, args.k))
            .collect::<Result<Vec<_>>>()?;
        let writing = match &args.row {
            RowTarget::Ledger(path) => Some(path.as_path()),
            RowTarget::None => None,
        };
        let provenance = Provenance::of(None, writing)?;
        println!("tessl: {}", provenance.tessl.describe());

        let rt = args.runtime.open()?;
        tessl::infer_trace::set_enabled(true);
        let kind = args.runtime.name();
        println!("device: {}, runtime {kind}", rt.device_name());
        let t0 = Instant::now();
        let model = Model::load(&rt, &snapshot)?;
        let load_s = t0.elapsed().as_secs_f64();
        println!(
            "weights loaded in {load_s:.1} s; weight hash {}",
            model.weight_hash()
        );

        let mut results = Vec::with_capacity(prompts.len());
        let mut tessl_after = provenance.tessl.clone();
        for p in &prompts {
            let before = TreeState::read(&provenance.tessl.dir)?;
            let r = decision::run_t(&model, p, &answers, &args.arms, args.warmup, args.iters)?;
            tessl_after = TreeState::read(&provenance.tessl.dir)?;
            let moved = before != provenance.tessl || tessl_after != before;
            println!(
                "T={:>5} prefix {:>5} tok, passes {}+{} tok",
                p.target,
                p.prefix.len(),
                p.passes[0].len(),
                p.passes[1].len()
            );
            for a in &r.arms {
                let total: Vec<f64> = a.samples.iter().map(|s| s.total_ms).collect();
                let pick = |f: &dyn Fn(&decision::Sample) -> f64| {
                    decision::median(&a.samples.iter().map(f).collect::<Vec<_>>())
                };
                let first = a.samples.first();
                println!(
                    "  {:<14} total min {:8.2} ms  median {:8.2} ms | median prefill {:8.2}  decode {:7.2}  digest {:7.2} | dispatches {:>6} commits {:>4} sync-wait {:>8} us",
                    a.arm.name(),
                    decision::min(&total),
                    decision::median(&total),
                    pick(&|s: &decision::Sample| s.prefill_ms),
                    pick(&|s: &decision::Sample| s.decode_ms[0] + s.decode_ms[1]),
                    pick(&|s: &decision::Sample| s.digest_ms.iter().sum()),
                    first.map_or(0, |s| s.counts.dispatches),
                    first.map_or(0, |s| s.counts.commits),
                    first.map_or(0, |s| s.counts.sync_wait_us),
                );
            }
            let (same, n_same, n) = decision::bit_identical(&r);
            println!("  arms bit-identical: {same} ({n_same}/{n} samples)");
            results.push(r);
            if moved {
                println!(
                    "  tessl changed during this A/B: it is discarded; the row records status failed"
                );
                break;
            }
        }

        let ctx = decision::RunContext {
            device: rt.device_name(),
            snapshot: snapshot.clone(),
            vocab: model.config().vocab,
            weight_hash: model.weight_hash().to_string(),
            tokenizer_hash: tok.hash().to_string(),
            load_s,
            wall_clock_s: started.elapsed().as_secs_f64(),
            provenance,
            tessl_after,
        };
        let row = decision::build_row(&args, &results, &ctx)?;
        // `build_row` owns "completed" (tessl held, every recipe T ran, arms bit-identical); the exit
        // code reads it rather than restating the rule.
        let ok = row.status == qd_train::ledger::Status::Completed;
        match &args.row {
            RowTarget::Ledger(path) => {
                let stamp = qd_metal::ledger::write_row(path, &row)?;
                println!("ledger row {} appended to {}", stamp.row_id, path.display());
            }
            RowTarget::None => {
                println!("--no-ledger: NO ROW WRITTEN; these numbers are not citable")
            }
        }
        Ok(ok)
    }

    fn run_prompt_scoring(argv: &[String]) -> Result<()> {
        use std::path::PathBuf;

        use crate::prompt_score_contract::{
            ScoredRow, parse_prompt_suite_str, serialize_scored_row_jsonl,
        };

        let mut prompts_path: Option<PathBuf> = None;
        let mut model_dir: Option<PathBuf> = None;
        let mut i = 0;
        while i < argv.len() {
            match argv[i].as_str() {
                "--prompts" => {
                    i += 1;
                    let v = argv
                        .get(i)
                        .ok_or_else(|| MetalError::Input("--prompts needs a value".into()))?;
                    prompts_path = Some(PathBuf::from(v));
                }
                "--model" | "--snapshot" => {
                    i += 1;
                    let v = argv.get(i).ok_or_else(|| {
                        MetalError::Input(format!("{} needs a value", argv[i - 1]))
                    })?;
                    model_dir = Some(PathBuf::from(v));
                }
                other => {
                    return Err(MetalError::Input(format!(
                        "unknown prompt-scoring argument {other:?}"
                    )));
                }
            }
            i += 1;
        }
        let prompts_path =
            prompts_path.ok_or_else(|| MetalError::Input("--prompts <path> is required".into()))?;
        let raw = std::fs::read_to_string(&prompts_path)
            .map_err(|e| MetalError::Input(format!("{}: {e}", prompts_path.display())))?;
        let items = parse_prompt_suite_str(&raw).map_err(MetalError::Input)?;

        let snapshot = qd_metal::config::resolve_snapshot(model_dir.as_deref())?;
        let rt = tessl::GpuRuntime::new().map_err(MetalError::Gpu)?;
        rt.set_async_encode(true).map_err(MetalError::Gpu)?;
        let model = Model::load(&rt, &snapshot)?;

        for item in &items {
            let last0 = u32::try_from(item.prompt_ids.len() - 1)
                .map_err(|_| MetalError::Input("prompt_ids length exceeds u32".into()))?;
            let t0 = Instant::now();
            let (out0, _state0) = model.prefill(&item.prompt_ids)?;
            let scores0 = model.score(&out0, &[last0], &item.letter_ids)?;
            let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
            if let Some(bad) = scores0.logits.iter().find(|x| !x.is_finite()) {
                return Err(MetalError::Gpu(format!(
                    "row {}: non-finite pass0 logit {bad}",
                    item.row_id
                )));
            }
            let letter_logits: Vec<f64> = scores0.logits.iter().map(|&v| f64::from(v)).collect();

            let (pass1_letter_logits, decode_ms) = if let Some(p1_ids) = &item.pass1_prompt_ids {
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

            let digest_ms = 0.0;
            let total_ms = prefill_ms + decode_ms + digest_ms;
            let row = ScoredRow {
                row_id: item.row_id.clone(),
                letter_logits,
                pass1_letter_logits,
                permutation: item.permutation.clone(),
                prefill_ms,
                decode_ms,
                digest_ms,
                total_ms,
            };
            let line = serialize_scored_row_jsonl(&row).map_err(MetalError::Input)?;
            println!("{line}");
        }
        Ok(())
    }

    pub fn main() -> ExitCode {
        let argv: Vec<String> = std::env::args().skip(1).collect();
        if argv.first().map(String::as_str) == Some("--decision") {
            return match run_decision(&argv[1..]) {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::from(1),
                Err(e) => {
                    eprintln!("qd-metal-bench --decision: NOT RUN: {e}");
                    ExitCode::from(2)
                }
            };
        }
        if argv.iter().any(|a| a == "--prompts") {
            return match run_prompt_scoring(&argv) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("qd-metal-bench --prompts: NOT RUN: {e}");
                    ExitCode::from(2)
                }
            };
        }
        match run() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("qd-metal-bench: NOT RUN: {e}");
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
    eprintln!("qd-metal-bench: refused: tessl Metal kernels build only on macOS");
    std::process::ExitCode::from(1)
}

#[cfg(test)]
mod tests {
    use super::prompt_score_contract::{
        ScoredRow, parse_prompt_suite_str, serialize_scored_row_jsonl,
    };

    #[test]
    fn parses_prompt_suite_and_rejects_random_tokens_or_duplicates() {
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

        let bad_random =
            r#"{"row_id":"r0","prompt_ids":[1,2],"letter_ids":[10,11],"random_tokens":true}"#;
        let err = parse_prompt_suite_str(bad_random).unwrap_err();
        assert!(err.contains("random token streams are refused"), "{err}");

        let dup = concat!(
            r#"{"row_id":"dup","prompt_ids":[1,2],"letter_ids":[10,11]}"#,
            "\n",
            r#"{"row_id":"dup","prompt_ids":[3,4],"letter_ids":[10,11]}"#,
            "\n"
        );
        let dup_err = parse_prompt_suite_str(dup).unwrap_err();
        assert!(dup_err.contains("duplicate row_id"), "{dup_err}");
    }

    #[test]
    fn serializes_scored_row_jsonl_and_rejects_non_finite_values() {
        let row = ScoredRow {
            row_id: "p1".into(),
            letter_logits: vec![3.0, 0.2, -1.5],
            pass1_letter_logits: Some(vec![0.2, 3.0, -1.5]),
            permutation: Some(vec![1, 0]),
            prefill_ms: 11.4,
            decode_ms: 4.2,
            digest_ms: 0.0,
            total_ms: 15.6,
        };
        let line = serialize_scored_row_jsonl(&row).expect("valid jsonl row");
        assert!(!line.contains('\n'));
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("valid json");
        assert_eq!(parsed["row_id"], "p1");
        assert_eq!(parsed["letter_logits"][0], 3.0);
        assert_eq!(parsed["pass1_letter_logits"][1], 3.0);
        assert_eq!(parsed["permutation"][0], 1);
        assert_eq!(parsed["prefill_ms"], 11.4);
        assert_eq!(parsed["decode_ms"], 4.2);
        assert_eq!(parsed["digest_ms"], 0.0);
        assert_eq!(parsed["total_ms"], 15.6);

        let mut bad_logit = row.clone();
        bad_logit.letter_logits[0] = f64::NAN;
        assert!(serialize_scored_row_jsonl(&bad_logit).is_err());

        let mut bad_time = row;
        bad_time.prefill_ms = f64::INFINITY;
        assert!(serialize_scored_row_jsonl(&bad_time).is_err());
    }
}
