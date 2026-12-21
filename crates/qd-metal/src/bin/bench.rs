//! Prefill throughput of qd-metal on the real 2B weights, and the latency of one decision.
//!
//! ```text
//! cargo run --release -p qd-metal --bin qd-metal-bench                 # T = 1024, 2048, 8192
//! cargo run --release -p qd-metal --bin qd-metal-bench -- 1024 4096    # chosen T
//! cargo run --release -p qd-metal --bin qd-metal-bench -- --decision T=512,2048,8192 k=4 \
//!     --ledger ledger/mac-qd-metal-<date>.jsonl                        # writes a quick row
//! cargo run --release -p qd-metal --bin qd-metal-bench -- --score-prompts \
//!     --model <snapshot-dir> --prompts <prompts.jsonl>                 # JSON logits + timings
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

    struct PromptItem {
        row_id: String,
        prompt_ids: Vec<u32>,
        letter_ids: Vec<u32>,
        pass1_prompt_ids: Option<Vec<u32>>,
        permutation: Option<Vec<usize>>,
    }

    fn parse_u32_array(obj: &serde_json::Value, key: &str, lineno: usize) -> Result<Vec<u32>> {
        let arr = obj
            .get(key)
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| MetalError::Input(format!("line {lineno}: missing {key:?} array")))?;
        if arr.is_empty() {
            return Err(MetalError::Input(format!(
                "line {lineno}: {key:?} must not be empty"
            )));
        }
        arr.iter()
            .enumerate()
            .map(|(idx, v)| {
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| {
                        MetalError::Input(format!("line {lineno}: {key}[{idx}] is not a valid u32"))
                    })
            })
            .collect()
    }

    fn load_prompt_suite(path: &std::path::Path) -> Result<Vec<PromptItem>> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            MetalError::Input(format!("failed to read prompts {}: {e}", path.display()))
        })?;
        let mut items = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (idx, line) in raw.lines().enumerate() {
            let lineno = idx + 1;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let obj: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
                MetalError::Input(format!("{}:{lineno}: invalid JSON: {e}", path.display()))
            })?;
            if obj
                .get("random_tokens")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                return Err(MetalError::Input(format!(
                    "{}:{lineno}: random token streams are refused",
                    path.display()
                )));
            }
            let row_id = obj
                .get("row_id")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    MetalError::Input(format!(
                        "{}:{lineno}: missing non-empty row_id",
                        path.display()
                    ))
                })?
                .to_string();
            if !seen.insert(row_id.clone()) {
                return Err(MetalError::Input(format!(
                    "{}:{lineno}: duplicate row_id {row_id:?}",
                    path.display()
                )));
            }
            let prompt_ids = parse_u32_array(&obj, "prompt_ids", lineno)?;
            let letter_ids = parse_u32_array(&obj, "letter_ids", lineno)?;
            let pass1_prompt_ids = if obj.get("pass1_prompt_ids").is_some_and(|v| !v.is_null()) {
                Some(parse_u32_array(&obj, "pass1_prompt_ids", lineno)?)
            } else {
                None
            };
            let permutation =
                if let Some(arr) = obj.get("permutation").and_then(serde_json::Value::as_array) {
                    let mut perm = Vec::with_capacity(arr.len());
                    for (p_idx, v) in arr.iter().enumerate() {
                        let n = v
                            .as_u64()
                            .and_then(|u| usize::try_from(u).ok())
                            .ok_or_else(|| {
                                MetalError::Input(format!(
                                    "line {lineno}: permutation[{p_idx}] is not a non-negative int"
                                ))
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
            return Err(MetalError::Input(format!(
                "{}: prompt suite is empty",
                path.display()
            )));
        }
        Ok(items)
    }

    fn run_score_prompts(argv: &[String]) -> Result<String> {
        let mut model_path: Option<std::path::PathBuf> = None;
        let mut prompts_path: Option<std::path::PathBuf> = None;
        let mut it = argv.iter();
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--score-prompts" => {}
                "--model" => {
                    let v = it
                        .next()
                        .ok_or_else(|| MetalError::Input("--model requires a path".into()))?;
                    model_path = Some(std::path::PathBuf::from(v));
                }
                "--prompts" => {
                    let v = it
                        .next()
                        .ok_or_else(|| MetalError::Input("--prompts requires a path".into()))?;
                    prompts_path = Some(std::path::PathBuf::from(v));
                }
                other => {
                    return Err(MetalError::Input(format!("unknown argument {other:?}")));
                }
            }
        }
        let model_path = model_path
            .ok_or_else(|| MetalError::Input("--model <snapshot-dir> is required".into()))?;
        let prompts_path = prompts_path
            .ok_or_else(|| MetalError::Input("--prompts <prompts.jsonl> is required".into()))?;
        let prompts = load_prompt_suite(&prompts_path)?;

        let rt = tessl::GpuRuntime::new().map_err(MetalError::Gpu)?;
        rt.set_async_encode(true).map_err(MetalError::Gpu)?;
        let model = Model::load(&rt, &model_path)?;

        let mut out_items = Vec::with_capacity(prompts.len());
        let mut prefill_ms = Vec::with_capacity(prompts.len());
        let mut decode_ms = Vec::with_capacity(prompts.len());
        let mut digest_ms = Vec::with_capacity(prompts.len());
        let mut total_ms = Vec::with_capacity(prompts.len());

        for item in &prompts {
            let last0 = u32::try_from(item.prompt_ids.len() - 1)
                .map_err(|_| MetalError::Input("prompt_ids length overflows u32".into()))?;
            let t0 = Instant::now();
            let (out0, _state0) = model.prefill(&item.prompt_ids)?;
            let scores0 = model.score(&out0, &[last0], &item.letter_ids)?;
            let p_ms = t0.elapsed().as_secs_f64() * 1e3;
            if let Some(bad) = scores0.logits.iter().find(|x| !x.is_finite()) {
                return Err(MetalError::Gpu(format!(
                    "row {}: non-finite pass0 logit {bad}",
                    item.row_id
                )));
            }

            let mut rec = serde_json::json!({
                "row_id": item.row_id,
                "letter_logits": scores0.logits,
            });

            let d_ms = if let Some(ref pass1_ids) = item.pass1_prompt_ids {
                let last1 = u32::try_from(pass1_ids.len() - 1).map_err(|_| {
                    MetalError::Input("pass1_prompt_ids length overflows u32".into())
                })?;
                let t1 = Instant::now();
                let (out1, _state1) = model.prefill(pass1_ids)?;
                let scores1 = model.score(&out1, &[last1], &item.letter_ids)?;
                let ms = t1.elapsed().as_secs_f64() * 1e3;
                if let Some(bad) = scores1.logits.iter().find(|x| !x.is_finite()) {
                    return Err(MetalError::Gpu(format!(
                        "row {}: non-finite pass1 logit {bad}",
                        item.row_id
                    )));
                }
                rec["pass1_letter_logits"] = serde_json::json!(scores1.logits);
                if let Some(ref perm) = item.permutation {
                    rec["permutation"] = serde_json::json!(perm);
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

        let payload = serde_json::json!({
            "backend": "qd-metal",
            "weight_digest": model.weight_hash(),
            "items": out_items,
            "stage_samples_ms": {
                "prefill_ms": prefill_ms,
                "decode_ms": decode_ms,
                "digest_ms": digest_ms,
                "total_ms": total_ms,
            }
        });
        serde_json::to_string(&payload)
            .map_err(|e| MetalError::Input(format!("failed to serialize output JSON: {e}")))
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
        if argv
            .iter()
            .any(|a| a == "--score-prompts" || a == "--prompts")
        {
            return match run_score_prompts(&argv) {
                Ok(json_out) => {
                    println!("{json_out}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("qd-metal-bench --score-prompts: NOT RUN: {e}");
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
