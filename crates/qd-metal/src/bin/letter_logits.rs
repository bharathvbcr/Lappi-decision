//! The letter-logits harness: qd-metal's served letter readout on a rows file the torch scorer also
//! reads, written in the layout `tools/job_lora_run.py` writes, so a probe can count where the two
//! backends' decisions differ.
//!
//! ```text
//! qd-metal-letter-logits --snapshot <dir> --model-sha256 <hex> --rows <rows.jsonl> \
//!     --rows-sha256 <hex> --set <name> --arm <name> --out <dir> --probe <name> --wall-clock-cap-s <s> \
//!     [--window-tokens <n>]
//! ```
//!
//! Per row, batch 1 with seq equal to the row's own length (no padding; `Model::run` has no mask):
//! one forward from nothing, then at the last position
//!
//! * `<arm>`: [`Model::score`] over the row's k letter ids, the path `qd-metal-serve` decodes a
//!   letter slot with (final norm and the tied bf16 embedding, all in f32);
//! * `<arm>-bf16state`: the torch scorer's readout, the final-norm state rounded to bf16
//!   ([`Model::final_hidden`]) dotted with the bf16 embedding rows in f32. Descriptive: it separates
//!   the readout's rounding from the tower's kernels.
//!
//! The rows' token ids are used as they are; nothing is re-tokenized. Refused before the GPU opens:
//! a rows file that does not hash to its pin, a bad row, a weights file that does not hash to its
//! pin, an output that exists, and rows from a held-out path written outside one. A model that
//! carries a D17 is refused (a fresh [`Model::load`] carries none). Exit 0 when both arms were
//! written, 2 when it refused before the GPU opened, 1 when it failed after.
//!
//! The summary printed on stdout carries `served_latency`: per-row milliseconds of `Model::run` plus
//! `Model::score` (nearest-rank p50/p90/p99, max, mean), the bf16-state readout left outside it.
//!
//! **`--readout d17` (lane W, 2026-12-04).** For a merged release (`qd-merge-lora` with a D17
//! adapter, `release_manifest.json` in `qd-lora-merged-release.v1`): the release is admitted by
//! `qd_export::lora_merge::verify_merged_release` against `--expect-base-sha256`,
//! `--expect-adapter-sha256`, `--expect-rank` and `--expect-alpha` (all four required, and given
//! only with `--readout d17`), and refused before the GPU opens when a pin, a file or the `d17`
//! block does not match, or when the release carries no D17. Every row's option letters must be
//! the first k of A..P. The model then carries the release's D17 (`open_answer_delta`, the loader
//! serving uses) and `Model::score` reads all 17 rows, A..P then noul, at the last position; the
//! one arm `<arm>` is written by `letter_rows::write_d17_arm` (no bf16-state arm: that readout is
//! the tied embedding's, which D17 changes).
//!
//! **This runs on the GPU** and loads the 4.5 GB weights: run it under `tools/mac_heavy.sh`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use qd_export::lora_merge::{AdapterPins, verify_merged_release};
use qd_metal::letter_rows::{self, LetterRow};
use qd_metal::model::{Model, weights_file};
use qd_metal::tokenizer::QwenTokenizer;
use qd_metal::{MetalError, Result};
use serde_json::{Value, json};

/// Rows between progress lines on stderr.
const PROGRESS_EVERY: usize = 200;
/// No cap above a day is accepted.
const MAX_CAP_S: f64 = 86_400.0;

struct Args {
    snapshot: PathBuf,
    model_sha256: String,
    rows: PathBuf,
    rows_sha256: String,
    set: String,
    arm: String,
    out: PathBuf,
    probe: String,
    cap_s: f64,
    /// `Some` with the release's expected pins for `--readout d17`; `None` for the letter readout.
    d17: Option<AdapterPins>,
    /// The longest row scored, in tokens (`--window`, default the registration's eval/serve
    /// window, [`letter_rows::EVAL_SERVE_WINDOW`]).
    window: usize,
}

const EXPECT_FLAGS: [&str; 4] = [
    "--expect-base-sha256",
    "--expect-adapter-sha256",
    "--expect-rank",
    "--expect-alpha",
];

fn parse_args() -> std::result::Result<Args, String> {
    let mut m: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let known = [
            "--snapshot",
            "--model-sha256",
            "--rows",
            "--rows-sha256",
            "--set",
            "--arm",
            "--out",
            "--probe",
            "--wall-clock-cap-s",
            "--readout",
            "--window",
            "--expect-base-sha256",
            "--expect-adapter-sha256",
            "--expect-rank",
            "--expect-alpha",
        ];
        if !known.contains(&flag.as_str()) {
            return Err(format!("unknown argument {flag:?}"));
        }
        let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        if m.insert(flag.clone(), v).is_some() {
            return Err(format!("{flag} was given twice"));
        }
    }
    let readout = m
        .remove("--readout")
        .unwrap_or_else(|| "letters".to_string());
    let window = match m.remove("--window") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|e| format!("--window {v:?}: {e}"))?,
        None => letter_rows::EVAL_SERVE_WINDOW,
    };
    if !(1..=letter_rows::MAX_ROW_TOKENS).contains(&window) {
        return Err(format!(
            "--window {window} is outside 1..={}",
            letter_rows::MAX_ROW_TOKENS
        ));
    }
    let given: Vec<&str> = EXPECT_FLAGS
        .into_iter()
        .filter(|f| m.contains_key(*f))
        .collect();
    let d17 = match readout.as_str() {
        "letters" => {
            if !given.is_empty() {
                return Err(format!(
                    "{given:?} pin a merged release's D17 and are given only with --readout d17"
                ));
            }
            None
        }
        "d17" => {
            let mut pin = |f: &str| {
                m.remove(f)
                    .ok_or_else(|| format!("--readout d17 needs {f} (all of {EXPECT_FLAGS:?})"))
            };
            let base_sha256 = pin("--expect-base-sha256")?;
            let adapter_sha256 = pin("--expect-adapter-sha256")?;
            let rank = pin("--expect-rank")?
                .parse()
                .map_err(|e| format!("--expect-rank: {e}"))?;
            let alpha = pin("--expect-alpha")?
                .parse()
                .map_err(|e| format!("--expect-alpha: {e}"))?;
            Some(AdapterPins {
                base_sha256,
                adapter_sha256,
                rank,
                alpha,
            })
        }
        other => return Err(format!("--readout {other:?} is not letters or d17")),
    };
    let mut take = |f: &str| m.remove(f).ok_or_else(|| format!("{f} is required"));
    let cap_s: f64 = take("--wall-clock-cap-s")?
        .parse()
        .map_err(|e| format!("--wall-clock-cap-s: {e}"))?;
    if !(cap_s > 0.0 && cap_s <= MAX_CAP_S) {
        return Err(format!(
            "--wall-clock-cap-s {cap_s} is outside (0, {MAX_CAP_S}]"
        ));
    }
    Ok(Args {
        snapshot: PathBuf::from(take("--snapshot")?),
        model_sha256: take("--model-sha256")?,
        rows: PathBuf::from(take("--rows")?),
        rows_sha256: take("--rows-sha256")?,
        set: take("--set")?,
        arm: take("--arm")?,
        out: PathBuf::from(take("--out")?),
        probe: take("--probe")?,
        cap_s,
        d17,
        window,
    })
}

/// What is checked before the GPU opens.
struct Admitted {
    rows: Vec<LetterRow>,
    model_sha256: String,
    served: String,
    bf16state: String,
    /// The 17 readout ids (A..P then noul), for `--readout d17`.
    d17_ids: Option<[u32; 17]>,
}

fn admit(a: &Args) -> std::result::Result<Admitted, String> {
    let rows = letter_rows::read_rows(&a.rows, &a.rows_sha256)?;
    if let Some(r) = rows.iter().find(|r| r.ids.len() > a.window) {
        return Err(format!(
            "row {}: {} ids, over the window of {} tokens; rows are cut by the registration's \
             truncation function before they reach a scorer, never here",
            r.i,
            r.ids.len(),
            a.window
        ));
    }
    letter_rows::check_out_dir(&a.rows, &a.out)?;
    let served = a.arm.clone();
    let bf16state = format!("{}-bf16state", a.arm);
    let arms: Vec<&String> = if a.d17.is_some() {
        vec![&served]
    } else {
        vec![&served, &bf16state]
    };
    for arm in arms {
        for suffix in ["logits.f32", "index.json"] {
            let p = a.out.join(format!("{arm}.{suffix}"));
            if p.exists() {
                return Err(format!(
                    "{} exists; an output is never overwritten",
                    p.display()
                ));
            }
        }
    }
    let wf = weights_file(&a.snapshot).map_err(|e| e.to_string())?;
    let got =
        qd_runtime::hex(&qd_export::safetensors::sha256_file(&wf).map_err(|e| e.to_string())?);
    if got != a.model_sha256 {
        return Err(format!(
            "{}: sha256 is {got}, not the pinned {}",
            wf.display(),
            a.model_sha256
        ));
    }
    let d17_ids = match &a.d17 {
        Some(pins) => Some(admit_d17(a, pins, &rows)?),
        None => None,
    };
    Ok(Admitted {
        rows,
        model_sha256: got,
        served,
        bf16state,
        d17_ids,
    })
}

/// `--readout d17`: the merged release verified against the pins, carrying a D17, and rows whose
/// option letters are the first k of A..P; the 17 readout ids.
fn admit_d17(
    a: &Args,
    pins: &AdapterPins,
    rows: &[LetterRow],
) -> std::result::Result<[u32; 17], String> {
    let release = verify_merged_release(&a.snapshot, Some(pins)).map_err(|e| e.to_string())?;
    if release.d17.is_none() {
        return Err(format!(
            "{}: the release carries no D17 (its manifest's d17 is null); --readout d17 reads one",
            a.snapshot.display()
        ));
    }
    let tok = QwenTokenizer::load(&a.snapshot.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let ids = *tok.letter_ids();
    for r in rows {
        if r.letters.as_slice() != &ids[..r.k] {
            return Err(format!(
                "row {}: its option letters are not the first {} of A..P; the D17 readout scores A..P then noul in that order",
                r.i, r.k
            ));
        }
    }
    Ok(ids)
}

fn forward(a: &Args, adm: &Admitted) -> Result<Value> {
    let rt = tessl::GpuRuntime::new().map_err(MetalError::Gpu)?;
    rt.set_async_encode(true).map_err(MetalError::Gpu)?;
    let t_load = Instant::now();
    let model = Model::load(&rt, &a.snapshot)?;
    let load_s = t_load.elapsed().as_secs_f64();
    if let Some(ids) = adm.d17_ids {
        return forward_d17(a, adm, &rt, model, ids, load_s);
    }
    if model.has_answer_delta() {
        return Err(MetalError::Input(
            "the model carries a D17; this harness reads the tied embedding only".into(),
        ));
    }
    let t0 = Instant::now();
    let mut served = Vec::with_capacity(adm.rows.len());
    let mut row_ms = Vec::with_capacity(adm.rows.len());
    let mut bf16state = Vec::with_capacity(adm.rows.len());
    for (n, r) in adm.rows.iter().enumerate() {
        if t0.elapsed().as_secs_f64() >= a.cap_s {
            return Err(MetalError::Input(format!(
                "the wall-clock cap of {} s was reached after {n} of {} rows",
                a.cap_s,
                adm.rows.len()
            )));
        }
        let t = u32::try_from(r.ids.len())
            .map_err(|_| MetalError::Input(format!("row {}: too many ids", r.i)))?;
        let t_row = Instant::now();
        let out = model.run(&r.ids, 1, t, None, false, None)?;
        let s = model.score(&out, &[t - 1], &r.letters)?;
        row_ms.push(t_row.elapsed().as_secs_f64() * 1e3);
        if s.n_answers != r.k || s.logits.len() != r.k {
            return Err(MetalError::Input(format!(
                "row {}: {} scores for k {}",
                r.i,
                s.logits.len(),
                r.k
            )));
        }
        served.push(s.logits);
        let hidden = model.final_hidden(&out, &[t - 1])?;
        let emb = model.embedding_rows_bf16(&r.letters)?;
        bf16state
            .push(letter_rows::bf16_state_logits(&hidden, &emb, r.k).map_err(MetalError::Input)?);
        if (n + 1) % PROGRESS_EVERY == 0 {
            eprintln!(
                "qd-metal-letter-logits: {} / {} rows, {:.0} s",
                n + 1,
                adm.rows.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let forward_s = t0.elapsed().as_secs_f64();
    let common = json!({
        "probe": a.probe,
        "device": format!("metal ({})", rt.device_name()),
        "dtype": "bf16",
        "snapshot": a.snapshot.display().to_string(),
        "model_sha256": adm.model_sha256,
        "rows_file": a.rows.display().to_string(),
        "rows_sha256": a.rows_sha256,
        "batch": "1 row per forward, seq = the row's length, no padding",
        "window": a.window,
    });
    let with = |readout: &str, readout_id: &str| {
        let mut v = common.clone();
        v["readout"] = json!(readout);
        v["readout_id"] = json!(readout_id);
        v
    };
    let w = |e: String| MetalError::Ledger(e);
    let served_sha = letter_rows::write_arm(
        &a.out,
        &adm.served,
        &a.set,
        &adm.rows,
        &served,
        &with(
            "served: Model::score at the last position (final norm and the tied bf16 embedding, f32)",
            "letter",
        ),
    )
    .map_err(w)?;
    let bf16_sha = letter_rows::write_arm(
        &a.out,
        &adm.bf16state,
        &a.set,
        &adm.rows,
        &bf16state,
        &with(
            "descriptive: Model::final_hidden (bf16-rounded final-norm state) . bf16 embedding rows, f32",
            "letter-bf16state",
        ),
    )
    .map_err(w)?;
    Ok(json!({
        "set": a.set,
        "n": adm.rows.len(),
        "load_s": load_s,
        "forward_s": forward_s,
        "served_latency": letter_rows::latency_summary(&row_ms),
        "served_latency_scope": "per row: Model::run (one forward from nothing, batch 1, seq = the row's length) and Model::score, which waits for the GPU; the bf16-state readout runs after and is outside it",
        "row_tokens": {
            "total": adm.rows.iter().map(|r| r.ids.len()).sum::<usize>(),
            "max": adm.rows.iter().map(|r| r.ids.len()).max().unwrap_or(0),
        },
        "arms": {
            adm.served.clone(): served_sha,
            adm.bf16state.clone(): bf16_sha,
        },
        "out": a.out.display().to_string(),
    }))
}

/// `--readout d17`: the release's D17 on the model, all 17 rows scored per row, one arm written.
fn forward_d17(
    a: &Args,
    adm: &Admitted,
    rt: &tessl::GpuRuntime,
    mut model: Model,
    ids: [u32; 17],
    load_s: f64,
) -> Result<Value> {
    let Some(delta) = qd_metal::weights::open_answer_delta(&a.snapshot, model.config().hidden)?
    else {
        return Err(MetalError::Weights(format!(
            "{}: no D17 to load, though the admission found one",
            a.snapshot.display()
        )));
    };
    model.set_answer_delta(delta, ids)?;
    let t0 = Instant::now();
    let mut served = Vec::with_capacity(adm.rows.len());
    let mut row_ms = Vec::with_capacity(adm.rows.len());
    for (n, r) in adm.rows.iter().enumerate() {
        if t0.elapsed().as_secs_f64() >= a.cap_s {
            return Err(MetalError::Input(format!(
                "the wall-clock cap of {} s was reached after {n} of {} rows",
                a.cap_s,
                adm.rows.len()
            )));
        }
        let t = u32::try_from(r.ids.len())
            .map_err(|_| MetalError::Input(format!("row {}: too many ids", r.i)))?;
        let t_row = Instant::now();
        let out = model.run(&r.ids, 1, t, None, false, None)?;
        let s = model.score(&out, &[t - 1], &ids)?;
        row_ms.push(t_row.elapsed().as_secs_f64() * 1e3);
        if s.logits.len() != ids.len() {
            return Err(MetalError::Input(format!(
                "row {}: {} scores for the 17 D17 rows",
                r.i,
                s.logits.len()
            )));
        }
        served.push(s.logits);
        if (n + 1) % PROGRESS_EVERY == 0 {
            eprintln!(
                "qd-metal-letter-logits: {} / {} rows, {:.0} s",
                n + 1,
                adm.rows.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let forward_s = t0.elapsed().as_secs_f64();
    let pins = a.d17.as_ref().map(|p| {
        json!({"base_sha256": p.base_sha256, "adapter_sha256": p.adapter_sha256, "rank": p.rank, "alpha": p.alpha})
    });
    let meta = json!({
        "probe": a.probe,
        "device": format!("metal ({})", rt.device_name()),
        "dtype": "bf16",
        "snapshot": a.snapshot.display().to_string(),
        "model_sha256": adm.model_sha256,
        "rows_file": a.rows.display().to_string(),
        "rows_sha256": a.rows_sha256,
        "batch": "1 row per forward, seq = the row's length, no padding",
        "window": a.window,
        "readout": "served: Model::score over A..P then noul at the last position, the answer rows embed[id] + the release's D17 (f32)",
        "release_pins": pins,
        "d17_file_sha256": model.answer_delta_digest().map(|d| qd_runtime::hex(&d)),
    });
    let sha = letter_rows::write_d17_arm(&a.out, &adm.served, &a.set, &adm.rows, &served, &meta)
        .map_err(MetalError::Ledger)?;
    Ok(json!({
        "set": a.set,
        "n": adm.rows.len(),
        "load_s": load_s,
        "forward_s": forward_s,
        "readout": "d17",
        "served_latency": letter_rows::latency_summary(&row_ms),
        "served_latency_scope": "per row: Model::run (one forward from nothing, batch 1, seq = the row's length) and Model::score over the 17 D17 rows",
        "row_tokens": {
            "total": adm.rows.iter().map(|r| r.ids.len()).sum::<usize>(),
            "max": adm.rows.iter().map(|r| r.ids.len()).max().unwrap_or(0),
        },
        "arms": { adm.served.clone(): sha },
        "out": a.out.display().to_string(),
    }))
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("qd-metal-letter-logits: {e}");
            return ExitCode::from(2);
        }
    };
    let adm = match admit(&args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("qd-metal-letter-logits: refused: {e}");
            return ExitCode::from(2);
        }
    };
    match forward(&args, &adm) {
        Ok(summary) => {
            println!("{summary}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("qd-metal-letter-logits: failed: {e}");
            ExitCode::from(1)
        }
    }
}
