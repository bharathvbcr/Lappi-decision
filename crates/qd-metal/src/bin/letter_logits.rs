//! The letter-logits harness: qd-metal's served letter readout on a rows file the torch scorer also
//! reads, written in the layout `tools/job_lora_run.py` writes, so a probe can count where the two
//! backends' decisions differ.
//!
//! ```text
//! qd-metal-letter-logits --snapshot <dir> --model-sha256 <hex> --rows <rows.jsonl> \
//!     --rows-sha256 <hex> --set <name> --arm <name> --out <dir> --probe <name> --wall-clock-cap-s <s>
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
//! **This runs on the GPU** and loads the 4.5 GB weights: run it under `tools/mac_heavy.sh`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use qd_metal::letter_rows::{self, LetterRow};
use qd_metal::model::{Model, weights_file};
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
}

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
        ];
        if !known.contains(&flag.as_str()) {
            return Err(format!("unknown argument {flag:?}"));
        }
        let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        if m.insert(flag.clone(), v).is_some() {
            return Err(format!("{flag} was given twice"));
        }
    }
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
    })
}

/// What is checked before the GPU opens.
struct Admitted {
    rows: Vec<LetterRow>,
    model_sha256: String,
    served: String,
    bf16state: String,
}

fn admit(a: &Args) -> std::result::Result<Admitted, String> {
    let rows = letter_rows::read_rows(&a.rows, &a.rows_sha256)?;
    letter_rows::check_out_dir(&a.rows, &a.out)?;
    let served = a.arm.clone();
    let bf16state = format!("{}-bf16state", a.arm);
    for arm in [&served, &bf16state] {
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
    Ok(Admitted {
        rows,
        model_sha256: got,
        served,
        bf16state,
    })
}

fn forward(a: &Args, adm: &Admitted) -> Result<Value> {
    let rt = tessl::GpuRuntime::new().map_err(MetalError::Gpu)?;
    rt.set_async_encode(true).map_err(MetalError::Gpu)?;
    let t_load = Instant::now();
    let model = Model::load(&rt, &a.snapshot)?;
    let load_s = t_load.elapsed().as_secs_f64();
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
    });
    let with = |readout: &str| {
        let mut v = common.clone();
        v["readout"] = json!(readout);
        v
    };
    let w = |e: String| MetalError::Ledger(e);
    let served_sha = letter_rows::write_arm(
        &a.out,
        &adm.served,
        &a.set,
        &adm.rows,
        &served,
        &with("served: Model::score at the last position (final norm and the tied bf16 embedding, f32)"),
    )
    .map_err(w)?;
    let bf16_sha = letter_rows::write_arm(
        &a.out,
        &adm.bf16state,
        &a.set,
        &adm.rows,
        &bf16state,
        &with("descriptive: Model::final_hidden (bf16-rounded final-norm state) . bf16 embedding rows, f32"),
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
