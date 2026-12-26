//! The D3 quantisation gate over arms the letter-logits harness wrote (Fable's ruling of
//! 2026-12-04, D3; definitions on [`qd_metal::quant_gate`]).
//!
//! ```text
//! qd-metal-quant-gate --registration <file.json> --registration-sha256 <hex> --gate-block <json pointer> \
//!     --arms <arms.json> [--out <verdict.json>]
//! ```
//!
//! The bound is read from the registration's block (`--gate-block`, a JSON pointer such as
//! `/d3_quant_gate`); this tool sets none. `arms.json` (format `qd-metal-quant-gate-arms.v1`):
//!
//! ```text
//! {"format": "qd-metal-quant-gate-arms.v1",
//!  "rows": {"path": "/abs/gate-rows.jsonl", "sha256": "<hex>"},
//!  "seeds": [{"seed": 6, "temperature": null | {"<slot>": T, ...},
//!             "arms": {"bf16": {"index": "/abs/..index.json", "logits": "/abs/..logits.f32", "logits_sha256": "<hex>"},
//!                      "q8": {"index": ..., "logits": ..., "logits_sha256": ...,
//!                             "run_summary": "/abs/summary.json" | null, "time_l": "/abs/time-l.txt" | null}}}, ...]}
//! ```
//!
//! A quantised arm's measured row is its letter-logits run summary (`served_latency`) and the
//! output of `/usr/bin/time -l` around that run (its "peak memory footprint" line); the summary's
//! `arms` map must name the arm's logits pin. Neither given: the verdict is `not_run`. One given
//! without the other, or a summary of another arm: refused.
//!
//! CPU only. Prints one JSON object (counts and rates only, no row text, label or ordinal).
//! Exit 0 `within_bound`, 1 `outside_bound`, 3 `not_run`, 2 refused (no verdict).

#[cfg(target_os = "macos")]
mod metal {
    use std::collections::BTreeMap;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::process::ExitCode;

    use qd_metal::letter_rows::{self, read_arm, read_gold};
    use qd_metal::quant_gate::{Measured, SeedArms, Verdict, evaluate, parse_spec};
    use serde_json::{Value, json};

    /// The arms manifest's format.
    const ARMS_FORMAT: &str = "qd-metal-quant-gate-arms.v1";
    /// A registration, manifest, run summary or time output larger than this is refused.
    const MAX_JSON_BYTES: u64 = 16 << 20;

    struct Args {
        registration: PathBuf,
        registration_sha256: String,
        gate_block: String,
        arms: PathBuf,
        out: Option<PathBuf>,
    }

    const KNOWN: [&str; 5] = [
        "--registration",
        "--registration-sha256",
        "--gate-block",
        "--arms",
        "--out",
    ];

    fn parse_args() -> Result<Args, String> {
        let mut m = BTreeMap::new();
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
        Ok(Args {
            registration: need(take("--registration"), "--registration")?.into(),
            registration_sha256: need(take("--registration-sha256"), "--registration-sha256")?,
            gate_block: need(take("--gate-block"), "--gate-block")?,
            arms: need(take("--arms"), "--arms")?.into(),
            out: take("--out").map(PathBuf::from),
        })
    }

    fn sha_hex(bytes: &[u8]) -> String {
        qd_runtime::hex(&qd_runtime::sha256(bytes))
    }

    fn read_json(path: &Path, what: &str) -> Result<(Value, String), String> {
        let b = qd_prep::files::read_bounded(path, MAX_JSON_BYTES, what)?;
        let v =
            serde_json::from_slice(&b).map_err(|e| format!("{}: not JSON: {e}", path.display()))?;
        Ok((v, sha_hex(&b)))
    }

    fn abs_path(v: &Value, what: &str) -> Result<PathBuf, String> {
        let p = v
            .as_str()
            .map(PathBuf::from)
            .ok_or_else(|| format!("{what} is not a path string"))?;
        if !p.is_absolute() {
            return Err(format!("{what} {} is not absolute", p.display()));
        }
        Ok(p)
    }

    fn opt_path(v: &Value, key: &str, what: &str) -> Result<Option<PathBuf>, String> {
        match v.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(p) => abs_path(p, &format!("{what}.{key}")).map(Some),
        }
    }

    /// The peak footprint /usr/bin/time -l prints: the integer before "peak memory footprint".
    fn peak_footprint(text: &str) -> Option<u64> {
        text.lines()
            .filter_map(|l| l.trim().strip_suffix("peak memory footprint"))
            .find_map(|n| n.trim().parse().ok())
    }

    /// An arm's measured row: its run summary (the harness's stdout, whose `arms` map must name this
    /// arm's logits pin) and its `/usr/bin/time -l` output. Neither given: not measured. One without
    /// the other is refused, as is a summary that names another arm.
    fn measured(arm: &Value, logits_sha256: &str, what: &str) -> Result<Option<Measured>, String> {
        let (summary, time_l) = match (
            opt_path(arm, "run_summary", what)?,
            opt_path(arm, "time_l", what)?,
        ) {
            (None, None) => return Ok(None),
            (Some(s), Some(t)) => (s, t),
            (s, _) => {
                return Err(format!(
                    "{what}: {} without {}: a measured row needs both",
                    if s.is_some() { "run_summary" } else { "time_l" },
                    if s.is_some() { "time_l" } else { "run_summary" },
                ));
            }
        };
        let (s, _) = read_json(&summary, "the run summary")?;
        let names_arm = s
            .get("arms")
            .and_then(Value::as_object)
            .is_some_and(|m| m.values().any(|v| v.as_str() == Some(logits_sha256)));
        if !names_arm {
            return Err(format!(
                "{}: its arms map does not name {what}'s logits pin {logits_sha256}: the measured row is another run's",
                summary.display()
            ));
        }
        let latency = s
            .get("served_latency")
            .filter(|l| l.get("p50_ms").and_then(Value::as_f64).is_some())
            .cloned()
            .ok_or_else(|| format!("{}: no served_latency with p50_ms", summary.display()))?;
        let t = qd_prep::files::read_bounded(&time_l, MAX_JSON_BYTES, "the time -l output")?;
        let peak = peak_footprint(&String::from_utf8_lossy(&t)).ok_or_else(|| {
            format!(
                "{}: no \"peak memory footprint\" line (/usr/bin/time -l)",
                time_l.display()
            )
        })?;
        Ok(Some(Measured {
            peak_footprint_bytes: peak,
            latency,
        }))
    }

    fn read_seed(s: &Value) -> Result<SeedArms, String> {
        let seed = s["seed"].as_u64().ok_or("a seed id is not an integer")?;
        let temperature = match &s["temperature"] {
            Value::Null => None,
            Value::Object(t) => Some(
                t.iter()
                    .map(|(k, v)| {
                        v.as_f64()
                            .map(|x| (k.clone(), x))
                            .ok_or_else(|| format!("seed {seed}: temperature {k} is not a number"))
                    })
                    .collect::<Result<BTreeMap<_, _>, _>>()?,
            ),
            other => return Err(format!("seed {seed}: temperature is {other}")),
        };
        let arms = s["arms"]
            .as_object()
            .ok_or_else(|| format!("seed {seed}: arms is not an object"))?;
        let mut bf16 = None;
        let mut quant = BTreeMap::new();
        let mut meas = BTreeMap::new();
        for (p, v) in arms {
            let what = format!("seed {seed} {p}");
            let sha = v["logits_sha256"]
                .as_str()
                .ok_or_else(|| format!("{what}: logits_sha256 is required"))?;
            let arm = read_arm(
                &abs_path(&v["index"], &format!("{what}.index"))?,
                &abs_path(&v["logits"], &format!("{what}.logits"))?,
                Some(sha),
            )?;
            if p == "bf16" {
                bf16 = Some(arm);
            } else {
                meas.insert(p.clone(), measured(v, sha, &what)?);
                quant.insert(p.clone(), arm);
            }
        }
        Ok(SeedArms {
            seed,
            bf16: bf16.ok_or_else(|| format!("seed {seed}: no bf16 arm"))?,
            quant,
            temperature,
            measured: meas,
        })
    }

    fn run(a: &Args) -> Result<(Value, Verdict), String> {
        let (reg, reg_sha) = read_json(&a.registration, "the registration")?;
        if reg_sha != a.registration_sha256 {
            return Err(format!(
                "{}: sha256 is {reg_sha}, not the pinned {}",
                a.registration.display(),
                a.registration_sha256
            ));
        }
        let block = reg.pointer(&a.gate_block).ok_or_else(|| {
        format!(
            "the registration has no gate block at {}: the bound is not registered, so there is no verdict",
            a.gate_block
        )
    })?;
        let spec = parse_spec(block, &reg)?;
        let (m, arms_sha) = read_json(&a.arms, "the arms manifest")?;
        if m.get("format").and_then(Value::as_str) != Some(ARMS_FORMAT) {
            return Err(format!("the arms manifest's format is not {ARMS_FORMAT}"));
        }
        let rows_path = abs_path(&m["rows"]["path"], "rows.path")?;
        let rows_sha = m["rows"]["sha256"]
            .as_str()
            .ok_or("rows.sha256 is not a string")?
            .to_string();
        if let Some(out) = &a.out {
            letter_rows::check_out_dir(&rows_path, out)?;
            if out.exists() {
                return Err(format!(
                    "{} exists; a verdict is never overwritten",
                    out.display()
                ));
            }
        }
        let gold = read_gold(&rows_path, &rows_sha)?;
        let seeds = m["seeds"]
            .as_array()
            .ok_or("seeds is not a list")?
            .iter()
            .map(read_seed)
            .collect::<Result<Vec<_>, _>>()?;
        let report = evaluate(&spec, &rows_sha, &gold, &seeds)?;
        let mut v = report.to_json();
        v["kind"] = json!("qd-metal-quant-gate");
        v["registration"] = json!({
            "path": a.registration.display().to_string(),
            "sha256": reg_sha,
            "gate_block": a.gate_block,
        });
        v["arms_manifest_sha256"] = json!(arms_sha);
        v["rows_sha256"] = json!(rows_sha);
        v["n_rows"] = json!(gold.len());
        let pins: Vec<Value> = seeds
        .iter()
        .map(|s| {
            let q: BTreeMap<&String, Value> = s
                .quant
                .iter()
                .map(|(p, a)| {
                    (
                        p,
                        json!({"logits_sha256": a.logits_sha256, "model_sha256": a.model_sha256}),
                    )
                })
                .collect();
            json!({
                "seed": s.seed,
                "bf16": {"logits_sha256": s.bf16.logits_sha256, "model_sha256": s.bf16.model_sha256},
                "quant": q,
            })
        })
        .collect();
        v["arms"] = json!(pins);
        Ok((v, report.verdict))
    }

    fn write_new(path: &Path, v: &Value) -> Result<(), String> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        f.write_all(v.to_string().as_bytes())
            .and_then(|()| f.sync_all())
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn main() -> ExitCode {
        let result = parse_args().and_then(|a| {
            let (v, verdict) = run(&a)?;
            if let Some(out) = &a.out {
                write_new(out, &v)?;
            }
            Ok((v, verdict))
        });
        match result {
            Ok((v, verdict)) => {
                println!("{v}");
                ExitCode::from(match verdict {
                    Verdict::WithinBound => 0,
                    Verdict::OutsideBound => 1,
                    Verdict::NotRun => 3,
                })
            }
            Err(e) => {
                eprintln!("qd-metal-quant-gate: refused: {e}");
                ExitCode::from(2)
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::peak_footprint;

        #[test]
        fn the_peak_footprint_line_of_time_l_is_read() {
            let text = "        1.20 real         0.50 user\n  4521984000  maximum resident set size\n  3221225472  peak memory footprint\n";
            assert_eq!(peak_footprint(text), Some(3_221_225_472));
            assert_eq!(
                peak_footprint("  4521984000  maximum resident set size\n"),
                None
            );
        }
    }
}

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    metal::main()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("error: qd-metal-quant-gate requires macOS / Metal");
    std::process::exit(1);
}
