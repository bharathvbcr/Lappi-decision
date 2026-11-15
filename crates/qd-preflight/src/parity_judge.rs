//! `qd-parity-judge`: judge the 0.8B LoRA smoke's three loss logs against bound d', read as
//! [`REGISTRATION`] fixes it (written before any loss existed). That is v2, which superseded v1
//! (`parity-preregistered.json`) by v1's amendment 1 and restates v1's reading unchanged.
//!
//! Bound d' (`campaign/lora-2b-preregistered.json` `bounds.d_prime`, verbatim):
//! "|delta loss| <= 0.02 nats steps 1-50, EMA(0.9) <= 0.05 after".
//!
//! Its reading:
//!
//! * `loss` is each leg's logged `loss_total` for step t, t = 1..60. Lines are aligned by order:
//!   line t-1 is step t, because the two loggers number steps differently (torch from 0, ojas
//!   after the update). Each log must hold exactly [`STEPS`] lines with a finite `loss_total`,
//!   or the verdict is `not_run`, never pass.
//! * delta_t = loss_ojas(t) - loss_torch(t). Steps 1-50: every |delta_t| <= 0.02.
//! * EMA: e_1 = |delta_1|, e_t = 0.9 e_(t-1) + 0.1 |delta_t|. Every e_t for t = 51..60 <= 0.05.
//! * Judged pairs: ojas vs torch MPS, ojas vs torch CPU. MPS vs CPU is reported, not judged.
//! * The `lr` column is compared as a diagnostic only: the pre-registration does not judge it.
//!
//! The verdict is pass only if both judged pairs pass, fail if either judged pair is outside the
//! bound, and not_run if any log is missing, short, long or non-finite. It replaces the Python
//! judge committed at 520b2614 (house rule: new tools are Rust).

use std::path::Path;

use serde_json::{Value, json};

/// The registration whose `bound.reading_fixed_here` this judge implements, cited in every report.
/// Until 2026-11-10 the report cited v1, which v2 had superseded (Fable's ruling on the parity
/// check named it).
pub const REGISTRATION: &str = "AUDIT/ojas-train-readiness-2026-11-09/parity-preregistered-v2.json";

/// Steps every leg must log.
pub const STEPS: usize = 60;
/// Steps judged on the per-step bound; the EMA bound judges the rest.
pub const EARLY: usize = 50;
pub const ABS_BOUND: f64 = 0.02;
pub const EMA_BOUND: f64 = 0.05;
pub const DECAY: f64 = 0.9;
/// The largest log this reads: 60 short JSON lines.
const MAX_LOG_BYTES: u64 = 1 << 20;

/// One logged step: what the judge reads of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub loss: f64,
    pub lr: Option<f64>,
    pub step: Value,
}

/// A leg's log, or why it cannot be judged.
pub fn load(path: &Path) -> Result<Vec<Step>, String> {
    let meta = std::fs::metadata(path).map_err(|e| {
        format!(
            "{}: no readable file ({e}); a leg that did not finish writes none",
            path.display()
        )
    })?;
    if meta.len() > MAX_LOG_BYTES {
        return Err(format!(
            "{}: {} bytes, over the {MAX_LOG_BYTES}-byte bound",
            path.display(),
            meta.len()
        ));
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// [`load`] on text already read.
pub fn parse(text: &str) -> Result<Vec<Step>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("line {}: not JSON: {e}", i + 1))?;
        let loss = v
            .get("loss_total")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
            .ok_or_else(|| {
                format!(
                    "line {}: loss_total {:?} is not a finite number",
                    i + 1,
                    v.get("loss_total")
                )
            })?;
        out.push(Step {
            loss,
            lr: v.get("lr").and_then(Value::as_f64),
            step: v.get("step").cloned().unwrap_or(Value::Null),
        });
    }
    if out.len() != STEPS {
        return Err(format!("{} lines, not {STEPS}", out.len()));
    }
    Ok(out)
}

/// One pair's measures against the bound.
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    pub deltas: Vec<f64>,
    pub ema: Vec<f64>,
    pub max_abs_early: f64,
    pub max_abs_early_step: usize,
    pub over_early: Vec<usize>,
    pub max_ema_late: f64,
    pub max_ema_late_step: usize,
    pub over_late: Vec<usize>,
    pub lr_max_rel_diff: Option<f64>,
    pub first_last_step_fields: [[Value; 2]; 2],
}

impl Pair {
    pub fn early_pass(&self) -> bool {
        self.over_early.is_empty()
    }
    pub fn late_pass(&self) -> bool {
        self.over_late.is_empty()
    }
    pub fn pass(&self) -> bool {
        self.early_pass() && self.late_pass()
    }

    pub fn to_json(&self, judged: bool) -> Value {
        json!({
            "judged": judged,
            "pass": self.pass(),
            "steps_1_50": {
                "max_abs_delta": self.max_abs_early, "at_step": self.max_abs_early_step,
                "over_bound_steps": self.over_early, "pass": self.early_pass(),
            },
            "steps_51_60": {
                "max_ema": self.max_ema_late, "at_step": self.max_ema_late_step,
                "over_bound_steps": self.over_late, "pass": self.late_pass(),
            },
            "mean_delta": self.deltas.iter().sum::<f64>() / self.deltas.len() as f64,
            "lr_max_rel_diff": self.lr_max_rel_diff,
            "step_fields_first_last": self.first_last_step_fields,
            "deltas": self.deltas,
            "ema": self.ema,
        })
    }
}

/// `a` against `b`, both [`STEPS`] long (as [`parse`] guarantees).
pub fn judge(a: &[Step], b: &[Step]) -> Pair {
    assert_eq!(a.len(), STEPS);
    assert_eq!(b.len(), STEPS);
    let deltas: Vec<f64> = a.iter().zip(b).map(|(x, y)| x.loss - y.loss).collect();
    let mut ema: Vec<f64> = Vec::with_capacity(STEPS);
    for (t, d) in deltas.iter().map(|d| d.abs()).enumerate() {
        ema.push(if t == 0 {
            d
        } else {
            DECAY * ema[t - 1] + (1.0 - DECAY) * d
        });
    }
    let mut max_abs_early = 0.0f64;
    let mut max_abs_early_step = 1;
    let mut over_early = Vec::new();
    for (t, d) in deltas[..EARLY].iter().map(|d| d.abs()).enumerate() {
        if d > max_abs_early {
            (max_abs_early, max_abs_early_step) = (d, t + 1);
        }
        if d > ABS_BOUND {
            over_early.push(t + 1);
        }
    }
    let mut max_ema_late = 0.0f64;
    let mut max_ema_late_step = EARLY + 1;
    let mut over_late = Vec::new();
    for (t, &e) in ema.iter().enumerate().skip(EARLY) {
        if e > max_ema_late {
            (max_ema_late, max_ema_late_step) = (e, t + 1);
        }
        if e > EMA_BOUND {
            over_late.push(t + 1);
        }
    }
    let lr_max_rel_diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| match (x.lr, y.lr) {
            (Some(p), Some(q)) => Some((p - q).abs() / q.abs().max(f64::MIN_POSITIVE)),
            _ => None,
        })
        .try_fold(0.0f64, |m, r| r.map(|r| m.max(r)));
    Pair {
        deltas,
        ema,
        max_abs_early,
        max_abs_early_step,
        over_early,
        max_ema_late,
        max_ema_late_step,
        over_late,
        lr_max_rel_diff,
        first_last_step_fields: [
            [a[0].step.clone(), b[0].step.clone()],
            [a[STEPS - 1].step.clone(), b[STEPS - 1].step.clone()],
        ],
    }
}

/// The verdict over the three legs' logs: `(report, verdict)` with verdict `pass`, `fail` or
/// `not_run`.
pub fn verdict(ojas: &Path, mps: &Path, cpu: &Path) -> (Value, &'static str) {
    let legs = [("ojas", ojas), ("torch_mps", mps), ("torch_cpu", cpu)];
    let loaded: Vec<Result<Vec<Step>, String>> = legs.iter().map(|(_, p)| load(p)).collect();
    let mut report = json!({
        "bound": "|delta loss| <= 0.02 nats steps 1-50, EMA(0.9) <= 0.05 after",
        "reading": format!("{REGISTRATION} bound.reading_fixed_here"),
        "logs": {"ojas": ojas, "torch_mps": mps, "torch_cpu": cpu},
    });
    let missing: Vec<&String> = loaded.iter().filter_map(|r| r.as_ref().err()).collect();
    if !missing.is_empty() {
        report["verdict"] = json!("not_run");
        report["reason"] = json!(missing);
        return (report, "not_run");
    }
    let [o, m, c] = [&loaded[0], &loaded[1], &loaded[2]].map(|r| r.as_ref().unwrap());
    let om = judge(o, m);
    let oc = judge(o, c);
    let mc = judge(m, c);
    let v = if om.pass() && oc.pass() {
        "pass"
    } else {
        "fail"
    };
    report["pairs"] = json!({
        "ojas_vs_torch_mps": om.to_json(true),
        "ojas_vs_torch_cpu": oc.to_json(true),
        "torch_mps_vs_torch_cpu": mc.to_json(false),
    });
    report["verdict"] = json!(v);
    (report, v)
}

/// The command line: `qd-parity-judge OJAS_LOG TORCH_MPS_LOG TORCH_CPU_LOG OUT_JSON`. Returns the
/// text to print and the exit code: 0 pass, 1 fail, 3 not_run, 2 a bad command line.
pub fn run(args: &[String]) -> (String, u8) {
    let [ojas, mps, cpu, out] = args else {
        return (
            "usage: qd-parity-judge OJAS_LOG TORCH_MPS_LOG TORCH_CPU_LOG OUT_JSON\n".to_owned(),
            2,
        );
    };
    let (report, v) = verdict(Path::new(ojas), Path::new(mps), Path::new(cpu));
    let text = match serde_json::to_string_pretty(&report) {
        Ok(t) => t,
        Err(e) => return (format!("the report: {e}\nRESULT: NOT_RUN\n"), 3),
    };
    if let Err(e) = std::fs::write(out, format!("{text}\n")) {
        return (format!("{out}: {e}\nRESULT: NOT_RUN\n"), 3);
    }
    let mut lines = String::new();
    if let Some(pairs) = report.get("pairs").and_then(Value::as_object) {
        for (name, p) in pairs {
            lines.push_str(&format!(
                "{name}: pass {} max|delta| steps 1-50 {:.6} at {} ; max EMA steps 51-60 {:.6} at {} ; mean delta {:.6} ; lr max rel diff {}{}\n",
                p["pass"], p["steps_1_50"]["max_abs_delta"].as_f64().unwrap_or(f64::NAN),
                p["steps_1_50"]["at_step"], p["steps_51_60"]["max_ema"].as_f64().unwrap_or(f64::NAN),
                p["steps_51_60"]["at_step"], p["mean_delta"].as_f64().unwrap_or(f64::NAN),
                p["lr_max_rel_diff"], if p["judged"] == true { "" } else { " (reported, not judged)" },
            ));
        }
    }
    if let Some(r) = report.get("reason") {
        lines.push_str(&format!("not run: {r}\n"));
    }
    let (word, code) = match v {
        "pass" => ("PASS", 0),
        "fail" => ("FAILED", 1),
        _ => ("NOT_RUN", 3),
    };
    lines.push_str(&format!("report: {out}\nRESULT: {word}\n"));
    (lines, code)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log(losses: &[f64]) -> String {
        losses
            .iter()
            .enumerate()
            .map(|(i, l)| format!("{{\"step\": {i}, \"lr\": 1e-4, \"loss_total\": {l}}}\n"))
            .collect()
    }

    fn base() -> Vec<f64> {
        (0..STEPS).map(|i| 3.0 - 0.01 * i as f64).collect()
    }

    fn steps(losses: &[f64]) -> Vec<Step> {
        parse(&log(losses)).unwrap()
    }

    #[test]
    fn a_constant_offset_inside_the_bound_passes() {
        let ok: Vec<f64> = base().iter().map(|x| x + 0.019).collect();
        assert!(judge(&steps(&ok), &steps(&base())).pass());
    }

    #[test]
    fn one_early_step_over_the_bound_fails_at_that_step() {
        let mut early = base();
        early[10] += 0.021;
        let p = judge(&steps(&early), &steps(&base()));
        assert_eq!(p.over_early, vec![11]);
        assert!(!p.pass());
    }

    #[test]
    fn a_late_divergence_fails_on_the_ema() {
        let late: Vec<f64> = base()
            .iter()
            .enumerate()
            .map(|(i, x)| x + if i >= EARLY { 0.2 } else { 0.0 })
            .collect();
        let p = judge(&steps(&late), &steps(&base()));
        assert!(p.early_pass() && !p.late_pass());
    }

    /// After step 50 single steps over 0.02 are allowed while the EMA stays <= 0.05.
    #[test]
    fn late_steps_over_two_hundredths_pass_while_the_ema_holds() {
        let spiky: Vec<f64> = base()
            .iter()
            .enumerate()
            .map(|(i, x)| x + if i >= EARLY { 0.04 } else { 0.0 })
            .collect();
        let p = judge(&steps(&spiky), &steps(&base()));
        assert!(p.pass(), "{:?}", p.over_late);
    }

    /// The EMA starts at |delta_1| and carries the early steps into the late window.
    #[test]
    fn the_ema_carries_the_early_steps() {
        let mut d = base();
        for x in d.iter_mut().take(EARLY) {
            *x += 0.0199;
        }
        let p = judge(&steps(&d), &steps(&base()));
        assert!((p.ema[0] - 0.0199).abs() < 1e-12);
        assert!(p.ema[EARLY] > 0.0 && p.pass());
    }

    #[test]
    fn short_long_and_non_finite_logs_are_not_run() {
        let b = base();
        assert!(parse(&log(&b[..59])).unwrap_err().contains("59 lines"));
        let mut long = b.clone();
        long.push(1.0);
        assert!(parse(&log(&long)).unwrap_err().contains("61 lines"));
        assert!(parse("{\"loss_total\": NaN}\n").is_err());
        let mut text = log(&b);
        text = text.replacen("\"loss_total\": 3", "\"loss_total\": null", 1);
        assert!(parse(&text).unwrap_err().contains("not a finite number"));
    }

    #[test]
    fn a_missing_log_makes_the_verdict_not_run() {
        let dir = std::env::temp_dir().join(format!("qd-parity-judge-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.jsonl");
        std::fs::write(&good, log(&base())).unwrap();
        let (r, v) = verdict(&good, &dir.join("missing.jsonl"), &good);
        assert_eq!(v, "not_run");
        assert_eq!(r["verdict"], "not_run");
        let (_, v) = verdict(&good, &good, &good);
        assert_eq!(v, "pass");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_report_cites_the_registration_nothing_supersedes() {
        // The judge's reading is the registration's; a superseded one would be cited by a report
        // that no leg bound to. Read from the repository, so the test fails if v3 supersedes v2
        // without the judge moving with it.
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let cited = repo.join(REGISTRATION);
        let text = std::fs::read_to_string(&cited).expect("the cited registration exists");
        let reg: Value = serde_json::from_str(&text).expect("the cited registration is JSON");
        assert_eq!(
            reg["bound"]["text_verbatim"],
            json!("|delta loss| <= 0.02 nats steps 1-50, EMA(0.9) <= 0.05 after")
        );
        let dir = cited.parent().expect("the registration has a directory");
        for entry in std::fs::read_dir(dir).expect("the registration directory reads") {
            let path = entry.expect("a directory entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Ok(other) =
                serde_json::from_str::<Value>(&std::fs::read_to_string(&path).unwrap_or_default())
            else {
                continue;
            };
            let supersedes = other["supersedes"].as_str().unwrap_or("");
            assert!(
                !supersedes.starts_with(REGISTRATION),
                "{} supersedes the registration the judge cites",
                path.display()
            );
        }
        let (report, _) = verdict(
            Path::new("/nonexistent/a"),
            Path::new("/nonexistent/b"),
            Path::new("/nonexistent/c"),
        );
        assert_eq!(
            report["reading"],
            json!(format!("{REGISTRATION} bound.reading_fixed_here"))
        );
    }

    #[test]
    fn the_command_line_exit_codes() {
        assert_eq!(run(&[]).1, 2);
        let dir = std::env::temp_dir().join(format!("qd-parity-judge-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.jsonl");
        std::fs::write(&good, log(&base())).unwrap();
        let mut bad = base();
        bad[0] += 1.0;
        let off = dir.join("off.jsonl");
        std::fs::write(&off, log(&bad)).unwrap();
        let s = |p: &Path| p.display().to_string();
        let out = s(&dir.join("out.json"));
        let (text, code) = run(&[s(&good), s(&good), s(&good), out.clone()]);
        assert_eq!(code, 0, "{text}");
        assert!(text.ends_with("RESULT: PASS\n"));
        let (text, code) = run(&[s(&off), s(&good), s(&good), out.clone()]);
        assert_eq!(code, 1, "{text}");
        let (_, code) = run(&[s(&good), s(&dir.join("none")), s(&good), out]);
        assert_eq!(code, 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
