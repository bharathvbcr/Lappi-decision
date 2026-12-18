//! Arm a (`amendment_2026_11_15_j4_arm_a`): the per-slot majority floor from the agreed pool's
//! train rows, scored on the heads' val eval rows with the heads' temperature and threshold code.
//! The regex floor is not_run (no source was registered) and is printed as such.
//!
//! The majority index and the class frequencies are class balance: they go only in the mode-0444
//! report under `build/`, cited by sha256 from the ledger rows. Errors name a file and a line,
//! never a label.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use qd_span_extract::posting_features::{Split, read_sources};
use serde_json::{Value, json};

use crate::run::{append_row, calibrate};
use crate::zero_shot::{EvalLine, eval_lines};

pub const VAL_KIND: &str = "job-model-j4-arm-a-val";
pub const FROZEN_KIND: &str = "job-model-j4-arm-a-frozen";
pub const AGREED: &str = "agreed/rows.jsonl";
pub const REGEX_FLOOR: &str = "regex floor: not_run";

/// The majority floor of one slot.
#[derive(Debug, Clone, PartialEq)]
pub struct Majority {
    /// Agreed train rows per fixture option.
    pub counts: Vec<u64>,
    /// The most frequent option; a tie goes to the lowest fixture index.
    pub index: usize,
    /// Fixture options with at least one agreed row (the floor's outputs, as a head's).
    pub outputs: Vec<usize>,
    /// ln(frequency) per output: the probabilities are the agreed pool's class frequencies.
    pub logits: Vec<f64>,
}

impl Majority {
    pub fn rows(&self) -> u64 {
        self.counts.iter().sum()
    }
}

/// The majority floor of `spec`'s slot over the agreed pool's rows (weight 1.0 each).
pub fn majority(rows: &[Value], spec: &Spec) -> Result<Majority, String> {
    let mut counts = vec![0u64; spec.options.len()];
    for (i, r) in rows.iter().enumerate() {
        if r["slot"] != spec.slot.as_str() {
            continue;
        }
        let at = format!("{AGREED} line {}", i + 1);
        if r["weight"].as_f64() != Some(1.0) {
            return Err(format!("{at}: a pool row's weight is not 1.0"));
        }
        let label = r["label"].as_str().ok_or(format!("{at}: no label"))?;
        let o = spec.options.iter().position(|x| x == label).ok_or(format!(
            "{at}: a label that is not one of the slot's fixture options"
        ))?;
        counts[o] += 1;
    }
    let n: u64 = counts.iter().sum();
    if n == 0 {
        return Err(format!("no agreed row for slot {}", spec.slot));
    }
    let mut index = 0;
    for (o, &c) in counts.iter().enumerate() {
        if c > counts[index] {
            index = o;
        }
    }
    let outputs: Vec<usize> = (0..counts.len()).filter(|&o| counts[o] > 0).collect();
    let logits = outputs
        .iter()
        .map(|&o| (counts[o] as f64 / n as f64).ln())
        .collect();
    Ok(Majority {
        counts,
        index,
        outputs,
        logits,
    })
}

fn read_ledger(path: &Path) -> Result<Vec<Value>, String> {
    crate::gate::read_ledger(path).map_err(|r| r.to_string())
}

fn lines(rel: &str, bytes: &[u8]) -> Result<Vec<Value>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| format!("{rel}: not UTF-8"))?;
    text.lines()
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).map_err(|_| format!("{rel} line {}: not JSON", i + 1))
        })
        .collect()
}

pub struct Inputs<'a> {
    pub build_root: &'a Path,
    pub ledger: &'a Path,
    pub prereg: &'a Path,
}

/// Arm a on val, once: the four slots' majority floors, the val report (0444) and one ledger row
/// per slot. Returns the rows written.
pub fn run_val(
    inp: &Inputs<'_>,
    exe_sha256: &str,
    code_commit: &str,
) -> Result<Vec<Value>, String> {
    let prereg: Value =
        serde_json::from_slice(&std::fs::read(inp.prereg).map_err(|e| format!("--prereg: {e}"))?)
            .map_err(|e| format!("--prereg: {e}"))?;
    let amendment = &prereg["amendment_2026_11_15_j4_arm_a"];
    if !amendment.is_object() {
        return Err("the arm a amendment is not in the pre-registration".into());
    }
    let pins = &prereg["amendment_2026_11_13_j4_answers_and_pins"]["pins"];
    let pool_report = pins["pool_report_sha256"]
        .as_str()
        .ok_or("no pool_report_sha256 pin")?;
    let agreed_pin = pins["agreed_rows_sha256"]
        .as_str()
        .ok_or("no agreed_rows_sha256 pin")?;
    if !amendment["majority"]["source"]
        .as_str()
        .is_some_and(|s| s.contains(agreed_pin))
    {
        return Err("the arm a amendment's source does not name the agreed rows' pin".into());
    }
    let ledger = read_ledger(inp.ledger)?;
    if ledger.iter().any(|r| r["kind"] == VAL_KIND) {
        return Err(format!("{VAL_KIND} rows exist: arm a val is run once"));
    }
    let j2 = read_ledger(&inp.ledger.with_file_name("job-model-j2-2026-11-11.jsonl"))?;
    let pairs: Vec<&Value> = j2
        .iter()
        .filter(|r| r["kind"] == "job-model-j2-pairs")
        .collect();
    let [pairs] = pairs.as_slice() else {
        return Err(format!(
            "{} job-model-j2-pairs rows; exactly one is required",
            pairs.len()
        ));
    };
    let pairs_report = pairs["report_sha256"]
        .as_str()
        .ok_or("j2 pairs row: no report_sha256")?;

    let out: PathBuf = inp.build_root.join("arm-a").join("val");
    let partial = inp.build_root.join("arm-a").join("val.partial");
    if out.exists() || partial.exists() {
        return Err(format!(
            "{} (or its .partial) exists: arm a val is run once",
            out.display()
        ));
    }

    let (pool, _) = read_sources(Split::Train, &inp.build_root.join("pool-v2"), pool_report)?;
    let agreed = pool
        .iter()
        .find(|s| s.rel == AGREED)
        .ok_or("the pool report has no agreed rows")?;
    if agreed.sha256 != agreed_pin {
        return Err("the agreed rows differ from their pin".into());
    }
    let agreed_rows = lines(&agreed.rel, &agreed.bytes)?;
    let (val, _) = read_sources(Split::Val, &inp.build_root.join("pairs"), pairs_report)?;
    let specs = synth_career::fixture()?;
    let mut eval: Vec<EvalLine> = Vec::new();
    for s in &val {
        eval.extend(eval_lines(&s.rel, &s.bytes, &specs)?);
    }

    let mut report_slots = serde_json::Map::new();
    let mut per_slot = Vec::new();
    for spec in &specs {
        let m = majority(&agreed_rows, spec)?;
        let refs: Vec<usize> = eval
            .iter()
            .filter_map(|l| l.refs.get(&spec.slot).copied())
            .collect();
        let logits = vec![m.logits.clone(); refs.len()];
        let c = calibrate(&logits, &m.outputs, &refs, spec.options.len())?;
        report_slots.insert(
            spec.slot.clone(),
            json!({"majority_option": m.index, "agreed_counts": m.counts,
                   "outputs": m.outputs, "per_option_f1": c.per_option_f1,
                   "thresholds": c.classes}),
        );
        per_slot.push((spec, m.rows(), refs.len(), c));
    }

    std::fs::create_dir_all(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    let body = format!(
        "{}\n",
        json!({"format": "qd-j4-arm-a-report.v1", "split": "val", "slots": report_slots,
               "regex_floor": "not_run",
               "note": "class balance and per-class numbers: build/ only, never a ledger row or a chat line"})
    );
    let report_path = partial.join("report.json");
    std::fs::write(&report_path, &body).map_err(|e| format!("{}: {e}", report_path.display()))?;
    std::fs::set_permissions(&report_path, std::fs::Permissions::from_mode(0o444))
        .map_err(|e| format!("{}: {e}", report_path.display()))?;
    let report_sha = sha256_hex(body.as_bytes());
    std::fs::rename(&partial, &out).map_err(|e| format!("{}: {e}", out.display()))?;

    let mut rows = Vec::new();
    for (spec, n_train, n_val, c) in per_slot {
        let row = json!({
            "kind": VAL_KIND, "slot": spec.slot, "train_rows": n_train, "val_rows": n_val,
            "val_macro_f1": c.macro_f1,
            "temperature": {"t": c.temperature.t, "beta": c.temperature.beta,
                            "at_bound": c.temperature.at_bound, "rows": c.temperature.rows,
                            "excluded": c.temperature.excluded},
            "source": format!("pool-v2 {AGREED} sha256 {agreed_pin}"),
            "report_path": out.join("report.json"), "report_sha256": report_sha,
            "binary_sha256": exe_sha256, "code_commit": code_commit,
            "caveats": {"text_mode": qd_prep::vani_pool::TEXT_SCREEN_MODE,
                        "text": "redacted-train, redacted-eval (vani_pool::TEXT_SCREEN_MODE)",
                        "regex_floor": REGEX_FLOOR,
                        "noise": "seed range zero by construction; noise floor is the bootstrap term only",
                        "base": "base-independent (no feature is read)"},
        });
        append_row(inp.ledger, &row)?;
        rows.push(row);
    }
    Ok(rows)
}

/// `job-model-j4-arm-a-frozen` (step 11): the four val rows of this binary and their report.
pub fn freeze(ledger: &Path, exe_sha256: &str) -> Result<Value, String> {
    let rows = read_ledger(ledger)?;
    if rows.iter().any(|r| r["kind"] == FROZEN_KIND) {
        return Err(format!("a {FROZEN_KIND} row exists"));
    }
    let specs = synth_career::fixture()?;
    let mut temps = serde_json::Map::new();
    let mut report = None;
    for spec in &specs {
        let mine: Vec<&Value> = rows
            .iter()
            .filter(|r| r["kind"] == VAL_KIND && r["slot"] == spec.slot.as_str())
            .collect();
        let [r] = mine.as_slice() else {
            return Err(format!(
                "{} arm a val rows for {}; exactly one is required",
                mine.len(),
                spec.slot
            ));
        };
        if r["binary_sha256"] != exe_sha256 {
            return Err(format!(
                "the {} arm a val row is from another binary",
                spec.slot
            ));
        }
        temps.insert(spec.slot.clone(), r["temperature"].clone());
        match &report {
            None => report = Some(r["report_sha256"].clone()),
            Some(v) if *v == r["report_sha256"] => {}
            Some(_) => return Err("the arm a val rows disagree on their report".into()),
        }
    }
    let row = json!({"kind": FROZEN_KIND, "temperatures": temps, "report_sha256": report,
        "binary_sha256": exe_sha256, "regex_floor": "not_run",
        "note": "frozen at step 11 with every other arm; each test set is scored once"});
    append_row(ledger, &row)?;
    Ok(row)
}
