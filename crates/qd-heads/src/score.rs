//! The read-once scorer (`amendment_2026_11_15_j4_step_11.read_once`; Fable's rulings of
//! 2026-11-15, Q1 to Q3): one pass per (arm, base, test set), and one comparator pass per test
//! set, each writing per-row records whole or not at all (a `.partial` file, then a rename), mode
//! 0400, under `heldout/scores/`. Every metric is computed from those records by a separate
//! command; this module prints and ledgers counts only.
//!
//! A record line is one (eval row, slot) with a Sonnet reference. Every record kind carries the
//! same row fields ([`RowFields`]); `row` is the line's index among the set's eval lines.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_prep::files;
use qd_prep::job_decidability::sonnet_slots;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use qd_span_extract::posting::PostingCache;
use qd_span_extract::posting_features::{Split as FeatSplit, read_sources};
use qd_train::posting_head::metrics::{argmax, macro_f1, option_probs};
use serde_json::{Value, json};

use crate::floors::{AGREED, majority};
use crate::gate::Arm;
use crate::head_apply::Head;
use crate::heldout::{
    HEAD_ARMS, LedgerLine, exactly_one, features_dir, features_kind, frozen_line, head_frozen_kind,
    heldout_file, ledger_lines, manifest, model_name, set_name,
};
use crate::run::append_row;
use crate::zero_shot::{EvalLine, eval_lines};

pub const SCORES_KIND: &str = "job-model-j4-heldout-scores";
pub const COMPARATORS_KIND: &str = "job-model-j4-heldout-scores-comparators";
pub const RECORDS_FORMAT: &str = "qd-j4-heldout-records.v1";
const MAX_CLUSTERS_BYTES: u64 = 256 << 20;
const MAX_SMALL_BYTES: u64 = 64 << 20;

/// What a pass scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Head(Arm),
    /// Arm a: the agreed pool's majority floor (base-independent).
    A,
    /// Arm d at 2B.
    D,
    /// The d1 and Haiku comparators and the ceiling's Haiku readings (base-independent).
    Comparators,
}

impl Target {
    pub fn parse(arm: &str, base: Option<&str>) -> Result<Target, String> {
        let t = match arm {
            "a" => Target::A,
            "d" => Target::D,
            "comparators" => Target::Comparators,
            other => Target::Head(Arm::parse(other)?),
        };
        match (t, base) {
            (Target::Head(_), Some(b)) => model_name(b).map(|_| t),
            (Target::D, Some("2b")) => Ok(t),
            (Target::A | Target::Comparators, None) => Ok(t),
            _ => Err(format!(
                "--arm {arm}: head arms take --base 0.8b or 2b, arm d takes --base 2b, arm a and \
                 comparators take no --base"
            )),
        }
    }

    /// The scores directory segment and the ledger `arm` value.
    pub fn arm_name(self) -> &'static str {
        match self {
            Target::Head(a) => a.name(),
            Target::A => "a",
            Target::D => "d",
            Target::Comparators => "comparators",
        }
    }
}

/// The fields every record kind carries for a (row, slot), so record files join.
#[derive(Clone, Debug, PartialEq)]
pub struct RowFields {
    pub row: usize,
    pub line: usize,
    pub slot: String,
    pub cluster_id: String,
    pub stratum: Option<String>,
    pub in_b1: bool,
    pub reference: usize,
    pub batch: Option<String>,
    pub seed: Value,
    /// The reference reader's own `uniform_batch` (Fable's Q2 count).
    pub reference_uniform_batch: bool,
}

impl RowFields {
    fn json(&self) -> serde_json::Map<String, Value> {
        let v = json!({"row": self.row, "line": self.line, "slot": self.slot,
            "cluster_id": self.cluster_id, "stratum": self.stratum, "in_b1": self.in_b1,
            "reference": self.reference, "batch": self.batch, "seed": self.seed,
            "reference_uniform_batch": self.reference_uniform_batch});
        match v {
            Value::Object(m) => m,
            _ => serde_json::Map::new(),
        }
    }
}

/// A comparator's state on one (row, slot).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reading {
    Option(usize),
    Uncovered,
    Ambiguous,
}

impl Reading {
    fn json(&self) -> Value {
        match self {
            Reading::Option(o) => json!(o),
            Reading::Uncovered => json!("uncovered"),
            Reading::Ambiguous => json!("ambiguous"),
        }
    }
}

/// One eval line's join fields.
pub struct HeldLine {
    pub eval: EvalLine,
    pub key: String,
    pub in_b1: bool,
    pub batch: Option<String>,
    pub seed: Value,
    pub reference_uniform_batch: bool,
    pub readers: Vec<Value>,
}

/// The eval lines of a test file (`eval_lines`' selection, in its order) with their join fields.
pub fn held_lines(file: &str, bytes: &[u8], specs: &[Spec]) -> Result<Vec<HeldLine>, String> {
    let eval = eval_lines(file, bytes, specs)?;
    let text = std::str::from_utf8(bytes).map_err(|_| format!("{file}: not UTF-8"))?;
    let raw: Vec<&str> = text.lines().collect();
    let mut out = Vec::with_capacity(eval.len());
    for e in eval {
        let at = format!("{file} line {}", e.line);
        let v: Value =
            serde_json::from_str(raw[e.line - 1]).map_err(|_| format!("{at}: not JSON"))?;
        let key = v["posting_key"]
            .as_str()
            .ok_or(format!("{at}: no posting_key"))?
            .to_owned();
        let in_b1 = v["in_b1"].as_bool().ok_or(format!("{at}: no bool in_b1"))?;
        let readers = v["readers"]
            .as_array()
            .ok_or(format!("{at}: no readers"))?
            .clone();
        // The reference reader: the first Sonnet teacher_store reader (`sonnet_slots`).
        let r = readers
            .iter()
            .find(|r| r["tier"] == "sonnet" && r["source"] == "teacher_store")
            .ok_or(format!("{at}: no Sonnet teacher reader"))?;
        if sonnet_slots(&v).is_none() {
            return Err(format!("{at}: the reference reader has no slots"));
        }
        out.push(HeldLine {
            key,
            in_b1,
            batch: r["batch"].as_str().map(str::to_owned),
            seed: r["seed"].clone(),
            reference_uniform_batch: r["uniform_batch"].as_bool() == Some(true),
            readers,
            eval: e,
        });
    }
    Ok(out)
}

/// A comparator's reading: tier `tier` (and `source`, if given). More than one such reader is
/// ambiguous; none, or a reading without the slot, is uncovered. A value outside the fixture's
/// options refuses.
pub fn comparator(
    readers: &[Value],
    tier: &str,
    source: Option<&str>,
    spec: &Spec,
) -> Result<Reading, String> {
    let m: Vec<&Value> = readers
        .iter()
        .filter(|r| r["tier"] == tier && source.is_none_or(|s| r["source"] == s))
        .collect();
    match m.as_slice() {
        [] => Ok(Reading::Uncovered),
        [r] => match &r["slots"][&spec.slot] {
            Value::Null => Ok(Reading::Uncovered),
            Value::String(s) => spec
                .options
                .iter()
                .position(|o| o == s)
                .map(Reading::Option)
                .ok_or_else(|| format!("a {tier} reading outside the fixture's options")),
            _ => Err(format!("a {tier} reading that is not a string")),
        },
        _ => Ok(Reading::Ambiguous),
    }
}

/// `posting_key -> cluster_id` for `set`, from `heldout/clusters/`, held to its report.
pub fn clusters(build_root: &Path, set: &str) -> Result<(HashMap<String, String>, String), String> {
    let dir = build_root.join("heldout").join("clusters");
    let report_bytes =
        files::read_bounded(&dir.join("report.json"), MAX_SMALL_BYTES, "clusters report")?;
    let report: Value =
        serde_json::from_slice(&report_bytes).map_err(|e| format!("clusters report: {e}"))?;
    if report["format"] != "qd-job-clusters.v1" || !report["reproduced"].is_object() {
        return Err("the clusters report did not reproduce the frozen split".into());
    }
    let body = files::read_bounded(&dir.join("clusters.jsonl"), MAX_CLUSTERS_BYTES, "clusters")?;
    if report["clusters_jsonl_sha256"] != sha256_hex(&body).as_str() {
        return Err("clusters.jsonl differs from its report".into());
    }
    let text = std::str::from_utf8(&body).map_err(|_| "clusters.jsonl: not UTF-8".to_owned())?;
    let mut out = HashMap::new();
    for (i, l) in text.lines().enumerate() {
        let v: Value = serde_json::from_str(l)
            .map_err(|_| format!("clusters.jsonl line {}: not JSON", i + 1))?;
        if v["split"] != set {
            continue;
        }
        let (Some(k), Some(c)) = (v["posting_key"].as_str(), v["cluster_id"].as_str()) else {
            return Err(format!("clusters.jsonl line {}: no key or id", i + 1));
        };
        if out.insert(k.to_owned(), c.to_owned()).is_some() {
            return Err(format!("clusters.jsonl line {}: a repeated key", i + 1));
        }
    }
    Ok((out, sha256_hex(&report_bytes)))
}

/// Every (row, slot) of a set: the shared fields, in row then fixture-slot order.
pub fn row_fields(
    lines: &[HeldLine],
    specs: &[Spec],
    cluster_of: &HashMap<String, String>,
) -> Result<Vec<RowFields>, String> {
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let cluster = cluster_of.get(&l.key).ok_or_else(|| {
            format!(
                "{} line {}: the key has no cluster id in this set",
                l.eval.source, l.eval.line
            )
        })?;
        for spec in specs {
            let Some(&r) = l.eval.refs.get(&spec.slot) else {
                continue;
            };
            out.push(RowFields {
                row: i,
                line: l.eval.line,
                slot: spec.slot.clone(),
                cluster_id: cluster.clone(),
                stratum: l.eval.stratum.clone(),
                in_b1: l.in_b1,
                reference: r,
                batch: l.batch.clone(),
                seed: l.seed.clone(),
                reference_uniform_batch: l.reference_uniform_batch,
            });
        }
    }
    Ok(out)
}

/// sha256 of the (row, slot) list, which every record file of a set must share.
pub fn row_index_sha256(rows: &[RowFields]) -> String {
    let mut s = String::new();
    for r in rows {
        s.push_str(&format!("{}\t{}\n", r.row, r.slot));
    }
    sha256_hex(s.as_bytes())
}

/// One seed's top-1 and its probability before and after the temperature. `tie` marks a row
/// where `class_threshold`'s top-1 over the calibrated probabilities is another option.
pub fn seed_entry(seed: u64, z: &[f64], options: &[usize], n: usize, beta: f64) -> Value {
    let top1 = options[argmax(z)];
    let raw = option_probs(z, 1.0, options, n);
    let cal = option_probs(z, beta, options, n);
    let mut best = 0;
    for (i, &v) in cal.iter().enumerate().skip(1) {
        if v > cal[best] {
            best = i;
        }
    }
    json!({"seed": seed, "top1": top1, "p_raw": raw[top1], "p_cal": cal[top1],
           "tie": best != top1})
}

fn beta_of(t: &Value, what: &str) -> Result<f64, String> {
    t["beta"]
        .as_f64()
        .filter(|b| b.is_finite() && *b > 0.0)
        .ok_or_else(|| format!("{what}: no positive beta"))
}

pub struct ScoreInputs<'a> {
    pub build_root: &'a Path,
    pub ledger: &'a Path,
    pub j2_ledger: &'a Path,
    pub prereg: &'a Path,
    pub target: Target,
    pub base: Option<&'a str>,
    pub set: &'a str,
}

pub fn scores_dir(build_root: &Path, target: Target, base: Option<&str>, set: &str) -> PathBuf {
    let seg = match base {
        Some(b) => format!("{b}-{}", target.arm_name()),
        None => target.arm_name().to_owned(),
    };
    build_root
        .join("heldout")
        .join("scores")
        .join(seg)
        .join(set)
}

/// Per-slot record values for one target over `rows` (one entry per row, in order).
type Values = Vec<serde_json::Map<String, Value>>;

#[allow(clippy::too_many_arguments)]
fn head_values(
    inp: &ScoreInputs<'_>,
    lines: &[LedgerLine],
    man: &Value,
    arm: Arm,
    set: &str,
    exe: &str,
    rows: &[RowFields],
    specs: &[Spec],
) -> Result<(Values, Value), String> {
    let base = inp.base.ok_or("a head arm needs --base")?;
    let frozen = frozen_line(lines, man, &head_frozen_kind(base), Some(arm.name()))?;
    // The val proof covers the scorer only if it ran on this binary (Fable's Q5 ruling).
    if frozen.row["proving_binary_sha256"] != exe {
        return Err("the frozen head row was proved by another binary than this scorer".into());
    }
    let fk = features_kind(base);
    let feat: Vec<&LedgerLine> = lines
        .iter()
        .filter(|l| l.row["kind"] == fk.as_str() && l.row["set"] == set)
        .collect();
    let [feat] = feat.as_slice() else {
        return Err(format!(
            "{} {fk} rows for {set}; exactly one is required",
            feat.len()
        ));
    };
    if feat.row["binary_sha256"] != exe {
        return Err("the held-out features were extracted by another binary".into());
    }
    let dir = features_dir(inp.build_root, base, set);
    let report = sha256_hex(
        &std::fs::read(dir.join("report.json")).map_err(|e| format!("features report: {e}"))?,
    );
    if feat.row["report_sha256"] != report.as_str() {
        return Err("the held-out features report differs from its row".into());
    }
    let cache = PostingCache::open(&dir)?;
    let index_text = std::fs::read_to_string(dir.join("index.jsonl"))
        .map_err(|e| format!("features index: {e}"))?;
    let mut feature_of: HashMap<usize, usize> = HashMap::new();
    for (i, l) in index_text.lines().enumerate() {
        let v: Value = serde_json::from_str(l).map_err(|_| format!("index line {}", i + 1))?;
        let (Some(line), Some(f)) = (v["line"].as_u64(), v["feature"].as_u64()) else {
            return Err(format!("index line {}: no line or feature", i + 1));
        };
        feature_of.insert(line as usize, f as usize);
    }
    let mut out: Values = vec![serde_json::Map::new(); rows.len()];
    let mut slots_meta = serde_json::Map::new();
    for (spec, fs) in specs.iter().zip(
        frozen.row["slots"]
            .as_array()
            .ok_or("the frozen head row has no slots")?,
    ) {
        if fs["slot"] != spec.slot.as_str() {
            return Err("the frozen head row's slots are not in fixture order".into());
        }
        let at: Vec<usize> = (0..rows.len())
            .filter(|&i| rows[i].slot == spec.slot)
            .collect();
        let mut x = Vec::with_capacity(at.len() * cache.hidden);
        for &i in &at {
            let f = feature_of
                .get(&rows[i].line)
                .ok_or_else(|| format!("line {} has no held-out feature", rows[i].line))?;
            x.extend(cache.vector(*f)?);
        }
        let mut seeds_out: Vec<Vec<Value>> = vec![Vec::new(); at.len()];
        for s in fs["seeds"].as_array().ok_or("a frozen slot has no seeds")? {
            let path = PathBuf::from(s["head_path"].as_str().ok_or("a seed has no head_path")?);
            let (head, sha) = Head::read(&path, spec.options.len())?;
            if s["head_sha256"] != sha.as_str() {
                return Err(format!(
                    "{}: the head file differs from the frozen row",
                    spec.slot
                ));
            }
            let seed = s["seed"].as_u64().ok_or("a seed that is not an integer")?;
            let beta = beta_of(s, &spec.slot)?;
            let z = if x.is_empty() {
                Vec::new()
            } else {
                head.logits(&x)?
            };
            for (k, zr) in z.iter().enumerate() {
                seeds_out[k].push(seed_entry(
                    seed,
                    zr,
                    &head.options,
                    spec.options.len(),
                    beta,
                ));
            }
        }
        for (k, &i) in at.iter().enumerate() {
            out[i].insert("seeds".into(), json!(seeds_out[k]));
        }
        slots_meta.insert(spec.slot.clone(), json!({"rows": at.len()}));
    }
    Ok((
        out,
        json!({"frozen_line_sha256": frozen.sha256, "features_report_sha256": report,
                    "slots": slots_meta}),
    ))
}

fn arm_d_values(
    inp: &ScoreInputs<'_>,
    lines: &[LedgerLine],
    man: &Value,
    exe: &str,
    file: &str,
    rows: &[RowFields],
    specs: &[Spec],
) -> Result<(Values, Value), String> {
    let frozen = frozen_line(lines, man, crate::zero_shot::FROZEN_KIND, None)?;
    if frozen.row["binary_sha256"] != exe {
        return Err("the arm d frozen row names another binary".into());
    }
    let tests: Vec<&LedgerLine> = lines
        .iter()
        .filter(|l| l.row["kind"] == crate::zero_shot::TEST_KIND)
        .collect();
    if tests.len() != specs.len() || tests.iter().any(|t| t.row["binary_sha256"] != exe) {
        return Err("arm d's test rows are missing or from another binary".into());
    }
    let path = inp
        .build_root
        .join("arm-d")
        .join("2b")
        .join("test")
        .join("logits.json");
    let body = files::read_bounded(&path, 1 << 30, "arm d test logits")?;
    let sha = sha256_hex(&body);
    if tests.iter().any(|t| t.row["logits_sha256"] != sha.as_str()) {
        return Err("arm d's test logits differ from their rows".into());
    }
    let logits: Value = serde_json::from_slice(&body).map_err(|e| format!("arm d logits: {e}"))?;
    if logits["context_branch"] != frozen.row["context_branch"] {
        return Err("arm d's test logits are from another context branch".into());
    }
    let mut out: Values = vec![serde_json::Map::new(); rows.len()];
    for spec in specs {
        let k = spec.options.len();
        let all: Vec<usize> = (0..k).collect();
        let beta = beta_of(&frozen.row["temperatures"][&spec.slot], &spec.slot)?;
        let mut by_line: HashMap<usize, Vec<f64>> = HashMap::new();
        for r in logits["slots"][&spec.slot]["rows"]
            .as_array()
            .ok_or("arm d logits: a slot has no rows")?
        {
            if r["source"] != file {
                continue;
            }
            let line = r["line"].as_u64().ok_or("arm d logits: no line")? as usize;
            let z: Vec<f64> = r["logits"]
                .as_array()
                .ok_or("arm d logits: no logits")?
                .iter()
                .map(Value::as_f64)
                .collect::<Option<_>>()
                .ok_or("arm d logits: a non-number")?;
            if z.len() != k {
                return Err("arm d logits: a row of the wrong width".into());
            }
            by_line.insert(line, z);
        }
        for (i, rf) in rows.iter().enumerate() {
            if rf.slot != spec.slot {
                continue;
            }
            let z = by_line
                .get(&rf.line)
                .ok_or_else(|| format!("arm d has no {} logits for line {}", spec.slot, rf.line))?;
            out[i].insert("seeds".into(), json!([seed_entry(0, z, &all, k, beta)]));
        }
    }
    Ok((
        out,
        json!({"frozen_line_sha256": frozen.sha256, "logits_sha256": sha}),
    ))
}

/// Arm a's pinned agreed rows and its val proof (Fable's Q3 ruling): the val macro-F1 of each slot,
/// recomputed from the pinned pool and val lines, bit-equal to that slot's val row. Reads no
/// held-out line, so it runs before any (and alone, as `qd-heads floors-proof`). Prints `equal`
/// or `unequal` only. Returns the agreed rows and the number of slots proved.
pub fn arm_a_proof(
    build_root: &Path,
    prereg: &Path,
    j2_ledger: &Path,
    lines: &[LedgerLine],
    specs: &[Spec],
) -> Result<(Vec<Value>, usize), String> {
    let prereg: Value =
        serde_json::from_slice(&std::fs::read(prereg).map_err(|e| format!("--prereg: {e}"))?)
            .map_err(|e| format!("--prereg: {e}"))?;
    let pins = &prereg["amendment_2026_11_13_j4_answers_and_pins"]["pins"];
    let pool_report = pins["pool_report_sha256"].as_str().ok_or("no pool pin")?;
    let agreed_pin = pins["agreed_rows_sha256"].as_str().ok_or("no agreed pin")?;
    let (pool, _) = read_sources(FeatSplit::Train, &build_root.join("pool-v2"), pool_report)?;
    let agreed = pool
        .iter()
        .find(|s| s.rel == AGREED && s.sha256 == agreed_pin)
        .ok_or("the agreed rows differ from their pin")?;
    let agreed_rows: Vec<Value> = std::str::from_utf8(&agreed.bytes)
        .map_err(|_| "agreed rows: not UTF-8".to_owned())?
        .lines()
        .map(|l| serde_json::from_str(l).map_err(|_| "agreed rows: not JSON".to_owned()))
        .collect::<Result<_, _>>()?;
    let j2 = ledger_lines(j2_ledger)?;
    let pairs = exactly_one(&j2, "job-model-j2-pairs")?;
    let report = pairs.row["report_sha256"]
        .as_str()
        .ok_or("j2 pairs: no report_sha256")?;
    let (val, _) = read_sources(FeatSplit::Val, &build_root.join("pairs"), report)?;
    let mut eval = Vec::new();
    for s in &val {
        eval.extend(eval_lines(&s.rel, &s.bytes, specs)?);
    }
    let mut n = 0;
    for spec in specs {
        let m = majority(&agreed_rows, spec)?;
        let refs: Vec<usize> = eval
            .iter()
            .filter_map(|l| l.refs.get(&spec.slot).copied())
            .collect();
        let pred = m.outputs[argmax(&m.logits)];
        let f1 = macro_f1(&vec![pred; refs.len()], &refs, spec.options.len()).value;
        let rows: Vec<&LedgerLine> = lines
            .iter()
            .filter(|l| {
                l.row["kind"] == crate::floors::VAL_KIND && l.row["slot"] == spec.slot.as_str()
            })
            .collect();
        let [row] = rows.as_slice() else {
            return Err(format!(
                "{} arm a val rows for {}; exactly one is required",
                rows.len(),
                spec.slot
            ));
        };
        let want = row.row["val_macro_f1"]
            .as_f64()
            .ok_or("an arm a val row with no F1")?;
        if f1.to_bits() != want.to_bits() || row.row["val_rows"] != refs.len() {
            println!("arm a val proof: unequal");
            return Err(format!("arm a's val proof is unequal for {}", spec.slot));
        }
        n += 1;
    }
    println!("arm a val proof: equal");
    Ok((agreed_rows, n))
}

/// Arm a's test values: the frozen row's pinned report, the majority recomputed from the agreed
/// rows (refused on any difference), ln(frequency) logits and the frozen temperature.
fn arm_a_values(
    build_root: &Path,
    lines: &[LedgerLine],
    man: &Value,
    agreed_rows: &[Value],
    proved: usize,
    rows: &[RowFields],
    specs: &[Spec],
) -> Result<(Values, Value), String> {
    let frozen = frozen_line(lines, man, crate::floors::FROZEN_KIND, None)?;
    let report_path = build_root.join("arm-a").join("val").join("report.json");
    let body = files::read_bounded(&report_path, MAX_SMALL_BYTES, "arm a val report")?;
    if frozen.row["report_sha256"] != sha256_hex(&body).as_str() {
        return Err("the arm a val report differs from its frozen row".into());
    }
    let report: Value = serde_json::from_slice(&body).map_err(|e| format!("arm a report: {e}"))?;
    let mut out: Values = vec![serde_json::Map::new(); rows.len()];
    for spec in specs {
        let m = majority(agreed_rows, spec)?;
        let r = &report["slots"][&spec.slot];
        if r["majority_option"] != m.index
            || r["outputs"] != json!(m.outputs)
            || r["agreed_counts"] != json!(m.counts)
        {
            return Err(format!(
                "{}: the recomputed majority differs from the frozen report",
                spec.slot
            ));
        }
        let beta = beta_of(&frozen.row["temperatures"][&spec.slot], &spec.slot)?;
        let e = seed_entry(0, &m.logits, &m.outputs, spec.options.len(), beta);
        for (i, rf) in rows.iter().enumerate() {
            if rf.slot == spec.slot {
                out[i].insert("seeds".into(), json!([e.clone()]));
            }
        }
    }
    Ok((
        out,
        json!({"frozen_line_sha256": frozen.sha256, "val_proof": "equal",
               "val_rows_reproduced": proved}),
    ))
}

fn comparator_values(
    held: &[HeldLine],
    rows: &[RowFields],
    specs: &[Spec],
) -> Result<(Values, Value), String> {
    let mut out: Values = vec![serde_json::Map::new(); rows.len()];
    let mut counts: BTreeMap<String, BTreeMap<&'static str, usize>> = BTreeMap::new();
    for (i, rf) in rows.iter().enumerate() {
        let spec = specs
            .iter()
            .find(|s| s.slot == rf.slot)
            .ok_or("a record slot outside the fixture")?;
        let readers = &held[rf.row].readers;
        let d1 = comparator(readers, "d1", None, spec)?;
        let haiku = comparator(readers, "haiku", Some("teacher_store"), spec)?;
        for (name, r) in [("d1", &d1), ("haiku", &haiku)] {
            let state = match r {
                Reading::Option(_) => "covered",
                Reading::Uncovered => "uncovered",
                Reading::Ambiguous => "ambiguous",
            };
            *counts
                .entry(format!("{name}:{}", rf.slot))
                .or_default()
                .entry(state)
                .or_default() += 1;
        }
        out[i].insert("d1".into(), d1.json());
        out[i].insert("haiku".into(), haiku.json());
    }
    Ok((out, json!({"states": counts})))
}

/// One read-once pass. Returns the ledger row (appended).
pub fn score(inp: &ScoreInputs<'_>, exe: &str, code_commit: &str) -> Result<Value, String> {
    let set = set_name(inp.set)?;
    let lines = ledger_lines(inp.ledger)?;
    let man = manifest(&lines)?.row.clone();
    let listed = match inp.target {
        Target::Head(a) => HEAD_ARMS.contains(&a),
        Target::A | Target::D | Target::Comparators => true,
    };
    if !listed {
        return Err("the manifest does not list this arm".into());
    }
    let kind = match inp.target {
        Target::Comparators => COMPARATORS_KIND,
        _ => SCORES_KIND,
    };
    let arm = inp.target.arm_name();
    if lines.iter().any(|l| {
        l.row["kind"] == kind
            && l.row["arm"] == arm
            && l.row["set"] == set
            && l.row["base"] == json!(inp.base)
    }) {
        return Err(format!(
            "a {kind} row for {arm} {set} exists: each set is scored once"
        ));
    }
    let dir = scores_dir(inp.build_root, inp.target, inp.base, set);
    let final_path = dir.join("records.jsonl");
    let partial = dir.join("records.jsonl.partial");
    if final_path.exists() {
        return Err(format!(
            "{} exists: each set is scored once",
            final_path.display()
        ));
    }
    let interrupted = partial.exists();
    if interrupted {
        println!(
            "an interrupted pass left {}; removing it",
            partial.display()
        );
        std::fs::remove_file(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    }
    let specs: Vec<Spec> = synth_career::fixture()?;
    // Arm a: the val proof runs before any held-out line is read (Fable's Q3 ruling).
    let arm_a = match inp.target {
        Target::A => Some(arm_a_proof(
            inp.build_root,
            inp.prereg,
            inp.j2_ledger,
            &lines,
            &specs,
        )?),
        _ => None,
    };
    let (file, bytes) = heldout_file(inp.build_root, inp.j2_ledger, set)?;
    let held = held_lines(&file, &bytes, &specs)?;
    drop(bytes);
    let (cluster_of, clusters_report) = clusters(inp.build_root, set)?;
    let rows = row_fields(&held, &specs, &cluster_of)?;
    let index_sha = row_index_sha256(&rows);
    let (values, meta) = match inp.target {
        Target::Head(a) => head_values(inp, &lines, &man, a, set, exe, &rows, &specs)?,
        Target::D => arm_d_values(inp, &lines, &man, exe, &file, &rows, &specs)?,
        Target::A => {
            let (agreed, proved) = arm_a.as_ref().ok_or("arm a was not proved")?;
            arm_a_values(inp.build_root, &lines, &man, agreed, *proved, &rows, &specs)?
        }
        Target::Comparators => comparator_values(&held, &rows, &specs)?,
    };
    let mut body = String::new();
    let mut ties = 0usize;
    for (rf, v) in rows.iter().zip(&values) {
        if v.is_empty() {
            return Err(format!("row {} slot {} has no value", rf.row, rf.slot));
        }
        if let Some(Value::Array(seeds)) = v.get("seeds") {
            ties += seeds.iter().filter(|s| s["tie"] == true).count();
        }
        let mut m = rf.json();
        m.extend(v.clone());
        body.push_str(&Value::Object(m).to_string());
        body.push('\n');
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial)
            .map_err(|e| format!("{}: {e}", partial.display()))?;
        f.write_all(body.as_bytes())
            .and_then(|()| f.sync_all())
            .map_err(|e| format!("{}: {e}", partial.display()))?;
    }
    std::fs::set_permissions(&partial, std::fs::Permissions::from_mode(0o400))
        .map_err(|e| format!("{}: {e}", partial.display()))?;
    std::fs::rename(&partial, &final_path).map_err(|e| format!("{}: {e}", final_path.display()))?;
    let mut per_slot: BTreeMap<&str, usize> = BTreeMap::new();
    for r in &rows {
        *per_slot.entry(r.slot.as_str()).or_default() += 1;
    }
    let clusters_in_set: std::collections::BTreeSet<&str> =
        rows.iter().map(|r| r.cluster_id.as_str()).collect();
    let row = json!({"kind": kind, "arm": arm, "base": inp.base, "set": set,
        "format": RECORDS_FORMAT, "records_path": final_path,
        "records_sha256": sha256_hex(body.as_bytes()), "row_index_sha256": index_sha,
        "eval_lines": held.len(), "records": rows.len(), "records_by_slot": per_slot,
        "clusters": clusters_in_set.len(), "clusters_report_sha256": clusters_report,
        "reference_reader_not_uniform_batch": held.iter().filter(|h| !h.reference_uniform_batch).count(),
        "top1_ties": ties, "interrupted_pass_removed": interrupted, "meta": meta,
        "binary_sha256": exe, "code_commit": code_commit,
        "note": "counts only; records mode 0400 under heldout/scores/, never committed, printed or copied off the Mac"});
    let row = append_row(inp.ledger, &row)?;
    Ok(row)
}
