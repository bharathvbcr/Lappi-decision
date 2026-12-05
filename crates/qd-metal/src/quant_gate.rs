//! The D3 quantisation gate (Fable's ruling of 2026-12-04, D3): a q8 or q4 merged tower is
//! admitted to serving only if its decisions stay within a registered bound of its bf16 tower's,
//! read against a 3-seed noise floor, with measured peak and latency rows.
//!
//! This module is CPU only. It reads arms the letter-logits harness wrote (`read_arm`) and
//! compares them with the one comparator, [`compare_arms`]: a flip is an argmax disagreement
//! there. What is new here is ECE, the noise floor, the bound and the verdict.
//!
//! * **Flips.** For each seed, the quantised arm against that seed's bf16 arm, per slot and
//!   pooled: `flips` and `flips / n`.
//! * **ECE.** [`arm_ece`]: J1's definition (`campaign/job-model-preregistered.json`
//!   `metrics.ece`), 15 equal-mass bins over the top-1 probability, through the one owner
//!   [`qd_runtime::calibration_fit::ece_equal_mass`]. An optional per-slot temperature is
//!   applied to every arm of a seed alike (ECE "after the frozen temperature"); without one the
//!   ECE is the raw one and the report says so. The difference is `|ECE(q) - ECE(bf16)|`.
//! * **Noise floor.** From the three bf16 seed arms: the flip rate is the largest of the three
//!   seed pairs' rates, the ECE floor is the max-min range of the three ECEs (J1 noise floor,
//!   term (i)). J1's term (ii), the paired bootstrap over repost clusters, is **not computed**:
//!   arms carry no cluster ids. Since J1's floor is the larger of the two, the floor here is never
//!   above J1's, so a bound read against it is never looser than the registered one.
//! * **Bound.** Not chosen here: [`GateSpec`] comes from the registration's block
//!   ([`parse_spec`]). A metric is within when its worst seed is at most
//!   `floor_multiple * floor + plus`, per slot and pooled.
//! * **Verdict.** `outside_bound` if any check is outside; otherwise `not_run` when a quantised
//!   arm has no measured peak-footprint and latency row; otherwise `within_bound`. A verdict
//!   admits or refuses an arm; it never emits PASS (CLAUDE.md rule 7).
//!
//! Refused, with no verdict at all: an arm scored at a window other than the registered one or
//! with no window recorded (the registration's eval/serve window, ruling R8), fewer or more than three seeds, a repeated seed id, bf16 arm or
//! bf16 model pin (a repeated arm makes a zero floor), an arm without the rows pin, readout or
//! model pin in its index, an arm scored on another rows file or another row count or readout,
//! a quantised arm carrying its seed's bf16 model pin (a dense stand-in), a model pin repeated
//! anywhere among the nine towers, a temperature on some seeds but not all, and a precision set
//! that is not the registered one.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

use crate::letter_rows::{Arm, GoldRow, argmax, compare_arms, log_softmax};

/// The format a registration's gate block must name.
pub const SPEC_FORMAT: &str = "qd-d3-quant-gate.v1";
/// The seeds a noise floor is read from (ruling D3: "a 3-seed noise floor").
pub const SEEDS_REQUIRED: usize = 3;
/// The quantised precisions the gate knows.
pub const KNOWN_PRECISIONS: [&str; 2] = ["q8", "q4"];
/// The scope name of the all-slot figures.
pub const POOLED: &str = "pooled";

/// `value <= floor_multiple * floor + plus`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bound {
    pub floor_multiple: f64,
    pub plus: f64,
}

impl Bound {
    /// The largest admitted value for a floor.
    pub fn limit(&self, floor: f64) -> f64 {
        self.floor_multiple * floor + self.plus
    }
}

/// The gate as registered: the readout every arm must carry, the quantised precisions, and the
/// bound on each metric.
#[derive(Debug, Clone, PartialEq)]
pub struct GateSpec {
    pub readout: String,
    /// The token window every arm must have been scored at: the registration's eval/serve window
    /// ([`crate::window::scoring_window`]), never a number of the block's own.
    pub window: u64,
    pub precisions: Vec<String>,
    pub flip_rate: Bound,
    pub ece_difference: Bound,
}

fn exact_keys(obj: &Map<String, Value>, want: &[&str], what: &str) -> Result<(), String> {
    let got: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    let want_set: BTreeSet<&str> = want.iter().copied().collect();
    if got == want_set {
        Ok(())
    } else {
        Err(format!("{what}: keys are {got:?}, not {want_set:?}"))
    }
}

fn parse_bound(v: &Value, what: &str) -> Result<Bound, String> {
    let obj = v
        .as_object()
        .ok_or_else(|| format!("{what} is not an object"))?;
    exact_keys(obj, &["floor_multiple", "plus"], what)?;
    let num = |k: &str| {
        obj[k]
            .as_f64()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .ok_or_else(|| format!("{what}.{k} is {}, not a finite number >= 0", obj[k]))
    };
    Ok(Bound {
        floor_multiple: num("floor_multiple")?,
        plus: num("plus")?,
    })
}

/// Read a registration's gate block. Every key is required and no other is accepted, so a block
/// written for another gate (the 2026-10 `d3_gate` bars) is refused rather than half-read. The
/// window is not a block key: it is `registration`'s eval/serve window
/// ([`crate::window::scoring_window`]), so a block stating its own is refused and the gate and the
/// harness cannot score at different windows.
pub fn parse_spec(block: &Value, registration: &Value) -> Result<GateSpec, String> {
    let obj = block.as_object().ok_or("the gate block is not an object")?;
    exact_keys(
        obj,
        &[
            "format",
            "readout",
            "precisions",
            "flip_rate",
            "ece_difference",
        ],
        "the gate block",
    )?;
    if obj["format"] != SPEC_FORMAT {
        return Err(format!(
            "the gate block's format is {}, not {SPEC_FORMAT}",
            obj["format"]
        ));
    }
    let readout = obj["readout"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("the gate block's readout is not a non-empty string")?
        .to_string();
    let precisions: Vec<String> = obj["precisions"]
        .as_array()
        .ok_or("the gate block's precisions is not a list")?
        .iter()
        .map(|p| {
            p.as_str()
                .filter(|s| KNOWN_PRECISIONS.contains(s))
                .map(str::to_string)
                .ok_or_else(|| format!("precision {p} is not one of {KNOWN_PRECISIONS:?}"))
        })
        .collect::<Result<_, _>>()?;
    if precisions.is_empty() || precisions.iter().collect::<BTreeSet<_>>().len() != precisions.len()
    {
        return Err("the gate block's precisions are empty or repeated".into());
    }
    let window = crate::window::scoring_window(registration)
        .map_err(|e| format!("the gate's scoring window: {e}"))?
        .tokens() as u64;
    Ok(GateSpec {
        readout,
        window,
        precisions,
        flip_rate: parse_bound(&obj["flip_rate"], "flip_rate")?,
        ece_difference: parse_bound(&obj["ece_difference"], "ece_difference")?,
    })
}

/// A measured row for one arm: the peak memory footprint of the process that scored it and its
/// per-row latency summary (`letter_rows::latency_summary`'s shape).
#[derive(Debug, Clone, PartialEq)]
pub struct Measured {
    pub peak_footprint_bytes: u64,
    pub latency: Value,
}

/// One seed's arms: its bf16 tower, its quantised towers by precision, the optional frozen
/// per-slot temperature, and the measured rows of the quantised arms (`None`: not measured).
#[derive(Debug, Clone)]
pub struct SeedArms {
    pub seed: u64,
    pub bf16: Arm,
    pub quant: BTreeMap<String, Arm>,
    pub temperature: Option<BTreeMap<String, f64>>,
    pub measured: BTreeMap<String, Option<Measured>>,
}

/// A metric per slot and over all rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Metric {
    pub per_slot: BTreeMap<String, f64>,
    pub pooled: f64,
}

impl Metric {
    fn get(&self, scope: &str) -> f64 {
        if scope == POOLED {
            self.pooled
        } else {
            self.per_slot.get(scope).copied().unwrap_or(f64::NAN)
        }
    }

    fn to_json(&self) -> Value {
        let mut m: Map<String, Value> = self
            .per_slot
            .iter()
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        m.insert(POOLED.into(), json!(self.pooled));
        Value::Object(m)
    }
}

/// ECE of one arm against the gold labels, per slot and pooled: top-1 probability of
/// `softmax(logits / T)` (T the slot's temperature, 1 without one), correct when the argmax is
/// the label. Refused: a row count, ordinal or slot that differs from the gold rows, an arm k
/// below the gold k, a label outside the arm's options, and a temperature map that misses a slot
/// or holds a value that is not finite and positive.
pub fn arm_ece(
    arm: &Arm,
    gold: &[GoldRow],
    temperature: Option<&BTreeMap<String, f64>>,
) -> Result<Metric, String> {
    if arm.k.len() != gold.len() {
        return Err(format!(
            "the arm holds {} rows, the gold rows {}",
            arm.k.len(),
            gold.len()
        ));
    }
    let mut pooled = Vec::with_capacity(gold.len());
    let mut by_slot: BTreeMap<String, Vec<(f64, usize, bool)>> = BTreeMap::new();
    for (j, g) in gold.iter().enumerate() {
        if arm.ordinals[j] != g.i as u64 || arm.slots[j] != g.slot {
            return Err(format!(
                "row {j}: the arm has ordinal {} slot {}, the gold row {} {}",
                arm.ordinals[j], arm.slots[j], g.i, g.slot
            ));
        }
        if arm.k[j] < g.k || g.label >= arm.k[j] {
            return Err(format!(
                "row {}: label {} with the arm's k {} (gold k {})",
                g.i, g.label, arm.k[j], g.k
            ));
        }
        let t = match temperature {
            None => 1.0,
            Some(m) => *m
                .get(&g.slot)
                .filter(|t| t.is_finite() && **t > 0.0)
                .ok_or_else(|| {
                    format!(
                        "the temperature map has no finite positive entry for {}",
                        g.slot
                    )
                })?,
        };
        let scaled: Vec<f32> = arm.logits[j]
            .iter()
            .map(|x| (f64::from(*x) / t) as f32)
            .collect();
        let lp = log_softmax(&scaled);
        let top = argmax(&scaled);
        let rec = (lp[top].exp(), j, top == g.label);
        pooled.push(rec);
        by_slot.entry(g.slot.clone()).or_default().push(rec);
    }
    let ece = |rows: &mut [(f64, usize, bool)]| {
        qd_runtime::calibration_fit::ece_equal_mass(rows).ok_or("ECE over no rows".to_string())
    };
    let mut per_slot = BTreeMap::new();
    for (slot, mut rows) in by_slot {
        per_slot.insert(slot, ece(&mut rows)?);
    }
    Ok(Metric {
        per_slot,
        pooled: ece(&mut pooled)?,
    })
}

/// Per scope (a slot or [`POOLED`]): `(flips, n)`.
pub type FlipCounts = BTreeMap<String, (usize, usize)>;

/// The noise floor read from the three bf16 seed arms.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseFloor {
    pub flip_rate: Metric,
    pub ece: Metric,
}

fn flip_rates(a: &Arm, b: &Arm) -> Result<(Metric, FlipCounts), String> {
    let r = compare_arms(a, b)?;
    let mut counts: FlipCounts = r
        .per_slot
        .iter()
        .map(|(s, st)| (s.clone(), (st.n - st.argmax_agree, st.n)))
        .collect();
    counts.insert(
        POOLED.into(),
        (r.overall.n - r.overall.argmax_agree, r.overall.n),
    );
    let rate = |(f, n): (usize, usize)| f as f64 / n as f64;
    Ok((
        Metric {
            per_slot: r
                .per_slot
                .iter()
                .map(|(s, st)| (s.clone(), rate((st.n - st.argmax_agree, st.n))))
                .collect(),
            pooled: rate((r.overall.n - r.overall.argmax_agree, r.overall.n)),
        },
        counts,
    ))
}

/// The verdict, as data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    WithinBound,
    OutsideBound,
    NotRun,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::WithinBound => "within_bound",
            Verdict::OutsideBound => "outside_bound",
            Verdict::NotRun => "not_run",
        }
    }
}

/// One precision's figures in one scope (a slot or [`POOLED`]), per seed in seed order.
#[derive(Debug, Clone, PartialEq)]
pub struct ScopeResult {
    pub n: usize,
    pub flips: Vec<usize>,
    pub flip_rate_max: f64,
    pub flip_floor: f64,
    pub flip_limit: f64,
    pub flip_within: bool,
    pub ece_bf16: Vec<f64>,
    pub ece_quant: Vec<f64>,
    pub ece_difference_max: f64,
    pub ece_floor: f64,
    pub ece_limit: f64,
    pub ece_within: bool,
}

/// One precision: its scopes and its arms' measured rows, in seed order.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecisionResult {
    pub scopes: BTreeMap<String, ScopeResult>,
    pub measured: Vec<Option<Measured>>,
}

/// The gate's report.
#[derive(Debug, Clone, PartialEq)]
pub struct GateReport {
    pub verdict: Verdict,
    pub reasons: Vec<String>,
    pub seeds: Vec<u64>,
    pub temperature_applied: bool,
    pub window: u64,
    pub floor: NoiseFloor,
    pub floor_pairs: Vec<FlipCounts>,
    pub precisions: BTreeMap<String, PrecisionResult>,
}

fn check_arm(
    arm: &Arm,
    what: &str,
    spec: &GateSpec,
    rows_sha256: &str,
    n: usize,
) -> Result<(), String> {
    match arm.rows_sha256.as_deref() {
        Some(s) if s == rows_sha256 => {}
        Some(s) => {
            return Err(format!(
                "{what} was scored on rows {s}, not the gold rows {rows_sha256}"
            ));
        }
        None => return Err(format!("{what}'s index carries no rows_sha256")),
    }
    match arm.readout_id.as_deref() {
        Some(r) if r == spec.readout => {}
        other => {
            return Err(format!(
                "{what}'s readout is {other:?}, the registered readout {}",
                spec.readout
            ));
        }
    }
    match arm.window {
        Some(w) if w == spec.window => {}
        other => {
            return Err(format!(
                "{what} was scored at window {other:?}, the registered window {}",
                spec.window
            ));
        }
    }
    if arm.model_sha256.is_none() {
        return Err(format!("{what}'s index carries no model_sha256"));
    }
    if arm.k.len() != n {
        return Err(format!(
            "{what} holds {} rows, the gold rows {n}",
            arm.k.len()
        ));
    }
    Ok(())
}

fn distinct<T: Ord>(items: impl Iterator<Item = T>, n: usize) -> bool {
    items.collect::<BTreeSet<T>>().len() == n
}

/// Run the gate. `rows_sha256` is the pin of the gold rows file every arm must have been scored on.
pub fn evaluate(
    spec: &GateSpec,
    rows_sha256: &str,
    gold: &[GoldRow],
    seeds: &[SeedArms],
) -> Result<GateReport, String> {
    if seeds.len() != SEEDS_REQUIRED {
        return Err(format!(
            "the noise floor needs exactly {SEEDS_REQUIRED} seeds, got {}: no verdict without it",
            seeds.len()
        ));
    }
    if !distinct(seeds.iter().map(|s| s.seed), SEEDS_REQUIRED) {
        return Err("the seed ids repeat".into());
    }
    if !distinct(
        seeds.iter().map(|s| s.bf16.logits_sha256.as_str()),
        SEEDS_REQUIRED,
    ) || !distinct(
        seeds.iter().map(|s| s.bf16.model_sha256.as_deref()),
        SEEDS_REQUIRED,
    ) {
        return Err(
            "the three bf16 arms are not distinct (logits or model pins repeat): a repeated arm \
             makes a zero noise floor"
                .into(),
        );
    }
    let n = gold.len();
    let want: BTreeSet<&str> = spec.precisions.iter().map(String::as_str).collect();
    for s in seeds {
        check_arm(
            &s.bf16,
            &format!("seed {} bf16", s.seed),
            spec,
            rows_sha256,
            n,
        )?;
        let got: BTreeSet<&str> = s.quant.keys().map(String::as_str).collect();
        if got != want {
            return Err(format!(
                "seed {}: quantised arms {got:?}, the registered precisions {want:?}",
                s.seed
            ));
        }
        for (p, arm) in &s.quant {
            let what = format!("seed {} {p}", s.seed);
            check_arm(arm, &what, spec, rows_sha256, n)?;
            if arm.model_sha256 == s.bf16.model_sha256 {
                return Err(format!(
                    "{what} carries its seed's bf16 model pin: a dense stand-in is not a quantised tower"
                ));
            }
        }
    }
    // The nine towers (three seeds, each bf16 and every registered precision) are as many models;
    // a pin seen twice means one tower stands in for another.
    let towers = seeds.len() * (1 + spec.precisions.len());
    let pins = seeds
        .iter()
        .flat_map(|s| std::iter::once(&s.bf16).chain(s.quant.values()))
        .map(|a| a.model_sha256.as_deref());
    if !distinct(pins, towers) {
        return Err(format!(
            "a model pin repeats across the {towers} towers (each seed's bf16 and quantised arms): \
             one tower would stand in for another"
        ));
    }
    // A temperature on some seeds only would read their ECE calibrated and the rest raw, and the
    // floor would mix the two.
    let with_t = seeds.iter().filter(|s| s.temperature.is_some()).count();
    if with_t != 0 && with_t != seeds.len() {
        return Err(format!(
            "{with_t} of {} seeds carry a temperature: every seed is read after its temperature or none is",
            seeds.len()
        ));
    }
    let ece_of = |s: &SeedArms, a: &Arm| arm_ece(a, gold, s.temperature.as_ref());
    let bf16_ece: Vec<Metric> = seeds
        .iter()
        .map(|s| ece_of(s, &s.bf16))
        .collect::<Result<_, _>>()?;
    let mut pair_rates = Vec::new();
    let mut floor_pairs = Vec::new();
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let (m, c) = flip_rates(&seeds[i].bf16, &seeds[j].bf16)?;
        pair_rates.push(m);
        floor_pairs.push(c);
    }
    let scopes: Vec<String> = bf16_ece[0]
        .per_slot
        .keys()
        .cloned()
        .chain([POOLED.to_string()])
        .collect();
    let fold = |xs: &mut dyn Iterator<Item = f64>| -> (f64, f64) {
        xs.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
            (lo.min(x), hi.max(x))
        })
    };
    let mut floor = NoiseFloor {
        flip_rate: Metric {
            per_slot: BTreeMap::new(),
            pooled: 0.0,
        },
        ece: Metric {
            per_slot: BTreeMap::new(),
            pooled: 0.0,
        },
    };
    for sc in &scopes {
        let (_, flip_hi) = fold(&mut pair_rates.iter().map(|m| m.get(sc)));
        let (ece_lo, ece_hi) = fold(&mut bf16_ece.iter().map(|m| m.get(sc)));
        if sc == POOLED {
            floor.flip_rate.pooled = flip_hi;
            floor.ece.pooled = ece_hi - ece_lo;
        } else {
            floor.flip_rate.per_slot.insert(sc.clone(), flip_hi);
            floor.ece.per_slot.insert(sc.clone(), ece_hi - ece_lo);
        }
    }
    let mut reasons = Vec::new();
    let mut outside = false;
    let mut precisions = BTreeMap::new();
    for p in &spec.precisions {
        let mut per_seed_counts = Vec::new();
        let mut q_ece = Vec::new();
        for s in seeds {
            let (_, c) = flip_rates(&s.quant[p], &s.bf16)?;
            per_seed_counts.push(c);
            q_ece.push(ece_of(s, &s.quant[p])?);
        }
        let mut res = BTreeMap::new();
        for sc in &scopes {
            let flips: Vec<usize> = per_seed_counts.iter().map(|c| c[sc].0).collect();
            let n_sc = per_seed_counts[0][sc].1;
            let flip_rate_max = flips
                .iter()
                .map(|f| *f as f64 / n_sc as f64)
                .fold(0.0, f64::max);
            let flip_floor = floor.flip_rate.get(sc);
            let flip_limit = spec.flip_rate.limit(flip_floor);
            let ece_bf16: Vec<f64> = bf16_ece.iter().map(|m| m.get(sc)).collect();
            let ece_quant: Vec<f64> = q_ece.iter().map(|m| m.get(sc)).collect();
            let ece_difference_max = ece_bf16
                .iter()
                .zip(&ece_quant)
                .map(|(b, q)| (q - b).abs())
                .fold(0.0, f64::max);
            let ece_floor = floor.ece.get(sc);
            let ece_limit = spec.ece_difference.limit(ece_floor);
            let r = ScopeResult {
                n: n_sc,
                flip_within: flip_rate_max <= flip_limit,
                flips,
                flip_rate_max,
                flip_floor,
                flip_limit,
                ece_within: ece_difference_max <= ece_limit,
                ece_bf16,
                ece_quant,
                ece_difference_max,
                ece_floor,
                ece_limit,
            };
            if !r.flip_within {
                outside = true;
                reasons.push(format!(
                    "{p} {sc}: flip rate {} above the limit {}",
                    r.flip_rate_max, r.flip_limit
                ));
            }
            if !r.ece_within {
                outside = true;
                reasons.push(format!(
                    "{p} {sc}: ECE difference {} above the limit {}",
                    r.ece_difference_max, r.ece_limit
                ));
            }
            res.insert(sc.clone(), r);
        }
        let measured: Vec<Option<Measured>> = seeds
            .iter()
            .map(|s| s.measured.get(p).cloned().flatten())
            .collect();
        precisions.insert(
            p.clone(),
            PrecisionResult {
                scopes: res,
                measured,
            },
        );
    }
    let mut unmeasured = Vec::new();
    for (p, r) in &precisions {
        for (s, m) in seeds.iter().zip(&r.measured) {
            if m.is_none() {
                unmeasured.push(format!("{p} seed {}", s.seed));
            }
        }
    }
    let verdict = if outside {
        Verdict::OutsideBound
    } else if !unmeasured.is_empty() {
        reasons.push(format!(
            "no measured peak footprint and latency row for {}: no admission verdict",
            unmeasured.join(", ")
        ));
        Verdict::NotRun
    } else {
        Verdict::WithinBound
    };
    Ok(GateReport {
        verdict,
        reasons,
        seeds: seeds.iter().map(|s| s.seed).collect(),
        temperature_applied: seeds.iter().all(|s| s.temperature.is_some()),
        window: spec.window,
        floor,
        floor_pairs,
        precisions,
    })
}

impl ScopeResult {
    pub fn to_json(&self) -> Value {
        json!({
            "n": self.n,
            "flips": self.flips,
            "flip_rate_max": self.flip_rate_max,
            "flip_floor": self.flip_floor,
            "flip_limit": self.flip_limit,
            "flip_within": self.flip_within,
            "ece_bf16": self.ece_bf16,
            "ece_quant": self.ece_quant,
            "ece_difference_max": self.ece_difference_max,
            "ece_floor": self.ece_floor,
            "ece_limit": self.ece_limit,
            "ece_within": self.ece_within,
        })
    }
}

impl GateReport {
    pub fn to_json(&self) -> Value {
        let precisions: Map<String, Value> = self
            .precisions
            .iter()
            .map(|(p, r)| {
                let scopes: Map<String, Value> = r
                    .scopes
                    .iter()
                    .map(|(s, v)| (s.clone(), v.to_json()))
                    .collect();
                let measured: Vec<Value> = r
                    .measured
                    .iter()
                    .map(|m| match m {
                        Some(m) => json!({"peak_footprint_bytes": m.peak_footprint_bytes, "latency": m.latency}),
                        None => json!(null),
                    })
                    .collect();
                (p.clone(), json!({"scopes": scopes, "measured": measured}))
            })
            .collect();
        let pairs: Vec<Value> = self
            .floor_pairs
            .iter()
            .zip(["0-1", "0-2", "1-2"])
            .map(|(c, which)| {
                let m: Map<String, Value> = c
                    .iter()
                    .map(|(s, (f, n))| (s.clone(), json!({"flips": f, "n": n})))
                    .collect();
                json!({"pair": which, "counts": m})
            })
            .collect();
        json!({
            "verdict": self.verdict.as_str(),
            "reasons": self.reasons,
            "seeds": self.seeds,
            "window": self.window,
            "ece": {
                "definition": "J1 metrics.ece: 15 equal-mass bins over the top-1 probability, ties by row index",
                "temperature": if self.temperature_applied { "after the frozen per-slot temperature" } else { "raw (no temperature given)" },
            },
            "noise_floor": {
                "flip_rate": self.floor.flip_rate.to_json(),
                "ece": self.floor.ece.to_json(),
                "seed_pairs": pairs,
                "definition": "flip rate: the largest of the three bf16 seed pairs' argmax disagreement rates; ECE: the max-min range of the three bf16 seeds (J1 noise floor term i)",
                "not_computed": "J1 term ii, the paired bootstrap over repost clusters: the arms carry no cluster ids",
            },
            "precisions": precisions,
        })
    }
}
