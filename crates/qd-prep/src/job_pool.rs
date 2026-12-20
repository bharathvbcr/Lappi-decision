//! J3's adapter: the job model's per-key jd lines (`qd-prep job-pairs`, one line per posting) as
//! per-(posting, slot) training rows, through [`vani_pool`]'s gates, as
//! `amendment_2026_11_11_j3_pool` of `campaign/job-model-preregistered.json` orders.
//!
//! **`qd-prep job-pool`** ([`run`]) reads only `pairs/train.jsonl`. It refuses unless:
//!
//! - the pairs report beside it hashes to the pinned sha256 (the ledger row's), the report is a
//!   `qd-job-pairs.v2` report, and `train.jsonl` hashes to what it records;
//! - the split report hashes to its pinned sha256, and `signatures.json` beside it hashes to the
//!   `signatures_sha256` that report records: the door is the one the split placed against;
//! - every line is a train line of `career.jd_triage`: kb_match and held-out lines never become
//!   rows here;
//! - every pair names two distinct models, at least one Claude-tier (ruling 9), and the line's
//!   `agreed` flag matches what its pair readings say.
//!
//! It writes three pools, one row per (posting, slot), loss weight 1.0:
//!
//! - **`agreed`** (arm c): the line's pair for the slot, exactly as J2 chose it, through
//!   [`vani_pool::admit`]. Source [`VANI_AGREED_SOURCE`].
//! - **`sonnet_single`** (arm c′): the Sonnet teacher-store reading of the slot, alone, through
//!   [`vani_pool::gate`]. Source [`SONNET_SINGLE_SOURCE`].
//! - **`d1_single`** (arm c″): the d1 ledger reading of the slot, alone, through the same gate.
//!   Source [`D1_SINGLE_SOURCE`].
//!
//! The single-reader pools are report-only, and no head trains on them before the owner answers
//! the amendment's q2. Both sources sit under the `vani-agreed` prefix, so
//! `qd_preflight::pool_policy::is_vani_agreed` fences them to the Mac (owner ruling 12).
//!
//! The door judges the description exactly as `job-split` signed it, and the description is
//! redacted (the amendment's default text rule; owner q1 may lift it). Title and location are
//! never rewritten: a line whose title or location carries an email, a phone number, a name-rule
//! hit or a credential-shaped string gives no row, counted by field and kind.
//!
//! The report (`qd-job-pool.v2`) is counts only: per pool and slot, rows admitted, refused by
//! kind and by `field:kind` (residual and secret refusals), admitted by teacher pair, and rows
//! redaction changed; and title/location refusals by kind and by `field:kind`. A residual
//! refusal's record carries its `field` and `residual_kinds`; every other record is `id` and
//! `kind` only. The posting key is screened as an identifier: a digits-only run in it is a job
//! id, not a phone number (amendment_2026_11_13_j3_key_screen). Its admitted and `disagree` counts are train
//! agreement, which the amendment lets be read only after the decidability step. Two stops,
//! recorded in the report and printed, mean "reported, not used until ruled on": title/location
//! refusals on more than 1% of train lines, and any door refusal (closure and the version door
//! should already have removed every near-held-out posting). Every file is mode 0444 and the
//! directory is written whole or not at all.

use std::collections::BTreeMap;
use std::path::Path;

use qd_runtime::slot_contract::{SlotContract, contract_by_id, default_v1, v2_five_slot};
use serde_json::{Value, json};

use crate::files;
use crate::heldout::{check_held_out_path, refuse_training_input};
use crate::job_pairs::{JD_TASK, PREREG_FORMAT_V2, Tier, set_read_only};
use crate::posting_door::PostingDoor;
use crate::redact::residual;
use crate::sha256::sha256_hex;
use crate::vani_pool::{
    self, MAX_PAIRS_BYTES, Pair, Reading, Refusal, VANI_AGREED_SOURCE, row_id_in,
};

/// Arm c′'s source: one Sonnet reading, no agreement. Under the `vani-agreed` prefix: Mac only.
pub const SONNET_SINGLE_SOURCE: &str = "vani-agreed/sonnet-single";
/// Arm c″'s source: one d1 reading, no agreement. Under the `vani-agreed` prefix: Mac only.
pub const D1_SINGLE_SOURCE: &str = "vani-agreed/d1-single";
/// The pools, as (directory, source), in the order they are written and reported.
pub const POOLS: [(&str, &str); 3] = [
    ("agreed", VANI_AGREED_SOURCE),
    ("sonnet_single", SONNET_SINGLE_SOURCE),
    ("d1_single", D1_SINGLE_SOURCE),
];
/// Every row's loss weight (ruling 1a; the amendment's single-reader pools).
pub const LOSS_WEIGHT: f64 = 1.0;
const PAIRS_FORMATS: [&str; 2] = ["qd-job-pairs.v2", "qd-job-pairs.v3"];
/// v2 (amendment_2026_11_13_j3_key_screen): refusals by `field:kind`, residual refusal records
/// carry `field` and `residual_kinds`, and the title/location breakdown.
const POOL_FORMAT: &str = "qd-job-pool.v2";
const SPLIT_FORMAT: &str = "qd-job-split.v1";
const MAX_REPORT_BYTES: u64 = 16 << 20;
const MAX_SIGNATURES_BYTES: u64 = 64 << 20;

pub struct Inputs<'a> {
    /// `qd-prep job-pairs`' main output directory (`train.jsonl`, `report.json`).
    pub pairs_dir: &'a Path,
    /// The sha256 its `report.json` must hash to (the `job-model-j2-pairs` ledger row's).
    pub pairs_report_sha256: &'a str,
    /// `qd-prep job-split`'s output directory (`report.json`, `signatures.json`).
    pub split_dir: &'a Path,
    /// The sha256 its `report.json` must hash to.
    pub split_report_sha256: &'a str,
    pub out_dir: &'a Path,
    /// Optional explicit slot contract ID (`v1-4slot` or `v2-5slot`). When `None`, inferred from
    /// the pairs report (`v2-5slot` when `inputs.prereg_format == "lappi-job-preregistration.v2"`,
    /// otherwise `v1-4slot`).
    pub slot_contract: Option<&'a str>,
}

/// One reader's slot values from a line.
struct LineReader {
    model: String,
    tier: String,
    source: String,
    slots: BTreeMap<String, String>,
}

/// The fields of a train line this adapter reads.
struct Line {
    key: String,
    description: String,
    title: String,
    location: String,
    stratum: String,
    row_version: String,
    uniform_sample: bool,
    in_b1: bool,
    readers: Vec<LineReader>,
    pairs: BTreeMap<String, (Vec<String>, bool)>,
}

fn parse_line(n: usize, raw: &str) -> Result<Line, String> {
    let at = |m: &str| format!("train.jsonl line {n}: {m}");
    let v: Value = serde_json::from_str(raw).map_err(|e| at(&format!("not JSON: {e}")))?;
    let s = |k: &str| {
        v.get(k)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| at(&format!("no string {k:?}")))
    };
    let b = |k: &str| {
        v.get(k)
            .and_then(Value::as_bool)
            .ok_or_else(|| at(&format!("no bool {k:?}")))
    };
    if s("task")? != JD_TASK {
        return Err(at(&format!(
            "task is not {JD_TASK}; kb_match lines are not pooled here"
        )));
    }
    if s("split")? != "train" {
        return Err(at("split is not train; only train lines become rows"));
    }
    let mut readers = Vec::new();
    for r in v
        .get("readers")
        .and_then(Value::as_array)
        .ok_or_else(|| at("no readers array"))?
    {
        let get = |k: &str| {
            r.get(k)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| at(&format!("a reader has no string {k:?}")))
        };
        let slots = r
            .get("slots")
            .and_then(Value::as_object)
            .ok_or_else(|| at("a reader has no slots object"))?
            .iter()
            .map(|(k, x)| {
                x.as_str()
                    .map(|x| (k.clone(), x.to_owned()))
                    .ok_or_else(|| at("a reader's slot value is not a string"))
            })
            .collect::<Result<_, _>>()?;
        readers.push(LineReader {
            model: get("model")?,
            tier: get("tier")?,
            source: get("source")?,
            slots,
        });
    }
    let mut pairs = BTreeMap::new();
    for (slot, p) in v
        .get("pairs")
        .and_then(Value::as_object)
        .ok_or_else(|| at("no pairs object"))?
    {
        let models: Vec<String> = p
            .get("models")
            .and_then(Value::as_array)
            .ok_or_else(|| at(&format!("pair {slot} has no models")))?
            .iter()
            .map(|m| m.as_str().map(str::to_owned))
            .collect::<Option<_>>()
            .ok_or_else(|| at(&format!("pair {slot} has a non-string model")))?;
        let agreed = p
            .get("agreed")
            .and_then(Value::as_bool)
            .ok_or_else(|| at(&format!("pair {slot} has no agreed flag")))?;
        pairs.insert(slot.clone(), (models, agreed));
    }
    Ok(Line {
        key: s("posting_key")?,
        description: s("description")?,
        title: s("title")?,
        location: s("location")?,
        stratum: s("stratum")?,
        row_version: s("row_version_sha256")?,
        uniform_sample: b("uniform_sample")?,
        in_b1: b("in_b1")?,
        readers,
        pairs,
    })
}

/// Title and location screened, never rewritten: the first field that carries PII or a
/// credential-shaped string refuses the line, as `field:kind`.
fn screen_render(line: &Line) -> Result<(), String> {
    screen_title_location(&line.title, &line.location)
}

/// [`screen_render`] on bare strings, shared with `qd-prep job-heldout-redaction`.
pub(crate) fn screen_title_location(title: &str, location: &str) -> Result<(), String> {
    for (field, value) in [("title", title), ("location", location)] {
        if !residual(value).is_empty() {
            return Err(format!("{field}_residual_pii"));
        }
        if qd_runtime::caller_record::secret_like_prefix(value).is_some() {
            return Err(format!("{field}_secret"));
        }
    }
    Ok(())
}

/// Every title and location finding on a line, as `field:kind` (residual kinds, and `secret`):
/// the breakdown of a title/location refusal, which [`screen_render`] names by its first hit.
fn render_field_kinds(line: &Line) -> Vec<String> {
    title_location_field_kinds(&line.title, &line.location)
}

/// [`render_field_kinds`] on bare strings, shared with `qd-prep job-heldout-redaction`.
pub(crate) fn title_location_field_kinds(title: &str, location: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (field, value) in [("title", title), ("location", location)] {
        out.extend(residual(value).iter().map(|k| format!("{field}:{k}")));
        if qd_runtime::caller_record::secret_like_prefix(value).is_some() {
            out.push(format!("{field}:secret"));
        }
    }
    out
}

/// One slot's counts in one pool.
#[derive(Default)]
struct SlotCounts {
    admitted: u64,
    redaction_changed: u64,
    refused: BTreeMap<String, u64>,
    /// Residual and secret refusals by `field:kind`, from the refusal's own fields.
    refused_by_field_kind: BTreeMap<String, u64>,
    by_teacher_pair: BTreeMap<String, u64>,
}

/// Per pool: rows, refusals and the counts per slot.
#[derive(Default)]
struct PoolOut {
    rows: Vec<String>,
    refusals: Vec<String>,
    slots: BTreeMap<String, SlotCounts>,
    /// Rows the posting door refused, counted by variant, never by kind string.
    door_refused: u64,
}

impl PoolOut {
    /// A gate refusal: counted by kind, and as a door refusal when the door gave it. A residual
    /// refusal's record also carries its field and kinds, and residual and secret refusals are
    /// counted by `field:kind`, all taken from the refusal's own fields, never from its message
    /// (which can name a label or a key).
    fn refuse_gated(&mut self, source: &str, slot: &str, key: &str, r: &Refusal) {
        self.door_refused += u64::from(matches!(r, Refusal::Door(_)));
        let mut record = json!({"id": row_id_in(source, slot, key), "kind": r.kind()});
        let field_kinds: Vec<String> = match r {
            Refusal::Residual { field, kinds } => {
                record["field"] = json!(field);
                record["residual_kinds"] = json!(kinds);
                kinds.iter().map(|k| format!("{field}:{k}")).collect()
            }
            Refusal::Secret { field, .. } => vec![format!("{field}:secret")],
            _ => Vec::new(),
        };
        let c = self.slots.entry(slot.to_owned()).or_default();
        for fk in field_kinds {
            *c.refused_by_field_kind.entry(fk).or_default() += 1;
        }
        self.push_refusal(slot, r.kind(), record);
    }

    fn refuse(&mut self, source: &str, slot: &str, key: &str, kind: &str) {
        let record = json!({"id": row_id_in(source, slot, key), "kind": kind});
        self.push_refusal(slot, kind, record);
    }

    fn push_refusal(&mut self, slot: &str, kind: &str, record: Value) {
        *self
            .slots
            .entry(slot.to_owned())
            .or_default()
            .refused
            .entry(kind.to_owned())
            .or_default() += 1;
        self.refusals.push(record.to_string());
    }

    fn admit(&mut self, slot: &str, family: &str, mut row: Value, line: &Line, pair: &str) {
        let changed = ["emails", "phones", "names", "urls"]
            .iter()
            .any(|k| row["redaction"][k].as_u64().unwrap_or(0) > 0);
        row["family_id"] = json!(family);
        row["split"] = json!("train");
        row["stratum"] = json!(line.stratum);
        row["row_version_sha256"] = json!(line.row_version);
        row["title"] = json!(line.title);
        row["location"] = json!(line.location);
        row["teacher_pair"] = json!(pair);
        row["uniform_sample"] = json!(line.uniform_sample);
        row["in_b1"] = json!(line.in_b1);
        row["weight"] = json!(LOSS_WEIGHT);
        let c = self.slots.entry(slot.to_owned()).or_default();
        c.admitted += 1;
        c.redaction_changed += u64::from(changed);
        *c.by_teacher_pair.entry(pair.to_owned()).or_default() += 1;
        self.rows.push(row.to_string());
    }
}

/// The two pair readings J2 named for `slot`, checked: two distinct models, each with a value
/// for the slot. Ruling 9 Claude-tier validation is enforced by [`vani_pool::agree`].
fn named_pair(line: &Line, slot: &str, models: &[String]) -> Result<Pair, String> {
    let [m1, m2] = models else {
        return Err(format!(
            "a line's {slot} pair names {} models, not two",
            models.len()
        ));
    };
    if m1.eq_ignore_ascii_case(m2) {
        return Err(format!("a line's {slot} pair names one model twice"));
    }
    let value_of = |m: &str| {
        line.readers
            .iter()
            .find(|r| r.model == m)
            .and_then(|r| r.slots.get(slot))
            .cloned()
            .ok_or_else(|| {
                format!("a line's {slot} pair names reader {m}, which has no {slot} value")
            })
    };
    Ok(Pair {
        posting_key: line.key.clone(),
        slot: slot.to_owned(),
        text: line.description.clone(),
        readings: vec![
            Reading {
                teacher: m1.clone(),
                label: value_of(m1)?,
            },
            Reading {
                teacher: m2.clone(),
                label: value_of(m2)?,
            },
        ],
    })
}

fn resolve_contract(
    explicit: Option<&str>,
    pairs_report: &Value,
) -> Result<&'static SlotContract, String> {
    if let Some(id) = explicit {
        return contract_by_id(id);
    }
    if pairs_report
        .pointer("/inputs/prereg_format")
        .and_then(Value::as_str)
        == Some(PREREG_FORMAT_V2)
    {
        Ok(v2_five_slot())
    } else {
        Ok(default_v1())
    }
}

/// One line's rows into the three pools. `Err` refuses the whole run (a line that contradicts
/// itself or carries a slot outside the active contract); a refused row is a counted refusal.
/// Returns the line's title/location refusal kind.
fn pool_line(
    line: &Line,
    contract: &SlotContract,
    door: &PostingDoor,
    out: &mut [PoolOut; 3],
) -> Result<Option<String>, String> {
    for slot in line.pairs.keys() {
        if !contract.contains_slot(slot) {
            return Err(format!(
                "slot {slot:?} in pairs is outside active slot contract {:?}",
                contract.contract_id
            ));
        }
    }
    for reader in &line.readers {
        for slot in reader.slots.keys() {
            if !contract.contains_slot(slot) {
                return Err(format!(
                    "slot {slot:?} in reader {:?} is outside active slot contract {:?}",
                    reader.model, contract.contract_id
                ));
            }
        }
    }
    let render = screen_render(line).err();
    for entry in &contract.slots {
        let slot = entry.slot.as_str();
        let family = entry.family.as_str();
        // Arm c: the pair J2 chose, checked against the line's own agreed flag.
        if let Some((models, agreed_flag)) = line.pairs.get(slot) {
            let pair = named_pair(line, slot, models)?;
            let agree_res = vani_pool::agree(&pair);
            if matches!(agree_res, Err(Refusal::NoClaudeTeacher { .. })) {
                return Err(format!(
                    "a line's {slot} pair has no Claude-tier reader (ruling 9)"
                ));
            }
            let agreed = agree_res.is_ok();
            if agreed != *agreed_flag {
                return Err(format!(
                    "a line's {slot} agreed flag is {agreed_flag}, but its pair readings say {agreed}"
                ));
            }
            let tier = |m: &str| Tier::of(m).name();
            let pair_name = format!(
                "{}+{}",
                tier(&pair.readings[0].teacher),
                tier(&pair.readings[1].teacher)
            );
            match (vani_pool::admit(&pair, door), &render) {
                (Err(r), _) => out[0].refuse_gated(VANI_AGREED_SOURCE, slot, &line.key, &r),
                (Ok(_), Some(kind)) => out[0].refuse(VANI_AGREED_SOURCE, slot, &line.key, kind),
                (Ok(row), None) => out[0].admit(slot, family, row, line, &pair_name),
            }
        }
        // Arms c′ and c″: one reader alone, from its own store.
        for (i, tier, store) in [
            (1usize, Tier::Sonnet, "teacher_store"),
            (2, Tier::D1, "ledger"),
        ] {
            let source = POOLS[i].1;
            let Some(reader) = line
                .readers
                .iter()
                .find(|r| r.tier == tier.name() && r.source == store && r.slots.contains_key(slot))
            else {
                continue;
            };
            let label = reader.slots[slot].trim();
            let model = reader.model.trim();
            let gated = vani_pool::gate(&line.key, slot, &line.description, &[model], label, door);
            match (gated, &render) {
                (Err(r), _) => out[i].refuse_gated(source, slot, &line.key, &r),
                (Ok(_), Some(kind)) => out[i].refuse(source, slot, &line.key, kind),
                (Ok(red), None) => {
                    let row = vani_pool::row(
                        source,
                        &line.key,
                        slot,
                        label,
                        &[model.to_owned()],
                        &[label.to_owned()],
                        &red,
                    );
                    out[i].admit(slot, family, row, line, tier.name());
                }
            }
        }
    }
    Ok(render)
}

/// A pinned report: its bytes must hash to `want`, and its format must be in `formats`.
fn pinned_report(path: &Path, want: &str, formats: &[&str], what: &str) -> Result<Value, String> {
    let bytes = files::read_bounded(path, MAX_REPORT_BYTES, what)?;
    let got = sha256_hex(&bytes);
    if got != want {
        return Err(format!("{what} hashes to {got}, not the pinned {want}"));
    }
    let report: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{what}: {e}"))?;
    if !formats.contains(&report["format"].as_str().unwrap_or("")) {
        return Err(format!("{what} is not {}", formats.join(" or ")));
    }
    Ok(report)
}

/// The door: `signatures.json` beside the pinned split report, hashing to what that report
/// records. Shared with `qd-prep job-floor` so both real and synthetic pools enforce the same
/// fail-closed held-out door contract.
pub(crate) fn pinned_door(
    split_dir: &Path,
    split_report_sha256: &str,
) -> Result<(PostingDoor, String), String> {
    let report = pinned_report(
        &split_dir.join("report.json"),
        split_report_sha256,
        &[SPLIT_FORMAT],
        "the split report",
    )?;
    let want = report["inputs"]["signatures_sha256"]
        .as_str()
        .ok_or("the split report records no signatures_sha256")?;
    let path = split_dir.join("signatures.json");
    let got = sha256_hex(&files::read_bounded(
        &path,
        MAX_SIGNATURES_BYTES,
        "signatures.json",
    )?);
    if got != want {
        return Err(format!(
            "signatures.json hashes to {got}, not the split report's {want}"
        ));
    }
    Ok((PostingDoor::load(&path)?, got))
}

/// `qd-prep job-pool`. Returns a one-line summary of counts.
pub fn run(io: &Inputs<'_>) -> Result<String, String> {
    if check_held_out_path(io.out_dir).is_ok() {
        return Err(format!(
            "{} carries a held-out marker; training rows must be readable by training",
            io.out_dir.display()
        ));
    }
    // The door first: with no usable door no row is judged.
    let (door, signatures_sha) = pinned_door(io.split_dir, io.split_report_sha256)?;
    let report = pinned_report(
        &io.pairs_dir.join("report.json"),
        io.pairs_report_sha256,
        &PAIRS_FORMATS,
        "the pairs report",
    )?;
    let contract = resolve_contract(io.slot_contract, &report)?;
    let rec = &report["files"]["train.jsonl"];
    let (Some(want_sha), Some(want_rows)) = (rec["sha256"].as_str(), rec["rows"].as_u64()) else {
        return Err("the pairs report records no sha256 and rows for train.jsonl".into());
    };
    let lines_path = io.pairs_dir.join("train.jsonl");
    refuse_training_input(&lines_path, "train.jsonl")?;
    let bytes = files::read_bounded(&lines_path, MAX_PAIRS_BYTES, "train.jsonl")?;
    let got_sha = sha256_hex(&bytes);
    if got_sha != want_sha {
        return Err(format!(
            "train.jsonl hashes to {got_sha}, not the pairs report's {want_sha}"
        ));
    }
    let text = std::str::from_utf8(&bytes).map_err(|e| format!("train.jsonl: {e}"))?;
    let mut out: [PoolOut; 3] = Default::default();
    let mut lines = 0u64;
    let mut render_refused: BTreeMap<String, u64> = BTreeMap::new();
    let mut render_by_field_kind: BTreeMap<String, u64> = BTreeMap::new();
    for (i, raw) in text.lines().enumerate() {
        let line = parse_line(i + 1, raw)?;
        let render = pool_line(&line, contract, &door, &mut out)
            .map_err(|e| format!("train.jsonl line {}: {e}", i + 1))?;
        if let Some(kind) = render {
            *render_refused.entry(kind).or_default() += 1;
            for fk in render_field_kinds(&line) {
                *render_by_field_kind.entry(fk).or_default() += 1;
            }
        }
        lines += 1;
    }
    if lines == 0 {
        return Err("train.jsonl holds no line: a pool built from nothing is not a pool".into());
    }
    if lines != want_rows {
        return Err(format!(
            "train.jsonl has {lines} lines, not the pairs report's {want_rows}"
        ));
    }
    let mut stops = Vec::new();
    let render_lines: u64 = render_refused.values().sum();
    if render_lines * 100 > lines {
        stops.push(format!(
            "title/location refusals on {render_lines} of {lines} train lines (over 1%): reported, \
             not used until ruled on"
        ));
    }
    let door_refusals: u64 = out.iter().map(|p| p.door_refused).sum();
    if door_refusals > 0 {
        stops.push(format!(
            "{door_refusals} door refusals where 0 were expected: reported, not used until ruled on"
        ));
    }
    let joined = |v: &[String]| {
        let mut s = v.join("\n");
        if !s.is_empty() {
            s.push('\n');
        }
        s
    };
    let mut pools = serde_json::Map::new();
    let mut summary = Vec::new();
    files::write_new_dir(io.out_dir, |dir| {
        for ((name, source), p) in POOLS.iter().zip(&out) {
            let sub = dir.join(name);
            std::fs::create_dir(&sub).map_err(|e| format!("{}: {e}", sub.display()))?;
            let mut files_json = serde_json::Map::new();
            for (file, body) in [
                ("rows.jsonl", joined(&p.rows)),
                ("refusals.jsonl", joined(&p.refusals)),
            ] {
                let path = sub.join(file);
                files::write_synced_new(&path, body.as_bytes())?;
                set_read_only(&path)?;
                files_json.insert(
                    file.to_owned(),
                    json!({"sha256": sha256_hex(body.as_bytes()), "rows": body.lines().count()}),
                );
            }
            let slots: serde_json::Map<String, Value> = p
                .slots
                .iter()
                .map(|(slot, c)| {
                    (
                        slot.clone(),
                        json!({"admitted": c.admitted, "redaction_changed": c.redaction_changed,
                               "refused_by_kind": c.refused,
                               "refused_by_field_kind": c.refused_by_field_kind,
                               "admitted_by_teacher_pair": c.by_teacher_pair}),
                    )
                })
                .collect();
            pools.insert(
                (*name).to_owned(),
                json!({"source": source, "admitted": p.rows.len(), "refused": p.refusals.len(),
                       "door_refused": p.door_refused, "slots": slots, "files": files_json}),
            );
            summary.push(format!("{name} {}", p.rows.len()));
        }
        let report = json!({
            "format": POOL_FORMAT,
            "slot_contract": contract.contract_id,
            "fixture_version": contract.fixture_version,
            "inputs": {
                "pairs_report_sha256": io.pairs_report_sha256,
                "split_report_sha256": io.split_report_sha256,
                "train_jsonl_sha256": got_sha,
                "signatures_sha256": signatures_sha,
                "held_out_postings": door.len(),
                "train_lines": lines,
            },
            "title_location_refused_lines": render_refused,
            "title_location_refused_by_field_kind": render_by_field_kind,
            "text_mode": vani_pool::TEXT_SCREEN_MODE,
            "loss_weight": LOSS_WEIGHT,
            "pools": pools,
            "stops": stops,
            "note": "counts only: no key, text, value, option or per-class count. The agreed \
                     pool's admitted and disagree counts are train agreement \
                     (amendment_2026_11_11_j3_pool train_agreement): read only after the \
                     decidability step. The posting key is screened as an identifier \
                     (amendment_2026_11_13_j3_key_screen). The single-reader pools may train \
                     only as the pre-registration's owner questions allow.",
        });
        let rp = dir.join("report.json");
        files::write_synced_new(&rp, report.to_string().as_bytes())?;
        set_read_only(&rp)
    })?;
    Ok(format!(
        "qd-prep job-pool: {lines} train lines; rows {}; stops {} -> {}",
        summary.join(", "),
        if stops.is_empty() {
            "none".to_owned()
        } else {
            stops.join(" | ")
        },
        io.out_dir.display()
    ))
}

#[cfg(test)]
#[path = "job_pool_tests.rs"]
mod tests;
