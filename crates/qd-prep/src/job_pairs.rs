//! The job-model export (J2), in two commands, under the J1 pre-registration
//! (`campaign/job-model-preregistered.json`) and its `amendment_2026_11_11_j2_admission`.
//!
//! **`qd-prep job-split`** ([`run_split`]) places every snapshot posting before any reading is
//! looked at: it parses no `triage.*` annotation. It builds the held-out posting door from the
//! owner's dated labels (every labelled posting's labelled text, signed by this crate's door),
//! places every posting through [`job_split::admit_train`] (the frozen rules, exact repost
//! closure, the door on the first description), applies the version door
//! ([`job_split::version_door`]), and writes the door, every placement and a counts-only report
//! (closure edges by cause, component sizes, split counts before and after closure, short and
//! unsignable counts, and the amendment's two stop conditions) under a held-out path.
//!
//! **`qd-prep job-pairs`** ([`run`]) refuses unless its placements file hashes to what that
//! report records, and the report names no stop or exactly the stops the owner's ruling
//! ([`PROCEED_AMENDMENT`], [`stop_ruling`]) accepts for that report and those placements by
//! sha256. Only the closure stop can be ruled on. It then joins readings and writes one line per
//! key:
//!
//! - **Readers.** Teacher-store rows (Sonnet, Haiku) admitted at record level when their prompt
//!   hash and fixture sha (and, for `career.kb_match`, digest sha) equal J1's bindings and their
//!   `text_sha256` is a snapshot description version of their key. Ledger readings by
//!   `d1-ultra` (primary backend only), inside the hashless window, not a copy or kept event, on
//!   an event whose `triage.model` names `d1-ultra` and the window's one `ctx` value; a key whose
//!   kept-across-edit events show a `triage.basis_hash` other than the `desc_hash` its last
//!   triage read has no ledger reading. Escalate-shadow readings are never admitted (their model
//!   id is not recorded) and every one is counted. Manual-retriage rows pass the same hash
//!   admission (none does today) and never enter a held-out line.
//! - **Slot present**: `answered`, non-empty, and one of the bound fixture's options.
//! - **Row version**: one per key, the version of the current reading (last admitted record in
//!   its file's order) of the highest-tier reader with any admitted record, chosen without
//!   looking at any slot. Every reader contributes only its last reading of that version.
//! - **Pair per slot**: the two highest-tier readers whose reading of the row version has the
//!   slot present; kept only with a Claude-tier reader in it. No value is compared before the
//!   pair is fixed; the agreed flag is written after.
//!
//! **Where lines go.** `train` and `val` under `--out-dir` (which must not carry a held-out
//! marker), `test_time`, `test_employer` and `heldout_owner` under `--heldout-out-dir` (which
//! must), `career.kb_match` under `kb_match/` in each. Every file is mode 0444.
//!
//! **No value, key or text in a report.** Reports carry counts by kind, split, tier and source.
//! Only the held-out report carries the Sonnet-reference per-class counts of `test_time` and
//! `test_employer` (J1's decidability step); no report carries an agreed or disagreed count.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use serde_json::{Value, json};

use crate::code_screen::{self, CodeRefusal};
use crate::files;
use crate::heldout::check_held_out_path;
use crate::job_dedupe;
use crate::job_split::{self, JobPosting, Placement, SPLIT_UNSIGNABLE, Version};
use crate::own_repos::days_from_civil;
use crate::posting_door::PostingDoor;
use crate::redact;
use crate::sha256::sha256_hex;
use crate::vani_pool::TEXT_SCREEN_MODE;

/// Output format version for `qd-prep job-pairs` (v3 enforces split-wide redaction and screening).
pub const PAIRS_FORMAT: &str = "qd-job-pairs.v3";

/// The four `career.jd_*` slots, in the fixture's order.
pub const SLOTS: [&str; 4] = ["role_fit", "seniority", "sponsorship", "work_mode"];
/// The additive v2 seniority-free domain alignment slot.
pub const DOMAIN_FIT_SLOT: &str = "domain_fit";
/// Legal `domain_fit` options, in Vani's canonical order (`jdtriage.DomainFitOptions`).
pub const DOMAIN_FIT_OPTIONS: [&str; 4] =
    ["strong_fit", "partial_fit", "adjacent", "mismatch_domain"];
/// The v1 J1 pre-registration format (strict 4-slot `career.jd_triage`).
pub const PREREG_FORMAT_V1: &str = "lappi-job-preregistration.v1";
/// The v2 pre-registration format (4-slot + 5-slot `domain_fit` bindings).
pub const PREREG_FORMAT_V2: &str = "lappi-job-preregistration.v2";
/// Provenance label for a `career.jd_triage` row admitted under the 4-slot `jd_prompt_hash`.
pub const PROMPT_BINDING_JD_4SLOT: &str = "jd_4slot";
/// Provenance label for a `career.jd_triage` row admitted under the 5-slot
/// `jd_domain_fit_prompt_hash`.
pub const PROMPT_BINDING_JD_DOMAIN_FIT: &str = "jd_domain_fit";
/// The teacher store's task for the four slots (rows with no task are this task).
pub const JD_TASK: &str = "career.jd_triage";
/// The knowledge-base match task and its one slot.
pub const KB_TASK: &str = "career.kb_match";
pub const KB_SLOT: &str = "kb_match";
/// kb_match's options in order: Vani's `jobinsight.KBMatchOrder`. The bound kbmatch fixture
/// sha256 is the hash of the task, the slot, Vani's `kbmatch.Prompt` and these four, each
/// length-prefixed (`teacherKBMatchFixture`); recomputed to [`KB_FIXTURE_SHA256`] on
/// 2026-11-11 from Vani's source. "none" is the prompt's abstention, not an option.
pub const KB_OPTIONS: [&str; 4] = ["core", "partial", "adjacent", "unrelated"];
/// The kbmatch fixture sha256 [`KB_OPTIONS`] belongs to; a J1 file binding another is refused.
pub const KB_FIXTURE_SHA256: &str =
    "fad7c2ca8fb437aeaf96a1e432768106dd7e1cb9aba0bf7147cf2b914f40e0b3";
/// Vani's kb_match "too thin" bound (`kbMatchMinWords`, `strings.Fields`), for the
/// production-eligible flag.
pub const KB_MIN_WORDS: usize = 30;
/// First UTC day a hashless ledger reading may carry (J1 bindings.reading_admission).
pub const HASHLESS_FROM: &str = "2026-10-22";
/// Last UTC day, inclusive.
pub const HASHLESS_TO: &str = "2026-11-09";
/// The only ledger backend whose readings are admitted, and its model id.
pub const D1_BACKEND: &str = "d1-ultra";
pub const D1_MODEL: &str = "d1-ultra";
/// The door's seed: the posting door's and Vani's export default (`DoorSeed`). The freeze does
/// not name one; the report records it.
pub const DOOR_SEED: u64 = 20260919;
/// The heldout_owner count the freeze recorded ("(28 keys)").
pub const OWNER_KEYS_AT_FREEZE: usize = 28;

const MAX_SNAPSHOT_BYTES: u64 = 1 << 30;
const MAX_STORE_BYTES: u64 = 256 << 20;
const MAX_SMALL_BYTES: u64 = 16 << 20;

/// The splits a line may be written to; the last three only under a held-out marker.
const MAIN_SPLITS: [&str; 2] = ["train", "val"];
const HELD_SPLITS: [&str; 3] = job_split::HELD_OUT_SPLITS;

/// A reader's tier (J1 `labels.tier_order`): higher is preferred.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    Other = 0,
    D1 = 1,
    Haiku = 2,
    Sonnet = 3,
    Opus = 4,
}

impl Tier {
    /// The tier of a model id, by its name, never by the role it played.
    pub fn of(model: &str) -> Tier {
        let m = model.to_ascii_lowercase();
        if m.contains("claude-opus") {
            Tier::Opus
        } else if m.contains("claude-sonnet") {
            Tier::Sonnet
        } else if m.contains("claude-haiku") {
            Tier::Haiku
        } else if m == D1_MODEL || m.ends_with("/d1-ultra") {
            Tier::D1
        } else {
            Tier::Other
        }
    }

    pub fn is_claude(self) -> bool {
        matches!(self, Tier::Haiku | Tier::Sonnet | Tier::Opus)
    }

    pub fn name(self) -> &'static str {
        match self {
            Tier::Other => "other",
            Tier::D1 => "d1",
            Tier::Haiku => "haiku",
            Tier::Sonnet => "sonnet",
            Tier::Opus => "opus",
        }
    }
}

/// Where a record came from, in J1's same-model precedence order (higher wins).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Source {
    Ledger = 0,
    /// The manual-retriage store: may train, never enters a held-out line (J1).
    Retriage = 1,
    Teacher = 2,
}

impl Source {
    pub fn name(self) -> &'static str {
        match self {
            Source::Ledger => "ledger",
            Source::Retriage => "retriage_store",
            Source::Teacher => "teacher_store",
        }
    }
}

/// One admitted record: a teacher- or retriage-store row, or a ledger event with at least one
/// d1 slot present. `slots` holds only present slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub key: String,
    pub task: &'static str,
    pub model: String,
    pub source: Source,
    /// Line number in its own file: the fold order the amendment names.
    pub order: u64,
    /// The description version it read.
    pub version: String,
    pub slots: BTreeMap<String, String>,
    /// The teacher batch (store rows only).
    pub batch: Option<String>,
    /// Which prompt binding admitted this record (`PROMPT_BINDING_JD_4SLOT`,
    /// `PROMPT_BINDING_JD_DOMAIN_FIT`, or `None` for ledger / `kb_match`).
    pub prompt_binding: Option<&'static str>,
    /// The row's admitted `prompt_hash` (store rows only).
    pub prompt_hash: Option<String>,
}

/// `YYYY-MM-DDTHH:MM:SS[.fraction](Z|+HH:MM|-HH:MM)` -> UTC microseconds since the epoch.
pub fn utc_micros(ts: &str) -> Result<i128, String> {
    let bad = || format!("{ts:?} is not an RFC 3339 timestamp");
    let b = ts.as_bytes();
    if b.len() < 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
    {
        return Err(bad());
    }
    let num = |s: &str| s.parse::<i64>().map_err(|_| bad());
    let (y, mo, d) = (num(&ts[0..4])?, num(&ts[5..7])?, num(&ts[8..10])?);
    let (h, mi, s) = (num(&ts[11..13])?, num(&ts[14..16])?, num(&ts[17..19])?);
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || s > 60 {
        return Err(bad());
    }
    let mut rest = &ts[19..];
    let mut micros: i64 = 0;
    if let Some(frac) = rest.strip_prefix('.') {
        let digits = frac.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 || digits > 9 {
            return Err(bad());
        }
        let mut f = frac[..digits].to_owned();
        f.truncate(6);
        while f.len() < 6 {
            f.push('0');
        }
        micros = num(&f)?;
        rest = &frac[digits..];
    }
    let offset_secs: i64 = match rest {
        "Z" => 0,
        o if o.len() == 6 && (o.starts_with('+') || o.starts_with('-')) && &o[3..4] == ":" => {
            let v = num(&o[1..3])? * 3600 + num(&o[4..6])? * 60;
            if o.starts_with('-') { -v } else { v }
        }
        _ => return Err(bad()),
    };
    let days = days_from_civil(y, mo as u32, d as u32);
    let secs = days * 86_400 + h * 3600 + mi * 60 + s - offset_secs;
    Ok(i128::from(secs) * 1_000_000 + i128::from(micros))
}

/// The UTC calendar day of a timestamp, `YYYY-MM-DD`.
pub fn utc_day(ts: &str) -> Result<String, String> {
    let micros = utc_micros(ts)?;
    let days = i64::try_from(micros.div_euclid(86_400_000_000)).map_err(|e| e.to_string())?;
    let (y, m, d) = crate::own_repos::civil_from_days(days);
    Ok(format!("{y:04}-{m:02}-{d:02}"))
}

/// Counts by group and kind. Never a value, key or text.
#[derive(Default, Debug)]
pub struct Tally(pub BTreeMap<String, BTreeMap<String, u64>>);

impl Tally {
    pub fn add(&mut self, group: &str, kind: &str) {
        *self
            .0
            .entry(group.to_owned())
            .or_default()
            .entry(kind.to_owned())
            .or_default() += 1;
    }

    #[cfg(test)]
    fn get(&self, group: &str, kind: &str) -> u64 {
        self.0
            .get(group)
            .and_then(|g| g.get(kind))
            .copied()
            .unwrap_or(0)
    }

    fn to_json(&self) -> Value {
        json!(self.0)
    }
}

fn str_at<'a>(v: &'a Value, path: &[&str]) -> Option<&'a str> {
    let mut cur = v;
    for p in path {
        cur = cur.get(*p)?;
    }
    cur.as_str()
}

/// One description version of a key: its text and the render fields of the first snapshot
/// event that carried it. `ambiguous` when another event carrying it showed another title or
/// location (the amendment's `ambiguous_render`).
#[derive(Clone, Debug)]
pub struct VersionInfo {
    pub text: String,
    pub title: String,
    pub location: String,
    pub ambiguous: bool,
}

/// What the snapshot's postings are, without any annotation.
pub struct Postings {
    /// The split's units: each key's first description event, in first-seen file order.
    pub units: Vec<JobPosting>,
    /// key -> description sha256 -> the version.
    pub versions: HashMap<String, BTreeMap<String, VersionInfo>>,
    /// Every (key, sha) in first-appearance order.
    pub order: Vec<(String, String)>,
    pub keys_without_description: u64,
}

/// The snapshot's events, parsed one at a time (the snapshot is ~600 MB; it is never held parsed
/// whole). A line that is not JSON is an error at that line.
fn snapshot_lines(
    bytes: &[u8],
) -> Result<impl Iterator<Item = Result<(usize, Value), String>> + '_, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("snapshot is not UTF-8: {e}"))?;
    Ok(text.lines().enumerate().map(|(i, line)| {
        serde_json::from_str::<Value>(line)
            .map(|v| (i, v))
            .map_err(|e| format!("snapshot line {}: not JSON: {e}", i + 1))
    }))
}

fn event_key(ev: &Value, line: usize) -> Result<String, String> {
    ev.get("key")
        .and_then(Value::as_str)
        .filter(|k| !k.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| format!("snapshot line {}: no key", line + 1))
}

fn event_at(ev: &Value, line: usize) -> Result<&str, String> {
    ev.get("at")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("snapshot line {}: no at", line + 1))
}

/// Reads the postings of the frozen snapshot: units, versions and render fields. No annotation
/// is read. `bytes` must already be verified against the freeze.
pub fn read_postings(bytes: &[u8]) -> Result<Postings, String> {
    let mut first_order: Vec<String> = Vec::new();
    let mut units: HashMap<String, JobPosting> = HashMap::new();
    let mut seen_keys: HashSet<String> = HashSet::new();
    let mut versions: HashMap<String, BTreeMap<String, VersionInfo>> = HashMap::new();
    let mut order = Vec::new();
    for item in snapshot_lines(bytes)? {
        let (line, ev) = item?;
        let key = event_key(&ev, line)?;
        let at = event_at(&ev, line)?;
        if seen_keys.insert(key.clone()) {
            first_order.push(key.clone());
        }
        let Some(desc) = str_at(&ev, &["posting", "description"]) else {
            continue;
        };
        let sha = sha256_hex(desc.as_bytes());
        let title = str_at(&ev, &["posting", "title"]).unwrap_or("").to_owned();
        let location = str_at(&ev, &["posting", "location"])
            .unwrap_or("")
            .to_owned();
        let key_versions = versions.entry(key.clone()).or_default();
        match key_versions.get_mut(&sha) {
            Some(v) => {
                if v.title != title || v.location != location {
                    v.ambiguous = true;
                }
            }
            None => {
                order.push((key.clone(), sha.clone()));
                key_versions.insert(
                    sha.clone(),
                    VersionInfo {
                        text: desc.to_owned(),
                        title,
                        location,
                        ambiguous: false,
                    },
                );
            }
        }
        if !units.contains_key(&key) {
            let seen = str_at(&ev, &["posting", "seen_at"]).unwrap_or(at);
            units.insert(
                key.clone(),
                JobPosting {
                    key: key.clone(),
                    company: str_at(&ev, &["posting", "company"])
                        .unwrap_or("")
                        .trim()
                        .to_lowercase(),
                    first_seen: utc_day(seen)
                        .map_err(|e| format!("snapshot line {}: {e}", line + 1))?,
                    text: desc.to_owned(),
                    url: str_at(&ev, &["posting", "url"]).unwrap_or("").to_owned(),
                    description_sha256: sha,
                },
            );
        }
    }
    let mut out = Vec::with_capacity(units.len());
    let mut keys_without_description = 0;
    for key in first_order {
        match units.remove(&key) {
            Some(u) => out.push(u),
            None => keys_without_description += 1,
        }
    }
    Ok(Postings {
        units: out,
        versions,
        order,
        keys_without_description,
    })
}

/// The `name=` part of a `triage.model` string ("or=…;llm=…;lappi=off;ctx=…").
pub fn model_part<'a>(triage_model: &'a str, name: &str) -> Option<&'a str> {
    let prefix = format!("{name}=");
    triage_model
        .split(';')
        .find_map(|part| part.trim().strip_prefix(prefix.as_str()))
        .filter(|v| !v.is_empty())
}

/// The ledger's admitted d1 records, the window's one `ctx` value, and the kept-event check.
pub struct LedgerReadings {
    pub records: Vec<Record>,
    pub ctx: Option<String>,
    pub kept_events_match: u64,
    pub kept_events_mismatch: u64,
    pub keys_excluded_by_kept_check: u64,
}

#[derive(Default)]
struct LedgerKey {
    current: Option<String>,
    desc_hash: Option<String>,
    /// The folded `desc_hash` at the key's last triage event; `None` before any triage.
    bound: Option<Option<String>>,
}

/// Reads d1's readings from the frozen snapshot (amendment `ledger_admission`). `options` is the
/// bound jd fixture's options per slot. Every reading not admitted is counted in `tally`.
pub fn read_ledger(
    bytes: &[u8],
    options: &BTreeMap<String, BTreeSet<String>>,
    tally: &mut Tally,
) -> Result<LedgerReadings, String> {
    let mut keys: HashMap<String, LedgerKey> = HashMap::new();
    let mut records = Vec::new();
    let mut ctx_values: BTreeSet<String> = BTreeSet::new();
    let mut mismatched: HashSet<String> = HashSet::new();
    let (mut kept_match, mut kept_mismatch) = (0u64, 0u64);
    for item in snapshot_lines(bytes)? {
        let (line, ev) = item?;
        let key = event_key(&ev, line)?;
        let at = event_at(&ev, line)?;
        let state = keys.entry(key.clone()).or_default();
        let empty = serde_json::Map::new();
        let ann = ev
            .get("annotations")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let get = |k: &str| ann.get(k).and_then(Value::as_str).filter(|v| !v.is_empty());
        let kept = get("triage.kept_across_edit").is_some();
        if kept {
            let basis = get("triage.basis_hash");
            match &state.bound {
                Some(Some(b)) if Some(b.as_str()) == basis => kept_match += 1,
                _ => {
                    kept_mismatch += 1;
                    mismatched.insert(key.clone());
                }
            }
        }
        if let Some(desc) = str_at(&ev, &["posting", "description"]) {
            state.current = Some(sha256_hex(desc.as_bytes()));
        }
        if let Some(h) = get("desc_hash") {
            state.desc_hash = Some(h.to_owned());
        }
        let triaged = SLOTS
            .iter()
            .any(|s| get(&format!("triage.{s}.backend")).is_some());
        if !kept && triaged {
            state.bound = Some(state.desc_hash.clone());
        }
        let copied = get("triage.inherited_from").is_some();
        let triage_model = get("triage.model");
        let mut present = BTreeMap::new();
        let mut event_ctx = None;
        for slot in SLOTS {
            let p = format!("triage.{slot}");
            if let Some(shadow) = get(&format!("{p}.shadow_backend")) {
                tally.add(
                    &format!("ledger_shadow:{slot}"),
                    &format!("not_admitted:{shadow}"),
                );
            }
            let Some(backend) = get(&format!("{p}.backend")) else {
                continue;
            };
            let group = format!("ledger_primary:{slot}");
            if backend != D1_BACKEND {
                tally.add(&group, &format!("backend_not_admitted:{backend}"));
                continue;
            }
            let status = get(&format!("{p}.reading")).unwrap_or("empty");
            if status != "answered" {
                tally.add(&group, &format!("not_answered:{status}"));
                continue;
            }
            let Some(value) = get(&p).map(str::trim).filter(|v| !v.is_empty()) else {
                tally.add(&group, "empty_value");
                continue;
            };
            if !options.get(slot).is_some_and(|o| o.contains(value)) {
                tally.add(&group, "value_not_an_option");
                continue;
            }
            if copied {
                tally.add(&group, "inherited_copy");
                continue;
            }
            if kept {
                tally.add(&group, "kept_across_edit");
                continue;
            }
            let day = utc_day(at).map_err(|e| format!("snapshot line {}: {e}", line + 1))?;
            if day.as_str() < HASHLESS_FROM || day.as_str() > HASHLESS_TO {
                tally.add(&group, "outside_hashless_window");
                continue;
            }
            let or_d1 = triage_model
                .and_then(|m| model_part(m, "or"))
                .is_some_and(|o| o.ends_with(D1_MODEL));
            if !or_d1 {
                tally.add(&group, "triage_model_not_d1");
                continue;
            }
            let Some(ctx) = triage_model.and_then(|m| model_part(m, "ctx")) else {
                tally.add(&group, "ctx_absent");
                continue;
            };
            if state.current.is_none() {
                tally.add(&group, "no_description_at_event");
                continue;
            }
            event_ctx = Some(ctx.to_owned());
            present.insert(slot.to_owned(), value.to_owned());
        }
        if present.is_empty() {
            continue;
        }
        if let Some(c) = event_ctx {
            ctx_values.insert(c);
        }
        for slot in present.keys() {
            tally.add(&format!("ledger_primary:{slot}"), "present");
        }
        records.push(Record {
            key,
            task: JD_TASK,
            model: D1_MODEL.to_owned(),
            source: Source::Ledger,
            order: line as u64,
            version: state.current.clone().expect("checked above"),
            slots: present,
            batch: None,
            prompt_binding: None,
            prompt_hash: None,
        });
    }
    if ctx_values.len() > 1 {
        return Err(format!(
            "{} distinct ctx values among admitted d1 readings; the amendment admits exactly one",
            ctx_values.len()
        ));
    }
    let before = records.len();
    records.retain(|r| !mismatched.contains(&r.key));
    for _ in records.len()..before {
        tally.add("ledger_primary", "record_dropped:kept_basis_mismatch_key");
    }
    Ok(LedgerReadings {
        records,
        ctx: ctx_values.into_iter().next(),
        kept_events_match: kept_match,
        kept_events_mismatch: kept_mismatch,
        keys_excluded_by_kept_check: mismatched.len() as u64,
    })
}

/// One batch of the committed batch table.
#[derive(Clone, Debug)]
pub struct Batch {
    pub name: String,
    pub task: String,
    pub model: String,
    pub started_micros: i128,
    pub seed: Option<u64>,
    pub uniform: bool,
}

/// Reads the batch table and checks every start against its `*-started-utc.txt` beside it.
pub fn load_batches(path: &Path) -> Result<Vec<Batch>, String> {
    let bytes = files::read_bounded(path, MAX_SMALL_BYTES, "--batches")?;
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("--batches: {e}"))?;
    if v["format"].as_str() != Some("lappi-job-teacher-batches.v1") {
        return Err("--batches is not lappi-job-teacher-batches.v1".into());
    }
    let dir = path.parent().ok_or("--batches has no parent directory")?;
    let mut out = Vec::new();
    for b in v["batches"].as_array().ok_or("--batches has no batches")? {
        let name = b["name"].as_str().ok_or("a batch has no name")?.to_owned();
        let (Some(started), Some(file)) = (b["started_utc"].as_str(), b["started_file"].as_str())
        else {
            continue;
        };
        let recorded = std::fs::read_to_string(dir.join(file))
            .map_err(|e| format!("batch {name}: {file}: {e}"))?;
        if recorded.trim() != started {
            return Err(format!(
                "batch {name}: the table says {started} but {file} says {}",
                recorded.trim()
            ));
        }
        out.push(Batch {
            task: b["task"].as_str().ok_or("a batch has no task")?.to_owned(),
            model: b["model"]
                .as_str()
                .ok_or("a batch has no model")?
                .to_owned(),
            started_micros: utc_micros(started)?,
            seed: b["seed"].as_u64(),
            uniform: b["uniform_sample"]
                .as_bool()
                .ok_or("a batch has no uniform_sample")?,
            name,
        });
    }
    if out.is_empty() {
        return Err("--batches names no started batch".into());
    }
    Ok(out)
}

/// The batch a teacher reading belongs to: the latest start of its task and model at or before
/// its `at`, or `before_audit`.
pub fn batch_of(batches: &[Batch], task: &str, model: &str, at_micros: i128) -> String {
    batches
        .iter()
        .filter(|b| b.task == task && b.model == model && b.started_micros <= at_micros)
        .max_by_key(|b| b.started_micros)
        .map_or_else(|| "before_audit".to_owned(), |b| b.name.clone())
}

/// Pre-registration binding hashes, read from the pre-registration file (their one owner).
#[derive(Clone, Debug)]
pub struct Bindings {
    pub format: &'static str,
    pub jd_fixture_sha256: String,
    pub jd_prompt_hash: String,
    /// Present only for [`PREREG_FORMAT_V2`]: the 5-slot `career.jd_triage` prompt hash
    /// (with `domain_fit` active).
    pub jd_domain_fit_prompt_hash: Option<String>,
    /// Present only for [`PREREG_FORMAT_V2`]: legal `domain_fit` option values.
    pub domain_fit_options: Option<BTreeSet<String>>,
    pub kb_fixture_sha256: String,
    pub kb_prompt_hash: String,
    /// Optional compact-plus-focus `career.kb_match` prompt hash. When set in J1,
    /// `read_store` admits only compact-plus-focus rows matching this hash and
    /// never mixes them with full-digest rows.
    pub kb_focused_prompt_hash: Option<String>,
    pub kb_digest_sha256: String,
}

impl Bindings {
    pub fn is_v2(&self) -> bool {
        self.format == PREREG_FORMAT_V2
    }

    pub fn jd_slots(&self) -> Vec<&'static str> {
        if self.is_v2() {
            let mut s = SLOTS.to_vec();
            s.push(DOMAIN_FIT_SLOT);
            s
        } else {
            SLOTS.to_vec()
        }
    }

    /// The single active `career.kb_match` prompt hash admitted by this binding.
    pub fn active_kb_prompt_hash(&self) -> &str {
        self.kb_focused_prompt_hash
            .as_deref()
            .unwrap_or(&self.kb_prompt_hash)
    }
}

/// The owner's ruling on a split's stop, as the pre-registration records it: the one split
/// report and placements it covers, by sha256, and the exact stops it accepts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StopRuling {
    pub amendment: &'static str,
    pub split_report_sha256: String,
    pub placements_sha256: String,
    pub accepted_stops: Vec<String>,
}

/// The pre-registration section that records the owner's "Proceed" on the J2 closure stop.
/// Named, not discovered: a later ruling is a new section and a code change.
pub const PROCEED_AMENDMENT: &str = "amendment_2026_11_11_j2_closure_proceed";

/// [`PROCEED_AMENDMENT`] if the pre-registration has it. Present but malformed is an error, and
/// so is a ruling that is not "proceed" or that names any stop other than a closure stop: the
/// unsignable stop is never accepted.
pub fn stop_ruling(prereg: &Value) -> Result<Option<StopRuling>, String> {
    let Some(a) = prereg.get(PROCEED_AMENDMENT) else {
        return Ok(None);
    };
    let bad = |what: &str| format!("--prereg {PROCEED_AMENDMENT}: {what}");
    if a["kind"].as_str() != Some("closure_stop_ruling") || a["ruling"].as_str() != Some("proceed")
    {
        return Err(bad("is not a closure_stop_ruling of proceed"));
    }
    let hex = |k: &str| {
        a[k].as_str()
            .filter(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
            .map(str::to_owned)
            .ok_or_else(|| bad(&format!("has no 64-hex {k}")))
    };
    let accepted_stops: Vec<String> = a["accepted_stops"]
        .as_array()
        .ok_or_else(|| bad("has no accepted_stops list"))?
        .iter()
        .map(|s| s.as_str().map(str::to_owned))
        .collect::<Option<_>>()
        .ok_or_else(|| bad("accepted_stops holds a non-string"))?;
    if accepted_stops.is_empty() {
        return Err(bad("accepts no stop"));
    }
    if let Some(s) = accepted_stops
        .iter()
        .find(|s| !s.starts_with(job_split::CLOSURE_STOP_PREFIX))
    {
        return Err(bad(&format!(
            "names a stop that is not the closure stop: {s}"
        )));
    }
    Ok(Some(StopRuling {
        amendment: PROCEED_AMENDMENT,
        split_report_sha256: hex("split_report_sha256")?,
        placements_sha256: hex("placements_sha256")?,
        accepted_stops,
    }))
}

pub fn load_bindings(path: &Path) -> Result<(Bindings, String, Option<StopRuling>), String> {
    let bytes = files::read_bounded(path, MAX_SMALL_BYTES, "--prereg")?;
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("--prereg: {e}"))?;
    let format = match v["format"].as_str() {
        Some(PREREG_FORMAT_V1) => PREREG_FORMAT_V1,
        Some(PREREG_FORMAT_V2) => PREREG_FORMAT_V2,
        _ => {
            return Err(
                "--prereg is not a supported lappi-job-preregistration format (v1 or v2)".into(),
            );
        }
    };
    if v.get("amendment_2026_11_11_j2_admission").is_none() {
        return Err("--prereg has no amendment_2026_11_11_j2_admission: J2 runs under it".into());
    }
    let get = |k: &str| {
        v["bindings"][k]
            .as_str()
            .filter(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
            .map(str::to_owned)
            .ok_or_else(|| format!("--prereg has no 64-hex bindings.{k}"))
    };
    let jd_prompt_hash = get("jd_prompt_hash")?;
    let (jd_domain_fit_prompt_hash, domain_fit_options) = if format == PREREG_FORMAT_V2 {
        let df_hash = get("jd_domain_fit_prompt_hash")?;
        if df_hash == jd_prompt_hash {
            return Err(
                "--prereg v2 bindings.jd_domain_fit_prompt_hash must differ from bindings.jd_prompt_hash"
                    .into(),
            );
        }
        let arr = v["bindings"]["domain_fit_options"]
            .as_array()
            .ok_or("--prereg v2 has no bindings.domain_fit_options array")?;
        let mut opts = BTreeSet::new();
        for item in arr {
            let s = item.as_str().filter(|s| !s.is_empty()).ok_or(
                "--prereg v2 bindings.domain_fit_options holds a non-string or empty option",
            )?;
            if !opts.insert(s.to_owned()) {
                return Err(format!(
                    "--prereg v2 bindings.domain_fit_options repeats option {s}"
                ));
            }
        }
        let want: BTreeSet<String> = DOMAIN_FIT_OPTIONS.iter().map(|s| (*s).to_owned()).collect();
        if opts != want {
            return Err(format!(
                "--prereg v2 bindings.domain_fit_options names {opts:?}, not {DOMAIN_FIT_OPTIONS:?}"
            ));
        }
        (Some(df_hash), Some(opts))
    } else {
        if v["bindings"].get("jd_domain_fit_prompt_hash").is_some()
            || v["bindings"].get("domain_fit_options").is_some()
        {
            return Err(
                "--prereg v1 must not set v2 bindings (jd_domain_fit_prompt_hash / domain_fit_options)"
                    .into(),
            );
        }
        (None, None)
    };
    let kb_focused_prompt_hash = match v["bindings"].get("kbmatch_focused_prompt_hash") {
        None | Some(Value::Null) => None,
        Some(_) => Some(get("kbmatch_focused_prompt_hash")?),
    };
    let b = Bindings {
        format,
        jd_fixture_sha256: get("jd_fixture_sha256")?,
        jd_prompt_hash,
        jd_domain_fit_prompt_hash,
        domain_fit_options,
        kb_fixture_sha256: get("kbmatch_fixture_sha256")?,
        kb_prompt_hash: get("kbmatch_prompt_hash")?,
        kb_focused_prompt_hash,
        kb_digest_sha256: get("kb_digest_sha256")?,
    };
    if b.kb_focused_prompt_hash.as_deref() == Some(b.kb_prompt_hash.as_str()) {
        return Err(
            "--prereg bindings.kbmatch_focused_prompt_hash must differ from bindings.kbmatch_prompt_hash"
                .into(),
        );
    }
    if b.kb_fixture_sha256 != KB_FIXTURE_SHA256 {
        return Err(format!(
            "--prereg binds kbmatch fixture {}; this exporter's options belong to {KB_FIXTURE_SHA256}",
            b.kb_fixture_sha256
        ));
    }
    let ruling = stop_ruling(&v)?;
    Ok((b, sha256_hex(&bytes), ruling))
}

/// The bound jd fixture's options per slot. Refused unless the file hashes to the binding and
/// names exactly [`SLOTS`]. Under [`PREREG_FORMAT_V2`], appends the bound `domain_fit` options
/// without altering the 4-slot fixture contract.
pub fn load_jd_options(
    path: &Path,
    bindings: &Bindings,
) -> Result<BTreeMap<String, BTreeSet<String>>, String> {
    let want_sha256 = &bindings.jd_fixture_sha256;
    let bytes = files::read_bounded(path, MAX_SMALL_BYTES, "--jd-fixture")?;
    let got = sha256_hex(&bytes);
    if got != *want_sha256 {
        return Err(format!(
            "--jd-fixture hashes to {got}, not the bound {want_sha256}"
        ));
    }
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("--jd-fixture: {e}"))?;
    let mut out = BTreeMap::new();
    for fam in v["families"]
        .as_array()
        .ok_or("--jd-fixture has no families")?
    {
        let slot = fam["slot"]["name"]
            .as_str()
            .ok_or("a family has no slot name")?;
        let opts: BTreeSet<String> = fam["slot"]["options"]
            .as_array()
            .ok_or("a family has no options")?
            .iter()
            .map(|o| o["value"].as_str().map(str::to_owned))
            .collect::<Option<_>>()
            .ok_or("an option has no value")?;
        if opts.is_empty() || out.insert(slot.to_owned(), opts).is_some() {
            return Err(format!("--jd-fixture slot {slot} is empty or repeated"));
        }
    }
    let names: Vec<&str> = out.keys().map(String::as_str).collect();
    let mut want = SLOTS.to_vec();
    want.sort_unstable();
    if names != want {
        return Err(format!("--jd-fixture names slots {names:?}, not {SLOTS:?}"));
    }
    if let Some(df_opts) = &bindings.domain_fit_options {
        out.insert(DOMAIN_FIT_SLOT.to_owned(), df_opts.clone());
    }
    Ok(out)
}

/// Admits teacher-store (`Source::Teacher`) or manual-retriage (`Source::Retriage`) rows, at
/// record level, then marks each slot present or counts why not. File order is kept.
pub fn read_store(
    bytes: &[u8],
    source: Source,
    bindings: &Bindings,
    jd_options: &BTreeMap<String, BTreeSet<String>>,
    versions: &HashMap<String, BTreeMap<String, VersionInfo>>,
    batches: &[Batch],
    tally: &mut Tally,
) -> Result<Vec<Record>, String> {
    let name = source.name();
    let text = std::str::from_utf8(bytes).map_err(|e| format!("{name}: not UTF-8: {e}"))?;
    let kb_options: BTreeSet<String> = KB_OPTIONS.iter().map(|s| (*s).to_owned()).collect();
    let mut out: Vec<Record> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(line)
            .map_err(|e| format!("{name} line {}: not JSON: {e}", i + 1))?;
        let task = match row.get("task").and_then(Value::as_str).unwrap_or(JD_TASK) {
            JD_TASK => JD_TASK,
            KB_TASK => KB_TASK,
            other => {
                tally.add(name, &format!("task_out_of_scope:{other}"));
                continue;
            }
        };
        let group = format!("{name}:{task}");
        let field = |k: &str| row.get(k).and_then(Value::as_str).unwrap_or("");
        if source == Source::Retriage {
            match row.get("op") {
                Some(Value::String(op)) if op == "set" => {}
                Some(Value::String(op)) if op == "clear" => {
                    let key = field("key");
                    if key.is_empty() {
                        return Err(format!("{name} line {}: clear row needs key", i + 1));
                    }
                    out.retain(|r| !(r.task == task && r.key == key));
                    tally.add(&group, "clear_row");
                    continue;
                }
                Some(Value::String(other)) => {
                    tally.add(&group, &format!("unknown_op:{other}"));
                    continue;
                }
                None | Some(Value::Null) => {
                    tally.add(&group, "unknown_op:missing");
                    continue;
                }
                Some(_) => {
                    tally.add(&group, "unknown_op:non_string");
                    continue;
                }
            }
        } else if let Some(op_val) = row.get("op") {
            match op_val {
                Value::Null => {}
                Value::String(op) if op.is_empty() || op == "set" => {}
                Value::String(other) => {
                    tally.add(&group, &format!("unknown_op:{other}"));
                    continue;
                }
                _ => {
                    tally.add(&group, "unknown_op:non_string");
                    continue;
                }
            }
        }
        let (key, model, at) = (field("key"), field("model"), field("at"));
        if key.is_empty() || model.is_empty() || at.is_empty() {
            return Err(format!(
                "{name} line {}: a row needs key, model and at",
                i + 1
            ));
        }
        let at_micros = utc_micros(at).map_err(|e| format!("{name} line {}: {e}", i + 1))?;
        let row_prompt = field("prompt_hash");
        let (prompt_binding, task_slots, fixture) = if task == JD_TASK {
            if row_prompt == bindings.jd_prompt_hash.as_str() {
                (
                    Some(PROMPT_BINDING_JD_4SLOT),
                    SLOTS.to_vec(),
                    &bindings.jd_fixture_sha256,
                )
            } else if bindings.jd_domain_fit_prompt_hash.as_deref() == Some(row_prompt) {
                (
                    Some(PROMPT_BINDING_JD_DOMAIN_FIT),
                    bindings.jd_slots(),
                    &bindings.jd_fixture_sha256,
                )
            } else {
                tally.add(&group, "prompt_hash_not_bound");
                continue;
            }
        } else {
            if row_prompt != bindings.active_kb_prompt_hash() {
                tally.add(&group, "prompt_hash_not_bound");
                continue;
            }
            (None, vec![KB_SLOT], &bindings.kb_fixture_sha256)
        };
        if field("fixture_sha") != fixture.as_str() {
            tally.add(&group, "fixture_sha_not_bound");
            continue;
        }
        if task == KB_TASK && field("kb_digest_sha") != bindings.kb_digest_sha256 {
            tally.add(&group, "digest_sha_not_bound");
            continue;
        }
        let Some(key_versions) = versions.get(key) else {
            tally.add(&group, "key_not_in_snapshot");
            continue;
        };
        let version = field("text_sha256");
        if !key_versions.contains_key(version) {
            tally.add(&group, "text_not_a_snapshot_version");
            continue;
        }
        tally.add(&group, "admitted_row");
        if bindings.is_v2()
            && let Some(pb) = prompt_binding
        {
            tally.add(&group, &format!("admitted_row:{pb}"));
        }
        let slots_obj = row
            .get("slots")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{name} line {}: no slots object", i + 1))?;
        let mut present = BTreeMap::new();
        for slot in task_slots {
            let sg = format!("{group}:{slot}");
            let Some(s) = slots_obj.get(slot) else {
                tally.add(&sg, "slot_absent");
                continue;
            };
            let status = s.get("reading").and_then(Value::as_str).unwrap_or("empty");
            if status != "answered" {
                tally.add(&sg, &format!("not_answered:{status}"));
                continue;
            }
            let Some(value) = s
                .get("value")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|v| !v.is_empty())
            else {
                tally.add(&sg, "empty_value");
                continue;
            };
            let opts = if task == JD_TASK {
                jd_options.get(slot)
            } else {
                Some(&kb_options)
            };
            if !opts.is_some_and(|o| o.contains(value)) {
                tally.add(&sg, "value_not_an_option");
                continue;
            }
            tally.add(&sg, "present");
            present.insert(slot.to_owned(), value.to_owned());
        }
        out.push(Record {
            key: key.to_owned(),
            task,
            model: model.to_owned(),
            source,
            order: i as u64,
            version: version.to_owned(),
            slots: present,
            batch: Some(batch_of(batches, task, model, at_micros)),
            prompt_binding,
            prompt_hash: Some(row_prompt.to_owned()),
        });
    }
    Ok(out)
}

/// One key's label rows: every key and its labelled text's sha256 and date.
pub struct OwnerLabels {
    pub at_snapshot: HashSet<String>,
    /// Every labelled posting (any date): key and labelled text sha256.
    pub all: Vec<(String, String)>,
}

/// The owner's labels (Vani `eval/labels/labels.jsonl`): folds append-only `set` and `clear`
/// lines in file order, tracks snapshot membership at `taken_utc`, keeps the latest live
/// `text_sha256` per key, and validates the snapshot count against [`OWNER_KEYS_AT_FREEZE`].
pub fn owner_labels(bytes: &[u8], taken_utc: &str) -> Result<OwnerLabels, String> {
    owner_labels_for_freeze(bytes, taken_utc, OWNER_KEYS_AT_FREEZE)
}

/// Folds append-only owner labels (`eval/labels/labels.jsonl`) in file order against a freeze
/// manifest's `taken_utc` and expected `expected_at_freeze` key count.
///
/// - Missing or empty `op` is treated as `"set"` for backward compatibility with v1 lines.
/// - `"set"` updates the key's latest live `text_sha256` and, when `labeled_at <= taken_utc`,
///   marks the key as present in `at_snapshot`.
/// - `"clear"` removes the key from the live set and, when `labeled_at <= taken_utc`, removes it
///   from `at_snapshot`.
/// - Any other `op` value is rejected with an error.
pub fn owner_labels_for_freeze(
    bytes: &[u8],
    taken_utc: &str,
    expected_at_freeze: usize,
) -> Result<OwnerLabels, String> {
    let cutoff = utc_micros(taken_utc)?;
    let text = std::str::from_utf8(bytes).map_err(|e| format!("--labels: not UTF-8: {e}"))?;
    let mut at_snapshot = HashSet::new();
    let mut live: BTreeMap<String, String> = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: Value =
            serde_json::from_str(line).map_err(|e| format!("--labels line {}: {e}", i + 1))?;
        let op = match row.get("op") {
            None | Some(Value::Null) => "set",
            Some(Value::String(s)) if s.is_empty() || s == "set" => "set",
            Some(Value::String(s)) if s == "clear" => "clear",
            Some(other) => {
                return Err(format!("--labels line {}: unknown op {other}", i + 1));
            }
        };
        let get = |k: &str| row.get(k).and_then(Value::as_str).unwrap_or("");
        let (key, at) = (get("key"), get("labeled_at"));
        if key.is_empty() || at.is_empty() {
            return Err(format!(
                "--labels line {}: a label needs key and labeled_at",
                i + 1
            ));
        }
        let at_micros = utc_micros(at).map_err(|e| format!("--labels line {}: {e}", i + 1))?;
        if op == "clear" {
            live.remove(key);
            if at_micros <= cutoff {
                at_snapshot.remove(key);
            }
            continue;
        }
        let sha = get("text_sha256");
        if sha.is_empty() {
            return Err(format!(
                "--labels line {}: a label needs key, labeled_at and text_sha256",
                i + 1
            ));
        }
        if at_micros <= cutoff {
            at_snapshot.insert(key.to_owned());
        }
        live.insert(key.to_owned(), sha.to_owned());
    }
    if at_snapshot.len() != expected_at_freeze {
        return Err(format!(
            "{} owner-labelled keys at {taken_utc}; the freeze recorded {expected_at_freeze}",
            at_snapshot.len()
        ));
    }
    let all = live.into_iter().collect();
    Ok(OwnerLabels { at_snapshot, all })
}

/// The freeze facts the exporter checks its inputs against.
pub struct FreezeFacts {
    pub snapshot_sha256: String,
    pub snapshot_lines: u64,
    pub taken_utc: String,
    pub postings: usize,
    pub owner_keys_at_freeze: usize,
}

fn parse_keys_count(rule: &str) -> Option<usize> {
    let mut rest = rule;
    while let Some(open) = rest.find('(') {
        rest = &rest[open + 1..];
        if let Some(close) = rest.find(" keys)") {
            let num = &rest[..close];
            if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
                return num.parse().ok();
            }
        }
    }
    None
}

fn freeze_owner_keys(v: &Value) -> Result<usize, String> {
    if let Some(n) = v["splits"]["owner_keys_at_freeze"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
    {
        return Ok(n);
    }
    if let Some(n) = v["unit"]["counts_at_freeze"]["heldout_owner"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
    {
        return Ok(n);
    }
    if let Some(rules) = v["splits"]["rules_in_precedence_order"].as_array() {
        for rule in rules {
            if rule["split"].as_str() == Some("heldout_owner") {
                if let Some(n) = rule["counts_at_freeze"]["keys"]
                    .as_u64()
                    .or_else(|| rule["keys"].as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                {
                    return Ok(n);
                }
                if let Some(text) = rule["rule"].as_str()
                    && let Some(n) = parse_keys_count(text)
                {
                    return Ok(n);
                }
            }
        }
    }
    Err("--freeze does not record a heldout_owner key count".to_owned())
}

pub fn freeze_facts(path: &Path) -> Result<FreezeFacts, String> {
    let bytes = files::read_bounded(path, MAX_SMALL_BYTES, "--freeze")?;
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("--freeze: {e}"))?;
    if !matches!(
        v["format"].as_str(),
        Some("lappi-job-split-freeze.v1" | "lappi-job-split-freeze.v2")
    ) {
        return Err(format!(
            "--freeze has unsupported format {:?}",
            v["format"].as_str()
        ));
    }
    let s = &v["snapshot"];
    let owner_keys_at_freeze = freeze_owner_keys(&v)?;
    Ok(FreezeFacts {
        snapshot_sha256: s["sha256"]
            .as_str()
            .ok_or("--freeze has no snapshot.sha256")?
            .to_owned(),
        snapshot_lines: s["lines"]
            .as_u64()
            .ok_or("--freeze has no snapshot.lines")?,
        taken_utc: s["taken_utc"]
            .as_str()
            .ok_or("--freeze has no snapshot.taken_utc")?
            .to_owned(),
        postings: v["unit"]["counts_at_freeze"]["postings"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("--freeze has no unit.counts_at_freeze.postings")?,
        owner_keys_at_freeze,
    })
}

/// The snapshot's bytes and sha256, refused unless both match the freeze.
pub(crate) fn frozen_snapshot(
    path: &Path,
    facts: &FreezeFacts,
) -> Result<(Vec<u8>, String), String> {
    let bytes = files::read_bounded(path, MAX_SNAPSHOT_BYTES, "--snapshot")?;
    let sha = sha256_hex(&bytes);
    if sha != facts.snapshot_sha256 {
        return Err(format!(
            "--snapshot hashes to {sha}, not the frozen {}",
            facts.snapshot_sha256
        ));
    }
    let lines = bytes.iter().filter(|&&b| b == b'\n').count() as u64;
    if lines != facts.snapshot_lines {
        return Err(format!(
            "--snapshot has {lines} lines, not the frozen {}",
            facts.snapshot_lines
        ));
    }
    Ok((bytes, sha))
}

pub(crate) fn read_postings_checked(bytes: &[u8], facts: &FreezeFacts) -> Result<Postings, String> {
    let postings = read_postings(bytes)?;
    if postings.units.len() != facts.postings {
        return Err(format!(
            "{} postings with a description, not the frozen {}",
            postings.units.len(),
            facts.postings
        ));
    }
    Ok(postings)
}

pub fn set_read_only(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o444))
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn joined(lines: &[String]) -> String {
    let mut s = lines.join("\n");
    if !s.is_empty() {
        s.push('\n');
    }
    s
}

/// The inputs of `qd-prep job-split`.
pub struct SplitInputs<'a> {
    pub snapshot: &'a Path,
    pub freeze: &'a Path,
    pub labels: &'a Path,
    pub out_dir: &'a Path,
    pub dedupe_mode: job_split::DedupeMode,
}

/// `qd-prep job-split`. Writes `signatures.json`, `placements.jsonl` and `report.json` under
/// `out_dir` (a held-out path) and returns a one-line summary of counts. A stop condition is
/// written into the report and named in the summary; `job-pairs` then refuses.
pub fn run_split(io: &SplitInputs<'_>) -> Result<String, String> {
    check_held_out_path(io.out_dir)
        .map_err(|e| format!("--out-dir holds held-out placements and the door: {e}"))?;
    let mut summary = String::new();
    files::write_new_dir(io.out_dir, |dir| {
        let run = split_in_dir_with_mode(io.snapshot, io.freeze, io.labels, dir, io.dedupe_mode)?;
        let pl = dir.join("placements.jsonl");
        files::write_synced_new(&pl, run.placements.as_bytes())?;
        let rp = dir.join("report.json");
        files::write_synced_new(&rp, run.report.to_string().as_bytes())?;
        for p in [&dir.join("signatures.json"), &pl, &rp] {
            set_read_only(p)?;
        }
        summary = run.summary;
        Ok(())
    })?;
    Ok(summary)
}

/// What one run of the split computes (`job-split` writes it; `job-clusters` re-runs it).
pub struct SplitRun {
    /// `placements.jsonl`'s exact bytes.
    pub placements: String,
    pub report: Value,
    pub summary: String,
    /// Per posting in placement order: its key, its split, and its cluster root's input index.
    pub clusters: Vec<(String, String, usize)>,
}

/// The split, computed into `dir` using the default boilerplate-aware exact 8-gram rule (`V2_T5`).
pub fn split_in_dir(
    snapshot_path: &Path,
    freeze_path: &Path,
    labels_path: &Path,
    dir: &Path,
) -> Result<SplitRun, String> {
    split_in_dir_with_mode(
        snapshot_path,
        freeze_path,
        labels_path,
        dir,
        job_split::DedupeMode::ExactBoilerplateAware,
    )
}

/// The split, computed into `dir` (which receives `signatures.json`, the door the closure reads)
/// with an explicit [`job_split::DedupeMode`]. One code path for `job-split` and `job-clusters`.
pub fn split_in_dir_with_mode(
    snapshot_path: &Path,
    freeze_path: &Path,
    labels_path: &Path,
    dir: &Path,
    mode: job_split::DedupeMode,
) -> Result<SplitRun, String> {
    let io = SplitInputs {
        snapshot: snapshot_path,
        freeze: freeze_path,
        labels: labels_path,
        out_dir: dir,
        dedupe_mode: mode,
    };
    let facts = freeze_facts(io.freeze)?;
    let freeze_sha = sha256_hex(&files::read_bounded(
        io.freeze,
        MAX_SMALL_BYTES,
        "--freeze",
    )?);
    let (snapshot, snapshot_sha) = frozen_snapshot(io.snapshot, &facts)?;
    let postings = read_postings_checked(&snapshot, &facts)?;
    drop(snapshot);
    let labels = files::read_bounded(io.labels, MAX_SMALL_BYTES, "--labels")?;
    let owners = owner_labels_for_freeze(&labels, &facts.taken_utc, facts.owner_keys_at_freeze)?;
    let mut door_rows = Vec::with_capacity(owners.all.len());
    for (key, sha) in &owners.all {
        let text = postings
            .versions
            .get(key)
            .and_then(|v| v.get(sha))
            .ok_or_else(|| {
                "a labelled posting's text is not a snapshot version of its key: the door would \
                 miss it, so nothing is placed"
                    .to_owned()
            })?;
        door_rows.push((key.clone(), text.text.clone()));
    }
    let company_of: HashMap<&str, &str> = postings
        .units
        .iter()
        .map(|u| (u.key.as_str(), u.company.as_str()))
        .collect();
    let versions: Vec<Version> = postings
        .order
        .iter()
        .map(|(key, sha)| Version {
            key: key.clone(),
            company: company_of
                .get(key.as_str())
                .copied()
                .unwrap_or("")
                .to_owned(),
            sha256: sha.clone(),
            text: postings.versions[key][sha].text.clone(),
        })
        .collect();
    {
        let door = PostingDoor::build(DOOR_SEED, &door_rows)?;
        let sig_path = dir.join("signatures.json");
        door.write(&sig_path)?;
        let admission = job_split::admit_train_with_mode(
            io.freeze,
            &sig_path,
            &owners.at_snapshot,
            &postings.units,
            io.dedupe_mode,
        )?;
        let loaded = PostingDoor::load(&sig_path)?;
        let vdoor = job_split::version_door_with_mode(
            &loaded,
            &admission.placements,
            &versions,
            job_split::default_threads(versions.len()),
            io.dedupe_mode,
        )?;
        let refused: HashMap<&str, &str> = admission
            .door_refused
            .iter()
            .map(|(k, kind)| (k.as_str(), *kind))
            .collect();
        let admitted: HashSet<&str> = admission.train.iter().map(String::as_str).collect();
        let val_refused: HashMap<&str, &str> = admission
            .val_door_refused
            .iter()
            .map(|(k, kind)| (k.as_str(), *kind))
            .collect();
        let val_admitted: HashSet<&str> = admission.val.iter().map(String::as_str).collect();
        let mut lines = Vec::with_capacity(admission.placements.len());
        let mut exports: BTreeMap<String, u64> = BTreeMap::new();
        for p in &admission.placements {
            let export = export_of(p, &admitted, &refused, &val_admitted, &val_refused, &vdoor);
            *exports.entry(export.clone()).or_default() += 1;
            lines.push(
                json!({"posting_key": p.key, "initial": p.initial, "split": p.split,
                       "export": export})
                .to_string(),
            );
        }
        let placements = joined(&lines);
        let placements_sha = sha256_hex(placements.as_bytes());
        let mut first_door: BTreeMap<&str, u64> = BTreeMap::new();
        for (_, kind) in &admission.door_refused {
            *first_door.entry(kind).or_default() += 1;
        }
        let mut val_first_door: BTreeMap<&str, u64> = BTreeMap::new();
        for (_, kind) in &admission.val_door_refused {
            *val_first_door.entry(kind).or_default() += 1;
        }
        let first_description_door = if io.dedupe_mode == job_split::DedupeMode::LegacyV0 {
            json!({"admitted": admission.train.len(), "refused": first_door})
        } else {
            json!({
                "admitted": admission.train.len(),
                "refused": first_door,
                "val_admitted": admission.val.len(),
                "val_refused": val_first_door,
            })
        };
        let stops = admission.closure.stops();
        let report = json!({
            "format": "qd-job-split.v1",
            "inputs": {
                "snapshot_sha256": snapshot_sha,
                "freeze_sha256": freeze_sha,
                "labels_sha256": sha256_hex(&labels),
                "label_rows": owners.all.len(),
                "owner_keys_at_snapshot": owners.at_snapshot.len(),
                "door_seed": DOOR_SEED,
                "door_entries": admission.door_entries,
                "signatures_sha256": sha256_hex(&files::read_bounded(&sig_path, MAX_STORE_BYTES, "signatures")?),
            },
            "postings": postings.units.len(),
            "description_versions": versions.len(),
            "keys_without_description": postings.keys_without_description,
            "closure": admission.closure.to_json(),
            "first_description_door": first_description_door,
            "version_door": vdoor.counts,
            "export": exports,
            "placements_sha256": placements_sha,
            "stops": stops,
            "note": "counts only: no key, text, slot value or option is in this report",
        });
        if admission.cluster.len() != admission.placements.len() {
            return Err("the closure returned no cluster for some posting".into());
        }
        let clusters = admission
            .placements
            .iter()
            .zip(&admission.cluster)
            .map(|(p, &root)| (p.key.clone(), p.split.clone(), root))
            .collect();
        let summary = format!(
            "qd-prep job-split: {} postings, {} versions; export {}; stops {}",
            postings.units.len(),
            versions.len(),
            json!(exports),
            if stops.is_empty() {
                "none".to_owned()
            } else {
                stops.join(" | ")
            }
        );
        Ok(SplitRun {
            placements,
            report,
            summary,
            clusters,
        })
    }
}

/// The inputs of `qd-prep job-clusters` (`amendment_2026_11_15_j4_step_11.clusters`).
pub struct ClustersInputs<'a> {
    pub snapshot: &'a Path,
    pub freeze: &'a Path,
    pub labels: &'a Path,
    /// The frozen split's directory (`placements.jsonl`, `report.json`).
    pub split_dir: &'a Path,
    /// A new held-out directory.
    pub out_dir: &'a Path,
}

/// `qd-prep job-clusters`: re-run the frozen split's repost closure through [`split_in_dir`] and,
/// only if it reproduces the frozen `placements.jsonl` byte for byte (and its door signatures),
/// write each held-out key's cluster id: sha256 of the lexicographically smallest key in its
/// cluster. `clusters.jsonl` is mode 0400 (keys; never committed); `report.json` holds counts.
pub fn run_clusters(io: &ClustersInputs<'_>) -> Result<String, String> {
    check_held_out_path(io.out_dir)
        .map_err(|e| format!("--out-dir holds held-out cluster ids: {e}"))?;
    let frozen = files::read_bounded(
        &io.split_dir.join("placements.jsonl"),
        MAX_STORE_BYTES,
        "frozen placements",
    )?;
    let split_report: Value = serde_json::from_slice(&files::read_bounded(
        &io.split_dir.join("report.json"),
        MAX_SMALL_BYTES,
        "frozen split report",
    )?)
    .map_err(|e| format!("frozen split report: {e}"))?;
    if split_report["placements_sha256"].as_str() != Some(sha256_hex(&frozen).as_str()) {
        return Err("the frozen placements do not hash to their report's placements_sha256".into());
    }
    let mode = match split_report["closure"]["dedupe_mode"].as_str() {
        Some("v2_t5") => job_split::DedupeMode::ExactBoilerplateAware,
        _ => job_split::DedupeMode::LegacyV0,
    };
    let mut summary = String::new();
    files::write_new_dir(io.out_dir, |dir| {
        let run = split_in_dir_with_mode(io.snapshot, io.freeze, io.labels, dir, mode)?;
        if run.placements.as_bytes() != frozen.as_slice() {
            return Err(
                "the re-run does not reproduce placements.jsonl byte for byte: no cluster id is \
                 used and every bootstrap term is not_run"
                    .into(),
            );
        }
        let sig = sha256_hex(&files::read_bounded(
            &dir.join("signatures.json"),
            MAX_STORE_BYTES,
            "signatures",
        )?);
        if split_report["inputs"]["signatures_sha256"].as_str() != Some(sig.as_str()) {
            return Err("the re-run's door signatures differ from the frozen split's".into());
        }
        let mut smallest: HashMap<usize, &str> = HashMap::new();
        for (key, _, root) in &run.clusters {
            let e = smallest.entry(*root).or_insert(key.as_str());
            if key.as_str() < *e {
                *e = key.as_str();
            }
        }
        let mut lines = Vec::new();
        let mut held_roots: HashMap<usize, u64> = HashMap::new();
        let mut by_split: BTreeMap<String, u64> = BTreeMap::new();
        let mut split_roots: BTreeMap<String, HashMap<usize, u64>> = BTreeMap::new();
        for (key, split, root) in &run.clusters {
            if split == "train" {
                continue;
            }
            let id = sha256_hex(smallest[root].as_bytes());
            lines.push(json!({"posting_key": key, "split": split, "cluster_id": id}).to_string());
            *held_roots.entry(*root).or_default() += 1;
            *by_split.entry(split.clone()).or_default() += 1;
            *split_roots
                .entry(split.clone())
                .or_default()
                .entry(*root)
                .or_default() += 1;
        }
        let per_split: BTreeMap<&String, Value> = split_roots
            .iter()
            .map(|(s, roots)| {
                (
                    s,
                    json!({"keys": by_split[s], "clusters": roots.len(),
                           "largest_cluster": roots.values().copied().max().unwrap_or(0)}),
                )
            })
            .collect();
        let body = joined(&lines);
        let cl = dir.join("clusters.jsonl");
        files::write_synced_new(&cl, body.as_bytes())?;
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&cl, std::fs::Permissions::from_mode(0o400))
                .map_err(|e| format!("{}: {e}", cl.display()))?;
        }
        let report = json!({
            "format": "qd-job-clusters.v1",
            "reproduced": {"placements_sha256": sha256_hex(run.placements.as_bytes()),
                           "signatures_sha256": sig},
            "keys": lines.len(), "keys_by_split": by_split, "by_split": per_split,
            "clusters": held_roots.len(),
            "largest_cluster": held_roots.values().copied().max().unwrap_or(0),
            "clusters_jsonl_sha256": sha256_hex(body.as_bytes()),
            "note": "counts only; clusters.jsonl (mode 0400) holds keys and stays on the Mac",
        });
        let rp = dir.join("report.json");
        files::write_synced_new(&rp, report.to_string().as_bytes())?;
        set_read_only(&rp)?;
        set_read_only(&dir.join("signatures.json"))?;
        summary = format!(
            "qd-prep job-clusters: reproduced the frozen placements; {} held-out keys in {} clusters",
            lines.len(),
            held_roots.len()
        );
        Ok(())
    })?;
    Ok(summary)
}

fn export_of(
    p: &Placement,
    admitted: &HashSet<&str>,
    refused: &HashMap<&str, &str>,
    val_admitted: &HashSet<&str>,
    val_refused: &HashMap<&str, &str>,
    vdoor: &job_split::VersionDoor,
) -> String {
    match p.split.as_str() {
        "train" => {
            if let Some(kind) = refused.get(p.key.as_str()) {
                format!("excluded:door_{kind}")
            } else if !admitted.contains(p.key.as_str()) {
                "excluded:door_unknown".to_owned()
            } else if vdoor.train.contains(&p.key) {
                "train".to_owned()
            } else {
                "excluded:version_door".to_owned()
            }
        }
        "val" => {
            if let Some(kind) = val_refused.get(p.key.as_str()) {
                format!("excluded:door_{kind}")
            } else if !val_admitted.contains(p.key.as_str()) {
                "excluded:door_unknown".to_owned()
            } else if vdoor.val.contains(&p.key) {
                "val".to_owned()
            } else {
                "excluded:version_door".to_owned()
            }
        }
        s if s == SPLIT_UNSIGNABLE => "excluded:unsignable".to_owned(),
        s => s.to_owned(),
    }
}

/// A key's export split and its initial-rule stratum facts, read back from `job-split`.
struct SplitDir {
    export: HashMap<String, String>,
    report_sha256: String,
    placements_sha256: String,
    /// The ruling that accepted the report's stops, when it named any.
    accepted: Option<StopRuling>,
}

/// `placements.jsonl` beside a split report: it must hash to the report's `placements_sha256`.
/// Returns each key's `export` (the split its pairs lines carry) and that sha256. Errors name a
/// line number, never a key.
pub fn placements_export(
    dir: &Path,
    report: &Value,
) -> Result<(HashMap<String, String>, String), String> {
    let placements =
        files::read_bounded(&dir.join("placements.jsonl"), MAX_STORE_BYTES, "placements")?;
    let placements_sha = sha256_hex(&placements);
    if report["placements_sha256"].as_str() != Some(placements_sha.as_str()) {
        return Err("placements.jsonl does not hash to what the split report records".into());
    }
    let text = std::str::from_utf8(&placements).map_err(|e| format!("placements: {e}"))?;
    let mut export = HashMap::new();
    for (i, line) in text.lines().enumerate() {
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("placements line {}: {e}", i + 1))?;
        let (Some(k), Some(e)) = (v["posting_key"].as_str(), v["export"].as_str()) else {
            return Err(format!(
                "placements line {}: no posting_key or export",
                i + 1
            ));
        };
        if export.insert(k.to_owned(), e.to_owned()).is_some() {
            return Err(format!("placements line {}: a key placed twice", i + 1));
        }
    }
    Ok((export, placements_sha))
}

fn read_split_dir(
    dir: &Path,
    snapshot_sha: &str,
    ruling: Option<&StopRuling>,
) -> Result<SplitDir, String> {
    check_held_out_path(dir).map_err(|e| format!("--split-dir: {e}"))?;
    let report_bytes =
        files::read_bounded(&dir.join("report.json"), MAX_SMALL_BYTES, "split report")?;
    let report_sha256 = sha256_hex(&report_bytes);
    let report: Value =
        serde_json::from_slice(&report_bytes).map_err(|e| format!("split report: {e}"))?;
    if report["format"].as_str() != Some("qd-job-split.v1") {
        return Err("--split-dir/report.json is not qd-job-split.v1".into());
    }
    let stops: Vec<String> = report["stops"]
        .as_array()
        .ok_or("the split report has no stops list")?
        .iter()
        .map(|s| s.as_str().map(str::to_owned))
        .collect::<Option<_>>()
        .ok_or("the split report's stops list holds a non-string")?;
    let accepted = if stops.is_empty() {
        None
    } else {
        let refuse = |why: &str| {
            format!(
                "the split report names a stop condition and {why}; nothing is joined: {}",
                json!(stops)
            )
        };
        let r = ruling.ok_or_else(|| refuse("no owner ruling accepts it"))?;
        if r.split_report_sha256 != report_sha256 {
            return Err(refuse(&format!(
                "{} rules on split report {}, not this one ({report_sha256})",
                r.amendment, r.split_report_sha256
            )));
        }
        if r.accepted_stops != stops {
            return Err(refuse(&format!(
                "{} accepts a different stop list",
                r.amendment
            )));
        }
        Some(r.clone())
    };
    if report["inputs"]["snapshot_sha256"].as_str() != Some(snapshot_sha) {
        return Err("the split was computed from another snapshot".into());
    }
    let (export, placements_sha) = placements_export(dir, &report)?;
    if let Some(r) = &accepted
        && r.placements_sha256 != placements_sha
    {
        return Err(format!(
            "{} rules on placements {}, not these ({placements_sha})",
            r.amendment, r.placements_sha256
        ));
    }
    Ok(SplitDir {
        export,
        report_sha256,
        placements_sha256: placements_sha,
        accepted,
    })
}

/// One reader of one key: a model, its precedence source, and its records in file order.
#[derive(Clone, Debug)]
pub struct Reader {
    pub model: String,
    pub tier: Tier,
    pub source: Source,
    pub records: Vec<Record>,
}

/// Groups a key's records into readers: one per model id (compared ASCII-case-insensitively),
/// keeping only the records of that model's highest-precedence source (J1).
pub fn readers_of(records: &[Record]) -> Vec<Reader> {
    let mut by_model: BTreeMap<String, Vec<&Record>> = BTreeMap::new();
    for r in records {
        by_model
            .entry(r.model.to_ascii_lowercase())
            .or_default()
            .push(r);
    }
    let mut out = Vec::new();
    for rs in by_model.into_values() {
        let top = rs.iter().map(|r| r.source).max().expect("non-empty");
        let mut kept: Vec<Record> = rs
            .into_iter()
            .filter(|r| r.source == top)
            .cloned()
            .collect();
        kept.sort_by_key(|r| r.order);
        out.push(Reader {
            model: kept[0].model.clone(),
            tier: Tier::of(&kept[0].model),
            source: top,
            records: kept,
        });
    }
    out
}

/// The amendment's row version: the version of the current (last in file order) record of the
/// highest-tier reader. No slot is looked at.
pub fn row_version(readers: &[Reader]) -> Option<String> {
    readers
        .iter()
        .max_by(|a, b| (a.tier, a.source, &b.model).cmp(&(b.tier, b.source, &a.model)))
        .and_then(|r| r.records.last())
        .map(|r| r.version.clone())
}

/// One reader's reading of the row version: for a store reader its last record of that
/// version; for the ledger reader, per slot, its last record of that version with the slot.
#[derive(Clone, Debug)]
pub struct LineReader {
    pub model: String,
    pub tier: Tier,
    pub source: Source,
    pub slots: BTreeMap<String, String>,
    /// File line of the record each slot came from.
    pub lines: BTreeMap<String, u64>,
    pub batch: Option<String>,
    pub prompt_binding: Option<&'static str>,
    pub prompt_hash: Option<String>,
}

pub fn reading_of(reader: &Reader, version: &str) -> Option<LineReader> {
    let of_version: Vec<&Record> = reader
        .records
        .iter()
        .filter(|r| r.version == version)
        .collect();
    let last = *of_version.last()?;
    let mut slots = BTreeMap::new();
    let mut lines = BTreeMap::new();
    if reader.source == Source::Ledger {
        for r in &of_version {
            for (slot, value) in &r.slots {
                slots.insert(slot.clone(), value.clone());
                lines.insert(slot.clone(), r.order);
            }
        }
    } else {
        for slot in last.slots.keys() {
            lines.insert(slot.clone(), last.order);
        }
        slots = last.slots.clone();
    }
    Some(LineReader {
        model: reader.model.clone(),
        tier: reader.tier,
        source: reader.source,
        slots,
        lines,
        batch: last.batch.clone(),
        prompt_binding: last.prompt_binding,
        prompt_hash: last.prompt_hash.clone(),
    })
}

/// The pair for one slot, or why there is none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PairOutcome {
    Pair { first: usize, second: usize },
    NoReader,
    SingleReader,
    NoClaudeTier,
}

/// The two highest-tier readers with the slot present (by tier, then source, then model id).
/// No value is compared.
/// Sonnet's current jd role_fit per (key, version), for the kb_match production-eligible flag.
/// The current reading is Sonnet's last admitted jd teacher row of that version in file order,
/// taken whole: when that row did not answer role_fit, the value is `None` (unknown), even if an
/// earlier row of the version answered it.
pub fn sonnet_role_fit(records: &[Record]) -> HashMap<(&str, &str), Option<&str>> {
    let mut last: HashMap<(&str, &str), (u64, Option<&str>)> = HashMap::new();
    for r in records {
        if r.task != JD_TASK || r.source != Source::Teacher || Tier::of(&r.model) != Tier::Sonnet {
            continue;
        }
        let value = r.slots.get("role_fit").map(String::as_str);
        let slot = last
            .entry((r.key.as_str(), r.version.as_str()))
            .or_insert((r.order, value));
        if r.order >= slot.0 {
            *slot = (r.order, value);
        }
    }
    last.into_iter().map(|(k, (_, v))| (k, v)).collect()
}

/// The kb_match production-eligible flag: Sonnet's current role_fit is not a `mismatch_` value
/// and the description has at least `KB_MIN_WORDS` whitespace-separated words. `None` (unknown)
/// when there is no current role_fit.
pub fn production_eligible(role_fit: Option<&str>, text: &str) -> Option<bool> {
    role_fit.map(|v| !v.starts_with("mismatch_") && text.split_whitespace().count() >= KB_MIN_WORDS)
}

pub fn pair_for(readers: &[LineReader], slot: &str) -> PairOutcome {
    let mut with: Vec<usize> = (0..readers.len())
        .filter(|&i| readers[i].slots.contains_key(slot))
        .collect();
    with.sort_by(|&a, &b| {
        let (x, y) = (&readers[a], &readers[b]);
        (y.tier, y.source, &x.model).cmp(&(x.tier, x.source, &y.model))
    });
    match with.as_slice() {
        [] => PairOutcome::NoReader,
        [_] => PairOutcome::SingleReader,
        [a, b, ..] => {
            if readers[*a].tier.is_claude() || readers[*b].tier.is_claude() {
                PairOutcome::Pair {
                    first: *a,
                    second: *b,
                }
            } else {
                PairOutcome::NoClaudeTier
            }
        }
    }
}

/// The inputs of `qd-prep job-pairs`.
pub struct Inputs<'a> {
    pub snapshot: &'a Path,
    pub freeze: &'a Path,
    pub prereg: &'a Path,
    pub jd_fixture: &'a Path,
    pub teacher_store: &'a Path,
    pub retriage_store: &'a Path,
    pub split_dir: &'a Path,
    pub batches: &'a Path,
    pub b1_keys: &'a Path,
    pub out_dir: &'a Path,
    pub heldout_out_dir: &'a Path,
}

/// Counts per task and split, for the report.
#[derive(Default)]
struct Counts(BTreeMap<String, BTreeMap<String, BTreeMap<String, u64>>>);

impl Counts {
    fn add(&mut self, task: &str, split: &str, kind: String) {
        *self
            .0
            .entry(task.to_owned())
            .or_default()
            .entry(split.to_owned())
            .or_default()
            .entry(kind)
            .or_default() += 1;
    }

    fn only(&self, splits: &[&str]) -> Value {
        let mut out = serde_json::Map::new();
        for (task, by_split) in &self.0 {
            let kept: BTreeMap<&String, &BTreeMap<String, u64>> = by_split
                .iter()
                .filter(|(s, _)| splits.contains(&s.as_str()))
                .collect();
            out.insert(task.clone(), json!(kept));
        }
        Value::Object(out)
    }
}

/// Counts-only redaction and PII/secret refusal summaries per task and split.
#[derive(Default)]
struct SplitRedaction {
    redaction_changed: u64,
    spans_removed: BTreeMap<&'static str, u64>,
    refused_lines: u64,
    refused_by_field_kind: BTreeMap<String, u64>,
}

impl SplitRedaction {
    fn to_json(&self) -> Value {
        json!({
            "redaction_changed": self.redaction_changed,
            "spans_removed": self.spans_removed,
            "refused_lines": self.refused_lines,
            "refused_by_field_kind": self.refused_by_field_kind,
        })
    }
}

#[derive(Default)]
struct RedactionCounts(BTreeMap<String, BTreeMap<String, SplitRedaction>>);

impl RedactionCounts {
    fn record_redacted(&mut self, task: &str, split: &str, r: &redact::Redacted) {
        let entry = self
            .0
            .entry(task.to_owned())
            .or_default()
            .entry(split.to_owned())
            .or_default();
        let spans = [
            ("emails", r.emails),
            ("phones", r.phones),
            ("names", r.names),
            ("urls", r.urls),
        ];
        if spans.iter().any(|(_, n)| *n > 0) {
            entry.redaction_changed += 1;
        }
        for (k, n) in spans {
            if n > 0 {
                *entry.spans_removed.entry(k).or_default() += n as u64;
            }
        }
    }

    fn record_refusal(&mut self, task: &str, split: &str, field_kinds: &[String]) {
        let entry = self
            .0
            .entry(task.to_owned())
            .or_default()
            .entry(split.to_owned())
            .or_default();
        entry.refused_lines += 1;
        for fk in field_kinds {
            *entry.refused_by_field_kind.entry(fk.clone()).or_default() += 1;
        }
    }

    fn only(&self, splits: &[&str]) -> Value {
        let mut out = serde_json::Map::new();
        for (task, by_split) in &self.0 {
            let kept: BTreeMap<&String, Value> = by_split
                .iter()
                .filter(|(s, _)| splits.contains(&s.as_str()))
                .map(|(s, c)| (s, c.to_json()))
                .collect();
            out.insert(task.clone(), json!(kept));
        }
        Value::Object(out)
    }
}

fn screen_export_field(
    field: &str,
    value: &str,
    residual_kinds: Vec<&'static str>,
    refusals: &mut Vec<String>,
) {
    for k in &residual_kinds {
        refusals.push(format!("{field}:{k}"));
    }
    if let Some(code_refusal) = code_screen::screen_code(value) {
        match code_refusal {
            CodeRefusal::SecretLike(_) => refusals.push(format!("{field}:secret")),
            CodeRefusal::PiiEmail => {
                if !residual_kinds.contains(&"email") {
                    refusals.push(format!("{field}:pii_email"));
                }
            }
            CodeRefusal::PiiPhone => {
                if !residual_kinds.contains(&"phone") {
                    refusals.push(format!("{field}:pii_phone"));
                }
            }
        }
    }
}

/// Redact `description` and fail-closed screen `description`, `title`, `location`, and
/// `posting_key` for residual PII or credential-shaped strings before writing any split line.
fn screen_export_row(
    key: &str,
    title: &str,
    location: &str,
    description: &str,
) -> Result<redact::Redacted, Vec<String>> {
    let redacted = redact::redact(description);
    let mut refusals = Vec::new();
    screen_export_field(
        "description",
        &redacted.text,
        redact::residual(&redacted.text),
        &mut refusals,
    );
    screen_export_field("title", title, redact::residual(title), &mut refusals);
    screen_export_field(
        "location",
        location,
        redact::residual(location),
        &mut refusals,
    );
    screen_export_field(
        "posting_key",
        key,
        redact::residual_identifier(key),
        &mut refusals,
    );
    if refusals.is_empty() {
        Ok(redacted)
    } else {
        Err(refusals)
    }
}

fn stratum(split: &str, company: &str, known: &HashSet<String>) -> &'static str {
    let key = job_dedupe::normalize_employer(company);
    match split {
        "test_time" if !key.is_empty() && known.contains(&key) => "known_employer",
        "test_time" => "new_employer",
        _ => "",
    }
}

/// `qd-prep job-pairs`. Returns a one-line summary of counts.
pub fn run(io: &Inputs<'_>) -> Result<String, String> {
    check_held_out_path(io.heldout_out_dir)?;
    if check_held_out_path(io.out_dir).is_ok() {
        return Err(format!(
            "{} carries a held-out marker; train and val lines must be readable by training",
            io.out_dir.display()
        ));
    }
    let facts = freeze_facts(io.freeze)?;
    let freeze = job_split::load_freeze(io.freeze)?;
    let (snapshot, snapshot_sha) = frozen_snapshot(io.snapshot, &facts)?;
    let (bindings, prereg_sha, ruling) = load_bindings(io.prereg)?;
    let split = read_split_dir(io.split_dir, &snapshot_sha, ruling.as_ref())?;
    let jd_options = load_jd_options(io.jd_fixture, &bindings)?;
    let batches = load_batches(io.batches)?;
    let batch_bytes = files::read_bounded(io.batches, MAX_SMALL_BYTES, "--batches")?;
    let b1_bytes = files::read_bounded(io.b1_keys, MAX_SMALL_BYTES, "--b1-keys")?;
    let b1: HashSet<String> = std::str::from_utf8(&b1_bytes)
        .map_err(|e| format!("--b1-keys: {e}"))?
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect();
    let postings = read_postings_checked(&snapshot, &facts)?;
    let mut tally = Tally::default();
    let ledger = read_ledger(&snapshot, &jd_options, &mut tally)?;
    drop(snapshot);
    let teacher = files::read_bounded(io.teacher_store, MAX_STORE_BYTES, "--teacher-store")?;
    let retriage = files::read_bounded(io.retriage_store, MAX_STORE_BYTES, "--retriage-store")?;
    let mut records = read_store(
        &teacher,
        Source::Teacher,
        &bindings,
        &jd_options,
        &postings.versions,
        &batches,
        &mut tally,
    )?;
    records.extend(read_store(
        &retriage,
        Source::Retriage,
        &bindings,
        &jd_options,
        &postings.versions,
        &batches,
        &mut tally,
    )?);
    records.extend(ledger.records.iter().cloned());

    let batch_info: HashMap<&str, &Batch> = batches.iter().map(|b| (b.name.as_str(), b)).collect();
    let company: HashMap<&str, &str> = postings
        .units
        .iter()
        .map(|p| (p.key.as_str(), p.company.as_str()))
        .collect();
    let known: HashSet<String> = postings
        .units
        .iter()
        .filter(|p| p.first_seen.as_str() < freeze.time_cutoff.as_str())
        .map(|p| job_dedupe::normalize_employer(&p.company))
        .filter(|c| !c.is_empty())
        .collect();
    let mut by_key: BTreeMap<(&'static str, &str), Vec<Record>> = BTreeMap::new();
    for r in &records {
        by_key
            .entry((r.task, r.key.as_str()))
            .or_default()
            .push(r.clone());
    }
    let sonnet_role_fit = sonnet_role_fit(&records);

    let mut counts = Counts::default();
    let mut redaction_counts = RedactionCounts::default();
    let mut reference: BTreeMap<String, u64> = BTreeMap::new();
    let mut lines: BTreeMap<(&'static str, String), Vec<String>> = BTreeMap::new();
    for ((task, key), recs) in &by_key {
        let task: &'static str = task;
        let export = split.export.get(*key).map_or("not_placed", String::as_str);
        if !MAIN_SPLITS.contains(&export) && !HELD_SPLITS.contains(&export) {
            counts.add(task, "excluded", export.to_owned());
            continue;
        }
        let held = HELD_SPLITS.contains(&export);
        let mut readers = readers_of(recs);
        if held {
            let before = readers.len();
            readers.retain(|r| r.source != Source::Retriage);
            for _ in readers.len()..before {
                counts.add(task, export, "retriage_reader_dropped_held_out".into());
            }
        }
        let Some(version) = row_version(&readers) else {
            counts.add(task, export, "no_reader".into());
            continue;
        };
        let info = &postings.versions[*key][&version];
        if info.ambiguous {
            counts.add(task, export, "excluded:ambiguous_render".into());
            continue;
        }
        let redacted = match screen_export_row(key, &info.title, &info.location, &info.text) {
            Ok(r) => {
                redaction_counts.record_redacted(task, export, &r);
                r
            }
            Err(field_kinds) => {
                redaction_counts.record_refusal(task, export, &field_kinds);
                counts.add(task, export, "excluded:pii_or_secret".into());
                for fk in &field_kinds {
                    counts.add(task, export, format!("refused:{fk}"));
                }
                continue;
            }
        };
        let mut line_readers = Vec::new();
        for reader in &readers {
            match reading_of(reader, &version) {
                Some(lr) => line_readers.push(lr),
                None => counts.add(
                    task,
                    export,
                    format!("text_version_mismatch:{}", reader.tier.name()),
                ),
            }
        }
        counts.add(task, export, "lines".into());
        for lr in &line_readers {
            counts.add(
                task,
                export,
                format!("reader:{}:{}", lr.tier.name(), lr.source.name()),
            );
        }
        let task_slots: Vec<&str> = if task == JD_TASK {
            bindings.jd_slots()
        } else {
            vec![KB_SLOT]
        };
        let mut pairs = serde_json::Map::new();
        let mut no_pair = serde_json::Map::new();
        for slot in &task_slots {
            match pair_for(&line_readers, slot) {
                PairOutcome::Pair { first, second } => {
                    let (a, b) = (&line_readers[first], &line_readers[second]);
                    counts.add(
                        task,
                        export,
                        format!("pair:{slot}:{}+{}", a.tier.name(), b.tier.name()),
                    );
                    pairs.insert(
                        (*slot).to_owned(),
                        json!({"models": [a.model, b.model],
                               "tiers": [a.tier.name(), b.tier.name()],
                               "agreed": a.slots[*slot] == b.slots[*slot]}),
                    );
                }
                other => {
                    let why = match other {
                        PairOutcome::NoReader => "no_reader",
                        PairOutcome::SingleReader => "single_reader",
                        _ => "no_claude_tier",
                    };
                    counts.add(task, export, format!("no_pair:{slot}:{why}"));
                    no_pair.insert((*slot).to_owned(), json!(why));
                }
            }
        }
        let uniform = line_readers.iter().any(|lr| {
            lr.tier == Tier::Sonnet
                && lr.source == Source::Teacher
                && lr
                    .batch
                    .as_deref()
                    .and_then(|b| batch_info.get(b))
                    .is_some_and(|b| b.uniform)
        });
        let in_b1 = b1.contains(*key);
        // J1's reference: Sonnet on held-out uniform-sample keys (jd); Sonnet on B1's keys (kb).
        let reference_key = if task == JD_TASK { uniform } else { in_b1 };
        if matches!(export, "test_time" | "test_employer")
            && reference_key
            && let Some(s) = line_readers
                .iter()
                .find(|lr| lr.tier == Tier::Sonnet && lr.source == Source::Teacher)
        {
            for (slot, value) in &s.slots {
                *reference
                    .entry(format!("{task}:{export}:{slot}:{value}"))
                    .or_default() += 1;
            }
        }
        let readers_json: Vec<Value> = line_readers
            .iter()
            .map(|lr| {
                let b = lr.batch.as_deref().and_then(|b| batch_info.get(b));
                let mut obj = json!({"model": lr.model, "tier": lr.tier.name(), "source": lr.source.name(),
                       "batch": lr.batch, "seed": b.and_then(|b| b.seed),
                       "uniform_batch": b.is_some_and(|b| b.uniform),
                       "slots": lr.slots, "lines": lr.lines});
                if bindings.is_v2() {
                    obj["prompt_binding"] = json!(lr.prompt_binding);
                    obj["prompt_hash"] = json!(lr.prompt_hash);
                }
                obj
            })
            .collect();
        let mut line = json!({
            "posting_key": key, "task": task, "split": export,
            "stratum": stratum(export, company.get(*key).copied().unwrap_or(""), &known),
            "row_version_sha256": version, "title": info.title, "location": info.location,
            "description": redacted.text, "readers": readers_json, "pairs": pairs,
            "no_pair": no_pair, "uniform_sample": uniform, "in_b1": in_b1,
        });
        if task == KB_TASK {
            let role_fit = sonnet_role_fit
                .get(&(*key, version.as_str()))
                .copied()
                .flatten();
            let eligible = production_eligible(role_fit, &redacted.text);
            counts.add(
                task,
                export,
                format!(
                    "production_eligible:{}",
                    eligible.map_or("unknown", |e| if e { "yes" } else { "no" })
                ),
            );
            line["production_eligible"] = json!(eligible);
        }
        lines
            .entry((task, export.to_owned()))
            .or_default()
            .push(line.to_string());
    }

    let mut inputs = json!({
        "snapshot_sha256": snapshot_sha,
        "prereg_sha256": prereg_sha,
        "jd_fixture_sha256": bindings.jd_fixture_sha256,
        "teacher_store_sha256": sha256_hex(&teacher),
        "retriage_store_sha256": sha256_hex(&retriage),
        "batches_sha256": sha256_hex(&batch_bytes),
        "b1_keys_sha256": sha256_hex(&b1_bytes),
        "b1_keys": b1.len(),
        "split_report_sha256": split.report_sha256,
        "placements_sha256": split.placements_sha256,
        "split_stops_accepted": split.accepted.as_ref().map(|r| json!({
            "amendment": r.amendment, "stops": r.accepted_stops,
        })),
        "hashless_window": [HASHLESS_FROM, HASHLESS_TO],
        "d1_ctx": ledger.ctx,
    });
    if bindings.is_v2() {
        inputs["prereg_format"] = json!(bindings.format);
        inputs["jd_domain_fit_prompt_hash"] = json!(bindings.jd_domain_fit_prompt_hash);
    }
    let ledger_json = json!({
        "kept_events_match": ledger.kept_events_match,
        "kept_events_mismatch": ledger.kept_events_mismatch,
        "keys_excluded_by_kept_check": ledger.keys_excluded_by_kept_check,
        "d1_records_admitted": ledger.records.len(),
    });
    let write_side = |dir: &Path, splits: &[&str], extra: Option<&Value>| -> Result<(), String> {
        std::fs::create_dir(dir.join("kb_match")).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut manifest = serde_json::Map::new();
        for task in [JD_TASK, KB_TASK] {
            for s in splits {
                let rel = if task == JD_TASK {
                    format!("{s}.jsonl")
                } else {
                    format!("kb_match/{s}.jsonl")
                };
                let body = joined(
                    lines
                        .get(&(task, (*s).to_owned()))
                        .map_or(&[][..], Vec::as_slice),
                );
                let path = dir.join(&rel);
                files::write_synced_new(&path, body.as_bytes())?;
                set_read_only(&path)?;
                manifest.insert(
                    rel,
                    json!({"sha256": sha256_hex(body.as_bytes()), "rows": body.lines().count()}),
                );
            }
        }
        let mut report = json!({
            "format": PAIRS_FORMAT,
            "text_mode": TEXT_SCREEN_MODE,
            "inputs": inputs,
            "ledger": ledger_json,
            "readings_by_source_and_kind": tally.to_json(),
            "lines_and_exclusions": counts.only(&[splits, &["excluded"][..]].concat()),
            "redaction": redaction_counts.only(splits),
            "files": manifest,
            "note": "counts only: no key, text, slot value or option outside the held-out \
                     reference counts; no agreed or disagreed count",
        });
        if let Some(x) = extra {
            report["sonnet_reference_class_counts"] = x.clone();
        }
        let rp = dir.join("report.json");
        files::write_synced_new(&rp, report.to_string().as_bytes())?;
        set_read_only(&rp)
    };
    let reference_json = json!(reference);
    files::write_new_dir(io.heldout_out_dir, |dir| {
        write_side(dir, &HELD_SPLITS, Some(&reference_json))
    })?;
    if let Err(e) = files::write_new_dir(io.out_dir, |dir| write_side(dir, &MAIN_SPLITS, None)) {
        return Err(match std::fs::remove_dir_all(io.heldout_out_dir) {
            Ok(()) => e,
            Err(r) => format!("{e}; and {} was left: {r}", io.heldout_out_dir.display()),
        });
    }
    let n = |task: &'static str, s: &str| lines.get(&(task, s.to_owned())).map_or(0, Vec::len);
    let side = |task: &'static str| {
        MAIN_SPLITS
            .iter()
            .chain(HELD_SPLITS.iter())
            .map(|s| format!("{s} {}", n(task, s)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    Ok(format!(
        "qd-prep job-pairs: jd lines {}; kb_match lines {} -> {} and {}",
        side(JD_TASK),
        side(KB_TASK),
        io.out_dir.display(),
        io.heldout_out_dir.display()
    ))
}

#[cfg(test)]
#[path = "job_pairs_tests.rs"]
mod tests;
