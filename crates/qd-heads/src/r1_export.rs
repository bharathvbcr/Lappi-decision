//! `qd-heads r1-export`: registration 1's training rows as TEXT, for lane T's window pre-pass
//! (`qd-window-rows --path train`) and the shard writer after it (ruling DC-2 of 2026-12-05).
//!
//! **Mac-local.** The manifest's format is [`FORMAT`], it names no exception, and its `run_target` is
//! [`RUN_TARGET`] whatever the rows; there is no cloud or other off-Mac variant, and nothing here calls
//! the cloud-train-rows door. A transfer of real rows off the Mac is designed only when the owner's
//! line exists.
//!
//! **Two scopes** ([`Rows`], the manifest's `rows_scope`). `train` is the agreed train rows (the
//! pool, held to the registration's `rows.train_real` pins) and the floor, less the exclusion list.
//! `synthetic-only` (lead ruling R10, the synthetic kit) is the floor alone: no pool file and no
//! exclusion list is opened, the floor is still held to `rows.train_synthetic`, the manifest carries
//! no pool pin and counts no real row, and the shard set built from it holds no `vani-agreed`
//! entry, so the training door's Mac-only rule has nothing to refuse on any host.
//!
//! **One reader, one renderer.** Rows are selected exactly as `j5_export` selects them
//! (`j5_export::for_each_pool_row`, `j5_export::for_each_floor_row`, the same pins, screens and
//! label checks through `j5_export::project`; all crate-private), and each line's `request` is
//! [`zero_shot::wire_request`], the request arm d and j5-export render from. Every request is also
//! rendered and encoded once by [`zero_shot::build_prompt_from_context`] so its screens run on the
//! same prompt text j5-export screens.
//!
//! **The exclusion list** (ruling DC items 1 and 3). A JSONL file, required for `train` (an empty
//! file is the whole pool and floor) and refused for `synthetic-only`: each line exactly `id`,
//! `posting_key`, `slot`, `ruling_item`, `reason`, all non-empty, each `id` once. An agreed row's `id` is its pool id; a floor row's is
//! `floor:<context_sha256>` with posting key [`FLOOR_POSTING_KEY`]. An entry whose id names no row, or
//! whose posting key or slot disagrees with the row, refuses the export. The manifest pins the
//! list's sha256, its entry count, the rows it removed and the count per ruling item; it never
//! carries a key or a reason. The list's sha256 is compared with the registration's
//! [`EXCLUSIONS_PIN`] first (R10): a lowercase sha256 must be equal; a `PENDING` pin is accepted only
//! from a draft (`status` beginning `DRAFT`), and the manifest records it as pending; an absent or
//! other pin refuses. A synthetic-only manifest says no list was read (`list` `none`) and records
//! the sha256 of no bytes as the value the shard writer's `--exclusions-sha256` takes.
//!
//! **Row ids** (ruling DC-3, format v2). A real row is [`real_row_id`]: its line in the pinned pool
//! file and its slot, nothing derived from the posting key. A floor row is `floor:<context_sha256>`.
//! The join back (row id, pool id, posting key) is the Mac-only `<out>.mac-index.jsonl` beside the
//! directory, written through j5-export's [`j5_export::index_path`] and
//! `j5_export::write_with_index` (crate-private); nothing under `<out>/` holds a posting key or
//! its digest.
//!
//! Output: `<out>/{rows.jsonl, manifest.json}` and `<out>.mac-index.jsonl`, written whole or not
//! at all, mode 0444. Each line: [`ROW_KEYS`]. Row text stays in the gitignored build tree. Errors
//! name lines and kinds, never text.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;

use qd_prep::files;
use qd_prep::heldout::check_held_out_path;
use qd_prep::job_pairs::set_read_only;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career;
use serde_json::{Value, json};

use crate::j5_export::{
    self, PoolPaths, filter_gate_rows, for_each_floor_row, for_each_pool_row, held_to_pin,
    index_path, project, read, registration_row_pins, slot_of_family, text_of, write_with_index,
};
use crate::zero_shot;

/// The manifest's format.
pub const FORMAT: &str = "qd-r1-text-rows.v2";
/// The only run target this export writes: the rows stay on this Mac.
pub const RUN_TARGET: &str = "mac-local";
/// The keys of one rows.jsonl line, exactly.
pub const ROW_KEYS: [&str; 7] = [
    "k",
    "label",
    "loss_weight",
    "request",
    "row_id",
    "slot",
    "source",
];
/// The keys of one exclusion-list line, exactly.
pub const EXCLUSION_KEYS: [&str; 5] = ["id", "posting_key", "reason", "ruling_item", "slot"];
/// The posting key an exclusion entry for a floor row states.
pub const FLOOR_POSTING_KEY: &str = "synthetic-floor";
/// Where a registration pins the exclusion list's sha256 (lead ruling R10).
pub const EXCLUSIONS_PIN: &str = "/rows/train_export/exclusions/sha256";

const MAX_LIST_BYTES: u64 = 16 << 20;
const MAX_TOKENIZER_BYTES: u64 = 64 << 20;
const MAX_RQ_BYTES: u64 = 1 << 30;
/// lane C's loss_weight range: (0, 64].
const MAX_LOSS_WEIGHT: f64 = 64.0;

/// Which rows an export holds. Only `Train` opens a pool file or an exclusion list.
pub enum Rows<'a> {
    /// The agreed train rows, then the floor, less the exclusion list.
    Train {
        pool: PoolPaths<'a>,
        exclusions: &'a Path,
    },
    /// The floor alone (the synthetic kit).
    SyntheticOnly,
}

impl Rows<'_> {
    /// The manifest's `rows_scope`.
    pub fn scope(&self) -> &'static str {
        match self {
            Rows::Train { .. } => "train",
            Rows::SyntheticOnly => "synthetic-only",
        }
    }
}

/// What one export reads and writes.
pub struct Inputs<'a> {
    /// A `lappi-job-preregistration.v1` file whose row pins (`rows.train_real`,
    /// `rows.train_synthetic`, `base`) hold the pool and floor and whose [`EXCLUSIONS_PIN`] holds the
    /// exclusion list; no exception in it is read.
    pub registration: &'a Path,
    pub tokenizer: &'a Path,
    pub rows: Rows<'a>,
    pub floor_rows: &'a Path,
    pub out: &'a Path,
    pub code_commit: &'a str,
}

/// What an export wrote, as counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Summary {
    pub rows: u64,
    pub real: u64,
    pub synthetic: u64,
    pub excluded: u64,
    pub rows_sha256: String,
}

struct Entry {
    posting_key: String,
    slot: String,
    line: usize,
}

struct List {
    entries: BTreeMap<String, Entry>,
    by_item: BTreeMap<String, u64>,
    sha256: String,
}

/// How the exclusion list stands against the registration's [`EXCLUSIONS_PIN`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListPin {
    /// The pin is a lowercase sha256 and the list hashes to it.
    Matched,
    /// The pin is `PENDING` and the registration is a draft.
    PendingInDraft,
}

impl ListPin {
    /// The manifest's `exclusions.registration_pin`.
    pub fn as_str(self) -> &'static str {
        match self {
            ListPin::Matched => "matched",
            ListPin::PendingInDraft => "pending",
        }
    }
}

fn is_lower_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Compare an exclusion list's sha256 with the registration's [`EXCLUSIONS_PIN`] (lead ruling
/// R10). A lowercase sha256 pin must equal `list_sha256`; a pin beginning `PENDING` is accepted only
/// when the registration's `status` begins `DRAFT`; anything else, an absent pin included, refuses.
pub fn check_list_pin(registration: &Value, list_sha256: &str) -> Result<ListPin, String> {
    let pin = registration
        .pointer(EXCLUSIONS_PIN)
        .and_then(Value::as_str)
        .ok_or_else(|| {
            format!("the registration states no exclusion-list pin at {EXCLUSIONS_PIN}")
        })?;
    if is_lower_sha256(pin) {
        return if pin == list_sha256 {
            Ok(ListPin::Matched)
        } else {
            Err(format!(
                "the exclusion list hashes to {list_sha256}, not the registration's pin {pin} at \
                 {EXCLUSIONS_PIN}"
            ))
        };
    }
    if pin.starts_with("PENDING") {
        let draft = registration
            .get("status")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("DRAFT"));
        return if draft {
            Ok(ListPin::PendingInDraft)
        } else {
            Err(format!(
                "the registration's exclusion-list pin at {EXCLUSIONS_PIN} is PENDING, but the \
                 registration is not a draft (its status does not begin DRAFT); a registration in \
                 force pins the list's sha256"
            ))
        };
    }
    Err(format!(
        "the registration's exclusion-list pin at {EXCLUSIONS_PIN} is neither a lowercase sha256 nor \
         PENDING"
    ))
}

/// Where registration 1's pins amendment records the sha256 of the pre-amendment draft that the
/// train export and its pre-pass ran on (lead ruling R10, "Binding order").
pub const PRE_AMENDMENT_PIN: &str = "/rows/train_export/pre_amendment_registration_sha256";

/// Where the pins amendment records the sha256 of the export's `manifest.json`, as bytes.
pub const MANIFEST_PIN: &str = "/rows/train_export/manifest_sha256";
/// Where the pins amendment records the sha256 of the train pre-pass's `summary.json`, as bytes.
pub const SUMMARY_PIN: &str = "/rows/train_prepass/summary_sha256";
/// The read bound for the export manifest and the pre-pass summary (counts and hashes, a few KiB).
pub const MAX_RECORD_BYTES: u64 = 1 << 20;

/// What a value the amendment records must be before it is compared.
#[derive(Clone, Copy)]
enum Pin {
    /// A lowercase sha256.
    Sha256,
    /// A non-negative integer.
    Count,
    /// A string or an object, compared whole.
    Exact,
}

/// The value the amended registration records at `at`, refused by name when it is absent, PENDING
/// or not of its kind: a pin the amendment did not fill is never compared as if it had been.
fn amended_pin<'a>(amended: &'a Value, at: &str, kind: Pin) -> Result<&'a Value, String> {
    let v = amended
        .pointer(at)
        .ok_or_else(|| format!("the amended registration records nothing at {at}"))?;
    if v.as_str().is_some_and(|s| s.starts_with("PENDING")) {
        return Err(format!(
            "the amended registration's {at} is {v}: a pins amendment fills it before it is \
             compared"
        ));
    }
    let (ok, want) = match kind {
        Pin::Sha256 => (
            v.as_str().is_some_and(is_lower_sha256),
            "a lowercase sha256",
        ),
        Pin::Count => (v.as_u64().is_some(), "a non-negative integer"),
        Pin::Exact => (v.is_string() || v.is_object(), "a string or an object"),
    };
    if ok {
        Ok(v)
    } else {
        Err(format!(
            "the amended registration's {at} is {v}, not {want}"
        ))
    }
}

const MANIFEST: &str = "the export manifest";
const SUMMARY: &str = "the train pre-pass summary";

/// What the export manifest records (a dotted path into it) against where the amendment records
/// the same value; the `rows.jsonl` entry of `files` is compared by name beside these.
const MANIFEST_FIELDS: [(&str, &str, Pin); 15] = [
    (
        "pins.agreed_rows_sha256",
        "/rows/train_real/rows_sha256",
        Pin::Sha256,
    ),
    (
        "pins.pool_report_sha256",
        "/rows/train_real/pool_report_sha256",
        Pin::Sha256,
    ),
    (
        "pins.floor_rows_sha256",
        "/rows/train_synthetic/rows_sha256",
        Pin::Sha256,
    ),
    (
        "pins.base_safetensors_sha256",
        "/base/safetensors_sha256",
        Pin::Sha256,
    ),
    (
        "pins.tokenizer_json_sha256",
        "/base/tokenizer_json_sha256",
        Pin::Sha256,
    ),
    ("counts.rows", "/rows/train_export/counts/rows", Pin::Count),
    (
        "counts.by_source.real",
        "/rows/train_export/counts/real",
        Pin::Count,
    ),
    (
        "counts.by_source.synthetic",
        "/rows/train_export/counts/synthetic",
        Pin::Count,
    ),
    (
        "exclusions.rows_excluded",
        "/rows/train_export/counts/excluded",
        Pin::Count,
    ),
    (
        "counts.by_slot",
        "/rows/train_export/counts/by_slot",
        Pin::Exact,
    ),
    (
        "exclusions.sha256",
        "/rows/train_export/exclusions/sha256",
        Pin::Sha256,
    ),
    (
        "exclusions.entries",
        "/rows/train_export/exclusions/entries",
        Pin::Count,
    ),
    (
        "exclusions.by_ruling_item",
        "/rows/train_export/exclusions/by_ruling_item",
        Pin::Exact,
    ),
    ("code_commit", "/rows/train_export/code_commit", Pin::Exact),
    ("format", "/rows/train_export/format", Pin::Exact),
];

/// What the pre-pass summary records against where the amendment records the same value. The
/// summary's `rows_in_sha256` is the export's `rows.jsonl` the pre-pass read.
const SUMMARY_FIELDS: [(&str, &str, Pin); 8] = [
    (
        "window_jsonl_sha256",
        "/rows/train_prepass/window_jsonl_sha256",
        Pin::Sha256,
    ),
    (
        "rows_out_sha256",
        "/rows/train_prepass/rows_out_sha256",
        Pin::Sha256,
    ),
    (
        "window_tokens",
        "/rows/train_prepass/train_cut_counts/window_tokens",
        Pin::Count,
    ),
    (
        "rows",
        "/rows/train_prepass/train_cut_counts/rows",
        Pin::Count,
    ),
    (
        "truncated_rows",
        "/rows/train_prepass/train_cut_counts/truncated_rows",
        Pin::Count,
    ),
    (
        "tokens_cut_total",
        "/rows/train_prepass/train_cut_counts/tokens_cut_total",
        Pin::Count,
    ),
    (
        "max_kept_tokens",
        "/rows/train_prepass/train_cut_counts/max_kept_tokens",
        Pin::Count,
    ),
    (
        "rows_in_sha256",
        "/rows/train_export/rows_sha256",
        Pin::Sha256,
    ),
];

/// One value `what` records (`got`, at `field`) against the amendment's pin at `at`: equal, or
/// refused naming the file, the field, both values and the pointer.
fn compare(
    amended: &Value,
    what: &str,
    field: &str,
    got: Option<&Value>,
    at: &str,
    kind: Pin,
) -> Result<(), String> {
    let want = amended_pin(amended, at, kind)?;
    let got = got.ok_or_else(|| {
        format!("{what} records no {field}; the amended registration records {want} at {at}")
    })?;
    if got == want {
        Ok(())
    } else {
        Err(format!(
            "{what} records {field} {got}, not the {want} the amended registration records at {at}"
        ))
    }
}

/// Hold a pins amendment to the export and the train pre-pass it was filled from (R10, "Binding
/// order"). Every refusal names the file and both values; the files are those the amendment
/// records, not merely files that ran on the same draft.
///
/// Compared, in this order:
/// 1. The pre-amendment sha256 at [`PRE_AMENDMENT_PIN`] (a lowercase sha256) differs from the
///    amendment's own sha256 (`amended_sha256`), and equals the `registration_sha256` both the
///    export manifest and the pre-pass summary recorded.
/// 2. The sha256 of the manifest's bytes (`export_manifest_sha256`) equals [`MANIFEST_PIN`], and
///    the sha256 of the summary's bytes (`prepass_summary_sha256`) equals [`SUMMARY_PIN`]. The
///    pins are over bytes: a re-serialised copy with the same content is another file.
/// 3. What both a file and the amendment record. Manifest against `/rows/train_export`: the
///    `rows.jsonl` entry of `files` (its sha256) against `rows_sha256`; `counts.rows`,
///    `counts.by_source.real`, `counts.by_source.synthetic`, `exclusions.rows_excluded` and
///    `counts.by_slot` against `counts.{rows, real, synthetic, excluded, by_slot}`;
///    `exclusions.{sha256, entries, by_ruling_item}` against `exclusions.*`; `code_commit`; `format`.
///    Summary against `/rows/train_prepass`: `window_jsonl_sha256`, `rows_out_sha256`, and
///    `window_tokens`, `rows`, `truncated_rows`, `tokens_cut_total`, `max_kept_tokens` against
///    `train_cut_counts.*`; and the summary's `rows_in_sha256` against `/rows/train_export/rows_sha256`,
///    which ties the pre-pass to this export's rows.
/// 4. The manifest's input pins against the amended registration: `pins.agreed_rows_sha256` and
///    `pins.pool_report_sha256` against `/rows/train_real/{rows_sha256, pool_report_sha256}`,
///    `pins.floor_rows_sha256` against `/rows/train_synthetic/rows_sha256`,
///    `pins.base_safetensors_sha256` against `/base/safetensors_sha256` and
///    `pins.tokenizer_json_sha256` against `/base/tokenizer_json_sha256`. r1-export held the first
///    four to the PRE-amendment draft when it ran; this says the amendment did not move them
///    afterwards. r1-export never compares the tokenizer's sha256 with the registration (it only
///    records it), so this is the only check of that pin.
///
/// A pin the amendment leaves absent, PENDING or of the wrong kind is refused by name, and so is a
/// field the file does not record. NOT compared: any row file (`rows.jsonl`, `window.jsonl`; their
/// sha256s are compared only as the two files record them); values only one side records
/// (`train_cut_counts.{real_rows, real_truncated_rows, synthetic_truncated_rows}` and its prose; the
/// manifest's
/// `exclusions.{list, registration_pin}` and `files[].bytes`; the summary's `tokenizer_sha256`,
/// `window_path` and `format`); and the shard set: nothing here reads `data.train_shard`. Its
/// `shard_hash` is bound to a run by `qd-prereg-bind` against the set's `header.json`.
///
/// Limit: nothing in this repository reads `data.train_shard.manifest_sha256`; no check holds a
/// shard set's manifest to it.
///
/// Returns the pre-amendment sha256.
pub fn check_amendment_binding(
    amended: &Value,
    amended_sha256: &str,
    export_manifest: &Value,
    export_manifest_sha256: &str,
    prepass_summary: &Value,
    prepass_summary_sha256: &str,
) -> Result<String, String> {
    let pin = amended
        .pointer(PRE_AMENDMENT_PIN)
        .and_then(Value::as_str)
        .filter(|s| is_lower_sha256(s))
        .ok_or_else(|| {
            format!(
                "the amended registration records no pre-amendment sha256 at {PRE_AMENDMENT_PIN} \
                 (a lowercase sha256)"
            )
        })?;
    if pin == amended_sha256 {
        return Err(format!(
            "the amended registration hashes to {amended_sha256}, the same sha256 it records as the \
             pre-amendment draft at {PRE_AMENDMENT_PIN}: an amendment is a different file from the \
             draft the export ran on"
        ));
    }
    for (what, recorded) in [(MANIFEST, export_manifest), (SUMMARY, prepass_summary)] {
        let recorded = recorded
            .get("registration_sha256")
            .and_then(Value::as_str)
            .unwrap_or("no registration_sha256");
        if recorded != pin {
            return Err(format!(
                "{what} records {recorded}, not the pre-amendment sha256 {pin} the amended \
                 registration records at {PRE_AMENDMENT_PIN}"
            ));
        }
    }
    for (what, at, got) in [
        (MANIFEST, MANIFEST_PIN, export_manifest_sha256),
        (SUMMARY, SUMMARY_PIN, prepass_summary_sha256),
    ] {
        let want = amended_pin(amended, at, Pin::Sha256)?;
        if want != got {
            return Err(format!(
                "{what}'s bytes hash to {got}, not the sha256 {want} the amended registration \
                 records at {at}: it is not the file the amendment was filled from (the pin is \
                 over bytes, so a re-serialised copy is another file)"
            ));
        }
    }
    let rows_file = export_manifest
        .get("files")
        .and_then(Value::as_array)
        .and_then(|files| {
            let mut named = files
                .iter()
                .filter(|f| f.get("name").and_then(Value::as_str) == Some("rows.jsonl"));
            match (named.next(), named.next()) {
                (Some(f), None) => f.get("sha256"),
                _ => None,
            }
        });
    let rows_pin = "/rows/train_export/rows_sha256";
    compare(
        amended,
        MANIFEST,
        "files[rows.jsonl].sha256",
        rows_file,
        rows_pin,
        Pin::Sha256,
    )?;
    for (what, record, fields) in [
        (MANIFEST, export_manifest, &MANIFEST_FIELDS[..]),
        (SUMMARY, prepass_summary, &SUMMARY_FIELDS[..]),
    ] {
        for &(field, at, kind) in fields {
            let got = record.pointer(&format!("/{}", field.replace('.', "/")));
            compare(amended, what, field, got, at, kind)?;
        }
    }
    Ok(pin.to_owned())
}

/// [`check_amendment_binding`] over files: the amended registration, the export's `manifest.json`
/// and the pre-pass's `summary.json`, each hashed as read. The registration is read under
/// 16 MiB, the manifest and the summary under [`MAX_RECORD_BYTES`]. No row file is opened.
pub fn check_amendment_files(
    amended: &Path,
    export_manifest: &Path,
    prepass_summary: &Path,
) -> Result<String, String> {
    let json = |path: &Path, max: u64, what: &str| -> Result<(Value, String), String> {
        let bytes = read(path, max, what)?;
        let v = serde_json::from_slice(&bytes).map_err(|_| format!("{what} is not JSON"))?;
        Ok((v, sha256_hex(&bytes)))
    };
    let (reg, reg_sha) = json(amended, MAX_LIST_BYTES, "the amended registration")?;
    let (manifest, manifest_sha) = json(export_manifest, MAX_RECORD_BYTES, "the export manifest")?;
    let (summary, summary_sha) = json(
        prepass_summary,
        MAX_RECORD_BYTES,
        "the train pre-pass summary",
    )?;
    check_amendment_binding(
        &reg,
        &reg_sha,
        &manifest,
        &manifest_sha,
        &summary,
        &summary_sha,
    )
}

fn read_list(path: &Path) -> Result<List, String> {
    let bytes = read(path, MAX_LIST_BYTES, "the exclusion list")?;
    let sha256 = sha256_hex(&bytes);
    if !bytes.is_empty() && !bytes.ends_with(b"\n") {
        return Err("the exclusion list's last line has no LF".into());
    }
    let text =
        std::str::from_utf8(&bytes).map_err(|_| "the exclusion list is not UTF-8".to_owned())?;
    let (mut entries, mut by_item) = (BTreeMap::new(), BTreeMap::new());
    for (n, raw) in text.lines().enumerate() {
        let at = format!("exclusion list line {}", n + 1);
        let v: Value = serde_json::from_str(raw).map_err(|_| format!("{at}: not JSON"))?;
        let obj = v
            .as_object()
            .ok_or_else(|| format!("{at}: not a JSON object"))?;
        if obj.len() != EXCLUSION_KEYS.len() || !EXCLUSION_KEYS.iter().all(|k| obj.contains_key(*k))
        {
            return Err(format!("{at}: the keys are not exactly {EXCLUSION_KEYS:?}"));
        }
        let field = |key: &str| -> Result<String, String> {
            match obj.get(key).and_then(Value::as_str) {
                Some(s) if !s.trim().is_empty() => Ok(s.to_owned()),
                _ => Err(format!("{at}: {key} is not a non-empty string")),
            }
        };
        let id = field("id")?;
        field("reason")?;
        *by_item.entry(field("ruling_item")?).or_default() += 1;
        let entry = Entry {
            posting_key: field("posting_key")?,
            slot: field("slot")?,
            line: n + 1,
        };
        if entries.insert(id, entry).is_some() {
            return Err(format!("{at}: its id is listed more than once"));
        }
    }
    Ok(List {
        entries,
        by_item,
        sha256,
    })
}

/// `Ok(true)` when `row_id` is listed and the entry agrees with the row; `Err` when it is listed
/// and disagrees.
fn listed(
    list: &List,
    row_id: &str,
    posting_key: &str,
    slot: &str,
    at: &str,
) -> Result<bool, String> {
    match list.entries.get(row_id) {
        None => Ok(false),
        Some(e) if e.posting_key == posting_key && e.slot == slot => Ok(true),
        Some(e) => Err(format!(
            "exclusion list line {}: its posting_key or slot disagrees with the row its id names \
             ({at})",
            e.line
        )),
    }
}

/// A real train row's id (ruling DC-3): its 1-based line in the pinned pool file and the row's
/// rows.jsonl `slot` value, the family id (`career.jd_role_fit`).
/// Nothing in it derives from the posting key; the join back to the pool id and posting key is the
/// Mac-only index beside the export.
pub fn real_row_id(line: usize, family: &str) -> String {
    format!("vani-agreed:{line:06}:{family}")
}

fn loss_weight(v: &Value, at: &str) -> Result<f64, String> {
    let w = v["weight"]
        .as_f64()
        .ok_or_else(|| format!("{at}: no numeric weight"))?;
    if !(w.is_finite() && w > 0.0 && w <= MAX_LOSS_WEIGHT) {
        return Err(format!(
            "{at}: weight {w} is outside (0, {MAX_LOSS_WEIGHT}]"
        ));
    }
    Ok(w)
}

/// Run the export. Nothing is written until every input is pinned, every row screened and every
/// exclusion entry matched.
pub fn run(io: &Inputs<'_>) -> Result<Summary, String> {
    if check_held_out_path(io.out).is_ok() {
        return Err(format!(
            "{} carries a held-out marker; training rows must be readable by training",
            io.out.display()
        ));
    }
    if io.out.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            io.out.display()
        ));
    }
    let index = index_path(io.out)?;
    if index.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            index.display()
        ));
    }
    let (pins, registration_sha256, reg) = registration_row_pins(io.registration)?;
    let tok_bytes = read(io.tokenizer, MAX_TOKENIZER_BYTES, "the tokenizer")?;
    let tokenizer_sha256 = sha256_hex(&tok_bytes);
    let tok = tokenizers::Tokenizer::from_bytes(&tok_bytes)
        .map_err(|_| "the tokenizer.json cannot be parsed".to_owned())?;
    let letters = zero_shot::letter_ids(&tok)?;
    let added = zero_shot::added_ids(&tok);
    let specs = synth_career::fixture()?;
    let (list, pin_state) = match &io.rows {
        Rows::Train { exclusions, .. } => {
            let list = read_list(exclusions)?;
            let state = check_list_pin(&reg, &list.sha256)?;
            (list, state.as_str())
        }
        Rows::SyntheticOnly => (
            List {
                entries: BTreeMap::new(),
                by_item: BTreeMap::new(),
                sha256: sha256_hex(b""),
            },
            "not compared",
        ),
    };

    let mut lines: Vec<String> = Vec::new();
    let mut index_lines: Vec<String> = Vec::new();
    let mut ids_seen: HashSet<String> = HashSet::new();
    let mut matched: BTreeSet<String> = BTreeSet::new();
    let mut by_slot: BTreeMap<String, u64> = BTreeMap::new();
    let (mut real, mut synthetic) = (0u64, 0u64);
    let mut emit = |row_id: String,
                    pool_id: &str,
                    posting_key: &str,
                    family: &str,
                    spec: &synth_career::Spec,
                    context: &str,
                    byte_cut: bool,
                    label: usize,
                    source: &str,
                    weight: f64,
                    at: &str|
     -> Result<(), String> {
        let ordinal = lines.len();
        let (prompt, prompt_text) =
            zero_shot::build_prompt_from_context(&tok, &added, spec, context, byte_cut)
                .map_err(|e| format!("{at}: {e}"))?;
        let (_, k, _) = project(
            spec,
            &letters,
            &prompt,
            &prompt_text,
            context,
            label,
            &format!("row {ordinal} ({at})"),
        )?;
        if !ids_seen.insert(row_id.clone()) {
            return Err(format!("{at}: its row id repeats an earlier row's"));
        }
        *by_slot.entry(family.to_owned()).or_default() += 1;
        index_lines.push(
            json!({"row_id": row_id, "pool_id": pool_id, "posting_key": posting_key}).to_string(),
        );
        lines.push(
            json!({"row_id": row_id, "request": zero_shot::wire_request(spec, context),
                   "slot": family, "label": label, "k": k, "source": source,
                   "loss_weight": weight})
            .to_string(),
        );
        Ok(())
    };
    if let Rows::Train { pool, .. } = &io.rows {
        for_each_pool_row(pool, &pins, &specs, |r| {
            // Exclusion matches on the pool id and posting key; neither enters the row.
            let pool_id = text_of(&r.v, "id", &r.at)?;
            let posting_key = text_of(&r.v, "posting_key", &r.at)?;
            let slot = slot_of_family(&r.family)?;
            if listed(&list, &pool_id, &posting_key, slot, &r.at)? {
                matched.insert(pool_id);
                return Ok(());
            }
            let weight = loss_weight(&r.v, &r.at)?;
            real += 1;
            emit(
                real_row_id(r.line, &r.family),
                &pool_id,
                &posting_key,
                &r.family,
                r.spec,
                &r.context,
                r.byte_cut,
                r.label,
                "real",
                weight,
                &r.at,
            )
        })?;
    }
    let floor = j5_export::floor_text(io.floor_rows, &pins)?;
    for_each_floor_row(&floor, "floor", &specs, |r| {
        let sha = sha256_hex(r.context.as_bytes());
        if r.v["context_sha256"].as_str() != Some(sha.as_str()) {
            return Err(format!(
                "{}: context_sha256 is not the context's sha256",
                r.at
            ));
        }
        let row_id = format!("floor:{sha}");
        let slot = slot_of_family(&r.family)?;
        if listed(&list, &row_id, FLOOR_POSTING_KEY, slot, &r.at)? {
            matched.insert(row_id);
            return Ok(());
        }
        synthetic += 1;
        emit(
            row_id.clone(),
            &row_id,
            FLOOR_POSTING_KEY,
            &r.family,
            r.spec,
            &r.context,
            false,
            r.label,
            "synthetic",
            1.0,
            &r.at,
        )
    })?;
    let unmatched: Vec<usize> = list
        .entries
        .iter()
        .filter(|(id, _)| !matched.contains(*id))
        .map(|(_, e)| e.line)
        .collect();
    if let Some(first) = unmatched.iter().min() {
        return Err(format!(
            "{} exclusion list entries name no row of the pool or the floor (first at list line \
             {first})",
            unmatched.len()
        ));
    }
    let excluded = matched.len() as u64;
    let mut body = lines.join("\n");
    if !body.is_empty() {
        body.push('\n');
    }
    let rows_sha256 = sha256_hex(body.as_bytes());
    let registration = io
        .registration
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("the registration path has no file name")?;
    let (pool_rows_pin, pool_report_pin) = match io.rows {
        Rows::Train { .. } => (Value::from(pins.agreed_rows), Value::from(pins.pool_report)),
        Rows::SyntheticOnly => (Value::Null, Value::Null),
    };
    let manifest = json!({
        "format": FORMAT,
        "run_target": RUN_TARGET,
        "rows_scope": io.rows.scope(),
        "split": "train",
        "redacted": true,
        "registration": registration,
        "registration_sha256": registration_sha256,
        "pins": {
            "agreed_rows_sha256": pool_rows_pin,
            "pool_report_sha256": pool_report_pin,
            "floor_rows_sha256": pins.floor_rows,
            "base_safetensors_sha256": pins.base_safetensors,
            "tokenizer_json_sha256": tokenizer_sha256,
        },
        "exclusions": {
            "list": match io.rows {
                Rows::Train { .. } => "read",
                Rows::SyntheticOnly => "none",
            },
            "registration_pin": pin_state,
            "sha256": list.sha256,
            "entries": list.entries.len(),
            "rows_excluded": excluded,
            "by_ruling_item": list.by_item,
        },
        "counts": {
            "rows": lines.len(),
            "by_slot": by_slot,
            "by_source": {"real": real, "synthetic": synthetic},
        },
        "files": [{"name": "rows.jsonl", "sha256": rows_sha256, "bytes": body.len()}],
        "code_commit": io.code_commit,
    });
    let mut index_body = index_lines.join("\n");
    if !index_body.is_empty() {
        index_body.push('\n');
    }
    let manifest_bytes = manifest.to_string().into_bytes();
    write_with_index(
        io.out,
        &index,
        index_body.as_bytes(),
        &[
            ("rows.jsonl", body.as_bytes()),
            ("manifest.json", &manifest_bytes),
        ],
    )?;
    Ok(Summary {
        rows: lines.len() as u64,
        real,
        synthetic,
        excluded,
        rows_sha256,
    })
}

/// The eval splits the scorer reads today ([`crate::quick2_score::val_lines`] and
/// [`crate::quick2_score::test_lines`], both through [`zero_shot::eval_lines`]).
/// heldout_owner is not one: arm d and the quick2 door never score it (arm_d.rs, `TEST_FILES`).
pub const EVAL_SPLITS: [&str; 3] = ["val", "test_employer", "test_time"];
/// The keys of one eval rows.jsonl line, exactly. No label and no loss weight: the references stay
/// in the eval files and are joined by `row_id`, as quick2's val rows are label-free.
pub const EVAL_ROW_KEYS: [&str; 6] = ["k", "request", "row_id", "slot", "source", "split"];

/// What one eval export reads and writes.
pub struct EvalInputs<'a> {
    /// The registration the scoring step runs under; hashed into the manifest, nothing in it read.
    pub registration: &'a Path,
    pub tokenizer: &'a Path,
    /// The job-model build root (`pairs/` for val, `heldout/pairs/` for the test sets).
    pub build_root: &'a Path,
    /// The J2 ledger whose `job-model-j2-pairs` row pins the eval files.
    pub j2_ledger: &'a Path,
    pub split: &'a str,
    /// Must be `None`: no exclusion list applies to an eval split.
    pub exclusions: Option<&'a Path>,
    /// A new directory under a held-out path segment.
    pub out: &'a Path,
    pub code_commit: &'a str,
}

/// What an eval export wrote, as counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalSummary {
    pub rows: u64,
    pub by_slot: BTreeMap<String, u64>,
    pub rows_sha256: String,
}

/// Export one eval split as text rows: per fixture slot, per eval line with a reading for it (the
/// order quick2's val render writes), the bare render (empty target summary) as the same wire
/// request the train export writes. Mac-local and never off the Mac; written whole or not at all.
pub fn run_eval(io: &EvalInputs<'_>) -> Result<EvalSummary, String> {
    if io.exclusions.is_some() {
        return Err("no exclusion list applies to an eval split; refusing one".into());
    }
    if !EVAL_SPLITS.contains(&io.split) {
        return Err(format!(
            "split {:?} is not an eval split the scorer reads ({EVAL_SPLITS:?}; heldout_owner \
             is never scored)",
            io.split
        ));
    }
    if check_held_out_path(io.out).is_err() {
        return Err(format!(
            "{} carries no held-out path segment; eval rows are written only where every \
             training producer refuses to read",
            io.out.display()
        ));
    }
    if io.out.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            io.out.display()
        ));
    }
    let reg_bytes = read(io.registration, MAX_LIST_BYTES, "the registration")?;
    let registration = io
        .registration
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("the registration path has no file name")?;
    let tok_bytes = read(io.tokenizer, MAX_TOKENIZER_BYTES, "the tokenizer")?;
    let tok = tokenizers::Tokenizer::from_bytes(&tok_bytes)
        .map_err(|_| "the tokenizer.json cannot be parsed".to_owned())?;
    let letters = zero_shot::letter_ids(&tok)?;
    let added = zero_shot::added_ids(&tok);
    let specs = synth_career::fixture()?;
    let (lines, source_sha256) = if io.split == "val" {
        crate::quick2_score::val_lines(io.build_root, io.j2_ledger, &specs)?
    } else {
        crate::quick2_score::test_lines(io.build_root, io.j2_ledger, io.split, &specs)?
    };
    let mut out: Vec<String> = Vec::new();
    let mut by_slot: BTreeMap<String, u64> = BTreeMap::new();
    for spec in &specs {
        let k = spec.options.len();
        if letters.len() < k {
            return Err(format!("slot {} has more options than letters", spec.slot));
        }
        for l in &lines {
            if !l.refs.contains_key(&spec.slot) {
                continue;
            }
            let at = format!("{} line {} slot {}", l.source, l.line, spec.slot);
            let (context, byte_cut) =
                synth_career::render(&l.title, &l.location, &l.description, "");
            // The scorer's own render refuses what this refuses; a refused prompt refuses the run.
            zero_shot::build_prompt_from_context(&tok, &added, spec, &context, byte_cut)
                .map_err(|e| format!("{at}: {e}"))?;
            *by_slot.entry(spec.task.clone()).or_default() += 1;
            out.push(
                json!({"row_id": format!("{}:{}:{}", l.source, l.line, spec.slot),
                       "request": zero_shot::wire_request(spec, &context), "slot": spec.task,
                       "k": k, "source": "real", "split": io.split})
                .to_string(),
            );
        }
    }
    if out.is_empty() {
        return Err(format!("the {} split holds no eval row", io.split));
    }
    let mut body = out.join("\n");
    body.push('\n');
    let rows_sha256 = sha256_hex(body.as_bytes());
    let manifest = json!({
        "format": FORMAT,
        "run_target": RUN_TARGET,
        "off_mac": "never",
        "split": io.split,
        "labels": "none: the references stay in the eval files, joined by row_id",
        "registration": registration,
        "registration_sha256": sha256_hex(&reg_bytes),
        "pins": {"tokenizer_json_sha256": sha256_hex(&tok_bytes)},
        "source_sha256": source_sha256,
        "counts": {"rows": out.len(), "by_slot": by_slot},
        "files": [{"name": "rows.jsonl", "sha256": rows_sha256, "bytes": body.len()}],
        "code_commit": io.code_commit,
    });
    if let Some(parent) = io.out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    files::write_new_dir(io.out, |dir| {
        for (name, bytes) in [
            ("rows.jsonl", body.as_bytes().to_vec()),
            ("manifest.json", manifest.to_string().into_bytes()),
        ] {
            let path = dir.join(name);
            files::write_synced_new(&path, &bytes)?;
            set_read_only(&path)?;
        }
        Ok(())
    })?;
    Ok(EvalSummary {
        rows: out.len() as u64,
        by_slot,
        rows_sha256,
    })
}

/// Where a registration pins the gate-row set: the only rows a scorer may open off the Mac,
/// admitted by these pins through the score door.
pub const GATE_ROWS_PIN: &str = "/device_and_trainer/gate_rows";
/// The `split` a gate row states (an eval row's key, with this value).
pub const GATE_SPLIT: &str = "gate-rows";
/// Where a registration pins the J4 floor the gate floor is filtered against.
const J4_FLOOR_PIN: &str = "/rows/train_synthetic/rows_sha256";

/// What one gate-rows export reads and writes.
pub struct GateInputs<'a> {
    /// The registration whose [`GATE_ROWS_PIN`] pins the source and its filter; hashed into the
    /// manifest.
    pub registration: &'a Path,
    pub tokenizer: &'a Path,
    /// The generated gate floor (`qd-job-floor.v1`), held to `source_rows_sha256`.
    pub gate_rows: &'a Path,
    /// The J4 floor, held to `rows.train_synthetic.rows_sha256`: its contexts are filtered out.
    pub floor_rows: &'a Path,
    /// A new directory, not under a held-out path segment.
    pub out: &'a Path,
    pub code_commit: &'a str,
}

/// What a gate-rows export wrote, as counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateSummary {
    pub rows: u64,
    pub by_slot: BTreeMap<String, u64>,
    pub dropped: u64,
    pub rows_sha256: String,
}

/// One lowercase sha256 at `pointer` in the registration: absent, PENDING or any other form refuses.
fn registered_sha<'a>(reg: &'a Value, pointer: &str) -> Result<&'a str, String> {
    match reg.pointer(pointer) {
        None | Some(Value::Null) => Err(format!("the registration states no pin at {pointer}")),
        Some(Value::String(s)) if s.starts_with("PENDING") => Err(format!(
            "the registration's pin at {pointer} is PENDING; a gate-rows export reads only a \
             filled pin"
        )),
        Some(Value::String(s)) if is_lower_sha256(s) => Ok(s),
        Some(_) => Err(format!(
            "the registration's pin at {pointer} is not a lowercase sha256"
        )),
    }
}

/// Export the registration's gate rows as label-free eval rows: the generated gate floor, held to
/// `source_rows_sha256`, less every row whose context the J4 floor holds (the kept lines held to
/// `source_filter.kept_rows_sha256`), each rendered as [`run_eval`] renders an eval row: the
/// fixture slot's wire request over the row's context (the same render the train export's floor
/// rows take), screened by [`zero_shot::build_prompt_from_context`], keys [`EVAL_ROW_KEYS`] with
/// `source` `synthetic` and `split` [`GATE_SPLIT`], ready for `qd-window-rows --path eval`.
/// It opens no pool report, agreed rows, exclusion list, held-out or val file. Written whole or not
/// at all.
///
/// Synthetic-ness is established by provenance, not by this function: the generated floor's rows
/// (`qd-job-floor.v1`) carry no `source` field, and they are synthetic because the file is the
/// generator's output held to `source_rows_sha256`. The per-row check below refuses the whole
/// export, by count, when a row is marked with a `source` other than `synthetic` or carries a
/// posting key; it establishes nothing about an unmarked row, which it passes.
pub fn run_gate_rows(io: &GateInputs<'_>) -> Result<GateSummary, String> {
    if check_held_out_path(io.out).is_ok() {
        return Err(format!(
            "{} carries a held-out path segment; gate rows are synthetic and are not written \
             where held-out sets live",
            io.out.display()
        ));
    }
    if io.out.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            io.out.display()
        ));
    }
    let reg_bytes = read(io.registration, MAX_LIST_BYTES, "the registration")?;
    let reg: Value = serde_json::from_slice(&reg_bytes)
        .map_err(|_| "the registration is not JSON".to_owned())?;
    let registration = io
        .registration
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("the registration path has no file name")?;
    let source_pin = registered_sha(&reg, &format!("{GATE_ROWS_PIN}/source_rows_sha256"))?;
    let kept_pin = registered_sha(
        &reg,
        &format!("{GATE_ROWS_PIN}/source_filter/kept_rows_sha256"),
    )?;
    let floor_pin = registered_sha(&reg, J4_FLOOR_PIN)?;
    let floor_bytes = read(io.floor_rows, MAX_RQ_BYTES, "the J4 floor rows")?;
    held_to_pin("the J4 floor rows", &floor_bytes, floor_pin)?;
    let floor = std::str::from_utf8(&floor_bytes)
        .map_err(|_| "the J4 floor rows are not UTF-8".to_owned())?;
    let (kept, dropped, _) = filter_gate_rows(io.gate_rows, floor, source_pin, kept_pin)?;

    // Catches only a row explicitly marked otherwise (a `source` other than `synthetic`, or a
    // posting key). An absent `source` passes: on a source-less floor this check proves nothing,
    // and the rows are synthetic by the source pin above (provenance), not by this count.
    let total = kept.lines().count();
    let mut not_synthetic = 0usize;
    for (n, raw) in kept.lines().enumerate() {
        let v: Value = serde_json::from_str(raw)
            .map_err(|_| format!("gate rows kept line {}: not JSON", n + 1))?;
        let source_ok = v
            .get("source")
            .is_none_or(|s| s.as_str() == Some("synthetic"));
        if !source_ok || v.get("posting_key").is_some() {
            not_synthetic += 1;
        }
    }
    if not_synthetic > 0 {
        return Err(format!(
            "{not_synthetic} of {total} gate rows are not synthetic (a source other than \
             synthetic, or a posting key); a gate-rows export holds synthetic rows only"
        ));
    }

    let tok_bytes = read(io.tokenizer, MAX_TOKENIZER_BYTES, "the tokenizer")?;
    let tok = tokenizers::Tokenizer::from_bytes(&tok_bytes)
        .map_err(|_| "the tokenizer.json cannot be parsed".to_owned())?;
    let letters = zero_shot::letter_ids(&tok)?;
    let added = zero_shot::added_ids(&tok);
    let specs = synth_career::fixture()?;
    let mut out: Vec<String> = Vec::new();
    let mut by_slot: BTreeMap<String, u64> = BTreeMap::new();
    for_each_floor_row(&kept, "gate", &specs, |r| {
        let sha = sha256_hex(r.context.as_bytes());
        if r.v["context_sha256"].as_str() != Some(sha.as_str()) {
            return Err(format!(
                "{}: context_sha256 is not the context's sha256",
                r.at
            ));
        }
        let k = r.spec.options.len();
        if letters.len() < k {
            return Err(format!(
                "slot {} has more options than letters",
                r.spec.slot
            ));
        }
        // The scorer's own render refuses what this refuses; a refused prompt refuses the run.
        zero_shot::build_prompt_from_context(&tok, &added, r.spec, &r.context, false)
            .map_err(|e| format!("{}: {e}", r.at))?;
        *by_slot.entry(r.spec.task.clone()).or_default() += 1;
        // `source` is written as `synthetic` for every row by the source pin's provenance; it is not
        // read from the row (the floor's rows carry none).
        out.push(
            json!({"row_id": format!("gate:{:06}:{}", r.line, r.family),
                   "request": zero_shot::wire_request(r.spec, &r.context), "slot": r.spec.task,
                   "k": k, "source": "synthetic", "split": GATE_SPLIT})
            .to_string(),
        );
        Ok(())
    })?;
    let mut body = out.join("\n");
    body.push('\n');
    let rows_sha256 = sha256_hex(body.as_bytes());
    let manifest = json!({
        "format": FORMAT,
        "rows_scope": "gate-rows",
        "run_target": RUN_TARGET,
        "off_mac": "only the eval pre-pass of these rows, through the score door, by the \
                    registration's device_and_trainer.gate_rows pins",
        "split": GATE_SPLIT,
        "labels": "none: label-free, as an eval export",
        "registration": registration,
        "registration_sha256": sha256_hex(&reg_bytes),
        "pins": {
            "tokenizer_json_sha256": sha256_hex(&tok_bytes),
            "source_rows_sha256": source_pin,
            "kept_rows_sha256": kept_pin,
            "j4_floor_rows_sha256": floor_pin,
        },
        "source_sha256": source_pin,
        "counts": {
            "rows": out.len(),
            "by_slot": by_slot,
            // Not a per-row measurement: every written row is counted as synthetic, by the
            // source pin's provenance, and the per-row check above only refused rows marked
            // otherwise. The field name is the export format's and is kept.
            "by_source": {"real": 0, "synthetic": out.len()},
            "dropped_as_j4_floor": dropped,
        },
        "files": [{"name": "rows.jsonl", "sha256": rows_sha256, "bytes": body.len()}],
        "code_commit": io.code_commit,
    });
    if let Some(parent) = io.out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    files::write_new_dir(io.out, |dir| {
        for (name, bytes) in [
            ("rows.jsonl", body.as_bytes().to_vec()),
            ("manifest.json", manifest.to_string().into_bytes()),
        ] {
            let path = dir.join(name);
            files::write_synced_new(&path, &bytes)?;
            set_read_only(&path)?;
        }
        Ok(())
    })?;
    Ok(GateSummary {
        rows: out.len() as u64,
        by_slot,
        dropped,
        rows_sha256,
    })
}

/// A rows file for the counts-only checks. Unlike the export's reader it opens a held-out path:
/// an eval export and quick2's val rows live under one, and these checks write nothing.
fn jsonl(path: &Path, what: &str) -> Result<Vec<Value>, String> {
    let bytes = files::read_bounded(path, MAX_RQ_BYTES, what)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| format!("{what} is not UTF-8"))?;
    text.lines()
        .enumerate()
        .map(|(n, l)| {
            serde_json::from_str(l).map_err(|_| format!("{what} line {}: not JSON", n + 1))
        })
        .collect()
}

/// The segment-wise ids (j5-export's path, [`zero_shot::prompt_from_wire`]) of one text row's request.
fn segment_ids(
    tok: &tokenizers::Tokenizer,
    added: &std::collections::HashSet<u32>,
    row: &Value,
    at: &str,
) -> Result<Vec<u32>, String> {
    let family = row["slot"]
        .as_str()
        .ok_or_else(|| format!("{at}: no slot"))?;
    let slot = slot_of_family(family).map_err(|e| format!("{at}: {e}"))?;
    let (prompt, _) = zero_shot::prompt_from_wire(tok, added, slot, &row["request"], false)
        .map_err(|e| format!("{at}: {e}"))?;
    Ok(prompt.ids)
}

fn ids_of(v: &Value) -> Option<Vec<u32>> {
    v.as_array()?
        .iter()
        .map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()))
        .collect()
}

/// Row-for-row parity of an r1 export with a `qd-j5-colab-rows.v1` rows.jsonl (or, for an eval
/// export, quick2's `qd-quick2-eval-rows.v1` val rows): same count and order, same slot, k and
/// letters (and source and label for train rows), and the segment-wise ids of each r1 request equal
/// to the stored ids. Counts only.
pub fn parity(r1_rows: &Path, j5_rows: &Path, tokenizer: &Path) -> Result<Value, String> {
    let tok_bytes = read(tokenizer, MAX_TOKENIZER_BYTES, "the tokenizer")?;
    let tok = tokenizers::Tokenizer::from_bytes(&tok_bytes)
        .map_err(|_| "the tokenizer.json cannot be parsed".to_owned())?;
    let letters = zero_shot::letter_ids(&tok)?;
    let added = zero_shot::added_ids(&tok);
    let a = jsonl(r1_rows, "the r1 rows")?;
    let b = jsonl(j5_rows, "the j5 rows")?;
    let mut differ: BTreeMap<&str, u64> = BTreeMap::new();
    let (mut ids_equal, mut first_differing): (u64, Option<usize>) = (0, None);
    for (i, (r, q)) in a.iter().zip(&b).enumerate() {
        let at = format!("row {i}");
        let mut bad = false;
        // An eval row (it states its split) is compared with quick2's label-free val rows, which
        // carry no source or label.
        let keys: &[&str] = if r.get("split").is_some() {
            &["slot", "k"]
        } else {
            &["slot", "source", "label", "k"]
        };
        for &key in keys {
            if r[key] != q[key] {
                *differ.entry(key).or_default() += 1;
                bad = true;
            }
        }
        let k = usize::try_from(r["k"].as_u64().unwrap_or(0)).unwrap_or(0);
        let want_letters: Vec<u32> = letters.get(..k).map(<[u32]>::to_vec).unwrap_or_default();
        if ids_of(&q["letters"]) != Some(want_letters) {
            *differ.entry("letters").or_default() += 1;
            bad = true;
        }
        if Some(segment_ids(&tok, &added, r, &at)?) == ids_of(&q["ids"]) {
            ids_equal += 1;
        } else {
            *differ.entry("ids").or_default() += 1;
            bad = true;
        }
        if bad && first_differing.is_none() {
            first_differing = Some(i);
        }
    }
    Ok(json!({
        "r1_rows": a.len(), "j5_rows": b.len(), "compared": a.len().min(b.len()),
        "ids_equal": ids_equal, "differing_by_field": differ,
        "first_differing_ordinal": first_differing,
        "all_equal": a.len() == b.len() && differ.is_empty(),
    }))
}

/// For a `qd-window-rows` run over an r1 export: how many rows' window ids (the serve encoding)
/// differ from the segment-wise ids of the same, possibly cut, request; split by source. Counts
/// only.
pub fn window_divergence(
    rows_out: &Path,
    window_jsonl: &Path,
    tokenizer: &Path,
) -> Result<Value, String> {
    let tok_bytes = read(tokenizer, MAX_TOKENIZER_BYTES, "the tokenizer")?;
    let tok = tokenizers::Tokenizer::from_bytes(&tok_bytes)
        .map_err(|_| "the tokenizer.json cannot be parsed".to_owned())?;
    let added = zero_shot::added_ids(&tok);
    let rows = jsonl(rows_out, "the window rows")?;
    let win = jsonl(window_jsonl, "window.jsonl")?;
    if rows.len() != win.len() {
        return Err(format!(
            "{} rows and {} window records",
            rows.len(),
            win.len()
        ));
    }
    let mut out: BTreeMap<String, BTreeMap<&str, u64>> = BTreeMap::new();
    for (i, (r, w)) in rows.iter().zip(&win).enumerate() {
        let at = format!("row {i}");
        if r["row_id"] != w["row_id"] {
            return Err(format!(
                "{at}: the rows and window.jsonl disagree on the row id"
            ));
        }
        let source = r["source"].as_str().unwrap_or("unknown").to_owned();
        let window_ids = w["slots"]
            .as_array()
            .and_then(|s| s.first())
            .and_then(|s| ids_of(&s["ids"]))
            .ok_or_else(|| format!("{at}: window.jsonl has no slot ids"))?;
        let same = segment_ids(&tok, &added, r, &at)? == window_ids;
        let truncated = w["truncated"].as_bool() == Some(true);
        let c = out.entry(source).or_default();
        *c.entry("rows").or_default() += 1;
        *c.entry(if same { "ids_equal" } else { "ids_differ" })
            .or_default() += 1;
        if truncated {
            *c.entry("truncated").or_default() += 1;
            *c.entry(if same {
                "truncated_ids_equal"
            } else {
                "truncated_ids_differ"
            })
            .or_default() += 1;
        }
    }
    Ok(json!(out))
}
