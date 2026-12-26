//! `qd-heads j5-export`: the one entry through which train rows leave the Mac for the J5 quick
//! LoRA arm (`campaign/job-model-j5-lora-quick-preregistered.json`, owner ruling and Fable's
//! ruling of 2026-11-19, items 2 to 4), as the `qd-j5-colab-rows.v1` projection.
//!
//! It reads only the files it is handed by path (the pool report, the pool-v2 `agreed/rows.jsonl`,
//! the synthetic floor's `rows.jsonl`, the base's `tokenizer.json`, the registration): there is no
//! build-root, so `arm-d/summary.txt` (the owner's target summary) is not reachable, and a path
//! named `summary.txt` is refused besides. Every pin is a sha256 the registration states, held
//! against the bytes before a row is read. It refuses:
//!
//! - an input or output path with a held-out segment (`qd_prep::heldout`), a pin mismatch, a row
//!   whose `split` is not `train`, a family outside the active slot contract (`v1-4slot` by
//!   default, or `v2-5slot` with `career.jd_domain_fit`), a source that is not exactly
//!   `vani-agreed`, a label outside the slot's options;
//! - any rendered prompt text (and the context inside it) in which `qd_prep::redact::residual`
//!   finds an email, phone or name, or `qd_runtime::caller_record::secret_like_prefix` finds a
//!   credential-shaped string. Title and location are screened, never rewritten (`job_pool.rs`), so
//!   this is the last look at them;
//! - a manifest the door (`qd_preflight::pool_policy::check_cloud_train_rows`) refuses, before any
//!   byte is written.
//!
//! The prompt is arm d's bare render: [`zero_shot::build_prompt`] for a pool row (title, location,
//! the pool's redacted description, an empty target summary), and the same prompt frame around a
//! floor context taken verbatim ([`zero_shot::build_prompt_from_context`]), exactly as
//! `qd-span-extract` takes the floor. Ids end at the position whose next-token logits are read.
//!
//! Three scopes ([`Rows`], the manifest's `rows_scope`): `train` (the agreed train rows and the
//! floor, as slot prompts), `synthetic-only` (the floor as slot prompts, for the CUDA 50-step
//! smoke) and `parity-floor` (the floor as its bare contexts, for the CUDA parity smoke). A
//! parity row's ids are the context cut by `qd_span_extract::posting_features::cut_verbatim`, the
//! function that cut the floor for `features/2b/floor/vec.f32`, in floor line order, which is that
//! cache's feature order: the comparison is input for input, with no second tokenization
//! (amendment_2026_11_19_env_pin_and_parity_input). The driver reads a parity-floor directory in
//! smoke-parity only and never trains on it.
//!
//! **Two registrations (a closed table, [`Bound`]).** The stopped J5 arm (its exception's manifests
//! go through the door, which now refuses that exception) and the successor
//! `job-model-lora-quick2` (`campaign/job-model-lora-quick2-preregistered.json`), which names an
//! exception it does not hold in force: it exports synthetic rows only, in two scopes,
//! `synthetic-only` (the J4 floor, for its 50-step gate adapter) and `gate-rows` (its generated gate
//! floor minus every context the J4 floor holds, held to the pins its gate amendment records, as
//! slot prompts). Its manifests state no exception, no pool pin and `synthetic: true`.
//!
//! Output: `<out>/{rows.jsonl, manifest.json}` and nothing else, plus `<out>.mac-index.jsonl`
//! beside the directory, never inside it: it maps each ordinal back to its source row (pool line,
//! row id, posting key, row_version_sha256) and never uploads. No error names a row's text.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use qd_preflight::pool_policy::{
    J5_EXCEPTION_ID, J5_EXPORT_FORMAT, QUICK2_EXCEPTION_ID, VaniRow, check_cloud_train_rows,
    is_exact_vani_agreed,
};
use qd_prep::files;
use qd_prep::heldout::{check_held_out_path, refuse_training_input};
use qd_prep::job_pairs::set_read_only;
use qd_prep::redact::residual;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use qd_prep::vani_pool::VANI_AGREED_SOURCE;
use qd_runtime::slot_contract::{
    CONTRACT_V1_4SLOT, SlotContract, contract_by_fixture_version, contract_by_id, default_v1,
};
use qd_span_extract::posting_features::cut_verbatim;
use serde_json::{Value, json};

use crate::zero_shot::{self, Prompt};

/// The registration the exception is bound to, as the manifest names it.
pub const REGISTRATION_REL: &str = "campaign/job-model-j5-lora-quick-preregistered.json";
/// The successor quick arm's registration (job-model-lora-quick2-2026-11-19).
pub const QUICK2_REGISTRATION_REL: &str = "campaign/job-model-lora-quick2-preregistered.json";
/// The record-only amendment that puts the successor's exception in force for its train scope.
const QUICK2_IN_FORCE: &str =
    "/amendment_2026_11_19_exception_in_force_and_training_readings/exception_in_force";
/// Where the successor's record-only amendment pins the gate rows.
const QUICK2_GATE_PINS: &str = "/amendment_2026_11_19_gate_readings_and_row_pins/gate_rows_pins";

/// The registration an export is bound to: a closed table of two, keyed by the registration's
/// `exception` field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// The stopped J5 arm: train, synthetic-only and parity-floor, every one through the door
    /// (which refuses its stopped exception).
    J5,
    /// The successor: synthetic-only (the J4 floor, for the 50-step gate adapter) and gate-rows
    /// with no exception; train (agreed train rows and the floor) under its exception, through
    /// the door, once its in-force amendment is in the registration.
    Quick2,
}

impl Bound {
    pub fn registration_rel(self) -> &'static str {
        match self {
            Bound::J5 => REGISTRATION_REL,
            Bound::Quick2 => QUICK2_REGISTRATION_REL,
        }
    }

    pub fn admits(self, scope: &str) -> bool {
        match self {
            Bound::J5 => matches!(scope, "train" | "synthetic-only" | "parity-floor"),
            Bound::Quick2 => matches!(scope, "synthetic-only" | "gate-rows" | "train"),
        }
    }
}
const REGISTRATION_FORMAT: &str = "lappi-job-preregistration.v1";
const POOL_REPORT_FORMAT: &str = "qd-job-pool.v2";
/// The keys of one `rows.jsonl` line, exactly. Nothing that names a posting, a teacher or a
/// reading is among them, and the tests assert this set.
pub const ROW_KEYS: [&str; 7] = ["i", "slot", "source", "ids", "label", "k", "letters"];
/// The suffix of the Mac-only index file.
pub const INDEX_SUFFIX: &str = ".mac-index.jsonl";

const MAX_ROWS_BYTES: u64 = 1 << 30;
const MAX_SMALL_BYTES: u64 = 16 << 20;
const MAX_TOKENIZER_BYTES: u64 = 64 << 20;

/// Where the export reads from and writes to.
pub struct Inputs<'a> {
    pub registration: &'a Path,
    pub tokenizer: &'a Path,
    pub floor_rows: &'a Path,
    pub rows: Rows<'a>,
    pub out: &'a Path,
    /// The commit the exporter runs from (`main` takes it from a clean tree).
    pub code_commit: &'a str,
    /// The sha256 the door requires of the manifest's `pins.agreed_rows_sha256`. The binary passes
    /// the compiled pool pin; only tests pass another.
    pub door_pool_pin: &'a str,
    /// The exceptions the door refuses as stopped. The binary passes
    /// `qd_preflight::pool_policy::STOPPED_EXCEPTIONS`; only tests pass another.
    pub door_stopped: &'a [(&'a str, &'a str)],
}

pub struct PoolPaths<'a> {
    pub report: &'a Path,
    pub agreed_rows: &'a Path,
}

/// Which rows an export holds. Only `Train` opens a pool file.
pub enum Rows<'a> {
    /// The agreed train rows, then the floor, as slot prompts.
    Train(PoolPaths<'a>),
    /// The floor only, as slot prompts (the CUDA 50-step smoke).
    SyntheticOnly,
    /// The floor only, each row's ids its bare context as `cut_verbatim` cut it for the J4 floor
    /// features (the CUDA parity smoke's input).
    ParityFloor,
    /// The successor's gate rows: the generated gate floor (`qd-prep job-floor`, its own config),
    /// minus every row whose context the J4 floor holds, as slot prompts.
    GateRows(&'a Path),
}

impl Rows<'_> {
    /// The manifest's `rows_scope`.
    pub fn scope(&self) -> &'static str {
        match self {
            Rows::Train(_) => "train",
            Rows::SyntheticOnly => "synthetic-only",
            Rows::ParityFloor => "parity-floor",
            Rows::GateRows(_) => "gate-rows",
        }
    }
}

/// What an export wrote, as counts (never text).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Summary {
    pub rows: u64,
    pub real: u64,
    pub synthetic: u64,
    pub max_len: usize,
    pub rows_sha256: String,
    pub out: PathBuf,
    pub index: PathBuf,
}

pub(crate) struct Pins {
    pub(crate) agreed_rows: String,
    pub(crate) pool_report: String,
    pub(crate) floor_rows: String,
    pub(crate) base_safetensors: String,
    /// The successor's gate pins, from its amendment (absent for J5).
    gate: Option<GatePins>,
    /// The successor's exception is in force (its amendment is present).
    quick2_in_force: bool,
}

struct GatePins {
    /// `qd-prep job-floor`'s rows.jsonl, before the filter.
    generated: String,
    /// The kept lines (each with its newline), after the filter.
    filtered: String,
    /// Rows per family after the filter.
    n_slot: BTreeMap<String, u64>,
}

fn gate_pins(reg: &Value, contract: &SlotContract) -> Result<Option<GatePins>, String> {
    let Some(g) = reg.pointer(QUICK2_GATE_PINS) else {
        return Ok(None);
    };
    let at = |key: &str| pin_of(reg, &format!("{QUICK2_GATE_PINS}/{key}"));
    let counts = g
        .get("n_slot_after_filter")
        .and_then(Value::as_object)
        .ok_or("the gate pins state no n_slot_after_filter object")?;
    let families = contract.families();
    let mut n_slot = BTreeMap::new();
    for family in &families {
        let n = counts
            .get(*family)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("the gate pins state no integer count for {family}"))?;
        n_slot.insert((*family).to_owned(), n);
    }
    if counts.len() != families.len() {
        return Err(format!(
            "the gate pins count a family outside slot contract {:?}",
            contract.contract_id
        ));
    }
    Ok(Some(GatePins {
        generated: at("floor_rows_jsonl_sha256")?,
        filtered: at("filtered_rows_sha256")?,
        n_slot,
    }))
}

/// One projected row and the Mac-side identity of its source.
struct Projected {
    slot: String,
    source: &'static str,
    ids: Vec<u32>,
    label: usize,
    k: usize,
    letters: Vec<u32>,
    index: Value,
    vani: Option<VaniRow>,
}

pub(crate) fn read(path: &Path, max: u64, what: &str) -> Result<Vec<u8>, String> {
    refuse_training_input(path, what)?;
    if path.file_name().is_some_and(|n| n == "summary.txt") {
        return Err(format!(
            "{what} {} is named summary.txt: the owner's target summary is never an input of the export",
            path.display()
        ));
    }
    files::read_bounded(path, max, what)
}

pub(crate) fn text_of(v: &Value, key: &str, at: &str) -> Result<String, String> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("{at}: no string {key:?}"))
}

fn pin_of(reg: &Value, pointer: &str) -> Result<String, String> {
    let s = reg
        .pointer(pointer)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("the registration has no string at {pointer}"))?;
    if s.len() != 64
        || !s
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(format!(
            "the registration's {pointer} is not a lowercase sha256"
        ));
    }
    Ok(s.to_owned())
}

/// A registration file (`lappi-job-preregistration.v1`) parsed, with the sha256 of its bytes.
fn load_registration(path: &Path) -> Result<(Value, String), String> {
    let bytes = read(path, MAX_SMALL_BYTES, "the registration")?;
    let reg: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("the registration: not JSON: {e}"))?;
    if reg["format"].as_str() != Some(REGISTRATION_FORMAT) {
        return Err(format!("the registration is not {REGISTRATION_FORMAT}"));
    }
    Ok((reg, sha256_hex(&bytes)))
}

/// The four row and base pins every registration of this format states, at the same pointers.
fn row_pins(reg: &Value) -> Result<Pins, String> {
    Ok(Pins {
        agreed_rows: pin_of(reg, "/rows/train_real/rows_sha256")?,
        pool_report: pin_of(reg, "/rows/train_real/pool_report_sha256")?,
        floor_rows: pin_of(reg, "/rows/train_synthetic/rows_sha256")?,
        base_safetensors: pin_of(reg, "/base/safetensors_sha256")?,
        gate: None,
        quick2_in_force: false,
    })
}

/// The row and base pins of a registration, with no exception binding read or implied: for an
/// export that never leaves the Mac (`r1_export`). Returns the pins, the file's sha256 and the
/// parsed file (for the pins only that export reads, such as its exclusion-list pin).
pub(crate) fn registration_row_pins(path: &Path) -> Result<(Pins, String, Value), String> {
    let (reg, sha) = load_registration(path)?;
    let pins = row_pins(&reg)?;
    Ok((pins, sha, reg))
}

fn registration_contract(reg: &Value) -> Result<&'static SlotContract, String> {
    let by_id = match reg.get("slot_contract") {
        None | Some(Value::Null) => None,
        Some(Value::String(id)) => Some(contract_by_id(id)?),
        Some(_) => return Err("the registration's slot_contract is not a string".into()),
    };
    let by_ver = match reg.get("fixture_version") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let ver = v
                .as_u64()
                .ok_or_else(|| "the registration's fixture_version is not an integer".to_owned())?;
            Some(contract_by_fixture_version(ver)?)
        }
    };
    match (by_id, by_ver) {
        (None, None) => Ok(default_v1()),
        (Some(c), None) | (None, Some(c)) => Ok(c),
        (Some(c_id), Some(c_ver)) if c_id.contract_id == c_ver.contract_id => Ok(c_id),
        (Some(c_id), Some(c_ver)) => Err(format!(
            "the registration's fixture_version is {}, but slot_contract {:?} pins {}",
            c_ver.fixture_version, c_id.contract_id, c_id.fixture_version
        )),
    }
}

fn read_registration(path: &Path) -> Result<(Bound, Pins, String, &'static SlotContract), String> {
    let (reg, registration_sha256) = load_registration(path)?;
    let contract = registration_contract(&reg)?;
    let bound = match reg["exception"].as_str() {
        Some(J5_EXCEPTION_ID) => Bound::J5,
        Some(QUICK2_EXCEPTION_ID) => Bound::Quick2,
        _ => {
            return Err(format!(
                "the registration names neither {J5_EXCEPTION_ID} nor {QUICK2_EXCEPTION_ID}"
            ));
        }
    };
    let pins = Pins {
        gate: match bound {
            Bound::Quick2 => gate_pins(&reg, contract)?,
            Bound::J5 => None,
        },
        quick2_in_force: bound == Bound::Quick2
            && reg
                .pointer(QUICK2_IN_FORCE)
                .and_then(|v| v.get("id"))
                .and_then(Value::as_str)
                == Some(QUICK2_EXCEPTION_ID),
        ..row_pins(&reg)?
    };
    Ok((bound, pins, registration_sha256, contract))
}

/// `Err` unless `bytes` hash to `want`.
pub(crate) fn held_to_pin(what: &str, bytes: &[u8], want: &str) -> Result<(), String> {
    let got = sha256_hex(bytes);
    if got == want {
        Ok(())
    } else {
        Err(format!(
            "{what} hashes to {got}, not its registered pin {want}"
        ))
    }
}

/// The slot (`role_fit`, `domain_fit`, ...) of a family under `contract`.
pub(crate) fn slot_of_family_for_contract<'a>(
    contract: &'a SlotContract,
    family: &str,
) -> Result<&'a str, String> {
    contract.slot_of_family(family)
}

/// The slot (`role_fit`) of a family (`career.jd_role_fit`) under the v1 four-slot contract.
pub(crate) fn slot_of_family(family: &str) -> Result<&str, String> {
    slot_of_family_for_contract(default_v1(), family)
}

fn spec_for<'a>(specs: &'a [Spec], family: &str) -> Result<&'a Spec, String> {
    specs
        .iter()
        .find(|s| s.task == family)
        .ok_or_else(|| "a family with no fixture spec".into())
}

/// The screens over one rendered text: residual PII, then a credential-shaped string. The kinds
/// are static names, never the text.
pub(crate) fn screen(what: &str, text: &str) -> Result<(), String> {
    let kinds = residual(text);
    if !kinds.is_empty() {
        return Err(format!(
            "{what} still carries {kinds:?} after the pool's redaction"
        ));
    }
    if let Some(prefix) = qd_runtime::caller_record::secret_like_prefix(text) {
        return Err(format!(
            "{what} carries a credential-shaped string (prefix {prefix:?})"
        ));
    }
    Ok(())
}

pub(crate) fn project(
    spec: &Spec,
    letters_all: &[u32],
    prompt: &Prompt,
    prompt_text: &str,
    context_text: &str,
    label: usize,
    at: &str,
) -> Result<(Vec<u32>, usize, Vec<u32>), String> {
    screen(&format!("{at}: the rendered context"), context_text)?;
    screen(&format!("{at}: the rendered prompt"), prompt_text)?;
    let k = spec.options.len();
    if k == 0 || k > letters_all.len() - 1 || label >= k {
        return Err(format!("{at}: label {label} is outside {k} options"));
    }
    Ok((prompt.ids.clone(), k, letters_all[..k].to_vec()))
}

/// One validated agreed pool row, as [`for_each_pool_row`] hands it on: the family, its fixture
/// spec, the gold option index, the context `synth_career::render` made of the row (bare branch:
/// no target summary) and whether the render cut it, plus the parsed line for its identity fields.
pub(crate) struct PoolRow<'s> {
    pub(crate) family: String,
    pub(crate) spec: &'s Spec,
    pub(crate) label: usize,
    pub(crate) context: String,
    pub(crate) byte_cut: bool,
    /// `agreed rows line N`, for errors.
    pub(crate) at: String,
    /// 1-based line in the agreed rows file.
    pub(crate) line: usize,
    pub(crate) v: Value,
}

/// Read the pool report and the agreed rows, each held to its registered pin, and hand every row
/// to `f` in file order once its split, family, slot, source and label are checked. The agreed
/// rows' line count is then held to the report's. Every export of agreed rows reads them here.
pub(crate) fn for_each_pool_row<'s>(
    pool: &PoolPaths<'_>,
    pins: &Pins,
    specs: &'s [Spec],
    mut f: impl FnMut(PoolRow<'s>) -> Result<(), String>,
) -> Result<(), String> {
    let report_bytes = read(pool.report, MAX_SMALL_BYTES, "the pool report")?;
    held_to_pin("the pool report", &report_bytes, &pins.pool_report)?;
    let report: Value = serde_json::from_slice(&report_bytes)
        .map_err(|e| format!("the pool report: not JSON: {e}"))?;
    if report["format"].as_str() != Some(POOL_REPORT_FORMAT) {
        return Err(format!("the pool report is not {POOL_REPORT_FORMAT}"));
    }
    if report
        .pointer("/pools/agreed/source")
        .and_then(Value::as_str)
        != Some(VANI_AGREED_SOURCE)
    {
        return Err(format!(
            "the pool report's agreed pool is not source {VANI_AGREED_SOURCE}"
        ));
    }
    let recorded = report
        .pointer("/pools/agreed/files/rows.jsonl/sha256")
        .and_then(Value::as_str)
        .ok_or("the pool report records no sha256 for agreed/rows.jsonl")?;
    if recorded != pins.agreed_rows {
        return Err(format!(
            "the pool report records {recorded} for agreed/rows.jsonl, not the registered pin {}",
            pins.agreed_rows
        ));
    }
    let bytes = read(pool.agreed_rows, MAX_ROWS_BYTES, "the agreed rows")?;
    held_to_pin("the agreed rows", &bytes, &pins.agreed_rows)?;
    let want_rows = report
        .pointer("/pools/agreed/files/rows.jsonl/rows")
        .and_then(Value::as_u64)
        .ok_or("the pool report records no row count for agreed/rows.jsonl")?;
    let text =
        std::str::from_utf8(&bytes).map_err(|_| "the agreed rows are not UTF-8".to_owned())?;
    let mut seen = 0u64;
    for (n, raw) in text.lines().enumerate() {
        seen += 1;
        let at = format!("agreed rows line {}", n + 1);
        let v: Value = serde_json::from_str(raw).map_err(|_| format!("{at}: not JSON"))?;
        if v["split"].as_str() != Some("train") {
            return Err(format!("{at}: split is not train"));
        }
        let family = text_of(&v, "family_id", &at)?;
        let spec = spec_for(specs, &family).map_err(|e| format!("{at}: {e}"))?;
        if v["slot"].as_str() != Some(spec.slot.as_str()) {
            return Err(format!("{at}: slot disagrees with family_id"));
        }
        let source_id = text_of(&v, "source_id", &at)?;
        let source = text_of(&v, "source", &at)?;
        if !is_exact_vani_agreed([source_id.as_str(), source.as_str()])
            || source_id != VANI_AGREED_SOURCE
            || source != VANI_AGREED_SOURCE
        {
            return Err(format!("{at}: source is not exactly {VANI_AGREED_SOURCE}"));
        }
        let label_name = text_of(&v, "label", &at)?;
        let label = spec
            .options
            .iter()
            .position(|o| *o == label_name)
            .ok_or_else(|| format!("{at}: a label outside the slot's options"))?;
        let (title, location, context) = (
            text_of(&v, "title", &at)?,
            text_of(&v, "location", &at)?,
            text_of(&v, "context", &at)?,
        );
        let (rendered_context, byte_cut) = synth_career::render(&title, &location, &context, "");
        f(PoolRow {
            family,
            spec,
            label,
            context: rendered_context,
            byte_cut,
            at,
            line: n + 1,
            v,
        })?;
    }
    if seen != want_rows {
        return Err(format!(
            "the agreed rows hold {seen} lines, not the pool report's {want_rows}"
        ));
    }
    Ok(())
}

fn real_rows(
    pool: &PoolPaths<'_>,
    pins: &Pins,
    tok: &tokenizers::Tokenizer,
    added: &std::collections::HashSet<u32>,
    letters: &[u32],
    specs: &[Spec],
    first: u64,
) -> Result<Vec<Projected>, String> {
    let mut out = Vec::new();
    for_each_pool_row(pool, pins, specs, |r| {
        let at = &r.at;
        let (prompt, prompt_text) =
            zero_shot::build_prompt_from_context(tok, added, r.spec, &r.context, r.byte_cut)
                .map_err(|e| format!("{at}: {e}"))?;
        let ordinal = first + out.len() as u64;
        let (ids, k, letters) = project(
            r.spec,
            letters,
            &prompt,
            &prompt_text,
            &r.context,
            r.label,
            &format!("row {ordinal} ({at})"),
        )?;
        out.push(Projected {
            slot: r.family.clone(),
            source: "real",
            ids,
            label: r.label,
            k,
            letters,
            index: json!({
                "i": ordinal, "pool": "agreed", "line": r.line, "slot": r.family,
                "id": r.v["id"], "posting_key": r.v["posting_key"],
                "row_version_sha256": r.v["row_version_sha256"],
            }),
            vani: Some(VaniRow {
                id: format!("{ordinal}"),
                exact_source: true,
                family_id: r.family,
            }),
        });
        Ok(())
    })?;
    Ok(out)
}

/// The J4 floor's text, held to its registered pin.
pub(crate) fn floor_text(path: &Path, pins: &Pins) -> Result<String, String> {
    let bytes = read(path, MAX_ROWS_BYTES, "the floor rows")?;
    held_to_pin("the floor rows", &bytes, &pins.floor_rows)?;
    String::from_utf8(bytes).map_err(|_| "the floor rows are not UTF-8".to_owned())
}

/// One `qd-job-floor.v1` line's context sha256, recomputed from its bytes and held to the line's
/// own `context_sha256`.
fn context_sha(v: &Value, at: &str) -> Result<String, String> {
    let context = text_of(v, "context", at)?;
    let got = sha256_hex(context.as_bytes());
    if v["context_sha256"].as_str() != Some(got.as_str()) {
        return Err(format!("{at}: context_sha256 is not the context's sha256"));
    }
    Ok(got)
}

/// The gate rows: the generated gate floor held to its pin, minus every line whose context the J4
/// floor holds (any slot or class), the kept lines held to the filtered pin and per-family counts.
/// Returns the kept text and the dropped count.
fn gate_text(gate: &Path, floor: &str, pins: &Pins) -> Result<(String, u64), String> {
    let gp = pins
        .gate
        .as_ref()
        .ok_or("the registration pins no gate rows (its gate amendment is absent)")?;
    let (kept, dropped, n_slot) = filter_gate_rows(gate, floor, &gp.generated, &gp.filtered)?;
    if n_slot != gp.n_slot {
        return Err(format!(
            "the filtered gate rows count {n_slot:?} per family, not the pinned {:?}",
            gp.n_slot
        ));
    }
    Ok((kept, dropped))
}

/// The generated gate floor at `gate` less every row whose context the J4 floor `floor` holds
/// (context_sha256 recomputed and held to each line's own): the generated file held to
/// `generated`, the kept lines (in file order, each with its newline) to `filtered`. Returns the
/// kept text, the dropped count and the kept rows per family. j5-export's gate rows and
/// r1-export's gate-rows scope both read the gate floor through this.
pub(crate) fn filter_gate_rows(
    gate: &Path,
    floor: &str,
    generated: &str,
    filtered: &str,
) -> Result<(String, u64, BTreeMap<String, u64>), String> {
    let mut j4 = std::collections::HashSet::new();
    for (n, raw) in floor.lines().enumerate() {
        let at = format!("floor rows line {}", n + 1);
        let v: Value = serde_json::from_str(raw).map_err(|_| format!("{at}: not JSON"))?;
        j4.insert(context_sha(&v, &at)?);
    }
    let bytes = read(gate, MAX_ROWS_BYTES, "the gate rows")?;
    held_to_pin("the gate rows", &bytes, generated)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| "the gate rows are not UTF-8".to_owned())?;
    let (mut kept, mut dropped) = (String::new(), 0u64);
    let mut n_slot: BTreeMap<String, u64> = BTreeMap::new();
    for (n, raw) in text.lines().enumerate() {
        let at = format!("gate rows line {}", n + 1);
        let v: Value = serde_json::from_str(raw).map_err(|_| format!("{at}: not JSON"))?;
        if j4.contains(&context_sha(&v, &at)?) {
            dropped += 1;
            continue;
        }
        *n_slot.entry(text_of(&v, "family", &at)?).or_default() += 1;
        kept.push_str(raw);
        kept.push('\n');
    }
    held_to_pin("the filtered gate rows", kept.as_bytes(), filtered)?;
    Ok((kept, dropped, n_slot))
}

/// One validated floor-format line (`qd-job-floor.v1`), as [`for_each_floor_row`] hands it on.
pub(crate) struct FloorRow<'s> {
    pub(crate) family: String,
    pub(crate) spec: &'s Spec,
    pub(crate) label: usize,
    /// The context verbatim: `synth_career::render`'s output byte for byte.
    pub(crate) context: String,
    /// `<pool> rows line N`, for errors.
    pub(crate) at: String,
    /// 1-based line.
    pub(crate) line: usize,
    pub(crate) v: Value,
}

/// Hand every floor-format line of `text` to `f` in file order once its family, slot, class and
/// context size are checked; `pool` names the lines in errors. A text with no line is refused.
pub(crate) fn for_each_floor_row<'s>(
    text: &str,
    pool: &str,
    specs: &'s [Spec],
    mut f: impl FnMut(FloorRow<'s>) -> Result<(), String>,
) -> Result<(), String> {
    let mut lines = 0usize;
    for (n, raw) in text.lines().enumerate() {
        lines += 1;
        let at = format!("{pool} rows line {}", n + 1);
        let v: Value = serde_json::from_str(raw).map_err(|_| format!("{at}: not JSON"))?;
        let family = text_of(&v, "family", &at)?;
        let spec = spec_for(specs, &family).map_err(|e| format!("{at}: {e}"))?;
        if v["slot"].as_str() != Some(spec.slot.as_str()) {
            return Err(format!("{at}: slot disagrees with family"));
        }
        let label = usize::try_from(
            v["class_index"]
                .as_u64()
                .ok_or_else(|| format!("{at}: no class_index"))?,
        )
        .map_err(|_| format!("{at}: class_index overflows"))?;
        if spec.options.get(label).map(String::as_str) != v["class"].as_str() {
            return Err(format!(
                "{at}: class and class_index disagree with the fixture"
            ));
        }
        let context = text_of(&v, "context", &at)?;
        if context.len() > synth_career::MAX_CONTEXT_BYTES {
            return Err(format!(
                "{at}: a context over the render's {} bytes",
                synth_career::MAX_CONTEXT_BYTES
            ));
        }
        f(FloorRow {
            family,
            spec,
            label,
            context,
            at,
            line: n + 1,
            v,
        })?;
    }
    if lines == 0 {
        return Err(format!("the {pool} rows hold no line"));
    }
    Ok(())
}

/// Floor-format lines (`qd-job-floor.v1`) as projected rows; `pool` names them in the index.
#[allow(clippy::too_many_arguments)]
fn render_floor(
    text: &str,
    pool: &str,
    tok: &tokenizers::Tokenizer,
    added: &std::collections::HashSet<u32>,
    letters: &[u32],
    specs: &[Spec],
    first: u64,
    bare: bool,
) -> Result<Vec<Projected>, String> {
    let mut out = Vec::new();
    for_each_floor_row(text, pool, specs, |r| {
        let at = &r.at;
        let (prompt, prompt_text) =
            zero_shot::build_prompt_from_context(tok, added, r.spec, &r.context, false)
                .map_err(|e| format!("{at}: {e}"))?;
        let ordinal = first + out.len() as u64;
        let (ids, k, letters) = project(
            r.spec,
            letters,
            &prompt,
            &prompt_text,
            &r.context,
            r.label,
            &format!("row {ordinal} ({at})"),
        )?;
        let ids = if bare {
            cut_verbatim(tok, &r.context)
                .map_err(|e| format!("row {ordinal} ({at}): {e}"))?
                .tokens
        } else {
            ids
        };
        out.push(Projected {
            slot: r.family.clone(),
            source: "synthetic",
            ids,
            label: r.label,
            k,
            letters,
            index: json!({
                "i": ordinal, "pool": pool, "line": r.line, "slot": r.family,
                "r": r.v["r"], "context_sha256": r.v["context_sha256"],
            }),
            vani: None,
        });
        Ok(())
    })?;
    Ok(out)
}

/// Write the Mac-only `index` (read-only) beside `out`, then `out/` holding `entries` (each
/// read-only), whole or not at all; a failed directory write removes the index again. Every export
/// with a Mac-only index (j5-export, r1-export) writes through here.
pub(crate) fn write_with_index(
    out: &Path,
    index: &Path,
    index_body: &[u8],
    entries: &[(&str, &[u8])],
) -> Result<(), String> {
    files::write_new_file(index, index_body)?;
    set_read_only(index)?;
    let written = files::write_new_dir(out, |dir| {
        for (name, bytes) in entries {
            let path = dir.join(name);
            files::write_synced_new(&path, bytes)?;
            set_read_only(&path)?;
        }
        Ok(())
    });
    if let Err(e) = written {
        return Err(match std::fs::remove_file(index) {
            Ok(()) => e,
            Err(r) => format!("{e}; and {} was left: {r}", index.display()),
        });
    }
    Ok(())
}

/// `<out>.mac-index.jsonl`, beside the export directory.
pub fn index_path(out: &Path) -> Result<PathBuf, String> {
    let name = out
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("{}: no file name", out.display()))?;
    Ok(out.with_file_name(format!("{name}{INDEX_SUFFIX}")))
}

fn joined(lines: &[String]) -> String {
    let mut s = lines.join("\n");
    if !s.is_empty() {
        s.push('\n');
    }
    s
}

/// Run the export. Nothing is written until every input is pinned, every row is screened and the
/// door has passed the manifest; the output directory is then written whole or not at all.
pub fn run(io: &Inputs<'_>) -> Result<Summary, String> {
    if check_held_out_path(io.out).is_ok() {
        return Err(format!(
            "{} carries a held-out marker; training rows must be readable by training",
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
    let (bound, pins, registration_sha256, contract) = read_registration(io.registration)?;
    let scope = io.rows.scope();
    if !bound.admits(scope) {
        return Err(format!(
            "{} admits no {scope} export",
            bound.registration_rel()
        ));
    }
    if bound == Bound::Quick2 && scope == "train" && !pins.quick2_in_force {
        return Err(format!(
            "{QUICK2_EXCEPTION_ID} is not in force in the registration: a quick2 train export needs \
             its amendment_2026_11_19_exception_in_force_and_training_readings"
        ));
    }
    let tok_bytes = read(io.tokenizer, MAX_TOKENIZER_BYTES, "the tokenizer")?;
    let tokenizer_sha256 = sha256_hex(&tok_bytes);
    let tok = tokenizers::Tokenizer::from_bytes(&tok_bytes)
        .map_err(|_| "the tokenizer.json cannot be parsed".to_owned())?;
    let letters = zero_shot::letter_ids(&tok)?;
    let added = zero_shot::added_ids(&tok);
    let specs = synth_career::fixture_for_contract(contract)?;

    let mut rows = match &io.rows {
        Rows::Train(pool) => real_rows(pool, &pins, &tok, &added, &letters, &specs, 0)?,
        Rows::SyntheticOnly | Rows::ParityFloor | Rows::GateRows(_) => Vec::new(),
    };
    let first = rows.len() as u64;
    let bare = matches!(io.rows, Rows::ParityFloor);
    let floor = floor_text(io.floor_rows, &pins)?;
    let (text, pool, dropped) = match &io.rows {
        Rows::GateRows(gate) => {
            let (kept, dropped) = gate_text(gate, &floor, &pins)?;
            (kept, "gate", Some(dropped))
        }
        _ => (floor, "floor", None),
    };
    rows.extend(render_floor(
        &text, pool, &tok, &added, &letters, &specs, first, bare,
    )?);

    let mut by_slot: BTreeMap<&str, u64> = BTreeMap::new();
    let (mut real, mut synthetic, mut max_len) = (0u64, 0u64, 0usize);
    let mut lines = Vec::with_capacity(rows.len());
    let mut index_lines = Vec::with_capacity(rows.len());
    for (i, r) in rows.iter().enumerate() {
        *by_slot.entry(r.slot.as_str()).or_default() += 1;
        match r.source {
            "real" => real += 1,
            _ => synthetic += 1,
        }
        max_len = max_len.max(r.ids.len());
        lines.push(
            json!({"i": i as u64, "slot": r.slot, "source": r.source, "ids": r.ids,
                   "label": r.label, "k": r.k, "letters": r.letters})
            .to_string(),
        );
        index_lines.push(r.index.to_string());
    }
    let body = joined(&lines);
    let rows_sha256 = sha256_hex(body.as_bytes());
    let counts = json!({
        "rows": rows.len() as u64,
        "by_slot": by_slot,
        "by_source": {"real": real, "synthetic": synthetic},
        "max_len": max_len,
    });
    let files_entry =
        json!([{"name": "rows.jsonl", "sha256": rows_sha256, "bytes": body.len() as u64}]);
    let vani: Vec<VaniRow> = rows.iter().filter_map(|r| r.vani.clone()).collect();
    let tokens: u64 = rows.iter().map(|r| r.ids.len() as u64).sum();
    let door_bound = match (bound, scope) {
        (Bound::J5, _) => Some((J5_EXCEPTION_ID, REGISTRATION_REL)),
        (Bound::Quick2, "train") => Some((QUICK2_EXCEPTION_ID, QUICK2_REGISTRATION_REL)),
        (Bound::Quick2, _) => None,
    };
    let manifest = match door_bound {
        Some((exception, registration)) => {
            let mut c = counts;
            if bound == Bound::Quick2 {
                c["tokens"] = json!(tokens);
            }
            let mut manifest = json!({
                "format": J5_EXPORT_FORMAT,
                "exception": exception,
                "registration": registration,
                "registration_sha256": registration_sha256,
                "split": "train",
                "redacted": true,
                "run_target": format!("cloud-train-rows:{exception}"),
                "rows_scope": scope,
                "pins": {
                    "agreed_rows_sha256": pins.agreed_rows,
                    "pool_report_sha256": pins.pool_report,
                    "floor_rows_sha256": pins.floor_rows,
                    "base_safetensors_sha256": pins.base_safetensors,
                    "tokenizer_json_sha256": tokenizer_sha256,
                },
                "counts": c,
                "files": files_entry,
                "code_commit": io.code_commit,
            });
            if contract.contract_id != CONTRACT_V1_4SLOT {
                manifest["slot_contract"] = json!(contract.contract_id);
                manifest["fixture_version"] = json!(contract.fixture_version);
            }
            // Only a train scope reaches the door: J5's synthetic scopes are refused there as stopped
            // anyway, and the door admits rows_scope train only.
            let checked_manifest = if scope == "train" {
                manifest.clone()
            } else {
                let mut m = manifest.clone();
                m["rows_scope"] = json!("train");
                m
            };
            check_cloud_train_rows(
                exception,
                &vani,
                Some(&checked_manifest),
                io.door_pool_pin,
                io.door_stopped,
            )
            .map_err(|e| {
                format!("the export manifest does not pass the cloud-train-rows door: {e}")
            })?;
            manifest
        }
        None => {
            // Synthetic rows only: no exception is in force here, so no row of a pool may be here.
            if !vani.is_empty() || real != 0 {
                return Err(
                    "a quick2 synthetic export holds a pool row; it exports synthetic rows only"
                        .into(),
                );
            }
            let mut p = json!({
                "floor_rows_sha256": pins.floor_rows,
                "base_safetensors_sha256": pins.base_safetensors,
                "tokenizer_json_sha256": tokenizer_sha256,
            });
            let mut c = counts;
            c["tokens"] = json!(tokens);
            if let (Some(gp), Some(dropped)) = (&pins.gate, dropped) {
                p["gate_rows_sha256"] = json!(gp.generated);
                p["gate_filtered_rows_sha256"] = json!(gp.filtered);
                c["dropped_as_j4_floor"] = json!(dropped);
            }
            let mut manifest = json!({
                "format": J5_EXPORT_FORMAT,
                "exception": Value::Null,
                "registration": QUICK2_REGISTRATION_REL,
                "registration_sha256": registration_sha256,
                "split": "train",
                "synthetic": true,
                "run_target": "cloud",
                "rows_scope": scope,
                "pins": p,
                "counts": c,
                "files": files_entry,
                "code_commit": io.code_commit,
            });
            if contract.contract_id != CONTRACT_V1_4SLOT {
                manifest["slot_contract"] = json!(contract.contract_id);
                manifest["fixture_version"] = json!(contract.fixture_version);
            }
            manifest
        }
    };

    let index_body = joined(&index_lines);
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
        rows: rows.len() as u64,
        real,
        synthetic,
        max_len,
        rows_sha256,
        out: io.out.to_owned(),
        index,
    })
}
