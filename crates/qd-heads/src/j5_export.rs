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
//!   whose `split` is not `train`, a family outside the four `career.jd_*` slots, a source that is
//!   not exactly `vani-agreed`, a label outside the slot's options;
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
//! Output: `<out>/{rows.jsonl, manifest.json}` and nothing else, plus `<out>.mac-index.jsonl`
//! beside the directory, never inside it: it maps each ordinal back to its source row (pool line,
//! row id, posting key, row_version_sha256) and never uploads. No error names a row's text.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use qd_preflight::pool_policy::{
    J5_EXCEPTION_ID, J5_EXPORT_FORMAT, J5_FAMILIES, VaniRow, check_cloud_train_rows,
    is_exact_vani_agreed,
};
use qd_prep::files;
use qd_prep::heldout::{check_held_out_path, refuse_training_input};
use qd_prep::job_pairs::set_read_only;
use qd_prep::redact::residual;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use qd_prep::vani_pool::VANI_AGREED_SOURCE;
use qd_span_extract::posting_features::cut_verbatim;
use serde_json::{Value, json};

use crate::zero_shot::{self, Prompt};

/// The registration the exception is bound to, as the manifest names it.
pub const REGISTRATION_REL: &str = "campaign/job-model-j5-lora-quick-preregistered.json";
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
}

impl Rows<'_> {
    /// The manifest's `rows_scope`.
    pub fn scope(&self) -> &'static str {
        match self {
            Rows::Train(_) => "train",
            Rows::SyntheticOnly => "synthetic-only",
            Rows::ParityFloor => "parity-floor",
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

struct Pins {
    agreed_rows: String,
    pool_report: String,
    floor_rows: String,
    base_safetensors: String,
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

fn read(path: &Path, max: u64, what: &str) -> Result<Vec<u8>, String> {
    refuse_training_input(path, what)?;
    if path.file_name().is_some_and(|n| n == "summary.txt") {
        return Err(format!(
            "{what} {} is named summary.txt: the owner's target summary is never an input of the export",
            path.display()
        ));
    }
    files::read_bounded(path, max, what)
}

fn text_of(v: &Value, key: &str, at: &str) -> Result<String, String> {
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

fn read_registration(path: &Path) -> Result<(Pins, String), String> {
    let bytes = read(path, MAX_SMALL_BYTES, "the registration")?;
    let reg: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("the registration: not JSON: {e}"))?;
    if reg["format"].as_str() != Some(REGISTRATION_FORMAT) {
        return Err(format!("the registration is not {REGISTRATION_FORMAT}"));
    }
    if reg["exception"].as_str() != Some(J5_EXCEPTION_ID) {
        return Err(format!("the registration does not name {J5_EXCEPTION_ID}"));
    }
    let pins = Pins {
        agreed_rows: pin_of(&reg, "/rows/train_real/rows_sha256")?,
        pool_report: pin_of(&reg, "/rows/train_real/pool_report_sha256")?,
        floor_rows: pin_of(&reg, "/rows/train_synthetic/rows_sha256")?,
        base_safetensors: pin_of(&reg, "/base/safetensors_sha256")?,
    };
    Ok((pins, sha256_hex(&bytes)))
}

/// `Err` unless `bytes` hash to `want`.
fn held_to_pin(what: &str, bytes: &[u8], want: &str) -> Result<(), String> {
    let got = sha256_hex(bytes);
    if got == want {
        Ok(())
    } else {
        Err(format!(
            "{what} hashes to {got}, not its registered pin {want}"
        ))
    }
}

/// The slot (`role_fit`) of a family (`career.jd_role_fit`), only for the four.
fn slot_of_family(family: &str) -> Result<&str, String> {
    if !J5_FAMILIES.contains(&family) {
        return Err("a family outside the four career.jd slots".into());
    }
    family
        .strip_prefix("career.jd_")
        .ok_or_else(|| "a family outside the four career.jd slots".into())
}

fn spec_for<'a>(specs: &'a [Spec], family: &str) -> Result<&'a Spec, String> {
    specs
        .iter()
        .find(|s| s.task == family)
        .ok_or_else(|| "a family with no fixture spec".into())
}

/// The screens over one rendered text: residual PII, then a credential-shaped string. The kinds
/// are static names, never the text.
fn screen(what: &str, text: &str) -> Result<(), String> {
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

fn project(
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

fn real_rows(
    pool: &PoolPaths<'_>,
    pins: &Pins,
    tok: &tokenizers::Tokenizer,
    added: &std::collections::HashSet<u32>,
    letters: &[u32],
    specs: &[Spec],
    first: u64,
) -> Result<Vec<Projected>, String> {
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
    let mut out = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let at = format!("agreed rows line {}", n + 1);
        let v: Value = serde_json::from_str(raw).map_err(|_| format!("{at}: not JSON"))?;
        if v["split"].as_str() != Some("train") {
            return Err(format!("{at}: split is not train"));
        }
        let family = text_of(&v, "family_id", &at)?;
        let slot_name = slot_of_family(&family)
            .map_err(|e| format!("{at}: {e}"))?
            .to_owned();
        if v["slot"].as_str() != Some(slot_name.as_str()) {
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
        let spec = spec_for(specs, &family).map_err(|e| format!("{at}: {e}"))?;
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
        let (prompt, prompt_text) =
            zero_shot::build_prompt_from_context(tok, added, spec, &rendered_context, byte_cut)
                .map_err(|r| format!("{at}: {r}"))?;
        let ordinal = first + out.len() as u64;
        let (ids, k, letters) = project(
            spec,
            letters,
            &prompt,
            &prompt_text,
            &rendered_context,
            label,
            &format!("row {ordinal} ({at})"),
        )?;
        out.push(Projected {
            slot: family.clone(),
            source: "real",
            ids,
            label,
            k,
            letters,
            index: json!({
                "i": ordinal, "pool": "agreed", "line": n + 1, "slot": family,
                "id": v["id"], "posting_key": v["posting_key"],
                "row_version_sha256": v["row_version_sha256"],
            }),
            vani: Some(VaniRow {
                id: format!("{ordinal}"),
                exact_source: true,
                family_id: family,
            }),
        });
    }
    if out.len() as u64 != want_rows {
        return Err(format!(
            "the agreed rows hold {} lines, not the pool report's {want_rows}",
            out.len()
        ));
    }
    Ok(out)
}

fn floor_rows(
    path: &Path,
    pins: &Pins,
    tok: &tokenizers::Tokenizer,
    added: &std::collections::HashSet<u32>,
    letters: &[u32],
    specs: &[Spec],
    first: u64,
    bare: bool,
) -> Result<Vec<Projected>, String> {
    let bytes = read(path, MAX_ROWS_BYTES, "the floor rows")?;
    held_to_pin("the floor rows", &bytes, &pins.floor_rows)?;
    let text =
        std::str::from_utf8(&bytes).map_err(|_| "the floor rows are not UTF-8".to_owned())?;
    let mut out = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let at = format!("floor rows line {}", n + 1);
        let v: Value = serde_json::from_str(raw).map_err(|_| format!("{at}: not JSON"))?;
        let family = text_of(&v, "family", &at)?;
        let slot_name = slot_of_family(&family)
            .map_err(|e| format!("{at}: {e}"))?
            .to_owned();
        if v["slot"].as_str() != Some(slot_name.as_str()) {
            return Err(format!("{at}: slot disagrees with family"));
        }
        let spec = spec_for(specs, &family).map_err(|e| format!("{at}: {e}"))?;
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
        let (prompt, prompt_text) =
            zero_shot::build_prompt_from_context(tok, added, spec, &context, false)
                .map_err(|r| format!("{at}: {r}"))?;
        let ordinal = first + out.len() as u64;
        let (ids, k, letters) = project(
            spec,
            letters,
            &prompt,
            &prompt_text,
            &context,
            label,
            &format!("row {ordinal} ({at})"),
        )?;
        let ids = if bare {
            cut_verbatim(tok, &context)
                .map_err(|e| format!("row {ordinal} ({at}): {e}"))?
                .tokens
        } else {
            ids
        };
        out.push(Projected {
            slot: family.clone(),
            source: "synthetic",
            ids,
            label,
            k,
            letters,
            index: json!({
                "i": ordinal, "pool": "floor", "line": n + 1, "slot": family,
                "r": v["r"], "context_sha256": v["context_sha256"],
            }),
            vani: None,
        });
    }
    if out.is_empty() {
        return Err("the floor rows hold no line".into());
    }
    Ok(out)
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
    let (pins, registration_sha256) = read_registration(io.registration)?;
    let tok_bytes = read(io.tokenizer, MAX_TOKENIZER_BYTES, "the tokenizer")?;
    let tokenizer_sha256 = sha256_hex(&tok_bytes);
    let tok = tokenizers::Tokenizer::from_bytes(&tok_bytes)
        .map_err(|_| "the tokenizer.json cannot be parsed".to_owned())?;
    let letters = zero_shot::letter_ids(&tok)?;
    let added = zero_shot::added_ids(&tok);
    let specs = synth_career::fixture()?;

    let mut rows = match &io.rows {
        Rows::Train(pool) => real_rows(pool, &pins, &tok, &added, &letters, &specs, 0)?,
        Rows::SyntheticOnly | Rows::ParityFloor => Vec::new(),
    };
    let first = rows.len() as u64;
    let bare = matches!(io.rows, Rows::ParityFloor);
    rows.extend(floor_rows(
        io.floor_rows,
        &pins,
        &tok,
        &added,
        &letters,
        &specs,
        first,
        bare,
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
    let manifest = json!({
        "format": J5_EXPORT_FORMAT,
        "exception": J5_EXCEPTION_ID,
        "registration": REGISTRATION_REL,
        "registration_sha256": registration_sha256,
        "split": "train",
        "redacted": true,
        "run_target": format!("cloud-train-rows:{J5_EXCEPTION_ID}"),
        "rows_scope": io.rows.scope(),
        "pins": {
            "agreed_rows_sha256": pins.agreed_rows,
            "pool_report_sha256": pins.pool_report,
            "floor_rows_sha256": pins.floor_rows,
            "base_safetensors_sha256": pins.base_safetensors,
            "tokenizer_json_sha256": tokenizer_sha256,
        },
        "counts": {
            "rows": rows.len() as u64,
            "by_slot": by_slot,
            "by_source": {"real": real, "synthetic": synthetic},
            "max_len": max_len,
        },
        "files": [{"name": "rows.jsonl", "sha256": rows_sha256, "bytes": body.len() as u64}],
        "code_commit": io.code_commit,
    });
    let vani: Vec<VaniRow> = rows.iter().filter_map(|r| r.vani.clone()).collect();
    check_cloud_train_rows(
        J5_EXCEPTION_ID,
        &vani,
        Some(&manifest),
        io.door_pool_pin,
        io.door_stopped,
    )
    .map_err(|e| format!("the export manifest does not pass the cloud-train-rows door: {e}"))?;

    let index_body = joined(&index_lines);
    files::write_new_file(&index, index_body.as_bytes())?;
    set_read_only(&index)?;
    let written = files::write_new_dir(io.out, |dir| {
        for (name, bytes) in [
            ("rows.jsonl", body.as_bytes().to_vec()),
            ("manifest.json", manifest.to_string().into_bytes()),
        ] {
            let path = dir.join(name);
            files::write_synced_new(&path, &bytes)?;
            set_read_only(&path)?;
        }
        Ok(())
    });
    if let Err(e) = written {
        return Err(match std::fs::remove_file(&index) {
            Ok(()) => e,
            Err(r) => format!("{e}; and {} was left: {r}", index.display()),
        });
    }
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
