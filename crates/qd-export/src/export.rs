//! The export: refuse everything that is wrong before writing anything, then stage the release
//! in a sibling directory and rename it into place only once every file is written and checked.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use qd_runtime::calibration::CalibrationTable;
use qd_runtime::hex;

use crate::bf16::{BadValue, FloatSource, check_finite_f32, to_bf16};
use crate::layout::{D17_PREFIX, D17_ROWS, D17_TENSOR, Layout, SPAN_PREFIX, TOWER_PREFIX};
use crate::refusal::{Refusal, RefusalKind, Result};
use crate::safetensors::{
    CHUNK_BYTES, Dtype, PlannedTensor, SafeTensorsFile, TensorInfo, Writer, sha256_file,
};

use qd_runtime::release::validate_trained_families;
/// The release's file names and manifest format. Owned by the reader, `qd_runtime::release`, so
/// the writer and the runtime cannot spell a file two ways. The first three are what the loader
/// opens (`qd-metal/src/config.rs:88`, `model.rs:896`, `backend.rs:331`); no serving loader reads
/// the span head yet (`GAP-J7-EXPORT-SPAN-HEAD-UNSERVED`); `qd-metal`'s `span` module does now,
/// and refuses a head whose provenance this export did not record ([`span_head_block`]).
pub use qd_runtime::release::{
    CALIBRATION_FILE, CONFIG_FILE, MANIFEST_FILE, MANIFEST_FORMAT, MAX_SMALL_FILE_BYTES,
    SPAN_HEAD_FILE, TOKENIZER_FILE, TRAINED_FAMILIES_KEY, WEIGHTS_FILE,
};

/// The 17-row readout delta (D17), F32 `[17, H]` as the one tensor `delta`. Present only when the
/// source carries `d17.delta`; `qd-metal` serves `embed[answer ids] + D17` when it is there.
pub const D17_FILE: &str = "d17.safetensors";

/// What the manifest's `span_head.serving_contract.version` names: the convention the head was
/// trained under and the loader implements (`qd-metal/src/span.rs`). A head exported under any
/// other version is refused by the loader, so a convention change cannot be read as the old one.
pub const SPAN_CONTRACT_VERSION: &str = "qd-span-head.v1";

/// The only averaged-head pre-registrations a release may cite: `(name, sha256 of the committed
/// campaign file)`. A pre-registration is bound by its content, not by a sentence in a file the
/// caller names: `campaign/v6-averaging-preregistered.json` (R7's primary row, whose inputs are v6
/// seeds that share one span-head init). An amendment changes the digest and so needs a reviewed
/// edit here and in `qd-metal`'s loader, which reads this same table.
pub const KNOWN_AVERAGED_PREREGISTRATIONS: [(&str, &str); 1] = [(
    "v6-averaging",
    "73ce1cbac9652b0fda5d170c029c8e147d5810c8fe08740439ddb9b7f9c0ceed",
)];

/// The D17 row order recorded in the manifest and required by the loader: the 16 option letters,
/// then noul (`qd_runtime::render::OPTION_LETTERS` + `NOUL_LETTER`).
/// The manifest's `d17` block for a D17 file whose sha256 is `sha256`: what
/// `qd_metal::weights::open_answer_delta` binds the file by (`sha256`, `hidden_size`,
/// `row_letters`). One builder for the export and the LoRA merge's release, so the two cannot
/// drift.
pub fn d17_block(sha256: &str, hidden: usize, shape: &[usize]) -> Value {
    json!({
        "file": D17_FILE,
        "sha256": sha256,
        "rows": D17_ROWS,
        "hidden_size": hidden,
        "tensor": D17_TENSOR,
        "dtype": "F32",
        "row_letters": d17_row_letters(),
        "serving": "embed[answer ids] + D17: answer row i is the embedding row of answer id i plus \
                    D17's row for that letter, summed in f32; D17 = 0 reproduces the \
                    tied-embedding readout bit for bit",
        "shape": shape,
    })
}

pub fn d17_row_letters() -> String {
    qd_runtime::render::OPTION_LETTERS
        .iter()
        .chain(std::iter::once(&qd_runtime::render::NOUL_LETTER))
        .map(|b| char::from(*b))
        .collect()
}

use crate::calibration_gate::{self, ExcludedFamily, FamilyShapes, GateRecord, is_shape_key};

/// Every tokenizer file copied from the base snapshot. `tokenizer.json` is the one the loader
/// reads and hashes into the backend's identity (`qd-metal/src/tokenizer.rs:28-37`); the other
/// three are what `transformers`' tokenizer loads beside it. All four are in the Qwen3.5-2B-Base
/// snapshot `b1485b2f`, and a snapshot missing one is not that snapshot.
pub const TOKENIZER_FILES: [&str; 4] = [
    TOKENIZER_FILE,
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
];

/// A source tensor dropped from the release on purpose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllowedExtra {
    pub name: String,
    pub reason: String,
}

impl AllowedExtra {
    /// `NAME=REASON`, both non-empty.
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        let (name, reason) = s
            .split_once('=')
            .ok_or_else(|| format!("{s:?} is not NAME=REASON"))?;
        let (name, reason) = (name.trim(), reason.trim());
        if name.is_empty() || reason.is_empty() {
            return Err(format!(
                "{s:?}: both the tensor name and the reason must be non-empty"
            ));
        }
        Ok(Self {
            name: name.to_string(),
            reason: reason.to_string(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct ExportRequest {
    /// The averaged checkpoint (`tools/ckpt_average.py --out`).
    pub source: PathBuf,
    /// Its manifest; `<source>.manifest.json` when `None` (`tools/ckpt_average.py:188`).
    pub source_manifest: Option<PathBuf>,
    /// The Qwen3.5-2B-Base snapshot directory: `config.json` and the tokenizer files.
    pub base_snapshot: PathBuf,
    /// Expected SHA-256 of the base snapshot's `tokenizer.json`, hex.
    pub tokenizer_sha256: String,
    /// The vocabulary the operator expects: the config, the embedding and the source manifest
    /// must all say this.
    pub expect_vocab_size: usize,
    pub calibration: Option<PathBuf>,
    /// The fit's own report for that table (`qd-calib-fit`'s `report.json`). Required with
    /// `calibration`: it holds the recorded calibration check the gate reads.
    pub calibration_report: Option<PathBuf>,
    /// Trained families deliberately not admitted, each with a recorded reason. Removed from
    /// `trained_families`; the only way past the calibration gate for a family.
    pub exclude_families: Vec<ExcludedFamily>,
    /// Required, and only allowed, when `calibration` is `None`: why this release has no table.
    /// Recorded as `calibration_absent_reason`. The runtime refuses such a release at load.
    pub uncalibrated_reason: Option<String>,
    /// The train split's data manifest the tower was trained from
    /// (`python/qd_data/manifest.py`, `split: "train"`). The release records its family set as
    /// `trained_families`, and the runtime refuses every other task (Fable's pipeline ruling,
    /// item 4). Required: a release that cannot say what it trained admits nothing.
    pub train_manifest: PathBuf,
    pub allow_extra: Vec<AllowedExtra>,
    /// The pre-registration that names the **averaged** span head as a primary row
    /// (`campaign/v6-averaging-preregistered.json`). Required for the loader to serve an averaged
    /// head at all: a five-seed weight average of independently initialised heads is a blend
    /// (`GAP-WEIGHT-AVERAGE-COLLAPSES-THE-SPAN-HEAD-2026-10-06`), and only a pre-registered row is
    /// served. Refused here when the source's `span_head_source` is not `mode: "averaged"`.
    pub averaged_head_preregistration: Option<PathBuf>,
    /// The ft ledger holding the completed ft rows named by the source manifest's `ft_row_ids`.
    /// Required with `averaged_head_preregistration`: the export reads each row's
    /// `recipe.span_head_init` and refuses unless every seed shared one head init
    /// (`tools/ckpt_average.py::ft_row_init` reads the same field).
    pub ft_ledger: Option<PathBuf>,
    /// Who may receive these weights, as the caller states it (`--adapter-visibility`). Recorded
    /// as the release manifest's `adapter_visibility`, which `qd-release-check` (gate 4) reads
    /// beside the train manifest's: a release is public unless both say `private`. `Private` is
    /// only ever the caller's explicit statement; a caller with no basis to choose passes
    /// [`AdapterVisibility::Public`], never an inferred `Private`. A `Private` request over a
    /// train manifest that does not say `private` is refused, because the reader would read the
    /// release as public and the record would claim a protection it does not have.
    pub adapter_visibility: AdapterVisibility,
    /// The release directory; must not exist.
    pub out: PathBuf,
}

/// Who may receive a release's weights. The two spellings are the ones
/// `qd_preflight::pool_policy::parse_visibility` and `qd_data.licences.parse_visibility` read;
/// anything else is refused, never coerced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterVisibility {
    Public,
    Private,
}

impl AdapterVisibility {
    /// The manifest spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Private => "private",
        }
    }

    /// Exactly `"public"` or `"private"`: no case folding, no trimming.
    pub fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw {
            "public" => Ok(Self::Public),
            "private" => Ok(Self::Private),
            other => Err(format!(
                "adapter_visibility must be \"public\" or \"private\", got {}",
                echo(other)
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportSummary {
    pub out: PathBuf,
    pub weight_hash: String,
    pub tokenizer_hash: String,
    pub calibration_hash: Option<String>,
    /// The `trained_families` the manifest records: sorted, unique.
    pub trained_families: Vec<String>,
    /// The prompt format stamped into `expected_identity.prompt_format`: the source manifest's.
    pub prompt_format: u64,
    /// File name -> SHA-256 hex, for every file except the manifest itself.
    pub files: BTreeMap<String, String>,
    /// Tower tensors rounded from F32/F16, and copied from BF16.
    pub rounded: usize,
    pub copied: usize,
    pub dropped: Vec<AllowedExtra>,
}

pub(crate) fn refuse(kind: RefusalKind, msg: impl Into<String>) -> Refusal {
    Refusal::new(kind, msg)
}

/// The bound on `--train-manifest`, which is read whole and parsed once at export time and never
/// by the runtime, so [`MAX_SMALL_FILE_BYTES`] (the bound on the files the runtime reads) is not
/// its bound. The v4 train manifest is 152,784,427 bytes; v5's
/// (`phase4-v5r-2026-10-03/data/pool/train.json`, the box's `v5-data-2026-10-03`) is 270,406,786,
/// past 256 MiB. 1 GiB keeps the read bounded with room for a corpus about four times v5's.
pub const MAX_TRAIN_MANIFEST_BYTES: u64 = 1 << 30;

/// Read a small file whole, within [`MAX_SMALL_FILE_BYTES`].
pub(crate) fn read_small(path: &Path, kind: RefusalKind) -> Result<Vec<u8>> {
    read_bounded(path, kind, MAX_SMALL_FILE_BYTES)
}

/// Read a file whole, bounded. The path and then the opened handle must be a regular file (the
/// path first, because opening a FIFO blocks until a writer appears; the handle because the path
/// can be swapped in between); the length is refused past `limit` before a byte is read; and the
/// read itself stops one byte past `limit`, so a file that grows after the check is refused, not
/// read whole.
pub(crate) fn read_bounded(path: &Path, kind: RefusalKind, limit: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    let io = |e: std::io::Error| refuse(kind, format!("{}: {e}", path.display()));
    let not_file = || refuse(kind, format!("{} is not a file", path.display()));
    let over = |n: u64| {
        refuse(
            kind,
            format!("{}: {n} bytes exceeds {limit}", path.display()),
        )
    };
    if !std::fs::metadata(path).map_err(io)?.is_file() {
        return Err(not_file());
    }
    let file = std::fs::File::open(path).map_err(io)?;
    let meta = file.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(not_file());
    }
    if meta.len() > limit {
        return Err(over(meta.len()));
    }
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io)?;
    let n = len64(&bytes)?;
    if n > limit {
        return Err(over(n));
    }
    Ok(bytes)
}

pub(crate) fn len64(bytes: &[u8]) -> Result<u64> {
    u64::try_from(bytes.len()).map_err(|e| refuse(RefusalKind::Io, format!("byte count: {e}")))
}

pub(crate) fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

pub(crate) fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// What the source manifest must say.
struct SourceManifest {
    path: PathBuf,
    sha256: String,
    safetensors_sha256: String,
    n_tensors: usize,
    vocab_size: usize,
    ft_row_ids: Vec<String>,
    /// The seeds of the source manifest's `inputs`, when it lists them.
    input_seeds: Vec<u64>,
    tool: Option<String>,
    /// The prompt format the checkpoint was trained on: the source manifest's `prompt_format`, a
    /// positive JSON integer, which its writer copies from the training recipe. **Absent means 1**
    /// (format 1, v4): every checkpoint averaged before the field existed was trained on it.
    prompt_format: u64,
    /// Whether the source manifest stated `prompt_format` (`false`: the default above applied).
    prompt_format_stated: bool,
    /// `span_head_source` as `tools/ckpt_average.py` wrote it (`mode` `"seed"` or `"averaged"`),
    /// validated for shape. `None` when the manifest states none: an average made before the field
    /// existed, whose head may be a blend. The loader refuses to serve such a head.
    span_head_source: Option<Value>,
}

fn read_source_manifest(path: &Path) -> Result<SourceManifest> {
    let k = RefusalKind::SourceManifest;
    let bytes = read_small(path, k)?;
    let v: Value = serde_json::from_slice(&bytes)
        .map_err(|e| refuse(k, format!("{}: not JSON: {e}", path.display())))?;
    let field = |key: &str| {
        v.get(key)
            .ok_or_else(|| refuse(k, format!("{}: no {key}", path.display())))
    };
    let st_sha = field("safetensors_sha256")?
        .as_str()
        .filter(|s| is_hex64(s))
        .ok_or_else(|| {
            refuse(
                k,
                format!(
                    "{}: safetensors_sha256 is not 64 hex digits",
                    path.display()
                ),
            )
        })?
        .to_ascii_lowercase();
    let count = |key: &str| -> Result<usize> {
        field(key)?
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| {
                refuse(
                    k,
                    format!("{}: {key} is not a non-negative integer", path.display()),
                )
            })
    };
    let n_tensors = count("n_tensors")?;
    let vocab_size = count("vocab_size")?;
    let ids = field("ft_row_ids")?
        .as_array()
        .ok_or_else(|| refuse(k, format!("{}: ft_row_ids is not an array", path.display())))?;
    let ft_row_ids = ids
        .iter()
        .map(|id| {
            id.as_str()
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .ok_or_else(|| {
                    refuse(
                        k,
                        format!(
                            "{}: ft_row_ids holds {id}, not a non-empty string",
                            path.display()
                        ),
                    )
                })
        })
        .collect::<Result<Vec<_>>>()?;
    if ft_row_ids.is_empty() {
        return Err(refuse(
            k,
            format!(
                "{}: ft_row_ids is empty. A release names the ledger rows its weights came from; \
                 rerun tools/ckpt_average.py with --ft-row-ids",
                path.display()
            ),
        ));
    }
    // Read from the checkpoint, never from `qd_runtime::render::PROMPT_FORMAT`: stamping the
    // exporter's own format would label a v4 tower as v5 and serve it prompts it never saw.
    let prompt_format = match v.get("prompt_format") {
        None => 1,
        Some(stated) => stated.as_u64().filter(|n| *n >= 1).ok_or_else(|| {
            refuse(
                k,
                format!(
                    "{}: prompt_format is {stated}, not a positive integer. It names the prompt \
                     layout the checkpoint was trained on; absent means 1",
                    path.display()
                ),
            )
        })?,
    };
    let span_head_source = match v.get("span_head_source") {
        None | Some(Value::Null) => None,
        Some(block) => Some(check_span_head_source(block).map_err(|detail| {
            refuse(k, format!("{}: span_head_source: {detail}", path.display()))
        })?),
    };
    Ok(SourceManifest {
        path: path.to_path_buf(),
        sha256: hex(&sha256(&bytes)),
        safetensors_sha256: st_sha,
        n_tensors,
        vocab_size,
        ft_row_ids,
        input_seeds: v
            .get("inputs")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|i| i.get("seed").and_then(Value::as_u64))
                    .collect()
            })
            .unwrap_or_default(),
        tool: v.get("tool").and_then(Value::as_str).map(str::to_string),
        prompt_format,
        prompt_format_stated: v.get("prompt_format").is_some(),
        span_head_source,
    })
}

/// `span_head_source`'s shape (`tools/ckpt_average.py::span_head_source_block`): `mode` is
/// `"averaged"` with no seed, input or digest, or `"seed"` with an integer seed, the input's path
/// and its 64-hex payload digest. Anything else is a head whose origin cannot be read.
fn check_span_head_source(block: &Value) -> std::result::Result<Value, String> {
    let obj = block.as_object().ok_or("is not an object")?;
    match obj.get("mode").and_then(Value::as_str) {
        Some("averaged") => {
            let stray: Vec<&str> = ["seed", "input", "payload_digest"]
                .into_iter()
                .filter(|key| obj.get(*key).is_some_and(|v| !v.is_null()))
                .collect();
            if stray.is_empty() {
                Ok(block.clone())
            } else {
                Err(format!("is averaged and names {stray:?}"))
            }
        }
        Some("seed") => {
            let seed_ok = obj.get("seed").is_some_and(|s| s.as_u64().is_some());
            let input_ok = obj
                .get("input")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            let digest_ok = obj
                .get("payload_digest")
                .and_then(Value::as_str)
                .is_some_and(is_hex64);
            if seed_ok && input_ok && digest_ok {
                Ok(block.clone())
            } else {
                Err("is seed-mode but lacks an integer seed, an input path or a 64-hex payload_digest".into())
            }
        }
        other => Err(format!("mode is {other:?}, not \"seed\" or \"averaged\"")),
    }
}

/// A pre-registration of the averaged span head as a primary row, read and recorded by digest.
struct AveragedPreregistration {
    file: String,
    sha256: String,
    name: String,
    /// What the ft ledger says of the inputs' span-head init, verified here.
    shared_init: Value,
}

/// Read the pre-registration `path`: a JSON object with a non-blank `name` whose `rows.primary`
/// says the manifest must read `span_head_source.mode == 'averaged'` (the sentence
/// `campaign/v6-averaging-preregistered.json` fixes). The file's digest is what the release records;
/// the loader cannot re-read the campaign file, so the digest is the binding.
fn read_averaged_preregistration(path: &Path) -> Result<AveragedPreregistration> {
    let k = RefusalKind::SourceManifest;
    let bytes = read_small(path, k)?;
    let doc: Value = serde_json::from_slice(&bytes)
        .map_err(|e| refuse(k, format!("{}: not JSON: {e}", path.display())))?;
    let name = doc
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !qd_runtime::is_blank(n))
        .ok_or_else(|| refuse(k, format!("{}: no non-blank name", path.display())))?;
    let says = doc
        .pointer("/rows/primary/manifest_must_say")
        .and_then(Value::as_str)
        .is_some_and(|s| s.contains("span_head_source.mode == 'averaged'"));
    if !says {
        return Err(refuse(
            k,
            format!(
                "{}: rows.primary.manifest_must_say does not name span_head_source.mode == \
                 'averaged', so this file does not pre-register the averaged head as a primary row",
                path.display()
            ),
        ));
    }
    let digest = hex(&sha256(&bytes));
    if !KNOWN_AVERAGED_PREREGISTRATIONS
        .iter()
        .any(|(n, d)| *n == name && *d == digest)
    {
        return Err(refuse(
            k,
            format!(
                "{}: name {name:?} with sha256 {digest} is not a committed averaged-head \
                 pre-registration ({KNOWN_AVERAGED_PREREGISTRATIONS:?}); a head is served as the \
                 primary averaged row only against campaign/v6-averaging-preregistered.json's \
                 committed content",
                path.display()
            ),
        ));
    }
    Ok(AveragedPreregistration {
        file: path.file_name().map_or_else(
            || path.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        ),
        sha256: digest,
        name: name.to_string(),
        shared_init: Value::Null,
    })
}

/// Verify from the ft ledger that every input of the average grew its span head from one shared
/// init: each of `row_ids` is exactly one completed ft row whose seed is one of the inputs', whose
/// `recipe.span_head_init.shared` is true, and all rows record the same `content_digest`. Returns
/// the evidence the manifest records (and the loader requires).
/// Tie the train manifest's file sha256 to the ft rows the release is built from: every row must
/// record `train_manifest_sha256` (a row field, written beside `data_snapshot_hash`) and it must
/// equal `train_sha256`. A differing value is refused and so is an absent one: absent means not
/// recorded, which is not the same as matching. Returns the `ledger_binding` block.
///
/// Depends on the ft LedgerRow carrying that optional field (W2-1); until a producer writes it,
/// a ledger passed here refuses every row as not recorded.
/// Verify that every non-empty line in `text` is a JSON object forming an unbroken `prev_row_hash`
/// chain: line 1 carries `"prev_row_hash": null`, and every subsequent line carries
/// `"prev_row_hash": sha256(previous_raw_line_bytes)` (matching `python/qd_train/ledger.py`).
/// Chainless ledgers (missing `prev_row_hash`) and broken chains are refused.
fn verify_ledger_chain(text: &str, ledger: &Path) -> Result<Vec<Value>> {
    let k = RefusalKind::TrainManifest;
    let bad = |detail: String| refuse(k, format!("{}: {detail}", ledger.display()));
    let mut rows = Vec::new();
    let mut expected_prev: Option<String> = None;
    for (idx, raw_line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let line_no = idx + 1;
        let row: Value =
            serde_json::from_str(raw_line).map_err(|e| bad(format!("not JSON lines: {e}")))?;
        let Some(obj) = row.as_object() else {
            return Err(bad(format!("line {line_no}: expected JSON object")));
        };
        let Some(prev_val) = obj.get("prev_row_hash") else {
            return Err(bad(format!(
                "line {line_no}: missing prev_row_hash (chainless ledger is refused)"
            )));
        };
        match (&expected_prev, prev_val) {
            (None, Value::Null) => {}
            (Some(want), Value::String(got)) if got.eq_ignore_ascii_case(want) => {}
            (None, other) => {
                return Err(bad(format!(
                    "line {line_no}: prev_row_hash is {other}, expected null on first row"
                )));
            }
            (Some(want), other) => {
                return Err(bad(format!(
                    "line {line_no}: prev_row_hash is {other}, but previous line hashes to {want:?} (broken ledger chain)"
                )));
            }
        }
        let line_bytes = raw_line.strip_suffix('\r').unwrap_or(raw_line).as_bytes();
        expected_prev = Some(qd_runtime::hex(&qd_runtime::sha256(line_bytes)));
        rows.push(row);
    }
    Ok(rows)
}

fn verify_ledger_binding(
    ledger: &Path,
    ft_row_ids: &[String],
    train_sha256: &str,
) -> Result<Value> {
    let k = RefusalKind::TrainManifest;
    let bad = |detail: String| refuse(k, format!("{}: {detail}", ledger.display()));
    let text = String::from_utf8(read_bounded(ledger, k, MAX_TRAIN_MANIFEST_BYTES)?)
        .map_err(|e| bad(format!("not UTF-8: {e}")))?;
    let rows = verify_ledger_chain(&text, ledger)?;
    for id in ft_row_ids {
        let found: Vec<&Value> = rows
            .iter()
            .filter(|r| r.get("row_id").and_then(Value::as_str) == Some(id))
            .collect();
        let [row] = found.as_slice() else {
            return Err(bad(format!(
                "{} rows have row_id {id:?}; the release's weights name this ft row",
                found.len()
            )));
        };
        // Only a completed ft row anchors the binding: an eval or failed row carrying the sha
        // says nothing about what the weights trained from.
        if row.get("run_kind").and_then(Value::as_str) != Some("ft")
            || row.get("status").and_then(Value::as_str) != Some("completed")
        {
            // The kind `verify_shared_init` gives the same finding: it is about the rows the
            // source manifest names, whichever check reaches them first.
            return Err(refuse(
                RefusalKind::SourceManifest,
                format!(
                    "{}: row {id} is not a completed ft row, so its train_manifest_sha256 anchors nothing",
                    ledger.display()
                ),
            ));
        }
        match row.get("train_manifest_sha256").and_then(Value::as_str) {
            None => {
                return Err(bad(format!(
                    "ft row {id} records no train_manifest_sha256: which train manifest it trained from is not recorded, \
                     so {} cannot be tied to it",
                    train_sha256
                )));
            }
            Some(recorded) if !recorded.eq_ignore_ascii_case(train_sha256) => {
                return Err(bad(format!(
                    "ft row {id} records train_manifest_sha256 {recorded}, but the train manifest read has sha256 {train_sha256}: \
                     this is not the manifest that row trained from, or it was edited since"
                )));
            }
            Some(_) => {}
        }
    }
    Ok(json!({
        "verified": true,
        "train_manifest_sha256": train_sha256,
        "ledger": ledger.display().to_string(),
        "ft_row_ids": ft_row_ids,
    }))
}

/// Verify, after the export, that the train manifest on disk is still the one the release was
/// bound to. The release records the manifest's file sha256 twice (`train_manifest.sha256` and
/// `train_manifest.ledger_binding.train_manifest_sha256`, the latter checked at export against
/// every ft row); the manifest decides what the release admits, and it lives outside the release
/// directory (`train_manifest.path`, or `manifest_override` when it moved), so an edit after the
/// export changed nothing the release records. This re-hashes the file and refuses unless:
///
/// * the release records a verified `ledger_binding` (a release exported without `--ft-ledger`,
///   or before W7-a, is refused with that reason, never passed as unexamined);
/// * the file's sha256 equals both recorded values, which equal each other;
/// * every ft row the release names, read from `ft_ledger` (required), is a completed ft row that still records that sha256
///   ([`verify_ledger_binding`]): the hash-chained ledger, not the release's own text, is the
///   anchor a consistent edit of `release_manifest.json` cannot reach.
///
/// Returns the sha256 verified. `manifest_override` and the recorded path go through the same
/// bounded read as the export's.
pub fn verify_release_train_manifest(
    release: &Path,
    ft_ledger: Option<&Path>,
    manifest_override: Option<&Path>,
) -> Result<String> {
    let k = RefusalKind::TrainManifest;
    let manifest_path = release.join(qd_runtime::release::MANIFEST_FILE);
    let bad = |detail: String| refuse(k, format!("{}: {detail}", manifest_path.display()));
    // Fail closed: the release's own text is the attacker's to rewrite, so a verification with no
    // ft ledger anchors nothing and is refused, not returned as a pass.
    let Some(ft_ledger) = ft_ledger else {
        return Err(bad(
            "no ft ledger given: the release's recorded hashes can be rewritten together with the \
             manifest, so only the hash-chained ft rows anchor the check; pass the ledger"
                .to_string(),
        ));
    };
    let doc: Value = serde_json::from_slice(&read_small(&manifest_path, k)?)
        .map_err(|e| bad(format!("not JSON: {e}")))?;
    let block = doc
        .get("train_manifest")
        .filter(|b| b.is_object())
        .ok_or_else(|| bad("records no train_manifest block".to_string()))?;
    let recorded = |v: Option<&Value>, what: &str| -> Result<String> {
        v.and_then(Value::as_str)
            .filter(|s| is_hex64(s))
            .map(str::to_ascii_lowercase)
            .ok_or_else(|| bad(format!("{what} is absent or not 64 hex digits")))
    };
    let binding = block
        .get("ledger_binding")
        .filter(|b| b.is_object())
        .ok_or_else(|| {
            bad(
                "records no ledger_binding (exported before W7-a): re-export with --ft-ledger"
                    .into(),
            )
        })?;
    if binding.get("verified").and_then(Value::as_bool) != Some(true) {
        return Err(bad(format!(
            "train_manifest.ledger_binding is not verified ({}): nothing ties the train manifest to the ft rows",
            binding
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("no reason recorded")
        )));
    }
    let release_sha = recorded(block.get("sha256"), "train_manifest.sha256")?;
    let bound_sha = recorded(
        binding.get("train_manifest_sha256"),
        "train_manifest.ledger_binding.train_manifest_sha256",
    )?;
    if release_sha != bound_sha {
        return Err(bad(format!(
            "train_manifest.sha256 {release_sha} is not ledger_binding.train_manifest_sha256 {bound_sha}"
        )));
    }
    let path = match manifest_override {
        Some(path) => path.to_path_buf(),
        None => PathBuf::from(
            block
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("train_manifest.path is absent".to_string()))?,
        ),
    };
    let on_disk = sha256_regular_file_bounded(&path, MAX_TRAIN_MANIFEST_BYTES)?;
    if on_disk != release_sha {
        return Err(refuse(
            k,
            format!(
                "{}: sha256 is {on_disk}, but the release was exported from a manifest with sha256 {release_sha}: \
                 the train manifest was edited or replaced after the export",
                path.display()
            ),
        ));
    }
    let Some(raw_ids) = binding.get("ft_row_ids").and_then(Value::as_array) else {
        return Err(bad(
            "ledger_binding.ft_row_ids is absent or not an array".to_string()
        ));
    };
    let mut ids: Vec<String> = Vec::with_capacity(raw_ids.len());
    for (idx, item) in raw_ids.iter().enumerate() {
        let Some(s) = item.as_str() else {
            return Err(bad(format!(
                "ledger_binding.ft_row_ids[{idx}] is not a string ({item})"
            )));
        };
        ids.push(s.to_string());
    }
    if ids.is_empty() {
        return Err(bad(
            "ledger_binding names no ft_row_ids to check the ledger for".to_string(),
        ));
    }
    verify_ledger_binding(ft_ledger, &ids, &on_disk)?;
    Ok(on_disk)
}

/// SHA-256 of the regular file at `path`, read no further than the length it had when opened.
/// A path that is not a regular file (a device, a FIFO, a directory) is refused before it is
/// opened, so a device that reports length 0 cannot be hashed forever; a file that is longer when
/// the read ends than when it began is refused (it grew while it was being hashed).
fn sha256_regular_file_bounded(path: &Path, limit: u64) -> Result<String> {
    use std::io::Read;

    let k = RefusalKind::TrainManifest;
    let io = |e: std::io::Error| refuse(k, format!("{}: {e}", path.display()));
    if !std::fs::metadata(path).map_err(io)?.is_file() {
        return Err(refuse(
            k,
            format!("{} is not a regular file", path.display()),
        ));
    }
    let mut file = File::open(path).map_err(io)?;
    let meta = file.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(refuse(
            k,
            format!("{} is not a regular file", path.display()),
        ));
    }
    let declared = meta.len();
    if declared > limit {
        return Err(refuse(
            k,
            format!("{}: {declared} bytes exceeds {limit}", path.display()),
        ));
    }
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK_BYTES];
    let mut left = declared;
    while left > 0 {
        let want = usize::try_from(left.min(len64(&buf)?))
            .map_err(|e| refuse(k, format!("chunk size: {e}")))?;
        let n = file.read(&mut buf[..want]).map_err(io)?;
        if n == 0 {
            return Err(refuse(
                k,
                format!("{}: shrank while it was being hashed", path.display()),
            ));
        }
        hasher.update(&buf[..n]);
        left -= len64(&buf[..n])?;
    }
    let mut extra = [0u8; 1];
    if file.read(&mut extra).map_err(io)? != 0 {
        return Err(refuse(
            k,
            format!("{}: grew while it was being hashed", path.display()),
        ));
    }
    Ok(hex(&hasher.finalize()))
}

fn verify_shared_init(ledger: &Path, manifest: &SourceManifest) -> Result<Value> {
    let k = RefusalKind::SourceManifest;
    let bad = |detail: String| refuse(k, format!("{}: {detail}", ledger.display()));
    let text = String::from_utf8(read_bounded(ledger, k, MAX_TRAIN_MANIFEST_BYTES)?)
        .map_err(|e| bad(format!("not UTF-8: {e}")))?;
    let rows: Vec<Value> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| bad(format!("not JSON lines: {e}")))?;
    if manifest.ft_row_ids.len() < 2 {
        return Err(bad(
            "an average of fewer than 2 ft rows is not an average of seeds".into(),
        ));
    }
    let (mut seeds, mut digest): (Vec<u64>, Option<String>) = (Vec::new(), None);
    for id in &manifest.ft_row_ids {
        let found: Vec<&Value> = rows
            .iter()
            .filter(|r| r.get("row_id").and_then(Value::as_str) == Some(id))
            .collect();
        let [row] = found.as_slice() else {
            return Err(bad(format!("{} rows have row_id {id:?}", found.len())));
        };
        if row.get("run_kind").and_then(Value::as_str) != Some("ft")
            || row.get("status").and_then(Value::as_str) != Some("completed")
        {
            return Err(bad(format!("row {id} is not a completed ft row")));
        }
        let seed = row
            .pointer("/protocol/seed")
            .and_then(Value::as_u64)
            .ok_or_else(|| bad(format!("row {id} records no integer protocol.seed")))?;
        let init = row
            .pointer("/recipe/span_head_init")
            .filter(|i| i.is_object())
            .ok_or_else(|| bad(format!("row {id} records no recipe.span_head_init: what init its head grew from cannot be verified")))?;
        if init.get("shared").and_then(Value::as_bool) != Some(true) {
            return Err(bad(format!(
                "row {id} (seed {seed}) records a span-head init that is not the shared one"
            )));
        }
        let d = init
            .get("content_digest")
            .and_then(Value::as_str)
            .filter(|d| !d.trim().is_empty())
            .ok_or_else(|| bad(format!("row {id} records no span_head_init.content_digest")))?;
        if digest.as_deref().is_some_and(|prev| prev != d) {
            return Err(bad(format!(
                "row {id} records a different span-head init content_digest than the rows before it"
            )));
        }
        digest = Some(d.to_string());
        seeds.push(seed);
    }
    let mut distinct = seeds.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() != seeds.len() {
        return Err(bad(format!("the rows' seeds {seeds:?} are not distinct")));
    }
    if !manifest.input_seeds.is_empty() {
        let mut inputs = manifest.input_seeds.clone();
        inputs.sort_unstable();
        if inputs != distinct {
            return Err(bad(format!(
                "the rows' seeds {distinct:?} are not the source manifest's inputs' seeds {inputs:?}"
            )));
        }
    }
    Ok(json!({
        "shared": true,
        "content_digest": digest,
        "seeds": seeds,
        "ft_row_ids": manifest.ft_row_ids,
        "ledger_sha256": hex(&sha256(text.as_bytes())),
    }))
}

/// `qd_data.manifest.MANIFEST_FORMAT_VERSION`.
const TRAIN_MANIFEST_FORMAT_VERSION: i64 = 1;
/// The split whose families the weights were trained on (`qd_data.config.SPLITS`).
const TRAIN_SPLIT: &str = "train";
/// Bytes of a manifest string a refusal echoes back.
const ECHO_BYTES: usize = 128;

/// `s` quoted, cut to [`ECHO_BYTES`] on a character boundary.
fn echo(s: &str) -> String {
    if s.len() <= ECHO_BYTES {
        return format!("{s:?}");
    }
    let mut end = ECHO_BYTES;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{:?} (first {end} of {} bytes)", &s[..end], s.len())
}

/// What the train manifest says the tower was trained on.
struct TrainManifest {
    path: PathBuf,
    sha256: String,
    /// As the file records it. Not re-derived here: the canonical-JSON port that re-derives it
    /// is `qd-train`'s held-out door, and `qd-train` depends on this crate.
    data_snapshot_hash: String,
    n_rows: usize,
    rows_by_family: BTreeMap<String, u64>,
    /// Per family, the request shapes its entries record (`slot_shape`), bound to their rows by
    /// the manifest's `slot_shape_digest`.
    shapes_by_family: FamilyShapes,
    /// The manifest's own `adapter_visibility`: absent or null reads as public, the reader's
    /// fail-closed side.
    adapter_visibility: AdapterVisibility,
}

impl TrainManifest {
    /// The family set, sorted and unique: the keys of `rows_by_family`.
    fn families(&self) -> Vec<String> {
        self.rows_by_family.keys().cloned().collect()
    }
}

/// Read the train split's data manifest (`Manifest.to_json()`, `python/qd_data/manifest.py`)
/// for the families its entries hold.
///
/// Refused unless it is format 1, declares `split: "train"`, records a 64-hex
/// `data_snapshot_hash`, `held_out_families` and an `n_rows` equal to its entry count, and every
/// entry is a train row with a non-blank `family_id` outside the held-out families (CLAUDE.md
/// rule 3: a train manifest naming one is not a manifest anything was trained from). The family
/// set must also be one the runtime's reader accepts ([`validate_trained_families`]).
///
/// The file is read whole within [`MAX_TRAIN_MANIFEST_BYTES`] and parsed as one JSON document
/// (v5's is 270,406,786 bytes; the export's parse of it is not the memory that matters).
fn read_train_manifest(path: &Path) -> Result<TrainManifest> {
    let k = RefusalKind::TrainManifest;
    let bad = |detail: String| refuse(k, format!("{}: {detail}", path.display()));
    let bytes = read_bounded(path, k, MAX_TRAIN_MANIFEST_BYTES)?;
    let doc: Value = serde_json::from_slice(&bytes).map_err(|e| bad(format!("not JSON: {e}")))?;
    let obj = doc
        .as_object()
        .ok_or_else(|| bad("not a JSON object; a data manifest is one".to_string()))?;
    let version = obj.get("manifest_format_version").and_then(Value::as_i64);
    if version != Some(TRAIN_MANIFEST_FORMAT_VERSION) {
        return Err(bad(format!(
            "manifest_format_version is {}, not {TRAIN_MANIFEST_FORMAT_VERSION}; this reader does \
             not interpret another format",
            version.map_or_else(|| "absent or not an integer".to_string(), |v| v.to_string())
        )));
    }
    let split = obj.get("split").and_then(Value::as_str);
    if split != Some(TRAIN_SPLIT) {
        return Err(bad(format!(
            "split is {}, not {TRAIN_SPLIT:?}. A release records the families its weights were \
             trained on, which are the train split's; a val or held-out manifest names others",
            split.map_or_else(|| "absent or not a string".to_string(), echo)
        )));
    }
    let data_snapshot_hash = obj
        .get("data_snapshot_hash")
        .and_then(Value::as_str)
        .filter(|s| is_hex64(s))
        .map(str::to_string)
        .ok_or_else(|| bad("data_snapshot_hash is not 64 hex digits".to_string()))?;
    let held_out = obj
        .get("held_out_families")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            bad(
                "held_out_families is not an array; without it a held-out family among the \
                 entries could not be refused"
                    .to_string(),
            )
        })?
        .iter()
        .map(|family| {
            family.as_str().ok_or_else(|| {
                bad("held_out_families holds a value that is not a string".to_string())
            })
        })
        .collect::<Result<BTreeSet<&str>>>()?;
    let entries = obj
        .get("entries")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("entries is not an array".to_string()))?;
    if entries.is_empty() {
        return Err(bad(
            "no rows: entries is empty, so it names no family anything was trained on".to_string(),
        ));
    }
    let n_rows = len64_of(entries.len())?;
    if obj.get("n_rows").and_then(Value::as_u64) != Some(n_rows) {
        return Err(bad(format!(
            "n_rows is {}, but entries holds {n_rows}; the file is truncated or was edited",
            obj.get("n_rows")
                .map_or_else(|| "absent".to_string(), |n| echo(&n.to_string()))
        )));
    }
    let mut rows_by_family: BTreeMap<String, u64> = BTreeMap::new();
    let mut shapes_by_family = FamilyShapes::new();
    let mut digest_lines: Vec<(String, String)> = Vec::with_capacity(entries.len());
    for (i, entry) in entries.iter().enumerate() {
        let row_id = entry
            .get("row_id")
            .and_then(Value::as_str)
            .map_or_else(|| "absent".to_string(), echo);
        let entry_split = entry.get("split").and_then(Value::as_str);
        if entry_split != Some(TRAIN_SPLIT) {
            return Err(bad(format!(
                "entry {i} (row_id {row_id}) is split {}, in a manifest for split {TRAIN_SPLIT:?}",
                entry_split.map_or_else(|| "absent or not a string".to_string(), echo)
            )));
        }
        let family = entry
            .get("family_id")
            .and_then(Value::as_str)
            .filter(|family| !qd_runtime::is_blank(family))
            .ok_or_else(|| {
                bad(format!(
                    "entry {i} (row_id {row_id}) has no family_id, or a blank one"
                ))
            })?;
        if held_out.contains(family) {
            return Err(bad(format!(
                "entry {i} (row_id {row_id}) names held-out family {}; the held-out families \
                 {held_out:?} are never trained (CLAUDE.md rule 3), so no release was trained \
                 from this manifest",
                echo(family)
            )));
        }
        *rows_by_family.entry(family.to_string()).or_default() += 1;

        // The request shape this row trained on. A manifest that records none cannot say what
        // the release admits, so it is refused rather than guessed at.
        let shape: Vec<String> = entry
            .get("slot_shape")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .and_then(|a| {
                a.iter()
                    .map(|k| k.as_str().filter(|k| is_shape_key(k)).map(str::to_string))
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| {
                bad(format!(
                    "entry {i} (row_id {row_id}) has no valid slot_shape (a non-empty array of span, \
                     choice:N or score:N). This manifest does not record what request shapes its \
                     families trained on, so the release's calibration cannot be gated per shape; \
                     rebuild it with qd_data.manifest"
                ))
            })?;
        let content_hash = entry
            .get("content_hash")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let mut sorted = shape.clone();
        sorted.sort();
        digest_lines.push((
            row_id_plain(entry),
            format!("{content_hash}\t{}", shape.join(",")),
        ));
        shapes_by_family
            .entry(family.to_string())
            .or_default()
            .insert(sorted);
    }
    verify_slot_shape_digest(obj.get("slot_shape_digest"), digest_lines, &bad)?;
    let adapter_visibility = match obj.get("adapter_visibility") {
        None | Some(Value::Null) => AdapterVisibility::Public,
        Some(Value::String(s)) => AdapterVisibility::parse(s).map_err(bad)?,
        Some(other) => {
            return Err(bad(format!(
                "adapter_visibility must be \"public\" or \"private\" (or absent, read as public), got {}",
                echo(&other.to_string())
            )));
        }
    };
    let train = TrainManifest {
        path: path.to_path_buf(),
        sha256: hex(&sha256(&bytes)),
        data_snapshot_hash,
        n_rows: entries.len(),
        rows_by_family,
        shapes_by_family,
        adapter_visibility,
    };
    validate_trained_families(&train.families()).map_err(|detail| {
        bad(format!(
            "its families are not a list a release can record, and the runtime would refuse the \
             release: {detail}"
        ))
    })?;
    Ok(train)
}

fn row_id_plain(entry: &Value) -> String {
    entry
        .get("row_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// `slot_shape_digest` version 1, as `qd_data.manifest.Manifest.slot_shape_digest` writes it:
/// sha256 over `"{row_id}\t{content_hash}\t{key,key}\n"` per entry, sorted by `row_id`. The shapes
/// decide what a release admits and sit outside `data_snapshot_hash`, so an entry edited after
/// the manifest was written, or a manifest with no digest or another version, is refused.
fn verify_slot_shape_digest(
    recorded: Option<&Value>,
    mut lines: Vec<(String, String)>,
    bad: &dyn Fn(String) -> Refusal,
) -> Result<()> {
    let version = recorded
        .and_then(|d| d.get("version"))
        .and_then(Value::as_i64);
    let want = recorded
        .and_then(|d| d.get("sha256"))
        .and_then(Value::as_str);
    let (Some(1), Some(want)) = (version, want) else {
        return Err(bad(
            "slot_shape_digest is absent or not version 1 with a sha256; without it the entries' \
             slot_shape values are unbound, and they decide what a release admits"
                .to_string(),
        ));
    };
    lines.sort_by(|a, b| a.0.cmp(&b.0));
    let body: String = lines
        .iter()
        .map(|(id, rest)| format!("{id}\t{rest}\n"))
        .collect();
    let got = hex(&sha256(body.as_bytes()));
    if got != want {
        return Err(bad(format!(
            "slot_shape_digest records {want}, but the entries' slot_shape values digest to {got}: \
             a slot_shape was edited after the manifest was written"
        )));
    }
    Ok(())
}

/// A count as `u64`, refused rather than truncated.
fn len64_of(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|e| refuse(RefusalKind::Io, format!("count {n}: {e}")))
}

/// Structural equality in which numbers compare by value (`1` == `1.0`), so a table written
/// with an integer literal is not refused for its spelling.
fn same_json(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64() && x.as_f64().is_some(),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_json(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(key, p)| y.get(key).is_some_and(|q| same_json(p, q)))
        }
        _ => a == b,
    }
}

/// The calibration table: parsed as the runtime's own type, validated, and refused unless it
/// reads back as the same document. serde ignores fields a struct does not name, so without the
/// read-back a table carrying a field the runtime drops would pass through looking honoured.
pub(crate) fn read_calibration(path: &Path) -> Result<(Vec<u8>, CalibrationTable)> {
    let k = RefusalKind::Calibration;
    let bytes = read_small(path, k)?;
    let doc: Value = serde_json::from_slice(&bytes)
        .map_err(|e| refuse(k, format!("{}: not JSON: {e}", path.display())))?;
    let table: CalibrationTable = serde_json::from_value(doc.clone()).map_err(|e| {
        refuse(
            k,
            format!("{}: not a CalibrationTable: {e}", path.display()),
        )
    })?;
    table
        .validate()
        .map_err(|e| refuse(k, format!("{}: {e}", path.display())))?;
    let back =
        serde_json::to_value(&table).map_err(|e| refuse(k, format!("{}: {e}", path.display())))?;
    if !same_json(&doc, &back) {
        return Err(refuse(
            k,
            format!(
                "{}: the file does not read back as itself through qd_runtime's CalibrationTable \
                 (a field the runtime does not read, or one it fills in); the release would carry \
                 a table whose bytes say more than the runtime uses",
                path.display()
            ),
        ));
    }
    Ok((bytes, table))
}

/// One planned tower tensor and where it comes from.
struct TowerTensor {
    short: String,
    source: TensorInfo,
    kind: FloatSource,
}

/// Everything decided before a byte is written.
struct Plan {
    layout: Layout,
    config_bytes: Vec<u8>,
    manifest: SourceManifest,
    source_sha256: String,
    tower: Vec<TowerTensor>,
    head: Vec<(String, TensorInfo)>,
    /// `d17.delta`, when the source carries it.
    d17: Vec<(String, TensorInfo)>,
    preregistration: Option<AveragedPreregistration>,
    dropped: Vec<AllowedExtra>,
    dtype_counts: BTreeMap<&'static str, usize>,
    tokenizer: Vec<(&'static str, Vec<u8>)>,
    calibration: Option<(PathBuf, Vec<u8>, CalibrationTable)>,
    /// The gate's findings; `None` exactly when the release has no table.
    gate: Option<GateRecord>,
    uncalibrated_reason: Option<String>,
    train: TrainManifest,
    /// The caller's statement, recorded as the release manifest's `adapter_visibility`.
    adapter_visibility: AdapterVisibility,
    /// `train_manifest.ledger_binding` in the release manifest: verified against the ft rows, or
    /// saying it was not.
    ledger_binding: Value,
    /// `train.families()` minus the exclusions: what `trained_families` records.
    admitted: Vec<String>,
    excluded: Vec<ExcludedFamily>,
}

fn plan(req: &ExportRequest, src: &SafeTensorsFile) -> Result<Plan> {
    // Config, and the operator's vocabulary.
    let config_path = req.base_snapshot.join(CONFIG_FILE);
    let config_bytes = read_small(&config_path, RefusalKind::Config)?;
    let config_text = std::str::from_utf8(&config_bytes).map_err(|e| {
        refuse(
            RefusalKind::Config,
            format!("{}: {e}", config_path.display()),
        )
    })?;
    let layout = Layout::from_config_json(config_text)?;
    if layout.vocab != req.expect_vocab_size {
        return Err(refuse(
            RefusalKind::VocabMismatch,
            format!(
                "{} says vocab_size {}, but --expect-vocab-size is {}",
                config_path.display(),
                layout.vocab,
                req.expect_vocab_size
            ),
        ));
    }

    // Tokenizer files, pinned.
    let pin = req.tokenizer_sha256.to_ascii_lowercase();
    if !is_hex64(&pin) {
        return Err(refuse(
            RefusalKind::Tokenizer,
            format!(
                "--tokenizer-sha256 {:?} is not 64 hex digits",
                req.tokenizer_sha256
            ),
        ));
    }
    let mut tokenizer = Vec::with_capacity(TOKENIZER_FILES.len());
    for name in TOKENIZER_FILES {
        let bytes = read_small(&req.base_snapshot.join(name), RefusalKind::Tokenizer)?;
        if name == TOKENIZER_FILE {
            let got = hex(&sha256(&bytes));
            if got != pin {
                return Err(refuse(
                    RefusalKind::Tokenizer,
                    format!(
                        "{}: sha256 {got}, pinned {pin}. This is not the tokenizer the release is \
                         being cut for",
                        req.base_snapshot.join(name).display()
                    ),
                ));
            }
        }
        tokenizer.push((name, bytes));
    }

    let calibration = match &req.calibration {
        Some(p) => {
            let (bytes, table) = read_calibration(p)?;
            Some((p.clone(), bytes, table))
        }
        None => None,
    };

    // What the tower was trained on, and what of it is admitted.
    let train = read_train_manifest(&req.train_manifest)?;
    if req.adapter_visibility == AdapterVisibility::Private
        && train.adapter_visibility != AdapterVisibility::Private
    {
        return Err(refuse(
            RefusalKind::TrainManifest,
            format!(
                "--adapter-visibility private, but {} says adapter_visibility {}: \
                 qd-release-check reads a release as public unless the train manifest and the \
                 release manifest both say private, so this record would claim a protection the \
                 check does not give. The train manifest is bound by its sha256 to the ft rows, so \
                 it is rebuilt private (qd_data.manifest.build_manifests(adapter_visibility=\"private\")), \
                 not edited",
                req.train_manifest.display(),
                train.adapter_visibility.as_str()
            ),
        ));
    }
    let all_families = train.families();
    let mut excluded_names = BTreeSet::new();
    for ex in &req.exclude_families {
        if !all_families.contains(&ex.family) {
            return Err(refuse(
                RefusalKind::TrainManifest,
                format!(
                    "--exclude-family {:?}: not a family the train manifest holds",
                    ex.family
                ),
            ));
        }
        if qd_runtime::is_blank(&ex.reason) || !excluded_names.insert(ex.family.as_str()) {
            return Err(refuse(
                RefusalKind::TrainManifest,
                format!(
                    "--exclude-family {:?}: needs one non-blank reason",
                    ex.family
                ),
            ));
        }
    }
    let admitted: Vec<String> = all_families
        .iter()
        .filter(|f| !excluded_names.contains(f.as_str()))
        .cloned()
        .collect();
    validate_trained_families(&admitted).map_err(|detail| {
        refuse(
            RefusalKind::TrainManifest,
            format!("after the exclusions no release can be recorded: {detail}"),
        )
    })?;

    // The calibration gate: a table is shown calibrated for every admitted (family, shape), or
    // the release states why it has none.
    let gate = match (
        &calibration,
        &req.calibration_report,
        &req.uncalibrated_reason,
    ) {
        (Some((_, bytes, table)), Some(report), None) => Some(calibration_gate::check(
            bytes,
            table,
            report,
            &train.shapes_by_family,
            &admitted,
        )?),
        (Some(_), None, None) => {
            return Err(refuse(
                RefusalKind::Calibration,
                "a calibration table needs --calibration-report: without the fit's recorded checks nothing shows every trained (family, slot) is calibrated and passing",
            ));
        }
        (Some(_), _, Some(_)) => {
            return Err(refuse(
                RefusalKind::Calibration,
                "--uncalibrated-reason is for a release with no --calibration",
            ));
        }
        (None, None, Some(reason)) if !qd_runtime::is_blank(reason) => None,
        (None, ..) => {
            return Err(refuse(
                RefusalKind::Calibration,
                "no --calibration: a release with no table has no calibration entries and the runtime refuses it at load. Pass --calibration with --calibration-report, or state why with --uncalibrated-reason (and no report)",
            ));
        }
    };

    // The source manifest, against the source's header.
    let manifest_path = req.source_manifest.clone().unwrap_or_else(|| {
        let mut name = req
            .source
            .file_name()
            .map(std::ffi::OsString::from)
            .unwrap_or_default();
        name.push(".manifest.json");
        req.source.with_file_name(name)
    });
    let manifest = read_source_manifest(&manifest_path)?;
    let ledger_binding = match &req.ft_ledger {
        Some(ledger) => verify_ledger_binding(ledger, &manifest.ft_row_ids, &train.sha256)?,
        None => json!({
            "verified": false,
            "reason": "no --ft-ledger was given, so nothing ties this train manifest to the ft rows the weights came from",
        }),
    };
    if manifest.n_tensors != src.tensors().len() {
        return Err(refuse(
            RefusalKind::SourceManifest,
            format!(
                "{} counts {} tensors, {} holds {}",
                manifest.path.display(),
                manifest.n_tensors,
                src.path().display(),
                src.tensors().len()
            ),
        ));
    }
    if manifest.vocab_size != layout.vocab {
        return Err(refuse(
            RefusalKind::VocabMismatch,
            format!(
                "{} says vocab_size {}, the config {}",
                manifest.path.display(),
                manifest.vocab_size,
                layout.vocab
            ),
        ));
    }

    // Classify every source tensor.
    let want_text = layout.text_tensors()?;
    let want_head = layout.span_head_tensors();
    let want_d17 = layout.d17_tensors();
    let mut tower: BTreeMap<String, &TensorInfo> = BTreeMap::new();
    let mut head: BTreeMap<String, &TensorInfo> = BTreeMap::new();
    let mut d17: BTreeMap<String, &TensorInfo> = BTreeMap::new();
    let mut extras: Vec<&str> = Vec::new();
    for (name, info) in src.tensors() {
        if let Some(short) = name.strip_prefix(TOWER_PREFIX)
            && want_text.contains_key(short)
        {
            tower.insert(short.to_string(), info);
        } else if let Some(short) = name.strip_prefix(SPAN_PREFIX)
            && want_head.contains_key(short)
        {
            head.insert(short.to_string(), info);
        } else if let Some(short) = name.strip_prefix(D17_PREFIX)
            && want_d17.contains_key(short)
        {
            d17.insert(short.to_string(), info);
        } else {
            extras.push(name);
        }
    }

    let mut missing: Vec<String> = want_text
        .keys()
        .filter(|k| !tower.contains_key(*k))
        .map(|k| format!("{TOWER_PREFIX}{k}"))
        .collect();
    missing.extend(
        want_head
            .keys()
            .filter(|k| !head.contains_key(*k))
            .map(|k| format!("{SPAN_PREFIX}{k}")),
    );
    if !missing.is_empty() {
        return Err(refuse(
            RefusalKind::MissingTensor,
            format!(
                "{} of the tensors the release needs are not in the source: {missing:?}",
                missing.len()
            ),
        ));
    }

    // Extras: each must be named in the allowlist with a reason, and every allowlist entry must
    // name an extra -- a stale entry is a reason nobody re-read.
    let mut allowed: BTreeMap<&str, &AllowedExtra> = BTreeMap::new();
    for a in &req.allow_extra {
        if allowed.insert(a.name.as_str(), a).is_some() {
            return Err(refuse(
                RefusalKind::ExtraTensor,
                format!("--allow-extra names {} twice", a.name),
            ));
        }
    }
    let unexplained: Vec<&str> = extras
        .iter()
        .copied()
        .filter(|n| !allowed.contains_key(n))
        .collect();
    if !unexplained.is_empty() {
        return Err(refuse(
            RefusalKind::ExtraTensor,
            format!(
                "the source holds {} tensor(s) the release would not carry: {unexplained:?}. The \
                 loader reads exactly the model.language_model.* set; pass --allow-extra \
                 NAME=REASON to drop one on purpose",
                unexplained.len()
            ),
        ));
    }
    let extra_set: BTreeSet<&str> = extras.iter().copied().collect();
    let stale: Vec<&str> = allowed
        .keys()
        .copied()
        .filter(|n| !extra_set.contains(n))
        .collect();
    if !stale.is_empty() {
        return Err(refuse(
            RefusalKind::ExtraTensor,
            format!("--allow-extra names {stale:?}, which are not extra tensors in the source"),
        ));
    }
    let dropped: Vec<AllowedExtra> = extras.iter().map(|n| allowed[n].clone()).collect();

    // The vocabulary the embedding actually has, named as such rather than as a shape.
    let embed = tower["embed_tokens.weight"];
    if embed.shape.first() != Some(&layout.vocab) {
        return Err(refuse(
            RefusalKind::VocabMismatch,
            format!(
                "{TOWER_PREFIX}embed_tokens.weight is {:?}; the config's vocabulary is {} rows. A \
                 remapped tower is not servable under the base config",
                embed.shape, layout.vocab
            ),
        ));
    }

    let mut bad_shapes = Vec::new();
    for (short, info) in &tower {
        if info.shape != want_text[short] {
            bad_shapes.push(format!(
                "{TOWER_PREFIX}{short}: {:?}, config implies {:?}",
                info.shape, want_text[short]
            ));
        }
    }
    for (short, info) in &head {
        if info.shape != want_head[short] {
            bad_shapes.push(format!(
                "{SPAN_PREFIX}{short}: {:?}, config implies {:?}",
                info.shape, want_head[short]
            ));
        }
    }
    for (short, info) in &d17 {
        if info.shape != want_d17[short] {
            bad_shapes.push(format!(
                "{D17_PREFIX}{short}: {:?}, the readout is {D17_ROWS} rows by the config's hidden size {:?}",
                info.shape, want_d17[short]
            ));
        }
    }
    if !bad_shapes.is_empty() {
        return Err(refuse(RefusalKind::ShapeMismatch, bad_shapes.join("; ")));
    }

    let mut bad_dtypes = Vec::new();
    let mut tower_out = Vec::with_capacity(tower.len());
    let mut dtype_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (short, info) in &tower {
        match FloatSource::from_dtype(info.dtype) {
            Some(kind) => {
                *dtype_counts.entry(info.dtype.as_str()).or_default() += 1;
                tower_out.push(TowerTensor {
                    short: short.clone(),
                    source: (*info).clone(),
                    kind,
                });
            }
            None => bad_dtypes.push(format!(
                "{TOWER_PREFIX}{short} is {}: not a float dtype a tower is trained in (BF16, F16, \
                 F32), so a cast to bf16 would change what it means, not only its precision",
                info.dtype.as_str()
            )),
        }
    }
    for (short, info) in &head {
        if info.dtype != Dtype::F32 {
            bad_dtypes.push(format!(
                "{SPAN_PREFIX}{short} is {}: the span head is built float32 on purpose \
                 (python/qd_train/backbone.py:825-833) and is released as it was trained",
                info.dtype.as_str()
            ));
        }
    }
    for (short, info) in &d17 {
        if info.dtype != Dtype::F32 {
            bad_dtypes.push(format!(
                "{D17_PREFIX}{short} is {}: D17 is an f32 delta added to the embedding's answer rows in \
                 f32, and is released as it was trained, bit for bit",
                info.dtype.as_str()
            ));
        }
    }
    if !bad_dtypes.is_empty() {
        return Err(refuse(RefusalKind::Dtype, bad_dtypes.join("; ")));
    }

    // The averaged head is served only as a pre-registered primary row, so a pre-registration is
    // refused beside any other kind of head: it would say a seed's head was an average.
    let preregistration = match &req.averaged_head_preregistration {
        None => None,
        Some(path) => {
            let averaged = manifest
                .span_head_source
                .as_ref()
                .and_then(|b| b.get("mode"))
                .and_then(Value::as_str)
                == Some("averaged");
            if !averaged {
                return Err(refuse(
                    RefusalKind::SourceManifest,
                    format!(
                        "--averaged-head-preregistration {} was given, but {} does not say \
                         span_head_source.mode is \"averaged\"; a pre-registration of the averaged head \
                         cannot cover another head",
                        path.display(),
                        manifest.path.display()
                    ),
                ));
            }
            let mut prereg = read_averaged_preregistration(path)?;
            let ledger = req.ft_ledger.as_ref().ok_or_else(|| {
                refuse(
                    RefusalKind::SourceManifest,
                    "an averaged head with a pre-registration needs --ft-ledger: the export verifies \
                     from the ft rows that every seed shared one span-head init",
                )
            })?;
            prereg.shared_init = verify_shared_init(ledger, &manifest)?;
            Some(prereg)
        }
    };

    // Last, because it reads the whole file: the manifest must describe these bytes.
    let source_sha256 = hex(&src.sha256()?);
    if source_sha256 != manifest.safetensors_sha256 {
        return Err(refuse(
            RefusalKind::SourceManifest,
            format!(
                "{} has sha256 {source_sha256}, but {} describes {}",
                src.path().display(),
                manifest.path.display(),
                manifest.safetensors_sha256
            ),
        ));
    }

    Ok(Plan {
        layout,
        config_bytes,
        manifest,
        source_sha256,
        tower: tower_out,
        head: head.into_iter().map(|(k, v)| (k, v.clone())).collect(),
        d17: d17.into_iter().map(|(k, v)| (k, v.clone())).collect(),
        preregistration,
        dropped,
        dtype_counts,
        tokenizer,
        calibration,
        gate,
        uncalibrated_reason: req.uncalibrated_reason.clone(),
        train,
        adapter_visibility: req.adapter_visibility,
        ledger_binding,
        admitted,
        excluded: req.exclude_families.clone(),
    })
}

fn non_finite(name: &str, b: BadValue) -> Refusal {
    refuse(
        RefusalKind::NonFinite,
        format!(
            "{name}[{}] is {}: {}",
            b.index,
            b.value,
            if b.value.is_finite() {
                "finite in the source but past bf16's largest value, so it would round to infinity"
            } else {
                "not a finite number"
            }
        ),
    )
}

/// Write `bytes` to a new file, fsync it, then read it back and require the same SHA-256.
pub(crate) fn write_verified(path: &Path, bytes: &[u8], kind: RefusalKind) -> Result<String> {
    let want = hex(&sha256(bytes));
    let mut f = File::options()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| Refusal::io(path, e))?;
    f.write_all(bytes).map_err(|e| Refusal::io(path, e))?;
    f.sync_all().map_err(|e| Refusal::io(path, e))?;
    let got = hex(&sha256_file(path)?);
    if got != want {
        return Err(refuse(
            kind,
            format!("{}: wrote sha256 {want}, read back {got}", path.display()),
        ));
    }
    Ok(got)
}

/// qd-metal's weight hash (`weights.rs:262-272`): SHA-256 over `name \0 sha256(bytes)` for every
/// tensor the loader reads, in name order. `Model::load` reports it as the backend identity's
/// `weight_hash` (`backend.rs:360`), which a caller pins through `HashExpectation`.
pub fn weight_hash(digests: &[(String, [u8; 32])]) -> String {
    let mut sorted: Vec<&(String, [u8; 32])> = digests.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut buf = Vec::with_capacity(sorted.len() * 96);
    for (name, d) in sorted {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(d);
    }
    hex(&sha256(&buf))
}

/// Write the F32 tensors `tensors` (source names are `prefix` + the name given here) to `path`, bit
/// for bit, refusing a non-finite value. One writer for the span head and D17: both are trained in
/// f32 and released as trained.
fn write_f32_file(
    src: &SafeTensorsFile,
    path: &Path,
    prefix: &str,
    tensors: &[(String, TensorInfo)],
    buf: &mut [u8],
) -> Result<crate::safetensors::WrittenFile> {
    let mut w = Writer::create(
        path,
        tensors
            .iter()
            .map(|(short, info)| PlannedTensor {
                name: short.clone(),
                dtype: Dtype::F32,
                shape: info.shape.clone(),
            })
            .collect(),
    )?;
    let by: BTreeMap<&str, &TensorInfo> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let chunk = u64::try_from(CHUNK_BYTES).map_err(|e| Refusal::io(path, e))?;
    for planned in w.order() {
        let info = by.get(planned.name.as_str()).ok_or_else(|| {
            refuse(
                RefusalKind::Io,
                format!("writer planned {} with no source", planned.name),
            )
        })?;
        let src_name = format!("{prefix}{}", planned.name);
        w.begin(&planned.name)?;
        let total = info.nbytes();
        let mut at = 0u64;
        while at < total {
            let n = usize::try_from((total - at).min(chunk)).map_err(|e| Refusal::io(path, e))?;
            src.read_tensor_range(info, at, &mut buf[..n])?;
            check_finite_f32(&buf[..n], at / 4).map_err(|b| non_finite(&src_name, b))?;
            w.write(&buf[..n])?;
            at += u64::try_from(n).map_err(|e| Refusal::io(path, e))?;
        }
        w.end()?;
    }
    w.finish()
}

/// The manifest's `span_head` block: where the head came from, what pre-registers it, and the
/// convention it was trained under. `qd-metal`'s loader serves the span slot only from a block it
/// can verify (a non-blended source, or an averaged head with a pre-registration).
fn span_head_block(plan: &Plan, head_sha256: &str) -> Value {
    json!({
        "file": SPAN_HEAD_FILE,
        "sha256": head_sha256,
        "hidden_size": plan.layout.hidden,
        "source": plan.manifest.span_head_source,
        "averaged_head_preregistration": plan.preregistration.as_ref().map(|p| json!({
            "file": p.file,
            "sha256": p.sha256,
            "name": p.name,
            "row": "primary",
        })),
        "shared_init": plan.preregistration.as_ref().map(|p| p.shared_init.clone()),
        "serving_contract": {
            "version": SPAN_CONTRACT_VERSION,
            "hidden_state": "the tower's last hidden state: the output of the final norm \
                             (Qwen3_5TextModel.last_hidden_state), at the token positions below",
            "query": "the last token of prefix + slot suffix (training's target_index)",
            "candidates": "one row per context line, in line order: the first token whose offset \
                           span contains the line's first byte; a line in no token, or two lines in \
                           one token, refuse (span_collapse_policy refuse-any)",
            "abstain_row": "last: row line_count",
            "rows": "line_count + 1, the runtime's span_rows",
            "scores": "start and end: (W h_query) . h_candidate, abstain: (W h_query) . abstain_vector",
        },
    })
}

fn write_release(
    req: &ExportRequest,
    src: &SafeTensorsFile,
    plan: &Plan,
    dir: &Path,
) -> Result<ExportSummary> {
    let mut files: BTreeMap<String, Value> = BTreeMap::new();
    let mut shas: BTreeMap<String, String> = BTreeMap::new();
    let mut record = |name: &str, sha: String, bytes: u64| {
        files.insert(name.to_string(), json!({"sha256": sha, "bytes": bytes}));
        shas.insert(name.to_string(), sha);
    };

    // model.safetensors: every tower tensor as BF16 under the loader's name.
    let text_prefix = plan.layout.tower_prefix.as_str();
    let by_short: BTreeMap<&str, &TowerTensor> =
        plan.tower.iter().map(|t| (t.short.as_str(), t)).collect();
    let weights_path = dir.join(WEIGHTS_FILE);
    let mut w = Writer::create(
        &weights_path,
        plan.tower
            .iter()
            .map(|t| PlannedTensor {
                name: format!("{text_prefix}{}", t.short),
                dtype: Dtype::Bf16,
                shape: t.source.shape.clone(),
            })
            .collect(),
    )?;
    let mut buf = vec![0u8; CHUNK_BYTES];
    let mut converted = Vec::with_capacity(CHUNK_BYTES);
    let (mut rounded, mut copied) = (0usize, 0usize);
    for planned in w.order() {
        let short = planned.name.strip_prefix(text_prefix).ok_or_else(|| {
            refuse(
                RefusalKind::Io,
                format!("writer planned {} outside {text_prefix}", planned.name),
            )
        })?;
        let t = by_short.get(short).ok_or_else(|| {
            refuse(
                RefusalKind::Io,
                format!("writer planned {} with no source", planned.name),
            )
        })?;
        let src_name = format!("{TOWER_PREFIX}{short}");
        w.begin(&planned.name)?;
        let size = u64::try_from(t.kind.size()).map_err(|e| Refusal::io(&weights_path, e))?;
        let total = t.source.nbytes();
        let mut at = 0u64;
        while at < total {
            let n = usize::try_from(
                (total - at)
                    .min(u64::try_from(CHUNK_BYTES).map_err(|e| Refusal::io(&weights_path, e))?),
            )
            .map_err(|e| Refusal::io(&weights_path, e))?;
            src.read_tensor_range(&t.source, at, &mut buf[..n])?;
            converted.clear();
            to_bf16(t.kind, &buf[..n], at / size, &mut converted)
                .map_err(|b| non_finite(&src_name, b))?;
            w.write(&converted)?;
            at += u64::try_from(n).map_err(|e| Refusal::io(&weights_path, e))?;
        }
        w.end()?;
        match t.kind {
            FloatSource::Bf16 => copied += 1,
            FloatSource::F16 | FloatSource::F32 => rounded += 1,
        }
    }
    let weights = w.finish()?;
    let weight_hash = weight_hash(&weights.tensor_digests);
    record(WEIGHTS_FILE, hex(&weights.sha256), weights.bytes);

    // span_head.safetensors and d17.safetensors: F32, bit for bit.
    let head = write_f32_file(
        src,
        &dir.join(SPAN_HEAD_FILE),
        SPAN_PREFIX,
        &plan.head,
        &mut buf,
    )?;
    let head_sha = hex(&head.sha256);
    record(SPAN_HEAD_FILE, head_sha.clone(), head.bytes);
    if !plan.d17.is_empty() {
        let d17 = write_f32_file(src, &dir.join(D17_FILE), D17_PREFIX, &plan.d17, &mut buf)?;
        record(D17_FILE, hex(&d17.sha256), d17.bytes);
    }

    // config.json and the tokenizer files, byte for byte.
    let config_sha = write_verified(
        &dir.join(CONFIG_FILE),
        &plan.config_bytes,
        RefusalKind::Config,
    )?;
    record(CONFIG_FILE, config_sha.clone(), len64(&plan.config_bytes)?);
    let mut tokenizer_hash = String::new();
    for (name, bytes) in &plan.tokenizer {
        let sha = write_verified(&dir.join(name), bytes, RefusalKind::Tokenizer)?;
        if *name == TOKENIZER_FILE {
            tokenizer_hash = sha.clone();
        }
        record(name, sha, len64(bytes)?);
    }

    let calibration = match &plan.calibration {
        Some((path, bytes, table)) => {
            let sha = write_verified(&dir.join(CALIBRATION_FILE), bytes, RefusalKind::Calibration)?;
            record(CALIBRATION_FILE, sha.clone(), len64(bytes)?);
            Some(json!({
                "file": CALIBRATION_FILE,
                "source": path.display().to_string(),
                "file_sha256": sha,
                "name": table.name,
                "table_hash": table.hash(),
                "gate": plan.gate.as_ref().map(|g| g.block.clone()),
            }))
        }
        // The runtime reads a null `calibration` as "no table"; the reason is recorded beside it.
        None => None,
    };
    let calibration_hash = plan.calibration.as_ref().map(|(_, _, t)| t.hash());
    let trained_families = plan.admitted.clone();

    let mut manifest = json!({
        "format": MANIFEST_FORMAT,
        "tool": "qd-export",
        "tool_version": env!("CARGO_PKG_VERSION"),
        // Read by `qd-release-check` (gate 4) beside the train manifest's own field: a release is
        // public unless both say "private". Only the caller's explicit statement is private.
        "adapter_visibility": plan.adapter_visibility.as_str(),
        "loader": {
            "crate": "qd-metal",
            "config": CONFIG_FILE,
            "weights": WEIGHTS_FILE,
            "tensor_prefix": text_prefix,
            "tokenizer": TOKENIZER_FILE,
            "span_head": format!("{SPAN_HEAD_FILE} (qd-metal's span module serves it, from the `span_head` block below)"),
            "d17": format!("{D17_FILE} (optional; qd-metal serves embed[answer ids] + D17)"),
        },
        "source": {
            "safetensors": req.source.display().to_string(),
            "safetensors_sha256": plan.source_sha256,
            "manifest": plan.manifest.path.display().to_string(),
            "manifest_sha256": plan.manifest.sha256,
            "manifest_tool": plan.manifest.tool,
            "ft_row_ids": plan.manifest.ft_row_ids,
            // What `expected_identity.prompt_format` was read from: the source manifest's field,
            // or the absent-means-1 default when it stated none.
            "prompt_format": plan.manifest.prompt_format,
            "prompt_format_stated": plan.manifest.prompt_format_stated,
            "n_tensors": src.tensors().len(),
            "tower_dtypes": plan.dtype_counts,
        },
        "base_snapshot": {
            "path": req.base_snapshot.display().to_string(),
            "config_sha256": config_sha,
            "tokenizer_json_sha256_pinned": req.tokenizer_sha256.to_ascii_lowercase(),
        },
        "conversion": {
            "tower": "every model.language_model.* tensor is BF16: F32 rounded to nearest with ties \
                      to even, F16 widened exactly then rounded once, BF16 copied bit for bit; a \
                      NaN, an infinity, or a value rounding to infinity is refused",
            "tower_rounded": rounded,
            "tower_copied": copied,
            "span_head": "F32, copied bit for bit",
            "d17": "F32, copied bit for bit, when the source carries d17.delta",
            "vocab_size": plan.layout.vocab,
            "hidden_size": plan.layout.hidden,
            "num_hidden_layers": plan.layout.layer_kinds.len(),
        },
        "span_head": span_head_block(plan, &head_sha),
        "d17": plan.d17.first().map(|(_, info)| d17_block(&shas[D17_FILE], plan.layout.hidden, &info.shape)),
        "dropped_extras": plan.dropped.iter().map(|d| json!({"name": d.name, "reason": d.reason})).collect::<Vec<_>>(),
        "calibration": calibration,
        // What goes together: this tower, served under this config.json, with this tokenizer, in
        // the prompt format it was trained on. `qd_runtime::release::Release::open` refuses a
        // config.json whose sha256 is not `config_sha256` and a `prompt_format` other than the
        // runtime's, and `Release::check_backend` a loaded tower whose hash is not `weight_hash`.
        "expected_identity": {
            "weight_hash": weight_hash,
            "config_sha256": config_sha,
            "tokenizer_hash": tokenizer_hash,
            "calibration_hash": calibration_hash,
            "prompt_format": plan.manifest.prompt_format,
            "not_computed": {
                "head_hash": "needs the tokenizer's 17 letter ids (qd-metal/src/backend.rs:345-356); \
                              this binary links no tokenizer",
                "label_set_hash": "needs the tokenizer's 17 letter ids (qd-metal/src/backend.rs:354-355)",
            },
        },
        "files": files,
        // Where `trained_families` came from. The runtime reads only `trained_families`.
        "train_manifest": {
            "path": plan.train.path.display().to_string(),
            "sha256": plan.train.sha256,
            "split": TRAIN_SPLIT,
            "n_rows": plan.train.n_rows,
            "rows_by_family": plan.train.rows_by_family,
            "ledger_binding": plan.ledger_binding,
            "data_snapshot_hash_as_recorded": plan.train.data_snapshot_hash,
            "rule": "trained_families is the sorted, unique family_id set of this manifest's \
                     entries. data_snapshot_hash is as the file records it, not re-derived here \
                     (qd-train's held-out door re-derives it)",
        },
    });
    // The task families the tower was trained on: `qd_runtime::admission` refuses every other
    // task as `task_not_trained` (Fable's pipeline ruling, item 4).
    manifest[TRAINED_FAMILIES_KEY] = Value::from(trained_families.clone());
    // Read by `qd-release-check`; the runtime reads only `trained_families`.
    manifest["excluded_families"] = plan
        .excluded
        .iter()
        .map(|e| json!({"family": e.family, "reason": e.reason}))
        .collect::<Vec<_>>()
        .into();
    // The shapes the train manifest records for the admitted families: what `qd-release-check`
    // enumerates, and what the calibration gate checked when the release has a table.
    let admitted_shapes: FamilyShapes = plan
        .train
        .shapes_by_family
        .iter()
        .filter(|(family, _)| plan.admitted.contains(family))
        .map(|(family, shapes)| (family.clone(), shapes.clone()))
        .collect();
    manifest["trained_slot_shapes"] = json!(admitted_shapes);
    if let Some(reason) = &plan.uncalibrated_reason {
        manifest["calibration_absent_reason"] = Value::from(reason.clone());
    }
    let text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| refuse(RefusalKind::Io, e.to_string()))?
        + "\n";
    write_verified(&dir.join(MANIFEST_FILE), text.as_bytes(), RefusalKind::Io)?;

    Ok(ExportSummary {
        out: req.out.clone(),
        weight_hash,
        tokenizer_hash,
        calibration_hash,
        trained_families,
        prompt_format: plan.manifest.prompt_format,
        files: shas,
        rounded,
        copied,
        dropped: plan.dropped.clone(),
    })
}

/// `<parent>/.<name>.qd-export-partial-<pid>`: beside the output, so the final rename does not
/// cross a filesystem.
fn staging_dir(out: &Path) -> Result<PathBuf> {
    let name = out.file_name().ok_or_else(|| {
        refuse(
            RefusalKind::OutputExists,
            format!("{} has no final component", out.display()),
        )
    })?;
    let mut staged = std::ffi::OsString::from(".");
    staged.push(name);
    staged.push(format!(".qd-export-partial-{}", std::process::id()));
    Ok(out.with_file_name(staged))
}

/// A new output directory and the sibling directory it is staged in. Shared by every writer in
/// this crate, so a release and an ensemble are published the same way.
pub(crate) struct Staging {
    out: PathBuf,
    parent: PathBuf,
    dir: PathBuf,
}

impl Staging {
    /// Refuse unless `out` does not exist, its parent is a directory, and its staging directory
    /// is free. Nothing is created.
    pub(crate) fn plan(out: &Path) -> Result<Self> {
        if std::fs::symlink_metadata(out).is_ok() {
            return Err(refuse(
                RefusalKind::OutputExists,
                format!(
                    "{} already exists; a release is never overwritten",
                    out.display()
                ),
            ));
        }
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.is_dir() {
            return Err(refuse(
                RefusalKind::Io,
                format!("{} is not a directory", parent.display()),
            ));
        }
        let dir = staging_dir(out)?;
        if std::fs::symlink_metadata(&dir).is_ok() {
            return Err(refuse(
                RefusalKind::OutputExists,
                format!("{} exists; another export may be running", dir.display()),
            ));
        }
        Ok(Self {
            out: out.to_path_buf(),
            parent: parent.to_path_buf(),
            dir,
        })
    }

    /// Create the staging directory, run `write` into it, and rename it to `out` only if
    /// `write` succeeded and `out` is still free. On any failure the staging directory is
    /// removed, and the refusal says so if it could not be.
    pub(crate) fn publish<T>(&self, write: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
        std::fs::create_dir(&self.dir).map_err(|e| Refusal::io(&self.dir, e))?;
        let written = write(&self.dir).and_then(|summary| {
            if std::fs::symlink_metadata(&self.out).is_ok() {
                return Err(refuse(
                    RefusalKind::OutputExists,
                    format!(
                        "{} appeared while the release was being written",
                        self.out.display()
                    ),
                ));
            }
            std::fs::rename(&self.dir, &self.out).map_err(|e| Refusal::io(&self.out, e))?;
            File::open(&self.parent)
                .and_then(|d| d.sync_all())
                .map_err(|e| Refusal::io(&self.parent, e))?;
            Ok(summary)
        });
        match written {
            Ok(summary) => Ok(summary),
            Err(mut err) => {
                if std::fs::symlink_metadata(&self.dir).is_ok()
                    && let Err(cleanup) = std::fs::remove_dir_all(&self.dir)
                {
                    err.detail.push_str(&format!(
                        "; and the staging directory {} could not be removed: {cleanup}",
                        self.dir.display()
                    ));
                }
                Err(err)
            }
        }
    }
}

/// Export `req.source` to `req.out`. Nothing is written unless every check passes; a failure
/// after staging began removes the staging directory and says so if it cannot.
pub fn export(req: &ExportRequest) -> Result<ExportSummary> {
    let staging = Staging::plan(&req.out)?;
    let src = SafeTensorsFile::open(&req.source)?;
    let plan = plan(req, &src)?;
    staging.publish(|dir| write_release(req, &src, &plan, dir))
}
