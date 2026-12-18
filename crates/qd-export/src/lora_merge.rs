//! LoRA merge: a base snapshot plus one LoRA adapter -> a snapshot whose target linears hold the
//! adapter folded in, which qd-metal (and torch) load as plain weights.
//!
//! qd-metal serves base text tensors plus an optional D17 readout delta and nothing else; it has
//! no LoRA path (GAP-V2-COLAB-ARM-QD-METAL-NO-LORA-SERVE-PATH-2026-11-29). An adapter trained by
//! `tools/job_lora_run.py` (adapter-only safetensors: `<module>.lora_A.weight` `[r, in]` and
//! `<module>.lora_B.weight` `[out, r]`, F32, module names relative to the text tower) is served by
//! folding it into the base:
//!
//! ```text
//! W' = round_bf16_rne(round_f32(W + (alpha / r) * sum_k B[o, k] * A[k, i]))   (sum in f64)
//! ```
//!
//! which is `qd_train.lora.LoRALinear`'s `y = x W^T + (alpha/r) (x A^T) B^T` with the update moved into
//! the weight. An F32 base target keeps F32 (the round to bf16 is skipped). Every other tensor of
//! the base file (the rest of the text tower, the vision tower, the MTP head) is copied byte for
//! byte, so the output is a drop-in snapshot.
//!
//! **Relation to `tools/ckpt_average.py --from lora-merged`.** That is the v1 release path's merge: it
//! reads the v1 reference arm's checkpoint bodies (`model_state` tower / lora_A / lora_B / lora_r /
//! lora_alpha), averages merged weights over seeds, and writes the `tower.*` checkpoint qd-export
//! releases (which also needs a span head and v1 ft rows the J-track does not have). This module
//! reads the J-track's adapter-only files and writes a snapshot. Same formula, different
//! arithmetic: there B @ A is a float32 matmul (implementation-defined summation order); here the
//! sum is f64, which differs on 3,165 of 1,371,537,408 elements (one bf16 ulp) for quick2 seed 0
//! epoch 3 (AUDIT/job-model-2026-11-09/lora-merge-2026-11-29/RESULT.md).
//!
//! **What the merge cannot keep.** A bf16 weight has 8 significant bits, so the part of a small
//! update below half an ulp of `W` is rounded away. Each merged tensor reports `delta_l2` (the L2
//! norm of the exact update) and `delta_rel_l2_error` (the L2 norm of what was lost, over
//! `delta_l2`; 0 keeps all of it, 1 keeps none). Whether what survives is enough is a parity
//! question for the served decisions, which this tool does not answer.
//!
//! **Pins.** A merge names four values before it reads a weight: the base shard's sha256, the
//! adapter's sha256, the rank and alpha. The adapter file carries neither rank as a pin nor alpha,
//! so the four come from the adapter's train ledger row ([`pins_from_train_row`]: `lora.r`,
//! `lora.alpha`, `base_safetensors_sha256` and the epoch's `adapters[].sha256`, as
//! `tools/job_lora_run.py` writes them), and a value given by hand must equal the row's
//! ([`GivenPins::resolve`]). The manifest names the row it came from.
//!
//! **Pins from a checkpoint export** ([`PinSource::ExportManifest`], `qd-merge-lora
//! --export-manifest`). An adapter `qd-export-checkpoint` wrote takes its four pins from that
//! export's manifest, which read rank and alpha from the trainer checkpoint's own metadata; the
//! merge re-checks them and the adapter's D17 data against it, and refuses such an adapter with
//! pins from anywhere else (its file states no alpha). Only this kind of merge records the
//! manifest it read, as an optional `export_manifest` object (`path`, `sha256`) in both
//! `lora-merge.json` and `release_manifest.json`. The key is additive: a merge whose pins are
//! given by hand or come from a train row writes neither file differently from before it existed
//! (`tests/lora_merge.rs` pins those bytes), and no reader requires or refuses it.
//!
//! **Arithmetic, stated against the registered wording.** `campaign/lora-2b-preregistered.json`
//! words the release merge "in f32, rounded once to bf16, RNE". This module sums the rank terms in
//! f64, rounds to f32, then rounds to bf16 once (RNE): no bf16 intermediate, and the f32 step is
//! where the f32 wording's own rounding sits. Against a B @ A-in-f32 merge it differs by one bf16
//! ulp on 3,165 of 1,371,537,408 elements for quick2 seed 0 epoch 3 (RESULT.md above); the merged
//! file c7a3c4f5... and every logit read from it were made by this rule, so it is kept.
//!
//! Refusals (nothing is left behind): the output exists; the base shard or the adapter is not the
//! pinned file; the adapter's rank is not the pinned rank; a key is not a LoRA factor; a module is outside [`LORA_TARGET_SUFFIXES`]; a factor is unpaired,
//! not F32, not 2-D or not finite; ranks disagree; the adapter names a module the base lacks or
//! leaves a base target unmerged; a factor's shape does not fit its base weight; the base is split
//! over more than one shard or its index disagrees with its shard; a merged value is not finite in
//! the output dtype; the base holds a release manifest (it is a release, not a base snapshot);
//! `d17.delta` is not F32 `[17, H]` with `H` the base's hidden size, or not finite.
//!
//! **Identity (lane QB, 2026-12-05).** An adapter `qd-export-checkpoint` wrote carries its
//! training base's sha256, its arm, rank and alpha in its header
//! ([`crate::identity::AdapterIdentity`]); the merge refuses it unless that base is the base file it
//! folds into and the rank and alpha are the pins. With an arm (`--registration`, `--arm`) the base
//! must also be the arm's and the header must name it, and an adapter with no identity header is
//! refused for an arm whose base is not the source (provenance unknown). With no arm, a header-less
//! adapter keeps the legacy path: the J-track adapters, whose train-row pins tie the base
//! ([`crate::identity::require_merge_identity`]). Nothing new is written by a merge.
//!
//! **D17 (lane W, 2026-12-04).** An adapter may carry [`D17_KEY`] (`d17.delta`, the 17-row readout
//! delta a LoRA+D17 run trains). It is not folded into the tower: the merge copies it bit for bit
//! into `d17.safetensors` and names its data hash in the tower's header ([`META_D17`], written
//! only when D17 is present, so a merge without D17 writes exactly lane B's bytes). Every merge
//! also writes `release_manifest.json` ([`RELEASE_FORMAT`]): the pins, every file's size and hash,
//! and the `d17` block qd-metal's loader binds; [`verify_merged_release`] is its admission, and the
//! merge runs it on what it wrote before the output appears.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use sha2::{Digest, Sha256};

use crate::bf16::{bf16_bits_to_f32, f32_to_bf16_rne};
pub use crate::checkpoint_export::ExportManifestRef;
use crate::checkpoint_export::read_export_pins;
use crate::export::{D17_FILE, d17_block, d17_row_letters, read_small, refuse};
use crate::identity::{AdapterIdentity, require_merge_identity};
use crate::layout::{D17_ROWS, D17_TENSOR};
use crate::refusal::{Refusal, RefusalKind, Result};
use crate::safetensors::{
    CHUNK_BYTES, Dtype, PlannedTensor, SafeTensorsFile, TensorInfo, Writer, sha256_file,
};

/// The module-name suffixes an adapter may wrap: `qd_train.lora.LORA_TARGET_SUFFIXES`, the trainer's
/// canonical table (`tests/lora_merge.rs` holds this copy equal to it).
pub const LORA_TARGET_SUFFIXES: [&str; 10] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

/// Where the text tower's tensors live in a snapshot (qd-metal's `weights::TEXT_PREFIX`).
pub const TEXT_PREFIX: &str = "model.language_model.";
/// The merged weights, one file (qd-metal reads it when there is no index).
pub const MODEL_FILE: &str = "model.safetensors";
/// What the merge did, with every input and output hash.
pub const MANIFEST_FILE: &str = "lora-merge.json";
pub const MANIFEST_FORMAT: &str = "qd-lora-merge.v1";
const INDEX_FILE: &str = "model.safetensors.index.json";

/// The adapter key of the 17-row readout delta (`[17, H]` F32, rows A..P then noul) a LoRA+D17
/// run trains beside its factors. It is not folded into the tower: the merge writes it as the
/// release's own D17 block, which qd-metal serves as `embed[answer ids] + D17`.
pub const D17_KEY: &str = "d17.delta";
/// The release manifest a merge writes beside the merged tower (the name qd-metal's D17 loader
/// reads), in [`RELEASE_FORMAT`].
pub use crate::export::MANIFEST_FILE as RELEASE_MANIFEST_FILE;
/// A merged release's manifest format. `qd_runtime::release::Release::open` reads only an
/// export's format (it needs calibration, trained families and an expected identity) and refuses
/// this one; [`verify_merged_release`] is this format's admission.
pub const RELEASE_FORMAT: &str = "qd-lora-merged-release.v1";
/// The merged tower's header keys, which bind the tower to its pins.
pub const META_ADAPTER: &str = "lora_merge_adapter_sha256";
pub const META_ALPHA: &str = "lora_merge_alpha";
pub const META_BASE: &str = "lora_merge_base_sha256";
pub const META_FORMAT: &str = "lora_merge_format";
pub const META_RANK: &str = "lora_merge_rank";
/// Written only when the adapter carries D17 (so a merge without D17 writes lane B's bytes): the
/// sha256 of the D17 tensor's data, so a tower cannot be paired with another run's D17.
pub const META_D17: &str = "lora_merge_d17_sha256";
/// The largest rank admitted; the trainer's is 16.
pub const MAX_RANK: usize = 256;
/// The largest side file copied (tokenizer.json is about 11 MiB).
const MAX_SIDE_FILE_BYTES: u64 = 512 * 1024 * 1024;
/// The largest train ledger read for a row (the quick2 ledger is about 75 KB).
pub const MAX_TRAIN_LEDGER_BYTES: u64 = 64 * 1024 * 1024;

/// One merge.
#[derive(Debug, Clone)]
pub struct MergeRequest {
    /// A Hugging Face snapshot directory: `config.json`, the tokenizer, and the weights in one
    /// shard (with or without `model.safetensors.index.json`).
    pub base_snapshot: PathBuf,
    /// The base shard's sha256, 64 hex; refused, before anything is written, unless the shard
    /// hashes to this.
    pub base_sha256: String,
    /// The adapter-only safetensors file.
    pub adapter: PathBuf,
    /// The adapter's sha256, 64 hex; the file is refused unless it hashes to this.
    pub adapter_sha256: String,
    /// The rank every factor pair must have.
    pub rank: usize,
    /// LoRA alpha (the scaling is alpha / r). Not in the adapter file, so it is pinned and
    /// recorded.
    pub alpha: u32,
    /// Where the pins were read from, recorded in the manifest: a train ledger row or an export
    /// manifest ([`PinSource`]); `None` when all four were given by hand (still every one pinned
    /// and checked against the files).
    pub pins_from: Option<PinSource>,
    /// The registered arm the merge is bound to, when one is given: the base must be the arm's,
    /// and an adapter without an identity header is refused for a non-source arm
    /// ([`crate::identity::require_merge_identity`]).
    pub arm: Option<crate::identity::ArmSelection>,
    /// The snapshot directory to create. It must not exist.
    pub out: PathBuf,
}

/// The named source a merge's pins came from: exactly one of the two.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PinSource {
    /// A train ledger row ([`pins_from_train_row`]); its pins are resolved before the request is
    /// built, and the row is recorded.
    TrainRow(TrainRowRef),
    /// A checkpoint export's manifest (`qd_export::checkpoint_export`): the merge reads it (pinned
    /// by its sha256) and refuses unless the request's base sha256, adapter sha256, rank and alpha
    /// and the adapter's D17 data hash are the manifest's.
    ExportManifest(ExportManifestRef),
}

impl PinSource {
    fn train_row(&self) -> Option<&TrainRowRef> {
        match self {
            Self::TrainRow(t) => Some(t),
            Self::ExportManifest(_) => None,
        }
    }

    fn export_manifest(&self) -> Option<&ExportManifestRef> {
        match self {
            Self::TrainRow(_) => None,
            Self::ExportManifest(m) => Some(m),
        }
    }
}

/// Where a merge's pins came from: one train ledger row and the epoch whose adapter is merged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainRowRef {
    pub ledger: PathBuf,
    pub run_id: String,
    pub epoch: u32,
}

/// The four values a merge is pinned to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterPins {
    pub base_sha256: String,
    pub adapter_sha256: String,
    pub rank: usize,
    pub alpha: u32,
}

/// Pins given by hand; each one may be absent.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GivenPins {
    pub base_sha256: Option<String>,
    pub adapter_sha256: Option<String>,
    pub rank: Option<usize>,
    pub alpha: Option<u32>,
}

impl GivenPins {
    /// With a train row: the row's pins, and every value given by hand must equal the row's. With
    /// none: every pin must be given.
    pub fn resolve(self, row: Option<&AdapterPins>) -> Result<AdapterPins> {
        let Some(row) = row else {
            let missing: Vec<&str> = [
                ("base sha256", self.base_sha256.is_none()),
                ("adapter sha256", self.adapter_sha256.is_none()),
                ("rank", self.rank.is_none()),
                ("alpha", self.alpha.is_none()),
            ]
            .into_iter()
            .filter_map(|(n, absent)| absent.then_some(n))
            .collect();
            return match (self.base_sha256, self.adapter_sha256, self.rank, self.alpha) {
                (Some(base_sha256), Some(adapter_sha256), Some(rank), Some(alpha)) => {
                    Ok(AdapterPins {
                        base_sha256,
                        adapter_sha256,
                        rank,
                        alpha,
                    })
                }
                _ => Err(adapter_err(format!(
                    "with no train row every pin is given by hand; missing {missing:?}"
                ))),
            };
        };
        let differs = |what: &str, given: String, pinned: String| {
            adapter_err(format!(
                "the {what} given ({given}) is not the train row's ({pinned})"
            ))
        };
        if let Some(v) = self.base_sha256
            && v != row.base_sha256
        {
            return Err(differs("base sha256", v, row.base_sha256.clone()));
        }
        if let Some(v) = self.adapter_sha256
            && v != row.adapter_sha256
        {
            return Err(differs("adapter sha256", v, row.adapter_sha256.clone()));
        }
        if let Some(v) = self.rank
            && v != row.rank
        {
            return Err(differs("rank", v.to_string(), row.rank.to_string()));
        }
        if let Some(v) = self.alpha
            && v != row.alpha
        {
            return Err(differs("alpha", v.to_string(), row.alpha.to_string()));
        }
        Ok(row.clone())
    }
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// The one row of `ledger` whose `run_id` is `run_id`. Every line must be a JSON object; zero
/// or several matching rows are refused.
pub fn read_train_row(ledger: &Path, run_id: &str) -> Result<Value> {
    let bytes = crate::export::read_bounded(ledger, RefusalKind::Adapter, MAX_TRAIN_LEDGER_BYTES)?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| adapter_err(format!("{}: not UTF-8: {e}", ledger.display())))?;
    let mut found = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).map_err(|e| {
            adapter_err(format!(
                "{} line {}: not JSON: {e}",
                ledger.display(),
                n + 1
            ))
        })?;
        if v.get("run_id").and_then(Value::as_str) == Some(run_id) {
            found.push(v);
        }
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(adapter_err(format!(
            "{}: no row has run_id {run_id:?}",
            ledger.display()
        ))),
        n => Err(adapter_err(format!(
            "{}: {n} rows have run_id {run_id:?}",
            ledger.display()
        ))),
    }
}

/// The pins of epoch `epoch`'s adapter in a completed train row (`tools/job_lora_run.py`'s
/// `*-train` kinds): `lora.r`, `lora.alpha`, `base_safetensors_sha256` and the one
/// `adapters[]` entry of that epoch.
pub fn pins_from_train_row(row: &Value, epoch: u32) -> Result<AdapterPins> {
    let kind = row.get("kind").and_then(Value::as_str).unwrap_or("");
    if !kind.ends_with("-train") {
        return Err(adapter_err(format!(
            "the row's kind {kind:?} is not a *-train row"
        )));
    }
    let status = row.get("status").and_then(Value::as_str).unwrap_or("");
    if status != "completed" {
        return Err(adapter_err(format!(
            "the train row's status is {status:?}, not \"completed\""
        )));
    }
    let lora = row.get("lora");
    let int = |key: &str| -> Result<u64> {
        lora.and_then(|l| l.get(key))
            .and_then(Value::as_u64)
            .filter(|v| *v > 0)
            .ok_or_else(|| {
                adapter_err(format!(
                    "the train row's lora.{key} is not a positive integer"
                ))
            })
    };
    let rank = usize::try_from(int("r")?)
        .ok()
        .filter(|r| *r <= MAX_RANK)
        .ok_or_else(|| adapter_err(format!("the train row's lora.r is over {MAX_RANK}")))?;
    let alpha = u32::try_from(int("alpha")?)
        .map_err(|_| adapter_err("the train row's lora.alpha does not fit u32"))?;
    let base_sha256 = row
        .get("base_safetensors_sha256")
        .and_then(Value::as_str)
        .filter(|s| is_hex64(s))
        .ok_or_else(|| adapter_err("the train row's base_safetensors_sha256 is not 64 hex"))?
        .to_string();
    let entries: Vec<&Value> = row
        .get("adapters")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter(|e| e.get("epoch").and_then(Value::as_u64) == Some(u64::from(epoch)))
                .collect()
        })
        .unwrap_or_default();
    let entry = match entries.as_slice() {
        [one] => *one,
        [] => {
            return Err(adapter_err(format!(
                "the train row lists no adapter for epoch {epoch}"
            )));
        }
        many => {
            return Err(adapter_err(format!(
                "the train row lists {} adapters for epoch {epoch}",
                many.len()
            )));
        }
    };
    let adapter_sha256 = entry
        .get("sha256")
        .and_then(Value::as_str)
        .filter(|s| is_hex64(s))
        .ok_or_else(|| {
            adapter_err(format!(
                "the train row's epoch {epoch} adapter sha256 is not 64 hex"
            ))
        })?
        .to_string();
    Ok(AdapterPins {
        base_sha256,
        adapter_sha256,
        rank,
        alpha,
    })
}

/// One merged weight and how much of its update the output dtype kept.
#[derive(Debug, Clone, PartialEq)]
pub struct MergedTensor {
    pub name: String,
    /// L2 norm of the exact update (alpha / r) B A.
    pub delta_l2: f64,
    /// L2 norm of (W' - W) - (alpha / r) B A, over `delta_l2`; 0 when `delta_l2` is 0.
    pub delta_rel_l2_error: f64,
}

/// What a merge wrote.
#[derive(Debug, Clone)]
pub struct MergeSummary {
    pub out: PathBuf,
    pub rank: usize,
    pub alpha: u32,
    pub scaling: f64,
    pub merged: Vec<MergedTensor>,
    /// Base tensors copied byte for byte.
    pub copied: usize,
    pub base_safetensors_sha256: String,
    pub adapter_sha256: String,
    pub model_sha256: String,
    /// Side files copied from the base snapshot, `(name, sha256)`, in name order.
    pub files: Vec<(String, String)>,
    /// The D17 block written beside the tower, when the adapter carries `d17.delta`.
    pub d17: Option<D17Binding>,
}

/// A release's D17 as [`verify_merged_release`] bound it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct D17Binding {
    /// The tower's hidden size (`embed_tokens` columns), which D17's rows match.
    pub hidden: usize,
    /// sha256 of `d17.safetensors`.
    pub file_sha256: String,
    /// sha256 of the D17 tensor's data (the value the tower's `lora_merge_d17_sha256` names).
    pub content_sha256: String,
}

/// A merged release that [`verify_merged_release`] admitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergedRelease {
    pub pins: AdapterPins,
    /// sha256 of the merged tower, `model.safetensors`.
    pub model_sha256: String,
    pub d17: Option<D17Binding>,
}

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn adapter_err(msg: impl Into<String>) -> Refusal {
    refuse(RefusalKind::Adapter, msg)
}

/// A factor's key and header.
type Factor = (String, TensorInfo);
/// A module's two factors as they are found: `(lora_A, lora_B)`.
type FactorPair = (Option<Factor>, Option<Factor>);

/// The adapter's D17 tensor, checked to be F32 `[17, H]` and finite.
struct D17Src {
    info: TensorInfo,
}

/// One target: the base weight and its two factors, values in memory.
struct Target {
    base_name: String,
    out: usize,
    inp: usize,
    a: Vec<f32>,
    b: Vec<f32>,
}

/// Merge `req.adapter` into `req.base_snapshot`, writing `req.out`.
pub fn merge_lora(req: &MergeRequest) -> Result<MergeSummary> {
    if fs::symlink_metadata(&req.out).is_ok() {
        return Err(refuse(
            RefusalKind::OutputExists,
            format!("{} already exists", req.out.display()),
        ));
    }
    if req.alpha == 0 {
        return Err(adapter_err("alpha must be positive, got 0"));
    }
    let pin = req.adapter_sha256.as_str();
    if !is_hex64(pin) {
        return Err(adapter_err(format!(
            "the adapter pin {pin:?} is not 64 hex (lower case)"
        )));
    }
    if !is_hex64(&req.base_sha256) {
        return Err(refuse(
            RefusalKind::Base,
            format!(
                "the base pin {:?} is not 64 hex (lower case)",
                req.base_sha256
            ),
        ));
    }
    let arm = match &req.arm {
        Some(sel) => Some(sel.resolve().map_err(|e| adapter_err(e.to_string()))?.1),
        None => None,
    };
    let adapter_sha256 = hex(sha256_file(&req.adapter)?);
    if adapter_sha256 != pin {
        return Err(adapter_err(format!(
            "{}: sha256 is {adapter_sha256}, not the pinned {pin}",
            req.adapter.display()
        )));
    }
    match req.pins_from.as_ref().and_then(PinSource::export_manifest) {
        Some(m) => check_export_pins(req, m)?,
        None => refuse_an_exported_adapter(&req.adapter)?,
    }

    let (shard, index_names) = locate_base(&req.base_snapshot)?;
    let marker = req.base_snapshot.join(RELEASE_MANIFEST_FILE);
    if fs::symlink_metadata(&marker).is_ok() {
        return Err(refuse(
            RefusalKind::SourceFormat,
            format!(
                "{}: the base holds {RELEASE_MANIFEST_FILE}, so it is a release, not a base snapshot; merge into the snapshot it was made from",
                req.base_snapshot.display()
            ),
        ));
    }
    let base = SafeTensorsFile::open(&shard)?;
    let base_sha256 = hex(base.sha256()?);
    if base_sha256 != req.base_sha256 {
        return Err(refuse(
            RefusalKind::Base,
            format!(
                "{}: sha256 is {base_sha256}, not the pinned {}",
                shard.display(),
                req.base_sha256
            ),
        ));
    }
    if let Some(names) = index_names {
        check_index(&names, &base)?;
    }
    let adapter = SafeTensorsFile::open(&req.adapter)?;
    let header = AdapterIdentity::from_metadata(adapter.metadata())
        .map_err(|e| adapter_err(format!("{}: {e}", req.adapter.display())))?;
    require_merge_identity(
        header.as_ref(),
        &base_sha256,
        req.rank,
        req.alpha,
        arm.as_ref(),
    )
    .map_err(|e| adapter_err(format!("{}: {e}", req.adapter.display())))?;
    let (rank, targets, d17) = plan(&base, &adapter)?;
    if rank != req.rank {
        return Err(adapter_err(format!(
            "the adapter's rank is {rank}, not the pinned rank {}",
            req.rank
        )));
    }
    let scaling = f64::from(req.alpha) / rank as f64;

    let Some(parent) = req.out.parent() else {
        return Err(refuse(
            RefusalKind::Io,
            format!("{} has no parent", req.out.display()),
        ));
    };
    let Some(leaf) = req.out.file_name() else {
        return Err(refuse(
            RefusalKind::Io,
            format!("{} has no name", req.out.display()),
        ));
    };
    let staging = parent.join(format!(
        ".{}.staging-{}",
        leaf.to_string_lossy(),
        std::process::id()
    ));
    fs::create_dir(&staging).map_err(|e| Refusal::io(&staging, e))?;
    let written = write_snapshot(
        req,
        &staging,
        &shard,
        &base,
        &base_sha256,
        rank,
        scaling,
        &targets,
        &adapter_sha256,
        &adapter,
        d17.as_ref(),
    );
    let finished = written.and_then(|summary| {
        if fs::symlink_metadata(&req.out).is_ok() {
            return Err(refuse(
                RefusalKind::OutputExists,
                format!("{} appeared during the merge", req.out.display()),
            ));
        }
        fs::rename(&staging, &req.out).map_err(|e| Refusal::io(&req.out, e))?;
        Ok(summary)
    });
    match finished {
        Ok(s) => Ok(s),
        Err(mut e) => {
            if let Err(clean) = fs::remove_dir_all(&staging) {
                e.detail = format!(
                    "{}; and the staging directory {} could not be removed: {clean}",
                    e.detail,
                    staging.display()
                );
            }
            Err(e)
        }
    }
}

/// The one shard file of the base, and the tensor names its index declares (when it has one).
fn locate_base(dir: &Path) -> Result<(PathBuf, Option<BTreeSet<String>>)> {
    let index = dir.join(INDEX_FILE);
    if !index.is_file() {
        let single = dir.join(MODEL_FILE);
        if !single.is_file() {
            return Err(refuse(
                RefusalKind::SourceFormat,
                format!("{}: no {INDEX_FILE} or {MODEL_FILE}", dir.display()),
            ));
        }
        return Ok((single, None));
    }
    let k = RefusalKind::SourceFormat;
    let bytes = read_small(&index, k)?;
    let doc: Value = serde_json::from_slice(&bytes)
        .map_err(|e| refuse(k, format!("{}: not JSON: {e}", index.display())))?;
    let Some(map) = doc.get("weight_map").and_then(Value::as_object) else {
        return Err(refuse(
            k,
            format!("{}: no weight_map object", index.display()),
        ));
    };
    let mut shards = BTreeSet::new();
    for (name, v) in map {
        let Some(s) = v.as_str() else {
            return Err(refuse(
                k,
                format!("{}: {name} maps to a non-string", index.display()),
            ));
        };
        shards.insert(s.to_string());
    }
    let shard = match shards.len() {
        1 => shards.into_iter().next().unwrap_or_default(),
        n => {
            return Err(refuse(
                k,
                format!(
                    "{}: names {n} shard files; the merge reads one shard",
                    index.display()
                ),
            ));
        }
    };
    if shard.is_empty() || shard.contains('/') || shard == "." || shard == ".." {
        return Err(refuse(
            k,
            format!(
                "{}: shard name {shard:?} is not a file name",
                index.display()
            ),
        ));
    }
    Ok((dir.join(shard), Some(map.keys().cloned().collect())))
}

fn check_index(names: &BTreeSet<String>, base: &SafeTensorsFile) -> Result<()> {
    let have: BTreeSet<String> = base.tensors().keys().cloned().collect();
    if *names == have {
        return Ok(());
    }
    let only_index: Vec<&String> = names.difference(&have).take(5).collect();
    let only_shard: Vec<&String> = have.difference(names).take(5).collect();
    Err(refuse(
        RefusalKind::SourceFormat,
        format!(
            "the base index and its shard disagree: in the index only {only_index:?}, in the shard only {only_shard:?}"
        ),
    ))
}

fn is_target_module(module: &str) -> bool {
    LORA_TARGET_SUFFIXES
        .iter()
        .any(|s| module == *s || module.ends_with(&format!(".{s}")))
}

fn read_f32(f: &SafeTensorsFile, name: &str, info: &TensorInfo) -> Result<Vec<f32>> {
    let mut buf = vec![
        0u8;
        usize::try_from(info.nbytes())
            .map_err(|e| refuse(RefusalKind::Io, e.to_string()))?
    ];
    f.read_tensor_range(info, 0, &mut buf)?;
    let vals: Vec<f32> = buf
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    if let Some((i, v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(refuse(
            RefusalKind::NonFinite,
            format!("{name}: element {i} is {v}"),
        ));
    }
    Ok(vals)
}

/// Pair the adapter's factors, check them against the base, and read them.
fn plan(
    base: &SafeTensorsFile,
    adapter: &SafeTensorsFile,
) -> Result<(usize, Vec<Target>, Option<D17Src>)> {
    // module -> (A, B)
    let mut pairs: BTreeMap<String, FactorPair> = BTreeMap::new();
    let mut d17 = None;
    for (name, info) in adapter.tensors() {
        if name == D17_KEY {
            d17 = Some(check_d17(base, adapter, info)?);
            continue;
        }
        let (module, is_a) = if let Some(m) = name.strip_suffix(".lora_A.weight") {
            (m, true)
        } else if let Some(m) = name.strip_suffix(".lora_B.weight") {
            (m, false)
        } else {
            return Err(adapter_err(format!(
                "{name} is not a LoRA factor (<module>.lora_A.weight or <module>.lora_B.weight)"
            )));
        };
        if !is_target_module(module) {
            return Err(adapter_err(format!(
                "{module} is not in the target table (qd_train.lora.LORA_TARGET_SUFFIXES)"
            )));
        }
        if info.dtype != Dtype::F32 {
            return Err(refuse(
                RefusalKind::Dtype,
                format!("{name} is {}, not F32", info.dtype.as_str()),
            ));
        }
        if info.shape.len() != 2 {
            return Err(refuse(
                RefusalKind::ShapeMismatch,
                format!("{name} has shape {:?}, not 2-D", info.shape),
            ));
        }
        let slot = pairs.entry(module.to_string()).or_default();
        if is_a {
            slot.0 = Some((name.clone(), info.clone()));
        } else {
            slot.1 = Some((name.clone(), info.clone()));
        }
    }
    if pairs.is_empty() {
        return Err(adapter_err("the adapter holds no LoRA factor"));
    }

    let mut rank: Option<(usize, String)> = None;
    let mut targets = Vec::with_capacity(pairs.len());
    let mut covered = BTreeSet::new();
    for (module, slot) in &pairs {
        let (a_name, a) = match &slot.0 {
            Some(x) => x,
            None => return Err(adapter_err(format!("{module} has lora_B but no lora_A"))),
        };
        let (b_name, b) = match &slot.1 {
            Some(x) => x,
            None => return Err(adapter_err(format!("{module} has lora_A but no lora_B"))),
        };
        let r = a.shape[0];
        if b.shape[1] != r {
            return Err(adapter_err(format!(
                "{module}: lora_A has rank {r}, lora_B has rank {}",
                b.shape[1]
            )));
        }
        if r == 0 || r > MAX_RANK {
            return Err(adapter_err(format!(
                "{module}: rank {r} is outside 1..={MAX_RANK}"
            )));
        }
        match &rank {
            None => rank = Some((r, module.clone())),
            Some((r0, m0)) if *r0 != r => {
                return Err(adapter_err(format!(
                    "rank {r0} on {m0}, rank {r} on {module}: one adapter has one rank"
                )));
            }
            Some(_) => {}
        }
        let base_name = format!("{TEXT_PREFIX}{module}.weight");
        let Some(w) = base.tensors().get(&base_name) else {
            return Err(adapter_err(format!(
                "{module}: the base has no {base_name}"
            )));
        };
        if !matches!(w.dtype, Dtype::Bf16 | Dtype::F32) {
            return Err(refuse(
                RefusalKind::Dtype,
                format!(
                    "{base_name} is {}; the merge writes BF16 or F32",
                    w.dtype.as_str()
                ),
            ));
        }
        if w.shape.len() != 2 || w.shape[0] != b.shape[0] || w.shape[1] != a.shape[1] {
            return Err(refuse(
                RefusalKind::ShapeMismatch,
                format!(
                    "{base_name} is {:?}; lora_B is {:?} and lora_A is {:?}",
                    w.shape, b.shape, a.shape
                ),
            ));
        }
        covered.insert(base_name.clone());
        targets.push(Target {
            base_name,
            out: w.shape[0],
            inp: w.shape[1],
            a: read_f32(adapter, a_name, a)?,
            b: read_f32(adapter, b_name, b)?,
        });
    }
    let unmerged: Vec<&String> = base
        .tensors()
        .keys()
        .filter(|n| {
            n.strip_prefix(TEXT_PREFIX)
                .and_then(|m| m.strip_suffix(".weight"))
                .is_some_and(is_target_module)
        })
        .filter(|n| !covered.contains(*n))
        .collect();
    if !unmerged.is_empty() {
        return Err(adapter_err(format!(
            "the adapter leaves {} base target(s) unmerged: {:?}",
            unmerged.len(),
            unmerged.iter().take(8).collect::<Vec<_>>()
        )));
    }
    let r = rank.map(|(r, _)| r).unwrap_or_default();
    Ok((r, targets, d17))
}

/// The tower's hidden size: the column count of its `embed_tokens`.
fn tower_hidden(f: &SafeTensorsFile) -> Option<usize> {
    let e = f
        .tensors()
        .get(&format!("{TEXT_PREFIX}embed_tokens.weight"))?;
    match e.shape.as_slice() {
        [_, h] => Some(*h),
        _ => None,
    }
}

/// `d17.delta` must be F32 `[17, H]` with `H` the base's hidden size, every value finite.
fn check_d17(
    base: &SafeTensorsFile,
    adapter: &SafeTensorsFile,
    info: &TensorInfo,
) -> Result<D17Src> {
    if info.dtype != Dtype::F32 {
        return Err(refuse(
            RefusalKind::Dtype,
            format!(
                "{D17_KEY} is {}, not F32: D17 is the f32 delta the loader adds to the answer rows",
                info.dtype.as_str()
            ),
        ));
    }
    let Some(hidden) = tower_hidden(base) else {
        return Err(refuse(
            RefusalKind::SourceFormat,
            format!(
                "{D17_KEY}: the base has no 2-D {TEXT_PREFIX}embed_tokens.weight to size it by"
            ),
        ));
    };
    if info.shape != [D17_ROWS, hidden] {
        return Err(refuse(
            RefusalKind::ShapeMismatch,
            format!(
                "{D17_KEY} has shape {:?}; D17 is [{D17_ROWS}, {hidden}] (A..P and noul by the tower's hidden size)",
                info.shape
            ),
        ));
    }
    read_f32(adapter, D17_KEY, info)?;
    Ok(D17Src { info: info.clone() })
}

/// `W + scaling * B A` for one target, in the base's dtype, and what the dtype kept.
fn merge_one(
    t: &Target,
    info: &TensorInfo,
    raw: &[u8],
    rank: usize,
    scaling: f64,
) -> Result<(Vec<u8>, MergedTensor)> {
    let n = t.out * t.inp;
    let w: Vec<f32> = match info.dtype {
        Dtype::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        _ => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
    };
    if w.len() != n {
        return Err(refuse(
            RefusalKind::ShapeMismatch,
            format!("{}: {} values, not {n}", t.base_name, w.len()),
        ));
    }
    let mut out = Vec::with_capacity(n * info.dtype.size());
    let (mut delta_sq, mut err_sq) = (0f64, 0f64);
    let mut acc = vec![0f64; t.inp];
    for o in 0..t.out {
        acc.iter_mut().for_each(|x| *x = 0.0);
        for k in 0..rank {
            let bk = f64::from(t.b[o * rank + k]);
            if bk == 0.0 {
                continue;
            }
            let row = &t.a[k * t.inp..(k + 1) * t.inp];
            for (x, av) in acc.iter_mut().zip(row) {
                *x += bk * f64::from(*av);
            }
        }
        for (i, x) in acc.iter().enumerate() {
            let idx = o * t.inp + i;
            let w0 = f64::from(w[idx]);
            let d = scaling * x;
            let merged = (w0 + d) as f32;
            let nonfinite = || {
                refuse(
                    RefusalKind::NonFinite,
                    format!(
                        "{} element {idx}: W + delta = {} is not finite in {}",
                        t.base_name,
                        w0 + d,
                        info.dtype.as_str()
                    ),
                )
            };
            if !merged.is_finite() {
                return Err(nonfinite());
            }
            let kept = match info.dtype {
                Dtype::Bf16 => {
                    let bits = f32_to_bf16_rne(merged).ok_or_else(nonfinite)?;
                    out.extend_from_slice(&bits.to_le_bytes());
                    f64::from(bf16_bits_to_f32(bits)) - w0
                }
                _ => {
                    out.extend_from_slice(&merged.to_le_bytes());
                    f64::from(merged) - w0
                }
            };
            delta_sq += d * d;
            err_sq += (kept - d) * (kept - d);
        }
    }
    let delta_l2 = delta_sq.sqrt();
    let delta_rel_l2_error = if delta_l2 > 0.0 {
        err_sq.sqrt() / delta_l2
    } else {
        0.0
    };
    Ok((
        out,
        MergedTensor {
            name: t.base_name.clone(),
            delta_l2,
            delta_rel_l2_error,
        },
    ))
}

fn io<T>(path: &Path, r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Refusal::io(path, e))
}

#[allow(clippy::too_many_arguments)]
fn write_snapshot(
    req: &MergeRequest,
    staging: &Path,
    shard: &Path,
    base: &SafeTensorsFile,
    base_sha256: &str,
    rank: usize,
    scaling: f64,
    targets: &[Target],
    adapter_sha256: &str,
    adapter: &SafeTensorsFile,
    d17: Option<&D17Src>,
) -> Result<MergeSummary> {
    let base_sha256 = base_sha256.to_string();
    // D17's bytes, copied bit for bit, and the hash of its data the tower's header will carry.
    let d17 = match d17 {
        Some(s) => {
            let mut raw = vec![
                0u8;
                usize::try_from(s.info.nbytes())
                    .map_err(|e| refuse(RefusalKind::Io, e.to_string()))?
            ];
            adapter.read_tensor_range(&s.info, 0, &mut raw)?;
            let content = sha256_hex(&raw);
            Some((s, raw, content))
        }
        None => None,
    };
    let by_name: BTreeMap<&str, &Target> =
        targets.iter().map(|t| (t.base_name.as_str(), t)).collect();
    let plan: Vec<PlannedTensor> = base
        .tensors()
        .iter()
        .map(|(name, info)| PlannedTensor {
            name: name.clone(),
            dtype: info.dtype,
            shape: info.shape.clone(),
        })
        .collect();
    let mut metadata: BTreeMap<String, String> = [
        (META_ADAPTER, adapter_sha256.to_string()),
        (META_ALPHA, req.alpha.to_string()),
        (META_BASE, base_sha256.clone()),
        (META_FORMAT, MANIFEST_FORMAT.to_string()),
        (META_RANK, rank.to_string()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    if let Some((_, _, content)) = &d17 {
        metadata.insert(META_D17.to_string(), content.clone());
    }
    let model_path = staging.join(MODEL_FILE);
    let mut w = Writer::create_with_metadata(&model_path, plan, &metadata)?;
    let mut merged = Vec::with_capacity(targets.len());
    let mut copied = 0usize;
    let mut buf = vec![0u8; CHUNK_BYTES];
    for p in w.order() {
        let info = &base.tensors()[&p.name];
        w.begin(&p.name)?;
        if let Some(t) = by_name.get(p.name.as_str()) {
            let mut raw = vec![
                0u8;
                usize::try_from(info.nbytes())
                    .map_err(|e| refuse(RefusalKind::Io, e.to_string()))?
            ];
            base.read_tensor_range(info, 0, &mut raw)?;
            let (bytes, stats) = merge_one(t, info, &raw, rank, scaling)?;
            w.write(&bytes)?;
            merged.push(stats);
        } else {
            let total = info.nbytes();
            let mut at = 0u64;
            while at < total {
                let n = usize::try_from((total - at).min(CHUNK_BYTES as u64))
                    .map_err(|e| refuse(RefusalKind::Io, e.to_string()))?;
                base.read_tensor_range(info, at, &mut buf[..n])?;
                w.write(&buf[..n])?;
                at += n as u64;
            }
            copied += 1;
        }
        w.end()?;
    }
    let written = w.finish()?;
    let model_sha256 = hex(written.sha256);

    let mut files = Vec::new();
    let mut side_bytes = Vec::new();
    let mut entries: Vec<_> = io(&req.base_snapshot, fs::read_dir(&req.base_snapshot))?
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|e| Refusal::io(&req.base_snapshot, e))?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name.ends_with(".safetensors") || name == INDEX_FILE {
            continue;
        }
        let src = e.path();
        let meta = io(&src, fs::metadata(&src))?;
        if !meta.is_file() {
            continue;
        }
        if meta.len() > MAX_SIDE_FILE_BYTES {
            return Err(refuse(
                RefusalKind::SourceFormat,
                format!(
                    "{}: {} bytes is over the {MAX_SIDE_FILE_BYTES}-byte side-file bound",
                    src.display(),
                    meta.len()
                ),
            ));
        }
        let dst = staging.join(&name);
        io(&dst, fs::copy(&src, &dst))?;
        let (a, b) = (sha256_file(&src)?, sha256_file(&dst)?);
        if a != b {
            return Err(refuse(
                RefusalKind::Io,
                format!("{name} did not copy intact"),
            ));
        }
        side_bytes.push(meta.len());
        files.push((name, hex(b)));
    }

    // d17.safetensors: the one tensor `delta`, F32, bit for bit.
    let d17_written = match &d17 {
        Some((s, raw, content)) => {
            let path = staging.join(D17_FILE);
            let mut w = Writer::create(
                &path,
                vec![PlannedTensor {
                    name: D17_TENSOR.to_string(),
                    dtype: Dtype::F32,
                    shape: s.info.shape.clone(),
                }],
            )?;
            w.begin(D17_TENSOR)?;
            w.write(raw)?;
            w.end()?;
            let f = w.finish()?;
            Some((
                hex(f.sha256),
                f.bytes,
                content.clone(),
                s.info.shape.clone(),
            ))
        }
        None => None,
    };

    let mut manifest = json!({
        "format": MANIFEST_FORMAT,
        "rule": "W' = round_bf16_rne(round_f32(W + (alpha / r) * sum_k B[o, k] * A[k, i])) with the sum in f64 (an F32 base target skips the bf16 round); every other base tensor copied byte for byte",
        "base": {
            "snapshot": req.base_snapshot.display().to_string(),
            "safetensors": shard.file_name().map(|s| s.to_string_lossy().into_owned()),
            "safetensors_sha256": base_sha256,
            "tensors": base.tensors().len(),
        },
        "adapter": {"path": req.adapter.display().to_string(), "sha256": adapter_sha256},
        "rank": rank,
        "alpha": req.alpha,
        "scaling": scaling,
        "train_row": req.pins_from.as_ref().and_then(PinSource::train_row).map(|t| json!({
            "ledger": t.ledger.display().to_string(), "run_id": t.run_id, "epoch": t.epoch,
        })),
        "merged": merged.iter().map(|m| json!({
            "name": m.name, "delta_l2": m.delta_l2, "delta_rel_l2_error": m.delta_rel_l2_error,
        })).collect::<Vec<_>>(),
        "copied_tensors": copied,
        "output": {"model": MODEL_FILE, "model_sha256": model_sha256, "bytes": written.bytes},
        "files": files.iter().map(|(n, s)| (n.clone(), Value::from(s.clone()))).collect::<serde_json::Map<_, _>>(),
    });
    if let Some(m) = req.pins_from.as_ref().and_then(PinSource::export_manifest) {
        manifest["export_manifest"] =
            json!({"path": m.path.display().to_string(), "sha256": m.sha256});
    }
    if let Some((sha, bytes, content, shape)) = &d17_written {
        manifest["d17"] = json!({
            "file": D17_FILE, "sha256": sha, "bytes": bytes, "content_sha256": content,
            "shape": shape, "tensor": D17_TENSOR, "source_key": D17_KEY,
        });
    }
    let record_bytes = write_json_new(&staging.join(MANIFEST_FILE), &manifest)?;

    // The release manifest: the pins, every file's hash, and the d17 block qd-metal's loader binds.
    let mut listed = serde_json::Map::new();
    let mut list = |name: &str, sha: String, bytes: u64| {
        listed.insert(name.to_string(), json!({"sha256": sha, "bytes": bytes}));
    };
    list(MODEL_FILE, model_sha256.clone(), written.bytes);
    for ((name, sha), bytes) in files.iter().zip(&side_bytes) {
        list(name, sha.clone(), *bytes);
    }
    list(
        MANIFEST_FILE,
        sha256_hex(&record_bytes),
        u64::try_from(record_bytes.len()).map_err(|e| refuse(RefusalKind::Io, e.to_string()))?,
    );
    let d17_json = match &d17_written {
        Some((sha, bytes, content, shape)) => {
            list(D17_FILE, sha.clone(), *bytes);
            let mut b = d17_block(sha, shape[1], shape);
            b["content_sha256"] = json!(content);
            b
        }
        None => Value::Null,
    };
    let release = json!({
        "format": RELEASE_FORMAT,
        "tool": "qd-merge-lora",
        "tool_version": env!("CARGO_PKG_VERSION"),
        "admission": "qd_export::lora_merge::verify_merged_release: every file listed here is re-hashed, \
                      an unlisted file is refused, the lora pins must equal the tower header's \
                      lora_merge_* keys (and the caller's, when given), and the d17 block must bind \
                      its file, its content and the tower. qd_runtime::release::Release::open reads \
                      only an export's format and refuses this one.",
        "loader": {
            "crate": "qd-metal",
            "weights": MODEL_FILE,
            "tensor_prefix": TEXT_PREFIX,
            "d17": format!("{D17_FILE} (when the adapter carried {D17_KEY}; qd-metal serves embed[answer ids] + D17)"),
        },
        "lora": {
            "base_safetensors_sha256": base_sha256,
            "adapter_sha256": adapter_sha256,
            "rank": rank,
            "alpha": req.alpha,
            "scaling": scaling,
        },
        "merge_record": MANIFEST_FILE,
        "train_row": req.pins_from.as_ref().and_then(PinSource::train_row).map(|t| json!({
            "ledger": t.ledger.display().to_string(), "run_id": t.run_id, "epoch": t.epoch,
        })),
        "d17": d17_json,
        "files": listed,
    });
    let mut release = release;
    if let Some(m) = req.pins_from.as_ref().and_then(PinSource::export_manifest) {
        release["export_manifest"] =
            json!({"path": m.path.display().to_string(), "sha256": m.sha256});
    }
    write_json_new(&staging.join(RELEASE_MANIFEST_FILE), &release)?;
    // The merge admits what it wrote by the same check a reader runs.
    let pins = AdapterPins {
        base_sha256: base_sha256.clone(),
        adapter_sha256: adapter_sha256.to_string(),
        rank,
        alpha: req.alpha,
    };
    let verified = verify_merged_release(staging, Some(&pins))?;

    Ok(MergeSummary {
        out: req.out.clone(),
        rank,
        alpha: req.alpha,
        scaling,
        merged,
        copied,
        base_safetensors_sha256: base_sha256,
        adapter_sha256: adapter_sha256.to_string(),
        model_sha256,
        files,
        d17: verified.d17,
    })
}

/// An adapter `qd-export-checkpoint` wrote carries no rank or alpha of its own: its scale is the
/// checkpoint's, which only the export manifest pins. Merged with pins given by hand or read from a
/// train row (which states none for these runs), its alpha would come from a value nothing checks
/// against the file, and a wrong one folds the update in at the wrong scale without a refusal.
fn refuse_an_exported_adapter(adapter: &Path) -> Result<()> {
    let file = SafeTensorsFile::open(adapter)?;
    if let Some(layout) = file.metadata().get(crate::checkpoint_export::META_LAYOUT) {
        return Err(adapter_err(format!(
            "{}: written by qd-export-checkpoint ({} {layout:?}), so its rank and alpha are the \
             checkpoint's; merge it with its export manifest (--export-manifest), not with pins \
             given by hand or a train row",
            adapter.display(),
            crate::checkpoint_export::META_LAYOUT
        )));
    }
    Ok(())
}

/// The export manifest's pins must be the request's, and the adapter's D17 data the manifest's.
fn check_export_pins(req: &MergeRequest, m: &ExportManifestRef) -> Result<()> {
    let p = read_export_pins(m)?;
    for (what, given, pinned) in [
        (
            "adapter sha256",
            req.adapter_sha256.clone(),
            p.adapter_sha256.clone(),
        ),
        (
            "base sha256",
            req.base_sha256.clone(),
            p.base_sha256.clone(),
        ),
        ("rank", req.rank.to_string(), p.rank.to_string()),
        ("alpha", req.alpha.to_string(), p.alpha.to_string()),
    ] {
        if given != pinned {
            return Err(adapter_err(format!(
                "the {what} given ({given}) is not the export manifest's ({pinned}, {})",
                m.path.display()
            )));
        }
    }
    let adapter = SafeTensorsFile::open(&req.adapter)?;
    let info = adapter.tensors().get(D17_KEY).ok_or_else(|| {
        adapter_err(format!(
            "{}: no {D17_KEY}, but the export manifest pins D17 data {}",
            req.adapter.display(),
            p.d17_content_sha256
        ))
    })?;
    let mut raw =
        vec![0u8; usize::try_from(info.nbytes()).map_err(|e| adapter_err(e.to_string()))?];
    adapter.read_tensor_range(info, 0, &mut raw)?;
    let got = sha256_hex(&raw);
    if got != p.d17_content_sha256 {
        return Err(adapter_err(format!(
            "{D17_KEY}'s data hashes to {got}, not the export manifest's {}",
            p.d17_content_sha256
        )));
    }
    // The arm the manifest names is the one the adapter's header names (both written by the same
    // export); a manifest from before exports named an arm pins an adapter with no header.
    let header = AdapterIdentity::from_metadata(adapter.metadata())
        .map_err(|e| adapter_err(format!("{}: {e}", req.adapter.display())))?;
    let header_arm = header.as_ref().map(|h| h.arm.as_str());
    if header_arm != p.arm.as_deref() {
        return Err(adapter_err(format!(
            "{}: the adapter header names arm {header_arm:?}, the export manifest ({}) names {:?}",
            req.adapter.display(),
            m.path.display(),
            p.arm
        )));
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut a = [0u8; 32];
    a.copy_from_slice(&Sha256::digest(bytes));
    hex(a)
}

/// Write `v` pretty-printed plus a newline to a new file (refused if it exists); the bytes written.
fn write_json_new(path: &Path, v: &Value) -> Result<Vec<u8>> {
    let mut text = serde_json::to_string_pretty(v)
        .map_err(|e| refuse(RefusalKind::Io, e.to_string()))?
        .into_bytes();
    text.push(b'\n');
    let mut f = io(
        path,
        File::options().write(true).create_new(true).open(path),
    )?;
    io(path, f.write_all(&text))?;
    io(path, f.sync_all())?;
    Ok(text)
}

fn release_err(msg: impl Into<String>) -> Refusal {
    refuse(RefusalKind::Release, msg)
}

/// A refusal from a reader, re-kinded as the release's.
fn as_release(e: Refusal) -> Refusal {
    release_err(e.detail)
}

/// Whether `dir`'s release manifest names [`RELEASE_FORMAT`] (a merged release, admitted by
/// [`verify_merged_release`] rather than by `Release::open`). An absent or unreadable manifest is
/// not one.
pub fn is_merged_release(dir: &Path) -> bool {
    read_small(&dir.join(RELEASE_MANIFEST_FILE), RefusalKind::Release)
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .is_some_and(|m| m.get("format").and_then(Value::as_str) == Some(RELEASE_FORMAT))
}

/// Admit a merged release: its manifest is [`RELEASE_FORMAT`]; every file it lists has the
/// recorded size and sha256 and no other file is there; its LoRA pins equal the ones the merged
/// tower's header carries (and `expected`'s, when given); and its `d17` block, when present,
/// binds `d17.safetensors` by file hash, data hash (also in the tower's header), hidden size, row
/// order and shape. Anything else is refused with [`RefusalKind::Release`].
pub fn verify_merged_release(dir: &Path, expected: Option<&AdapterPins>) -> Result<MergedRelease> {
    let mpath = dir.join(RELEASE_MANIFEST_FILE);
    let m: Value = serde_json::from_slice(&read_small(&mpath, RefusalKind::Release)?)
        .map_err(|e| release_err(format!("{}: not JSON: {e}", mpath.display())))?;
    let format = m.get("format").and_then(Value::as_str);
    if format != Some(RELEASE_FORMAT) {
        return Err(release_err(format!(
            "{}: format is {format:?}, not {RELEASE_FORMAT:?}",
            mpath.display()
        )));
    }

    // Every listed file, re-hashed; nothing unlisted.
    let Some(files) = m.get("files").and_then(Value::as_object) else {
        return Err(release_err(format!("{}: no files object", mpath.display())));
    };
    let mut listed: BTreeMap<String, String> = BTreeMap::new();
    for (name, entry) in files {
        if name.is_empty()
            || name.contains('/')
            || name.starts_with('.')
            || name == RELEASE_MANIFEST_FILE
        {
            return Err(release_err(format!(
                "files names {name:?}, which is not a file of the release"
            )));
        }
        let want = entry
            .get("sha256")
            .and_then(Value::as_str)
            .filter(|s| is_hex64(s))
            .ok_or_else(|| release_err(format!("files.{name}.sha256 is not 64 hex")))?;
        let want_bytes = entry
            .get("bytes")
            .and_then(Value::as_u64)
            .ok_or_else(|| release_err(format!("files.{name}.bytes is not a byte count")))?;
        let p = dir.join(name);
        let meta = fs::symlink_metadata(&p).map_err(|e| {
            release_err(format!(
                "{name} is listed in the manifest's files but cannot be read: {e}"
            ))
        })?;
        if !meta.is_file() {
            return Err(release_err(format!(
                "{name} is listed in the manifest's files but is not a regular file"
            )));
        }
        if meta.len() != want_bytes {
            return Err(release_err(format!(
                "{name} is {} bytes; the manifest's files entry records {want_bytes}",
                meta.len()
            )));
        }
        let got = hex(sha256_file(&p).map_err(as_release)?);
        if got != want {
            return Err(release_err(format!(
                "{name}: sha256 is {got}; the manifest's files entry records {want}"
            )));
        }
        listed.insert(name.clone(), got);
    }
    let entries = fs::read_dir(dir).map_err(|e| release_err(format!("{}: {e}", dir.display())))?;
    for e in entries {
        let e = e.map_err(|e| release_err(format!("{}: {e}", dir.display())))?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == RELEASE_MANIFEST_FILE || listed.contains_key(&name) {
            continue;
        }
        return Err(release_err(format!(
            "{name} is in the release but not listed in its manifest's files"
        )));
    }
    let Some(model_sha256) = listed.get(MODEL_FILE).cloned() else {
        return Err(release_err(format!(
            "the manifest's files do not list {MODEL_FILE}"
        )));
    };

    // The pins the manifest records.
    let Some(lora) = m.get("lora").and_then(Value::as_object) else {
        return Err(release_err(format!("{}: no lora object", mpath.display())));
    };
    let hex_pin = |k: &str| {
        lora.get(k)
            .and_then(Value::as_str)
            .filter(|s| is_hex64(s))
            .map(str::to_string)
            .ok_or_else(|| release_err(format!("lora.{k} is not 64 hex")))
    };
    let num_pin = |k: &str| {
        lora.get(k)
            .and_then(Value::as_u64)
            .ok_or_else(|| release_err(format!("lora.{k} is not a whole number")))
    };
    let pins = AdapterPins {
        base_sha256: hex_pin("base_safetensors_sha256")?,
        adapter_sha256: hex_pin("adapter_sha256")?,
        rank: usize::try_from(num_pin("rank")?)
            .map_err(|e| release_err(format!("lora.rank: {e}")))?,
        alpha: u32::try_from(num_pin("alpha")?)
            .map_err(|e| release_err(format!("lora.alpha: {e}")))?,
    };

    // D17: present in the manifest exactly when its file is listed, and bound to it.
    let tower = SafeTensorsFile::open(&dir.join(MODEL_FILE)).map_err(as_release)?;
    let block = m.get("d17").filter(|b| !b.is_null());
    let d17 = match (block, listed.get(D17_FILE)) {
        (None, None) => None,
        (None, Some(_)) => {
            return Err(release_err(format!(
                "the manifest's d17 is null but {D17_FILE} is listed: an unbound D17 is not served"
            )));
        }
        (Some(_), None) => {
            return Err(release_err(format!(
                "the manifest records a d17 block but its files do not list {D17_FILE}"
            )));
        }
        (Some(b), Some(file_sha)) => Some(bind_d17(dir, b, file_sha, &tower)?),
    };

    // The tower's own header must name the same pins (and the same D17).
    let want: [(&str, &str, Option<String>); 6] = [
        (
            META_FORMAT,
            "merge format",
            Some(MANIFEST_FORMAT.to_string()),
        ),
        (
            META_BASE,
            "lora.base_safetensors_sha256",
            Some(pins.base_sha256.clone()),
        ),
        (
            META_ADAPTER,
            "lora.adapter_sha256",
            Some(pins.adapter_sha256.clone()),
        ),
        (META_RANK, "lora.rank", Some(pins.rank.to_string())),
        (META_ALPHA, "lora.alpha", Some(pins.alpha.to_string())),
        (
            META_D17,
            "d17.content_sha256",
            d17.as_ref().map(|d| d.content_sha256.clone()),
        ),
    ];
    let header = tower.metadata();
    let differ: Vec<String> = want
        .iter()
        .filter(|(k, _, v)| header.get(*k) != v.as_ref())
        .map(|(k, field, v)| {
            format!(
                "the tower's header {k} is {:?}, the manifest's {field} is {v:?}",
                header.get(*k)
            )
        })
        .collect();
    if !differ.is_empty() {
        return Err(release_err(format!(
            "{MODEL_FILE} is not the tower this release's manifest records: {}",
            differ.join("; ")
        )));
    }

    if let Some(x) = expected {
        let mut differ = Vec::new();
        if x.base_sha256 != pins.base_sha256 {
            differ.push(format!(
                "base_safetensors_sha256: expected {}, the release's is {}",
                x.base_sha256, pins.base_sha256
            ));
        }
        if x.adapter_sha256 != pins.adapter_sha256 {
            differ.push(format!(
                "adapter_sha256: expected {}, the release's is {}",
                x.adapter_sha256, pins.adapter_sha256
            ));
        }
        if x.rank != pins.rank {
            differ.push(format!(
                "rank: expected {}, the release's is {}",
                x.rank, pins.rank
            ));
        }
        if x.alpha != pins.alpha {
            differ.push(format!(
                "alpha: expected {}, the release's is {}",
                x.alpha, pins.alpha
            ));
        }
        if !differ.is_empty() {
            return Err(release_err(format!(
                "the release is not the one the caller pinned: {}",
                differ.join("; ")
            )));
        }
    }
    Ok(MergedRelease {
        pins,
        model_sha256,
        d17,
    })
}

/// The `d17` block against `d17.safetensors` (already re-hashed to `file_sha`) and the tower.
fn bind_d17(dir: &Path, b: &Value, file_sha: &str, tower: &SafeTensorsFile) -> Result<D17Binding> {
    let recorded = b.get("sha256").and_then(Value::as_str);
    if recorded != Some(file_sha) {
        return Err(release_err(format!(
            "d17.sha256 is {recorded:?}; {D17_FILE} hashes to {file_sha}"
        )));
    }
    let want_letters = d17_row_letters();
    let letters = b.get("row_letters").and_then(Value::as_str);
    if letters != Some(want_letters.as_str()) {
        return Err(release_err(format!(
            "d17.row_letters is {letters:?}, not {want_letters:?} (A..P then noul)"
        )));
    }
    let rows = b.get("rows").and_then(Value::as_u64);
    if rows != u64::try_from(D17_ROWS).ok() {
        return Err(release_err(format!("d17.rows is {rows:?}, not {D17_ROWS}")));
    }
    let Some(hidden) = tower_hidden(tower) else {
        return Err(release_err(format!(
            "{MODEL_FILE} has no 2-D {TEXT_PREFIX}embed_tokens.weight to bind d17.hidden_size to"
        )));
    };
    let h = b.get("hidden_size").and_then(Value::as_u64);
    if h != u64::try_from(hidden).ok() {
        return Err(release_err(format!(
            "d17.hidden_size is {h:?}; the tower's hidden size is {hidden}"
        )));
    }
    let f = SafeTensorsFile::open(&dir.join(D17_FILE)).map_err(as_release)?;
    let names: Vec<&String> = f.tensors().keys().collect();
    let Some(info) = f.tensors().get(D17_TENSOR).filter(|_| names.len() == 1) else {
        return Err(release_err(format!(
            "{D17_FILE} holds {names:?}, not the one tensor {D17_TENSOR:?}"
        )));
    };
    if info.dtype != Dtype::F32 || info.shape != [D17_ROWS, hidden] {
        return Err(release_err(format!(
            "{D17_FILE}: {D17_TENSOR} is {} {:?}, not F32 [{D17_ROWS}, {hidden}]",
            info.dtype.as_str(),
            info.shape
        )));
    }
    let mut raw =
        vec![0u8; usize::try_from(info.nbytes()).map_err(|e| release_err(e.to_string()))?];
    f.read_tensor_range(info, 0, &mut raw).map_err(as_release)?;
    if let Some((i, v)) = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .enumerate()
        .find(|(_, v)| !v.is_finite())
    {
        return Err(release_err(format!("{D17_FILE}: element {i} is {v}")));
    }
    let content = sha256_hex(&raw);
    let want = b.get("content_sha256").and_then(Value::as_str);
    if want != Some(content.as_str()) {
        return Err(release_err(format!(
            "d17.content_sha256 is {want:?}; the data in {D17_FILE} hashes to {content}"
        )));
    }
    Ok(D17Binding {
        hidden,
        file_sha256: file_sha.to_string(),
        content_sha256: content,
    })
}
