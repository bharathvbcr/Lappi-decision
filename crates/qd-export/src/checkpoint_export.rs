//! A trainer checkpoint's LoRA adapter, exported as the one file `qd-merge-lora` reads, plus a
//! manifest that pins it (Lappi v2 registration 1, lane INT3, 2026-12-05).
//!
//! **Input.** One `ckpt-<step>` directory ojas-train's loop wrote (`trainer.json` in
//! [`CHECKPOINT_FORMAT`], `host.f32`, and the provider's `adapters.safetensors` and
//! `moments.safetensors`), read through ojas-train's own [`ResumeState::read`] (every recorded
//! digest checked), and the training ledger holding the run's `ft` row.
//!
//! **The two layouts** ([`CheckpointLayout`], recognised in one place, [`CheckpointLayout::detect`]):
//!
//! * [`CheckpointLayout::Nested`], `ckpt-N/provider/provider/{adapters,moments}.safetensors`: what
//!   ojas 83c1b003 (this workspace's pin) writes. `TapeStepProvider::save_state_with` writes into
//!   `dir.join("provider")` (ojas-model `qwen35/step_provider.rs:1445-1447`) and the loop hands it
//!   `ckpt-N/provider` (ojas-train `lappi/trainer.rs:1377-1379`).
//! * [`CheckpointLayout::Flat`], `ckpt-N/provider/{adapters,moments}.safetensors`: what a later ojas
//!   writes (`save_state_with` writes into `dir` itself, ojas commit 55a86c12); the run that will be
//!   exported is built against that tree.
//!
//! Both record `format` [`CHECKPOINT_FORMAT`] and adapter layout version 1, so no version field
//! tells them apart: the directory does. Exactly one must be present, with exactly its two files
//! and nothing else, and `trainer.json`'s `provider_files` must list exactly those two; both,
//! neither, one file without the other, or any other entry is a refusal naming the directory and
//! what was found. One layout is never read as the other.
//!
//! **What is exported.** The LoRA factors, F32, under their module names with the tower prefix
//! [`TEXT_PREFIX`] stripped (the names `qd-merge-lora` reads), and `d17.delta`, the D17 readout's
//! value from `host.f32` (never its AdamW moments). The span head's host entries are dropped, and
//! their names and count recorded. They are spelled bare, as the trainers' `HostSpanHead`
//! registers them, or under `span_head.`, never both in one checkpoint; the rule is
//! [`crate::span_head_names`]. Anything else is refused.
//!
//! **Pins.** Rank, alpha and the base's sha256 come from the checkpoint (`adapters.safetensors`'s
//! `ojas.adapter.*` metadata), cross-checked against the factor shapes; alpha must be a whole
//! number, as the merge's is. The run's `ft` row is bound by its `row_id`; what both it and the
//! checkpoint state must agree (the seed, the base sha256, the LoRA optimizer label), and the
//! row line's sha256 is recorded. The row states no rank or alpha, so those are the checkpoint's.
//!
//! **The arm** (lane QB, 2026-12-05). The export is made for one registered arm
//! (`--registration`, `--arm`): the checkpoint's base sha256 must be the arm's training base, and
//! a checkpoint whose adapters carry a quantizer record is refused for a source-base arm; a
//! quantised arm is refused at this pin (`crate::identity::require_export_arm`). The adapter's
//! header carries [`AdapterIdentity`] (base sha256, arm, rank, alpha) beside [`META_LAYOUT`], for
//! every arm, and the manifest names the arm and its registration's sha256, so the merge can hold
//! the adapter to the base it folds into.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use ojas_train::lappi::trainer::{CHECKPOINT_FORMAT, ResumeState};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::export::{read_bounded, refuse};
use crate::identity::{AdapterIdentity, ArmSelection, IdentityError, require_export_arm};
use crate::lora_merge::{D17_KEY, MAX_RANK, MAX_TRAIN_LEDGER_BYTES, TEXT_PREFIX};
use crate::refusal::{Refusal, RefusalKind, Result};
use crate::safetensors::{Dtype, PlannedTensor, SafeTensorsFile, Writer, sha256_file};
use crate::span_head_names::{self, SPAN_HEAD_PREFIX};

/// The manifest's format.
pub const EXPORT_FORMAT: &str = "qd-checkpoint-adapter-export.v1";
/// The adapter file, as `qd-merge-lora --adapter` reads it.
pub const EXPORT_ADAPTER_FILE: &str = "adapter.safetensors";
/// The manifest beside it.
pub const EXPORT_MANIFEST_FILE: &str = "export-manifest.json";
/// The adapters file's metadata keys and the one layout version this reads (ojas-model
/// `qwen35/adapters.rs:70-97`, the same at 83c1b003 and later).
const KEY_LAYOUT: &str = "ojas.adapter.layout";
/// One LoRA factor as found: its tensor name and shape.
type Factor = (String, Vec<usize>);
const KEY_RANK: &str = "ojas.adapter.lora_rank";
const KEY_ALPHA: &str = "ojas.adapter.lora_alpha";
const KEY_BASE: &str = "ojas.adapter.base_sha256";
const KEY_BASE_FILE: &str = "ojas.adapter.base_file";
const KEY_QUANT_FORMAT: &str = "ojas.adapter.quant.format";
const ADAPTER_LAYOUT_VERSION: &str = "1";
const ADAPTERS_FILE: &str = "adapters.safetensors";
const MOMENTS_FILE: &str = "moments.safetensors";
const D17_ROWS: usize = 17;
const MAX_TRAINER_JSON_BYTES: u64 = 256 << 20;
/// The adapter header key that records which layout the factors were read from.
pub const META_LAYOUT: &str = "qd_export_checkpoint_layout";

fn ckpt_err(msg: impl Into<String>) -> Refusal {
    refuse(RefusalKind::Checkpoint, msg)
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// Where a checkpoint's provider files live. The one place a layout is recognised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointLayout {
    /// `ckpt-N/provider/provider/{adapters,moments}.safetensors` (ojas 83c1b003).
    Nested,
    /// `ckpt-N/provider/{adapters,moments}.safetensors` (ojas from 55a86c12).
    Flat,
}

impl CheckpointLayout {
    pub fn name(self) -> &'static str {
        match self {
            Self::Nested => "nested",
            Self::Flat => "flat",
        }
    }

    /// The ojas source that writes this layout.
    pub fn written_by(self) -> &'static str {
        match self {
            Self::Nested => {
                "ojas 83c1b003: ojas-model qwen35/step_provider.rs:1445-1447 under \
                 ojas-train lappi/trainer.rs:1377-1379"
            }
            Self::Flat => "ojas 55a86c12 and later: save_state_with writes into the provider dir",
        }
    }

    /// The provider files, relative to `ckpt-N/provider`, as `trainer.json` lists them.
    pub fn provider_files(self) -> [&'static str; 2] {
        match self {
            Self::Nested => [
                "provider/adapters.safetensors",
                "provider/moments.safetensors",
            ],
            Self::Flat => [ADAPTERS_FILE, MOMENTS_FILE],
        }
    }

    /// The adapters file of the checkpoint at `ckpt`.
    pub fn adapters_path(self, ckpt: &Path) -> PathBuf {
        ckpt.join("provider").join(self.provider_files()[0])
    }

    /// Which layout `ckpt` holds: exactly one, with exactly its files. Everything else is refused
    /// with the directory and what it holds; nothing is guessed.
    pub fn detect(ckpt: &Path) -> Result<Self> {
        let provider = ckpt.join("provider");
        let list = |dir: &Path| -> Result<BTreeMap<String, bool>> {
            let mut out = BTreeMap::new();
            for e in fs::read_dir(dir).map_err(|e| ckpt_err(format!("{}: {e}", dir.display())))? {
                let e = e.map_err(|e| ckpt_err(format!("{}: {e}", dir.display())))?;
                let ft = e
                    .file_type()
                    .map_err(|err| ckpt_err(format!("{}: {err}", e.path().display())))?;
                if ft.is_symlink() {
                    return Err(ckpt_err(format!(
                        "{}: a symlink in a checkpoint is never followed",
                        e.path().display()
                    )));
                }
                out.insert(e.file_name().to_string_lossy().into_owned(), ft.is_dir());
            }
            Ok(out)
        };
        let top = list(&provider)?;
        let pair = [ADAPTERS_FILE, MOMENTS_FILE];
        let nested_dir = top.get("provider") == Some(&true);
        let flat_files: Vec<&str> = pair
            .iter()
            .copied()
            .filter(|f| top.contains_key(*f))
            .collect();
        let found = |m: &BTreeMap<String, bool>| {
            m.iter()
                .map(|(n, d)| if *d { format!("{n}/") } else { n.clone() })
                .collect::<Vec<_>>()
        };
        let exactly_pair = |dir: &Path, m: &BTreeMap<String, bool>, layout: Self| -> Result<()> {
            let missing: Vec<&str> = pair
                .iter()
                .copied()
                .filter(|f| m.get(*f) != Some(&false))
                .collect();
            let extra: Vec<&String> = m.keys().filter(|n| !pair.contains(&n.as_str())).collect();
            if !extra.is_empty() {
                return Err(ckpt_err(format!(
                    "{}: the {} layout holds exactly {pair:?}, but this directory also holds \
                     {extra:?} (found {:?}); nothing may be added to a checkpoint",
                    dir.display(),
                    layout.name(),
                    found(m)
                )));
            }
            if !missing.is_empty() {
                return Err(ckpt_err(format!(
                    "{}: a partial {} layout: {missing:?} missing (found {:?}); the adapter \
                     checkpoint is both files or none",
                    dir.display(),
                    layout.name(),
                    found(m)
                )));
            }
            Ok(())
        };
        match (nested_dir, flat_files.is_empty()) {
            (true, false) => Err(ckpt_err(format!(
                "{}: both layouts are present (provider/ and {flat_files:?}; found {:?}); \
                 a checkpoint holds exactly one",
                provider.display(),
                found(&top)
            ))),
            (false, true) => Err(ckpt_err(format!(
                "{}: neither layout is present: no provider/ directory and no {pair:?} \
                 (found {:?})",
                provider.display(),
                found(&top)
            ))),
            (true, true) => {
                let others: Vec<&String> = top.keys().filter(|n| *n != "provider").collect();
                if !others.is_empty() {
                    return Err(ckpt_err(format!(
                        "{}: the nested layout holds only provider/, but this directory also \
                         holds {others:?} (found {:?}); nothing may be added to a checkpoint",
                        provider.display(),
                        found(&top)
                    )));
                }
                let inner = provider.join("provider");
                exactly_pair(&inner, &list(&inner)?, Self::Nested)?;
                Ok(Self::Nested)
            }
            (false, false) => {
                exactly_pair(&provider, &top, Self::Flat)?;
                Ok(Self::Flat)
            }
        }
    }
}

/// One export.
#[derive(Debug, Clone)]
pub struct CheckpointExportRequest {
    /// One `ckpt-<step>` directory.
    pub checkpoint: PathBuf,
    /// The training ledger holding the run's `ft` row.
    pub ledger: PathBuf,
    /// That row's `row_id`.
    pub row_id: String,
    /// The registered arm the checkpoint is exported for (`--registration FILE --arm ID`).
    pub arm: ArmSelection,
    /// The directory to create (it must not exist): [`EXPORT_ADAPTER_FILE`] and
    /// [`EXPORT_MANIFEST_FILE`].
    pub out: PathBuf,
}

/// What an export wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointExportSummary {
    pub out: PathBuf,
    pub layout: CheckpointLayout,
    pub adapter_sha256: String,
    pub manifest_sha256: String,
    pub rank: usize,
    pub alpha: u32,
    pub base_sha256: String,
    /// The registered arm the export was made for (the adapter header's `qd_export_arm`).
    pub arm: String,
    /// sha256 of `d17.delta`'s data (F32 little-endian), the value a merged release's `d17` block
    /// carries as `content_sha256`.
    pub d17_content_sha256: String,
    pub hidden: usize,
    pub factors: usize,
    pub dropped: Vec<String>,
}

/// The pins an export manifest gives a merge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPins {
    pub adapter_sha256: String,
    pub rank: usize,
    pub alpha: u32,
    pub base_sha256: String,
    pub d17_content_sha256: String,
    /// The arm the export was made for (`arm.id`); `None` for a manifest written before exports
    /// named one.
    pub arm: Option<String>,
}

/// Export `req.checkpoint`'s adapter and D17 into `req.out`.
pub fn export_checkpoint(req: &CheckpointExportRequest) -> Result<CheckpointExportSummary> {
    if req.out.exists() {
        return Err(refuse(
            RefusalKind::OutputExists,
            format!("{} exists; an export never overwrites", req.out.display()),
        ));
    }
    let (registration, arm) = req.arm.resolve().map_err(identity_refusal)?;
    let ckpt = &req.checkpoint;
    let layout = CheckpointLayout::detect(ckpt)?;

    // trainer.json: the format, and provider_files exactly the layout's two.
    let tpath = ckpt.join("trainer.json");
    let tbytes = read_bounded(&tpath, RefusalKind::Checkpoint, MAX_TRAINER_JSON_BYTES)?;
    let trainer: Value = serde_json::from_slice(&tbytes)
        .map_err(|e| ckpt_err(format!("{}: not JSON: {e}", tpath.display())))?;
    let format = trainer.get("format").and_then(Value::as_str);
    if format != Some(CHECKPOINT_FORMAT) {
        return Err(ckpt_err(format!(
            "{}: format is {format:?}; this export reads {CHECKPOINT_FORMAT:?} only",
            tpath.display()
        )));
    }
    let listed: BTreeMap<String, String> = trainer
        .get("provider_files")
        .and_then(Value::as_object)
        .ok_or_else(|| ckpt_err(format!("{}: no provider_files object", tpath.display())))?
        .iter()
        .map(|(k, v)| {
            v.as_str()
                .filter(|s| is_hex64(s))
                .map(|s| (k.clone(), s.to_owned()))
                .ok_or_else(|| ckpt_err(format!("provider_files.{k} is not 64 hex")))
        })
        .collect::<Result<_>>()?;
    let want: BTreeSet<&str> = layout.provider_files().into_iter().collect();
    let got: BTreeSet<&str> = listed.keys().map(String::as_str).collect();
    if got != want {
        return Err(ckpt_err(format!(
            "{}: provider_files lists {got:?}, but the directory is the {} layout, whose files \
             are {want:?}",
            tpath.display(),
            layout.name()
        )));
    }
    // ojas-train's reader: every recorded digest, the host values split from their moments.
    let state = ResumeState::read(ckpt)
        .map_err(|e| ckpt_err(format!("{}: ResumeState::read: {e}", ckpt.display())))?;

    // The adapters file: its metadata, then its factors.
    let apath = layout.adapters_path(ckpt);
    let adapters = SafeTensorsFile::open(&apath)?;
    let meta = adapters.metadata();
    let get = |k: &str| {
        meta.get(k)
            .map(String::as_str)
            .ok_or_else(|| ckpt_err(format!("{}: no {k} in its metadata", apath.display())))
    };
    let version = get(KEY_LAYOUT)?;
    if version != ADAPTER_LAYOUT_VERSION {
        return Err(ckpt_err(format!(
            "{}: {KEY_LAYOUT} is {version:?}; this export reads layout {ADAPTER_LAYOUT_VERSION} only",
            apath.display()
        )));
    }
    let has_quant_record = meta.contains_key(KEY_QUANT_FORMAT);
    let rank_text = get(KEY_RANK)?;
    let rank: usize = rank_text
        .parse()
        .ok()
        .filter(|r: &usize| (1..=MAX_RANK).contains(r) && r.to_string() == rank_text)
        .ok_or_else(|| {
            ckpt_err(format!(
                "{KEY_RANK} {rank_text:?} is not a rank in 1..={MAX_RANK}"
            ))
        })?;
    let alpha_text = get(KEY_ALPHA)?;
    let alpha_f: f32 = alpha_text
        .parse()
        .map_err(|e| ckpt_err(format!("{KEY_ALPHA} {alpha_text:?}: {e}")))?;
    if !(alpha_f.is_finite() && alpha_f > 0.0 && alpha_f.fract() == 0.0 && alpha_f <= 65536.0) {
        return Err(ckpt_err(format!(
            "{KEY_ALPHA} is {alpha_text}; the merge pins a whole-number alpha in 1..=65536"
        )));
    }
    let alpha = alpha_f as u32;
    let base_sha256 = get(KEY_BASE)?.to_owned();
    if !is_hex64(&base_sha256) {
        return Err(ckpt_err(format!("{KEY_BASE} is not 64 lowercase hex")));
    }
    let base_file = get(KEY_BASE_FILE)?.to_owned();
    // The arm's training base, then its quantizer record: before any factor is read.
    require_export_arm(&arm, &base_sha256, has_quant_record)
        .map_err(|e| ckpt_err(format!("{}: {e}", apath.display())))?;

    // Factors: <prefix><module>.lora_A.weight [r, in] and .lora_B.weight [out, r], F32, paired.
    let mut modules: BTreeMap<String, [Option<Factor>; 2]> = BTreeMap::new();
    for (name, info) in adapters.tensors() {
        if name == D17_KEY {
            return Err(ckpt_err(format!(
                "{}: holds {D17_KEY}; at this layout D17 lives in host.f32, so a second copy \
                 here is one too many",
                apath.display()
            )));
        }
        let (module, side) = match name.strip_prefix(TEXT_PREFIX).and_then(|m| {
            m.strip_suffix(".lora_A.weight")
                .map(|m| (m, 0))
                .or_else(|| m.strip_suffix(".lora_B.weight").map(|m| (m, 1)))
        }) {
            Some((m, s)) if !m.is_empty() => (m.to_owned(), s),
            _ => {
                return Err(ckpt_err(format!(
                    "{}: {name:?} is not a {TEXT_PREFIX}<module>.lora_A/lora_B.weight factor",
                    apath.display()
                )));
            }
        };
        if info.dtype != Dtype::F32 || info.shape.len() != 2 {
            return Err(ckpt_err(format!(
                "{name}: {} {:?}; a factor is a 2-D F32 tensor",
                info.dtype.as_str(),
                info.shape
            )));
        }
        let slot = &mut modules.entry(module).or_default()[side];
        *slot = Some((name.clone(), info.shape.clone()));
    }
    if modules.is_empty() {
        return Err(ckpt_err(format!("{}: no LoRA factors", apath.display())));
    }
    for (module, [a, b]) in &modules {
        let (Some((_, a)), Some((_, b))) = (a, b) else {
            return Err(ckpt_err(format!(
                "{module}: lora_A and lora_B do not pair up"
            )));
        };
        if a[0] != rank || b[1] != rank {
            return Err(ckpt_err(format!(
                "{module}: A {a:?} and B {b:?} are not rank {rank}, the metadata's {KEY_RANK}"
            )));
        }
    }

    // The host: d17.delta [17, H] exported (its value only), the span head dropped, nothing else.
    let mut d17: Option<(Vec<usize>, &[f32])> = None;
    let mut dropped = Vec::new();
    for (e, v) in state.host_entries.iter().zip(&state.host_values) {
        if e.name == D17_KEY {
            if e.shape.len() != 2 || e.shape[0] != D17_ROWS || e.shape[1] == 0 {
                return Err(ckpt_err(format!(
                    "{D17_KEY} has shape {:?}, not [17, hidden]",
                    e.shape
                )));
            }
            if d17.is_some() {
                return Err(ckpt_err(format!("{D17_KEY} appears twice in host_entries")));
            }
            if let Some(x) = v.iter().find(|x| !x.is_finite()) {
                return Err(ckpt_err(format!("{D17_KEY} holds a non-finite value {x}")));
            }
            d17 = Some((e.shape.clone(), v.as_slice()));
        } else if span_head_names::classify(&e.name).is_some() {
            dropped.push(e.name.clone());
        } else {
            return Err(ckpt_err(format!(
                "host entry {:?} is neither {D17_KEY} nor a span-head entry ({SPAN_HEAD_PREFIX}<name>, \
                 or bare one of {:?})",
                e.name,
                span_head_names::PARAMETER_NAMES
            )));
        }
    }
    span_head_names::span_head_set(dropped.iter().map(String::as_str))
        .map_err(|e| ckpt_err(format!("{}: host.f32: {e}", ckpt.display())))?;
    let Some((d17_shape, d17_values)) = d17 else {
        return Err(ckpt_err(format!(
            "{}: host.f32 holds no {D17_KEY}; a registration-1 run trains D17 beside its \
             adapters",
            ckpt.display()
        )));
    };
    let hidden = d17_shape[1];
    let d17_bytes: Vec<u8> = d17_values.iter().flat_map(|x| x.to_le_bytes()).collect();
    let d17_content_sha256 = sha256_hex(&d17_bytes);

    // The run's ft row, bound by row_id, and what it and the checkpoint both state.
    let (row, row_line_sha256) = read_ft_row(&req.ledger, &req.row_id)?;
    check_row_against_checkpoint(&row, state.seed, &base_sha256)?;

    // Write: staging directory, then a rename.
    let staging = PathBuf::from(format!("{}.partial", req.out.display()));
    if staging.exists() {
        return Err(refuse(
            RefusalKind::OutputExists,
            format!("{} exists (an interrupted export?)", staging.display()),
        ));
    }
    fs::create_dir_all(&staging).map_err(|e| Refusal::io(&staging, e))?;
    let identity = AdapterIdentity {
        base_sha256: base_sha256.clone(),
        arm: arm.id.clone(),
        rank,
        alpha,
    };
    let written = write_outputs(
        &staging, &adapters, &modules, &d17_shape, &d17_bytes, layout, &identity,
    );
    let (adapter_sha256, adapter_bytes) = match written {
        Ok(w) => w,
        Err(e) => {
            let _cleanup = fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    let provider_files: serde_json::Map<String, Value> = listed
        .iter()
        .map(|(k, v)| (k.clone(), Value::from(v.clone())))
        .collect();
    let manifest = json!({
        "format": EXPORT_FORMAT,
        "tool": "qd-export-checkpoint",
        "tool_version": env!("CARGO_PKG_VERSION"),
        "checkpoint": {
            "dir": ckpt.file_name().map(|n| n.to_string_lossy().into_owned()),
            "format": CHECKPOINT_FORMAT,
            "layout": layout.name(),
            "layout_written_by": layout.written_by(),
            "trainer_json_sha256": sha256_hex(&tbytes),
            "provider_files": provider_files,
            "host_sha256": trainer.get("host_sha256"),
            "optimizer_step": state.optimizer_step,
            "epoch": state.epoch,
            "seed": state.seed,
        },
        "adapter": {
            "file": EXPORT_ADAPTER_FILE,
            "sha256": adapter_sha256,
            "bytes": adapter_bytes,
            "factors": modules.len() * 2,
            "names": format!("{TEXT_PREFIX} stripped: <module>.lora_A.weight [r, in], <module>.lora_B.weight [out, r] (B fused), F32"),
        },
        "lora": {
            "rank": rank,
            "alpha": alpha,
            "source": "the checkpoint's adapters.safetensors metadata (ojas.adapter.lora_rank, ojas.adapter.lora_alpha), cross-checked against every factor's shape",
        },
        "base": {"safetensors_sha256": base_sha256, "file": base_file},
        "arm": {
            "id": arm.id,
            "train_base_role": arm.role.as_str(),
            "registration": registration.name,
            "registration_sha256": registration.sha256,
            "checked": "the checkpoint's ojas.adapter.base_sha256 is the arm's train_base.safetensors_sha256",
        },
        "d17": {
            "key": D17_KEY,
            "shape": d17_shape,
            "content_sha256": d17_content_sha256,
            "source": "host.f32: the value of the d17.delta host entry; its AdamW moments are not exported",
        },
        "dropped_host_entries": {"count": dropped.len(), "names": dropped},
        "train_row": {
            "ledger": req.ledger.display().to_string(),
            "row_id": req.row_id,
            "line_sha256": row_line_sha256,
            "checked": ["run_kind is ft", "recipe.optimizer_recipe is lora", "protocol.seed is the checkpoint's seed", "metrics.lora.base_safetensors_sha256 is the checkpoint's base sha256"],
            "not_stated_by_the_row": ["lora rank", "lora alpha"],
        },
    });
    let mut text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| refuse(RefusalKind::Io, e.to_string()))?
        .into_bytes();
    text.push(b'\n');
    let mpath = staging.join(EXPORT_MANIFEST_FILE);
    if let Err(e) = fs::write(&mpath, &text) {
        let _cleanup = fs::remove_dir_all(&staging);
        return Err(Refusal::io(&mpath, e));
    }
    fs::rename(&staging, &req.out).map_err(|e| Refusal::io(&req.out, e))?;
    Ok(CheckpointExportSummary {
        out: req.out.clone(),
        layout,
        adapter_sha256,
        manifest_sha256: sha256_hex(&text),
        rank,
        alpha,
        base_sha256,
        arm: arm.id,
        d17_content_sha256,
        hidden,
        factors: modules.len() * 2,
        dropped,
    })
}

fn identity_refusal(e: IdentityError) -> Refusal {
    ckpt_err(e.to_string())
}

type Modules = BTreeMap<String, [Option<(String, Vec<usize>)>; 2]>;

fn write_outputs(
    staging: &Path,
    adapters: &SafeTensorsFile,
    modules: &Modules,
    d17_shape: &[usize],
    d17_bytes: &[u8],
    layout: CheckpointLayout,
    identity: &AdapterIdentity,
) -> Result<(String, u64)> {
    let mut plan = Vec::new();
    let mut sources: BTreeMap<String, String> = BTreeMap::new();
    for (module, pair) in modules {
        for (side, entry) in ["lora_A", "lora_B"].iter().zip(pair) {
            let (src, shape) = entry
                .as_ref()
                .ok_or_else(|| ckpt_err("an unpaired factor"))?;
            let name = format!("{module}.{side}.weight");
            plan.push(PlannedTensor {
                name: name.clone(),
                dtype: Dtype::F32,
                shape: shape.clone(),
            });
            sources.insert(name, src.clone());
        }
    }
    plan.push(PlannedTensor {
        name: D17_KEY.to_owned(),
        dtype: Dtype::F32,
        shape: d17_shape.to_vec(),
    });
    let path = staging.join(EXPORT_ADAPTER_FILE);
    let mut meta: BTreeMap<String, String> = identity.to_metadata();
    meta.insert(META_LAYOUT.to_owned(), layout.name().to_owned());
    let mut w = Writer::create_with_metadata(&path, plan, &meta)?;
    for p in w.order() {
        w.begin(&p.name)?;
        if p.name == D17_KEY {
            w.write(d17_bytes)?;
        } else {
            let src = &sources[&p.name];
            let info = &adapters.tensors()[src];
            let mut buf =
                vec![0u8; usize::try_from(info.nbytes()).map_err(|e| ckpt_err(e.to_string()))?];
            adapters.read_tensor_range(info, 0, &mut buf)?;
            if let Some(x) = buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .find(|x| !x.is_finite())
            {
                return Err(ckpt_err(format!("{src} holds a non-finite value {x}")));
            }
            w.write(&buf)?;
        }
        w.end()?;
    }
    let written = w.finish()?;
    Ok((hex(sha256_file(&path)?), written.bytes))
}

/// The one ledger line whose `row_id` is `row_id`, and that line's sha256.
fn read_ft_row(ledger: &Path, row_id: &str) -> Result<(Value, String)> {
    let bytes = read_bounded(ledger, RefusalKind::Checkpoint, MAX_TRAIN_LEDGER_BYTES)?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| ckpt_err(format!("{}: not UTF-8: {e}", ledger.display())))?;
    let mut found = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).map_err(|e| {
            ckpt_err(format!(
                "{} line {}: not JSON: {e}",
                ledger.display(),
                n + 1
            ))
        })?;
        if v.get("row_id").and_then(Value::as_str) == Some(row_id) {
            found.push((v, sha256_hex(line.as_bytes())));
        }
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        n => Err(ckpt_err(format!(
            "{}: {n} rows have row_id {row_id:?}; the run is bound by exactly one",
            ledger.display()
        ))),
    }
}

/// What the row and the checkpoint both state must agree.
fn check_row_against_checkpoint(row: &Value, seed: u64, base_sha256: &str) -> Result<()> {
    let kind = row.get("run_kind").and_then(Value::as_str);
    if kind != Some("ft") {
        return Err(ckpt_err(format!(
            "the row's run_kind is {kind:?}, not \"ft\""
        )));
    }
    let label = row
        .pointer("/recipe/optimizer_recipe")
        .and_then(Value::as_str);
    if label != Some("lora") {
        return Err(ckpt_err(format!(
            "the row's recipe.optimizer_recipe is {label:?}, not \"lora\": not a LoRA run's row"
        )));
    }
    let row_seed = row.pointer("/protocol/seed").and_then(Value::as_u64);
    if row_seed != Some(seed) {
        return Err(ckpt_err(format!(
            "the row's protocol.seed is {row_seed:?}, the checkpoint's seed is {seed}"
        )));
    }
    let metric = row
        .get("metrics")
        .and_then(|m| m.get("lora.base_safetensors_sha256"));
    let row_base = metric.and_then(|m| m.get("value")).and_then(Value::as_str);
    if metric.and_then(|m| m.get("state")).and_then(Value::as_str) != Some("ran")
        || row_base != Some(base_sha256)
    {
        return Err(ckpt_err(format!(
            "the row's metrics.lora.base_safetensors_sha256 is {row_base:?}, the checkpoint's \
             base is {base_sha256}"
        )));
    }
    Ok(())
}

/// Where a merge's pins came from when they came from an export: the manifest and its sha256.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportManifestRef {
    pub path: PathBuf,
    pub sha256: String,
}

/// The pins an export manifest gives: it must hash to `r.sha256` and be [`EXPORT_FORMAT`].
pub fn read_export_pins(r: &ExportManifestRef) -> Result<ExportPins> {
    let err = |m: String| refuse(RefusalKind::Adapter, m);
    let bytes = read_bounded(&r.path, RefusalKind::Adapter, 1 << 20)?;
    let got = sha256_hex(&bytes);
    if got != r.sha256 {
        return Err(err(format!(
            "{}: sha256 is {got}, not the pinned {}",
            r.path.display(),
            r.sha256
        )));
    }
    let m: Value = serde_json::from_slice(&bytes)
        .map_err(|e| err(format!("{}: not JSON: {e}", r.path.display())))?;
    if m.get("format").and_then(Value::as_str) != Some(EXPORT_FORMAT) {
        return Err(err(format!("{}: not {EXPORT_FORMAT}", r.path.display())));
    }
    let hex_at = |p: &str| {
        m.pointer(p)
            .and_then(Value::as_str)
            .filter(|s| is_hex64(s))
            .map(str::to_owned)
            .ok_or_else(|| err(format!("{}: {p} is not 64 hex", r.path.display())))
    };
    let num_at = |p: &str| {
        m.pointer(p)
            .and_then(Value::as_u64)
            .ok_or_else(|| err(format!("{}: {p} is not a count", r.path.display())))
    };
    Ok(ExportPins {
        adapter_sha256: hex_at("/adapter/sha256")?,
        rank: usize::try_from(num_at("/lora/rank")?).map_err(|e| err(e.to_string()))?,
        alpha: u32::try_from(num_at("/lora/alpha")?).map_err(|e| err(e.to_string()))?,
        base_sha256: hex_at("/base/safetensors_sha256")?,
        d17_content_sha256: hex_at("/d17/content_sha256")?,
        arm: match m.pointer("/arm/id") {
            None => None,
            Some(v) => Some(
                v.as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| err(format!("{}: /arm/id is not a name", r.path.display())))?
                    .to_owned(),
            ),
        },
    })
}
