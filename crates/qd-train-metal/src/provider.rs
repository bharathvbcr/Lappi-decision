//! The Qwen3.5 step this crate trains with: ojas-model's [`TapeStepProvider`] on ojas-metal, a
//! Qwen3.5 text tower on ojas's Tape over canonical tessl's Metal kernels.
//!
//! ojas f678ba7 retired ojas-qwen35's whole-step shell (`Qwen35Step`, its bank and host AdamW),
//! which this file used to adapt to Lappi's own step contract. Since lane wA, qd-train's
//! `StepProvider` *is* ojas-core's (`qd_train::step` re-exports `ojas_train::lappi::step`), and
//! [`TapeStepProvider`] implements that contract itself, so nothing here translates a call: this
//! file only opens the provider.
//!
//! * [`open_lora`]: the base frozen (bf16 or f32 storage, [`Operands`]), the D6 adapters trained.
//!   The `A` matrices are drawn by Lappi's rule, not ojas's: [`qd_train::lora_init::recompute_lora_a`]
//!   reproduces `python/qd_train/lora.py::attach_lora` (one CPU mt19937 at the run seed,
//!   `kaiming_uniform_(a=sqrt(5))`, the canonical module order), so the torch reference arm and
//!   this provider start from the same adapters. `B` starts at zero. r = 16, alpha = 16, dropout 0
//!   ([`LORA_RANK`], [`LORA_ALPHA`]: `campaign/lora-2b-preregistered.json` `recipe.lora`).
//! * [`open_full`]: every tower parameter trained, which the Tape needs an f32 base for
//!   (`--operands exact_f32`); `bf16` is refused there, because the Tape has no bf16-operand mode
//!   over f32 masters (ojas-qwen35's `Numerics::Bf16Operands` was retired with `Qwen35Step`).
//!
//! **The device.** A device backend refuses to accumulate until [`TapeStepProvider::preflight`]
//! has passed, which plans the run's widest bucket against a calibration of measured step peaks
//! and runs one real step at that width under the budget. The calibration is the caller's
//! ([`Preflight`]): measured rows, never a number of this file's choosing.

use std::path::{Path, PathBuf};

use ojas_core::{Budget, DType, Tensor};
use ojas_io::CheckpointView;
use ojas_metal::MetalBackend;
use ojas_model::lora::{LoraConfig, LoraSite};
use ojas_model::preflight::{Calibration, Point};
use ojas_model::qwen35::adapters::{BaseIdentity, ShardDigest};
use ojas_model::qwen35::{
    DeviceHooks, LORA_KINDS, LoraInit, LoraTarget, OpenConfig, Qwen35Lora, TapeStepProvider,
    lora_targets,
};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_qwen35::Snapshot;
use qd_train::identity::TrainerCaps;
use qd_train::lora_init::recompute_lora_a;
use qd_train::step::StepError;

use crate::args::{Operands, Preflight};

/// The canonical tessl this crate builds against: the path qd-metal and qd-export name
/// (`../../../tessl` from their manifests), the tessl sibling checkout that also holds ojas-metal.
pub const TESSL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../tessl");
/// The ojas workspace the provider is built from.
pub use crate::pin::OJAS_DIR;

/// D6's rank (`lora.LORA_RANK`).
pub const LORA_RANK: usize = 16;
/// D6's alpha (`lora.LORA_ALPHA`); the scaling is alpha / r = 1.
pub const LORA_ALPHA: f32 = 16.0;
/// Host bytes for the adapters, their initial values and the D17 and span-head host entries.
pub const HOST_BUDGET_BYTES: u64 = 4 << 30;

/// The provider this crate trains with.
pub type MetalTape = TapeStepProvider<MetalBackend>;

/// What this trainer can train: it opens every base with no quantizer record ([`hashed_base`]) and
/// has no resident provider, so only a source-base arm trains here
/// (`qd_train::identity::require_trainable`). ojas be33cce has the parts for both (a
/// `QuantizerRecord` that states FakeQuantBf16 or ResidentPacked, and `load_hf_q8_pinned`); this
/// trainer does not use them yet.
pub const TRAINER_CAPS: TrainerCaps = TrainerCaps {
    quantizer_record: false,
    resident: false,
};

/// The base weights (one file, or an index and its shards) and their identity, hashed once on the host: the run checks the sha256
/// against its arm before any device opens, and the provider is opened with this identity rather
/// than hashing the file a second time (a multi-GB read).
///
/// The fields are private so the identity cannot be paired with another path. The file's stamp
/// (device, inode, length, modification time) is taken before and after the hash, which must
/// agree, and [`open_lora`] / [`open_full`] re-take it before anything is loaded
/// ([`HashedBase::recheck`]). What remains possible: a rewrite in place that keeps the inode,
/// the length and the modification time (one that sets the time back), and a change after the
/// recheck while ojas opens the file. Neither is an accident a stamp misses; both need a writer
/// that means it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashedBase {
    path: PathBuf,
    id: BaseIdentity,
    /// The file's sha256, or a sharded base's composite sha256 over its index and shards.
    sha256: String,
    /// The weights file's stamp, or the index's and then every shard's.
    stamps: Vec<(PathBuf, FileStamp)>,
}

/// What [`HashedBase::recheck`] compares: cheap to take, and changed by any ordinary write,
/// truncation, append or replacement of the file.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FileStamp {
    dev: u64,
    ino: u64,
    len: u64,
    modified: Option<std::time::SystemTime>,
}

impl FileStamp {
    fn of(path: &Path) -> Result<Self, StepError> {
        use std::os::unix::fs::MetadataExt;
        let m = std::fs::metadata(path)
            .map_err(|e| StepError::Io(format!("{}: {e}", path.display())))?;
        Ok(Self {
            dev: m.dev(),
            ino: m.ino(),
            len: m.len(),
            modified: m.modified().ok(),
        })
    }
}

impl HashedBase {
    /// The weights file that was hashed.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The sha256 an arm's training base is checked against: the file's, or for a sharded base
    /// the composite over the index and every shard ([`crate::shards::resolve_base_weights`]).
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// The identity the provider is pinned to.
    pub fn id(&self) -> &BaseIdentity {
        &self.id
    }

    /// Refuse when any weights file is no longer the one that was hashed (its stamp differs), so the identity checked against the arm is the file that is loaded.
    pub fn recheck(&self) -> Result<(), StepError> {
        for (path, stamp) in &self.stamps {
            let now = FileStamp::of(path)?;
            if now != *stamp {
                return Err(contract(format!(
                    "the base {} changed since it was hashed (sha256 {}): stamp {stamp:?} then, \
                     {now:?} now; re-run so the identity checked against the arm is the file loaded",
                    path.display(),
                    self.sha256,
                )));
            }
        }
        Ok(())
    }
}

/// `snapshot`'s base weights ([`base_weights_file`]) and their identity ([`base_identity`]).
/// Every file is stamped before it is hashed and again after, so one that changed while it was
/// being hashed is refused. For a sharded base the index is stamped before its shard names are
/// read, so an index rewritten in between is refused too.
pub fn hashed_base(snapshot: &Snapshot) -> Result<HashedBase, StepError> {
    let path = base_weights_file(snapshot)?;
    let index_stamp = FileStamp::of(&path)?;
    let mut stamps = Vec::new();
    for file in crate::shards::base_weight_files(&path)? {
        let stamp = if file == path {
            index_stamp.clone()
        } else {
            FileStamp::of(&file)?
        };
        stamps.push((file, stamp));
    }
    let resolved = crate::shards::resolve_base_weights(&path)?;
    let hashed = HashedBase {
        id: base_identity_from_resolved(&resolved),
        sha256: resolved.composite_sha256,
        path,
        stamps,
    };
    hashed.recheck()?;
    Ok(hashed)
}

/// What [`open_lora`] drew, for the ledger row.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraOpened {
    /// `(module, A values [r, in])` in the canonical draw order. The module is named as the
    /// torch reference arm names it ([`torch_text_module_name`]), so the row's
    /// `lora.a_init_digest` is comparable with the torch leg's.
    pub a: Vec<(String, Vec<f32>)>,
    /// The base file the provider loaded and its sha256.
    pub base_path: PathBuf,
    pub base_sha256: String,
    /// The number of adapted linears.
    pub targets: usize,
    /// `MetalBackend::has_tensorops` of the device the provider opened on. ojas-metal runs a
    /// linear on its bf16 TensorOps lane only when the device has TensorOps and both operands are
    /// bf16-exact (ojas-metal `Lane::of`); the Tape's activations are f32, so with or without
    /// TensorOps a LoRA run's GEMMs take the exact-f32 lane over the stored base. Recorded so a
    /// row says which device it was, never inferred.
    pub has_tensorops: bool,
}

/// The name the torch reference arm gives an adapted linear: `Qwen3_5TextModel`'s own
/// `named_modules()` name, `layers.<n>.<suffix>` (`tools/lora_reference_run.py` builds the text
/// tower as a `Qwen3_5TextModel`, `qd_train.backbone.load_text_tower`). ojas names the target by
/// its tensor in the snapshot, which carries the tower prefix (`model.language_model.`); the
/// LoRA-A digest hashes the names, so the two legs' digests agree only under one naming
/// (`GAP-LORA-A-DIGEST-NAMES-DIFFER-OJAS-VS-TORCH-2026-11-09`). The stripping is
/// [`qd_train::lora_init::digest_module_name`], which `lora_ft_row` re-verifies the digest
/// through; a module outside the prefix, or not under `layers.`, is refused rather than renamed.
pub fn torch_text_module_name(module: &str, tower_prefix: &str) -> Result<String, StepError> {
    let name = qd_train::lora_init::digest_module_name(module, tower_prefix)
        .map_err(|e| contract(e.to_string()))?;
    if !name.starts_with("layers.") {
        return Err(contract(format!(
            "{module}: not a decoder-layer module under the tower prefix {tower_prefix:?}"
        )));
    }
    Ok(name)
}

fn contract(m: impl Into<String>) -> StepError {
    StepError::Contract(m.into())
}

fn backend_err<E: std::fmt::Display>(what: &str) -> impl FnOnce(E) -> StepError + '_ {
    move |e| StepError::Backend(format!("{what}: {e}"))
}

/// The weights entry point of `snapshot` ([`crate::shards::base_entry_point`]): a single
/// `.safetensors` file, or a `model.safetensors.index.json` that names several shards.
pub fn base_weights_file(snapshot: &Snapshot) -> Result<PathBuf, StepError> {
    crate::shards::base_entry_point(&snapshot.weights_path)
}

/// The base's identity: for a single `.safetensors` file, its file name and SHA-256; for a
/// `model.safetensors.index.json` multi-shard checkpoint, the index file's SHA-256 together with
/// every shard's verified SHA-256 (hashed here, never taken from a cache's blob name).
pub fn base_identity(path: &Path) -> Result<BaseIdentity, StepError> {
    let resolved = crate::shards::resolve_base_weights(path)?;
    Ok(base_identity_from_resolved(&resolved))
}

fn base_identity_from_resolved(resolved: &crate::shards::ResolvedBaseWeights) -> BaseIdentity {
    if let Some(index_sha256) = &resolved.index_sha256 {
        let shards = resolved
            .shards
            .iter()
            .map(|s| ShardDigest {
                file_name: s.file_name.clone(),
                sha256: s.sha256.clone(),
            })
            .collect();
        BaseIdentity::sharded(
            resolved.file_name.clone(),
            index_sha256.clone(),
            shards,
            None,
        )
    } else {
        BaseIdentity::single(
            resolved.file_name.clone(),
            resolved.composite_sha256.clone(),
            None,
        )
    }
}

/// The base storage `operands` names: bf16 linears and table, or f32.
pub fn storage(operands: Operands) -> DType {
    match operands {
        Operands::ExactF32 => DType::F32,
        Operands::Bf16 => DType::Bf16,
    }
}

fn hooks() -> DeviceHooks<MetalBackend> {
    DeviceHooks {
        freeze: Some(Box::new(|m: &MetalBackend, t: &Tensor| m.freeze_checked(t))),
        rebind: Some(Box::new(|m: &MetalBackend, b: Budget| m.with_budget(b))),
    }
}

fn open_config(
    snapshot: &Snapshot,
    base_path: PathBuf,
    base_id: BaseIdentity,
    dtype: DType,
    widest: usize,
) -> OpenConfig {
    // `OpenConfig` is `#[non_exhaustive]` in ojas-model: built through its constructor.
    OpenConfig::new(
        snapshot.config.tape_spec(),
        snapshot.config.tower_prefix.clone(),
        base_path,
        base_id,
        widest,
    )
    .with_linears(dtype)
    .with_table(dtype)
    .with_chunk(DEFAULT_CE_CHUNK)
    // Checkpointing on: off does not fit the 2B at T = 9,638 (runbook section 1).
    .with_activations(ActivationCheckpoint::Blocks)
}

/// [`lora_adapters`]' answer: the adapters, and each module's drawn `A` values by name.
pub type DrawnAdapters = (Qwen35Lora<LoraSite<Tensor>>, Vec<(String, Vec<f32>)>);

/// The adapters of every D6 target: `A` by Lappi's rule at `seed`, `B` zero.
pub fn lora_adapters(
    spec: &ojas_model::qwen35::Qwen35Spec,
    targets: &[LoraTarget],
    seed: u64,
    budget: &Budget,
) -> Result<DrawnAdapters, StepError> {
    let modules: Vec<(String, usize)> = targets
        .iter()
        .map(|t| (t.module().to_owned(), t.in_features))
        .collect();
    let drawn = recompute_lora_a(seed, LORA_RANK, &modules)
        .map_err(|e| contract(format!("LoRA A: {e}")))?;
    let mut lora = Qwen35Lora::empty(spec);
    for target in targets {
        let module = target.module();
        let (_, a) = drawn
            .iter()
            .find(|(m, _)| m == module)
            .ok_or_else(|| contract(format!("{module}: no A was drawn")))?;
        let a = Tensor::from_f32(a, &[LORA_RANK, target.in_features], budget)
            .map_err(backend_err("A"))?;
        let b = target
            .out_parts
            .iter()
            .map(|&rows| {
                Tensor::from_f32(&vec![0.0; rows * LORA_RANK], &[rows, LORA_RANK], budget)
                    .map_err(backend_err("B"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let slot = lora
            .slot_mut(target.layer, target.kind)
            .ok_or_else(|| contract(format!("{module}: no adapter slot at this layer")))?;
        *slot = Some(LoraSite { a, b });
    }
    Ok((lora, drawn))
}

fn calibration(p: &Preflight) -> Result<Calibration, StepError> {
    let points: Vec<Point> = p
        .points
        .iter()
        .map(|&(tokens, peak_bytes)| Point { tokens, peak_bytes })
        .collect();
    Calibration::from_points(&p.label, p.resident_bytes, &points)
        .map_err(|e| contract(format!("the calibration: {e}")))
}

/// Pass the provider's pre-flight at the run's widest bucket (`widest`), with `buckets` the
/// shard set's bucket widths.
fn preflight(
    provider: &mut MetalTape,
    p: &Preflight,
    widest: usize,
    buckets: &[u64],
) -> Result<(), StepError> {
    provider
        .preflight(&calibration(p)?, widest, buckets, p.device_budget_bytes, 0)
        .map(|_| ())
}

/// A LoRA provider over `snapshot`'s weights `base` ([`hashed_base`]), its pre-flight passed for
/// sequences up to `widest` tokens.
pub fn open_lora(
    snapshot: &Snapshot,
    base: HashedBase,
    operands: Operands,
    seed: u64,
    widest: usize,
    buckets: &[u64],
    plan: &Preflight,
) -> Result<(MetalTape, LoraOpened), StepError> {
    base.recheck()?;
    let HashedBase {
        path: base_path,
        id: base_id,
        sha256: base_sha256,
        ..
    } = base;
    let cfg = open_config(
        snapshot,
        base_path.clone(),
        base_id,
        storage(operands),
        widest,
    );
    let host = Budget::new(HOST_BUDGET_BYTES);
    let targets = {
        let view = CheckpointView::open(&base_path).map_err(backend_err("the base"))?;
        lora_targets(&cfg.spec, &view, &cfg.prefix, &LORA_KINDS)
            .map_err(backend_err("the LoRA targets"))?
    };
    let (adapters, drawn) = lora_adapters(&cfg.spec, &targets, seed, &host)?;
    let a = drawn
        .into_iter()
        .map(|(module, values)| Ok((torch_text_module_name(&module, &cfg.prefix)?, values)))
        .collect::<Result<Vec<_>, StepError>>()?;
    let config = LoraConfig::new(LORA_RANK, LORA_ALPHA, 0.0)
        .map_err(|e| contract(format!("the LoRA config: {e}")))?;
    let backend = MetalBackend::new(Budget::new(plan.device_budget_bytes))
        .map_err(backend_err("MetalBackend::new"))?;
    let n_targets = targets.len();
    let has_tensorops = backend.has_tensorops();
    let mut provider = TapeStepProvider::open_lora(
        backend,
        hooks(),
        cfg,
        LoraInit {
            config,
            targets,
            adapters,
        },
    )?;
    preflight(&mut provider, plan, widest, buckets)?;
    Ok((
        provider,
        LoraOpened {
            a,
            base_path,
            base_sha256,
            targets: n_targets,
            has_tensorops,
        },
    ))
}

/// A full fine-tune provider over `snapshot`'s weights `base` ([`hashed_base`], an f32 base), its
/// pre-flight passed.
pub fn open_full(
    snapshot: &Snapshot,
    base: HashedBase,
    operands: Operands,
    widest: usize,
    buckets: &[u64],
    plan: &Preflight,
) -> Result<MetalTape, StepError> {
    base.recheck()?;
    if operands != Operands::ExactF32 {
        return Err(contract(format!(
            "--operands {}: a full fine-tune on the Tape updates the base in place and needs an f32 \
             base; the bf16-operand arm over f32 masters was ojas-qwen35's Qwen35Step, retired at \
             ojas f678ba7",
            operands.as_str()
        )));
    }
    let cfg = open_config(snapshot, base.path, base.id, DType::F32, widest);
    let backend = MetalBackend::new(Budget::new(plan.device_budget_bytes))
        .map_err(backend_err("MetalBackend::new"))?;
    let mut provider = TapeStepProvider::open_full(backend, hooks(), cfg)?;
    preflight(&mut provider, plan, widest, buckets)?;
    Ok(provider)
}
