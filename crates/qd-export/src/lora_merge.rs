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
//! Refusals (nothing is left behind): the output exists; the adapter is not the pinned file; a
//! key is not a LoRA factor; a module is outside [`LORA_TARGET_SUFFIXES`]; a factor is unpaired,
//! not F32, not 2-D or not finite; ranks disagree; the adapter names a module the base lacks or
//! leaves a base target unmerged; a factor's shape does not fit its base weight; the base is split
//! over more than one shard or its index disagrees with its shard; a merged value is not finite in
//! the output dtype.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::bf16::{bf16_bits_to_f32, f32_to_bf16_rne};
use crate::export::{read_small, refuse};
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
/// The largest rank admitted; the trainer's is 16.
pub const MAX_RANK: usize = 256;
/// The largest side file copied (tokenizer.json is about 11 MiB).
const MAX_SIDE_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// One merge.
#[derive(Debug, Clone)]
pub struct MergeRequest {
    /// A Hugging Face snapshot directory: `config.json`, the tokenizer, and the weights in one
    /// shard (with or without `model.safetensors.index.json`).
    pub base_snapshot: PathBuf,
    /// The adapter-only safetensors file.
    pub adapter: PathBuf,
    /// The adapter's sha256, 64 hex; the file is refused unless it hashes to this.
    pub adapter_sha256: String,
    /// LoRA alpha (the scaling is alpha / r). Not in the adapter file, so it is passed and
    /// recorded.
    pub alpha: u32,
    /// The snapshot directory to create. It must not exist.
    pub out: PathBuf,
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
    if pin.len() != 64
        || !pin
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    {
        return Err(adapter_err(format!(
            "the adapter pin {pin:?} is not 64 hex (lower case)"
        )));
    }
    let adapter_sha256 = hex(sha256_file(&req.adapter)?);
    if adapter_sha256 != pin {
        return Err(adapter_err(format!(
            "{}: sha256 is {adapter_sha256}, not the pinned {pin}",
            req.adapter.display()
        )));
    }

    let (shard, index_names) = locate_base(&req.base_snapshot)?;
    let base = SafeTensorsFile::open(&shard)?;
    if let Some(names) = index_names {
        check_index(&names, &base)?;
    }
    let adapter = SafeTensorsFile::open(&req.adapter)?;
    let (rank, targets) = plan(&base, &adapter)?;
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
        rank,
        scaling,
        &targets,
        &adapter_sha256,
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
fn plan(base: &SafeTensorsFile, adapter: &SafeTensorsFile) -> Result<(usize, Vec<Target>)> {
    // module -> (A, B)
    let mut pairs: BTreeMap<String, FactorPair> = BTreeMap::new();
    for (name, info) in adapter.tensors() {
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
    Ok((r, targets))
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
    rank: usize,
    scaling: f64,
    targets: &[Target],
    adapter_sha256: &str,
) -> Result<MergeSummary> {
    let base_sha256 = hex(base.sha256()?);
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
    let metadata: BTreeMap<String, String> = [
        ("lora_merge_adapter_sha256", adapter_sha256.to_string()),
        ("lora_merge_alpha", req.alpha.to_string()),
        ("lora_merge_base_sha256", base_sha256.clone()),
        ("lora_merge_format", MANIFEST_FORMAT.to_string()),
        ("lora_merge_rank", rank.to_string()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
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
        files.push((name, hex(b)));
    }

    let manifest = json!({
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
        "merged": merged.iter().map(|m| json!({
            "name": m.name, "delta_l2": m.delta_l2, "delta_rel_l2_error": m.delta_rel_l2_error,
        })).collect::<Vec<_>>(),
        "copied_tensors": copied,
        "output": {"model": MODEL_FILE, "model_sha256": model_sha256, "bytes": written.bytes},
        "files": files.iter().map(|(n, s)| (n.clone(), Value::from(s.clone()))).collect::<serde_json::Map<_, _>>(),
    });
    let mpath = staging.join(MANIFEST_FILE);
    let text = serde_json::to_string_pretty(&manifest)
        .map_err(|e| refuse(RefusalKind::Io, e.to_string()))?;
    let mut f = io(
        &mpath,
        File::options().write(true).create_new(true).open(&mpath),
    )?;
    io(&mpath, f.write_all(text.as_bytes()))?;
    io(&mpath, f.write_all(b"\n"))?;
    io(&mpath, f.sync_all())?;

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
    })
}
