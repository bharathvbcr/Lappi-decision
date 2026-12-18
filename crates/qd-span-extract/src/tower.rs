//! The tower on ojas: `forward_hidden` over ojas-metal, read at chosen positions.
//!
//! The weights are a Hugging Face text tower under a prefix (`tower.` in Lappi's averaged
//! file), loaded by ojas-model's `load_hf` with every linear and the tied table in F32,
//! widened exactly from the file's bf16: the dtype extract.py's torch run used (`dtype="fp32"`
//! over the same bf16 file). The forward is eager ([`Eval`]): nothing is recorded, and each
//! intermediate is released when it is dropped.
//!
//! A batch is right-padded with token 0 (`PAD_ID`); every layer is causal, so a real
//! position never reads a pad (ojas-model's `forward_hidden` contract, and the reason
//! extract.py's torch batches are right-padded). Rows are read out with one gather over the
//! final hidden state viewed as `[B * T, D]`, then `sync` and `download`, the fault points the
//! forward's docs name for a GPU tape.

use std::path::Path;

use ojas_core::{BackendCore, Budget, DType, Tensor};
use ojas_io::SafeTensors;
use ojas_metal::MetalBackend;
use ojas_model::qwen35::{Qwen35Params, Qwen35Spec, Qwen35Tables, forward_hidden, load_hf};
use ojas_model::{ActivationCheckpoint, Eval, Graph};
use ojas_qwen35::Qwen35TextConfig;

use crate::config::{ModelFamily, TowerConfig};

/// A loaded tower and the tables it reads, on one Metal device.
pub struct Tower {
    backend: MetalBackend,
    family: ModelFamily,
    spec: Qwen35Spec,
    params: Qwen35Params<Tensor>,
    tables: Qwen35Tables,
    widest: usize,
    host: Budget,
}

fn e<E: std::fmt::Debug>(what: &str) -> impl Fn(E) -> String + '_ {
    move |err| format!("{what}: {err:?}")
}

impl Tower {
    /// The tower of `weights` under `prefix`, shaped by the snapshot's `config.json`, with
    /// position tables `widest` long. `device_bytes` caps the Metal device's allocations and
    /// `host_bytes` the host tensors the load stages.
    ///
    /// Validates `config.json` through the fail-closed dual-family dense-only gate before
    /// allocating any Metal device memory.
    pub fn load(
        config: &Path,
        weights: &Path,
        prefix: &str,
        widest: usize,
        device_bytes: u64,
        host_bytes: u64,
    ) -> Result<Self, String> {
        let validated = TowerConfig::from_file(config)?;
        match validated.family() {
            ModelFamily::Qwen3_5Hybrid => {
                let spec = Qwen35TextConfig::from_file(config)
                    .map_err(e(&config.display().to_string()))?
                    .tape_spec();
                spec.validate().map_err(e("the config's spec"))?;
                if let Some(max) = spec.max_positions
                    && widest > max
                {
                    return Err(format!(
                        "tables {widest} wide pass max_position_embeddings {max}"
                    ));
                }
                let host = Budget::new(host_bytes);
                let backend = MetalBackend::new(Budget::new(device_bytes))
                    .map_err(e("MetalBackend::new"))?;
                let params = {
                    let file = SafeTensors::open(weights)
                        .map_err(e(&weights.display().to_string()))?;
                    let staged = load_hf(&spec, &file, prefix, DType::F32, DType::F32, &host)
                        .map_err(e("load_hf"))?;
                    staged
                        .try_map(&mut |t: &Tensor| backend.upload(t))
                        .map_err(e("upload"))?
                };
                let tables = Qwen35Tables::new(&spec, widest, &host)
                    .and_then(|t| t.upload(&backend))
                    .map_err(e("tables"))?;
                backend.sync().map_err(e("sync after load"))?;
                Ok(Self {
                    backend,
                    family: ModelFamily::Qwen3_5Hybrid,
                    spec,
                    params,
                    tables,
                    widest,
                    host,
                })
            }
            ModelFamily::Qwen3Dense => Err(format!(
                "{}: validated pure dense Qwen 3 layout (hidden={}, vocab={}, {} layers, \
                 tie_word_embeddings={}); ojas-model Metal forward currently only implements \
                 qwen3_5_hybrid layers",
                config.display(),
                validated.hidden(),
                validated.vocab(),
                validated.layout.layer_kinds.len(),
                validated.layout.tie_word_embeddings,
            )),
        }
    }

    pub fn family(&self) -> ModelFamily {
        self.family
    }

    pub fn hidden(&self) -> usize {
        self.spec.hidden
    }

    pub fn vocab(&self) -> usize {
        self.spec.vocab
    }

    /// The final-norm hidden rows of a right-padded batch: `tokens[b]` is example `b`'s real
    /// tokens, `width` the padded width, and `read[b]` the positions of example `b` to return,
    /// each below its length. Returns `[sum of read lengths, hidden]`, example by example in
    /// `read` order.
    pub fn rows(
        &self,
        tokens: &[Vec<u32>],
        width: usize,
        read: &[Vec<u32>],
    ) -> Result<Vec<f32>, String> {
        let b = tokens.len();
        if b == 0 || read.len() != b {
            return Err(format!("{b} examples and {} read lists", read.len()));
        }
        if width == 0 || width > self.widest {
            return Err(format!(
                "a batch {width} wide, the tables are {} wide",
                self.widest
            ));
        }
        let mut ids = vec![0u32; b * width];
        let mut flat: Vec<u32> = Vec::new();
        for (r, (toks, at)) in tokens.iter().zip(read).enumerate() {
            if toks.is_empty() || toks.len() > width {
                return Err(format!(
                    "example {r}: {} tokens in a batch {width} wide",
                    toks.len()
                ));
            }
            if let Some(id) = toks.iter().find(|&&id| {
                id as usize >= self.spec.vocab || self.spec.reserved_token_ids.contains(&id)
            }) {
                return Err(format!(
                    "example {r}: token {id} is outside the vocabulary or reserved"
                ));
            }
            ids[r * width..r * width + toks.len()].copy_from_slice(toks);
            for &p in at {
                if p as usize >= toks.len() {
                    return Err(format!(
                        "example {r}: position {p} of a {}-token row",
                        toks.len()
                    ));
                }
                let i = r * width + p as usize;
                flat.push(u32::try_from(i).map_err(|_| format!("flat index {i} overflows u32"))?);
            }
        }
        if flat.is_empty() {
            return Err("no position to read".into());
        }
        let d = self.spec.hidden;
        let ids = Tensor::from_u32(&ids, &[b, width], &self.host).map_err(e("ids"))?;
        let at = Tensor::from_u32(&flat, &[flat.len()], &self.host).map_err(e("positions"))?;
        let mut g = Eval::new(self.backend.clone());
        let h = forward_hidden(
            &mut g,
            &self.spec,
            &self.params,
            &ids,
            &self.tables,
            ActivationCheckpoint::Off,
        )
        .map_err(e("forward_hidden"))?;
        let table = g.reshape(&h, &[b * width, d]).map_err(e("reshape"))?;
        drop(h);
        let picked = g.embedding(&table, &at).map_err(e("gather"))?;
        drop(table);
        self.backend.sync().map_err(e("sync"))?;
        let host = self.backend.download(&picked).map_err(e("download"))?;
        let out = host.to_f32_vec().map_err(e("to_f32_vec"))?;
        if out.len() != flat.len() * d {
            return Err(format!(
                "{} values for {} rows of {d}",
                out.len(),
                flat.len()
            ));
        }
        if let Some(i) = out.iter().position(|x| !x.is_finite()) {
            return Err(format!("hidden value {i} is {}", out[i]));
        }
        Ok(out)
    }
}
