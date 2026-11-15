//! A head file read back and applied in its trained form (`amendment_2026_11_15_j4_step_11.
//! read_once.scorer`): the file's own mean and std, then f64 linear logits through
//! `linear::logits` or the f32 MLP through `mlp::forward`, the functions the trainer's val
//! evaluation ran (Fable's Q5 ruling: no second implementation). No folded head.

use std::path::Path;

use qd_train::posting_head::data::Standardizer;
use qd_train::posting_head::linear;
use qd_train::posting_head::mlp::{self, Params};
use serde_json::Value;

/// Head files are small (an MLP of width 256 over 2,048 features is about 2 MiB).
const MAX_HEAD_BYTES: u64 = 64 << 20;
const MAX_HEADER_BYTES: u64 = 1 << 20;

pub enum Weights {
    Linear { w: Vec<f64>, b: Vec<f64> },
    Mlp(Params<f32>),
}

/// One seed head as trained.
pub struct Head {
    pub st: Standardizer,
    pub weights: Weights,
    /// Fixture option index of each output, ascending (the file's `options` metadata).
    pub options: Vec<usize>,
    pub d: usize,
}

struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn parse(path: &Path, body: &[u8]) -> Result<(Value, Vec<(String, Tensor)>), String> {
    let at = |m: &str| format!("{}: {m}", path.display());
    if body.len() < 8 {
        return Err(at("too short for a safetensors header"));
    }
    let n = u64::from_le_bytes(body[..8].try_into().map_err(|_| at("header length"))?);
    if n == 0 || n > MAX_HEADER_BYTES || 8 + n > body.len() as u64 {
        return Err(at("a header length outside the file"));
    }
    let start = 8 + n as usize;
    let header: Value =
        serde_json::from_slice(&body[8..start]).map_err(|_| at("the header is not JSON"))?;
    let obj = header
        .as_object()
        .ok_or_else(|| at("the header is not an object"))?;
    let mut meta = Value::Null;
    let mut out = Vec::new();
    for (name, v) in obj {
        if name == "__metadata__" {
            meta = v.clone();
            continue;
        }
        let dtype = v["dtype"]
            .as_str()
            .ok_or_else(|| at("a tensor has no dtype"))?;
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .ok_or_else(|| at("a tensor has no shape"))?
            .iter()
            .map(|s| s.as_u64().map(|x| x as usize))
            .collect::<Option<_>>()
            .ok_or_else(|| at("a shape that is not integers"))?;
        let off = v["data_offsets"]
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| at("a tensor has no data_offsets"))?;
        let (Some(a), Some(b)) = (off[0].as_u64(), off[1].as_u64()) else {
            return Err(at("data_offsets are not integers"));
        };
        let (a, b) = (start + a as usize, start + b as usize);
        if a > b || b > body.len() {
            return Err(at("a tensor's bytes run past the file"));
        }
        out.push((
            name.clone(),
            Tensor {
                dtype: dtype.to_owned(),
                shape,
                bytes: body[a..b].to_vec(),
            },
        ));
    }
    Ok((meta, out))
}

fn take<'t>(ts: &'t [(String, Tensor)], name: &str, path: &Path) -> Result<&'t Tensor, String> {
    ts.iter()
        .find(|(n, _)| n == name)
        .map(|(_, t)| t)
        .ok_or_else(|| format!("{}: no tensor {name}", path.display()))
}

fn f64s(t: &Tensor, want: &[usize], name: &str) -> Result<Vec<f64>, String> {
    if t.dtype != "F64" || t.shape != want {
        return Err(format!(
            "{name} is {} {:?}, not F64 {want:?}",
            t.dtype, t.shape
        ));
    }
    Ok(t.bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect())
}

fn f32s(t: &Tensor, want: &[usize], name: &str) -> Result<Vec<f32>, String> {
    if t.dtype != "F32" || t.shape != want {
        return Err(format!(
            "{name} is {} {:?}, not F32 {want:?}",
            t.dtype, t.shape
        ));
    }
    Ok(t.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

impl Head {
    /// Read `path` (refused over [`MAX_HEAD_BYTES`]). The metadata's `options` must be a
    /// strictly ascending list of fixture option indices below `n_options`, one per output.
    pub fn read(path: &Path, n_options: usize) -> Result<(Head, String), String> {
        let len = std::fs::metadata(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        if len > MAX_HEAD_BYTES {
            return Err(format!("{}: {len} bytes is over the bound", path.display()));
        }
        let body = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let sha = qd_prep::sha256::sha256_hex(&body);
        let (meta, ts) = parse(path, &body)?;
        let options: Vec<usize> = meta["options"]
            .as_str()
            .and_then(|s| serde_json::from_str::<Vec<usize>>(s).ok())
            .ok_or_else(|| format!("{}: no options metadata", path.display()))?;
        if options.is_empty()
            || options.windows(2).any(|w| w[0] >= w[1])
            || options.iter().any(|&o| o >= n_options)
        {
            return Err(format!(
                "{}: the options metadata is not ascending fixture indices",
                path.display()
            ));
        }
        let k = options.len();
        let mean_t = take(&ts, "mean", path)?;
        let [d] = mean_t.shape.as_slice() else {
            return Err(format!("{}: mean is not a vector", path.display()));
        };
        let d = *d;
        let mean = f64s(mean_t, &[d], "mean")?;
        let std = f64s(take(&ts, "std", path)?, &[d], "std")?;
        let weights = if ts.iter().any(|(n, _)| n == "W") {
            Weights::Linear {
                w: f64s(take(&ts, "W", path)?, &[k, d], "W")?,
                b: f64s(take(&ts, "b", path)?, &[k], "b")?,
            }
        } else {
            let w1t = take(&ts, "w1", path)?;
            let [h, _] = w1t.shape.as_slice() else {
                return Err(format!("{}: w1 is not a matrix", path.display()));
            };
            let h = *h;
            Weights::Mlp(Params {
                d,
                h,
                k,
                w1: f32s(w1t, &[h, d], "w1")?,
                b1: f32s(take(&ts, "b1", path)?, &[h], "b1")?,
                w2: f32s(take(&ts, "w2", path)?, &[k, h], "w2")?,
                b2: f32s(take(&ts, "b2", path)?, &[k], "b2")?,
            })
        };
        Ok((
            Head {
                st: Standardizer { mean, std },
                weights,
                options,
                d,
            },
            sha,
        ))
    }

    /// Logits over the head's outputs for cached rows `x` (`n x d` f32): standardised in f64,
    /// then the trainer's own forward (f64 linear; f32 MLP widened to f64 after).
    pub fn logits(&self, x: &[f32]) -> Result<Vec<Vec<f64>>, String> {
        let x64 = self.st.apply(x)?;
        Ok(match &self.weights {
            Weights::Linear { w, b } => linear::logits(&x64, self.d, w, b),
            Weights::Mlp(p) => {
                let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
                x32.chunks_exact(self.d)
                    .map(|r| mlp::forward(p, r).iter().map(|&v| f64::from(v)).collect())
                    .collect()
            }
        })
    }
}
