//! The head file (`amendment_2026_11_14_j4_head_trainer.head_file`): one safetensors file per
//! fit, metadata naming what it is, mode 0444. The head sha256 is the sha256 of its bytes.

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use qd_export::safetensors::{Dtype, PlannedTensor, Writer};

use super::data::Standardizer;
use super::mlp::Params;

/// A head's trained tensors.
pub enum HeadTensors<'a> {
    Linear {
        w: &'a [f64],
        b: &'a [f64],
        k: usize,
    },
    Mlp(&'a Params<f32>),
}

fn f64_bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Write the head to `path` (which must not exist) and make it read-only. Returns the sha256 of
/// the file's bytes, hex.
pub fn write(
    path: &Path,
    tensors: &HeadTensors<'_>,
    standardizer: &Standardizer,
    metadata: &BTreeMap<String, String>,
) -> Result<String, String> {
    let d = standardizer.mean.len();
    let mut data: Vec<(PlannedTensor, Vec<u8>)> = vec![
        (
            PlannedTensor {
                name: "mean".into(),
                dtype: Dtype::F64,
                shape: vec![d],
            },
            f64_bytes(&standardizer.mean),
        ),
        (
            PlannedTensor {
                name: "std".into(),
                dtype: Dtype::F64,
                shape: vec![d],
            },
            f64_bytes(&standardizer.std),
        ),
    ];
    match tensors {
        HeadTensors::Linear { w, b, k } => {
            if w.len() != k * d || b.len() != *k {
                return Err(format!("a linear head of {k} outputs needs W {k} x {d}"));
            }
            data.push((
                PlannedTensor {
                    name: "W".into(),
                    dtype: Dtype::F64,
                    shape: vec![*k, d],
                },
                f64_bytes(w),
            ));
            data.push((
                PlannedTensor {
                    name: "b".into(),
                    dtype: Dtype::F64,
                    shape: vec![*k],
                },
                f64_bytes(b),
            ));
        }
        HeadTensors::Mlp(p) => {
            if p.d != d {
                return Err(format!("an MLP of width {} for features of width {d}", p.d));
            }
            for (name, t, shape) in [
                ("w1", &p.w1, vec![p.h, p.d]),
                ("b1", &p.b1, vec![p.h]),
                ("w2", &p.w2, vec![p.k, p.h]),
                ("b2", &p.b2, vec![p.k]),
            ] {
                data.push((
                    PlannedTensor {
                        name: name.into(),
                        dtype: Dtype::F32,
                        shape,
                    },
                    f32_bytes(t),
                ));
            }
        }
    }
    let plan: Vec<PlannedTensor> = data.iter().map(|(t, _)| t.clone()).collect();
    let mut w = Writer::create_with_metadata(path, plan, metadata).map_err(|e| e.to_string())?;
    for t in w.order() {
        let bytes = &data
            .iter()
            .find(|(p, _)| p.name == t.name)
            .ok_or("a planned tensor has no data")?
            .1;
        w.begin(&t.name).map_err(|e| e.to_string())?;
        w.write(bytes).map_err(|e| e.to_string())?;
        w.end().map_err(|e| e.to_string())?;
    }
    let written = w.finish().map_err(|e| e.to_string())?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o444))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(written.sha256.iter().map(|b| format!("{b:02x}")).collect())
}
