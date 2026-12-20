//! Multi-shard safetensors checkpoint discovery and deterministic SHA-256 verification.
//!
//! Portable across operating systems: depends only on `ojas-io` (pure Rust) and `qd-train`,
//! so the full multi-shard verification and refusal test suite runs on any host without Metal.

use std::io::Read;
use std::path::{Path, PathBuf};

use ojas_io::CheckpointView;
use ojas_io::sha256::open_sha256_hex;
use qd_train::step::StepError;

/// Maximum size accepted for a `model.safetensors.index.json` file (64 MiB).
const MAX_INDEX_BYTES: u64 = 64 * 1024 * 1024;

/// A single verified shard in a multi-shard safetensors checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedShard {
    pub file_name: String,
    pub sha256: String,
}

/// Verified identity of a single-file or multi-shard safetensors base checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedBase {
    /// Path to the single `.safetensors` file or the `model.safetensors.index.json` file.
    pub path: PathBuf,
    /// File name of `path`.
    pub file_name: String,
    /// Lowercase hex SHA-256 of `path` (the weights file or the index file).
    pub sha256: String,
    /// Ordered per-shard SHA-256 digests (sorted by `file_name`), empty for single-file bases.
    pub shards: Vec<VerifiedShard>,
}

fn contract(msg: impl Into<String>) -> StepError {
    StepError::Contract(msg.into())
}

/// Open and deterministically SHA-256 verify a single-file `.safetensors` base or a multi-shard
/// `model.safetensors.index.json` base checkpoint.
///
/// For multi-shard checkpoints:
/// 1. Hashes the index JSON file itself via [`open_sha256_hex`].
/// 2. Parses and validates `weight_map` via [`CheckpointView::index_shard_names`] (rejecting
///    empty maps, empty names, and path traversal such as `..`, `/`, or `\`) and sorts the unique
///    shard file names deterministically.
/// 3. Opens the sharded archive via [`CheckpointView::open`] so every shard header and weight-map
///    entry is validated.
/// 4. Computes the SHA-256 digest of every shard file in sorted order via [`open_sha256_hex`].
pub fn resolve_and_verify_base(weights_path: &Path) -> Result<VerifiedBase, StepError> {
    let file_name = weights_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| contract(format!("{} has no UTF-8 file name", weights_path.display())))?
        .to_owned();

    let is_json = weights_path.extension().is_some_and(|e| e == "json");
    if !is_json {
        let (_, sha256) = open_sha256_hex(weights_path)
            .map_err(|e| StepError::Io(format!("{}: {e}", weights_path.display())))?;
        return Ok(VerifiedBase {
            path: weights_path.to_path_buf(),
            file_name,
            sha256,
            shards: Vec::new(),
        });
    }

    let dir = weights_path.parent().ok_or_else(|| {
        contract(format!(
            "{} has no parent directory",
            weights_path.display()
        ))
    })?;

    let (idx_file, index_sha256) = open_sha256_hex(weights_path)
        .map_err(|e| StepError::Io(format!("{}: {e}", weights_path.display())))?;
    let idx_len = idx_file
        .metadata()
        .map_err(|e| StepError::Io(format!("{}: {e}", weights_path.display())))?
        .len();
    if idx_len > MAX_INDEX_BYTES {
        return Err(contract(format!(
            "{}: index file is {idx_len} bytes, above the {MAX_INDEX_BYTES}-byte cap",
            weights_path.display()
        )));
    }
    let mut text = String::with_capacity(usize::try_from(idx_len).unwrap_or(0));
    idx_file
        .take(MAX_INDEX_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(|e| StepError::Io(format!("{}: {e}", weights_path.display())))?;
    if text.len() as u64 > MAX_INDEX_BYTES {
        return Err(contract(format!(
            "{}: index file exceeds the {MAX_INDEX_BYTES}-byte cap",
            weights_path.display()
        )));
    }

    let shard_names = CheckpointView::index_shard_names(&text)
        .map_err(|e| contract(format!("{}: {e}", weights_path.display())))?;

    // Validate every shard header and weight-map entry through CheckpointView before hashing.
    CheckpointView::open(weights_path)
        .map_err(|e| contract(format!("{}: {e}", weights_path.display())))?;

    let mut shards = Vec::with_capacity(shard_names.len());
    for shard_name in shard_names {
        let shard_path = dir.join(&shard_name);
        let (_, shard_sha256) = open_sha256_hex(&shard_path)
            .map_err(|e| StepError::Io(format!("{}: {e}", shard_path.display())))?;
        shards.push(VerifiedShard {
            file_name: shard_name,
            sha256: shard_sha256,
        });
    }

    Ok(VerifiedBase {
        path: weights_path.to_path_buf(),
        file_name,
        sha256: index_sha256,
        shards,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_io::{SafeTensorsWriter, StDtype, TensorSpec};

    fn tmp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "qd-train-metal-base-shards-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_f32_shard(path: &Path, tensors: &[(&str, &[u64], &[f32])]) {
        let specs: Vec<TensorSpec<'_>> = tensors
            .iter()
            .map(|(name, shape, _)| TensorSpec {
                name,
                dtype: StDtype::F32,
                shape,
            })
            .collect();
        let file = std::fs::File::create(path).unwrap();
        let mut w = SafeTensorsWriter::new(file, &specs, &[]).unwrap();
        for (name, _, data) in tensors {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for &v in *data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            w.write(name, &bytes).unwrap();
        }
        w.finish().unwrap();
    }

    #[test]
    fn single_file_base_verifies_sha256() {
        let dir = tmp_dir("single");
        let path = dir.join("model.safetensors");
        write_f32_shard(&path, &[("model.norm.weight", &[4], &[1.0, 2.0, 3.0, 4.0])]);

        let verified = resolve_and_verify_base(&path).unwrap();
        let (_, expected_sha) = open_sha256_hex(&path).unwrap();
        assert_eq!(verified.path, path);
        assert_eq!(verified.file_name, "model.safetensors");
        assert_eq!(verified.sha256, expected_sha);
        assert!(verified.shards.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_shard_index_opens_and_verifies_every_shard_sha256_deterministically() {
        let dir = tmp_dir("sharded");
        let s1 = "model-00001-of-00002.safetensors";
        let s2 = "model-00002-of-00002.safetensors";
        write_f32_shard(
            &dir.join(s1),
            &[("model.embed_tokens.weight", &[2, 2], &[1.0, 2.0, 3.0, 4.0])],
        );
        write_f32_shard(
            &dir.join(s2),
            &[("lm_head.weight", &[2, 2], &[5.0, 6.0, 7.0, 8.0])],
        );
        let index_path = dir.join("model.safetensors.index.json");
        // Intentionally list shard 2 before shard 1 in weight_map to verify deterministic sorting.
        let index_json = serde_json::json!({
            "metadata": {"total_size": 32},
            "weight_map": {
                "lm_head.weight": s2,
                "model.embed_tokens.weight": s1,
            }
        });
        std::fs::write(
            &index_path,
            serde_json::to_string_pretty(&index_json).unwrap(),
        )
        .unwrap();

        let v1 = resolve_and_verify_base(&index_path).unwrap();
        let v2 = resolve_and_verify_base(&index_path).unwrap();
        assert_eq!(v1, v2, "shard digest verification must be deterministic");

        let (_, expected_idx_sha) = open_sha256_hex(&index_path).unwrap();
        let (_, expected_s1_sha) = open_sha256_hex(&dir.join(s1)).unwrap();
        let (_, expected_s2_sha) = open_sha256_hex(&dir.join(s2)).unwrap();

        assert_eq!(v1.file_name, "model.safetensors.index.json");
        assert_eq!(v1.sha256, expected_idx_sha);
        assert_eq!(
            v1.shards,
            vec![
                VerifiedShard {
                    file_name: s1.to_owned(),
                    sha256: expected_s1_sha,
                },
                VerifiedShard {
                    file_name: s2.to_owned(),
                    sha256: expected_s2_sha.clone(),
                },
            ]
        );

        // Mutating shard 2 must change shard 2's verified digest.
        write_f32_shard(
            &dir.join(s2),
            &[("lm_head.weight", &[2, 2], &[5.0, 6.0, 7.0, 9.0])],
        );
        let v3 = resolve_and_verify_base(&index_path).unwrap();
        assert_eq!(v3.shards[0], v1.shards[0]);
        assert_ne!(v3.shards[1].sha256, expected_s2_sha);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_shard_is_refused() {
        let dir = tmp_dir("missing");
        let s1 = "model-00001-of-00002.safetensors";
        let s2 = "model-00002-of-00002.safetensors";
        write_f32_shard(&dir.join(s1), &[("a", &[2], &[1.0, 2.0])]);
        let index_path = dir.join("model.safetensors.index.json");
        let index_json = serde_json::json!({
            "weight_map": { "a": s1, "b": s2 }
        });
        std::fs::write(&index_path, index_json.to_string()).unwrap();

        let err = resolve_and_verify_base(&index_path).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(s2) || msg.contains("No such file") || msg.contains("not found"),
            "unexpected error for missing shard: {msg}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn path_traversal_in_index_is_refused() {
        let dir = tmp_dir("traversal");
        let index_path = dir.join("model.safetensors.index.json");
        let index_json = serde_json::json!({
            "weight_map": { "a": "../escape.safetensors" }
        });
        std::fs::write(&index_path, index_json.to_string()).unwrap();

        assert!(resolve_and_verify_base(&index_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
