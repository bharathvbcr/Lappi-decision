//! Portable multi-shard safetensors resolution and SHA-256 base identity verification.
//!
//! Handles both single-file checkpoints (`model.safetensors`) and multi-shard checkpoints
//! (`model.safetensors.index.json` referencing N `.safetensors` shard files). Every shard
//! referenced by the index is hashed with SHA-256 and combined with the index digest into a
//! deterministic composite SHA-256 so any tampered, missing, or swapped shard is refused at load.

use std::io::Read;
use std::path::{Path, PathBuf};

use ojas_io::CheckpointView;
use ojas_io::sha256::{open_sha256_hex, sha256_hex};
use qd_train::step::StepError;

/// Cap on `model.safetensors.index.json` size (64 MiB), matching `ojas-model`.
const MAX_BASE_INDEX_BYTES: u64 = 64 * 1024 * 1024;

/// A single verified shard entry in a multi-shard checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardDigest {
    pub file_name: String,
    pub sha256: String,
}

/// Verified base checkpoint weights: either a single `.safetensors` file or a
/// `model.safetensors.index.json` manifest with per-shard SHA-256 digests and a
/// deterministic composite SHA-256.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedBaseWeights {
    /// Path passed to `CheckpointView::open` / `OpenConfig::base_path` (either the
    /// single `.safetensors` file or `model.safetensors.index.json`).
    pub base_path: PathBuf,
    /// File name of `base_path` (no directory components).
    pub file_name: String,
    /// For a sharded checkpoint, the SHA-256 of the `.index.json` file itself.
    /// `None` for a single-file checkpoint.
    pub index_sha256: Option<String>,
    /// Ordered per-shard SHA-256 digests (sorted strictly by `file_name`).
    /// Empty for a single-file checkpoint.
    pub shards: Vec<ShardDigest>,
    /// Single-file SHA-256 (for a single-file base) or deterministic composite SHA-256
    /// over the index file and every sorted shard digest (for a sharded base).
    pub composite_sha256: String,
}

impl ResolvedBaseWeights {
    pub fn is_sharded(&self) -> bool {
        !self.shards.is_empty()
    }
}

fn contract(msg: impl Into<String>) -> StepError {
    StepError::Contract(msg.into())
}

/// Compute the deterministic composite SHA-256 for a sharded base checkpoint from its
/// index file name, index SHA-256, and sorted `(file_name, sha256)` shard manifest.
pub fn composite_sharded_sha256(
    index_file_name: &str,
    index_sha256: &str,
    shards: &[ShardDigest],
) -> String {
    let mut payload = Vec::new();
    payload.extend_from_slice(b"qwen-sharded-v1\0");
    payload.extend_from_slice(index_file_name.as_bytes());
    payload.push(0);
    payload.extend_from_slice(index_sha256.as_bytes());
    payload.push(0);
    for shard in shards {
        payload.extend_from_slice(shard.file_name.as_bytes());
        payload.push(0);
        payload.extend_from_slice(shard.sha256.as_bytes());
        payload.push(0);
    }
    sha256_hex(&payload)
}

/// The weights entry point a run opens and is identified by. An index that names exactly one shard
/// is that shard: the published Qwen3.5-2B-Base snapshot is an index beside one file, and its arm
/// registers the file's sha256. A single file, or an index naming several shards, is returned as is.
pub fn base_entry_point(weights_path: &Path) -> Result<PathBuf, StepError> {
    let mut files = base_weight_files(weights_path)?;
    Ok(if files.len() == 2 {
        files.swap_remove(1)
    } else {
        weights_path.to_path_buf()
    })
}

/// The shard names an open index file lists, read bounded by [`MAX_BASE_INDEX_BYTES`].
fn read_shard_names(idx_file: std::fs::File, path: &Path) -> Result<Vec<String>, StepError> {
    let mut text = String::new();
    idx_file
        .take(MAX_BASE_INDEX_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(|e| StepError::Io(format!("{}: {e}", path.display())))?;
    if text.len() as u64 > MAX_BASE_INDEX_BYTES {
        return Err(contract(format!(
            "{}: index exceeds the {MAX_BASE_INDEX_BYTES}-byte cap",
            path.display()
        )));
    }
    CheckpointView::index_shard_names(&text)
        .map_err(|e| contract(format!("{}: {e}", path.display())))
}

/// Every file [`resolve_base_weights`] will hash for `weights_path`: the path itself, then for an
/// index each shard it names. For a caller that must look at the files before they are hashed.
pub fn base_weight_files(weights_path: &Path) -> Result<Vec<PathBuf>, StepError> {
    let mut files = vec![weights_path.to_path_buf()];
    let is_index = weights_path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".index.json"));
    if is_index {
        let idx_file = std::fs::File::open(weights_path)
            .map_err(|e| StepError::Io(format!("{}: {e}", weights_path.display())))?;
        for name in read_shard_names(idx_file, weights_path)? {
            files.push(weights_path.with_file_name(name));
        }
    }
    Ok(files)
}

/// Resolve and SHA-256-verify either a single `.safetensors` file or a multi-shard
/// `model.safetensors.index.json` checkpoint.
pub fn resolve_base_weights(weights_path: &Path) -> Result<ResolvedBaseWeights, StepError> {
    let file_name = weights_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| contract(format!("{} has no UTF-8 file name", weights_path.display())))?
        .to_owned();

    if file_name.ends_with(".index.json") {
        let dir = weights_path
            .parent()
            .ok_or_else(|| contract(format!("{} has no directory", weights_path.display())))?;
        let (idx_file, index_sha256) = open_sha256_hex(weights_path)
            .map_err(|e| StepError::Io(format!("{}: {e}", weights_path.display())))?;
        let idx_len = idx_file
            .metadata()
            .map_err(|e| StepError::Io(format!("{}: {e}", weights_path.display())))?
            .len();
        if idx_len > MAX_BASE_INDEX_BYTES {
            return Err(contract(format!(
                "{}: index is {idx_len} bytes, above the {MAX_BASE_INDEX_BYTES}-byte cap",
                weights_path.display()
            )));
        }
        let shard_names = read_shard_names(idx_file, weights_path)?;
        let mut shards = Vec::with_capacity(shard_names.len());
        for shard_name in shard_names {
            let shard_path = dir.join(&shard_name);
            let (_, shard_sha) = open_sha256_hex(&shard_path)
                .map_err(|e| StepError::Io(format!("{}: {e}", shard_path.display())))?;
            shards.push(ShardDigest {
                file_name: shard_name,
                sha256: shard_sha,
            });
        }

        let composite_sha256 = composite_sharded_sha256(&file_name, &index_sha256, &shards);
        Ok(ResolvedBaseWeights {
            base_path: weights_path.to_path_buf(),
            file_name,
            index_sha256: Some(index_sha256),
            shards,
            composite_sha256,
        })
    } else {
        let (_, sha256) = open_sha256_hex(weights_path)
            .map_err(|e| StepError::Io(format!("{}: {e}", weights_path.display())))?;
        Ok(ResolvedBaseWeights {
            base_path: weights_path.to_path_buf(),
            file_name,
            index_sha256: None,
            shards: Vec::new(),
            composite_sha256: sha256,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "qd-train-metal-shards-{}-{}-{id}",
            std::process::id(),
            tag
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// What a caller stamps before the hash is exactly what the hash reads: the path, and for an
    /// index every shard it names, in the resolved manifest's order.
    #[test]
    fn the_files_to_stamp_are_the_files_the_resolver_hashes() {
        let dir = tmp_dir("files");
        let single = dir.join("model.safetensors");
        fs::write(&single, b"one").unwrap();
        assert_eq!(base_weight_files(&single).unwrap(), vec![single.clone()]);

        let index = dir.join("model.safetensors.index.json");
        fs::write(dir.join("b.safetensors"), b"bb").unwrap();
        fs::write(dir.join("a.safetensors"), b"aa").unwrap();
        fs::write(
            &index,
            r#"{"weight_map":{"x":"b.safetensors","y":"a.safetensors","z":"b.safetensors"}}"#,
        )
        .unwrap();
        let resolved = resolve_base_weights(&index).unwrap();
        let mut hashed = vec![index.clone()];
        hashed.extend(resolved.shards.iter().map(|s| dir.join(&s.file_name)));
        assert_eq!(hashed.len(), 3);
        assert_eq!(base_weight_files(&index).unwrap(), hashed);
        assert_eq!(base_entry_point(&index).unwrap(), index);
        assert_eq!(base_entry_point(&single).unwrap(), single);
        fs::write(
            &index,
            r#"{"weight_map":{"x":"a.safetensors","y":"a.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(
            base_entry_point(&index).unwrap(),
            dir.join("a.safetensors"),
            "an index naming one shard is that shard, whose own sha256 the arm registers"
        );

        fs::remove_file(&index).unwrap();
        assert!(matches!(base_weight_files(&index), Err(StepError::Io(_))));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn resolves_single_file_safetensors_identically() {
        let dir = tmp_dir("single");
        let path = dir.join("model.safetensors");
        let bytes = b"synthetic-single-file-weights";
        fs::write(&path, bytes).unwrap();

        let resolved = resolve_base_weights(&path).unwrap();
        assert!(!resolved.is_sharded());
        assert_eq!(resolved.file_name, "model.safetensors");
        assert_eq!(resolved.index_sha256, None);
        assert!(resolved.shards.is_empty());
        assert_eq!(resolved.composite_sha256, sha256_hex(bytes));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_multi_shard_index_with_per_shard_and_composite_sha256() {
        let dir = tmp_dir("sharded");
        let shard1 = b"shard-one-bytes";
        let shard2 = b"shard-two-bytes";
        fs::write(dir.join("model-00001-of-00002.safetensors"), shard1).unwrap();
        fs::write(dir.join("model-00002-of-00002.safetensors"), shard2).unwrap();
        let index_json = serde_json::json!({
            "metadata": {"total_size": shard1.len() + shard2.len()},
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors"
            }
        })
        .to_string();
        let index_path = dir.join("model.safetensors.index.json");
        fs::write(&index_path, &index_json).unwrap();

        let resolved = resolve_base_weights(&index_path).unwrap();
        assert!(resolved.is_sharded());
        assert_eq!(resolved.file_name, "model.safetensors.index.json");
        assert_eq!(
            resolved.index_sha256.as_deref(),
            Some(sha256_hex(index_json.as_bytes()).as_str())
        );
        assert_eq!(
            resolved.shards,
            vec![
                ShardDigest {
                    file_name: "model-00001-of-00002.safetensors".into(),
                    sha256: sha256_hex(shard1),
                },
                ShardDigest {
                    file_name: "model-00002-of-00002.safetensors".into(),
                    sha256: sha256_hex(shard2),
                },
            ]
        );

        // Tampering a single shard byte must change both the shard digest and composite hash.
        fs::write(
            dir.join("model-00002-of-00002.safetensors"),
            b"shard-two-TAMPERED",
        )
        .unwrap();
        let tampered = resolve_base_weights(&index_path).unwrap();
        assert_ne!(tampered.shards[1].sha256, resolved.shards[1].sha256);
        assert_ne!(tampered.composite_sha256, resolved.composite_sha256);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_missing_shard_or_path_traversal_in_index() {
        let dir = tmp_dir("bad-index");

        // Missing shard
        let missing_idx = dir.join("missing.safetensors.index.json");
        fs::write(
            &missing_idx,
            r#"{"weight_map": {"model.embed_tokens.weight": "model-00001-of-00002.safetensors"}}"#,
        )
        .unwrap();
        assert!(resolve_base_weights(&missing_idx).is_err());

        // Path traversal
        let traversal_idx = dir.join("traversal.safetensors.index.json");
        fs::write(
            &traversal_idx,
            r#"{"weight_map": {"model.embed_tokens.weight": "../escape.safetensors"}}"#,
        )
        .unwrap();
        assert!(resolve_base_weights(&traversal_idx).is_err());

        // Empty weight_map
        let empty_idx = dir.join("empty.safetensors.index.json");
        fs::write(&empty_idx, r#"{"weight_map": {}}"#).unwrap();
        assert!(resolve_base_weights(&empty_idx).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
