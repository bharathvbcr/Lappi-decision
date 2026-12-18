//! The base's `dtype_map_sha256`, the pre-registration's formula (`python/qd_train/lora.py`
//! `stored_dtypes`): over every text-tower tensor of the snapshot's safetensors header (names
//! under [`TEXT_PREFIX`], the prefix removed), `sha256("\n".join(f"{name}\t{dtype}" for name in
//! sorted(names)))`, the dtype as the header spells it (`F32`, `BF16`). Only the header is read.
//!
//! Portable: it reads a header and hashes text, so it is tested on any host. Moved here unchanged
//! from `qd-train-metal` (Lappi v2 lane G, 2026-12-04), which re-exports it, so every device's
//! LoRA row hashes the base by one rule.

use std::path::Path;

use ojas_io::sha256::sha256_hex;
use qd_export::safetensors::SafeTensorsFile;

/// `qd_train.memory.TEXT_PREFIX`: the text tower's tensors in a Qwen3.5 snapshot.
pub const TEXT_PREFIX: &str = "model.language_model.";

/// The digest of the `(name, dtype)` lines; refused when the file holds no text tensor.
pub fn dtype_map_sha256(path: &Path) -> Result<String, String> {
    let file = SafeTensorsFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    // `tensors()` is a BTreeMap, so the stripped names come out in byte order, which is Python's
    // `sorted` order for these ASCII names.
    let lines: Vec<String> = file
        .tensors()
        .iter()
        .filter_map(|(name, info)| {
            name.strip_prefix(TEXT_PREFIX)
                .map(|n| format!("{n}\t{}", info.dtype.as_str()))
        })
        .collect();
    if lines.is_empty() {
        return Err(format!(
            "{}: no tensor under {TEXT_PREFIX:?}, so no text-tower dtype map",
            path.display()
        ));
    }
    Ok(sha256_hex(lines.join("\n").as_bytes()))
}
