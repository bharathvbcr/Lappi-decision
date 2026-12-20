//! Sibling-free shard hash derivation and payload verification.
//!
//! Mirrors `python/qd_train/artifacts.py::ShardHeader.shard_hash` and
//! `crates/qd-train/src/shards.rs::ShardHeader::shard_hash` without depending on
//! `qd-train` or any sibling `ojas` crate, so `qd-preflight` builds standalone on
//! standard CI runners.
//!
//! Unlike a recorded-string check, [`verify_shard_dir`] recomputes `shard_hash` from
//! the fields of `header.json` AND re-hashes the shard payload file `sequence_index.json`
//! (when `sequence_index_hash` is pinned in `header.json`), so modifying a byte in
//! `sequence_index.json` or tampering with `header.json` while keeping the recorded
//! `shard_hash` string unchanged is refused immediately.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

/// Canonical shard format tag (`qd_train.artifacts.SHARD_FORMAT`).
pub const SHARD_FORMAT: &str = "qd-shard-v1";
/// Canonical sequence index payload filename (`qd_train.shards.SEQUENCE_INDEX_NAME`).
pub const SEQUENCE_INDEX_NAME: &str = "sequence_index.json";

/// Failure mode when recomputing a shard directory's `shard_hash`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardHashError {
    /// `header.json` is missing required fields or has wrong types.
    MalformedHeader(String),
    /// A shard payload file is missing or its recomputed digest disagrees with `header.json`.
    PayloadMismatch(String),
    /// `header.json`'s recorded `shard_hash` disagrees with the recomputed digest.
    HeaderHashMismatch {
        recorded: String,
        recomputed: String,
    },
}

impl std::fmt::Display for ShardHashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MalformedHeader(msg) => write!(f, "malformed shard header: {msg}"),
            Self::PayloadMismatch(msg) => write!(f, "shard payload mismatch: {msg}"),
            Self::HeaderHashMismatch {
                recorded,
                recomputed,
            } => write!(
                f,
                "header.json records shard_hash {recorded}, but recomputing from header fields \
                 and payload files yields {recomputed}"
            ),
        }
    }
}

impl std::error::Error for ShardHashError {}

/// Lowercase hex encoding of a SHA-256 digest.
fn hex_digest(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// SHA-256 over `\x00`-terminated byte slices, matching `qd_train.artifacts._sha256_hex`.
pub fn sha256_parts(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
        hasher.update(b"\x00");
    }
    hex_digest(&hasher.finalize())
}

/// Streaming SHA-256 of a regular file on disk.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_digest(&hasher.finalize()))
}

/// Serialize a JSON value identically to Python's `json.dumps(v, sort_keys=True)`
/// (default separators `", "` and `": "`, `ensure_ascii=True`).
pub fn py_json_dumps_sorted(v: &Value) -> String {
    let mut out = String::new();
    write_py_json(v, &mut out);
    out
}

fn write_py_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if c.is_ascii() => out.push(c),
            c => {
                let mut utf16 = [0u16; 2];
                for unit in c.encode_utf16(&mut utf16) {
                    use std::fmt::Write as _;
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

fn write_py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_py_json_str(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            out.push('{');
            for (i, (k, val)) in sorted.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json_str(k, out);
                out.push_str(": ");
                write_py_json(val, out);
            }
            out.push('}');
        }
    }
}

fn req_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<&'a str, ShardHashError> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ShardHashError::MalformedHeader(format!("{key} is missing or not a string")))
}

fn req_u64(obj: &Map<String, Value>, key: &str) -> Result<u64, ShardHashError> {
    obj.get(key).and_then(Value::as_u64).ok_or_else(|| {
        ShardHashError::MalformedHeader(format!("{key} is missing or not an integer"))
    })
}

/// Recompute `ShardHeader.shard_hash()` from `header` JSON and verify payload files in `shard_dir`.
///
/// If `header.json` pins `sequence_index_hash`, reads `shard_dir/sequence_index.json`,
/// recomputes its SHA-256, refuses any mismatch or missing file, and feeds the recomputed
/// digest into `shard_hash`. Also verifies that any recorded `header["shard_hash"]` matches
/// the recomputed digest.
pub fn verify_shard_dir(header: &Value, shard_dir: &Path) -> Result<String, ShardHashError> {
    let Some(obj) = header.as_object() else {
        return Err(ShardHashError::MalformedHeader(
            "header.json is not a JSON object".to_owned(),
        ));
    };
    let format = obj
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or(SHARD_FORMAT);
    if format != SHARD_FORMAT {
        return Err(ShardHashError::MalformedHeader(format!(
            "unsupported shard format {format:?}, expected {SHARD_FORMAT:?}"
        )));
    }

    let split = req_str(obj, "split")?;
    let data_snapshot_hash = req_str(obj, "data_snapshot_hash")?;
    let tokenizer_hash = req_str(obj, "tokenizer_hash")?;
    let remap_hash = req_str(obj, "remap_hash")?;
    let vocab_size = req_u64(obj, "vocab_size")?;
    let n_sequences = req_u64(obj, "n_sequences")?;
    let total_tokens = req_u64(obj, "total_tokens")?;
    let max_seq_len = req_u64(obj, "max_seq_len")?;
    let buckets_val = obj
        .get("buckets")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ShardHashError::MalformedHeader("buckets is missing or not an array".to_owned())
        })?;
    let mut buckets = Vec::with_capacity(buckets_val.len());
    for b in buckets_val {
        buckets.push(b.as_u64().ok_or_else(|| {
            ShardHashError::MalformedHeader("buckets entries must be non-negative integers".into())
        })?);
    }

    let dims = json!({
        "vocab_size": vocab_size,
        "n_sequences": n_sequences,
        "total_tokens": total_tokens,
        "max_seq_len": max_seq_len,
        "buckets": buckets,
    });
    let dims_text = py_json_dumps_sorted(&dims);

    let mut parts: Vec<Vec<u8>> = vec![
        SHARD_FORMAT.as_bytes().to_vec(),
        split.as_bytes().to_vec(),
        data_snapshot_hash.as_bytes().to_vec(),
        tokenizer_hash.as_bytes().to_vec(),
        remap_hash.as_bytes().to_vec(),
        dims_text.into_bytes(),
    ];

    if let Some(fp) = obj.get("code_fingerprint").and_then(Value::as_object)
        && !fp.is_empty()
    {
        parts.push(py_json_dumps_sorted(&Value::Object(fp.clone())).into_bytes());
    }
    if let Some(rev) = obj.get("corpus_rev").and_then(Value::as_str)
        && !rev.is_empty()
    {
        parts.push(rev.as_bytes().to_vec());
    }

    // Recompute sequence_index.json digest from the payload file on disk whenever pinned.
    if let Some(pinned_seq_idx) = obj.get("sequence_index_hash").and_then(Value::as_str)
        && !pinned_seq_idx.is_empty()
    {
        let seq_path = shard_dir.join(SEQUENCE_INDEX_NAME);
        let actual_seq_idx = sha256_file(&seq_path).map_err(|e| {
            ShardHashError::PayloadMismatch(format!(
                "header pins sequence_index_hash={pinned_seq_idx}, but {SEQUENCE_INDEX_NAME} \
                 could not be hashed: {e}"
            ))
        })?;
        if actual_seq_idx != pinned_seq_idx {
            return Err(ShardHashError::PayloadMismatch(format!(
                "{} hashes to {actual_seq_idx}, but header.json pins sequence_index_hash={pinned_seq_idx}",
                seq_path.display()
            )));
        }
        parts.push(format!("sequence_index_hash:{actual_seq_idx}").into_bytes());
    }

    if let Some(policy) = obj.get("span_collapse_policy").and_then(Value::as_str)
        && !matches!(policy, "" | "refuse-any")
    {
        parts.push(format!("span_collapse_policy:{policy}").into_bytes());
    }
    if obj
        .get("report_only")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        parts.push(b"report_only:true".to_vec());
    }
    if let Some(excl) = obj.get("exclusions_sha256").and_then(Value::as_str)
        && !excl.is_empty()
    {
        parts.push(format!("exclusions_sha256:{excl}").into_bytes());
    }
    if let Some(contrast) = obj.get("contrast_rows")
        && !contrast.is_null()
    {
        let text = py_json_dumps_sorted(contrast);
        parts.push(format!("contrast_rows:{text}").into_bytes());
    }
    let prompt_format = obj
        .get("prompt_format")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    if prompt_format != 1 {
        parts.push(format!("prompt_format:{prompt_format}").into_bytes());
    }
    let fp_version = obj
        .get("code_fingerprint_version")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    if fp_version != 1 {
        parts.push(format!("code_fingerprint_version:{fp_version}").into_bytes());
    }
    if let Some(purpose) = obj.get("purpose").and_then(Value::as_str)
        && !purpose.is_empty()
    {
        parts.push(format!("purpose:{purpose}").into_bytes());
    }
    if let Some(lw) = obj.get("loss_weight_sha256").and_then(Value::as_str)
        && !lw.is_empty()
    {
        parts.push(format!("loss_weight_sha256:{lw}").into_bytes());
    }
    if let Some(window) = obj.get("window")
        && !window.is_null()
    {
        let text = py_json_dumps_sorted(window);
        parts.push(format!("window:{text}").into_bytes());
    }
    if let Some(arch) = obj.get("model_architecture").and_then(Value::as_str)
        && !arch.is_empty()
    {
        parts.push(format!("model_architecture:{arch}").into_bytes());
    }
    let packed = match obj.get("packed") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    };
    if packed {
        parts.push(b"packed:true".to_vec());
    }

    let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    let recomputed = sha256_parts(&refs);

    if let Some(recorded) = obj.get("shard_hash").and_then(Value::as_str)
        && recorded != recomputed
    {
        return Err(ShardHashError::HeaderHashMismatch {
            recorded: recorded.to_owned(),
            recomputed,
        });
    }

    Ok(recomputed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU32, Ordering};

    fn scratch_dir() -> std::path::PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qd-shard-hash-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn py_json_dumps_sorted_matches_python_default_formatting() {
        let v = json!({"b": [1, 2], "a": {"z": true, "m": "hi"}});
        assert_eq!(
            py_json_dumps_sorted(&v),
            r#"{"a": {"m": "hi", "z": true}, "b": [1, 2]}"#
        );
    }

    #[test]
    fn verify_shard_dir_catches_tampered_sequence_index_payload() {
        let dir = scratch_dir();
        let seq_bytes = br#"{"format":"qd-sequence-index/1","sequences":[]}"#;
        fs::write(dir.join(SEQUENCE_INDEX_NAME), seq_bytes).unwrap();
        let seq_hash = sha256_file(&dir.join(SEQUENCE_INDEX_NAME)).unwrap();

        let mut header = json!({
            "format": SHARD_FORMAT,
            "split": "train",
            "data_snapshot_hash": "a".repeat(64),
            "tokenizer_hash": "b".repeat(64),
            "remap_hash": "c".repeat(64),
            "vocab_size": 1024,
            "n_sequences": 10,
            "total_tokens": 500,
            "max_seq_len": 128,
            "buckets": [128],
            "sequence_index_hash": seq_hash,
        });
        let expected = verify_shard_dir(&header, &dir).unwrap();
        header["shard_hash"] = json!(expected);
        assert_eq!(verify_shard_dir(&header, &dir).unwrap(), expected);

        // Flip a single byte in sequence_index.json while retaining header.json unchanged.
        let mut tampered = seq_bytes.to_vec();
        tampered[0] ^= 0x01;
        fs::write(dir.join(SEQUENCE_INDEX_NAME), &tampered).unwrap();
        let err = verify_shard_dir(&header, &dir).unwrap_err();
        assert!(matches!(err, ShardHashError::PayloadMismatch(_)), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_shard_dir_matches_qd_train_on_pr65_and_v7_headers_and_catches_tampering() {
        use qd_train::shards::ShardHeader;

        let dir = scratch_dir();
        let seq_bytes = br#"{"format":"qd-sequence-index/1","sequences":[]}"#;
        fs::write(dir.join(SEQUENCE_INDEX_NAME), seq_bytes).unwrap();
        let seq_hash = sha256_file(&dir.join(SEQUENCE_INDEX_NAME)).unwrap();

        let base_fields = |arch: Option<&str>, packed: bool, include_pr65: bool| -> Value {
            let mut h = json!({
                "format": SHARD_FORMAT,
                "split": "train",
                "data_snapshot_hash": "d".repeat(64),
                "tokenizer_hash": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927",
                "remap_hash": "9".repeat(64),
                "vocab_size": 151936,
                "n_sequences": 3,
                "total_tokens": 4097,
                "max_seq_len": 2048,
                "buckets": [1024, 2048],
                "packed": packed,
                "dtype": "uint32",
                "created_at": "2026-10-02T12:00:00+00:00",
                "code_fingerprint": {
                    "mixture.py": "c".repeat(64),
                    "render.py": "a".repeat(64),
                },
                "corpus_rev": "92e1c74",
                "sequence_index_hash": seq_hash,
            });
            let obj = h.as_object_mut().unwrap();
            if include_pr65 {
                obj.insert("loss_weight_sha256".into(), json!("e".repeat(64)));
                obj.insert(
                    "window".into(),
                    json!({
                        "path": "train",
                        "tokens": 2048,
                        "truncated_rows": 1,
                        "tokens_cut_total": 12,
                        "prepass_summary_sha256": "b".repeat(64),
                    }),
                );
            }
            if let Some(a) = arch {
                obj.insert("model_architecture".into(), json!(a));
            }
            let digest = verify_shard_dir(&h, &dir).expect("preflight computes digest");
            h["shard_hash"] = json!(digest);
            h
        };

        // 1. Legacy unpacked (empty arch), PR #65 header (loss_weight + window + arch),
        //    v7 dense unpacked, v7 dense packed, and v7 hybrid_gdn all match qd-train.
        let cases = [
            ("legacy unpacked", base_fields(None, false, false)),
            (
                "pr65 hybrid_gdn with loss_weight and window",
                base_fields(Some("hybrid_gdn"), false, true),
            ),
            (
                "v7 dense unpacked",
                base_fields(Some("dense"), false, false),
            ),
            ("v7 dense packed", base_fields(Some("dense"), true, false)),
            (
                "v7 hybrid_gdn",
                base_fields(Some("hybrid_gdn"), false, false),
            ),
        ];
        for (label, hdr_json) in &cases {
            let preflight_hash = verify_shard_dir(hdr_json, &dir)
                .unwrap_or_else(|e| panic!("{label}: preflight refused valid header: {e}"));
            let train_hdr = ShardHeader::from_json(hdr_json)
                .unwrap_or_else(|e| panic!("{label}: qd-train refused valid header: {e}"));
            let train_hash = train_hdr.shard_hash().expect("qd-train shard_hash");
            assert_eq!(
                preflight_hash, train_hash,
                "{label}: preflight and qd-train shard_hash must match"
            );
        }

        // Packed vs unpacked dense headers produce distinct digests.
        assert_ne!(
            cases[2].1["shard_hash"], cases[3].1["shard_hash"],
            "v7 dense unpacked and packed headers must have distinct digests"
        );

        // 2. Flipping packed in either direction fails verify_shard_dir.
        let mut flipped_to_packed = cases[2].1.clone();
        flipped_to_packed["packed"] = json!(true);
        assert!(matches!(
            verify_shard_dir(&flipped_to_packed, &dir),
            Err(ShardHashError::HeaderHashMismatch { .. })
        ));

        let mut flipped_to_unpacked = cases[3].1.clone();
        flipped_to_unpacked["packed"] = json!(false);
        assert!(matches!(
            verify_shard_dir(&flipped_to_unpacked, &dir),
            Err(ShardHashError::HeaderHashMismatch { .. })
        ));

        // 3. Altering model_architecture fails verify_shard_dir.
        let mut altered_arch = cases[2].1.clone();
        altered_arch["model_architecture"] = json!("hybrid_gdn");
        assert!(matches!(
            verify_shard_dir(&altered_arch, &dir),
            Err(ShardHashError::HeaderHashMismatch { .. })
        ));

        let _ = fs::remove_dir_all(&dir);
    }
}
