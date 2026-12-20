//! Signed/digest-bound preflight attestation emitted by `qd-train-launch` and verified by
//! every trainer before opening any shard tensor.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::artifacts::sha256_file;
use crate::prereg_bind::{ShardVerifyError, compute_dir_payload_sha256, verify_shard_dir_bytes};
use crate::tristate::TriState;

pub const ATTESTATION_SCHEMA_VERSION: u32 = 1;
pub const ATTESTATION_FORMAT: &str = "qd-preflight-attestation/v1";
pub const ATTESTATION_ENV: &str = "QD_PREFLIGHT_ATTESTATION";

/// Every gate that must be present and `Ran { passed: true }` in a passing attestation.
pub const REQUIRED_GATES: &[&str] = &["policy", "preflight", "train_data", "prereg_bind"];

/// The five training entrypoints gated by `qd-train-launch`.
pub const VALID_TRAINERS: &[&str] = &[
    "real_ft_run",
    "lora_reference_run",
    "job_lora_run",
    "rung0_real_run",
    "qd-train-metal",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreflightAttestation {
    pub schema_version: u32,
    pub format: String,
    pub trainer: String,
    pub train_manifest_sha256: String,
    pub shard_hash: String,
    pub shard_payload_sha256: String,
    pub shard_dir: String,
    pub head_commit: String,
    pub gates: BTreeMap<String, TriState>,
    pub overall: TriState,
    pub attestation_sha256: String,
}

fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = Map::new();
            for k in keys {
                sorted.insert(k.clone(), canonicalize_json(&map[k]));
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// Compute the deterministic SHA-256 digest of an attestation body (excluding `attestation_sha256`).
///
/// Uses compact, recursively key-sorted JSON so Rust and Python (`json.dumps(..., sort_keys=True,
/// separators=(",", ":"), ensure_ascii=False)`) produce identical digests.
pub fn compute_attestation_sha256(att: &PreflightAttestation) -> Result<String, String> {
    let mut val = serde_json::to_value(att).map_err(|e| format!("serialize attestation: {e}"))?;
    let obj = val
        .as_object_mut()
        .ok_or_else(|| "attestation is not a JSON object".to_owned())?;
    obj.remove("attestation_sha256");
    let canonical = canonicalize_json(&val);
    let bytes =
        serde_json::to_vec(&canonical).map_err(|e| format!("canonicalize attestation: {e}"))?;
    let digest = Sha256::digest(&bytes);
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

impl PreflightAttestation {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        trainer: impl Into<String>,
        train_manifest_sha256: impl Into<String>,
        shard_hash: impl Into<String>,
        shard_payload_sha256: impl Into<String>,
        shard_dir: impl Into<String>,
        head_commit: impl Into<String>,
        gates: BTreeMap<String, TriState>,
        overall: TriState,
    ) -> Result<Self, String> {
        let mut att = Self {
            schema_version: ATTESTATION_SCHEMA_VERSION,
            format: ATTESTATION_FORMAT.to_owned(),
            trainer: trainer.into(),
            train_manifest_sha256: train_manifest_sha256.into(),
            shard_hash: shard_hash.into(),
            shard_payload_sha256: shard_payload_sha256.into(),
            shard_dir: shard_dir.into(),
            head_commit: head_commit.into(),
            gates,
            overall,
            attestation_sha256: String::new(),
        };
        att.attestation_sha256 = compute_attestation_sha256(&att)?;
        Ok(att)
    }

    pub fn write_to(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| format!("serialize attestation: {e}"))?;
        fs::write(path, format!("{body}\n")).map_err(|e| format!("{}: {e}", path.display()))
    }
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Resolve attestation path from an explicit flag or `QD_PREFLIGHT_ATTESTATION`.
pub fn resolve_attestation_path(explicit: Option<&Path>) -> Result<std::path::PathBuf, String> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    if let Ok(val) = std::env::var(ATTESTATION_ENV)
        && !val.trim().is_empty()
    {
        return Ok(std::path::PathBuf::from(val));
    }
    Err(format!(
        "refused: no preflight attestation provided (pass --preflight-attestation or set \
         {ATTESTATION_ENV}; launch training through `qd-train-launch train`)"
    ))
}

/// Verify an attestation JSON file against the target trainer, manifest file, and shard directory.
pub fn verify_attestation_file(
    attestation_path: &Path,
    expected_trainer: &str,
    manifest_path: &Path,
    shard_dir: &Path,
) -> Result<PreflightAttestation, String> {
    if !attestation_path.is_file() {
        return Err(format!(
            "refused: preflight attestation {} does not exist",
            attestation_path.display()
        ));
    }
    let raw = fs::read_to_string(attestation_path)
        .map_err(|e| format!("refused: cannot read {}: {e}", attestation_path.display()))?;
    let att: PreflightAttestation = serde_json::from_str(&raw).map_err(|e| {
        format!(
            "refused: malformed attestation {}: {e}",
            attestation_path.display()
        )
    })?;

    if att.schema_version != ATTESTATION_SCHEMA_VERSION {
        return Err(format!(
            "refused: unsupported attestation schema_version {} (expected {ATTESTATION_SCHEMA_VERSION})",
            att.schema_version
        ));
    }
    if att.format != ATTESTATION_FORMAT {
        return Err(format!(
            "refused: unexpected attestation format {:?} (expected {ATTESTATION_FORMAT:?})",
            att.format
        ));
    }
    if !is_sha256(&att.attestation_sha256) {
        return Err("refused: attestation_sha256 is not a valid sha256 hex digest".to_owned());
    }
    let expected_digest = compute_attestation_sha256(&att)?;
    if att.attestation_sha256 != expected_digest {
        return Err(format!(
            "refused: attestation digest mismatch (recorded {}, computed {expected_digest}); \
             attestation file was tampered with",
            att.attestation_sha256
        ));
    }
    if att.trainer != expected_trainer {
        return Err(format!(
            "refused: attestation is for trainer {:?}, not {expected_trainer:?}",
            att.trainer
        ));
    }
    if !att.overall.is_pass() {
        return Err(format!(
            "refused: attestation overall verdict is not PASS ({:?})",
            att.overall
        ));
    }
    for gate in REQUIRED_GATES {
        let Some(state) = att.gates.get(*gate) else {
            return Err(format!(
                "refused: attestation is missing required gate {gate:?}"
            ));
        };
        if !state.is_pass() {
            return Err(format!(
                "refused: attestation gate {gate:?} did not pass ({state:?})"
            ));
        }
    }
    if att.head_commit.trim().is_empty() {
        return Err("refused: attestation carries an empty head_commit".to_owned());
    }

    let actual_manifest_sha = sha256_file(manifest_path).map_err(|e| {
        format!(
            "refused: cannot hash manifest {}: {e}",
            manifest_path.display()
        )
    })?;
    if att.train_manifest_sha256 != actual_manifest_sha {
        return Err(format!(
            "refused: train_manifest_sha256 mismatch (attestation {}, actual {actual_manifest_sha})",
            att.train_manifest_sha256
        ));
    }

    let canon_shard = fs::canonicalize(shard_dir).map_err(|e| {
        format!(
            "refused: cannot resolve shard dir {}: {e}",
            shard_dir.display()
        )
    })?;
    let canon_shard_str = canon_shard.to_string_lossy();
    if att.shard_dir != canon_shard_str.as_ref() {
        return Err(format!(
            "refused: attestation shard_dir {:?} does not match requested {:?}",
            att.shard_dir,
            canon_shard.display()
        ));
    }

    let actual_payload_sha = compute_dir_payload_sha256(&canon_shard).map_err(|e| {
        format!(
            "refused: cannot hash shard payload {}: {e}",
            canon_shard.display()
        )
    })?;
    if att.shard_payload_sha256 != actual_payload_sha {
        return Err(format!(
            "refused: shard_payload_sha256 mismatch (attestation {}, actual {actual_payload_sha}); \
             shard files changed after preflight",
            att.shard_payload_sha256
        ));
    }

    if canon_shard.join("header.json").is_file() {
        let verified = verify_shard_dir_bytes(&canon_shard).map_err(|e| match e {
            ShardVerifyError::NotRun(r) => format!("refused: shard verification NOT_RUN: {r}"),
            ShardVerifyError::Failed(d) => format!("refused: shard verification FAILED: {d}"),
        })?;
        if att.shard_hash != verified.shard_hash {
            return Err(format!(
                "refused: shard_hash mismatch (attestation {}, re-derived {})",
                att.shard_hash, verified.shard_hash
            ));
        }
    }

    Ok(att)
}
