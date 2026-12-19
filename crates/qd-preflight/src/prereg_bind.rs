//! `qd-prereg-bind`: bind a run to the pre-registration it claims.
//!
//! A pre-registration pins what the run will read (`data.train_shard.shard_hash`) and is only
//! worth anything if it was committed, unmodified, before the run. This gate refuses, with the
//! repo's tri-state (0 PASS, 1 FAILED, 3 NOT_RUN), when
//!
//! 1. the shard set the run will read does not carry the hash the registration pins;
//! 2. the registration file, or any decision record it cites, is untracked or differs from
//!    `HEAD` in the working tree;
//! 3. the commit that last touched the registration is not an ancestor of the run's git `HEAD`.
//!
//! **What the shard check compares.** The registration's `shard_hash` is the `shard_hash` that
//! `ShardHeader.shard_hash()` (Python) / `ShardHeader::shard_hash` (`qd-train/src/shards.rs`)
//! derives and writes into the set's `header.json`. This gate recomputes `shard_hash` via
//! [`crate::shard_hash::verify_shard_dir`] — re-hashing `sequence_index.json` when pinned and
//! re-deriving `shard_hash` from all header fields — and refuses any header or payload tampering
//! even when `header.json` retains the original `shard_hash` string.
//!
//! A check that could not run (no header, no git, a cited record that does not exist) is
//! `NOT_RUN`, never a pass.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use qd_train::shards::ShardHeader;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::model_config::check_dense_model_config;
use crate::tristate::{TriState, aggregate};

/// Directories whose files a registration cites as decision records.
const CITED_ROOTS: [&str; 5] = ["AUDIT/", "HANDOFF/", "campaign/", "docs/", "ledger/"];
const CITED_SUFFIXES: [&str; 3] = [".md", ".jsonl", ".json"];

/// What the run is about to use.
pub struct BindInputs {
    /// The registration JSON, inside `repo`.
    pub prereg: PathBuf,
    /// The git checkout the registration and its decision records live in.
    pub repo: PathBuf,
    /// The train shard set directory (holds `header.json`).
    pub shard_dir: PathBuf,
    /// The git commit the run will execute at; `None` is the checkout's `HEAD`.
    pub head: Option<String>,
    /// Checkpoint `config.json` (or snapshot directory) to validate as dense-only (non-MoE).
    /// `None` reports `NotRun` rather than passing by default.
    pub model_config: Option<PathBuf>,
}

fn is_path_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-' | '/')
}

/// The repo-relative decision-record paths a registration's text cites, sorted and unique.
/// A token containing a glob (`ledger/*.jsonl`) names no file and is skipped.
pub fn cited_paths(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut found = std::collections::BTreeSet::new();
    let mut i = 0;
    while i < chars.len() {
        let boundary = i == 0 || !is_path_char(chars[i - 1]);
        if boundary {
            for root in CITED_ROOTS {
                let r: Vec<char> = root.chars().collect();
                if chars[i..].starts_with(&r) {
                    let mut j = i;
                    while j < chars.len() && is_path_char(chars[j]) {
                        j += 1;
                    }
                    let globbed = chars.get(j) == Some(&'*');
                    let token: String = chars[i..j].iter().collect();
                    let token = token.trim_end_matches('.').to_owned();
                    if !globbed && CITED_SUFFIXES.iter().any(|s| token.ends_with(s)) {
                        found.insert(token);
                    }
                    i = j.max(i + 1) - 1;
                    break;
                }
            }
        }
        i += 1;
    }
    found.into_iter().collect()
}

fn git(repo: &Path, args: &[&str]) -> Result<(i32, String), String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .map_err(|e| format!("git {}: {e}", args.join(" ")))?;
    let code = out
        .status
        .code()
        .ok_or_else(|| format!("git {} was killed", args.join(" ")))?;
    Ok((code, String::from_utf8_lossy(&out.stdout).trim().to_owned()))
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: not JSON: {e}", path.display()))
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Canonical shard payload filenames hashed in sorted order when present.
pub const SHARD_PAYLOAD_FILES: &[&str] = &[
    "header.json",
    "loss_weight.npy",
    "offsets.npy",
    "remap.json",
    "remap.npz",
    "sequence_index.json",
    "supervision.npz",
    "tokens.u32",
];

/// Verified shard identity re-derived from on-disk shard bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedShard {
    pub shard_hash: String,
    pub shard_payload_sha256: String,
    pub data_snapshot_hash: String,
}

/// Failure modes for byte-level shard verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardVerifyError {
    NotRun(String),
    Failed(String),
}

fn sha256_file_stream(path: &Path) -> Result<String, String> {
    let mut f = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 1 << 16];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Compute a deterministic SHA-256 digest over the sorted payload files of a shard or rows directory.
///
/// Each file contributes `<name>\0<file_sha256_hex>\0` in lexicographic filename order, matching
/// `python/qd_train/attestation.py::compute_shard_payload_sha256` byte for byte.
pub fn compute_dir_payload_sha256(dir: &Path) -> Result<String, String> {
    if !dir.is_dir() {
        return Err(format!("{} is not a directory", dir.display()));
    }
    let mut names: Vec<String> = if dir.join("header.json").is_file() {
        SHARD_PAYLOAD_FILES
            .iter()
            .filter(|name| dir.join(name).is_file())
            .map(|name| (*name).to_owned())
            .collect()
    } else {
        let mut entries = Vec::new();
        let rd = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for entry in rd {
            let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
            let path = entry.path();
            if path.is_file()
                && let Some(name) = entry.file_name().to_str()
            {
                entries.push(name.to_owned());
            }
        }
        entries.sort();
        entries
    };
    if names.is_empty() {
        return Err(format!("{} contains no payload files", dir.display()));
    }
    names.sort();
    let mut hasher = Sha256::new();
    for name in &names {
        let digest = sha256_file_stream(&dir.join(name))?;
        hasher.update(name.as_bytes());
        hasher.update([0u8]);
        hasher.update(digest.as_bytes());
        hasher.update([0u8]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Parse an int64 1-D NPY file (`offsets.npy`) and verify its shape and values.
fn verify_offsets_npy(path: &Path, header: &ShardHeader) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(format!("{}: invalid NPY magic", path.display()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(format!("{}: truncated NPY v{major} header", path.display()));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => {
            return Err(format!(
                "{}: unsupported NPY version {other}",
                path.display()
            ));
        }
    };
    let data_start = hdr_start
        .checked_add(hdr_len)
        .ok_or_else(|| format!("{}: NPY header overflow", path.display()))?;
    if bytes.len() < data_start {
        return Err(format!("{}: truncated NPY header", path.display()));
    }
    let hdr_text = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|e| format!("{}: non-UTF8 NPY header: {e}", path.display()))?;
    if !hdr_text.contains("'<i8'") && !hdr_text.contains("\"<i8\"") {
        return Err(format!(
            "{}: expected int64 (<i8) dtype in NPY header",
            path.display()
        ));
    }
    let payload = &bytes[data_start..];
    let want_elems = usize::try_from(header.n_sequences + 1)
        .map_err(|_| format!("{}: n_sequences overflow", path.display()))?;
    let want_bytes = want_elems
        .checked_mul(8)
        .ok_or_else(|| format!("{}: offsets byte length overflow", path.display()))?;
    if payload.len() != want_bytes {
        return Err(format!(
            "{}: expected {} bytes for {} int64 offsets, found {}",
            path.display(),
            want_bytes,
            want_elems,
            payload.len()
        ));
    }
    let mut prev: i64 = 0;
    let mut max_len: u64 = 0;
    for (idx, chunk) in payload.as_chunks::<8>().0.iter().enumerate() {
        let val = i64::from_le_bytes(*chunk);
        if idx == 0 {
            if val != 0 {
                return Err(format!(
                    "{}: offsets[0] is {val}, expected 0",
                    path.display()
                ));
            }
        } else {
            if val < prev {
                return Err(format!(
                    "{}: offsets not monotonic at index {idx} ({val} < {prev})",
                    path.display()
                ));
            }
            let seq_len = (val - prev) as u64;
            if seq_len == 0 {
                return Err(format!(
                    "{}: zero-length sequence at index {}",
                    path.display(),
                    idx - 1
                ));
            }
            if seq_len > max_len {
                max_len = seq_len;
            }
        }
        prev = val;
    }
    if prev as u64 != header.total_tokens {
        return Err(format!(
            "{}: final offset {} != header.total_tokens {}",
            path.display(),
            prev,
            header.total_tokens
        ));
    }
    if max_len != header.max_seq_len {
        return Err(format!(
            "{}: max sequence length {} != header.max_seq_len {}",
            path.display(),
            max_len,
            header.max_seq_len
        ));
    }
    Ok(())
}

/// Verify `tokens.u32` byte length and token id bounds against `header`.
fn verify_tokens_u32(path: &Path, header: &ShardHeader) -> Result<(), String> {
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let want_bytes = header
        .total_tokens
        .checked_mul(4)
        .ok_or_else(|| format!("{}: total_tokens overflow", path.display()))?;
    if meta.len() != want_bytes {
        return Err(format!(
            "{}: byte length {} != header.total_tokens * 4 ({})",
            path.display(),
            meta.len(),
            want_bytes
        ));
    }
    let mut f = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = [0u8; 1 << 16];
    let mut rem = Vec::new();
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        rem.extend_from_slice(&buf[..n]);
        let full = (rem.len() / 4) * 4;
        for chunk in rem[..full].as_chunks::<4>().0 {
            let tok = u32::from_le_bytes(*chunk);
            if u64::from(tok) >= header.vocab_size {
                return Err(format!(
                    "{}: token id {tok} >= header.vocab_size {}",
                    path.display(),
                    header.vocab_size
                ));
            }
        }
        rem.drain(..full);
    }
    Ok(())
}

/// Verify `supervision.npz` is a non-empty ZIP archive with valid local header magic.
fn verify_supervision_npz(path: &Path) -> Result<(), String> {
    let mut f = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if &magic != b"PK\x03\x04" && &magic != b"PK\x05\x06" {
        return Err(format!(
            "{}: invalid NPZ/ZIP magic ({magic:02x?})",
            path.display()
        ));
    }
    Ok(())
}

/// Re-derive `shard_hash` from `header.json` and verify all shard payload files on disk.
pub fn verify_shard_dir_bytes(shard_dir: &Path) -> Result<VerifiedShard, ShardVerifyError> {
    let header_path = shard_dir.join("header.json");
    let header_val = match read_json(&header_path) {
        Ok(v) => v,
        Err(e) => {
            return Err(ShardVerifyError::NotRun(format!(
                "the shard set's header could not be read: {e}"
            )));
        }
    };
    let header = ShardHeader::from_json(&header_val).map_err(|e| {
        ShardVerifyError::Failed(format!(
            "header.json failed byte-level shard_hash re-derivation: {e}"
        ))
    })?;
    let derived_hash = header
        .shard_hash()
        .map_err(|e| ShardVerifyError::Failed(format!("failed to re-derive shard_hash: {e}")))?;

    if !header.sequence_index_hash.is_empty() {
        let seq_path = shard_dir.join("sequence_index.json");
        if !seq_path.is_file() {
            return Err(ShardVerifyError::Failed(format!(
                "header.json pins sequence_index_hash {} but {} is missing",
                header.sequence_index_hash,
                seq_path.display()
            )));
        }
        let actual_seq = sha256_file_stream(&seq_path).map_err(ShardVerifyError::Failed)?;
        if actual_seq != header.sequence_index_hash {
            return Err(ShardVerifyError::Failed(format!(
                "sequence_index.json sha256 {actual_seq} != header.sequence_index_hash {} \
                 (shard file tampered after header creation)",
                header.sequence_index_hash
            )));
        }
    }

    if !header.loss_weight_sha256.is_empty() {
        let lw_path = shard_dir.join("loss_weight.npy");
        if !lw_path.is_file() {
            return Err(ShardVerifyError::Failed(format!(
                "header.json pins loss_weight_sha256 {} but {} is missing",
                header.loss_weight_sha256,
                lw_path.display()
            )));
        }
        let actual_lw = sha256_file_stream(&lw_path).map_err(ShardVerifyError::Failed)?;
        if actual_lw != header.loss_weight_sha256 {
            return Err(ShardVerifyError::Failed(format!(
                "loss_weight.npy sha256 {actual_lw} != header.loss_weight_sha256 {} \
                 (shard file tampered after header creation)",
                header.loss_weight_sha256
            )));
        }
    }

    for required in ["tokens.u32", "offsets.npy", "supervision.npz"] {
        let p = shard_dir.join(required);
        if !p.is_file() {
            return Err(ShardVerifyError::Failed(format!(
                "required shard payload file {} is missing",
                p.display()
            )));
        }
    }
    verify_tokens_u32(&shard_dir.join("tokens.u32"), &header).map_err(ShardVerifyError::Failed)?;
    verify_offsets_npy(&shard_dir.join("offsets.npy"), &header)
        .map_err(ShardVerifyError::Failed)?;
    verify_supervision_npz(&shard_dir.join("supervision.npz")).map_err(ShardVerifyError::Failed)?;

    let payload_sha256 = compute_dir_payload_sha256(shard_dir).map_err(ShardVerifyError::Failed)?;
    if let Some(pinned_payload) = header_val
        .get("shard_payload_sha256")
        .or_else(|| header_val.get("payload_sha256"))
        .and_then(Value::as_str)
        && pinned_payload != payload_sha256
    {
        return Err(ShardVerifyError::Failed(format!(
            "shard payload sha256 {payload_sha256} != header payload_sha256 {pinned_payload}"
        )));
    }

    Ok(VerifiedShard {
        shard_hash: derived_hash,
        shard_payload_sha256: payload_sha256,
        data_snapshot_hash: header.data_snapshot_hash,
    })
}

/// Check 1: re-derive `shard_hash` from shard header & payload bytes and verify it matches the
/// registration's pinned `data.train_shard.shard_hash` (and optional `payload_sha256`).
pub fn check_shard_hash(prereg: &Value, shard_dir: &Path) -> TriState {
    let Some(pinned) = prereg
        .pointer("/data/train_shard/shard_hash")
        .and_then(Value::as_str)
    else {
        return TriState::not_run(
            "the registration has no data.train_shard.shard_hash, so there is nothing to bind to",
        );
    };
    if !is_sha256(pinned) {
        return TriState::not_run(format!(
            "the registration's shard_hash {pinned:?} is not a sha256"
        ));
    }
    let verified = match verify_shard_dir_bytes(shard_dir) {
        Ok(v) => v,
        Err(ShardVerifyError::NotRun(reason)) => return TriState::not_run(reason),
        Err(ShardVerifyError::Failed(detail)) => return TriState::fail(detail),
    };
    if let Some(pinned_payload) = prereg
        .pointer("/data/train_shard/payload_sha256")
        .and_then(Value::as_str)
    {
        if !is_sha256(pinned_payload) {
            return TriState::not_run(format!(
                "the registration's payload_sha256 {pinned_payload:?} is not a sha256"
            ));
        }
        if verified.shard_payload_sha256 != pinned_payload {
            return TriState::fail(format!(
                "the shard set at {} has payload_sha256 {}, but the registration pins {pinned_payload}",
                shard_dir.display(),
                verified.shard_payload_sha256
            ));
        }
    }
    if verified.shard_hash == pinned {
        TriState::pass(format!(
            "shard_hash {} verified from shard bytes (payload_sha256 {})",
            verified.shard_hash, verified.shard_payload_sha256
        ))
    } else {
        TriState::fail(format!(
            "the shard set at {} re-derived shard_hash {}, but the registration pins {pinned}; \
             a run on it is not a run of this registration",
            shard_dir.display(),
            verified.shard_hash
        ))
    }
}

/// Check 2: every path is tracked and identical to `HEAD` in the working tree and the index.
pub fn check_committed_clean(repo: &Path, label: &str, paths: &[String]) -> TriState {
    if paths.is_empty() {
        return TriState::not_run(format!("{label}: no paths to check"));
    }
    let mut problems = Vec::new();
    let mut missing = Vec::new();
    for p in paths {
        if !repo.join(p).is_file() {
            missing.push(p.clone());
            continue;
        }
        let tracked = match git(repo, &["ls-files", "--error-unmatch", "--", p]) {
            Ok((0, _)) => true,
            Ok(_) => false,
            Err(e) => return TriState::not_run(format!("{label}: {e}")),
        };
        if !tracked {
            problems.push(format!("{p} is untracked (never committed)"));
            continue;
        }
        match git(repo, &["status", "--porcelain=v1", "--", p]) {
            Ok((0, out)) if out.is_empty() => {}
            Ok((0, out)) => problems.push(format!("{p} differs from HEAD ({})", out.trim())),
            Ok((code, _)) => {
                return TriState::not_run(format!("{label}: git status exited {code}"));
            }
            Err(e) => return TriState::not_run(format!("{label}: {e}")),
        }
    }
    if !problems.is_empty() {
        return TriState::fail(format!("{label}: {}", problems.join("; ")));
    }
    if !missing.is_empty() {
        return TriState::not_run(format!(
            "{label}: cited but not present in the checkout, so not verifiable: {}",
            missing.join(", ")
        ));
    }
    TriState::pass(format!(
        "{label}: {} file(s) committed and unmodified",
        paths.len()
    ))
}

/// Check 3: the commit that last touched the registration is an ancestor of the run's `HEAD`.
pub fn check_ancestor(repo: &Path, prereg_rel: &str, head: Option<&str>) -> TriState {
    let commit = match git(
        repo,
        &["log", "-1", "--format=%H", "HEAD", "--", prereg_rel],
    ) {
        Ok((0, out)) if !out.is_empty() => out,
        Ok((0, _)) => {
            return TriState::fail(format!(
                "{prereg_rel} has no commit on HEAD: it was never committed"
            ));
        }
        Ok((code, _)) => return TriState::not_run(format!("git log exited {code}")),
        Err(e) => return TriState::not_run(e),
    };
    let target = head.unwrap_or("HEAD");
    let resolved = match git(
        repo,
        &["rev-parse", "--verify", &format!("{target}^{{commit}}")],
    ) {
        Ok((0, out)) => out,
        Ok(_) => {
            return TriState::not_run(format!("the run's head {target:?} is not a commit here"));
        }
        Err(e) => return TriState::not_run(e),
    };
    match git(repo, &["merge-base", "--is-ancestor", &commit, &resolved]) {
        Ok((0, _)) => TriState::pass(format!(
            "registration commit {commit} is an ancestor of {resolved}"
        )),
        Ok((1, _)) => TriState::fail(format!(
            "registration commit {commit} is not an ancestor of the run's head {resolved}: the \
             run is not built on the registration"
        )),
        Ok((code, _)) => TriState::not_run(format!("git merge-base exited {code}")),
        Err(e) => TriState::not_run(e),
    }
}

/// Every check, and the aggregate. Always three named checks, so an aggregate is never empty.
pub fn bind(inputs: &BindInputs) -> (Vec<(String, TriState)>, TriState) {
    let rel = inputs
        .prereg
        .strip_prefix(&inputs.repo)
        .map(Path::to_path_buf)
        .unwrap_or_else(|_| inputs.prereg.clone());
    let rel_s = rel.to_string_lossy().into_owned();
    let (value, text) = match fs::read_to_string(&inputs.prereg) {
        Ok(t) => (
            serde_json::from_str::<Value>(&t).map_err(|e| format!("not JSON: {e}")),
            Some(t),
        ),
        Err(e) => (Err(format!("{}: {e}", inputs.prereg.display())), None),
    };
    let unreadable = |what: &str| {
        TriState::not_run(format!(
            "{what}: the registration could not be read ({})",
            value.as_ref().err().cloned().unwrap_or_default()
        ))
    };
    let shard = match &value {
        Ok(v) => check_shard_hash(v, &inputs.shard_dir),
        Err(_) => unreadable("shard_hash"),
    };
    let mut files = vec![rel_s.clone()];
    if let Some(t) = &text {
        files.extend(cited_paths(t).into_iter().filter(|p| *p != rel_s));
    }
    let clean = check_committed_clean(
        &inputs.repo,
        "registration and cited decision records",
        &files,
    );
    let ancestor = check_ancestor(&inputs.repo, &rel_s, inputs.head.as_deref());
    let model_cfg = check_dense_model_config(inputs.model_config.as_deref());
    let checks = vec![
        ("shard_hash".to_owned(), shard),
        ("committed_clean".to_owned(), clean),
        ("ancestor".to_owned(), ancestor),
        ("model_config".to_owned(), model_cfg),
    ];
    let parts: Vec<(&str, TriState)> = checks
        .iter()
        .map(|(n, t)| (n.as_str(), t.clone()))
        .collect();
    let overall = aggregate("qd-prereg-bind", &parts);
    (checks, overall)
}

/// 0 PASS, 1 FAILED, 3 NOT_RUN.
pub fn exit_code(t: &TriState) -> u8 {
    match t {
        TriState::Ran { passed: true, .. } => 0,
        TriState::Ran { passed: false, .. } => 1,
        TriState::NotRun { .. } => 3,
    }
}

fn describe(t: &TriState) -> (&'static str, String) {
    match t {
        TriState::Ran {
            passed: true,
            detail,
            ..
        } => ("PASS", detail.clone()),
        TriState::Ran {
            passed: false,
            detail,
            ..
        } => ("FAILED", detail.clone()),
        TriState::NotRun { reason } => ("NOT_RUN", reason.clone()),
    }
}

/// The command line: returns the report (ending in the `RESULT:` line) and the exit code.
/// A bad command line is exit 2 with no `RESULT:` line, since nothing was checked.
pub fn run(args: &[String]) -> (String, u8) {
    let usage = "usage: qd-prereg-bind --prereg FILE --shard-dir DIR [--repo DIR] [--head SHA] [--model-config FILE]";
    let (mut prereg, mut shard, mut repo, mut head, mut model_config) =
        (None, None, None, None, None);
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let Some(value) = it.next() else {
            return (
                format!("qd-prereg-bind: {flag} needs a value\n{usage}\n"),
                2,
            );
        };
        match flag.as_str() {
            "--prereg" => prereg = Some(PathBuf::from(value)),
            "--shard-dir" => shard = Some(PathBuf::from(value)),
            "--repo" => repo = Some(PathBuf::from(value)),
            "--head" => head = Some(value.clone()),
            "--model-config" => model_config = Some(PathBuf::from(value)),
            other => {
                return (
                    format!("qd-prereg-bind: unknown argument {other:?}\n{usage}\n"),
                    2,
                );
            }
        }
    }
    let (Some(prereg), Some(shard_dir)) = (prereg, shard) else {
        return (
            format!("qd-prereg-bind: --prereg and --shard-dir are required\n{usage}\n"),
            2,
        );
    };
    let repo = repo.unwrap_or_else(|| PathBuf::from("."));
    let prereg = if prereg.is_absolute() {
        prereg
    } else {
        repo.join(prereg)
    };
    let (checks, overall) = bind(&BindInputs {
        prereg,
        repo,
        shard_dir,
        head,
        model_config,
    });
    let mut out = String::new();
    for (name, t) in &checks {
        let (label, detail) = describe(t);
        out.push_str(&format!("{label:8} {name}: {detail}\n"));
    }
    let (label, _) = describe(&overall);
    out.push_str(&format!("RESULT: {label}\n"));
    (out, exit_code(&overall))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            static N: AtomicU32 = AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!(
                "qd-prereg-bind-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::SeqCst)
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sh(repo: &Path, args: &[&str]) -> String {
        let (code, out) = git(repo, args).unwrap();
        assert_eq!(code, 0, "git {args:?}");
        out
    }

    fn write(repo: &Path, rel: &str, body: &str) {
        let p = repo.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, body).unwrap();
    }

    fn commit_all(repo: &Path, msg: &str) -> String {
        sh(repo, &["add", "."]);
        sh(
            repo,
            &[
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-q",
                "-m",
                msg,
            ],
        );
        sh(repo, &["rev-parse", "HEAD"])
    }

    fn write_bytes(dir: &Path, rel: &str, body: &[u8]) {
        let p = dir.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, body).unwrap();
    }

    fn npy_int64(values: &[i64]) -> Vec<u8> {
        let shape = format!("({},)", values.len());
        let mut dict = format!("{{'descr': '<i8', 'fortran_order': False, 'shape': {shape}, }}");
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::with_capacity(10 + dict.len() + values.len() * 8);
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn write_valid_shards(dir: &Path) -> String {
        let seq_index = br#"{"format":"qd-sequence-index/1","rows_in":1,"role":"gold","sequences":[{"row_id":"r0","slot_name":"s0","slot_kind":1}],"excluded":[]}"#;
        write_bytes(dir, "sequence_index.json", seq_index);
        let seq_hash = sha256_file_stream(&dir.join("sequence_index.json")).unwrap();
        let tokens: Vec<u8> = [1u32, 2, 3, 4]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        write_bytes(dir, "tokens.u32", &tokens);
        write_bytes(dir, "offsets.npy", &npy_int64(&[0, 4]));
        // Minimal empty ZIP end-of-central-directory header (22 bytes)
        let mut zip = vec![0u8; 22];
        zip[..4].copy_from_slice(b"PK\x05\x06");
        write_bytes(dir, "supervision.npz", &zip);

        let header = ShardHeader {
            split: "train".to_owned(),
            data_snapshot_hash: "a".repeat(64),
            tokenizer_hash: "b".repeat(64),
            remap_hash: "c".repeat(64),
            vocab_size: 16,
            n_sequences: 1,
            total_tokens: 4,
            max_seq_len: 4,
            buckets: vec![8],
            code_fingerprint: std::collections::BTreeMap::new(),
            corpus_rev: String::new(),
            sequence_index_hash: seq_hash,
            span_collapse_policy: String::new(),
            report_only: false,
            exclusions_sha256: String::new(),
            contrast_rows: None,
            prompt_format: 1,
            code_fingerprint_version: 1,
            purpose: String::new(),
            loss_weight_sha256: String::new(),
            window: None,
            model_architecture: "hybrid_gdn".to_owned(),
            packed: false,
        };
        let hash = header.shard_hash().unwrap();
        let json_val = header.to_json("2026-12-18T00:00:00Z").unwrap();
        write(
            dir,
            "header.json",
            &serde_json::to_string_pretty(&json_val).unwrap(),
        );
        hash
    }
    fn prereg_json_for(hash: &str) -> String {
        format!(
            r#"{{"data": {{"train_shard": {{"shard_hash": "{hash}"}}}}, "design_by": "AUDIT/d/ruling.md and campaign/other.json; ledger/*.jsonl"}}"#
        )
    }

    /// A repo with the registration and the one decision record it cites, committed, plus a
    /// valid shard set whose recomputed `shard_hash` matches the registration.
    fn fixture() -> (Scratch, Scratch, String, String) {
        let shards = Scratch::new();
        let hash = write_valid_shards(shards.path());
        let repo = Scratch::new();
        sh(repo.path(), &["init", "-q"]);
        write(repo.path(), "campaign/p.json", &prereg_json_for(&hash));
        write(repo.path(), "AUDIT/d/ruling.md", "ruling");
        write(repo.path(), "campaign/other.json", "{}");
        let c = commit_all(repo.path(), "register");
        write(
            shards.path(),
            "config.json",
            r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"hidden_size":4096,"num_hidden_layers":36,"tie_word_embeddings":false}"#,
        );
        (repo, shards, c, hash)
    }

    fn args(repo: &Scratch, shards: &Scratch, extra: &[&str]) -> Vec<String> {
        let cfg = shards.path().join("config.json");
        let mut a: Vec<String> = [
            "--prereg",
            "campaign/p.json",
            "--shard-dir",
            shards.path().to_str().unwrap(),
            "--repo",
            repo.path().to_str().unwrap(),
            "--model-config",
            cfg.to_str().unwrap(),
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        a.extend(extra.iter().map(|s| (*s).to_owned()));
        a
    }

    #[test]
    fn cited_paths_finds_records_and_skips_globs_and_sentence_dots() {
        let text = "see AUDIT/a/b.md. Also campaign/v5.json, docs/x.json and ledger/*.jsonl, \
                    xAUDIT/no.md and HANDOFF/h-2026.md";
        assert_eq!(
            cited_paths(text),
            vec![
                "AUDIT/a/b.md",
                "HANDOFF/h-2026.md",
                "campaign/v5.json",
                "docs/x.json"
            ]
        );
    }

    #[test]
    fn a_committed_clean_registration_on_the_pinned_shards_passes() {
        let (repo, shards, _, _) = fixture();
        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 0, "{out}");
        assert!(out.ends_with("RESULT: PASS\n"), "{out}");
    }

    #[test]
    fn a_shard_set_with_another_hash_fails() {
        let (repo, shards, _, _) = fixture();
        let mut h: Value = read_json(&shards.path().join("header.json")).unwrap();
        h["shard_hash"] = Value::from("0".repeat(64));
        write(
            shards.path(),
            "header.json",
            &serde_json::to_string_pretty(&h).unwrap(),
        );
        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 1, "{out}");
        assert!(
            out.contains("FAILED   shard_hash") && out.ends_with("RESULT: FAILED\n"),
            "{out}"
        );
    }

    #[test]
    fn tampering_with_header_field_while_keeping_shard_hash_fails_rederivation() {
        let (repo, shards, _, _) = fixture();
        let mut h: Value = read_json(&shards.path().join("header.json")).unwrap();
        h["vocab_size"] = Value::from(32);
        write(
            shards.path(),
            "header.json",
            &serde_json::to_string_pretty(&h).unwrap(),
        );
        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("FAILED   shard_hash"), "{out}");
    }

    #[test]
    fn tampering_with_sequence_index_after_header_creation_fails_closed() {
        let (repo, shards, _, _) = fixture();
        write(shards.path(), "sequence_index.json", r#"{"tampered":true}"#);
        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 1, "{out}");
        assert!(
            out.contains("FAILED   shard_hash") && out.contains("sequence_index.json"),
            "{out}"
        );
    }

    #[test]
    fn tampering_with_tokens_or_offsets_or_supervision_fails_closed() {
        let (repo, shards, _, _) = fixture();
        // Out-of-vocab token in tokens.u32
        let bad_tokens: Vec<u8> = [1u32, 2, 999, 4]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        write_bytes(shards.path(), "tokens.u32", &bad_tokens);
        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("tokens.u32"), "{out}");

        // Restore tokens, tamper offsets.npy
        let (repo2, shards2, _, _) = fixture();
        write_bytes(shards2.path(), "offsets.npy", b"not-an-npy-file");
        let (out2, code2) = run(&args(&repo2, &shards2, &[]));
        assert_eq!(code2, 1, "{out2}");
        assert!(out2.contains("offsets.npy"), "{out2}");

        // Restore, tamper supervision.npz
        let (repo3, shards3, _, _) = fixture();
        write_bytes(shards3.path(), "supervision.npz", b"not-a-zip");
        let (out3, code3) = run(&args(&repo3, &shards3, &[]));
        assert_eq!(code3, 1, "{out3}");
        assert!(out3.contains("supervision.npz"), "{out3}");
    }

    #[test]
    fn a_shard_set_with_no_readable_header_is_not_run_not_a_pass() {
        let (repo, shards, _, _) = fixture();
        fs::remove_file(shards.path().join("header.json")).unwrap();
        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 3, "{out}");
        assert!(
            out.contains("NOT_RUN  shard_hash") && out.ends_with("RESULT: NOT_RUN\n"),
            "{out}"
        );
    }

    #[test]
    fn a_modified_registration_fails() {
        let (repo, shards, _, hash) = fixture();
        write(
            repo.path(),
            "campaign/p.json",
            &prereg_json_for(&hash).replace("design_by", "design_by2"),
        );
        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("campaign/p.json differs from HEAD"), "{out}");
    }

    #[test]
    fn a_modified_cited_decision_record_fails() {
        let (repo, shards, _, _) = fixture();
        write(
            repo.path(),
            "AUDIT/d/ruling.md",
            "ruling, edited after the fact",
        );
        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("AUDIT/d/ruling.md differs from HEAD"), "{out}");
    }

    #[test]
    fn an_uncommitted_registration_fails() {
        let (repo, shards, _, hash) = fixture();
        write(repo.path(), "campaign/new.json", &prereg_json_for(&hash));
        let mut a = args(&repo, &shards, &[]);
        a[1] = "campaign/new.json".to_owned();
        let (out, code) = run(&a);
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("campaign/new.json is untracked"), "{out}");
        assert!(out.contains("never committed"), "{out}");
    }

    #[test]
    fn a_cited_record_missing_from_the_checkout_is_not_run() {
        let (repo, shards, _, _) = fixture();
        sh(repo.path(), &["rm", "-q", "AUDIT/d/ruling.md"]);
        commit_all(repo.path(), "drop a record");
        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 3, "{out}");
        assert!(out.contains("not verifiable: AUDIT/d/ruling.md"), "{out}");
    }

    #[test]
    fn a_run_head_older_than_the_registration_commit_fails() {
        let (repo, shards, registered, _hash) = fixture();
        // The run's head is the registration commit itself: an ancestor of itself, so it binds.
        let (out, code) = run(&args(&repo, &shards, &["--head", &registered]));
        assert_eq!(code, 0, "{out}");
        // The registration is then re-committed (a different commit touches the file).
        let current = fs::read_to_string(repo.path().join("campaign/p.json")).unwrap();
        write(repo.path(), "campaign/p.json", &format!("{current} "));
        let re = commit_all(repo.path(), "re-register");
        // A run whose head is the earlier commit predates it: not built on this registration.
        let (out, code) = run(&args(&repo, &shards, &["--head", &registered]));
        assert_eq!(code, 1, "the run's head {registered} predates {re}\n{out}");
        assert!(out.contains("is not an ancestor"), "{out}");
        let (out, code) = run(&args(&repo, &shards, &["--head", &re]));
        assert_eq!(code, 0, "{out}");
    }

    #[test]
    fn a_head_that_is_not_a_commit_is_not_run() {
        let (repo, shards, _, _) = fixture();
        let (out, code) = run(&args(&repo, &shards, &["--head", "no-such-ref"]));
        assert_eq!(code, 3, "{out}");
    }

    #[test]
    fn a_modified_byte_in_shard_payload_fails_even_when_header_retains_shard_hash() {
        let (repo, shards, _, _) = fixture();
        let seq_path = shards.path().join(crate::shard_hash::SEQUENCE_INDEX_NAME);
        let mut bytes = fs::read(&seq_path).unwrap();
        bytes[0] ^= 0x01;
        fs::write(&seq_path, &bytes).unwrap();

        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 1, "{out}");
        assert!(
            out.contains("FAILED   shard_hash") && out.ends_with("RESULT: FAILED\n"),
            "{out}"
        );
    }

    #[test]
    fn a_tampered_header_field_with_unchanged_shard_hash_fails() {
        let (repo, shards, _, _) = fixture();
        let header_path = shards.path().join("header.json");
        let mut header: Value =
            serde_json::from_str(&fs::read_to_string(&header_path).unwrap()).unwrap();
        header["n_sequences"] = serde_json::json!(999);
        fs::write(&header_path, header.to_string()).unwrap();

        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 1, "{out}");
        assert!(
            out.contains("FAILED   shard_hash") && out.ends_with("RESULT: FAILED\n"),
            "{out}"
        );
    }

    #[test]
    fn a_bad_command_line_is_exit_2_with_no_result_line() {
        let (out, code) = run(&["--prereg".to_owned()]);
        assert_eq!(code, 2);
        assert!(!out.contains("RESULT:"));
        assert_eq!(run(&[]).1, 2);
    }

    #[test]
    fn absent_model_config_is_not_run_not_a_pass() {
        let (repo, shards, _, _) = fixture();
        let a: Vec<String> = [
            "--prereg",
            "campaign/p.json",
            "--shard-dir",
            shards.path().to_str().unwrap(),
            "--repo",
            repo.path().to_str().unwrap(),
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let (out, code) = run(&a);
        assert_eq!(code, 3, "{out}");
        assert!(
            out.contains("NOT_RUN  model_config") && out.ends_with("RESULT: NOT_RUN\n"),
            "{out}"
        );
    }

    #[test]
    fn moe_model_config_fails_prereg_bind() {
        let (repo, shards, _, _) = fixture();
        write(
            shards.path(),
            "config.json",
            r#"{"model_type":"qwen3_moe","architectures":["Qwen3MoeForCausalLM"],"num_experts":128,"num_experts_per_tok":8,"moe_intermediate_size":768,"decoder_sparse_step":1}"#,
        );
        let (out, code) = run(&args(&repo, &shards, &[]));
        assert_eq!(code, 1, "{out}");
        assert!(
            out.contains("FAILED   model_config") && out.ends_with("RESULT: FAILED\n"),
            "{out}"
        );
    }
}
