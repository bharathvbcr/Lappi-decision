//! `qd-prep tssb-heldout`: deterministic TSSB-3M natural-bug held-out builder with a fixed
//! scoring protocol (`tssb-scoring/v1`) and deterministic SHA-256 verification.
//!
//! Implements the six-step selection order recorded in
//! `campaign/natural-bug-tssb-heldout-preregistered.json` without modifying that frozen record:
//! 1. Row filter: `likely_bug == true && comodified == false && in_function == true`. A row
//!    missing any of these keys, or with a non-bool value, is an error, not a skip.
//! 2. Language filter: `file_path` ends in `.py` AND `qd_lang::language_from_path` admits it
//!    as `LangId::Python`.
//! 3. Project licence gate: resolved per `project_url` through the pinned GitHub licence cache
//!    (`convert_code::read_cache` / `convert_code::repo_licence`); admitted only when status is
//!    `found` and `convert_licence::gate` admits the key.
//! 4. Train-side decontamination: drops any project listed in `--train-repos`, then drops any
//!    row whose `before` or `after` has word 8-gram containment >= 0.5 against `--train-texts`.
//! 5. One row per project: keeps the row with the smallest `sha256("{seed}|{project}|{commit_sha}|{file_path}")`.
//! 6. Size cap: ranks surviving projects by `sha256("{seed}|{project_url}")` and keeps the first
//!    `max_rows` (default 500) without relaxing any filter.
//!
//! Output is written atomically to `--out-dir` (which must carry a held-out path marker per
//! `heldout::check_held_out_path`) as `tssb-heldout.jsonl`, `target.jsonl`, and `manifest.json`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use qd_lang::{LangId, language_from_path};
use serde_json::{Value, json};

use crate::blake2b::Keyed;
use crate::convert_code::{RepoLicence, read_cache, repo_licence};
use crate::decisions;
use crate::files;
use crate::heldout::check_held_out_path;
use crate::pyunicode;
use crate::sha256::{Sha256, sha256_hex};

pub const SCHEMA: &str = "qd-tssb-heldout/v1";
pub const SCORING_PROTOCOL_VERSION: &str = "tssb-scoring/v1";
pub const DEFAULT_SEED: u64 = 20261006;
pub const DEFAULT_MAX_ROWS: usize = 500;
pub const CONTAINMENT_N: usize = 8;
pub const CONTAINMENT_THRESHOLD: f64 = 0.5;
const ZERO_SHA256: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Inputs to `qd-prep tssb-heldout`.
#[derive(Clone, Debug)]
pub struct Inputs<'a> {
    pub input: &'a Path,
    pub input_sha256: &'a str,
    pub licence_cache: &'a Path,
    pub licence_cache_sha256: &'a str,
    pub train_repos: Option<&'a Path>,
    pub train_texts: Option<&'a Path>,
    pub seed: u64,
    pub max_rows: usize,
    pub out_dir: &'a Path,
}

#[derive(Clone, Debug)]
struct CandidateRow {
    project: String,
    project_url: String,
    commit_sha: String,
    parent_sha: String,
    file_path: String,
    sstub_pattern: String,
    before: String,
    after: String,
    diff: String,
    licence: String,
    selection_hash: String,
}

/// Validate a 64-char lowercase hex SHA-256 pin and refuse all-zero placeholders.
pub fn validate_sha256_pin(pin: &str, label: &str) -> Result<String, String> {
    let lower = pin.to_ascii_lowercase();
    if lower.len() != 64
        || !lower
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(format!(
            "{label}: sha256 pin {pin:?} must be 64 lowercase hex characters"
        ));
    }
    if lower == ZERO_SHA256 {
        return Err(format!(
            "{label}: all-zero sha256 placeholder is refused; pin the real digest"
        ));
    }
    Ok(lower)
}

/// Stream-hash a file on disk to lowercase hex SHA-256.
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
    Ok(hasher.hex())
}

/// Normalize a GitHub `project_url` (or `owner/repo` string) into `owner/repo`.
pub fn normalize_repo_key(project_url: &str, project_fallback: &str) -> String {
    let raw = project_url
        .trim()
        .trim_end_matches('/')
        .trim_end_matches(".git");
    if let Some(rest) = raw
        .strip_prefix("https://github.com/")
        .or_else(|| raw.strip_prefix("http://github.com/"))
        .or_else(|| raw.strip_prefix("github.com/"))
    {
        let mut parts = rest.split('/').filter(|s| !s.is_empty());
        if let (Some(owner), Some(repo)) = (parts.next(), parts.next()) {
            return format!("{owner}/{repo}");
        }
    }
    if raw.contains('/') && !raw.contains("://") {
        return raw.to_owned();
    }
    project_fallback.trim().to_owned()
}

fn require_bool(v: &Value, key: &str, where_: &str) -> Result<bool, String> {
    v.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| format!("{where_}: missing or non-bool {key:?}"))
}

fn require_str<'a>(v: &'a Value, key: &str, where_: &str) -> Result<&'a str, String> {
    v.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{where_}: missing or non-string {key:?}"))
}

fn word_ngrams(text: &str, n: usize) -> HashSet<u64> {
    let lowered = pyunicode::lower(text);
    let words = pyunicode::words(&lowered);
    if words.len() < n {
        return HashSet::new();
    }
    let keyed = Keyed::new(b"", 8).expect("valid blake2b params");
    let mut out = HashSet::with_capacity(words.len() - n + 1);
    let mut buf = String::new();
    for win in words.windows(n) {
        buf.clear();
        for (i, w) in win.iter().enumerate() {
            if i > 0 {
                buf.push(' ');
            }
            buf.push_str(w);
        }
        out.insert(keyed.u64_be(buf.as_bytes()).expect("blake2b u64_be"));
    }
    out
}

fn is_contained_in_train(text: &str, train_ngrams: &HashSet<u64>) -> bool {
    if train_ngrams.is_empty() {
        return false;
    }
    let row_ngrams = word_ngrams(text, CONTAINMENT_N);
    if row_ngrams.is_empty() {
        return false;
    }
    let shared = row_ngrams
        .iter()
        .filter(|h| train_ngrams.contains(h))
        .count();
    (shared as f64) / (row_ngrams.len() as f64) >= CONTAINMENT_THRESHOLD
}

fn load_train_repos(path: &Path) -> Result<BTreeSet<String>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = BTreeSet::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            out.insert(normalize_repo_key(trimmed, trimmed).to_ascii_lowercase());
        }
    }
    Ok(out)
}

fn load_train_ngrams(path: &Path) -> Result<HashSet<u64>, String> {
    let mut out = HashSet::new();
    let _ = decisions::for_lines(path, decisions::Role::Reference, |n, r| {
        let what = format!("train texts line {n}");
        let text = decisions::get_str(&r, "text", &what)?;
        out.extend(word_ngrams(text, CONTAINMENT_N));
        Ok(())
    })?;
    Ok(out)
}

fn for_each_input_line<F>(path: &Path, mut on_line: F) -> Result<(), String>
where
    F: FnMut(usize, &str) -> Result<(), String>,
{
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if name.ends_with(".zip") {
        let list = Command::new("unzip")
            .args(["-Z1"])
            .arg(path)
            .output()
            .map_err(|e| format!("unzip -Z1 {}: {e}", path.display()))?;
        if !list.status.success() {
            return Err(format!(
                "unzip -Z1 {} failed: {}",
                path.display(),
                String::from_utf8_lossy(&list.stderr)
            ));
        }
        let mut members: Vec<String> = String::from_utf8_lossy(&list.stdout)
            .lines()
            .map(str::trim)
            .filter(|m| m.ends_with(".jsonl") || m.ends_with(".jsonl.gz"))
            .map(ToOwned::to_owned)
            .collect();
        members.sort();
        let mut line_no = 0usize;
        for member in members {
            let mut unzip = Command::new("unzip")
                .args(["-p"])
                .arg(path)
                .arg(&member)
                .stdout(Stdio::piped())
                .spawn()
                .map_err(|e| format!("unzip -p {} {member}: {e}", path.display()))?;
            if member.ends_with(".jsonl.gz") {
                let unzip_out = unzip
                    .stdout
                    .take()
                    .ok_or_else(|| format!("unzip -p {member}: missing stdout"))?;
                let mut gzip = Command::new("gzip")
                    .arg("-dc")
                    .stdin(Stdio::from(unzip_out))
                    .stdout(Stdio::piped())
                    .spawn()
                    .map_err(|e| format!("gzip -dc {member}: {e}"))?;
                let stdout = gzip
                    .stdout
                    .take()
                    .ok_or_else(|| format!("gzip -dc {member}: missing stdout"))?;
                let reader = BufReader::new(stdout);
                for line in reader.lines() {
                    let line = line.map_err(|e| format!("{member}: {e}"))?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    line_no += 1;
                    on_line(line_no, &line)?;
                }
                let gz_status = gzip.wait().map_err(|e| format!("gzip -dc {member}: {e}"))?;
                let uz_status = unzip
                    .wait()
                    .map_err(|e| format!("unzip -p {member}: {e}"))?;
                if !uz_status.success() || !gz_status.success() {
                    return Err(format!("streaming {member} from {} failed", path.display()));
                }
            } else {
                let stdout = unzip
                    .stdout
                    .take()
                    .ok_or_else(|| format!("unzip -p {member}: missing stdout"))?;
                let reader = BufReader::new(stdout);
                for line in reader.lines() {
                    let line = line.map_err(|e| format!("{member}: {e}"))?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    line_no += 1;
                    on_line(line_no, &line)?;
                }
                let uz_status = unzip
                    .wait()
                    .map_err(|e| format!("unzip -p {member}: {e}"))?;
                if !uz_status.success() {
                    return Err(format!("unzip -p {} {member} failed", path.display()));
                }
            }
        }
        return Ok(());
    }
    if name.ends_with(".gz") {
        let mut gzip = Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("gzip -dc {}: {e}", path.display()))?;
        let stdout = gzip
            .stdout
            .take()
            .ok_or_else(|| format!("gzip -dc {}: missing stdout", path.display()))?;
        let reader = BufReader::new(stdout);
        for (idx, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| format!("{}: {e}", path.display()))?;
            if line.trim().is_empty() {
                continue;
            }
            on_line(idx + 1, &line)?;
        }
        let status = gzip
            .wait()
            .map_err(|e| format!("gzip -dc {}: {e}", path.display()))?;
        if !status.success() {
            return Err(format!("gzip -dc {} failed", path.display()));
        }
        return Ok(());
    }

    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("{}: {e}", path.display()))?;
        if line.trim().is_empty() {
            continue;
        }
        on_line(idx + 1, &line)?;
    }
    Ok(())
}

/// Build the TSSB-3M held-out dataset and manifest atomically into `inputs.out_dir`.
pub fn run(inputs: &Inputs<'_>) -> Result<String, String> {
    if inputs.max_rows == 0 {
        return Err("--max-rows must be at least 1".into());
    }
    check_held_out_path(inputs.out_dir).map_err(|e| format!("--out-dir: {e}"))?;
    if inputs.out_dir.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            inputs.out_dir.display()
        ));
    }

    let expected_input_sha = validate_sha256_pin(inputs.input_sha256, "--input-sha256")?;
    let expected_cache_sha =
        validate_sha256_pin(inputs.licence_cache_sha256, "--licence-cache-sha256")?;

    let actual_input_sha = sha256_file(inputs.input)?;
    if actual_input_sha != expected_input_sha {
        return Err(format!(
            "{}: sha256 mismatch: expected {expected_input_sha}, got {actual_input_sha}",
            inputs.input.display()
        ));
    }

    let (licence_map, _cache_meta): (BTreeMap<String, RepoLicence>, _) =
        read_cache(inputs.licence_cache, &expected_cache_sha)?;
    let train_repos = match inputs.train_repos {
        Some(p) => load_train_repos(p)?,
        None => BTreeSet::new(),
    };
    let train_ngrams = match inputs.train_texts {
        Some(p) => load_train_ngrams(p)?,
        None => HashSet::new(),
    };

    let mut total_rows = 0usize;
    let mut step1_removed: BTreeMap<String, usize> = BTreeMap::new();
    let mut step2_removed: BTreeMap<String, usize> = BTreeMap::new();
    let mut step3_removed: BTreeMap<String, usize> = BTreeMap::new();
    let mut step4_removed: BTreeMap<String, usize> = BTreeMap::new();
    let mut per_project: BTreeMap<String, CandidateRow> = BTreeMap::new();
    let mut step5_removed_duplicate_project = 0usize;

    for_each_input_line(inputs.input, |line_no, raw| {
        total_rows += 1;
        let where_ = format!("tssb row {line_no}");
        let v: Value =
            serde_json::from_str(raw).map_err(|e| format!("{where_}: invalid json: {e}"))?;

        // Step 1: Row filter (missing or non-bool is an error, not a skip).
        let likely_bug = require_bool(&v, "likely_bug", &where_)?;
        let comodified = require_bool(&v, "comodified", &where_)?;
        let in_function = require_bool(&v, "in_function", &where_)?;
        if !likely_bug {
            *step1_removed.entry("likely_bug_false".into()).or_default() += 1;
            return Ok(());
        }
        if comodified {
            *step1_removed.entry("comodified_true".into()).or_default() += 1;
            return Ok(());
        }
        if !in_function {
            *step1_removed.entry("in_function_false".into()).or_default() += 1;
            return Ok(());
        }

        // Step 2: Language filter (.py + qd_lang admission).
        let file_path = require_str(&v, "file_path", &where_)?;
        if !file_path.ends_with(".py") {
            *step2_removed.entry("not_py_extension".into()).or_default() += 1;
            return Ok(());
        }
        if language_from_path(file_path) != Some(LangId::Python) {
            *step2_removed.entry("qd_lang_refused".into()).or_default() += 1;
            return Ok(());
        }

        // Step 3: Project licence gate.
        let project = require_str(&v, "project", &where_)?;
        let project_url = require_str(&v, "project_url", &where_)?;
        let repo_key = normalize_repo_key(project_url, project);
        let licence = match repo_licence(&licence_map, &repo_key) {
            Ok(lic) => lic,
            Err(reason) => {
                *step3_removed.entry(reason).or_default() += 1;
                return Ok(());
            }
        };

        // Step 4: Train-side decontamination (repo + 8-gram containment on before/after).
        if train_repos.contains(&repo_key.to_ascii_lowercase()) {
            *step4_removed
                .entry("train_repo_overlap".into())
                .or_default() += 1;
            return Ok(());
        }
        let before = require_str(&v, "before", &where_)?;
        let after = require_str(&v, "after", &where_)?;
        if is_contained_in_train(before, &train_ngrams) {
            *step4_removed
                .entry("word_8gram_contained_before".into())
                .or_default() += 1;
            return Ok(());
        }
        if is_contained_in_train(after, &train_ngrams) {
            *step4_removed
                .entry("word_8gram_contained_after".into())
                .or_default() += 1;
            return Ok(());
        }

        let commit_sha = require_str(&v, "commit_sha", &where_)?;
        let parent_sha = require_str(&v, "parent_sha", &where_)?;
        let sstub_pattern = require_str(&v, "sstub_pattern", &where_)?;
        let diff = require_str(&v, "diff", &where_)?;

        // Step 5: One row per project by smallest sha256(seed|project|commit_sha|file_path).
        let sel_input = format!("{}|{project}|{commit_sha}|{file_path}", inputs.seed);
        let selection_hash = sha256_hex(sel_input.as_bytes());
        let cand = CandidateRow {
            project: project.to_owned(),
            project_url: project_url.to_owned(),
            commit_sha: commit_sha.to_owned(),
            parent_sha: parent_sha.to_owned(),
            file_path: file_path.to_owned(),
            sstub_pattern: sstub_pattern.to_owned(),
            before: before.to_owned(),
            after: after.to_owned(),
            diff: diff.to_owned(),
            licence,
            selection_hash,
        };
        match per_project.get_mut(&repo_key) {
            Some(existing) => {
                step5_removed_duplicate_project += 1;
                if cand.selection_hash < existing.selection_hash {
                    *existing = cand;
                }
            }
            None => {
                per_project.insert(repo_key, cand);
            }
        }
        Ok(())
    })?;

    // Step 6: Rank surviving projects by sha256(seed|project_url) and keep first max_rows.
    let mut ranked: Vec<(String, CandidateRow)> = per_project
        .into_values()
        .map(|row| {
            let rank_key = sha256_hex(format!("{}|{}", inputs.seed, row.project_url).as_bytes());
            (rank_key, row)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0));

    let step6_removed_over_cap = ranked.len().saturating_sub(inputs.max_rows);
    ranked.truncate(inputs.max_rows);

    let mut heldout_bytes = Vec::new();
    let mut target_bytes = Vec::new();
    let mut survivors_per_pattern: BTreeMap<String, usize> = BTreeMap::new();
    for (project_rank_hash, row) in &ranked {
        *survivors_per_pattern
            .entry(row.sstub_pattern.clone())
            .or_default() += 1;
        let row_id = format!("tssb:{}:{}", row.commit_sha, &row.selection_hash[..12]);
        let rendered_row = json!({
            "row_id": row_id,
            "scoring_protocol": SCORING_PROTOCOL_VERSION,
            "project": row.project,
            "project_url": row.project_url,
            "commit_sha": row.commit_sha,
            "parent_sha": row.parent_sha,
            "file_path": row.file_path,
            "sstub_pattern": row.sstub_pattern,
            "licence": row.licence,
            "selection_hash": row.selection_hash,
            "project_rank_hash": project_rank_hash,
            "pre_fix_context": row.before,
            "post_fix_reference": row.after,
            "bug_present": true,
        });
        heldout_bytes.extend_from_slice(
            serde_json::to_string(&rendered_row)
                .map_err(|e| format!("serialize row: {e}"))?
                .as_bytes(),
        );
        heldout_bytes.push(b'\n');

        let target_row = json!({
            "id": row_id,
            "text": format!("{}\n{}\n{}", row.before, row.after, row.diff),
        });
        target_bytes.extend_from_slice(
            serde_json::to_string(&target_row)
                .map_err(|e| format!("serialize target row: {e}"))?
                .as_bytes(),
        );
        target_bytes.push(b'\n');
    }

    let heldout_sha256 = sha256_hex(&heldout_bytes);
    let target_sha256 = sha256_hex(&target_bytes);
    let manifest = json!({
        "schema": SCHEMA,
        "tool": "qd-prep tssb-heldout",
        "tool_version": env!("CARGO_PKG_VERSION"),
        "scoring_protocol": {
            "version": SCORING_PROTOCOL_VERSION,
            "context_field": "pre_fix_context",
            "diff_markers_excluded": true,
            "label_field": "bug_present",
            "stratification_field": "sstub_pattern"
        },
        "seed": inputs.seed,
        "max_rows": inputs.max_rows,
        "inputs": {
            "source_path": inputs.input.display().to_string(),
            "source_sha256": actual_input_sha,
            "licence_cache_sha256": expected_cache_sha,
            "train_repos_provided": inputs.train_repos.is_some(),
            "train_texts_provided": inputs.train_texts.is_some(),
        },
        "outputs": {
            "heldout_file": "tssb-heldout.jsonl",
            "heldout_sha256": heldout_sha256,
            "target_file": "target.jsonl",
            "target_sha256": target_sha256,
        },
        "counts": {
            "total_rows_read": total_rows,
            "step1_row_filter_removed": step1_removed,
            "step2_language_removed": step2_removed,
            "step3_licence_removed": step3_removed,
            "step4_decontam_removed": step4_removed,
            "step5_per_project_removed": step5_removed_duplicate_project,
            "step6_cap_removed": step6_removed_over_cap,
            "survivors": ranked.len(),
            "distinct_projects": ranked.len(),
            "survivors_per_sstub_pattern": survivors_per_pattern,
        },
        "caveats": [
            "Pretraining exposure is assumed: TSSB-3M commits predate 2022.",
            "Project licence reflects today's detected default-branch licence, not the licence at the commit."
        ]
    });
    let mut manifest_bytes =
        serde_json::to_vec_pretty(&manifest).map_err(|e| format!("serialize manifest: {e}"))?;
    manifest_bytes.push(b'\n');

    if let Some(parent) = inputs.out_dir.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    files::write_new_dir(inputs.out_dir, |partial| {
        files::write_synced_new(&partial.join("tssb-heldout.jsonl"), &heldout_bytes)?;
        files::write_synced_new(&partial.join("target.jsonl"), &target_bytes)?;
        files::write_synced_new(&partial.join("manifest.json"), &manifest_bytes)?;
        Ok(())
    })?;

    let real_out = PathBuf::from(inputs.out_dir);
    Ok(format!(
        "tssb-heldout: survivors={} sha256={} -> {}",
        ranked.len(),
        heldout_sha256,
        real_out.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("qd-tssb-{tag}-{}", std::process::id()));
        if d.exists() {
            fs::remove_dir_all(&d).unwrap();
        }
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_cache(dir: &Path, entries: &[Value]) -> (PathBuf, String) {
        let path = dir.join("licence_cache.jsonl");
        let mut body = String::new();
        for e in entries {
            body.push_str(&serde_json::to_string(e).unwrap());
            body.push('\n');
        }
        fs::write(&path, body.as_bytes()).unwrap();
        let sha = sha256_hex(body.as_bytes());
        (path, sha)
    }

    fn sample_row(
        project: &str,
        url: &str,
        commit: &str,
        file_path: &str,
        pattern: &str,
        before: &str,
        after: &str,
    ) -> Value {
        json!({
            "project": project,
            "project_url": url,
            "commit_sha": commit,
            "parent_sha": "0000000000000000000000000000000000000001",
            "file_path": file_path,
            "likely_bug": true,
            "comodified": false,
            "in_function": true,
            "before": before,
            "after": after,
            "diff": format!("-{before}\n+{after}"),
            "sstub_pattern": pattern,
        })
    }

    #[test]
    fn refuses_zero_sha256_placeholder_and_non_heldout_output_dir() {
        let dir = scratch("refuse-zero");
        let input = dir.join("tssb.jsonl");
        fs::write(&input, "{}\n").unwrap();
        let (cache, cache_sha) = write_cache(&dir, &[]);

        let bad_out = dir.join("regular_out");
        let err = run(&Inputs {
            input: &input,
            input_sha256: ZERO_SHA256,
            licence_cache: &cache,
            licence_cache_sha256: &cache_sha,
            train_repos: None,
            train_texts: None,
            seed: DEFAULT_SEED,
            max_rows: 10,
            out_dir: &bad_out,
        })
        .unwrap_err();
        assert!(err.contains("--out-dir"), "{err}");

        let heldout_out = dir.join("heldout/tssb-v1");
        let err = run(&Inputs {
            input: &input,
            input_sha256: ZERO_SHA256,
            licence_cache: &cache,
            licence_cache_sha256: &cache_sha,
            train_repos: None,
            train_texts: None,
            seed: DEFAULT_SEED,
            max_rows: 10,
            out_dir: &heldout_out,
        })
        .unwrap_err();
        assert!(err.contains("all-zero sha256 placeholder"), "{err}");
    }

    #[test]
    fn missing_or_non_bool_filter_field_is_error_not_skip() {
        let dir = scratch("bad-bool");
        let input = dir.join("tssb.jsonl");
        let body = format!(
            "{}\n",
            json!({"likely_bug": "yes", "comodified": false, "in_function": true})
        );
        fs::write(&input, body.as_bytes()).unwrap();
        let input_sha = sha256_hex(body.as_bytes());
        let (cache, cache_sha) = write_cache(&dir, &[]);
        let out_dir = dir.join("heldout/out");

        let err = run(&Inputs {
            input: &input,
            input_sha256: &input_sha,
            licence_cache: &cache,
            licence_cache_sha256: &cache_sha,
            train_repos: None,
            train_texts: None,
            seed: DEFAULT_SEED,
            max_rows: 10,
            out_dir: &out_dir,
        })
        .unwrap_err();
        assert!(err.contains("missing or non-bool \"likely_bug\""), "{err}");
    }

    #[test]
    fn six_step_pipeline_filters_decontaminates_and_is_byte_deterministic() {
        let dir = scratch("pipeline");
        let rows = vec![
            // Kept (org/alpha, 2 rows -> 1 kept by smallest selection hash)
            sample_row(
                "org/alpha",
                "https://github.com/org/alpha",
                "aaaa1111",
                "src/ring.py",
                "CHANGE_BINARY_OPERATOR",
                "def check(idx, cap):\n    return idx < cap\n",
                "def check(idx, cap):\n    return idx <= cap\n",
            ),
            sample_row(
                "org/alpha",
                "https://github.com/org/alpha",
                "aaaa2222",
                "src/other.py",
                "WRONG_FUNCTION_NAME",
                "def parse(buf):\n    return buf.strip()\n",
                "def parse(buf):\n    return buf.rstrip()\n",
            ),
            // Kept (org/beta)
            sample_row(
                "org/beta",
                "https://github.com/org/beta",
                "bbbb1111",
                "pkg/math.py",
                "CHANGE_UNARY_OPERATOR",
                "def invert(flag):\n    return flag\n",
                "def invert(flag):\n    return not flag\n",
            ),
            // Dropped step 2 (not .py)
            sample_row(
                "org/alpha",
                "https://github.com/org/alpha",
                "cccc1111",
                "src/main.rs",
                "CHANGE_BINARY_OPERATOR",
                "fn a() {}",
                "fn b() {}",
            ),
            // Dropped step 3 (copyleft licence)
            sample_row(
                "org/gpl",
                "https://github.com/org/gpl",
                "dddd1111",
                "src/gpl.py",
                "CHANGE_BINARY_OPERATOR",
                "def g(x):\n    return x > 0\n",
                "def g(x):\n    return x >= 0\n",
            ),
            // Dropped step 4 (train repo overlap)
            sample_row(
                "org/trainrepo",
                "https://github.com/org/trainrepo",
                "eeee1111",
                "src/tr.py",
                "CHANGE_BINARY_OPERATOR",
                "def t(x):\n    return x == 0\n",
                "def t(x):\n    return x != 0\n",
            ),
            // Dropped step 4 (word 8-gram containment)
            sample_row(
                "org/contaminated",
                "https://github.com/org/contaminated",
                "ffff1111",
                "src/leak.py",
                "CHANGE_BINARY_OPERATOR",
                "def leaked_training_snippet_for_containment_check(alpha, beta, gamma, delta):\n    return alpha + beta + gamma + delta\n",
                "def leaked_training_snippet_for_containment_check(alpha, beta, gamma, delta):\n    return alpha + beta + gamma - delta\n",
            ),
        ];

        let input = dir.join("tssb.jsonl");
        let mut body = String::new();
        for r in &rows {
            body.push_str(&serde_json::to_string(r).unwrap());
            body.push('\n');
        }
        fs::write(&input, body.as_bytes()).unwrap();
        let input_sha = sha256_hex(body.as_bytes());

        let (cache, cache_sha) = write_cache(
            &dir,
            &[
                json!({"repo": "org/alpha", "status": "found", "key": "mit"}),
                json!({"repo": "org/beta", "status": "found", "key": "apache-2.0"}),
                json!({"repo": "org/gpl", "status": "found", "key": "gpl-3.0"}),
                json!({"repo": "org/trainrepo", "status": "found", "key": "mit"}),
                json!({"repo": "org/contaminated", "status": "found", "key": "mit"}),
            ],
        );

        let train_repos = dir.join("train_repos.txt");
        fs::write(&train_repos, "https://github.com/org/trainrepo\n").unwrap();

        let train_texts = dir.join("train_texts.jsonl");
        fs::write(
            &train_texts,
            format!(
                "{}\n",
                json!({
                    "id": "tr-1",
                    "text": "def leaked_training_snippet_for_containment_check(alpha, beta, gamma, delta): return alpha + beta + gamma + delta"
                })
            ),
        )
        .unwrap();

        let out1 = dir.join("heldout/run1");
        let out2 = dir.join("heldout/run2");
        for out in [&out1, &out2] {
            run(&Inputs {
                input: &input,
                input_sha256: &input_sha,
                licence_cache: &cache,
                licence_cache_sha256: &cache_sha,
                train_repos: Some(&train_repos),
                train_texts: Some(&train_texts),
                seed: DEFAULT_SEED,
                max_rows: DEFAULT_MAX_ROWS,
                out_dir: out,
            })
            .unwrap();
        }

        let b1 = fs::read(out1.join("tssb-heldout.jsonl")).unwrap();
        let b2 = fs::read(out2.join("tssb-heldout.jsonl")).unwrap();
        assert_eq!(b1, b2, "output must be byte-identical across runs");

        let manifest: Value =
            serde_json::from_slice(&fs::read(out1.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["schema"], SCHEMA);
        assert_eq!(
            manifest["scoring_protocol"]["version"],
            SCORING_PROTOCOL_VERSION
        );
        assert_eq!(manifest["counts"]["survivors"], 2);
        assert_eq!(
            manifest["counts"]["step2_language_removed"]["not_py_extension"],
            1
        );
        assert_eq!(
            manifest["counts"]["step4_decontam_removed"]["train_repo_overlap"],
            1
        );
        assert_eq!(
            manifest["counts"]["step4_decontam_removed"]["word_8gram_contained_before"],
            1
        );
        assert_eq!(manifest["counts"]["step5_per_project_removed"], 1);
    }
}
