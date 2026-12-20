//! `qd-prep tssb-heldout`: deterministic held-out natural-bug builder for Zenodo TSSB-3M,
//! implementing steps 1-6 and the fixed scoring-protocol rendering of
//! `campaign/natural-bug-tssb-heldout-preregistered.json`.
//!
//! Selection order (each removal counted by reason in `report.json`; no step is relaxed to
//! reach the 500-project cap):
//! 1. Strict boolean row filter: `likely_bug == true && comodified == false && in_function == true`.
//!    A row missing any of those keys or carrying a non-bool value is an error, not a skip.
//! 2. Language admission: `file_path` ends in `.py` and is admitted by `qd_lang::language_from_path`.
//! 3. Project licence: looked up in the `csn_licences.py`-format licence cache; admitted only when
//!    `status == "found"` and `convert_licence::gate` admits the key.
//! 4. Train-side decontamination:
//!    - project repository (`owner/repo`) in any v6 train pool's repository exclusion list -> dropped;
//!    - word 8-gram containment (threshold 0.5, identical to `crate::containment`) of `before` or
//!      `after` against any v6 train pool text -> dropped.
//! 5. One row per project: within each `project_url`, keep the row with the smallest
//!    `sha256("{seed}|{project}|{commit_sha}|{file_path}")` (default seed `20261006`).
//! 6. Size cap: rank surviving projects by `sha256("{seed}|{project_url}")` and keep the first
//!    `max_projects` (default `500`).
//!
//! Scoring-protocol rendering (`AUDIT/span-in-diff.md`): each emitted row carries
//! `rendered_context` containing the post-fix-reverted (`before`) code without diff `+`/`-`
//! markers so the buggy span is not leaked by diff syntax, and `mutation_class: null`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use qd_lang::{LangId, language_from_path};
use serde_json::{Value, json};

use crate::blake2b::Keyed;
use crate::convert_code::{RepoLicence, repo_licence};
use crate::decisions;
use crate::files;
use crate::heldout::check_held_out_path;
use crate::pyunicode;
use crate::sha256::sha256_hex;

pub const SCHEMA: &str = "qd-tssb-heldout/v1";
pub const SCORING_PROTOCOL_VERSION: &str = "tssb-heldout-scoring/v1";
pub const DEFAULT_SEED: u64 = 20261006;
pub const DEFAULT_MAX_PROJECTS: usize = 500;
pub const CONTAINMENT_N: usize = 8;
pub const CONTAINMENT_THRESHOLD: f64 = 0.5;
const MAX_LINE_BYTES: usize = 8 << 20;

/// Inputs to [`run`].
pub struct Inputs<'a> {
    /// Path to the TSSB-3M archive (`.zip` with `*.jsonl.gz` members, `.jsonl.gz`, or `.jsonl`).
    pub input: &'a Path,
    /// `csn_licences.py`-format JSONL licence cache (`{"repo", "status", "key"}`).
    pub licence_cache: &'a Path,
    /// Optional newline-delimited (or JSON array) files naming excluded v6 train repositories
    /// (`owner/repo`).
    pub train_repos: &'a [PathBuf],
    /// Optional v6 train pool `.jsonl` files for word 8-gram containment decontamination.
    pub train_pools: &'a [PathBuf],
    /// Deterministic selection seed (default `20261006`).
    pub seed: u64,
    /// Maximum surviving projects to keep (default `500`).
    pub max_projects: usize,
    /// Output directory; refused unless it carries a held-out path marker.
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
    licence: String,
    before: String,
    after: String,
    selection_hash: String,
    project_rank_hash: String,
}

/// Normalize a GitHub project URL or `owner/repo` string into canonical `owner/repo`.
pub fn normalize_repo_name(project_url: &str, project_field: &str) -> String {
    let trimmed = project_url
        .trim()
        .trim_end_matches('/')
        .trim_end_matches(".git");
    if let Some(idx) = trimmed.find("github.com/") {
        let rest = &trimmed[idx + "github.com/".len()..];
        let mut parts = rest.split('/').filter(|p| !p.is_empty());
        if let (Some(owner), Some(repo)) = (parts.next(), parts.next()) {
            return format!("{owner}/{repo}");
        }
    }
    project_field.trim().to_owned()
}

/// Render a TSSB-3M row for scoring without diff `+`/`-` markers (`AUDIT/span-in-diff.md`).
///
/// Uses the post-fix-reverted (`before`) code snippet so the answer is never leaked by diff
/// hunk markers, and strips any accidental leading unified-diff prefix lines.
pub fn render_post_fix_reverted(file_path: &str, before: &str) -> String {
    let cleaned: Vec<&str> = before
        .lines()
        .filter(|line| {
            !line.starts_with("diff --git ")
                && !line.starts_with("--- ")
                && !line.starts_with("+++ ")
                && !line.starts_with("@@ ")
        })
        .collect();
    format!("// file: {file_path}\n{}", cleaned.join("\n"))
}

/// Extract distinct word `n`-gram hashes matching `crate::containment` (`\w+` + `lower()` +
/// `blake2b(digest_size=8)`).
pub fn word_ngram_hashes(text: &str, n: usize) -> HashSet<u64> {
    if n == 0 {
        return HashSet::new();
    }
    let lowered = pyunicode::lower(text);
    let words = pyunicode::words(&lowered);
    if words.len() < n {
        return HashSet::new();
    }
    let hasher = Keyed::new(&[], 8).expect("8-byte blake2b digest is valid");
    let mut out = HashSet::with_capacity(words.len() - n + 1);
    let mut buf = String::new();
    for window in words.windows(n) {
        buf.clear();
        for (idx, word) in window.iter().enumerate() {
            if idx > 0 {
                buf.push(' ');
            }
            buf.push_str(word);
        }
        let h = hasher
            .u64_be(buf.as_bytes())
            .expect("8-byte blake2b digest is valid");
        out.insert(h);
    }
    out
}

/// Returns `true` when `train_ngrams` contains at least `threshold` of `candidate_text`'s
/// distinct word `CONTAINMENT_N`-grams.
pub fn is_contained_in_train(
    candidate_text: &str,
    train_ngrams: &HashSet<u64>,
    threshold: f64,
) -> bool {
    if train_ngrams.is_empty() {
        return false;
    }
    let cand = word_ngram_hashes(candidate_text, CONTAINMENT_N);
    if cand.is_empty() {
        return false;
    }
    let shared = cand.iter().filter(|h| train_ngrams.contains(*h)).count();
    (shared as f64) / (cand.len() as f64) >= threshold
}

fn read_licence_cache(path: &Path) -> Result<BTreeMap<String, RepoLicence>, String> {
    let mut out = BTreeMap::new();
    decisions::for_lines(path, decisions::Role::Reference, |n, r| {
        let what = format!("licence cache line {n}");
        let repo = decisions::get_str(&r, "repo", &what)?.to_owned();
        let lic = match decisions::get_str(&r, "status", &what)? {
            "found" => RepoLicence::Found(
                r.get("key")
                    .or_else(|| r.get("licence"))
                    .or_else(|| r.get("spdx_id"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
            ),
            "not_found" => RepoLicence::NotFound,
            "no_licence" => RepoLicence::NoLicence,
            "error" => RepoLicence::LookupError,
            s => return Err(format!("{what}: unknown status {s:?}")),
        };
        if out.insert(repo, lic).is_some() {
            return Err(format!("{what}: duplicate repository entry"));
        }
        Ok(())
    })?;
    Ok(out)
}

fn read_train_repos(paths: &[PathBuf]) -> Result<BTreeSet<String>, String> {
    let mut repos = BTreeSet::new();
    for path in paths {
        let bytes = files::read_bounded(path, files::MAX_RECORD_BYTES, "train repos")?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| format!("train repos {}: {e}", path.display()))?;
        let trimmed = text.trim();
        if trimmed.starts_with('[') || trimmed.starts_with('{') {
            let v: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("train repos {}: {e}", path.display()))?;
            if let Some(arr) = v.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        let norm = normalize_repo_name(s, s);
                        if !norm.is_empty() {
                            repos.insert(norm.to_ascii_lowercase());
                        }
                    }
                }
            } else if let Some(arr) = v.get("repositories").and_then(Value::as_array) {
                for item in arr {
                    if item.get("split").and_then(Value::as_str) == Some("heldout") {
                        continue;
                    }
                    if let Some(s) = item
                        .get("repo")
                        .or_else(|| item.get("name"))
                        .and_then(Value::as_str)
                    {
                        repos.insert(normalize_repo_name(s, s).to_ascii_lowercase());
                    }
                }
            }
        } else {
            for line in text.lines() {
                let s = line.trim();
                if !s.is_empty() && !s.starts_with('#') {
                    repos.insert(normalize_repo_name(s, s).to_ascii_lowercase());
                }
            }
        }
    }
    Ok(repos)
}

fn read_train_pool_ngrams(paths: &[PathBuf]) -> Result<HashSet<u64>, String> {
    let mut ngrams = HashSet::new();
    for path in paths {
        let file =
            File::open(path).map_err(|e| format!("open train pool {}: {e}", path.display()))?;
        let reader = BufReader::new(file);
        for (idx, line) in reader.lines().enumerate() {
            let line =
                line.map_err(|e| format!("train pool {} line {}: {e}", path.display(), idx + 1))?;
            if line.trim().is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(&line)
                .map_err(|e| format!("train pool {} line {}: {e}", path.display(), idx + 1))?;
            for field in ["context", "text", "code", "before", "after"] {
                if let Some(s) = v.get(field).and_then(Value::as_str) {
                    ngrams.extend(word_ngram_hashes(s, CONTAINMENT_N));
                }
            }
        }
    }
    Ok(ngrams)
}

fn require_bool_field(row: &Value, key: &str, at: &str) -> Result<bool, String> {
    match row.get(key) {
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => Err(format!(
            "{at}: step 1 requires bool {key:?}, got {other} (error, not a skip)"
        )),
        None => Err(format!(
            "{at}: step 1 missing required bool key {key:?} (error, not a skip)"
        )),
    }
}

fn require_str_field<'a>(row: &'a Value, key: &str, at: &str) -> Result<&'a str, String> {
    row.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{at}: missing string key {key:?}"))
}

fn stream_input_rows<F>(path: &Path, mut on_row: F) -> Result<(), String>
where
    F: FnMut(usize, &Value) -> Result<(), String>,
{
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let mut row_num = 0usize;

    let mut read_lines = |reader: &mut dyn BufRead, label: &str| -> Result<(), String> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("{label}: {e}"))?;
            if n == 0 {
                break;
            }
            if line.len() > MAX_LINE_BYTES {
                return Err(format!(
                    "{label} row {}: line exceeds {MAX_LINE_BYTES} bytes",
                    row_num + 1
                ));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            row_num += 1;
            let v: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("{label} row {row_num}: invalid JSON: {e}"))?;
            on_row(row_num, &v)?;
        }
        Ok(())
    };

    if name.ends_with(".zip") {
        let list_out = Command::new("unzip")
            .args(["-Z1"])
            .arg(path)
            .output()
            .map_err(|e| format!("failed to list zip {}: {e}", path.display()))?;
        if !list_out.status.success() {
            return Err(format!(
                "unzip -Z1 {} failed: {}",
                path.display(),
                String::from_utf8_lossy(&list_out.stderr)
            ));
        }
        let mut members: Vec<String> = String::from_utf8_lossy(&list_out.stdout)
            .lines()
            .map(str::trim)
            .filter(|m| m.ends_with(".jsonl.gz") || m.ends_with(".jsonl"))
            .map(ToOwned::to_owned)
            .collect();
        members.sort();
        for member in members {
            let mut unzip_child = Command::new("unzip")
                .args(["-p"])
                .arg(path)
                .arg(&member)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("unzip -p {} {member}: {e}", path.display()))?;
            let unzip_stdout = unzip_child
                .stdout
                .take()
                .ok_or_else(|| format!("unzip -p {} {member}: no stdout", path.display()))?;
            if member.ends_with(".jsonl.gz") {
                let mut gz_child = Command::new("gzip")
                    .arg("-dc")
                    .stdin(Stdio::from(unzip_stdout))
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .map_err(|e| format!("gzip -dc {member}: {e}"))?;
                let gz_stdout = gz_child
                    .stdout
                    .take()
                    .ok_or_else(|| format!("gzip -dc {member}: no stdout"))?;
                let mut reader = BufReader::new(gz_stdout);
                let res = read_lines(&mut reader, &member);
                let gz_status = gz_child.wait().map_err(|e| format!("gzip wait: {e}"))?;
                let unzip_status = unzip_child.wait().map_err(|e| format!("unzip wait: {e}"))?;
                res?;
                if !unzip_status.success() {
                    return Err(format!(
                        "unzip -p {} {member} exited with {unzip_status}",
                        path.display()
                    ));
                }
                if !gz_status.success() {
                    return Err(format!("gzip -dc {member} exited with {gz_status}"));
                }
            } else {
                let mut reader = BufReader::new(unzip_stdout);
                let res = read_lines(&mut reader, &member);
                let unzip_status = unzip_child.wait().map_err(|e| format!("unzip wait: {e}"))?;
                res?;
                if !unzip_status.success() {
                    return Err(format!(
                        "unzip -p {} {member} exited with {unzip_status}",
                        path.display()
                    ));
                }
            }
        }
        Ok(())
    } else if name.ends_with(".jsonl.gz") || name.ends_with(".gz") {
        let mut gz_child = Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("gzip -dc {}: {e}", path.display()))?;
        let gz_stdout = gz_child
            .stdout
            .take()
            .ok_or_else(|| format!("gzip -dc {}: no stdout", path.display()))?;
        let mut reader = BufReader::new(gz_stdout);
        let res = read_lines(&mut reader, &path.display().to_string());
        let status = gz_child.wait().map_err(|e| format!("gzip wait: {e}"))?;
        res?;
        if !status.success() {
            return Err(format!("gzip -dc {} exited with {status}", path.display()));
        }
        Ok(())
    } else {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut reader = BufReader::new(file);
        read_lines(&mut reader, &path.display().to_string())
    }
}

/// Run `qd-prep tssb-heldout` and write `natural-bugs-tssb.jsonl` + `report.json` atomically.
pub fn run(io: &Inputs<'_>) -> Result<String, String> {
    check_held_out_path(io.out_dir).map_err(|e| format!("--out-dir: {e}"))?;
    if io.max_projects == 0 {
        return Err("--max-projects must be >= 1".into());
    }

    let licence_cache = read_licence_cache(io.licence_cache)?;
    let train_repos = read_train_repos(io.train_repos)?;
    let train_ngrams = read_train_pool_ngrams(io.train_pools)?;

    let mut offered = 0u64;
    let mut removed: BTreeMap<String, u64> = BTreeMap::new();
    let mut per_project: BTreeMap<String, CandidateRow> = BTreeMap::new();

    stream_input_rows(io.input, |row_num, row| {
        offered += 1;
        let at = format!("tssb row {row_num}");

        // Step 1: strict bool filter (missing or non-bool is an error, not a skip).
        let likely_bug = require_bool_field(row, "likely_bug", &at)?;
        let comodified = require_bool_field(row, "comodified", &at)?;
        let in_function = require_bool_field(row, "in_function", &at)?;
        if !likely_bug {
            *removed.entry("step1:not_likely_bug".into()).or_default() += 1;
            return Ok(());
        }
        if comodified {
            *removed.entry("step1:comodified".into()).or_default() += 1;
            return Ok(());
        }
        if !in_function {
            *removed.entry("step1:not_in_function".into()).or_default() += 1;
            return Ok(());
        }

        // Step 2: Language admission (.py + qd_lang::language_from_path).
        let file_path = require_str_field(row, "file_path", &at)?;
        if !file_path.ends_with(".py") || language_from_path(file_path) != Some(LangId::Python) {
            *removed
                .entry("step2:language_not_admitted".into())
                .or_default() += 1;
            return Ok(());
        }

        // Step 3: Project licence lookup via csn_licences cache + convert_licence::gate.
        let project = require_str_field(row, "project", &at)?;
        let project_url = require_str_field(row, "project_url", &at)?;
        let repo_name = normalize_repo_name(project_url, project);
        let licence_key = if licence_cache.contains_key(&repo_name) {
            repo_name.as_str()
        } else {
            project_url
        };
        let licence = match repo_licence(&licence_cache, licence_key) {
            Ok(id) => id,
            Err(reason) => {
                *removed.entry(format!("step3:{reason}")).or_default() += 1;
                return Ok(());
            }
        };

        // Step 4: Train-side decontamination (repo overlap + word 8-gram containment >= 0.5).
        if train_repos.contains(&repo_name.to_ascii_lowercase()) {
            *removed
                .entry("step4:train_repo_overlap".into())
                .or_default() += 1;
            return Ok(());
        }
        let before = require_str_field(row, "before", &at)?;
        let after = require_str_field(row, "after", &at)?;
        if is_contained_in_train(before, &train_ngrams, CONTAINMENT_THRESHOLD) {
            *removed
                .entry("step4:containment_before".into())
                .or_default() += 1;
            return Ok(());
        }
        if is_contained_in_train(after, &train_ngrams, CONTAINMENT_THRESHOLD) {
            *removed.entry("step4:containment_after".into()).or_default() += 1;
            return Ok(());
        }

        // Step 5: One row per project, smallest sha256("{seed}|{project}|{commit_sha}|{file_path}").
        let commit_sha = require_str_field(row, "commit_sha", &at)?;
        let parent_sha = require_str_field(row, "parent_sha", &at)?;
        let sstub_pattern = row
            .get("sstub_pattern")
            .and_then(Value::as_str)
            .unwrap_or("UNKNOWN");
        let sel_input = format!("{}|{project}|{commit_sha}|{file_path}", io.seed);
        let selection_hash = sha256_hex(sel_input.as_bytes());
        let rank_input = format!("{}|{project_url}", io.seed);
        let project_rank_hash = sha256_hex(rank_input.as_bytes());

        let candidate = CandidateRow {
            project: project.to_owned(),
            project_url: project_url.to_owned(),
            commit_sha: commit_sha.to_owned(),
            parent_sha: parent_sha.to_owned(),
            file_path: file_path.to_owned(),
            sstub_pattern: sstub_pattern.to_owned(),
            licence,
            before: before.to_owned(),
            after: after.to_owned(),
            selection_hash,
            project_rank_hash,
        };

        match per_project.get_mut(project_url) {
            Some(existing) => {
                *removed
                    .entry("step5:one_row_per_project".into())
                    .or_default() += 1;
                if candidate.selection_hash < existing.selection_hash {
                    *existing = candidate;
                }
            }
            None => {
                per_project.insert(project_url.to_owned(), candidate);
            }
        }
        Ok(())
    })?;

    // Step 6: Rank surviving projects by sha256("{seed}|{project_url}") and keep first max_projects.
    let mut survivors: Vec<CandidateRow> = per_project.into_values().collect();
    survivors.sort_by(|a, b| {
        a.project_rank_hash
            .cmp(&b.project_rank_hash)
            .then_with(|| a.project_url.cmp(&b.project_url))
    });
    if survivors.len() > io.max_projects {
        let dropped = (survivors.len() - io.max_projects) as u64;
        *removed.entry("step6:over_max_projects".into()).or_default() += dropped;
        survivors.truncate(io.max_projects);
    }

    let mut rows_jsonl = Vec::new();
    let mut by_pattern: BTreeMap<String, u64> = BTreeMap::new();
    for row in &survivors {
        *by_pattern.entry(row.sstub_pattern.clone()).or_default() += 1;
        let rendered_context = render_post_fix_reverted(&row.file_path, &row.before);
        let out_row = json!({
            "project": row.project,
            "project_url": row.project_url,
            "commit_sha": row.commit_sha,
            "parent_sha": row.parent_sha,
            "file_path": row.file_path,
            "sstub_pattern": row.sstub_pattern,
            "licence": row.licence,
            "selection_hash": row.selection_hash,
            "project_rank_hash": row.project_rank_hash,
            "before": row.before,
            "after": row.after,
            "rendered_context": rendered_context,
            "mutation_class": Value::Null,
        });
        serde_json::to_writer(&mut rows_jsonl, &out_row).map_err(|e| e.to_string())?;
        rows_jsonl.push(b'\n');
    }

    let rows_sha = sha256_hex(&rows_jsonl);
    let report = json!({
        "schema": SCHEMA,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "seed": io.seed,
        "max_projects": io.max_projects,
        "offered_rows": offered,
        "kept_rows": survivors.len(),
        "distinct_projects": survivors.len(),
        "removed_by_reason": removed,
        "survivors_per_sstub_pattern": by_pattern,
        "rows_sha256": rows_sha,
        "caveats": [
            "Pretraining exposure is assumed: TSSB-3M commits predate 2022.",
            "Project licence is today's detected default-branch licence, not the licence at commit time."
        ],
    });
    let mut report_bytes = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
    report_bytes.push(b'\n');

    files::write_new_dir(io.out_dir, |dir| {
        files::write_synced_new(&dir.join("natural-bugs-tssb.jsonl"), &rows_jsonl)?;
        files::write_synced_new(&dir.join("report.json"), &report_bytes)
    })?;

    Ok(format!(
        "qd-prep tssb-heldout: {} rows ({} distinct projects) from {} offered -> {}",
        survivors.len(),
        survivors.len(),
        offered,
        io.out_dir.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("qd-prep-tssb-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[allow(clippy::too_many_arguments)]
    fn row_json(
        project: &str,
        project_url: &str,
        commit_sha: &str,
        file_path: &str,
        before: &str,
        after: &str,
        likely_bug: Value,
        comodified: Value,
        in_function: Value,
    ) -> Value {
        json!({
            "project": project,
            "commit_sha": commit_sha,
            "parent_sha": "0000000000000000000000000000000000000000",
            "file_path": file_path,
            "project_url": project_url,
            "likely_bug": likely_bug,
            "comodified": comodified,
            "in_function": in_function,
            "diff": "-x = 1\n+x = 2\n",
            "before": before,
            "after": after,
            "sstub_pattern": "CHANGE_OPERATOR",
            "edit_script": "replace",
        })
    }

    #[test]
    fn steps_1_through_6_filter_decontaminate_dedupe_and_render_without_diff_markers() {
        let dir = temp_dir("steps");
        let input = dir.join("tssb.jsonl");
        let cache = dir.join("licences.jsonl");
        let train_repos = dir.join("train_repos.txt");
        let train_pool = dir.join("train_pool.jsonl");
        std::fs::create_dir_all(dir.join("heldout")).unwrap();
        let out_dir = dir.join("heldout/tssb-v1");

        let leaked_code = "def compute_total_price_for_order(items, tax_rate, discount_rate): return sum(items) * tax_rate";
        let rows = vec![
            // Kept project A row 1
            row_json(
                "org/alpha",
                "https://github.com/org/alpha",
                "aaaa1111",
                "src/calc.py",
                "def alpha_fn(x):\n    return x + 1\n",
                "def alpha_fn(x):\n    return x - 1\n",
                json!(true),
                json!(false),
                json!(true),
            ),
            // Same project A row 2 (deduped by step 5)
            row_json(
                "org/alpha",
                "https://github.com/org/alpha",
                "aaaa2222",
                "src/other.py",
                "def alpha_other(y):\n    return y * 2\n",
                "def alpha_other(y):\n    return y * 3\n",
                json!(true),
                json!(false),
                json!(true),
            ),
            // Kept project B
            row_json(
                "org/beta",
                "https://github.com/org/beta",
                "bbbb1111",
                "pkg/parse.py",
                "def beta_fn(z):\n    return z == 0\n",
                "def beta_fn(z):\n    return z != 0\n",
                json!(true),
                json!(false),
                json!(true),
            ),
            // Step 1 filtered (comodified == true)
            row_json(
                "org/comod",
                "https://github.com/org/comod",
                "cccc1111",
                "a.py",
                "x = 1",
                "x = 2",
                json!(true),
                json!(true),
                json!(true),
            ),
            // Step 2 filtered (non-.py)
            row_json(
                "org/alpha",
                "https://github.com/org/alpha",
                "dddd1111",
                "a.js",
                "let x = 1;",
                "let x = 2;",
                json!(true),
                json!(false),
                json!(true),
            ),
            // Step 3 filtered (copyleft licence)
            row_json(
                "org/gplrepo",
                "https://github.com/org/gplrepo",
                "eeee1111",
                "a.py",
                "x = 1",
                "x = 2",
                json!(true),
                json!(false),
                json!(true),
            ),
            // Step 4 filtered (train repo overlap)
            row_json(
                "org/trainrepo",
                "https://github.com/org/trainrepo",
                "ffff1111",
                "a.py",
                "x = 1",
                "x = 2",
                json!(true),
                json!(false),
                json!(true),
            ),
            // Step 4 filtered (word 8-gram containment)
            row_json(
                "org/gamma",
                "https://github.com/org/gamma",
                "99991111",
                "a.py",
                leaked_code,
                "def compute_total_price_for_order(items, tax_rate, discount_rate): return sum(items)",
                json!(true),
                json!(false),
                json!(true),
            ),
        ];
        let mut input_bytes = Vec::new();
        for r in &rows {
            serde_json::to_writer(&mut input_bytes, r).unwrap();
            input_bytes.push(b'\n');
        }
        std::fs::write(&input, input_bytes).unwrap();

        std::fs::write(
            &cache,
            concat!(
                "{\"repo\":\"org/alpha\",\"status\":\"found\",\"key\":\"mit\"}\n",
                "{\"repo\":\"org/beta\",\"status\":\"found\",\"key\":\"apache-2.0\"}\n",
                "{\"repo\":\"org/gplrepo\",\"status\":\"found\",\"key\":\"gpl-3.0\"}\n",
                "{\"repo\":\"org/trainrepo\",\"status\":\"found\",\"key\":\"mit\"}\n",
                "{\"repo\":\"org/gamma\",\"status\":\"found\",\"key\":\"mit\"}\n",
            ),
        )
        .unwrap();
        std::fs::write(&train_repos, "org/trainrepo\n").unwrap();
        std::fs::write(
            &train_pool,
            format!("{{\"context\":{}}}\n", json!(leaked_code)),
        )
        .unwrap();

        // Non-held-out output path is refused.
        let bad_out = dir.join("train/tssb-v1");
        let err = run(&Inputs {
            input: &input,
            licence_cache: &cache,
            train_repos: std::slice::from_ref(&train_repos),
            train_pools: std::slice::from_ref(&train_pool),
            seed: DEFAULT_SEED,
            max_projects: 1,
            out_dir: &bad_out,
        })
        .unwrap_err();
        assert!(err.contains("--out-dir"), "{err}");

        // Valid run with max_projects = 1 keeps top-ranked project and reports every removal.
        run(&Inputs {
            input: &input,
            licence_cache: &cache,
            train_repos: &[train_repos],
            train_pools: &[train_pool],
            seed: DEFAULT_SEED,
            max_projects: 1,
            out_dir: &out_dir,
        })
        .unwrap();

        let report: Value =
            serde_json::from_slice(&std::fs::read(out_dir.join("report.json")).unwrap()).unwrap();
        assert_eq!(report["schema"], SCHEMA);
        assert_eq!(report["offered_rows"], 8);
        assert_eq!(report["kept_rows"], 1);
        assert_eq!(report["removed_by_reason"]["step1:comodified"], 1);
        assert_eq!(
            report["removed_by_reason"]["step2:language_not_admitted"],
            1
        );
        assert_eq!(
            report["removed_by_reason"]["step3:licence_needs_human_call:gpl-3.0"],
            1
        );
        assert_eq!(report["removed_by_reason"]["step4:train_repo_overlap"], 1);
        assert_eq!(report["removed_by_reason"]["step4:containment_before"], 1);
        assert_eq!(report["removed_by_reason"]["step5:one_row_per_project"], 1);
        assert_eq!(report["removed_by_reason"]["step6:over_max_projects"], 1);

        let emitted_text =
            std::fs::read_to_string(out_dir.join("natural-bugs-tssb.jsonl")).unwrap();
        let emitted: Value = serde_json::from_str(emitted_text.trim()).unwrap();
        assert!(emitted["mutation_class"].is_null());
        let rendered = emitted["rendered_context"].as_str().unwrap();
        assert!(!rendered.contains("diff --git"));
        assert!(!rendered.contains("@@ "));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn non_bool_step1_field_is_an_error_not_a_skip() {
        let dir = temp_dir("nonbool");
        let input = dir.join("tssb.jsonl");
        let cache = dir.join("licences.jsonl");
        let out_dir = dir.join("heldout/tssb-bad");
        let bad = row_json(
            "org/alpha",
            "https://github.com/org/alpha",
            "aaaa1111",
            "src/calc.py",
            "x = 1",
            "x = 2",
            json!("true"),
            json!(false),
            json!(true),
        );
        std::fs::write(&input, format!("{bad}\n")).unwrap();
        std::fs::write(
            &cache,
            "{\"repo\":\"org/alpha\",\"status\":\"found\",\"key\":\"mit\"}\n",
        )
        .unwrap();

        let err = run(&Inputs {
            input: &input,
            licence_cache: &cache,
            train_repos: &[],
            train_pools: &[],
            seed: DEFAULT_SEED,
            max_projects: DEFAULT_MAX_PROJECTS,
            out_dir: &out_dir,
        })
        .unwrap_err();
        assert!(err.contains("error, not a skip"), "{err}");
        assert!(!out_dir.exists());

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
