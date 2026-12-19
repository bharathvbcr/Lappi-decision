//! Pre-registered Zenodo TSSB-3M held-out natural-bug builder (`qd-prep tssb-heldout`).
//!
//! Implements the 6-step selection protocol recorded in
//! `campaign/natural-bug-tssb-heldout-preregistered.json` before any model reads any row:
//!
//! 1. **Row filter**: `likely_bug == true && comodified == false && in_function == true`.
//!    Missing or non-boolean values for any of these keys are a hard error, not a skip.
//! 2. **Language**: `file_path` ends in `.py` (Python is a Lappi-admitted language).
//! 3. **Project licence**: resolved from a `csn_licences.py`-style licence cache; admitted only
//!    when `status == "found"` and [`crate::convert_licence::classify`] returns [`Tier::Allow`].
//! 4. **Train-side decontamination**: drop projects overlapping v6 train repos, then drop rows
//!    whose `before` or `after` has word 8-gram containment `>= 0.5` against v6 train texts.
//! 5. **One row per project**: keep the row with the lexicographically smallest SHA-256 of
//!    `"{seed}|{project}|{commit_sha}|{file_path}"` (seed `20261006`).
//! 6. **Size cap**: rank surviving projects by SHA-256 of `"{seed}|{project_url}"` ascending and
//!    keep the first `limit` (default 500). No step is relaxed if fewer than `limit` survive.
//!
//! The output directory MUST carry a held-out path segment (`heldout` / `held_out` / `held-out`)
//! enforced by [`crate::heldout::check_held_out_path`], matching `crates/qd-train/src/held_out.rs`.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{Value, json};

use crate::blake2b::Keyed;
use crate::containment::word_ngrams;
use crate::convert_licence::{Tier, classify};
use crate::files::{read_bounded, write_new_dir, write_synced_new};
use crate::heldout::check_held_out_path;
use crate::sha256::sha256_hex;

/// Pre-registered selection seed (`campaign/natural-bug-tssb-heldout-preregistered.json`).
pub const DEFAULT_SEED: u64 = 20_261_006;
/// Pre-registered maximum number of surviving projects.
pub const DEFAULT_LIMIT: usize = 500;
/// Word n-gram width for step 4 decontamination.
pub const CONTAINMENT_N: usize = 8;
/// Containment threshold for step 4 decontamination.
pub const CONTAINMENT_THRESHOLD: f64 = 0.5;
/// Maximum licence cache / repo list size (64 MiB).
const MAX_AUX_BYTES: u64 = 64 << 20;

/// Inputs to [`run`].
pub struct Inputs<'a> {
    /// Path to `tssb_data_3M.zip` (streamed `.jsonl.gz` / `.jsonl` members) or a plain `.jsonl` file.
    pub source: &'a Path,
    /// `csn_licences.py`-style JSON map: `project_url` (or `owner/repo`) -> `{"status": ..., "key"|"spdx_id": ...}`.
    pub licence_cache: &'a Path,
    /// Optional newline-separated or JSON-array file of v6 train repository names / URLs.
    pub train_repos: Option<&'a Path>,
    /// Optional JSONL (with `text`/`content`/`code` field) or plain-text file of v6 train texts
    /// for word 8-gram containment decontamination.
    pub train_texts: Option<&'a Path>,
    /// Output directory; must carry a `heldout` path segment and must not already exist.
    pub out_dir: &'a Path,
    /// Selection seed (defaults to [`DEFAULT_SEED`]).
    pub seed: u64,
    /// Maximum projects to keep (defaults to [`DEFAULT_LIMIT`]).
    pub limit: usize,
}

#[derive(Clone, Debug)]
struct Candidate {
    project: String,
    project_url: String,
    commit_sha: String,
    parent_sha: String,
    file_path: String,
    sstub_pattern: String,
    licence_key: String,
    before: String,
    after: String,
    selection_hash: String,
}

#[derive(Default, Debug)]
struct RemovalCounts {
    total_rows_read: usize,
    step1_likely_bug_false: usize,
    step1_comodified_true: usize,
    step1_in_function_false: usize,
    step2_non_python: usize,
    step3_licence_by_reason: BTreeMap<String, usize>,
    step4_train_repo_overlap: usize,
    step4_ngram_containment: usize,
    step5_project_dedupe: usize,
    step6_rank_cap: usize,
}

fn normalise_repo_id(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/').trim_end_matches(".git");
    if let Some(rest) = trimmed
        .strip_prefix("https://github.com/")
        .or_else(|| trimmed.strip_prefix("http://github.com/"))
        .or_else(|| trimmed.strip_prefix("github.com/"))
    {
        rest.to_ascii_lowercase()
    } else {
        trimmed.to_ascii_lowercase()
    }
}

fn load_licence_cache(path: &Path) -> Result<BTreeMap<String, (String, Option<String>)>, String> {
    let bytes = read_bounded(path, MAX_AUX_BYTES, "licence cache")?;
    let val: Value =
        serde_json::from_slice(&bytes).map_err(|e| format!("parsing licence cache: {e}"))?;
    let obj = val.as_object().ok_or_else(|| {
        "licence cache must be a JSON object keyed by project_url or owner/repo".to_string()
    })?;
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        let status = v
            .get("status")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("licence cache entry `{k}` missing string `status`"))?
            .to_string();
        let key = v
            .get("key")
            .or_else(|| v.get("spdx_id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        out.insert(normalise_repo_id(k), (status, key));
    }
    Ok(out)
}

fn load_train_repos(path: &Path) -> Result<HashSet<String>, String> {
    let bytes = read_bounded(path, MAX_AUX_BYTES, "train repos")?;
    let text =
        std::str::from_utf8(&bytes).map_err(|e| format!("train repos file is not UTF-8: {e}"))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(HashSet::new());
    }
    if trimmed.starts_with('[') {
        let arr: Vec<String> = serde_json::from_str(trimmed)
            .map_err(|e| format!("parsing train repos JSON array: {e}"))?;
        return Ok(arr.into_iter().map(|s| normalise_repo_id(&s)).collect());
    }
    Ok(trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(normalise_repo_id)
        .collect())
}

fn load_train_ngrams(path: &Path, hasher: &Keyed) -> Result<HashSet<u64>, String> {
    let file =
        File::open(path).map_err(|e| format!("opening train texts {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut grams = HashSet::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("reading train texts line {}: {e}", idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let text = if trimmed.starts_with('{') {
            let v: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("train texts line {}: invalid JSON: {e}", idx + 1))?;
            v.get("text")
                .or_else(|| v.get("content"))
                .or_else(|| v.get("code"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        } else {
            trimmed.to_string()
        };
        for g in word_ngrams(&text, CONTAINMENT_N, hasher)? {
            grams.insert(g);
        }
    }
    Ok(grams)
}

fn is_contained(text: &str, train_grams: &HashSet<u64>, hasher: &Keyed) -> Result<bool, String> {
    if train_grams.is_empty() {
        return Ok(false);
    }
    let grams = word_ngrams(text, CONTAINMENT_N, hasher)?;
    if grams.is_empty() {
        return Ok(false);
    }
    let unique: HashSet<u64> = grams.into_iter().collect();
    let hits = unique.iter().filter(|g| train_grams.contains(g)).count();
    Ok((hits as f64 / unique.len() as f64) >= CONTAINMENT_THRESHOLD)
}

fn require_bool(v: &Value, key: &str, at: &str) -> Result<bool, String> {
    match v.get(key) {
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => Err(format!(
            "{at}: `{key}` must be a boolean (step 1 error, not a skip), got {other}"
        )),
        None => Err(format!(
            "{at}: missing required boolean key `{key}` (step 1 error, not a skip)"
        )),
    }
}

fn require_str<'a>(v: &'a Value, key: &str, at: &str) -> Result<&'a str, String> {
    v.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{at}: missing required string key `{key}`"))
}

#[allow(clippy::too_many_arguments)]
fn process_line(
    line: &str,
    at: &str,
    seed: u64,
    licences: &BTreeMap<String, (String, Option<String>)>,
    train_repos: &HashSet<String>,
    train_grams: &HashSet<u64>,
    hasher: &Keyed,
    counts: &mut RemovalCounts,
    best_per_project: &mut BTreeMap<String, Candidate>,
) -> Result<(), String> {
    if line.trim().is_empty() {
        return Ok(());
    }
    counts.total_rows_read += 1;
    let v: Value = serde_json::from_str(line).map_err(|e| format!("{at}: invalid JSON: {e}"))?;

    // Step 1: Row filter (missing/non-bool is a hard error, not a skip).
    let likely_bug = require_bool(&v, "likely_bug", at)?;
    let comodified = require_bool(&v, "comodified", at)?;
    let in_function = require_bool(&v, "in_function", at)?;
    if !likely_bug {
        counts.step1_likely_bug_false += 1;
        return Ok(());
    }
    if comodified {
        counts.step1_comodified_true += 1;
        return Ok(());
    }
    if !in_function {
        counts.step1_in_function_false += 1;
        return Ok(());
    }

    let project = require_str(&v, "project", at)?;
    let commit_sha = require_str(&v, "commit_sha", at)?;
    let parent_sha = require_str(&v, "parent_sha", at)?;
    let file_path = require_str(&v, "file_path", at)?;
    let project_url = require_str(&v, "project_url", at)?;
    let before = require_str(&v, "before", at)?;
    let after = require_str(&v, "after", at)?;
    let sstub_pattern = require_str(&v, "sstub_pattern", at)?;

    // Step 2: Language (.py admitted by Lappi).
    if !file_path.ends_with(".py") {
        counts.step2_non_python += 1;
        return Ok(());
    }

    // Step 3: Project licence (status == "found" and Tier::Allow).
    let norm_url = normalise_repo_id(project_url);
    let norm_proj = normalise_repo_id(project);
    let licence_entry = licences.get(&norm_url).or_else(|| licences.get(&norm_proj));
    let licence_key = match licence_entry {
        None => {
            *counts
                .step3_licence_by_reason
                .entry("missing_from_cache".to_string())
                .or_insert(0) += 1;
            return Ok(());
        }
        Some((status, key_opt)) => {
            if status != "found" {
                let reason = format!("status:{status}");
                *counts.step3_licence_by_reason.entry(reason).or_insert(0) += 1;
                return Ok(());
            }
            let Some(raw_key) = key_opt.as_deref() else {
                *counts
                    .step3_licence_by_reason
                    .entry("found:empty_key".to_string())
                    .or_insert(0) += 1;
                return Ok(());
            };
            let (norm_id, tier) = classify(raw_key);
            if tier != Tier::Allow {
                let reason = format!("found:{norm_id}:{tier:?}");
                *counts.step3_licence_by_reason.entry(reason).or_insert(0) += 1;
                return Ok(());
            }
            norm_id
        }
    };

    // Step 4: Train-side decontamination (repo overlap + word 8-gram containment >= 0.5).
    if train_repos.contains(&norm_url) || train_repos.contains(&norm_proj) {
        counts.step4_train_repo_overlap += 1;
        return Ok(());
    }
    if is_contained(before, train_grams, hasher)? || is_contained(after, train_grams, hasher)? {
        counts.step4_ngram_containment += 1;
        return Ok(());
    }

    // Step 5: One row per project (smallest sha256 of "{seed}|{project}|{commit_sha}|{file_path}").
    let selection_hash =
        sha256_hex(format!("{seed}|{project}|{commit_sha}|{file_path}").as_bytes());
    let cand = Candidate {
        project: project.to_string(),
        project_url: project_url.to_string(),
        commit_sha: commit_sha.to_string(),
        parent_sha: parent_sha.to_string(),
        file_path: file_path.to_string(),
        sstub_pattern: sstub_pattern.to_string(),
        licence_key,
        before: before.to_string(),
        after: after.to_string(),
        selection_hash,
    };

    match best_per_project.get(&norm_url) {
        None => {
            best_per_project.insert(norm_url, cand);
        }
        Some(existing) => {
            counts.step5_project_dedupe += 1;
            if cand.selection_hash < existing.selection_hash {
                best_per_project.insert(norm_url, cand);
            }
        }
    }

    Ok(())
}

fn stream_zip(
    zip_path: &Path,
    mut on_line: impl FnMut(&str, &str) -> Result<(), String>,
) -> Result<Vec<String>, String> {
    let list_out = Command::new("unzip")
        .arg("-Z1")
        .arg(zip_path)
        .output()
        .map_err(|e| format!("running `unzip -Z1 {}`: {e}", zip_path.display()))?;
    if !list_out.status.success() {
        return Err(format!(
            "`unzip -Z1 {}` failed: {}",
            zip_path.display(),
            String::from_utf8_lossy(&list_out.stderr).trim()
        ));
    }
    let mut members: Vec<String> = String::from_utf8_lossy(&list_out.stdout)
        .lines()
        .map(str::trim)
        .filter(|m| m.ends_with(".jsonl.gz") || m.ends_with(".jsonl"))
        .map(str::to_owned)
        .collect();
    members.sort();
    if members.is_empty() {
        return Err(format!(
            "{} contains no .jsonl.gz or .jsonl members",
            zip_path.display()
        ));
    }

    for member in &members {
        let mut unzip_child = Command::new("unzip")
            .arg("-p")
            .arg(zip_path)
            .arg(member)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawning `unzip -p` for {member}: {e}"))?;
        let unzip_stdout = unzip_child
            .stdout
            .take()
            .ok_or_else(|| format!("missing stdout from `unzip -p` for {member}"))?;

        if member.ends_with(".gz") {
            let mut gzip_child = Command::new("gzip")
                .arg("-dc")
                .stdin(unzip_stdout)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("spawning `gzip -dc` for {member}: {e}"))?;
            let gzip_stdout = gzip_child
                .stdout
                .take()
                .ok_or_else(|| format!("missing stdout from `gzip -dc` for {member}"))?;
            let reader = BufReader::new(gzip_stdout);
            for (idx, line) in reader.lines().enumerate() {
                let line = line.map_err(|e| format!("{member}:{}: {e}", idx + 1))?;
                let at = format!("{member}:{}", idx + 1);
                on_line(&line, &at)?;
            }
            let gzip_status = gzip_child
                .wait()
                .map_err(|e| format!("waiting for `gzip -dc` on {member}: {e}"))?;
            let unzip_status = unzip_child
                .wait()
                .map_err(|e| format!("waiting for `unzip -p` on {member}: {e}"))?;
            if !unzip_status.success() {
                return Err(format!("`unzip -p` failed on {member}"));
            }
            if !gzip_status.success() {
                return Err(format!("`gzip -dc` failed on {member}"));
            }
        } else {
            let reader = BufReader::new(unzip_stdout);
            for (idx, line) in reader.lines().enumerate() {
                let line = line.map_err(|e| format!("{member}:{}: {e}", idx + 1))?;
                let at = format!("{member}:{}", idx + 1);
                on_line(&line, &at)?;
            }
            let unzip_status = unzip_child
                .wait()
                .map_err(|e| format!("waiting for `unzip -p` on {member}: {e}"))?;
            if !unzip_status.success() {
                return Err(format!("`unzip -p` failed on {member}"));
            }
        }
    }

    Ok(members)
}

/// Run the pre-registered TSSB-3M held-out builder and write `tssb-heldout.jsonl` and
/// `manifest.json` atomically into `inputs.out_dir`.
pub fn run(inputs: &Inputs<'_>) -> Result<String, String> {
    // Rule 3: output path MUST carry a heldout segment so qd-train refuses it.
    check_held_out_path(inputs.out_dir)?;

    let licences = load_licence_cache(inputs.licence_cache)?;
    let train_repos = match inputs.train_repos {
        Some(p) => load_train_repos(p)?,
        None => HashSet::new(),
    };
    let hasher = Keyed::new(b"qd-tssb-heldout-v1", 8)?;
    let train_grams = match inputs.train_texts {
        Some(p) => load_train_ngrams(p, &hasher)?,
        None => HashSet::new(),
    };

    let mut counts = RemovalCounts::default();
    let mut best_per_project: BTreeMap<String, Candidate> = BTreeMap::new();

    let is_zip = inputs
        .source
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"));

    let members = if is_zip {
        stream_zip(inputs.source, |line, at| {
            process_line(
                line,
                at,
                inputs.seed,
                &licences,
                &train_repos,
                &train_grams,
                &hasher,
                &mut counts,
                &mut best_per_project,
            )
        })?
    } else {
        let file = File::open(inputs.source)
            .map_err(|e| format!("opening {}: {e}", inputs.source.display()))?;
        let reader = BufReader::new(file);
        for (idx, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| format!("{}:{}: {e}", inputs.source.display(), idx + 1))?;
            let at = format!("{}:{}", inputs.source.display(), idx + 1);
            process_line(
                &line,
                &at,
                inputs.seed,
                &licences,
                &train_repos,
                &train_grams,
                &hasher,
                &mut counts,
                &mut best_per_project,
            )?;
        }
        vec![inputs.source.display().to_string()]
    };

    // Step 6: Rank surviving projects by sha256("{seed}|{project_url}") ascending and keep <= limit.
    let mut ranked: Vec<(String, Candidate)> = best_per_project
        .into_values()
        .map(|c| {
            let rank = sha256_hex(format!("{}|{}", inputs.seed, c.project_url).as_bytes());
            (rank, c)
        })
        .collect();
    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.project_url.cmp(&b.1.project_url))
    });

    if ranked.len() > inputs.limit {
        counts.step6_rank_cap = ranked.len() - inputs.limit;
        ranked.truncate(inputs.limit);
    }

    let mut rows_bytes = Vec::new();
    let mut by_pattern: BTreeMap<String, usize> = BTreeMap::new();
    for (project_rank_hash, c) in &ranked {
        *by_pattern.entry(c.sstub_pattern.clone()).or_insert(0) += 1;
        let row = json!({
            "project": c.project,
            "project_url": c.project_url,
            "commit_sha": c.commit_sha,
            "parent_sha": c.parent_sha,
            "file_path": c.file_path,
            "sstub_pattern": c.sstub_pattern,
            "licence_key": c.licence_key,
            "selection_hash": c.selection_hash,
            "project_rank_hash": project_rank_hash,
            "before": c.before,
            "after": c.after,
        });
        rows_bytes.extend(serde_json::to_vec(&row).map_err(|e| e.to_string())?);
        rows_bytes.push(b'\n');
    }

    let rows_sha256 = sha256_hex(&rows_bytes);
    let manifest = json!({
        "name": "natural-bug-tssb-heldout",
        "split": "heldout",
        "seed": inputs.seed,
        "limit": inputs.limit,
        "members_read": members.len(),
        "total_rows_read": counts.total_rows_read,
        "selected_rows": ranked.len(),
        "distinct_projects": ranked.len(),
        "rows_sha256": rows_sha256,
        "counts_removed": {
            "step1_row_filter": {
                "likely_bug_false": counts.step1_likely_bug_false,
                "comodified_true": counts.step1_comodified_true,
                "in_function_false": counts.step1_in_function_false,
            },
            "step2_language": {
                "non_python": counts.step2_non_python,
            },
            "step3_licence": counts.step3_licence_by_reason,
            "step4_decontamination": {
                "train_repo_overlap": counts.step4_train_repo_overlap,
                "ngram_containment": counts.step4_ngram_containment,
            },
            "step5_one_per_project": {
                "project_dedupe": counts.step5_project_dedupe,
            },
            "step6_size_cap": {
                "rank_cap": counts.step6_rank_cap,
            },
        },
        "survivors_per_sstub_pattern": by_pattern,
        "caveats": [
            "Pretraining exposure is assumed: TSSB-3M commits predate 2022.",
            "Project licence is today's detected default-branch licence, not the licence at commit time.",
        ],
    });
    let mut manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    manifest_bytes.push(b'\n');

    let out_dir: PathBuf = inputs.out_dir.to_path_buf();
    write_new_dir(&out_dir, |dir| {
        write_synced_new(&dir.join("tssb-heldout.jsonl"), &rows_bytes)?;
        write_synced_new(&dir.join("manifest.json"), &manifest_bytes)?;
        Ok(())
    })?;

    Ok(format!(
        "tssb-heldout: {} rows from {} projects written to {} (rows_sha256={})",
        ranked.len(),
        ranked.len(),
        out_dir.display(),
        rows_sha256
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("qd-tssb-{label}-{nanos}"));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn make_row(
        project: &str,
        url: &str,
        sha: &str,
        file_path: &str,
        before: &str,
        after: &str,
        pattern: &str,
    ) -> Value {
        json!({
            "project": project,
            "commit_sha": sha,
            "parent_sha": format!("parent-{sha}"),
            "file_path": file_path,
            "project_url": url,
            "likely_bug": true,
            "comodified": false,
            "in_function": true,
            "diff": "-x\n+y",
            "before": before,
            "after": after,
            "sstub_pattern": pattern,
            "edit_script": "replace",
        })
    }

    #[test]
    fn refuses_output_path_without_heldout_segment() {
        let root = tmp_dir("no-heldout");
        let cache = root.join("licences.json");
        std::fs::write(&cache, "{}").unwrap();
        let src = root.join("rows.jsonl");
        std::fs::write(&src, "").unwrap();
        let bad_out = root.join("train").join("tssb");

        let err = run(&Inputs {
            source: &src,
            licence_cache: &cache,
            train_repos: None,
            train_texts: None,
            out_dir: &bad_out,
            seed: DEFAULT_SEED,
            limit: DEFAULT_LIMIT,
        })
        .unwrap_err();
        assert!(err.contains("heldout"), "unexpected error: {err}");
    }

    #[test]
    fn missing_or_non_bool_step1_field_is_hard_error() {
        let root = tmp_dir("bad-bool");
        let cache = root.join("licences.json");
        std::fs::write(&cache, "{}").unwrap();
        let src = root.join("rows.jsonl");
        std::fs::write(
            &src,
            "{\"likely_bug\":\"yes\",\"comodified\":false,\"in_function\":true}\n",
        )
        .unwrap();
        let out = root.join("heldout").join("tssb");

        let err = run(&Inputs {
            source: &src,
            licence_cache: &cache,
            train_repos: None,
            train_texts: None,
            out_dir: &out,
            seed: DEFAULT_SEED,
            limit: DEFAULT_LIMIT,
        })
        .unwrap_err();
        assert!(err.contains("likely_bug"), "unexpected error: {err}");
    }

    #[test]
    fn streams_zip_with_jsonl_gz_and_applies_all_six_steps() {
        let root = tmp_dir("zip-e2e");
        let rows = vec![
            // Filtered by step 1 (comodified == true)
            {
                let mut r = make_row(
                    "org/a",
                    "https://github.com/org/a",
                    "c1",
                    "a.py",
                    "def f(x): return x + 1",
                    "def f(x): return x + 2",
                    "CHANGE_NUMERAL",
                );
                r["comodified"] = json!(true);
                r
            },
            // Filtered by step 2 (non-python)
            make_row(
                "org/a",
                "https://github.com/org/a",
                "c2",
                "a.js",
                "function f(x) { return x; }",
                "function f(x) { return x + 1; }",
                "CHANGE_NUMERAL",
            ),
            // Filtered by step 3 (disallowed GPL licence)
            make_row(
                "org/gpl",
                "https://github.com/org/gpl",
                "c3",
                "g.py",
                "def g(x): return x - 1",
                "def g(x): return x + 1",
                "CHANGE_OPERATOR",
            ),
            // Filtered by step 4 (train repo overlap)
            make_row(
                "org/trainrepo",
                "https://github.com/org/trainrepo",
                "c4",
                "t.py",
                "def t(x): return x",
                "def t(x): return x + 1",
                "CHANGE_OPERATOR",
            ),
            // Filtered by step 4 (word 8-gram containment)
            make_row(
                "org/leaked",
                "https://github.com/org/leaked",
                "c5",
                "l.py",
                "alpha beta gamma delta epsilon zeta eta theta iota kappa",
                "alpha beta gamma delta epsilon zeta eta theta iota lambda",
                "CHANGE_IDENTIFIER",
            ),
            // Project 1, two surviving rows -> step 5 keeps 1
            make_row(
                "org/keep1",
                "https://github.com/org/keep1",
                "c6",
                "k1.py",
                "def k1(a, b): return a == b",
                "def k1(a, b): return a != b",
                "CHANGE_OPERATOR",
            ),
            make_row(
                "org/keep1",
                "https://github.com/org/keep1",
                "c7",
                "k1_alt.py",
                "def k1b(a, b): return a < b",
                "def k1b(a, b): return a <= b",
                "CHANGE_OPERATOR",
            ),
            // Project 2, surviving
            make_row(
                "org/keep2",
                "https://github.com/org/keep2",
                "c8",
                "k2.py",
                "def k2(n): return n * 2",
                "def k2(n): return n * 3",
                "CHANGE_NUMERAL",
            ),
            // Project 3, surviving -> step 6 with limit=2 drops 1 of the 3 projects
            make_row(
                "org/keep3",
                "https://github.com/org/keep3",
                "c9",
                "k3.py",
                "def k3(s): return s.strip()",
                "def k3(s): return s.lstrip()",
                "CHANGE_CALL",
            ),
        ];

        // Build a real .zip containing file-0.jsonl.gz using python3 (always available).
        let jsonl_body: String = rows
            .iter()
            .map(|r| serde_json::to_string(r).unwrap() + "\n")
            .collect();
        let gz_path = root.join("file-0.jsonl.gz");
        let mut gzip = Command::new("gzip")
            .arg("-c")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        gzip.stdin
            .take()
            .unwrap()
            .write_all(jsonl_body.as_bytes())
            .unwrap();
        let gz_out = gzip.wait_with_output().unwrap();
        assert!(gz_out.status.success());
        std::fs::write(&gz_path, &gz_out.stdout).unwrap();

        let zip_path = root.join("tssb_sample.zip");
        let py_status = Command::new("python3")
            .arg("-c")
            .arg(
                "import sys, zipfile; \
                 z = zipfile.ZipFile(sys.argv[1], 'w'); \
                 z.write(sys.argv[2], 'data/file-0.jsonl.gz'); \
                 z.close()",
            )
            .arg(&zip_path)
            .arg(&gz_path)
            .status()
            .unwrap();
        assert!(py_status.success());

        let cache = root.join("licences.json");
        std::fs::write(
            &cache,
            serde_json::to_string(&json!({
                "https://github.com/org/gpl": {"status": "found", "spdx_id": "GPL-3.0"},
                "https://github.com/org/trainrepo": {"status": "found", "spdx_id": "MIT"},
                "https://github.com/org/leaked": {"status": "found", "spdx_id": "MIT"},
                "https://github.com/org/keep1": {"status": "found", "spdx_id": "MIT"},
                "https://github.com/org/keep2": {"status": "found", "spdx_id": "Apache-2.0"},
                "https://github.com/org/keep3": {"status": "found", "spdx_id": "BSD-3-Clause"},
            }))
            .unwrap(),
        )
        .unwrap();

        let train_repos = root.join("train_repos.txt");
        std::fs::write(&train_repos, "org/trainrepo\n").unwrap();

        let train_texts = root.join("train_texts.jsonl");
        std::fs::write(
            &train_texts,
            "{\"text\":\"alpha beta gamma delta epsilon zeta eta theta iota kappa\"}\n",
        )
        .unwrap();

        let heldout_parent = root.join("heldout");
        std::fs::create_dir_all(&heldout_parent).unwrap();
        let out_dir = heldout_parent.join("tssb-v1");
        let summary = run(&Inputs {
            source: &zip_path,
            licence_cache: &cache,
            train_repos: Some(&train_repos),
            train_texts: Some(&train_texts),
            out_dir: &out_dir,
            seed: DEFAULT_SEED,
            limit: 2,
        })
        .expect("builder succeeds");
        assert!(summary.contains("2 rows from 2 projects"), "{summary}");

        let manifest: Value =
            serde_json::from_str(&std::fs::read_to_string(out_dir.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest["split"], "heldout");
        assert_eq!(manifest["selected_rows"], 2);
        assert_eq!(manifest["distinct_projects"], 2);
        assert_eq!(
            manifest["counts_removed"]["step1_row_filter"]["comodified_true"],
            1
        );
        assert_eq!(
            manifest["counts_removed"]["step2_language"]["non_python"],
            1
        );
        assert_eq!(
            manifest["counts_removed"]["step4_decontamination"]["train_repo_overlap"],
            1
        );
        assert_eq!(
            manifest["counts_removed"]["step4_decontamination"]["ngram_containment"],
            1
        );
        assert_eq!(
            manifest["counts_removed"]["step5_one_per_project"]["project_dedupe"],
            1
        );
        assert_eq!(manifest["counts_removed"]["step6_size_cap"]["rank_cap"], 1);
    }
}
