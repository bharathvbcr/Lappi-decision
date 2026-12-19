//! `qd-prep tssb-heldout`: deterministic TSSB-3M natural-bug held-out dataset builder
//! (`campaign/natural-bug-tssb-heldout-preregistered.json`,
//! `campaign/natural-bug-tssb-heldout-v2-scoring-preregistered.json`).
//!
//! Runs the six pre-registered selection steps in exact order, counting every removal by step
//! and reason, and writes deterministic `tssb-heldout.jsonl` and `manifest.json` (no wall-clock
//! timestamps in hashed artifacts so repeated runs produce byte-identical SHA-256 digests).
//!
//! `--out-dir` must carry a held-out path marker (`heldout`, `held_out`, `held-out`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use qd_lang::{LangId, language_from_path};
use serde_json::{Value, json};

use crate::convert_code::{RepoLicence, repo_licence};
use crate::convert_licence;
use crate::decisions::{self, Candidate, Gold, TargetSet};
use crate::heldout::check_held_out_path;
use crate::sha256::sha256_hex;

pub const SCHEMA: &str = "qd-tssb-heldout/v1";
pub const DEFAULT_SEED: u64 = 20_261_006;
pub const DEFAULT_MAX_PROJECTS: usize = 500;
pub const NGRAM_N: u32 = 8;
pub const CONTAINMENT_THRESHOLD: f64 = 0.5;
const MAX_INPUT_ROWS: usize = 4_000_000;

/// Inputs to `qd-prep tssb-heldout`.
pub struct Inputs<'a> {
    /// TSSB-3M archive (`.zip`), gzipped JSONL (`.jsonl.gz`), or plain JSONL (`.jsonl`).
    pub input: &'a Path,
    /// Per-project licence cache JSONL (`{"repo", "status", "key"}`).
    pub licence_cache: &'a Path,
    /// Optional newline-delimited list of v6 train repository names to drop (step 4a).
    pub train_repos: Option<&'a Path>,
    /// Optional `NAME=FILE` JSONL train-text pools for 8-gram containment decontamination (step 4b).
    pub train_texts: &'a [(String, PathBuf)],
    /// Deterministic selection hash seed (default `20261006`).
    pub seed: u64,
    /// Maximum surviving projects to keep (default `500`; never relaxes earlier steps).
    pub max_projects: usize,
    /// Output directory; must carry a held-out path marker and must not exist.
    pub out_dir: &'a Path,
    /// Worker threads for word 8-gram containment.
    pub threads: usize,
}

#[derive(Clone, Debug)]
struct SelectedRow {
    project: String,
    project_url: String,
    commit_sha: String,
    parent_sha: String,
    file_path: String,
    sstub_pattern: String,
    licence: String,
    row_selection_hash: String,
    project_selection_hash: String,
    before: String,
    after: String,
    diff: String,
}

#[derive(Default)]
struct StepCounts {
    offered: usize,
    step1_filtered: BTreeMap<String, usize>,
    step2_filtered: BTreeMap<String, usize>,
    step3_filtered: BTreeMap<String, usize>,
    step4_train_repo_dropped: usize,
    step4_containment_dropped: usize,
    step5_deduped_per_project: usize,
    step6_capped_projects: usize,
}

fn bump(map: &mut BTreeMap<String, usize>, reason: &str) {
    *map.entry(reason.to_owned()).or_default() += 1;
}

fn req_bool(obj: &Value, key: &str, where_: &str) -> Result<bool, String> {
    obj.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| format!("{where_}: missing or non-bool required key {key:?}"))
}

fn req_str<'a>(obj: &'a Value, key: &str, where_: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("{where_}: missing or empty string key {key:?}"))
}

fn opt_str<'a>(obj: &'a Value, key: &str) -> &'a str {
    obj.get(key).and_then(Value::as_str).unwrap_or("")
}

/// Normalize a GitHub `project_url` (e.g. `https://github.com/owner/repo`) into `owner/repo`
/// for licence-cache and train-repo lookups.
fn repo_key_from_url(project_url: &str, project: &str) -> String {
    let trimmed = project_url
        .trim()
        .trim_end_matches('/')
        .trim_end_matches(".git");
    if let Some(rest) = trimmed
        .strip_prefix("https://github.com/")
        .or_else(|| trimmed.strip_prefix("http://github.com/"))
        .or_else(|| trimmed.strip_prefix("github.com/"))
    {
        return rest.to_owned();
    }
    if !project.trim().is_empty() {
        return project.trim().to_owned();
    }
    trimmed.to_owned()
}

fn read_licence_cache(path: &Path) -> Result<(BTreeMap<String, RepoLicence>, String), String> {
    let mut out = BTreeMap::new();
    let got = decisions::for_lines(path, decisions::Role::Reference, |n, r| {
        let what = format!("licence cache line {n}");
        let repo = decisions::get_str(&r, "repo", &what)?.to_owned();
        let lic = match decisions::get_str(&r, "status", &what)? {
            "found" => RepoLicence::Found(
                r.get("key")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
            ),
            "not_found" => RepoLicence::NotFound,
            "no_licence" => RepoLicence::NoLicence,
            "error" => RepoLicence::LookupError,
            s => return Err(format!("{what}: status {s:?}")),
        };
        if out.insert(repo, lic).is_some() {
            return Err(format!("{what}: duplicate repository"));
        }
        Ok(())
    })?;
    Ok((out, got.sha256))
}

fn read_train_repos(path: &Path) -> Result<(BTreeSet<String>, String), String> {
    let bytes = crate::files::read_bounded(path, crate::files::MAX_RECORD_BYTES, "--train-repos")?;
    let sha = sha256_hex(&bytes);
    let text = std::str::from_utf8(&bytes).map_err(|_| format!("{}: not UTF-8", path.display()))?;
    let mut repos = BTreeSet::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            repos.insert(trimmed.to_ascii_lowercase());
        }
    }
    Ok((repos, sha))
}

/// Stream JSONL lines from a `.jsonl`, `.jsonl.gz`, or `.zip` (containing `.jsonl`/`.jsonl.gz`
/// members, sorted by member name for determinism).
fn for_tssb_rows(
    path: &Path,
    mut f: impl FnMut(usize, Value) -> Result<(), String>,
) -> Result<String, String> {
    let input_bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let input_sha = sha256_hex(&input_bytes);
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let mut row_num = 0usize;

    if name.ends_with(".zip") {
        let list_out = Command::new("unzip")
            .arg("-Z1")
            .arg(path)
            .output()
            .map_err(|e| format!("running unzip -Z1 on {}: {e}", path.display()))?;
        if !list_out.status.success() {
            return Err(format!(
                "unzip -Z1 failed on {}: {}",
                path.display(),
                String::from_utf8_lossy(&list_out.stderr)
            ));
        }
        let mut members: Vec<String> = String::from_utf8_lossy(&list_out.stdout)
            .lines()
            .map(str::trim)
            .filter(|m| m.ends_with(".jsonl") || m.ends_with(".jsonl.gz"))
            .map(str::to_owned)
            .collect();
        members.sort();
        for member in members {
            let extracted = Command::new("unzip")
                .arg("-p")
                .arg(path)
                .arg(&member)
                .output()
                .map_err(|e| format!("running unzip -p {member}: {e}"))?;
            if !extracted.status.success() {
                return Err(format!(
                    "unzip -p failed for {member}: {}",
                    String::from_utf8_lossy(&extracted.stderr)
                ));
            }
            let payload = if member.ends_with(".gz") {
                gunzip_bytes(&extracted.stdout, &member)?
            } else {
                extracted.stdout
            };
            parse_jsonl_bytes(&payload, &member, &mut row_num, &mut f)?;
        }
    } else if name.ends_with(".gz") {
        let payload = gunzip_bytes(&input_bytes, &path.display().to_string())?;
        parse_jsonl_bytes(&payload, &path.display().to_string(), &mut row_num, &mut f)?;
    } else {
        parse_jsonl_bytes(
            &input_bytes,
            &path.display().to_string(),
            &mut row_num,
            &mut f,
        )?;
    }
    Ok(input_sha)
}

fn gunzip_bytes(compressed: &[u8], label: &str) -> Result<Vec<u8>, String> {
    use std::io::Write;
    let mut child = Command::new("gzip")
        .arg("-dc")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawning gzip -dc for {label}: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(compressed)
            .map_err(|e| format!("writing to gzip -dc for {label}: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("waiting on gzip -dc for {label}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "gzip -dc failed for {label}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(out.stdout)
}

fn parse_jsonl_bytes(
    bytes: &[u8],
    label: &str,
    row_num: &mut usize,
    f: &mut impl FnMut(usize, Value) -> Result<(), String>,
) -> Result<(), String> {
    let reader = BufReader::new(bytes);
    for line in reader.lines() {
        let line = line.map_err(|e| format!("{label}: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        *row_num += 1;
        if *row_num > MAX_INPUT_ROWS {
            return Err(format!("{label}: more than {MAX_INPUT_ROWS} rows"));
        }
        let val: Value = serde_json::from_str(&line)
            .map_err(|e| format!("{label} row {}: invalid JSON: {e}", *row_num))?;
        f(*row_num, val)?;
    }
    Ok(())
}

/// Filter candidates against train-side 8-gram containment on `before` and `after` (step 4b).
fn filter_by_train_containment(
    candidates: Vec<SelectedRow>,
    train_texts: &[(String, PathBuf)],
    threads: usize,
    input_digests: &mut BTreeMap<String, String>,
) -> Result<(Vec<SelectedRow>, usize), String> {
    if train_texts.is_empty() || candidates.is_empty() {
        return Ok((candidates, 0));
    }
    let mut targets: Vec<TargetSet> = Vec::new();
    for (name, path) in train_texts {
        let (set, lines) = crate::pool::read_target_file(name, path)?;
        input_digests.insert(format!("train-texts/{name}"), lines.sha256);
        let scannable: Vec<(String, String)> = set
            .1
            .into_iter()
            .filter(|(_, text)| crate::pyunicode::check_assigned(text).is_ok())
            .collect();
        if !scannable.is_empty() {
            targets.push((name.clone(), scannable));
        }
    }
    if targets.is_empty() {
        return Ok((candidates, 0));
    }

    // Build Candidate docs (checking both `before` and `after` snippets against train pools).
    let mut scan_candidates: Vec<Candidate> = Vec::with_capacity(candidates.len() * 2);
    for (idx, row) in candidates.iter().enumerate() {
        for (side, text) in [("before", &row.before), ("after", &row.after)] {
            let safe_text = if crate::pyunicode::check_assigned(text).is_ok() {
                text.clone()
            } else {
                String::new()
            };
            scan_candidates.push(Candidate {
                id: format!("{idx}:{side}"),
                source_id: "zenodo/TSSB-3M",
                family_id: "tssb.heldout".to_owned(),
                stratum: "tssb.heldout/python".to_owned(),
                group_key: row.project_url.clone(),
                split: "heldout",
                licence: row.licence.clone(),
                context: safe_text,
                question: String::new(),
                slot_name: "defect".to_owned(),
                options: vec!["yes".to_owned(), "no".to_owned()],
                gold: Gold::Option(0),
                label_basis: "tssb_natural_bug",
            });
        }
    }

    let scanned = crate::pool::scan(
        NGRAM_N,
        CONTAINMENT_THRESHOLD,
        &json!({"tool": "qd-prep tssb-heldout", "step": 4}),
        "tssb-candidates",
        &scan_candidates,
        &targets,
        threads,
    )?;
    let surviving_ids: BTreeSet<&str> = scanned.clean.iter().map(|c| c.id.as_str()).collect();

    let mut kept = Vec::with_capacity(candidates.len());
    let mut dropped = 0usize;
    for (idx, row) in candidates.into_iter().enumerate() {
        let before_ok = surviving_ids.contains(format!("{idx}:before").as_str());
        let after_ok = surviving_ids.contains(format!("{idx}:after").as_str());
        if before_ok && after_ok {
            kept.push(row);
        } else {
            dropped += 1;
        }
    }
    Ok((kept, dropped))
}

/// Run the deterministic TSSB-3M held-out builder.
pub fn run(inputs: &Inputs<'_>) -> Result<String, String> {
    check_held_out_path(inputs.out_dir)?;
    if inputs.out_dir.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            inputs.out_dir.display()
        ));
    }
    if inputs.max_projects == 0 {
        return Err("--max-projects must be >= 1".to_owned());
    }

    let (cache, cache_sha) = read_licence_cache(inputs.licence_cache)?;
    let mut input_digests = BTreeMap::new();
    input_digests.insert("licence_cache".to_owned(), cache_sha);

    let train_repos = match inputs.train_repos {
        Some(p) => {
            let (set, sha) = read_train_repos(p)?;
            input_digests.insert("train_repos".to_owned(), sha);
            set
        }
        None => BTreeSet::new(),
    };

    let mut counts = StepCounts::default();
    let mut step3_survivors: Vec<SelectedRow> = Vec::new();

    let input_sha = for_tssb_rows(inputs.input, |n, r| {
        counts.offered += 1;
        let where_ = format!("tssb row {n}");

        // Step 1: strict boolean row filter (missing or non-bool is an error, not a skip).
        let likely_bug = req_bool(&r, "likely_bug", &where_)?;
        let comodified = req_bool(&r, "comodified", &where_)?;
        let in_function = req_bool(&r, "in_function", &where_)?;
        if !likely_bug {
            bump(&mut counts.step1_filtered, "likely_bug_false");
            return Ok(());
        }
        if comodified {
            bump(&mut counts.step1_filtered, "comodified_true");
            return Ok(());
        }
        if !in_function {
            bump(&mut counts.step1_filtered, "in_function_false");
            return Ok(());
        }

        // Step 2: Python language admission via qd-lang.
        let file_path = req_str(&r, "file_path", &where_)?;
        if !file_path.ends_with(".py") || language_from_path(file_path) != Some(LangId::Python) {
            bump(&mut counts.step2_filtered, "language_not_python");
            return Ok(());
        }

        // Step 3: project licence gate.
        let project = opt_str(&r, "project");
        let project_url = req_str(&r, "project_url", &where_)?;
        let repo_key = repo_key_from_url(project_url, project);
        let licence = match repo_licence(&cache, &repo_key) {
            Ok(id) => id,
            Err(reason) => {
                bump(&mut counts.step3_filtered, &reason);
                return Ok(());
            }
        };
        // Double-check against convert_licence::gate allowlist.
        let admitted_licence = match convert_licence::gate(Some(licence.as_str())) {
            Ok(convert_licence::Verdict::Admitted(id)) => id,
            Ok(convert_licence::Verdict::Pending(id)) => {
                bump(&mut counts.step3_filtered, &format!("licence_pending:{id}"));
                return Ok(());
            }
            Err(reason) => {
                bump(&mut counts.step3_filtered, &reason);
                return Ok(());
            }
        };

        // Step 4a: train-side repository decontamination.
        if train_repos.contains(&repo_key.to_ascii_lowercase())
            || train_repos.contains(&project_url.to_ascii_lowercase())
        {
            counts.step4_train_repo_dropped += 1;
            return Ok(());
        }

        let commit_sha = req_str(&r, "commit_sha", &where_)?;
        let parent_sha = opt_str(&r, "parent_sha");
        let sstub_pattern = opt_str(&r, "sstub_pattern");
        let before = opt_str(&r, "before");
        let after = opt_str(&r, "after");
        let diff = opt_str(&r, "diff");

        let row_hash_input = format!("{}|{}|{}|{}", inputs.seed, project, commit_sha, file_path);
        let proj_hash_input = format!("{}|{}", inputs.seed, project_url);

        step3_survivors.push(SelectedRow {
            project: project.to_owned(),
            project_url: project_url.to_owned(),
            commit_sha: commit_sha.to_owned(),
            parent_sha: parent_sha.to_owned(),
            file_path: file_path.to_owned(),
            sstub_pattern: sstub_pattern.to_owned(),
            licence: admitted_licence,
            row_selection_hash: sha256_hex(row_hash_input.as_bytes()),
            project_selection_hash: sha256_hex(proj_hash_input.as_bytes()),
            before: before.to_owned(),
            after: after.to_owned(),
            diff: diff.to_owned(),
        });
        Ok(())
    })?;
    input_digests.insert("tssb_input".to_owned(), input_sha);

    // Step 4b: word 8-gram containment decontamination against v6 train pools.
    let (decontam_survivors, containment_dropped) = filter_by_train_containment(
        step3_survivors,
        inputs.train_texts,
        inputs.threads,
        &mut input_digests,
    )?;
    counts.step4_containment_dropped = containment_dropped;

    // Step 5: one row per project (smallest sha256(seed|project|commit_sha|file_path)).
    let mut best_by_project: BTreeMap<String, SelectedRow> = BTreeMap::new();
    for row in decontam_survivors {
        match best_by_project.get(&row.project_url) {
            Some(existing) if existing.row_selection_hash <= row.row_selection_hash => {
                counts.step5_deduped_per_project += 1;
            }
            Some(_) => {
                counts.step5_deduped_per_project += 1;
                best_by_project.insert(row.project_url.clone(), row);
            }
            None => {
                best_by_project.insert(row.project_url.clone(), row);
            }
        }
    }

    // Step 6: rank projects by sha256(seed|project_url) and keep first max_projects.
    let mut selected: Vec<SelectedRow> = best_by_project.into_values().collect();
    selected.sort_by(|a, b| {
        a.project_selection_hash
            .cmp(&b.project_selection_hash)
            .then_with(|| a.project_url.cmp(&b.project_url))
    });
    if selected.len() > inputs.max_projects {
        counts.step6_capped_projects = selected.len() - inputs.max_projects;
        selected.truncate(inputs.max_projects);
    }

    let mut by_pattern: BTreeMap<String, usize> = BTreeMap::new();
    let mut rows_bytes = Vec::new();
    for row in &selected {
        *by_pattern.entry(row.sstub_pattern.clone()).or_default() += 1;
        let line = json!({
            "project": row.project,
            "project_url": row.project_url,
            "commit_sha": row.commit_sha,
            "parent_sha": row.parent_sha,
            "file_path": row.file_path,
            "sstub_pattern": row.sstub_pattern,
            "licence": row.licence,
            "selection_hash": row.row_selection_hash,
            "project_selection_hash": row.project_selection_hash,
            "before": row.before,
            "after": row.after,
            "diff": row.diff,
        });
        serde_json::to_writer(&mut rows_bytes, &line).map_err(|e| e.to_string())?;
        rows_bytes.push(b'\n');
    }
    let rows_sha256 = sha256_hex(&rows_bytes);

    let manifest = json!({
        "schema": SCHEMA,
        "tool": "qd-prep tssb-heldout",
        "tool_version": env!("CARGO_PKG_VERSION"),
        "seed": inputs.seed,
        "max_projects": inputs.max_projects,
        "inputs": input_digests,
        "counts": {
            "offered": counts.offered,
            "step1_filtered": counts.step1_filtered,
            "step2_filtered": counts.step2_filtered,
            "step3_filtered": counts.step3_filtered,
            "step4_train_repo_dropped": counts.step4_train_repo_dropped,
            "step4_containment_dropped": counts.step4_containment_dropped,
            "step5_deduped_per_project": counts.step5_deduped_per_project,
            "step6_capped_projects": counts.step6_capped_projects,
            "selected_rows": selected.len(),
            "distinct_projects": selected.len(),
        },
        "survivors_by_sstub_pattern": by_pattern,
        "rows_sha256": rows_sha256,
        "heldout_rule": "rule 3: never read by a training process",
    });
    let mut manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    manifest_bytes.push(b'\n');

    if let Some(parent) = inputs.out_dir.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    crate::convert::write_dir(
        inputs.out_dir,
        &[
            ("tssb-heldout.jsonl", &rows_bytes[..]),
            ("manifest.json", &manifest_bytes[..]),
        ],
    )?;

    Ok(format!(
        "qd-prep tssb-heldout: {} of {} rows selected (rows_sha256={}) -> {}",
        selected.len(),
        counts.offered,
        rows_sha256,
        inputs.out_dir.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static N: AtomicUsize = AtomicUsize::new(0);

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "qd-tssb-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fixture(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let tssb = dir.join("tssb.jsonl");
        let rows = [
            // Survives: project A, row 1
            json!({
                "project": "org/alpha",
                "project_url": "https://github.com/org/alpha",
                "commit_sha": "aaa111",
                "parent_sha": "000111",
                "file_path": "src/buf.py",
                "likely_bug": true,
                "comodified": false,
                "in_function": true,
                "sstub_pattern": "CHANGE_OPERATOR",
                "before": "if cursor >= capacity:\n    cursor = cursor + 1",
                "after": "if cursor >= capacity:\n    cursor = (cursor + 1) % capacity",
                "diff": "@@ -1 +1 @@\n-    cursor = cursor + 1\n+    cursor = (cursor + 1) % capacity"
            }),
            // Project A, row 2 -> deduped in step 5 (one row per project)
            json!({
                "project": "org/alpha",
                "project_url": "https://github.com/org/alpha",
                "commit_sha": "aaa222",
                "parent_sha": "000222",
                "file_path": "src/other.py",
                "likely_bug": true,
                "comodified": false,
                "in_function": true,
                "sstub_pattern": "WRONG_FUNCTION_NAME",
                "before": "return min(a, b)",
                "after": "return max(a, b)",
                "diff": "@@ -1 +1 @@\n-return min(a, b)\n+return max(a, b)"
            }),
            // Survives: project B
            json!({
                "project": "org/beta",
                "project_url": "https://github.com/org/beta",
                "commit_sha": "bbb111",
                "parent_sha": "000333",
                "file_path": "pkg/auth.py",
                "likely_bug": true,
                "comodified": false,
                "in_function": true,
                "sstub_pattern": "CHANGE_UNARY_OPERATOR",
                "before": "if is_admin:\n    deny()",
                "after": "if not is_admin:\n    deny()",
                "diff": "@@ -1 +1 @@\n-if is_admin:\n+if not is_admin:"
            }),
            // Filtered step 1: comodified == true
            json!({
                "project": "org/gamma",
                "project_url": "https://github.com/org/gamma",
                "commit_sha": "ccc111",
                "parent_sha": "000444",
                "file_path": "pkg/x.py",
                "likely_bug": true,
                "comodified": true,
                "in_function": true,
                "sstub_pattern": "CHANGE_OPERATOR",
                "before": "x = 1",
                "after": "x = 2",
                "diff": ""
            }),
            // Filtered step 2: non-Python
            json!({
                "project": "org/delta",
                "project_url": "https://github.com/org/delta",
                "commit_sha": "ddd111",
                "parent_sha": "000555",
                "file_path": "src/main.rs",
                "likely_bug": true,
                "comodified": false,
                "in_function": true,
                "sstub_pattern": "CHANGE_OPERATOR",
                "before": "let x = 1;",
                "after": "let x = 2;",
                "diff": ""
            }),
            // Filtered step 3: GPL copyleft licence
            json!({
                "project": "org/copyleft",
                "project_url": "https://github.com/org/copyleft",
                "commit_sha": "eee111",
                "parent_sha": "000666",
                "file_path": "src/app.py",
                "likely_bug": true,
                "comodified": false,
                "in_function": true,
                "sstub_pattern": "CHANGE_OPERATOR",
                "before": "a = 1",
                "after": "a = 2",
                "diff": ""
            }),
            // Filtered step 4a: in train repos
            json!({
                "project": "org/trainrepo",
                "project_url": "https://github.com/org/trainrepo",
                "commit_sha": "fff111",
                "parent_sha": "000777",
                "file_path": "src/train.py",
                "likely_bug": true,
                "comodified": false,
                "in_function": true,
                "sstub_pattern": "CHANGE_OPERATOR",
                "before": "b = 1",
                "after": "b = 2",
                "diff": ""
            }),
        ];
        let content: String = rows.iter().map(|r| format!("{r}\n")).collect();
        fs::write(&tssb, content).unwrap();

        let cache = dir.join("licences.jsonl");
        let cache_lines = [
            json!({"repo": "org/alpha", "status": "found", "key": "mit"}),
            json!({"repo": "org/beta", "status": "found", "key": "apache-2.0"}),
            json!({"repo": "org/gamma", "status": "found", "key": "mit"}),
            json!({"repo": "org/delta", "status": "found", "key": "mit"}),
            json!({"repo": "org/copyleft", "status": "found", "key": "gpl-3.0"}),
            json!({"repo": "org/trainrepo", "status": "found", "key": "mit"}),
        ];
        fs::write(
            &cache,
            cache_lines
                .iter()
                .map(|r| format!("{r}\n"))
                .collect::<String>(),
        )
        .unwrap();

        let train_repos = dir.join("train-repos.txt");
        fs::write(&train_repos, "org/trainrepo\n").unwrap();

        (tssb, cache, train_repos)
    }

    #[test]
    fn running_tssb_heldout_twice_produces_identical_sha256_digests() {
        let dir = scratch("determinism");
        let (tssb, cache, train_repos) = write_fixture(&dir);
        let out1 = dir.join("heldout/run1");
        let out2 = dir.join("heldout/run2");

        for out in [&out1, &out2] {
            run(&Inputs {
                input: &tssb,
                licence_cache: &cache,
                train_repos: Some(&train_repos),
                train_texts: &[],
                seed: DEFAULT_SEED,
                max_projects: DEFAULT_MAX_PROJECTS,
                out_dir: out,
                threads: 1,
            })
            .expect("tssb-heldout succeeds");
        }

        let rows1 = fs::read(out1.join("tssb-heldout.jsonl")).unwrap();
        let rows2 = fs::read(out2.join("tssb-heldout.jsonl")).unwrap();
        assert_eq!(sha256_hex(&rows1), sha256_hex(&rows2));
        assert_eq!(rows1, rows2);

        let man1 = fs::read(out1.join("manifest.json")).unwrap();
        let man2 = fs::read(out2.join("manifest.json")).unwrap();
        assert_eq!(sha256_hex(&man1), sha256_hex(&man2));

        let manifest: Value = serde_json::from_slice(&man1).unwrap();
        assert_eq!(manifest["counts"]["selected_rows"], 2);
        assert_eq!(manifest["counts"]["step5_deduped_per_project"], 1);
        assert_eq!(manifest["counts"]["step4_train_repo_dropped"], 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_non_heldout_output_dir_and_missing_bool_keys() {
        let dir = scratch("refusals");
        let (tssb, cache, _) = write_fixture(&dir);

        // Must refuse output directory without a held-out path marker.
        let non_heldout = dir.join("train/out");
        let err = run(&Inputs {
            input: &tssb,
            licence_cache: &cache,
            train_repos: None,
            train_texts: &[],
            seed: DEFAULT_SEED,
            max_projects: DEFAULT_MAX_PROJECTS,
            out_dir: &non_heldout,
            threads: 1,
        })
        .unwrap_err();
        assert!(err.contains("held-out"), "{err}");

        // Must error (not skip) when a required boolean key is missing.
        let bad_tssb = dir.join("bad.jsonl");
        fs::write(&bad_tssb, "{\"likely_bug\": \"yes\"}\n").unwrap();
        let out = dir.join("heldout/bad");
        let err = run(&Inputs {
            input: &bad_tssb,
            licence_cache: &cache,
            train_repos: None,
            train_texts: &[],
            seed: DEFAULT_SEED,
            max_projects: DEFAULT_MAX_PROJECTS,
            out_dir: &out,
            threads: 1,
        })
        .unwrap_err();
        assert!(err.contains("non-bool"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }
}
