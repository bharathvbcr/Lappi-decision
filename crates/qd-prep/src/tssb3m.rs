//! `qd-prep tssb-3m`: the pre-registered Zenodo TSSB-3M natural-bug held-out builder
//! (`campaign/natural-bug-tssb-heldout-preregistered.json`).
//!
//! Selection runs in six fixed steps, counting every removal by reason:
//! 1. Strict boolean row filter: `likely_bug == true && comodified == false && in_function == true`.
//!    A row missing any of these keys or holding a non-bool value is a hard error, never a skip.
//! 2. Language: `file_path` ends in `.py` AND `qd_lang::language_from_path` admits it.
//! 3. Project licence: resolved from the `csn_licences.py`-format cache; admitted only when
//!    `status == "found"` and `convert_licence::classify` returns `Tier::Allow`.
//! 4. Train-side decontamination:
//!    - project repository name/url in any train-repo list is dropped;
//!    - word 8-gram containment (`containment::word_ngrams`, threshold 0.5) of `before` and
//!      `after` against train pool texts drops contained rows.
//! 5. One row per project: keep the row with the smallest `sha256("{seed}|{project}|{commit_sha}|{file_path}")`.
//! 6. Size cap: rank surviving projects by `sha256("{seed}|{project_url}")` and keep the first
//!    `max_projects` (default 500). Fewer than 500 survivors are reported honestly; no step is relaxed.
//!
//! The output directory MUST carry a held-out path marker (`heldout::check_held_out_path`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{Value, json};

use crate::blake2b::Keyed;
use crate::containment::word_ngrams;
use crate::convert_licence::{self, Tier};
use crate::files::{read_bounded, write_new_dir, write_synced_new};
use crate::heldout::check_held_out_path;
use crate::sha256::sha256_hex;

pub const DEFAULT_SEED: u64 = 20_261_006;
pub const DEFAULT_MAX_PROJECTS: usize = 500;
pub const CONTAINMENT_N: usize = 8;
pub const CONTAINMENT_THRESHOLD: f64 = 0.5;
pub const ROWS_FILENAME: &str = "tssb-v1.jsonl";
pub const MANIFEST_FILENAME: &str = "manifest.json";

/// Inputs to `qd-prep tssb-3m`.
pub struct Inputs<'a> {
    /// Path to `tssb_data_3M.zip`, a directory of `.jsonl`/`.jsonl.gz` files, or a single file.
    pub input: &'a Path,
    /// `csn_licences.py`-style licence cache JSON mapping project URL or `owner/repo` -> status/key.
    pub licence_cache: &'a Path,
    /// Optional files listing train repository names (`owner/repo` or URL, one per line or JSON).
    pub train_repos: &'a [PathBuf],
    /// Optional JSONL files of train pool texts (`{"text": "..."}`) for word 8-gram decontamination.
    pub train_texts: &'a [PathBuf],
    /// Output directory; MUST carry a `heldout` / `held_out` / `held-out` path segment.
    pub out_dir: &'a Path,
    /// Selection hash seed (default `20261006`).
    pub seed: u64,
    /// Maximum surviving projects (default `500`).
    pub max_projects: usize,
}

#[derive(Debug, Clone)]
struct LicenceEntry {
    status: String,
    key: String,
}

#[derive(Debug, Clone)]
struct SelectedRow {
    project: String,
    project_url: String,
    commit_sha: String,
    parent_sha: String,
    file_path: String,
    sstub_pattern: String,
    licence_key: String,
    selection_hash: String,
    before: String,
    after: String,
    diff: String,
}

#[derive(Debug, Default)]
struct Counts {
    total_rows: u64,
    removed_step1_filter: u64,
    removed_step2_language: u64,
    removed_step3_licence: u64,
    removed_step3_by_reason: BTreeMap<String, u64>,
    removed_step4_train_repo: u64,
    removed_step4_containment: u64,
    removed_step5_per_project_dedup: u64,
    removed_step6_size_cap: u64,
}

fn normalise_repo(raw: &str) -> String {
    let s = raw.trim().trim_end_matches('/').trim_end_matches(".git");
    let lower = s.to_ascii_lowercase();
    for prefix in [
        "https://github.com/",
        "http://github.com/",
        "github.com/",
        "git@github.com:",
    ] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            return rest.to_string();
        }
    }
    lower
}

fn load_licence_cache(path: &Path) -> Result<HashMap<String, LicenceEntry>, String> {
    let bytes = read_bounded(path, 256 << 20, "licence-cache")?;
    let val: Value = serde_json::from_slice(&bytes)
        .map_err(|e| format!("{}: not valid JSON: {e}", path.display()))?;
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{}: licence cache must be a JSON object", path.display()))?;
    // Support either top-level {repo: {status, key/spdx_id}} or {"repos": {...}}.
    let map = obj.get("repos").and_then(Value::as_object).unwrap_or(obj);
    let mut out = HashMap::with_capacity(map.len());
    for (k, v) in map {
        let Some(rec) = v.as_object() else {
            continue;
        };
        let status = rec
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("missing_status")
            .to_string();
        let key = rec
            .get("key")
            .or_else(|| rec.get("spdx_id"))
            .or_else(|| rec.get("licence"))
            .or_else(|| rec.get("license"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        out.insert(normalise_repo(k), LicenceEntry { status, key });
    }
    Ok(out)
}

fn load_train_repos(paths: &[PathBuf]) -> Result<HashSet<String>, String> {
    let mut set = HashSet::new();
    for path in paths {
        let bytes = read_bounded(path, 128 << 20, "train-repos")?;
        let text =
            String::from_utf8(bytes).map_err(|e| format!("{}: not UTF-8: {e}", path.display()))?;
        let trimmed = text.trim();
        if trimmed.starts_with('[') || trimmed.starts_with('{') {
            let val: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("{}: invalid JSON: {e}", path.display()))?;
            if let Some(arr) = val.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        set.insert(normalise_repo(s));
                    }
                }
            } else if let Some(obj) = val.as_object() {
                if let Some(repos) = obj.get("repositories").and_then(Value::as_array) {
                    for item in repos {
                        if let Some(s) = item.as_str() {
                            set.insert(normalise_repo(s));
                        } else if let Some(s) = item
                            .get("name")
                            .or_else(|| item.get("url"))
                            .and_then(Value::as_str)
                        {
                            set.insert(normalise_repo(s));
                        }
                    }
                }
                for key in obj.keys() {
                    if key.contains('/') {
                        set.insert(normalise_repo(key));
                    }
                }
            }
        } else {
            for line in text.lines() {
                let l = line.trim();
                if !l.is_empty() && !l.starts_with('#') {
                    set.insert(normalise_repo(l));
                }
            }
        }
    }
    Ok(set)
}

struct TrainNgramIndex {
    /// Distinct 8-gram hashes for each train document, plus an inverted index hash -> doc ids.
    doc_sizes: Vec<usize>,
    inverted: HashMap<u64, Vec<usize>>,
}

impl TrainNgramIndex {
    fn build(paths: &[PathBuf], hasher: &Keyed) -> Result<Self, String> {
        let mut doc_sizes = Vec::new();
        let mut inverted: HashMap<u64, Vec<usize>> = HashMap::new();
        for path in paths {
            let file =
                File::open(path).map_err(|e| format!("{}: cannot open: {e}", path.display()))?;
            let reader = BufReader::new(file);
            for (idx, line) in reader.lines().enumerate() {
                let line = line.map_err(|e| format!("{}:{}: {e}", path.display(), idx + 1))?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val: Value = serde_json::from_str(trimmed)
                    .map_err(|e| format!("{}:{}: invalid JSON: {e}", path.display(), idx + 1))?;
                let text = val
                    .get("text")
                    .or_else(|| val.get("context"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let grams = word_ngrams(text, CONTAINMENT_N, hasher)?;
                let mut distinct: Vec<u64> = grams;
                distinct.sort_unstable();
                distinct.dedup();
                if distinct.is_empty() {
                    continue;
                }
                let doc_id = doc_sizes.len();
                doc_sizes.push(distinct.len());
                for g in distinct {
                    inverted.entry(g).or_default().push(doc_id);
                }
            }
        }
        Ok(Self {
            doc_sizes,
            inverted,
        })
    }

    fn is_contained(&self, text: &str, hasher: &Keyed) -> Result<bool, String> {
        if self.doc_sizes.is_empty() {
            return Ok(false);
        }
        let mut grams = word_ngrams(text, CONTAINMENT_N, hasher)?;
        grams.sort_unstable();
        grams.dedup();
        if grams.is_empty() {
            return Ok(false);
        }
        let mut hits: HashMap<usize, usize> = HashMap::new();
        let row_size = grams.len() as f64;
        for g in &grams {
            if let Some(docs) = self.inverted.get(g) {
                for &doc_id in docs {
                    let count = hits.entry(doc_id).or_insert(0);
                    *count += 1;
                    // Check containment in both directions (row in train doc OR train doc in row).
                    let doc_size = self.doc_sizes[doc_id] as f64;
                    if (*count as f64 / row_size) >= CONTAINMENT_THRESHOLD
                        || (*count as f64 / doc_size) >= CONTAINMENT_THRESHOLD
                    {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }
}

fn require_bool(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    where_: &str,
) -> Result<bool, String> {
    match obj.get(key) {
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => Err(format!("{where_}: `{key}` must be a boolean, got {other}")),
        None => Err(format!("{where_}: missing required boolean key `{key}`")),
    }
}

fn opt_str(obj: &serde_json::Map<String, Value>, key: &str) -> String {
    obj.get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

#[allow(clippy::too_many_arguments)]
fn process_jsonl_reader<R: BufRead>(
    reader: R,
    source_label: &str,
    licences: &HashMap<String, LicenceEntry>,
    train_repos: &HashSet<String>,
    train_index: &TrainNgramIndex,
    hasher: &Keyed,
    seed: u64,
    counts: &mut Counts,
    per_project: &mut BTreeMap<String, SelectedRow>,
) -> Result<(), String> {
    for (line_idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("{source_label}:{}: {e}", line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let where_ = format!("{source_label}:{}", line_idx + 1);
        let val: Value =
            serde_json::from_str(trimmed).map_err(|e| format!("{where_}: invalid JSON: {e}"))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("{where_}: row must be a JSON object"))?;

        counts.total_rows += 1;

        // Step 1: strict boolean row filter.
        let likely_bug = require_bool(obj, "likely_bug", &where_)?;
        let comodified = require_bool(obj, "comodified", &where_)?;
        let in_function = require_bool(obj, "in_function", &where_)?;
        if !(likely_bug && !comodified && in_function) {
            counts.removed_step1_filter += 1;
            continue;
        }

        // Step 2: Language (.py + qd-lang admission).
        let file_path = opt_str(obj, "file_path");
        if !file_path.ends_with(".py") || qd_lang::language_from_path(&file_path).is_none() {
            counts.removed_step2_language += 1;
            continue;
        }

        // Step 3: Project licence via cache + convert_licence::classify.
        let project = opt_str(obj, "project");
        let project_url = opt_str(obj, "project_url");
        let norm_url = normalise_repo(&project_url);
        let norm_proj = normalise_repo(&project);
        let lic = licences.get(&norm_url).or_else(|| licences.get(&norm_proj));
        let licence_key = match lic {
            Some(entry) if entry.status == "found" => {
                let (norm_id, tier) = convert_licence::classify(&entry.key);
                if tier == Tier::Allow {
                    norm_id
                } else {
                    counts.removed_step3_licence += 1;
                    *counts
                        .removed_step3_by_reason
                        .entry(format!("found:{norm_id}:{}", tier.as_str()))
                        .or_insert(0) += 1;
                    continue;
                }
            }
            Some(entry) => {
                counts.removed_step3_licence += 1;
                *counts
                    .removed_step3_by_reason
                    .entry(format!("{}:{}", entry.status, entry.key))
                    .or_insert(0) += 1;
                continue;
            }
            None => {
                counts.removed_step3_licence += 1;
                *counts
                    .removed_step3_by_reason
                    .entry("not_in_cache".to_string())
                    .or_insert(0) += 1;
                continue;
            }
        };

        // Step 4: Train-side decontamination (repo list + word 8-gram containment on before/after).
        if train_repos.contains(&norm_url) || train_repos.contains(&norm_proj) {
            counts.removed_step4_train_repo += 1;
            continue;
        }
        let before = opt_str(obj, "before");
        let after = opt_str(obj, "after");
        if train_index.is_contained(&before, hasher)? || train_index.is_contained(&after, hasher)? {
            counts.removed_step4_containment += 1;
            continue;
        }

        // Step 5: One row per project, smallest sha256(seed|project|commit_sha|file_path).
        let commit_sha = opt_str(obj, "commit_sha");
        let parent_sha = opt_str(obj, "parent_sha");
        let sstub_pattern = opt_str(obj, "sstub_pattern");
        let diff = opt_str(obj, "diff");
        let hash_input = format!("{seed}|{project}|{commit_sha}|{file_path}");
        let selection_hash = sha256_hex(hash_input.as_bytes());
        let project_key = if !project_url.is_empty() {
            project_url.clone()
        } else {
            project.clone()
        };

        let candidate = SelectedRow {
            project,
            project_url: project_key.clone(),
            commit_sha,
            parent_sha,
            file_path,
            sstub_pattern,
            licence_key,
            selection_hash,
            before,
            after,
            diff,
        };

        match per_project.get_mut(&project_key) {
            Some(existing) => {
                counts.removed_step5_per_project_dedup += 1;
                if candidate.selection_hash < existing.selection_hash {
                    *existing = candidate;
                }
            }
            None => {
                per_project.insert(project_key, candidate);
            }
        }
    }
    Ok(())
}

fn stream_gzip_file<F>(path: &Path, mut consume: F) -> Result<(), String>
where
    F: FnMut(&mut dyn BufRead) -> Result<(), String>,
{
    let mut child = Command::new("gzip")
        .arg("-dc")
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawning gzip -dc for {}: {e}", path.display()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "gzip stdout unavailable".to_string())?;
    let mut reader = BufReader::new(stdout);
    let res = consume(&mut reader);
    let status = child
        .wait()
        .map_err(|e| format!("waiting on gzip for {}: {e}", path.display()))?;
    res?;
    if !status.success() {
        return Err(format!("gzip -dc failed on {} ({status})", path.display()));
    }
    Ok(())
}

fn stream_zip_members<F>(zip_path: &Path, mut consume: F) -> Result<(), String>
where
    F: FnMut(&str, &mut dyn BufRead) -> Result<(), String>,
{
    let list_out = Command::new("unzip")
        .arg("-Z1")
        .arg(zip_path)
        .output()
        .map_err(|e| format!("running unzip -Z1 on {}: {e}", zip_path.display()))?;
    if !list_out.status.success() {
        return Err(format!(
            "unzip -Z1 failed on {}: {}",
            zip_path.display(),
            String::from_utf8_lossy(&list_out.stderr)
        ));
    }
    let mut members: Vec<String> = String::from_utf8_lossy(&list_out.stdout)
        .lines()
        .map(str::trim)
        .filter(|m| m.ends_with(".jsonl.gz") || m.ends_with(".jsonl"))
        .map(str::to_string)
        .collect();
    members.sort();

    for member in members {
        if member.ends_with(".jsonl.gz") {
            let mut unzip = Command::new("unzip")
                .arg("-p")
                .arg(zip_path)
                .arg(&member)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("spawning unzip -p for {member}: {e}"))?;
            let unzip_out = unzip
                .stdout
                .take()
                .ok_or_else(|| "unzip stdout unavailable".to_string())?;
            let mut gzip = Command::new("gzip")
                .arg("-dc")
                .stdin(Stdio::from(unzip_out))
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("spawning gzip -dc for {member}: {e}"))?;
            let gzip_out = gzip
                .stdout
                .take()
                .ok_or_else(|| "gzip stdout unavailable".to_string())?;
            let mut reader = BufReader::new(gzip_out);
            let res = consume(&member, &mut reader);
            let gzip_status = gzip.wait().map_err(|e| format!("gzip wait: {e}"))?;
            let unzip_status = unzip.wait().map_err(|e| format!("unzip wait: {e}"))?;
            res?;
            if !unzip_status.success() || !gzip_status.success() {
                return Err(format!(
                    "streaming {member} from {} failed (unzip={unzip_status}, gzip={gzip_status})",
                    zip_path.display()
                ));
            }
        } else {
            let mut unzip = Command::new("unzip")
                .arg("-p")
                .arg(zip_path)
                .arg(&member)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("spawning unzip -p for {member}: {e}"))?;
            let unzip_out = unzip
                .stdout
                .take()
                .ok_or_else(|| "unzip stdout unavailable".to_string())?;
            let mut reader = BufReader::new(unzip_out);
            let res = consume(&member, &mut reader);
            let status = unzip.wait().map_err(|e| format!("unzip wait: {e}"))?;
            res?;
            if !status.success() {
                return Err(format!("unzip -p failed for {member} ({status})"));
            }
        }
    }
    Ok(())
}

/// Run the pre-registered TSSB-3M held-out builder.
pub fn run(inputs: &Inputs<'_>) -> Result<String, String> {
    check_held_out_path(inputs.out_dir)?;
    if inputs.out_dir.exists() {
        return Err(format!(
            "{} already exists; refusing to overwrite",
            inputs.out_dir.display()
        ));
    }

    let licences = load_licence_cache(inputs.licence_cache)?;
    let train_repos = load_train_repos(inputs.train_repos)?;
    let hasher = Keyed::new(&[], 8)?;
    let train_index = TrainNgramIndex::build(inputs.train_texts, &hasher)?;

    let mut counts = Counts::default();
    let mut per_project: BTreeMap<String, SelectedRow> = BTreeMap::new();

    if inputs.input.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(inputs.input)
            .map_err(|e| format!("{}: cannot read dir: {e}", inputs.input.display()))?
            .filter_map(|e| e.ok().map(|d| d.path()))
            .filter(|p| {
                p.to_string_lossy().ends_with(".jsonl")
                    || p.to_string_lossy().ends_with(".jsonl.gz")
            })
            .collect();
        entries.sort();
        for path in entries {
            let label = path.display().to_string();
            if label.ends_with(".jsonl.gz") {
                stream_gzip_file(&path, |reader| {
                    process_jsonl_reader(
                        reader,
                        &label,
                        &licences,
                        &train_repos,
                        &train_index,
                        &hasher,
                        inputs.seed,
                        &mut counts,
                        &mut per_project,
                    )
                })?;
            } else {
                let file = File::open(&path).map_err(|e| format!("{label}: {e}"))?;
                let reader = BufReader::new(file);
                process_jsonl_reader(
                    reader,
                    &label,
                    &licences,
                    &train_repos,
                    &train_index,
                    &hasher,
                    inputs.seed,
                    &mut counts,
                    &mut per_project,
                )?;
            }
        }
    } else if inputs.input.to_string_lossy().ends_with(".zip") {
        stream_zip_members(inputs.input, |member, reader| {
            process_jsonl_reader(
                reader,
                member,
                &licences,
                &train_repos,
                &train_index,
                &hasher,
                inputs.seed,
                &mut counts,
                &mut per_project,
            )
        })?;
    } else if inputs.input.to_string_lossy().ends_with(".jsonl.gz") {
        let label = inputs.input.display().to_string();
        stream_gzip_file(inputs.input, |reader| {
            process_jsonl_reader(
                reader,
                &label,
                &licences,
                &train_repos,
                &train_index,
                &hasher,
                inputs.seed,
                &mut counts,
                &mut per_project,
            )
        })?;
    } else {
        let label = inputs.input.display().to_string();
        let file = File::open(inputs.input).map_err(|e| format!("{label}: {e}"))?;
        let reader = BufReader::new(file);
        process_jsonl_reader(
            reader,
            &label,
            &licences,
            &train_repos,
            &train_index,
            &hasher,
            inputs.seed,
            &mut counts,
            &mut per_project,
        )?;
    }

    // Step 6: Rank surviving projects by sha256("{seed}|{project_url}") and keep first max_projects.
    let mut ranked: Vec<(String, SelectedRow)> = per_project
        .into_values()
        .map(|row| {
            let rank_hash = sha256_hex(format!("{}|{}", inputs.seed, row.project_url).as_bytes());
            (rank_hash, row)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0));

    if ranked.len() > inputs.max_projects {
        counts.removed_step6_size_cap = (ranked.len() - inputs.max_projects) as u64;
        ranked.truncate(inputs.max_projects);
    }

    let mut rows_bytes = Vec::new();
    let mut by_sstub: BTreeMap<String, u64> = BTreeMap::new();
    for (rank_hash, row) in &ranked {
        *by_sstub.entry(row.sstub_pattern.clone()).or_insert(0) += 1;
        let rec = json!({
            "project": row.project,
            "project_url": row.project_url,
            "commit_sha": row.commit_sha,
            "parent_sha": row.parent_sha,
            "file_path": row.file_path,
            "sstub_pattern": row.sstub_pattern,
            "licence_key": row.licence_key,
            "selection_hash": row.selection_hash,
            "project_rank_hash": rank_hash,
            "before": row.before,
            "after": row.after,
            "diff": row.diff,
        });
        let line = serde_json::to_vec(&rec).map_err(|e| e.to_string())?;
        rows_bytes.extend_from_slice(&line);
        rows_bytes.push(b'\n');
    }

    let rows_sha = sha256_hex(&rows_bytes);
    let manifest = json!({
        "schema": "qd-tssb3m-heldout/v1",
        "seed": inputs.seed,
        "max_projects": inputs.max_projects,
        "containment_n": CONTAINMENT_N,
        "containment_threshold": CONTAINMENT_THRESHOLD,
        "rows_file": ROWS_FILENAME,
        "rows_sha256": rows_sha,
        "survivors": ranked.len(),
        "distinct_projects": ranked.len(),
        "survivors_by_sstub_pattern": by_sstub,
        "counts": {
            "total_rows": counts.total_rows,
            "removed_step1_filter": counts.removed_step1_filter,
            "removed_step2_language": counts.removed_step2_language,
            "removed_step3_licence": counts.removed_step3_licence,
            "removed_step3_by_reason": counts.removed_step3_by_reason,
            "removed_step4_train_repo": counts.removed_step4_train_repo,
            "removed_step4_containment": counts.removed_step4_containment,
            "removed_step5_per_project_dedup": counts.removed_step5_per_project_dedup,
            "removed_step6_size_cap": counts.removed_step6_size_cap,
        },
        "caveats": [
            "Pretraining exposure is assumed: TSSB-3M commits predate 2022 and the base model may have seen them.",
            "The licence is today's detected default-branch licence, not the licence at the commit."
        ]
    });
    let mut manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    manifest_bytes.push(b'\n');

    if let Some(parent) = inputs.out_dir.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("{}: cannot create parent dir: {e}", parent.display()))?;
    }
    write_new_dir(inputs.out_dir, |dir| {
        write_synced_new(&dir.join(ROWS_FILENAME), &rows_bytes)?;
        write_synced_new(&dir.join(MANIFEST_FILENAME), &manifest_bytes)?;
        Ok(())
    })?;

    Ok(format!(
        "tssb-3m: {} survivor(s) from {} row(s) -> {}",
        ranked.len(),
        counts.total_rows,
        inputs.out_dir.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("qd-prep-tssb3m-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn refuses_output_path_without_heldout_marker() {
        let base = temp_dir("no-marker");
        let input = base.join("in.jsonl");
        let lic = base.join("lic.json");
        fs::write(&input, "").unwrap();
        fs::write(&lic, "{}").unwrap();
        let out = base.join("train-output");
        let err = run(&Inputs {
            input: &input,
            licence_cache: &lic,
            train_repos: &[],
            train_texts: &[],
            out_dir: &out,
            seed: DEFAULT_SEED,
            max_projects: 500,
        })
        .unwrap_err();
        assert!(
            err.contains("heldout"),
            "expected heldout refusal, got: {err}"
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn non_bool_step1_field_is_hard_error_not_skip() {
        let base = temp_dir("non-bool");
        let input = base.join("in.jsonl");
        let lic = base.join("lic.json");
        fs::write(
            &input,
            r#"{"likely_bug":"yes","comodified":false,"in_function":true,"file_path":"a.py"}"#,
        )
        .unwrap();
        fs::write(&lic, "{}").unwrap();
        let out = base.join("heldout").join("tssb-v1");
        let err = run(&Inputs {
            input: &input,
            licence_cache: &lic,
            train_repos: &[],
            train_texts: &[],
            out_dir: &out,
            seed: DEFAULT_SEED,
            max_projects: 500,
        })
        .unwrap_err();
        assert!(err.contains("must be a boolean"), "{err}");
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn six_step_pipeline_filters_decontaminates_and_caps_deterministically() {
        let base = temp_dir("six-steps");
        let input = base.join("in.jsonl");
        let lic = base.join("lic.json");
        let train_repos = base.join("train_repos.txt");
        let train_texts = base.join("train_texts.jsonl");

        let rows = [
            // Filtered step 1 (comodified=true)
            json!({"project":"o/r1","project_url":"https://github.com/o/r1","commit_sha":"c1","parent_sha":"p1","file_path":"a.py","likely_bug":true,"comodified":true,"in_function":true,"before":"def f(): return 1","after":"def f(): return 2","diff":"","sstub_pattern":"CHANGE_NUMERAL"}),
            // Filtered step 2 (not .py)
            json!({"project":"o/r1","project_url":"https://github.com/o/r1","commit_sha":"c2","parent_sha":"p2","file_path":"a.js","likely_bug":true,"comodified":false,"in_function":true,"before":"x","after":"y","diff":"","sstub_pattern":"CHANGE_NUMERAL"}),
            // Filtered step 3 (disqualifying licence)
            json!({"project":"o/nc","project_url":"https://github.com/o/nc","commit_sha":"c3","parent_sha":"p3","file_path":"a.py","likely_bug":true,"comodified":false,"in_function":true,"before":"x","after":"y","diff":"","sstub_pattern":"CHANGE_NUMERAL"}),
            // Filtered step 4 (train repo)
            json!({"project":"o/train","project_url":"https://github.com/o/train","commit_sha":"c4","parent_sha":"p4","file_path":"a.py","likely_bug":true,"comodified":false,"in_function":true,"before":"x","after":"y","diff":"","sstub_pattern":"CHANGE_NUMERAL"}),
            // Filtered step 4 (8-gram containment)
            json!({"project":"o/cont","project_url":"https://github.com/o/cont","commit_sha":"c5","parent_sha":"p5","file_path":"a.py","likely_bug":true,"comodified":false,"in_function":true,"before":"alpha beta gamma delta epsilon zeta eta theta iota kappa","after":"def g(): return 0","diff":"","sstub_pattern":"CHANGE_NUMERAL"}),
            // Survivor project A (two rows -> deduped to 1 in step 5)
            json!({"project":"o/good1","project_url":"https://github.com/o/good1","commit_sha":"c6a","parent_sha":"p6a","file_path":"a.py","likely_bug":true,"comodified":false,"in_function":true,"before":"def add(x, y): return x - y","after":"def add(x, y): return x + y","diff":"","sstub_pattern":"CHANGE_OPERATOR"}),
            json!({"project":"o/good1","project_url":"https://github.com/o/good1","commit_sha":"c6b","parent_sha":"p6b","file_path":"b.py","likely_bug":true,"comodified":false,"in_function":true,"before":"def mul(x, y): return x + y","after":"def mul(x, y): return x * y","diff":"","sstub_pattern":"CHANGE_OPERATOR"}),
            // Survivor project B
            json!({"project":"o/good2","project_url":"https://github.com/o/good2","commit_sha":"c7","parent_sha":"p7","file_path":"c.py","likely_bug":true,"comodified":false,"in_function":true,"before":"def sub(x, y): return x + y","after":"def sub(x, y): return x - y","diff":"","sstub_pattern":"CHANGE_OPERATOR"}),
            // Survivor project C (will be capped when max_projects=2)
            json!({"project":"o/good3","project_url":"https://github.com/o/good3","commit_sha":"c8","parent_sha":"p8","file_path":"d.py","likely_bug":true,"comodified":false,"in_function":true,"before":"def div(x, y): return x * y","after":"def div(x, y): return x / y","diff":"","sstub_pattern":"CHANGE_OPERATOR"}),
        ];
        let jsonl = rows
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        fs::write(&input, jsonl).unwrap();
        fs::write(
            &lic,
            serde_json::to_string(&json!({
                "https://github.com/o/r1": {"status": "found", "key": "mit"},
                "https://github.com/o/nc": {"status": "found", "key": "cc-by-nc-4.0"},
                "https://github.com/o/train": {"status": "found", "key": "mit"},
                "https://github.com/o/cont": {"status": "found", "key": "mit"},
                "https://github.com/o/good1": {"status": "found", "key": "mit"},
                "https://github.com/o/good2": {"status": "found", "key": "apache-2.0"},
                "https://github.com/o/good3": {"status": "found", "key": "bsd-3-clause"},
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(&train_repos, "o/train\n").unwrap();
        fs::write(
            &train_texts,
            "{\"text\": \"alpha beta gamma delta epsilon zeta eta theta iota kappa\"}\n",
        )
        .unwrap();

        let out = base.join("heldout").join("tssb-v1");
        run(&Inputs {
            input: &input,
            licence_cache: &lic,
            train_repos: &[train_repos],
            train_texts: &[train_texts],
            out_dir: &out,
            seed: DEFAULT_SEED,
            max_projects: 2,
        })
        .unwrap();

        let manifest: Value =
            serde_json::from_slice(&fs::read(out.join(MANIFEST_FILENAME)).unwrap()).unwrap();
        assert_eq!(manifest["survivors"], 2);
        assert_eq!(manifest["counts"]["total_rows"], 9);
        assert_eq!(manifest["counts"]["removed_step1_filter"], 1);
        assert_eq!(manifest["counts"]["removed_step2_language"], 1);
        assert_eq!(manifest["counts"]["removed_step3_licence"], 1);
        assert_eq!(manifest["counts"]["removed_step4_train_repo"], 1);
        assert_eq!(manifest["counts"]["removed_step4_containment"], 1);
        assert_eq!(manifest["counts"]["removed_step5_per_project_dedup"], 1);
        assert_eq!(manifest["counts"]["removed_step6_size_cap"], 1);

        let out_lines: Vec<String> = fs::read_to_string(out.join(ROWS_FILENAME))
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(out_lines.len(), 2);
        let _ = fs::remove_dir_all(&base);
    }

    /// Ported from PR #50's `tssb_heldout` builder (dropped as a duplicate): the same six steps,
    /// read through a real `.zip` whose member is a `.jsonl.gz`, the shape of `tssb_data_3M.zip`.
    #[test]
    fn streams_zip_with_jsonl_gz_members_through_all_six_steps() {
        use std::io::Write;
        let base = temp_dir("zip-e2e");
        let row = |project: &str, sha: &str, file_path: &str, before: &str, after: &str| {
            json!({
                "project": project,
                "project_url": format!("https://github.com/{project}"),
                "commit_sha": sha,
                "parent_sha": format!("parent-{sha}"),
                "file_path": file_path,
                "likely_bug": true,
                "comodified": false,
                "in_function": true,
                "diff": "-x\n+y",
                "before": before,
                "after": after,
                "sstub_pattern": "CHANGE_OPERATOR",
                "edit_script": "replace",
            })
        };
        let mut comodified = row(
            "org/a",
            "c1",
            "a.py",
            "def f(x): return x + 1",
            "def f(x): return x + 2",
        );
        comodified["comodified"] = json!(true);
        let rows = [
            comodified,
            row(
                "org/a",
                "c2",
                "a.js",
                "function f(x) { return x; }",
                "function f(x) { return x + 1; }",
            ),
            row(
                "org/gpl",
                "c3",
                "g.py",
                "def g(x): return x - 1",
                "def g(x): return x + 1",
            ),
            row(
                "org/trainrepo",
                "c4",
                "t.py",
                "def t(x): return x",
                "def t(x): return x + 1",
            ),
            row(
                "org/leaked",
                "c5",
                "l.py",
                "alpha beta gamma delta epsilon zeta eta theta iota kappa",
                "alpha beta gamma delta epsilon zeta eta theta iota lambda",
            ),
            row(
                "org/keep1",
                "c6",
                "k1.py",
                "def k1(a, b): return a == b",
                "def k1(a, b): return a != b",
            ),
            row(
                "org/keep1",
                "c7",
                "k1_alt.py",
                "def k1b(a, b): return a < b",
                "def k1b(a, b): return a <= b",
            ),
            row(
                "org/keep2",
                "c8",
                "k2.py",
                "def k2(n): return n * 2",
                "def k2(n): return n * 3",
            ),
            row(
                "org/keep3",
                "c9",
                "k3.py",
                "def k3(s): return s.strip()",
                "def k3(s): return s.lstrip()",
            ),
        ];
        let body: String = rows
            .iter()
            .map(|r| serde_json::to_string(r).unwrap() + "\n")
            .collect();
        let gz_path = base.join("file-0.jsonl.gz");
        let mut gzip = Command::new("gzip")
            .arg("-c")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        gzip.stdin
            .take()
            .unwrap()
            .write_all(body.as_bytes())
            .unwrap();
        let gz_out = gzip.wait_with_output().unwrap();
        assert!(gz_out.status.success());
        fs::write(&gz_path, &gz_out.stdout).unwrap();
        let zip_path = base.join("tssb_sample.zip");
        let zipped = Command::new("python3")
            .arg("-c")
            .arg(
                "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1], 'w'); \
                 z.write(sys.argv[2], 'data/file-0.jsonl.gz'); z.close()",
            )
            .arg(&zip_path)
            .arg(&gz_path)
            .status()
            .unwrap();
        assert!(zipped.success());

        let lic = base.join("lic.json");
        fs::write(
            &lic,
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
        let train_repos = base.join("train_repos.txt");
        fs::write(&train_repos, "org/trainrepo\n").unwrap();
        let train_texts = base.join("train_texts.jsonl");
        fs::write(
            &train_texts,
            "{\"text\":\"alpha beta gamma delta epsilon zeta eta theta iota kappa\"}\n",
        )
        .unwrap();

        let out = base.join("heldout").join("tssb-v1");
        run(&Inputs {
            input: &zip_path,
            licence_cache: &lic,
            train_repos: &[train_repos],
            train_texts: &[train_texts],
            out_dir: &out,
            seed: DEFAULT_SEED,
            max_projects: 2,
        })
        .expect("builder succeeds on a zip of jsonl.gz members");
        let manifest: Value =
            serde_json::from_slice(&fs::read(out.join(MANIFEST_FILENAME)).unwrap()).unwrap();
        assert_eq!(manifest["counts"]["total_rows"], 9);
        assert_eq!(manifest["counts"]["removed_step1_filter"], 1);
        assert_eq!(manifest["counts"]["removed_step2_language"], 1);
        assert_eq!(manifest["counts"]["removed_step3_licence"], 1);
        assert_eq!(manifest["counts"]["removed_step4_train_repo"], 1);
        assert_eq!(manifest["counts"]["removed_step4_containment"], 1);
        assert_eq!(manifest["counts"]["removed_step5_per_project_dedup"], 1);
        assert_eq!(manifest["counts"]["removed_step6_size_cap"], 1);
        assert_eq!(manifest["survivors"], 2);
        let kept = fs::read_to_string(out.join(ROWS_FILENAME)).unwrap();
        assert_eq!(kept.lines().count(), 2);
        let _ = fs::remove_dir_all(&base);
    }
}
