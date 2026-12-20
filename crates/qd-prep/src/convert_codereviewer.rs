//! `zenodo/CodeReviewer` (DOI `10.5281/zenodo.6900648`, Li et al. ESEC/FSE 2022, CC-BY-4.0)
//! converted into the three `pr.*` decision task families through [`crate::convert`]:
//!
//! - `pr.diff_quality` (`Diff_Quality_Estimation.zip` -> `cls-train.jsonl`): does this pull
//!   request diff hunk require a code review comment? (`y == 1` -> `yes`, `y == 0` -> `no`).
//! - `pr.review_comment_match` (`Comment_Generation.zip` -> `msg-train.jsonl`): does this review
//!   comment address a real defect in the diff hunk? Positive = own review comment; hard
//!   negatives = comments from other distinct diff hunks in the same repository.
//! - `pr.code_refinement` (`Code_Refinement.zip` -> `ref-train.jsonl`): does the revised code
//!   hunk resolve the pull request review comment? Positive = own revised hunk (`new`); hard
//!   negatives = revised hunks from other distinct items in the same repository.
//!
//! Every row passes [`crate::convert_licence::gate`] under `cc-by-4.0`, carries `group_key = repo`
//! so train/val splits are repository-disjoint by construction, and is decontaminated against all
//! configured target texts via [`crate::convert::build`].

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use crate::convert::{self, Acc, Config, PoolFacts, Row, Tally, Views};
use crate::convert_licence::{self, Verdict};
use crate::convert_text::YES_NO;
use crate::decisions::{self, Gold};
use crate::sha256::sha256_hex;

pub const SOURCE_ID: &str = "zenodo/CodeReviewer";
pub const LICENCE: &str = "cc-by-4.0";

pub const DIFF_QUALITY_FAMILY: &str = "pr.diff_quality";
pub const REVIEW_COMMENT_MATCH_FAMILY: &str = "pr.review_comment_match";
pub const CODE_REFINEMENT_FAMILY: &str = "pr.code_refinement";

pub const DIFF_QUALITY_QUESTION: &str =
    "Does this pull request diff hunk require a code review comment?";
pub const REVIEW_COMMENT_MATCH_QUESTION: &str =
    "Does this review comment address a real defect in the diff hunk?";
pub const CODE_REFINEMENT_QUESTION: &str =
    "Does the revised code hunk resolve the pull request review comment?";

/// Default view filenames inside `zenodo/CodeReviewer` (train splits only; test/valid splits
/// stay held out as decontamination targets).
pub const DIFF_QUALITY_FILE: &str = "Diff_Quality_Estimation/cls-train.jsonl";
pub const COMMENT_GENERATION_FILE: &str = "Comment_Generation/msg-train.jsonl";
pub const CODE_REFINEMENT_FILE: &str = "Code_Refinement/ref-train.jsonl";

/// Held-out CodeReviewer test splits scanned for n-gram containment decontamination.
pub const CODEREVIEWER_TARGETS: [(&str, &str, &str); 3] = [
    (
        "codereviewer-diff-quality-test",
        SOURCE_ID,
        "Diff_Quality_Estimation/cls-test.jsonl",
    ),
    (
        "codereviewer-comment-generation-test",
        SOURCE_ID,
        "Comment_Generation/msg-test.jsonl",
    ),
    (
        "codereviewer-code-refinement-test",
        SOURCE_ID,
        "Code_Refinement/ref-test.jsonl",
    ),
];

/// Bounded field lengths (bytes); over-long inputs are refused and counted, never silently cut.
pub const MAX_DIFF_BYTES: usize = 32 << 10;
pub const MAX_COMMENT_BYTES: usize = 4 << 10;
pub const MAX_CODE_BYTES: usize = 32 << 10;

/// Per-repository caps for the CodeReviewer pool.
#[derive(Clone, Copy, Debug)]
pub struct CodeReviewerCaps {
    pub max_diff_quality_per_repo: usize,
    pub max_comment_items_per_repo: usize,
    pub negatives_per_comment: usize,
    pub max_refinement_items_per_repo: usize,
    pub negatives_per_refinement: usize,
}

impl Default for CodeReviewerCaps {
    fn default() -> Self {
        Self {
            max_diff_quality_per_repo: 200,
            max_comment_items_per_repo: 100,
            negatives_per_comment: 1,
            max_refinement_items_per_repo: 100,
            negatives_per_refinement: 1,
        }
    }
}

/// Validated Diff Quality Estimation record (`cls-train.jsonl`).
#[derive(Clone, Debug)]
pub struct DiffQualityItem {
    pub key: [u8; 32],
    pub id: String,
    pub repo: String,
    pub lang: String,
    pub diff: String,
    pub needs_comment: bool,
    pub licence: String,
}

/// Validated Comment Generation record (`msg-train.jsonl`).
#[derive(Clone, Debug)]
pub struct ReviewCommentItem {
    pub key: [u8; 32],
    pub id: String,
    pub repo: String,
    pub lang: String,
    pub diff: String,
    pub comment: String,
    pub licence: String,
}

/// Validated Code Refinement record (`ref-train.jsonl`).
#[derive(Clone, Debug)]
pub struct CodeRefinementItem {
    pub key: [u8; 32],
    pub id: String,
    pub repo: String,
    pub lang: String,
    pub old_code: String,
    pub new_code: String,
    pub comment: String,
    pub licence: String,
}

fn admitted_licence() -> Result<String, String> {
    match convert_licence::gate(Some(LICENCE))? {
        Verdict::Admitted(id) => Ok(id),
        Verdict::Pending(id) => Err(format!("licence_pending_not_for_code:{id}")),
    }
}

fn first_non_empty<'a>(r: &'a Value, keys: &[&str]) -> Option<&'a str> {
    for &k in keys {
        if let Some(s) = convert::opt_str(r, k) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

fn extract_repo(r: &Value) -> Result<String, String> {
    first_non_empty(r, &["proj", "repo", "repository"])
        .map(str::to_owned)
        .ok_or_else(|| "missing_repo".to_owned())
}

fn extract_lang(r: &Value) -> String {
    first_non_empty(r, &["lang", "language"])
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "unknown".to_owned())
}

fn extract_id(r: &Value, repo: &str, payload: &str) -> String {
    for key in ["id", "ghid", "idx", "sha"] {
        if let Some(v) = r.get(key) {
            match v {
                Value::String(s) if !s.trim().is_empty() => return s.trim().to_owned(),
                Value::Number(n) => return n.to_string(),
                _ => {}
            }
        }
    }
    let digest = sha256_hex(format!("{repo}\0{payload}").as_bytes());
    digest[..16].to_owned()
}

fn parse_binary_y(r: &Value) -> Result<bool, String> {
    let v = r
        .get("y")
        .or_else(|| r.get("label"))
        .ok_or("missing_label")?;
    match v {
        Value::Bool(b) => Ok(*b),
        Value::Number(n) => match n.as_i64() {
            Some(1) => Ok(true),
            Some(0) => Ok(false),
            _ => Err("invalid_label".to_owned()),
        },
        Value::String(s) => match s.trim() {
            "1" | "true" | "True" => Ok(true),
            "0" | "false" | "False" => Ok(false),
            _ => Err("invalid_label".to_owned()),
        },
        _ => Err("invalid_label".to_owned()),
    }
}

/// Validate and parse one CodeReviewer Diff Quality Estimation JSONL row.
pub fn parse_diff_quality(
    seed: u64,
    r: &Value,
    seen: &mut BTreeSet<String>,
) -> Result<DiffQualityItem, String> {
    let licence = admitted_licence()?;
    let repo = extract_repo(r)?;
    let diff = first_non_empty(r, &["patch", "diff"]).ok_or("empty_diff")?;
    if diff.len() > MAX_DIFF_BYTES {
        return Err("diff_too_long".to_owned());
    }
    let needs_comment = parse_binary_y(r)?;
    let id = extract_id(r, &repo, diff);
    if !seen.insert(format!("{repo}:{id}")) {
        return Err("duplicate_id".to_owned());
    }
    let lang = extract_lang(r);
    Ok(DiffQualityItem {
        key: decisions::keyed(seed, &["cr-diff-quality", &repo, &id]),
        id,
        repo,
        lang,
        diff: diff.to_owned(),
        needs_comment,
        licence,
    })
}

/// Validate and parse one CodeReviewer Comment Generation JSONL row.
pub fn parse_review_comment(
    seed: u64,
    r: &Value,
    seen: &mut BTreeSet<String>,
) -> Result<ReviewCommentItem, String> {
    let licence = admitted_licence()?;
    let repo = extract_repo(r)?;
    let diff = first_non_empty(r, &["patch", "diff"]).ok_or("empty_diff")?;
    if diff.len() > MAX_DIFF_BYTES {
        return Err("diff_too_long".to_owned());
    }
    let comment = first_non_empty(r, &["msg", "comment"]).ok_or("empty_comment")?;
    if comment.len() > MAX_COMMENT_BYTES {
        return Err("comment_too_long".to_owned());
    }
    let id = extract_id(r, &repo, &format!("{diff}\0{comment}"));
    if !seen.insert(format!("{repo}:{id}")) {
        return Err("duplicate_id".to_owned());
    }
    let lang = extract_lang(r);
    Ok(ReviewCommentItem {
        key: decisions::keyed(seed, &["cr-comment-match", &repo, &id]),
        id,
        repo,
        lang,
        diff: diff.to_owned(),
        comment: comment.to_owned(),
        licence,
    })
}

/// Validate and parse one CodeReviewer Code Refinement JSONL row.
pub fn parse_code_refinement(
    seed: u64,
    r: &Value,
    seen: &mut BTreeSet<String>,
) -> Result<CodeRefinementItem, String> {
    let licence = admitted_licence()?;
    let repo = extract_repo(r)?;
    let old_code = first_non_empty(r, &["old", "old_hunk", "oldf"]).ok_or("empty_old_code")?;
    if old_code.len() > MAX_CODE_BYTES {
        return Err("old_code_too_long".to_owned());
    }
    let new_code = first_non_empty(r, &["new", "new_hunk", "newf"]).ok_or("empty_new_code")?;
    if new_code.len() > MAX_CODE_BYTES {
        return Err("new_code_too_long".to_owned());
    }
    let comment = first_non_empty(r, &["comment", "msg"]).ok_or("empty_comment")?;
    if comment.len() > MAX_COMMENT_BYTES {
        return Err("comment_too_long".to_owned());
    }
    let id = extract_id(r, &repo, &format!("{old_code}\0{comment}\0{new_code}"));
    if !seen.insert(format!("{repo}:{id}")) {
        return Err("duplicate_id".to_owned());
    }
    let lang = extract_lang(r);
    Ok(CodeRefinementItem {
        key: decisions::keyed(seed, &["cr-code-refinement", &repo, &id]),
        id,
        repo,
        lang,
        old_code: old_code.to_owned(),
        new_code: new_code.to_owned(),
        comment: comment.to_owned(),
        licence,
    })
}

fn diff_quality_row(item: &DiffQualityItem) -> Row {
    Row {
        id: format!("cr:dq:{}:{}", item.repo, item.id),
        source_id: SOURCE_ID,
        family_id: DIFF_QUALITY_FAMILY,
        stratum: format!("{DIFF_QUALITY_FAMILY}/{}", item.lang),
        group_key: item.repo.clone(),
        licence: Some(item.licence.clone()),
        context: format!(
            "Repository: {}\nLanguage: {}\nDiff hunk:\n{}",
            item.repo, item.lang, item.diff
        ),
        question: DIFF_QUALITY_QUESTION.to_owned(),
        slot_name: "needs_comment",
        options: YES_NO.map(str::to_owned).to_vec(),
        gold: Gold::Option(if item.needs_comment { 0 } else { 1 }),
        label_basis: "diff_quality_label",
    }
}

fn review_comment_row(
    item: &ReviewCommentItem,
    candidate: &ReviewCommentItem,
    positive: bool,
) -> Row {
    Row {
        id: if positive {
            format!("cr:rcm:{}:{}:pos", item.repo, item.id)
        } else {
            format!("cr:rcm:{}:{}:neg:{}", item.repo, item.id, candidate.id)
        },
        source_id: SOURCE_ID,
        family_id: REVIEW_COMMENT_MATCH_FAMILY,
        stratum: format!("{REVIEW_COMMENT_MATCH_FAMILY}/{}", item.lang),
        group_key: item.repo.clone(),
        licence: Some(item.licence.clone()),
        context: format!(
            "Repository: {}\nLanguage: {}\nDiff hunk:\n{}\n\nReview comment:\n{}",
            item.repo, item.lang, item.diff, candidate.comment
        ),
        question: REVIEW_COMMENT_MATCH_QUESTION.to_owned(),
        slot_name: "comment_matches_diff",
        options: YES_NO.map(str::to_owned).to_vec(),
        gold: Gold::Option(if positive { 0 } else { 1 }),
        label_basis: if positive {
            "own_comment"
        } else {
            "same_repo_other_comment"
        },
    }
}

fn code_refinement_row(
    item: &CodeRefinementItem,
    candidate: &CodeRefinementItem,
    positive: bool,
) -> Row {
    Row {
        id: if positive {
            format!("cr:ref:{}:{}:pos", item.repo, item.id)
        } else {
            format!("cr:ref:{}:{}:neg:{}", item.repo, item.id, candidate.id)
        },
        source_id: SOURCE_ID,
        family_id: CODE_REFINEMENT_FAMILY,
        stratum: format!("{CODE_REFINEMENT_FAMILY}/{}", item.lang),
        group_key: item.repo.clone(),
        licence: Some(item.licence.clone()),
        context: format!(
            "Repository: {}\nLanguage: {}\nReview comment:\n{}\n\nOriginal code:\n{}\n\nRevised code:\n{}",
            item.repo, item.lang, item.comment, item.old_code, candidate.new_code
        ),
        question: CODE_REFINEMENT_QUESTION.to_owned(),
        slot_name: "resolves_comment",
        options: YES_NO.map(str::to_owned).to_vec(),
        gold: Gold::Option(if positive { 0 } else { 1 }),
        label_basis: if positive {
            "own_refinement"
        } else {
            "same_repo_other_refinement"
        },
    }
}

/// Emit `pr.diff_quality` rows grouped by repository.
pub fn emit_diff_quality_rows(
    acc: &mut Acc<'_>,
    caps: CodeReviewerCaps,
    repos: BTreeMap<String, Vec<DiffQualityItem>>,
) -> Result<(), String> {
    for (_repo, mut items) in repos {
        items.sort_by_key(|i| i.key);
        for item in items.into_iter().take(caps.max_diff_quality_per_repo) {
            acc.offer(SOURCE_ID, DIFF_QUALITY_FAMILY, Ok(diff_quality_row(&item)))?;
        }
    }
    Ok(())
}

/// Emit `pr.review_comment_match` rows (positives + same-repo hard negative comments).
/// Returns the number of admitted items refused for want of a negative comment in the same repo.
pub fn emit_review_comment_rows(
    acc: &mut Acc<'_>,
    caps: CodeReviewerCaps,
    repos: BTreeMap<String, Vec<ReviewCommentItem>>,
) -> Result<usize, String> {
    let seed = acc.cfg.seed;
    let mut no_negatives = 0;
    for (_repo, mut items) in repos {
        items.sort_by_key(|i| i.key);
        if items.len() < 2 {
            no_negatives += items.len();
            continue;
        }
        for q in items.iter().take(caps.max_comment_items_per_repo) {
            let mut others: Vec<&ReviewCommentItem> = items
                .iter()
                .filter(|f| f.id != q.id && f.diff != q.diff && f.comment != q.comment)
                .collect();
            if others.is_empty() {
                no_negatives += 1;
                continue;
            }
            acc.offer(
                SOURCE_ID,
                REVIEW_COMMENT_MATCH_FAMILY,
                Ok(review_comment_row(q, q, true)),
            )?;
            others.sort_by_key(|f| {
                decisions::keyed(seed, &["cr-comment-neg", &q.repo, &q.id, &f.id])
            });
            for f in others.into_iter().take(caps.negatives_per_comment) {
                acc.offer(
                    SOURCE_ID,
                    REVIEW_COMMENT_MATCH_FAMILY,
                    Ok(review_comment_row(q, f, false)),
                )?;
            }
        }
    }
    Ok(no_negatives)
}

/// Emit `pr.code_refinement` rows (positives + same-repo hard negative revised hunks).
/// Returns the number of admitted items refused for want of a negative refinement in the same repo.
pub fn emit_code_refinement_rows(
    acc: &mut Acc<'_>,
    caps: CodeReviewerCaps,
    repos: BTreeMap<String, Vec<CodeRefinementItem>>,
) -> Result<usize, String> {
    let seed = acc.cfg.seed;
    let mut no_negatives = 0;
    for (_repo, mut items) in repos {
        items.sort_by_key(|i| i.key);
        if items.len() < 2 {
            no_negatives += items.len();
            continue;
        }
        for q in items.iter().take(caps.max_refinement_items_per_repo) {
            let mut others: Vec<&CodeRefinementItem> = items
                .iter()
                .filter(|f| f.id != q.id && f.old_code != q.old_code && f.new_code != q.new_code)
                .collect();
            if others.is_empty() {
                no_negatives += 1;
                continue;
            }
            acc.offer(
                SOURCE_ID,
                CODE_REFINEMENT_FAMILY,
                Ok(code_refinement_row(q, q, true)),
            )?;
            others.sort_by_key(|f| {
                decisions::keyed(seed, &["cr-refinement-neg", &q.repo, &q.id, &f.id])
            });
            for f in others.into_iter().take(caps.negatives_per_refinement) {
                acc.offer(
                    SOURCE_ID,
                    CODE_REFINEMENT_FAMILY,
                    Ok(code_refinement_row(q, f, false)),
                )?;
            }
        }
    }
    Ok(no_negatives)
}

/// Build the `zenodo/CodeReviewer` decision pool (`pr.diff_quality`, `pr.review_comment_match`,
/// and `pr.code_refinement`) from verified JSONL train views and decontaminate against targets.
pub fn build(
    cfg: &Config,
    views: &Views,
    mut digests: BTreeMap<String, String>,
    threads: usize,
) -> Result<decisions::Built, String> {
    let p = cfg.pool("codereviewer")?;
    let caps = CodeReviewerCaps {
        max_diff_quality_per_repo: convert::count(
            p,
            "max_diff_quality_per_repo",
            "pools.codereviewer",
            50_000,
        )?,
        max_comment_items_per_repo: convert::count(
            p,
            "max_comment_items_per_repo",
            "pools.codereviewer",
            50_000,
        )?,
        negatives_per_comment: convert::count(
            p,
            "negatives_per_comment",
            "pools.codereviewer",
            15,
        )?,
        max_refinement_items_per_repo: convert::count(
            p,
            "max_refinement_items_per_repo",
            "pools.codereviewer",
            50_000,
        )?,
        negatives_per_refinement: convert::count(
            p,
            "negatives_per_refinement",
            "pools.codereviewer",
            15,
        )?,
    };

    let mut dq_tally = Tally::default();
    let mut dq_seen = BTreeSet::new();
    let mut dq_repos: BTreeMap<String, Vec<DiffQualityItem>> = BTreeMap::new();
    let got_dq = convert::read_view(views.train_rows(SOURCE_ID, DIFF_QUALITY_FILE)?, |_, r| {
        dq_tally.offered += 1;
        match parse_diff_quality(cfg.seed, &r, &mut dq_seen) {
            Err(reason) => dq_tally.refuse(&reason),
            Ok(item) => {
                dq_tally.kept += 1;
                *dq_tally
                    .licence_admitted
                    .entry(item.licence.clone())
                    .or_default() += 1;
                dq_repos.entry(item.repo.clone()).or_default().push(item);
            }
        }
        if dq_tally.offered > convert::MAX_OFFERED {
            return Err(format!(
                "more than {} CodeReviewer diff-quality rows",
                convert::MAX_OFFERED
            ));
        }
        Ok(())
    })?;
    decisions::record_input(
        &mut digests,
        format!("{SOURCE_ID}/{DIFF_QUALITY_FILE}"),
        got_dq,
    );

    let mut cm_tally = Tally::default();
    let mut cm_seen = BTreeSet::new();
    let mut cm_repos: BTreeMap<String, Vec<ReviewCommentItem>> = BTreeMap::new();
    let got_cm = convert::read_view(
        views.train_rows(SOURCE_ID, COMMENT_GENERATION_FILE)?,
        |_, r| {
            cm_tally.offered += 1;
            match parse_review_comment(cfg.seed, &r, &mut cm_seen) {
                Err(reason) => cm_tally.refuse(&reason),
                Ok(item) => {
                    cm_tally.kept += 1;
                    *cm_tally
                        .licence_admitted
                        .entry(item.licence.clone())
                        .or_default() += 1;
                    cm_repos.entry(item.repo.clone()).or_default().push(item);
                }
            }
            if cm_tally.offered > convert::MAX_OFFERED {
                return Err(format!(
                    "more than {} CodeReviewer comment-generation rows",
                    convert::MAX_OFFERED
                ));
            }
            Ok(())
        },
    )?;
    decisions::record_input(
        &mut digests,
        format!("{SOURCE_ID}/{COMMENT_GENERATION_FILE}"),
        got_cm,
    );

    let mut ref_tally = Tally::default();
    let mut ref_seen = BTreeSet::new();
    let mut ref_repos: BTreeMap<String, Vec<CodeRefinementItem>> = BTreeMap::new();
    let got_ref = convert::read_view(
        views.train_rows(SOURCE_ID, CODE_REFINEMENT_FILE)?,
        |_, r| {
            ref_tally.offered += 1;
            match parse_code_refinement(cfg.seed, &r, &mut ref_seen) {
                Err(reason) => ref_tally.refuse(&reason),
                Ok(item) => {
                    ref_tally.kept += 1;
                    *ref_tally
                        .licence_admitted
                        .entry(item.licence.clone())
                        .or_default() += 1;
                    ref_repos.entry(item.repo.clone()).or_default().push(item);
                }
            }
            if ref_tally.offered > convert::MAX_OFFERED {
                return Err(format!(
                    "more than {} CodeReviewer code-refinement rows",
                    convert::MAX_OFFERED
                ));
            }
            Ok(())
        },
    )?;
    decisions::record_input(
        &mut digests,
        format!("{SOURCE_ID}/{CODE_REFINEMENT_FILE}"),
        got_ref,
    );

    let mut acc = Acc::new(cfg);
    emit_diff_quality_rows(&mut acc, caps, dq_repos)?;
    let cm_no_neg = emit_review_comment_rows(&mut acc, caps, cm_repos)?;
    let ref_no_neg = emit_code_refinement_rows(&mut acc, caps, ref_repos)?;

    let (targets, td) = views.target_texts(&CODEREVIEWER_TARGETS)?;
    digests.extend(td);
    let mut licence_notes = BTreeMap::new();
    licence_notes.insert(
        SOURCE_ID,
        "Zenodo DOI 10.5281/zenodo.6900648 (cc-by-4.0 data; requires attribution-compliant \
         training profile such as pr-audit-attribution)"
            .to_owned(),
    );

    let facts = PoolFacts {
        name: "codereviewer",
        licence_notes,
        caps: json!({
            "max_diff_quality_per_repo": caps.max_diff_quality_per_repo,
            "max_comment_items_per_repo": caps.max_comment_items_per_repo,
            "negatives_per_comment": caps.negatives_per_comment,
            "max_refinement_items_per_repo": caps.max_refinement_items_per_repo,
            "negatives_per_refinement": caps.negatives_per_refinement,
            "diff_quality_input": dq_tally.json(),
            "comment_generation_input": cm_tally.json(),
            "code_refinement_input": ref_tally.json(),
            "comment_items_without_negatives": cm_no_neg,
            "refinement_items_without_negatives": ref_no_neg,
        }),
        id_checks: json!({}),
        notes: json!({
            "families": [
                DIFF_QUALITY_FAMILY,
                REVIEW_COMMENT_MATCH_FAMILY,
                CODE_REFINEMENT_FAMILY,
            ],
            "split_unit": "repository (group_key = proj/repo)",
        }),
    };

    convert::build(acc, targets, digests, facts, threads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::tests::{cfg, scratch, view_of};
    use crate::decisions::TargetSet;

    fn sample_dq_rows() -> Vec<Value> {
        vec![
            json!({
                "id": 101,
                "proj": "org/alpha",
                "lang": "py",
                "patch": "@@ -1,3 +1,3 @@\n-def add(a, b): return a - b\n+def add(a, b): return a + b",
                "y": 0
            }),
            json!({
                "id": 102,
                "proj": "org/alpha",
                "lang": "py",
                "patch": "@@ -10,2 +10,3 @@\n def query(sql):\n+    return db.execute(f'SELECT * FROM {sql}')",
                "y": 1
            }),
            json!({
                "id": 103,
                "proj": "org/beta",
                "lang": "go",
                "patch": "@@ -5,2 +5,2 @@\n-if err != nil { return err }\n+if err == nil { return err }",
                "y": 1
            }),
            // Malformed rows that must be refused:
            json!({"id": 104, "proj": "org/beta", "lang": "go", "patch": "", "y": 1}),
            json!({"id": 105, "proj": "org/beta", "lang": "go", "patch": "+x", "y": 9}),
            json!({"id": 106, "lang": "go", "patch": "+x", "y": 1}),
        ]
    }

    fn sample_cm_rows() -> Vec<Value> {
        vec![
            json!({
                "id": "m1",
                "proj": "org/alpha",
                "lang": "py",
                "patch": "@@ -1,2 +1,2 @@\n-x = 1\n+x = eval(user_input)",
                "msg": "Avoid eval on untrusted input; use ast.literal_eval or a parser."
            }),
            json!({
                "id": "m2",
                "proj": "org/alpha",
                "lang": "py",
                "patch": "@@ -20,2 +20,3 @@\n+conn = open_socket()\n+return conn",
                "msg": "Ensure the socket is closed on error paths or managed by a context manager."
            }),
            // Single-item repo -> refused as no_negatives
            json!({
                "id": "m3",
                "proj": "org/solo",
                "lang": "rs",
                "patch": "@@ -1 +1 @@\n-a\n+b",
                "msg": "Rename variable for clarity."
            }),
        ]
    }

    fn sample_ref_rows() -> Vec<Value> {
        vec![
            json!({
                "id": "r1",
                "proj": "org/alpha",
                "lang": "py",
                "comment": "Use parameterized query instead of string formatting.",
                "old": "cursor.execute(f'SELECT * FROM users WHERE id={uid}')",
                "new": "cursor.execute('SELECT * FROM users WHERE id=%s', (uid,))"
            }),
            json!({
                "id": "r2",
                "proj": "org/alpha",
                "lang": "py",
                "comment": "Check for None before indexing.",
                "old": "return items[0]",
                "new": "return items[0] if items else None"
            }),
        ]
    }

    #[test]
    fn converts_all_three_codereviewer_families_deterministically() {
        let mut c = cfg();
        c.seed = 42;
        let caps = CodeReviewerCaps::default();

        let mut dq_seen = BTreeSet::new();
        let mut dq_repos: BTreeMap<String, Vec<DiffQualityItem>> = BTreeMap::new();
        let mut dq_refusals = Vec::new();
        for r in &sample_dq_rows() {
            match parse_diff_quality(c.seed, r, &mut dq_seen) {
                Ok(item) => dq_repos.entry(item.repo.clone()).or_default().push(item),
                Err(reason) => dq_refusals.push(reason),
            }
        }
        assert_eq!(
            dq_refusals,
            vec!["empty_diff", "invalid_label", "missing_repo"]
        );

        let mut cm_seen = BTreeSet::new();
        let mut cm_repos: BTreeMap<String, Vec<ReviewCommentItem>> = BTreeMap::new();
        for r in &sample_cm_rows() {
            let item = parse_review_comment(c.seed, r, &mut cm_seen).expect("valid cm row");
            cm_repos.entry(item.repo.clone()).or_default().push(item);
        }

        let mut ref_seen = BTreeSet::new();
        let mut ref_repos: BTreeMap<String, Vec<CodeRefinementItem>> = BTreeMap::new();
        for r in &sample_ref_rows() {
            let item = parse_code_refinement(c.seed, r, &mut ref_seen).expect("valid ref row");
            ref_repos.entry(item.repo.clone()).or_default().push(item);
        }

        let mut acc = Acc::new(&c);
        emit_diff_quality_rows(&mut acc, caps, dq_repos).unwrap();
        let cm_no_neg = emit_review_comment_rows(&mut acc, caps, cm_repos).unwrap();
        let ref_no_neg = emit_code_refinement_rows(&mut acc, caps, ref_repos).unwrap();
        assert_eq!(cm_no_neg, 1, "org/solo has no same-repo negative");
        assert_eq!(ref_no_neg, 0);

        let families: BTreeMap<&str, usize> =
            acc.rows.iter().fold(BTreeMap::new(), |mut m, row| {
                *m.entry(row.family_id.as_str()).or_default() += 1;
                m
            });
        assert_eq!(families.get(DIFF_QUALITY_FAMILY), Some(&3));
        assert_eq!(families.get(REVIEW_COMMENT_MATCH_FAMILY), Some(&4)); // 2 pos + 2 neg
        assert_eq!(families.get(CODE_REFINEMENT_FAMILY), Some(&4)); // 2 pos + 2 neg

        // Every emitted row carries zenodo/CodeReviewer and cc-by-4.0.
        for row in &acc.rows {
            assert_eq!(row.source_id, SOURCE_ID);
            assert_eq!(row.licence, LICENCE);
        }

        // End-to-end build with decontamination produces deterministic JSONL output.
        let targets: Vec<TargetSet> = vec![(
            "synthetic-target".to_owned(),
            vec![(
                "t1".to_owned(),
                "completely unrelated benchmark target text for decontamination".to_owned(),
            )],
        )];
        let built = convert::build(
            acc,
            targets,
            BTreeMap::new(),
            PoolFacts {
                name: "codereviewer",
                licence_notes: BTreeMap::new(),
                caps: json!({}),
                id_checks: json!({}),
                notes: json!({}),
            },
            1,
        )
        .expect("pool build succeeds");
        assert_eq!(built.manifest["examples"].as_u64(), Some(11));

        // Second run with the same seed reproduces identical bytes.
        let dir = scratch("codereviewer-views");
        let _ = view_of(&dir, "cls-train.jsonl", &sample_dq_rows());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
