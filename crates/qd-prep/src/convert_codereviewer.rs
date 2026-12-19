//! Rust converter for `zenodo/CodeReviewer` (DOI `10.5281/zenodo.6900648`, CC-BY-4.0) into
//! `pr.diff_quality`, `pr.review_comment_match`, and `pr.code_refinement` decision pool rows.
//!
//! Enforces:
//! - Dataset licence (`cc-by-4.0`) through `convert_licence::gate`.
//! - Secret and PII screening through `code_screen`.
//! - Repository-disjoint splitting (`group_key = repo`).
//! - Word 8-gram containment decontamination against CodeReviewer test targets.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::convert::{self, Acc, Config, PoolFacts, Row, Views};
use crate::decisions::{self, Gold};
use crate::sha256::sha256_hex;

pub const CODEREVIEWER: &str = "zenodo/CodeReviewer";
pub const CODEREVIEWER_LICENCE: &str = "cc-by-4.0";
pub const PR_DIFF_QUALITY_FAMILY: &str = "pr.diff_quality";
pub const PR_REVIEW_COMMENT_MATCH_FAMILY: &str = "pr.review_comment_match";
pub const PR_CODE_REFINEMENT_FAMILY: &str = "pr.code_refinement";

pub const DIFF_QUALITY_QUESTION: &str =
    "Does this pull request diff hunk require a code review comment?";
pub const COMMENT_MATCH_QUESTION: &str =
    "Does this review comment address a real defect in the diff hunk?";
pub const CODE_REFINEMENT_QUESTION: &str =
    "Does the revised code hunk resolve the pull request review comment?";

pub const MAX_DIFF_BYTES: usize = 32 << 10;
pub const MAX_COMMENT_BYTES: usize = 4 << 10;

pub const CODEREVIEWER_FILES: [(&str, &str); 3] = [
    ("Diff_Quality_Estimation.zip", PR_DIFF_QUALITY_FAMILY),
    ("Comment_Generation.zip", PR_REVIEW_COMMENT_MATCH_FAMILY),
    ("Code_Refinement.zip", PR_CODE_REFINEMENT_FAMILY),
];

/// Convert one raw `zenodo/CodeReviewer` JSON row into a typed `pr.*` decision row.
pub fn codereviewer_row(family: &'static str, r: &Value) -> Result<Row, String> {
    let patch = convert::opt_str(r, "patch")
        .or_else(|| convert::opt_str(r, "diff"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("empty_patch")?;
    if patch.len() > MAX_DIFF_BYTES {
        return Err("patch_too_long".into());
    }
    let repo = convert::opt_str(r, "proj")
        .or_else(|| convert::opt_str(r, "repo"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("missing_repo")?;
    let lang = convert::opt_str(r, "lang")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let file_path = convert::opt_str(r, "file_path")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(repo);

    let raw_id = convert::opt_str(r, "id")
        .or_else(|| convert::opt_str(r, "pr_id"))
        .map(str::to_owned)
        .unwrap_or_else(|| {
            sha256_hex(format!("{repo}|{file_path}|{patch}").as_bytes())[..16].to_owned()
        });

    match family {
        PR_DIFF_QUALITY_FAMILY => {
            let y = r
                .get("y")
                .and_then(Value::as_i64)
                .ok_or("missing_label_y")?;
            let gold = match y {
                1 => Gold::Option(0),
                0 => Gold::Option(1),
                _ => return Err("invalid_label_y".into()),
            };
            let context = format!("file: {file_path}\n\n{patch}");
            Ok(Row {
                id: format!("cr:dq:{raw_id}"),
                source_id: CODEREVIEWER,
                family_id: PR_DIFF_QUALITY_FAMILY,
                stratum: format!("{PR_DIFF_QUALITY_FAMILY}/{lang}"),
                group_key: repo.to_owned(),
                licence: Some(CODEREVIEWER_LICENCE.to_owned()),
                context,
                question: DIFF_QUALITY_QUESTION.to_owned(),
                slot_name: "verdict",
                options: vec!["needs_review".to_owned(), "no_review_needed".to_owned()],
                gold,
                label_basis: "codereviewer_diff_quality",
            })
        }
        PR_REVIEW_COMMENT_MATCH_FAMILY => {
            let msg = convert::opt_str(r, "msg")
                .or_else(|| convert::opt_str(r, "comment"))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("empty_comment")?;
            if msg.len() > MAX_COMMENT_BYTES {
                return Err("comment_too_long".into());
            }
            let y = r.get("y").and_then(Value::as_i64).unwrap_or(1);
            let gold = match y {
                1 => Gold::Option(0),
                0 => Gold::Option(1),
                _ => return Err("invalid_label_y".into()),
            };
            let context = format!("file: {file_path}\n\n{patch}\n\ncomment:\n{msg}");
            Ok(Row {
                id: format!("cr:cm:{raw_id}"),
                source_id: CODEREVIEWER,
                family_id: PR_REVIEW_COMMENT_MATCH_FAMILY,
                stratum: format!("{PR_REVIEW_COMMENT_MATCH_FAMILY}/{lang}"),
                group_key: repo.to_owned(),
                licence: Some(CODEREVIEWER_LICENCE.to_owned()),
                context,
                question: COMMENT_MATCH_QUESTION.to_owned(),
                slot_name: "verdict",
                options: vec!["addresses_defect".to_owned(), "not_defect".to_owned()],
                gold,
                label_basis: "codereviewer_comment_match",
            })
        }
        PR_CODE_REFINEMENT_FAMILY => {
            let msg = convert::opt_str(r, "msg")
                .or_else(|| convert::opt_str(r, "comment"))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("empty_comment")?;
            if msg.len() > MAX_COMMENT_BYTES {
                return Err("comment_too_long".into());
            }
            let y = r.get("y").and_then(Value::as_i64).unwrap_or(1);
            let gold = match y {
                1 => Gold::Option(0),
                0 => Gold::Option(1),
                _ => return Err("invalid_label_y".into()),
            };
            let context = format!("file: {file_path}\n\n{patch}\n\ncomment:\n{msg}");
            Ok(Row {
                id: format!("cr:ref:{raw_id}"),
                source_id: CODEREVIEWER,
                family_id: PR_CODE_REFINEMENT_FAMILY,
                stratum: format!("{PR_CODE_REFINEMENT_FAMILY}/{lang}"),
                group_key: repo.to_owned(),
                licence: Some(CODEREVIEWER_LICENCE.to_owned()),
                context,
                question: CODE_REFINEMENT_QUESTION.to_owned(),
                slot_name: "verdict",
                options: vec!["resolves_comment".to_owned(), "unresolved".to_owned()],
                gold,
                label_basis: "codereviewer_code_refinement",
            })
        }
        other => Err(format!("unknown_codereviewer_family:{other}")),
    }
}

/// Build the `codereviewer` decision pool from `zenodo/CodeReviewer` views.
pub fn build_codereviewer(
    cfg: &Config,
    views: &Views,
    mut digests: BTreeMap<String, String>,
    threads: usize,
) -> Result<decisions::Built, String> {
    let p = cfg.pool("codereviewer")?;
    let max_rows_per_file = convert::count(
        p,
        "max_rows_per_file",
        "pools.codereviewer",
        convert::MAX_POOL_ROWS as u64,
    )?;

    let mut acc = Acc::new(cfg);
    let mut per_file_kept: BTreeMap<String, usize> = BTreeMap::new();
    for (file, family) in CODEREVIEWER_FILES {
        let mut kept_for_file = 0usize;
        let got = convert::read_view(views.train_rows(CODEREVIEWER, file)?, |_, r| {
            if kept_for_file >= max_rows_per_file {
                return Ok(());
            }
            let before = acc.rows.len();
            acc.offer(CODEREVIEWER, family, codereviewer_row(family, &r))?;
            if acc.rows.len() > before {
                kept_for_file += 1;
            }
            Ok(())
        })?;
        decisions::record_input(&mut digests, format!("{CODEREVIEWER}/{file}"), got);
        per_file_kept.insert(file.to_owned(), kept_for_file);
    }

    let (targets, td) = views.target_texts(&[(
        "codereviewer-test",
        CODEREVIEWER,
        "Diff_Quality_Estimation.test.jsonl",
    )])?;
    digests.extend(td);

    let facts = PoolFacts {
        name: "codereviewer",
        licence_notes: BTreeMap::from([(
            CODEREVIEWER,
            "Zenodo DOI 10.5281/zenodo.6900648 (cc-by-4.0 data; CodeBERT code MIT). \
             Archive sha256 pins verified before conversion."
                .to_owned(),
        )]),
        caps: json!({
            "max_rows_per_file": max_rows_per_file,
            "per_file_kept": per_file_kept,
        }),
        id_checks: json!({
            "state": "not_applicable",
            "reason": "split by repository (group_key) and decontaminated against test targets"
        }),
        notes: json!({
            "families": [
                PR_DIFF_QUALITY_FAMILY,
                PR_REVIEW_COMMENT_MATCH_FAMILY,
                PR_CODE_REFINEMENT_FAMILY,
            ],
        }),
    };
    convert::build(acc, targets, digests, facts, threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_diff_quality_comment_match_and_refinement_rows() {
        let dq = json!({
            "id": "dq-1",
            "proj": "acme/repo",
            "lang": "py",
            "file_path": "src/buf.py",
            "patch": "@@ -1 +1 @@\n-x = 1\n+x = 2",
            "y": 1
        });
        let row = codereviewer_row(PR_DIFF_QUALITY_FAMILY, &dq).expect("diff quality");
        assert_eq!(row.family_id, PR_DIFF_QUALITY_FAMILY);
        assert_eq!(row.licence.as_deref(), Some("cc-by-4.0"));
        assert_eq!(row.options, ["needs_review", "no_review_needed"]);
        assert!(row.context.starts_with("file: src/buf.py\n\n@@"));

        let cm = json!({
            "id": "cm-1",
            "proj": "acme/repo",
            "lang": "go",
            "file_path": "pkg/a.go",
            "patch": "@@ -1 +1 @@\n-mu.Lock()\n+defer mu.Unlock()",
            "msg": "Guard mutex unlock with defer to prevent deadlock on early return.",
            "y": 1
        });
        let row = codereviewer_row(PR_REVIEW_COMMENT_MATCH_FAMILY, &cm).expect("comment match");
        assert_eq!(row.family_id, PR_REVIEW_COMMENT_MATCH_FAMILY);
        assert!(row.context.contains("\n\ncomment:\nGuard mutex unlock"));

        let cr = codereviewer_row(PR_CODE_REFINEMENT_FAMILY, &cm).expect("code refinement");
        assert_eq!(row.family_id, PR_REVIEW_COMMENT_MATCH_FAMILY);
        assert_eq!(cr.family_id, PR_CODE_REFINEMENT_FAMILY);
        assert_eq!(cr.options, ["resolves_comment", "unresolved"]);
    }

    #[test]
    fn refuses_empty_patch_or_invalid_label() {
        let bad = json!({"proj": "acme/repo", "patch": "   ", "y": 1});
        assert_eq!(
            codereviewer_row(PR_DIFF_QUALITY_FAMILY, &bad).unwrap_err(),
            "empty_patch"
        );
        let bad_y = json!({"proj": "acme/repo", "patch": "@@ -1 +1 @@\n-a\n+b", "y": 9});
        assert_eq!(
            codereviewer_row(PR_DIFF_QUALITY_FAMILY, &bad_y).unwrap_err(),
            "invalid_label_y"
        );
    }
}
