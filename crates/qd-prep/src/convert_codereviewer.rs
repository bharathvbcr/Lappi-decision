//! `zenodo/CodeReviewer` Rust converter for `qd-prep convert --pool codereviewer`.
//!
//! Converts the three Zenodo CodeReviewer (DOI `10.5281/zenodo.6900648`, CC-BY-4.0) views into
//! Lappi's registered audit PR task families:
//! - `pr.diff_quality` (`Diff_Quality_Estimation.zip`)
//! - `pr.review_comment_match` (`Comment_Generation.zip`)
//! - `pr.code_refinement` (`Code_Refinement.zip`)
//!
//! Refuses pending placeholders (`PENDING_HUMAN_FETCH_APPROVAL`), all-zero SHA-256 placeholders,
//! or mismatched archive digests before admitting any row into the pool.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::convert::{self, Acc, Config, PoolFacts, Row, Views};
use crate::decisions::{self, Gold};

pub const CODEREVIEWER_SOURCE: &str = "zenodo/CodeReviewer";
pub const DIFF_QUALITY_FAMILY: &str = "pr.diff_quality";
pub const REVIEW_COMMENT_MATCH_FAMILY: &str = "pr.review_comment_match";
pub const CODE_REFINEMENT_FAMILY: &str = "pr.code_refinement";
pub const DIFF_QUALITY_FILE: &str = "Diff_Quality_Estimation.zip";
pub const COMMENT_GENERATION_FILE: &str = "Comment_Generation.zip";
pub const CODE_REFINEMENT_FILE: &str = "Code_Refinement.zip";

const PENDING_PIN: &str = "PENDING_HUMAN_FETCH_APPROVAL";
const ZERO_SHA256: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Verify a CodeReviewer archive SHA-256 pin before conversion.
pub fn verify_archive_pin(filename: &str, actual: &str, expected: &str) -> Result<(), String> {
    if expected == PENDING_PIN {
        return Err(format!(
            "{CODEREVIEWER_SOURCE}: archive {filename:?} is awaiting sha256 pin"
        ));
    }
    let exp = expected.to_ascii_lowercase();
    if exp.len() != 64 || !exp.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(format!(
            "{CODEREVIEWER_SOURCE}: archive {filename:?} pin {expected:?} is not 64-char hex"
        ));
    }
    if exp == ZERO_SHA256 {
        return Err(format!(
            "{CODEREVIEWER_SOURCE}: archive {filename:?} all-zero sha256 placeholder is refused"
        ));
    }
    if actual.to_ascii_lowercase() != exp {
        return Err(format!(
            "{CODEREVIEWER_SOURCE}: archive {filename:?} sha256 mismatch: expected {exp}, got {actual}"
        ));
    }
    Ok(())
}

fn non_empty_str<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(s) = v.get(*key).and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

fn binary_label(v: &Value, keys: &[&str]) -> Option<usize> {
    for key in keys {
        if let Some(raw) = v.get(*key) {
            if let Some(b) = raw.as_bool() {
                return Some(usize::from(!b));
            }
            if let Some(n) = raw.as_i64() {
                return match n {
                    1 => Some(0),
                    0 => Some(1),
                    _ => None,
                };
            }
            if let Some(s) = raw.as_str() {
                return match s.trim().to_ascii_lowercase().as_str() {
                    "1" | "true" | "yes" => Some(0),
                    "0" | "false" | "no" => Some(1),
                    _ => None,
                };
            }
        }
    }
    None
}

/// Convert one `Diff_Quality_Estimation` JSON row into a `pr.diff_quality` candidate row.
pub fn diff_quality_row(idx: usize, v: &Value) -> Result<Row, String> {
    let diff = non_empty_str(v, &["patch", "diff", "diff_hunk"]).ok_or("missing_diff")?;
    let gold = binary_label(v, &["y", "label", "needs_review"]).ok_or("missing_label")?;
    let repo = non_empty_str(v, &["proj", "repo", "project"]).unwrap_or("unknown");
    let id_suffix = non_empty_str(v, &["id", "pr_id", "ghid"])
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("row-{idx}"));
    Ok(Row {
        id: format!("codereviewer:diff_quality:{id_suffix}"),
        source_id: CODEREVIEWER_SOURCE,
        family_id: DIFF_QUALITY_FAMILY,
        stratum: format!(
            "{DIFF_QUALITY_FAMILY}/{}",
            if gold == 0 { "yes" } else { "no" }
        ),
        group_key: format!("codereviewer:{repo}"),
        licence: Some("cc-by-4.0".to_owned()),
        context: format!("repo: {repo}\n\n{diff}"),
        question: "Does this pull request diff hunk require a code review comment?".to_owned(),
        slot_name: "needs_review",
        options: vec!["yes".to_owned(), "no".to_owned()],
        gold: Gold::Option(gold),
        label_basis: "zenodo/CodeReviewer Diff_Quality_Estimation ground-truth binary label",
    })
}

/// Convert one `Comment_Generation` JSON row into a `pr.review_comment_match` candidate row.
pub fn review_comment_match_row(idx: usize, v: &Value) -> Result<Row, String> {
    let diff = non_empty_str(v, &["patch", "diff", "diff_hunk"]).ok_or("missing_diff")?;
    let comment =
        non_empty_str(v, &["msg", "comment", "review_comment"]).ok_or("missing_comment")?;
    let gold = binary_label(v, &["y", "label", "matches"]).unwrap_or(0);
    let repo = non_empty_str(v, &["proj", "repo", "project"]).unwrap_or("unknown");
    let id_suffix = non_empty_str(v, &["id", "pr_id", "ghid"])
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("row-{idx}"));
    Ok(Row {
        id: format!("codereviewer:comment_match:{id_suffix}"),
        source_id: CODEREVIEWER_SOURCE,
        family_id: REVIEW_COMMENT_MATCH_FAMILY,
        stratum: format!(
            "{REVIEW_COMMENT_MATCH_FAMILY}/{}",
            if gold == 0 { "yes" } else { "no" }
        ),
        group_key: format!("codereviewer:{repo}"),
        licence: Some("cc-by-4.0".to_owned()),
        context: format!("repo: {repo}\n\ndiff:\n{diff}\n\nreview_comment:\n{comment}"),
        question: "Does this review comment address a real defect in the diff hunk?".to_owned(),
        slot_name: "comment_match",
        options: vec!["yes".to_owned(), "no".to_owned()],
        gold: Gold::Option(gold),
        label_basis: "zenodo/CodeReviewer Comment_Generation review-comment match label",
    })
}

/// Convert one `Code_Refinement` JSON row into a `pr.code_refinement` candidate row.
pub fn code_refinement_row(idx: usize, v: &Value) -> Result<Row, String> {
    let old_hunk = non_empty_str(v, &["old", "old_hunk", "patch"]).ok_or("missing_old_hunk")?;
    let new_hunk = non_empty_str(v, &["new", "new_hunk", "revised"]).ok_or("missing_new_hunk")?;
    let comment =
        non_empty_str(v, &["comment", "msg", "review_comment"]).ok_or("missing_comment")?;
    let gold = binary_label(v, &["y", "label", "resolved"]).unwrap_or(0);
    let repo = non_empty_str(v, &["proj", "repo", "project"]).unwrap_or("unknown");
    let id_suffix = non_empty_str(v, &["id", "pr_id", "ghid"])
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("row-{idx}"));
    Ok(Row {
        id: format!("codereviewer:code_refinement:{id_suffix}"),
        source_id: CODEREVIEWER_SOURCE,
        family_id: CODE_REFINEMENT_FAMILY,
        stratum: format!(
            "{CODE_REFINEMENT_FAMILY}/{}",
            if gold == 0 { "yes" } else { "no" }
        ),
        group_key: format!("codereviewer:{repo}"),
        licence: Some("cc-by-4.0".to_owned()),
        context: format!(
            "repo: {repo}\n\nreview_comment:\n{comment}\n\nbefore:\n{old_hunk}\n\nafter:\n{new_hunk}"
        ),
        question: "Does the revised code hunk resolve the pull request review comment?".to_owned(),
        slot_name: "refinement_resolved",
        options: vec!["yes".to_owned(), "no".to_owned()],
        gold: Gold::Option(gold),
        label_basis: "zenodo/CodeReviewer Code_Refinement resolution label",
    })
}

type RowConverter = fn(usize, &Value) -> Result<Row, String>;

/// Build the `codereviewer` decision pool via `qd-prep convert --pool codereviewer`.
pub fn build(
    cfg: &Config,
    views: &Views,
    mut digests: BTreeMap<String, String>,
    threads: usize,
) -> Result<decisions::Built, String> {
    let params = cfg.pool("codereviewer")?;
    let max_rows_per_archive = convert::count(
        params,
        "max_rows_per_archive",
        "pools.codereviewer",
        convert::MAX_POOL_ROWS as u64,
    )?;
    let pins = decisions::get(params, "archive_sha256_pins", "pools.codereviewer")?
        .as_object()
        .ok_or("pools.codereviewer: archive_sha256_pins must be an object")?;

    let mut acc = Acc::new(cfg);
    let specs: [(&str, RowConverter); 3] = [
        (DIFF_QUALITY_FILE, diff_quality_row),
        (COMMENT_GENERATION_FILE, review_comment_match_row),
        (CODE_REFINEMENT_FILE, code_refinement_row),
    ];

    for (archive, converter) in specs {
        let expected_pin = pins
            .get(archive)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("pools.codereviewer: missing archive_sha256_pins.{archive}"))?;
        let entry = views
            .entries
            .iter()
            .find(|e| e.dataset == CODEREVIEWER_SOURCE && e.file == archive)
            .ok_or_else(|| format!("view record: missing {CODEREVIEWER_SOURCE} {archive}"))?;
        verify_archive_pin(archive, &entry.source_sha256, expected_pin)?;

        let view = views.train_rows(CODEREVIEWER_SOURCE, archive)?;
        digests.insert(format!("view/{archive}"), view.sha256.clone());
        let mut count = 0usize;
        convert::read_view(view, |line_no, v| {
            if count >= max_rows_per_archive {
                return Ok(());
            }
            count += 1;
            acc.offer(CODEREVIEWER_SOURCE, archive, converter(line_no, &v))
        })?;
    }

    let (targets, target_digests) =
        views.target_texts(&[("tssb-3m", "zenodo/TSSB-3M", "tssb_data_3M.zip")])?;
    digests.extend(target_digests);

    let facts = PoolFacts {
        name: "codereviewer",
        licence_notes: BTreeMap::from([(
            CODEREVIEWER_SOURCE,
            "cc-by-4.0 (Zenodo DOI 10.5281/zenodo.6900648); archive SHA-256 pins verified".into(),
        )]),
        caps: json!({"max_rows_per_archive": max_rows_per_archive}),
        id_checks: json!({"archive_sha256_pins": "verified"}),
        notes: json!({
            "families": [DIFF_QUALITY_FAMILY, REVIEW_COMMENT_MATCH_FAMILY, CODE_REFINEMENT_FAMILY],
            "source": CODEREVIEWER_SOURCE
        }),
    };
    convert::build(acc, targets, digests, facts, threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_archive_pin_refuses_pending_zero_and_mismatch() {
        let good = "a".repeat(64);
        assert!(verify_archive_pin(DIFF_QUALITY_FILE, &good, &good).is_ok());
        assert!(
            verify_archive_pin(DIFF_QUALITY_FILE, &good, PENDING_PIN)
                .unwrap_err()
                .contains("awaiting sha256 pin")
        );
        assert!(
            verify_archive_pin(DIFF_QUALITY_FILE, ZERO_SHA256, ZERO_SHA256)
                .unwrap_err()
                .contains("all-zero sha256 placeholder")
        );
        assert!(
            verify_archive_pin(DIFF_QUALITY_FILE, &"b".repeat(64), &good)
                .unwrap_err()
                .contains("sha256 mismatch")
        );
    }

    #[test]
    fn converts_all_three_codereviewer_task_families() {
        let r1 = diff_quality_row(
            1,
            &json!({"id": "pr-1", "proj": "org/repo", "patch": "@@ -1 +1 @@\n-a\n+b", "y": 1}),
        )
        .unwrap();
        assert_eq!(r1.family_id, DIFF_QUALITY_FAMILY);
        assert_eq!(r1.gold, Gold::Option(0));
        assert_eq!(r1.licence.as_deref(), Some("cc-by-4.0"));

        let r2 = review_comment_match_row(
            2,
            &json!({"id": "pr-2", "proj": "org/repo", "patch": "@@ -1 +1 @@\n-x\n+y", "msg": "check null", "y": 0}),
        )
        .unwrap();
        assert_eq!(r2.family_id, REVIEW_COMMENT_MATCH_FAMILY);
        assert_eq!(r2.gold, Gold::Option(1));

        let r3 = code_refinement_row(
            3,
            &json!({"id": "pr-3", "proj": "org/repo", "old": "return x", "new": "return x or 0", "comment": "handle None", "y": 1}),
        )
        .unwrap();
        assert_eq!(r3.family_id, CODE_REFINEMENT_FAMILY);
        assert_eq!(r3.gold, Gold::Option(0));
    }
}
