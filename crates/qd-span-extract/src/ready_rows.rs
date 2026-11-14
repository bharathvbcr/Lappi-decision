//! `qd-span-extract posting-ready-rows`: the rows a posting ready check compared, regenerated
//! with no tower, and counted by the split their pairs lines carry.
//!
//! The 0.8B ready check (cf5f6223) wrote its verdict but no row list. Its rows are
//! [`posting_forward::draw`] over the snapshot: the same function `posting-extract` calls, so a
//! regeneration from the same snapshot, tokenizer and limit selects the same postings in the same
//! order. This command runs that draw, joins each row's key to `placements.jsonl`'s `export`
//! (checked against the pinned split report), and writes the list and a report under a held-out
//! path: the list holds posting keys, held-out ones among them. It reads no label, reading,
//! description or feature, and prints counts only.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use qd_prep::files;
use qd_prep::heldout::check_held_out_path;
use qd_prep::job_pairs::{placements_export, set_read_only};
use qd_prep::sha256::{Sha256, sha256_hex};
use serde_json::{Value, json};

use crate::posting_arm::MAX_TOKENS;
use crate::posting_forward::{Draw, draw};

pub const FORMAT: &str = "qd-posting-ready-rows.v1";
const MAX_REPORT_BYTES: u64 = 16 << 20;
/// The bucket for a drawn key with no placement.
pub const NO_PLACEMENT: &str = "no_placement";

pub struct ReadyRowsArgs<'a> {
    pub snapshot: &'a Path,
    /// The sha256 the snapshot file must hash to.
    pub snapshot_sha256: &'a str,
    pub tokenizer: &'a Path,
    pub limit: usize,
    /// `qd-prep job-split`'s output directory (`report.json`, `placements.jsonl`).
    pub split_dir: &'a Path,
    pub split_report_sha256: &'a str,
    /// Created whole or not at all; refused unless it carries a held-out marker.
    pub out_dir: &'a Path,
}

pub(crate) fn file_sha256(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            return Ok(h.hex());
        }
        h.update(&buf[..n]);
    }
}

/// Counts of a draw: rows per export split (unplaced keys in [`NO_PLACEMENT`]) and rows at the
/// token cap.
pub struct Tally {
    pub by_export: BTreeMap<String, u64>,
    pub at_cap: u64,
    pub min_tokens: usize,
    pub max_tokens: usize,
}

pub fn tally(drawn: &Draw, export: &std::collections::HashMap<String, String>) -> Tally {
    let mut by_export: BTreeMap<String, u64> = BTreeMap::new();
    for row in &drawn.selected {
        let e = export.get(&row.id).map_or(NO_PLACEMENT, String::as_str);
        *by_export.entry(e.to_owned()).or_default() += 1;
    }
    let lens = drawn.selected.iter().map(|r| r.tokens.len());
    Tally {
        by_export,
        at_cap: drawn
            .selected
            .iter()
            .filter(|r| r.tokens.len() == MAX_TOKENS)
            .count() as u64,
        min_tokens: lens.clone().min().unwrap_or(0),
        max_tokens: lens.max().unwrap_or(0),
    }
}

/// `qd-span-extract posting-ready-rows`. Returns a one-line summary (counts only).
pub fn run(a: &ReadyRowsArgs<'_>) -> Result<String, String> {
    check_held_out_path(a.out_dir).map_err(|e| format!("--out-dir: {e}"))?;
    if a.out_dir.exists() {
        return Err(format!(
            "{} exists; refusing to overwrite it",
            a.out_dir.display()
        ));
    }
    let snapshot_sha = file_sha256(a.snapshot)?;
    if snapshot_sha != a.snapshot_sha256 {
        return Err(format!(
            "the snapshot hashes to {snapshot_sha}, not the pinned {}",
            a.snapshot_sha256
        ));
    }
    let report_bytes = files::read_bounded(
        &a.split_dir.join("report.json"),
        MAX_REPORT_BYTES,
        "split report",
    )?;
    let report_sha = sha256_hex(&report_bytes);
    if report_sha != a.split_report_sha256 {
        return Err(format!(
            "the split report hashes to {report_sha}, not the pinned {}",
            a.split_report_sha256
        ));
    }
    let report: Value =
        serde_json::from_slice(&report_bytes).map_err(|e| format!("split report: {e}"))?;
    if report["inputs"]["snapshot_sha256"].as_str() != Some(snapshot_sha.as_str()) {
        return Err("the split was computed from another snapshot".into());
    }
    let (export, placements_sha) = placements_export(a.split_dir, &report)?;
    let tokenizer_sha = file_sha256(a.tokenizer)?;

    let drawn = draw(a.snapshot, a.tokenizer, a.limit)?;
    let t = tally(&drawn, &export);
    let mut rows = String::new();
    for (i, row) in drawn.selected.iter().enumerate() {
        let e = export.get(&row.id).map_or(NO_PLACEMENT, String::as_str);
        rows.push_str(
            &json!({"row": i, "posting_key": row.id, "tokens": row.tokens.len(), "export": e})
                .to_string(),
        );
        rows.push('\n');
    }
    let rows_sha = sha256_hex(rows.as_bytes());
    let out = json!({
        "format": FORMAT,
        "inputs": {
            "snapshot_sha256": snapshot_sha,
            "tokenizer_sha256": tokenizer_sha,
            "split_report_sha256": report_sha,
            "placements_sha256": placements_sha,
            "limit": a.limit,
        },
        "draw": "posting_forward::draw: read_postings, tokenizer.json encode with \
                 add_special_tokens false, rows of 1..=4,096 tokens kept, strided_ids",
        "rendered": drawn.rendered,
        "within_cap": drawn.within_cap,
        "stride": drawn.stride,
        "selected": drawn.selected.len(),
        "rows_sha256": rows_sha,
        "by_export": t.by_export,
        "at_cap_4096": t.at_cap,
        "min_tokens": t.min_tokens,
        "max_tokens": t.max_tokens,
        "note": "counts only; rows.jsonl beside this report holds posting keys (held-out ones \
                 among them) and stays under this held-out path",
    });
    files::write_new_dir(a.out_dir, |dir| {
        for (name, bytes) in [
            ("rows.jsonl", rows.as_bytes().to_vec()),
            ("report.json", format!("{out}\n").into_bytes()),
        ] {
            let p = dir.join(name);
            files::write_synced_new(&p, &bytes)?;
            set_read_only(&p)?;
        }
        Ok(())
    })?;
    let by: Vec<String> = t
        .by_export
        .iter()
        .map(|(k, n)| format!("{k} {n}"))
        .collect();
    Ok(format!(
        "posting-ready-rows: {} of {} within the cap ({} rendered), stride {}; by export: {}; \
         {} at 4,096 tokens; rows sha256 {rows_sha} -> {}",
        drawn.selected.len(),
        drawn.within_cap,
        drawn.rendered,
        drawn.stride,
        by.join(", "),
        t.at_cap,
        a.out_dir.display()
    ))
}

#[cfg(test)]
#[path = "ready_rows_tests.rs"]
mod tests;
