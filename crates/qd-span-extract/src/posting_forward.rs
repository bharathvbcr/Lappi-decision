//! The posting-vector pass: one prefill of the rendered posting, the final-norm row at its
//! last real token, written with [`crate::posting_arm::write_features`].
//!
//! Token ids are `tokenizer.json` encoded with `add_special_tokens` false, the same call as
//! `QwenTokenizer::encode`. They are written to `inputs.jsonl` for the torch oracle. The
//! oracle forwards those ids itself and scores its own vectors; it does not read `vec.f32`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use ojas_qwen35::Qwen35TextConfig;
use serde_json::json;

use crate::plan::{padded_width, plan_batches};
use crate::posting_arm::{self, keep_token_length, strided_ids};
use crate::tower::Tower;

/// One posting extract.
pub struct PostingExtractArgs {
    /// Job-event snapshot jsonl (`posting.key`, `title`, `location`, `description`).
    pub snapshot: PathBuf,
    /// The backbone `config.json`.
    pub config: PathBuf,
    /// The single safetensors shard of the text tower.
    pub weights: PathBuf,
    /// `tokenizer.json`, tokenizers 0.22, no BOS/EOS.
    pub tokenizer: PathBuf,
    /// How many postings to keep after the stride. The ready check passes only at 500 or more.
    pub limit: usize,
    pub out: PathBuf,
    pub batch_tokens: usize,
    pub max_rows: usize,
    pub device_bytes: u64,
    pub host_bytes: u64,
    /// The ojas checkout this binary was compiled against. Its HEAD is recorded, and it is
    /// the sha `ready` must be given.
    pub ojas_checkout: PathBuf,
}

/// One drawn posting: its key and token ids.
pub struct Encoded {
    pub id: String,
    pub tokens: Vec<u32>,
}

/// The rows a posting extract reads: every rendered posting of the snapshot, tokenized, those
/// of 1..=[`posting_arm::MAX_TOKENS`] tokens kept, then an even stride down to `limit`.
pub struct Draw {
    /// Postings [`posting_arm::read_postings`] rendered.
    pub rendered: usize,
    /// Of those, rows within the token cap.
    pub within_cap: usize,
    /// The stride [`strided_ids`] took over the kept rows.
    pub stride: usize,
    pub selected: Vec<Encoded>,
}

/// The draw `run` forwards, with no tower: `posting-ready-rows` regenerates a ready check's
/// rows with this same function.
pub fn draw(snapshot: &Path, tokenizer: &Path, limit: usize) -> Result<Draw, String> {
    let postings = posting_arm::read_postings(snapshot)?;
    if postings.is_empty() {
        return Err(format!("{}: no rendered posting", snapshot.display()));
    }
    let bytes = std::fs::read(tokenizer).map_err(|e| format!("{}: {e}", tokenizer.display()))?;
    let tokenizer = tokenizers::Tokenizer::from_bytes(&bytes)
        .map_err(|e| format!("{}: {e}", tokenizer.display()))?;
    let rendered = postings.len();
    let mut kept: Vec<Encoded> = Vec::new();
    for (n, posting) in postings.into_iter().enumerate() {
        let tokens = encode(&tokenizer, &posting.text)?;
        if keep_token_length(tokens.len()) {
            kept.push(Encoded {
                id: posting.id,
                tokens,
            });
        }
        if n % 10_000 == 0 {
            println!("tokenized {n}/{rendered} kept {}", kept.len());
        }
    }
    if kept.is_empty() {
        return Err(format!(
            "no posting tokenized within 1..={} tokens",
            posting_arm::MAX_TOKENS
        ));
    }
    let within_cap = kept.len();
    let pick = strided_ids(within_cap, limit)?;
    let stride = posting_arm::stride(within_cap, limit);
    let mut slots: Vec<Option<Encoded>> = kept.into_iter().map(Some).collect();
    let selected = pick
        .iter()
        .map(|&i| slots[i].take().ok_or("the stride picked a row twice"))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Draw {
        rendered,
        within_cap,
        stride,
        selected,
    })
}

pub(crate) fn git_head(dir: &Path) -> Result<(String, usize), String> {
    let run = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .map_err(|e| format!("git {args:?} in {}: {e}", dir.display()))
    };
    let head = run(&["rev-parse", "HEAD"])?;
    if !head.status.success() {
        return Err(format!(
            "git rev-parse HEAD in {} failed: {}",
            dir.display(),
            String::from_utf8_lossy(&head.stderr).trim()
        ));
    }
    let sha = String::from_utf8_lossy(&head.stdout).trim().to_owned();
    if sha.len() != 40 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("{}: HEAD is {sha:?}, not a sha", dir.display()));
    }
    let status = run(&["status", "--porcelain"])?;
    if !status.status.success() {
        return Err(format!(
            "git status in {} failed: {}",
            dir.display(),
            String::from_utf8_lossy(&status.stderr).trim()
        ));
    }
    let dirty = String::from_utf8_lossy(&status.stdout).lines().count();
    Ok((sha, dirty))
}

pub(crate) fn encode(tok: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    let encoding = tok
        .encode(text, false)
        .map_err(|e| format!("encode: {e}"))?;
    Ok(encoding.get_ids().to_vec())
}

/// The tower a posting pass forwards on, and its batch and memory bounds.
pub struct TowerArgs<'a> {
    pub config: &'a Path,
    pub weights: &'a Path,
    pub batch_tokens: usize,
    pub max_rows: usize,
    pub device_bytes: u64,
    pub host_bytes: u64,
}

/// Row indices ordered by padded width, widest first, input order within a width. Batches
/// share one padded width, so input order would cut a batch at almost every row; widest first
/// also runs the largest prefill before any smaller one, so a width the device cannot hold
/// fails in the first batch, not after hours. Each row keeps its own padded width; only its
/// batch-mates change.
pub fn widest_first(rows: &[&[u32]]) -> Result<Vec<usize>, String> {
    let widths = rows
        .iter()
        .map(|row| padded_width(row.len()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&a, &b| widths[b].cmp(&widths[a]).then(a.cmp(&b)));
    Ok(order)
}

/// The post-final-norm row at the last token of each token row, in input order: one prefill
/// per planned batch. Returns the vectors, the hidden width and the tower prefix. Errors name
/// batch indices, never a posting.
pub fn forward_last(
    t: &TowerArgs<'_>,
    rows: &[&[u32]],
) -> Result<(Vec<Vec<f32>>, usize, String), String> {
    let t0 = Instant::now();
    if rows.iter().any(|r| r.is_empty()) {
        return Err("a token row is empty".into());
    }
    let lengths: Vec<u64> = rows.iter().map(|row| row.len() as u64).collect();
    let pending = widest_first(rows)?;
    let groups = plan_batches(&pending, &lengths, t.batch_tokens, t.max_rows)?;
    let widest = groups
        .iter()
        .map(|g| g.iter().map(|&i| rows[i].len()).max().unwrap_or(1))
        .map(padded_width)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .max()
        .unwrap_or(1);

    let cfg = Qwen35TextConfig::from_file(t.config)
        .map_err(|e| format!("{}: {e:?}", t.config.display()))?;
    let tower = Tower::load(
        t.config,
        t.weights,
        &cfg.tower_prefix,
        widest,
        t.device_bytes,
        t.host_bytes,
    )?;
    let hidden = tower.hidden();
    println!(
        "tower loaded in {:.0}s; {} rows, widest {widest}, hidden {hidden}, prefix {}",
        t0.elapsed().as_secs_f64(),
        rows.len(),
        cfg.tower_prefix
    );

    let mut vectors = vec![Vec::new(); rows.len()];
    let t_loop = Instant::now();
    for (b, group) in groups.iter().enumerate() {
        let width = padded_width(group.iter().map(|&i| rows[i].len()).max().unwrap_or(1))?;
        let tokens: Vec<Vec<u32>> = group.iter().map(|&i| rows[i].to_vec()).collect();
        let reads: Vec<Vec<u32>> = tokens
            .iter()
            .map(|row| {
                let last = u32::try_from(row.len() - 1).map_err(|_| "token index overflows u32")?;
                Ok(vec![last])
            })
            .collect::<Result<_, String>>()?;
        let flat = tower.rows(&tokens, width, &reads)?;
        if flat.len() != group.len() * hidden {
            return Err(format!(
                "batch {b}: {} values for {} rows of {hidden}",
                flat.len(),
                group.len()
            ));
        }
        for (r, &i) in group.iter().enumerate() {
            let start = r * hidden;
            vectors[i] = flat[start..start + hidden].to_vec();
        }
        if b % 20 == 0 || b + 1 == groups.len() {
            println!(
                "batch {}/{} width {width} elapsed {:.0}s",
                b + 1,
                groups.len(),
                t_loop.elapsed().as_secs_f64()
            );
        }
    }
    if vectors.iter().any(|v| v.len() != hidden) {
        return Err(format!("forward left a hole in {} rows", rows.len()));
    }
    Ok((vectors, hidden, cfg.tower_prefix))
}

/// Render, tokenize, stride, forward, and write the posting cache plus `inputs.jsonl`.
pub fn run(a: &PostingExtractArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let (ojas_head, dirty_paths) = git_head(&a.ojas_checkout)?;
    let drawn = draw(&a.snapshot, &a.tokenizer, a.limit)?;
    let selected: Vec<&Encoded> = drawn.selected.iter().collect();
    let token_rows: Vec<&[u32]> = selected.iter().map(|row| row.tokens.as_slice()).collect();
    let (vectors, hidden, tower_prefix) = forward_last(
        &TowerArgs {
            config: &a.config,
            weights: &a.weights,
            batch_tokens: a.batch_tokens,
            max_rows: a.max_rows,
            device_bytes: a.device_bytes,
            host_bytes: a.host_bytes,
        },
        &token_rows,
    )?;
    let ids: Vec<String> = selected.iter().map(|row| row.id.clone()).collect();
    posting_arm::write_features(&a.out, &ids, &vectors)?;
    let input_rows: Vec<(&str, &[u32])> = selected
        .iter()
        .map(|row| (row.id.as_str(), row.tokens.as_slice()))
        .collect();
    posting_arm::write_inputs(&a.out.join("inputs.jsonl"), &input_rows)?;
    let identity = json!({
        "side": "ojas",
        "read": "last real token of the rendered bare posting, post-final-norm",
        "ojas_checkout": a.ojas_checkout.display().to_string(),
        "ojas_head": ojas_head,
        "dirty_paths": dirty_paths,
        "snapshot": a.snapshot.display().to_string(),
        "config": a.config.display().to_string(),
        "weights": a.weights.display().to_string(),
        "tokenizer": a.tokenizer.display().to_string(),
        "tower_prefix": tower_prefix,
        "hidden": hidden,
        "max_tokens": posting_arm::MAX_TOKENS,
        "rendered": drawn.rendered,
        "within_cap": drawn.within_cap,
        "written": selected.len(),
        "limit": a.limit,
    });
    std::fs::write(a.out.join("identity.json"), format!("{identity}\n"))
        .map_err(|e| format!("{}: {e}", a.out.join("identity.json").display()))?;
    println!(
        "done: {} postings, hidden {hidden}, wall {:.0}s, ojas {ojas_head}",
        selected.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::widest_first;

    #[test]
    fn widest_first_orders_by_padded_width_then_input_order() {
        let a = vec![1u32; 10];
        let b = vec![1u32; 4096];
        let c = vec![1u32; 300];
        let d = vec![1u32; 256];
        let e = vec![1u32; 3900];
        let rows: Vec<&[u32]> = vec![&a, &b, &c, &d, &e];
        // Widths 256, 4096, 512, 256, 4096: the two 4096 rows first in input order, then 512,
        // then the two 256 rows in input order.
        assert_eq!(widest_first(&rows).unwrap(), vec![1, 4, 2, 0, 3]);
    }

    #[test]
    fn widest_first_refuses_an_empty_row() {
        let a = vec![1u32; 10];
        let empty: Vec<u32> = Vec::new();
        let rows: Vec<&[u32]> = vec![&a, &empty];
        assert!(widest_first(&rows).is_err());
    }
}
