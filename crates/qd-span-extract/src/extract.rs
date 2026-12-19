//! One extraction pass: rows through the shard door, batches through the ojas tower, vectors
//! and decodes into the cache.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use qd_export::safetensors::SafeTensorsFile;
use qd_train::files::OsFiles;
use qd_train::ft_data::RealBatch;
use qd_train::held_out::DataConfig;
use qd_train::objective::FtBatch;
use qd_train::remap::require_identity_remap;
use qd_train::shards::{Plan, ShardOpen, ShardReader};
use serde_json::{Map, Value, json};

use crate::cache::{Cache, CacheWriter, RowRecord};
use crate::heads;
use crate::plan::{padded_width, plan_batches};
use crate::tower::Tower;

/// The tensor prefix of Lappi's averaged tower file.
pub const TOWER_PREFIX: &str = "tower.";

/// Everything one pass needs, resolved from the command line.
pub struct ExtractArgs {
    /// `campaign/wsp-span-head-preregistered.json`: shard paths and hashes, the averaged tower
    /// and its sha256, seed 1's checkpoint.
    pub prereg: PathBuf,
    pub split: String,
    /// The torch cache whose row order this pass takes.
    pub reference: PathBuf,
    /// An evenly strided subset of the reference order, `limit` rows long.
    pub limit: Option<usize>,
    pub out: PathBuf,
    /// The data-snapshot manifest the shard set was built from (the door requires it).
    pub manifest: PathBuf,
    /// The `qd_data` sources the shard header's fingerprint is checked against.
    pub qd_data: PathBuf,
    /// The backbone snapshot's `config.json`.
    pub config: PathBuf,
    pub batch_tokens: usize,
    pub max_rows: usize,
    pub device_bytes: u64,
    pub host_bytes: u64,
    /// The door's `allow_not_run_snapshot`: admit a manifest whose snapshot status is
    /// `not_run`, deliberately. Off unless asked for; when on, the admission and the door's
    /// recorded `snapshot_status` go into the layout's identity, so the cache testifies to it
    /// and a pass with the flag flipped is refused as another extraction.
    pub allow_not_run_snapshot: bool,
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn str_at<'a>(v: &'a Value, path: &[&str]) -> Result<&'a str, String> {
    path.iter()
        .try_fold(v, |v, k| v.get(k))
        .and_then(Value::as_str)
        .ok_or(format!("no string at {}", path.join(".")))
}

/// `git rev-parse HEAD` and the count of dirty paths of the checkout at `dir`, for provenance.
fn checkout(dir: &Path) -> Value {
    let git = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
    };
    match (git(&["rev-parse", "HEAD"]), git(&["status", "--porcelain"])) {
        (Some(head), Some(status)) => json!({
            "path": dir.display().to_string(), "head": head.trim(),
            "dirty_paths": status.lines().count(),
        }),
        _ => json!({"path": dir.display().to_string(), "head": null,
                    "error": "git could not read the checkout"}),
    }
}

/// `order` evenly strided to `limit` rows, as extract.py's `--limit` does.
pub fn strided(order: &[usize], limit: Option<usize>) -> Vec<usize> {
    match limit {
        None => order.to_vec(),
        Some(limit) => {
            let stride = (order.len() / limit.max(1)).max(1);
            order.iter().step_by(stride).take(limit).copied().collect()
        }
    }
}

pub fn run(a: &ExtractArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let prereg = read_json(&a.prereg)?;
    let key = match a.split.as_str() {
        "val" => "val_shard",
        "train" => "train_shard_for_dose",
        other => return Err(format!("--split {other}: val or train")),
    };
    let shard_dir = PathBuf::from(str_at(&prereg, &["inputs", key, "path"])?);
    let shard_hash = str_at(&prereg, &["inputs", key, "shard_hash"])?.to_owned();
    let avg_path = PathBuf::from(str_at(&prereg, &["inputs", "averaged_tower", "path"])?);
    let avg_sha = str_at(&prereg, &["inputs", "averaged_tower", "sha256"])?.to_owned();
    let seed1 = PathBuf::from(str_at(&prereg, &["inputs", "seed1_checkpoint", "path"])?);

    let reference = Cache::open(&a.reference)?;
    if reference.layout["split"] != a.split.as_str()
        || reference.layout["shard_hash"] != shard_hash.as_str()
    {
        return Err(format!(
            "{} is not a {} cache of shard {shard_hash}",
            a.reference.display(),
            a.split
        ));
    }
    let order = strided(&reference.order, a.limit);

    // Rule 3: the door refuses held-out paths before any file in the set is opened.
    let repo_root = shard_dir.parent().and_then(Path::parent).ok_or(format!(
        "{}: no grandparent to anchor held-out roots",
        shard_dir.display()
    ))?;
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        repo_root.to_path_buf(),
        a.qd_data.clone(),
        qd_train::pool_rule::RunTarget::this_host(),
    );
    opts.allow_not_run_snapshot = a.allow_not_run_snapshot;
    let reader = ShardReader::open(&shard_dir, &a.manifest, &opts)
        .map_err(|e| format!("the shard door: {e}"))?;
    // What the door recorded for the manifest's own status: `NotRun` when admitted by the
    // flag, never a pass. It goes into the layout's identity.
    let snapshot_status = reader
        .checks()
        .iter()
        .find(|(k, _)| k.ends_with("snapshot_status"))
        .map(|(k, t)| json!({"check": k, "recorded": format!("{t:?}")}))
        .ok_or("the door recorded no snapshot_status check")?;
    let header = reader.header();
    if header.split != a.split {
        return Err(format!(
            "{} declares split {:?}",
            shard_dir.display(),
            header.split
        ));
    }
    let got_hash = header.shard_hash().map_err(|e| e.to_string())?;
    if got_hash != shard_hash {
        return Err(format!(
            "{} hashes to {got_hash}, the prereg says {shard_hash}",
            shard_dir.display()
        ));
    }
    let index = reader
        .sequence_index()
        .ok_or("the shard set has no sequence index")?;
    let lengths = reader.lengths().to_vec();
    let mut n_cands = Vec::with_capacity(order.len());
    for &i in &order {
        let distinct: BTreeSet<i32> = reader
            .candidates(i)
            .map_err(|e| e.to_string())?
            .iter()
            .copied()
            .collect();
        n_cands.push(distinct.len());
    }
    let mut offsets = vec![0usize; order.len() + 1];
    for (s, n) in n_cands.iter().enumerate() {
        offsets[s + 1] = offsets[s] + n;
    }

    let avg_file =
        SafeTensorsFile::open(&avg_path).map_err(|e| format!("{}: {e}", avg_path.display()))?;
    let got_sha: String = avg_file
        .sha256()
        .map_err(|e| format!("{}: {e}", avg_path.display()))?
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if got_sha != avg_sha {
        return Err(format!(
            "{} hashes to {got_sha}, the prereg says {avg_sha}",
            avg_path.display()
        ));
    }
    let hidden = 2048;
    let a0 = heads::averaged_head(&avg_file, &avg_path.display().to_string(), hidden)?;
    drop(avg_file);
    let (a1, s1_digest) = heads::checkpoint_head(&seed1, 1, hidden)?;

    let ojas_dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../ojas"));
    let tessl_dir = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../ojas/extensions/tessl"
    ));
    let identity = Map::from_iter([
        ("split".to_owned(), json!(a.split)),
        ("shard_hash".to_owned(), json!(shard_hash)),
        ("limit".to_owned(), json!(a.limit)),
        (
            "reference_cache".to_owned(),
            json!(a.reference.display().to_string()),
        ),
        (
            "hidden_state".to_owned(),
            json!(
                "ojas-model qwen35::forward_hidden (post-final-norm), F32 linears and table widened from the file's bf16"
            ),
        ),
        (
            "weights".to_owned(),
            json!({"averaged_tower_sha256": avg_sha,
                                      "seed1_head_payload_digest": s1_digest}),
        ),
        ("device".to_owned(), json!("ojas-metal")),
        (
            "snapshot_admission".to_owned(),
            json!({"allow_not_run_snapshot": a.allow_not_run_snapshot,
                   "manifest": a.manifest.display().to_string(),
                   "snapshot_status": snapshot_status}),
        ),
    ]);
    let extra = Map::from_iter([
        (
            "backend".to_owned(),
            json!({"ojas": checkout(&ojas_dir), "tessl": checkout(&tessl_dir),
                                      "built_from_lappi": checkout(Path::new(env!("CARGO_MANIFEST_DIR")))}),
        ),
        (
            "batching".to_owned(),
            json!({"batch_tokens": a.batch_tokens, "max_rows": a.max_rows,
                                       "width_step": crate::plan::WIDTH_STEP}),
        ),
        (
            "door_checks".to_owned(),
            json!(
                reader
                    .checks()
                    .iter()
                    .map(|(k, t)| (k.clone(), json!(format!("{t:?}"))))
                    .collect::<Map<String, Value>>()
            ),
        ),
    ]);
    let mut writer = CacheWriter::create(&a.out, &order, &offsets, hidden, identity, extra)?;
    let slot_of: std::collections::HashMap<usize, usize> =
        order.iter().enumerate().map(|(s, &i)| (i, s)).collect();
    let pending: Vec<usize> = order
        .iter()
        .enumerate()
        .filter(|(s, _)| !writer.is_done(*s))
        .map(|(_, &i)| i)
        .collect();
    println!(
        "{} rows cached, {} to extract into {}",
        order.len() - pending.len(),
        pending.len(),
        a.out.display()
    );
    if pending.is_empty() {
        return Ok(());
    }
    let groups = plan_batches(&pending, &lengths, a.batch_tokens, a.max_rows)?;
    let widest = groups
        .iter()
        .map(|g| g.iter().map(|&i| lengths[i] as usize).max().unwrap_or(1))
        .map(padded_width)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .max()
        .unwrap_or(1);

    let tower = Tower::load(
        &a.config,
        &avg_path,
        TOWER_PREFIX,
        widest,
        a.device_bytes,
        a.host_bytes,
    )?;
    if tower.hidden() != hidden {
        return Err(format!(
            "the tower is {} wide, the heads {hidden}",
            tower.hidden()
        ));
    }
    require_identity_remap(&reader, &OsFiles, tower.vocab() as u64)?;
    println!(
        "tower loaded in {:.0}s; {} batches, widest {widest}",
        t0.elapsed().as_secs_f64(),
        groups.len()
    );

    let t_loop = Instant::now();
    let mut done_rows = 0usize;
    for (b, group) in groups.iter().enumerate() {
        let width = padded_width(
            group
                .iter()
                .map(|&i| lengths[i] as usize)
                .max()
                .unwrap_or(1),
        )?;
        let plan = Plan {
            bucket: 0,
            width,
            rows: group.clone(),
        };
        let batch = reader.batch(&plan, b as u64).map_err(|e| e.to_string())?;
        let rb = RealBatch::new(batch).map_err(|e| e.to_string())?;
        let mut tokens = Vec::with_capacity(group.len());
        let mut reads = Vec::with_capacity(group.len());
        for (r, &i) in group.iter().enumerate() {
            let span = rb
                .span(r)
                .ok_or(format!("batch {b}: seq {i} is not a span row"))?;
            tokens.push(rb.row_tokens(r).to_vec());
            reads.push(span.positions().to_vec());
        }
        let rows = tower.rows(&tokens, width, &reads)?;
        let mut at = 0usize;
        let mut records = Vec::with_capacity(group.len());
        for (r, &i) in group.iter().enumerate() {
            let span = rb
                .span(r)
                .ok_or(format!("batch {b}: seq {i} lost its span"))?;
            let pos = span.positions();
            let block = &rows[at * hidden..(at + pos.len()) * hidden];
            at += pos.len();
            let slot = slot_of[&i];
            let nk = span.n_candidates();
            if nk != offsets[slot + 1] - offsets[slot] {
                return Err(format!(
                    "seq {i}: the plan has {nk} candidates, the reader {}",
                    offsets[slot + 1] - offsets[slot]
                ));
            }
            let row_of = |p: u32| {
                pos.binary_search(&p)
                    .map_err(|_| format!("seq {i}: position {p} not read"))
            };
            let q = row_of(span.query_index())?;
            let hq = block[q * hidden..(q + 1) * hidden].to_vec();
            let mut cands = Vec::with_capacity(nk * hidden);
            for &c in span.candidates() {
                let k = row_of(c)?;
                cands.extend_from_slice(&block[k * hidden..(k + 1) * hidden]);
            }
            writer.put(slot, &hq, &cands)?;
            let (row_id, slot_name) = index
                .sequences
                .get(i)
                .cloned()
                .ok_or(format!("seq {i}: outside the sequence index"))?;
            let family = row_id.split(':').nth(1).unwrap_or_default().to_owned();
            records.push(RowRecord {
                slot,
                seq: i,
                row_id,
                slot_name,
                family,
                abstaining: span.is_abstaining(),
                gold_start: span.gold_start(),
                gold_end: span.gold_end(),
                n_candidates: nk,
                length: lengths[i] as usize,
                live_top_a0: heads::top(&a0, span, block)?,
                live_top_a1: heads::top(&a1, span, block)?,
            });
        }
        writer.commit(&records)?;
        done_rows += group.len();
        if b % 20 == 0 || b + 1 == groups.len() {
            println!(
                "batch {}/{} rows {done_rows} width {width} elapsed {:.0}s",
                b + 1,
                groups.len(),
                t_loop.elapsed().as_secs_f64()
            );
        }
    }
    println!(
        "done: {} rows, {} candidates, wall {:.0}s",
        order.len(),
        offsets[order.len()],
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::strided;

    #[test]
    fn strided_matches_extract_py_limit() {
        let order: Vec<usize> = (0..10).collect();
        assert_eq!(strided(&order, Some(3)), vec![0, 3, 6]);
        assert_eq!(strided(&order, Some(20)), order);
        assert_eq!(strided(&order, None), order);
    }
}
