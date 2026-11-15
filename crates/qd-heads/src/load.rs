//! Rows, labels and vectors for one admitted arm. Only [`load`] opens a vector, a row or a label,
//! and only with an [`Admitted`] token. Inputs are re-read through qd-span-extract's own readers,
//! which hold each file to its report's sha256 again. Errors name a file and a line, never a
//! row's text, key, label or option name.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use qd_prep::job_decidability::sonnet_slots;
use qd_prep::synth_career;
use qd_span_extract::posting::PostingCache;
use qd_span_extract::posting_features::{Source, Split, read_floor, read_sources};
use serde_json::Value;

use crate::gate::{Admitted, Arm, Role};

/// One slot's rows for one arm.
pub struct SlotRows {
    pub slot: String,
    pub n_options: usize,
    /// Train rows, real then floor: `x` is `n x d` as cached, `labels` fixture option indices.
    pub x: Vec<f32>,
    pub labels: Vec<usize>,
    pub n_real: usize,
    pub n_floor: usize,
    /// Val lines with a Sonnet reading for the slot, and their reference options.
    pub val_x: Vec<f32>,
    pub val_refs: Vec<usize>,
    /// matched_rows_control only: sonnet_single rows kept and left out by the d1_single key set.
    pub matched: Option<(usize, usize)>,
}

pub struct Loaded {
    pub hidden: usize,
    pub slots: Vec<SlotRows>,
}

/// `(source, line)` to feature row, from a cache's `index.jsonl`.
fn index(dir: &Path) -> Result<HashMap<(String, usize), usize>, String> {
    let path = dir.join("index.jsonl");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = HashMap::new();
    for (i, l) in text.lines().enumerate() {
        let v: Value = serde_json::from_str(l)
            .map_err(|_| format!("{} line {}: not JSON", path.display(), i + 1))?;
        let (Some(src), Some(line), Some(feat)) = (
            v["source"].as_str(),
            v["line"].as_u64(),
            v["feature"].as_u64(),
        ) else {
            return Err(format!(
                "{} line {}: not an index line",
                path.display(),
                i + 1
            ));
        };
        if out
            .insert((src.to_owned(), line as usize), feat as usize)
            .is_some()
        {
            return Err(format!(
                "{} line {}: a repeated (source, line)",
                path.display(),
                i + 1
            ));
        }
    }
    Ok(out)
}

fn lines(src: &Source) -> Result<Vec<Value>, String> {
    let body = std::str::from_utf8(&src.bytes).map_err(|_| format!("{}: not UTF-8", src.rel))?;
    body.lines()
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).map_err(|_| format!("{} line {}: not JSON", src.rel, i + 1))
        })
        .collect()
}

struct Cache {
    cache: PostingCache,
    index: HashMap<(String, usize), usize>,
}

impl Cache {
    fn open(dir: &Path) -> Result<Self, String> {
        Ok(Self {
            cache: PostingCache::open(dir)?,
            index: index(dir)?,
        })
    }

    fn push(&self, rel: &str, line: usize, x: &mut Vec<f32>) -> Result<(), String> {
        let f = self
            .index
            .get(&(rel.to_owned(), line))
            .ok_or_else(|| format!("{rel} line {line} has no feature in the cache index"))?;
        x.extend(self.cache.vector(*f)?);
        Ok(())
    }
}

fn option_of(options: &[String], name: &str, where_: &str) -> Result<usize, String> {
    options
        .iter()
        .position(|o| o == name)
        .ok_or_else(|| format!("{where_}: a label that is not one of the slot's fixture options"))
}

/// Load every slot's rows for the admitted arm.
pub fn load(adm: &Admitted) -> Result<Loaded, String> {
    let fixture = synth_career::fixture()?;
    let floor_cache = Cache::open(&adm.cache(Role::Floor).ok_or("no floor cache")?.dir)?;
    let val_cache = Cache::open(&adm.cache(Role::Val).ok_or("no val cache")?.dir)?;
    let train_cache = match adm.cache(Role::Train) {
        Some(c) => Some(Cache::open(&c.dir)?),
        None => None,
    };
    let hidden = val_cache.cache.hidden;
    if floor_cache.cache.hidden != hidden
        || train_cache
            .as_ref()
            .is_some_and(|c| c.cache.hidden != hidden)
    {
        return Err("the caches differ in width".into());
    }

    let (floor_src, _) = read_floor(&adm.build_root.join("floor"), &adm.floor_report_sha256)?;
    let floor_rows = lines(&floor_src[0])?;
    let (val_src, _) = read_sources(
        Split::Val,
        &adm.build_root.join("pairs"),
        &adm.pairs_report_sha256,
    )?;
    let val_lines = lines(&val_src[0])?;
    let pools: BTreeMap<String, Vec<Value>> = match adm.arm.pool() {
        Some(_) => {
            let (srcs, _) = read_sources(
                Split::Train,
                &adm.build_root.join("pool-v2"),
                &adm.pool_report_sha256,
            )?;
            srcs.iter()
                .map(|s| Ok((s.rel.clone(), lines(s)?)))
                .collect::<Result<_, String>>()?
        }
        None => BTreeMap::new(),
    };

    let mut used_floor = 0usize;
    let mut slots = Vec::new();
    for spec in &fixture {
        let slot = spec.slot.as_str();
        let mut x = Vec::new();
        let mut labels = Vec::new();
        let mut matched = None;
        if let (Some(pool), Some(tc)) = (adm.arm.pool(), train_cache.as_ref()) {
            let rel = format!("{pool}/rows.jsonl");
            let rows = pools.get(&rel).ok_or("the arm's pool file was not read")?;
            let keep: Option<HashMap<&str, &str>> = if adm.arm == Arm::MatchedRowsControl {
                let d1 = pools
                    .get("d1_single/rows.jsonl")
                    .ok_or("the d1_single pool was not read")?;
                let mut m = HashMap::new();
                for (i, r) in d1.iter().enumerate() {
                    if r["slot"] == slot {
                        let (Some(k), Some(v)) =
                            (r["posting_key"].as_str(), r["row_version_sha256"].as_str())
                        else {
                            return Err(format!(
                                "d1_single/rows.jsonl line {}: no key or version",
                                i + 1
                            ));
                        };
                        m.insert(k, v);
                    }
                }
                Some(m)
            } else {
                None
            };
            let (mut kept, mut left) = (0usize, 0usize);
            for (i, r) in rows.iter().enumerate() {
                if r["slot"] != slot {
                    continue;
                }
                let where_ = format!("{rel} line {}", i + 1);
                if r["weight"].as_f64() != Some(1.0) {
                    return Err(format!("{where_}: a pool row's weight is not 1.0"));
                }
                if let Some(keys) = &keep {
                    let k = r["posting_key"]
                        .as_str()
                        .ok_or(format!("{where_}: no key"))?;
                    match keys.get(k) {
                        None => {
                            left += 1;
                            continue;
                        }
                        Some(v) if Some(*v) != r["row_version_sha256"].as_str() => {
                            return Err(format!(
                                "{where_}: a matched key's row_version_sha256 differs from d1_single's"
                            ));
                        }
                        Some(_) => kept += 1,
                    }
                }
                let label = r["label"].as_str().ok_or(format!("{where_}: no label"))?;
                labels.push(option_of(&spec.options, label, &where_)?);
                tc.push(&rel, i + 1, &mut x)?;
            }
            if keep.is_some() {
                matched = Some((kept, left));
            }
        }
        let n_real = labels.len();
        for (i, r) in floor_rows.iter().enumerate() {
            if r["slot"] != slot {
                continue;
            }
            let where_ = format!("floor rows.jsonl line {}", i + 1);
            let ci = r["class_index"]
                .as_u64()
                .ok_or(format!("{where_}: no class_index"))? as usize;
            if spec.options.get(ci).map(String::as_str) != r["class"].as_str() {
                return Err(format!(
                    "{where_}: class and class_index disagree with the fixture"
                ));
            }
            labels.push(ci);
            floor_cache.push("rows.jsonl", i + 1, &mut x)?;
        }
        let n_floor = labels.len() - n_real;
        used_floor += n_floor;
        let mut val_x = Vec::new();
        let mut val_refs = Vec::new();
        for (i, l) in val_lines.iter().enumerate() {
            let where_ = format!("val.jsonl line {}", i + 1);
            if l["uniform_sample"].as_bool() != Some(true) {
                continue;
            }
            let Some(reading) = sonnet_slots(l).and_then(|m| m.get(slot)) else {
                continue;
            };
            let name = reading
                .as_str()
                .ok_or(format!("{where_}: a non-string reading"))?;
            val_refs.push(option_of(&spec.options, name, &where_)?);
            val_cache.push("val.jsonl", i + 1, &mut val_x)?;
        }
        slots.push(SlotRows {
            slot: slot.to_owned(),
            n_options: spec.options.len(),
            x,
            labels,
            n_real,
            n_floor,
            val_x,
            val_refs,
            matched,
        });
    }
    // (iii): the floor is used whole across the slots.
    let ledgered = adm.floor_row["rows"]
        .as_u64()
        .ok_or("the floor row has no rows")? as usize;
    if used_floor != ledgered {
        return Err(format!(
            "(iii) the slots use {used_floor} floor rows, the floor row records {ledgered}; no subset"
        ));
    }
    Ok(Loaded { hidden, slots })
}
