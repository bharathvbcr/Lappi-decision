//! The feature cache, in `AUDIT/wsp-span-head-2026-11-08/extract.py`'s layout, so `score.py`
//! and the comparison read a torch cache and an ojas cache the same way.
//!
//! A cache directory holds:
//! * `layout.json`: `order` (shard sequence ids, one per slot), `cand_offsets` (slot `s`'s
//!   candidate vectors are rows `cand_offsets[s]..cand_offsets[s + 1]` of `cand.f32`),
//!   `n_candidate_vectors`, `hidden`, `split`, `shard_hash`, and provenance;
//! * `hq.f32`: `[n_slots, hidden]` little-endian f32, the hidden row at each slot's query;
//! * `cand.f32`: `[n_candidate_vectors, hidden]`, the hidden rows at each slot's distinct
//!   line starts, ascending;
//! * `rows.jsonl`: one record per extracted slot, appended per batch after its vectors are
//!   written and synced. A slot without a record is not extracted, so a pass resumes by
//!   skipping the slots `rows.jsonl` names.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

/// The cache's files.
pub const LAYOUT: &str = "layout.json";
pub const HQ: &str = "hq.f32";
pub const CAND: &str = "cand.f32";
pub const ROWS: &str = "rows.jsonl";

/// The most bytes `layout.json` or `rows.jsonl` may hold before it is refused unread.
const MAX_TEXT_BYTES: u64 = 256 << 20;

/// One extracted slot.
#[derive(Clone, Debug, PartialEq)]
pub struct RowRecord {
    pub slot: usize,
    pub seq: usize,
    pub row_id: String,
    pub slot_name: String,
    pub family: String,
    pub abstaining: bool,
    pub gold_start: usize,
    pub gold_end: usize,
    pub n_candidates: usize,
    pub length: usize,
    pub live_top_a0: (usize, usize),
    pub live_top_a1: (usize, usize),
}

impl RowRecord {
    pub fn to_json(&self) -> Value {
        json!({
            "slot": self.slot, "seq": self.seq, "row_id": self.row_id,
            "slot_name": self.slot_name, "family": self.family,
            "abstaining": self.abstaining, "gold_start": self.gold_start,
            "gold_end": self.gold_end, "n_candidates": self.n_candidates,
            "length": self.length,
            "live_top_a0": [self.live_top_a0.0, self.live_top_a0.1],
            "live_top_a1": [self.live_top_a1.0, self.live_top_a1.1],
        })
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let u = |k: &str| {
            v[k].as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or(format!("record field {k:?} is not a count: {}", v[k]))
        };
        let s = |k: &str| {
            v[k].as_str()
                .map(str::to_owned)
                .ok_or(format!("record field {k:?} is not a string"))
        };
        let pair = |k: &str| -> Result<(usize, usize), String> {
            match v[k].as_array().map(Vec::as_slice) {
                Some([a, b]) => match (a.as_u64(), b.as_u64()) {
                    (Some(a), Some(b)) => Ok((a as usize, b as usize)),
                    _ => Err(format!("record field {k:?} is not two counts")),
                },
                _ => Err(format!("record field {k:?} is not a pair")),
            }
        };
        Ok(Self {
            slot: u("slot")?,
            seq: u("seq")?,
            row_id: s("row_id")?,
            slot_name: s("slot_name")?,
            family: s("family")?,
            abstaining: v["abstaining"]
                .as_bool()
                .ok_or("record field \"abstaining\" is not a bool")?,
            gold_start: u("gold_start")?,
            gold_end: u("gold_end")?,
            n_candidates: u("n_candidates")?,
            length: u("length")?,
            live_top_a0: pair("live_top_a0")?,
            live_top_a1: pair("live_top_a1")?,
        })
    }
}

pub(crate) fn read_text(path: &Path) -> Result<String, String> {
    let at = path.display();
    let len = std::fs::metadata(path)
        .map_err(|e| format!("{at}: {e}"))?
        .len();
    if len > MAX_TEXT_BYTES {
        return Err(format!(
            "{at} is {len} bytes, over the {MAX_TEXT_BYTES}-byte cap"
        ));
    }
    std::fs::read_to_string(path).map_err(|e| format!("{at}: {e}"))
}

fn counts(v: &Value, key: &str) -> Result<Vec<usize>, String> {
    v[key]
        .as_array()
        .ok_or(format!("layout has no array {key:?}"))?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|x| x as usize)
                .ok_or(format!("layout {key:?} holds {x}"))
        })
        .collect()
}

/// A cache opened for reading: its layout and the records written so far.
pub struct Cache {
    pub root: PathBuf,
    pub layout: Value,
    pub order: Vec<usize>,
    pub cand_offsets: Vec<usize>,
    pub hidden: usize,
    pub rows: Vec<RowRecord>,
    hq: File,
    cand: File,
}

impl Cache {
    pub fn open(root: &Path) -> Result<Self, String> {
        let layout: Value = serde_json::from_str(&read_text(&root.join(LAYOUT))?)
            .map_err(|e| format!("{}: {e}", root.join(LAYOUT).display()))?;
        // The posting arm stores one vector per job. It is not a span-row cache.
        if layout.get("kind").and_then(Value::as_str) == Some(crate::posting::KIND) {
            return Err("this cache is one posting vector per job, not span rows".into());
        }
        let order = counts(&layout, "order")?;
        let cand_offsets = counts(&layout, "cand_offsets")?;
        let hidden = layout["hidden"]
            .as_u64()
            .ok_or("layout has no hidden width")? as usize;
        check_offsets(&order, &cand_offsets)?;
        let rows = read_rows(&root.join(ROWS))?;
        for r in &rows {
            if order.get(r.slot) != Some(&r.seq) {
                return Err(format!(
                    "{}: slot {} is seq {}, the layout says {:?}",
                    root.display(),
                    r.slot,
                    r.seq,
                    order.get(r.slot)
                ));
            }
            if cand_offsets[r.slot + 1] - cand_offsets[r.slot] != r.n_candidates {
                return Err(format!(
                    "{}: slot {} records {} candidates, the layout {}",
                    root.display(),
                    r.slot,
                    r.n_candidates,
                    cand_offsets[r.slot + 1] - cand_offsets[r.slot]
                ));
            }
        }
        let open = |n: &str| {
            File::open(root.join(n)).map_err(|e| format!("{}: {e}", root.join(n).display()))
        };
        let (hq, cand) = (open(HQ)?, open(CAND)?);
        let want_hq = (order.len() * hidden * 4) as u64;
        let want_cand = (cand_offsets[order.len()] * hidden * 4) as u64;
        for (f, want, n) in [(&hq, want_hq, HQ), (&cand, want_cand, CAND)] {
            let got = f.metadata().map_err(|e| e.to_string())?.len();
            if got != want {
                return Err(format!(
                    "{}: {n} is {got} bytes, the layout needs {want}",
                    root.display()
                ));
            }
        }
        Ok(Self {
            root: root.to_path_buf(),
            layout,
            order,
            cand_offsets,
            hidden,
            rows,
            hq,
            cand,
        })
    }

    /// The record of each extracted slot, by shard sequence id.
    pub fn by_seq(&self) -> Result<BTreeMap<usize, &RowRecord>, String> {
        let mut out = BTreeMap::new();
        for r in &self.rows {
            if out.insert(r.seq, r).is_some() {
                return Err(format!(
                    "{}: seq {} is recorded twice",
                    self.root.display(),
                    r.seq
                ));
            }
        }
        Ok(out)
    }

    fn floats(f: &File, row: usize, n: usize, hidden: usize) -> Result<Vec<f32>, String> {
        let mut buf = vec![0u8; n * hidden * 4];
        f.read_exact_at(&mut buf, (row * hidden * 4) as u64)
            .map_err(|e| e.to_string())?;
        Ok(buf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// Slot `slot`'s query row.
    pub fn hq(&self, slot: usize) -> Result<Vec<f32>, String> {
        Self::floats(&self.hq, slot, 1, self.hidden)
    }

    /// Slot `slot`'s candidate rows, `[n_candidates, hidden]`.
    pub fn cands(&self, slot: usize) -> Result<Vec<f32>, String> {
        let lo = self.cand_offsets[slot];
        Self::floats(
            &self.cand,
            lo,
            self.cand_offsets[slot + 1] - lo,
            self.hidden,
        )
    }
}

fn check_offsets(order: &[usize], offsets: &[usize]) -> Result<(), String> {
    if offsets.len() != order.len() + 1 || offsets.first() != Some(&0) {
        return Err(format!(
            "cand_offsets has {} entries for {} slots, or does not start at 0",
            offsets.len(),
            order.len()
        ));
    }
    if offsets.windows(2).any(|w| w[1] <= w[0]) {
        return Err("cand_offsets is not strictly increasing (a slot with no candidate)".into());
    }
    Ok(())
}

fn read_rows(path: &Path) -> Result<Vec<RowRecord>, String> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = read_text(path)?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?;
        out.push(
            RowRecord::from_json(&v).map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?,
        );
    }
    Ok(out)
}

/// A cache opened for writing. Creating one over an existing directory requires the same
/// `order`, `cand_offsets`, `hidden`, `split`, `shard_hash` and `identity` as the layout there.
pub struct CacheWriter {
    root: PathBuf,
    hidden: usize,
    cand_offsets: Vec<usize>,
    hq: File,
    cand: File,
    rows: File,
    done: Vec<bool>,
}

impl CacheWriter {
    /// `identity` holds what makes two passes the same extraction (weights, backend, inputs);
    /// it is compared on resume. `extra` is written once and not compared.
    pub fn create(
        root: &Path,
        order: &[usize],
        cand_offsets: &[usize],
        hidden: usize,
        identity: Map<String, Value>,
        extra: Map<String, Value>,
    ) -> Result<Self, String> {
        check_offsets(order, cand_offsets)?;
        std::fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
        let mut layout = Map::new();
        layout.insert("order".into(), json!(order));
        layout.insert("cand_offsets".into(), json!(cand_offsets));
        layout.insert(
            "n_candidate_vectors".into(),
            json!(cand_offsets[order.len()]),
        );
        layout.insert("hidden".into(), json!(hidden));
        layout.insert(
            "cache_dtypes".into(),
            json!({"hq": "float32", "cand": "float32"}),
        );
        for (k, v) in &identity {
            layout.insert(k.clone(), v.clone());
        }
        let lpath = root.join(LAYOUT);
        if lpath.exists() {
            let old: Value =
                serde_json::from_str(&read_text(&lpath)?).map_err(|e| e.to_string())?;
            for (k, v) in &layout {
                if old.get(k) != Some(v) {
                    return Err(format!(
                        "{} describes another extraction (its {k:?} differs); use a fresh --out",
                        lpath.display()
                    ));
                }
            }
        } else {
            for (k, v) in extra {
                layout.insert(k, v);
            }
            std::fs::write(&lpath, format!("{}\n", Value::Object(layout)))
                .map_err(|e| e.to_string())?;
        }
        let file = |n: &str, bytes: u64| -> Result<File, String> {
            let p = root.join(n);
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&p)
                .map_err(|e| format!("{}: {e}", p.display()))?;
            let len = f.metadata().map_err(|e| e.to_string())?.len();
            if len == 0 {
                f.set_len(bytes).map_err(|e| e.to_string())?;
            } else if len != bytes {
                return Err(format!(
                    "{} is {len} bytes, the layout needs {bytes}",
                    p.display()
                ));
            }
            Ok(f)
        };
        let hq = file(HQ, (order.len() * hidden * 4) as u64)?;
        let cand = file(CAND, (cand_offsets[order.len()] * hidden * 4) as u64)?;
        let mut done = vec![false; order.len()];
        for r in read_rows(&root.join(ROWS))? {
            if order.get(r.slot) != Some(&r.seq) {
                return Err(format!(
                    "{}: a record names slot {} as seq {}",
                    root.display(),
                    r.slot,
                    r.seq
                ));
            }
            done[r.slot] = true;
        }
        let rows = OpenOptions::new()
            .create(true)
            .append(true)
            .open(root.join(ROWS))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            root: root.to_path_buf(),
            hidden,
            cand_offsets: cand_offsets.to_vec(),
            hq,
            cand,
            rows,
            done,
        })
    }

    pub fn is_done(&self, slot: usize) -> bool {
        self.done[slot]
    }

    /// Write one slot's vectors: `hq` is `[hidden]`, `cands` `[n, hidden]` with `n` the
    /// layout's count for the slot. Nothing is recorded until [`CacheWriter::commit`].
    pub fn put(&self, slot: usize, hq: &[f32], cands: &[f32]) -> Result<(), String> {
        let h = self.hidden;
        let n = self.cand_offsets[slot + 1] - self.cand_offsets[slot];
        if hq.len() != h || cands.len() != n * h {
            return Err(format!(
                "slot {slot}: {} query and {} candidate values, the layout needs {h} and {}",
                hq.len(),
                cands.len(),
                n * h
            ));
        }
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        self.hq
            .write_all_at(&bytes(hq), (slot * h * 4) as u64)
            .map_err(|e| e.to_string())?;
        self.cand
            .write_all_at(&bytes(cands), (self.cand_offsets[slot] * h * 4) as u64)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Sync the vectors written so far, then append `records` in one write and sync it.
    pub fn commit(&mut self, records: &[RowRecord]) -> Result<(), String> {
        self.hq.sync_data().map_err(|e| e.to_string())?;
        self.cand.sync_data().map_err(|e| e.to_string())?;
        let text: String = records
            .iter()
            .map(|r| format!("{}\n", r.to_json()))
            .collect();
        self.rows
            .write_all(text.as_bytes())
            .map_err(|e| format!("{}: {e}", self.root.display()))?;
        self.rows.sync_data().map_err(|e| e.to_string())?;
        for r in records {
            self.done[r.slot] = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("qd-span-extract-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn rec(slot: usize, seq: usize, n: usize) -> RowRecord {
        RowRecord {
            slot,
            seq,
            row_id: format!("r:{seq}"),
            slot_name: "s".into(),
            family: "f".into(),
            abstaining: false,
            gold_start: 0,
            gold_end: n - 1,
            n_candidates: n,
            length: 9,
            live_top_a0: (0, 1),
            live_top_a1: (1, 1),
        }
    }

    #[test]
    fn a_written_cache_reads_back_and_resumes() {
        let root = scratch("roundtrip");
        let order = [7usize, 3];
        let offsets = [0usize, 2, 5];
        let id = Map::from_iter([("split".to_owned(), json!("val"))]);
        let mut w =
            CacheWriter::create(&root, &order, &offsets, 2, id.clone(), Map::new()).unwrap();
        w.put(1, &[1.0, 2.0], &[3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .unwrap();
        assert!(
            w.put(0, &[1.0, 2.0], &[1.0]).is_err(),
            "a short candidate block"
        );
        w.commit(&[rec(1, 3, 3)]).unwrap();
        drop(w);

        let w = CacheWriter::create(&root, &order, &offsets, 2, id.clone(), Map::new()).unwrap();
        assert!(
            w.is_done(1) && !w.is_done(0),
            "resume skips what rows.jsonl names"
        );
        let other = Map::from_iter([("split".to_owned(), json!("train"))]);
        assert!(CacheWriter::create(&root, &order, &offsets, 2, other, Map::new()).is_err());

        let c = Cache::open(&root).unwrap();
        assert_eq!(c.order, order);
        assert_eq!(c.hq(1).unwrap(), vec![1.0, 2.0]);
        assert_eq!(c.cands(1).unwrap(), vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(c.rows, vec![rec(1, 3, 3)]);
        assert_eq!(
            c.by_seq().unwrap().keys().copied().collect::<Vec<_>>(),
            vec![3]
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_record_that_disagrees_with_the_layout_is_refused() {
        let root = scratch("disagree");
        let mut w =
            CacheWriter::create(&root, &[7, 3], &[0, 2, 5], 2, Map::new(), Map::new()).unwrap();
        w.commit(&[rec(0, 7, 3)]).unwrap(); // slot 0 has 2 candidates in the layout
        drop(w);
        let err = Cache::open(&root).err().unwrap();
        assert!(err.contains("records 3 candidates"), "{err}");
        std::fs::remove_dir_all(&root).unwrap();
        assert!(
            CacheWriter::create(&root, &[7], &[0, 0], 2, Map::new(), Map::new()).is_err(),
            "a slot with no candidate"
        );
    }
}
