//! One feature vector per job posting, the posting arm of the span-extract cache.
//!
//! The four choice slots (`role_fit`, `sponsorship`, `work_mode`, `seniority`) read that same
//! vector. A span-row cache (`hq.f32` / `cand.f32` / `cand_offsets`) is not this path, and a
//! posting cache is not opened as span rows.
//!
//! Directory:
//! * `layout.json` with `kind` = [`KIND`], `order`, `hidden`, `n_postings`, `slots`;
//! * `vec.f32`: `[n_postings, hidden]` little-endian f32, one row per posting;
//! * `rows.jsonl`: `seq`, `posting_id`, `tops` (one top-1 index per slot, in [`SLOTS`] order).

use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::cache::{self, LAYOUT, ROWS};

/// Layout `kind` for this arm. Span layouts have no kind.
pub const KIND: &str = "posting";
/// The one matrix. Not `hq.f32` and not `cand.f32`.
pub const VEC: &str = "vec.f32";
/// Choice slots, in fixture order. Every posting cache names these four.
pub const SLOTS: [&str; 4] = ["role_fit", "sponsorship", "work_mode", "seniority"];

/// One posting's record.
#[derive(Clone, Debug, PartialEq)]
pub struct PostingRecord {
    pub seq: usize,
    pub posting_id: String,
    pub tops: [usize; 4],
}

/// A posting cache opened for reading.
pub struct PostingCache {
    pub root: PathBuf,
    pub hidden: usize,
    pub rows: Vec<PostingRecord>,
    vec: File,
}

impl PostingCache {
    pub fn open(root: &Path) -> Result<Self, String> {
        let layout: Value = serde_json::from_str(&cache::read_text(&root.join(LAYOUT))?)
            .map_err(|e| format!("{}: {e}", root.join(LAYOUT).display()))?;
        let kind = layout.get("kind").and_then(Value::as_str);
        let span_rows = layout.get("cand_offsets").is_some_and(Value::is_array);
        if kind != Some(KIND) || span_rows {
            if span_rows || kind.is_none() || kind == Some("span") {
                return Err("this cache is span rows, not one posting vector".into());
            }
            return Err(format!(
                "{}: kind is {kind:?}, not {KIND:?}",
                root.display()
            ));
        }
        let slots = layout["slots"]
            .as_array()
            .ok_or("posting layout has no slots array")?;
        let got: Vec<&str> = slots.iter().map(|s| s.as_str().unwrap_or("")).collect();
        if got != SLOTS {
            return Err(format!(
                "posting layout slots are {got:?}, not the four choice slots"
            ));
        }
        let hidden = layout["hidden"]
            .as_u64()
            .ok_or("posting layout has no hidden width")? as usize;
        let n = layout["n_postings"]
            .as_u64()
            .ok_or("posting layout has no n_postings")? as usize;
        let order = layout["order"]
            .as_array()
            .ok_or("posting layout has no order")?;
        if order.len() != n || hidden == 0 {
            return Err(format!(
                "posting layout order has {} entries for {n} postings of width {hidden}",
                order.len()
            ));
        }
        let rows = read_records(&root.join(ROWS), n)?;
        let vec =
            File::open(root.join(VEC)).map_err(|e| format!("{}: {e}", root.join(VEC).display()))?;
        let want = (n * hidden * 4) as u64;
        let got = vec.metadata().map_err(|e| e.to_string())?.len();
        if got != want {
            return Err(format!(
                "{}: {VEC} is {got} bytes, one vector per posting needs {want}",
                root.display()
            ));
        }
        Ok(Self {
            root: root.to_path_buf(),
            hidden,
            rows,
            vec,
        })
    }

    /// Posting `index`'s vector. `slot` selects which choice head will read it; every slot of
    /// the four returns this same row.
    pub fn slot_vector(&self, index: usize, slot: &str) -> Result<Vec<f32>, String> {
        if !SLOTS.contains(&slot) {
            return Err(format!("unknown choice slot {slot:?}"));
        }
        self.vector(index)
    }

    pub fn vector(&self, index: usize) -> Result<Vec<f32>, String> {
        if index >= self.rows.len() && self.rows.is_empty() {
            return Err(format!("posting {index} is not in the cache"));
        }
        let n = self.vec.metadata().map_err(|e| e.to_string())?.len() as usize / (self.hidden * 4);
        if index >= n {
            return Err(format!("posting {index} is not in the cache"));
        }
        let mut buf = vec![0u8; self.hidden * 4];
        self.vec
            .read_exact_at(&mut buf, (index * self.hidden * 4) as u64)
            .map_err(|e| e.to_string())?;
        Ok(buf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    pub fn len(&self) -> usize {
        (self.vec.metadata().map(|m| m.len()).unwrap_or(0) as usize) / (self.hidden * 4)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn read_records(path: &Path, n: usize) -> Result<Vec<PostingRecord>, String> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = cache::read_text(path)?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
        let seq = v["seq"].as_u64().ok_or("posting record has no seq")? as usize;
        let posting_id = v["posting_id"]
            .as_str()
            .ok_or("posting record has no posting_id")?
            .to_owned();
        let tops_v = v["tops"]
            .as_array()
            .ok_or("posting record tops is not four counts")?;
        if tops_v.len() != SLOTS.len() {
            return Err(format!(
                "posting record tops has {} entries, not {}",
                tops_v.len(),
                SLOTS.len()
            ));
        }
        let mut tops = [0usize; 4];
        for (t, x) in tops.iter_mut().zip(tops_v) {
            *t = x.as_u64().ok_or("posting record top is not a count")? as usize;
        }
        if seq >= n {
            return Err(format!("posting record seq {seq} is past {n} postings"));
        }
        out.push(PostingRecord {
            seq,
            posting_id,
            tops,
        });
    }
    Ok(out)
}

/// Write a posting cache. `rows` is `(posting_id, vector, tops)`.
pub fn write(
    root: &Path,
    hidden: usize,
    rows: &[(&str, &[f32], [usize; 4])],
) -> Result<(), String> {
    if hidden == 0 {
        return Err("hidden width is 0".into());
    }
    std::fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
    let mut bytes = Vec::with_capacity(rows.len() * hidden * 4);
    let mut lines = String::new();
    let mut order = Vec::with_capacity(rows.len());
    for (seq, (id, vector, tops)) in rows.iter().enumerate() {
        if vector.len() != hidden {
            return Err(format!(
                "posting {id:?} has {} values, the width is {hidden}",
                vector.len()
            ));
        }
        if !vector.iter().all(|v| v.is_finite()) {
            return Err(format!("posting {id:?} has a non-finite feature"));
        }
        for x in *vector {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        order.push(seq);
        lines.push_str(&format!(
            "{}\n",
            json!({"seq": seq, "posting_id": id, "tops": tops})
        ));
    }
    let layout = json!({
        "kind": KIND,
        "order": order,
        "hidden": hidden,
        "n_postings": rows.len(),
        "slots": SLOTS,
        "cache_dtypes": {"vec": "float32"},
    });
    std::fs::write(root.join(LAYOUT), format!("{layout}\n")).map_err(|e| e.to_string())?;
    let mut vec = File::create(root.join(VEC)).map_err(|e| e.to_string())?;
    vec.write_all(&bytes).map_err(|e| e.to_string())?;
    vec.sync_all().map_err(|e| e.to_string())?;
    std::fs::write(root.join(ROWS), lines).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{Cache, CacheWriter, RowRecord};
    use serde_json::Map;

    fn scratch(name: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("qd-posting-cache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn span_rec(slot: usize, seq: usize, n: usize) -> RowRecord {
        RowRecord {
            slot,
            seq,
            row_id: format!("r:{seq}"),
            slot_name: "line".into(),
            family: "span".into(),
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
    fn a_posting_is_one_vector_and_a_span_cache_stays_span_rows() {
        let posting_root = scratch("posting");
        let vector = [1.5f32, -2.0, 3.25, 0.5];
        let tops = [1usize, 0, 2, 4];
        write(&posting_root, 4, &[("job-1", &vector, tops)]).unwrap();
        let cache = PostingCache::open(&posting_root).unwrap();
        let got = cache.slot_vector(0, "role_fit").unwrap();
        assert_eq!(got, vector);
        for slot in SLOTS {
            assert_eq!(
                cache.slot_vector(0, slot).unwrap(),
                got,
                "{slot} reads the same posting vector"
            );
        }
        let bytes = std::fs::metadata(posting_root.join(VEC)).unwrap().len();
        assert_eq!(
            bytes,
            (4 * 4) as u64,
            "one vector on disk, not one copy per slot"
        );
        assert!(
            cache.slot_vector(0, "span").is_err(),
            "a span name is not a choice slot"
        );
        let span_err = match Cache::open(&posting_root) {
            Err(e) => e,
            Ok(_) => panic!("a posting directory opened as span rows"),
        };
        assert!(
            span_err.contains("one posting vector per job, not span rows"),
            "{span_err}"
        );

        let span_root = scratch("span");
        let mut w = CacheWriter::create(
            &span_root,
            &[7usize],
            &[0usize, 2],
            2,
            Map::new(),
            Map::new(),
        )
        .unwrap();
        w.put(0, &[1.0, 2.0], &[3.0, 4.0, 5.0, 6.0]).unwrap();
        w.commit(&[span_rec(0, 7, 2)]).unwrap();
        drop(w);
        let span = Cache::open(&span_root).unwrap();
        assert_eq!(span.hq(0).unwrap(), vec![1.0, 2.0]);
        assert_eq!(span.cands(0).unwrap(), vec![3.0, 4.0, 5.0, 6.0]);
        assert_eq!(span.rows.len(), 1);
        let as_posting = match PostingCache::open(&span_root) {
            Err(e) => e,
            Ok(_) => panic!("span rows opened as one posting vector"),
        };
        assert!(
            as_posting.contains("span rows, not one posting vector"),
            "{as_posting}"
        );

        std::fs::remove_dir_all(&posting_root).unwrap();
        std::fs::remove_dir_all(&span_root).unwrap();
    }
}
