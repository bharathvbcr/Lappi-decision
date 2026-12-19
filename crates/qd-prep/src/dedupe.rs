//! `qd_data.dedupe.dedupe`'s MinHash path: sign, band, confirm, cluster, keep.
//!
//! The reference takes every searched content unit (rows grouped by `identity_key` and the
//! digest of their text), signs its shingle set, bands the signatures
//! (`qd_data.minhash.candidate_pairs`, with v6's agreement prefilter when one is set), confirms
//! each candidate with an exact Jaccard over the two shingle sets, and unions every confirmed
//! pair whose units sit in different repos -- a pair inside one repo is counted, never merged,
//! because one repo is one side of the split. In each connected component one unit survives:
//!
//! - rule 0, `lexical` (v5): the bytewise-smallest unit key;
//! - rule 1, `split_priority` (v6, GAP-QD-DATA-DEDUPE-KEEP-RULE-LEXICAL-SPLIT-BLIND-2026-10-03):
//!   the unit of the most protected split (held-out 2, val 1, train 0), then the smallest key.
//!
//! This module does exactly that over the same units, reusing [`crate::wire`]'s shingle sets
//! and [`crate::minhash`]'s signing (one embedded `QDPMHIN1` request) and [`crate::lsh`]'s
//! banding. Shingling, a unit's split rank (`qd_data.dedupe.unit_split_ranks`) and the
//! exact-content path stay in Python, which owns them; this computes what the reference
//! computes from them. Python is the oracle: `python/tests/test_qd_prep_dedupe_parity.py`.
//!
//! Request (`QDPDDIN2` with `dedupe_within_repo=false`, or `QDPDDIN3` with explicit
//! `dedupe_within_repo: u8`), little-endian throughout:
//!
//! ```text
//! magic 8 | threshold f64 | bands u32 | rows u32 | min_agreement_permille u32 | keep_rule u32
//!         | [dedupe_within_repo u8 (QDPDDIN3 only; 0=false, 1=true; QDPDDIN2 implies false)]
//!         | max_pairs u64 | n_units u64
//!         | n_units x u32 key lengths | the keys' bytes, concatenated
//!         | n_units x u32 repo lengths | the repos' bytes, concatenated
//!         | n_units x u8 split ranks
//!         | n_units x u32 label_entry_counts
//!         | per unit: label_entry_count x (task_digest [u8; 32] | gold_digest [u8; 32])
//!         | a complete QDPMHIN1 request (see `crate::wire`) whose document i is unit i
//! ```
//!
//! Reply (`QDPDDOK2`):
//!
//! ```text
//! magic 8 | truncated u8 | n_candidate_pairs u64 | n_cross_repo_pairs u64
//!         | n_within_repo_pairs u64 | n_clusters u64
//!         | per cluster: has_kept u8 | [if has_kept == 1: kept u32]
//!                        | n_dropped u32 | n_dropped x u32 | min_edge_jaccard f64
//! ```
//!
//! Clusters come in the reference's order (by their smallest key), each dropped list in key
//! order. When any two label entries across the units of a connected component share a
//! `task_digest` (`(family_id, slot_name)`) with disagreeing `gold_digest`s, the entire
//! component is dropped (`kept = None`, all members in `dropped`). A truncated candidate search
//! still clusters the pairs it found, as the reference does before it reports `NotRun`; the flag
//! says so.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

use crate::lsh;
use crate::wire::{self, Cursor};

pub const INPUT_MAGIC: &[u8; 8] = b"QDPDDIN2";
pub const INPUT_MAGIC_V3: &[u8; 8] = b"QDPDDIN3";
pub const LEGACY_INPUT_MAGIC_V1: &[u8; 8] = b"QDPDDIN1";
pub const OUTPUT_MAGIC: &[u8; 8] = b"QDPDDOK2";
/// The embedded MinHash request's bound plus room for the keys, repos and label digests.
pub const MAX_INPUT_BYTES: u64 = wire::MAX_INPUT_BYTES + (1 << 30);
/// Upper bound on total per-unit label digest entries in one request.
pub const MAX_LABEL_ENTRIES: u64 = wire::MAX_DOCS * 64;
/// `qd_data.config.DEDUPE_KEEP_LEXICAL`.
pub const KEEP_LEXICAL: u32 = 0;
/// `qd_data.config.DEDUPE_KEEP_SPLIT_PRIORITY`.
pub const KEEP_SPLIT_PRIORITY: u32 = 1;
/// The index of `heldout` in `qd_data.config.SPLITS`.
pub const MAX_SPLIT_RANK: u8 = 2;

/// One canonical `(family_id, slot_name) -> GoldAnswer` digest pair carried by a content unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelDigest {
    pub task: [u8; 32],
    pub gold: [u8; 32],
}

/// A parsed request.
#[derive(Debug)]
pub struct Request<'b> {
    pub threshold: f64,
    pub bands: usize,
    pub rows: usize,
    pub min_agreement_permille: u32,
    pub keep_rule: u32,
    pub dedupe_within_repo: bool,
    pub max_pairs: u64,
    pub keys: Vec<&'b [u8]>,
    pub repos: Vec<&'b [u8]>,
    pub ranks: Vec<u8>,
    pub labels: Vec<Vec<LabelDigest>>,
    pub minhash: wire::Request<'b>,
}

/// One connected component of more than one unit.
#[derive(Debug, PartialEq)]
pub struct Cluster {
    /// Surviving unit index, or `None` when the component had conflicting gold labels and all
    /// member units were dropped.
    pub kept: Option<u32>,
    pub dropped: Vec<u32>,
    pub min_edge_jaccard: f64,
}

/// What the MinHash path decided.
#[derive(Debug, PartialEq)]
pub struct Outcome {
    pub truncated: bool,
    pub n_candidate_pairs: u64,
    pub n_cross_repo_pairs: u64,
    pub n_within_repo_pairs: u64,
    pub clusters: Vec<Cluster>,
}

/// `n` byte strings: `n` u32 lengths, then their bytes concatenated.
fn byte_strings<'b>(
    c: &mut Cursor<'b>,
    buf: &'b [u8],
    n: usize,
    (lengths_what, bytes_what): (&str, &str),
) -> Result<Vec<&'b [u8]>, String> {
    let lengths = c.take(
        n.checked_mul(4).ok_or("the length count overflows")?,
        lengths_what,
    )?;
    let mut out = Vec::with_capacity(n);
    for len in buf[lengths].as_chunks::<4>().0 {
        let range = c.take(u32::from_le_bytes(*len) as usize, bytes_what)?;
        out.push(&buf[range]);
    }
    Ok(out)
}

/// `n` units' label digest lists: `n` u32 counts, then per-unit `count x (task[32] | gold[32])`.
fn label_digests(
    c: &mut Cursor<'_>,
    buf: &[u8],
    n: usize,
) -> Result<Vec<Vec<LabelDigest>>, String> {
    let counts_range = c.take(
        n.checked_mul(4).ok_or("the label entry count overflows")?,
        "label entry counts",
    )?;
    let mut counts = Vec::with_capacity(n);
    let mut total: u64 = 0;
    for raw in buf[counts_range].as_chunks::<4>().0 {
        let count = u32::from_le_bytes(*raw);
        total = total
            .checked_add(u64::from(count))
            .ok_or("total label entries overflows")?;
        if total > MAX_LABEL_ENTRIES {
            return Err(format!(
                "{total} label digest entries; the bound is {MAX_LABEL_ENTRIES}"
            ));
        }
        counts.push(count as usize);
    }
    let mut out = Vec::with_capacity(n);
    for count in counts {
        let byte_len = count
            .checked_mul(64)
            .ok_or("unit label digest byte length overflows")?;
        let slice = &buf[c.take(byte_len, "label digests")?];
        let mut unit_labels = Vec::with_capacity(count);
        for chunk in slice.as_chunks::<64>().0 {
            let mut task = [0u8; 32];
            let mut gold = [0u8; 32];
            task.copy_from_slice(&chunk[..32]);
            gold.copy_from_slice(&chunk[32..]);
            unit_labels.push(LabelDigest { task, gold });
        }
        out.push(unit_labels);
    }
    Ok(out)
}

/// Parse and validate a request. Nothing is signed until all of it has been read.
pub fn parse(buf: &[u8]) -> Result<Request<'_>, String> {
    if buf.len() as u64 > MAX_INPUT_BYTES {
        return Err(format!(
            "input is {} bytes; the bound is {MAX_INPUT_BYTES}",
            buf.len()
        ));
    }
    let mut c = Cursor::new(buf);
    let magic = &buf[c.take(8, "the magic")?];
    if magic == LEGACY_INPUT_MAGIC_V1 {
        return Err(format!(
            "unsupported dedupe protocol version {:?}; expected {:?} or {:?} (per-unit label \
             digests required for gold-label conflict checks)",
            String::from_utf8_lossy(LEGACY_INPUT_MAGIC_V1),
            String::from_utf8_lossy(INPUT_MAGIC),
            String::from_utf8_lossy(INPUT_MAGIC_V3),
        ));
    }
    let has_within_repo_flag = if magic == INPUT_MAGIC {
        false
    } else if magic == INPUT_MAGIC_V3 {
        true
    } else {
        return Err(format!(
            "input does not start with {:?} or {:?}",
            String::from_utf8_lossy(INPUT_MAGIC),
            String::from_utf8_lossy(INPUT_MAGIC_V3),
        ));
    };
    let threshold = f64::from_bits(c.u64("threshold")?);
    if !(threshold > 0.0 && threshold <= 1.0) {
        return Err(format!("threshold {threshold} is outside (0, 1]"));
    }
    let bands = u64::from(c.u32("bands")?);
    let rows = u64::from(c.u32("rows")?);
    if bands > lsh::MAX_BANDED_VALUES
        || rows > lsh::MAX_BANDED_VALUES
        || bands * rows > lsh::MAX_BANDED_VALUES
    {
        return Err(format!(
            "{bands} bands of {rows} rows: each, and their product, must be at most {}",
            lsh::MAX_BANDED_VALUES
        ));
    }
    let min_agreement_permille = c.u32("min_agreement_permille")?;
    if min_agreement_permille > lsh::MAX_AGREEMENT_PERMILLE {
        return Err(format!(
            "min_agreement_permille {min_agreement_permille}; the bound is {}",
            lsh::MAX_AGREEMENT_PERMILLE
        ));
    }
    let keep_rule = c.u32("keep_rule")?;
    if keep_rule != KEEP_LEXICAL && keep_rule != KEEP_SPLIT_PRIORITY {
        return Err(format!(
            "keep_rule {keep_rule} is neither {KEEP_LEXICAL} (lexical) nor \
             {KEEP_SPLIT_PRIORITY} (split_priority)"
        ));
    }
    let dedupe_within_repo = if has_within_repo_flag {
        match buf[c.take(1, "dedupe_within_repo")?][0] {
            0 => false,
            1 => true,
            other => {
                return Err(format!(
                    "dedupe_within_repo {other} is neither 0 (false) nor 1 (true)"
                ));
            }
        }
    } else {
        false
    };
    let max_pairs = c.u64("max_pairs")?;
    if max_pairs > lsh::MAX_PAIRS {
        return Err(format!(
            "max_pairs {max_pairs}; the bound is {}",
            lsh::MAX_PAIRS
        ));
    }
    let n_units = c.u64("n_units")?;
    if n_units > wire::MAX_DOCS {
        return Err(format!("{n_units} units; the bound is {}", wire::MAX_DOCS));
    }
    let n = n_units as usize;
    let keys = byte_strings(&mut c, buf, n, ("key lengths", "key bytes"))?;
    let repos = byte_strings(&mut c, buf, n, ("repo lengths", "repo bytes"))?;
    let ranks = buf[c.take(n, "split ranks")?].to_vec();
    if let Some((i, r)) = ranks.iter().enumerate().find(|(_, r)| **r > MAX_SPLIT_RANK) {
        return Err(format!(
            "unit {i} has split rank {r}; the ranks are 0..={MAX_SPLIT_RANK}"
        ));
    }
    let labels = label_digests(&mut c, buf, n)?;
    let mut unique: HashSet<&[u8]> = HashSet::with_capacity(n);
    for &key in &keys {
        if !unique.insert(key) {
            return Err(format!(
                "unit key {:?} appears twice; a content unit is one key",
                String::from_utf8_lossy(key)
            ));
        }
    }
    let minhash = wire::parse(&buf[c.at..])?;
    if minhash.docs.len() != n {
        return Err(format!(
            "{n} units but the MinHash request holds {} shingle sets",
            minhash.docs.len()
        ));
    }
    if (bands * rows) as usize > minhash.family.num_perm() {
        return Err(format!(
            "{bands} bands of {rows} rows read past the {} permutations signed",
            minhash.family.num_perm()
        ));
    }
    Ok(Request {
        threshold,
        bands: bands as usize,
        rows: rows as usize,
        min_agreement_permille,
        keep_rule,
        dedupe_within_repo,
        max_pairs,
        keys,
        repos,
        ranks,
        labels,
        minhash,
    })
}

/// A disjoint-set forest over unit indices; which member survives is the keep rule's.
struct UnionFind(Vec<u32>);

impl UnionFind {
    fn find(&mut self, x: u32) -> u32 {
        let mut root = x;
        while self.0[root as usize] != root {
            root = self.0[root as usize];
        }
        let mut at = x;
        while self.0[at as usize] != root {
            let next = self.0[at as usize];
            self.0[at as usize] = root;
            at = next;
        }
        root
    }

    fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[ra.max(rb) as usize] = ra.min(rb);
        }
    }
}

impl Request<'_> {
    /// The MinHash path's decisions. The result does not depend on `threads`.
    pub fn run(&self, threads: usize) -> Result<Outcome, String> {
        let n = self.keys.len();
        let num_perm = self.minhash.family.num_perm();
        let width = self.bands * self.rows;
        let signatures = self.minhash.sign(threads)?;
        let mut banded = Vec::with_capacity(n * width);
        for sig in signatures.chunks_exact(num_perm) {
            banded.extend_from_slice(&sig[..width]);
        }
        let banding = lsh::Request {
            bands: self.bands,
            rows: self.rows,
            max_pairs: self.max_pairs,
            keys: self.keys.clone(),
            values: banded,
            min_agreement_permille: self.min_agreement_permille,
            crossing: None,
        };
        let (pairs, truncated) = banding.candidate_pairs(threads)?;
        let sets: Vec<HashSet<&[u8]>> = self
            .minhash
            .docs
            .iter()
            .map(|doc| self.minhash.shingles(doc).collect())
            .collect();

        let mut forest = UnionFind((0..n as u32).collect());
        let mut edges: Vec<(u32, u32, f64)> = Vec::new();
        let mut n_cross = 0u64;
        let mut n_within = 0u64;
        for &(a, b) in &pairs {
            let (sa, sb) = (&sets[a as usize], &sets[b as usize]);
            let (small, large) = if sa.len() <= sb.len() {
                (sa, sb)
            } else {
                (sb, sa)
            };
            let inter = small.iter().filter(|s| large.contains(*s)).count();
            let union = sa.len() + sb.len() - inter;
            // `exact_jaccard`: |A & B| / |A | B|, both exact integers, one correctly rounded
            // division; two empty sets are 0.0 (unreachable: an empty set cannot be signed).
            let j = if union == 0 {
                0.0
            } else {
                inter as f64 / union as f64
            };
            if j < self.threshold {
                continue;
            }
            if self.repos[a as usize] == self.repos[b as usize] {
                n_within += 1;
                if !self.dedupe_within_repo {
                    continue;
                }
            } else {
                n_cross += 1;
            }
            edges.push((a, b, j));
            forest.union(a, b);
        }

        let mut components: HashMap<u32, Vec<u32>> = HashMap::new();
        for unit in 0..n as u32 {
            let root = forest.find(unit);
            components.entry(root).or_default().push(unit);
        }
        let mut min_edge: HashMap<u32, f64> = HashMap::new();
        for &(a, _, j) in &edges {
            let root = forest.find(a);
            let slot = min_edge.entry(root).or_insert(j);
            if j < *slot {
                *slot = j;
            }
        }
        let mut clusters: Vec<(Vec<u32>, f64)> = components
            .into_iter()
            .filter(|(_, members)| members.len() > 1)
            .map(|(root, mut members)| {
                members.sort_by(|x, y| self.keys[*x as usize].cmp(self.keys[*y as usize]));
                (members, min_edge.get(&root).copied().unwrap_or(0.0))
            })
            .collect();
        clusters.sort_by(|(x, _), (y, _)| self.keys[x[0] as usize].cmp(self.keys[y[0] as usize]));
        let clusters = clusters
            .into_iter()
            .map(|(members, min_edge_jaccard)| {
                if self.has_gold_conflict(&members) {
                    return Cluster {
                        kept: None,
                        dropped: members,
                        min_edge_jaccard,
                    };
                }
                let kept = if self.keep_rule == KEEP_SPLIT_PRIORITY {
                    *members
                        .iter()
                        .min_by_key(|u| {
                            (Reverse(self.ranks[**u as usize]), self.keys[**u as usize])
                        })
                        .expect("a cluster has members")
                } else {
                    members[0]
                };
                Cluster {
                    kept: Some(kept),
                    dropped: members.into_iter().filter(|u| *u != kept).collect(),
                    min_edge_jaccard,
                }
            })
            .collect();
        Ok(Outcome {
            truncated,
            n_candidate_pairs: pairs.len() as u64,
            n_cross_repo_pairs: n_cross,
            n_within_repo_pairs: n_within,
            clusters,
        })
    }

    /// True iff any shared `(family_id, slot_name)` task digest across `members` maps to more
    /// than one distinct gold digest.
    fn has_gold_conflict(&self, members: &[u32]) -> bool {
        let mut seen: HashMap<[u8; 32], [u8; 32]> = HashMap::new();
        for &unit in members {
            for entry in &self.labels[unit as usize] {
                if let Some(&prev) = seen.get(&entry.task) {
                    if prev != entry.gold {
                        return true;
                    }
                } else {
                    seen.insert(entry.task, entry.gold);
                }
            }
        }
        false
    }
}

/// The reply's bytes (`QDPDDOK2`).
pub fn encode_output(outcome: &Outcome) -> Vec<u8> {
    let mut out = OUTPUT_MAGIC.to_vec();
    out.push(u8::from(outcome.truncated));
    for v in [
        outcome.n_candidate_pairs,
        outcome.n_cross_repo_pairs,
        outcome.n_within_repo_pairs,
        outcome.clusters.len() as u64,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for c in &outcome.clusters {
        match c.kept {
            Some(kept) => {
                out.push(1);
                out.extend_from_slice(&kept.to_le_bytes());
            }
            None => {
                out.push(0);
            }
        }
        out.extend_from_slice(&(c.dropped.len() as u32).to_le_bytes());
        for d in &c.dropped {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&c.min_edge_jaccard.to_bits().to_le_bytes());
    }
    out
}

/// `qd-prep dedupe`: request bytes in, reply bytes and a summary line out.
pub fn run_dedupe(buf: &[u8], threads: usize) -> Result<(Vec<u8>, String), String> {
    let request = parse(buf)?;
    let outcome = request.run(threads)?;
    let dropped: usize = outcome.clusters.iter().map(|c| c.dropped.len()).sum();
    let conflicting: usize = outcome.clusters.iter().filter(|c| c.kept.is_none()).count();
    let within_merged = if request.dedupe_within_repo {
        outcome.n_within_repo_pairs
    } else {
        0
    };
    Ok((
        encode_output(&outcome),
        format!(
            "qd-prep dedupe: {} units, {} candidate pairs{}, {} cross-repo and {} within-repo \
             confirmed ({within_merged} within-repo merged), {} clusters ({conflicting} \
             conflicting-gold) dropping {dropped} units ({} keep) on {threads} thread(s)",
            request.keys.len(),
            outcome.n_candidate_pairs,
            if outcome.truncated {
                " (truncated)"
            } else {
                ""
            },
            outcome.n_cross_repo_pairs,
            outcome.n_within_repo_pairs,
            outcome.clusters.len(),
            if request.keep_rule == KEEP_SPLIT_PRIORITY {
                "split_priority"
            } else {
                "lexical"
            },
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_v2_request(
        keys: &[&str],
        repos: &[&str],
        ranks: &[u8],
        labels: &[Vec<LabelDigest>],
        shingles: &[&[&str]],
        keep_rule: u32,
    ) -> Vec<u8> {
        let n = keys.len();
        let num_perm = 16usize;
        let mut out = INPUT_MAGIC.to_vec();
        out.extend_from_slice(&0.8f64.to_bits().to_le_bytes());
        for v in [4u32, 4u32, 0u32, keep_rule] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&1_000u64.to_le_bytes());
        out.extend_from_slice(&(n as u64).to_le_bytes());
        for strings in [keys, repos] {
            for s in strings {
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            }
            for s in strings {
                out.extend_from_slice(s.as_bytes());
            }
        }
        out.extend_from_slice(ranks);
        for unit_labels in labels {
            out.extend_from_slice(&(unit_labels.len() as u32).to_le_bytes());
        }
        for unit_labels in labels {
            for entry in unit_labels {
                out.extend_from_slice(&entry.task);
                out.extend_from_slice(&entry.gold);
            }
        }
        out.extend_from_slice(b"QDPMHIN1");
        out.extend_from_slice(&(num_perm as u32).to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        for i in 0..num_perm {
            out.extend_from_slice(&((i as u64) * 2 + 1).to_le_bytes());
        }
        for i in 0..num_perm {
            out.extend_from_slice(&(i as u64).to_le_bytes());
        }
        out.extend_from_slice(&(n as u64).to_le_bytes());
        for doc in shingles {
            out.extend_from_slice(&(doc.len() as u32).to_le_bytes());
            for s in *doc {
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            }
            for s in *doc {
                out.extend_from_slice(s.as_bytes());
            }
        }
        out
    }

    #[test]
    fn conflicting_label_digests_drop_entire_connected_component_with_no_survivor() {
        let task_a = [0x11u8; 32];
        let gold_feat = [0xAAu8; 32];
        let gold_fix = [0xBBu8; 32];
        let shared = &[
            "shingle_one",
            "shingle_two",
            "shingle_three",
            "shingle_four",
        ][..];
        let req = build_v2_request(
            &["org/a::f.py|1", "org/b::f.py|1"],
            &["org/a", "org/b"],
            &[0, 1],
            &[
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_feat,
                }],
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_fix,
                }],
            ],
            &[shared, shared],
            KEEP_SPLIT_PRIORITY,
        );
        let parsed = parse(&req).expect("v2 request parses");
        let outcome = parsed.run(1).expect("dedupe runs");
        assert_eq!(outcome.clusters.len(), 1);
        assert_eq!(outcome.clusters[0].kept, None);
        assert_eq!(outcome.clusters[0].dropped, vec![0, 1]);

        let encoded = encode_output(&outcome);
        assert_eq!(&encoded[..8], OUTPUT_MAGIC);
        // Header is 8 + 1 + 4*8 = 41 bytes; first cluster byte is has_kept == 0.
        assert_eq!(encoded[41], 0);
    }

    #[test]
    fn agreeing_and_disjoint_task_digests_keep_deterministic_winner() {
        let task_a = [0x11u8; 32];
        let task_b = [0x22u8; 32];
        let gold_yes = [0xAAu8; 32];
        let gold_other = [0xCCu8; 32];
        let shared = &[
            "shingle_one",
            "shingle_two",
            "shingle_three",
            "shingle_four",
        ][..];
        // Unit 0 (train) carries task_a=yes, unit 1 (val) carries task_a=yes and task_b=other.
        // Shared task_a agrees and task_b is disjoint, so val (unit 1) survives.
        let req = build_v2_request(
            &["org/a::f.py|1", "org/b::f.py|1"],
            &["org/a", "org/b"],
            &[0, 1],
            &[
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_yes,
                }],
                vec![
                    LabelDigest {
                        task: task_a,
                        gold: gold_yes,
                    },
                    LabelDigest {
                        task: task_b,
                        gold: gold_other,
                    },
                ],
            ],
            &[shared, shared],
            KEEP_SPLIT_PRIORITY,
        );
        let outcome = parse(&req).unwrap().run(1).unwrap();
        assert_eq!(outcome.clusters.len(), 1);
        assert_eq!(outcome.clusters[0].kept, Some(1));
        assert_eq!(outcome.clusters[0].dropped, vec![0]);

        let encoded = encode_output(&outcome);
        assert_eq!(&encoded[..8], OUTPUT_MAGIC);
        assert_eq!(encoded[41], 1);
        assert_eq!(u32::from_le_bytes(encoded[42..46].try_into().unwrap()), 1);
    }

    fn build_v3_request(
        keys: &[&str],
        repos: &[&str],
        ranks: &[u8],
        labels: &[Vec<LabelDigest>],
        shingles: &[&[&str]],
        keep_rule: u32,
        dedupe_within_repo: bool,
    ) -> Vec<u8> {
        let mut buf = build_v2_request(keys, repos, ranks, labels, shingles, keep_rule);
        buf[..8].copy_from_slice(INPUT_MAGIC_V3);
        buf.insert(32, u8::from(dedupe_within_repo));
        buf
    }

    #[test]
    fn same_repo_minhash_pairs_merge_and_drop_conflicts_when_within_repo_enabled() {
        let task_a = [0x11u8; 32];
        let gold_feat = [0xAAu8; 32];
        let gold_fix = [0xBBu8; 32];
        let shared = &[
            "shingle_one",
            "shingle_two",
            "shingle_three",
            "shingle_four",
        ][..];

        // Agreeing labels in the same repo merge deterministically when dedupe_within_repo=true.
        let agreeing_req = build_v3_request(
            &["org/same::pr1.diff|1", "org/same::pr2.diff|1"],
            &["org/same", "org/same"],
            &[0, 1],
            &[
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_feat,
                }],
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_feat,
                }],
            ],
            &[shared, shared],
            KEEP_SPLIT_PRIORITY,
            true,
        );
        let agreeing = parse(&agreeing_req).unwrap().run(1).unwrap();
        assert_eq!(agreeing.n_within_repo_pairs, 1);
        assert_eq!(agreeing.n_cross_repo_pairs, 0);
        assert_eq!(agreeing.clusters.len(), 1);
        assert_eq!(agreeing.clusters[0].kept, Some(1));
        assert_eq!(agreeing.clusters[0].dropped, vec![0]);

        // Conflicting labels in the same repo drop both units when dedupe_within_repo=true.
        let conflict_req = build_v3_request(
            &["org/same::pr1.diff|1", "org/same::pr2.diff|1"],
            &["org/same", "org/same"],
            &[0, 1],
            &[
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_feat,
                }],
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_fix,
                }],
            ],
            &[shared, shared],
            KEEP_SPLIT_PRIORITY,
            true,
        );
        let conflict = parse(&conflict_req).unwrap().run(1).unwrap();
        assert_eq!(conflict.n_within_repo_pairs, 1);
        assert_eq!(conflict.n_cross_repo_pairs, 0);
        assert_eq!(conflict.clusters.len(), 1);
        assert_eq!(conflict.clusters[0].kept, None);
        assert_eq!(conflict.clusters[0].dropped, vec![0, 1]);

        let (_, summary) = run_dedupe(&conflict_req, 1).unwrap();
        assert!(
            summary.contains("1 within-repo merged") && summary.contains("1 conflicting-gold"),
            "{summary}"
        );

        // When dedupe_within_repo=false (legacy v5), same-repo pairs are counted but not merged.
        let legacy_req = build_v3_request(
            &["org/same::pr1.diff|1", "org/same::pr2.diff|1"],
            &["org/same", "org/same"],
            &[0, 1],
            &[
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_feat,
                }],
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_fix,
                }],
            ],
            &[shared, shared],
            KEEP_LEXICAL,
            false,
        );
        let legacy = parse(&legacy_req).unwrap().run(1).unwrap();
        assert_eq!(legacy.n_within_repo_pairs, 1);
        assert_eq!(legacy.n_cross_repo_pairs, 0);
        assert!(legacy.clusters.is_empty());
    }

    #[test]
    fn legacy_qdpddin1_requests_are_rejected_with_protocol_version_error() {
        let mut buf = LEGACY_INPUT_MAGIC_V1.to_vec();
        buf.extend_from_slice(&[0u8; 64]);
        let err = parse(&buf).unwrap_err();
        assert!(
            err.contains("QDPDDIN1")
                && err.contains("QDPDDIN2")
                && err.contains("QDPDDIN3")
                && err.contains("protocol version"),
            "{err}"
        );
    }
}
