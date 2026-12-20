//! `qd_data.dedupe.dedupe`'s canonical Rust deduplication engine: sign, band, confirm, cluster,
//! exact-content check, and quarantine gold-label conflicts.
//!
//! Takes every searched content unit (rows grouped by `identity_key` and the digest of their
//! text), signs its shingle set, bands the signatures (`qd_data.minhash.candidate_pairs`, with
//! v6's agreement prefilter when one is set), confirms each candidate with an exact Jaccard over
//! the two shingle sets, and unions every confirmed cross-repo pair — plus every confirmed
//! within-repo pair when `dedupe_within_repo` is enabled (the v6 default). In each connected
//! component one unit survives unless any shared `(family_id, slot_name)` task digest maps to
//! disagreeing gold digests, in which case the entire component is dropped:
//!
//! - rule 0, `lexical` (v5): the bytewise-smallest unit key;
//! - rule 1, `split_priority` (v6, GAP-QD-DATA-DEDUPE-KEEP-RULE-LEXICAL-SPLIT-BLIND-2026-10-03):
//!   the unit of the most protected split (held-out 2, val 1, train 0), then the smallest key.
//!
//! Request formats, little-endian throughout:
//!
//! - `QDPDDIN2` (legacy MinHash-only, implies `dedupe_within_repo = false`) -> reply `QDPDDOK2`
//! - `QDPDDIN3` (MinHash-only with explicit `dedupe_within_repo: u8`) -> reply `QDPDDOK2`
//! - `QDPDDIN4` (canonical MinHash + full multi-unit exact-content dedupe) -> reply `QDPDDOK4`
//!
//! ```text
//! QDPDDIN2 / QDPDDIN3:
//! magic 8 | threshold f64 | bands u32 | rows u32 | min_agreement_permille u32 | keep_rule u32
//!         | [dedupe_within_repo u8 (QDPDDIN3 only; 0=false, 1=true)]
//!         | max_pairs u64 | n_units u64
//!         | n_units x u32 key lengths | the keys' bytes, concatenated
//!         | n_units x u32 repo lengths | the repos' bytes, concatenated
//!         | n_units x u8 split ranks
//!         | n_units x u32 label_entry_counts
//!         | per unit: label_entry_count x (task_digest [u8; 32] | gold_digest [u8; 32])
//!         | a complete QDPMHIN1 request (see `crate::wire`) whose document i is unit i
//!
//! QDPDDIN4:
//! magic 8 | threshold f64 | bands u32 | rows u32 | min_agreement_permille u32 | keep_rule u32
//!         | dedupe_within_repo u8 (0=false, 1=true)
//!         | max_pairs u64 | n_searched u64 | n_exact u64   (n_total = n_searched + n_exact)
//!         | n_total x u32 key lengths | the keys' bytes, concatenated
//!         | n_total x u32 repo lengths | the repos' bytes, concatenated
//!         | n_total x u8 split ranks
//!         | n_total x [u8; 16] text_digests (16-byte blake2b digest per unit)
//!         | n_total x u32 label_entry_counts
//!         | per unit: label_entry_count x (task_digest [u8; 32] | gold_digest [u8; 32])
//!         | a complete QDPMHIN1 request whose document i is searched unit i (0..n_searched)
//! ```
//!
//! Reply (`QDPDDOK2` for v2/v3; `QDPDDOK4` for v4):
//!
//! ```text
//! magic 8 | truncated u8 | n_candidate_pairs u64 | n_cross_repo_pairs u64
//!         | n_within_repo_pairs u64 | n_clusters u64
//!         | per cluster: has_kept u8 | [if has_kept == 1: kept u32]
//!                        | n_dropped u32 | n_dropped x u32 | min_edge_jaccard f64
//! [QDPDDOK4 only:]
//!         | n_exact_clusters u64
//!         | per exact cluster:
//!               digest [u8; 16]
//!             | has_kept u8 | [if has_kept == 1: kept u32]
//!             | has_minhash_owner u8 | [if has_minhash_owner == 1: minhash_owner u32]
//!             | n_dropped u32 | n_dropped x u32
//!             | n_involved u32 | n_involved x u32
//! ```
//!
//! Clusters come in deterministic order (by smallest unit key for MinHash; by digest hex for
//! exact-content), each dropped list in key order. When any two label entries across the units of
//! a connected component or an exact-digest group (including ALL searched units sharing that
//! digest) share a `task_digest` (`(family_id, slot_name)`) with disagreeing `gold_digest`s, the
//! entire group is dropped (`kept = None`, all members in `dropped`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use serde_json::json;

use crate::lsh;
use crate::wire::{self, Cursor};

pub const INPUT_MAGIC: &[u8; 8] = b"QDPDDIN2";
pub const INPUT_MAGIC_V3: &[u8; 8] = b"QDPDDIN3";
pub const INPUT_MAGIC_V4: &[u8; 8] = b"QDPDDIN4";
pub const LEGACY_INPUT_MAGIC_V1: &[u8; 8] = b"QDPDDIN1";
pub const OUTPUT_MAGIC: &[u8; 8] = b"QDPDDOK2";
pub const OUTPUT_MAGIC_V4: &[u8; 8] = b"QDPDDOK4";
pub const QUARANTINE_SCHEMA: &str = "qd-conflict-quarantine/v1";
/// Directory segments that identify training or evaluation split trees; quarantine files must
/// never be placed inside any directory carrying one of these segments.
pub const FORBIDDEN_QUARANTINE_SEGMENTS: [&str; 7] = [
    "train", "val", "heldout", "held_out", "held-out", "eval", "splits",
];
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

/// Validate that a quarantine file path lies strictly outside every forbidden directory root
/// (such as a training output directory) and outside any training/evaluation split directory.
pub fn validate_quarantine_path(path: &Path, forbidden_roots: &[&Path]) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("quarantine path must not be empty".into());
    }
    if let Some(parent) = path.parent() {
        for comp in parent.components() {
            if let std::path::Component::Normal(seg) = comp {
                let lower = seg.to_string_lossy().to_ascii_lowercase();
                if FORBIDDEN_QUARANTINE_SEGMENTS.contains(&lower.as_str()) {
                    return Err(format!(
                        "quarantine path {} lies inside forbidden training/eval split directory \
                         segment {:?}",
                        path.display(),
                        seg.to_string_lossy(),
                    ));
                }
            }
        }
    }
    for &root in forbidden_roots {
        if !root.as_os_str().is_empty() && path.starts_with(root) {
            return Err(format!(
                "quarantine path {} must lie strictly outside output directory {}",
                path.display(),
                root.display(),
            ));
        }
    }
    Ok(())
}

/// One canonical `(family_id, slot_name) -> GoldAnswer` digest pair carried by a content unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelDigest {
    pub task: [u8; 32],
    pub gold: [u8; 32],
}

/// A parsed request.
#[derive(Debug)]
pub struct Request<'b> {
    pub version: u8,
    pub threshold: f64,
    pub bands: usize,
    pub rows: usize,
    pub min_agreement_permille: u32,
    pub keep_rule: u32,
    pub dedupe_within_repo: bool,
    pub max_pairs: u64,
    pub n_searched: usize,
    pub keys: Vec<&'b [u8]>,
    pub repos: Vec<&'b [u8]>,
    pub ranks: Vec<u8>,
    pub text_digests: Vec<[u8; 16]>,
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

/// One exact-content cluster over all `EXACT_CONTENT` and searched units sharing a text digest.
#[derive(Debug, PartialEq, Eq)]
pub struct ExactCluster {
    pub digest: [u8; 16],
    /// Surviving exact-content unit index, or `None` when a searched unit owns the text or when
    /// conflicting gold labels dropped every unit in the group.
    pub kept: Option<u32>,
    /// Owning searched unit index when non-conflicting and at least one searched unit shares the
    /// digest; `None` otherwise (including on gold-label conflict).
    pub minhash_owner: Option<u32>,
    pub dropped: Vec<u32>,
    /// All unit indices (both exact-content and searched) sharing `digest`, sorted by unit key.
    pub involved: Vec<u32>,
}

/// What the deduplication engine decided.
#[derive(Debug, PartialEq)]
pub struct Outcome {
    pub truncated: bool,
    pub n_candidate_pairs: u64,
    pub n_cross_repo_pairs: u64,
    pub n_within_repo_pairs: u64,
    pub clusters: Vec<Cluster>,
    pub exact_clusters: Vec<ExactCluster>,
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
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

/// `n` 16-byte text digests.
fn text_digests(c: &mut Cursor<'_>, buf: &[u8], n: usize) -> Result<Vec<[u8; 16]>, String> {
    let byte_len = n
        .checked_mul(16)
        .ok_or("text digest byte length overflows")?;
    let slice = &buf[c.take(byte_len, "text digests")?];
    let mut out = Vec::with_capacity(n);
    for chunk in slice.as_chunks::<16>().0 {
        out.push(*chunk);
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
            "unsupported dedupe protocol version {:?}; expected {:?}, {:?}, or {:?} (per-unit \
             label digests required for gold-label conflict checks)",
            String::from_utf8_lossy(LEGACY_INPUT_MAGIC_V1),
            String::from_utf8_lossy(INPUT_MAGIC),
            String::from_utf8_lossy(INPUT_MAGIC_V3),
            String::from_utf8_lossy(INPUT_MAGIC_V4),
        ));
    }
    let version = if magic == INPUT_MAGIC {
        2u8
    } else if magic == INPUT_MAGIC_V3 {
        3u8
    } else if magic == INPUT_MAGIC_V4 {
        4u8
    } else {
        return Err(format!(
            "input does not start with {:?}, {:?}, or {:?}",
            String::from_utf8_lossy(INPUT_MAGIC),
            String::from_utf8_lossy(INPUT_MAGIC_V3),
            String::from_utf8_lossy(INPUT_MAGIC_V4),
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
    let dedupe_within_repo = if version >= 3 {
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
    let (n_searched, n_total) = if version >= 4 {
        let n_searched = c.u64("n_searched")?;
        let n_exact = c.u64("n_exact")?;
        let n_total = n_searched
            .checked_add(n_exact)
            .ok_or("n_searched + n_exact overflows")?;
        if n_total > wire::MAX_DOCS {
            return Err(format!("{n_total} units; the bound is {}", wire::MAX_DOCS));
        }
        (n_searched as usize, n_total as usize)
    } else {
        let n_units = c.u64("n_units")?;
        if n_units > wire::MAX_DOCS {
            return Err(format!("{n_units} units; the bound is {}", wire::MAX_DOCS));
        }
        (n_units as usize, n_units as usize)
    };
    let keys = byte_strings(&mut c, buf, n_total, ("key lengths", "key bytes"))?;
    let repos = byte_strings(&mut c, buf, n_total, ("repo lengths", "repo bytes"))?;
    let ranks = buf[c.take(n_total, "split ranks")?].to_vec();
    if let Some((i, r)) = ranks.iter().enumerate().find(|(_, r)| **r > MAX_SPLIT_RANK) {
        return Err(format!(
            "unit {i} has split rank {r}; the ranks are 0..={MAX_SPLIT_RANK}"
        ));
    }
    let digests = if version >= 4 {
        text_digests(&mut c, buf, n_total)?
    } else {
        Vec::new()
    };
    let labels = label_digests(&mut c, buf, n_total)?;
    let mut unique: HashSet<&[u8]> = HashSet::with_capacity(n_total);
    for &key in &keys {
        if !unique.insert(key) {
            return Err(format!(
                "unit key {:?} appears twice; a content unit is one key",
                String::from_utf8_lossy(key)
            ));
        }
    }
    let minhash = wire::parse(&buf[c.at..])?;
    if minhash.docs.len() != n_searched {
        return Err(format!(
            "{n_searched} searched units but the MinHash request holds {} shingle sets",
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
        version,
        threshold,
        bands: bands as usize,
        rows: rows as usize,
        min_agreement_permille,
        keep_rule,
        dedupe_within_repo,
        max_pairs,
        n_searched,
        keys,
        repos,
        ranks,
        text_digests: digests,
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
    /// Select the surviving unit index from `members` (assumed non-empty and sorted by key)
    /// according to `self.keep_rule`.
    fn pick_keeper(&self, members: &[u32]) -> u32 {
        if self.keep_rule == KEEP_SPLIT_PRIORITY {
            *members
                .iter()
                .min_by_key(|u| (Reverse(self.ranks[**u as usize]), self.keys[**u as usize]))
                .expect("a cluster has members")
        } else {
            *members
                .iter()
                .min_by_key(|u| self.keys[**u as usize])
                .expect("a cluster has members")
        }
    }

    /// Run MinHash clustering (over `0..n_searched`) and, for v4 requests, full multi-unit
    /// exact-content clustering (over `n_searched..n_total` cross-checked against ALL searched
    /// units sharing each text digest). The result does not depend on `threads`.
    pub fn run(&self, threads: usize) -> Result<Outcome, String> {
        let n = self.n_searched;
        let (truncated, n_candidate_pairs, n_cross, n_within, clusters) = if n > 0 {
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
                keys: self.keys[..n].to_vec(),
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
            clusters
                .sort_by(|(x, _), (y, _)| self.keys[x[0] as usize].cmp(self.keys[y[0] as usize]));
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
                    let kept = self.pick_keeper(&members);
                    Cluster {
                        kept: Some(kept),
                        dropped: members.into_iter().filter(|u| *u != kept).collect(),
                        min_edge_jaccard,
                    }
                })
                .collect();
            (truncated, pairs.len() as u64, n_cross, n_within, clusters)
        } else {
            (false, 0, 0, 0, Vec::new())
        };

        let exact_clusters = if self.version >= 4 && self.n_searched < self.keys.len() {
            self.run_exact_content()?
        } else {
            Vec::new()
        };

        Ok(Outcome {
            truncated,
            n_candidate_pairs,
            n_cross_repo_pairs: n_cross,
            n_within_repo_pairs: n_within,
            clusters,
            exact_clusters,
        })
    }

    /// Exact-content deduplication across all exact units (`n_searched..n_total`) cross-checked
    /// against ALL searched units (`0..n_searched`) sharing the same 16-byte text digest.
    fn run_exact_content(&self) -> Result<Vec<ExactCluster>, String> {
        let mut exact_by_digest: BTreeMap<[u8; 16], Vec<u32>> = BTreeMap::new();
        for (unit, &digest) in self
            .text_digests
            .iter()
            .enumerate()
            .skip(self.n_searched)
            .take(self.keys.len() - self.n_searched)
        {
            exact_by_digest.entry(digest).or_default().push(unit as u32);
        }
        let mut searched_by_digest: BTreeMap<[u8; 16], Vec<u32>> = BTreeMap::new();
        for (unit, &digest) in self.text_digests.iter().enumerate().take(self.n_searched) {
            searched_by_digest
                .entry(digest)
                .or_default()
                .push(unit as u32);
        }

        let mut clusters = Vec::new();
        for (digest, mut members) in exact_by_digest {
            members.sort_by(|x, y| self.keys[*x as usize].cmp(self.keys[*y as usize]));
            let mut searched_members = searched_by_digest.remove(&digest).unwrap_or_default();
            searched_members.sort_by(|x, y| self.keys[*x as usize].cmp(self.keys[*y as usize]));
            if searched_members.is_empty() && members.len() < 2 {
                continue;
            }
            let mut involved = Vec::with_capacity(members.len() + searched_members.len());
            involved.extend_from_slice(&members);
            involved.extend_from_slice(&searched_members);
            involved.sort_by(|x, y| self.keys[*x as usize].cmp(self.keys[*y as usize]));

            if self.has_gold_conflict(&involved) {
                clusters.push(ExactCluster {
                    digest,
                    kept: None,
                    minhash_owner: None,
                    dropped: involved.clone(),
                    involved,
                });
                continue;
            }

            if !searched_members.is_empty() {
                let owner = self.pick_keeper(&searched_members);
                if self.keep_rule == KEEP_SPLIT_PRIORITY
                    && let Some(&outranker) = members
                        .iter()
                        .find(|&&m| self.ranks[m as usize] > self.ranks[owner as usize])
                {
                    return Err(format!(
                        "exact-content unit {:?} (split rank {}) has the text of searched unit \
                         {:?} (split rank {}): the v6 keep rule would keep the scoped unit and \
                         drop a unit the MinHash path already decided, which this dedupe does not \
                         do; refused rather than dropping the more protected copy",
                        String::from_utf8_lossy(self.keys[outranker as usize]),
                        self.ranks[outranker as usize],
                        String::from_utf8_lossy(self.keys[owner as usize]),
                        self.ranks[owner as usize],
                    ));
                }
                clusters.push(ExactCluster {
                    digest,
                    kept: None,
                    minhash_owner: Some(owner),
                    dropped: members,
                    involved,
                });
            } else {
                let kept = self.pick_keeper(&members);
                let dropped = members.into_iter().filter(|&m| m != kept).collect();
                clusters.push(ExactCluster {
                    digest,
                    kept: Some(kept),
                    minhash_owner: None,
                    dropped,
                    involved,
                });
            }
        }
        Ok(clusters)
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

    /// Build structured JSONL quarantine records for every dropped gold-label conflict group
    /// (both MinHash and exact-content).
    pub fn quarantine_jsonl(&self, outcome: &Outcome) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let member_json = |u: u32| {
            let idx = u as usize;
            let labels: Vec<_> = self.labels[idx]
                .iter()
                .map(|l| {
                    json!({
                        "task_digest": hex_lower(&l.task),
                        "gold_digest": hex_lower(&l.gold),
                    })
                })
                .collect();
            json!({
                "unit_key": String::from_utf8_lossy(self.keys[idx]),
                "repo_key": String::from_utf8_lossy(self.repos[idx]),
                "split_rank": self.ranks[idx],
                "labels": labels,
            })
        };

        for c in &outcome.clusters {
            if c.kept.is_some() {
                continue;
            }
            let repos: BTreeSet<String> = c
                .dropped
                .iter()
                .map(|&u| String::from_utf8_lossy(self.repos[u as usize]).into_owned())
                .collect();
            let members: Vec<_> = c.dropped.iter().copied().map(member_json).collect();
            let line = json!({
                "schema": QUARANTINE_SCHEMA,
                "stage": "qd-prep.dedupe.minhash",
                "reason": "conflicting_gold_label",
                "min_edge_jaccard": c.min_edge_jaccard,
                "repo_keys": repos,
                "members": members,
            });
            serde_json::to_writer(&mut out, &line).map_err(|e| e.to_string())?;
            out.push(b'\n');
        }

        for c in &outcome.exact_clusters {
            if c.kept.is_some() || c.minhash_owner.is_some() {
                continue;
            }
            let repos: BTreeSet<String> = c
                .dropped
                .iter()
                .map(|&u| String::from_utf8_lossy(self.repos[u as usize]).into_owned())
                .collect();
            let members: Vec<_> = c.dropped.iter().copied().map(member_json).collect();
            let line = json!({
                "schema": QUARANTINE_SCHEMA,
                "stage": "qd-prep.dedupe.exact_content",
                "reason": "conflicting_gold_label",
                "text_digest": hex_lower(&c.digest),
                "repo_keys": repos,
                "members": members,
            });
            serde_json::to_writer(&mut out, &line).map_err(|e| e.to_string())?;
            out.push(b'\n');
        }
        Ok(out)
    }
}

/// The reply's bytes (`QDPDDOK2` for v2/v3 requests).
pub fn encode_output(outcome: &Outcome) -> Vec<u8> {
    encode_output_for_version(outcome, 2)
}

/// The reply's bytes (`QDPDDOK2` for v2/v3 requests, `QDPDDOK4` for v4 requests).
pub fn encode_output_for_version(outcome: &Outcome, version: u8) -> Vec<u8> {
    let mut out = if version >= 4 {
        OUTPUT_MAGIC_V4.to_vec()
    } else {
        OUTPUT_MAGIC.to_vec()
    };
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
    if version >= 4 {
        out.extend_from_slice(&(outcome.exact_clusters.len() as u64).to_le_bytes());
        for c in &outcome.exact_clusters {
            out.extend_from_slice(&c.digest);
            match c.kept {
                Some(kept) => {
                    out.push(1);
                    out.extend_from_slice(&kept.to_le_bytes());
                }
                None => out.push(0),
            }
            match c.minhash_owner {
                Some(owner) => {
                    out.push(1);
                    out.extend_from_slice(&owner.to_le_bytes());
                }
                None => out.push(0),
            }
            out.extend_from_slice(&(c.dropped.len() as u32).to_le_bytes());
            for d in &c.dropped {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(c.involved.len() as u32).to_le_bytes());
            for u in &c.involved {
                out.extend_from_slice(&u.to_le_bytes());
            }
        }
    }
    out
}

/// `qd-prep dedupe`: request bytes in, reply bytes and a summary line out.
pub fn run_dedupe(buf: &[u8], threads: usize) -> Result<(Vec<u8>, String), String> {
    run_dedupe_with_quarantine(buf, threads, None)
}

/// `qd-prep dedupe` with optional external conflict quarantine JSONL output.
pub fn run_dedupe_with_quarantine(
    buf: &[u8],
    threads: usize,
    quarantine_path: Option<&Path>,
) -> Result<(Vec<u8>, String), String> {
    if let Some(qpath) = quarantine_path {
        validate_quarantine_path(qpath, &[])?;
    }
    let request = parse(buf)?;
    let outcome = request.run(threads)?;
    if let Some(qpath) = quarantine_path {
        if let Some(parent) = qpath.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let qbytes = request.quarantine_jsonl(&outcome)?;
        crate::files::write_new_file(qpath, &qbytes)?;
    }
    let dropped: usize = outcome
        .clusters
        .iter()
        .map(|c| c.dropped.len())
        .sum::<usize>()
        + outcome
            .exact_clusters
            .iter()
            .map(|c| c.dropped.len())
            .sum::<usize>();
    let conflicting: usize = outcome.clusters.iter().filter(|c| c.kept.is_none()).count()
        + outcome
            .exact_clusters
            .iter()
            .filter(|c| c.kept.is_none() && c.minhash_owner.is_none())
            .count();
    Ok((
        encode_output_for_version(&outcome, request.version),
        format!(
            "qd-prep dedupe: {} units, {} candidate pairs{}, {} cross-repo and {} within-repo \
             confirmed, {} clusters + {} exact clusters ({conflicting} conflicting-gold) \
             dropping {dropped} units ({} keep, within_repo={}) on {threads} thread(s)",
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
            outcome.exact_clusters.len(),
            if request.keep_rule == KEEP_SPLIT_PRIORITY {
                "split_priority"
            } else {
                "lexical"
            },
            request.dedupe_within_repo,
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

    #[test]
    fn legacy_qdpddin1_requests_are_rejected_with_protocol_version_error() {
        let mut buf = LEGACY_INPUT_MAGIC_V1.to_vec();
        buf.extend_from_slice(&[0u8; 64]);
        let err = parse(&buf).unwrap_err();
        assert!(
            err.contains("QDPDDIN1")
                && err.contains("QDPDDIN2")
                && err.contains("protocol version"),
            "{err}"
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn build_v4_request(
        keys: &[&str],
        repos: &[&str],
        ranks: &[u8],
        digests: &[[u8; 16]],
        labels: &[Vec<LabelDigest>],
        n_searched: usize,
        shingles: &[&[&str]],
        keep_rule: u32,
        dedupe_within_repo: bool,
    ) -> Vec<u8> {
        let n_exact = keys.len() - n_searched;
        let num_perm = 16usize;
        let mut out = INPUT_MAGIC_V4.to_vec();
        out.extend_from_slice(&0.8f64.to_bits().to_le_bytes());
        for v in [4u32, 4u32, 0u32, keep_rule] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.push(u8::from(dedupe_within_repo));
        out.extend_from_slice(&1_000u64.to_le_bytes());
        out.extend_from_slice(&(n_searched as u64).to_le_bytes());
        out.extend_from_slice(&(n_exact as u64).to_le_bytes());
        for strings in [keys, repos] {
            for s in strings {
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            }
            for s in strings {
                out.extend_from_slice(s.as_bytes());
            }
        }
        out.extend_from_slice(ranks);
        for d in digests {
            out.extend_from_slice(d);
        }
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
        out.extend_from_slice(&(n_searched as u64).to_le_bytes());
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
    fn within_repo_minhash_dedupe_merges_and_detects_gold_conflicts_when_enabled() {
        let task_a = [0x11u8; 32];
        let gold_yes = [0xAAu8; 32];
        let gold_no = [0xBBu8; 32];
        let shared = &[
            "shingle_one",
            "shingle_two",
            "shingle_three",
            "shingle_four",
        ][..];
        let d = [0x42u8; 16];

        // Same repo, agreeing gold: merged when dedupe_within_repo=true, skipped when false.
        let req_on = build_v4_request(
            &["org/same::a.py|1", "org/same::b.py|1"],
            &["org/same", "org/same"],
            &[0, 0],
            &[d, d],
            &[
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_yes,
                }],
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_yes,
                }],
            ],
            2,
            &[shared, shared],
            KEEP_SPLIT_PRIORITY,
            true,
        );
        let out_on = parse(&req_on).unwrap().run(1).unwrap();
        assert_eq!(out_on.n_within_repo_pairs, 1);
        assert_eq!(out_on.n_cross_repo_pairs, 0);
        assert_eq!(out_on.clusters.len(), 1);
        assert_eq!(out_on.clusters[0].kept, Some(0));
        assert_eq!(out_on.clusters[0].dropped, vec![1]);

        let req_off = build_v4_request(
            &["org/same::a.py|1", "org/same::b.py|1"],
            &["org/same", "org/same"],
            &[0, 0],
            &[d, d],
            &[
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_yes,
                }],
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_yes,
                }],
            ],
            2,
            &[shared, shared],
            KEEP_SPLIT_PRIORITY,
            false,
        );
        let out_off = parse(&req_off).unwrap().run(1).unwrap();
        assert_eq!(out_off.n_within_repo_pairs, 1);
        assert!(out_off.clusters.is_empty());

        // Same repo, conflicting gold: drops both and populates quarantine when enabled.
        let req_conflict = build_v4_request(
            &["org/same::a.py|1", "org/same::b.py|1"],
            &["org/same", "org/same"],
            &[0, 0],
            &[d, d],
            &[
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_yes,
                }],
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_no,
                }],
            ],
            2,
            &[shared, shared],
            KEEP_SPLIT_PRIORITY,
            true,
        );
        let parsed = parse(&req_conflict).unwrap();
        let outcome = parsed.run(1).unwrap();
        assert_eq!(outcome.clusters.len(), 1);
        assert_eq!(outcome.clusters[0].kept, None);
        assert_eq!(outcome.clusters[0].dropped, vec![0, 1]);
        let q = parsed.quarantine_jsonl(&outcome).unwrap();
        let lines: Vec<serde_json::Value> = q
            .split(|b| *b == b'\n')
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_slice(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["stage"], "qd-prep.dedupe.minhash");
        assert_eq!(lines[0]["members"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn exact_content_conflict_checks_all_searched_units_sharing_digest() {
        let task_a = [0x11u8; 32];
        let gold_yes = [0xAAu8; 32];
        let gold_no = [0xBBu8; 32];
        let shared = &[
            "shingle_one",
            "shingle_two",
            "shingle_three",
            "shingle_four",
        ][..];
        let digest = [0x99u8; 16];

        // Unit 0 (searched, val, gold=yes) would be chosen as the single searched_owner.
        // Unit 1 (searched, train, gold=no) ALSO shares `digest`.
        // Unit 2 (exact-content, train, gold=yes) agrees with Unit 0, but conflicts with Unit 1!
        // Full multi-unit exact-digest checking must detect the conflict and drop ALL THREE.
        let req = build_v4_request(
            &[
                "org/a-val::f.py|1",
                "org/b-train::f.py|1",
                "org/c-exact::f.py|1",
            ],
            &["org/a-val", "org/b-train", "org/c-exact"],
            &[1, 0, 0],
            &[digest, digest, digest],
            &[
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_yes,
                }],
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_no,
                }],
                vec![LabelDigest {
                    task: task_a,
                    gold: gold_yes,
                }],
            ],
            2,
            &[shared, shared],
            KEEP_SPLIT_PRIORITY,
            false,
        );
        let parsed = parse(&req).unwrap();
        let outcome = parsed.run(1).unwrap();
        assert_eq!(outcome.exact_clusters.len(), 1);
        let ec = &outcome.exact_clusters[0];
        assert_eq!(ec.kept, None);
        assert_eq!(ec.minhash_owner, None);
        assert_eq!(ec.dropped, vec![0, 1, 2]);
        assert_eq!(ec.involved, vec![0, 1, 2]);

        let q = parsed.quarantine_jsonl(&outcome).unwrap();
        let lines: Vec<serde_json::Value> = q
            .split(|b| *b == b'\n')
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_slice(l).unwrap())
            .collect();
        assert!(
            lines
                .iter()
                .any(|l| l["stage"] == "qd-prep.dedupe.exact_content"
                    && l["members"].as_array().unwrap().len() == 3),
            "{lines:?}"
        );
    }

    #[test]
    fn quarantine_path_guard_refuses_split_and_output_directories() {
        let out_dir = Path::new("/tmp/pools/injections");
        assert!(validate_quarantine_path(Path::new("/tmp/train/q.jsonl"), &[]).is_err());
        assert!(validate_quarantine_path(Path::new("/tmp/data/val/q.jsonl"), &[]).is_err());
        assert!(validate_quarantine_path(Path::new("/tmp/data/heldout/q.jsonl"), &[]).is_err());
        assert!(validate_quarantine_path(Path::new("/tmp/data/eval/q.jsonl"), &[]).is_err());
        assert!(
            validate_quarantine_path(Path::new("/tmp/pools/injections/q.jsonl"), &[out_dir])
                .is_err()
        );
        assert!(
            validate_quarantine_path(
                Path::new("/tmp/pools/injections.conflicts.quarantine.jsonl"),
                &[out_dir]
            )
            .is_ok()
        );
    }
}
