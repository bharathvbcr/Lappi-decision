//! The frozen 2026-11-09 job split.
//!
//! The rules are read from `campaign/job-model-split-2026-11-09.json`. This module does not
//! rewrite that file and does not change the posting door's thresholds. A pool is admitted to
//! train only after [`PostingDoor::load`] succeeds. A missing, empty, or corrupt fingerprint
//! file is an error and admits no row. Reposts are closed with the door's near-duplicate rule
//! (either way), plus identical description sha256 and identical non-empty URL, so a pair
//! cannot straddle. A pool larger than [`MAX_PAIRWISE`] is refused rather than sampled.
//!
//! **The closure is exact, not banded.** [`posting_door::either_way_hit`] is true for some pairs
//! that share a single MinHash slot (a short posting inside a long one), so LSH banding would
//! miss edges the frozen rule draws. Every pair is checked, on up to [`MAX_THREADS`] threads;
//! the identical-sha and identical-URL edges are grouped by value, which draws the same edges as
//! comparing every pair. The result does not depend on the thread count, and on a pool the
//! earlier single-thread implementation accepted (at most 1,024) it is that implementation's
//! result exactly (both are tested).
//!
//! **Short and unsignable texts** (J1 amendment `amendment_2026_11_11_j2_admission`,
//! `split_and_closure`). A text under 8 words has no MinHash edge; its sha and URL edges stand
//! and it keeps its cluster's split (the door refuses it from train). A text the door cannot
//! sign at all (over its byte bound, or a code point its tables do not assign) is placed in
//! [`SPLIT_UNSIGNABLE`]: it still joins clusters through its sha and URL and still pushes its
//! cluster toward held-out, but it is in no split itself, because its near-duplicates cannot be
//! found.
//!
//! **What the closure did is reported** ([`ClosureReport`]): edges by cause, the component-size
//! histogram, split counts before and after closure, and the short and unsignable counts. Two
//! label-free stop conditions are computed from it ([`ClosureReport::stops`]): closure moving
//! more than 10% of initially-train postings out of train, and unsignable postings over 0.5% of
//! any held-out split. A run with a stop exports nothing.
//!
//! **The version door** ([`version_door`]). The freeze clusters on each key's first description,
//! so a later description version of a key was never compared. A train key is exported only if
//! every version of it passes the posting door and none is a sha match or a near-duplicate of any
//! version of a key outside train; a val key only if none of its versions so matches a version of
//! a held-out key. It excludes, it never reassigns, and it never drops a held-out key.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde_json::{Value, json};

use crate::job_dedupe::{self, BOILERPLATE_T, Grams, PRIMARY_T};
use crate::posting_door::{self, Hit, NUM_PERM, OwnedSigner, PostingDoor};
use crate::sha256::sha256_hex;

/// Near-duplicate closure and version-door rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DedupeMode {
    /// Boilerplate-aware exact 8-gram rule (`V2_T5`): 128-slot MinHash is used as a candidate
    /// filter, then each candidate pair is verified with exact 8-gram Jaccard >= 0.8 (all
    /// 8-grams) or boilerplate-free exact 8-gram containment >= 0.5 at T = 5 distinct employers.
    #[default]
    ExactBoilerplateAware,
    /// Legacy J2 frozen rule (`V0`): 128-slot MinHash estimated Jaccard >= 0.8 or estimated
    /// containment >= 0.5 either way. Preserved for reproducing the frozen 2026-11-09 J2 split
    /// byte for byte.
    LegacyV0,
}

impl DedupeMode {
    pub fn name(self) -> &'static str {
        match self {
            DedupeMode::ExactBoilerplateAware => "v2_t5",
            DedupeMode::LegacyV0 => "v0",
        }
    }
}

/// Exact pairwise closure above this many postings is refused, never sampled. At the bound the
/// closure checks about 8.6e9 pairs of 128-value signatures; the 2026-11-09 snapshot has 61,180.
pub const MAX_PAIRWISE: usize = 1 << 17;

/// Threads the closure, the signer and the version door use, at most.
pub const MAX_THREADS: usize = 8;

/// The placement of a posting whose text the door cannot sign. It is in no split.
pub const SPLIT_UNSIGNABLE: &str = "excluded_unsignable";

/// The held-out splits, which the 0.5% unsignable stop is measured against.
pub const HELD_OUT_SPLITS: [&str; 3] = ["test_time", "test_employer", "heldout_owner"];

/// How the 10% closure stop's message begins; an owner's proceed ruling can accept only these.
pub const CLOSURE_STOP_PREFIX: &str = "closure moved ";

/// One posting the split can see. `first_seen` is `YYYY-MM-DD`.
#[derive(Clone, Debug)]
pub struct JobPosting {
    pub key: String,
    pub company: String,
    pub first_seen: String,
    pub text: String,
    pub url: String,
    pub description_sha256: String,
}

/// Where one posting landed: its split by the frozen rules alone, and after repost closure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub key: String,
    pub initial: String,
    pub split: String,
}

/// Salt and cutoff read from the freeze file.
#[derive(Clone, Debug)]
pub struct Freeze {
    pub salt: String,
    pub time_cutoff: String,
}

/// `int(sha256(salt + "|" + normalize_employer(employer)).hexdigest(), 16) mod 10`, walked digit
/// by digit.
pub fn employer_bucket(salt: &str, employer: &str) -> u8 {
    let hex = sha256_hex(format!("{salt}|{}", job_dedupe::normalize_employer(employer)).as_bytes());
    let mut n: u32 = 0;
    for c in hex.chars() {
        let d = c.to_digit(16).expect("sha256 hex");
        n = (n * 16 + d) % 10;
    }
    n as u8
}

pub fn load_freeze(path: &Path) -> Result<Freeze, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if !matches!(
        v["format"].as_str(),
        Some("lappi-job-split-freeze.v1" | "lappi-job-split-freeze.v2")
    ) {
        return Err(format!("{} is not the frozen job split", path.display()));
    }
    let salt = v["splits"]["salt"]
        .as_str()
        .ok_or("the freeze has no splits.salt")?
        .to_owned();
    let rules = v["splits"]["rules_in_precedence_order"]
        .as_array()
        .ok_or("the freeze has no rules")?;
    let mut cutoff = None;
    for rule in rules {
        if rule["split"].as_str() == Some("test_time") {
            let text = rule["rule"].as_str().unwrap_or("");
            cutoff = first_date(text);
        }
    }
    let time_cutoff = cutoff.ok_or("the test_time rule has no date")?;
    Ok(Freeze { salt, time_cutoff })
}

fn first_date(text: &str) -> Option<String> {
    let b = text.as_bytes();
    if b.len() < 10 {
        return None;
    }
    for i in 0..=b.len() - 10 {
        let s = &text[i..i + 10];
        let ok = s.as_bytes()[4] == b'-'
            && s.as_bytes()[7] == b'-'
            && s.bytes()
                .enumerate()
                .all(|(j, c)| j == 4 || j == 7 || c.is_ascii_digit());
        if ok {
            return Some(s.to_owned());
        }
    }
    None
}

pub(crate) fn rank(split: &str) -> u8 {
    match split {
        "heldout_owner" => 4,
        "test_employer" => 3,
        "test_time" => 2,
        "val" => 1,
        _ => 0,
    }
}

/// Employer bucket coverage configuration for `test_employer`.
///
/// The frozen 2026-11-09 split assigns only bucket `0` (1 of 10 employer buckets = 10%) to
/// `test_employer`, leaving `val` on bucket `1` and `train` on buckets `2..10`. Expanding
/// `test_employer_buckets` (e.g., to `2` => buckets `0..2`, with `val` shifted to bucket `2`
/// and `train` on `3..10`) increases `test_employer` cluster coverage for decidability without
/// altering `heldout_owner` or `test_time` precedence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitCoverageConfig {
    /// Number of employer buckets in `1..=5` assigned to `test_employer` (`0..test_employer_buckets`).
    pub test_employer_buckets: u8,
}

impl SplitCoverageConfig {
    /// Frozen 2026-11-09 split: bucket 0 -> `test_employer`, bucket 1 -> `val`.
    pub const FROZEN: Self = Self {
        test_employer_buckets: 1,
    };
    /// Expanded coverage split: buckets 0..2 -> `test_employer` (20% of employers), bucket 2 -> `val`.
    pub const EXPANDED: Self = Self {
        test_employer_buckets: 2,
    };

    pub fn validate(self) -> Result<(), String> {
        if !(1..=5).contains(&self.test_employer_buckets) {
            return Err(format!(
                "test_employer_buckets must be in 1..=5, got {}",
                self.test_employer_buckets
            ));
        }
        Ok(())
    }
}

impl Default for SplitCoverageConfig {
    fn default() -> Self {
        Self::FROZEN
    }
}

#[cfg(test)]
fn initial(
    posting: &JobPosting,
    freeze: &Freeze,
    owners: &HashSet<String>,
    bucket: u8,
) -> &'static str {
    initial_with_coverage(posting, freeze, owners, bucket, SplitCoverageConfig::FROZEN)
}

fn initial_with_coverage(
    posting: &JobPosting,
    freeze: &Freeze,
    owners: &HashSet<String>,
    bucket: u8,
    coverage: SplitCoverageConfig,
) -> &'static str {
    if owners.contains(&posting.key) {
        "heldout_owner"
    } else if bucket < coverage.test_employer_buckets {
        "test_employer"
    } else if posting.first_seen.as_str() >= freeze.time_cutoff.as_str() {
        "test_time"
    } else if bucket == coverage.test_employer_buckets {
        "val"
    } else {
        "train"
    }
}

pub(crate) fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

pub(crate) fn union(parent: &mut [usize], a: usize, b: usize) {
    let (a, b) = (find(parent, a), find(parent, b));
    if a != b {
        parent[b] = a;
    }
}

/// Why the door's signer refused a text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SignFailure {
    OverByteBound,
    UnassignedCodePoint,
}

impl SignFailure {
    fn name(self) -> &'static str {
        match self {
            SignFailure::OverByteBound => "over_byte_bound",
            SignFailure::UnassignedCodePoint => "unassigned_code_point",
        }
    }
}

/// Every text's signature: its distinct 8-gram count (0 = fewer than 8 words) and 128 MinHash
/// values, optional sorted distinct 8-grams, or why it could not be signed.
struct Signed {
    counts: Vec<u64>,
    values: Vec<u64>,
    raw_grams: Vec<Vec<u64>>,
    failed: Vec<Option<SignFailure>>,
}

impl Signed {
    fn sig(&self, i: usize) -> &[u64] {
        &self.values[i * NUM_PERM..(i + 1) * NUM_PERM]
    }
}

fn thread_count(n: usize) -> usize {
    let available = std::thread::available_parallelism().map_or(1, |p| p.get());
    available.clamp(1, MAX_THREADS).min(n.max(1))
}

/// Signs every text on `threads` threads. When `need_grams` is true, also retains each signable
/// text's sorted distinct 8-grams for exact boilerplate-aware verification. An error from the
/// door's signer marks that text unsignable; it does not stop the others.
fn sign_all(signer: &OwnedSigner, texts: &[&str], threads: usize, need_grams: bool) -> Signed {
    let n = texts.len();
    let mut counts = vec![0u64; n];
    let mut values = vec![0u64; n * NUM_PERM];
    let mut raw_grams = if need_grams {
        vec![Vec::new(); n]
    } else {
        Vec::new()
    };
    let mut failed = vec![None; n];
    let chunk = n.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        if need_grams {
            let parts = texts
                .chunks(chunk)
                .zip(counts.chunks_mut(chunk))
                .zip(values.chunks_mut(chunk * NUM_PERM))
                .zip(raw_grams.chunks_mut(chunk))
                .zip(failed.chunks_mut(chunk));
            for ((((rows, counts), values), grams_out), bad) in parts {
                scope.spawn(move || {
                    for (i, text) in rows.iter().enumerate() {
                        match signer.sign_with_grams(text) {
                            Ok(Some(s)) => {
                                counts[i] = s.grams.len() as u64;
                                values[i * NUM_PERM..(i + 1) * NUM_PERM]
                                    .copy_from_slice(&s.signature);
                                grams_out[i] = s.grams;
                            }
                            Ok(None) => {}
                            Err(_) => {
                                bad[i] = Some(if text.len() > posting_door::MAX_POSTING_BYTES {
                                    SignFailure::OverByteBound
                                } else {
                                    SignFailure::UnassignedCodePoint
                                });
                            }
                        }
                    }
                });
            }
        } else {
            let parts = texts
                .chunks(chunk)
                .zip(counts.chunks_mut(chunk))
                .zip(values.chunks_mut(chunk * NUM_PERM))
                .zip(failed.chunks_mut(chunk));
            for (((rows, counts), values), bad) in parts {
                scope.spawn(move || {
                    for (i, text) in rows.iter().enumerate() {
                        match signer.sign(text) {
                            Ok(Some((m, sig))) => {
                                counts[i] = m;
                                values[i * NUM_PERM..(i + 1) * NUM_PERM].copy_from_slice(&sig);
                            }
                            Ok(None) => {}
                            Err(_) => {
                                bad[i] = Some(if text.len() > posting_door::MAX_POSTING_BYTES {
                                    SignFailure::OverByteBound
                                } else {
                                    SignFailure::UnassignedCodePoint
                                });
                            }
                        }
                    }
                });
            }
        }
    });
    Signed {
        counts,
        values,
        raw_grams,
        failed,
    }
}

fn classify_grams<'a>(
    raw_grams: Vec<Vec<u64>>,
    companies: impl IntoIterator<Item = &'a str>,
) -> Vec<Grams> {
    let (df, _, _) = job_dedupe::employer_df(&raw_grams, companies);
    raw_grams
        .into_iter()
        .map(|g| Grams::classify(g, |x| df.get(&x).copied().unwrap_or(0)))
        .collect()
}

/// Every near-duplicate edge, as a union-find parent array, with the edges counted by which half
/// of the rule they met. Row `i` is checked against every `j > i`, so every pair is checked
/// exactly once whatever the thread count; rows are dealt to threads round-robin so each thread
/// gets a similar share of pairs.
///
/// When `grams` is `Some`, 128-slot MinHash (`posting_door::hit_kind`) acts as a candidate
/// filter and each candidate pair is verified with [`job_dedupe::v2_primary_hit`] (exact 8-gram
/// Jaccard >= 0.8 or boilerplate-free exact 8-gram containment >= 0.5 at T = 5 distinct
/// employers). When `grams` is `None`, the legacy `V0` MinHash rule is used directly.
fn near_closure(
    signed: &Signed,
    grams: Option<&[Grams]>,
    threads: usize,
) -> (Vec<usize>, u64, u64) {
    let n = signed.counts.len();
    let threads = threads.max(1);
    let locals: Vec<(Vec<usize>, u64, u64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut parent: Vec<usize> = (0..n).collect();
                    let (mut jaccard, mut contained) = (0u64, 0u64);
                    let mut i = t;
                    while i < n {
                        let m = signed.counts[i];
                        if m > 0 {
                            let left = signed.sig(i);
                            for j in (i + 1)..n {
                                let k = signed.counts[j];
                                if k == 0 {
                                    continue;
                                }
                                let Some(kind) = posting_door::hit_kind(m, left, k, signed.sig(j))
                                else {
                                    continue;
                                };
                                let verified = match grams {
                                    Some(g) => job_dedupe::v2_primary_hit(&g[i], &g[j], kind),
                                    None => Some(kind),
                                };
                                match verified {
                                    Some(Hit::Jaccard) => jaccard += 1,
                                    Some(Hit::ContainmentOnly) => contained += 1,
                                    None => continue,
                                }
                                union(&mut parent, i, j);
                            }
                        }
                        i += threads;
                    }
                    (parent, jaccard, contained)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a closure thread panicked"))
            .collect()
    });
    let mut parent: Vec<usize> = (0..n).collect();
    let (mut jaccard, mut contained) = (0u64, 0u64);
    for (mut local, j, c) in locals {
        jaccard += j;
        contained += c;
        for i in 0..n {
            let root = find(&mut local, i);
            union(&mut parent, i, root);
        }
    }
    (parent, jaccard, contained)
}

/// Pure-Rust deterministic URL canonicalizer for repost closure:
/// - trims surrounding whitespace (empty stays empty),
/// - removes `#...` fragments,
/// - lowercases scheme and host (preserving userinfo and path case),
/// - strips trailing slashes on non-root paths,
/// - removes tracking query parameters (`utm_*`, `fbclid`, `gclid`, `ref`, `source`, `gh_src`,
///   `lever-source`), and
/// - sorts remaining query parameters deterministically.
pub fn canonicalize_url(raw: &str) -> String {
    let s = raw.trim();
    if s.is_empty() {
        return String::new();
    }
    let without_frag = s.split('#').next().unwrap_or("");
    if without_frag.is_empty() {
        return String::new();
    }
    let (before_query, query_opt) = match without_frag.split_once('?') {
        Some((b, q)) => (b, Some(q)),
        None => (without_frag, None),
    };
    let canonical_base = match before_query.split_once("://") {
        Some((scheme, rest)) if is_valid_scheme(scheme) => {
            let scheme_lower = scheme.to_ascii_lowercase();
            let (authority, path) = match rest.find('/') {
                Some(idx) => (&rest[..idx], &rest[idx..]),
                None => (rest, ""),
            };
            let canonical_authority = match authority.rsplit_once('@') {
                Some((userinfo, hostport)) => {
                    format!("{userinfo}@{}", hostport.to_ascii_lowercase())
                }
                None => authority.to_ascii_lowercase(),
            };
            let canonical_path = strip_trailing_slashes_non_root(path);
            format!("{scheme_lower}://{canonical_authority}{canonical_path}")
        }
        _ => strip_trailing_slashes_non_root(before_query).to_owned(),
    };
    let Some(query) = query_opt else {
        return canonical_base;
    };
    let mut params: Vec<&str> = query
        .split('&')
        .filter(|p| !p.is_empty())
        .filter(|p| {
            let key = p.split_once('=').map_or(*p, |(k, _)| k);
            !is_tracking_param(key)
        })
        .collect();
    if params.is_empty() {
        return canonical_base;
    }
    params.sort_by(|a, b| split_query_kv(a).cmp(&split_query_kv(b)));
    format!("{canonical_base}?{}", params.join("&"))
}

fn is_valid_scheme(scheme: &str) -> bool {
    let mut bytes = scheme.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn strip_trailing_slashes_non_root(path: &str) -> &str {
    if path.len() <= 1 {
        return path;
    }
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() { "/" } else { trimmed }
}

fn is_tracking_param(key: &str) -> bool {
    let k = key.to_ascii_lowercase();
    k.starts_with("utm_")
        || matches!(
            k.as_str(),
            "fbclid"
                | "gclid"
                | "ref"
                | "source"
                | "gh_src"
                | "lever-source"
                | "trk"
                | "refid"
                | "trackingid"
                | "li_fat_id"
                | "src"
        )
}

fn split_query_kv(param: &str) -> (&str, Option<&str>) {
    match param.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (param, None),
    }
}

/// Joins every group of postings sharing a non-empty value; returns how many postings were
/// joined to an earlier one (the group's size less one, summed).
pub(crate) fn union_equal<'a>(parent: &mut [usize], values: impl Iterator<Item = &'a str>) -> u64 {
    let mut first: HashMap<&str, usize> = HashMap::new();
    let mut links = 0;
    for (i, v) in values.enumerate() {
        if v.is_empty() {
            continue;
        }
        match first.get(v) {
            Some(&j) => {
                union(parent, j, i);
                links += 1;
            }
            None => {
                first.insert(v, i);
            }
        }
    }
    links
}

/// What the closure did, counted. Never a key or a text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClosureReport {
    pub postings: u64,
    /// Which near-duplicate rule produced this closure (`v2_t5` or legacy `v0`).
    pub dedupe_mode: DedupeMode,
    /// Near-duplicate pairs at Jaccard >= 0.8.
    pub edges_jaccard: u64,
    /// Near-duplicate pairs below the Jaccard threshold that meet the containment half.
    pub edges_containment_only: u64,
    /// Exact 8-gram Jaccard edges (>= 0.8) in `ExactBoilerplateAware` mode (0 in `LegacyV0`).
    pub edges_exact_jaccard: u64,
    /// Boilerplate-free exact 8-gram containment-only edges (>= 0.5 at T = 5) in
    /// `ExactBoilerplateAware` mode (0 in `LegacyV0`).
    pub edges_free_containment_only: u64,
    /// Signable postings with zero non-boilerplate 8-grams at T = 5 in `ExactBoilerplateAware`
    /// mode (0 in `LegacyV0`).
    pub zero_free_gram_postings: u64,
    /// Postings joined to an earlier posting by an identical description sha256.
    pub sha_links: u64,
    /// Postings joined to an earlier posting by an identical non-empty URL.
    pub url_links: u64,
    /// Split counts by the frozen rules alone.
    pub before: BTreeMap<String, u64>,
    /// Split counts after closure, with unsignable postings in [`SPLIT_UNSIGNABLE`].
    pub after: BTreeMap<String, u64>,
    /// Split counts after closure, every posting at its cluster's split (unsignable included).
    pub cluster_split: BTreeMap<String, u64>,
    /// Postings under 8 words (no MinHash edge), by cluster split.
    pub short_text: BTreeMap<String, u64>,
    /// Unsignable postings by `cluster_split:cause`.
    pub unsignable: BTreeMap<String, u64>,
    /// Unsignable postings by `initial_split:cause`.
    pub unsignable_by_initial: BTreeMap<String, u64>,
    /// Component count by size bucket.
    pub components: BTreeMap<String, u64>,
    pub largest_component: u64,
    pub initially_train: u64,
    pub moved_out_of_train: u64,
}

pub(crate) fn size_bucket(size: u64) -> String {
    if size <= 2 {
        return size.to_string();
    }
    let hi = size.next_power_of_two();
    format!("{}-{hi}", hi / 2 + 1)
}

impl ClosureReport {
    /// The amendment's two label-free stop conditions, as sentences; empty when neither holds.
    pub fn stops(&self) -> Vec<String> {
        let mut stops = Vec::new();
        if self.moved_out_of_train * 10 > self.initially_train {
            stops.push(format!(
                "{CLOSURE_STOP_PREFIX}{} of {} initially-train postings out of train (over 10%): \
                 tell the owner; the options are proceed or stop",
                self.moved_out_of_train, self.initially_train
            ));
        }
        for split in HELD_OUT_SPLITS {
            let total = self.cluster_split.get(split).copied().unwrap_or(0);
            let bad: u64 = self
                .unsignable
                .iter()
                .filter(|(k, _)| k.split(':').next() == Some(split))
                .map(|(_, n)| n)
                .sum();
            if bad * 200 > total {
                stops.push(format!(
                    "{bad} unsignable postings in {split} of {total} (over 0.5%): ask the owner"
                ));
            }
        }
        stops
    }

    pub fn to_json(&self) -> Value {
        if self.dedupe_mode == DedupeMode::LegacyV0 {
            // Preserve the exact J2 frozen JSON schema so report.json hashes identically to
            // `FROZEN_SPLIT_REPORT_SHA256`.
            return json!({
                "postings": self.postings,
                "edges": {
                    "jaccard": self.edges_jaccard,
                    "containment_only": self.edges_containment_only,
                    "sha_links": self.sha_links,
                    "url_links": self.url_links,
                },
                "before_closure": self.before,
                "after_closure": self.after,
                "cluster_split": self.cluster_split,
                "short_text_by_cluster_split": self.short_text,
                "unsignable_by_cluster_split_and_cause": self.unsignable,
                "unsignable_by_initial_split_and_cause": self.unsignable_by_initial,
                "component_sizes": self.components,
                "largest_component": self.largest_component,
                "initially_train": self.initially_train,
                "moved_out_of_train": self.moved_out_of_train,
                "stops": self.stops(),
            });
        }
        json!({
            "dedupe_mode": self.dedupe_mode.name(),
            "boilerplate_employer_threshold": BOILERPLATE_T[PRIMARY_T],
            "postings": self.postings,
            "edges": {
                "jaccard": self.edges_jaccard,
                "containment_only": self.edges_containment_only,
                "exact_jaccard": self.edges_exact_jaccard,
                "boilerplate_free_containment_only": self.edges_free_containment_only,
                "sha_links": self.sha_links,
                "url_links": self.url_links,
            },
            "zero_free_gram_postings": self.zero_free_gram_postings,
            "before_closure": self.before,
            "after_closure": self.after,
            "cluster_split": self.cluster_split,
            "short_text_by_cluster_split": self.short_text,
            "unsignable_by_cluster_split_and_cause": self.unsignable,
            "unsignable_by_initial_split_and_cause": self.unsignable_by_initial,
            "component_sizes": self.components,
            "largest_component": self.largest_component,
            "initially_train": self.initially_train,
            "moved_out_of_train": self.moved_out_of_train,
            "stops": self.stops(),
        })
    }
}

/// The placements and what the closure did.
#[derive(Clone, Debug)]
pub struct Assignment {
    pub placements: Vec<Placement>,
    pub report: ClosureReport,
    /// Per posting, in input order, the input index of its cluster's root in the same union-find
    /// that placed it: two postings share a cluster exactly when their roots are equal
    /// (`amendment_2026_11_15_j4_step_11.clusters`).
    pub cluster: Vec<usize>,
}

/// Assign every posting using the boilerplate-aware exact 8-gram rule (`V2_T5`). `door_seed` is
/// the fingerprint file's seed, so the MinHash family is the door's. Does not read the
/// fingerprint file; [`admit_train`] does that and fails closed.
pub fn assign(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
) -> Result<Assignment, String> {
    assign_with_mode(
        freeze_path,
        door_seed,
        owner_keys,
        postings,
        DedupeMode::ExactBoilerplateAware,
    )
}

/// [`assign`] with an explicit [`DedupeMode`] (`ExactBoilerplateAware` or `LegacyV0`).
pub fn assign_with_mode(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
    mode: DedupeMode,
) -> Result<Assignment, String> {
    assign_with_threads_and_mode(
        freeze_path,
        door_seed,
        owner_keys,
        postings,
        thread_count(postings.len()),
        mode,
    )
}

/// [`assign`] on exactly `threads` threads; nothing it returns depends on the count.
pub fn assign_with_threads(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
    threads: usize,
) -> Result<Assignment, String> {
    assign_with_threads_and_mode(
        freeze_path,
        door_seed,
        owner_keys,
        postings,
        threads,
        DedupeMode::ExactBoilerplateAware,
    )
}

/// [`assign`] on exactly `threads` threads with an explicit [`DedupeMode`]; nothing it returns
/// depends on the thread count.
pub fn assign_with_threads_and_mode(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
    threads: usize,
    mode: DedupeMode,
) -> Result<Assignment, String> {
    assign_with_coverage(
        freeze_path,
        door_seed,
        owner_keys,
        postings,
        threads,
        mode,
        SplitCoverageConfig::FROZEN,
    )
}

/// [`assign_with_threads_and_mode`] with an explicit [`SplitCoverageConfig`] to allow expanding
/// `test_employer` employer-cluster coverage (e.g., [`SplitCoverageConfig::EXPANDED`]).
pub fn assign_with_coverage(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
    threads: usize,
    mode: DedupeMode,
    coverage: SplitCoverageConfig,
) -> Result<Assignment, String> {
    coverage.validate()?;
    if postings.len() > MAX_PAIRWISE {
        return Err(format!(
            "{} postings: refusing an unbounded pool, no row is admitted",
            postings.len()
        ));
    }
    if threads == 0 || threads > MAX_THREADS {
        return Err(format!("{threads} threads: the bound is 1..={MAX_THREADS}"));
    }
    let freeze = load_freeze(freeze_path)?;
    let mut seen = HashSet::with_capacity(postings.len());
    let mut splits: Vec<&str> = Vec::with_capacity(postings.len());
    for posting in postings {
        if !seen.insert(posting.key.as_str()) {
            return Err(format!(
                "{}: the key appears twice; a key has one placement",
                posting.key
            ));
        }
        if posting.first_seen.len() != 10 {
            return Err(format!(
                "{}: first_seen {:?} is not YYYY-MM-DD",
                posting.key, posting.first_seen
            ));
        }
        let bucket = employer_bucket(&freeze.salt, &posting.company);
        splits.push(initial_with_coverage(
            posting, &freeze, owner_keys, bucket, coverage,
        ));
    }
    let signer = OwnedSigner::from_seed(door_seed)?;
    let texts: Vec<&str> = postings.iter().map(|p| p.text.as_str()).collect();
    let exact = mode == DedupeMode::ExactBoilerplateAware;
    let mut signed = sign_all(&signer, &texts, threads, exact);
    let grams = exact.then(|| {
        classify_grams(
            std::mem::take(&mut signed.raw_grams),
            postings.iter().map(|p| p.company.as_str()),
        )
    });
    let zero_free_gram_postings = grams.as_ref().map_or(0, |gs| {
        gs.iter()
            .zip(&signed.counts)
            .filter(|&(g, &m)| m > 0 && g.free[PRIMARY_T] == 0)
            .count() as u64
    });
    let (mut parent, edges_jaccard, edges_containment_only) =
        near_closure(&signed, grams.as_deref(), threads);
    let sha_links = union_equal(
        &mut parent,
        postings.iter().map(|p| p.description_sha256.as_str()),
    );
    let url_links = if exact {
        let canonical_urls: Vec<String> =
            postings.iter().map(|p| canonicalize_url(&p.url)).collect();
        union_equal(&mut parent, canonical_urls.iter().map(String::as_str))
    } else {
        union_equal(&mut parent, postings.iter().map(|p| p.url.trim()))
    };
    let mut best = splits.clone();
    for (i, split) in splits.iter().enumerate() {
        let root = find(&mut parent, i);
        if rank(split) > rank(best[root]) {
            best[root] = split;
        }
    }
    let (edges_exact_jaccard, edges_free_containment_only) = if exact {
        (edges_jaccard, edges_containment_only)
    } else {
        (0, 0)
    };
    let mut report = ClosureReport {
        postings: postings.len() as u64,
        dedupe_mode: mode,
        edges_jaccard,
        edges_containment_only,
        edges_exact_jaccard,
        edges_free_containment_only,
        zero_free_gram_postings,
        sha_links,
        url_links,
        ..ClosureReport::default()
    };
    let bump = |m: &mut BTreeMap<String, u64>, k: String| *m.entry(k).or_default() += 1;
    let mut sizes: HashMap<usize, u64> = HashMap::new();
    let mut out = Vec::with_capacity(postings.len());
    let mut cluster = Vec::with_capacity(postings.len());
    for i in 0..postings.len() {
        let root = find(&mut parent, i);
        cluster.push(root);
        *sizes.entry(root).or_default() += 1;
        let cluster = best[root];
        bump(&mut report.before, splits[i].to_owned());
        bump(&mut report.cluster_split, cluster.to_owned());
        if splits[i] == "train" {
            report.initially_train += 1;
            if cluster != "train" {
                report.moved_out_of_train += 1;
            }
        }
        let split = match signed.failed[i] {
            Some(cause) => {
                bump(
                    &mut report.unsignable,
                    format!("{cluster}:{}", cause.name()),
                );
                bump(
                    &mut report.unsignable_by_initial,
                    format!("{}:{}", splits[i], cause.name()),
                );
                SPLIT_UNSIGNABLE
            }
            None => {
                if signed.counts[i] == 0 {
                    bump(&mut report.short_text, cluster.to_owned());
                }
                cluster
            }
        };
        bump(&mut report.after, split.to_owned());
        out.push(Placement {
            key: postings[i].key.clone(),
            initial: splits[i].to_owned(),
            split: split.to_owned(),
        });
    }
    for size in sizes.values() {
        bump(&mut report.components, size_bucket(*size));
        report.largest_component = report.largest_component.max(*size);
    }
    Ok(Assignment {
        placements: out,
        report,
        cluster,
    })
}

/// What [`admit_train`] decided for every posting, in input order.
#[derive(Clone, Debug)]
pub struct Admission {
    /// Every posting's split after repost closure.
    pub placements: Vec<Placement>,
    /// Keys placed in train that the posting door also admits on their first description: the
    /// only keys a training row may come from, before the version door.
    pub train: Vec<String>,
    /// Keys placed in train that the posting door refused, with the door's refusal kind.
    pub door_refused: Vec<(String, &'static str)>,
    /// Keys placed in val that the posting door also admits on their first description: the
    /// only keys a validation row may come from, before the version door.
    pub val: Vec<String>,
    /// Keys placed in val that the posting door refused, with the door's refusal kind.
    pub val_door_refused: Vec<(String, &'static str)>,
    /// The fingerprint file's entry count, for a report.
    pub door_entries: usize,
    /// What the closure did.
    pub closure: ClosureReport,
    /// [`Assignment::cluster`], in input order.
    pub cluster: Vec<usize>,
}

/// Train admission using the boilerplate-aware exact 8-gram rule (`V2_T5`). The fingerprint file
/// is loaded first: missing, empty, or corrupt returns an error and admits nothing. A
/// near-duplicate of a held-out signature is not a train row even when the time and employer
/// rules would have placed it there.
pub fn admit_train(
    freeze_path: &Path,
    signatures_path: &Path,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
) -> Result<Admission, String> {
    admit_train_with_mode(
        freeze_path,
        signatures_path,
        owner_keys,
        postings,
        DedupeMode::ExactBoilerplateAware,
    )
}

/// [`admit_train`] with an explicit [`DedupeMode`] (`ExactBoilerplateAware` or `LegacyV0`).
pub fn admit_train_with_mode(
    freeze_path: &Path,
    signatures_path: &Path,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
    mode: DedupeMode,
) -> Result<Admission, String> {
    let door = PostingDoor::load(signatures_path)?;
    let assignment = assign_with_mode(freeze_path, door.seed(), owner_keys, postings, mode)?;
    let mut train = Vec::new();
    let mut door_refused = Vec::new();
    let mut val = Vec::new();
    let mut val_door_refused = Vec::new();
    for (posting, place) in postings.iter().zip(&assignment.placements) {
        match place.split.as_str() {
            "train" => match door.check(&posting.key, &posting.text) {
                Ok(()) => train.push(posting.key.clone()),
                Err(r) => door_refused.push((posting.key.clone(), r.kind())),
            },
            "val" => match door.check(&posting.key, &posting.text) {
                Ok(()) => val.push(posting.key.clone()),
                Err(r) => val_door_refused.push((posting.key.clone(), r.kind())),
            },
            _ => continue,
        }
    }
    Ok(Admission {
        placements: assignment.placements,
        train,
        door_refused,
        val,
        val_door_refused,
        door_entries: door.len(),
        closure: assignment.report,
        cluster: assignment.cluster,
    })
}

/// One description version of a key, as the snapshot carries it.
#[derive(Clone, Debug)]
pub struct Version {
    pub key: String,
    pub company: String,
    pub sha256: String,
    pub text: String,
}

/// Which keys the version door lets through, and why the others were stopped.
#[derive(Clone, Debug, Default)]
pub struct VersionDoor {
    pub train: HashSet<String>,
    pub val: HashSet<String>,
    /// Keys stopped, by `split:reason` (each key counted once, at its first reason in the order
    /// door, sha, near-duplicate, unsignable), plus versions checked per side.
    pub counts: BTreeMap<String, u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Train,
    Val,
    Held,
}

/// The amendment's version door, using the boilerplate-aware exact 8-gram rule (`V2_T5`).
/// `placements` is every key's placement (from [`admit_train`]); `versions` every description
/// version of every placed key. Train keys are checked against every version outside train, val
/// keys against every held-out version (a key in [`SPLIT_UNSIGNABLE`] counts as held out for
/// both). Never reassigns a key.
pub fn version_door(
    door: &PostingDoor,
    placements: &[Placement],
    versions: &[Version],
    threads: usize,
) -> Result<VersionDoor, String> {
    version_door_with_mode(
        door,
        placements,
        versions,
        threads,
        DedupeMode::ExactBoilerplateAware,
    )
}

/// [`version_door`] with an explicit [`DedupeMode`] (`ExactBoilerplateAware` or `LegacyV0`).
pub fn version_door_with_mode(
    door: &PostingDoor,
    placements: &[Placement],
    versions: &[Version],
    threads: usize,
    mode: DedupeMode,
) -> Result<VersionDoor, String> {
    if threads == 0 || threads > MAX_THREADS {
        return Err(format!("{threads} threads: the bound is 1..={MAX_THREADS}"));
    }
    if versions.len() > MAX_PAIRWISE {
        return Err(format!(
            "{} versions: refusing an unbounded pool, no row is admitted",
            versions.len()
        ));
    }
    let side_of: HashMap<&str, Side> = placements
        .iter()
        .map(|p| {
            let side = match p.split.as_str() {
                "train" => Side::Train,
                "val" => Side::Val,
                _ => Side::Held,
            };
            (p.key.as_str(), side)
        })
        .collect();
    let mut sides = Vec::with_capacity(versions.len());
    for v in versions {
        sides.push(
            *side_of
                .get(v.key.as_str())
                .ok_or_else(|| format!("{}: a version of a key with no placement", v.key))?,
        );
    }
    let signer = OwnedSigner::from_seed(door.seed())?;
    let texts: Vec<&str> = versions.iter().map(|v| v.text.as_str()).collect();
    let exact = mode == DedupeMode::ExactBoilerplateAware;
    let mut signed = sign_all(&signer, &texts, threads, exact);
    let grams = exact.then(|| {
        classify_grams(
            std::mem::take(&mut signed.raw_grams),
            versions.iter().map(|v| v.company.as_str()),
        )
    });
    let mut held_shas: HashSet<&str> = HashSet::new();
    let mut outside_train_shas: HashSet<&str> = HashSet::new();
    for (v, side) in versions.iter().zip(&sides) {
        if *side != Side::Train {
            outside_train_shas.insert(v.sha256.as_str());
        }
        if *side == Side::Held {
            held_shas.insert(v.sha256.as_str());
        }
    }
    let outside_train: Vec<usize> = (0..versions.len())
        .filter(|&i| sides[i] != Side::Train && signed.counts[i] > 0)
        .collect();
    let held: Vec<usize> = (0..versions.len())
        .filter(|&i| sides[i] == Side::Held && signed.counts[i] > 0)
        .collect();
    let checked: Vec<usize> = (0..versions.len())
        .filter(|&i| sides[i] != Side::Held)
        .collect();
    let grams_ref = grams.as_deref();
    // Each checked version's first failure, in the order door, sha, near-duplicate, unsignable.
    let failures: Vec<(usize, &'static str)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (checked, signed, sides) = (&checked, &signed, &sides);
                let (outside_train, held) = (&outside_train, &held);
                let (held_shas, outside_train_shas) = (&held_shas, &outside_train_shas);
                scope.spawn(move || {
                    let mut out = Vec::new();
                    for &i in checked.iter().skip(t).step_by(threads) {
                        let v = &versions[i];
                        let train = sides[i] == Side::Train;
                        let reason = if let Err(r) = door.check(&v.key, &v.text) {
                            Some(match r.kind() {
                                "held_out_key" => "door_held_out_key",
                                "near_duplicate_of_held_out" => "door_near_duplicate",
                                _ => "door_unscannable",
                            })
                        } else if train {
                            if outside_train_shas.contains(v.sha256.as_str()) {
                                Some("sha_match_outside_train")
                            } else if near_any(signed, grams_ref, i, outside_train) {
                                Some("near_duplicate_outside_train")
                            } else {
                                None
                            }
                        } else if held_shas.contains(v.sha256.as_str()) {
                            Some("sha_match_held_out")
                        } else if signed.failed[i].is_some() {
                            Some("version_unsignable")
                        } else if near_any(signed, grams_ref, i, held) {
                            Some("near_duplicate_held_out")
                        } else {
                            None
                        };
                        if let Some(r) = reason {
                            out.push((i, r));
                        }
                    }
                    out
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a version-door thread panicked"))
            .collect()
    });
    const ORDER: [&str; 8] = [
        "door_held_out_key",
        "door_near_duplicate",
        "door_unscannable",
        "sha_match_outside_train",
        "sha_match_held_out",
        "near_duplicate_outside_train",
        "version_unsignable",
        "near_duplicate_held_out",
    ];
    let position = |r: &str| ORDER.iter().position(|o| *o == r).unwrap_or(ORDER.len());
    let mut first: HashMap<&str, &'static str> = HashMap::new();
    for (i, reason) in failures {
        let key = versions[i].key.as_str();
        match first.get(key) {
            Some(prev) if position(prev) <= position(reason) => {}
            _ => {
                first.insert(key, reason);
            }
        }
    }
    let mut out = VersionDoor::default();
    for &i in &checked {
        let name = if sides[i] == Side::Train {
            "train"
        } else {
            "val"
        };
        *out.counts
            .entry(format!("{name}:versions_checked"))
            .or_default() += 1;
    }
    for p in placements {
        let name = match p.split.as_str() {
            "train" => "train",
            "val" => "val",
            _ => continue,
        };
        match first.get(p.key.as_str()) {
            Some(reason) => *out.counts.entry(format!("{name}:{reason}")).or_default() += 1,
            None => {
                *out.counts.entry(format!("{name}:passed")).or_default() += 1;
                if name == "train" {
                    out.train.insert(p.key.clone());
                } else {
                    out.val.insert(p.key.clone());
                }
            }
        }
    }
    Ok(out)
}

fn near_any(signed: &Signed, grams: Option<&[Grams]>, i: usize, against: &[usize]) -> bool {
    let m = signed.counts[i];
    if m == 0 {
        return false;
    }
    let left = signed.sig(i);
    against.iter().any(|&j| {
        let Some(kind) = posting_door::hit_kind(m, left, signed.counts[j], signed.sig(j)) else {
            return false;
        };
        match grams {
            Some(g) => job_dedupe::v2_primary_hit(&g[i], &g[j], kind).is_some(),
            None => true,
        }
    })
}

/// The thread count [`version_door`] and [`assign`] use for `n` items.
pub fn default_threads(n: usize) -> usize {
    thread_count(n)
}

#[cfg(test)]
#[path = "job_split_tests.rs"]
mod tests;

#[cfg(test)]
mod coverage_tests {
    use super::*;

    #[test]
    fn expanded_coverage_increases_test_employer_buckets_without_breaking_precedence() {
        let freeze = Freeze {
            salt: "test-salt".to_string(),
            time_cutoff: "2026-11-03".to_string(),
        };
        let mut owners = HashSet::new();
        owners.insert("owner-key".to_string());

        let owner_post = JobPosting {
            key: "owner-key".to_string(),
            company: "Acme".to_string(),
            first_seen: "2026-10-01".to_string(),
            text: "owner text".to_string(),
            url: String::new(),
            description_sha256: "a".repeat(64),
        };
        assert_eq!(
            initial_with_coverage(
                &owner_post,
                &freeze,
                &owners,
                0,
                SplitCoverageConfig::EXPANDED
            ),
            "heldout_owner"
        );

        let old_post = JobPosting {
            key: "k1".to_string(),
            company: "Beta".to_string(),
            first_seen: "2026-10-01".to_string(),
            text: "beta text".to_string(),
            url: String::new(),
            description_sha256: "b".repeat(64),
        };
        // Bucket 1 is `val` under FROZEN, but promoted to `test_employer` under EXPANDED.
        assert_eq!(
            initial_with_coverage(&old_post, &freeze, &owners, 1, SplitCoverageConfig::FROZEN),
            "val"
        );
        assert_eq!(
            initial_with_coverage(
                &old_post,
                &freeze,
                &owners,
                1,
                SplitCoverageConfig::EXPANDED
            ),
            "test_employer"
        );
        // Bucket 2 becomes `val` under EXPANDED.
        assert_eq!(
            initial_with_coverage(
                &old_post,
                &freeze,
                &owners,
                2,
                SplitCoverageConfig::EXPANDED
            ),
            "val"
        );
        assert!(
            SplitCoverageConfig {
                test_employer_buckets: 0
            }
            .validate()
            .is_err()
        );
        assert!(
            SplitCoverageConfig {
                test_employer_buckets: 6
            }
            .validate()
            .is_err()
        );
    }
}
