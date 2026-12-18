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

use crate::blake2b::Keyed;
use crate::containment::word_ngrams;
use crate::posting_door::{
    self, CONTAINMENT_THRESHOLD, Hit, JACCARD_THRESHOLD, NGRAM_N, NUM_PERM, OwnedSigner,
    PostingDoor,
};
use crate::sha256::sha256_hex;

/// Default employer document-frequency threshold `T` for boilerplate 8-grams (primary `T = 5`
/// from `campaign/job-data-v2-dedupe-audit-prereg.json`).
pub const DEFAULT_BOILERPLATE_EMPLOYER_DF: u32 = 5;

/// Default minimum non-boilerplate 8-gram count required on each side before drawing a
/// cross-employer containment-only edge.
pub const DEFAULT_MIN_NON_BOILERPLATE_GRAMS: u32 = 1;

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

/// The date the frozen `test_time` rule names. A file that does not name it is not this split.
const FROZEN_TIME_CUTOFF: &str = "2026-11-03";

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

/// Which near-duplicate edge rule repost closure and the version door apply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClosureMode {
    /// Legacy MinHash rule (`posting_door::hit_kind`), matching the frozen 2026-11-09 split.
    #[default]
    V0,
    /// Exact 8-gram Jaccard >= 0.8 or boilerplate-free exact 8-gram containment >= 0.5.
    V2,
    /// Boilerplate-free cross-employer containment (`V2`) plus exact 8-gram containment (`V1`)
    /// within the same normalized employer (`V2_T5_same_employer_kept`).
    V2SameEmployerKept,
}

impl ClosureMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "v0" => Ok(Self::V0),
            "v2" => Ok(Self::V2),
            "v2_same_employer_kept"
            | "v2-same-employer-kept"
            | "v2sameemployerkkept"
            | "v2sameemployerkept"
            | "v2_t5_same_employer_kept" => Ok(Self::V2SameEmployerKept),
            other => Err(format!(
                "unknown closure policy mode {other:?}: expected v0, v2, or v2_same_employer_kept"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::V0 => "v0",
            Self::V2 => "v2",
            Self::V2SameEmployerKept => "v2_same_employer_kept",
        }
    }
}

/// Configurable repost-closure policy and label-free split-retention guardrails.
#[derive(Clone, Debug, PartialEq)]
pub struct ClosurePolicy {
    pub mode: ClosureMode,
    /// An 8-gram occurring in postings of at least `boilerplate_employer_df` distinct normalized
    /// employers is treated as boilerplate under `V2` and `V2SameEmployerKept`.
    pub boilerplate_employer_df: u32,
    /// Minimum non-boilerplate 8-gram count required on both sides of a cross-employer pair
    /// before drawing a cross-employer containment-only edge.
    pub min_non_boilerplate_grams: u32,
    /// Optional label-free stop: minimum retained `val` fraction (`val_after / val_before`,
    /// in `0.0..=1.0`).
    pub min_val_retention: Option<f64>,
    /// Optional label-free stop: maximum allowed `largest_component` size.
    pub max_component_size: Option<u64>,
    /// Optional label-free stop: minimum `val` posting count after closure.
    pub min_val_postings: Option<u64>,
}

impl Default for ClosurePolicy {
    fn default() -> Self {
        Self {
            mode: ClosureMode::V0,
            boilerplate_employer_df: DEFAULT_BOILERPLATE_EMPLOYER_DF,
            min_non_boilerplate_grams: DEFAULT_MIN_NON_BOILERPLATE_GRAMS,
            min_val_retention: None,
            max_component_size: None,
            min_val_postings: None,
        }
    }
}

impl ClosurePolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.mode != ClosureMode::V0 && self.boilerplate_employer_df == 0 {
            return Err("boilerplate_employer_df must be at least 1".to_owned());
        }
        if let Some(r) = self.min_val_retention
            && (!r.is_finite() || !(0.0..=1.0).contains(&r))
        {
            return Err(format!(
                "min_val_retention must be a finite fraction in 0.0..=1.0, got {r}"
            ));
        }
        if self.max_component_size == Some(0) {
            return Err("max_component_size must be at least 1".to_owned());
        }
        Ok(())
    }

    pub fn to_json(&self) -> Value {
        json!({
            "mode": self.mode.as_str(),
            "boilerplate_employer_df": self.boilerplate_employer_df,
            "min_non_boilerplate_grams": self.min_non_boilerplate_grams,
            "guardrails": {
                "min_val_retention": self.min_val_retention,
                "max_component_size": self.max_component_size,
                "min_val_postings": self.min_val_postings,
            },
        })
    }
}

/// Optional CLI/caller overrides applied on top of a freeze file's [`ClosurePolicy`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClosurePolicyOverrides {
    pub mode: Option<ClosureMode>,
    pub boilerplate_employer_df: Option<u32>,
    pub min_non_boilerplate_grams: Option<u32>,
    pub min_val_retention: Option<f64>,
    pub max_component_size: Option<u64>,
    pub min_val_postings: Option<u64>,
}

impl ClosurePolicyOverrides {
    pub fn apply_to(&self, base: &ClosurePolicy) -> Result<ClosurePolicy, String> {
        let mut out = base.clone();
        if let Some(mode) = self.mode {
            out.mode = mode;
        }
        if let Some(df) = self.boilerplate_employer_df {
            out.boilerplate_employer_df = df;
        }
        if let Some(min_grams) = self.min_non_boilerplate_grams {
            out.min_non_boilerplate_grams = min_grams;
        }
        if let Some(min_ret) = self.min_val_retention {
            out.min_val_retention = Some(min_ret);
        }
        if let Some(max_comp) = self.max_component_size {
            out.max_component_size = Some(max_comp);
        }
        if let Some(min_val) = self.min_val_postings {
            out.min_val_postings = Some(min_val);
        }
        out.validate()?;
        Ok(out)
    }
}

/// Salt, cutoff, and optional closure policy read from the freeze file.
#[derive(Clone, Debug)]
pub struct Freeze {
    pub salt: String,
    pub time_cutoff: String,
    pub closure_policy: ClosurePolicy,
}

/// `int(sha256(salt + "|" + employer).hexdigest(), 16) mod 10`, walked digit by digit.
pub fn employer_bucket(salt: &str, employer: &str) -> u8 {
    let hex = sha256_hex(format!("{salt}|{}", employer.trim().to_lowercase()).as_bytes());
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
    if v["format"].as_str() != Some("lappi-job-split-freeze.v1") {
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
    if time_cutoff != FROZEN_TIME_CUTOFF {
        return Err(format!(
            "the test_time rule names {time_cutoff}, not {FROZEN_TIME_CUTOFF}"
        ));
    }
    let closure_policy = parse_freeze_policy(&v["splits"]["repost_closure"])?;
    Ok(Freeze {
        salt,
        time_cutoff,
        closure_policy,
    })
}

fn parse_optional_u32(v: &Value, field: &str) -> Result<Option<u32>, String> {
    let Some(val) = v.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let n = val
        .as_u64()
        .and_then(|x| u32::try_from(x).ok())
        .ok_or_else(|| format!("repost_closure.{field} must be a non-negative 32-bit integer"))?;
    Ok(Some(n))
}

fn parse_optional_u64(v: &Value, field: &str) -> Result<Option<u64>, String> {
    let Some(val) = v.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let n = val
        .as_u64()
        .ok_or_else(|| format!("repost_closure.{field} must be a non-negative integer"))?;
    Ok(Some(n))
}

fn parse_optional_f64(v: &Value, field: &str) -> Result<Option<f64>, String> {
    let Some(val) = v.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let n = val
        .as_f64()
        .ok_or_else(|| format!("repost_closure.{field} must be a number"))?;
    Ok(Some(n))
}

fn parse_freeze_policy(rc: &Value) -> Result<ClosurePolicy, String> {
    let mut policy = ClosurePolicy::default();
    if rc.is_null() {
        return Ok(policy);
    }
    if let Some(mode_val) = rc.get("policy").or_else(|| rc.get("mode"))
        && !mode_val.is_null()
    {
        let s = mode_val
            .as_str()
            .ok_or("repost_closure.policy must be a string")?;
        policy.mode = ClosureMode::parse(s)?;
    }
    if let Some(df) = parse_optional_u32(rc, "boilerplate_employer_df")? {
        policy.boilerplate_employer_df = df;
    }
    if let Some(min_grams) = parse_optional_u32(rc, "min_non_boilerplate_grams")? {
        policy.min_non_boilerplate_grams = min_grams;
    }
    let guardrails = rc.get("guardrails").filter(|g| g.is_object()).unwrap_or(rc);
    if let Some(v) = parse_optional_f64(guardrails, "min_val_retention")?
        .or(parse_optional_f64(rc, "min_val_retention")?)
    {
        policy.min_val_retention = Some(v);
    }
    if let Some(v) = parse_optional_u64(guardrails, "max_component_size")?
        .or(parse_optional_u64(rc, "max_component_size")?)
    {
        policy.max_component_size = Some(v);
    }
    if let Some(v) = parse_optional_u64(guardrails, "min_val_postings")?
        .or(parse_optional_u64(rc, "min_val_postings")?)
    {
        policy.min_val_postings = Some(v);
    }
    policy.validate()?;
    Ok(policy)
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

fn initial(
    posting: &JobPosting,
    freeze: &Freeze,
    owners: &HashSet<String>,
    bucket: u8,
) -> &'static str {
    if owners.contains(&posting.key) {
        "heldout_owner"
    } else if bucket == 0 {
        "test_employer"
    } else if posting.first_seen.as_str() >= freeze.time_cutoff.as_str() {
        "test_time"
    } else if bucket == 1 {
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
/// values, or why it could not be signed.
struct Signed {
    counts: Vec<u64>,
    values: Vec<u64>,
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

/// Signs every text on `threads` threads. An error from the door's signer marks that text
/// unsignable; it does not stop the others.
fn sign_all(signer: &OwnedSigner, texts: &[&str], threads: usize) -> Signed {
    let n = texts.len();
    let mut counts = vec![0u64; n];
    let mut values = vec![0u64; n * NUM_PERM];
    let mut failed = vec![None; n];
    let chunk = n.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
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
    });
    Signed {
        counts,
        values,
        failed,
    }
}

/// One posting's sorted distinct 8-grams and whether each gram is non-boilerplate.
#[derive(Clone, Debug, Default)]
struct ExactGrams {
    grams: Vec<u64>,
    is_free: Vec<bool>,
    free_count: u32,
}

/// Exact 8-grams classified against employer document frequency for `V2` / `V2SameEmployerKept`.
struct ExactCorpus {
    grams: Vec<ExactGrams>,
}

/// Maps each normalized non-empty employer name to a dense id; empty company strings each receive
/// a distinct id so unknown employers are never merged as same-employer.
fn normalized_company_ids<'a>(companies: impl Iterator<Item = &'a str>) -> Vec<u32> {
    let mut ids: HashMap<String, u32> = HashMap::new();
    let mut next_id: u32 = 0;
    let mut out = Vec::new();
    for c in companies {
        let norm = c.trim().to_lowercase();
        if norm.is_empty() {
            out.push(next_id);
            next_id += 1;
        } else if let Some(&id) = ids.get(&norm) {
            out.push(id);
        } else {
            ids.insert(norm, next_id);
            out.push(next_id);
            next_id += 1;
        }
    }
    out
}

/// Builds exact sorted 8-grams and employer document-frequency boilerplate flags on `threads`.
fn build_exact_corpus(
    texts: &[&str],
    signed: &Signed,
    company_ids: &[u32],
    boilerplate_employer_df: u32,
    threads: usize,
) -> Result<ExactCorpus, String> {
    let n = texts.len();
    let hasher = Keyed::new(&[], 8)?;
    let mut raw: Vec<Vec<u64>> = vec![Vec::new(); n];
    let chunk = n.div_ceil(threads.max(1)).max(1);
    let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let parts = texts
            .chunks(chunk)
            .zip(signed.counts.chunks(chunk))
            .zip(raw.chunks_mut(chunk));
        let handles: Vec<_> = parts
            .map(|((rows, counts), out)| {
                let hasher = &hasher;
                scope.spawn(move || -> Result<(), String> {
                    for (i, text) in rows.iter().enumerate() {
                        if counts[i] == 0 {
                            continue;
                        }
                        let grams = word_ngrams(text, NGRAM_N, hasher)?;
                        if grams.len() as u64 != counts[i] {
                            return Err(
                                "exact 8-gram count differs from posting_door signature count"
                                    .to_owned(),
                            );
                        }
                        out[i] = grams;
                    }
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("an exact-gram thread panicked"))
            .collect()
    });
    for r in results {
        r?;
    }

    // Employer document frequency of every 8-gram, counting each normalized employer at most once.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| company_ids[i]);
    let mut df: HashMap<u64, (u32, u32)> = HashMap::new();
    for &i in &order {
        let cid = company_ids[i];
        for &g in &raw[i] {
            let e = df.entry(g).or_insert((0, u32::MAX));
            if e.1 != cid {
                e.0 += 1;
                e.1 = cid;
            }
        }
    }
    let grams = raw
        .into_iter()
        .map(|g| {
            let mut is_free = Vec::with_capacity(g.len());
            let mut free_count = 0u32;
            for &gram in &g {
                let free = df.get(&gram).map_or(0, |e| e.0) < boilerplate_employer_df;
                if free {
                    free_count += 1;
                }
                is_free.push(free);
            }
            ExactGrams {
                grams: g,
                is_free,
                free_count,
            }
        })
        .collect();
    Ok(ExactCorpus { grams })
}

/// Evaluates an exact 8-gram candidate pair under `V2` or `V2SameEmployerKept`.
fn exact_pair_hit(
    a: &ExactGrams,
    b: &ExactGrams,
    same_employer: bool,
    policy: &ClosurePolicy,
) -> Option<Hit> {
    let (mut i, mut j) = (0usize, 0usize);
    let mut shared = 0u64;
    let mut shared_free = 0u64;
    while i < a.grams.len() && j < b.grams.len() {
        match a.grams[i].cmp(&b.grams[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                if a.is_free[i] {
                    shared_free += 1;
                }
                i += 1;
                j += 1;
            }
        }
    }
    let (m, k) = (a.grams.len() as u64, b.grams.len() as u64);
    let lo = m.min(k).max(1);
    let union = (m + k - shared).max(1);
    let exact_jaccard = shared as f64 / union as f64;
    if exact_jaccard >= JACCARD_THRESHOLD {
        return Some(Hit::Jaccard);
    }
    let exact_containment = shared as f64 / lo as f64;
    let lo_free = u64::from(a.free_count.min(b.free_count));
    let free_containment = if lo_free > 0 {
        shared_free as f64 / lo_free as f64
    } else {
        0.0
    };
    match policy.mode {
        ClosureMode::V0 => None,
        ClosureMode::V2 => {
            let min_free = if same_employer {
                1u64
            } else {
                u64::from(policy.min_non_boilerplate_grams.max(1))
            };
            (lo_free >= min_free && free_containment >= CONTAINMENT_THRESHOLD)
                .then_some(Hit::ContainmentOnly)
        }
        ClosureMode::V2SameEmployerKept => {
            if same_employer {
                // Matches `V2_T5_same_employer_kept` (`job_dedupe_audit.rs:L170`):
                // exact V1 containment or boilerplate-free V2 containment within the same employer.
                let v1 = exact_containment >= CONTAINMENT_THRESHOLD;
                let v2 = lo_free > 0 && free_containment >= CONTAINMENT_THRESHOLD;
                (v1 || v2).then_some(Hit::ContainmentOnly)
            } else {
                let min_free = u64::from(policy.min_non_boilerplate_grams.max(1));
                (lo_free >= min_free && free_containment >= CONTAINMENT_THRESHOLD)
                    .then_some(Hit::ContainmentOnly)
            }
        }
    }
}

/// Evaluates pair `(i, j)` under `policy` using MinHash candidate filtering and (for non-V0)
/// exact 8-gram verification.
fn pair_hit(
    signed: &Signed,
    exact: Option<&ExactCorpus>,
    company_ids: &[u32],
    policy: &ClosurePolicy,
    i: usize,
    j: usize,
) -> Option<Hit> {
    let m = signed.counts[i];
    let k = signed.counts[j];
    if m == 0 || k == 0 {
        return None;
    }
    let v0 = posting_door::hit_kind(m, signed.sig(i), k, signed.sig(j))?;
    match policy.mode {
        ClosureMode::V0 => Some(v0),
        ClosureMode::V2 | ClosureMode::V2SameEmployerKept => {
            let ex = exact.expect("exact corpus built for non-V0 policy");
            let same_employer = company_ids[i] == company_ids[j];
            exact_pair_hit(&ex.grams[i], &ex.grams[j], same_employer, policy)
        }
    }
}

struct NearClosureResult {
    parent: Vec<usize>,
    edges_jaccard: u64,
    edges_containment_only: u64,
    edges_same_employer: u64,
    edges_cross_employer: u64,
    direct_non_train: Vec<bool>,
}

/// Every near-duplicate edge, as a union-find parent array, with the edges counted by which half
/// of the rule they met and whether they are same-employer or cross-employer. Row `i` is checked
/// against every `j > i`, so every pair is checked exactly once whatever the thread count; rows
/// are dealt to threads round-robin so each thread gets a similar share of pairs.
fn near_closure(
    signed: &Signed,
    exact: Option<&ExactCorpus>,
    company_ids: &[u32],
    initial_train: &[bool],
    policy: &ClosurePolicy,
    threads: usize,
) -> NearClosureResult {
    let n = signed.counts.len();
    let threads = threads.max(1);
    let locals: Vec<NearClosureResult> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut parent: Vec<usize> = (0..n).collect();
                    let (mut jaccard, mut contained) = (0u64, 0u64);
                    let (mut same_emp, mut cross_emp) = (0u64, 0u64);
                    let mut direct_non_train = vec![false; n];
                    let mut i = t;
                    while i < n {
                        let m = signed.counts[i];
                        if m > 0 {
                            for j in (i + 1)..n {
                                let Some(hit) = pair_hit(signed, exact, company_ids, policy, i, j)
                                else {
                                    continue;
                                };
                                match hit {
                                    Hit::Jaccard => jaccard += 1,
                                    Hit::ContainmentOnly => contained += 1,
                                }
                                if company_ids[i] == company_ids[j] {
                                    same_emp += 1;
                                } else {
                                    cross_emp += 1;
                                }
                                if initial_train[i] != initial_train[j] {
                                    let tr = if initial_train[i] { i } else { j };
                                    direct_non_train[tr] = true;
                                }
                                union(&mut parent, i, j);
                            }
                        }
                        i += threads;
                    }
                    NearClosureResult {
                        parent,
                        edges_jaccard: jaccard,
                        edges_containment_only: contained,
                        edges_same_employer: same_emp,
                        edges_cross_employer: cross_emp,
                        direct_non_train,
                    }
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
    let (mut same_emp, mut cross_emp) = (0u64, 0u64);
    let mut direct_non_train = vec![false; n];
    for mut local in locals {
        jaccard += local.edges_jaccard;
        contained += local.edges_containment_only;
        same_emp += local.edges_same_employer;
        cross_emp += local.edges_cross_employer;
        for i in 0..n {
            direct_non_train[i] |= local.direct_non_train[i];
            let root = find(&mut local.parent, i);
            union(&mut parent, i, root);
        }
    }
    NearClosureResult {
        parent,
        edges_jaccard: jaccard,
        edges_containment_only: contained,
        edges_same_employer: same_emp,
        edges_cross_employer: cross_emp,
        direct_non_train,
    }
}

/// Marks initially-train postings that share a non-empty link value with a non-train posting.
fn mark_link_direct<'a>(
    direct: &mut [bool],
    initial_train: &[bool],
    values: impl Iterator<Item = &'a str>,
) {
    let mut groups: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, v) in values.enumerate() {
        if !v.is_empty() {
            groups.entry(v).or_default().push(i);
        }
    }
    for members in groups.values() {
        if members.iter().any(|&i| !initial_train[i]) {
            for &i in members {
                if initial_train[i] {
                    direct[i] = true;
                }
            }
        }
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
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClosureReport {
    /// The closure policy and label-free guardrails that produced this report.
    pub policy: ClosurePolicy,
    pub postings: u64,
    /// Near-duplicate pairs at Jaccard >= 0.8.
    pub edges_jaccard: u64,
    /// Near-duplicate pairs below the Jaccard threshold that meet the containment half.
    pub edges_containment_only: u64,
    /// Accepted near-duplicate pairs within the same normalized employer.
    pub edges_same_employer: u64,
    /// Accepted near-duplicate pairs across distinct normalized employers.
    pub edges_cross_employer: u64,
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
    /// Initially-train postings moved out of train with a direct edge/link to a non-train posting.
    pub moved_out_of_train_direct: u64,
    /// Initially-train postings moved out of train only via a multi-hop chain.
    pub moved_out_of_train_chain_only: u64,
}

pub(crate) fn size_bucket(size: u64) -> String {
    if size <= 2 {
        return size.to_string();
    }
    let hi = size.next_power_of_two();
    format!("{}-{hi}", hi / 2 + 1)
}

impl ClosureReport {
    /// Label-free stop conditions (the amendment's two stops plus any configured split-retention
    /// guardrails), as sentences; empty when none hold.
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
        let val_before = self.before.get("val").copied().unwrap_or(0);
        let val_after = self.after.get("val").copied().unwrap_or(0);
        if let Some(min_retention) = self.policy.min_val_retention
            && val_before > 0
        {
            let retention = val_after as f64 / val_before as f64;
            if retention < min_retention {
                stops.push(format!(
                    "val retention dropped to {val_after} of {val_before} ({:.1}%, below minimum {:.1}%)",
                    retention * 100.0,
                    min_retention * 100.0
                ));
            }
        }
        if let Some(max_comp) = self.policy.max_component_size
            && self.largest_component > max_comp
        {
            stops.push(format!(
                "largest closure component has {} postings (over cap {max_comp})",
                self.largest_component
            ));
        }
        if let Some(min_val) = self.policy.min_val_postings
            && val_after < min_val
        {
            stops.push(format!(
                "val posting count {val_after} is below minimum floor {min_val}"
            ));
        }
        stops
    }

    pub fn to_json(&self) -> Value {
        json!({
            "policy": self.policy.to_json(),
            "postings": self.postings,
            "edges": {
                "jaccard": self.edges_jaccard,
                "containment_only": self.edges_containment_only,
                "same_employer": self.edges_same_employer,
                "cross_employer": self.edges_cross_employer,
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
            "moved_out_of_train_direct": self.moved_out_of_train_direct,
            "moved_out_of_train_chain_only": self.moved_out_of_train_chain_only,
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

/// Assign every posting. `door_seed` is the fingerprint file's seed, so the MinHash family is
/// the door's. Does not read the fingerprint file; [`admit_train`] does that and fails closed.
pub fn assign(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
) -> Result<Assignment, String> {
    assign_with_threads(
        freeze_path,
        door_seed,
        owner_keys,
        postings,
        thread_count(postings.len()),
    )
}

/// [`assign`] using an explicit [`ClosurePolicy`] on the default thread count.
pub fn assign_with_policy(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
    policy: &ClosurePolicy,
) -> Result<Assignment, String> {
    assign_with_policy_and_threads(
        freeze_path,
        door_seed,
        owner_keys,
        postings,
        policy,
        thread_count(postings.len()),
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
    let freeze = load_freeze(freeze_path)?;
    assign_with_loaded_freeze(
        &freeze,
        door_seed,
        owner_keys,
        postings,
        &freeze.closure_policy,
        threads,
    )
}

/// [`assign`] with an explicit [`ClosurePolicy`] on exactly `threads` threads; deterministic
/// across `1..=MAX_THREADS`.
pub fn assign_with_policy_and_threads(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
    policy: &ClosurePolicy,
    threads: usize,
) -> Result<Assignment, String> {
    let freeze = load_freeze(freeze_path)?;
    assign_with_loaded_freeze(&freeze, door_seed, owner_keys, postings, policy, threads)
}

fn assign_with_loaded_freeze(
    freeze: &Freeze,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
    policy: &ClosurePolicy,
    threads: usize,
) -> Result<Assignment, String> {
    policy.validate()?;
    if postings.len() > MAX_PAIRWISE {
        return Err(format!(
            "{} postings: refusing an unbounded pool, no row is admitted",
            postings.len()
        ));
    }
    if threads == 0 || threads > MAX_THREADS {
        return Err(format!("{threads} threads: the bound is 1..={MAX_THREADS}"));
    }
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
        splits.push(initial(posting, freeze, owner_keys, bucket));
    }
    let initial_train: Vec<bool> = splits.iter().map(|&s| s == "train").collect();
    let company_ids = normalized_company_ids(postings.iter().map(|p| p.company.as_str()));
    let signer = OwnedSigner::from_seed(door_seed)?;
    let texts: Vec<&str> = postings.iter().map(|p| p.text.as_str()).collect();
    let signed = sign_all(&signer, &texts, threads);
    let exact = if policy.mode != ClosureMode::V0 {
        Some(build_exact_corpus(
            &texts,
            &signed,
            &company_ids,
            policy.boilerplate_employer_df,
            threads,
        )?)
    } else {
        None
    };
    let mut near = near_closure(
        &signed,
        exact.as_ref(),
        &company_ids,
        &initial_train,
        policy,
        threads,
    );
    let sha_links = union_equal(
        &mut near.parent,
        postings.iter().map(|p| p.description_sha256.as_str()),
    );
    let url_links = union_equal(&mut near.parent, postings.iter().map(|p| p.url.trim()));
    mark_link_direct(
        &mut near.direct_non_train,
        &initial_train,
        postings.iter().map(|p| p.description_sha256.as_str()),
    );
    mark_link_direct(
        &mut near.direct_non_train,
        &initial_train,
        postings.iter().map(|p| p.url.trim()),
    );
    let mut best = splits.clone();
    for (i, split) in splits.iter().enumerate() {
        let root = find(&mut near.parent, i);
        if rank(split) > rank(best[root]) {
            best[root] = split;
        }
    }
    let mut report = ClosureReport {
        policy: policy.clone(),
        postings: postings.len() as u64,
        edges_jaccard: near.edges_jaccard,
        edges_containment_only: near.edges_containment_only,
        edges_same_employer: near.edges_same_employer,
        edges_cross_employer: near.edges_cross_employer,
        sha_links,
        url_links,
        ..ClosureReport::default()
    };
    let bump = |m: &mut BTreeMap<String, u64>, k: String| *m.entry(k).or_default() += 1;
    let mut sizes: HashMap<usize, u64> = HashMap::new();
    let mut out = Vec::with_capacity(postings.len());
    let mut cluster = Vec::with_capacity(postings.len());
    for i in 0..postings.len() {
        let root = find(&mut near.parent, i);
        cluster.push(root);
        *sizes.entry(root).or_default() += 1;
        let cluster = best[root];
        bump(&mut report.before, splits[i].to_owned());
        bump(&mut report.cluster_split, cluster.to_owned());
        if splits[i] == "train" {
            report.initially_train += 1;
            if cluster != "train" {
                report.moved_out_of_train += 1;
                if near.direct_non_train[i] {
                    report.moved_out_of_train_direct += 1;
                } else {
                    report.moved_out_of_train_chain_only += 1;
                }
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
    /// The fingerprint file's entry count, for a report.
    pub door_entries: usize,
    /// What the closure did.
    pub closure: ClosureReport,
    /// [`Assignment::cluster`], in input order.
    pub cluster: Vec<usize>,
}

/// Train admission. The fingerprint file is loaded first: missing, empty, or corrupt returns an
/// error and admits nothing. A near-duplicate of a held-out signature is not a train row even
/// when the time and employer rules would have placed it there.
pub fn admit_train(
    freeze_path: &Path,
    signatures_path: &Path,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
) -> Result<Admission, String> {
    let freeze = load_freeze(freeze_path)?;
    admit_train_with_policy(
        freeze_path,
        signatures_path,
        owner_keys,
        postings,
        &freeze.closure_policy,
    )
}

/// [`admit_train`] using an explicit [`ClosurePolicy`].
pub fn admit_train_with_policy(
    freeze_path: &Path,
    signatures_path: &Path,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
    policy: &ClosurePolicy,
) -> Result<Admission, String> {
    let door = PostingDoor::load(signatures_path)?;
    let assignment = assign_with_policy(freeze_path, door.seed(), owner_keys, postings, policy)?;
    let mut train = Vec::new();
    let mut door_refused = Vec::new();
    for (posting, place) in postings.iter().zip(&assignment.placements) {
        if place.split != "train" {
            continue;
        }
        match door.check(&posting.key, &posting.text) {
            Ok(()) => train.push(posting.key.clone()),
            Err(r) => door_refused.push((posting.key.clone(), r.kind())),
        }
    }
    Ok(Admission {
        placements: assignment.placements,
        train,
        door_refused,
        door_entries: door.len(),
        closure: assignment.report,
        cluster: assignment.cluster,
    })
}

/// One description version of a key, as the snapshot carries it.
#[derive(Clone, Debug)]
pub struct Version {
    pub key: String,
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

/// The amendment's version door. `placements` is every key's placement (from [`admit_train`]);
/// `versions` every description version of every placed key. Train keys are checked against
/// every version outside train, val keys against every held-out version (a key in
/// [`SPLIT_UNSIGNABLE`] counts as held out for both). Never reassigns a key.
pub fn version_door(
    door: &PostingDoor,
    placements: &[Placement],
    versions: &[Version],
    threads: usize,
) -> Result<VersionDoor, String> {
    let companies = HashMap::new();
    version_door_with_policy(
        door,
        placements,
        versions,
        &companies,
        &ClosurePolicy::default(),
        threads,
    )
}

/// [`version_door`] enforcing the given [`ClosurePolicy`]. `companies` maps posting keys to their
/// employer names (normalized internally) so `V2` and `V2SameEmployerKept` apply the same
/// boilerplate-aware and employer-scoped rules as `near_closure`. Never drops a held-out key.
pub fn version_door_with_policy(
    door: &PostingDoor,
    placements: &[Placement],
    versions: &[Version],
    companies: &HashMap<String, String>,
    policy: &ClosurePolicy,
    threads: usize,
) -> Result<VersionDoor, String> {
    policy.validate()?;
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
    let signed = sign_all(&signer, &texts, threads);
    let company_ids = normalized_company_ids(
        versions
            .iter()
            .map(|v| companies.get(&v.key).map_or("", String::as_str)),
    );
    let exact = if policy.mode != ClosureMode::V0 {
        Some(build_exact_corpus(
            &texts,
            &signed,
            &company_ids,
            policy.boilerplate_employer_df,
            threads,
        )?)
    } else {
        None
    };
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
    // Each checked version's first failure, in the order door, sha, near-duplicate, unsignable.
    let failures: Vec<(usize, &'static str)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (checked, signed, sides) = (&checked, &signed, &sides);
                let (outside_train, held) = (&outside_train, &held);
                let (held_shas, outside_train_shas) = (&held_shas, &outside_train_shas);
                let (exact, company_ids) = (exact.as_ref(), &company_ids);
                scope.spawn(move || {
                    let mut out = Vec::new();
                    for &i in checked.iter().skip(t).step_by(threads) {
                        let v = &versions[i];
                        let train = sides[i] == Side::Train;
                        let reason = if train {
                            if let Err(r) = door.check(&v.key, &v.text) {
                                Some(match r.kind() {
                                    "held_out_key" => "door_held_out_key",
                                    "near_duplicate_of_held_out" => "door_near_duplicate",
                                    _ => "door_unscannable",
                                })
                            } else if outside_train_shas.contains(v.sha256.as_str()) {
                                Some("sha_match_outside_train")
                            } else if near_any(signed, exact, company_ids, policy, i, outside_train)
                            {
                                Some("near_duplicate_outside_train")
                            } else {
                                None
                            }
                        } else if held_shas.contains(v.sha256.as_str()) {
                            Some("sha_match_held_out")
                        } else if signed.failed[i].is_some() {
                            Some("version_unsignable")
                        } else if near_any(signed, exact, company_ids, policy, i, held) {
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

fn near_any(
    signed: &Signed,
    exact: Option<&ExactCorpus>,
    company_ids: &[u32],
    policy: &ClosurePolicy,
    i: usize,
    against: &[usize],
) -> bool {
    if signed.counts[i] == 0 {
        return false;
    }
    against
        .iter()
        .any(|&j| pair_hit(signed, exact, company_ids, policy, i, j).is_some())
}

/// The thread count [`version_door`] and [`assign`] use for `n` items.
pub fn default_threads(n: usize) -> usize {
    thread_count(n)
}

#[cfg(test)]
#[path = "job_split_tests.rs"]
mod tests;
