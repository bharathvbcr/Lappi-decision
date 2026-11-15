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

use crate::posting_door::{self, Hit, NUM_PERM, OwnedSigner, PostingDoor};
use crate::sha256::sha256_hex;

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

/// Salt and cutoff read from the freeze file.
#[derive(Clone, Debug)]
pub struct Freeze {
    pub salt: String,
    pub time_cutoff: String,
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

/// Every near-duplicate edge, as a union-find parent array, with the edges counted by which half
/// of the rule they met. Row `i` is checked against every `j > i`, so every pair is checked
/// exactly once whatever the thread count; rows are dealt to threads round-robin so each thread
/// gets a similar share of pairs.
fn near_closure(signed: &Signed, threads: usize) -> (Vec<usize>, u64, u64) {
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
                                match posting_door::hit_kind(m, left, k, signed.sig(j)) {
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
    /// Near-duplicate pairs at Jaccard >= 0.8.
    pub edges_jaccard: u64,
    /// Near-duplicate pairs below the Jaccard threshold that meet the containment half.
    pub edges_containment_only: u64,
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
        json!({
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

/// [`assign`] on exactly `threads` threads; nothing it returns depends on the count.
pub fn assign_with_threads(
    freeze_path: &Path,
    door_seed: u64,
    owner_keys: &HashSet<String>,
    postings: &[JobPosting],
    threads: usize,
) -> Result<Assignment, String> {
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
        splits.push(initial(posting, &freeze, owner_keys, bucket));
    }
    let signer = OwnedSigner::from_seed(door_seed)?;
    let texts: Vec<&str> = postings.iter().map(|p| p.text.as_str()).collect();
    let signed = sign_all(&signer, &texts, threads);
    let (mut parent, edges_jaccard, edges_containment_only) = near_closure(&signed, threads);
    let sha_links = union_equal(
        &mut parent,
        postings.iter().map(|p| p.description_sha256.as_str()),
    );
    let url_links = union_equal(&mut parent, postings.iter().map(|p| p.url.trim()));
    let mut best = splits.clone();
    for (i, split) in splits.iter().enumerate() {
        let root = find(&mut parent, i);
        if rank(split) > rank(best[root]) {
            best[root] = split;
        }
    }
    let mut report = ClosureReport {
        postings: postings.len() as u64,
        edges_jaccard,
        edges_containment_only,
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
    let door = PostingDoor::load(signatures_path)?;
    let assignment = assign(freeze_path, door.seed(), owner_keys, postings)?;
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
                            } else if near_any(signed, i, outside_train) {
                                Some("near_duplicate_outside_train")
                            } else {
                                None
                            }
                        } else if held_shas.contains(v.sha256.as_str()) {
                            Some("sha_match_held_out")
                        } else if signed.failed[i].is_some() {
                            Some("version_unsignable")
                        } else if near_any(signed, i, held) {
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

fn near_any(signed: &Signed, i: usize, against: &[usize]) -> bool {
    let m = signed.counts[i];
    if m == 0 {
        return false;
    }
    let left = signed.sig(i);
    against
        .iter()
        .any(|&j| posting_door::either_way_hit(m, left, signed.counts[j], signed.sig(j)))
}

/// The thread count [`version_door`] and [`assign`] use for `n` items.
pub fn default_threads(n: usize) -> usize {
    thread_count(n)
}

#[cfg(test)]
#[path = "job_split_tests.rs"]
mod tests;
