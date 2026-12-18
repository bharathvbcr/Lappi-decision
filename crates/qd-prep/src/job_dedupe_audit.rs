//! **`qd-prep job-dedupe-audit`**: why the 2026-11-09 job split's repost closure moved 23,398 of
//! 30,564 initially-train postings out of train, measured on the frozen snapshot's text and the
//! frozen placements (`campaign/job-data-v2-dedupe-audit-prereg.json`).
//!
//! The frozen rule ([`job_split::assign`]) joins two postings when the MinHash estimate says
//! Jaccard >= 0.8, or that one contains at least half of the other's distinct 8-grams, and then
//! takes the transitive closure. This audit re-runs that rule (V0) and must reproduce the frozen
//! placements exactly, or it refuses to report. On the same candidate pairs it then computes the
//! exact 8-gram figures, and the containment over non-boilerplate 8-grams only. A boilerplate
//! 8-gram is one that occurs in postings of at least `T` distinct employers
//! ([`BOILERPLATE_T`]). Each variant's closure is reported beside V0's.
//!
//! **What is read.** Posting text, company and URL from the frozen snapshot, and the split
//! directory's `placements.jsonl` and `report.json` (pinned by sha256). No teacher reading,
//! annotation, label, slot value or class is read. `report.json` is counts only. The audit
//! sample holds posting keys and texts, held-out ones among them, so the output directory must
//! carry a held-out marker.
//!
//! **What it does not establish.** V1 and V2 are judged on V0's candidate pairs only, so they
//! can only remove V0 edges: a pair the frozen estimator missed stays missed. Whether a removed
//! edge was a real repost is the blind audit's question, not this module's.

use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::path::Path;

use serde_json::{Value, json};

use crate::blake2b::Keyed;
use crate::containment::word_ngrams;
use crate::files;
use crate::heldout::check_held_out_path;
use crate::job_pairs;
use crate::job_split;
use crate::posting_door::{
    self, CONTAINMENT_THRESHOLD, Hit, JACCARD_THRESHOLD, NGRAM_N, NUM_PERM, OwnedSigner,
};
use crate::sha256::sha256_hex;

/// The frozen split report this audit reads (ledger row `job-model-j2-split`).
pub const FROZEN_SPLIT_REPORT_SHA256: &str =
    "fd3e9d92d6e15f78ea0d20df98e2416e254b8eb5ebb6e3ab0827e934cc6b7807";
/// Boilerplate thresholds: an 8-gram that occurs in postings of at least `T` distinct employers.
/// The pre-registration names T = 5 the primary ([`PRIMARY_T`]); 3 and 20 are sensitivity only.
pub const BOILERPLATE_T: [u32; 3] = [3, 5, 20];
/// Index of the primary threshold in [`BOILERPLATE_T`].
pub const PRIMARY_T: usize = 1;
/// The audit draw's seed (pre-registered).
pub const AUDIT_SEED: u64 = 20261112;
/// Removed pairs drawn per employer stratum, and control pairs drawn.
pub const REMOVED_PER_STRATUM: usize = 20;
pub const CONTROL_PAIRS: usize = 20;
/// Variant names, in the order of [`variant_edges`]' output.
pub const VARIANTS: [&str; 7] = [
    "V0",
    "V1",
    "V2_T3",
    "V2_T5",
    "V2_T20",
    "V2_T5_same_employer_kept",
    "V3",
];
const V0: usize = 0;
const V1: usize = 1;
const V2_PRIMARY: usize = 2 + PRIMARY_T;

const MAX_PLACEMENTS_BYTES: u64 = 64 << 20;
const MAX_REPORT_BYTES: u64 = 16 << 20;
const MAX_THREADS: usize = 8;

/// The number of thresholds in [`BOILERPLATE_T`] that `df` reaches. A gram is non-boilerplate at
/// threshold index `t` exactly when its class is at most `t`.
pub fn df_class(df: u32) -> u8 {
    BOILERPLATE_T.iter().filter(|&&t| df >= t).count() as u8
}

/// One posting's distinct 8-grams (sorted), each gram's [`df_class`], and how many grams are
/// non-boilerplate at each threshold.
#[derive(Clone, Debug, Default)]
pub struct Grams {
    pub grams: Vec<u64>,
    pub class: Vec<u8>,
    pub free: [u32; 3],
}

impl Grams {
    /// Builds the class vector and free counts from a document-frequency lookup.
    pub fn classify(grams: Vec<u64>, df: impl Fn(u64) -> u32) -> Self {
        let class: Vec<u8> = grams.iter().map(|&g| df_class(df(g))).collect();
        let mut free = [0u32; 3];
        for &c in &class {
            for (t, slot) in free.iter_mut().enumerate() {
                if usize::from(c) <= t {
                    *slot += 1;
                }
            }
        }
        Self { grams, class, free }
    }
}

/// The exact figures for one candidate pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairFacts {
    pub kind: Hit,
    pub same_employer: bool,
    pub shared: u64,
    pub exact_jaccard: f64,
    /// Shared distinct 8-grams over the smaller set: the frozen rule's containment, either way.
    pub exact_containment: f64,
    /// The same over non-boilerplate 8-grams only, per threshold; 0 when either side has none.
    pub free_containment: [f64; 3],
    /// The larger 8-gram set's size over the smaller's.
    pub size_ratio: f64,
}

/// Exact figures for a pair from both sides' grams. Classes are global, so `a`'s are used.
pub fn pair_facts(a: &Grams, b: &Grams, kind: Hit, same_employer: bool) -> PairFacts {
    let (mut i, mut j) = (0, 0);
    let mut shared = 0u64;
    let mut shared_free = [0u64; 3];
    while i < a.grams.len() && j < b.grams.len() {
        match a.grams[i].cmp(&b.grams[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                let c = usize::from(a.class[i]);
                for (t, slot) in shared_free.iter_mut().enumerate() {
                    if c <= t {
                        *slot += 1;
                    }
                }
                i += 1;
                j += 1;
            }
        }
    }
    let (m, k) = (a.grams.len() as u64, b.grams.len() as u64);
    let lo = m.min(k).max(1);
    let union = (m + k - shared).max(1);
    let mut free_containment = [0.0; 3];
    for (t, slot) in free_containment.iter_mut().enumerate() {
        let lo_free = u64::from(a.free[t].min(b.free[t]));
        if lo_free > 0 {
            *slot = shared_free[t] as f64 / lo_free as f64;
        }
    }
    PairFacts {
        kind,
        same_employer,
        shared,
        exact_jaccard: shared as f64 / union as f64,
        exact_containment: shared as f64 / lo as f64,
        free_containment,
        size_ratio: m.max(k) as f64 / lo as f64,
    }
}

/// Whether a V0 candidate pair is an edge under each variant, in [`VARIANTS`] order.
pub fn variant_edges(f: &PairFacts) -> [bool; 7] {
    let jac = f.exact_jaccard >= JACCARD_THRESHOLD;
    let v1 = jac || f.exact_containment >= CONTAINMENT_THRESHOLD;
    let v2 = |t: usize| jac || f.free_containment[t] >= CONTAINMENT_THRESHOLD;
    [
        true,
        v1,
        v2(0),
        v2(1),
        v2(2),
        v2(PRIMARY_T) || (f.same_employer && v1),
        f.kind == Hit::Jaccard,
    ]
}

fn ratio_bucket(r: f64) -> &'static str {
    match r {
        x if x < 2.0 => "1-2",
        x if x < 4.0 => "2-4",
        x if x < 16.0 => "4-16",
        x if x < 64.0 => "16-64",
        _ => "64+",
    }
}

fn tenth(x: f64) -> u8 {
    ((x * 10.0).floor() as i64).clamp(0, 10) as u8
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The draw score of pair (i, j): the pairs with the smallest scores are drawn.
fn draw_score(i: usize, j: usize) -> u64 {
    splitmix(AUDIT_SEED ^ splitmix(((i as u64) << 32) | j as u64))
}

/// Keeps the `cap` smallest-scored pairs.
#[derive(Default)]
struct Draw {
    cap: usize,
    heap: BinaryHeap<(u64, usize, usize)>,
    seen: u64,
}

impl Draw {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            ..Self::default()
        }
    }
    fn offer(&mut self, i: usize, j: usize) {
        self.seen += 1;
        let item = (draw_score(i, j), i, j);
        if self.heap.len() < self.cap {
            self.heap.push(item);
        } else if self.heap.peek().is_some_and(|top| item < *top) {
            self.heap.pop();
            self.heap.push(item);
        }
    }
    fn merge(parts: Vec<Draw>, cap: usize) -> (Vec<(usize, usize)>, u64) {
        let seen = parts.iter().map(|d| d.seen).sum();
        let mut all: Vec<(u64, usize, usize)> =
            parts.into_iter().flat_map(|d| d.heap.into_vec()).collect();
        all.sort_unstable();
        all.truncate(cap);
        (all.into_iter().map(|(_, i, j)| (i, j)).collect(), seen)
    }
}

/// Edge counts by (kind, employer, size ratio, exact containment tenth, primary free tenth).
type Hist = HashMap<(bool, bool, &'static str, u8, u8), u64>;

struct Local {
    parents: Vec<Vec<usize>>,
    edges: [u64; 7],
    v0_by_kind: [u64; 2],
    hist: Hist,
    direct: [Vec<bool>; 2],
    no_free_pairs: u64,
    removed_same: Draw,
    removed_cross: Draw,
    control: Draw,
    v1_removed_same: Draw,
    v1_removed_cross: Draw,
    v1_control: Draw,
}

struct Corpus {
    grams: Vec<Grams>,
    counts: Vec<u64>,
    sigs: Vec<u64>,
    company: Vec<u32>,
    train: Vec<bool>,
}

impl Corpus {
    fn sig(&self, i: usize) -> &[u64] {
        &self.sigs[i * NUM_PERM..(i + 1) * NUM_PERM]
    }
}

fn pair_loop(c: &Corpus, threads: usize) -> Vec<Local> {
    let n = c.counts.len();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut l = Local {
                        parents: (0..VARIANTS.len()).map(|_| (0..n).collect()).collect(),
                        edges: [0; 7],
                        v0_by_kind: [0; 2],
                        hist: Hist::new(),
                        direct: [vec![false; n], vec![false; n]],
                        no_free_pairs: 0,
                        removed_same: Draw::new(REMOVED_PER_STRATUM),
                        removed_cross: Draw::new(REMOVED_PER_STRATUM),
                        control: Draw::new(CONTROL_PAIRS),
                        v1_removed_same: Draw::new(REMOVED_PER_STRATUM),
                        v1_removed_cross: Draw::new(REMOVED_PER_STRATUM),
                        v1_control: Draw::new(CONTROL_PAIRS),
                    };
                    let mut i = t;
                    while i < n {
                        let m = c.counts[i];
                        if m > 0 {
                            let left = c.sig(i);
                            for j in (i + 1)..n {
                                let k = c.counts[j];
                                if k == 0 {
                                    continue;
                                }
                                let Some(kind) = posting_door::hit_kind(m, left, k, c.sig(j))
                                else {
                                    continue;
                                };
                                let same = c.company[i] == c.company[j];
                                let f = pair_facts(&c.grams[i], &c.grams[j], kind, same);
                                let on = variant_edges(&f);
                                if f.free_containment[PRIMARY_T] == 0.0
                                    && (c.grams[i].free[PRIMARY_T] == 0
                                        || c.grams[j].free[PRIMARY_T] == 0)
                                {
                                    l.no_free_pairs += 1;
                                }
                                l.v0_by_kind[usize::from(kind == Hit::ContainmentOnly)] += 1;
                                *l.hist
                                    .entry((
                                        kind == Hit::Jaccard,
                                        same,
                                        ratio_bucket(f.size_ratio),
                                        tenth(f.exact_containment),
                                        tenth(f.free_containment[PRIMARY_T]),
                                    ))
                                    .or_default() += 1;
                                for (v, &edge) in on.iter().enumerate() {
                                    if edge {
                                        l.edges[v] += 1;
                                        job_split::union(&mut l.parents[v], i, j);
                                    }
                                }
                                for (slot, v) in [(0, V0), (1, V2_PRIMARY)] {
                                    if on[v] && c.train[i] != c.train[j] {
                                        let tr = if c.train[i] { i } else { j };
                                        l.direct[slot][tr] = true;
                                    }
                                }
                                if !on[V2_PRIMARY] {
                                    if same {
                                        l.removed_same.offer(i, j);
                                    } else {
                                        l.removed_cross.offer(i, j);
                                    }
                                } else {
                                    l.control.offer(i, j);
                                }
                                if !on[V1] {
                                    if same {
                                        l.v1_removed_same.offer(i, j);
                                    } else {
                                        l.v1_removed_cross.offer(i, j);
                                    }
                                } else {
                                    l.v1_control.offer(i, j);
                                }
                            }
                        }
                        i += threads;
                    }
                    l
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("an audit thread panicked"))
            .collect()
    })
}

/// One variant's closure, counted.
fn closure_report(
    parent: &mut [usize],
    initial: &[&str],
    train: &[bool],
    direct: Option<&[bool]>,
) -> (Value, Vec<&'static str>) {
    let n = parent.len();
    let mut best: Vec<&str> = initial.to_vec();
    for (i, &split) in initial.iter().enumerate().take(n) {
        let root = job_split::find(parent, i);
        if job_split::rank(split) > job_split::rank(best[root]) {
            best[root] = split;
        }
    }
    let mut cluster_split: BTreeMap<&str, u64> = BTreeMap::new();
    let mut sizes: HashMap<usize, u64> = HashMap::new();
    let (mut initially_train, mut moved, mut moved_direct) = (0u64, 0u64, 0u64);
    let mut closed = Vec::with_capacity(n);
    for i in 0..n {
        let root = job_split::find(parent, i);
        *sizes.entry(root).or_default() += 1;
        let split = split_name(best[root]);
        *cluster_split.entry(split).or_default() += 1;
        closed.push(split);
        if train[i] {
            initially_train += 1;
            if split != "train" {
                moved += 1;
                if direct.is_some_and(|d| d[i]) {
                    moved_direct += 1;
                }
            }
        }
    }
    let mut components: BTreeMap<String, u64> = BTreeMap::new();
    let mut largest = 0;
    for s in sizes.values() {
        *components.entry(job_split::size_bucket(*s)).or_default() += 1;
        largest = largest.max(*s);
    }
    let mut v = json!({
        "cluster_split": cluster_split,
        "initially_train": initially_train,
        "moved_out_of_train": moved,
        "largest_component": largest,
        "component_sizes": components,
    });
    if direct.is_some() {
        v["moved_with_a_direct_edge_or_link_to_a_non_train_posting"] = json!(moved_direct);
        v["moved_by_a_chain_only"] = json!(moved - moved_direct);
    }
    (v, closed)
}

fn split_name(s: &str) -> &'static str {
    match s {
        "heldout_owner" => "heldout_owner",
        "test_employer" => "test_employer",
        "test_time" => "test_time",
        "val" => "val",
        _ => "train",
    }
}

/// Marks train postings that share a non-empty value with a non-train posting.
fn mark_link_direct<'a>(
    direct: &mut [bool],
    train: &[bool],
    values: impl Iterator<Item = &'a str>,
) {
    let mut groups: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, v) in values.enumerate() {
        if !v.is_empty() {
            groups.entry(v).or_default().push(i);
        }
    }
    for members in groups.values() {
        if members.iter().any(|&i| !train[i]) {
            for &i in members {
                if train[i] {
                    direct[i] = true;
                }
            }
        }
    }
}

/// The inputs of `qd-prep job-dedupe-audit`.
pub struct Inputs<'a> {
    pub snapshot: &'a Path,
    pub freeze: &'a Path,
    pub split_dir: &'a Path,
    pub out_dir: &'a Path,
}

fn read_placements(bytes: &[u8]) -> Result<HashMap<String, (String, String)>, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("placements: {e}"))?;
    let mut out = HashMap::new();
    for (n, line) in text.lines().enumerate() {
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("placements line {}: {e}", n + 1))?;
        let get = |k: &str| {
            v[k].as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("placements line {}: no {k}", n + 1))
        };
        let key = get("posting_key")?;
        if out
            .insert(key.clone(), (get("initial")?, get("split")?))
            .is_some()
        {
            return Err(format!("placements line {}: a repeated key", n + 1));
        }
    }
    Ok(out)
}

fn write_ro(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    files::write_new_file(path, bytes)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o444))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// `qd-prep job-dedupe-audit`. Writes `report.json` (counts only) and the blind audit files
/// under `out_dir`, which must carry a held-out marker. Refuses unless V0 reproduces the frozen
/// placements exactly.
pub fn run(io: &Inputs<'_>) -> Result<String, String> {
    check_held_out_path(io.out_dir)
        .map_err(|e| format!("--out-dir holds held-out keys and texts: {e}"))?;
    let report_bytes = files::read_bounded(
        &io.split_dir.join("report.json"),
        MAX_REPORT_BYTES,
        "split report.json",
    )?;
    let report_sha = sha256_hex(&report_bytes);
    if report_sha != FROZEN_SPLIT_REPORT_SHA256 {
        return Err(format!(
            "split report.json hashes to {report_sha}, not the frozen {FROZEN_SPLIT_REPORT_SHA256}"
        ));
    }
    let frozen: Value =
        serde_json::from_slice(&report_bytes).map_err(|e| format!("split report.json: {e}"))?;
    let placements_bytes = files::read_bounded(
        &io.split_dir.join("placements.jsonl"),
        MAX_PLACEMENTS_BYTES,
        "placements.jsonl",
    )?;
    let placements_sha = sha256_hex(&placements_bytes);
    if frozen["placements_sha256"].as_str() != Some(placements_sha.as_str()) {
        return Err(format!(
            "placements.jsonl hashes to {placements_sha}, not the report's placements_sha256"
        ));
    }
    let placements = read_placements(&placements_bytes)?;
    drop(placements_bytes);

    let facts = job_pairs::freeze_facts(io.freeze)?;
    let (snapshot, snapshot_sha) = job_pairs::frozen_snapshot(io.snapshot, &facts)?;
    let postings = job_pairs::read_postings_checked(&snapshot, &facts)?;
    drop(snapshot);
    let units = &postings.units;
    let n = units.len();
    if placements.len() != n {
        return Err(format!(
            "{} placements for {n} postings; the split is not this snapshot's",
            placements.len()
        ));
    }
    let mut initial: Vec<&str> = Vec::with_capacity(n);
    let mut frozen_split: Vec<&str> = Vec::with_capacity(n);
    for u in units {
        let (ini, sp) = placements
            .get(&u.key)
            .ok_or_else(|| "a snapshot posting has no placement".to_owned())?;
        initial.push(ini.as_str());
        frozen_split.push(sp.as_str());
    }
    let train: Vec<bool> = initial.iter().map(|s| *s == "train").collect();

    // Sign and gram every posting exactly as the door does.
    let threads = std::thread::available_parallelism()
        .map_or(1, |p| p.get())
        .clamp(1, MAX_THREADS);
    let signer = OwnedSigner::from_seed(job_pairs::DOOR_SEED)?;
    let hasher = Keyed::new(&[], 8)?;
    let mut counts = vec![0u64; n];
    let mut sigs = vec![0u64; n * NUM_PERM];
    let mut raw: Vec<Vec<u64>> = vec![Vec::new(); n];
    let mut unsignable = 0u64;
    let chunk = n.div_ceil(threads).max(1);
    let failures: Vec<Result<u64, String>> = std::thread::scope(|scope| {
        let parts = units
            .chunks(chunk)
            .zip(counts.chunks_mut(chunk))
            .zip(sigs.chunks_mut(chunk * NUM_PERM))
            .zip(raw.chunks_mut(chunk));
        let handles: Vec<_> = parts
            .map(|(((rows, counts), sigs), raw)| {
                let (signer, hasher) = (&signer, &hasher);
                scope.spawn(move || -> Result<u64, String> {
                    let mut bad = 0;
                    for (i, u) in rows.iter().enumerate() {
                        match signer.sign(&u.text) {
                            Ok(Some((m, sig))) => {
                                let grams = word_ngrams(&u.text, NGRAM_N, hasher)?;
                                if grams.len() as u64 != m {
                                    return Err("the door's gram count and the exact grams \
                                                differ; the audit would not be the door's rule"
                                        .to_owned());
                                }
                                counts[i] = m;
                                sigs[i * NUM_PERM..(i + 1) * NUM_PERM].copy_from_slice(&sig);
                                raw[i] = grams;
                            }
                            Ok(None) => {}
                            Err(_) => bad += 1,
                        }
                    }
                    Ok(bad)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a signing thread panicked"))
            .collect()
    });
    for f in failures {
        unsignable += f?;
    }

    // Employer document frequency of every gram.
    let mut company_id: HashMap<&str, u32> = HashMap::new();
    let company: Vec<u32> = units
        .iter()
        .map(|u| {
            let next = company_id.len() as u32;
            *company_id.entry(u.company.as_str()).or_insert(next)
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| company[i]);
    let mut df: HashMap<u64, (u32, u32)> = HashMap::new();
    for &i in &order {
        for &g in &raw[i] {
            let e = df.entry(g).or_insert((0, u32::MAX));
            if e.1 != company[i] {
                e.0 += 1;
                e.1 = company[i];
            }
        }
    }
    let mut occurrences_by_class = [0u64; 4];
    let mut distinct_by_class = [0u64; 4];
    for &(d, _) in df.values() {
        distinct_by_class[usize::from(df_class(d))] += 1;
    }
    let grams: Vec<Grams> = raw
        .into_iter()
        .map(|g| {
            let gr = Grams::classify(g, |x| df.get(&x).map_or(0, |e| e.0));
            for &c in &gr.class {
                occurrences_by_class[usize::from(c)] += 1;
            }
            gr
        })
        .collect();
    let distinct_grams = df.len();
    drop(df);
    let postings_without_free: Vec<u64> = (0..3)
        .map(|t| {
            grams
                .iter()
                .zip(&counts)
                .filter(|&(g, &m)| m > 0 && g.free[t] == 0)
                .count() as u64
        })
        .collect();

    let corpus = Corpus {
        grams,
        counts,
        sigs,
        company,
        train: train.clone(),
    };
    let locals = pair_loop(&corpus, threads);

    // Merge the threads.
    let mut parents: Vec<Vec<usize>> = (0..VARIANTS.len()).map(|_| (0..n).collect()).collect();
    let mut edges = [0u64; 7];
    let mut v0_by_kind = [0u64; 2];
    let mut hist = Hist::new();
    let mut direct = [vec![false; n], vec![false; n]];
    let mut no_free_pairs = 0u64;
    let mut draws: [Vec<Draw>; 6] = Default::default();
    for mut l in locals {
        for v in 0..VARIANTS.len() {
            edges[v] += l.edges[v];
            let local = &mut l.parents[v];
            for i in 0..n {
                let root = job_split::find(local, i);
                job_split::union(&mut parents[v], i, root);
            }
        }
        v0_by_kind[0] += l.v0_by_kind[0];
        v0_by_kind[1] += l.v0_by_kind[1];
        for (k, c) in l.hist {
            *hist.entry(k).or_default() += c;
        }
        for s in 0..2 {
            for i in 0..n {
                direct[s][i] |= l.direct[s][i];
            }
        }
        no_free_pairs += l.no_free_pairs;
        for (slot, d) in [
            l.removed_same,
            l.removed_cross,
            l.control,
            l.v1_removed_same,
            l.v1_removed_cross,
            l.v1_control,
        ]
        .into_iter()
        .enumerate()
        {
            draws[slot].push(d);
        }
    }
    let mut links = [0u64; 2];
    for parent in &mut parents {
        links[0] =
            job_split::union_equal(parent, units.iter().map(|p| p.description_sha256.as_str()));
        links[1] = job_split::union_equal(parent, units.iter().map(|p| p.url.trim()));
    }
    for d in &mut direct {
        mark_link_direct(
            d,
            &train,
            units.iter().map(|p| p.description_sha256.as_str()),
        );
        mark_link_direct(d, &train, units.iter().map(|p| p.url.trim()));
    }

    // V0 must be the frozen rule, posting for posting.
    let frozen_edges = &frozen["closure"]["edges"];
    if frozen_edges["jaccard"].as_u64() != Some(v0_by_kind[0])
        || frozen_edges["containment_only"].as_u64() != Some(v0_by_kind[1])
    {
        return Err(format!(
            "V0 found {} Jaccard and {} containment-only edges, not the frozen report's; the \
             audit is void",
            v0_by_kind[0], v0_by_kind[1]
        ));
    }
    let mut variants = serde_json::Map::new();
    let mut v0_closed: Vec<&'static str> = Vec::new();
    for (v, name) in VARIANTS.iter().enumerate() {
        let d = match v {
            V0 => Some(direct[0].as_slice()),
            V2_PRIMARY => Some(direct[1].as_slice()),
            _ => None,
        };
        let (mut rep, closed) = closure_report(&mut parents[v], &initial, &train, d);
        rep["edges"] = json!(edges[v]);
        variants.insert((*name).to_owned(), rep);
        if v == V0 {
            v0_closed = closed;
        }
    }
    let mismatches = v0_closed
        .iter()
        .zip(&frozen_split)
        .zip(&corpus.counts)
        .filter(|((c, f), _)| **f != job_split::SPLIT_UNSIGNABLE && *c != *f)
        .count();
    if mismatches > 0 {
        return Err(format!(
            "V0 places {mismatches} postings differently from the frozen placements; the audit \
             is void"
        ));
    }
    if variants["V0"]["cluster_split"] != frozen["closure"]["cluster_split"] {
        return Err(
            "V0's cluster_split differs from the frozen report's; the audit is void".into(),
        );
    }

    let mut edge_table: Vec<Value> = hist
        .into_iter()
        .map(|((jac, same, ratio, ec, fc), count)| {
            json!({"kind": if jac {"jaccard"} else {"containment_only"},
                   "employer": if same {"same"} else {"cross"},
                   "size_ratio": ratio, "exact_containment_tenth": ec,
                   "free_containment_t5_tenth": fc, "edges": count})
        })
        .collect();
    edge_table.sort_by_key(|v| v.to_string());

    let caps = [
        REMOVED_PER_STRATUM,
        REMOVED_PER_STRATUM,
        CONTROL_PAIRS,
        REMOVED_PER_STRATUM,
        REMOVED_PER_STRATUM,
        CONTROL_PAIRS,
    ];
    let names = [
        "removed_same_employer",
        "removed_cross_employer",
        "control",
        "removed_same_employer",
        "removed_cross_employer",
        "control",
    ];
    let mut drawn: Vec<(Vec<(usize, usize)>, u64)> = Vec::new();
    for (slot, parts) in draws.into_iter().enumerate() {
        drawn.push(Draw::merge(parts, caps[slot]));
    }

    let mut summary = String::new();
    files::write_new_dir(io.out_dir, |dir| {
        for (file, range) in [("v2_t5", 0..3), ("v1", 3..6)] {
            let mut pairs: Vec<(String, &str, usize, usize)> = Vec::new();
            for slot in range {
                for &(i, j) in &drawn[slot].0 {
                    let id = sha256_hex(
                        format!("{AUDIT_SEED}|{}|{}", units[i].key, units[j].key).as_bytes(),
                    );
                    pairs.push((id, names[slot], i, j));
                }
            }
            pairs.sort();
            let mut blind = String::new();
            let mut key = String::new();
            for (n, (_, set, i, j)) in pairs.iter().enumerate() {
                let pid = format!("{file}-{:02}", n + 1);
                let title = |x: usize| {
                    postings.versions[&units[x].key][&units[x].description_sha256]
                        .title
                        .clone()
                };
                blind.push_str(
                    &json!({"pair": pid,
                            "a": {"title": title(*i), "text": units[*i].text},
                            "b": {"title": title(*j), "text": units[*j].text}})
                    .to_string(),
                );
                blind.push('\n');
                // Only the exact figures go in the key; `kind` and `same_employer` are not read.
                let f = pair_facts(
                    &corpus.grams[*i],
                    &corpus.grams[*j],
                    Hit::ContainmentOnly,
                    false,
                );
                key.push_str(
                    &json!({"pair": pid, "set": set, "a": units[*i].key, "b": units[*j].key,
                            "a_initial": initial[*i], "b_initial": initial[*j],
                            "exact_jaccard": f.exact_jaccard,
                            "exact_containment": f.exact_containment,
                            "free_containment_t5": f.free_containment[PRIMARY_T],
                            "size_ratio": f.size_ratio})
                    .to_string(),
                );
                key.push('\n');
            }
            write_ro(
                &dir.join(format!("audit_{file}_pairs.jsonl")),
                blind.as_bytes(),
            )?;
            write_ro(&dir.join(format!("audit_{file}_key.jsonl")), key.as_bytes())?;
        }
        let report = json!({
            "format": "qd-job-dedupe-audit.v1",
            "prereg": "campaign/job-data-v2-dedupe-audit-prereg.json",
            "inputs": {"snapshot_sha256": snapshot_sha, "split_report_sha256": report_sha,
                       "placements_sha256": placements_sha, "door_seed": job_pairs::DOOR_SEED,
                       "ngram_n": NGRAM_N, "num_perm": NUM_PERM,
                       "boilerplate_t": BOILERPLATE_T, "primary_t": BOILERPLATE_T[PRIMARY_T],
                       "audit_seed": AUDIT_SEED},
            "postings": n,
            "unsignable": unsignable,
            "short_text": corpus.counts.iter().filter(|&&m| m == 0).count() as u64 - unsignable,
            "employers": company_id.len(),
            "grams": {"distinct": distinct_grams,
                      "distinct_by_employer_df_class": distinct_by_class,
                      "occurrences_by_employer_df_class": occurrences_by_class,
                      "df_classes": "0: under 3 employers, 1: 3-4, 2: 5-19, 3: 20 or more",
                      "postings_with_no_free_gram_by_t": postings_without_free},
            "v0_parity": {"edges_jaccard": v0_by_kind[0],
                          "edges_containment_only": v0_by_kind[1],
                          "placement_mismatches": 0,
                          "cluster_split_matches_frozen": true},
            "links": {"sha": links[0], "url": links[1]},
            "candidate_pairs_where_a_side_has_no_free_gram_t5": no_free_pairs,
            "variants": variants,
            "edge_table": edge_table,
            "audit_draw_population": {
                "v2_t5": {"removed_same_employer": drawn[0].1,
                          "removed_cross_employer": drawn[1].1, "control": drawn[2].1},
                "v1": {"removed_same_employer": drawn[3].1,
                       "removed_cross_employer": drawn[4].1, "control": drawn[5].1}},
            "note": "Counts only. V1 and V2 are judged on V0's candidate pairs only. Recovery is \
                     reported and is not a criterion of the pre-registered choice.",
        });
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        write_ro(&dir.join("report.json"), text.as_bytes())?;
        let moved = |v: &str| variants[v]["moved_out_of_train"].as_u64().unwrap_or(0);
        summary = format!(
            "job-dedupe-audit: V0 reproduces the frozen split; moved out of train: V0 {}, V1 {}, \
             V2_T5 {}, V3 {} (report {})",
            moved("V0"),
            moved("V1"),
            moved("V2_T5"),
            moved("V3"),
            sha256_hex(text.as_bytes())
        );
        Ok(())
    })?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(grams: &[u64], df: &[(u64, u32)]) -> Grams {
        let map: HashMap<u64, u32> = df.iter().copied().collect();
        let mut v = grams.to_vec();
        v.sort_unstable();
        Grams::classify(v, |x| map.get(&x).copied().unwrap_or(1))
    }

    #[test]
    fn df_class_counts_thresholds_reached() {
        assert_eq!(df_class(1), 0);
        assert_eq!(df_class(2), 0);
        assert_eq!(df_class(3), 1);
        assert_eq!(df_class(4), 1);
        assert_eq!(df_class(5), 2);
        assert_eq!(df_class(19), 2);
        assert_eq!(df_class(20), 3);
    }

    #[test]
    fn free_counts_follow_each_threshold() {
        let d = g(&[1, 2, 3, 4], &[(1, 1), (2, 3), (3, 5), (4, 40)]);
        assert_eq!(d.free, [1, 2, 3]);
    }

    /// Two postings from different employers whose only overlap is a boilerplate block (grams
    /// 100..160, seen at 40 employers) that is over half of the smaller one: the frozen rule and
    /// the exact rule join them, the boilerplate-free rule does not.
    #[test]
    fn shared_boilerplate_alone_is_an_edge_for_v1_but_not_v2() {
        let boiler: Vec<(u64, u32)> = (100..160).map(|x| (x, 40)).collect();
        let a_grams: Vec<u64> = (1..=40).chain(100..160).collect();
        let b_grams: Vec<u64> = (1000..1600).chain(100..160).collect();
        let a = g(&a_grams, &boiler);
        let b = g(&b_grams, &boiler);
        let f = pair_facts(&a, &b, Hit::ContainmentOnly, false);
        assert_eq!(f.shared, 60);
        assert!((f.exact_containment - 0.6).abs() < 1e-12);
        assert_eq!(f.free_containment[PRIMARY_T], 0.0);
        let on = variant_edges(&f);
        assert!(on[V0] && on[V1]);
        assert!(!on[V2_PRIMARY]);
        assert!(
            !on[5],
            "cross-employer, so the same-employer fallback adds nothing"
        );
        assert!(!on[6], "not a Jaccard hit");
    }

    /// The same boilerplate-only pair at one employer: V2 drops it, the fallback keeps it.
    #[test]
    fn same_employer_fallback_keeps_what_v1_keeps() {
        let boiler: Vec<(u64, u32)> = (100..160).map(|x| (x, 40)).collect();
        let a = g(&(1..=40).chain(100..160).collect::<Vec<_>>(), &boiler);
        let b = g(&(1000..1600).chain(100..160).collect::<Vec<_>>(), &boiler);
        let on = variant_edges(&pair_facts(&a, &b, Hit::ContainmentOnly, true));
        assert!(!on[V2_PRIMARY]);
        assert!(on[5]);
    }

    /// A reposted posting with a few words changed: an edge under every variant.
    #[test]
    fn a_repost_is_an_edge_everywhere() {
        let a = g(&(1..=500).collect::<Vec<_>>(), &[]);
        let b = g(&(5..=505).collect::<Vec<_>>(), &[]);
        let f = pair_facts(&a, &b, Hit::Jaccard, false);
        assert!(f.exact_jaccard >= JACCARD_THRESHOLD);
        assert!(variant_edges(&f).iter().all(|&e| e));
    }

    /// A short posting whose distinctive text sits inside a long one (the containment case the
    /// rule exists for) stays an edge after boilerplate is removed.
    #[test]
    fn real_containment_survives_boilerplate_removal() {
        let boiler: Vec<(u64, u32)> = (100..160).map(|x| (x, 40)).collect();
        let short = g(&(1..=80).chain(100..160).collect::<Vec<_>>(), &boiler);
        let long = g(
            &(1..=80)
                .chain(100..160)
                .chain(5000..9000)
                .collect::<Vec<_>>(),
            &boiler,
        );
        let f = pair_facts(&short, &long, Hit::ContainmentOnly, false);
        assert_eq!(f.free_containment[PRIMARY_T], 1.0);
        assert!(variant_edges(&f)[V2_PRIMARY]);
    }

    #[test]
    fn a_side_with_only_boilerplate_has_no_free_containment() {
        let boiler: Vec<(u64, u32)> = (100..160).map(|x| (x, 40)).collect();
        let a = g(&(100..160).collect::<Vec<_>>(), &boiler);
        let b = g(&(100..160).chain(1..50).collect::<Vec<_>>(), &boiler);
        let f = pair_facts(&a, &b, Hit::ContainmentOnly, false);
        assert_eq!(f.free_containment, [0.0; 3]);
        assert_eq!(f.exact_containment, 1.0);
    }

    #[test]
    fn the_draw_keeps_the_smallest_scores_whatever_the_thread_split() {
        let pairs: Vec<(usize, usize)> = (0..200).map(|i| (i, i + 1)).collect();
        let mut one = Draw::new(5);
        for &(i, j) in &pairs {
            one.offer(i, j);
        }
        let (a, _) = Draw::merge(vec![one], 5);
        let mut parts = vec![Draw::new(5), Draw::new(5), Draw::new(5)];
        for (n, &(i, j)) in pairs.iter().enumerate() {
            parts[n % 3].offer(i, j);
        }
        let (b, seen) = Draw::merge(parts, 5);
        assert_eq!(a, b);
        assert_eq!(seen, 200);
    }

    #[test]
    fn a_link_to_a_non_train_posting_marks_the_train_member() {
        let train = [true, false, true, true];
        let mut d = [false; 4];
        mark_link_direct(&mut d, &train, ["x", "x", "y", ""].into_iter());
        assert_eq!(d, [true, false, false, false]);
    }
}
