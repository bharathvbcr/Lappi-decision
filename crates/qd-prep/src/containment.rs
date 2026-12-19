//! `qd-prep containment`: the v5 decontamination scan (Fable's 2026-10-02 ruling, Q2 "The
//! rule, end to end"), as `qd_train.replay.decontaminate` defines it, with the COMPLETE pair
//! list.
//!
//! A source row hits a target row when it contains at least `threshold` of the target row's
//! word n-grams: `re.findall(r"\w+", text.lower())`, every run of `n` consecutive words joined
//! by one space, each hashed with `blake2b(digest_size=8)` ([`crate::pyunicode`] is Python's
//! `\w` and `lower()`; [`crate::blake2b`] its BLAKE2b). Containment is the count of the target
//! row's DISTINCT n-grams the source row also has, over the target row's distinct count, as a
//! float64 quotient compared with `>=` -- the oracle's `c / size[t] >= threshold`, bit for bit.
//!
//! What the oracle returns per call, this returns per SCAN (a source set against a target
//! set), so one request can carry the whole rule: train against every val row and every
//! held-out row, enforced or reported, and val against held-out, reported. The pair list is
//! every (source row, target row) at or over the threshold -- not the best target per row --
//! in the oracle's order: source sets in the order their first scan names them, each set's rows
//! by key (bytewise, which is Python's code-point order), then that source's scans in request
//! order, then target rows by key. `exclusions.txt` is the identity keys of the source rows
//! of every ENFORCED scan with a pair, byte-sorted, one per line, LF.
//!
//! Keys (i) exact identity/content equality and (iii) MinHash near-duplicates are the
//! splitter's (`qd_data.split`'s `identity_disjoint` and `near_duplicate_disjoint`, computed
//! with this crate's `minhash` and `lsh`); the request carries their tri-states and the
//! attestation repeats them, and it is clean only when both ran and passed.
//!
//! Request (`QDPCTIN1`), little-endian; `STR` is `len u32` then that many UTF-8 bytes:
//!
//! ```text
//! magic 8 | n u32 | threshold f64 | corpus STR (a JSON object, written into the attestation)
//!         | export STR (a JSON object: what the exporter left out and why, written beside it)
//!         | n_checks u32, per check: name STR, state u8 (0 not run, 1 ran and failed,
//!           2 ran and passed), detail STR
//!         | n_sets u32, per set: name STR
//!         | n_scans u32, per scan: source u32, target u32, enforced u8
//!         | n_rows u64, per row: set u32, key STR, identity_key STR, family STR, text STR
//! ```
//!
//! Output: a directory holding `pairs.tsv`, `exclusions.txt` and `attestation.json`
//! (version 2), written as `DIR.partial` and renamed, so it appears whole or not at all.
//!
//! **Same-family scope** (Fable's ruling of 2026-10-03, ratified by the human:
//! `AUDIT/finalize-2026-10-03/containment-scope-ruling-2026-10-03.md`). When the corpus object
//! names `decisions_pool_same_family_not_enforced` (a sorted list of family ids, which
//! `real_tokenizer_pipeline.corpus_identity` writes for a build that reads a general-decision
//! pool), a pair whose source and target rows are of the SAME family in that list is still
//! written to `pairs.tsv` but is not enforced: it excludes nothing and is not a remaining hit.
//! Those families share task templates and rule prose between rows, so word 8-gram containment
//! between two of their rows measures the template; their train/val hygiene is the pool's own
//! (group-keyed draw, exact content, near-duplicate disjointness). Every pair across families,
//! and every pair of a family not in the list, is enforced as before. The attestation counts
//! what the scope left unenforced (`same_family_not_enforced`), and names the scope in its rule.
//! The corpus object carries the list, so the build that applies `exclusions.txt` (which must
//! match the attestation's corpus exactly) carries the same scope or is refused.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;
use std::sync::Mutex;

use crate::blake2b::Keyed;
use crate::code_norm::{LEXICAL_NORM_RULE, LEXICAL_NORM_VERSION, normalize_code_lexical};
use crate::exact_short::{EXACT_SHORT_RULE, ShortTargets, code_tokens, token_kgrams};
use crate::pyunicode;
use crate::sha256::{Sha256, sha256_hex};
use crate::wire::Cursor;

pub const INPUT_MAGIC: &[u8; 8] = b"QDPCTIN2";
/// A full v5 request is every rendered train, val and held-out slot: a few GB of text.
pub const MAX_INPUT_BYTES: u64 = 32 << 30;
/// `qd_train.replay.MAX_ROWS_PER_SIDE`: rows per set.
pub const MAX_ROWS_PER_SET: u64 = 2_000_000;
/// The longest word n-gram accepted; the rule's is 8.
pub const MAX_N: u32 = 64;
/// Sets, scans and splitter checks per request: the rule has a handful of each.
pub const MAX_SETS: u32 = 64;
pub const MAX_CHECKS: u32 = 64;
/// One string's bytes; a rendered prompt is at most a few hundred kilobytes.
pub const MAX_STR_BYTES: u32 = 64 << 20;
pub const ATTESTATION_VERSION: u32 = 3;
pub const PAIRS_NAME: &str = "pairs.tsv";
pub const EXCLUSIONS_NAME: &str = "exclusions.txt";
pub const ATTESTATION_NAME: &str = "attestation.json";
pub const PAIRS_HEADER: &str = "source_set\tsource_key\tsource_identity_key\tsource_family\t\
                                target_set\ttarget_key\ttarget_family\tshared\ttarget_ngrams\n";
/// Source rows per work item.
const CHUNK_ROWS: usize = 256;

/// A splitter post-condition as the request states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckState {
    NotRun,
    Failed,
    Passed,
}

#[derive(Clone, Debug)]
pub struct Check {
    pub name: String,
    pub state: CheckState,
    pub detail: String,
}

#[derive(Clone, Copy, Debug)]
pub struct Scan {
    pub source: usize,
    pub target: usize,
    pub enforced: bool,
}

#[derive(Clone, Debug)]
pub struct Row<'b> {
    pub key: &'b str,
    pub identity: &'b str,
    pub family: &'b str,
    pub text: &'b str,
}

/// A parsed, validated request. Rows are grouped by set, each set's rows sorted by key.
#[derive(Debug)]
pub struct Request<'b> {
    pub n: usize,
    pub code_k: usize,
    pub threshold: f64,
    pub corpus: &'b str,
    pub export: &'b str,
    /// The corpus object's `decisions_pool_same_family_not_enforced`, or empty (module doc).
    pub same_family_not_enforced: Vec<String>,
    /// Whether the unified short-target and code k-gram tier ([`crate::exact_short`]) runs.
    /// Enabled by default for every parsed request, including pool builders and replay.
    pub exact_short: bool,
    pub checks: Vec<Check>,
    pub set_names: Vec<&'b str>,
    pub scans: Vec<Scan>,
    pub sets: Vec<Vec<Row<'b>>>,
}

fn take_str<'b>(c: &mut Cursor<'b>, what: &str) -> Result<&'b str, String> {
    let len = c.u32(what)?;
    if len > MAX_STR_BYTES {
        return Err(format!("{what}: {len} bytes; the bound is {MAX_STR_BYTES}"));
    }
    let range = c.take(len as usize, what)?;
    std::str::from_utf8(&c.buf[range]).map_err(|e| format!("{what} is not UTF-8: {e}"))
}

/// A name or key that will be a TSV field and a line of `exclusions.txt`.
fn field<'b>(s: &'b str, what: &str) -> Result<&'b str, String> {
    if s.is_empty() {
        return Err(format!("{what} is empty"));
    }
    if let Some(c) = s.chars().find(|c| matches!(c, '\t' | '\n' | '\r')) {
        return Err(format!(
            "{what} {s:?} holds {c:?}, which a TSV field or a line of exclusions.txt cannot"
        ));
    }
    Ok(s)
}

/// A string the attestation embeds as it came: one JSON object on one line, as Python's
/// `json.dumps` writes it (no raw control character, so no line break).
fn json_object<'b>(s: &'b str, what: &str) -> Result<&'b str, String> {
    if !(s.starts_with('{') && s.ends_with('}')) || s.chars().any(|ch| u32::from(ch) < 0x20) {
        return Err(format!(
            "{what} must be one JSON object on one line (json.dumps)"
        ));
    }
    Ok(s)
}

/// The corpus object's key naming the same-family scope (module doc).
pub const SAME_FAMILY_SCOPE_KEY: &str = "decisions_pool_same_family_not_enforced";

/// Per scoped family: the enforced scans' pairs the scope left unenforced, the (set, row) source
/// rows they hit, and the identity keys among those no enforced pair excluded.
type ScopeTally<'a> = (u64, HashSet<(usize, usize)>, HashSet<&'a str>);

/// The same-family scope the corpus object names: absent is no scope; present must be a
/// non-empty, byte-sorted, unique list of non-empty family ids, or the request is refused.
fn same_family_scope(corpus: &str) -> Result<Vec<String>, String> {
    let value: serde_json::Value =
        serde_json::from_str(corpus).map_err(|e| format!("corpus is not JSON: {e}"))?;
    let Some(scope) = value.get(SAME_FAMILY_SCOPE_KEY) else {
        return Ok(Vec::new());
    };
    let items = scope
        .as_array()
        .ok_or_else(|| format!("corpus {SAME_FAMILY_SCOPE_KEY} is not a list"))?;
    let mut families = Vec::with_capacity(items.len());
    for item in items {
        let family = item
            .as_str()
            .ok_or_else(|| format!("corpus {SAME_FAMILY_SCOPE_KEY} holds a non-string"))?;
        families.push(field(family, SAME_FAMILY_SCOPE_KEY)?.to_string());
    }
    if families.is_empty() {
        return Err(format!(
            "corpus {SAME_FAMILY_SCOPE_KEY} is empty: name no scope rather than an empty one"
        ));
    }
    if families
        .windows(2)
        .any(|w| w[0].as_bytes() >= w[1].as_bytes())
    {
        return Err(format!(
            "corpus {SAME_FAMILY_SCOPE_KEY} is not byte-sorted and unique"
        ));
    }
    Ok(families)
}

/// Parse and validate a request. Nothing is hashed until all of it has been read.
pub fn parse(buf: &[u8]) -> Result<Request<'_>, String> {
    if buf.len() as u64 > MAX_INPUT_BYTES {
        return Err(format!(
            "input is {} bytes; the bound is {MAX_INPUT_BYTES}",
            buf.len()
        ));
    }
    let mut c = Cursor::new(buf);
    let magic = c.take(8, "the magic")?;
    if &buf[magic] != INPUT_MAGIC {
        return Err(format!(
            "input does not start with {:?}",
            String::from_utf8_lossy(INPUT_MAGIC)
        ));
    }
    let n = c.u32("n")?;
    if !(1..=MAX_N).contains(&n) {
        return Err(format!("n {n} is outside 1..={MAX_N}"));
    }
    let code_k = c.u32("code_k")?;
    if !(1..=MAX_N).contains(&code_k) {
        return Err(format!("code_k {code_k} is outside 1..={MAX_N}"));
    }
    let raw = c.take(8, "threshold")?;
    let threshold = f64::from_le_bytes(buf[raw].try_into().map_err(|_| "threshold")?);
    // The oracle's own refusal: `not (0.0 < threshold <= 1.0)`.
    if !(threshold > 0.0 && threshold <= 1.0) {
        return Err(format!(
            "threshold {threshold} is not a containment test (0 < t <= 1)"
        ));
    }
    let corpus = json_object(take_str(&mut c, "corpus")?, "corpus")?;
    let same_family_not_enforced = same_family_scope(corpus)?;
    let export = json_object(take_str(&mut c, "export")?, "export")?;
    let n_checks = c.u32("n_checks")?;
    if n_checks > MAX_CHECKS {
        return Err(format!("{n_checks} checks; the bound is {MAX_CHECKS}"));
    }
    let mut checks = Vec::new();
    let mut check_names = HashSet::new();
    for _ in 0..n_checks {
        let name = field(take_str(&mut c, "check name")?, "check name")?;
        if !check_names.insert(name) {
            return Err(format!("check {name:?} is stated twice"));
        }
        let state = match c.take(1, "check state").map(|r| buf[r.start])? {
            0 => CheckState::NotRun,
            1 => CheckState::Failed,
            2 => CheckState::Passed,
            s => return Err(format!("check {name:?}: state {s} is not 0, 1 or 2")),
        };
        let detail = take_str(&mut c, "check detail")?;
        checks.push(Check {
            name: name.to_string(),
            state,
            detail: detail.to_string(),
        });
    }
    let n_sets = c.u32("n_sets")?;
    if n_sets == 0 || n_sets > MAX_SETS {
        return Err(format!("{n_sets} sets; 1..={MAX_SETS} are accepted"));
    }
    let mut set_names = Vec::new();
    for _ in 0..n_sets {
        let name = field(take_str(&mut c, "set name")?, "set name")?;
        if set_names.contains(&name) {
            return Err(format!("set {name:?} is named twice"));
        }
        set_names.push(name);
    }
    let n_scans = c.u32("n_scans")?;
    if n_scans == 0 || n_scans > MAX_SETS * MAX_SETS {
        return Err(format!(
            "{n_scans} scans: a decontamination against nothing is not a check"
        ));
    }
    let mut scans: Vec<Scan> = Vec::new();
    for _ in 0..n_scans {
        let source = c.u32("scan source")? as usize;
        let target = c.u32("scan target")? as usize;
        let enforced = match c.take(1, "scan enforced").map(|r| buf[r.start])? {
            0 => false,
            1 => true,
            e => return Err(format!("scan enforced flag {e} is not 0 or 1")),
        };
        if source >= set_names.len() || target >= set_names.len() || source == target {
            return Err(format!(
                "scan {source} -> {target} does not name two different sets of {}",
                set_names.len()
            ));
        }
        if scans
            .iter()
            .any(|s| s.source == source && s.target == target)
        {
            return Err(format!(
                "scan {} -> {} is stated twice",
                set_names[source], set_names[target]
            ));
        }
        scans.push(Scan {
            source,
            target,
            enforced,
        });
    }
    let enforced_sources: HashSet<usize> = scans
        .iter()
        .filter(|s| s.enforced)
        .map(|s| s.source)
        .collect();
    if enforced_sources.len() > 1 {
        return Err(
            "enforced scans name more than one source set; exclusions.txt excludes rows of one"
                .to_string(),
        );
    }
    let n_rows = c.u64("n_rows")?;
    if n_rows > MAX_ROWS_PER_SET * u64::from(n_sets) {
        return Err(format!(
            "{n_rows} rows; the bound is {MAX_ROWS_PER_SET} per set"
        ));
    }
    let mut sets: Vec<Vec<Row<'_>>> = vec![Vec::new(); set_names.len()];
    for _ in 0..n_rows {
        let set = c.u32("row set")? as usize;
        let key = field(take_str(&mut c, "row key")?, "row key")?;
        let identity = field(take_str(&mut c, "row identity_key")?, "row identity_key")?;
        let family = field(take_str(&mut c, "row family")?, "row family")?;
        let text = take_str(&mut c, "row text")?;
        let rows = sets
            .get_mut(set)
            .ok_or_else(|| format!("row {key:?} names set {set} of {}", set_names.len()))?;
        if rows.len() as u64 >= MAX_ROWS_PER_SET {
            return Err(format!(
                "set {:?} holds more than {MAX_ROWS_PER_SET} rows",
                set_names[set]
            ));
        }
        pyunicode::check_assigned(text).map_err(|e| format!("row {key:?}: {e}"))?;
        rows.push(Row {
            key,
            identity,
            family,
            text,
        });
    }
    if c.at != buf.len() {
        return Err(format!(
            "{} bytes follow the last of {n_rows} rows; refusing a file that is not exactly \
             what its header describes",
            buf.len() - c.at
        ));
    }
    for (rows, name) in sets.iter_mut().zip(&set_names) {
        rows.sort_by(|a, b| a.key.as_bytes().cmp(b.key.as_bytes()));
        if let Some(w) = rows.windows(2).find(|w| w[0].key == w[1].key) {
            return Err(format!("set {name:?} holds key {:?} twice", w[0].key));
        }
    }
    Ok(Request {
        n: n as usize,
        code_k: code_k as usize,
        threshold,
        corpus,
        export,
        same_family_not_enforced,
        exact_short: true,
        checks,
        set_names,
        scans,
        sets,
    })
}

/// A `u64` that is already a hash: `HashMap` keys pass straight through.
#[derive(Default)]
struct PassThrough(u64);

impl Hasher for PassThrough {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}

type GramMap<V> = HashMap<u64, V, BuildHasherDefault<PassThrough>>;

/// Code-aware n-grams of `text`: strips unified-diff markers and comments, keeps operators and
/// punctuation tokens for code inputs, and falls back to lowercased Unicode `\w+` words for prose
/// so prose punctuation variations do not drop n-gram recall. Returns distinct sorted 64-bit
/// BLAKE2b digests.
pub fn word_ngrams(text: &str, n: usize, hasher: &Keyed) -> Result<Vec<u64>, String> {
    let tokens = code_tokens(text);
    if crate::exact_short::has_code_operator(&tokens) {
        token_kgrams(&tokens, n, hasher)
    } else {
        let stripped = crate::exact_short::strip_diff_and_comments(text);
        let lowered = pyunicode::lower(&stripped);
        let words: Vec<String> = pyunicode::words(&lowered)
            .into_iter()
            .map(str::to_owned)
            .collect();
        token_kgrams(&words, n, hasher)
    }
}

/// Lexical-normalized word n-grams: runs pure-Rust [`normalize_code_lexical`] (stripping
/// comments, collapsing whitespace, and normalizing string/numeric literals) before computing
/// distinct `n`-gram BLAKE2b digests.
pub fn norm_word_ngrams(text: &str, n: usize, hasher: &Keyed) -> Result<Vec<u64>, String> {
    let normalized = normalize_code_lexical(text);
    word_ngrams(&normalized, n, hasher)
}

/// Whether a source row's family is code-bearing (`code.*`, `pr.*`, `swe.*`, or `security.*`),
/// the rows the lexical-normalized tier scans.
fn is_code_family(family: &str) -> bool {
    family.starts_with("code.")
        || family.starts_with("pr.")
        || family.starts_with("swe.")
        || family.starts_with("security.")
}

/// `target_digest`: sha256 over `key \x1f text \x1e` for every row in key order.
fn set_digest(rows: &[Row<'_>]) -> String {
    let mut h = Sha256::new();
    for r in rows {
        h.update(r.key.as_bytes());
        h.update(b"\x1f");
        h.update(r.text.as_bytes());
        h.update(b"\x1e");
    }
    h.hex()
}

/// One target set's n-gram index: which rows hold each n-gram, and each row's count.
struct Index {
    rows_of: GramMap<Vec<u32>>,
    size: Vec<u32>,
    indexed: usize,
}

fn build_index(rows: &[Row<'_>], n: usize, threads: usize) -> Result<Index, String> {
    build_index_from(per_row(rows, n, threads)?)
}

fn build_norm_index(rows: &[Row<'_>], n: usize, threads: usize) -> Result<Index, String> {
    build_index_from(per_row_norm(rows, n, threads)?)
}

fn build_index_from(grams: Vec<Vec<u64>>) -> Result<Index, String> {
    let mut rows_of: GramMap<Vec<u32>> = GramMap::default();
    let mut size = Vec::with_capacity(grams.len());
    let mut indexed = 0;
    for (i, g) in grams.iter().enumerate() {
        size.push(u32::try_from(g.len()).map_err(|_| "a row holds over 2^32 n-grams")?);
        if !g.is_empty() {
            indexed += 1;
        }
        for &d in g {
            rows_of.entry(d).or_default().push(i as u32);
        }
    }
    Ok(Index {
        rows_of,
        size,
        indexed,
    })
}

/// Every row's distinct n-grams, in row order, on up to `threads` threads.
fn per_row(rows: &[Row<'_>], n: usize, threads: usize) -> Result<Vec<Vec<u64>>, String> {
    per_row_with(rows, n, threads, word_ngrams)
}

/// Every row's distinct lexical-normalized n-grams, in row order, on up to `threads` threads.
fn per_row_norm(rows: &[Row<'_>], n: usize, threads: usize) -> Result<Vec<Vec<u64>>, String> {
    per_row_with(rows, n, threads, norm_word_ngrams)
}

fn per_row_with(
    rows: &[Row<'_>],
    n: usize,
    threads: usize,
    extract: fn(&str, usize, &Keyed) -> Result<Vec<u64>, String>,
) -> Result<Vec<Vec<u64>>, String> {
    let mut out: Vec<Vec<u64>> = vec![Vec::new(); rows.len()];
    let hasher = Keyed::new(&[], 8)?;
    let error: Mutex<Option<String>> = Mutex::new(None);
    let items: Vec<(usize, &mut [Vec<u64>])> = out
        .chunks_mut(CHUNK_ROWS)
        .enumerate()
        .map(|(i, c)| (i * CHUNK_ROWS, c))
        .collect();
    run_parallel(items, threads, |(start, slots)| {
        for (j, slot) in slots.iter_mut().enumerate() {
            match extract(rows[start + j].text, n, &hasher) {
                Ok(g) => *slot = g,
                Err(e) => {
                    *error.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
                    return;
                }
            }
        }
    });
    match error.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// Run `work` over `items` on up to `threads` threads, each taking the next item in turn.
/// Each item owns disjoint output, so scheduling cannot change any result.
fn run_parallel<T: Send>(items: Vec<T>, threads: usize, work: impl Fn(T) + Sync) {
    let workers = threads.clamp(1, items.len().max(1));
    let queue = Mutex::new(items.into_iter());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let item = queue.lock().unwrap_or_else(|p| p.into_inner()).next();
                    match item {
                        Some(t) => work(t),
                        None => break,
                    }
                }
            });
        }
    });
}

/// One pair at or over the threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub scan: usize,
    pub source_row: usize,
    pub target_row: usize,
    pub shared: u32,
    pub target_ngrams: u32,
}

/// What one set is, as the attestation reports it.
#[derive(Clone, Debug)]
pub struct SetReport {
    pub rows: usize,
    pub indexed: usize,
    pub too_short: usize,
    pub digest: String,
}

/// The scan's answer, before it is written.
#[derive(Debug)]
pub struct Found {
    pub pairs: Vec<Pair>,
    pub sets: Vec<SetReport>,
    /// One planted-copy control per distinct target set, run before the scan (see
    /// [`Request::scan`]). A scan with no control is refused, never returned.
    pub controls: Vec<Control>,
}

/// Most rows one target set's planted-copy control plants. A control demonstrates that the
/// scan *can* hit; it is not coverage, so it is bounded, and the count planted is reported.
pub const CONTROL_MAX_ROWS: usize = 4096;

/// What one target set's planted-copy control did: `planted` checkable target rows were planted
/// as source rows under their own keys and `hit` of them were found as their own row.
/// `planted == hit` for any control that did not refuse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Control {
    pub target_set: String,
    pub rows: usize,
    pub checkable: usize,
    pub planted: usize,
    pub hit: usize,
    /// The exact-short tier's control ([`crate::exact_short`]): one planted copy per distinct
    /// short target text (up to [`CONTROL_MAX_ROWS`]), and how many were found as their own
    /// row. `short_planted == short_hit` for any control that did not refuse; both 0 when the
    /// set holds no short target.
    pub short_planted: usize,
    pub short_hit: usize,
}

impl Request<'_> {
    /// Source sets in the order their first scan names them.
    fn source_order(&self) -> Vec<usize> {
        let mut order = Vec::new();
        for s in &self.scans {
            if !order.contains(&s.source) {
                order.push(s.source);
            }
        }
        order
    }

    /// The complete pair list and every set's counts. Does not depend on `threads`.
    ///
    /// **The only public way to scan, and it is positive-controlled.** A zero hit count is what
    /// a disjoint corpus reports, and also what a scan reports when its targets can never match
    /// (every row under n words, a broken index): indistinguishable, which is the M15 failure
    /// (GAP-SYNTH-POOLS-ZERO-EXCLUSION-NOT-POSITIVE-CONTROLLED-2026-10-06, repeated by
    /// `qd-prep decisions` and `qd-prep containment`). So before the scan, every distinct target
    /// set has up to [`CONTROL_MAX_ROWS`] of its checkable rows planted as source rows and
    /// scanned against the set at this request's n and threshold; each planted copy must hit its
    /// own row. A target set with no row, no checkable row, or a missed copy refuses the whole
    /// scan. The unguarded scan is private to this module.
    pub fn scan(&self, threads: usize) -> Result<Found, String> {
        let controls = self.positive_controls(threads)?;
        let mut found = self.scan_unguarded(threads)?;
        found.controls = controls;
        Ok(found)
    }

    fn positive_controls(&self, threads: usize) -> Result<Vec<Control>, String> {
        let mut targets: Vec<usize> = self.scans.iter().map(|s| s.target).collect();
        targets.sort_unstable();
        targets.dedup();
        let mut out = Vec::with_capacity(targets.len());
        for t in targets {
            let name = self.set_names[t];
            let rows = &self.sets[t];
            if rows.is_empty() {
                return Err(format!(
                    "target set {name} has no rows: a scan against nothing is not a check"
                ));
            }
            let grams = per_row(rows, self.n, threads)?;
            let checkable: Vec<usize> = (0..rows.len()).filter(|&i| !grams[i].is_empty()).collect();
            let shorts = ShortTargets::build_with_code_k(
                rows.iter().enumerate().map(|(i, r)| (i, r.text)),
                self.n,
                self.code_k,
            );
            if checkable.is_empty() && (!self.exact_short || shorts.is_empty()) {
                return Err(format!(
                    "target set {name}: none of its {} rows has {} tokens (or a checkable short \
                     target), so no source row can ever match it and a planted copy of each was \
                     not found; a scan of it reports zero hits whatever the corpus holds",
                    rows.len(),
                    self.n
                ));
            }
            let (mut planted_len, mut hit_len) = (0usize, 0usize);
            if !checkable.is_empty() {
                // An even stride over the checkable rows, so a long set is sampled across its whole
                // key range rather than at its head.
                let planted: Vec<Row<'_>> = if checkable.len() <= CONTROL_MAX_ROWS {
                    checkable.iter().map(|&i| rows[i].clone()).collect()
                } else {
                    (0..CONTROL_MAX_ROWS)
                        .map(|k| rows[checkable[k * checkable.len() / CONTROL_MAX_ROWS]].clone())
                        .collect()
                };
                let control = Request {
                    n: self.n,
                    code_k: self.code_k,
                    threshold: self.threshold,
                    corpus: self.corpus,
                    export: self.export,
                    same_family_not_enforced: Vec::new(),
                    exact_short: false,
                    checks: Vec::new(),
                    set_names: vec!["positive-control", name],
                    scans: vec![Scan {
                        source: 0,
                        target: 1,
                        enforced: true,
                    }],
                    sets: vec![planted.clone(), rows.clone()],
                };
                let found = control.scan_unguarded(threads)?;
                let mut hit: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
                for p in &found.pairs {
                    let copy = control.sets[0][p.source_row].key;
                    if copy == control.sets[1][p.target_row].key {
                        hit.insert(copy);
                    }
                }
                if hit.len() != planted.len() {
                    let missed: Vec<&str> = planted
                        .iter()
                        .map(|r| r.key)
                        .filter(|k| !hit.contains(k))
                        .take(8)
                        .collect();
                    return Err(format!(
                        "target set {name}: {} of {} planted copies were not found by their own \
                         row (n {}, threshold {}); first missed: {missed:?}",
                        planted.len() - hit.len(),
                        planted.len(),
                        self.n,
                        self.threshold
                    ));
                }
                planted_len = planted.len();
                hit_len = hit.len();
            }
            // The short-target + code k-gram tier's own control: one planted copy per distinct
            // short target text (embedded inside a wrapper) must be found as its own row.
            let (mut short_planted, mut short_hit) = (0, 0);
            if self.exact_short && !shorts.is_empty() {
                let firsts: Vec<usize> = shorts.iter().map(|(_, ix)| ix[0]).collect();
                let selected: Vec<usize> = if firsts.len() <= CONTROL_MAX_ROWS {
                    firsts
                } else {
                    (0..CONTROL_MAX_ROWS)
                        .map(|k| firsts[k * firsts.len() / CONTROL_MAX_ROWS])
                        .collect()
                };
                let wrapped: Vec<String> = selected
                    .iter()
                    .map(|&i| format!("// wrapper before\n{}\n// wrapper after", rows[i].text))
                    .collect();
                let copies: Vec<Row<'_>> = selected
                    .iter()
                    .zip(&wrapped)
                    .map(|(&i, text)| Row {
                        key: rows[i].key,
                        identity: rows[i].identity,
                        family: rows[i].family,
                        text: text.as_str(),
                    })
                    .collect();
                let control = Request {
                    n: self.n,
                    code_k: self.code_k,
                    threshold: self.threshold,
                    corpus: self.corpus,
                    export: self.export,
                    same_family_not_enforced: Vec::new(),
                    exact_short: true,
                    checks: Vec::new(),
                    set_names: vec!["positive-control-exact-short", name],
                    scans: vec![Scan {
                        source: 0,
                        target: 1,
                        enforced: true,
                    }],
                    sets: vec![copies.clone(), rows.clone()],
                };
                let found = control.scan_unguarded(threads)?;
                let mut got: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
                for p in &found.pairs {
                    let copy = control.sets[0][p.source_row].key;
                    if copy == control.sets[1][p.target_row].key {
                        got.insert(copy);
                    }
                }
                if got.len() != copies.len() {
                    let missed: Vec<&str> = copies
                        .iter()
                        .map(|r| r.key)
                        .filter(|k| !got.contains(k))
                        .take(8)
                        .collect();
                    return Err(format!(
                        "target set {name}: {} of {} planted short-target copies were not found \
                         by their own row (exact-short tier); first missed: {missed:?}",
                        copies.len() - got.len(),
                        copies.len()
                    ));
                }
                short_planted = copies.len();
                short_hit = got.len();
            }
            out.push(Control {
                target_set: name.to_owned(),
                rows: rows.len(),
                checkable: checkable.len(),
                planted: planted_len,
                hit: hit_len,
                short_planted,
                short_hit,
            });
        }
        Ok(out)
    }

    fn scan_unguarded(&self, threads: usize) -> Result<Found, String> {
        let targets: Vec<usize> = {
            let mut t: Vec<usize> = self.scans.iter().map(|s| s.target).collect();
            t.sort_unstable();
            t.dedup();
            t
        };
        let mut indexes: BTreeMap<usize, Index> = BTreeMap::new();
        let mut norm_indexes: BTreeMap<usize, Index> = BTreeMap::new();
        for &t in &targets {
            indexes.insert(t, build_index(&self.sets[t], self.n, threads)?);
            norm_indexes.insert(t, build_norm_index(&self.sets[t], self.n, threads)?);
        }
        // The unified short-target + short code k-gram tier (`crate::exact_short`): runs on
        // EVERY source row (both short rows and longer files where a short patch is embedded).
        let shorts: BTreeMap<usize, ShortTargets> = targets
            .iter()
            .map(|&t| {
                let rows = self.sets[t].iter().enumerate().map(|(i, r)| (i, r.text));
                if self.exact_short {
                    (
                        t,
                        ShortTargets::build_with_code_k(rows, self.n, self.code_k),
                    )
                } else {
                    (t, ShortTargets::default())
                }
            })
            .collect();
        let mut pairs = Vec::new();
        let mut source_grams: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for source in self.source_order() {
            let rows = &self.sets[source];
            let scans: Vec<(usize, &Scan)> = self
                .scans
                .iter()
                .enumerate()
                .filter(|(_, s)| s.source == source)
                .collect();
            let grams = per_row(rows, self.n, threads)?;
            let norm_grams = per_row_norm(rows, self.n, threads)?;
            source_grams.insert(source, grams.iter().map(Vec::len).collect());
            let mut chunks: Vec<Vec<Pair>> = vec![Vec::new(); rows.len().div_ceil(CHUNK_ROWS)];
            let items: Vec<(usize, &mut Vec<Pair>)> = chunks.iter_mut().enumerate().collect();
            let threshold = self.threshold;
            let run_exact_short = self.exact_short;
            let indexes = &indexes;
            let norm_indexes = &norm_indexes;
            let shorts = &shorts;
            let grams = &grams;
            let norm_grams = &norm_grams;
            let scans = &scans;
            run_parallel(items, threads, |(chunk, out)| {
                let mut counts: HashMap<u32, u32> = HashMap::new();
                let mut norm_counts: HashMap<u32, u32> = HashMap::new();
                let mut merged: BTreeMap<usize, (u32, u32)> = BTreeMap::new();
                let lo = chunk * CHUNK_ROWS;
                let hi = (lo + CHUNK_ROWS).min(grams.len());
                for r in lo..hi {
                    let g = &grams[r];
                    let ng = &norm_grams[r];
                    for &(scan_i, scan) in scans {
                        merged.clear();
                        // 1. Raw code-aware / word n-gram containment.
                        if !g.is_empty() {
                            let index = &indexes[&scan.target];
                            counts.clear();
                            for d in g {
                                if let Some(ts) = index.rows_of.get(d) {
                                    for &t in ts {
                                        *counts.entry(t).or_insert(0) += 1;
                                    }
                                }
                            }
                            for (&t, &c) in &counts {
                                let denom = index.size[t as usize];
                                if f64::from(c) / f64::from(denom) >= threshold {
                                    merged.insert(t as usize, (c, denom));
                                }
                            }
                        }
                        // 2. Pure-Rust lexical-normalized word n-gram containment, for code-bearing
                        // rows (`code.*`, `pr.*`, `swe.*`, and `security.*`). Prose has no
                        // comments or literals to normalize, and `#`, `//` and quotes in it are
                        // not comment or string syntax: normalizing templated prose (synthetic
                        // emails) collapsed distinct rows onto held-out targets and excluded every
                        // candidate. Prose is still scanned by the raw tier above, exactly as
                        // before this tier existed.
                        if !ng.is_empty() && is_code_family(rows[r].family) {
                            let nindex = &norm_indexes[&scan.target];
                            norm_counts.clear();
                            for d in ng {
                                if let Some(ts) = nindex.rows_of.get(d) {
                                    for &t in ts {
                                        *norm_counts.entry(t).or_insert(0) += 1;
                                    }
                                }
                            }
                            for (&t, &c) in &norm_counts {
                                let denom = nindex.size[t as usize];
                                if f64::from(c) / f64::from(denom) >= threshold {
                                    merged.entry(t as usize).or_insert((c, denom));
                                }
                            }
                        }
                        // 3. Unified short-target + short code k-gram tier.
                        if run_exact_short {
                            for (t, shared, denom) in
                                shorts[&scan.target].match_rows(rows[r].text, threshold)
                            {
                                merged
                                    .entry(t)
                                    .and_modify(|e| {
                                        if e.1 == 0 && denom > 0 {
                                            *e = (shared, denom);
                                        }
                                    })
                                    .or_insert((shared, denom));
                            }
                        }
                        // BTreeMap iterates in ascending target_row order (= target key order).
                        out.extend(merged.iter().map(|(&t, &(c, d))| Pair {
                            scan: scan_i,
                            source_row: r,
                            target_row: t,
                            shared: c,
                            target_ngrams: d,
                        }));
                    }
                }
            });
            pairs.extend(chunks.into_iter().flatten());
        }
        let mut sets = Vec::with_capacity(self.sets.len());
        for (i, rows) in self.sets.iter().enumerate() {
            let indexed = match (indexes.get(&i), source_grams.get(&i)) {
                (Some(ix), _) => ix.indexed,
                (None, Some(g)) => g.iter().filter(|&&l| l > 0).count(),
                (None, None) => per_row(rows, self.n, threads)?
                    .iter()
                    .filter(|g| !g.is_empty())
                    .count(),
            };
            sets.push(SetReport {
                rows: rows.len(),
                indexed,
                too_short: rows.len() - indexed,
                digest: set_digest(rows),
            });
        }
        Ok(Found {
            pairs,
            sets,
            controls: Vec::new(),
        })
    }
}

// --- writing ------------------------------------------------------------------------------

/// A JSON string literal: `"`, `\` and the control characters escaped, everything else as is.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A JSON value, written with two-space indentation and keys in insertion order.
enum Json {
    Bool(bool),
    Int(u64),
    Float(f64),
    Str(String),
    /// Bytes the request vouched for as one JSON object, written as they came.
    Verbatim(String),
    Arr(Vec<Json>),
    Obj(Vec<(&'static str, Json)>),
    /// An object whose keys are data (set names, families), not field names.
    Map(Vec<(String, Json)>),
}

impl Json {
    fn write(&self, out: &mut String, depth: usize) {
        let pad = |d: usize| "  ".repeat(d);
        match self {
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(i) => out.push_str(&i.to_string()),
            // Debug keeps a fractional part ("1.0"), so Python reads a float back.
            Json::Float(f) => out.push_str(&format!("{f:?}")),
            Json::Str(s) => out.push_str(&json_str(s)),
            Json::Verbatim(s) => out.push_str(s),
            Json::Arr(items) if items.is_empty() => out.push_str("[]"),
            Json::Arr(items) => {
                out.push_str("[\n");
                for (i, v) in items.iter().enumerate() {
                    out.push_str(&pad(depth + 1));
                    v.write(out, depth + 1);
                    out.push_str(if i + 1 < items.len() { ",\n" } else { "\n" });
                }
                out.push_str(&pad(depth));
                out.push(']');
            }
            Json::Obj(fields) => Self::write_fields(
                fields.iter().map(|(k, v)| (*k, v)),
                fields.len(),
                out,
                depth,
            ),
            Json::Map(fields) => Self::write_fields(
                fields.iter().map(|(k, v)| (k.as_str(), v)),
                fields.len(),
                out,
                depth,
            ),
        }
    }

    fn write_fields<'a>(
        fields: impl Iterator<Item = (&'a str, &'a Json)>,
        len: usize,
        out: &mut String,
        depth: usize,
    ) {
        if len == 0 {
            out.push_str("{}");
            return;
        }
        out.push_str("{\n");
        for (i, (k, v)) in fields.enumerate() {
            out.push_str(&"  ".repeat(depth + 1));
            out.push_str(&json_str(k));
            out.push_str(": ");
            v.write(out, depth + 1);
            out.push_str(if i + 1 < len { ",\n" } else { "\n" });
        }
        out.push_str(&"  ".repeat(depth));
        out.push('}');
    }
}

/// The three files, as bytes, and a summary line.
pub struct Written {
    pub pairs_tsv: Vec<u8>,
    pub exclusions: Vec<u8>,
    pub attestation: Vec<u8>,
    pub summary: String,
}

impl Request<'_> {
    pub fn render(&self, found: &Found) -> Written {
        let set = |i: usize| self.set_names[i];
        // pairs.tsv
        let mut pairs_tsv = String::from(PAIRS_HEADER);
        for p in &found.pairs {
            let scan = &self.scans[p.scan];
            let s = &self.sets[scan.source][p.source_row];
            let t = &self.sets[scan.target][p.target_row];
            pairs_tsv.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                set(scan.source),
                s.key,
                s.identity,
                s.family,
                set(scan.target),
                t.key,
                t.family,
                p.shared,
                p.target_ngrams
            ));
        }
        // A pair of an enforced scan is enforced unless the same-family scope covers it: source
        // and target rows of one family the corpus names (module doc).
        let scoped = |p: &Pair| -> bool {
            let scan = &self.scans[p.scan];
            let family = self.sets[scan.source][p.source_row].family;
            family == self.sets[scan.target][p.target_row].family
                && self
                    .same_family_not_enforced
                    .iter()
                    .any(|f| f.as_str() == family)
        };
        let enforced_pair = |p: &Pair| self.scans[p.scan].enforced && !scoped(p);
        // exclusions.txt: the enforced pairs' source identity keys, byte-sorted, unique.
        let mut excluded: Vec<&str> = found
            .pairs
            .iter()
            .filter(|p| enforced_pair(p))
            .map(|p| self.sets[self.scans[p.scan].source][p.source_row].identity)
            .collect();
        excluded.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
        excluded.dedup();
        let mut exclusions = String::new();
        for k in &excluded {
            exclusions.push_str(k);
            exclusions.push('\n');
        }
        let excluded_set: HashSet<&str> = excluded.iter().copied().collect();

        // Per scan, and per (scan, source family).
        let mut scan_json = Vec::new();
        let mut family_json = Vec::new();
        let mut remaining = Vec::new();
        let mut reasons: Vec<String> = Vec::new();
        for (i, scan) in self.scans.iter().enumerate() {
            let mine: Vec<&Pair> = found.pairs.iter().filter(|p| p.scan == i).collect();
            let source_rows: HashSet<usize> = mine.iter().map(|p| p.source_row).collect();
            let target_rows: HashSet<usize> = mine.iter().map(|p| p.target_row).collect();
            // Re-counted from the pairs, not assumed: a pair whose source row survives the
            // exclusion is overlap the build would still train on. On an enforced scan a pair
            // the same-family scope covers is not a remaining hit; it is counted below instead.
            let left = mine
                .iter()
                .filter(|p| !scan.enforced || !scoped(p))
                .filter(|p| !excluded_set.contains(self.sets[scan.source][p.source_row].identity))
                .count() as u64;
            let mut by_family: BTreeMap<&str, (HashSet<usize>, u64)> = BTreeMap::new();
            for p in &mine {
                let e = by_family
                    .entry(self.sets[scan.source][p.source_row].family)
                    .or_default();
                e.0.insert(p.source_row);
                e.1 += 1;
            }
            for (family, (rows, n_pairs)) in by_family {
                family_json.push(Json::Obj(vec![
                    ("source", Json::Str(set(scan.source).to_string())),
                    ("target", Json::Str(set(scan.target).to_string())),
                    ("source_family", Json::Str(family.to_string())),
                    ("source_rows_hit", Json::Int(rows.len() as u64)),
                    ("pairs", Json::Int(n_pairs)),
                ]));
            }
            let mut scan_fields = vec![
                ("source", Json::Str(set(scan.source).to_string())),
                ("target", Json::Str(set(scan.target).to_string())),
                ("enforced", Json::Bool(scan.enforced)),
                ("pairs", Json::Int(mine.len() as u64)),
                ("source_rows_hit", Json::Int(source_rows.len() as u64)),
                ("target_rows_hit", Json::Int(target_rows.len() as u64)),
                ("remaining_hits", Json::Int(left)),
            ];
            // Written only under a scope, so an unscoped attestation is the bytes it was.
            if !self.same_family_not_enforced.is_empty() && scan.enforced {
                let n_scoped = mine.iter().filter(|p| scoped(p)).count() as u64;
                scan_fields.push(("pairs_same_family_not_enforced", Json::Int(n_scoped)));
            }
            scan_json.push(Json::Obj(scan_fields));
            if scan.enforced {
                remaining.push((set(scan.target).to_string(), Json::Int(left)));
                if left > 0 {
                    reasons.push(format!(
                        "{} -> {}: {left} pair(s) survive the exclusion",
                        set(scan.source),
                        set(scan.target)
                    ));
                }
                let (src, tgt) = (&found.sets[scan.source], &found.sets[scan.target]);
                let tgt_has_short = self.exact_short
                    && found
                        .controls
                        .iter()
                        .find(|c| c.target_set == set(scan.target))
                        .is_some_and(|c| c.short_planted > 0);
                if tgt.indexed == 0 && !tgt_has_short {
                    reasons.push(format!(
                        "enforced target {:?} has no row with a {}-gram: nothing was compared",
                        set(scan.target),
                        self.n
                    ));
                }
                if src.indexed == 0 && !(self.exact_short && src.rows > 0) {
                    reasons.push(format!(
                        "source {:?} has no row with a {}-gram: nothing was checked",
                        set(scan.source),
                        self.n
                    ));
                }
            }
        }
        if !self.scans.iter().any(|s| s.enforced) {
            reasons.push("no scan is enforced: an attestation that excludes nothing".to_string());
        }
        let mut checks = Vec::new();
        for c in &self.checks {
            let body = match c.state {
                CheckState::NotRun => {
                    reasons.push(format!("splitter check {:?} did not run", c.name));
                    Json::Obj(vec![
                        ("state", Json::Str("not_run".to_string())),
                        ("reason", Json::Str(c.detail.clone())),
                    ])
                }
                CheckState::Failed | CheckState::Passed => {
                    let passed = c.state == CheckState::Passed;
                    if !passed {
                        reasons.push(format!("splitter check {:?} failed", c.name));
                    }
                    Json::Obj(vec![
                        ("state", Json::Str("ran".to_string())),
                        ("passed", Json::Bool(passed)),
                        ("detail", Json::Str(c.detail.clone())),
                    ])
                }
            };
            checks.push((c.name.clone(), body));
        }
        if self.checks.is_empty() {
            reasons.push(
                "no splitter check was stated: keys (i) and (iii) are unattested".to_string(),
            );
        }
        let excluded_from = self
            .scans
            .iter()
            .find(|s| s.enforced)
            .map(|s| set(s.source).to_string());
        let mut enforced_targets = Vec::new();
        let mut unenforced_targets = Vec::new();
        let mut report_only = Vec::new();
        for s in &self.scans {
            let name = Json::Str(set(s.target).to_string());
            match (&excluded_from, s.enforced) {
                (_, true) => enforced_targets.push(name),
                (Some(src), false) if src == set(s.source) => unenforced_targets.push(name),
                _ => report_only.push(Json::Obj(vec![
                    ("source", Json::Str(set(s.source).to_string())),
                    ("target", name),
                ])),
            }
        }
        let sets = Json::Map(
            found
                .sets
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    (
                        set(i).to_string(),
                        Json::Obj(vec![
                            ("rows", Json::Int(r.rows as u64)),
                            ("indexed", Json::Int(r.indexed as u64)),
                            ("too_short", Json::Int(r.too_short as u64)),
                            ("digest", Json::Str(r.digest.clone())),
                        ]),
                    )
                })
                .collect(),
        );
        let clean = reasons.is_empty();
        let pairs_sha256 = sha256_hex(pairs_tsv.as_bytes());
        let exclusions_sha256 = sha256_hex(exclusions.as_bytes());
        let mut rule = String::from(
            "a source row hits a target row when it contains at least `threshold` of the target \
             row's distinct lower-cased \\w+ word n-grams (raw or pure-Rust lexical-normalized), \
             blake2b-64 hashed (qd_train.replay.decontaminate, every pair, not the best per row); \
             keys (i) and (iii) are the splitter's checks below",
        );
        rule.push_str("; ");
        rule.push_str(LEXICAL_NORM_RULE);
        // The exact-short tier (`crate::exact_short`): named in the rule and in its own block, so
        // a list made without it is recognisable (`qd_train.exclusions.read_exclusions` refuses
        // an attestation that lacks `exact_short.rule`).
        if self.exact_short {
            rule.push_str("; ");
            rule.push_str(EXACT_SHORT_RULE);
        }
        let exact_pairs = found.pairs.iter().filter(|p| p.shared == 0).count() as u64;
        let mut exact_targets: Vec<usize> = self.scans.iter().map(|s| s.target).collect();
        exact_targets.sort_unstable();
        exact_targets.dedup();
        let exact_per_set: Vec<(String, Json)> = exact_targets
            .iter()
            .map(|&t| {
                let shorts = ShortTargets::build_with_code_k(
                    self.sets[t].iter().enumerate().map(|(i, r)| (i, r.text)),
                    self.n,
                    self.code_k,
                );
                let control = found.controls.iter().find(|c| c.target_set == set(t));
                (
                    set(t).to_string(),
                    Json::Obj(vec![
                        ("short_target_rows", Json::Int(shorts.rows() as u64)),
                        ("short_target_texts", Json::Int(shorts.distinct() as u64)),
                        (
                            "control_planted",
                            Json::Int(control.map_or(0, |c| c.short_planted) as u64),
                        ),
                        (
                            "control_hit",
                            Json::Int(control.map_or(0, |c| c.short_hit) as u64),
                        ),
                    ]),
                )
            })
            .collect();
        let exact_block = self.exact_short.then(|| {
            Json::Obj(vec![
                ("rule", Json::Str(EXACT_SHORT_RULE.to_string())),
                ("n", Json::Int(self.n as u64)),
                ("code_k", Json::Int(self.code_k as u64)),
                ("pairs", Json::Int(exact_pairs)),
                ("targets", Json::Map(exact_per_set)),
            ])
        });
        // The scope's own block: per family, the enforced scans' pairs it left unenforced, the
        // source rows they hit, and the identity keys they alone hit (so not excluded).
        let mut scope_block = None;
        if !self.same_family_not_enforced.is_empty() {
            rule.push_str(
                "; a pair whose source and target rows are of the same family, for a family \
                 named in same_family_not_enforced (the general-decision pool's; Fable, \
                 2026-10-03), is listed in pairs.tsv but neither excludes its source row nor \
                 counts as a remaining hit",
            );
            let mut by_family: BTreeMap<&str, ScopeTally<'_>> = self
                .same_family_not_enforced
                .iter()
                .map(|f| (f.as_str(), (0, HashSet::new(), HashSet::new())))
                .collect();
            for p in found
                .pairs
                .iter()
                .filter(|p| self.scans[p.scan].enforced && scoped(p))
            {
                let source = self.scans[p.scan].source;
                let row = &self.sets[source][p.source_row];
                if let Some(e) = by_family.get_mut(row.family) {
                    e.0 += 1;
                    e.1.insert((source, p.source_row));
                    if !excluded_set.contains(row.identity) {
                        e.2.insert(row.identity);
                    }
                }
            }
            let (mut pairs, mut rows, mut keys) = (0u64, 0u64, 0u64);
            let mut per_family = Vec::new();
            for (family, (n_pairs, source_rows, not_excluded)) in &by_family {
                pairs += n_pairs;
                rows += source_rows.len() as u64;
                keys += not_excluded.len() as u64;
                per_family.push((
                    (*family).to_string(),
                    Json::Obj(vec![
                        ("pairs", Json::Int(*n_pairs)),
                        ("source_rows", Json::Int(source_rows.len() as u64)),
                        (
                            "source_identity_keys_not_excluded",
                            Json::Int(not_excluded.len() as u64),
                        ),
                    ]),
                ));
            }
            scope_block = Some(Json::Obj(vec![
                (
                    "families",
                    Json::Arr(
                        self.same_family_not_enforced
                            .iter()
                            .map(|f| Json::Str(f.clone()))
                            .collect(),
                    ),
                ),
                ("pairs", Json::Int(pairs)),
                ("source_rows", Json::Int(rows)),
                ("source_identity_keys_not_excluded", Json::Int(keys)),
                ("by_family", Json::Map(per_family)),
            ]));
        }
        let mut fields = vec![
            ("version", Json::Int(u64::from(ATTESTATION_VERSION))),
            ("tool", Json::Str("qd-prep containment".to_string())),
            ("rule", Json::Str(rule)),
            (
                "normalization",
                Json::Obj(vec![
                    ("version", Json::Str(LEXICAL_NORM_VERSION.to_string())),
                    ("rule", Json::Str(LEXICAL_NORM_RULE.to_string())),
                ]),
            ),
            ("n", Json::Int(self.n as u64)),
            ("code_k", Json::Int(self.code_k as u64)),
            ("threshold", Json::Float(self.threshold)),
            (
                "unicode_version",
                Json::Str(pyunicode::unicode_version().to_string()),
            ),
            ("corpus", Json::Verbatim(self.corpus.to_string())),
            ("export", Json::Verbatim(self.export.to_string())),
            ("splitter_checks", Json::Map(checks)),
            ("sets", sets),
            ("scans", Json::Arr(scan_json)),
            ("hits_by_source_family", Json::Arr(family_json)),
            (
                "excluded_from",
                excluded_from.map_or(Json::Str(String::new()), Json::Str),
            ),
            ("enforced_targets", Json::Arr(enforced_targets)),
            ("unenforced_targets", Json::Arr(unenforced_targets)),
            ("report_only_scans", Json::Arr(report_only)),
            ("pairs_file", Json::Str(PAIRS_NAME.to_string())),
            ("n_pairs", Json::Int(found.pairs.len() as u64)),
            ("pairs_sha256", Json::Str(pairs_sha256)),
            ("exclusions_file", Json::Str(EXCLUSIONS_NAME.to_string())),
            ("n_exclusions", Json::Int(excluded.len() as u64)),
            ("exclusions_sha256", Json::Str(exclusions_sha256)),
            ("remaining_hits", Json::Map(remaining)),
        ];
        if let Some(block) = exact_block {
            fields.insert(3, ("exact_short", block));
        }
        if let Ok(export_val) = serde_json::from_str::<serde_json::Value>(self.export)
            && let Some(ast_norm) = export_val.get("ast_normalization")
            && let Ok(ast_str) = serde_json::to_string(ast_norm)
        {
            fields.push(("ast_normalization", Json::Verbatim(ast_str)));
        }
        if let Some(block) = scope_block {
            fields.push(("same_family_not_enforced", block));
        }
        fields.push(("clean", Json::Bool(clean)));
        fields.push((
            "not_clean_because",
            Json::Arr(reasons.into_iter().map(Json::Str).collect()),
        ));
        let attestation = Json::Obj(fields);
        let mut body = String::new();
        attestation.write(&mut body, 0);
        body.push('\n');
        let summary = format!(
            "qd-prep containment: {} pair(s), {} identity key(s) excluded, {}",
            found.pairs.len(),
            excluded.len(),
            if clean { "CLEAN" } else { "NOT CLEAN" }
        );
        Written {
            pairs_tsv: pairs_tsv.into_bytes(),
            exclusions: exclusions.into_bytes(),
            attestation: body.into_bytes(),
            summary,
        }
    }
}

/// Write the three files into `out_dir`, which must not exist: into `out_dir.partial` first,
/// then renamed, so a reader never sees a directory with some of them.
pub fn write_dir(out_dir: &Path, w: &Written) -> Result<(), String> {
    crate::files::write_new_dir(out_dir, |partial| {
        crate::files::write_synced_new(&partial.join(PAIRS_NAME), &w.pairs_tsv)?;
        crate::files::write_synced_new(&partial.join(EXCLUSIONS_NAME), &w.exclusions)?;
        crate::files::write_synced_new(&partial.join(ATTESTATION_NAME), &w.attestation)
    })
}

/// `qd-prep containment`: request bytes in, the three files and a summary line out.
pub fn run(buf: &[u8], threads: usize) -> Result<Written, String> {
    let request = parse(buf)?;
    let found = request.scan(threads)?;
    Ok(request.render(&found))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact_short::DEFAULT_CODE_K;

    fn s(out: &mut Vec<u8>, v: &str) {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        out.extend_from_slice(v.as_bytes());
    }

    type TestRow<'a> = (u32, &'a str, &'a str, &'a str, &'a str);

    fn request(
        sets: &[&str],
        scans: &[(u32, u32, bool)],
        checks: &[(&str, u8)],
        rows: &[TestRow<'_>],
    ) -> Vec<u8> {
        request_for("{\"rev\": \"x\"}", sets, scans, checks, rows)
    }

    fn request_for(
        corpus: &str,
        sets: &[&str],
        scans: &[(u32, u32, bool)],
        checks: &[(&str, u8)],
        rows: &[TestRow<'_>],
    ) -> Vec<u8> {
        let mut out = INPUT_MAGIC.to_vec();
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(DEFAULT_CODE_K as u32).to_le_bytes());
        out.extend_from_slice(&0.5f64.to_le_bytes());
        s(&mut out, corpus);
        s(&mut out, "{}");
        out.extend_from_slice(&(checks.len() as u32).to_le_bytes());
        for (name, state) in checks {
            s(&mut out, name);
            out.push(*state);
            s(&mut out, "detail");
        }
        out.extend_from_slice(&(sets.len() as u32).to_le_bytes());
        for name in sets {
            s(&mut out, name);
        }
        out.extend_from_slice(&(scans.len() as u32).to_le_bytes());
        for (src, tgt, enf) in scans {
            out.extend_from_slice(&src.to_le_bytes());
            out.extend_from_slice(&tgt.to_le_bytes());
            out.push(u8::from(*enf));
        }
        out.extend_from_slice(&(rows.len() as u64).to_le_bytes());
        for (set, key, identity, family, text) in rows {
            out.extend_from_slice(&set.to_le_bytes());
            s(&mut out, key);
            s(&mut out, identity);
            s(&mut out, family);
            s(&mut out, text);
        }
        out
    }

    const LONG_A: &str = "the quick brown fox jumps over the lazy dog and then runs far away \
                          into the deep dark forest beyond the river bend";
    const LONG_B: &str = "a completely different sentence about compilers parsers and type \
                          checkers that shares nothing with the other one at all here";

    #[test]
    fn a_source_row_holding_two_targets_lists_both_and_is_excluded_once() {
        let both = format!("{LONG_A} and also {LONG_B}");
        let rows = [
            (0, "t1", "id-1", "fam.x", both.as_str()),
            (
                0,
                "t2",
                "id-2",
                "fam.y",
                "nothing in common with any target row",
            ),
            (1, "va", "vid-a", "fam.x", LONG_A),
            (1, "vb", "vid-b", "fam.y", LONG_B),
            (2, "ha", "hid-a", "fam.x", LONG_A),
        ];
        let buf = request(
            &["train", "val", "heldout-family:qa.answerability"],
            &[(0, 1, true), (0, 2, false)],
            &[("identity_disjoint", 2), ("near_duplicate_disjoint", 2)],
            &rows,
        );
        let w = run(&buf, 3).expect("runs");
        let tsv = String::from_utf8(w.pairs_tsv).expect("utf8");
        let lines: Vec<&str> = tsv.lines().skip(1).collect();
        assert_eq!(lines.len(), 3, "{tsv}");
        assert!(lines[0].starts_with("train\tt1\tid-1\tfam.x\tval\tva\t"));
        assert!(lines[1].starts_with("train\tt1\tid-1\tfam.x\tval\tvb\t"));
        assert!(
            lines[2].starts_with("train\tt1\tid-1\tfam.x\theldout-family:qa.answerability\tha\t")
        );
        assert_eq!(w.exclusions, b"id-1\n");
        let att = String::from_utf8(w.attestation).expect("utf8");
        assert!(att.contains("\"clean\": true"), "{att}");
        assert!(
            att.contains("\"remaining_hits\": {\n    \"val\": 0\n  }"),
            "{att}"
        );
    }

    /// M15. A target set whose every row has no checkable tokens (e.g. only comments/whitespace)
    /// can never be matched, so its scan reports zero hits whatever the source holds.
    /// `scan_unguarded` is the pre-fix behaviour (zero pairs, `Ok`); `scan` must refuse it.
    #[test]
    fn a_scan_whose_targets_cannot_match_is_refused_not_reported_as_zero_hits() {
        let rows = [
            (0, "s1", "sid-1", "fam.x", LONG_A),
            (1, "t1", "tid-1", "fam.x", "   // comment only"),
            (1, "t2", "tid-2", "fam.x", "\n# another comment"),
        ];
        let buf = request(&["src", "tgt"], &[(0, 1, true)], &[], &rows);
        let req = parse(&buf).expect("parses");
        let blind = req
            .scan_unguarded(1)
            .expect("the unguarded scan 'succeeds'");
        assert!(
            blind.pairs.is_empty(),
            "zero hits, indistinguishable from a clean corpus"
        );
        let err = req.scan(1).expect_err("the guarded scan refuses");
        assert!(err.contains("none of its 2 rows has 8 tokens"), "{err}");
        assert!(
            run(&buf, 1).is_err(),
            "the CLI path goes through the same scan"
        );
    }

    #[test]
    fn a_controlled_scan_reports_what_it_planted_and_still_finds_a_real_hit() {
        let rows = [
            (0, "s1", "sid-1", "fam.x", LONG_A),
            (1, "t1", "tid-1", "fam.x", LONG_A),
            (1, "t2", "tid-2", "fam.x", LONG_B),
            (1, "t3", "tid-3", "fam.x", "short"),
        ];
        let buf = request(&["src", "tgt"], &[(0, 1, true)], &[], &rows);
        let found = parse(&buf).expect("parses").scan(1).expect("scans");
        assert_eq!(found.pairs.len(), 1);
        assert_eq!(
            found.controls,
            vec![Control {
                target_set: "tgt".into(),
                rows: 3,
                checkable: 2,
                planted: 2,
                hit: 2,
                short_planted: 1,
                short_hit: 1
            }]
        );
    }

    /// The code-aware exact-short tier (v2): both whole-row matches AND embedded line/code-kgram
    /// matches for short targets are excluded, while non-matching rows stay clean.
    #[test]
    fn a_source_row_equal_to_or_embedding_a_short_target_is_excluded() {
        let rows = [
            (0, "s1", "sid-1", "intent.domain", "THANK you!"),
            (0, "s2", "sid-2", "intent.domain", "please thank you now"),
            (0, "s3", "sid-3", "fam.x", LONG_B),
            (
                0,
                "s4",
                "sid-4",
                "fam.x",
                "a longer row\nthank you\nmore text",
            ),
            (
                0,
                "s5",
                "sid-5",
                "code.defect",
                "def check(a, b):\n    if a != b:\n        return True",
            ),
            (
                0,
                "s6",
                "sid-6",
                "code.defect",
                "def check(a, b):\n    if a == b:\n        return True",
            ),
            (1, "t1", "tid-1", "fam.x", LONG_A),
            (1, "t2", "tid-2", "intent.domain", "Thank you"),
            (1, "t3", "tid-3", "code.defect", "+a != b // fix bug"),
        ];
        let buf = request(
            &["train", "tgt"],
            &[(0, 1, true)],
            &[("identity_disjoint", 2), ("near_duplicate_disjoint", 2)],
            &rows,
        );
        let w = run(&buf, 2).expect("runs");
        let tsv = String::from_utf8(w.pairs_tsv).expect("utf8");
        let lines: Vec<&str> = tsv.lines().skip(1).collect();
        assert_eq!(lines.len(), 3, "{tsv}");
        assert!(
            lines[0].starts_with("train\ts1\tsid-1\tintent.domain\ttgt\tt2\tintent.domain\t0\t0"),
            "{tsv}"
        );
        assert!(
            lines[1].starts_with("train\ts4\tsid-4\tfam.x\ttgt\tt2\tintent.domain\t0\t0"),
            "{tsv}"
        );
        assert!(
            lines[2].starts_with("train\ts5\tsid-5\tcode.defect\ttgt\tt3\tcode.defect\t1\t1"),
            "{tsv}"
        );
        assert_eq!(w.exclusions, b"sid-1\nsid-4\nsid-5\n");
        let att = String::from_utf8(w.attestation).expect("utf8");
        assert!(att.contains("\"version\": 3"), "{att}");
        assert!(att.contains("\"exact_short\": {"), "{att}");
        assert!(att.contains("\"short_target_rows\": 2"), "{att}");
        assert!(att.contains("\"control_planted\": 2"), "{att}");
        assert!(att.contains("\"control_hit\": 2"), "{att}");
        assert!(att.contains("exact-short-v2"), "{att}");
        assert!(att.contains("\"lex-norm-v1\""), "{att}");
        assert!(att.contains("\"clean\": true"), "{att}");
    }

    #[test]
    fn humaneval_solution_with_changed_comments_indentation_and_strings_is_excluded() {
        let target_code = r#"
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    """
    for idx, elem in enumerate(numbers):
        for idx2, elem2 in enumerate(numbers):
            if idx != idx2:
                distance = abs(elem - elem2)
                if distance < threshold:
                    return True
    return False
"#;
        // Rewritten comments, indentation, docstring, and string literal.
        let modified_code = r#"
def has_close_elements(numbers: List[float], threshold: float) -> bool:
        """ Totally different docstring text describing proximity check """
        # Rewritten inline commentary and extra string
        note = "completely replaced string literal"
        for idx, elem in enumerate(numbers):
                # inner loop comment
                for idx2, elem2 in enumerate(numbers):
                        if idx != idx2:
                                distance = abs(elem - elem2) # compute gap
                                if distance < threshold:
                                        return True
        return False
"#;
        let unrelated = "def parse_headers(buf):\n    lines = buf.splitlines()\n    return {k: v for k, v in (l.split(':') for l in lines if ':' in l)}\n";
        let rows = [
            (0, "s-dup", "sid-dup", "code.defect_class", modified_code),
            (0, "s-clean", "sid-clean", "code.defect_class", unrelated),
            (1, "he-0", "tid-he-0", "target:humaneval-test", target_code),
        ];
        let buf = request(
            &["train", "target:humaneval-test"],
            &[(0, 1, true)],
            &[("identity_disjoint", 2), ("near_duplicate_disjoint", 2)],
            &rows,
        );
        let w = run(&buf, 2).expect("runs");
        assert_eq!(w.exclusions, b"sid-dup\n");
        let att = String::from_utf8(w.attestation).expect("utf8");
        assert!(att.contains("\"normalization\": {"), "{att}");
        assert!(att.contains("\"version\": \"lex-norm-v1\""), "{att}");
        assert!(att.contains("\"target:humaneval-test\""), "{att}");
        assert!(att.contains("\"clean\": true"), "{att}");
    }

    #[test]
    fn lex_norm_covers_pr_swe_and_security_families_and_skips_prose() {
        assert!(is_code_family("code.defect_class"));
        assert!(is_code_family("pr.review"));
        assert!(is_code_family("swe.patch"));
        assert!(is_code_family("security.vuln"));
        assert!(!is_code_family("intent.domain"));
        assert!(!is_code_family("email.reply"));

        let target_code = r#"
def verify_token(secret, payload):
    # original hmac check
    if not secret or not payload:
        return "missing_input"
    expected = compute_mac(secret, payload, 32)
    return expected == payload
"#;
        let modified_code = r#"
def verify_token(secret, payload):
    # rewritten comment one
    if not secret or not payload:
        # rewritten comment two
        return "different_error_message_here"
    # rewritten comment three
    expected = compute_mac(secret, payload, 9999)
    # rewritten comment four
    return expected == payload
"#;
        let unrelated = "def parse_csv(raw):\n    return [c.strip() for c in raw.split(',')]\n";
        let rows = [
            (0, "s-pr", "sid-pr", "pr.review", modified_code),
            (0, "s-swe", "sid-swe", "swe.patch", modified_code),
            (0, "s-sec", "sid-sec", "security.vuln", modified_code),
            (0, "s-prose", "sid-prose", "intent.domain", modified_code),
            (0, "s-clean", "sid-clean", "pr.review", unrelated),
            (1, "t-0", "tid-0", "target:cyberseceval", target_code),
        ];
        let buf = request(
            &["train", "target:cyberseceval"],
            &[(0, 1, true)],
            &[("identity_disjoint", 2), ("near_duplicate_disjoint", 2)],
            &rows,
        );
        let w = run(&buf, 2).expect("runs");
        let excluded: std::collections::BTreeSet<&str> = std::str::from_utf8(&w.exclusions)
            .expect("utf8")
            .lines()
            .collect();
        assert!(excluded.contains("sid-pr"), "{excluded:?}");
        assert!(excluded.contains("sid-swe"), "{excluded:?}");
        assert!(excluded.contains("sid-sec"), "{excluded:?}");
        assert!(!excluded.contains("sid-prose"), "{excluded:?}");
        assert!(!excluded.contains("sid-clean"), "{excluded:?}");
    }

    #[test]
    fn embedded_short_target_line_is_excluded_while_clean_row_is_not() {
        let rows = [
            (
                0,
                "s-embedded",
                "sid-embedded",
                "intent.domain",
                "which intent is this\nSet a timer for TEN minutes!\nother context words here",
            ),
            (
                0,
                "s-clean",
                "sid-clean",
                "intent.domain",
                "which intent is this\nsome unrelated line\nother unrelated context words here today",
            ),
            (1, "t-long", "tid-long", "tgt", LONG_A),
            (
                1,
                "t-short",
                "tid-short",
                "tgt",
                "Set a timer for ten minutes",
            ),
        ];
        let buf = request(
            &["train", "tgt"],
            &[(0, 1, true)],
            &[("identity_disjoint", 2), ("near_duplicate_disjoint", 2)],
            &rows,
        );
        let w = run(&buf, 2).expect("runs");
        assert_eq!(w.exclusions, b"sid-embedded\n");
    }

    #[test]
    fn an_empty_target_set_is_refused_by_the_scan_itself() {
        let rows = [(0, "s1", "sid-1", "fam.x", LONG_A)];
        let buf = request(&["src", "tgt"], &[(0, 1, true)], &[], &rows);
        let err = parse(&buf).expect("parses").scan(1).expect_err("refuses");
        assert!(err.contains("has no rows"), "{err}");
    }

    #[test]
    fn the_answer_does_not_depend_on_the_thread_count() {
        let mut rows: Vec<(u32, String, String, String, String)> = Vec::new();
        for i in 0..700 {
            let text = if i % 7 == 0 {
                format!("row {i} {LONG_A}")
            } else {
                format!(
                    "row {i} words {} {}",
                    i * 3,
                    LONG_B.split(' ').nth(i % 20).unwrap_or("")
                )
            };
            rows.push((
                0,
                format!("k{i:04}"),
                format!("id{}", i / 3),
                "f".into(),
                text,
            ));
        }
        rows.push((1, "v".into(), "vid".into(), "f".into(), LONG_A.into()));
        let refs: Vec<TestRow<'_>> = rows
            .iter()
            .map(|(a, b, c, d, e)| (*a, b.as_str(), c.as_str(), d.as_str(), e.as_str()))
            .collect();
        let buf = request(&["train", "val"], &[(0, 1, true)], &[("x", 2)], &refs);
        let one = run(&buf, 1).expect("runs");
        for threads in [2, 5, 64] {
            let many = run(&buf, threads).expect("runs");
            assert_eq!(many.pairs_tsv, one.pairs_tsv, "{threads} threads");
            assert_eq!(many.attestation, one.attestation, "{threads} threads");
        }
        assert_eq!(
            String::from_utf8(one.pairs_tsv)
                .expect("utf8")
                .lines()
                .count()
                - 1,
            100,
            "rows 0, 7, ..., 693 contain the val row"
        );
    }

    #[test]
    fn a_failed_or_missing_splitter_check_or_an_empty_target_is_not_clean() {
        let rows = [(0, "t", "id", "f", LONG_A), (1, "v", "vid", "f", LONG_B)];
        let not_clean = |checks: &[(&str, u8)], rows: &[TestRow<'_>]| {
            let w = run(
                &request(&["train", "val"], &[(0, 1, true)], checks, rows),
                1,
            )
            .expect("runs");
            String::from_utf8(w.attestation)
                .expect("utf8")
                .contains("\"clean\": false")
        };
        assert!(!not_clean(&[("a", 2)], &rows));
        assert!(not_clean(&[("a", 1)], &rows), "failed");
        assert!(not_clean(&[("a", 0)], &rows), "not run");
        assert!(not_clean(&[], &rows), "unstated");
        let empty_target = [
            (0, "t", "id", "f", LONG_A),
            (1, "v", "vid", "f", "   // comment only"),
        ];
        // Once reported "not clean" in the attestation; the positive control (M15) now refuses
        // the scan outright, which is stronger: no attestation exists to be misread.
        assert!(
            run(
                &request(
                    &["train", "val"],
                    &[(0, 1, true)],
                    &[("a", 2)],
                    &empty_target
                ),
                1
            )
            .is_err(),
            "nothing to compare against"
        );
    }

    #[test]
    fn malformed_requests_are_refused() {
        let rows = [(0, "t", "id", "f", LONG_A), (1, "v", "vid", "f", LONG_B)];
        let good = request(&["train", "val"], &[(0, 1, true)], &[("a", 2)], &rows);
        assert!(parse(&good).is_ok());
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(parse(&trailing).unwrap_err().contains("follow the last"));
        let tab = [(0, "t\tx", "id", "f", LONG_A)];
        let err = parse(&request(&["train", "val"], &[(0, 1, true)], &[], &tab)).unwrap_err();
        assert!(err.contains("TSV"), "{err}");
        let dup = [(0, "t", "id", "f", LONG_A), (0, "t", "id2", "f", LONG_B)];
        let err = parse(&request(&["train", "val"], &[(0, 1, true)], &[], &dup)).unwrap_err();
        assert!(err.contains("twice"), "{err}");
        let self_scan = request(&["train", "val"], &[(0, 0, true)], &[], &rows);
        assert!(
            parse(&self_scan)
                .unwrap_err()
                .contains("two different sets")
        );
        let two_sources = request(&["a", "b", "c"], &[(0, 2, true), (1, 2, true)], &[], &[]);
        assert!(
            parse(&two_sources)
                .unwrap_err()
                .contains("more than one source")
        );
        let unassigned = [(0, "t", "id", "f", "a\u{0378}b")];
        let err = parse(&request(
            &["train", "val"],
            &[(0, 1, true)],
            &[],
            &unassigned,
        ))
        .unwrap_err();
        assert!(err.contains("unassigned"), "{err}");
        let mut zero_threshold = good.clone();
        zero_threshold[16..24].copy_from_slice(&0.0f64.to_le_bytes());
        assert!(parse(&zero_threshold).unwrap_err().contains("threshold"));
    }

    const LONG_C: &str = "seven bright lanterns hung along the harbour wall while the night \
                          ferry waited for the last passengers to come aboard";

    /// Train rows: p1 (fam.p) holds a fam.p val row, p2 (fam.p) holds a fam.q val row, x1
    /// (fam.x) holds a fam.x val row; one held-out row of fam.p is reported only.
    fn scope_rows() -> [TestRow<'static>; 7] {
        [
            (0, "p1", "id-p1", "fam.p", LONG_A),
            (0, "p2", "id-p2", "fam.p", LONG_B),
            (0, "x1", "id-x1", "fam.x", LONG_C),
            (1, "vp", "vid-p", "fam.p", LONG_A),
            (1, "vq", "vid-q", "fam.q", LONG_B),
            (1, "vx", "vid-x", "fam.x", LONG_C),
            (2, "hp", "hid-p", "fam.p", LONG_A),
        ]
    }

    fn scoped_run(corpus: &str) -> Written {
        let buf = request_for(
            corpus,
            &["train", "val", "heldout"],
            &[(0, 1, true), (0, 2, false)],
            &[("identity_disjoint", 2), ("near_duplicate_disjoint", 2)],
            &scope_rows(),
        );
        run(&buf, 2).expect("runs")
    }

    #[test]
    fn a_same_family_pair_of_a_scoped_family_is_listed_but_not_enforced() {
        let w = scoped_run(
            "{\"rev\": \"x\", \"decisions_pool_same_family_not_enforced\": [\"fam.p\", \"fam.q\"]}",
        );
        let tsv = String::from_utf8(w.pairs_tsv).expect("utf8");
        // Every pair is still listed: p1->vp, p1->hp, p2->vq, x1->vx.
        assert_eq!(tsv.lines().count() - 1, 4, "{tsv}");
        // p1 hits only its own family (scoped): kept. p2 hits fam.q from fam.p: excluded.
        // x1's family is not in the scope: excluded.
        assert_eq!(w.exclusions, b"id-p2\nid-x1\n");
        let att = String::from_utf8(w.attestation).expect("utf8");
        assert!(att.contains("\"clean\": true"), "{att}");
        assert!(
            att.contains("\"remaining_hits\": {\n    \"val\": 0\n  }"),
            "{att}"
        );
        assert!(
            att.contains("\"pairs_same_family_not_enforced\": 1"),
            "{att}"
        );
        assert!(att.contains("\"same_family_not_enforced\": {"), "{att}");
        assert!(
            att.contains("\"source_identity_keys_not_excluded\": 1"),
            "{att}"
        );
        assert!(att.contains("neither excludes its source row"), "{att}");
    }

    #[test]
    fn without_a_scope_every_pair_of_an_enforced_scan_excludes_as_before() {
        let w = scoped_run("{\"rev\": \"x\"}");
        assert_eq!(w.exclusions, b"id-p1\nid-p2\nid-x1\n");
        let att = String::from_utf8(w.attestation).expect("utf8");
        assert!(!att.contains("same_family_not_enforced"), "{att}");
        assert!(!att.contains("neither excludes its source row"), "{att}");
    }

    #[test]
    fn a_malformed_scope_is_refused() {
        for (corpus, why) in [
            ("{\"decisions_pool_same_family_not_enforced\": []}", "empty"),
            (
                "{\"decisions_pool_same_family_not_enforced\": \"fam.p\"}",
                "not a list",
            ),
            (
                "{\"decisions_pool_same_family_not_enforced\": [\"b\", \"a\"]}",
                "byte-sorted",
            ),
            (
                "{\"decisions_pool_same_family_not_enforced\": [\"a\", \"a\"]}",
                "byte-sorted",
            ),
            (
                "{\"decisions_pool_same_family_not_enforced\": [\"\"]}",
                "empty",
            ),
            (
                "{\"decisions_pool_same_family_not_enforced\": [1]}",
                "non-string",
            ),
        ] {
            let buf = request_for(corpus, &["train", "val"], &[(0, 1, true)], &[], &[]);
            let err = parse(&buf).unwrap_err();
            assert!(err.contains(why), "{corpus}: {err}");
        }
    }

    #[test]
    fn json_strings_escape_what_json_requires_and_nothing_else() {
        assert_eq!(json_str("a\"b\\c\nd\u{1}é"), "\"a\\\"b\\\\c\\nd\\u0001é\"");
    }
}
