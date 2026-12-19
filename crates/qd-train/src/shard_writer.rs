//! The shard writer: the Rust half of `python/qd_train/shards.py::write_shards` for letter
//! rows whose token ids are already made (ruling D5: data is built in Rust, and Python is the
//! oracle this is tested against).
//!
//! It owns no layout of its own. Every member name, dtype, constant and the header type are
//! [`crate::shards`]'s, the same ones [`ShardReader::open`](crate::shards::ShardReader::open)
//! checks, so the reader and the writer cannot describe two formats.
//!
//! # What it does not do
//!
//! It never tokenises and never renders: a sequence arrives as ids, its answer token last (the
//! caller's ids are lane T's pre-pass ids, the serve encoding, plus the gold letter's id). It
//! never cuts: a sequence over the recorded window is refused. It writes no span supervision:
//! a span sequence is refused, because no candidate set or span target is given to it.
//!
//! # What it writes, and in what order
//!
//! Sequences are written in `row_id` order (`write_shards` sorts its rows the same way), each
//! row's sequences in the order given. Every member is built in memory and checked first; then
//! the set is written into `<out>.partial` with `header.json` last, each file synced, and the
//! directory renamed to `<out>` only when every member is on disk. A run that stops before
//! the rename leaves no `<out>` for a reader to open.
//!
//! # Deliberate differences from `write_shards`, each stricter
//!
//! * The rows are matched to the manifest by `row_id` in both directions, not by content hash:
//!   this writer holds ids, not `DataRow`s, so it cannot recompute `row_content_hash`.
//! * Nothing is excluded: `allow_unencodable` and `allow_contradictions` have no counterpart.
//!   A row the writer cannot write, or a corpus that contradicts itself, fails the whole write.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::files::OsFiles;
use crate::held_out::{DataConfig, assert_path_not_held_out, hex, open_training_manifest};
use crate::npy::{self, Dtype};
use crate::npz;
use crate::pyjson;
use crate::shards::{
    COVERAGE_NAME, GOLD_ROLE, HEADER_NAME, LOSS_WEIGHT_NAME, NO_SPAN, OFFSETS_NAME, REMAP_FORMAT,
    REMAP_NAME, SEQUENCE_INDEX_FORMAT, SEQUENCE_INDEX_NAME, SHARD_EXPLICIT_MODEL_ARCHITECTURES,
    SLOT_CHOICE, SLOT_SCORE, SLOT_SPAN, SPAN_CHECK_NAME, SUPERVISION_NAME, ShardError, ShardHeader,
    TOKENS_NAME, WindowProvenance, bucket_for, encode_loss_weights, sha256_parts,
};
use crate::tristate::TriState;

/// `shards.CONTRADICTION_NAME`.
pub const CONTRADICTION_NAME: &str = "contradictions.json";
/// `shards.DEFAULT_MAX_SEQUENCES`.
pub const MAX_SEQUENCES: usize = 50_000_000;
/// `shards.DEFAULT_MAX_TOTAL_TOKENS`.
pub const MAX_TOTAL_TOKENS: u64 = 100_000_000_000;
/// `choose_buckets`' default boundary budget.
pub const DEFAULT_N_BUCKETS: usize = 32;
/// The suffix of the directory a set is written into before it is renamed into place.
pub const PARTIAL_SUFFIX: &str = ".partial";

/// `_coverage`'s detail for a write that excluded nothing.
const COVERAGE_DETAIL: &str = "every row in the manifest was tokenized into the shard set";
/// `_span_check`'s reason for a set with no span sequence.
const NO_SPAN_REASON: &str = "this shard set holds no SLOT_SPAN sequences, so there was no \
     line-to-token mapping to verify. 0 of 0 verified is not a pass.";

/// One sequence to write: a letter row's ids with its answer token last.
#[derive(Clone, Debug, PartialEq)]
pub struct WriterSequence {
    /// The manifest row it was made from.
    pub row_id: String,
    /// The request's slot name (`sequence_index.json`'s `slot_name`).
    pub slot_name: String,
    /// [`SLOT_CHOICE`] or [`SLOT_SCORE`]. A span or LM kind is refused.
    pub slot_kind: u8,
    /// Pre-remap token ids, the prompt then the gold answer token.
    pub ids: Vec<u32>,
    /// The row's loss weight (ruling D4): a multiple of 1/1000 in (0, 64].
    pub loss_weight: f64,
    /// The digest the manifest's `content_hash` for this row must equal, or `None` to bind by
    /// row id only. Every sequence of one write carries one, or none does.
    pub content_sha256: Option<String>,
}

/// The header's pins that are not derived from the sequences or the manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct WriterPins {
    /// The tokenizer the ids are from. The remap is the identity over `vocab_size` ids.
    pub tokenizer_hash: String,
    /// The tokenizer's vocabulary, which the identity remap covers.
    pub vocab_size: u64,
    /// `{module: sha256}` of the code that made the rows, or empty when none is recorded (the
    /// reader then reports `shard_code_current` as not run).
    pub code_fingerprint: BTreeMap<String, String>,
    /// The rule `code_fingerprint` was taken under.
    pub code_fingerprint_version: u64,
    /// The revision the rows were read at; empty when unknown.
    pub corpus_rev: String,
    /// The prompt layout the ids were rendered in.
    pub prompt_format: u64,
    /// sha256 of the exclusion list the rows passed through; empty when none.
    pub exclusions_sha256: String,
    /// The window the sequences were fitted to.
    pub window: Option<WindowProvenance>,
    /// The header's `created_at`, which no hash covers.
    pub created_at: String,
    /// Bucket boundaries; `None` chooses them by [`choose_buckets`].
    pub buckets: Option<Vec<u64>>,
    /// Model architecture family contract (`"hybrid_gdn"` or `"dense"`). Required on newly
    /// written v7 shards; an empty or unknown value is refused.
    pub model_architecture: String,
}

/// One write: where the set goes, the manifest it is bound to, and the door it passes.
pub struct WriteRequest<'a> {
    /// The training manifest, opened through the rule-3 door.
    pub manifest: &'a Path,
    /// The door's config.
    pub config: &'a DataConfig,
    /// Anchor for relative held-out roots.
    pub repo_root: &'a Path,
    /// Admit a manifest whose snapshot status is `not_run`, deliberately.
    pub allow_not_run_snapshot: bool,
    /// Where the set is for, as the door reads it (`crate::pool_rule`); production passes
    /// [`RunTarget::this_host`](crate::pool_rule::RunTarget::this_host).
    pub run_target: &'a crate::pool_rule::RunTarget,
    /// The shard directory; it must not exist, and neither may `<out>.partial`.
    pub out: &'a Path,
}

fn refuse(path: &Path, detail: impl Into<String>) -> ShardError {
    ShardError::Contract {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

/// `shards.choose_buckets`: the at-most-`n_buckets` boundaries that minimise total padding,
/// exactly, by the same divide-and-conquer dynamic programme with the same tie rule (the
/// smallest split point), so the same lengths give the same boundaries in both languages.
pub fn choose_buckets(lengths: &[u64], n_buckets: usize) -> Result<Vec<u64>, String> {
    if lengths.is_empty() {
        return Err("cannot choose buckets from zero lengths".to_owned());
    }
    if n_buckets == 0 {
        return Err("n_buckets must be >= 1, got 0".to_owned());
    }
    if lengths.contains(&0) {
        return Err("every length must be positive, got 0".to_owned());
    }
    let mut counts: BTreeMap<u64, i128> = BTreeMap::new();
    for &n in lengths {
        *counts.entry(n).or_default() += 1;
    }
    let distinct: Vec<i128> = counts.keys().map(|&v| i128::from(v)).collect();
    let m = distinct.len();
    if m <= n_buckets {
        return Ok(counts.keys().copied().collect());
    }
    let mut c = vec![0i128; m + 1];
    let mut s = vec![0i128; m + 1];
    for (i, (&v, &k)) in counts.iter().enumerate() {
        c[i + 1] = c[i] + k;
        s[i + 1] = s[i] + i128::from(v) * k;
    }
    let unreachable: i128 = 1 << 62;
    let mut prev = vec![unreachable; m + 1];
    prev[0] = 0;
    let mut splits: Vec<Vec<usize>> = Vec::with_capacity(n_buckets);
    for _ in 0..n_buckets {
        let mut cur = vec![unreachable; m + 1];
        let mut arg = vec![0usize; m + 1];
        let mut stack = vec![(1usize, m, 0usize, m - 1)];
        while let Some((lo, hi, opt_lo, opt_hi)) = stack.pop() {
            if lo > hi {
                continue;
            }
            let mid = (lo + hi) / 2;
            let top = (mid - 1).min(opt_hi);
            if top < opt_lo {
                return Err(format!(
                    "no split point in [{opt_lo}, {top}] for distinct length {mid}"
                ));
            }
            let mut best = (unreachable * 4, opt_lo);
            for cand in opt_lo..=top {
                let cost = prev[cand] + distinct[mid - 1] * (c[mid] - c[cand]) - (s[mid] - s[cand]);
                if cost < best.0 {
                    best = (cost, cand);
                }
            }
            cur[mid] = best.0;
            arg[mid] = best.1;
            if mid > lo {
                stack.push((lo, mid - 1, opt_lo, best.1));
            }
            stack.push((mid + 1, hi, best.1, opt_hi));
        }
        splits.push(arg);
        prev = cur;
    }
    let mut boundaries = Vec::new();
    let mut j = m;
    for arg in splits.iter().rev() {
        if j == 0 {
            break;
        }
        boundaries.push(distinct[j - 1] as u64);
        j = arg[j];
    }
    if j != 0 {
        return Err(format!(
            "bucket partition ended at distinct length {j}, not 0"
        ));
    }
    boundaries.sort_unstable();
    Ok(boundaries)
}

/// `corpus_contradictions` over letter rows: how many sequences share their prefix up to the
/// supervised position, and how many of those disagree about the gold (the last token).
fn contradictions(seqs: &[&WriterSequence]) -> (u64, Vec<Vec<usize>>) {
    let mut groups: HashMap<[u8; 32], Vec<usize>> = HashMap::new();
    let mut order: Vec<[u8; 32]> = Vec::new();
    for (i, s) in seqs.iter().enumerate() {
        let prefix: Vec<u8> = s.ids[..s.ids.len() - 1]
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        let key: [u8; 32] = Sha256::digest(&prefix).into();
        let members = groups.entry(key).or_default();
        if members.is_empty() {
            order.push(key);
        }
        members.push(i);
    }
    let mut sharing = 0u64;
    let mut contradicting = Vec::new();
    for key in order {
        let members = &groups[&key];
        if members.len() < 2 {
            continue;
        }
        sharing += members.len() as u64;
        let golds: HashSet<u32> = members
            .iter()
            .map(|&i| seqs[i].ids[seqs[i].ids.len() - 1])
            .collect();
        if golds.len() > 1 {
            contradicting.push(members.clone());
        }
    }
    (sharing, contradicting)
}

fn json_text(value: &Value, indent: usize, at: &Path) -> Result<Vec<u8>, ShardError> {
    let mut text = pyjson::dumps_indented(value, indent).map_err(|e| refuse(at, e.to_string()))?;
    text.push('\n');
    Ok(text.into_bytes())
}

fn le_bytes<T: Copy, const N: usize>(values: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|v| f(*v)).collect()
}

/// A set built in memory and checked, not yet on disk.
struct Built {
    header: ShardHeader,
    /// `(file name, bytes)`, `header.json` last.
    members: Vec<(String, Vec<u8>)>,
}

fn build(
    req: &WriteRequest<'_>,
    sequences: Vec<WriterSequence>,
    pins: &WriterPins,
) -> Result<Built, ShardError> {
    let at = req.manifest;
    let manifest = open_training_manifest(
        req.manifest,
        req.config,
        req.repo_root,
        req.allow_not_run_snapshot,
        req.run_target,
        &OsFiles,
    )?;
    if sequences.is_empty() {
        return Err(refuse(
            at,
            "no sequences. A shard set over zero sequences cannot be given a positive \
             n_sequences, and writing one would put an empty corpus behind a header that looks \
             like any other.",
        ));
    }
    if sequences.len() > MAX_SEQUENCES {
        return Err(refuse(
            at,
            format!("over the {MAX_SEQUENCES} sequence bound"),
        ));
    }
    if pins.vocab_size == 0 || pins.vocab_size > i32::MAX as u64 {
        return Err(refuse(
            at,
            format!("vocab_size {} is not in [1, {}]", pins.vocab_size, i32::MAX),
        ));
    }
    if !SHARD_EXPLICIT_MODEL_ARCHITECTURES.contains(&pins.model_architecture.as_str()) {
        return Err(refuse(
            at,
            format!(
                "model_architecture {:?} is not one of {SHARD_EXPLICIT_MODEL_ARCHITECTURES:?}: \
                 newly written v7 shards require an explicit model architecture",
                pins.model_architecture
            ),
        ));
    }
    // Content binding is all or nothing: a set bound by content for some rows and by id for
    // others would read as content-bound while carrying rows nothing re-derived.
    let bound = sequences
        .iter()
        .filter(|s| s.content_sha256.is_some())
        .count();
    if bound != 0 && bound != sequences.len() {
        return Err(refuse(
            at,
            format!(
                "{bound} of {} sequences carry a content digest; a write binds every row by \
                 content or none",
                sequences.len()
            ),
        ));
    }
    // Every row the manifest admits has a sequence, and every sequence's row is admitted.
    let mut keys: HashSet<(&str, &str)> = HashSet::new();
    let mut rows: HashSet<&str> = HashSet::new();
    for s in &sequences {
        let where_ = format!("row {:?} slot {:?}", s.row_id, s.slot_name);
        if !keys.insert((s.row_id.as_str(), s.slot_name.as_str())) {
            return Err(refuse(at, format!("{where_} appears more than once")));
        }
        rows.insert(s.row_id.as_str());
        if !manifest.row_ids.contains(&s.row_id) {
            return Err(refuse(
                at,
                format!(
                    "{where_}: the manifest does not contain this row. The manifest is what rule 3 \
                     cleared, so a row that is not in it has not been cleared by anything."
                ),
            ));
        }
        if let Some(want) = &s.content_sha256 {
            let recorded = manifest
                .content_hashes
                .get(&s.row_id)
                .map(String::as_str)
                .unwrap_or("");
            if recorded != want {
                return Err(refuse(
                    at,
                    format!(
                        "{where_}: the manifest's content_hash is {recorded:?} but the row's \
                         content hashes to {want:?}. The manifest cleared other content under \
                         this row id."
                    ),
                ));
            }
        }
        match s.slot_kind {
            SLOT_CHOICE | SLOT_SCORE => {}
            SLOT_SPAN => {
                return Err(refuse(
                    at,
                    format!(
                        "{where_} is a span slot. This writer carries no span target or \
                         line-start candidates, so a span sequence would train the letter \
                         channel to abstain"
                    ),
                ));
            }
            other => {
                return Err(refuse(
                    at,
                    format!("{where_} has slot kind {other}, which an FT shard set does not carry"),
                ));
            }
        }
        if s.ids.len() < 2 {
            return Err(refuse(
                at,
                format!(
                    "{where_} holds {} token(s). A training example is a prompt followed by its \
                     answer token, so it needs at least two",
                    s.ids.len()
                ),
            ));
        }
        if let Some(id) = s.ids.iter().find(|&&id| u64::from(id) >= pins.vocab_size) {
            return Err(refuse(
                at,
                format!(
                    "{where_} holds token id {id}, outside the {} ids the identity remap covers",
                    pins.vocab_size
                ),
            ));
        }
        if let Some(w) = &pins.window
            && s.ids.len() as u64 > w.tokens
        {
            return Err(refuse(
                at,
                format!(
                    "{where_} is {} tokens, over the {}-token {} window. Refused, never cut: the \
                     cut is the pre-pass's (qd_runtime::window::fit_request)",
                    s.ids.len(),
                    w.tokens,
                    w.path
                ),
            ));
        }
    }
    if let Some(missing) = manifest.row_ids.iter().find(|r| !rows.contains(r.as_str())) {
        return Err(refuse(
            at,
            format!(
                "{} manifest row(s) have no sequence, first {missing:?}. The header would pin a \
                 data_snapshot_hash for a corpus larger than what was written",
                manifest.row_ids.len() - rows.len()
            ),
        ));
    }
    // Every weight is checked before anything else is built (encode refuses a bad one).
    let weights: Vec<f64> = sequences.iter().map(|s| s.loss_weight).collect();
    encode_loss_weights(&weights).map_err(|e| refuse(at, e))?;
    if manifest.split != "train" && weights.iter().any(|w| *w != 1.0) {
        return Err(refuse(
            at,
            format!(
                "a loss weight other than 1.0 on the {:?} split. Only a train set carries loss \
                 weights, because a gate scores the population as it was measured",
                manifest.split
            ),
        ));
    }

    let mut ordered: Vec<&WriterSequence> = sequences.iter().collect();
    ordered.sort_by(|a, b| a.row_id.cmp(&b.row_id));
    let lengths: Vec<u64> = ordered.iter().map(|s| s.ids.len() as u64).collect();
    let total_tokens: u64 = lengths.iter().sum();
    if total_tokens > MAX_TOTAL_TOKENS {
        return Err(refuse(
            at,
            format!("over the {MAX_TOTAL_TOKENS} token bound"),
        ));
    }
    let buckets = match &pins.buckets {
        Some(b) => b.clone(),
        None => choose_buckets(&lengths, DEFAULT_N_BUCKETS).map_err(|e| refuse(at, e))?,
    };
    for (s, &n) in ordered.iter().zip(&lengths) {
        bucket_for(n, &buckets).map_err(|e| {
            refuse(
                at,
                format!("row {:?} slot {:?}: {e}", s.row_id, s.slot_name),
            )
        })?;
    }
    let (sharing, contradicting) = contradictions(&ordered);
    if let Some(first) = contradicting.first() {
        let rows: Vec<&str> = first.iter().map(|&i| ordered[i].row_id.as_str()).collect();
        return Err(refuse(
            at,
            format!(
                "{} sequence(s) in {} group(s) share a prefix up to their supervised position and \
                 disagree about the gold, so no parameters fit both; first group: rows {rows:?}",
                contradicting.iter().map(Vec::len).sum::<usize>(),
                contradicting.len()
            ),
        ));
    }

    let n = ordered.len();
    let index = json!({
        "format": SEQUENCE_INDEX_FORMAT,
        "rows_in": rows.len(),
        "role": GOLD_ROLE,
        "sequences": ordered.iter().map(|s| json!({
            "row_id": s.row_id, "slot_name": s.slot_name, "slot_kind": s.slot_kind,
        })).collect::<Vec<_>>(),
        "excluded": Vec::<Value>::new(),
    });
    let index_bytes = json_text(&index, 1, at)?;
    let ordered_weights: Vec<f64> = ordered.iter().map(|s| s.loss_weight).collect();
    // Omitted when every sequence weighs 1.0, as `write_shards` omits it.
    let weight_file = if ordered_weights.iter().any(|w| *w != 1.0) {
        Some(encode_loss_weights(&ordered_weights).map_err(|e| refuse(at, e))?)
    } else {
        None
    };

    // The identity remap over the tokenizer's vocabulary, the only one an ojas tower takes.
    let vocab =
        usize::try_from(pins.vocab_size).map_err(|_| refuse(at, "vocab_size exceeds usize"))?;
    let identity: Vec<i32> = (0..vocab as i32).collect();
    let identity_bytes = le_bytes(&identity, i32::to_le_bytes);
    let remap_hash = sha256_parts(&[
        REMAP_FORMAT.as_bytes(),
        pins.tokenizer_hash.as_bytes(),
        vocab.to_string().as_bytes(),
        &identity_bytes,
    ]);
    let identity_npy = npy::encode(Dtype::I32, &[vocab], &identity_bytes)
        .map_err(|e| refuse(at, e.to_string()))?;
    let remap_npz = npz::write_stored(&[
        ("old_to_new", identity_npy.as_slice()),
        ("new_to_old", identity_npy.as_slice()),
    ])
    .map_err(|e| refuse(at, e.to_string()))?;
    let remap_json = json!({
        "format": REMAP_FORMAT,
        "tokenizer_hash": pins.tokenizer_hash,
        "source_vocab_size": vocab,
        "vocab_size": vocab,
        "special_ids": Vec::<Value>::new(),
        "remap_hash": remap_hash,
    });

    let header = ShardHeader {
        split: manifest.split.clone(),
        data_snapshot_hash: manifest.data_snapshot_hash.clone(),
        tokenizer_hash: pins.tokenizer_hash.clone(),
        remap_hash,
        vocab_size: pins.vocab_size,
        n_sequences: n as u64,
        total_tokens,
        max_seq_len: lengths.iter().copied().max().unwrap_or(0),
        buckets,
        code_fingerprint: pins.code_fingerprint.clone(),
        corpus_rev: pins.corpus_rev.clone(),
        sequence_index_hash: hex(&Sha256::digest(&index_bytes)),
        span_collapse_policy: String::new(),
        report_only: false,
        exclusions_sha256: pins.exclusions_sha256.clone(),
        contrast_rows: None,
        prompt_format: pins.prompt_format,
        code_fingerprint_version: pins.code_fingerprint_version,
        purpose: String::new(),
        loss_weight_sha256: weight_file
            .as_ref()
            .map(|(_, d)| d.clone())
            .unwrap_or_default(),
        window: pins.window.clone(),
        packed: false,
        model_architecture: pins.model_architecture.clone(),
    };
    // The reader's own parse: a header it would refuse is never written.
    let header_value = header
        .to_json(&pins.created_at)
        .map_err(|e| refuse(at, e.to_string()))?;
    ShardHeader::from_json(&header_value).map_err(|e| refuse(at, e))?;

    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0i64);
    for &len in &lengths {
        offsets.push(offsets[offsets.len() - 1] + len as i64);
    }
    let tokens: Vec<u8> = ordered
        .iter()
        .flat_map(|s| le_bytes(&s.ids, u32::to_le_bytes))
        .collect();
    let kinds: Vec<u8> = ordered.iter().map(|s| s.slot_kind).collect();
    let target: Vec<i32> = lengths.iter().map(|&l| l as i32 - 2).collect();
    let spans = vec![NO_SPAN; 2 * n];
    let cand_offsets = vec![0i64; n + 1];
    let e = |r: Result<Vec<u8>, npy::NpyError>| r.map_err(|e| refuse(at, e.to_string()));
    let sup = [
        ("slot_kind", e(npy::encode(Dtype::U8, &[n], &kinds))?),
        (
            "target_index",
            e(npy::encode(
                Dtype::I32,
                &[n],
                &le_bytes(&target, i32::to_le_bytes),
            ))?,
        ),
        (
            "span_target",
            e(npy::encode(
                Dtype::I32,
                &[n, 2],
                &le_bytes(&spans, i32::to_le_bytes),
            ))?,
        ),
        (
            "candidate_offsets",
            e(npy::encode(
                Dtype::I64,
                &[n + 1],
                &le_bytes(&cand_offsets, i64::to_le_bytes),
            ))?,
        ),
        (
            "candidate_positions",
            e(npy::encode(Dtype::I32, &[0], &[]))?,
        ),
    ];
    let sup_refs: Vec<(&str, &[u8])> = sup.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let supervision = npz::write_stored(&sup_refs).map_err(|e| refuse(at, e.to_string()))?;
    let tri = |t: TriState, field: &str| {
        t.to_json(field)
            .map_err(|e| refuse(at, e.to_string()))
            .and_then(|v| json_text(&v, 2, at))
    };
    let n_rows = rows.len() as u64;
    let coverage = tri(
        TriState::Ran {
            passed: true,
            value: Value::from(n_rows),
            coverage: Some(crate::tristate::Coverage {
                n: n_rows,
                n_total: n_rows,
            }),
            detail: COVERAGE_DETAIL.to_owned(),
        },
        COVERAGE_NAME,
    )?;
    let span_check = tri(TriState::not_run(NO_SPAN_REASON), SPAN_CHECK_NAME)?;
    let contradictions_json = json!({
        "sequences": n,
        "rows_sharing_a_prefix": sharing,
        "contradicting_groups": 0,
        "contradicting_rows": 0,
        "per_kind": {},
        "examples": [],
        "allowed": false,
    });

    let mut members: Vec<(String, Vec<u8>)> = vec![(SEQUENCE_INDEX_NAME.to_owned(), index_bytes)];
    if let Some((bytes, _)) = weight_file {
        members.push((LOSS_WEIGHT_NAME.to_owned(), bytes));
    }
    members.push((TOKENS_NAME.to_owned(), tokens));
    members.push((
        OFFSETS_NAME.to_owned(),
        e(npy::encode(
            Dtype::I64,
            &[n + 1],
            &le_bytes(&offsets, i64::to_le_bytes),
        ))?,
    ));
    members.push((SUPERVISION_NAME.to_owned(), supervision));
    members.push((COVERAGE_NAME.to_owned(), coverage));
    members.push((SPAN_CHECK_NAME.to_owned(), span_check));
    members.push((
        CONTRADICTION_NAME.to_owned(),
        json_text(&contradictions_json, 2, at)?,
    ));
    members.push((format!("{REMAP_NAME}.npz"), remap_npz));
    members.push((format!("{REMAP_NAME}.json"), json_text(&remap_json, 2, at)?));
    members.push((HEADER_NAME.to_owned(), json_text(&header_value, 2, at)?));
    Ok(Built { header, members })
}

/// A set written into `<out>.partial` and not yet renamed into place. Dropping it without
/// [`Staged::commit`] removes the partial directory.
pub struct Staged {
    partial: PathBuf,
    out: PathBuf,
    header: ShardHeader,
    committed: bool,
}

impl Staged {
    /// The partial directory the members are in.
    pub fn partial(&self) -> &Path {
        &self.partial
    }

    /// Rename `<out>.partial` to `<out>` and sync the parent directory: the set appears whole.
    pub fn commit(mut self) -> Result<ShardHeader, ShardError> {
        if self.out.exists() {
            return Err(refuse(
                &self.out,
                "appeared while the set was being written",
            ));
        }
        fs::rename(&self.partial, &self.out).map_err(|source| ShardError::Io {
            path: self.out.clone(),
            source,
        })?;
        self.committed = true;
        if let Some(parent) = self.out.parent()
            && let Ok(dir) = fs::File::open(parent)
        {
            dir.sync_all().map_err(|source| ShardError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        Ok(self.header.clone())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.committed {
            // Best effort: the partial directory is never what a reader is pointed at.
            let _removed = fs::remove_dir_all(&self.partial);
        }
    }
}

/// Build, check and write every member into `<out>.partial`, `header.json` last, each file
/// synced. Nothing is renamed: [`Staged::commit`] does that.
pub fn stage(
    req: &WriteRequest<'_>,
    sequences: Vec<WriterSequence>,
    pins: &WriterPins,
) -> Result<Staged, ShardError> {
    assert_path_not_held_out(req.out, req.config, req.repo_root)?;
    let partial = PathBuf::from(format!("{}{PARTIAL_SUFFIX}", req.out.display()));
    if req.out.exists() {
        return Err(refuse(
            req.out,
            "exists: a shard set is written once, into a new directory",
        ));
    }
    if partial.exists() {
        return Err(refuse(
            &partial,
            "exists from an interrupted write; look at it, then remove it",
        ));
    }
    let built = build(req, sequences, pins)?;
    fs::create_dir_all(&partial).map_err(|source| ShardError::Io {
        path: partial.clone(),
        source,
    })?;
    let staged = Staged {
        partial,
        out: req.out.to_path_buf(),
        header: built.header,
        committed: false,
    };
    for (name, bytes) in &built.members {
        let path = staged.partial.join(name);
        let io = |source| ShardError::Io {
            path: path.clone(),
            source,
        };
        let mut f = fs::File::create(&path).map_err(io)?;
        f.write_all(bytes).map_err(io)?;
        f.sync_all().map_err(io)?;
    }
    Ok(staged)
}

/// [`stage`] then [`Staged::commit`]: the whole write.
pub fn write_shard_set(
    req: &WriteRequest<'_>,
    sequences: Vec<WriterSequence>,
    pins: &WriterPins,
) -> Result<ShardHeader, ShardError> {
    stage(req, sequences, pins)?.commit()
}
