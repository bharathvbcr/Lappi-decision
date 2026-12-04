//! Per-row `loss_weight` through the shard format (ruling D4, 2026-12-04).
//!
//! **Format and versioning.** `SHARD_FORMAT` stays `qd-shard-v1`: the weights are an optional
//! side file, `loss_weight.npy` (int32 milli-units, one per sequence, 1000 = weight 1.0), pinned by
//! the header's optional `loss_weight_sha256`, which enters `shard_hash` only when set. That is the
//! rule every optional header pin here already follows (`exclusions_sha256`, `prompt_format`,
//! `purpose`), so every set written before the field existed still opens, hashes as it did and
//! reads at weight 1.0. A set that carries the file without the pin, or the pin without a matching
//! file, is refused: a weight is never silently ignored.

mod common;

use std::path::{Path, PathBuf};

use common::{copy_dir, fixture, fixture_open, open_and_drain, scratch};
use qd_train::ft_data::RealBatch;
use qd_train::objective::FtBatch;
use qd_train::shards::{
    Batch, LOSS_WEIGHT_NAME, MAX_LOSS_WEIGHT_MILLI, ShardError, ShardHeader, ShardReader,
    encode_loss_weights,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn train_shards() -> PathBuf {
    fixture().join("shards").join("train")
}

fn manifest() -> PathBuf {
    fixture().join("data").join("pool").join("train.json")
}

/// The writer's file for per-sequence milli-weights (a raw int32 array: the tests below also
/// need out-of-range values the writer refuses).
fn npy_i32(values: &[i32]) -> Vec<u8> {
    let mut header = format!(
        "{{'descr': '<i4', 'fortran_order': False, 'shape': ({},), }}",
        values.len()
    );
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn n_sequences() -> usize {
    common::open_train().len()
}

/// A copy of the fixture's train set. `file` is written as `loss_weight.npy` when given, and the
/// header pins `pin(file)` when that returns a hash; the header is re-hashed to stay valid.
fn copy_with(
    tag: &str,
    file: Option<&[u8]>,
    pin: Option<String>,
    edit: impl Fn(&mut ShardHeader),
) -> PathBuf {
    let dir = scratch(tag).join("train");
    copy_dir(&train_shards(), &dir);
    if let Some(bytes) = file {
        std::fs::write(dir.join(LOSS_WEIGHT_NAME), bytes).expect("write the weights");
    }
    let path = dir.join("header.json");
    let mut raw: Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read")).expect("json");
    let mut header = ShardHeader::from_json(&raw).expect("the fixture header verifies");
    if let Some(p) = pin {
        header.loss_weight_sha256 = p;
    }
    edit(&mut header);
    raw["shard_hash"] = json!(header.shard_hash().expect("hashes"));
    if !header.loss_weight_sha256.is_empty() {
        raw["loss_weight_sha256"] = json!(header.loss_weight_sha256);
    }
    raw["split"] = json!(header.split);
    std::fs::write(&path, raw.to_string()).expect("write header");
    dir
}

fn open(dir: &Path) -> Result<ShardReader, ShardError> {
    open_and_drain(
        dir,
        &manifest(),
        &fixture_open(std::sync::Arc::new(qd_train::files::OsFiles)),
    )
}

fn refused(dir: &Path, needle: &str) {
    let err = open(dir).expect_err("must be refused");
    assert!(err.to_string().contains(needle), "{needle:?} not in: {err}");
}

fn all_batches(r: &ShardReader) -> Vec<Batch> {
    r.batches(4096, 0, 0)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

/// Milli-weights that differ per sequence, so a misplaced weight shows.
fn weights(n: usize) -> Vec<i32> {
    (0..n)
        .map(|i| [500, 1000, 2000, 250, 1500][i % 5])
        .collect()
}

fn weighted(tag: &str, w: &[i32]) -> PathBuf {
    let bytes = npy_i32(w);
    copy_with(tag, Some(&bytes), Some(sha(&bytes)), |_| {})
}

#[test]
fn an_old_shard_set_reads_at_weight_one() {
    let reader = common::open_train();
    assert!(reader.header().loss_weight_sha256.is_empty());
    let batches = all_batches(&reader);
    assert!(!batches.is_empty());
    for b in batches {
        assert_eq!(b.loss_weight_milli, None);
        let rb = RealBatch::new(b).unwrap();
        for r in 0..rb.n_rows() {
            assert_eq!(rb.loss_weight(r), 1.0);
        }
    }
}

#[test]
fn the_weights_round_trip_to_the_row_that_owns_them() {
    let n = n_sequences();
    let w = weights(n);
    let reader = open(&weighted("roundtrip", &w)).expect("a weighted set opens");
    let mut seen = vec![false; n];
    for b in all_batches(&reader) {
        let got = b
            .loss_weight_milli
            .clone()
            .expect("a weighted set carries its weights");
        let rb = RealBatch::new(b).unwrap();
        for (r, &seq) in rb.batch().sequences.iter().enumerate() {
            assert_eq!(got[r], w[seq], "sequence {seq}");
            assert_eq!(rb.loss_weight(r), f64::from(w[seq]) / 1000.0);
            seen[seq] = true;
        }
    }
    assert!(seen.iter().all(|s| *s), "every sequence was read once");
}

#[test]
fn a_weighted_set_folds_differently_from_the_unweighted_one() {
    use qd_train::run_control::ConsumedPrefix;
    let n = n_sequences();
    let plain = all_batches(&common::open_train());
    let heavy = all_batches(&open(&weighted("fold", &weights(n))).unwrap());
    let digest = |bs: &[Batch]| {
        let mut p = ConsumedPrefix::new();
        for b in bs {
            b.fold_into(&mut p);
        }
        p.hexdigest()
    };
    assert_ne!(
        digest(&plain),
        digest(&heavy),
        "the digest of what was trained on binds the weights"
    );
}

#[test]
fn a_weight_file_without_the_header_pin_is_refused() {
    let bytes = npy_i32(&weights(n_sequences()));
    refused(
        &copy_with("nopin", Some(&bytes), None, |_| {}),
        "loss_weight",
    );
}

#[test]
fn a_header_pin_without_the_file_is_refused() {
    refused(
        &copy_with("nofile", None, Some("ab".repeat(32)), |_| {}),
        "absent",
    );
}

#[test]
fn an_edited_weight_file_fails_its_pin() {
    let n = n_sequences();
    let bytes = npy_i32(&weights(n));
    let mut edited = weights(n);
    edited[0] += 1;
    let dir = copy_with("edited", Some(&npy_i32(&edited)), Some(sha(&bytes)), |_| {});
    refused(&dir, "loss_weight_sha256");
}

#[test]
fn a_weight_outside_the_bound_or_the_wrong_shape_is_refused() {
    let n = n_sequences();
    for bad in [0, -1, MAX_LOSS_WEIGHT_MILLI + 1] {
        let mut w = weights(n);
        w[1] = bad;
        refused(&weighted("bound", &w), "weight");
    }
    refused(&weighted("short", &weights(n - 1)), "expected");
}

#[test]
fn the_pin_is_refused_on_a_set_that_is_not_a_training_set_and_when_malformed() {
    let bytes = npy_i32(&weights(n_sequences()));
    let bad_hex = copy_with(
        "badhex",
        Some(&bytes),
        Some("not-a-hash".to_owned()),
        |_| {},
    );
    refused(&bad_hex, "loss_weight_sha256");
    let dir = copy_with("val", Some(&bytes), Some(sha(&bytes)), |h| {
        h.split = "val".to_owned()
    });
    refused(&dir, "loss_weight_sha256");
}

#[test]
fn the_writer_encodes_the_pools_weights_exactly_and_refuses_what_would_round() {
    let n = n_sequences();
    let w: Vec<f64> = weights(n).iter().map(|m| f64::from(*m) / 1000.0).collect();
    let (bytes, digest) = encode_loss_weights(&w).expect("exact weights encode");
    assert_eq!(
        bytes,
        npy_i32(&weights(n)),
        "the writer's bytes are the int32 milli array"
    );
    assert_eq!(digest, sha(&bytes));
    // Written by the writer, pinned by its digest, the set opens and reads the pool's weights.
    let dir = copy_with("writer", Some(&bytes), Some(digest), |_| {});
    let reader = open(&dir).expect("a set written through the writer opens");
    let b = &all_batches(&reader)[0];
    assert_eq!(
        b.loss_weight(0),
        f64::from(weights(n)[b.sequences[0]]) / 1000.0
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 64.5, 0.0004, 1.0005] {
        assert!(
            encode_loss_weights(&[1.0, bad]).is_err(),
            "{bad} must be refused"
        );
    }
    assert_eq!(
        encode_loss_weights(&[1.0, 0.5, 64.0]).unwrap().0.len() % 4,
        0
    );
}
