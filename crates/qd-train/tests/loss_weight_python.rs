//! The Python shard writer's loss-weight set, read by the Rust reader (ruling D4, lane P).
//!
//! `fixtures/shards-tiny-weighted` is written by `python/qd_train/shards.py` through
//! `tools/qd_train_oracle_shards.py --weighted`: the train rows carry a cycle of pool weights
//! (0.5, 1.0, 2.0, 0.25, 1.5) in `DataRow.metadata`, and the writer emits `loss_weight.npy` and the
//! header's `loss_weight_sha256`. `expected_weights.json` is derived by the tool from the cycle and
//! the sequence index, never from the file. Rust must (1) open the set, which re-hashes the header
//! with the pin Python wrote, (2) read the weights Python intended, in the sequence order Python
//! wrote, and (3) find that its own `encode_loss_weights` makes Python's file byte for byte.

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use common::pins::{self, Form};
use qd_train::files::OsFiles;
use qd_train::held_out::DataConfig;
use qd_train::shards::{
    LOSS_WEIGHT_NAME, LOSS_WEIGHT_UNIT, ShardOpen, ShardReader, encode_loss_weights,
};
use serde_json::Value;

fn root() -> PathBuf {
    pins::verified(
        &common::crate_dir()
            .join("tests")
            .join("fixtures")
            .join("shards-tiny-weighted"),
        Form::Sha256Sums,
    )
}

fn open() -> ShardReader {
    let root = root();
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        root.clone(),
        common::qd_data_dir(),
        qd_train::pool_rule::RunTarget::this_host(),
    );
    opts.expect_rev = Some(common::corpus_rev());
    opts.allow_stale_code = true;
    opts.files = Arc::new(OsFiles);
    ShardReader::open(
        &root.join("shards").join("train"),
        &root.join("data").join("pool").join("train.json"),
        &opts,
    )
    .expect("the Python-written weighted set opens through the Rust door")
}

fn expected_milli() -> Vec<i32> {
    let text = std::fs::read_to_string(root().join("expected_weights.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v["milli"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| i32::try_from(m.as_i64().unwrap()).unwrap())
        .collect()
}

#[test]
fn rust_reads_the_weights_python_wrote_in_python_sequence_order() {
    let expected = expected_milli();
    let reader = open();
    assert_eq!(reader.len(), expected.len());
    assert!(
        expected
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            > 1,
        "the fixture's weights must differ per sequence"
    );
    let header = reader.header();
    assert_eq!(header.loss_weight_sha256.len(), 64);
    let mut seen = vec![false; expected.len()];
    for batch in reader.batches(4096, 0, 0).unwrap() {
        let batch = batch.unwrap();
        let got = batch
            .loss_weight_milli
            .clone()
            .expect("a weighted set carries its weights");
        for (row, &seq) in batch.sequences.iter().enumerate() {
            assert_eq!(got[row], expected[seq], "sequence {seq}");
            assert_eq!(
                batch.loss_weight(row),
                f64::from(expected[seq]) / f64::from(LOSS_WEIGHT_UNIT)
            );
            seen[seq] = true;
        }
    }
    assert!(seen.iter().all(|s| *s), "every sequence was read once");
}

#[test]
fn rusts_encoder_makes_pythons_file_and_pin_byte_for_byte() {
    let expected = expected_milli();
    let weights: Vec<f64> = expected
        .iter()
        .map(|m| f64::from(*m) / f64::from(LOSS_WEIGHT_UNIT))
        .collect();
    let (bytes, digest) = encode_loss_weights(&weights).expect("exact weights encode");
    let file = std::fs::read(root().join("shards").join("train").join(LOSS_WEIGHT_NAME)).unwrap();
    assert_eq!(
        bytes, file,
        "Python's loss_weight.npy is Rust's encoding of the same weights"
    );
    assert_eq!(digest, open().header().loss_weight_sha256);
}
