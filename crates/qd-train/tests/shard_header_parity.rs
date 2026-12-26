//! The Rust shard reader hashes and validates a `header.json` exactly as
//! `python/qd_train/artifacts.py::ShardHeader` does, including the three optional pins v5 added:
//! `exclusions_sha256`, `contrast_rows` and `prompt_format`, each hashed only when present (when
//! not 1, for `prompt_format`), so every v4 header still verifies.
//!
//! The v5 headers below were written by Python, not by this crate, so a drift on either side
//! fails here. They are `ShardHeader(...).to_json()` from `python/qd_train/artifacts.py` at the
//! commit that added `prompt_format`, printed with `json.dumps(..., sort_keys=True)`; the field
//! values are synthetic. The v4 header is the tracked `shards-tiny` fixture's, written before any
//! of the three existed.
//!
//! Before this change the reader hashed none of the three, so it refused every v5 header as
//! "modified after it was written".

mod common;

use qd_train::shards::ShardHeader;
use serde_json::{Value, json};

/// `split=train`, `span_collapse_policy=refuse-gold`, `exclusions_sha256`, `contrast_rows` and
/// `prompt_format=2`: every optional pin a v5 train set can carry.
const V5_TRAIN: &str = r#"{"buckets": [1024, 2048], "code_fingerprint": {"mixture.py": "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd", "render.py": "abababababababababababababababababababababababababababababababab"}, "contrast_rows": {"count": 2000, "seed": 20260919, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}, "corpus_rev": "92e1c74", "created_at": "2026-10-02T12:00:00+00:00", "data_snapshot_hash": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", "dtype": "uint32", "exclusions_sha256": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", "format": "qd-shard-v1", "max_seq_len": 2048, "n_sequences": 3, "packed": false, "prompt_format": 2, "remap_hash": "9999999999999999999999999999999999999999999999999999999999999999", "sequence_index_hash": "5555555555555555555555555555555555555555555555555555555555555555", "shard_hash": "d816dbfe587ddde55f0ddc471a4dee232be6bdfa86c836b2afe3048033b6e974", "span_collapse_policy": "refuse-gold", "split": "train", "tokenizer_hash": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927", "total_tokens": 4097, "vocab_size": 248320}"#;

/// A report-only val set of format 2: `prompt_format` without the train-only pins.
const V5_VAL_REPORT_ONLY: &str = r#"{"buckets": [1024, 2048], "code_fingerprint": {"mixture.py": "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd", "render.py": "abababababababababababababababababababababababababababababababab"}, "corpus_rev": "92e1c74", "created_at": "2026-10-02T12:00:00+00:00", "data_snapshot_hash": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", "dtype": "uint32", "format": "qd-shard-v1", "max_seq_len": 2048, "n_sequences": 3, "packed": false, "prompt_format": 2, "remap_hash": "9999999999999999999999999999999999999999999999999999999999999999", "report_only": true, "sequence_index_hash": "5555555555555555555555555555555555555555555555555555555555555555", "shard_hash": "6ec84e5f67a901100ed7c779d9f6906bf12cbcd971492511ee0333c3ff5113cd", "split": "val", "tokenizer_hash": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927", "total_tokens": 4097, "vocab_size": 248320}"#;

/// `exclusions_sha256` alone (format 1, no contrast rows).
const V5_EXCLUSIONS_ONLY: &str = r#"{"buckets": [1024, 2048], "code_fingerprint": {"mixture.py": "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd", "render.py": "abababababababababababababababababababababababababababababababab"}, "corpus_rev": "92e1c74", "created_at": "2026-10-02T12:00:00+00:00", "data_snapshot_hash": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", "dtype": "uint32", "exclusions_sha256": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", "format": "qd-shard-v1", "max_seq_len": 2048, "n_sequences": 3, "packed": false, "remap_hash": "9999999999999999999999999999999999999999999999999999999999999999", "sequence_index_hash": "5555555555555555555555555555555555555555555555555555555555555555", "shard_hash": "aae799287ea6e23878bcf284fb85afa6bed3da2ae9f506650f2ed2b5435ec186", "split": "train", "tokenizer_hash": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927", "total_tokens": 4097, "vocab_size": 248320}"#;

/// `contrast_rows` alone (format 1, no exclusion list).
const V5_CONTRAST_ONLY: &str = r#"{"buckets": [1024, 2048], "code_fingerprint": {"mixture.py": "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd", "render.py": "abababababababababababababababababababababababababababababababab"}, "contrast_rows": {"count": 7, "seed": 0, "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}, "corpus_rev": "92e1c74", "created_at": "2026-10-02T12:00:00+00:00", "data_snapshot_hash": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", "dtype": "uint32", "format": "qd-shard-v1", "max_seq_len": 2048, "n_sequences": 3, "packed": false, "remap_hash": "9999999999999999999999999999999999999999999999999999999999999999", "sequence_index_hash": "5555555555555555555555555555555555555555555555555555555555555555", "shard_hash": "caeae7c8816438156fd5e7fe6e18ba0dce5940e38379a601ab07639295d1abe1", "split": "train", "tokenizer_hash": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927", "total_tokens": 4097, "vocab_size": 248320}"#;

fn parse(text: &str) -> Value {
    serde_json::from_str(text).expect("a Python-written header is JSON")
}

/// `from_json` accepts `raw` and re-derives the shard_hash Python recorded.
#[track_caller]
fn verifies(raw: &Value) -> ShardHeader {
    let header = ShardHeader::from_json(raw).unwrap_or_else(|e| panic!("refused: {e}"));
    assert_eq!(
        Value::from(header.shard_hash().expect("hashes")),
        raw["shard_hash"],
        "the Rust hash of a Python-written header"
    );
    header
}

/// `from_json` refuses `raw`, and the refusal names `needle`.
#[track_caller]
fn refused(raw: &Value, needle: &str) {
    match ShardHeader::from_json(raw) {
        Err(e) => assert!(e.contains(needle), "{needle:?} not in: {e}"),
        Ok(_) => panic!("a header that must be refused was accepted: {raw}"),
    }
}

#[test]
fn every_python_written_v5_header_verifies_with_the_hash_python_recorded() {
    for text in [
        V5_TRAIN,
        V5_VAL_REPORT_ONLY,
        V5_EXCLUSIONS_ONLY,
        V5_CONTRAST_ONLY,
    ] {
        verifies(&parse(text));
    }
}

#[test]
fn the_v4_fixture_header_still_verifies_as_it_was_written() {
    let path = common::fixture()
        .join("shards")
        .join("train")
        .join("header.json");
    let raw: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for key in ["prompt_format", "exclusions_sha256", "contrast_rows"] {
        assert!(raw.get(key).is_none(), "the v4 fixture predates {key}");
    }
    verifies(&raw);
}

/// One edit to a parsed header: what it does, and the edit.
type Edit = (&'static str, fn(&mut Value));

/// Each v5 pin is covered by the hash: changed or removed, the header is refused as modified.
#[test]
fn each_v5_pin_is_covered_by_the_hash() {
    // Not vacuous: unedited, the header verifies, so each refusal below is the edit's.
    verifies(&parse(V5_TRAIN));
    let edits: [Edit; 7] = [
        ("prompt_format 2 -> 3", |v| v["prompt_format"] = json!(3)),
        ("prompt_format removed", |v| {
            v.as_object_mut().unwrap().remove("prompt_format");
        }),
        ("prompt_format 2 -> 1", |v| v["prompt_format"] = json!(1)),
        ("exclusions changed", |v| {
            v["exclusions_sha256"] = json!("f".repeat(64))
        }),
        ("exclusions removed", |v| {
            v.as_object_mut().unwrap().remove("exclusions_sha256");
        }),
        ("contrast count changed", |v| {
            v["contrast_rows"]["count"] = json!(1999)
        }),
        ("contrast removed", |v| {
            v.as_object_mut().unwrap().remove("contrast_rows");
        }),
    ];
    for (what, edit) in edits {
        let mut raw = parse(V5_TRAIN);
        edit(&mut raw);
        match ShardHeader::from_json(&raw) {
            Err(e) => assert!(e.contains("modified after it was written"), "{what}: {e}"),
            Ok(_) => panic!("{what}: an edited header verified"),
        }
    }
}

/// `prompt_format: 1` stated explicitly hashes as absent: format 1 is what every header without
/// the field means.
#[test]
fn an_explicit_prompt_format_of_1_hashes_as_absent() {
    let mut raw = parse(V5_EXCLUSIONS_ONLY);
    raw["prompt_format"] = json!(1);
    verifies(&raw);
}

/// The same refusals `ShardHeader.__post_init__` / `from_json` / `ContrastRows` make, checked
/// before the hash: a malformed pin is refused for what it is, not as a hash mismatch.
#[test]
fn a_malformed_v5_pin_is_refused_as_python_refuses_it() {
    for bad in [
        json!(0),
        json!(-1),
        json!(true),
        json!("2"),
        json!(2.0),
        json!(null),
    ] {
        let mut raw = parse(V5_TRAIN);
        raw["prompt_format"] = bad;
        refused(&raw, "prompt_format");
    }

    let mut raw = parse(V5_TRAIN);
    raw["exclusions_sha256"] = json!("E".repeat(64));
    refused(&raw, "not a lower-case sha256");
    let mut raw = parse(V5_VAL_REPORT_ONLY);
    raw["exclusions_sha256"] = json!("e".repeat(64));
    refused(&raw, "removes train rows only");

    for (field, bad, needle) in [
        ("count", json!(0), "not a positive int"),
        ("count", json!(true), "not a positive int"),
        ("count", json!(3.0), "not a positive int"),
        ("sha256", json!("A".repeat(64)), "not a lower-case sha256"),
        ("seed", json!(-1), "not a non-negative int"),
        ("seed", json!(false), "not a non-negative int"),
    ] {
        let mut raw = parse(V5_TRAIN);
        raw["contrast_rows"][field] = bad;
        refused(&raw, needle);
    }
    let mut raw = parse(V5_TRAIN);
    raw["contrast_rows"]["extra"] = json!(1);
    refused(&raw, "{count, sha256, seed}");
    let mut raw = parse(V5_TRAIN);
    raw["contrast_rows"] = json!([2000]);
    refused(&raw, "{count, sha256, seed}");
    let mut raw = parse(V5_VAL_REPORT_ONLY);
    raw["contrast_rows"] = json!({"count": 7, "sha256": "b".repeat(64), "seed": 0});
    refused(&raw, "train rows only");
}

/// Fable's ruling 3: `purpose: parity`, a train set (the exclusions-only header without its
/// exclusion list) and the same shape as a val set. Written by Python's `ShardHeader.to_json()`
/// with `purpose="parity"`, printed with `json.dumps(..., sort_keys=True)`.
const V6_PARITY_TRAIN: &str = r#"{"buckets": [1024, 2048], "code_fingerprint": {"mixture.py": "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd", "render.py": "abababababababababababababababababababababababababababababababab"}, "corpus_rev": "92e1c74", "created_at": "2026-10-02T12:00:00+00:00", "data_snapshot_hash": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", "dtype": "uint32", "format": "qd-shard-v1", "max_seq_len": 2048, "n_sequences": 3, "packed": false, "purpose": "parity", "remap_hash": "9999999999999999999999999999999999999999999999999999999999999999", "sequence_index_hash": "5555555555555555555555555555555555555555555555555555555555555555", "shard_hash": "b833b2ebe4638db3e250504dd29047db74e9d6441b60a96d56c231feaa9ead77", "split": "train", "tokenizer_hash": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927", "total_tokens": 4097, "vocab_size": 248320}"#;

const V6_PARITY_VAL: &str = r#"{"buckets": [1024, 2048], "code_fingerprint": {"mixture.py": "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd", "render.py": "abababababababababababababababababababababababababababababababab"}, "corpus_rev": "92e1c74", "created_at": "2026-10-02T12:00:00+00:00", "data_snapshot_hash": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", "dtype": "uint32", "format": "qd-shard-v1", "max_seq_len": 2048, "n_sequences": 3, "packed": false, "purpose": "parity", "remap_hash": "9999999999999999999999999999999999999999999999999999999999999999", "sequence_index_hash": "5555555555555555555555555555555555555555555555555555555555555555", "shard_hash": "f62b7eb02341816b478c472a6486c3c75a61a4fa7308d09f4dd545811b468087", "split": "val", "tokenizer_hash": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927", "total_tokens": 4097, "vocab_size": 248320}"#;

#[test]
fn every_python_written_parity_header_verifies_and_is_no_gate_population() {
    for text in [V6_PARITY_TRAIN, V6_PARITY_VAL] {
        let header = verifies(&parse(text));
        assert_eq!(header.purpose, "parity");
        let gate = header.require_gate_population("parity");
        assert!(
            gate.as_ref().is_err_and(|e| e.contains("purpose=parity")),
            "a parity set is no gate population: {gate:?}"
        );
    }
}

#[test]
fn the_purpose_is_covered_by_the_hash_and_its_vocabulary_is_closed() {
    let raw = parse(V6_PARITY_TRAIN);
    // Edited out, the set would pass for a training set: the recorded hash refuses it.
    let mut stripped = raw.clone();
    stripped.as_object_mut().expect("object").remove("purpose");
    refused(&stripped, "modified after it was written");
    for (value, needle) in [
        (Value::from("train"), "is not one of"),
        (Value::from("Parity"), "is not one of"),
        (Value::from(1), "not a string"),
        (Value::Null, "not a string"),
    ] {
        let mut bad = raw.clone();
        bad["purpose"] = value;
        refused(&bad, needle);
    }
    // An explicit empty purpose is a training set and hashes as absent.
    let mut empty = parse(V5_EXCLUSIONS_ONLY);
    empty["purpose"] = Value::from("");
    verifies(&empty);
}

const V7_DENSE_UNPACKED: &str = r#"{"buckets": [1024, 2048], "code_fingerprint": {"mixture.py": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc", "render.py": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}, "corpus_rev": "92e1c74", "created_at": "2026-10-02T12:00:00+00:00", "data_snapshot_hash": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", "dtype": "uint32", "format": "qd-shard-v1", "max_seq_len": 2048, "model_architecture": "dense", "n_sequences": 3, "packed": false, "remap_hash": "9999999999999999999999999999999999999999999999999999999999999999", "sequence_index_hash": "5555555555555555555555555555555555555555555555555555555555555555", "shard_hash": "9839e186dfdecfcd8434dd8d584ec2efc90a735b58c67126684c91a76e11adba", "split": "train", "tokenizer_hash": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927", "total_tokens": 4097, "vocab_size": 151936}"#;

const V7_DENSE_PACKED: &str = r#"{"buckets": [1024, 2048], "code_fingerprint": {"mixture.py": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc", "render.py": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}, "corpus_rev": "92e1c74", "created_at": "2026-10-02T12:00:00+00:00", "data_snapshot_hash": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd", "dtype": "uint32", "format": "qd-shard-v1", "max_seq_len": 2048, "model_architecture": "dense", "n_sequences": 3, "packed": true, "remap_hash": "9999999999999999999999999999999999999999999999999999999999999999", "sequence_index_hash": "5555555555555555555555555555555555555555555555555555555555555555", "shard_hash": "b0c334a2d10d9310af3b1d2ecfc2cbff8c8c6f4d7bc6681503aa7a0e6cbca8c9", "split": "train", "tokenizer_hash": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927", "total_tokens": 4097, "vocab_size": 151936}"#;

#[test]
fn dense_model_architecture_verifies_and_allows_packed_while_hybrid_refuses_packed() {
    let unpacked = verifies(&parse(V7_DENSE_UNPACKED));
    assert_eq!(unpacked.model_architecture, "dense");
    assert!(!unpacked.packed);

    let packed = verifies(&parse(V7_DENSE_PACKED));
    assert_eq!(packed.model_architecture, "dense");
    assert!(packed.packed);

    // v7: packed vs unpacked dense shards produce distinct shard_hash values.
    assert_ne!(
        unpacked.shard_hash().expect("unpacked hash"),
        packed.shard_hash().expect("packed hash"),
        "V7_DENSE_UNPACKED and V7_DENSE_PACKED must produce distinct shard_hash values"
    );

    // Flipping packed in either direction fails from_json with a hash mismatch.
    let mut flipped_to_packed = parse(V7_DENSE_UNPACKED);
    flipped_to_packed["packed"] = Value::from(true);
    refused(&flipped_to_packed, "modified after it was written");

    let mut flipped_to_unpacked = parse(V7_DENSE_PACKED);
    flipped_to_unpacked["packed"] = Value::from(false);
    refused(&flipped_to_unpacked, "modified after it was written");

    // Rust to_json emits model_architecture and packed and round-trips cleanly.
    for hdr in [&unpacked, &packed] {
        let emitted = hdr
            .to_json("2026-10-02T12:00:00+00:00")
            .expect("to_json succeeds");
        assert_eq!(emitted["model_architecture"], json!("dense"));
        assert_eq!(emitted["packed"], json!(hdr.packed));
        let reparsed = verifies(&emitted);
        assert_eq!(reparsed, *hdr);
    }

    // Stripping model_architecture breaks shard_hash.
    let mut stripped = parse(V7_DENSE_UNPACKED);
    stripped
        .as_object_mut()
        .expect("object")
        .remove("model_architecture");
    refused(&stripped, "modified after it was written");

    // SAFETY-2: packed=true is still refused for hybrid_gdn and legacy (empty) headers.
    let mut hybrid_packed = parse(V7_DENSE_PACKED);
    hybrid_packed["model_architecture"] = Value::from("hybrid_gdn");
    refused(&hybrid_packed, "SAFETY-2");

    let mut legacy_packed = parse(V5_EXCLUSIONS_ONLY);
    legacy_packed["packed"] = Value::from(true);
    refused(&legacy_packed, "SAFETY-2");

    // Unknown or non-string model_architecture is refused.
    for (value, needle) in [
        (Value::from("moe"), "is not one of"),
        (Value::from(42), "not a string"),
        (Value::Null, "not a string"),
    ] {
        let mut bad = parse(V7_DENSE_UNPACKED);
        bad["model_architecture"] = value;
        refused(&bad, needle);
    }
}

#[test]
fn shard_reader_open_reports_truthful_shard_not_packed_status() {
    use qd_train::held_out::DataConfig;
    use qd_train::shards::{ShardOpen, ShardReader};
    use qd_train::tristate::TriState;

    let src = common::fixture();
    let scratch =
        std::env::temp_dir().join(format!("qd-train-packed-check-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    let shard_dir = scratch.join("shards/train");
    std::fs::create_dir_all(&shard_dir).unwrap();
    for entry in std::fs::read_dir(src.join("shards/train")).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), shard_dir.join(entry.file_name())).unwrap();
    }
    // Rewrite header.json as a valid packed dense v7 header.
    let raw: Value =
        serde_json::from_str(&std::fs::read_to_string(shard_dir.join("header.json")).unwrap())
            .unwrap();
    let mut hdr = ShardHeader::from_json(&raw).unwrap();
    hdr.model_architecture = "dense".to_owned();
    hdr.packed = true;
    let rewritten = hdr
        .to_json(raw["created_at"].as_str().unwrap_or(""))
        .unwrap();
    std::fs::write(
        shard_dir.join("header.json"),
        serde_json::to_string_pretty(&rewritten).unwrap(),
    )
    .unwrap();

    let mut opts = ShardOpen::new(
        DataConfig::default(),
        src.clone(),
        common::qd_data_dir(),
        qd_train::pool_rule::RunTarget::this_host(),
    );
    opts.allow_stale_code = true;
    let reader = ShardReader::open(&shard_dir, &src.join("data/pool/train.json"), &opts)
        .expect("valid packed dense shard opens");
    assert!(reader.header().packed);
    assert_eq!(reader.header().model_architecture, "dense");
    let (_, check) = reader
        .checks()
        .iter()
        .find(|(k, _)| k == "shard_not_packed")
        .expect("shard_not_packed recorded");
    assert!(
        matches!(
            check,
            TriState::Ran {
                passed: false,
                value: Value::Bool(true),
                ..
            }
        ),
        "packed shard must record shard_not_packed as failed with value=true, got {check:?}"
    );
    let _ = std::fs::remove_dir_all(&scratch);
}

/// Archived v4/v5/v6 shard sets keep their exact hashes under v7: `packed=false` and an empty
/// `model_architecture` hash to nothing, so every set written before v7 still verifies with the
/// hash it recorded. The hashes are literals, so a hashing change cannot pass by rewriting the
/// fixtures, and each header re-serialized by this crate keeps the same hash.
#[test]
fn archived_v4_v5_v6_shard_sets_keep_their_exact_hashes_under_v7() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let on_disk = [
        (
            "qd-train/tests/fixtures/shards-tiny/shards/train/header.json",
            "57d1bb0c3fa8f2278e52572dba5a360b98e1a1869a8bef116b02bb21c343d8d2",
        ),
        (
            "qd-train/tests/fixtures/shards-tiny/shards/val-report-only/header.json",
            "bccbcd92f75d899da37951a7343a9d8cc5e2f3f1817ee44c9d8982c34c60b7f3",
        ),
        (
            "qd-train/tests/fixtures/shards-tiny-v64/shards/train/header.json",
            "c6804075b2b45ad40b1a55465fb33d26f4e26ca6e8c42cffe671ee8148fbb00f",
        ),
        (
            "qd-train/tests/fixtures/shards-tiny-v64/shards/val-report-only/header.json",
            "b6d06fa1d722fc4833a98dd5298a074291db1cec78112f69cf17242b6766ba05",
        ),
        (
            "qd-train/tests/fixtures/shards-tiny-weighted/shards/train/header.json",
            "a484e30caedafa0c52e2f3390904cafe3d223fac83e3ad795f63167235aac1c3",
        ),
        (
            "qd-prep/tests/fixtures/window-shards/jd/shards-plain/header.json",
            "56dda33122880fd0a7ce53ba37653ce952f03abc5dbd09b6d505749b4c58424e",
        ),
        (
            "qd-prep/tests/fixtures/window-shards/jd/shards/header.json",
            "5836f15eecb1e69f081f555173f88a3801a7a542f0ede48a50e2d6866547c68b",
        ),
        (
            "qd-prep/tests/fixtures/window-shards/unit/shards/header.json",
            "8490079b5c66e862eab0c8da0d1622bf20551e7e1671f519f176ea6e17c8c2e9",
        ),
        (
            "qd-prep/tests/fixtures/window-shards/weighted/shards/header.json",
            "0d10bfb4d2b586a89d11248dae57176a2aa938086deaf2aaff97f573494e6a15",
        ),
    ];
    let mut archived: Vec<(String, Value, &str)> = on_disk
        .iter()
        .map(|(rel, hash)| {
            let text = std::fs::read_to_string(root.join(rel)).expect("fixture header");
            ((*rel).to_owned(), parse(&text), *hash)
        })
        .collect();
    for (name, text, hash) in [
        (
            "V5_TRAIN",
            V5_TRAIN,
            "d816dbfe587ddde55f0ddc471a4dee232be6bdfa86c836b2afe3048033b6e974",
        ),
        (
            "V5_VAL_REPORT_ONLY",
            V5_VAL_REPORT_ONLY,
            "6ec84e5f67a901100ed7c779d9f6906bf12cbcd971492511ee0333c3ff5113cd",
        ),
        (
            "V5_EXCLUSIONS_ONLY",
            V5_EXCLUSIONS_ONLY,
            "aae799287ea6e23878bcf284fb85afa6bed3da2ae9f506650f2ed2b5435ec186",
        ),
        (
            "V5_CONTRAST_ONLY",
            V5_CONTRAST_ONLY,
            "caeae7c8816438156fd5e7fe6e18ba0dce5940e38379a601ab07639295d1abe1",
        ),
        (
            "V6_PARITY_TRAIN",
            V6_PARITY_TRAIN,
            "b833b2ebe4638db3e250504dd29047db74e9d6441b60a96d56c231feaa9ead77",
        ),
        (
            "V6_PARITY_VAL",
            V6_PARITY_VAL,
            "f62b7eb02341816b478c472a6486c3c75a61a4fa7308d09f4dd545811b468087",
        ),
    ] {
        archived.push((name.to_owned(), parse(text), hash));
    }
    for (name, raw, hash) in &archived {
        assert_eq!(raw["shard_hash"], json!(hash), "{name}: the recorded hash");
        let header = verifies(raw);
        assert!(!header.packed, "{name}: archived sets are unpacked");
        assert!(header.model_architecture.is_empty(), "{name}: pre-v7");
        assert_eq!(header.shard_hash().expect("hash"), *hash, "{name}");
        let created_at = raw["created_at"].as_str().expect("created_at");
        let rewritten = header.to_json(created_at).expect("to_json");
        assert_eq!(
            rewritten["packed"],
            json!(false),
            "{name}: `packed` keeps its spelling"
        );
        assert!(rewritten.get("model_architecture").is_none(), "{name}");
        assert_eq!(
            rewritten["shard_hash"],
            json!(hash),
            "{name}: re-serialized"
        );
    }
}

/// From #68: to_json round-trips model_architecture and packed with the shard_hash unchanged.
#[test]
fn to_json_round_trips_model_architecture_and_packed_preserving_shard_hash() {
    let ts = "2026-12-18T00:00:00+00:00";

    // Dense unpacked and dense packed both round-trip with identical shard_hash and accurate packed.
    for (fixture, want_packed) in [(V7_DENSE_UNPACKED, false), (V7_DENSE_PACKED, true)] {
        let header = verifies(&parse(fixture));
        let orig_hash = header.shard_hash().expect("orig hash");
        let serialized = header.to_json(ts).expect("to_json");
        assert_eq!(serialized["model_architecture"], json!("dense"));
        assert_eq!(serialized["packed"], json!(want_packed));
        let reloaded = ShardHeader::from_json(&serialized).expect("from_json round-trip");
        assert_eq!(reloaded, header);
        assert_eq!(reloaded.shard_hash().expect("reloaded hash"), orig_hash);
    }

    // hybrid_gdn unpacked round-trips with model_architecture preserved and shard_hash unchanged.
    let mut hybrid = verifies(&parse(V7_DENSE_UNPACKED));
    hybrid.model_architecture = "hybrid_gdn".to_owned();
    hybrid.packed = false;
    let hybrid_hash = hybrid.shard_hash().expect("hybrid hash");
    let hybrid_json = hybrid.to_json(ts).expect("hybrid to_json");
    assert_eq!(hybrid_json["model_architecture"], json!("hybrid_gdn"));
    assert_eq!(hybrid_json["packed"], json!(false));
    let hybrid_reloaded = ShardHeader::from_json(&hybrid_json).expect("hybrid round-trip");
    assert_eq!(hybrid_reloaded, hybrid);
    assert_eq!(
        hybrid_reloaded.shard_hash().expect("reloaded hybrid hash"),
        hybrid_hash
    );

    // Legacy empty model_architecture omits the key in JSON and round-trips cleanly.
    let legacy = verifies(&parse(V5_EXCLUSIONS_ONLY));
    assert!(legacy.model_architecture.is_empty());
    assert!(!legacy.packed);
    let legacy_json = legacy.to_json(ts).expect("legacy to_json");
    assert!(legacy_json.get("model_architecture").is_none());
    assert_eq!(legacy_json["packed"], json!(false));
    let legacy_reloaded = ShardHeader::from_json(&legacy_json).expect("legacy round-trip");
    assert_eq!(legacy_reloaded, legacy);
}
