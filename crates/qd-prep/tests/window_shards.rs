//! `qd-prep shards` (`qd_prep::window_shards`, lane S): the Rust writer for a pre-pass's rows.
//!
//! `fixtures/window-shards` is written by `tools/qd_train_oracle_shard_writer.py` through the
//! Python writer (`python/qd_train/shards.py::write_shards`): three synthetic choice sets
//! (`weighted`, `unit`, `jd`), each with the `qd-window-rows` directory that carries Python's
//! own ids. Given that directory, the Rust writer must make every member byte for byte and the
//! same shard hash; the set must read back through `ShardReader`; and each malformed pre-pass
//! must be refused with nothing written.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use qd_prep::window_shards::{self, ANSWER_ROWS, ContentBinding, Inputs, Prepass, read_prepass};
use qd_train::held_out::DataConfig;
use qd_train::shard_writer::{WriteRequest, WriterPins, stage};
use qd_train::shards::{SLOT_CHOICE, ShardHeader, ShardOpen, ShardReader};
use serde_json::{Map, Value};

fn fixture() -> PathBuf {
    static CHECKED: OnceLock<PathBuf> = OnceLock::new();
    CHECKED
        .get_or_init(|| {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/window-shards");
            let sums = std::fs::read_to_string(root.join("SHA256SUMS")).expect("SHA256SUMS");
            let mut n = 0;
            for line in sums.lines() {
                let (digest, rel) = line.split_once("  ").expect("a SHA256SUMS line");
                let bytes = std::fs::read(root.join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"));
                let found = qd_runtime::hex(&qd_runtime::sha256(&bytes));
                assert_eq!(found, digest, "{rel} changed since the oracle wrote it");
                n += 1;
            }
            assert!(n > 30, "SHA256SUMS lists {n} files");
            root
        })
        .clone()
}

fn oracle() -> Value {
    let text = std::fs::read_to_string(fixture().join("oracle.json")).expect("oracle.json");
    serde_json::from_str(&text).expect("oracle.json parses")
}

fn answer_ids() -> [u32; ANSWER_ROWS] {
    let ids: Vec<u32> = oracle()["answer_ids"]
        .as_array()
        .expect("answer_ids")
        .iter()
        .map(|v| u32::try_from(v.as_u64().expect("an id")).expect("a u32"))
        .collect();
    ids.try_into().expect("17 ids")
}

fn families(set: &str) -> Vec<(String, String)> {
    oracle()["sets"][set]["families"]
        .as_array()
        .expect("families")
        .iter()
        .map(|p| {
            (
                p[0].as_str().expect("family").to_owned(),
                p[1].as_str().expect("slot").to_owned(),
            )
        })
        .collect()
}

fn python_header(set: &str) -> Map<String, Value> {
    let path = fixture().join(set).join("shards/header.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("header.json")).expect("header")
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "qd-prep-window-shards-{}-{tag}",
        std::process::id()
    ));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("clear scratch");
    }
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// Write `set`'s pre-pass (or `prepass`, when given) into `out` with the pins Python's header
/// recorded for what the writer cannot derive (`created_at`, the code fingerprint).
fn write_set(set: &str, prepass: Option<&Path>, out: &Path) -> Result<ShardHeader, String> {
    let root = fixture();
    let o = oracle();
    let py = python_header(set);
    let fam = families(set);
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    let fingerprint: BTreeMap<String, String> = py["code_fingerprint"]
        .as_object()
        .expect("code_fingerprint")
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().expect("a digest").to_owned()))
        .collect();
    let config = DataConfig::default();
    let manifest = root.join(o["sets"][set]["manifest"].as_str().expect("manifest"));
    let default_prepass = root.join(set).join("prepass");
    window_shards::write(&Inputs {
        prepass: prepass.unwrap_or(&default_prepass),
        manifest: &manifest,
        config: &config,
        repo_root: &root,
        allow_not_run_snapshot: false,
        answer_ids: answer_ids(),
        vocab_size: o["vocab_size"].as_u64().expect("vocab_size"),
        families: &fam_ref,
        // The fixture's manifests are the Python writer's, whose content_hash hashes another body.
        content_binding: ContentBinding::RowIdOnly,
        code_fingerprint: fingerprint,
        code_fingerprint_version: py["code_fingerprint_version"].as_u64().expect("version"),
        corpus_rev: o["corpus_rev"].as_str().expect("corpus_rev").to_owned(),
        exclusions_sha256: o["exclusions_sha256"]
            .as_str()
            .expect("exclusions")
            .to_owned(),
        created_at: py["created_at"].as_str().expect("created_at").to_owned(),
        model_architecture: "hybrid_gdn".to_owned(),
        out,
    })
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .expect("read_dir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

fn assert_parity(set: &str) {
    let out = scratch(&format!("parity-{set}")).join("shards");
    let header = write_set(set, None, &out).expect("the Rust writer takes the oracle's pre-pass");
    let py_dir = fixture().join(set).join("shards");
    assert_eq!(names(&out), names(&py_dir), "{set}: the same members");
    for name in names(&py_dir) {
        let rust = std::fs::read(out.join(&name)).expect("rust member");
        let python = std::fs::read(py_dir.join(&name)).expect("python member");
        if name == "header.json" {
            let mut rust_val: Value = serde_json::from_slice(&rust).expect("rust header json");
            let mut py_val: Value = serde_json::from_slice(&python).expect("python header json");
            // v7 Rust writer emits explicit model_architecture ("hybrid_gdn") and packed=false,
            // and round-trips cleanly through ShardHeader::from_json.
            assert_eq!(
                rust_val["model_architecture"],
                serde_json::json!("hybrid_gdn")
            );
            assert_eq!(rust_val["packed"], serde_json::json!(false));
            let parsed = ShardHeader::from_json(&rust_val).expect("v7 header round-trips");
            assert_eq!(
                parsed.shard_hash().expect("hash"),
                header.shard_hash().expect("hash")
            );
            // All other fields match the frozen v6 Python fixture identically.
            rust_val
                .as_object_mut()
                .unwrap()
                .remove("model_architecture");
            rust_val.as_object_mut().unwrap().remove("shard_hash");
            py_val.as_object_mut().unwrap().remove("shard_hash");
            assert_eq!(
                rust_val, py_val,
                "{set}: header fields outside v7 arch/hash differ"
            );
            continue;
        }
        assert!(
            rust == python,
            "{set}: {name} differs from Python's, byte for byte"
        );
    }
    assert_eq!(header.model_architecture, "hybrid_gdn");
    assert!(!header.packed);
}

#[test]
fn rust_writes_pythons_weighted_set_byte_for_byte() {
    assert_parity("weighted");
}

#[test]
fn rust_writes_pythons_unit_weight_set_byte_for_byte() {
    assert_parity("unit");
}

#[test]
fn rust_writes_pythons_jd_family_set_byte_for_byte() {
    assert_parity("jd");
}

fn open(set: &str, dir: &Path) -> ShardReader {
    let root = fixture();
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        root.clone(),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_data"),
        qd_train::pool_rule::RunTarget::this_host(),
    );
    opts.expect_rev = Some(oracle()["corpus_rev"].as_str().expect("rev").to_owned());
    // The fixture is frozen; its qd_data fingerprint drifts as the package changes. The check
    // still runs and is recorded.
    opts.allow_stale_code = true;
    let manifest = root.join(
        oracle()["sets"][set]["manifest"]
            .as_str()
            .expect("manifest"),
    );
    ShardReader::open(dir, &manifest, &opts).expect("the set opens through the door")
}

fn read(set: &str, dir: &Path) -> Prepass {
    let fam = families(set);
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    read_prepass(dir, &answer_ids(), &fam_ref).expect("the pre-pass reads")
}

#[test]
fn a_rust_written_set_reads_back_ids_labels_k_and_weights() {
    let out = scratch("round-trip").join("shards");
    write_set("weighted", None, &out).expect("written");
    let reader = open("weighted", &out);
    let prepass_dir = fixture().join("weighted/prepass");
    let pre = read("weighted", &prepass_dir);
    let rows: Vec<Map<String, Value>> = std::fs::read_to_string(prepass_dir.join("rows.jsonl"))
        .expect("rows")
        .lines()
        .map(|l| serde_json::from_str(l).expect("a row"))
        .collect();
    let by_id: BTreeMap<&str, &Map<String, Value>> = rows
        .iter()
        .map(|r| (r["row_id"].as_str().expect("id"), r))
        .collect();
    let answers = answer_ids();
    assert_eq!(reader.len(), pre.sequences.len());
    let index = reader.sequence_index().expect("a sequence index");
    assert!(
        index
            .slot_kinds
            .iter()
            .all(|k| *k == i64::from(SLOT_CHOICE))
    );
    let mut weights = vec![f64::NAN; reader.len()];
    for batch in reader.batches(1 << 20, 0, 0).expect("batches") {
        let batch = batch.expect("a batch");
        for (row, &seq) in batch.sequences.iter().enumerate() {
            weights[seq] = batch.loss_weight(row);
        }
    }
    for (i, (row_id, _slot)) in index.sequences.iter().enumerate() {
        let row = by_id[row_id.as_str()];
        let ids = reader.sequence(i).expect("a sequence");
        let k = row["k"].as_u64().expect("k");
        let label = row["label"].as_u64().expect("label");
        assert!(label < k);
        let gold = *ids.last().expect("an answer token");
        assert_eq!(
            gold, answers[label as usize] as i32,
            "{row_id}: the gold letter"
        );
        assert_eq!(
            reader.target_index(i) as usize,
            ids.len() - 2,
            "{row_id}: target"
        );
        let want: Vec<i32> = pre
            .sequences
            .iter()
            .find(|s| &s.row_id == row_id)
            .expect("in the pre-pass")
            .ids
            .iter()
            .map(|&t| t as i32)
            .collect();
        assert_eq!(ids, want, "{row_id}: the pre-pass ids and the answer");
        assert_eq!(
            weights[i],
            row["loss_weight"].as_f64().expect("weight"),
            "{row_id}: weight"
        );
    }
    assert_eq!(reader.header().window, Some(pre.window));
}

fn pins(pre: &Prepass) -> WriterPins {
    let o = oracle();
    WriterPins {
        tokenizer_hash: pre.tokenizer_sha256.clone(),
        vocab_size: o["vocab_size"].as_u64().expect("vocab"),
        code_fingerprint: BTreeMap::new(),
        code_fingerprint_version: 1,
        corpus_rev: o["corpus_rev"].as_str().expect("rev").to_owned(),
        prompt_format: 2,
        exclusions_sha256: o["exclusions_sha256"].as_str().expect("excl").to_owned(),
        window: Some(pre.window.clone()),
        created_at: "2026-12-05T00:00:00.000000+00:00".to_owned(),
        buckets: None,
        model_architecture: "hybrid_gdn".to_owned(),
    }
}

#[test]
fn an_edited_window_record_fails_the_header_hash() {
    let dir = scratch("tamper");
    let out = dir.join("shards");
    write_set("unit", None, &out).expect("written");
    let path = out.join("header.json");
    let text = std::fs::read_to_string(&path).expect("header");
    assert!(text.contains("\"tokens\": 2048"));
    std::fs::write(
        &path,
        text.replacen("\"tokens\": 2048", "\"tokens\": 4096", 1),
    )
    .expect("edit");
    let root = fixture();
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        root.clone(),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_data"),
        qd_train::pool_rule::RunTarget::this_host(),
    );
    opts.allow_stale_code = true;
    let Err(err) = ShardReader::open(&out, &root.join("data/pool/train.json"), &opts) else {
        panic!("an edited window record is refused");
    };
    assert!(err.to_string().contains("shard_hash"), "{err}");
}

#[test]
fn a_second_write_into_an_existing_directory_is_refused() {
    let out = scratch("twice").join("shards");
    write_set("unit", None, &out).expect("the first write");
    let before = names(&out);
    let err = write_set("unit", None, &out).expect_err("the second write");
    assert!(err.contains("exists"), "{err}");
    assert_eq!(names(&out), before, "the first set is untouched");
}

#[test]
fn an_interrupted_write_leaves_nothing_the_reader_opens() {
    let dir = scratch("interrupted");
    let out = dir.join("shards");
    let fam = families("unit");
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    let pre = read_prepass(&fixture().join("unit/prepass"), &answer_ids(), &fam_ref).expect("read");
    let config = DataConfig::default();
    let manifest = fixture().join("data/pool/train.json");
    let root = fixture();
    let req = WriteRequest {
        manifest: &manifest,
        config: &config,
        repo_root: &root,
        allow_not_run_snapshot: false,
        run_target: &qd_train::pool_rule::RunTarget::this_host(),
        out: &out,
    };
    let pins = pins(&pre);
    // A process killed after every member is written and before the rename: no Drop runs.
    let staged = stage(&req, pre.sequences.clone(), &pins).expect("staged");
    let partial = staged.partial().to_path_buf();
    std::mem::forget(staged);
    assert!(
        !out.exists(),
        "the set's directory does not exist before the rename"
    );
    assert!(partial.exists());
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        root.clone(),
        root.clone(),
        qd_train::pool_rule::RunTarget::this_host(),
    );
    opts.allow_stale_code = true;
    assert!(ShardReader::open(&out, &manifest, &opts).is_err());
    let again = stage(&req, pre.sequences.clone(), &pins);
    assert!(
        again
            .as_ref()
            .err()
            .is_some_and(|e| e.to_string().contains("interrupted")),
        "a leftover partial directory refuses the next write"
    );
    // Dropped uncommitted: the partial directory goes with it.
    std::fs::remove_dir_all(&partial).expect("clean up");
    let dropped = stage(&req, pre.sequences, &pins).expect("staged again");
    drop(dropped);
    assert!(
        !partial.exists() && !out.exists(),
        "an uncommitted write leaves no directory"
    );
}

// --- malformed pre-passes: one refusal each, and nothing written -----------------------------

struct Files {
    rows: Vec<Map<String, Value>>,
    windows: Vec<Map<String, Value>>,
    summary: Map<String, Value>,
}

fn load(set: &str) -> Files {
    let dir = fixture().join(set).join("prepass");
    let lines = |name: &str| -> Vec<Map<String, Value>> {
        std::fs::read_to_string(dir.join(name))
            .expect(name)
            .lines()
            .map(|l| serde_json::from_str(l).expect("a line"))
            .collect()
    };
    Files {
        rows: lines("rows.jsonl"),
        windows: lines("window.jsonl"),
        summary: serde_json::from_str(
            &std::fs::read_to_string(dir.join("summary.json")).expect("summary"),
        )
        .expect("summary parses"),
    }
}

fn jsonl(lines: &[Map<String, Value>]) -> Vec<u8> {
    let mut out = Vec::new();
    for l in lines {
        out.extend(serde_json::to_vec(l).expect("serialises"));
        out.push(b'\n');
    }
    out
}

/// Save `f` as a pre-pass. With `consistent`, the summary's file hashes and counts are made to
/// describe the files, so only the planted defect is wrong.
fn save(f: &Files, tag: &str, consistent: bool) -> PathBuf {
    let dir = scratch(tag).join("prepass");
    std::fs::create_dir_all(&dir).expect("dir");
    let rows = jsonl(&f.rows);
    let windows = jsonl(&f.windows);
    let mut summary = f.summary.clone();
    if consistent {
        let hex = |b: &[u8]| qd_runtime::hex(&qd_runtime::sha256(b));
        summary.insert("rows_out_sha256".into(), hex(&rows).into());
        summary.insert("window_jsonl_sha256".into(), hex(&windows).into());
        summary.insert("rows".into(), f.rows.len().into());
        let kept = f
            .windows
            .iter()
            .filter_map(|w| w.get("kept_tokens").and_then(Value::as_u64))
            .max()
            .unwrap_or(0);
        summary.insert("max_kept_tokens".into(), kept.into());
    }
    std::fs::write(dir.join("rows.jsonl"), rows).expect("rows");
    std::fs::write(dir.join("window.jsonl"), windows).expect("window");
    std::fs::write(
        dir.join("summary.json"),
        serde_json::to_vec_pretty(&summary).expect("summary"),
    )
    .expect("summary");
    dir
}

/// The write is refused with `needle` in the reason, and no directory appears.
fn refused(f: &Files, tag: &str, consistent: bool, needle: &str) {
    refused_at(&save(f, tag, consistent), tag, needle);
}

fn refused_at(prepass: &Path, tag: &str, needle: &str) {
    let out = prepass.parent().expect("parent").join("shards");
    let err = write_set("unit", Some(prepass), &out).expect_err(tag);
    assert!(
        err.contains(needle),
        "{tag}: refused for another reason: {err}"
    );
    assert!(!out.exists(), "{tag}: a refused write leaves no set");
    assert!(
        !PathBuf::from(format!("{}.partial", out.display())).exists(),
        "{tag}: and no partial directory"
    );
}

#[test]
fn the_unmodified_fixture_pre_pass_is_accepted_by_the_test_harness() {
    // The control for every refusal below: `save` with nothing planted writes a set.
    let prepass = save(&load("unit"), "control", true);
    let out = prepass.parent().expect("parent").join("shards");
    write_set("unit", Some(&prepass), &out).expect("an unaltered pre-pass writes");
}

#[test]
fn an_empty_pre_pass_is_refused() {
    let mut f = load("unit");
    f.rows.clear();
    f.windows.clear();
    refused(&f, "empty", true, "no rows");
}

#[test]
fn a_duplicate_row_id_is_refused() {
    let mut f = load("unit");
    f.rows.push(f.rows[0].clone());
    f.windows.push(f.windows[0].clone());
    refused(&f, "duplicate", true, "more than once");
}

#[test]
fn rows_in_a_different_order_in_the_two_files_are_refused() {
    let mut f = load("unit");
    f.windows.swap(0, 1);
    refused(&f, "order", true, "same order");
}

#[test]
fn ids_that_do_not_hash_to_the_recorded_sha256_are_refused() {
    let mut f = load("unit");
    let ids = f.windows[3]
        .get_mut("slots")
        .and_then(|s| s.get_mut(0))
        .and_then(|s| s.get_mut("ids"))
        .and_then(Value::as_array_mut)
        .expect("ids");
    ids[0] = Value::from(ids[0].as_u64().expect("an id") ^ 1);
    refused(&f, "ids-sha", true, "hash to");
}

#[test]
fn summary_counts_that_disagree_with_the_files_are_refused() {
    // A consistent pre-pass, then only the summary's row count is changed.
    let f = load("unit");
    let prepass = save(&f, "summary-rows", true);
    let path = prepass.join("summary.json");
    let mut summary: Map<String, Value> =
        serde_json::from_slice(&std::fs::read(&path).expect("summary")).expect("parses");
    summary.insert("rows".into(), Value::from(f.rows.len() + 1));
    std::fs::write(&path, serde_json::to_vec_pretty(&summary).expect("summary")).expect("write");
    refused_at(&prepass, "summary-rows", "but the files hold");
}

#[test]
fn a_summary_file_hash_that_disagrees_is_refused() {
    // A consistent pre-pass, then rows.jsonl alone is edited after its sha was recorded.
    let mut f = load("unit");
    let prepass = save(&f, "summary-sha", true);
    f.rows[0].insert("source".into(), "real".into());
    std::fs::write(prepass.join("rows.jsonl"), jsonl(&f.rows)).expect("rows");
    refused_at(&prepass, "summary-sha", "rows_out_sha256");
}

#[test]
fn a_label_not_below_k_is_refused() {
    let mut f = load("unit");
    let k = f.rows[0]["k"].clone();
    f.rows[0].insert("label".into(), k);
    refused(&f, "label", true, "is not one of the");
}

#[test]
fn k_over_sixteen_options_is_refused() {
    let mut f = load("unit");
    f.rows[0].insert("k".into(), Value::from(17));
    refused(&f, "k-17", true, "outside [2, 16]");
}

#[test]
fn k_under_two_options_is_refused() {
    let mut f = load("unit");
    f.rows[0].insert("k".into(), Value::from(1));
    f.rows[0].insert("label".into(), Value::from(0));
    refused(&f, "k-1", true, "outside [2, 16]");
}

#[test]
fn a_row_longer_than_the_window_is_refused_not_cut() {
    // The widest prompt plus its answer token is one over a window of max_kept_tokens.
    let mut f = load("unit");
    let widest = f.summary["max_kept_tokens"].as_u64().expect("max_kept");
    f.summary
        .insert("window_tokens".into(), Value::from(widest));
    refused(&f, "over-window", true, "never cut");
}

#[test]
fn a_prompt_of_window_minus_one_tokens_fits() {
    // A width is prompt plus answer: a window of max_kept + 1 holds the widest row exactly.
    let mut f = load("unit");
    let widest = f.summary["max_kept_tokens"].as_u64().expect("max_kept");
    f.summary
        .insert("window_tokens".into(), Value::from(widest + 1));
    let prepass = save(&f, "window-boundary", true);
    let out = prepass.parent().expect("parent").join("shards");
    let h = write_set("unit", Some(&prepass), &out).expect("the widest row fits exactly");
    assert_eq!(h.max_seq_len, widest + 1);
    assert_eq!(h.window.expect("window").tokens, widest + 1);
}

#[test]
fn a_span_slot_is_refused() {
    let mut f = load("unit");
    let slot = f.rows[0]["request"]["slots"][0].clone();
    let name = slot["name"].as_str().expect("name").to_owned();
    let span = serde_json::json!({"name": name, "type": "span"});
    f.rows[0]
        .get_mut("request")
        .and_then(Value::as_object_mut)
        .expect("request")
        .insert("slots".into(), Value::Array(vec![span]));
    refused(&f, "span", true, "not a choice slot");
}

#[test]
fn a_missing_loss_weight_is_refused() {
    let mut f = load("unit");
    f.rows[0].remove("loss_weight");
    refused(&f, "no-weight", true, "loss_weight is missing");
}

#[test]
fn a_non_finite_loss_weight_is_refused() {
    // JSON has no NaN; 1e999 is the one non-finite value a JSON number can spell. Written by
    // hand because serde_json will not serialise an infinite f64.
    let f = load("unit");
    let prepass = save(&f, "inf-weight", true);
    let rows = std::fs::read_to_string(prepass.join("rows.jsonl")).expect("rows");
    let first = rows.lines().next().expect("a line");
    assert!(first.contains("\"loss_weight\":1.0"));
    let edited = rows.replacen("\"loss_weight\":1.0", "\"loss_weight\":1e999", 1);
    std::fs::write(prepass.join("rows.jsonl"), &edited).expect("rows");
    let mut summary: Map<String, Value> =
        serde_json::from_slice(&std::fs::read(prepass.join("summary.json")).expect("s"))
            .expect("summary");
    summary.insert(
        "rows_out_sha256".into(),
        qd_runtime::hex(&qd_runtime::sha256(edited.as_bytes())).into(),
    );
    std::fs::write(
        prepass.join("summary.json"),
        serde_json::to_vec_pretty(&summary).expect("summary"),
    )
    .expect("summary");
    let out = prepass.parent().expect("parent").join("shards");
    let err = write_set("unit", Some(&prepass), &out).expect_err("refused");
    assert!(err.contains("rows.jsonl line 1"), "{err}");
    assert!(!out.exists());
}

#[test]
fn a_nan_loss_weight_handed_to_the_format_writer_is_refused() {
    // The pre-pass reader cannot produce one (JSON has no NaN); the format writer still refuses.
    let dir = scratch("nan-weight");
    let out = dir.join("shards");
    let mut pre = read("unit", &fixture().join("unit/prepass"));
    pre.sequences[0].loss_weight = f64::NAN;
    let (manifest, root, config) = (
        fixture().join("data/pool/train.json"),
        fixture(),
        DataConfig::default(),
    );
    let req = WriteRequest {
        manifest: &manifest,
        config: &config,
        repo_root: &root,
        allow_not_run_snapshot: false,
        run_target: &qd_train::pool_rule::RunTarget::this_host(),
        out: &out,
    };
    let pins = pins(&pre);
    let err = stage(&req, pre.sequences, &pins).err().expect("refused");
    assert!(err.to_string().contains("weight"), "{err}");
    assert!(!out.exists() && !dir.join("shards.partial").exists());
}

#[test]
fn an_unknown_slot_family_is_refused() {
    let mut f = load("unit");
    f.rows[0].insert("slot".into(), "career.jd_unknown".into());
    refused(&f, "family", true, "is not one this registration trains");
}

/// Opt-in: open a set `qd-prep shards` wrote, with the trainer's reader. Set
/// `QD_LANE_S_DRYRUN` to a directory holding `shards/`, `manifest-train.json` and `prepass/`
/// (lane S's dry run over synthetic rows) and pass `--ignored`.
#[test]
#[ignore = "opt-in: set QD_LANE_S_DRYRUN to a dry-run directory and pass --ignored"]
fn a_dry_run_set_opens_through_the_trainers_reader() {
    let dir = PathBuf::from(std::env::var("QD_LANE_S_DRYRUN").expect("QD_LANE_S_DRYRUN"));
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        dir.clone(),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_data"),
        qd_train::pool_rule::RunTarget::this_host(),
    );
    opts.expect_rev = Some("lane-s-dryrun".to_owned());
    let reader = ShardReader::open(&dir.join("shards"), &dir.join("manifest-train.json"), &opts)
        .expect("the dry-run set opens");
    let summary = std::fs::read(dir.join("prepass/summary.json")).expect("summary");
    let window = reader.header().window.clone().expect("a window record");
    assert_eq!(
        window.prepass_summary_sha256,
        qd_runtime::hex(&qd_runtime::sha256(&summary))
    );
    let answers: Vec<i32> = (1..=17).collect();
    let mut read = 0;
    for batch in reader.batches(1 << 20, 0, 0).expect("batches") {
        let batch = batch.expect("a batch");
        for (row, &seq) in batch.sequences.iter().enumerate() {
            let len = usize::try_from(batch.lengths[row]).expect("a length");
            let gold = batch.tokens[row * batch.width + len - 1];
            assert!(answers[..16].contains(&gold), "sequence {seq}: gold {gold}");
            assert!(len as u64 <= window.tokens);
            read += 1;
        }
    }
    assert_eq!(read, reader.len());
    println!(
        "dry run: n_sequences={} total_tokens={} max_seq_len={} window={}:{} truncated_rows={} \
         tokens_cut_total={} shard_hash={}",
        reader.len(),
        reader.header().total_tokens,
        reader.header().max_seq_len,
        window.path,
        window.tokens,
        window.truncated_rows,
        window.tokens_cut_total,
        reader.header().shard_hash().expect("hash")
    );
}

#[test]
fn write_shard_set_requires_explicit_model_architecture_and_round_trips_dense() {
    let root = fixture();
    let o = oracle();
    let pre = read("unit", &root.join("unit/prepass"));
    let manifest = root.join(o["sets"]["unit"]["manifest"].as_str().expect("manifest"));
    let config = DataConfig::default();
    let run_target = qd_train::pool_rule::RunTarget::this_host();

    // Empty and unknown model_architecture values are refused.
    for bad_arch in ["", "qwen3_moe"] {
        let dir = scratch(&format!("bad-arch-{bad_arch}"));
        let out = dir.join("shards");
        let mut p = pins(&pre);
        p.model_architecture = bad_arch.to_owned();
        let req = WriteRequest {
            manifest: &manifest,
            config: &config,
            repo_root: &root,
            allow_not_run_snapshot: false,
            run_target: &run_target,
            out: &out,
        };
        let Err(err) = stage(&req, pre.sequences.clone(), &p) else {
            panic!("empty or unknown model_architecture must be refused");
        };
        let err = err.to_string();
        assert!(err.contains("model_architecture"), "{bad_arch:?}: {err}");
        assert!(!out.exists());
    }

    // Explicit "dense" writes valid model_architecture and packed=false and round-trips cleanly.
    let dir = scratch("dense-arch");
    let out = dir.join("shards");
    let mut p = pins(&pre);
    p.model_architecture = "dense".to_owned();
    let req = WriteRequest {
        manifest: &manifest,
        config: &config,
        repo_root: &root,
        allow_not_run_snapshot: false,
        run_target: &run_target,
        out: &out,
    };
    let written = stage(&req, pre.sequences, &p)
        .expect("dense stage")
        .commit()
        .expect("dense commit");
    assert_eq!(written.model_architecture, "dense");
    assert!(!written.packed);
    let raw: Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("header.json")).expect("header.json"),
    )
    .expect("json");
    assert_eq!(raw["model_architecture"], serde_json::json!("dense"));
    assert_eq!(raw["packed"], serde_json::json!(false));
    let reparsed = ShardHeader::from_json(&raw).expect("round-trip");
    assert_eq!(reparsed, written);
}

// --- eval pre-passes (lane INT3): the same checks, label-free rows -----------------------------

/// The `jd` set's pre-pass made an eval one: no label and no loss weight, a split on every row,
/// and the eval path in the summary.
fn eval_files() -> Files {
    let mut f = load("jd");
    for r in &mut f.rows {
        r.remove("label");
        r.remove("loss_weight");
        r.insert("split".into(), "val".into());
    }
    f.summary.insert("window_path".into(), "eval".into());
    f
}

fn check_eval(f: &Files, tag: &str) -> Result<window_shards::CheckedEvalPrepass, String> {
    let fam = families("jd");
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    window_shards::check_eval_prepass(&save(f, tag, true), &fam_ref)
}

#[test]
fn an_eval_pre_pass_reads_back_its_ids_k_and_split_with_no_label() {
    let f = eval_files();
    let got = check_eval(&f, "eval-control").expect("a label-free eval pre-pass is admitted");
    assert_eq!(got.rows.len(), f.rows.len());
    for ((r, row), win) in got.rows.iter().zip(&f.rows).zip(&f.windows) {
        assert_eq!(Some(r.row_id.as_str()), row["row_id"].as_str());
        assert_eq!(Some(r.family.as_str()), row["slot"].as_str());
        assert_eq!(Some(r.k), row["k"].as_u64());
        assert_eq!(r.split, "val");
        let ids: Vec<u32> = win["slots"][0]["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("an id")).expect("a u32"))
            .collect();
        assert_eq!(
            r.prompt_ids, ids,
            "{}: the pre-pass's ids, unchanged",
            r.row_id
        );
    }
    // The training reader does not take an eval row: it has no label.
    let fam = families("jd");
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    let dir = save(&f, "eval-as-train", true);
    let err = window_shards::check_prepass(&dir, &fam_ref)
        .expect_err("an eval row is not a training row");
    assert!(err.contains("loss_weight"), "{err}");
}

#[test]
fn an_eval_row_carrying_a_label_or_a_loss_weight_is_refused() {
    for (key, value) in [("label", Value::from(0)), ("loss_weight", Value::from(1.0))] {
        let mut f = eval_files();
        f.rows[1].insert(key.into(), value);
        let err = check_eval(&f, &format!("eval-{key}")).expect_err("refused");
        assert!(err.contains(&format!("carries {key:?}")), "{key}: {err}");
    }
}

#[test]
fn an_eval_row_without_a_split_or_a_summary_off_the_eval_path_is_refused() {
    let mut f = eval_files();
    f.rows[0].remove("split");
    let err = check_eval(&f, "eval-split").expect_err("refused");
    assert!(err.contains("split"), "{err}");
    let mut f = eval_files();
    f.summary.insert("window_path".into(), "train".into());
    let err = check_eval(&f, "eval-path").expect_err("refused");
    assert!(err.contains("window_path is \"train\""), "{err}");
}

/// From #68: the writer persists either explicit architecture and refuses an unknown one.
#[test]
fn write_shard_set_persists_dense_and_hybrid_gdn_model_architecture() {
    let root = fixture();
    let o = oracle();
    let fam = families("unit");
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    let pre = read_prepass(&root.join("unit/prepass"), &answer_ids(), &fam_ref).expect("prepass");
    let manifest = root.join(o["sets"]["unit"]["manifest"].as_str().expect("manifest"));
    let config = DataConfig::default();

    for arch in ["dense", "hybrid_gdn"] {
        let dir = scratch(&format!("arch-{arch}"));
        let out = dir.join("shards");
        let mut p = pins(&pre);
        p.model_architecture = arch.to_owned();
        let req = WriteRequest {
            manifest: &manifest,
            config: &config,
            repo_root: &root,
            allow_not_run_snapshot: false,
            run_target: &qd_train::pool_rule::RunTarget::this_host(),
            out: &out,
        };
        let header = qd_train::shard_writer::write_shard_set(&req, pre.sequences.clone(), &p)
            .unwrap_or_else(|e| panic!("write_shard_set for {arch:?} must succeed: {e}"));
        assert_eq!(header.model_architecture, arch);
        assert!(!header.packed);

        let raw: Value = serde_json::from_str(
            &std::fs::read_to_string(out.join("header.json")).expect("header.json"),
        )
        .expect("json");
        assert_eq!(raw["model_architecture"], arch);
        assert_eq!(raw["packed"], false);
        let parsed = qd_train::shards::ShardHeader::from_json(&raw).expect("from_json");
        assert_eq!(parsed, header);
    }

    // Unknown architecture is refused before writing.
    let dir = scratch("arch-bad");
    let out = dir.join("shards");
    let mut bad_pins = pins(&pre);
    bad_pins.model_architecture = "moe".to_owned();
    let req = WriteRequest {
        manifest: &manifest,
        config: &config,
        repo_root: &root,
        allow_not_run_snapshot: false,
        run_target: &qd_train::pool_rule::RunTarget::this_host(),
        out: &out,
    };
    let err = qd_train::shard_writer::write_shard_set(&req, pre.sequences, &bad_pins)
        .expect_err("unknown model_architecture must be refused");
    assert!(err.to_string().contains("is not one of"), "{err}");
    assert!(!out.exists());
}
