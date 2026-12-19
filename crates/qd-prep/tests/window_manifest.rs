//! `qd-prep shards-manifest` (`qd_prep::window_manifest`): the door-format manifest for a
//! registration-1 pre-pass, and the shard writer's content binding to it.
//!
//! Synthetic fixtures only: the `jd` pre-pass of `fixtures/window-shards` (written by
//! `tools/qd_train_oracle_shard_writer.py`; every row `source: synthetic`) and a rows-export
//! manifest made here from its summary.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use qd_prep::window_manifest::{self, Inputs};
use qd_prep::window_shards::{self, ANSWER_ROWS, ContentBinding};
use qd_train::held_out::{DataConfig, manifest_snapshot_hash};
use qd_train::shard_writer::{WriteRequest, WriterPins, stage};
use qd_train::shards::{ShardHeader, ShardOpen, ShardReader};
use serde_json::{Map, Value, json};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/window-shards")
}

fn oracle() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture().join("oracle.json")).expect("oracle"))
        .expect("oracle parses")
}

fn families() -> Vec<(String, String)> {
    oracle()["sets"]["jd"]["families"]
        .as_array()
        .expect("families")
        .iter()
        .map(|p| {
            (
                p[0].as_str().expect("f").to_owned(),
                p[1].as_str().expect("s").to_owned(),
            )
        })
        .collect()
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "qd-prep-window-manifest-{}-{tag}",
        std::process::id()
    ));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("clear scratch");
    }
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn lines(path: &Path) -> Vec<Map<String, Value>> {
    std::fs::read_to_string(path)
        .expect("jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).expect("a line"))
        .collect()
}

/// A rows-export manifest (`qd-r1-text-rows.v1`) describing the pre-pass's rows.
fn rows_manifest(prepass: &Path, dir: &Path) -> PathBuf {
    rows_manifest_as(prepass, dir, "qd-r1-text-rows.v1")
}

/// A rows-export manifest of the given format describing the pre-pass's rows.
fn rows_manifest_as(prepass: &Path, dir: &Path, format: &str) -> PathBuf {
    let summary: Value =
        serde_json::from_slice(&std::fs::read(prepass.join("summary.json")).expect("s"))
            .expect("summary");
    let rows = lines(&prepass.join("rows.jsonl"));
    let mut by_slot: BTreeMap<String, u64> = BTreeMap::new();
    let (mut real, mut synthetic) = (0u64, 0u64);
    for r in &rows {
        *by_slot
            .entry(r["slot"].as_str().expect("slot").to_owned())
            .or_default() += 1;
        match r["source"].as_str() {
            Some("real") => real += 1,
            _ => synthetic += 1,
        }
    }
    let m = json!({
        "format": format,
        "run_target": "mac-local",
        "split": "train",
        "redacted": true,
        "counts": {"rows": rows.len(), "by_slot": by_slot,
                   "by_source": {"real": real, "synthetic": synthetic}},
        "files": [{"name": "rows.jsonl", "sha256": summary["rows_in_sha256"], "bytes": 0}],
    });
    let path = dir.join("rows-manifest.json");
    std::fs::write(&path, serde_json::to_vec(&m).expect("json")).expect("write");
    path
}

fn produce(
    prepass: &Path,
    rows_manifest: &Path,
    out: &Path,
) -> Result<window_manifest::Written, String> {
    let fam = families();
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    window_manifest::produce(&Inputs {
        prepass,
        rows_manifest,
        families: &fam_ref,
        config: &DataConfig::default(),
        repo_root: out.parent().expect("parent"),
        out,
    })
}

fn answer_ids() -> [u32; ANSWER_ROWS] {
    let ids: Vec<u32> = oracle()["answer_ids"]
        .as_array()
        .expect("ids")
        .iter()
        .map(|v| u32::try_from(v.as_u64().expect("id")).expect("u32"))
        .collect();
    ids.try_into().expect("17")
}

/// The pins `qd-prep shards` takes for a registration-1 set: the oracle's corpus revision and
/// exclusion digest, and the fingerprint of this checkout's `python/qd_data` under rule 3.
struct R1Pins {
    corpus_rev: String,
    exclusions_sha256: String,
    code_fingerprint: BTreeMap<String, String>,
}

fn qd_data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_data")
}

fn r1_pins() -> R1Pins {
    let o = oracle();
    R1Pins {
        corpus_rev: o["corpus_rev"].as_str().expect("rev").to_owned(),
        exclusions_sha256: o["exclusions_sha256"].as_str().expect("x").to_owned(),
        code_fingerprint: qd_train::shards::shard_code_fingerprint(&qd_data(), 3)
            .expect("python/qd_data fingerprints under rule 3"),
    }
}

fn write_shards(prepass: &Path, manifest: &Path, out: &Path) -> Result<ShardHeader, String> {
    write_shards_pinned(prepass, manifest, out, &r1_pins())
}

fn write_shards_pinned(
    prepass: &Path,
    manifest: &Path,
    out: &Path,
    pins: &R1Pins,
) -> Result<ShardHeader, String> {
    let fam = families();
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    let o = oracle();
    window_shards::write(&window_shards::Inputs {
        prepass,
        manifest,
        config: &DataConfig::default(),
        repo_root: manifest.parent().expect("parent"),
        allow_not_run_snapshot: false,
        answer_ids: answer_ids(),
        vocab_size: o["vocab_size"].as_u64().expect("vocab"),
        families: &fam_ref,
        content_binding: ContentBinding::PrepassRowLine,
        code_fingerprint: pins.code_fingerprint.clone(),
        code_fingerprint_version: 3,
        corpus_rev: pins.corpus_rev.clone(),
        exclusions_sha256: pins.exclusions_sha256.clone(),
        created_at: "2026-12-05T00:00:00.000000+00:00".to_owned(),
        model_architecture: "hybrid_gdn".to_owned(),
        out,
    })
}

fn jd_prepass() -> PathBuf {
    fixture().join("jd/prepass")
}

/// A produced manifest in a fresh scratch directory: (dir, manifest path).
fn produced(tag: &str) -> (PathBuf, PathBuf) {
    let dir = scratch(tag);
    let rm = rows_manifest(&jd_prepass(), &dir);
    let out = dir.join("train.json");
    produce(&jd_prepass(), &rm, &out).expect("a synthetic pre-pass gets a manifest");
    (dir, out)
}

/// Rewrite a manifest with `edit` applied to its entries, re-deriving the snapshot as the door does.
fn edited(path: &Path, edit: impl FnOnce(&mut Vec<Value>)) {
    let mut m: Value = serde_json::from_slice(&std::fs::read(path).expect("m")).expect("manifest");
    let entries = m["entries"].as_array_mut().expect("entries");
    edit(entries);
    let n = entries.len();
    m["n_rows"] = Value::from(n);
    let snapshot = manifest_snapshot_hash(&serde_json::to_vec(&m).expect("json")).expect("hash");
    m["data_snapshot_hash"] = Value::from(snapshot);
    std::fs::write(path, serde_json::to_vec_pretty(&m).expect("json")).expect("write");
}

#[test]
fn a_synthetic_pre_pass_gets_a_manifest_the_door_opens() {
    let (_dir, path) = produced("ok");
    let m: Value = serde_json::from_slice(&std::fs::read(&path).expect("m")).expect("manifest");
    assert_eq!(m["manifest_format_version"], 1);
    let entries = m["entries"].as_array().expect("entries");
    assert_eq!(entries.len(), 62);
    let rows = std::fs::read_to_string(jd_prepass().join("rows.jsonl")).expect("rows");
    for (e, line) in entries.iter().zip(rows.lines()) {
        let sha = qd_runtime::hex(&qd_runtime::sha256(line.as_bytes()));
        assert_eq!(
            e["content_hash"],
            Value::from(sha),
            "content_hash is the line's sha256"
        );
        assert_eq!(e["source_id"], "lappi/synth-career");
        assert_eq!(e["licence_id"], "synthetic-by-rule");
        assert_eq!(e["host"], "local");
    }
    assert!(
        m.get("adapter_visibility").is_none(),
        "a synthetic-only manifest records no adapter_visibility"
    );
    assert_eq!(m["status"]["state"], "ran");
    assert_eq!(m["status"]["passed"], true);
}

#[test]
fn the_writer_binds_rows_to_a_produced_manifest_by_content_and_the_set_opens() {
    let (dir, manifest) = produced("bind");
    let out = dir.join("shards");
    let h = write_shards(&jd_prepass(), &manifest, &out).expect("written");
    assert_eq!(h.n_sequences, 62);
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        dir.clone(),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_data"),
        qd_train::pool_rule::RunTarget::this_host(),
    );
    opts.expect_rev = Some(oracle()["corpus_rev"].as_str().expect("rev").to_owned());
    let reader = ShardReader::open(&out, &manifest, &opts).expect("opens through the door");
    assert_eq!(reader.len(), 62);
}

#[test]
fn a_content_hash_that_is_not_the_rows_line_is_refused_by_the_writer() {
    let (dir, manifest) = produced("content");
    edited(&manifest, |e| {
        let h = e[5]["content_hash"].as_str().expect("hash").to_owned();
        let flipped = match h.strip_prefix('0') {
            Some(rest) => format!("1{rest}"),
            None => format!("0{}", &h[1..]),
        };
        e[5]["content_hash"] = Value::from(flipped);
    });
    let out = dir.join("shards");
    let err = write_shards(&jd_prepass(), &manifest, &out).expect_err("refused");
    assert!(err.contains("content_hash"), "{err}");
    assert!(!out.exists());
}

#[test]
fn a_pre_pass_row_missing_from_the_manifest_is_refused() {
    let (dir, manifest) = produced("missing-in-manifest");
    edited(&manifest, |e| {
        e.remove(7);
    });
    let out = dir.join("shards");
    let err = write_shards(&jd_prepass(), &manifest, &out).expect_err("refused");
    assert!(err.contains("does not contain this row"), "{err}");
    assert!(!out.exists());
}

#[test]
fn a_manifest_row_missing_from_the_pre_pass_is_refused() {
    let (dir, manifest) = produced("missing-in-prepass");
    edited(&manifest, |e| {
        let mut extra = e[0].clone();
        extra["row_id"] = Value::from(format!("floor:{}", "a".repeat(64)));
        extra["identity_key"] = extra["row_id"].clone();
        extra["content_hash"] = Value::from("b".repeat(64));
        e.push(extra);
    });
    let out = dir.join("shards");
    let err = write_shards(&jd_prepass(), &manifest, &out).expect_err("refused");
    assert!(err.contains("have no sequence"), "{err}");
    assert!(!out.exists());
}

#[test]
fn a_rows_export_manifest_for_other_rows_is_refused() {
    let dir = scratch("other-export");
    let rm = rows_manifest(&jd_prepass(), &dir);
    let mut m: Value = serde_json::from_slice(&std::fs::read(&rm).expect("m")).expect("m");
    m["files"][0]["sha256"] = Value::from("c".repeat(64));
    std::fs::write(&rm, serde_json::to_vec(&m).expect("json")).expect("write");
    let out = dir.join("train.json");
    let err = produce(&jd_prepass(), &rm, &out).expect_err("refused");
    assert!(err.contains("different exports"), "{err}");
    assert!(!out.exists());
}

#[test]
fn rows_export_counts_that_disagree_are_refused() {
    let dir = scratch("counts");
    let rm = rows_manifest(&jd_prepass(), &dir);
    let mut m: Value = serde_json::from_slice(&std::fs::read(&rm).expect("m")).expect("m");
    m["counts"]["by_source"]["synthetic"] = Value::from(61);
    m["counts"]["by_source"]["real"] = Value::from(1);
    std::fs::write(&rm, serde_json::to_vec(&m).expect("json")).expect("write");
    let out = dir.join("train.json");
    let err = produce(&jd_prepass(), &rm, &out).expect_err("refused");
    assert!(err.contains("by_source"), "{err}");
}

/// A self-consistent copy of the jd pre-pass in `dir/prepass` with row `i` given `source` and, when
/// named, a new row id (in both files). Synthetic text marked real; no real row is read.
fn relabeled(dir: &Path, edits: &[(usize, &str, Option<String>)]) -> PathBuf {
    let pre = dir.join("prepass");
    std::fs::create_dir_all(&pre).expect("dir");
    let mut rows = lines(&jd_prepass().join("rows.jsonl"));
    let mut wins = lines(&jd_prepass().join("window.jsonl"));
    for (i, source, id) in edits {
        rows[*i].insert("source".into(), (*source).into());
        if let Some(id) = id {
            rows[*i].insert("row_id".into(), id.as_str().into());
            wins[*i].insert("row_id".into(), id.as_str().into());
        }
    }
    let join = |v: &[Map<String, Value>]| {
        let mut body = Vec::new();
        for r in v {
            body.extend(serde_json::to_vec(r).expect("json"));
            body.push(b'\n');
        }
        body
    };
    let (rows_body, win_body) = (join(&rows), join(&wins));
    std::fs::write(pre.join("rows.jsonl"), &rows_body).expect("rows");
    std::fs::write(pre.join("window.jsonl"), &win_body).expect("window");
    let mut summary: Map<String, Value> =
        serde_json::from_slice(&std::fs::read(jd_prepass().join("summary.json")).expect("s"))
            .expect("summary");
    let sha = |b: &[u8]| qd_runtime::hex(&qd_runtime::sha256(b));
    summary.insert("rows_out_sha256".into(), sha(&rows_body).into());
    summary.insert("rows_in_sha256".into(), sha(&rows_body).into());
    summary.insert("window_jsonl_sha256".into(), sha(&win_body).into());
    std::fs::write(
        pre.join("summary.json"),
        serde_json::to_vec_pretty(&summary).expect("s"),
    )
    .expect("s");
    pre
}

/// Row `i`'s rows.jsonl `slot` value (its family id), the last segment of a ruled real id.
fn slot_of(i: usize) -> String {
    let rows = lines(&jd_prepass().join("rows.jsonl"));
    rows[i]["slot"].as_str().expect("slot").to_owned()
}

/// Row `i`'s short slot name in the jd fixture's request.
fn slot_name_of(i: usize) -> String {
    let rows = lines(&jd_prepass().join("rows.jsonl"));
    rows[i]["request"]["slots"][0]["name"]
        .as_str()
        .expect("slot name")
        .to_owned()
}

/// Under a v1 rows export a real row is refused as before ruling DC-3: its id may be a posting-key
/// digest, which only a v2 export rules out.
#[test]
fn a_real_row_is_refused_until_the_lead_rules() {
    let dir = scratch("real");
    let pre = relabeled(&dir, &[(0, "real", None)]);
    let rm = rows_manifest_as(&pre, &dir, "qd-r1-text-rows.v1");
    let out = dir.join("train.json");
    let err = produce(&pre, &rm, &out).expect_err("refused");
    assert!(err.contains("posting key"), "{err}");
    assert!(!out.exists() && !dir.join("train.json.partial").exists());
}

#[test]
fn a_real_row_with_a_ruled_id_is_still_refused_under_a_v1_export() {
    let dir = scratch("real-v1-ruled-id");
    let id = format!("vani-agreed:000001:{}", slot_of(0));
    let pre = relabeled(&dir, &[(0, "real", Some(id))]);
    let rm = rows_manifest_as(&pre, &dir, "qd-r1-text-rows.v1");
    let out = dir.join("train.json");
    let err = produce(&pre, &rm, &out).expect_err("refused");
    assert!(err.contains("qd-r1-text-rows.v2"), "{err}");
    assert!(!out.exists() && !dir.join("train.json.partial").exists());
}

#[test]
fn a_real_row_whose_id_is_a_digest_is_refused_under_a_v2_export() {
    let dir = scratch("real-v2-digest");
    let id = format!("vani-agreed:{}:0123456789abcdef", slot_of(0));
    let pre = relabeled(&dir, &[(0, "real", Some(id))]);
    let rm = rows_manifest_as(&pre, &dir, "qd-r1-text-rows.v2");
    let out = dir.join("train.json");
    let err = produce(&pre, &rm, &out).expect_err("refused");
    assert!(err.contains("vani-agreed:NNNNNN:"), "{err}");
    assert!(!out.exists() && !dir.join("train.json.partial").exists());
}

#[test]
fn a_real_row_whose_id_names_another_slot_is_refused_under_a_v2_export() {
    let dir = scratch("real-v2-slot");
    let pre = relabeled(
        &dir,
        &[(0, "real", Some("vani-agreed:000001:not_its_slot".into()))],
    );
    let rm = rows_manifest_as(&pre, &dir, "qd-r1-text-rows.v2");
    let out = dir.join("train.json");
    let err = produce(&pre, &rm, &out).expect_err("refused");
    assert!(err.contains("vani-agreed:NNNNNN:"), "{err}");
}

/// The id's last segment is the row's rows.jsonl slot value, byte for byte; the short slot name is
/// not it.
#[test]
fn a_real_row_whose_id_ends_in_the_short_slot_name_is_refused_under_a_v2_export() {
    let dir = scratch("real-v2-short-slot");
    assert_ne!(
        slot_of(0),
        slot_name_of(0),
        "the fixture tells the two apart"
    );
    let id = format!("vani-agreed:000001:{}", slot_name_of(0));
    let pre = relabeled(&dir, &[(0, "real", Some(id))]);
    let rm = rows_manifest_as(&pre, &dir, "qd-r1-text-rows.v2");
    let out = dir.join("train.json");
    let err = produce(&pre, &rm, &out).expect_err("refused");
    assert!(err.contains("vani-agreed:NNNNNN:"), "{err}");
    assert!(!out.exists() && !dir.join("train.json.partial").exists());
}

/// `produce` opens what it wrote through the door as this host (`RunTarget::this_host()`, no
/// flag), so a manifest holding a real row is admitted only by a macOS build. Off the Mac the same
/// inputs are refused by the door: `off_the_mac_a_ruled_real_row_is_refused_by_the_door`.
#[cfg(target_os = "macos")]
#[test]
fn a_v2_export_with_a_ruled_real_row_gets_a_private_manifest() {
    let dir = scratch("real-v2-ok");
    let id = format!("vani-agreed:000001:{}", slot_of(0));
    let pre = relabeled(&dir, &[(0, "real", Some(id.clone()))]);
    let rm = rows_manifest_as(&pre, &dir, "qd-r1-text-rows.v2");
    let out = dir.join("train.json");
    produce(&pre, &rm, &out).expect("a ruled real row is admitted from a v2 export");
    let m: Value = serde_json::from_slice(&std::fs::read(&out).expect("m")).expect("manifest");
    assert_eq!(m["adapter_visibility"], "private");
    let e = m["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .find(|e| e["row_id"] == id.as_str())
        .expect("the real row");
    let family = e["family_id"].as_str().expect("family").to_owned();
    assert_eq!(e["source_id"], "vani-agreed");
    assert_eq!(e["licence_id"], "vani-agreed");
    assert_eq!(e["host"], "local");
    assert_eq!(e["repo_key"], Value::from(format!("vani-agreed:{family}")));
    assert_eq!(e["identity_key"], Value::from(id.as_str()));
    assert_eq!(e["obligations"], json!([]));
}

#[test]
fn a_second_run_into_an_existing_manifest_is_refused() {
    let (dir, manifest) = produced("twice");
    let before = std::fs::read(&manifest).expect("m");
    let rm = dir.join("rows-manifest.json");
    let err = produce(&jd_prepass(), &rm, &manifest).expect_err("refused");
    assert!(err.contains("exists"), "{err}");
    assert_eq!(std::fs::read(&manifest).expect("m"), before);
}

#[test]
fn a_write_binding_some_rows_by_content_and_others_by_id_is_refused() {
    let (dir, manifest) = produced("mixed");
    let fam = families();
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    let mut pre =
        window_shards::read_prepass(&jd_prepass(), &answer_ids(), &fam_ref).expect("read");
    pre.sequences[0].content_sha256 = Some(pre.line_sha256[0].clone());
    let o = oracle();
    let pins = WriterPins {
        tokenizer_hash: pre.tokenizer_sha256.clone(),
        vocab_size: o["vocab_size"].as_u64().expect("vocab"),
        code_fingerprint: BTreeMap::new(),
        code_fingerprint_version: 1,
        corpus_rev: o["corpus_rev"].as_str().expect("rev").to_owned(),
        prompt_format: 2,
        exclusions_sha256: o["exclusions_sha256"].as_str().expect("x").to_owned(),
        window: Some(pre.window.clone()),
        created_at: "2026-12-05T00:00:00.000000+00:00".to_owned(),
        buckets: None,
        model_architecture: "hybrid_gdn".to_owned(),
    };
    let config = DataConfig::default();
    let out = dir.join("shards");
    let req = WriteRequest {
        manifest: &manifest,
        config: &config,
        repo_root: &dir,
        allow_not_run_snapshot: false,
        run_target: &qd_train::pool_rule::RunTarget::this_host(),
        out: &out,
    };
    let Err(err) = stage(&req, pre.sequences, &pins) else {
        panic!("a mixed binding is refused");
    };
    let err = err.to_string();
    assert!(err.contains("by content or none"), "{err}");
    assert!(!out.exists());
}

#[test]
fn a_registration_1_set_without_any_one_of_its_three_pins_is_refused_and_nothing_is_written() {
    let (dir, manifest) = produced("r1-pins");
    type Blank = fn(&mut R1Pins);
    let cases: [(&str, Blank); 4] = [
        ("corpus_rev", |p| p.corpus_rev.clear()),
        ("exclusions_sha256", |p| p.exclusions_sha256.clear()),
        ("exclusions_sha256", |p| {
            p.exclusions_sha256 = "not-a-digest".to_owned()
        }),
        ("code fingerprint", |p| p.code_fingerprint.clear()),
    ];
    for (i, (field, blank)) in cases.into_iter().enumerate() {
        let mut pins = r1_pins();
        blank(&mut pins);
        let out = dir.join(format!("shards-{i}"));
        let err = write_shards_pinned(&jd_prepass(), &manifest, &out, &pins).expect_err("refused");
        assert!(
            err.contains("registration 1") && err.contains(field),
            "{field}: {err}"
        );
        assert!(
            !out.exists(),
            "{field}: a refused set leaves nothing behind"
        );
    }
    // All three present: the same inputs write.
    let out = dir.join("shards-pinned");
    let h = write_shards_pinned(&jd_prepass(), &manifest, &out, &r1_pins()).expect("written");
    assert_eq!(h.corpus_rev, r1_pins().corpus_rev);
    assert_eq!(h.exclusions_sha256, r1_pins().exclusions_sha256);
    assert!(!h.code_fingerprint.is_empty());
}

#[test]
fn qd_prep_shards_requires_corpus_rev_exclusions_sha256_and_qd_data() {
    let dir = scratch("r1-cli");
    let base: Vec<String> = [
        "shards",
        "--prepass",
        "p",
        "--manifest",
        "m",
        "--repo-root",
        ".",
        "--answer-ids",
        "1",
        "--vocab-size",
        "10",
        "--out",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .chain([dir.join("out").display().to_string()])
    .collect();
    let pins = [
        ("--corpus-rev", "rev"),
        ("--exclusions-sha256", "ab"),
        ("--qd-data", "q"),
        ("--model-architecture", "hybrid_gdn"),
    ];
    for (omit, _) in pins {
        let mut args = base.clone();
        for (flag, value) in pins {
            if flag != omit {
                args.push(flag.to_owned());
                args.push(value.to_owned());
            }
        }
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_qd-prep"))
            .args(&args)
            .output()
            .expect("qd-prep runs");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{omit}: a usage error; stderr {stderr}"
        );
        assert!(
            stderr.contains(omit),
            "{omit} is named as required: {stderr}"
        );
        assert!(!dir.join("out").exists());
    }
}

/// A synthetic-only manifest holds no `vani-agreed` entry, so the door's Mac-only rule (INT1 item
/// f) does not apply: it opens for the Mac and for a cloud run alike.
#[test]
fn a_synthetic_only_manifest_opens_under_every_target() {
    let (dir, manifest) = produced("any-target");
    for t in [
        qd_train::pool_rule::RunTarget::Mac,
        qd_train::pool_rule::RunTarget::Cloud,
    ] {
        qd_train::held_out::open_training_manifest(
            &manifest,
            &DataConfig::default(),
            &dir,
            false,
            &t,
            &qd_train::files::OsFiles,
        )
        .unwrap_or_else(|e| panic!("{}: {e}", t.render()));
    }
}

/// The off-Mac counterpart of `a_v2_export_with_a_ruled_real_row_gets_a_private_manifest`: the
/// same ruled real row from a v2 export, produced by a build that is not macOS, is refused by the
/// door's Mac-only rule (ruling 12), and neither the manifest nor its partial is left behind.
#[cfg(not(target_os = "macos"))]
#[test]
fn off_the_mac_a_ruled_real_row_is_refused_by_the_door() {
    let dir = scratch("real-v2-off-mac");
    let id = format!("vani-agreed:000001:{}", slot_of(0));
    let pre = relabeled(&dir, &[(0, "real", Some(id))]);
    let rm = rows_manifest_as(&pre, &dir, "qd-r1-text-rows.v2");
    let out = dir.join("train.json");
    let err = produce(&pre, &rm, &out).expect_err("refused off the Mac");
    assert!(err.contains("does not open through the door"), "{err}");
    assert!(err.contains("only on the Mac"), "{err}");
    assert!(!out.exists() && !dir.join("train.json.partial").exists());
}
