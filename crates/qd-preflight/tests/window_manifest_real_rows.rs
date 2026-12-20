//! A door-format manifest holding real rows, as `qd-prep shards-manifest` writes it from a
//! `qd-r1-text-rows.v2` export (ruling DC-3), read by the policy that fences `vani-agreed` rows:
//! `pool_policy::scan_manifest`, `check_visibility` and `check_run_target`.
//!
//! These live in qd-preflight because qd-preflight depends on qd-prep (`Cargo.toml`), so qd-prep
//! cannot see `pool_policy` without a cycle. Synthetic fixtures only: the jd pre-pass of
//! `crates/qd-prep/tests/fixtures/window-shards` with three rows marked real and renamed to the
//! ruled id shape. No real row is read.
//!
//! macOS only: every test here starts from `window_manifest::produce`, which opens what it wrote
//! through the door as this host (`RunTarget::this_host()`), so a manifest holding real rows is
//! produced only by a macOS build. Off the Mac that refusal is asserted by qd-prep's
//! `off_the_mac_a_ruled_real_row_is_refused_by_the_door` (tests/window_manifest.rs); the door
//! calls below each name their target, so nothing here changes meaning by host.
#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use qd_preflight::pool_policy::{
    RunTarget, Visibility, check_run_target, check_visibility, parse_visibility, scan_manifest,
};
use qd_preflight::train_data;
use qd_prep::window_manifest;
use qd_prep::window_shards::{self, ANSWER_ROWS, ContentBinding};
use qd_train::files::OsFiles;
use qd_train::held_out::{DataConfig, open_training_manifest};
use qd_train::shards::{ShardOpen, ShardReader};
use serde_json::{Map, Value, json};

/// The rows marked real.
const REAL: [usize; 3] = [0, 7, 30];

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../qd-prep/tests/fixtures/window-shards")
}

fn jd_prepass() -> PathBuf {
    fixture().join("jd/prepass")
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
        "qd-preflight-real-rows-{}-{tag}",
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

fn sha(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

/// The jd pre-pass with the REAL rows given source `real` and the id
/// `vani-agreed:<NNNNNN>:<slot>` (`<slot>` the row's rows.jsonl slot value), kept self-consistent; returns (pre-pass dir, the real ids).
fn mixed_prepass(dir: &Path) -> (PathBuf, Vec<String>) {
    let pre = dir.join("prepass");
    std::fs::create_dir_all(&pre).expect("dir");
    let mut rows = lines(&jd_prepass().join("rows.jsonl"));
    let mut wins = lines(&jd_prepass().join("window.jsonl"));
    let mut ids = Vec::new();
    for (n, &i) in REAL.iter().enumerate() {
        let slot = rows[i]["slot"].as_str().expect("slot").to_owned();
        let id = format!("vani-agreed:{:06}:{slot}", n + 1);
        rows[i].insert("source".into(), "real".into());
        rows[i].insert("row_id".into(), id.as_str().into());
        wins[i].insert("row_id".into(), id.as_str().into());
        ids.push(id);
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
    summary.insert("rows_out_sha256".into(), sha(&rows_body).into());
    summary.insert("rows_in_sha256".into(), sha(&rows_body).into());
    summary.insert("window_jsonl_sha256".into(), sha(&win_body).into());
    std::fs::write(
        pre.join("summary.json"),
        serde_json::to_vec_pretty(&summary).expect("s"),
    )
    .expect("s");
    // The v2 rows export's manifest for these rows (lane DC's shape, r1_export.rs:310-337).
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
        "format": "qd-r1-text-rows.v2",
        "run_target": "mac-local",
        "split": "train",
        "redacted": true,
        "counts": {"rows": rows.len(), "by_slot": by_slot,
                   "by_source": {"real": real, "synthetic": synthetic}},
        "files": [{"name": "rows.jsonl", "sha256": sha(&rows_body), "bytes": rows_body.len()}],
    });
    std::fs::write(
        dir.join("rows-manifest.json"),
        serde_json::to_vec(&m).expect("json"),
    )
    .expect("write");
    (pre, ids)
}

/// A produced mixed manifest: (dir, pre-pass, manifest path, real ids).
fn produced(tag: &str) -> (PathBuf, PathBuf, PathBuf, Vec<String>) {
    let dir = scratch(tag);
    let (pre, ids) = mixed_prepass(&dir);
    let fam = families();
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    let out = dir.join("train.json");
    window_manifest::produce(&window_manifest::Inputs {
        prepass: &pre,
        rows_manifest: &dir.join("rows-manifest.json"),
        families: &fam_ref,
        config: &DataConfig::default(),
        repo_root: &dir,
        out: &out,
    })
    .expect("a v2 export with ruled real ids gets a manifest");
    (dir, pre, out, ids)
}

fn doc(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).expect("manifest")).expect("json")
}

#[test]
fn a_mixed_manifest_opens_through_the_door_and_its_set_opens_through_the_reader() {
    let (dir, pre, manifest, ids) = produced("open");
    let opened = open_training_manifest(
        &manifest,
        &DataConfig::default(),
        &dir,
        false,
        &RunTarget::Mac,
        &OsFiles,
    )
    .expect("the door opens it unflagged");
    assert_eq!(opened.n_rows(), 62);
    for id in &ids {
        assert!(opened.row_ids.contains(id), "{id}");
    }
    let m = doc(&manifest);
    assert_eq!(m["adapter_visibility"], "private");
    for e in m["entries"].as_array().expect("entries") {
        let real = ids.iter().any(|id| e["row_id"] == id.as_str());
        let (src, lic) = if real {
            ("vani-agreed", "vani-agreed")
        } else {
            ("lappi/synth-career", "synthetic-by-rule")
        };
        assert_eq!(e["source_id"], src);
        assert_eq!(e["licence_id"], lic);
    }
    let shards = write_mixed_set(&dir, &pre, &manifest);
    let o = oracle();
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        dir.clone(),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_data"),
        RunTarget::Mac,
    );
    opts.expect_rev = Some(o["corpus_rev"].as_str().expect("rev").to_owned());
    let reader = ShardReader::open(&shards, &manifest, &opts).expect("the reader opens it");
    assert_eq!(reader.len(), 62);
}

#[test]
fn pool_policy_counts_exactly_the_real_rows_as_vani_agreed() {
    let (_dir, _pre, manifest, ids) = produced("scan");
    let found = scan_manifest(&doc(&manifest)).expect("scannable");
    assert_eq!(found.rows, 62);
    assert_eq!(found.vani_agreed.count, ids.len() as u64);
    let mut sample = found.vani_agreed.sample.clone();
    sample.sort();
    let mut want = ids.clone();
    want.sort();
    assert_eq!(sample, want);
    assert_eq!(found.share_alike.count + found.research_only.count, 0);
}

#[test]
fn the_manifest_passes_as_private_and_without_the_field_is_refused_as_public() {
    let (_dir, _pre, manifest, _ids) = produced("visibility");
    let m = doc(&manifest);
    let found = scan_manifest(&m).expect("scannable");
    let vis = parse_visibility(m.get("adapter_visibility")).expect("a known value");
    assert_eq!(vis, Visibility::Private);
    check_visibility(&found, vis).expect("private admits vani-agreed rows");
    let mut stripped = m.clone();
    stripped
        .as_object_mut()
        .expect("object")
        .remove("adapter_visibility");
    let vis = parse_visibility(stripped.get("adapter_visibility")).expect("absent reads as public");
    assert_eq!(vis, Visibility::Public);
    let err = check_visibility(&scan_manifest(&stripped).expect("scannable"), vis)
        .expect_err("public refuses vani-agreed rows");
    assert!(err.contains("vani-agreed"), "{err}");
}

#[test]
fn the_run_target_check_refuses_unstated_and_cloud_and_admits_mac() {
    let (_dir, _pre, manifest, ids) = produced("target");
    let n = scan_manifest(&doc(&manifest))
        .expect("scannable")
        .vani_agreed
        .count;
    assert_eq!(n, ids.len() as u64);
    assert!(
        check_run_target(n, None).is_err(),
        "an unstated target is refused"
    );
    assert!(
        check_run_target(n, Some(RunTarget::Cloud)).is_err(),
        "a cloud target is refused"
    );
    check_run_target(n, Some(RunTarget::Mac)).expect("the Mac is admitted");
}

/// The mixed manifest's shard set, written as `qd-prep shards` writes a registration-1 set.
fn write_mixed_set(dir: &Path, pre: &Path, manifest: &Path) -> PathBuf {
    let fam = families();
    let fam_ref: Vec<(&str, &str)> = fam.iter().map(|(f, s)| (f.as_str(), s.as_str())).collect();
    let o = oracle();
    let answer_ids: [u32; ANSWER_ROWS] = o["answer_ids"]
        .as_array()
        .expect("ids")
        .iter()
        .map(|v| u32::try_from(v.as_u64().expect("id")).expect("u32"))
        .collect::<Vec<_>>()
        .try_into()
        .expect("17");
    let shards = dir.join("shards");
    let h = window_shards::write(&window_shards::Inputs {
        prepass: pre,
        manifest,
        config: &DataConfig::default(),
        repo_root: dir,
        allow_not_run_snapshot: false,
        answer_ids,
        vocab_size: o["vocab_size"].as_u64().expect("vocab"),
        families: &fam_ref,
        content_binding: ContentBinding::PrepassRowLine,
        // A registration-1 set states its shard-content code (INT1 item b): this checkout's
        // python/qd_data under rule 3, as qd-prep shards --qd-data records it.
        code_fingerprint: qd_train::shards::shard_code_fingerprint(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_data"),
            3,
        )
        .expect("python/qd_data fingerprints under rule 3"),
        code_fingerprint_version: 3,
        corpus_rev: o["corpus_rev"].as_str().expect("rev").to_owned(),
        exclusions_sha256: o["exclusions_sha256"].as_str().expect("x").to_owned(),
        created_at: "2026-12-05T00:00:00.000000+00:00".to_owned(),
        model_architecture: "hybrid_gdn".to_owned(),
        out: &shards,
    })
    .expect("the set is written, bound by content");
    assert_eq!(h.n_sequences, 62);
    shards
}

/// The door's half of ruling 12 (INT1 item f): the mixed manifest `qd-prep shards-manifest` writes
/// opens only for the Mac, and only as a private adapter. Before item (f) it opened for any target.
#[test]
fn the_door_refuses_the_mixed_manifest_off_the_mac_and_opens_it_on_the_mac() {
    let (dir, _pre, manifest, _ids) = produced("door-target");
    let open = |t: RunTarget| {
        open_training_manifest(&manifest, &DataConfig::default(), &dir, false, &t, &OsFiles)
    };
    for t in [
        RunTarget::Cloud,
        RunTarget::CloudTrainRows {
            exception: "EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS".into(),
        },
    ] {
        let err = open(t.clone()).expect_err("refused off the Mac");
        let text = err.to_string();
        assert!(
            text.contains("only on") && text.contains(&t.render()),
            "{text}"
        );
    }
    assert_eq!(open(RunTarget::Mac).expect("opens on the Mac").n_rows(), 62);
}

#[test]
fn the_door_refuses_the_mixed_manifest_on_the_mac_when_its_adapter_is_not_private() {
    let (dir, _pre, manifest, _ids) = produced("door-visibility");
    for (tag, vis) in [("absent", None), ("public", Some(json!("public")))] {
        let mut m = doc(&manifest);
        let obj = m.as_object_mut().expect("object");
        match vis {
            None => {
                obj.remove("adapter_visibility");
            }
            Some(v) => {
                obj.insert("adapter_visibility".into(), v);
            }
        }
        let path = dir.join(format!("train-{tag}.json"));
        std::fs::write(&path, serde_json::to_vec_pretty(&m).expect("json")).expect("write");
        let err = open_training_manifest(
            &path,
            &DataConfig::default(),
            &dir,
            false,
            &RunTarget::Mac,
            &OsFiles,
        )
        .expect_err("a non-private adapter is refused");
        assert!(
            err.to_string().contains("adapter_visibility"),
            "{tag}: {err}"
        );
    }
}

#[test]
fn the_shard_reader_refuses_the_mixed_set_off_the_mac() {
    let (dir, pre, manifest, _ids) = produced("reader-target");
    let shards = write_mixed_set(&dir, &pre, &manifest);
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        dir.clone(),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_data"),
        RunTarget::Cloud,
    );
    opts.expect_rev = Some(oracle()["corpus_rev"].as_str().expect("rev").to_owned());
    let err = match ShardReader::open(&shards, &manifest, &opts) {
        Ok(_) => panic!("the reader opened real rows for a cloud run"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("only on"), "{err}");
}

/// What `make preflight-train TRAIN_DATA_MANIFEST=...` hands qd-train-data (INT1, the manifest
/// variable): the manifest `qd-prep shards-manifest` produces, beside its written set, is read by
/// the train-data check's manifest tiers. The mac_only tier runs on it (not NOT_RUN: snapshot hash,
/// n_rows and entries agree with the set's header), passes for the Mac and fails for an unstated
/// target. Without the explicit path the default lookup finds no manifest and the tier is NOT_RUN.
#[test]
fn the_train_data_check_reads_a_produced_manifest_beside_its_set() {
    let (dir, pre, manifest, _ids) = produced("train-data");
    let shards = write_mixed_set(&dir, &pre, &manifest);
    let targets = dir.join("targets.jsonl");
    std::fs::write(
        &targets,
        b"{\"id\": \"t0\", \"text\": \"a synthetic target line of words\"}\n",
    )
    .expect("targets");
    let run = |m: Option<PathBuf>, t: Option<RunTarget>| {
        let v = train_data::check(&train_data::Inputs {
            train: shards.clone(),
            examples: None,
            manifest: m,
            target_manifest: None,
            target_dir: None,
            targets: vec![("t".to_owned(), targets.clone())],
            forbid_families: Vec::new(),
            n: 13,
            threshold: 0.5,
            threads: 1,
            run_target: t,
            profile: None,
            policy_path: None,
        });
        v.tiers
            .into_iter()
            .find(|t| t.name == "mac_only")
            .expect("the mac_only tier is reported")
            .state
    };
    match run(Some(manifest.clone()), Some(RunTarget::Mac)) {
        qd_preflight::tristate::TriState::Ran { passed, detail, .. } => {
            assert!(passed, "the Mac passes: {detail}")
        }
        other => panic!("the produced manifest is read, not NOT_RUN: {other:?}"),
    }
    match run(Some(manifest), None) {
        qd_preflight::tristate::TriState::Ran { passed, .. } => {
            assert!(!passed, "an unstated target is refused")
        }
        other => panic!("ran and refused, not NOT_RUN: {other:?}"),
    }
    assert!(
        !run(None, Some(RunTarget::Mac)).did_run(),
        "without the explicit path the default lookup finds nothing"
    );
}
