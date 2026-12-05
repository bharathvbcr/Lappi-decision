//! `qd-heads r1-eval-export` (the lead's follow-up to ruling DC-2, 2026-12-05): the eval splits
//! the scorer reads, as label-free text rows for lane T's eval pre-pass, built with the same wire
//! request as the train export and held id-for-id to quick2's val render. Synthetic fixtures only.
#![cfg(target_os = "macos")]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use qd_heads::quick2_score as q2;
use qd_heads::r1_export::{self, EVAL_ROW_KEYS, EvalInputs, EvalSummary, FORMAT, RUN_TARGET};
use qd_preflight::pool_policy::{J5_EXCEPTION_ID, QUICK2_EXCEPTION_ID, check_cloud_train_rows};
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use serde_json::{Map, Value, json};

const N_LINES: usize = 7;
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn sha(path: &Path) -> String {
    sha256_hex(&std::fs::read(path).unwrap())
}

fn specs() -> Vec<Spec> {
    synth_career::fixture().unwrap()
}

fn tokenizer_json() -> String {
    let mut vocab = Map::new();
    vocab.insert("[UNK]".into(), json!(0));
    for (i, b) in b"ABCDEFGHIJKLMNOPZ".iter().enumerate() {
        vocab.insert((*b as char).to_string(), json!(i + 1));
    }
    json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
           "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
           "decoder": null,
           "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}})
    .to_string()
}

/// One pairs line; slot readings on every slot except role_fit on odd lines, and one line that is
/// not a uniform sample (eval_lines skips it).
fn line(i: usize) -> String {
    let slots: Map<String, Value> = specs()
        .iter()
        .filter(|s| !(s.slot == "role_fit" && i % 2 == 1))
        .map(|s| (s.slot.clone(), json!(s.options[i % s.options.len()])))
        .collect();
    format!(
        "{}\n",
        json!({"posting_key": format!("fixture-key-{i}"), "task": "career.jd_triage",
               "split": "val", "title": format!("Title {i}"), "location": "Remote",
               "description": format!("posting {i} A B"),
               "readers": [{"model": "s", "tier": "sonnet", "source": "teacher_store", "batch": "b",
                            "seed": 1, "uniform_batch": true, "slots": slots, "lines": 1}],
               "uniform_sample": i != 3, "stratum": "s"})
    )
}

struct World {
    root: PathBuf,
    build: PathBuf,
    j2: PathBuf,
    reg: PathBuf,
    tokenizer: PathBuf,
}

fn world(name: &str) -> World {
    let root = std::env::temp_dir().join(format!("qd-r1-eval-{}-{name}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).unwrap();
    }
    let build = root.join("build");
    let val: String = (0..N_LINES).map(line).collect();
    let pairs = build.join("pairs");
    write(&pairs.join("val.jsonl"), val.as_bytes());
    write(
        &pairs.join("report.json"),
        json!({"format": "qd-job-pairs.v2",
               "files": {"val.jsonl": {"sha256": sha(&pairs.join("val.jsonl"))}}})
        .to_string()
        .as_bytes(),
    );
    let held = build.join("heldout").join("pairs");
    write(&held.join("test_time.jsonl"), val.as_bytes());
    write(&held.join("test_employer.jsonl"), val.as_bytes());
    write(&held.join("heldout_owner.jsonl"), val.as_bytes());
    write(&held.join("report.json"), b"{\"format\": \"held\"}\n");
    let j2 = root.join("ledger").join("job-model-j2-2026-11-11.jsonl");
    write(
        &j2,
        format!(
            "{}\n",
            json!({"kind": "job-model-j2-pairs",
                "report_sha256": sha(&pairs.join("report.json")),
                "held_report_sha256": sha(&held.join("report.json")),
                "files_heldout": {
                    "test_time.jsonl": {"sha256": sha(&held.join("test_time.jsonl"))},
                    "test_employer.jsonl": {"sha256": sha(&held.join("test_employer.jsonl"))}}})
        )
        .as_bytes(),
    );
    let reg = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../")
        .join(q2::REGISTRATION_REL);
    let tokenizer = root.join("tokenizer.json");
    write(&tokenizer, tokenizer_json().as_bytes());
    World {
        root,
        build,
        j2,
        reg,
        tokenizer,
    }
}

fn export(
    w: &World,
    split: &str,
    out: &str,
    exclusions: Option<&Path>,
) -> Result<EvalSummary, String> {
    r1_export::run_eval(&EvalInputs {
        registration: &w.reg,
        tokenizer: &w.tokenizer,
        build_root: &w.build,
        j2_ledger: &w.j2,
        split,
        exclusions,
        out: &w.root.join(out),
        code_commit: COMMIT,
    })
}

fn rows_of(dir: &Path) -> Vec<Value> {
    std::fs::read_to_string(dir.join("rows.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn manifest(dir: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap()
}

/// Uniform lines (0, 1, 2, 4, 5, 6) times slots with a reading: role_fit on the 4 even ones, the
/// other three slots on all 6.
const WANT_ROWS: u64 = 4 + 6 * 3;

#[test]
fn val_rows_are_label_free_text_rows_with_the_split_and_a_never_off_mac_manifest() {
    let w = world("val");
    let s = export(&w, "val", "heldout/r1-val", None).unwrap();
    assert_eq!(s.rows, WANT_ROWS);
    let dir = w.root.join("heldout/r1-val");
    let want: BTreeSet<&str> = EVAL_ROW_KEYS.into_iter().collect();
    for v in rows_of(&dir) {
        let keys: BTreeSet<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, want);
        assert_eq!(v["split"], "val");
        assert_eq!(v["source"], "real");
    }
    let m = manifest(&dir);
    assert_eq!(m["format"], FORMAT);
    assert_eq!(m["run_target"], RUN_TARGET);
    assert_eq!(m["split"], "val");
    assert_eq!(m["off_mac"], "never");
    assert!(m.get("exception").is_none());
    assert_eq!(m["counts"]["rows"], json!(WANT_ROWS));
    assert_eq!(m["files"][0]["sha256"], json!(sha(&dir.join("rows.jsonl"))));
}

#[test]
fn no_row_id_or_manifest_field_carries_a_posting_key_or_its_hash() {
    let w = world("keys");
    export(&w, "val", "heldout/r1-val", None).unwrap();
    let dir = w.root.join("heldout/r1-val");
    let rows = std::fs::read_to_string(dir.join("rows.jsonl")).unwrap();
    let man = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
    for i in 0..N_LINES {
        let key = format!("fixture-key-{i}");
        let digest = sha256_hex(key.as_bytes());
        for text in [&rows, &man] {
            assert!(
                !text.contains(&key) && !text.contains(&digest[..16]),
                "line {i}"
            );
        }
    }
}

#[test]
fn val_ids_equal_quick2s_val_render_row_for_row() {
    let w = world("parity");
    export(&w, "val", "heldout/r1-val", None).unwrap();
    let specs = specs();
    let (lines, src) = q2::val_lines(&w.build, &w.j2, &specs).unwrap();
    let tok = tokenizers::Tokenizer::from_file(&w.tokenizer).unwrap();
    let reg = q2::load_registration(&w.reg).unwrap();
    let q2_dir = w.root.join("heldout/quick2/val");
    q2::render(
        &q2::RenderInputs {
            set: "val",
            lines: &lines,
            specs: &specs,
            tok: &tok,
            registration: &reg,
            base_safetensors_sha256: &"ab".repeat(32),
            tokenizer_json_sha256: &sha(&w.tokenizer),
            source_sha256: &src,
        },
        &q2_dir,
    )
    .unwrap();
    let p = r1_export::parity(
        &w.root.join("heldout/r1-val/rows.jsonl"),
        &q2_dir.join("rows/rows.jsonl"),
        &w.tokenizer,
    )
    .unwrap();
    assert_eq!(p["all_equal"], json!(true), "{p}");
    assert_eq!(p["ids_equal"], json!(WANT_ROWS));
}

#[test]
fn the_test_sets_export_on_fixtures_and_heldout_owner_and_other_splits_refuse() {
    let w = world("splits");
    for set in ["test_time", "test_employer"] {
        let s = export(&w, set, &format!("heldout/r1-{set}"), None).unwrap();
        assert_eq!(s.rows, WANT_ROWS, "{set}");
        assert_eq!(
            manifest(&w.root.join(format!("heldout/r1-{set}")))["split"],
            set
        );
    }
    for split in ["heldout_owner", "train", "VAL", ""] {
        let e = export(&w, split, "heldout/r1-x", None).expect_err(split);
        assert!(e.contains("split"), "{split}: {e}");
        assert!(!w.root.join("heldout/r1-x").exists());
    }
}

#[test]
fn an_exclusion_list_is_refused_for_an_eval_split() {
    let w = world("excl");
    let list = w.root.join("empty.jsonl");
    write(&list, b"");
    let e = export(&w, "val", "heldout/r1-val", Some(&list)).expect_err("a list");
    assert!(e.contains("exclusion"), "{e}");
    assert!(!w.root.join("heldout/r1-val").exists());
}

#[test]
fn an_output_without_a_held_out_segment_or_an_existing_one_is_refused() {
    let w = world("paths");
    let e = export(&w, "val", "plain/r1-val", None).expect_err("no held-out segment");
    assert!(e.contains("held-out"), "{e}");
    export(&w, "val", "heldout/r1-val", None).unwrap();
    let e = export(&w, "val", "heldout/r1-val", None).expect_err("exists");
    assert!(e.contains("exists"), "{e}");
}

#[test]
fn the_cloud_train_rows_door_refuses_an_eval_manifest() {
    let w = world("door");
    export(&w, "val", "heldout/r1-val", None).unwrap();
    let m = manifest(&w.root.join("heldout/r1-val"));
    for exception in [QUICK2_EXCEPTION_ID, J5_EXCEPTION_ID] {
        let e = check_cloud_train_rows(exception, &[], Some(&m), &"00".repeat(32), &[])
            .expect_err("the door admitted an eval manifest");
        assert!(e.contains("format"), "{e}");
    }
}

#[test]
fn two_val_runs_are_byte_equal() {
    let w = world("twice");
    export(&w, "val", "heldout/a", None).unwrap();
    export(&w, "val", "heldout/b", None).unwrap();
    for name in ["rows.jsonl", "manifest.json"] {
        assert_eq!(
            std::fs::read(w.root.join("heldout/a").join(name)).unwrap(),
            std::fs::read(w.root.join("heldout/b").join(name)).unwrap(),
            "{name}"
        );
    }
}
