//! `qd-heads r1-export` (ruling DC-2 of 2026-12-05): text rows with the same selection as
//! j5-export, the exclusion list, the Mac-local manifest the cloud door refuses, and row-for-row
//! parity with j5-export's ids. Rows are the invented fixtures under `tests/fixtures/j5/`.
#![cfg(target_os = "macos")]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use qd_heads::j5_export::{self, PoolPaths, Rows};
use qd_heads::r1_export::{self, FLOOR_POSTING_KEY, FORMAT, Inputs, ROW_KEYS, RUN_TARGET, Summary};
use qd_preflight::pool_policy::{
    J5_EXCEPTION_ID, QUICK2_EXCEPTION_ID, STOPPED_EXCEPTIONS, check_cloud_train_rows,
};
use qd_prep::sha256::sha256_hex;
use serde_json::{Map, Value, json};

const BASE_PIN: &str = "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

fn fixture(name: &str) -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/j5")
        .join(name);
    std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// The floor fixture with each row's real context_sha256 (the fixture file's are placeholders).
fn floor_fixture() -> Vec<Value> {
    fixture("floor-rows.jsonl")
        .into_iter()
        .map(|mut r| {
            let sha = sha256_hex(r["context"].as_str().unwrap().as_bytes());
            r["context_sha256"] = json!(sha);
            r
        })
        .collect()
}

fn jsonl(rows: &[Value]) -> String {
    rows.iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// The j5 tests' WordLevel tokenizer: every letter A..P and Z one token, every other word [UNK].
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

struct World {
    root: PathBuf,
    registration: PathBuf,
    tokenizer: PathBuf,
    floor: PathBuf,
    report: PathBuf,
    agreed: PathBuf,
}

fn world(name: &str) -> World {
    let root = std::env::temp_dir().join(format!("qd-r1-{}-{name}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).unwrap();
    }
    let agreed_dir = root.join("pool-v2/agreed");
    std::fs::create_dir_all(&agreed_dir).unwrap();
    let agreed_body = jsonl(&fixture("agreed-rows.jsonl"));
    let agreed = agreed_dir.join("rows.jsonl");
    std::fs::write(&agreed, &agreed_body).unwrap();
    let agreed_sha = sha256_hex(agreed_body.as_bytes());
    let report_body = json!({
        "format": "qd-job-pool.v2",
        "pools": {"agreed": {"source": "vani-agreed", "files": {"rows.jsonl": {
            "sha256": agreed_sha, "rows": agreed_body.lines().count()}}}},
    })
    .to_string();
    let report = root.join("pool-v2/report.json");
    std::fs::write(&report, &report_body).unwrap();
    std::fs::create_dir_all(root.join("floor")).unwrap();
    let floor_body = jsonl(&floor_fixture());
    let floor = root.join("floor/rows.jsonl");
    std::fs::write(&floor, &floor_body).unwrap();
    let tokenizer = root.join("tokenizer.json");
    std::fs::write(&tokenizer, tokenizer_json()).unwrap();
    let reg = json!({
        "format": "lappi-job-preregistration.v1",
        "exception": J5_EXCEPTION_ID,
        "base": {"safetensors_sha256": BASE_PIN},
        "rows": {
            "train_real": {"rows_sha256": agreed_sha,
                           "pool_report_sha256": sha256_hex(report_body.as_bytes())},
            "train_synthetic": {"rows_sha256": sha256_hex(floor_body.as_bytes())},
        },
    });
    let registration = root.join("registration.json");
    std::fs::write(&registration, reg.to_string()).unwrap();
    World {
        root,
        registration,
        tokenizer,
        floor,
        report,
        agreed,
    }
}

fn list(w: &World, name: &str, lines: &[Value]) -> PathBuf {
    let path = w.root.join(name);
    let body: String = lines.iter().map(|l| format!("{l}\n")).collect();
    std::fs::write(&path, body).unwrap();
    path
}

fn entry_for_agreed(n: usize, item: &str) -> Value {
    let a = &fixture("agreed-rows.jsonl")[n];
    json!({"id": a["id"], "posting_key": a["posting_key"], "slot": a["slot"],
           "ruling_item": item, "reason": "a stated reason"})
}

fn entry_for_floor(n: usize) -> Value {
    let f = &floor_fixture()[n];
    json!({"id": format!("floor:{}", f["context_sha256"].as_str().unwrap()),
           "posting_key": FLOOR_POSTING_KEY, "slot": f["slot"], "ruling_item": "DC-3",
           "reason": "a stated reason"})
}

fn export(w: &World, out: &str, exclusions: &Path) -> Result<Summary, String> {
    r1_export::run(&Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        pool: PoolPaths {
            report: &w.report,
            agreed_rows: &w.agreed,
        },
        floor_rows: &w.floor,
        exclusions,
        out: &w.root.join(out),
        code_commit: COMMIT,
    })
}

fn empty(w: &World) -> PathBuf {
    list(w, "empty.jsonl", &[])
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

fn refused_and_clean(w: &World, r: Result<Summary, String>, needle: &str) {
    let e = r.expect_err("the export must refuse");
    assert!(e.contains(needle), "{e:?} lacks {needle:?}");
    assert!(
        !w.root.join("out").exists(),
        "an export dir was left behind"
    );
}

#[test]
fn an_empty_list_exports_every_pool_and_floor_row_with_exactly_the_row_keys() {
    let w = world("all");
    let s = export(&w, "out", &empty(&w)).unwrap();
    assert_eq!((s.rows, s.real, s.synthetic, s.excluded), (16, 8, 8, 0));
    let want: BTreeSet<&str> = ROW_KEYS.into_iter().collect();
    for (i, v) in rows_of(&w.root.join("out")).iter().enumerate() {
        let keys: BTreeSet<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, want, "row {i}");
        assert_eq!(v["source"], json!(if i < 8 { "real" } else { "synthetic" }));
        assert_eq!(v["loss_weight"], json!(1.0));
    }
}

#[test]
fn the_manifest_is_mac_local_and_names_no_exception() {
    let w = world("manifest");
    export(&w, "out", &empty(&w)).unwrap();
    let m = manifest(&w.root.join("out"));
    assert_eq!(m["format"], FORMAT);
    assert_eq!(m["run_target"], RUN_TARGET);
    assert!(m.get("exception").is_none());
    let text = std::fs::read_to_string(w.root.join("out/manifest.json")).unwrap();
    for forbidden in ["cloud", "forge", "EXC-", "fixture:key"] {
        assert!(!text.contains(forbidden), "manifest carries {forbidden:?}");
    }
    let body = std::fs::read(w.root.join("out/rows.jsonl")).unwrap();
    assert_eq!(m["files"][0]["sha256"], json!(sha256_hex(&body)));
    assert_eq!(m["exclusions"]["sha256"], json!(sha256_hex(b"")));
    assert_eq!(m["exclusions"]["entries"], json!(0));
}

#[test]
fn the_cloud_train_rows_door_refuses_an_r1_manifest_and_admits_j5s_from_the_same_world() {
    let w = world("door");
    export(&w, "out", &empty(&w)).unwrap();
    let m = manifest(&w.root.join("out"));
    let pin = m["pins"]["agreed_rows_sha256"].as_str().unwrap().to_owned();
    // The positive control: j5-export over the same pool, floor and registration writes a
    // manifest the door admits with the same arguments, so a refusal below is the r1 manifest's.
    j5_export::run(&j5_export::Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        floor_rows: &w.floor,
        rows: Rows::Train(PoolPaths {
            report: &w.report,
            agreed_rows: &w.agreed,
        }),
        out: &w.root.join("j5"),
        code_commit: COMMIT,
        door_pool_pin: &pin,
        door_stopped: &[],
    })
    .unwrap();
    let j5m = manifest(&w.root.join("j5"));
    check_cloud_train_rows(J5_EXCEPTION_ID, &[], Some(&j5m), &pin, &[])
        .expect("the door admits j5-export's manifest");
    for exception in [QUICK2_EXCEPTION_ID, J5_EXCEPTION_ID] {
        for stopped in [&[][..], STOPPED_EXCEPTIONS] {
            let e = check_cloud_train_rows(exception, &[], Some(&m), &pin, stopped)
                .expect_err("the door admitted an r1 manifest");
            assert!(
                e.contains("format") && e.contains(FORMAT),
                "{exception}: {e}"
            );
        }
    }
}

#[test]
fn every_row_matches_j5_export_row_for_row_and_id_for_id() {
    let w = world("parity");
    export(&w, "r1", &empty(&w)).unwrap();
    let pin = manifest(&w.root.join("r1"))["pins"]["agreed_rows_sha256"]
        .as_str()
        .unwrap()
        .to_owned();
    j5_export::run(&j5_export::Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        floor_rows: &w.floor,
        rows: Rows::Train(PoolPaths {
            report: &w.report,
            agreed_rows: &w.agreed,
        }),
        out: &w.root.join("j5"),
        code_commit: COMMIT,
        door_pool_pin: &pin,
        door_stopped: &[],
    })
    .unwrap();
    let p = r1_export::parity(
        &w.root.join("r1/rows.jsonl"),
        &w.root.join("j5/rows.jsonl"),
        &w.tokenizer,
    )
    .unwrap();
    assert_eq!(p["all_equal"], json!(true), "{p}");
    assert_eq!(p["ids_equal"], json!(16));
}

#[test]
fn parity_counts_a_changed_request_as_an_id_difference() {
    let w = world("parity-neg");
    export(&w, "r1", &empty(&w)).unwrap();
    let pin = manifest(&w.root.join("r1"))["pins"]["agreed_rows_sha256"]
        .as_str()
        .unwrap()
        .to_owned();
    j5_export::run(&j5_export::Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        floor_rows: &w.floor,
        rows: Rows::Train(PoolPaths {
            report: &w.report,
            agreed_rows: &w.agreed,
        }),
        out: &w.root.join("j5"),
        code_commit: COMMIT,
        door_pool_pin: &pin,
        door_stopped: &[],
    })
    .unwrap();
    let mut rows = rows_of(&w.root.join("r1"));
    let ctx = "QQ different words";
    rows[3]["request"]["context_b64"] = json!(qd_runtime::b64::encode(ctx.as_bytes()));
    rows[3]["request"]["context_len"] = json!(ctx.len());
    let edited = w.root.join("edited.jsonl");
    std::fs::write(
        &edited,
        rows.iter().map(|r| format!("{r}\n")).collect::<String>(),
    )
    .unwrap();
    let p = r1_export::parity(&edited, &w.root.join("j5/rows.jsonl"), &w.tokenizer).unwrap();
    assert_eq!(p["all_equal"], json!(false));
    assert_eq!(p["differing_by_field"]["ids"], json!(1));
    assert_eq!(p["first_differing_ordinal"], json!(3));
}

#[test]
fn listed_pool_and_floor_rows_leave_and_the_manifest_pins_the_list() {
    let w = world("excl");
    let path = list(
        &w,
        "list.jsonl",
        &[
            entry_for_agreed(1, "DC-1a"),
            entry_for_agreed(5, "DC-1b"),
            entry_for_floor(2),
        ],
    );
    let s = export(&w, "out", &path).unwrap();
    assert_eq!((s.rows, s.real, s.synthetic, s.excluded), (13, 6, 7, 3));
    let rows = rows_of(&w.root.join("out"));
    let ids: BTreeSet<String> = rows
        .iter()
        .map(|r| r["row_id"].as_str().unwrap().to_owned())
        .collect();
    let agreed = fixture("agreed-rows.jsonl");
    assert!(!ids.contains(agreed[1]["id"].as_str().unwrap()));
    assert!(!ids.contains(agreed[5]["id"].as_str().unwrap()));
    assert!(ids.contains(agreed[0]["id"].as_str().unwrap()));
    assert!(!ids.contains(entry_for_floor(2)["id"].as_str().unwrap()));
    let m = manifest(&w.root.join("out"));
    assert_eq!(
        m["exclusions"],
        json!({"sha256": sha256_hex(&std::fs::read(&path).unwrap()), "entries": 3,
               "rows_excluded": 3, "by_ruling_item": {"DC-1a": 1, "DC-1b": 1, "DC-3": 1}})
    );
    let text = std::fs::read_to_string(w.root.join("out/manifest.json")).unwrap();
    assert!(!text.contains("a stated reason"));
}

#[test]
fn a_listed_key_absent_from_the_pool_refuses() {
    let w = world("absent");
    let mut ghost = entry_for_agreed(0, "DC-1a");
    ghost["id"] = json!("vani-agreed:role_fit:not-in-pool");
    let path = list(&w, "list.jsonl", &[entry_for_agreed(1, "DC-1a"), ghost]);
    refused_and_clean(&w, export(&w, "out", &path), "name no row of the pool");
}

#[test]
fn a_duplicate_id_refuses() {
    let w = world("dup");
    let mut again = entry_for_agreed(1, "DC-1b");
    again["reason"] = json!("another reason");
    let path = list(&w, "list.jsonl", &[entry_for_agreed(1, "DC-1a"), again]);
    refused_and_clean(&w, export(&w, "out", &path), "more than once");
}

#[test]
fn an_entry_whose_posting_key_or_slot_disagrees_refuses() {
    for (field, value) in [("posting_key", "fixture:key:7"), ("slot", "work_mode")] {
        let w = world(&format!("mismatch-{field}"));
        let mut e = entry_for_agreed(0, "DC-1a");
        e[field] = json!(value);
        let path = list(&w, "list.jsonl", &[e]);
        refused_and_clean(&w, export(&w, "out", &path), "disagrees");
    }
}

#[test]
fn a_malformed_list_refuses() {
    let mut no_reason = entry_for_agreed(0, "DC-1a");
    no_reason["reason"] = json!(" ");
    let mut extra = entry_for_agreed(0, "DC-1a");
    extra["label"] = json!("adjacent");
    let mut missing = entry_for_agreed(0, "DC-1a");
    missing.as_object_mut().unwrap().remove("ruling_item");
    for (name, line, needle) in [
        ("blank-reason", no_reason, "reason"),
        ("extra-key", extra, "keys"),
        ("missing-key", missing, "keys"),
    ] {
        let w = world(&format!("bad-{name}"));
        let path = list(&w, "list.jsonl", &[line]);
        refused_and_clean(&w, export(&w, "out", &path), needle);
    }
    let w = world("bad-nolf");
    let path = w.root.join("list.jsonl");
    std::fs::write(&path, entry_for_agreed(0, "DC-1a").to_string()).unwrap();
    refused_and_clean(&w, export(&w, "out", &path), "LF");
    let w = world("bad-json");
    let path = w.root.join("list.jsonl");
    std::fs::write(&path, "{\n").unwrap();
    refused_and_clean(&w, export(&w, "out", &path), "not JSON");
}

#[test]
fn a_floor_row_whose_context_sha256_is_not_its_contexts_refuses() {
    let w = world("floor-sha");
    std::fs::remove_file(&w.floor).unwrap();
    let mut rows = floor_fixture();
    rows[4]["context_sha256"] = json!("0".repeat(64));
    let body = jsonl(&rows);
    std::fs::write(&w.floor, &body).unwrap();
    let mut reg: Value = serde_json::from_slice(&std::fs::read(&w.registration).unwrap()).unwrap();
    reg["rows"]["train_synthetic"]["rows_sha256"] = json!(sha256_hex(body.as_bytes()));
    std::fs::write(&w.registration, reg.to_string()).unwrap();
    refused_and_clean(&w, export(&w, "out", &empty(&w)), "context_sha256");
}

#[test]
fn two_runs_are_byte_equal() {
    let w = world("twice");
    let path = list(&w, "list.jsonl", &[entry_for_agreed(2, "DC-1a")]);
    export(&w, "a", &path).unwrap();
    export(&w, "b", &path).unwrap();
    for name in ["rows.jsonl", "manifest.json"] {
        assert_eq!(
            std::fs::read(w.root.join("a").join(name)).unwrap(),
            std::fs::read(w.root.join("b").join(name)).unwrap(),
            "{name}"
        );
    }
}

#[test]
fn a_held_out_output_or_an_existing_output_is_refused() {
    let w = world("paths");
    let e = export(&w, "heldout/out", &empty(&w)).expect_err("held-out output");
    assert!(e.contains("held-out"), "{e}");
    export(&w, "out", &empty(&w)).unwrap();
    let e = export(&w, "out", &empty(&w)).expect_err("existing output");
    assert!(e.contains("exists"), "{e}");
}
