//! `qd-heads r1-export` (ruling DC-2 of 2026-12-05): text rows with the same selection as
//! j5-export, the exclusion list, the Mac-local manifest the cloud door refuses, and row-for-row
//! parity with j5-export's ids. Rows are the invented fixtures under `tests/fixtures/j5/`.
#![cfg(target_os = "macos")]

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use qd_heads::j5_export::{self, PoolPaths, Rows};
use qd_heads::r1_export::{
    self, FLOOR_POSTING_KEY, FORMAT, GATE_SPLIT, Inputs, ROW_KEYS, RUN_TARGET, Rows as R1Rows,
    Summary,
};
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

/// A train export of the world's pool and floor less `exclusions`. The registration is first
/// rewritten to pin exactly that list's sha256, as a registration in force does, so the pin check
/// passes and each test reads the refusal it is about.
fn export(w: &World, out: &str, exclusions: &Path) -> Result<Summary, String> {
    if let Ok(bytes) = std::fs::read(exclusions) {
        let mut reg = registration_json(w);
        reg["rows"]["train_export"] = json!({"exclusions": {"sha256": sha256_hex(&bytes)}});
        std::fs::write(&w.registration, reg.to_string()).unwrap();
    }
    r1_export::run(&Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        rows: R1Rows::Train {
            pool: PoolPaths {
                report: &w.report,
                agreed_rows: &w.agreed,
            },
            exclusions,
        },
        floor_rows: &w.floor,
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

fn index_of(w: &World, out: &str) -> Vec<Value> {
    let path = j5_export::index_path(&w.root.join(out)).unwrap();
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// Ruling DC-3's real-row id: the row's 1-based line in the pinned pool file, and the family id
/// its rows.jsonl line carries as `slot`.
fn line_id(n: usize) -> String {
    let a = &fixture("agreed-rows.jsonl")[n];
    format!(
        "vani-agreed:{:06}:{}",
        n + 1,
        a["family_id"].as_str().unwrap()
    )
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
    assert!(
        !j5_export::index_path(&w.root.join("out")).unwrap().exists(),
        "an index was left behind"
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
    // parity joins by position; the two Mac-only indexes agree on which pool row each position is.
    let r1_index = index_of(&w, "r1");
    let j5_index = index_of(&w, "j5");
    assert_eq!(r1_index.len(), j5_index.len());
    for (a, b) in r1_index.iter().zip(&j5_index).take(8) {
        assert_eq!(a["pool_id"], b["id"]);
        assert_eq!(a["posting_key"], b["posting_key"]);
    }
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
    assert!(!ids.contains(&line_id(1)));
    assert!(!ids.contains(&line_id(5)));
    assert!(ids.contains(&line_id(0)));
    assert!(!ids.contains(entry_for_floor(2)["id"].as_str().unwrap()));
    // The Mac-only index names the pool rows that stayed, by pool id.
    let agreed = fixture("agreed-rows.jsonl");
    let pool_ids: BTreeSet<String> = index_of(&w, "out")
        .iter()
        .map(|r| r["pool_id"].as_str().unwrap().to_owned())
        .collect();
    assert!(!pool_ids.contains(agreed[1]["id"].as_str().unwrap()));
    assert!(!pool_ids.contains(agreed[5]["id"].as_str().unwrap()));
    assert!(pool_ids.contains(agreed[0]["id"].as_str().unwrap()));
    let m = manifest(&w.root.join("out"));
    assert_eq!(
        m["exclusions"],
        json!({"sha256": sha256_hex(&std::fs::read(&path).unwrap()), "entries": 3,
               "rows_excluded": 3, "by_ruling_item": {"DC-1a": 1, "DC-1b": 1, "DC-3": 1},
               "list": "read", "registration_pin": "matched"})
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
    assert_eq!(
        std::fs::read(j5_export::index_path(&w.root.join("a")).unwrap()).unwrap(),
        std::fs::read(j5_export::index_path(&w.root.join("b")).unwrap()).unwrap()
    );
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

#[test]
fn no_file_under_out_holds_a_posting_key_or_its_digest_and_the_index_holds_each_key() {
    let w = world("keys");
    export(&w, "out", &empty(&w)).unwrap();
    let mut under_out = String::new();
    for entry in std::fs::read_dir(w.root.join("out")).unwrap() {
        under_out.push_str(&std::fs::read_to_string(entry.unwrap().path()).unwrap());
    }
    let index =
        std::fs::read_to_string(j5_export::index_path(&w.root.join("out")).unwrap()).unwrap();
    for a in fixture("agreed-rows.jsonl") {
        let key = a["posting_key"].as_str().unwrap();
        let digest = sha256_hex(key.as_bytes());
        assert!(!under_out.contains(key), "{key} under out/");
        assert!(
            !under_out.contains(&digest[..16]),
            "the digest of {key} under out/"
        );
        assert!(
            !under_out.contains(a["id"].as_str().unwrap()),
            "a pool id under out/"
        );
        assert!(index.contains(key), "{key} missing from the index");
    }
    assert_eq!(
        manifest(&w.root.join("out"))["format"],
        "qd-r1-text-rows.v2"
    );
}

#[test]
fn real_row_ids_are_pool_lines_and_stay_the_same_when_the_list_changes() {
    let w = world("stable");
    export(&w, "all", &empty(&w)).unwrap();
    let path = list(
        &w,
        "list.jsonl",
        &[entry_for_agreed(2, "DC-1a"), entry_for_floor(0)],
    );
    export(&w, "less", &path).unwrap();
    let all = rows_of(&w.root.join("all"));
    let less = rows_of(&w.root.join("less"));
    for (n, r) in all.iter().take(8).enumerate() {
        assert_eq!(r["row_id"], json!(line_id(n)), "row {n}");
        let id = r["row_id"].as_str().unwrap();
        assert_eq!(
            Some(r["slot"].as_str().unwrap()),
            id.rsplit(':').next(),
            "row {n}"
        );
    }
    let by_id = |rows: &[Value]| -> std::collections::BTreeMap<String, Value> {
        rows.iter()
            .map(|r| {
                (
                    r["row_id"].as_str().unwrap().to_owned(),
                    r["request"].clone(),
                )
            })
            .collect()
    };
    let (all_ids, less_ids) = (by_id(&all), by_id(&less));
    assert_eq!(less_ids.len(), all_ids.len() - 2);
    for (id, request) in &less_ids {
        assert_eq!(
            all_ids.get(id),
            Some(request),
            "{id} names another row once the list changed"
        );
    }
}

#[test]
fn an_existing_index_is_refused_before_anything_is_written() {
    let w = world("index-exists");
    std::fs::write(j5_export::index_path(&w.root.join("out")).unwrap(), b"").unwrap();
    let e = export(&w, "out", &empty(&w)).expect_err("an existing index");
    assert!(e.contains("exists"), "{e}");
    assert!(!w.root.join("out").exists());
}

/// The world's registration as JSON, to edit before committing a copy.
fn registration_json(w: &World) -> Value {
    serde_json::from_slice(&std::fs::read(&w.registration).unwrap()).unwrap()
}

/// `reg` committed alone at `campaign/registration.json` in a new git repository under the world's
/// root, as the binary's code-commit rule requires; returns the registration's path.
fn committed(w: &World, tag: &str, reg: &Value) -> PathBuf {
    let repo = w.root.join(format!("repo-{tag}"));
    std::fs::create_dir_all(repo.join("campaign")).unwrap();
    let path = repo.join("campaign/registration.json");
    std::fs::write(&path, reg.to_string()).unwrap();
    let steps: [&[&str]; 3] = [
        &["init", "-q"],
        &["add", "campaign/registration.json"],
        &["commit", "-q", "-m", "registration"],
    ];
    for args in steps {
        let out = Command::new("git")
            .current_dir(&repo)
            .args([
                "-c",
                "user.name=r1-export",
                "-c",
                "user.email=r1-export",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    path
}

/// `qd-heads r1-export` with the world's tokenizer and floor, into `<root>/<out>`, plus `extra`.
fn cli(w: &World, registration: &Path, out: &str, extra: &[&OsStr]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qd-heads"))
        .arg("r1-export")
        .arg("--registration")
        .arg(registration)
        .arg("--tokenizer")
        .arg(&w.tokenizer)
        .arg("--floor-rows")
        .arg(&w.floor)
        .arg("--out")
        .arg(w.root.join(out))
        .args(extra)
        .output()
        .unwrap()
}

/// The train export's own inputs: the pool, its report and `exclusions`.
fn train_args<'a>(w: &'a World, exclusions: &'a Path) -> [&'a OsStr; 6] {
    [
        "--pool-report".as_ref(),
        w.report.as_os_str(),
        "--agreed-rows".as_ref(),
        w.agreed.as_os_str(),
        "--exclusions".as_ref(),
        exclusions.as_os_str(),
    ]
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// A registration whose exclusion-list pin is `pin` (`None` removes it) and whose `status` is
/// `status` (`None` leaves the key out).
fn with_pin(w: &World, pin: Option<&str>, status: Option<&str>) -> Value {
    let mut reg = registration_json(w);
    match pin {
        Some(p) => reg["rows"]["train_export"] = json!({"exclusions": {"sha256": p}}),
        None => {
            reg["rows"].as_object_mut().unwrap().remove("train_export");
        }
    }
    if let Some(s) = status {
        reg["status"] = json!(s);
    }
    reg
}

/// Lead ruling R10 (kit): `--synthetic-only` writes the floor rows alone. Neither pool file exists
/// here, so the export opens neither; the manifest counts no real row, holds no pool pin, and
/// says that no exclusion list was read (with the value the shard writer is given for it).
#[test]
fn the_cli_exports_the_floor_alone_under_synthetic_only_and_opens_no_pool_file() {
    let w = world("cli-synthetic");
    let reg = registration_json(&w);
    std::fs::remove_file(&w.agreed).unwrap();
    std::fs::remove_file(&w.report).unwrap();
    let path = committed(&w, "synthetic", &reg);
    let out = cli(&w, &path, "syn", &["--synthetic-only".as_ref()]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        String::from_utf8_lossy(&out.stdout)
            .contains("r1-export (synthetic-only): 8 rows (0 real, 8 synthetic"),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let dir = w.root.join("syn");
    let rows = rows_of(&dir);
    assert_eq!(rows.len(), 8);
    for r in &rows {
        assert_eq!(r["source"], "synthetic");
        assert!(r["row_id"].as_str().unwrap().starts_with("floor:"), "{r}");
    }
    let m = manifest(&dir);
    assert_eq!(m["format"], FORMAT);
    assert_eq!(m["run_target"], RUN_TARGET);
    assert_eq!(m["rows_scope"], "synthetic-only");
    assert_eq!(m["counts"]["by_source"], json!({"real": 0, "synthetic": 8}));
    assert_eq!(m["pins"]["agreed_rows_sha256"], Value::Null);
    assert_eq!(m["pins"]["pool_report_sha256"], Value::Null);
    assert_eq!(
        m["pins"]["floor_rows_sha256"],
        reg["rows"]["train_synthetic"]["rows_sha256"]
    );
    let x = &m["exclusions"];
    assert_eq!(x["list"], "none");
    assert_eq!(x["registration_pin"], "not compared");
    assert_eq!(x["sha256"], sha256_hex(b"").as_str());
    assert_eq!(
        (x["entries"].as_u64(), x["rows_excluded"].as_u64()),
        (Some(0), Some(0))
    );
}

/// `--synthetic-only` takes no pool file and no exclusion list: each of the three beside it is
/// refused by name, before anything is written. A train export without its three inputs is
/// refused the same way.
#[test]
fn the_cli_refuses_a_pool_file_or_an_exclusion_list_beside_synthetic_only_by_name() {
    let w = world("cli-refusals");
    let path = committed(&w, "refusals", &registration_json(&w));
    let empty = empty(&w);
    for (flag, value) in [
        ("--pool-report", w.report.as_os_str()),
        ("--agreed-rows", w.agreed.as_os_str()),
        ("--exclusions", empty.as_os_str()),
    ] {
        let out = cli(
            &w,
            &path,
            "out",
            &["--synthetic-only".as_ref(), flag.as_ref(), value],
        );
        assert_eq!(out.status.code(), Some(2), "{flag}");
        let err = stderr(&out);
        assert!(
            err.contains(&format!(
                "--synthetic-only opens no pool file and reads no exclusion list: drop {flag}"
            )),
            "{flag}: {err}"
        );
        assert!(!w.root.join("out").exists());
    }
    let out = cli(&w, &path, "out", &[]);
    assert_eq!(out.status.code(), Some(2));
    let err = stderr(&out);
    assert!(
        err.contains("a train export needs --pool-report, --agreed-rows and --exclusions"),
        "{err}"
    );
    assert!(!w.root.join("out").exists());
}

/// The gate floor for a gate-rows export: the floor fixture with every row but the first given a
/// new context (and its sha256), so the first is the one row the J4 floor holds. Returns the file
/// and the registration with `device_and_trainer.gate_rows` pinning it and its kept lines.
fn gate_world(w: &World, rows: impl Fn(Vec<Value>) -> Vec<Value>) -> (PathBuf, Value) {
    let gate: Vec<Value> = floor_fixture()
        .into_iter()
        .enumerate()
        .map(|(n, mut r)| {
            if n > 0 {
                let context = format!("{} Gate.", r["context"].as_str().unwrap());
                r["context_sha256"] = json!(sha256_hex(context.as_bytes()));
                r["context"] = json!(context);
            }
            r
        })
        .collect();
    let gate = rows(gate);
    let body = jsonl(&gate);
    let kept = jsonl(&gate[1..]);
    let path = w.root.join("gate-floor.jsonl");
    std::fs::write(&path, &body).unwrap();
    let mut reg = registration_json(w);
    reg["device_and_trainer"] = json!({"gate_rows": {
        "source_rows_sha256": sha256_hex(body.as_bytes()),
        "source_filter": {"kept_rows_sha256": sha256_hex(kept.as_bytes()), "rows_dropped": 1},
        "rows_sha256": "PENDING: filled from the eval pre-pass",
    }});
    (path, reg)
}

fn gate_cli(w: &World, registration: &Path, gate: &Path, out: &str, extra: &[&OsStr]) -> Output {
    let mut args: Vec<&OsStr> = vec!["--gate-rows".as_ref(), gate.as_os_str()];
    args.extend_from_slice(extra);
    cli(w, registration, out, &args)
}

/// `--gate-rows` renders the pinned gate floor, less the J4 floor's contexts, as label-free eval
/// rows (the eval export's keys, `source` synthetic, `split` gate-rows). Neither pool file
/// exists, so neither is opened. The manifest counts by slot and by source and carries the source
/// and output sha256, the registration's sha256 and the code commit.
#[test]
fn the_cli_exports_the_gate_rows_as_label_free_eval_rows_and_opens_no_pool_file() {
    let w = world("cli-gate");
    let (gate, reg) = gate_world(&w, |g| g);
    std::fs::remove_file(&w.agreed).unwrap();
    std::fs::remove_file(&w.report).unwrap();
    let path = committed(&w, "gate", &reg);
    let out = gate_cli(&w, &path, &gate, "gate", &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout
            .contains("r1-export (gate-rows): 7 rows (0 real, 7 synthetic, 1 dropped as J4 floor)"),
        "{stdout}"
    );
    let dir = w.root.join("gate");
    let body = std::fs::read(dir.join("rows.jsonl")).unwrap();
    let rows = rows_of(&dir);
    assert_eq!(rows.len(), 7);
    for r in &rows {
        let keys: Vec<&str> = r.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, r1_export::EVAL_ROW_KEYS, "{r}");
        assert_eq!(r["source"], "synthetic");
        assert_eq!(r["split"], GATE_SPLIT);
        assert!(r["row_id"].as_str().unwrap().starts_with("gate:"), "{r}");
        assert_eq!(r["request"]["task"], r["slot"], "{r}");
        assert_eq!(
            r["k"],
            r["request"]["slots"][0]["options"]
                .as_array()
                .unwrap()
                .len()
        );
    }
    let m = manifest(&dir);
    assert_eq!(m["format"], FORMAT);
    assert_eq!(m["run_target"], RUN_TARGET);
    assert_eq!(m["rows_scope"], "gate-rows");
    assert_eq!(m["split"], GATE_SPLIT);
    assert_eq!(m["counts"]["rows"], 7);
    assert_eq!(m["counts"]["by_source"], json!({"real": 0, "synthetic": 7}));
    assert_eq!(m["counts"]["dropped_as_j4_floor"], 1);
    let by_slot = m["counts"]["by_slot"].as_object().unwrap();
    assert_eq!(by_slot.values().filter_map(Value::as_u64).sum::<u64>(), 7);
    let gp = &reg["device_and_trainer"]["gate_rows"];
    assert_eq!(m["source_sha256"], gp["source_rows_sha256"]);
    assert_eq!(m["pins"]["source_rows_sha256"], gp["source_rows_sha256"]);
    assert_eq!(
        m["pins"]["kept_rows_sha256"],
        gp["source_filter"]["kept_rows_sha256"]
    );
    assert_eq!(
        m["pins"]["j4_floor_rows_sha256"],
        reg["rows"]["train_synthetic"]["rows_sha256"]
    );
    assert_eq!(
        m["registration_sha256"],
        sha256_hex(&std::fs::read(&path).unwrap()).as_str()
    );
    let commit = m["code_commit"].as_str().unwrap();
    assert!(
        commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit()),
        "{commit}"
    );
    assert_eq!(m["files"][0]["sha256"], sha256_hex(&body).as_str());
    assert_eq!(m["files"][0]["bytes"], body.len());
    assert!(!w.root.join("gate.mac-index.jsonl").exists());
}

/// The gate floor is held to `device_and_trainer.gate_rows.source_rows_sha256`: an absent,
/// PENDING, malformed or different pin each refuses before anything is written.
#[test]
fn a_gate_rows_export_refuses_a_source_pin_that_is_absent_pending_malformed_or_different() {
    let w = world("cli-gate-pin");
    let (gate, reg) = gate_world(&w, |g| g);
    let cases: [(&str, Option<Value>, &str); 5] = [
        (
            "absent",
            None,
            "states no pin at /device_and_trainer/gate_rows/source_rows_sha256",
        ),
        (
            "pending",
            Some(json!("PENDING: filled later")),
            "is PENDING",
        ),
        ("short", Some(json!("abc123")), "is not a lowercase sha256"),
        (
            "upper",
            Some(json!(BASE_PIN.to_uppercase())),
            "is not a lowercase sha256",
        ),
        ("other", Some(json!(BASE_PIN)), BASE_PIN),
    ];
    for (tag, pin, want) in cases {
        let mut r = reg.clone();
        let gp = r["device_and_trainer"]["gate_rows"]
            .as_object_mut()
            .unwrap();
        match pin {
            Some(p) => {
                gp.insert("source_rows_sha256".into(), p);
            }
            None => {
                gp.remove("source_rows_sha256");
            }
        }
        let path = committed(&w, &format!("pin-{tag}"), &r);
        let out = gate_cli(&w, &path, &gate, "out", &[]);
        assert_eq!(out.status.code(), Some(2), "{tag}");
        let err = stderr(&out);
        assert!(err.contains(want), "{tag}: {err}");
        assert!(!w.root.join("out").exists(), "{tag}");
    }
}

/// A gate row that is not synthetic (a `source` other than synthetic, or a posting key) refuses the
/// whole export, by count; the refusal carries no row text.
#[test]
fn a_gate_rows_export_refuses_rows_that_are_not_synthetic_by_count() {
    let w = world("cli-gate-real");
    let (gate, reg) = gate_world(&w, |mut g| {
        g[2]["source"] = json!("real");
        g[5]["posting_key"] = json!("a-posting");
        g
    });
    let path = committed(&w, "real", &reg);
    let out = gate_cli(&w, &path, &gate, "out", &[]);
    assert_eq!(out.status.code(), Some(2));
    let err = stderr(&out);
    assert!(err.contains("2 of 7 gate rows are not synthetic"), "{err}");
    assert!(
        !err.contains("Fixture") && !err.contains("a-posting"),
        "{err}"
    );
    assert!(!w.root.join("out").exists());
}

/// A gate-rows export over `reg` committed under `tag`, into `<root>/out`, refused with exit 2
/// and a message holding every `want`; nothing is written. Returns the message.
fn gate_refused(w: &World, tag: &str, reg: &Value, gate: &Path, want: &[&str]) -> String {
    let path = committed(w, tag, reg);
    let out = gate_cli(w, &path, gate, "out", &[]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(2), "{tag}: {err}");
    for needle in want {
        assert!(err.contains(needle), "{tag}: {err} lacks {needle:?}");
    }
    assert!(!w.root.join("out").exists(), "{tag}");
    err
}

/// The registration's gate_rows object with `key` (a JSON pointer below it) set to `value`
/// (`None` removes it).
fn with_gate_pin(reg: &Value, key: &str, value: Option<Value>) -> Value {
    let mut reg = reg.clone();
    let (parent, leaf) = key.rsplit_once('/').unwrap();
    let obj = reg
        .pointer_mut(&format!("/device_and_trainer/gate_rows{parent}"))
        .unwrap()
        .as_object_mut()
        .unwrap();
    match value {
        Some(v) => {
            obj.insert(leaf.to_owned(), v);
        }
        None => {
            obj.remove(leaf);
        }
    }
    reg
}

/// A PENDING source pin is refused as PENDING (not as malformed), on its own.
#[test]
fn a_gate_rows_export_refuses_a_pending_source_pin() {
    let w = world("gate-src-pending");
    let (gate, reg) = gate_world(&w, |g| g);
    let reg = with_gate_pin(
        &reg,
        "/source_rows_sha256",
        Some(json!("PENDING: filled later")),
    );
    gate_refused(
        &w,
        "src-pending",
        &reg,
        &gate,
        &[
            "/device_and_trainer/gate_rows/source_rows_sha256",
            "is PENDING",
        ],
    );
}

/// A source pin that is not a lowercase sha256 is refused by its form, before any file is hashed.
#[test]
fn a_gate_rows_export_refuses_a_malformed_source_pin() {
    let w = world("gate-src-malformed");
    let (gate, reg) = gate_world(&w, |g| g);
    let reg = with_gate_pin(&reg, "/source_rows_sha256", Some(json!("abc123")));
    let err = gate_refused(
        &w,
        "src-malformed",
        &reg,
        &gate,
        &[
            "/device_and_trainer/gate_rows/source_rows_sha256",
            "is not a lowercase sha256",
        ],
    );
    assert!(!err.contains("hashes to"), "{err}");
}

/// A well-formed source pin the gate floor does not hash to is refused naming both sha256.
#[test]
fn a_gate_rows_export_refuses_a_mismatched_source_pin_naming_both() {
    let w = world("gate-src-mismatch");
    let (gate, reg) = gate_world(&w, |g| g);
    let got = sha256_hex(&std::fs::read(&gate).unwrap());
    let reg = with_gate_pin(&reg, "/source_rows_sha256", Some(json!(BASE_PIN)));
    gate_refused(
        &w,
        "src-mismatch",
        &reg,
        &gate,
        &["the gate rows hashes to", &got, BASE_PIN],
    );
}

/// The kept-rows pin must be stated: absent, it is refused naming its pointer.
#[test]
fn a_gate_rows_export_refuses_an_absent_kept_rows_pin() {
    let w = world("gate-kept-absent");
    let (gate, reg) = gate_world(&w, |g| g);
    let reg = with_gate_pin(&reg, "/source_filter/kept_rows_sha256", None);
    gate_refused(
        &w,
        "kept-absent",
        &reg,
        &gate,
        &["states no pin at /device_and_trainer/gate_rows/source_filter/kept_rows_sha256"],
    );
}

/// The kept lines are held to the kept-rows pin: a pin they do not hash to is refused naming both.
#[test]
fn a_gate_rows_export_refuses_kept_rows_that_are_not_the_kept_rows_pin() {
    let w = world("gate-kept-mismatch");
    let (gate, reg) = gate_world(&w, |g| g);
    let kept = reg["device_and_trainer"]["gate_rows"]["source_filter"]["kept_rows_sha256"]
        .as_str()
        .unwrap()
        .to_owned();
    let reg = with_gate_pin(
        &reg,
        "/source_filter/kept_rows_sha256",
        Some(json!(BASE_PIN)),
    );
    gate_refused(
        &w,
        "kept-mismatch",
        &reg,
        &gate,
        &["the filtered gate rows hashes to", &kept, BASE_PIN],
    );
}

/// The J4 floor the gate floor is filtered against is held to rows.train_synthetic.rows_sha256.
#[test]
fn a_gate_rows_export_refuses_a_j4_floor_that_is_not_its_registered_pin() {
    let w = world("gate-j4-pin");
    let (gate, mut reg) = gate_world(&w, |g| g);
    let floor = sha256_hex(&std::fs::read(&w.floor).unwrap());
    reg["rows"]["train_synthetic"]["rows_sha256"] = json!(BASE_PIN);
    gate_refused(
        &w,
        "j4-pin",
        &reg,
        &gate,
        &["the J4 floor rows hashes to", &floor, BASE_PIN],
    );
}

/// Gate rows are not written where held-out sets live: an --out under a held-out path segment is
/// refused, and nothing is written there.
#[test]
fn a_gate_rows_export_refuses_an_out_under_a_held_out_segment() {
    let w = world("gate-out-heldout");
    let (gate, reg) = gate_world(&w, |g| g);
    let path = committed(&w, "out-heldout", &reg);
    let out = gate_cli(&w, &path, &gate, "held-out/gate", &[]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("carries a held-out path segment"), "{err}");
    assert!(!w.root.join("held-out/gate").exists());
}

/// An existing --out is refused before any input is read: the gate floor named here does not
/// exist, and the refusal is the out directory's, not the missing file's. The directory is left
/// as it was.
#[test]
fn a_gate_rows_export_refuses_an_existing_out_before_reading_any_input() {
    let w = world("gate-out-exists");
    let (_, reg) = gate_world(&w, |g| g);
    let path = committed(&w, "out-exists", &reg);
    let existing = w.root.join("exists");
    std::fs::create_dir_all(&existing).unwrap();
    std::fs::write(existing.join("keep.txt"), b"kept").unwrap();
    let missing = w.root.join("no-such-gate-floor.jsonl");
    let out = gate_cli(&w, &path, &missing, "exists", &[]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("exists; refusing to overwrite it"), "{err}");
    assert!(!err.contains("no-such-gate-floor"), "{err}");
    let names: Vec<_> = std::fs::read_dir(&existing)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names, vec![std::ffi::OsString::from("keep.txt")]);
    assert_eq!(std::fs::read(existing.join("keep.txt")).unwrap(), b"kept");
}

/// `--gate-rows` opens no pool file and no exclusion list: each of them, and `--synthetic-only`,
/// beside it is refused by name before anything is written.
#[test]
fn the_cli_refuses_a_pool_file_an_exclusion_list_or_synthetic_only_beside_gate_rows_by_name() {
    let w = world("cli-gate-flags");
    let (gate, reg) = gate_world(&w, |g| g);
    let path = committed(&w, "gate-flags", &reg);
    let empty = empty(&w);
    let cases: [(&str, Option<&OsStr>); 4] = [
        ("--pool-report", Some(w.report.as_os_str())),
        ("--agreed-rows", Some(w.agreed.as_os_str())),
        ("--exclusions", Some(empty.as_os_str())),
        ("--synthetic-only", None),
    ];
    for (flag, value) in cases {
        let mut extra: Vec<&OsStr> = vec![flag.as_ref()];
        extra.extend(value);
        let out = gate_cli(&w, &path, &gate, "out", &extra);
        assert_eq!(out.status.code(), Some(2), "{flag}");
        let err = stderr(&out);
        assert!(
            err.contains(&format!(
                "--gate-rows renders the pinned gate floor alone and opens no pool file or \
                 exclusion list: drop {flag}"
            )),
            "{flag}: {err}"
        );
        assert!(!w.root.join("out").exists(), "{flag}");
    }
}

/// Under `--synthetic-only` the floor is still held to the registration's `train_synthetic` pin.
#[test]
fn synthetic_only_still_holds_the_floor_to_its_registered_pin() {
    let w = world("cli-floor-pin");
    let mut reg = registration_json(&w);
    reg["rows"]["train_synthetic"]["rows_sha256"] = json!(BASE_PIN);
    let path = committed(&w, "floor-pin", &reg);
    let out = cli(&w, &path, "out", &["--synthetic-only".as_ref()]);
    assert_eq!(out.status.code(), Some(2));
    let err = stderr(&out);
    assert!(err.contains("not its registered pin"), "{err}");
    assert!(err.contains(BASE_PIN), "{err}");
    assert!(!w.root.join("out").exists());
}

/// Review finding on PR #4, ruled in R10: the list's sha256 is compared with the registration's
/// `rows.train_export.exclusions.sha256`. A hash pin that differs refuses and names both; the
/// equal pin exports and the manifest says it matched.
#[test]
fn an_exclusion_list_that_is_not_the_registrations_pin_is_refused_naming_both() {
    let w = world("cli-pin-differs");
    let one = list(&w, "one.jsonl", &[entry_for_agreed(0, "DC-1a")]);
    let got = sha256_hex(&std::fs::read(&one).unwrap());
    let pin = sha256_hex(b"");
    let path = committed(&w, "differs", &with_pin(&w, Some(&pin), None));
    let out = cli(&w, &path, "out", &train_args(&w, &one));
    assert_eq!(out.status.code(), Some(2));
    let err = stderr(&out);
    assert!(err.contains(&got) && err.contains(&pin), "{err}");
    assert!(!w.root.join("out").exists());

    let path = committed(&w, "matches", &with_pin(&w, Some(&got), None));
    let out = cli(&w, &path, "same", &train_args(&w, &one));
    assert!(out.status.success(), "{}", stderr(&out));
    let x = &manifest(&w.root.join("same"))["exclusions"];
    assert_eq!(x["list"], "read");
    assert_eq!(x["registration_pin"], "matched");
    assert_eq!(x["sha256"], got.as_str());
    assert_eq!(manifest(&w.root.join("same"))["rows_scope"], "train");
}

/// A PENDING pin is allowed only when the registration is a draft (its `status` begins
/// `DRAFT`); the manifest then records that the pin was pending. Any other registration with a
/// PENDING pin is refused.
#[test]
fn a_pending_exclusions_pin_exports_only_from_a_draft_and_is_recorded_as_pending() {
    let w = world("cli-pending");
    let empty = empty(&w);
    let pending = "PENDING: filled by the pins amendment";
    for (tag, status) in [("no-status", None), ("in-force", Some("in force"))] {
        let path = committed(&w, tag, &with_pin(&w, Some(pending), status));
        let out = cli(&w, &path, "out", &train_args(&w, &empty));
        assert_eq!(out.status.code(), Some(2), "{tag}");
        let err = stderr(&out);
        assert!(
            err.contains("PENDING") && err.contains("not a draft"),
            "{tag}: {err}"
        );
        assert!(!w.root.join("out").exists());
    }
    let path = committed(
        &w,
        "draft",
        &with_pin(&w, Some(pending), Some("DRAFT for the lead. Not in force.")),
    );
    let out = cli(&w, &path, "draft-out", &train_args(&w, &empty));
    assert!(out.status.success(), "{}", stderr(&out));
    let x = &manifest(&w.root.join("draft-out"))["exclusions"];
    assert_eq!(x["registration_pin"], "pending");
    assert_eq!(x["sha256"], sha256_hex(b"").as_str());
}

/// A registration that states no exclusion-list pin, or a pin that is neither a lowercase sha256
/// nor PENDING, is refused: an absent pin is never read as "no list".
#[test]
fn an_exclusions_pin_that_is_absent_or_malformed_is_refused() {
    let w = world("cli-pin-absent");
    let empty = empty(&w);
    for (tag, pin, needle) in [
        (
            "absent",
            None,
            "states no exclusion-list pin at /rows/train_export/exclusions/sha256",
        ),
        (
            "upper",
            Some("E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855"),
            "neither a lowercase sha256 nor PENDING",
        ),
    ] {
        let path = committed(&w, tag, &with_pin(&w, pin, Some("DRAFT")));
        let out = cli(&w, &path, "out", &train_args(&w, &empty));
        assert_eq!(out.status.code(), Some(2), "{tag}");
        let err = stderr(&out);
        assert!(err.contains(needle), "{tag}: {err}");
        assert!(!w.root.join("out").exists());
    }
}

/// An amended registration recording `pre` at the pre-amendment pointer, and nothing else.
fn amendment(pre: &str) -> Value {
    json!({"status": "DRAFT", "rows": {"train_export": {"pre_amendment_registration_sha256": pre}}})
}

/// The check over values with any bytes' sha256 (`r1_chain.rs` holds the file-level cases,
/// including the full match).
fn binding(
    amended: &Value,
    amended_sha: &str,
    manifest: &Value,
    summary: &Value,
) -> Result<String, String> {
    let (m_sha, s_sha) = (sha256_hex(b"a manifest"), sha256_hex(b"a summary"));
    r1_export::check_amendment_binding(amended, amended_sha, manifest, &m_sha, summary, &s_sha)
}

/// R10 "Binding order", checked after the fact: the pins amendment records the sha256 of the draft
/// the export and the pre-pass ran on, and both records must carry exactly that sha256. With the
/// registration matched, the check goes on to the file pins this amendment leaves out.
#[test]
fn a_pins_amendment_is_held_to_the_registration_sha256_its_export_and_prepass_recorded() {
    let pre = sha256_hex(b"the pre-amendment draft");
    let amended = amendment(&pre);
    let amended_sha = sha256_hex(amended.to_string().as_bytes());
    let ran_on_pre = json!({"registration_sha256": pre});
    let e = binding(&amended, &amended_sha, &ran_on_pre, &ran_on_pre).unwrap_err();
    assert!(
        e.contains(&format!("records nothing at {}", r1_export::MANIFEST_PIN)),
        "the registration matched, so the next refusal is the absent manifest pin: {e}"
    );
    let other = sha256_hex(b"another registration");
    let ran_on_other = json!({"registration_sha256": other});
    for (manifest, summary, what) in [
        (&ran_on_other, &ran_on_pre, "the export manifest"),
        (&ran_on_pre, &ran_on_other, "the train pre-pass summary"),
    ] {
        let e = binding(&amended, &amended_sha, manifest, summary).unwrap_err();
        assert!(
            e.contains(what) && e.contains(&other) && e.contains(&pre),
            "{e}"
        );
    }
    let e = binding(&amended, &amended_sha, &json!({}), &ran_on_pre).unwrap_err();
    assert!(
        e.contains("no registration_sha256") && e.contains(&pre),
        "{e}"
    );
}

#[test]
fn an_amendment_without_a_pre_amendment_sha256_or_hashing_to_it_is_refused() {
    let pre = sha256_hex(b"the pre-amendment draft");
    let ran_on_pre = json!({"registration_sha256": pre});
    for amended in [
        json!({"rows": {"train_export": {}}}),
        amendment("PENDING"),
        amendment(&pre.to_uppercase()),
    ] {
        let e = binding(&amended, "0", &ran_on_pre, &ran_on_pre).unwrap_err();
        assert!(e.contains(r1_export::PRE_AMENDMENT_PIN), "{e}");
    }
    let e = binding(&amendment(&pre), &pre, &ran_on_pre, &ran_on_pre).unwrap_err();
    assert!(e.contains("same sha256") && e.contains(&pre), "{e}");
}
