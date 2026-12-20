//! `qd-heads j5-export` (Fable's ruling of 2026-11-19, items 3 and 4): the projection's exact key
//! set, the pins, the refusals, determinism, `--synthetic-only`, and the door. Rows are the invented
//! fixtures under `tests/fixtures/j5/`; no real Vani row, and no Qwen file, is read.
#![cfg(target_os = "macos")]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use qd_heads::j5_export::{self, Inputs, PoolPaths, ROW_KEYS, Rows, Summary};
use qd_heads::zero_shot;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career;
use serde_json::{Map, Value, json};

const EXC: &str = "EXC-2026-11-19-J5-COLAB-TRAIN-ROWS";
const BASE_PIN: &str = "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d";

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

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("qd-j5-{}-{name}", std::process::id()));
    if d.exists() {
        std::fs::remove_dir_all(&d).unwrap();
    }
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn jsonl(rows: &[Value]) -> String {
    rows.iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// A WordLevel tokenizer: every letter A..P and Z one token, every other word [UNK].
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

/// A world on disk: the files the export is handed, with pins computed from them unless a case
/// overrides one.
struct World {
    root: PathBuf,
    registration: PathBuf,
    tokenizer: PathBuf,
    floor: PathBuf,
    report: PathBuf,
    agreed: PathBuf,
}

#[derive(Default)]
struct Case {
    agreed: Option<Vec<Value>>,
    floor: Option<Vec<Value>>,
    /// Replace a pin in the registration after the files were written.
    pin_override: Option<(&'static str, String)>,
    /// The directory (under the scratch root) the pool files live in.
    pool_dir: Option<&'static str>,
    floor_name: Option<&'static str>,
}

fn world(name: &str, case: Case) -> World {
    let root = scratch(name);
    let pool_dir = root.join(case.pool_dir.unwrap_or("pool-v2"));
    let agreed_dir = pool_dir.join("agreed");
    std::fs::create_dir_all(&agreed_dir).unwrap();
    let agreed_body = jsonl(&case.agreed.unwrap_or_else(|| fixture("agreed-rows.jsonl")));
    let agreed = agreed_dir.join("rows.jsonl");
    std::fs::write(&agreed, &agreed_body).unwrap();
    let agreed_sha = sha256_hex(agreed_body.as_bytes());
    let report_body = json!({
        "format": "qd-job-pool.v2",
        "pools": {"agreed": {"source": "vani-agreed", "files": {"rows.jsonl": {
            "sha256": agreed_sha, "rows": agreed_body.lines().count()}}}},
    })
    .to_string();
    let report = pool_dir.join("report.json");
    std::fs::write(&report, &report_body).unwrap();
    let floor_dir = root.join("floor");
    std::fs::create_dir_all(&floor_dir).unwrap();
    let floor_body = jsonl(&case.floor.unwrap_or_else(|| fixture("floor-rows.jsonl")));
    let floor = floor_dir.join(case.floor_name.unwrap_or("rows.jsonl"));
    std::fs::write(&floor, &floor_body).unwrap();
    let tokenizer = root.join("tokenizer.json");
    std::fs::write(&tokenizer, tokenizer_json()).unwrap();
    let mut reg = json!({
        "format": "lappi-job-preregistration.v1",
        "exception": EXC,
        "base": {"safetensors_sha256": BASE_PIN},
        "rows": {
            "train_real": {"rows_sha256": agreed_sha,
                           "pool_report_sha256": sha256_hex(report_body.as_bytes())},
            "train_synthetic": {"rows_sha256": sha256_hex(floor_body.as_bytes())},
        },
    });
    if let Some((which, pin)) = case.pin_override {
        let pointer = match which {
            "agreed" => "/rows/train_real/rows_sha256",
            "report" => "/rows/train_real/pool_report_sha256",
            "floor" => "/rows/train_synthetic/rows_sha256",
            other => panic!("unknown pin {other}"),
        };
        *reg.pointer_mut(pointer).unwrap() = json!(pin);
    }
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

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

fn export(
    w: &World,
    out_name: &str,
    synthetic_only: bool,
    door_pin: Option<&str>,
) -> Result<Summary, String> {
    let rows = if synthetic_only {
        Rows::SyntheticOnly
    } else {
        Rows::Train(PoolPaths {
            report: &w.report,
            agreed_rows: &w.agreed,
        })
    };
    export_rows(w, out_name, rows, door_pin)
}

fn export_rows(
    w: &World,
    out_name: &str,
    rows: Rows<'_>,
    door_pin: Option<&str>,
) -> Result<Summary, String> {
    let out = w.root.join(out_name);
    // The registration's pool pin, read from it rather than from the pool file, which a
    // synthetic-only or parity-floor case removes.
    let agreed_pin = read_json(&w.registration)["rows"]["train_real"]["rows_sha256"]
        .as_str()
        .unwrap()
        .to_owned();
    j5_export::run(&Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        floor_rows: &w.floor,
        rows,
        out: &out,
        code_commit: COMMIT,
        door_pool_pin: door_pin.unwrap_or(&agreed_pin),
        // The projection is tested on its own; the stop is tested below with the compiled list.
        door_stopped: &[],
    })
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn rows_of(out: &Path) -> Vec<Value> {
    std::fs::read_to_string(out.join("rows.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn refused_and_clean(w: &World, r: Result<Summary, String>, needle: &str) {
    let e = r.expect_err("the export must refuse");
    assert!(e.contains(needle), "{e:?} lacks {needle:?}");
    assert!(
        !w.root.join("out").exists(),
        "an export dir was left behind"
    );
    assert!(
        !w.root.join("out.mac-index.jsonl").exists(),
        "an index file was left behind"
    );
}

#[test]
fn the_projection_has_exactly_the_registered_keys_and_no_identity() {
    let w = world("keys", Case::default());
    let s = export(&w, "out", false, None).unwrap();
    assert_eq!((s.rows, s.real, s.synthetic), (16, 8, 8));
    let out = w.root.join("out");
    let names: BTreeSet<String> = std::fs::read_dir(&out)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(
        names,
        BTreeSet::from(["manifest.json".to_owned(), "rows.jsonl".to_owned()])
    );
    let body = std::fs::read_to_string(out.join("rows.jsonl")).unwrap();
    let want: BTreeSet<&str> = ROW_KEYS.into_iter().collect();
    assert_eq!(
        want,
        BTreeSet::from(["i", "slot", "source", "ids", "label", "k", "letters"])
    );
    let tok = tokenizers::Tokenizer::from_bytes(tokenizer_json().as_bytes()).unwrap();
    let letters = zero_shot::letter_ids(&tok).unwrap();
    let specs = synth_career::fixture().unwrap();
    for (i, v) in rows_of(&out).iter().enumerate() {
        let keys: BTreeSet<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, want, "row {i}");
        assert_eq!(v["i"], json!(i as u64));
        let spec = specs
            .iter()
            .find(|s| s.task == v["slot"].as_str().unwrap())
            .unwrap();
        let k = spec.options.len();
        assert_eq!(v["k"], json!(k));
        assert!(v["label"].as_u64().unwrap() < k as u64);
        let got: Vec<u64> = v["letters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect();
        let exp: Vec<u64> = letters[..k].iter().map(|&x| u64::from(x)).collect();
        assert_eq!(got, exp, "row {i} letters are the first k of letter_ids");
        assert_eq!(
            v["source"],
            json!(if i < 8 { "real" } else { "synthetic" }),
            "real rows first"
        );
    }
    // Nothing that names a posting, a teacher, a reading or the text travels.
    for forbidden in [
        "posting_key",
        "fixture:key",
        "teacher",
        "reading",
        "row_version",
        "title",
        "location",
        "Fixture",
        "context",
        "vani-agreed",
        "id\":\"",
    ] {
        assert!(
            !body.contains(forbidden),
            "rows.jsonl carries {forbidden:?}"
        );
    }
    let manifest = std::fs::read_to_string(out.join("manifest.json")).unwrap();
    for forbidden in ["fixture:key", "Fixture", "teacher"] {
        assert!(
            !manifest.contains(forbidden),
            "manifest.json carries {forbidden:?}"
        );
    }
}

#[test]
fn a_real_rows_ids_are_arm_ds_bare_render() {
    let w = world("parity", Case::default());
    export(&w, "out", false, None).unwrap();
    let rows = rows_of(&w.root.join("out"));
    let tok = tokenizers::Tokenizer::from_bytes(tokenizer_json().as_bytes()).unwrap();
    let added = zero_shot::added_ids(&tok);
    let specs = synth_career::fixture().unwrap();
    for (i, a) in fixture("agreed-rows.jsonl").iter().enumerate() {
        let spec = specs
            .iter()
            .find(|s| s.task == a["family_id"].as_str().unwrap())
            .unwrap();
        let p = zero_shot::build_prompt(
            &tok,
            &added,
            spec,
            a["title"].as_str().unwrap(),
            a["location"].as_str().unwrap(),
            a["context"].as_str().unwrap(),
            "",
        )
        .unwrap();
        let got: Vec<u32> = rows[i]["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(got, p.ids, "row {i} is zero_shot::build_prompt's ids");
        let label = spec
            .options
            .iter()
            .position(|o| o == a["label"].as_str().unwrap())
            .unwrap();
        assert_eq!(rows[i]["label"], json!(label));
    }
}

#[test]
fn the_manifest_states_the_registered_facts_and_hashes_its_rows_file() {
    let w = world("manifest", Case::default());
    let s = export(&w, "out", false, None).unwrap();
    let out = w.root.join("out");
    let m = read_json(&out.join("manifest.json"));
    assert_eq!(m["format"], "qd-j5-colab-rows.v1");
    assert_eq!(m["exception"], EXC);
    assert_eq!(
        m["registration"],
        "campaign/job-model-j5-lora-quick-preregistered.json"
    );
    assert_eq!(m["split"], "train");
    assert_eq!(m["redacted"], json!(true));
    assert_eq!(m["run_target"], format!("cloud-train-rows:{EXC}"));
    assert_eq!(m["rows_scope"], "train");
    assert_eq!(m["code_commit"], COMMIT);
    assert_eq!(m["pins"]["base_safetensors_sha256"], BASE_PIN);
    assert_eq!(
        m["pins"]["tokenizer_json_sha256"],
        sha256_hex(tokenizer_json().as_bytes())
    );
    assert_eq!(
        m["registration_sha256"],
        sha256_hex(&std::fs::read(&w.registration).unwrap())
    );
    let body = std::fs::read(out.join("rows.jsonl")).unwrap();
    assert_eq!(
        m["files"],
        json!([{"name": "rows.jsonl", "sha256": sha256_hex(&body), "bytes": body.len()}])
    );
    assert_eq!(m["files"][0]["sha256"], json!(s.rows_sha256));
    assert_eq!(m["counts"]["rows"], 16);
    assert_eq!(m["counts"]["by_source"], json!({"real": 8, "synthetic": 8}));
    assert_eq!(m["counts"]["by_slot"].as_object().unwrap().len(), 4);
    assert_eq!(m["counts"]["by_slot"]["career.jd_role_fit"], 4);
    let longest = rows_of(&out)
        .iter()
        .map(|r| r["ids"].as_array().unwrap().len())
        .max()
        .unwrap();
    assert_eq!(m["counts"]["max_len"], longest);
}

#[test]
fn the_mac_index_sits_outside_the_export_and_maps_ordinals_to_rows() {
    let w = world("index", Case::default());
    let s = export(&w, "out", false, None).unwrap();
    assert_eq!(s.index, w.root.join("out.mac-index.jsonl"));
    assert!(
        !s.index.starts_with(w.root.join("out")),
        "inside the export dir"
    );
    let lines: Vec<Value> = std::fs::read_to_string(&s.index)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 16);
    assert_eq!(lines[0]["i"], 0);
    assert_eq!(lines[0]["posting_key"], "fixture:key:0");
    assert_eq!(lines[0]["pool"], "agreed");
    assert_eq!(lines[8]["pool"], "floor");
    assert_eq!(lines[15]["i"], 15);
}

#[test]
fn two_runs_are_byte_equal() {
    let w = world("determinism", Case::default());
    export(&w, "a", false, None).unwrap();
    export(&w, "b", false, None).unwrap();
    for f in ["rows.jsonl", "manifest.json"] {
        assert_eq!(
            std::fs::read(w.root.join("a").join(f)).unwrap(),
            std::fs::read(w.root.join("b").join(f)).unwrap(),
            "{f}"
        );
    }
    assert_eq!(
        std::fs::read(w.root.join("a.mac-index.jsonl")).unwrap(),
        std::fs::read(w.root.join("b.mac-index.jsonl")).unwrap()
    );
}

#[test]
fn synthetic_only_writes_floor_rows_and_opens_no_pool_file() {
    let w = world("synthetic", Case::default());
    // The pool files do not exist at all: a synthetic-only export must not need them.
    std::fs::remove_file(&w.agreed).unwrap();
    std::fs::remove_file(&w.report).unwrap();
    let s = export(&w, "out", true, None).unwrap();
    assert_eq!((s.rows, s.real, s.synthetic), (8, 0, 8));
    let out = w.root.join("out");
    let rows = rows_of(&out);
    assert!(rows.iter().all(|r| r["source"] == "synthetic"));
    let m = read_json(&out.join("manifest.json"));
    assert_eq!(m["rows_scope"], "synthetic-only");
    assert_eq!(m["counts"]["by_source"], json!({"real": 0, "synthetic": 8}));
}

#[test]
fn a_floor_row_is_framed_like_a_real_one_around_its_verbatim_context() {
    let w = world("floor", Case::default());
    export(&w, "out", true, None).unwrap();
    let rows = rows_of(&w.root.join("out"));
    let tok = tokenizers::Tokenizer::from_bytes(tokenizer_json().as_bytes()).unwrap();
    let added = zero_shot::added_ids(&tok);
    let specs = synth_career::fixture().unwrap();
    for (i, f) in fixture("floor-rows.jsonl").iter().enumerate() {
        let spec = specs
            .iter()
            .find(|s| s.task == f["family"].as_str().unwrap())
            .unwrap();
        let (p, _) = zero_shot::build_prompt_from_context(
            &tok,
            &added,
            spec,
            f["context"].as_str().unwrap(),
            false,
        )
        .unwrap();
        let got: Vec<u32> = rows[i]["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(got, p.ids, "floor row {i}");
        assert_eq!(rows[i]["label"], f["class_index"]);
    }
}

/// Floor-format rows with their real context_sha256 (the fixture's are placeholders).
fn with_sha(rows: Vec<Value>) -> Vec<Value> {
    rows.into_iter()
        .map(|mut r| {
            let sha = sha256_hex(r["context"].as_str().unwrap().as_bytes());
            r["context_sha256"] = json!(sha);
            r
        })
        .collect()
}

/// The successor's world: the J4-format floor (real context shas), a gate file of the floor's own
/// rows (all dropped) plus as many new contexts, and a quick2 registration whose amendment pins
/// them; `edit` may change the amendment's pins before the registration is written.
fn quick2_world(name: &str, edit: impl FnOnce(&mut Value)) -> (World, PathBuf) {
    let floor = with_sha(fixture("floor-rows.jsonl"));
    let w = world(
        name,
        Case {
            floor: Some(floor.clone()),
            ..Case::default()
        },
    );
    let fresh = with_sha(
        floor
            .iter()
            .map(|r| {
                let mut r = r.clone();
                let c = r["context"]
                    .as_str()
                    .unwrap()
                    .replace("patience number", "gate number");
                r["context"] = json!(c);
                r
            })
            .collect(),
    );
    let gate_rows: Vec<Value> = floor.iter().chain(fresh.iter()).cloned().collect();
    let gate_body = jsonl(&gate_rows);
    let gate = w.root.join("gate").join("rows.jsonl");
    std::fs::create_dir_all(gate.parent().unwrap()).unwrap();
    std::fs::write(&gate, &gate_body).unwrap();
    let kept = jsonl(&fresh);
    let mut n_slot = Map::new();
    for r in &fresh {
        let f = r["family"].as_str().unwrap().to_owned();
        let n = n_slot.get(&f).and_then(Value::as_u64).unwrap_or(0) + 1;
        n_slot.insert(f, json!(n));
    }
    let mut reg = read_json(&w.registration);
    reg["exception"] = json!(QUICK2_EXC);
    reg["amendment_2026_11_19_gate_readings_and_row_pins"] = json!({"gate_rows_pins": {
        "floor_rows_jsonl_sha256": sha256_hex(gate_body.as_bytes()),
        "filtered_rows_sha256": sha256_hex(kept.as_bytes()),
        "n_slot_after_filter": n_slot,
    }});
    edit(&mut reg);
    std::fs::write(&w.registration, reg.to_string()).unwrap();
    (w, gate)
}

const QUICK2_EXC: &str = "EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS";

fn run_with(w: &World, rows: Rows<'_>, stopped: &[(&str, &str)]) -> Result<Summary, String> {
    j5_export::run(&Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        floor_rows: &w.floor,
        rows,
        out: &w.root.join("out"),
        code_commit: COMMIT,
        door_pool_pin: "00",
        door_stopped: stopped,
    })
}

/// The quick2 world with its exception put in force by the registration's amendment.
fn quick2_in_force(name: &str) -> (World, PathBuf) {
    quick2_world(name, |r| {
        r["amendment_2026_11_19_exception_in_force_and_training_readings"] =
            json!({"exception_in_force": {"id": QUICK2_EXC}});
    })
}

fn run_train(w: &World, stopped: &[(&str, &str)]) -> Result<Summary, String> {
    let agreed_pin = read_json(&w.registration)["rows"]["train_real"]["rows_sha256"]
        .as_str()
        .unwrap()
        .to_owned();
    j5_export::run(&Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        floor_rows: &w.floor,
        rows: Rows::Train(PoolPaths {
            report: &w.report,
            agreed_rows: &w.agreed,
        }),
        out: &w.root.join("out"),
        code_commit: COMMIT,
        door_pool_pin: &agreed_pin,
        door_stopped: stopped,
    })
}

#[test]
fn a_quick2_train_export_goes_through_the_door_under_its_own_exception_and_counts_tokens() {
    let (w, _gate) = quick2_in_force("quick2-train");
    let s = run_train(&w, qd_preflight::pool_policy::STOPPED_EXCEPTIONS).unwrap();
    assert!(s.real > 0 && s.synthetic > 0, "{s:?}");
    let out = w.root.join("out");
    let m = read_json(&out.join("manifest.json"));
    assert_eq!(m["exception"], QUICK2_EXC);
    assert_eq!(
        m["registration"],
        "campaign/job-model-lora-quick2-preregistered.json"
    );
    assert_eq!(m["run_target"], format!("cloud-train-rows:{QUICK2_EXC}"));
    assert_eq!(
        (m["rows_scope"].as_str(), m["redacted"].as_bool()),
        (Some("train"), Some(true))
    );
    let tokens: u64 = rows_of(&out)
        .iter()
        .map(|r| r["ids"].as_array().unwrap().len() as u64)
        .sum();
    assert_eq!(m["counts"]["tokens"], tokens);
}

#[test]
fn a_quick2_train_export_is_refused_until_its_exception_is_in_force() {
    let (w, _gate) = quick2_world("quick2-train-not-in-force", |_| {});
    refused_and_clean(&w, run_train(&w, &[]), "not in force");
}

#[test]
fn quick2_gate_rows_drop_every_j4_floor_context_and_state_no_exception() {
    let (w, gate) = quick2_world("quick2-gate", |_| {});
    let s = run_with(
        &w,
        Rows::GateRows(&gate),
        qd_preflight::pool_policy::STOPPED_EXCEPTIONS,
    )
    .unwrap();
    assert_eq!((s.rows, s.real, s.synthetic), (8, 0, 8));
    let out = w.root.join("out");
    let m = read_json(&out.join("manifest.json"));
    assert!(m["exception"].is_null(), "{m}");
    assert_eq!(
        m["registration"],
        "campaign/job-model-lora-quick2-preregistered.json"
    );
    assert_eq!(m["rows_scope"], "gate-rows");
    assert_eq!(m["synthetic"], true);
    assert_eq!(m["counts"]["dropped_as_j4_floor"], 8);
    assert_eq!(
        m["pins"]["gate_rows_sha256"],
        sha256_hex(&std::fs::read(&gate).unwrap())
    );
    assert!(m.get("redacted").is_none() && m["pins"].get("agreed_rows_sha256").is_none());
    let index = std::fs::read_to_string(s.index).unwrap();
    assert!(
        index.lines().all(|l| l.contains("\"pool\":\"gate\"")),
        "{index}"
    );
    for r in rows_of(&out) {
        assert_eq!(r["source"], "synthetic");
    }
}

#[test]
fn quick2_admits_no_parity_scope_nor_train_before_in_force_and_j5_admits_no_gate_rows() {
    let (w, _gate) = quick2_world("quick2-scopes", |_| {});
    let train = Rows::Train(PoolPaths {
        report: &w.report,
        agreed_rows: &w.agreed,
    });
    // A train scope is the successor's, but only once its exception is in force.
    refused_and_clean(&w, run_with(&w, train, &[]), "not in force");
    refused_and_clean(
        &w,
        run_with(&w, Rows::ParityFloor, &[]),
        "admits no parity-floor",
    );
    let j5 = world("j5-no-gate", Case::default());
    let r = run_with(&j5, Rows::GateRows(&j5.floor), &[]);
    refused_and_clean(&j5, r, "admits no gate-rows");
}

#[test]
fn quick2_synthetic_only_needs_no_door_and_states_no_exception() {
    let (w, _gate) = quick2_world("quick2-synth", |_| {});
    run_with(
        &w,
        Rows::SyntheticOnly,
        qd_preflight::pool_policy::STOPPED_EXCEPTIONS,
    )
    .unwrap();
    let m = read_json(&w.root.join("out").join("manifest.json"));
    assert!(
        m["exception"].is_null() && m["rows_scope"] == "synthetic-only",
        "{m}"
    );
}

#[test]
fn a_gate_export_refuses_any_pin_or_count_it_does_not_hold() {
    let key = "/amendment_2026_11_19_gate_readings_and_row_pins/gate_rows_pins";
    type Case = (&'static str, Box<dyn FnOnce(&mut Value)>, &'static str);
    let cases: [Case; 4] = [
        (
            "gate-pin",
            Box::new(move |r: &mut Value| {
                *r.pointer_mut(&format!("{key}/floor_rows_jsonl_sha256"))
                    .unwrap() = json!("ab".repeat(32));
            }),
            "the gate rows hashes",
        ),
        (
            "gate-filtered",
            Box::new(move |r: &mut Value| {
                *r.pointer_mut(&format!("{key}/filtered_rows_sha256"))
                    .unwrap() = json!("ab".repeat(32));
            }),
            "the filtered gate rows hashes",
        ),
        (
            "gate-count",
            Box::new(move |r: &mut Value| {
                *r.pointer_mut(&format!("{key}/n_slot_after_filter/career.jd_seniority"))
                    .unwrap() = json!(3);
            }),
            "per family",
        ),
        (
            "gate-none",
            Box::new(|r: &mut Value| {
                r.as_object_mut()
                    .unwrap()
                    .remove("amendment_2026_11_19_gate_readings_and_row_pins");
            }),
            "pins no gate rows",
        ),
    ];
    for (name, edit, why) in cases {
        let (w, gate) = quick2_world(name, edit);
        refused_and_clean(&w, run_with(&w, Rows::GateRows(&gate), &[]), why);
    }
}

#[test]
fn the_compiled_stopped_list_refuses_every_j5_export_and_leaves_nothing_behind() {
    // Owner ruling 2026-11-19 ("Refuse it"): the J5 arm is stopped, so its exception admits no
    // export, synthetic scopes included; the binary passes STOPPED_EXCEPTIONS.
    let w = world("stopped-door", Case::default());
    let agreed_pin = read_json(&w.registration)["rows"]["train_real"]["rows_sha256"]
        .as_str()
        .unwrap()
        .to_owned();
    for rows in [
        Rows::Train(PoolPaths {
            report: &w.report,
            agreed_rows: &w.agreed,
        }),
        Rows::SyntheticOnly,
        Rows::ParityFloor,
    ] {
        let r = j5_export::run(&Inputs {
            registration: &w.registration,
            tokenizer: &w.tokenizer,
            floor_rows: &w.floor,
            rows,
            out: &w.root.join("out"),
            code_commit: COMMIT,
            door_pool_pin: &agreed_pin,
            door_stopped: qd_preflight::pool_policy::STOPPED_EXCEPTIONS,
        });
        refused_and_clean(&w, r, "stopped");
    }
}

#[test]
fn parity_floor_rows_are_the_bare_contexts_cut_as_the_floor_features_were() {
    let w = world("parity-floor", Case::default());
    // A parity export opens no pool file.
    std::fs::remove_file(&w.agreed).unwrap();
    std::fs::remove_file(&w.report).unwrap();
    let s = export_rows(&w, "out", Rows::ParityFloor, None).unwrap();
    let floor = fixture("floor-rows.jsonl");
    let n = floor.len() as u64;
    assert_eq!((s.rows, s.real, s.synthetic), (n, 0, n));
    let out = w.root.join("out");
    let rows = rows_of(&out);
    let tok = tokenizers::Tokenizer::from_bytes(tokenizer_json().as_bytes()).unwrap();
    let added = zero_shot::added_ids(&tok);
    let specs = synth_career::fixture().unwrap();
    for (i, f) in floor.iter().enumerate() {
        let context = f["context"].as_str().unwrap();
        let want = qd_span_extract::posting_features::cut_verbatim(&tok, context)
            .unwrap()
            .tokens;
        let got: Vec<u32> = rows[i]["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            got, want,
            "floor row {i}: ids are the bare context, cut as the J4 floor features cut it"
        );
        // Not the slot prompt the synthetic-only scope writes for the same line.
        let spec = specs
            .iter()
            .find(|s| s.task == f["family"].as_str().unwrap())
            .unwrap();
        let (p, _) =
            zero_shot::build_prompt_from_context(&tok, &added, spec, context, false).unwrap();
        assert_ne!(got, p.ids, "floor row {i}");
        // Line order is feature order: row i is floor line i + 1.
        assert_eq!(rows[i]["i"], json!(i));
        assert_eq!(rows[i]["label"], f["class_index"]);
        assert_eq!(rows[i]["source"], "synthetic");
    }
    let m = read_json(&out.join("manifest.json"));
    assert_eq!(m["rows_scope"], "parity-floor");
    assert_eq!(m["counts"]["by_source"], json!({"real": 0, "synthetic": n}));
}

#[test]
fn the_cli_refuses_parity_floor_with_pool_files_or_with_synthetic_only() {
    let bin = env!("CARGO_BIN_EXE_qd-heads");
    let w = world("cli-parity", Case::default());
    let base = |extra: &[&str]| {
        Command::new(bin)
            .args(["j5-export", "--registration"])
            .arg(&w.registration)
            .arg("--tokenizer")
            .arg(&w.tokenizer)
            .arg("--floor-rows")
            .arg(&w.floor)
            .arg("--out")
            .arg(w.root.join("cli-out"))
            .args(extra)
            .output()
            .unwrap()
    };
    let pool = base(&[
        "--parity-floor",
        "--agreed-rows",
        w.agreed.to_str().unwrap(),
    ]);
    assert_eq!(pool.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&pool.stderr).contains("--parity-floor never opens a pool file")
    );
    let two = base(&["--parity-floor", "--synthetic-only"]);
    assert_eq!(two.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&two.stderr).contains("two scopes"));
    assert!(!w.root.join("cli-out").exists());
}

#[test]
fn a_pin_that_does_not_match_its_bytes_refuses() {
    for (which, needle) in [
        ("agreed", "the agreed rows hashes"),
        ("report", "the pool report hashes"),
        ("floor", "the floor rows hashes"),
    ] {
        let w = world(
            &format!("pin-{which}"),
            Case {
                pin_override: Some((which, "00".repeat(32))),
                ..Case::default()
            },
        );
        // The pool report records the real agreed hash, so an agreed-pin override fails there or
        // at the file: either way no row is read and nothing is written.
        let e = export(&w, "out", false, None).expect_err(which);
        assert!(
            e.contains(needle) || e.contains("registered pin"),
            "{which}: {e}"
        );
        assert!(!w.root.join("out").exists() && !w.root.join("out.mac-index.jsonl").exists());
    }
}

#[test]
fn a_held_out_path_segment_refuses_inputs_and_output() {
    let w = world(
        "heldout-in",
        Case {
            pool_dir: Some("heldout"),
            ..Case::default()
        },
    );
    let e = export(&w, "out", false, None).unwrap_err();
    assert!(e.contains("held-out"), "{e}");
    assert!(!w.root.join("out").exists());
    let w = world("heldout-out", Case::default());
    let e = export(&w, "heldout", false, None).unwrap_err();
    assert!(e.contains("held-out marker"), "{e}");
}

#[test]
fn a_row_whose_split_is_not_train_refuses() {
    for split in ["val", "test_time", "heldout_owner"] {
        let mut rows = fixture("agreed-rows.jsonl");
        rows[3]["split"] = json!(split);
        let w = world(
            &format!("split-{split}"),
            Case {
                agreed: Some(rows),
                ..Case::default()
            },
        );
        refused_and_clean(
            &w,
            export(&w, "out", false, None),
            "agreed rows line 4: split is not train",
        );
    }
}

#[test]
fn a_family_outside_the_four_slots_refuses() {
    for family in [
        "career.kb_match",
        "career.jd_triage",
        "knowledge.multiple_choice",
    ] {
        let mut rows = fixture("agreed-rows.jsonl");
        rows[0]["family_id"] = json!(family);
        let w = world(
            "family",
            Case {
                agreed: Some(rows),
                ..Case::default()
            },
        );
        refused_and_clean(
            &w,
            export(&w, "out", false, None),
            "outside the four career.jd slots",
        );
    }
    let mut floor = fixture("floor-rows.jsonl");
    floor[0]["family"] = json!("career.kb_match");
    let w = world(
        "family-floor",
        Case {
            floor: Some(floor),
            ..Case::default()
        },
    );
    refused_and_clean(
        &w,
        export(&w, "out", false, None),
        "outside the four career.jd slots",
    );
}

#[test]
fn a_source_that_is_not_exactly_vani_agreed_refuses() {
    for source in [
        "vani-agreed/sonnet-single",
        "vani-agreed/d1-single",
        "synthetic",
    ] {
        let mut rows = fixture("agreed-rows.jsonl");
        rows[2]["source"] = json!(source);
        rows[2]["source_id"] = json!(source);
        let w = world(
            "source",
            Case {
                agreed: Some(rows),
                ..Case::default()
            },
        );
        refused_and_clean(
            &w,
            export(&w, "out", false, None),
            "source is not exactly vani-agreed",
        );
    }
}

#[test]
fn a_secret_like_string_or_residual_pii_in_a_title_or_location_refuses() {
    let cases = [
        (
            "title",
            "Engineer sk-ant-aaaaaaaaaaaaaaaaaaaa",
            "credential-shaped",
        ),
        (
            "location",
            "ghp_abcdefghijklmnopqrstuv",
            "credential-shaped",
        ),
        ("title", "Engineer jane@example.org", "email"),
        ("location", "Testville +1 (415) 555-0100", "phone"),
    ];
    for (field, value, needle) in cases {
        let mut rows = fixture("agreed-rows.jsonl");
        rows[5][field] = json!(value);
        let w = world(
            &format!("secret-{field}"),
            Case {
                agreed: Some(rows),
                ..Case::default()
            },
        );
        let e = export(&w, "out", false, None).unwrap_err();
        assert!(e.contains(needle), "{field}: {e}");
        assert!(e.contains("row 5"), "names the ordinal: {e}");
        assert!(
            !e.contains(value) && !e.contains("aaaaaaaa"),
            "the error names no text: {e}"
        );
        assert!(!w.root.join("out").exists() && !w.root.join("out.mac-index.jsonl").exists());
    }
}

#[test]
fn a_secret_in_a_floor_context_refuses_too() {
    let mut floor = fixture("floor-rows.jsonl");
    let ctx = floor[1]["context"]
        .as_str()
        .unwrap()
        .replace("Fixture Role", "AKIAABCDEFGHIJKLMNOP Role");
    floor[1]["context"] = json!(ctx);
    let w = world(
        "secret-floor",
        Case {
            floor: Some(floor),
            ..Case::default()
        },
    );
    let e = export(&w, "out", false, None).unwrap_err();
    assert!(
        e.contains("credential-shaped") && e.contains("row 9"),
        "{e}"
    );
}

#[test]
fn a_label_outside_the_options_or_a_floor_class_mismatch_refuses() {
    let mut rows = fixture("agreed-rows.jsonl");
    rows[1]["label"] = json!("not_an_option");
    let w = world(
        "label",
        Case {
            agreed: Some(rows),
            ..Case::default()
        },
    );
    refused_and_clean(
        &w,
        export(&w, "out", false, None),
        "a label outside the slot's options",
    );
    let mut floor = fixture("floor-rows.jsonl");
    floor[0]["class"] = json!("not_a_class");
    let w = world(
        "class",
        Case {
            floor: Some(floor),
            ..Case::default()
        },
    );
    refused_and_clean(
        &w,
        export(&w, "out", false, None),
        "class and class_index disagree",
    );
}

#[test]
fn a_path_named_summary_txt_is_never_read() {
    let w = world(
        "summary",
        Case {
            floor_name: Some("summary.txt"),
            ..Case::default()
        },
    );
    let e = export(&w, "out", true, None).unwrap_err();
    assert!(
        e.contains("summary.txt") && e.contains("target summary"),
        "{e}"
    );
}

#[test]
fn the_door_is_called_before_anything_is_written() {
    let w = world("door", Case::default());
    let other = "ff".repeat(32);
    let e = export(&w, "out", false, Some(&other)).unwrap_err();
    assert!(
        e.contains("cloud-train-rows door") && e.contains("pool pin"),
        "{e}"
    );
    assert!(!w.root.join("out").exists() && !w.root.join("out.mac-index.jsonl").exists());
}

#[test]
fn an_existing_output_or_index_is_not_overwritten() {
    let w = world("exists", Case::default());
    export(&w, "out", false, None).unwrap();
    let e = export(&w, "out", false, None).unwrap_err();
    assert!(e.contains("exists"), "{e}");
}

#[test]
fn the_compiled_pool_pin_and_exception_are_the_registrations() {
    let reg = read_json(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../campaign/job-model-j5-lora-quick-preregistered.json"),
    );
    assert_eq!(reg["exception"], qd_preflight::pool_policy::J5_EXCEPTION_ID);
    assert_eq!(
        reg["rows"]["train_real"]["rows_sha256"],
        qd_preflight::pool_policy::J5_AGREED_ROWS_SHA256
    );
    assert_eq!(
        reg["export"]["format"],
        qd_preflight::pool_policy::J5_EXPORT_FORMAT
    );
}

#[test]
fn the_cli_refuses_synthetic_only_with_pool_files_and_a_full_export_without_them() {
    let bin = env!("CARGO_BIN_EXE_qd-heads");
    let w = world("cli", Case::default());
    let base = |extra: &[&str]| {
        Command::new(bin)
            .args(["j5-export", "--registration"])
            .arg(&w.registration)
            .arg("--tokenizer")
            .arg(&w.tokenizer)
            .arg("--floor-rows")
            .arg(&w.floor)
            .arg("--out")
            .arg(w.root.join("cli-out"))
            .args(extra)
            .output()
            .unwrap()
    };
    let both = base(&[
        "--synthetic-only",
        "--pool-report",
        w.report.to_str().unwrap(),
    ]);
    assert_eq!(both.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&both.stderr).contains("--synthetic-only never opens a pool file")
    );
    let neither = base(&[]);
    assert_eq!(neither.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&neither.stderr).contains("a full export needs"));
    assert!(!w.root.join("cli-out").exists());
}

#[test]
fn quick2_synthetic_export_supports_v2_five_slot_domain_fit_while_v1_stays_default() {
    let w = world("v2-5slot-domain-fit", Case::default());
    let mut floor = fixture("floor-rows.jsonl");
    let mut domain_row = floor[0].clone();
    domain_row["family"] = json!("career.jd_domain_fit");
    domain_row["slot"] = json!("domain_fit");
    domain_row["class_index"] = json!(0);
    domain_row["class"] = json!("strong_fit");
    floor.push(domain_row);
    let floor_body = jsonl(&floor);
    std::fs::write(&w.floor, &floor_body).unwrap();
    let floor_sha = sha256_hex(floor_body.as_bytes());

    let mut reg = read_json(&w.registration);
    reg["exception"] = json!(qd_preflight::pool_policy::QUICK2_EXCEPTION_ID);
    reg["rows"]["train_synthetic"]["rows_sha256"] = json!(floor_sha);

    // Default v1-4slot refuses career.jd_domain_fit.
    std::fs::write(&w.registration, reg.to_string()).unwrap();
    let err = j5_export::run(&Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        floor_rows: &w.floor,
        rows: Rows::SyntheticOnly,
        out: &w.root.join("out-v1"),
        code_commit: "deadbeef",
        door_pool_pin: "",
        door_stopped: &[],
    })
    .unwrap_err();
    assert!(err.contains("no fixture spec"), "{err}");

    // Mismatched slot_contract and fixture_version fails closed.
    reg["slot_contract"] = json!("v2-5slot");
    reg["fixture_version"] = json!(2);
    std::fs::write(&w.registration, reg.to_string()).unwrap();
    let err = j5_export::run(&Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        floor_rows: &w.floor,
        rows: Rows::SyntheticOnly,
        out: &w.root.join("out-mismatch"),
        code_commit: "deadbeef",
        door_pool_pin: "",
        door_stopped: &[],
    })
    .unwrap_err();
    assert!(err.contains("fixture_version"), "{err}");

    // Valid v2-5slot synthetic export succeeds and records contract metadata.
    reg["fixture_version"] = json!(3);
    std::fs::write(&w.registration, reg.to_string()).unwrap();
    let out = w.root.join("out-v2");
    let summary = j5_export::run(&Inputs {
        registration: &w.registration,
        tokenizer: &w.tokenizer,
        floor_rows: &w.floor,
        rows: Rows::SyntheticOnly,
        out: &out,
        code_commit: "deadbeef",
        door_pool_pin: "",
        door_stopped: &[],
    })
    .unwrap();
    assert_eq!(summary.synthetic, floor.len() as u64);
    let manifest = read_json(&out.join("manifest.json"));
    assert_eq!(manifest["slot_contract"], json!("v2-5slot"));
    assert_eq!(manifest["fixture_version"], json!(3));
    assert_eq!(
        manifest["counts"]["by_slot"]["career.jd_domain_fit"],
        json!(1)
    );
}
