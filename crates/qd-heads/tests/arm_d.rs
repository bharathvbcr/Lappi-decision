//! Arm d (`amendment_2026_11_14_j4_arm_d_context`, Fable's ruling of 2026-11-15): the letter ids,
//! the tied rows, the prompt build and its counts, the context branch, and the whole val -> freeze
//! -> test path on a synthetic world with an injected forward. No Qwen file is read.
#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_export::safetensors::{Dtype, PlannedTensor, Writer};
use qd_heads::arm_d::{self, Inputs, Model, Snapshot, Split};
use qd_heads::zero_shot::{
    self, BRIDGE_KIND, Branch, FROZEN_KIND, PromptRefusal, TEST_KIND, VAL_KIND,
};
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career;
use serde_json::{Value, json};

const EXE: &str = "abababababababababababababababababababababababababababababababab";
const PREFIX: &str = "model.language_model.";
const HIDDEN: usize = 4;
const JD_HASH: &str = "b0c029e66b55436fe080c47e0e6e2c1aa4757782cc3c3ca9347be92c499c1bea";

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("qd-heads-armd-{}-{name}", std::process::id()));
    if d.exists() {
        make_writable(&d);
        std::fs::remove_dir_all(&d).unwrap();
    }
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn make_writable(d: &Path) {
    for e in std::fs::read_dir(d).unwrap() {
        let p = e.unwrap().path();
        let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755));
        if p.is_dir() {
            make_writable(&p);
        }
    }
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn sha(path: &Path) -> String {
    sha256_hex(&std::fs::read(path).unwrap())
}

/// A WordLevel tokenizer: every letter A..P and Z one token, any other word [UNK], plus the given
/// added tokens.
fn tokenizer_json(added: &[(&str, u32)]) -> String {
    let mut vocab = serde_json::Map::new();
    vocab.insert("[UNK]".into(), json!(0));
    for (i, b) in b"ABCDEFGHIJKLMNOPZ".iter().enumerate() {
        vocab.insert((*b as char).to_string(), json!(i + 1));
    }
    let added: Vec<Value> = added
        .iter()
        .map(|(c, id)| {
            json!({"id": id, "content": c, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": false})
        })
        .collect();
    json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
           "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
           "decoder": null,
           "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}})
    .to_string()
}

fn tok(added: &[(&str, u32)]) -> tokenizers::Tokenizer {
    tokenizers::Tokenizer::from_bytes(tokenizer_json(added).as_bytes()).unwrap()
}

fn bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

/// A safetensors file with `{PREFIX}embed_tokens.weight` of shape [vocab, HIDDEN]: row r is
/// [r, -r, r/2, 1] in bf16 (all exact).
fn weights(path: &Path, vocab: usize, extra: Option<&str>) {
    let mut plan = vec![PlannedTensor {
        name: format!("{PREFIX}embed_tokens.weight"),
        dtype: Dtype::Bf16,
        shape: vec![vocab, HIDDEN],
    }];
    if let Some(name) = extra {
        plan.push(PlannedTensor {
            name: name.into(),
            dtype: Dtype::Bf16,
            shape: vec![1, HIDDEN],
        });
    }
    let mut w = Writer::create(path, plan).unwrap();
    for t in w.order() {
        w.begin(&t.name).unwrap();
        let rows = t.shape[0];
        let mut bytes = Vec::new();
        for r in 0..rows {
            let rf = r as f32;
            for x in [rf, -rf, rf / 2.0, 1.0] {
                bytes.extend_from_slice(&bf16(x).to_le_bytes());
            }
        }
        w.write(&bytes).unwrap();
        w.end().unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn letters_are_one_token_each_and_distinct_or_refused() {
    let t = tok(&[]);
    let ids = zero_shot::letter_ids(&t).unwrap();
    assert_eq!(ids.len(), 17);
    assert_eq!(ids[0], 1);
    assert_eq!(ids[16], 17);
    // Two letters on one id refuse.
    let mut j: Value = serde_json::from_str(&tokenizer_json(&[])).unwrap();
    j["model"]["vocab"]["B"] = json!(1);
    let t2 = tokenizers::Tokenizer::from_bytes(j.to_string().as_bytes()).unwrap();
    let e = zero_shot::letter_ids(&t2).unwrap_err();
    assert!(e.contains("shares its id"), "{e}");
}

#[test]
fn untied_configs_refuse_and_tied_ones_pass() {
    assert!(
        zero_shot::check_tied(&json!({"tie_word_embeddings": true,
        "text_config": {"tie_word_embeddings": true}}))
        .unwrap()
    );
    assert!(!zero_shot::check_tied(&json!({"hidden_size": 4})).unwrap());
    assert!(
        zero_shot::check_tied(&json!({"tie_word_embeddings": true,
        "text_config": {"tie_word_embeddings": false}}))
        .is_err()
    );
}

#[test]
fn letter_rows_are_exact_and_refuse_bad_files() {
    let d = scratch("rows");
    let p = d.join("w.safetensors");
    weights(&p, 20, None);
    let rows = zero_shot::letter_rows(&p, PREFIX, &[3, 17], HIDDEN).unwrap();
    assert_eq!(
        rows,
        vec![vec![3.0, -3.0, 1.5, 1.0], vec![17.0, -17.0, 8.5, 1.0]]
    );
    assert!(
        zero_shot::letter_rows(&p, PREFIX, &[20], HIDDEN)
            .unwrap_err()
            .contains("outside")
    );
    assert!(
        zero_shot::letter_rows(&p, PREFIX, &[1], 8)
            .unwrap_err()
            .contains("wide")
    );
    assert!(
        zero_shot::letter_rows(&p, "other.", &[1], HIDDEN)
            .unwrap_err()
            .contains("no other.")
    );
    let q = d.join("untied.safetensors");
    weights(&q, 20, Some("lm_head.weight"));
    assert!(
        zero_shot::letter_rows(&q, PREFIX, &[1], HIDDEN)
            .unwrap_err()
            .contains("not tied")
    );
    assert_eq!(
        zero_shot::dot_logits(&[1.0, 2.0, 0.0, 0.5], &rows),
        vec![-3.0 + 0.5, -17.0 + 0.5]
    );
}

fn role_fit() -> synth_career::Spec {
    synth_career::fixture()
        .unwrap()
        .into_iter()
        .find(|s| s.slot == "role_fit")
        .unwrap()
}

#[test]
fn prompts_count_cuts_and_added_tokens_and_refuse_a_frame_hit() {
    let t = tok(&[("<think>", 40)]);
    let added = zero_shot::added_ids(&t);
    let spec = role_fit();
    let p = zero_shot::build_prompt(
        &t,
        &added,
        &spec,
        "Engineer",
        "Remote",
        "Build A things",
        "",
    )
    .unwrap();
    assert!(!p.byte_cut && !p.frame_cut && !p.context_added_token);
    assert_eq!(p.ids.len(), p.frame_tokens + p.context_tokens_full);
    // The prompt ends at the answer marker: its last token is the marker's closing "|>" piece.
    let q = zero_shot::build_prompt(&t, &added, &spec, "E", "R", "a <think> b", "").unwrap();
    assert!(q.context_added_token);
    // A long description: cut by bytes at 24,576, then the context's ids cut to the frame budget.
    let long = "w ".repeat(20_000);
    let r = zero_shot::build_prompt(&t, &added, &spec, "E", "R", &long, "").unwrap();
    assert!(r.byte_cut && r.frame_cut);
    assert_eq!(r.ids.len(), zero_shot::MAX_TOKENS);
    // An added token matching a marker hits the frame and refuses, naming no text.
    let t2 = tok(&[("<|qd_answer|>", 41)]);
    let e = zero_shot::build_prompt(&t2, &zero_shot::added_ids(&t2), &spec, "E", "R", "x", "")
        .unwrap_err();
    assert_eq!(e, PromptRefusal::FrameAddedToken);
    // The summary header changes the prompt.
    let s = zero_shot::build_prompt(
        &t,
        &added,
        &spec,
        "Engineer",
        "Remote",
        "Build A things",
        "ML infra",
    )
    .unwrap();
    assert!(s.ids.len() > p.ids.len());
}

#[test]
fn the_context_branch_is_held_to_its_files() {
    let d = scratch("branch");
    assert_eq!(
        zero_shot::read_branch(&d, "bare_unverified", JD_HASH).unwrap(),
        Branch::BareUnverified
    );
    assert!(zero_shot::read_branch(&d, "vani_header_verified", JD_HASH).is_err());
    assert!(zero_shot::read_branch(&d, "bare", JD_HASH).is_err());
    let s = d.join(zero_shot::SUMMARY_FILE);
    write(&s, b"ML infra roles");
    // Partial state refuses both ways.
    assert!(zero_shot::read_branch(&d, "bare_unverified", JD_HASH).is_err());
    assert!(zero_shot::read_branch(&d, "vani_header_verified", JD_HASH).is_err());
    write(
        &d.join(zero_shot::SUMMARY_SIDECAR),
        format!("{}\n", sha(&s)).as_bytes(),
    );
    write(
        &d.join(zero_shot::MATCH_FILE),
        json!({"prompt_hash": JD_HASH, "prompt_hash_match": true, "vani_commit": "abc123"})
            .to_string()
            .as_bytes(),
    );
    // Mode must be 0400.
    let e = zero_shot::read_branch(&d, "vani_header_verified", JD_HASH).unwrap_err();
    assert!(e.contains("not 400"), "{e}");
    std::fs::set_permissions(&s, std::fs::Permissions::from_mode(0o400)).unwrap();
    let b = zero_shot::read_branch(&d, "vani_header_verified", JD_HASH).unwrap();
    assert_eq!(b.label(), "vani_header_verified");
    assert_eq!(b.summary(), "ML infra roles");
    // A different registered hash refuses, and no error carries the summary.
    let e = zero_shot::read_branch(&d, "vani_header_verified", &"0".repeat(64)).unwrap_err();
    assert!(!e.contains("ML infra"), "{e}");
}

struct World {
    root: PathBuf,
    build: PathBuf,
    ledger: PathBuf,
    prereg: PathBuf,
    snap: Snapshot,
}

fn reader(slots: Value) -> Value {
    json!([{"model": "s", "tier": "sonnet", "source": "teacher_store", "batch": "b",
            "seed": 1, "uniform_batch": true, "slots": slots, "lines": 1}])
}

fn line(i: usize, uniform: bool) -> String {
    let specs = synth_career::fixture().unwrap();
    let slots: serde_json::Map<String, Value> = specs
        .iter()
        .map(|s| (s.slot.clone(), json!(s.options[i % s.options.len()])))
        .collect();
    let desc = if i == 0 {
        "has a <think> tag".to_owned()
    } else {
        format!("posting {i} A B")
    };
    format!(
        "{}\n",
        json!({"posting_key": format!("k{i}"), "task": "career.jd_triage", "split": "val",
               "title": format!("Title {i}"), "location": "Remote", "description": desc,
               "readers": reader(Value::Object(slots)), "uniform_sample": uniform,
               "stratum": "s"})
    )
}

fn world(name: &str) -> World {
    let root = scratch(name);
    let build = root.join("build");
    // Not a LEGACY_UNCHAINED_LEDGERS name: the code under test appends here, and the writers refuse
    // every name in that closed table. The pinned J2 file keeps its name; src reads it by that name.
    let ledger = root.join("ledger").join("job-model-j4-fixture.jsonl");
    let prereg = root.join("campaign").join("job-model-preregistered.json");
    write(
        &prereg,
        json!({"bindings": {"jd_prompt_hash": JD_HASH},
               "amendment_2026_11_14_j4_arm_d_context": {"dated_utc": "2026-11-14"}})
        .to_string()
        .as_bytes(),
    );
    let val: String = (0..24).map(|i| line(i, i != 5)).collect();
    write(&build.join("pairs").join("val.jsonl"), val.as_bytes());
    let val_sha = sha(&build.join("pairs").join("val.jsonl"));
    write(
        &build.join("pairs").join("report.json"),
        json!({"format": "qd-job-pairs.v2", "files": {"val.jsonl": {"sha256": val_sha}}})
            .to_string()
            .as_bytes(),
    );
    let held = build.join("heldout").join("pairs");
    let test: String = (0..10).map(|i| line(i, true)).collect();
    write(&held.join("test_time.jsonl"), test.as_bytes());
    write(&held.join("test_employer.jsonl"), test.as_bytes());
    write(&held.join("heldout_owner.jsonl"), b"never read\n");
    write(&held.join("report.json"), b"{\"format\": \"held\"}\n");

    let sdir = root.join("snapshot");
    write(
        &sdir.join("config.json"),
        br#"{"tie_word_embeddings": true}"#,
    );
    write(
        &sdir.join("tokenizer.json"),
        tokenizer_json(&[("<think>", 40)]).as_bytes(),
    );
    weights(
        &sdir.join("model.safetensors-00001-of-00001.safetensors"),
        50,
        None,
    );
    let snap = Snapshot::in_dir(&sdir);

    let rows = [
        json!({"kind": "job-model-j4-ready-supplement-2b", "verdict": {"verdict": "pass"},
               "ours": {"supplement_draw": {"at_4096_selected": 0}}}),
        json!({"kind": "job-model-j4-cap-parity-2b", "cap_parity": "pass",
               "ready_rs_fields": {"compared": 32}}),
        json!({"kind": "job-model-j4-features-2b", "split": "val",
               "identity": {"weights_sha256": sha(&snap.weights), "config_sha256": sha(&snap.config),
                            "tokenizer_sha256": sha(&snap.tokenizer), "tower_prefix": PREFIX},
               "build": {"binary_sha256": "b2"}}),
        json!({"kind": BRIDGE_KIND, "verdict": "equal", "binary_sha256": EXE}),
    ];
    let body: String = rows.iter().map(|r| format!("{r}\n")).collect();
    write(&ledger, body.as_bytes());
    let j2 = json!({"kind": "job-model-j2-pairs",
        "report_sha256": sha(&build.join("pairs").join("report.json")),
        "held_report_sha256": sha(&held.join("report.json")),
        "files_heldout": {"test_time.jsonl": {"sha256": sha(&held.join("test_time.jsonl"))},
                          "test_employer.jsonl": {"sha256": sha(&held.join("test_employer.jsonl"))}}});
    write(
        &ledger.with_file_name("job-model-j2-2026-11-11.jsonl"),
        format!("{j2}\n").as_bytes(),
    );
    World {
        root,
        build,
        ledger,
        prereg,
        snap,
    }
}

/// A forward that depends on the ids only: [len, sum mod 7, first, last].
fn fake_forward(rows: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize, String), String> {
    let v = rows
        .iter()
        .map(|r| {
            let s: u32 = r.iter().sum();
            vec![
                r.len() as f32 / 100.0,
                (s % 7) as f32,
                r[0] as f32 / 10.0,
                *r.last().unwrap() as f32 / 10.0,
            ]
        })
        .collect();
    Ok((v, HIDDEN, PREFIX.to_owned()))
}

fn run(w: &World, split: Split, exe: &str) -> Result<Vec<Value>, String> {
    let weights = w.snap.weights.clone();
    let rows = move |p: &str, ids: &[u32], h: usize| zero_shot::letter_rows(&weights, p, ids, h);
    arm_d::run(
        &Inputs {
            build_root: &w.build,
            ledger: &w.ledger,
            prereg: &w.prereg,
            snapshot: &w.snap,
            split,
            context_branch: "bare_unverified",
        },
        &Model {
            forward: &fake_forward,
            rows: &rows,
        },
        exe,
        "c0ffee",
    )
}

/// Append a manifest row listing the ledger's arm d frozen row by its line sha256.
fn add_manifest(ledger: &Path) {
    let text = std::fs::read_to_string(ledger).unwrap();
    let line = text
        .lines()
        .find(|l| serde_json::from_str::<Value>(l).unwrap()["kind"] == FROZEN_KIND)
        .unwrap();
    let m = json!({"kind": qd_heads::heldout::MANIFEST_KIND,
        "frozen": [{"kind": FROZEN_KIND, "arm": "d", "line_sha256": sha256_hex(line.as_bytes())}]});
    std::fs::write(ledger, format!("{text}{m}\n")).unwrap();
}

fn set_bridge_rows(w: &World, rows: &[Value]) {
    let text = std::fs::read_to_string(&w.ledger).unwrap();
    let mut out: String = text
        .lines()
        .filter(|l| serde_json::from_str::<Value>(l).unwrap()["kind"] != BRIDGE_KIND)
        .map(|l| format!("{l}\n"))
        .collect();
    for r in rows {
        out.push_str(&format!("{r}\n"));
    }
    std::fs::write(&w.ledger, out).unwrap();
}

#[test]
fn the_step3_heldout_bridge_row_admits_arm_d_and_one_equal_row_is_required() {
    let held = qd_heads::heldout::bridge_kind("2b");
    // The step-3 build's held-out bridge row alone admits it.
    let w = world("heldout-bridge");
    set_bridge_rows(
        &w,
        &[json!({"kind": held, "verdict": "equal", "binary_sha256": EXE})],
    );
    assert_eq!(run(&w, Split::Val, EXE).unwrap().len(), 4);
    // Another binary's row, an unequal row, or two equal rows refuse.
    for rows in [
        vec![json!({"kind": held, "verdict": "equal", "binary_sha256": "cd".repeat(32)})],
        vec![json!({"kind": held, "verdict": "unequal", "binary_sha256": EXE})],
        vec![
            json!({"kind": held, "verdict": "equal", "binary_sha256": EXE}),
            json!({"kind": BRIDGE_KIND, "verdict": "equal", "binary_sha256": EXE}),
        ],
    ] {
        let v = world("heldout-bridge-refused");
        set_bridge_rows(&v, &rows);
        assert!(run(&v, Split::Val, EXE).unwrap_err().contains("bridge"));
    }
}

fn ledger_kinds(w: &World) -> Vec<String> {
    std::fs::read_to_string(&w.ledger)
        .unwrap()
        .lines()
        .map(|l| {
            serde_json::from_str::<Value>(l).unwrap()["kind"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect()
}

#[test]
fn val_then_freeze_then_test_once_with_every_refusal() {
    let w = world("e2e");
    // Test before the frozen row refuses.
    assert!(run(&w, Split::Test, EXE).unwrap_err().contains("frozen"));
    // Another binary than the bridge's refuses.
    assert!(
        run(&w, Split::Val, &"cd".repeat(32))
            .unwrap_err()
            .contains("bridge")
    );

    let val = run(&w, Split::Val, EXE).unwrap();
    assert_eq!(val.len(), 4);
    let out = w.build.join("arm-d").join("2b").join("val");
    for f in ["logits.json", "report.json"] {
        let m = std::fs::metadata(out.join(f)).unwrap().permissions().mode() & 0o777;
        assert_eq!(m, 0o444, "{f}");
    }
    let logits: Value =
        serde_json::from_slice(&std::fs::read(out.join("logits.json")).unwrap()).unwrap();
    let text = logits.to_string();
    assert!(!text.contains("Title") && !text.contains("posting") && !text.contains("strong_fit"));
    for r in &val {
        assert_eq!(r["kind"], VAL_KIND);
        assert_eq!(r["context_branch"], "bare_unverified");
        // 23 uniform-sample lines, every slot has a reading on each.
        assert_eq!(r["rows"], 23);
        assert_eq!(r["caveats"]["cuts"]["context_added_token"], 1);
        assert!(r["val_macro_f1"].is_f64());
        assert!(r["temperature"]["t"].is_f64());
        assert_eq!(r["logits_sha256"], sha(&out.join("logits.json")));
        let k = synth_career::fixture()
            .unwrap()
            .into_iter()
            .find(|s| s.slot == r["slot"].as_str().unwrap())
            .unwrap()
            .options
            .len();
        assert_eq!(r["letter_ids"].as_array().unwrap().len(), k);
        assert_eq!(
            r["caveats"].get("role_fit_comparison").is_some(),
            r["slot"] == "role_fit"
        );
    }
    // Val runs once.
    assert!(run(&w, Split::Val, EXE).is_err());

    // Freeze needs this binary's rows; then test runs once.
    assert!(arm_d::freeze(&w.ledger, &w.build, &"cd".repeat(32)).is_err());
    let frozen = arm_d::freeze(&w.ledger, &w.build, EXE).unwrap();
    assert_eq!(frozen["kind"], FROZEN_KIND);
    assert!(arm_d::freeze(&w.ledger, &w.build, EXE).is_err());
    assert!(run(&w, Split::Test, &"cd".repeat(32)).is_err());
    // Test is a held-out command: refused until a manifest lists the frozen row.
    assert!(run(&w, Split::Test, EXE).unwrap_err().contains("manifest"));
    add_manifest(&w.ledger);
    let test = run(&w, Split::Test, EXE).unwrap();
    assert_eq!(test.len(), 4);
    for r in &test {
        assert_eq!(r["kind"], TEST_KIND);
        // Ten uniform lines in each of the two test files; heldout_owner is never read.
        assert_eq!(r["rows"], 20);
        assert!(r.get("val_macro_f1").is_none());
    }
    assert!(run(&w, Split::Test, EXE).is_err());
    let kinds = ledger_kinds(&w);
    assert_eq!(kinds.iter().filter(|k| *k == TEST_KIND).count(), 4);
    let _ = &w.root;
}

#[test]
fn a_tampered_test_file_or_snapshot_refuses() {
    let w = world("tamper");
    write(&w.snap.config, br#"{"tie_word_embeddings": false}"#);
    assert!(
        run(&w, Split::Val, EXE)
            .unwrap_err()
            .contains("config_sha256")
    );
    let v = world("tamper-test");
    run(&v, Split::Val, EXE).unwrap();
    arm_d::freeze(&v.ledger, &v.build, EXE).unwrap();
    add_manifest(&v.ledger);
    let t = v
        .build
        .join("heldout")
        .join("pairs")
        .join("test_time.jsonl");
    write(&t, line(3, true).as_bytes());
    assert!(
        run(&v, Split::Test, EXE)
            .unwrap_err()
            .contains("not its pin")
    );
}

#[test]
fn the_bridge_row_is_equal_only_on_vec_f32() {
    let d = scratch("bridge");
    let mut ours = BTreeMap::new();
    let mut theirs = BTreeMap::new();
    for name in ["cap-parity", "val"] {
        let a = d.join("ours").join(name);
        let b = d.join("b2").join(name);
        write(&a.join("vec.f32"), b"same");
        write(&b.join("vec.f32"), b"same");
        write(&a.join("layout.json"), b"{\"run\": 1}");
        write(&b.join("layout.json"), b"{\"run\": 2}");
        ours.insert(name.to_owned(), a);
        theirs.insert(name.to_owned(), b);
    }
    let r = arm_d::bridge_row(&ours, &theirs, EXE, "b2").unwrap();
    assert_eq!(r["verdict"], "equal");
    assert_eq!(r["files"]["val"]["layout.json"]["equal"], false);
    write(&d.join("ours").join("val").join("vec.f32"), b"diff");
    assert_eq!(
        arm_d::bridge_row(&ours, &theirs, EXE, "b2").unwrap()["verdict"],
        "unequal"
    );
    ours.remove("val");
    assert!(arm_d::bridge_row(&ours, &theirs, EXE, "b2").is_err());
}
