//! The train chain end to end, from r1-export's OWN output (lead request, INT1 2026-12-05):
//! `qd-heads r1-export` -> `qd-window-rows --path train` -> `qd-prep shards-manifest` ->
//! `qd-prep shards` -> `ShardReader::open`, with the Mac target admitted and every other refused.
//! Before this test lane S's shards-manifest was only fed hand-made rows-export manifests, and lane
//! DC changed r1-export afterwards (format qd-r1-text-rows.v2, pool-line ids, the Mac index).
//!
//! Synthetic fixtures only: the invented j5 pool and floor rows under `tests/fixtures/j5/` (the
//! pool rows stand in for real `vani-agreed` rows so the v2 id path is exercised), qd-metal's
//! window fixture tokenizer (extended in the test with the fixture contexts' words) and
//! registration, and qd-prep's window-shards oracle corpus rev. No real pool, row or label is read.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use qd_heads::j5_export::{self, PoolPaths};
use qd_heads::r1_export::{self, Inputs};
use qd_metal::window::{RowsInputs, run_rows};
use qd_preflight::pool_policy::{
    J5_EXCEPTION_ID, RunTarget, Visibility, parse_visibility, scan_manifest,
};
use qd_prep::sha256::sha256_hex;
use qd_prep::window_manifest;
use qd_prep::window_shards::{self, ANSWER_ROWS, ContentBinding};
use qd_runtime::window::WindowPath;
use qd_train::held_out::DataConfig;
use qd_train::shards::{ShardOpen, ShardReader};
use serde_json::{Value, json};

const BASE_PIN: &str = "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

fn here() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn fixture(name: &str) -> Vec<Value> {
    std::fs::read_to_string(here().join("tests/fixtures/j5").join(name))
        .expect("fixture")
        .lines()
        .map(|l| serde_json::from_str(l).expect("line"))
        .collect()
}

fn jsonl(rows: &[Value]) -> String {
    rows.iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

fn window_fixtures() -> PathBuf {
    here().join("../qd-metal/tests/fixtures/window")
}

/// The words of `text` as the `Whitespace` pre-tokenizer splits it: runs of word characters, and
/// each other non-space character on its own.
fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut run = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            run.push(ch);
            continue;
        }
        if !run.is_empty() {
            out.push(std::mem::take(&mut run));
        }
        if !ch.is_whitespace() {
            out.push(ch.to_string());
        }
    }
    if !run.is_empty() {
        out.push(run);
    }
    out
}

/// qd-metal's window fixture tokenizer (WordLevel) with every word of the j5 fixture contexts it
/// lacks appended. Unextended, it reads "Role 4" and "Role 5" as the same [UNK], so two floor rows
/// with different gold become one token sequence and the shard writer rightly refuses the set.
/// Returns the tokenizer's path, the 17 answer ids (the letters A..P and Z) and the vocab size.
fn chain_tokenizer(root: &Path, contexts: &[String]) -> (PathBuf, [u32; ANSWER_ROWS], u64) {
    let mut t = doc(&window_fixtures().join("tokenizer.json"));
    let vocab = t["model"]["vocab"]
        .as_object_mut()
        .expect("WordLevel vocab");
    let mut next = vocab.values().filter_map(Value::as_u64).max().expect("ids") + 1;
    for c in contexts {
        for w in words(c) {
            if !vocab.contains_key(&w) {
                vocab.insert(w, json!(next));
                next += 1;
            }
        }
    }
    let answer_ids: [u32; ANSWER_ROWS] = "ABCDEFGHIJKLMNOPZ"
        .chars()
        .map(|c| {
            let id = vocab[&c.to_string()]
                .as_u64()
                .expect("a letter is one token");
            u32::try_from(id).expect("u32")
        })
        .collect::<Vec<_>>()
        .try_into()
        .expect("17");
    let path = root.join("tokenizer.json");
    std::fs::write(&path, t.to_string()).expect("tokenizer");
    (path, answer_ids, next)
}

fn oracle() -> Value {
    let p = here().join("../qd-prep/tests/fixtures/window-shards/oracle.json");
    serde_json::from_str(&std::fs::read_to_string(p).expect("oracle")).expect("oracle parses")
}

fn doc(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).expect("json file")).expect("json")
}

/// The j5 families with the slot names their wire requests carry.
const FAMILIES: [(&str, &str); 4] = [
    ("career.jd_role_fit", "role_fit"),
    ("career.jd_seniority", "seniority"),
    ("career.jd_sponsorship", "sponsorship"),
    ("career.jd_work_mode", "work_mode"),
];

struct Chain {
    root: PathBuf,
    export: PathBuf,
    prepass: PathBuf,
    manifest: PathBuf,
    shards: PathBuf,
}

/// Run every stage; each stage's own error is the test's failure message.
fn chain(tag: &str) -> Chain {
    let root = std::env::temp_dir().join(format!("qd-r1-chain-{}-{tag}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).expect("clear");
    }
    let agreed_dir = root.join("pool-v2/agreed");
    std::fs::create_dir_all(&agreed_dir).expect("dirs");
    let agreed_body = jsonl(&fixture("agreed-rows.jsonl"));
    let agreed = agreed_dir.join("rows.jsonl");
    std::fs::write(&agreed, &agreed_body).expect("agreed");
    let agreed_sha = sha256_hex(agreed_body.as_bytes());
    let report_body = json!({
        "format": "qd-job-pool.v2",
        "pools": {"agreed": {"source": "vani-agreed", "files": {"rows.jsonl": {
            "sha256": agreed_sha, "rows": agreed_body.lines().count()}}}},
    })
    .to_string();
    let report = root.join("pool-v2/report.json");
    std::fs::write(&report, &report_body).expect("report");
    std::fs::create_dir_all(root.join("floor")).expect("floor dir");
    let floor_rows: Vec<Value> = fixture("floor-rows.jsonl")
        .into_iter()
        .map(|mut r| {
            let sha = sha256_hex(r["context"].as_str().expect("context").as_bytes());
            r["context_sha256"] = json!(sha);
            r
        })
        .collect();
    let floor_body = jsonl(&floor_rows);
    let floor = root.join("floor/rows.jsonl");
    std::fs::write(&floor, &floor_body).expect("floor");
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
    std::fs::write(&registration, reg.to_string()).expect("registration");
    let exclusions = root.join("exclusions.jsonl");
    std::fs::write(&exclusions, b"").expect("exclusions");
    let contexts: Vec<String> = fixture("agreed-rows.jsonl")
        .iter()
        .chain(&floor_rows)
        .map(|r| r["context"].as_str().expect("context").to_owned())
        .collect();
    let (tokenizer, answer_ids, vocab_size) = chain_tokenizer(&root, &contexts);

    // Stage 1: r1-export, its own output.
    let export = root.join("export");
    r1_export::run(&Inputs {
        registration: &registration,
        tokenizer: &tokenizer,
        pool: PoolPaths {
            report: &report,
            agreed_rows: &agreed,
        },
        floor_rows: &floor,
        exclusions: &exclusions,
        out: &export,
        code_commit: COMMIT,
    })
    .expect("stage 1: r1-export writes the export");

    // Stage 2: qd-window-rows --path train over the export's rows.jsonl.
    let prepass = root.join("prepass");
    run_rows(&RowsInputs {
        registration: &window_fixtures().join("registration.json"),
        path: WindowPath::Train,
        tokenizer: &tokenizer,
        rows: &export.join("rows.jsonl"),
        out: &prepass,
    })
    .expect("stage 2: qd-window-rows fits the export's rows");

    // Stage 3: qd-prep shards-manifest, fed the export's own manifest.json.
    let manifest = root.join("train.json");
    window_manifest::produce(&window_manifest::Inputs {
        prepass: &prepass,
        rows_manifest: &export.join("manifest.json"),
        families: &FAMILIES,
        config: &DataConfig::default(),
        repo_root: &root,
        out: &manifest,
    })
    .expect("stage 3: shards-manifest accepts r1-export's own manifest");

    // Stage 4: qd-prep shards.
    let o = oracle();
    let shards = root.join("shards");
    window_shards::write(&window_shards::Inputs {
        prepass: &prepass,
        manifest: &manifest,
        config: &DataConfig::default(),
        repo_root: &root,
        allow_not_run_snapshot: false,
        answer_ids,
        vocab_size,
        families: &FAMILIES,
        content_binding: ContentBinding::PrepassRowLine,
        code_fingerprint: qd_train::shards::shard_code_fingerprint(
            &here().join("../../python/qd_data"),
            3,
        )
        .expect("python/qd_data fingerprints under rule 3"),
        code_fingerprint_version: 3,
        corpus_rev: o["corpus_rev"].as_str().expect("rev").to_owned(),
        exclusions_sha256: o["exclusions_sha256"].as_str().expect("x").to_owned(),
        created_at: "2026-12-05T00:00:00.000000+00:00".to_owned(),
        out: &shards,
    })
    .expect("stage 4: qd-prep shards writes the set");
    Chain {
        root,
        export,
        prepass,
        manifest,
        shards,
    }
}

fn open(c: &Chain, target: RunTarget) -> Result<ShardReader, String> {
    let o = oracle();
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        c.root.clone(),
        here().join("../../python/qd_data"),
        target,
    );
    opts.expect_rev = Some(o["corpus_rev"].as_str().expect("rev").to_owned());
    ShardReader::open(&c.shards, &c.manifest, &opts).map_err(|e| e.to_string())
}

/// What the export really writes, as shards-manifest's check_rows_manifest reads it: the v2
/// format, counts.by_slot keyed by family id, files[] naming exactly rows.jsonl, and the Mac
/// index outside the export directory.
#[test]
fn r1_exports_own_manifest_has_the_shape_shards_manifest_checks() {
    let c = chain("shape");
    let m = doc(&c.export.join("manifest.json"));
    assert_eq!(m["format"], window_manifest::ROWS_FORMAT_V2);
    assert_eq!(m["run_target"], window_manifest::ROWS_RUN_TARGET);
    assert_eq!(m["split"], "train");
    let names: Vec<&str> = m["files"]
        .as_array()
        .expect("files")
        .iter()
        .map(|f| f["name"].as_str().expect("name"))
        .collect();
    assert_eq!(names, ["rows.jsonl"]);
    let by_slot = m["counts"]["by_slot"].as_object().expect("by_slot");
    assert!(!by_slot.is_empty());
    for k in by_slot.keys() {
        assert!(
            FAMILIES.iter().any(|(f, _)| f == k),
            "by_slot key {k:?} is a family id"
        );
    }
    let real = m["counts"]["by_source"]["real"].as_u64().expect("real");
    assert!(real > 0, "at least one pool row is exported as real");
    let index = j5_export::index_path(&c.export).expect("index path");
    assert!(index.exists(), "the Mac index is written");
    assert!(
        !index.starts_with(&c.export),
        "the Mac index lives outside the export dir"
    );
    let entries: Vec<String> = std::fs::read_dir(&c.export)
        .expect("export dir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    let mut sorted = entries.clone();
    sorted.sort();
    assert_eq!(sorted, ["manifest.json", "rows.jsonl"]);
    let summary = doc(&c.prepass.join("summary.json"));
    assert_eq!(summary["rows"].as_u64(), m["counts"]["rows"].as_u64());
}

/// The produced manifest is private and pool_policy counts exactly the export's real rows as
/// vani-agreed; the shard set opens on the Mac and is refused off it.
#[test]
fn the_chain_from_r1_export_opens_on_the_mac_and_is_refused_off_it() {
    let c = chain("open");
    let export = doc(&c.export.join("manifest.json"));
    let real = export["counts"]["by_source"]["real"]
        .as_u64()
        .expect("real");
    let rows = export["counts"]["rows"].as_u64().expect("rows");
    let m = doc(&c.manifest);
    assert_eq!(m["n_rows"].as_u64(), Some(rows));
    assert_eq!(
        parse_visibility(m.get("adapter_visibility")).expect("visibility"),
        Visibility::Private
    );
    let found = scan_manifest(&m).expect("pool_policy reads the produced manifest");
    assert_eq!(found.vani_agreed.count, real, "exactly the real rows");
    for e in m["entries"].as_array().expect("entries") {
        let id = e["row_id"].as_str().expect("id");
        if id.starts_with("vani-agreed:") {
            assert_eq!(e["source_id"], "vani-agreed");
            assert_eq!(e["licence_id"], "vani-agreed");
        } else {
            assert!(id.starts_with("floor:"), "{id}");
        }
    }
    let reader = open(&c, RunTarget::Mac).expect("the reader opens the set for the Mac");
    assert_eq!(reader.len() as u64, rows);
    for t in [
        RunTarget::Cloud,
        RunTarget::CloudTrainRows {
            exception: J5_EXCEPTION_ID.into(),
        },
    ] {
        let rendered = t.render();
        let err = match open(&c, t) {
            Ok(_) => panic!("{rendered}: the reader must refuse the set off the Mac"),
            Err(e) => e,
        };
        assert!(err.contains(&rendered), "{err}");
    }
}
