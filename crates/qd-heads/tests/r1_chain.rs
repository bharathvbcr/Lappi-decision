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
//! The draft test reads registration 1's committed DRAFT (`campaign/lappi-d-r1-preregistered.draft.json`)
//! through every reader of a registration, with only its row pins pointed at those fixtures. The
//! synthetic-only tests drive `r1-export --synthetic-only` through the chain and, by hand, read a
//! built kit through the training door for a cloud target (lead ruling R10).
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use qd_heads::j5_export::{self, PoolPaths};
use qd_heads::r1_export::{self, Inputs, Rows};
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

/// The chain's synthetic inputs under `root`: the pool and its report, the floor, an empty
/// exclusion list, the fixture tokenizer extended with the contexts' words, and the registration's
/// row pins and exclusion-list pin over exactly those files (written by the caller, where its test
/// needs it).
struct Setup {
    report: PathBuf,
    agreed: PathBuf,
    floor: PathBuf,
    exclusions: PathBuf,
    reg: Value,
    tokenizer: PathBuf,
    answer_ids: [u32; ANSWER_ROWS],
    vocab_size: u64,
}

fn setup(root: &Path) -> Setup {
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
            "train_export": {"exclusions": {"sha256": sha256_hex(b"")}},
        },
    });
    let exclusions = root.join("exclusions.jsonl");
    std::fs::write(&exclusions, b"").expect("exclusions");
    let contexts: Vec<String> = fixture("agreed-rows.jsonl")
        .iter()
        .chain(&floor_rows)
        .map(|r| r["context"].as_str().expect("context").to_owned())
        .collect();
    let (tokenizer, answer_ids, vocab_size) = chain_tokenizer(root, &contexts);
    Setup {
        report,
        agreed,
        floor,
        exclusions,
        reg,
        tokenizer,
        answer_ids,
        vocab_size,
    }
}

/// A fresh scratch root for one test.
fn scratch_root(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("qd-r1-chain-{}-{tag}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root).expect("clear");
    }
    root
}

/// Run every stage; each stage's own error is the test's failure message.
fn chain(tag: &str) -> Chain {
    let root = scratch_root(tag);
    let s = setup(&root);
    let registration = root.join("registration.json");
    std::fs::write(&registration, s.reg.to_string()).expect("registration");

    // Stage 1: r1-export, its own output.
    let export = root.join("export");
    r1_export::run(&Inputs {
        registration: &registration,
        tokenizer: &s.tokenizer,
        rows: Rows::Train {
            pool: PoolPaths {
                report: &s.report,
                agreed_rows: &s.agreed,
            },
            exclusions: &s.exclusions,
        },
        floor_rows: &s.floor,
        out: &export,
        code_commit: COMMIT,
    })
    .expect("stage 1: r1-export writes the export");
    chain_from_export(root, export, &s)
}

/// Stages 2 to 4 over an export r1-export already wrote under `root`.
fn chain_from_export(root: PathBuf, export: PathBuf, s: &Setup) -> Chain {
    // Stage 2: qd-window-rows --path train over the export's rows.jsonl.
    let prepass = root.join("prepass");
    run_rows(&RowsInputs {
        registration: &window_fixtures().join("registration.json"),
        path: WindowPath::Train,
        tokenizer: &s.tokenizer,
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
        answer_ids: s.answer_ids,
        vocab_size: s.vocab_size,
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
        model_architecture: "hybrid_gdn".to_owned(),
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

/// Run a built binary; its stderr is the failure message.
fn run_bin(bin: &Path, args: &[&std::ffi::OsStr]) -> std::process::Output {
    std::process::Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("{}: {e}", bin.display()))
}

/// `bytes` committed alone at `rel` (`campaign/<file>`) in a new git repository at `repo`, as
/// r1-export's code-commit rule requires of the binary; returns the registration's path.
fn commit_registration(repo: &Path, rel: &str, bytes: &str) -> PathBuf {
    let registration = repo.join(rel);
    std::fs::create_dir_all(registration.parent().expect("campaign dir")).expect("repo");
    std::fs::write(&registration, bytes).expect("registration");
    let steps: [&[&str]; 3] = [
        &["init", "-q"],
        &["add", rel],
        &["commit", "-q", "-m", "registration"],
    ];
    for args in steps {
        let out = std::process::Command::new("git")
            .current_dir(repo)
            .args([
                "-c",
                "user.name=r1-chain",
                "-c",
                "user.email=r1-chain",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .output()
            .expect("git");
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    registration
}

/// `qd-window-rows`, built beside `qd-heads` in the same target directory. It is qd-metal's binary,
/// so Cargo names no `CARGO_BIN_EXE_` for it here; `cargo test --workspace` builds it. Absent, the
/// test fails and says so rather than skipping.
fn window_rows_bin() -> PathBuf {
    let bin = Path::new(env!("CARGO_BIN_EXE_qd-heads")).with_file_name("qd-window-rows");
    assert!(
        bin.is_file(),
        "{} is not built: run the workspace's tests (cargo test --workspace) or build qd-metal's bins",
        bin.display()
    );
    bin
}

/// ONE registration file serves both binaries, through their own argument parsing (lead request,
/// FIN 2026-12-05): `qd-heads r1-export --registration R` reads its row pins, `qd-window-rows
/// --registration R --path train` reads its `window.train.tokens`, both record R's sha256, and
/// the export's families are the table `qd-prep shards-manifest` is given ([`FAMILIES`]). The
/// registration sits at `campaign/` in a scratch git repository with a clean HEAD, as r1-export's
/// code-commit rule requires. `qd-heads r1-amendment-check` then holds a pins amendment to both
/// records (R10, "Binding order"). A flat `window.tokens` block (no per-path keys) is refused by
/// qd-window-rows: the reader wants `window.<train|eval|serve>.tokens`.
#[test]
fn one_registration_file_serves_r1_export_and_qd_window_rows_through_their_binaries() {
    let root = scratch_root("one-registration");
    let s = setup(&root);
    let mut reg = s.reg.clone();
    reg["window"] = json!({
        "train": {"tokens": 2048},
        "eval": {"tokens": 4096},
        "serve": {"tokens": 4096},
    });
    let reg_bytes = reg.to_string();
    let registration =
        commit_registration(&root.join("repo"), "campaign/registration.json", &reg_bytes);

    let export = root.join("export");
    let out = run_bin(
        Path::new(env!("CARGO_BIN_EXE_qd-heads")),
        &[
            "r1-export".as_ref(),
            "--registration".as_ref(),
            registration.as_os_str(),
            "--tokenizer".as_ref(),
            s.tokenizer.as_os_str(),
            "--pool-report".as_ref(),
            s.report.as_os_str(),
            "--agreed-rows".as_ref(),
            s.agreed.as_os_str(),
            "--floor-rows".as_ref(),
            s.floor.as_os_str(),
            "--exclusions".as_ref(),
            s.exclusions.as_os_str(),
            "--out".as_ref(),
            export.as_os_str(),
        ],
    );
    assert!(
        out.status.success(),
        "qd-heads r1-export: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let window_rows = window_rows_bin();
    let window_args = |reg: &Path, out: &Path| -> std::process::Output {
        run_bin(
            &window_rows,
            &[
                "--registration".as_ref(),
                reg.as_os_str(),
                "--path".as_ref(),
                "train".as_ref(),
                "--tokenizer".as_ref(),
                s.tokenizer.as_os_str(),
                "--rows".as_ref(),
                export.join("rows.jsonl").as_os_str(),
                "--out".as_ref(),
                out.as_os_str(),
            ],
        )
    };
    let prepass = root.join("prepass");
    let out = window_args(&registration, &prepass);
    assert!(
        out.status.success(),
        "qd-window-rows: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // The same file, by its bytes, in both records.
    let reg_sha = sha256_hex(reg_bytes.as_bytes());
    let m = doc(&export.join("manifest.json"));
    assert_eq!(m["registration_sha256"], reg_sha.as_str());
    let summary = doc(&prepass.join("summary.json"));
    assert_eq!(summary["registration_sha256"], reg_sha.as_str());
    assert_eq!(summary["window_path"], "train");
    assert_eq!(summary["window_tokens"], 2048);

    // R10 "Binding order", checked after the fact: `qd-heads r1-amendment-check` holds an
    // amendment recording this file's sha256 to both records, and refuses one recording another,
    // naming both.
    let manifest_bytes = std::fs::read(export.join("manifest.json")).expect("manifest");
    let summary_bytes = std::fs::read(prepass.join("summary.json")).expect("summary");
    let amendment_check = |pre: &str| -> std::process::Output {
        let mut amended = reg.clone();
        fill_amendment(&mut amended, pre, &manifest_bytes, &summary_bytes);
        let path = root.join("amended-registration.json");
        std::fs::write(&path, amended.to_string()).expect("amended");
        run_bin(
            Path::new(env!("CARGO_BIN_EXE_qd-heads")),
            &[
                "r1-amendment-check".as_ref(),
                "--registration".as_ref(),
                path.as_os_str(),
                "--export-manifest".as_ref(),
                export.join("manifest.json").as_os_str(),
                "--prepass-summary".as_ref(),
                prepass.join("summary.json").as_os_str(),
            ],
        )
    };
    let out = amendment_check(&reg_sha);
    assert!(
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains(&reg_sha),
        "r1-amendment-check on the recorded sha256: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let other = sha256_hex(b"another registration");
    let out = amendment_check(&other);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && err.contains(&other) && err.contains(&reg_sha),
        "an amendment recording another sha256 must be refused naming both: {err}"
    );

    // The export's families are exactly the table shards-manifest is given, and it accepts them.
    let by_slot: std::collections::BTreeSet<&str> = m["counts"]["by_slot"]
        .as_object()
        .expect("by_slot")
        .keys()
        .map(String::as_str)
        .collect();
    let table: std::collections::BTreeSet<&str> = FAMILIES.iter().map(|(f, _)| *f).collect();
    assert_eq!(by_slot, table);
    window_manifest::produce(&window_manifest::Inputs {
        prepass: &prepass,
        rows_manifest: &export.join("manifest.json"),
        families: &FAMILIES,
        config: &DataConfig::default(),
        repo_root: &root,
        out: &root.join("train.json"),
    })
    .expect("shards-manifest takes the binaries' outputs under the same family table");

    // A flat window block is refused by the reader, which wants a per-path key.
    let flat = root.join("flat-registration.json");
    let mut flat_reg = reg.clone();
    flat_reg["window"] = json!({"tokens": 2048});
    std::fs::write(&flat, flat_reg.to_string()).expect("flat");
    let out = window_args(&flat, &root.join("prepass-flat"));
    assert!(!out.status.success(), "a flat window block must be refused");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("window"), "{err}");
    assert!(!root.join("prepass-flat").exists());
}

/// The gate-rows scope through both binaries (lead, stage 5): `qd-heads r1-export --gate-rows`
/// renders the pinned gate floor less the J4 floor's contexts, and the real `qd-window-rows --path
/// eval` accepts its rows. The pre-pass carries every field the score door reads: the summary's
/// format, path, window, the three sha256 (rows in, rows out, window.jsonl), the registration's
/// sha256 and the truncation count; window.jsonl's `row_id` and per-slot `ids`; rows.jsonl's
/// `slot` (a family, counted as the export's manifest counts it) and `source` synthetic.
#[test]
fn a_gate_rows_export_runs_through_qd_window_rows_path_eval_with_the_fields_the_score_door_reads() {
    let root = scratch_root("gate-rows");
    let s = setup(&root);
    let floor: Vec<Value> = std::fs::read_to_string(&s.floor)
        .expect("floor")
        .lines()
        .map(|l| serde_json::from_str(l).expect("floor line"))
        .collect();
    let gate: Vec<Value> = floor
        .iter()
        .enumerate()
        .map(|(n, r)| {
            let mut r = r.clone();
            if n > 0 {
                let context = format!("{} Gate.", r["context"].as_str().expect("context"));
                r["context_sha256"] = json!(sha256_hex(context.as_bytes()));
                r["context"] = json!(context);
            }
            r
        })
        .collect();
    let gate_body = jsonl(&gate);
    let gate_path = root.join("gate-floor/rows.jsonl");
    std::fs::create_dir_all(gate_path.parent().expect("dir")).expect("gate dir");
    std::fs::write(&gate_path, &gate_body).expect("gate rows");
    let contexts: Vec<String> = gate
        .iter()
        .map(|r| r["context"].as_str().expect("context").to_owned())
        .collect();
    let tok_dir = root.join("gate-tokenizer");
    std::fs::create_dir_all(&tok_dir).expect("tokenizer dir");
    let (tokenizer, _, _) = chain_tokenizer(&tok_dir, &contexts);
    let mut reg = s.reg.clone();
    reg["window"] = json!({
        "train": {"tokens": 2048},
        "eval": {"tokens": 4096},
        "serve": {"tokens": 4096},
    });
    reg["device_and_trainer"] = json!({"gate_rows": {
        "source_rows_sha256": sha256_hex(gate_body.as_bytes()),
        "source_filter": {"kept_rows_sha256": sha256_hex(jsonl(&gate[1..]).as_bytes())},
    }});
    let reg_bytes = reg.to_string();
    let registration =
        commit_registration(&root.join("repo"), "campaign/registration.json", &reg_bytes);

    let export = root.join("gate-text");
    let out = run_bin(
        Path::new(env!("CARGO_BIN_EXE_qd-heads")),
        &[
            "r1-export".as_ref(),
            "--registration".as_ref(),
            registration.as_os_str(),
            "--tokenizer".as_ref(),
            tokenizer.as_os_str(),
            "--gate-rows".as_ref(),
            gate_path.as_os_str(),
            "--floor-rows".as_ref(),
            s.floor.as_os_str(),
            "--out".as_ref(),
            export.as_os_str(),
        ],
    );
    assert!(
        out.status.success(),
        "qd-heads r1-export --gate-rows: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let prepass = root.join("gate-prepass");
    let out = run_bin(
        &window_rows_bin(),
        &[
            "--registration".as_ref(),
            registration.as_os_str(),
            "--path".as_ref(),
            "eval".as_ref(),
            "--tokenizer".as_ref(),
            tokenizer.as_os_str(),
            "--rows".as_ref(),
            export.join("rows.jsonl").as_os_str(),
            "--out".as_ref(),
            prepass.as_os_str(),
        ],
    );
    assert!(
        out.status.success(),
        "qd-window-rows --path eval: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let file_sha = |p: &Path| sha256_hex(&std::fs::read(p).expect("file"));
    let m = doc(&export.join("manifest.json"));
    let summary = doc(&prepass.join("summary.json"));
    let reg_sha = sha256_hex(reg_bytes.as_bytes());
    assert_eq!(summary["format"], "qd-window-rows.v1");
    assert_eq!(summary["window_path"], "eval");
    assert_eq!(summary["window_tokens"], 4096);
    assert_eq!(summary["registration_sha256"], reg_sha.as_str());
    assert_eq!(m["registration_sha256"], reg_sha.as_str());
    assert_eq!(summary["rows"], 7);
    assert_eq!(summary["truncated_rows"].as_u64(), Some(0));
    let rows_in = file_sha(&export.join("rows.jsonl"));
    assert_eq!(summary["rows_in_sha256"], rows_in.as_str());
    assert_eq!(m["files"][0]["sha256"], rows_in.as_str());
    assert_eq!(
        summary["window_jsonl_sha256"],
        file_sha(&prepass.join("window.jsonl")).as_str()
    );
    assert_eq!(
        summary["rows_out_sha256"],
        file_sha(&prepass.join("rows.jsonl")).as_str()
    );

    let lines = |name: &str| -> Vec<Value> {
        std::fs::read_to_string(prepass.join(name))
            .expect("pre-pass file")
            .lines()
            .map(|l| serde_json::from_str(l).expect("pre-pass line"))
            .collect()
    };
    let window = lines("window.jsonl");
    assert_eq!(window.len(), 7);
    for w in &window {
        assert!(
            w["row_id"]
                .as_str()
                .is_some_and(|id| id.starts_with("gate:")),
            "{w}"
        );
        let slots = w["slots"].as_array().expect("slots");
        assert!(!slots.is_empty(), "{w}");
        for slot in slots {
            assert!(
                slot["ids"].as_array().is_some_and(|ids| !ids.is_empty()),
                "{w}"
            );
        }
    }
    let mut by_slot = std::collections::BTreeMap::<String, u64>::new();
    for r in lines("rows.jsonl") {
        assert_eq!(r["source"], "synthetic", "{r}");
        *by_slot
            .entry(r["slot"].as_str().expect("slot").to_owned())
            .or_default() += 1;
    }
    let families: std::collections::BTreeSet<&str> = FAMILIES.iter().map(|(f, _)| *f).collect();
    assert!(
        by_slot.keys().all(|k| families.contains(k.as_str())),
        "{by_slot:?}"
    );
    assert_eq!(json!(by_slot), m["counts"]["by_slot"]);
}

/// Registration 1's DRAFT, as committed under `campaign/`.
const DRAFT_REL: &str = "campaign/lappi-d-r1-preregistered.draft.json";
/// The pointers `qd-heads r1-export` reads as lowercase sha256 pins (`j5_export::row_pins`).
/// The sha256 of the 42-entry exclusion list (DC-1a 31, DC-1b 11) that R1-EXCL-1 rebuilt.
const R1_EXCLUSIONS_SHA256: &str =
    "a56b48b7ff0e5c1c867499fdd2f1a8bbeed9612acd021660913144890e9a8cd6";

const ROW_PIN_POINTERS: [&str; 4] = [
    "/rows/train_real/rows_sha256",
    "/rows/train_real/pool_report_sha256",
    "/rows/train_synthetic/rows_sha256",
    "/base/safetensors_sha256",
];

fn is_sha256(v: Option<&Value>) -> bool {
    v.and_then(Value::as_str).is_some_and(|s| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// Registration 1's DRAFT file passes every reader that exists for its shape (lane J2), and the
/// forge door still refuses its exception.
///
/// * Read as committed: `qd-window-rows`' and the trainers' `window.train.tokens` (2,048), the
///   letter-logits harness's and the D3 gate's scoring window (`window.eval.tokens`, 4,096, equal
///   to `window.serve.tokens`), `qd serve`'s `window.serve.tokens`, and `qd-prereg-bind`'s
///   `data.train_shard.shard_hash`, which the pins amendment filled with a sha256, so binding it to
///   a directory with no shard set is NOT_RUN for the missing header and never for a missing key;
///   the amendment also records the pre-amendment sha256 `qd-heads r1-amendment-check` holds the
///   export and the pre-pass to.
/// * Through the binaries: the draft with only its four row and base pins and its exclusion-list
///   pin replaced by the synthetic fixtures' pins (each pointer must already hold a sha256 in the
///   draft, so a pin under another name fails here; the list pin is the 42-entry list R1-EXCL-1
///   rebuilt) drives `qd-heads r1-export`, which records the list pin as matched, then
///   `qd-window-rows` on the train and the eval path, then `qd-prep shards-manifest`'s producer.
/// * The forge door: the draft's exception is the one entry of `NAMED_NOT_IN_FORCE`, bound to
///   this file's path, absent from `BOUND_EXCEPTIONS`, and `check_cloud_train_rows` refuses it.
#[test]
fn the_draft_registration_1_is_read_by_every_reader_and_its_forge_exception_stays_refused() {
    use qd_preflight::pool_policy::{
        BOUND_EXCEPTIONS, FORGE_R1_EXCEPTION_ID, J5_AGREED_ROWS_SHA256, NAMED_NOT_IN_FORCE,
        STOPPED_EXCEPTIONS, check_cloud_train_rows,
    };
    use qd_preflight::prereg_bind::check_shard_hash;
    use qd_preflight::tristate::TriState;
    use qd_runtime::window::Window;

    let draft_path = here().join("../..").join(DRAFT_REL);
    let draft = doc(&draft_path);
    assert_eq!(draft["format"], "lappi-job-preregistration.v1");
    let status = draft["status"].as_str().expect("status");
    assert!(status.starts_with("DRAFT"), "{status:?}");

    // Read as committed.
    let train = Window::from_registration_file(&draft_path, WindowPath::Train)
        .expect("the train window (qd-window-rows --path train, the trainers)");
    assert_eq!(train.tokens(), 2048);
    let scoring = qd_metal::window::scoring_window_file(&draft_path)
        .expect("the scoring window (qd-metal-letter-logits --window-registration)");
    assert_eq!(scoring.tokens(), 4096);
    let gate = qd_metal::window::scoring_window(&draft).expect("the D3 gate's window");
    assert_eq!(gate.tokens(), 4096);
    let serve = Window::from_registration_file(&draft_path, WindowPath::Serve)
        .expect("the serve window (qd-metal-serve)");
    assert_eq!(serve.tokens(), 4096);
    let root = scratch_root("draft-registration-1");
    std::fs::create_dir_all(&root).expect("root");
    assert!(
        is_sha256(draft.pointer("/data/train_shard/shard_hash")),
        "the pins amendment filled data.train_shard.shard_hash"
    );
    match check_shard_hash(&draft, &root.join("no-shard-set")) {
        TriState::NotRun { reason } => assert!(
            reason.contains("header could not be read"),
            "binding to a directory with no shard set: {reason}"
        ),
        other => panic!("qd-prereg-bind with no shard set must be NOT_RUN: {other:?}"),
    }
    assert!(
        is_sha256(draft.pointer(r1_export::PRE_AMENDMENT_PIN)),
        "the pins amendment records the pre-amendment sha256"
    );
    for (p, kind) in AMENDMENT_PINS {
        let v = draft.pointer(p);
        let ok = match kind {
            Kind::Sha256 => is_sha256(v),
            Kind::Count => v.and_then(Value::as_u64).is_some(),
            Kind::Exact => v.is_some_and(|v| {
                v.is_object() || v.as_str().is_some_and(|s| !s.starts_with("PENDING"))
            }),
        };
        assert!(
            ok,
            "{p}: r1-amendment-check compares the value the draft records here"
        );
    }
    for p in ROW_PIN_POINTERS {
        assert!(
            is_sha256(draft.pointer(p)),
            "{p}: r1-export reads a lowercase sha256 here"
        );
    }
    assert_eq!(
        draft.pointer(r1_export::EXCLUSIONS_PIN),
        Some(&json!(R1_EXCLUSIONS_SHA256)),
        "the draft pins the exclusion list R1-EXCL-1 rebuilt"
    );

    // Through the binaries, with only the row, base and list pins pointed at the fixtures.
    let s = setup(&root);
    let mut reg = draft.clone();
    for p in ROW_PIN_POINTERS
        .into_iter()
        .chain([r1_export::EXCLUSIONS_PIN])
    {
        *reg.pointer_mut(p).expect("pin") = s.reg.pointer(p).expect("fixture pin").clone();
    }
    let reg_bytes = serde_json::to_string_pretty(&reg).expect("json");
    let registration = commit_registration(&root.join("repo"), DRAFT_REL, &reg_bytes);

    let export = root.join("export");
    let out = run_bin(
        Path::new(env!("CARGO_BIN_EXE_qd-heads")),
        &[
            "r1-export".as_ref(),
            "--registration".as_ref(),
            registration.as_os_str(),
            "--tokenizer".as_ref(),
            s.tokenizer.as_os_str(),
            "--pool-report".as_ref(),
            s.report.as_os_str(),
            "--agreed-rows".as_ref(),
            s.agreed.as_os_str(),
            "--floor-rows".as_ref(),
            s.floor.as_os_str(),
            "--exclusions".as_ref(),
            s.exclusions.as_os_str(),
            "--out".as_ref(),
            export.as_os_str(),
        ],
    );
    assert!(
        out.status.success(),
        "qd-heads r1-export on the draft: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let reg_sha = sha256_hex(reg_bytes.as_bytes());
    let export_manifest = doc(&export.join("manifest.json"));
    assert_eq!(export_manifest["registration_sha256"], reg_sha.as_str());
    // The draft's exclusion-list pin is a hash, compared with the list the export read (R10).
    assert_eq!(export_manifest["exclusions"]["registration_pin"], "matched");
    let window_rows = window_rows_bin();
    for (path, tokens) in [("train", 2048), ("eval", 4096)] {
        let prepass = root.join(format!("prepass-{path}"));
        let out = run_bin(
            &window_rows,
            &[
                "--registration".as_ref(),
                registration.as_os_str(),
                "--path".as_ref(),
                path.as_ref(),
                "--tokenizer".as_ref(),
                s.tokenizer.as_os_str(),
                "--rows".as_ref(),
                export.join("rows.jsonl").as_os_str(),
                "--out".as_ref(),
                prepass.as_os_str(),
            ],
        );
        assert!(
            out.status.success(),
            "qd-window-rows --path {path} on the draft: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let summary = doc(&prepass.join("summary.json"));
        assert_eq!(summary["registration_sha256"], reg_sha.as_str());
        assert_eq!(summary["window_path"], path);
        assert_eq!(summary["window_tokens"], tokens);
    }
    window_manifest::produce(&window_manifest::Inputs {
        prepass: &root.join("prepass-train"),
        rows_manifest: &export.join("manifest.json"),
        families: &FAMILIES,
        config: &DataConfig::default(),
        repo_root: &root,
        out: &root.join("train.json"),
    })
    .expect("shards-manifest takes the draft's train pre-pass");

    // The forge door: named, not in force, and refused.
    assert_eq!(draft["exception"], FORGE_R1_EXCEPTION_ID);
    let named: Vec<(&str, &str)> = NAMED_NOT_IN_FORCE
        .iter()
        .map(|(id, rel, _)| (*id, *rel))
        .collect();
    assert_eq!(named, [(FORGE_R1_EXCEPTION_ID, DRAFT_REL)]);
    assert!(
        !BOUND_EXCEPTIONS
            .iter()
            .any(|(id, _)| *id == FORGE_R1_EXCEPTION_ID)
    );
    let refusal = check_cloud_train_rows(
        FORGE_R1_EXCEPTION_ID,
        &[],
        None,
        J5_AGREED_ROWS_SHA256,
        STOPPED_EXCEPTIONS,
    )
    .expect_err("the forge exception admits nothing");
    assert!(refusal.contains("named, not in force"), "{refusal}");
    let exception_status = draft["exception_status"]
        .as_str()
        .expect("exception_status");
    assert!(
        exception_status.starts_with("named, not in force"),
        "{exception_status:?}"
    );
}

/// Lead ruling R10 (kit): `qd-heads r1-export --synthetic-only`, through the binary and with
/// neither pool file on disk, feeds the whole train chain (qd-window-rows --path train,
/// shards-manifest, the shard writer), and the built set opens through the training door for the
/// Mac and for a cloud target alike: no entry is real, so the Mac-only rule has nothing to refuse.
/// The other half, a refusal off the Mac once real entries are present, is
/// [`the_chain_from_r1_export_opens_on_the_mac_and_is_refused_off_it`] (r1-export's own real rows),
/// and a single `vani-agreed` entry is refused for every non-Mac target by qd-train's
/// `the_rule_refuses_every_non_mac_target_and_a_public_adapter_for_vani_rows`.
#[test]
fn a_synthetic_only_export_runs_the_chain_and_its_set_opens_for_a_cloud_target() {
    let root = scratch_root("synthetic-only");
    let s = setup(&root);
    std::fs::remove_file(&s.agreed).expect("no pool rows");
    std::fs::remove_file(&s.report).expect("no pool report");
    let registration = commit_registration(
        &root.join("repo"),
        "campaign/registration.json",
        &s.reg.to_string(),
    );
    let export = root.join("export");
    let out = run_bin(
        Path::new(env!("CARGO_BIN_EXE_qd-heads")),
        &[
            "r1-export".as_ref(),
            "--registration".as_ref(),
            registration.as_os_str(),
            "--tokenizer".as_ref(),
            s.tokenizer.as_os_str(),
            "--floor-rows".as_ref(),
            s.floor.as_os_str(),
            "--synthetic-only".as_ref(),
            "--out".as_ref(),
            export.as_os_str(),
        ],
    );
    assert!(
        out.status.success(),
        "qd-heads r1-export --synthetic-only: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let export_manifest = doc(&export.join("manifest.json"));
    assert_eq!(export_manifest["counts"]["by_source"]["real"], 0);
    let rows = export_manifest["counts"]["rows"].as_u64().expect("rows");
    assert!(rows > 0);

    let c = chain_from_export(root, export, &s);
    let m = doc(&c.manifest);
    assert_eq!(m["n_rows"].as_u64(), Some(rows));
    assert!(
        m.get("adapter_visibility").is_none(),
        "no real entry, so no private visibility"
    );
    let found = scan_manifest(&m).expect("pool_policy reads the produced manifest");
    assert_eq!(found.vani_agreed.count, 0);
    for e in m["entries"].as_array().expect("entries") {
        assert_eq!(e["source_id"], window_manifest::SYNTH_CAREER_SOURCE);
        assert_eq!(e["licence_id"], window_manifest::SYNTH_LICENCE);
    }
    for t in [RunTarget::Mac, RunTarget::Cloud] {
        let rendered = t.render();
        let reader = open(&c, t).unwrap_or_else(|e| panic!("{rendered}: {e}"));
        assert_eq!(reader.len() as u64, rows, "{rendered}");
    }
}

/// The registered vocab size of the base (the snapshot's config; the identity remap's width).
const KIT_VOCAB_SIZE: u64 = 248_320;
/// window.train.tokens of registration 1.
const KIT_TRAIN_WINDOW: u64 = 2048;
/// The registered batch: at most 16,384 tokens per optimizer step.
const KIT_BATCH_TOKENS: u64 = 16_384;

/// Opt-in proof for a BUILT synthetic kit (lead ruling R10), run by hand after the kit build:
/// `QD_R1_KIT=<kit dir holding train.json and shards/> QD_R1_KIT_REV=<the export's code_commit>`.
/// It reads the built manifest with the door's own functions for a cloud target: the training
/// door (`open_training_manifest`, what the trainer calls with `RunTarget::this_host()`, which is
/// Cloud off macOS) and pool_policy's scan; then opens the shard set with `ShardReader` for the
/// cloud target and for the Mac, and checks the header's vocab, the train window and every
/// planned batch's width at the registered batch size for seeds 6, 7 and 8.
#[test]
#[ignore = "opt-in: QD_R1_KIT and QD_R1_KIT_REV name a built kit"]
fn a_built_synthetic_kit_opens_through_the_training_door_for_a_cloud_target() {
    let kit = PathBuf::from(std::env::var("QD_R1_KIT").expect("QD_R1_KIT names the kit dir"));
    let rev = std::env::var("QD_R1_KIT_REV").expect("QD_R1_KIT_REV names the corpus rev");
    let manifest = kit.join("train.json");
    let shards = kit.join("shards");
    let m = doc(&manifest);
    let found = scan_manifest(&m).expect("pool_policy reads the kit manifest");
    assert_eq!(
        found.vani_agreed.count, 0,
        "the kit holds no vani-agreed entry"
    );
    assert!(m.get("adapter_visibility").is_none());
    let opened = qd_train::held_out::open_training_manifest(
        &manifest,
        &DataConfig::default(),
        &kit,
        false,
        &RunTarget::Cloud,
        &qd_train::files::OsFiles,
    )
    .unwrap_or_else(|e| panic!("the training door refuses the kit for a cloud target: {e}"));
    let n = opened.n_rows();
    let open_for = |t: RunTarget| {
        let rendered = t.render();
        let mut opts = ShardOpen::new(
            DataConfig::default(),
            kit.clone(),
            here().join("../../python/qd_data"),
            t,
        );
        opts.expect_rev = Some(rev.clone());
        ShardReader::open(&shards, &manifest, &opts)
            .unwrap_or_else(|e| panic!("{rendered}: the shard reader refuses the kit: {e}"))
    };
    let cloud = open_for(RunTarget::Cloud);
    let mac = open_for(RunTarget::Mac);
    assert_eq!((cloud.len(), mac.len()), (n, n));
    let h = cloud.header();
    assert_eq!(h.vocab_size, KIT_VOCAB_SIZE);
    assert_eq!(h.corpus_rev, rev);
    assert!(
        h.max_seq_len <= KIT_TRAIN_WINDOW,
        "max_seq_len {}",
        h.max_seq_len
    );
    assert!(cloud.lengths().iter().all(|&l| l <= KIT_TRAIN_WINDOW));
    let mut batches = 0usize;
    for seed in [6, 7, 8] {
        let plans = cloud.plan(KIT_BATCH_TOKENS, seed, 0).expect("plan");
        assert!(plans.iter().all(|p| p.width as u64 <= KIT_TRAIN_WINDOW));
        batches += plans.len();
    }
    println!(
        "kit: door Cloud Ok, rows {n}, vani_agreed 0, vocab {}, max_seq_len {}, total_tokens {}, \
         corpus_rev {}, exclusions_sha256 {}, batches (seeds 6-8, epoch 0) {batches}, shard_hash {}",
        h.vocab_size,
        h.max_seq_len,
        h.total_tokens,
        h.corpus_rev,
        h.exclusions_sha256,
        h.shard_hash().expect("shard_hash")
    );
}

/// Opt-in proof for the BUILT real train set of registration 1 (lead ruling R10), run by hand on
/// the Mac after the real-row export: `QD_R1_SET=<dir holding train.json and shards/>
/// QD_R1_SET_REV=<the export's code_commit>`. The door's own reading of the built manifest: it
/// holds vani-agreed entries, so the training door (`open_training_manifest`) refuses it for a
/// cloud target and opens it on the Mac, and `ShardReader` does the same. It then checks the
/// header's vocab, the train window and every planned batch's width at the registered batch size
/// for seeds 6, 7 and 8. It prints counts, hashes and the refusal's class only, never a row or the
/// refusal's text.
#[test]
#[ignore = "opt-in: QD_R1_SET and QD_R1_SET_REV name a built real train set (Mac only)"]
fn a_built_real_train_set_is_refused_for_a_cloud_target_and_opens_on_the_mac() {
    let set = PathBuf::from(std::env::var("QD_R1_SET").expect("QD_R1_SET names the set dir"));
    let rev = std::env::var("QD_R1_SET_REV").expect("QD_R1_SET_REV names the corpus rev");
    let manifest = set.join("train.json");
    let shards = set.join("shards");
    let m = doc(&manifest);
    let found = scan_manifest(&m).expect("pool_policy reads the set's manifest");
    assert!(
        found.vani_agreed.count > 0,
        "the real set holds vani-agreed entries"
    );
    assert_eq!(
        parse_visibility(m.get("adapter_visibility")).expect("visibility"),
        Visibility::Private,
        "a manifest with real entries names a private adapter"
    );
    let door = |t: &RunTarget| {
        qd_train::held_out::open_training_manifest(
            &manifest,
            &DataConfig::default(),
            &set,
            false,
            t,
            &qd_train::files::OsFiles,
        )
    };
    let refusal = match door(&RunTarget::Cloud) {
        Ok(_) => panic!("the training door opened the real set for a cloud target"),
        Err(e) => e.to_string(),
    };
    let class =
        if refusal.contains("train only on the Mac") && refusal.contains("no exception path") {
            "pool_rule check_mac_only: vani-agreed rows off the Mac"
        } else {
            panic!(
                "the cloud refusal is not the Mac-only rule (class unknown, {} bytes)",
                refusal.len()
            )
        };
    let n = door(&RunTarget::Mac)
        .unwrap_or_else(|_| panic!("the training door refuses the real set on the Mac"))
        .n_rows();
    let open_for = |t: RunTarget| {
        let mut opts = ShardOpen::new(
            DataConfig::default(),
            set.clone(),
            here().join("../../python/qd_data"),
            t,
        );
        opts.expect_rev = Some(rev.clone());
        ShardReader::open(&shards, &manifest, &opts)
    };
    assert!(
        open_for(RunTarget::Cloud).is_err(),
        "the shard reader opened the real set for a cloud target"
    );
    let mac = open_for(RunTarget::Mac)
        .unwrap_or_else(|_| panic!("the shard reader refuses the real set on the Mac"));
    assert_eq!(mac.len(), n);
    let h = mac.header();
    assert_eq!(h.vocab_size, KIT_VOCAB_SIZE);
    assert_eq!(h.corpus_rev, rev);
    assert!(
        h.max_seq_len <= KIT_TRAIN_WINDOW,
        "max_seq_len {}",
        h.max_seq_len
    );
    assert!(mac.lengths().iter().all(|&l| l <= KIT_TRAIN_WINDOW));
    let mut batches = 0usize;
    let mut widest = 0u64;
    for seed in [6, 7, 8] {
        let plans = mac.plan(KIT_BATCH_TOKENS, seed, 0).expect("plan");
        for p in &plans {
            widest = widest.max(p.width as u64);
        }
        batches += plans.len();
    }
    assert!(widest <= KIT_TRAIN_WINDOW, "widest batch {widest}");
    println!(
        "real set: door Cloud refused ({class}), door Mac Ok, shard reader Cloud refused, Mac Ok, \
         rows {n}, vani_agreed entries {}, vocab {}, max_seq_len {}, total_tokens {}, corpus_rev \
         {}, exclusions_sha256 {}, batches (seeds 6-8, epoch 0) {batches}, widest {widest}, \
         shard_hash {}",
        found.vani_agreed.count,
        h.vocab_size,
        h.max_seq_len,
        h.total_tokens,
        h.corpus_rev,
        h.exclusions_sha256,
        h.shard_hash().expect("shard_hash")
    );
}

/// What a pin the pins amendment fills holds.
#[derive(Clone, Copy)]
enum Kind {
    Sha256,
    Count,
    Exact,
}

/// Every value the pins amendment records that `qd-heads r1-amendment-check` compares with the
/// export manifest or the pre-pass summary (beside the pre-amendment sha256).
const AMENDMENT_PINS: [(&str, Kind); 26] = [
    ("/rows/train_real/rows_sha256", Kind::Sha256),
    ("/rows/train_real/pool_report_sha256", Kind::Sha256),
    ("/rows/train_synthetic/rows_sha256", Kind::Sha256),
    ("/base/safetensors_sha256", Kind::Sha256),
    ("/base/tokenizer_json_sha256", Kind::Sha256),
    ("/rows/train_export/manifest_sha256", Kind::Sha256),
    ("/rows/train_export/rows_sha256", Kind::Sha256),
    ("/rows/train_export/counts/rows", Kind::Count),
    ("/rows/train_export/counts/real", Kind::Count),
    ("/rows/train_export/counts/synthetic", Kind::Count),
    ("/rows/train_export/counts/excluded", Kind::Count),
    ("/rows/train_export/counts/by_slot", Kind::Exact),
    ("/rows/train_export/exclusions/sha256", Kind::Sha256),
    ("/rows/train_export/exclusions/entries", Kind::Count),
    ("/rows/train_export/exclusions/by_ruling_item", Kind::Exact),
    ("/rows/train_export/code_commit", Kind::Exact),
    ("/rows/train_export/format", Kind::Exact),
    ("/rows/train_prepass/summary_sha256", Kind::Sha256),
    ("/rows/train_prepass/window_jsonl_sha256", Kind::Sha256),
    ("/rows/train_prepass/rows_out_sha256", Kind::Sha256),
    (
        "/rows/train_prepass/train_cut_counts/window_tokens",
        Kind::Count,
    ),
    ("/rows/train_prepass/train_cut_counts/rows", Kind::Count),
    (
        "/rows/train_prepass/train_cut_counts/truncated_rows",
        Kind::Count,
    ),
    (
        "/rows/train_prepass/train_cut_counts/tokens_cut_total",
        Kind::Count,
    ),
    (
        "/rows/train_prepass/train_cut_counts/max_kept_tokens",
        Kind::Count,
    ),
    (
        "/rows/train_export/pre_amendment_registration_sha256",
        Kind::Sha256,
    ),
];

/// The manifest's input pins and where the registration records each (read from the draft).
const MANIFEST_INPUT_PINS: [(&str, &str); 5] = [
    ("/rows/train_real/rows_sha256", "agreed_rows_sha256"),
    ("/rows/train_real/pool_report_sha256", "pool_report_sha256"),
    ("/rows/train_synthetic/rows_sha256", "floor_rows_sha256"),
    ("/base/safetensors_sha256", "base_safetensors_sha256"),
    ("/base/tokenizer_json_sha256", "tokenizer_json_sha256"),
];

/// Fill `amended`'s pins from the export manifest's and the pre-pass summary's bytes, as the pins
/// amendment is filled: `pre` as the pre-amendment sha256, each file's own sha256, and what each
/// file records.
fn fill_amendment(amended: &mut Value, pre: &str, manifest: &[u8], summary: &[u8]) {
    let m: Value = serde_json::from_slice(manifest).expect("manifest");
    let s: Value = serde_json::from_slice(summary).expect("summary");
    for (p, k) in MANIFEST_INPUT_PINS {
        let (parent, key) = p.rsplit_once('/').expect("pointer");
        let mut at = &mut *amended;
        for seg in parent.split('/').skip(1) {
            at = &mut at[seg];
        }
        at[key] = m["pins"][k].clone();
    }
    let e = &mut amended["rows"]["train_export"];
    e["pre_amendment_registration_sha256"] = json!(pre);
    e["manifest_sha256"] = json!(sha256_hex(manifest));
    e["rows_sha256"] = m["files"][0]["sha256"].clone();
    e["counts"] = json!({
        "rows": m["counts"]["rows"],
        "real": m["counts"]["by_source"]["real"],
        "synthetic": m["counts"]["by_source"]["synthetic"],
        "excluded": m["exclusions"]["rows_excluded"],
        "by_slot": m["counts"]["by_slot"],
    });
    for k in ["sha256", "entries", "by_ruling_item"] {
        e["exclusions"][k] = m["exclusions"][k].clone();
    }
    e["code_commit"] = m["code_commit"].clone();
    e["format"] = m["format"].clone();
    let p = &mut amended["rows"]["train_prepass"];
    p["summary_sha256"] = json!(sha256_hex(summary));
    p["window_jsonl_sha256"] = s["window_jsonl_sha256"].clone();
    p["rows_out_sha256"] = s["rows_out_sha256"].clone();
    for k in [
        "window_tokens",
        "rows",
        "truncated_rows",
        "tokens_cut_total",
        "max_kept_tokens",
    ] {
        p["train_cut_counts"][k] = s[k].clone();
    }
}

/// Made-up records for `r1-amendment-check`, shaped as r1-export (compact) and qd-window-rows
/// (pretty, LF-terminated) write them, and an amendment filled from them. Counts and hashes only;
/// no value comes from a real record.
struct Amend {
    root: PathBuf,
    pre: String,
    manifest: Vec<u8>,
    summary: Vec<u8>,
    amended: Value,
}

fn made_up_summary(pre: &str, rows_in: &str) -> Value {
    json!({
        "format": "qd-window-rows.v1", "window_path": "train", "window_tokens": 2048,
        "registration_sha256": pre, "tokenizer_sha256": sha256_hex(b"made-up tokenizer"),
        "rows_in_sha256": rows_in, "rows_out_sha256": sha256_hex(b"made-up rows out"),
        "window_jsonl_sha256": sha256_hex(b"made-up window"), "rows": 10, "truncated_rows": 1,
        "tokens_cut_total": 5, "max_kept_tokens": 2047, "note": "counts and sha256 only",
    })
}

fn pretty(v: &Value) -> Vec<u8> {
    format!("{v:#}\n").into_bytes()
}

fn amend_world(tag: &str) -> Amend {
    let root = scratch_root(tag);
    std::fs::create_dir_all(&root).expect("root");
    let pre = sha256_hex(b"the pre-amendment draft");
    let manifest = json!({
        "format": "qd-r1-text-rows.v2", "run_target": "mac-local", "rows_scope": "train",
        "split": "train", "redacted": true, "registration": "registration.json",
        "registration_sha256": pre,
        "pins": {"agreed_rows_sha256": sha256_hex(b"made-up pool"),
                 "pool_report_sha256": sha256_hex(b"made-up pool report"),
                 "floor_rows_sha256": sha256_hex(b"made-up floor"),
                 "base_safetensors_sha256": sha256_hex(b"made-up base"),
                 "tokenizer_json_sha256": sha256_hex(b"made-up tokenizer")},
        "exclusions": {"list": "read", "registration_pin": "matched",
                       "sha256": sha256_hex(b"made-up list"), "entries": 3, "rows_excluded": 4,
                       "by_ruling_item": {"DC-1a": 2, "DC-1b": 1}},
        "counts": {"rows": 10, "by_slot": {"career.jd_role_fit": 6, "career.jd_work_mode": 4},
                   "by_source": {"real": 7, "synthetic": 3}},
        "files": [{"name": "rows.jsonl", "sha256": sha256_hex(b"made-up rows"), "bytes": 100}],
        "code_commit": COMMIT,
    })
    .to_string()
    .into_bytes();
    let summary = pretty(&made_up_summary(&pre, &sha256_hex(b"made-up rows")));
    let mut amended = json!({"status": "DRAFT"});
    fill_amendment(&mut amended, &pre, &manifest, &summary);
    Amend {
        root,
        pre,
        manifest,
        summary,
        amended,
    }
}

impl Amend {
    /// `r1_export::check_amendment_files` on the three as files under `<root>/<tag>/`.
    fn check(
        &self,
        tag: &str,
        amended: &Value,
        manifest: &[u8],
        summary: &[u8],
    ) -> Result<String, String> {
        let dir = self
            .root
            .join(tag.trim_start_matches('/').replace('/', "_"));
        std::fs::create_dir_all(&dir).expect("dir");
        std::fs::write(dir.join("registration.json"), amended.to_string()).expect("registration");
        std::fs::write(dir.join("manifest.json"), manifest).expect("manifest");
        std::fs::write(dir.join("summary.json"), summary).expect("summary");
        r1_export::check_amendment_files(
            &dir.join("registration.json"),
            &dir.join("manifest.json"),
            &dir.join("summary.json"),
        )
    }

    /// The amendment with the value at `p` replaced (`None`: removed).
    fn with(&self, p: &str, v: Option<Value>) -> Value {
        let mut a = self.amended.clone();
        let (parent, key) = p.rsplit_once('/').expect("pointer");
        let obj = a
            .pointer_mut(parent)
            .and_then(Value::as_object_mut)
            .expect("parent");
        match v {
            Some(v) => obj.insert(key.to_owned(), v),
            None => obj.remove(key),
        };
        a
    }

    fn refused(&self, tag: &str, amended: &Value, manifest: &[u8], summary: &[u8]) -> String {
        match self.check(tag, amended, manifest, summary) {
            Ok(pre) => panic!("{tag}: accepted (pre-amendment {pre}); it must be refused"),
            Err(e) => e,
        }
    }
}

const MANIFEST_PIN: &str = "/rows/train_export/manifest_sha256";
const SUMMARY_PIN: &str = "/rows/train_prepass/summary_sha256";

/// An amendment, a manifest and a summary that all record the right registration_sha256, but the
/// amendment records another manifest (or summary) than the one given: refused, naming the file,
/// the pointer and both sha256s. Until this, any export and pre-pass run on the same draft passed.
#[test]
fn r1_amendment_check_holds_the_amendment_to_the_manifest_and_summary_bytes_it_records() {
    let w = amend_world("amend-bytes");
    assert_eq!(
        w.check("ok", &w.amended, &w.manifest, &w.summary),
        Ok(w.pre.clone())
    );
    let other = sha256_hex(b"another record");
    for (p, what, sha) in [
        (MANIFEST_PIN, "the export manifest", sha256_hex(&w.manifest)),
        (
            SUMMARY_PIN,
            "the train pre-pass summary",
            sha256_hex(&w.summary),
        ),
    ] {
        let e = w.refused(
            what,
            &w.with(p, Some(json!(other))),
            &w.manifest,
            &w.summary,
        );
        assert!(
            e.contains(what) && e.contains(p) && e.contains(&other) && e.contains(&sha),
            "{e}"
        );
    }
}

/// The pins are over bytes: a manifest or a summary re-serialised with the same content is another
/// file, and refused.
#[test]
fn r1_amendment_check_refuses_a_re_serialised_manifest_or_summary() {
    let w = amend_world("amend-reserialised");
    let doc = |b: &[u8]| serde_json::from_slice::<Value>(b).expect("json");
    let manifest = pretty(&doc(&w.manifest));
    let summary = doc(&w.summary).to_string().into_bytes();
    assert_ne!(manifest, w.manifest);
    assert_ne!(summary, w.summary);
    for (tag, m, s, p, sha) in [
        (
            "manifest",
            &manifest,
            &w.summary,
            MANIFEST_PIN,
            sha256_hex(&manifest),
        ),
        (
            "summary",
            &w.manifest,
            &summary,
            SUMMARY_PIN,
            sha256_hex(&summary),
        ),
    ] {
        let e = w.refused(tag, &w.amended, m, s);
        assert!(
            e.contains(p) && e.contains(&sha) && e.contains("re-serialised"),
            "{tag}: {e}"
        );
    }
}

/// A file pin the amendment leaves absent, PENDING or in uppercase hex is refused by name, never
/// compared as if it were filled.
#[test]
fn r1_amendment_check_refuses_file_pins_absent_pending_or_uppercase() {
    let w = amend_world("amend-file-pins");
    for (p, sha) in [
        (MANIFEST_PIN, sha256_hex(&w.manifest)),
        (SUMMARY_PIN, sha256_hex(&w.summary)),
    ] {
        for (tag, v, needle) in [
            ("absent", None, "records nothing at"),
            (
                "pending",
                Some(json!("PENDING: filled by the pins amendment")),
                "PENDING",
            ),
            (
                "upper",
                Some(json!(sha.to_uppercase())),
                "not a lowercase sha256",
            ),
        ] {
            let e = w.refused(tag, &w.with(p, v), &w.manifest, &w.summary);
            assert!(e.contains(p) && e.contains(needle), "{p} {tag}: {e}");
        }
    }
}

/// Every value both the amendment and a record hold is compared: each one changed alone in the
/// amendment is refused, naming its pointer and both values. The pre-pass summary's rows_in_sha256
/// is held to the export's rows_sha256.
#[test]
fn r1_amendment_check_compares_every_value_both_the_amendment_and_a_record_hold() {
    let w = amend_world("amend-fields");
    for (p, kind) in AMENDMENT_PINS {
        if p == r1_export::PRE_AMENDMENT_PIN {
            continue;
        }
        let was = w.amended.pointer(p).expect("filled").clone();
        let now = match kind {
            Kind::Sha256 => json!(sha256_hex(format!("another {p}").as_bytes())),
            Kind::Count => json!(was.as_u64().expect("count") + 1),
            Kind::Exact => match &was {
                Value::String(s) => json!(format!("{s}-other")),
                other => {
                    let mut o = other.clone();
                    o["other"] = json!(1);
                    o
                }
            },
        };
        let e = w.refused(p, &w.with(p, Some(now.clone())), &w.manifest, &w.summary);
        let shown = |v: &Value| v.as_str().map_or_else(|| v.to_string(), str::to_owned);
        assert!(
            e.contains(p) && e.contains(&shown(&now)) && e.contains(&shown(&was)),
            "{p}: {e}"
        );
    }
    let rows_in = sha256_hex(b"other rows");
    let summary = pretty(&made_up_summary(&w.pre, &rows_in));
    let mut amended = json!({"status": "DRAFT"});
    fill_amendment(&mut amended, &w.pre, &w.manifest, &summary);
    let e = w.refused("rows-in", &amended, &w.manifest, &summary);
    assert!(
        e.contains("rows_in_sha256")
            && e.contains("/rows/train_export/rows_sha256")
            && e.contains(&rows_in),
        "{e}"
    );
}

/// An amendment value absent, PENDING or of the wrong type is refused by its pointer, and a value
/// the record does not hold is refused by its field.
#[test]
fn r1_amendment_check_refuses_malformed_amendment_values_and_missing_record_fields() {
    let w = amend_world("amend-malformed");
    for (p, v, needle) in [
        ("/rows/train_export/rows_sha256", None, "records nothing at"),
        (
            "/rows/train_export/counts/rows",
            Some(json!("10")),
            "not a non-negative integer",
        ),
        (
            "/rows/train_prepass/train_cut_counts/truncated_rows",
            Some(json!("PENDING")),
            "PENDING",
        ),
        (
            "/rows/train_export/code_commit",
            Some(Value::Null),
            "not a string or an object",
        ),
    ] {
        let e = w.refused(p, &w.with(p, v), &w.manifest, &w.summary);
        assert!(e.contains(p) && e.contains(needle), "{p}: {e}");
    }
    let doc = |b: &[u8]| serde_json::from_slice::<Value>(b).expect("json");
    let mut m = doc(&w.manifest);
    m["counts"]["by_source"]
        .as_object_mut()
        .expect("by_source")
        .remove("real");
    let mut two = doc(&w.manifest);
    let entry = two["files"][0].clone();
    two["files"].as_array_mut().expect("files").push(entry);
    for (tag, m, needle) in [
        ("no-real", m, "records no counts.by_source.real"),
        ("two-rows-files", two, "records no files[rows.jsonl].sha256"),
    ] {
        let bytes = m.to_string().into_bytes();
        let mut amended = w.amended.clone();
        amended["rows"]["train_export"]["manifest_sha256"] = json!(sha256_hex(&bytes));
        let e = w.refused(tag, &amended, &bytes, &w.summary);
        assert!(
            e.contains("the export manifest") && e.contains(needle),
            "{tag}: {e}"
        );
    }
}

/// An empty summary is refused as not JSON, and a manifest or summary over the 1 MiB read bound
/// is refused before it is parsed.
#[test]
fn r1_amendment_check_refuses_an_empty_or_oversized_record() {
    let w = amend_world("amend-bounds");
    let e = w.refused("empty", &w.amended, &w.manifest, b"");
    assert!(e.contains("the train pre-pass summary is not JSON"), "{e}");
    let big = vec![b' '; (1 << 20) + 1];
    for (tag, m, s, what) in [
        ("big-manifest", &big, &w.summary, "the export manifest"),
        (
            "big-summary",
            &w.manifest,
            &big,
            "the train pre-pass summary",
        ),
    ] {
        let e = w.refused(tag, &w.amended, m, s);
        assert!(
            e.contains(what) && e.contains("the bound is 1048576"),
            "{tag}: {e}"
        );
    }
}

/// The manifest's five input pins are held to the amended registration: an amendment that moved
/// any of them after the export ran (r1-export held four to the pre-amendment draft, and never
/// compares the tokenizer's) is refused, naming the pointer and both sha256s.
#[test]
fn r1_amendment_check_holds_the_manifests_input_pins_to_the_amended_registration() {
    let w = amend_world("amend-input-pins");
    let mut accepted = Vec::new();
    for (p, _) in MANIFEST_INPUT_PINS {
        let was = w
            .amended
            .pointer(p)
            .and_then(Value::as_str)
            .expect("filled")
            .to_owned();
        let now = sha256_hex(format!("moved {p}").as_bytes());
        match w.check(p, &w.with(p, Some(json!(now))), &w.manifest, &w.summary) {
            Ok(_) => accepted.push(p),
            Err(e) => assert!(
                e.contains("the export manifest")
                    && e.contains(p)
                    && e.contains(&now)
                    && e.contains(&was),
                "{p}: {e}"
            ),
        }
    }
    assert!(
        accepted.is_empty(),
        "accepted with a moved input pin: {accepted:?}"
    );
}
