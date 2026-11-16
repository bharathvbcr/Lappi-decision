//! `qd-heads` end to end on a synthetic build root: the gate admits it, the loader joins rows to
//! features, every slot's full grid is fit, head files and the report are written read-only,
//! and the rows name what was written. Nothing here reads a real cache, row or label.
#![cfg(target_os = "macos")]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_heads::gate::{Arm, Inputs, admit};
use qd_heads::load::load;
use qd_heads::run::{Ctx, run_slot};
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career;
use qd_span_extract::posting;
use serde_json::{Value, json};

const D: usize = 6;
const BIN1: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const BIN2: &str = "2222222222222222222222222222222222222222222222222222222222222222";

/// A deterministic feature for class `c` of a slot with `k` options: class signal plus noise.
fn feature(c: usize, k: usize, i: usize) -> Vec<f32> {
    (0..D)
        .map(|j| {
            let signal = if j % k == c { 2.0 } else { 0.0 };
            let noise = (((i * 31 + j * 17 + c * 7) % 97) as f32 / 97.0) - 0.5;
            signal + noise
        })
        .collect()
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn sha(path: &Path) -> String {
    sha256_hex(&std::fs::read(path).unwrap())
}

/// Write a posting cache with a j4 block, an index and a report. Returns (layout sha, report sha).
fn cache(
    dir: &Path,
    vectors: &[Vec<f32>],
    index: &[(String, usize, usize)],
    j4: Value,
) -> (String, String) {
    let ids: Vec<String> = (0..vectors.len())
        .map(|i| format!("sha256:{i:064x}"))
        .collect();
    let rows: Vec<(&str, &[f32], [usize; 4])> = ids
        .iter()
        .zip(vectors)
        .map(|(id, v)| (id.as_str(), v.as_slice(), [0usize; 4]))
        .collect();
    posting::write(dir, D, &rows).unwrap();
    let mut layout: Value =
        serde_json::from_slice(&std::fs::read(dir.join("layout.json")).unwrap()).unwrap();
    layout["j4"] = j4;
    write(&dir.join("layout.json"), format!("{layout}\n").as_bytes());
    let text: String = index
        .iter()
        .map(|(s, l, f)| {
            format!(
                "{}\n",
                json!({"source": s, "line": l, "feature": f, "byte_cut": false, "token_cut": false})
            )
        })
        .collect();
    write(&dir.join("index.jsonl"), text.as_bytes());
    write(
        &dir.join("report.json"),
        format!("{}\n", json!({"format": "qd-j4-posting-features.v1"})).as_bytes(),
    );
    (sha(&dir.join("layout.json")), sha(&dir.join("report.json")))
}

fn counts() -> Value {
    json!({"distinct_token_cut": 0, "distinct_byte_cut": 0, "longest_full_tokens": 10})
}

struct World {
    root: PathBuf,
    build: PathBuf,
    ledger: PathBuf,
    prereg: PathBuf,
}

impl Drop for World {
    fn drop(&mut self) {
        let _ = std::process::Command::new("chmod")
            .args(["-R", "u+w"])
            .arg(&self.root)
            .status();
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// The whole synthetic world. `bad_label` puts one label that is not a fixture option into the
/// agreed pool.
fn world(name: &str, bad_label: bool) -> World {
    let root = std::env::temp_dir().join(format!("qd-heads-fit-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let repo = root.join("repo");
    let build = repo.join("build/b");
    let fixture = synth_career::fixture().unwrap();

    // Pools: every slot, every option, a few rows, in all three pools. Each row its own feature.
    let mut train_vecs = Vec::new();
    let mut train_index = Vec::new();
    let mut pool_report = json!({"format": "qd-job-pool.v2", "pools": {}});
    let mut pool_shas = serde_json::Map::new();
    for pool in ["agreed", "sonnet_single", "d1_single"] {
        let mut lines = String::new();
        let mut n = 0usize;
        for spec in &fixture {
            let k = spec.options.len();
            for (c, opt) in spec.options.iter().enumerate() {
                for r in 0..3 {
                    n += 1;
                    let key = format!("key-{}-{c}-{r}", spec.slot);
                    let label = if bad_label && n == 1 {
                        "NOT_AN_OPTION_XYZ"
                    } else {
                        opt
                    };
                    lines.push_str(&format!(
                        "{}\n",
                        json!({"slot": spec.slot, "label": label, "weight": 1.0, "posting_key": key,
                               "row_version_sha256": format!("v-{key}")})
                    ));
                    train_index.push((format!("{pool}/rows.jsonl"), n, train_vecs.len()));
                    train_vecs.push(feature(c, k, n));
                }
            }
        }
        let path = build.join(format!("pool-v2/{pool}/rows.jsonl"));
        write(&path, lines.as_bytes());
        let s = sha(&path);
        pool_report["pools"][pool] = json!({"files": {"rows.jsonl": {"sha256": s}},
            "slots": {"role_fit": {"redaction_changed": 0, "refused_by_kind": {}}}});
        pool_shas.insert(format!("{pool}/rows.jsonl"), json!(s));
    }
    let pr = build.join("pool-v2/report.json");
    write(&pr, format!("{pool_report}\n").as_bytes());
    let pool_report_sha = sha(&pr);

    // Floor: every (slot, option), a few distinct rows each, one feature per line.
    let mut floor_lines = String::new();
    let mut floor_vecs = Vec::new();
    let mut floor_index = Vec::new();
    for spec in &fixture {
        let k = spec.options.len();
        for (c, opt) in spec.options.iter().enumerate() {
            for r in 0..2 {
                floor_lines.push_str(&format!(
                    "{}\n",
                    json!({"slot": spec.slot, "class": opt, "class_index": c, "context": format!("synthetic {r}")})
                ));
                floor_index.push((
                    "rows.jsonl".to_owned(),
                    floor_vecs.len() + 1,
                    floor_vecs.len(),
                ));
                floor_vecs.push(feature(c, k, 500 + floor_vecs.len()));
            }
        }
    }
    let fr = build.join("floor/rows.jsonl");
    write(&fr, floor_lines.as_bytes());
    let floor_rows_sha = sha(&fr);
    let floor_report = build.join("floor/report.json");
    write(
        &floor_report,
        format!("{}\n", json!({"format": synth_career_floor_format(), "files": {"rows.jsonl": {"sha256": floor_rows_sha}}})).as_bytes(),
    );
    let floor_report_sha = sha(&floor_report);

    // Val: lines with a Sonnet reading on every slot, a few per option.
    let mut val_lines = String::new();
    let mut val_vecs = Vec::new();
    let mut val_index = Vec::new();
    for i in 0..30 {
        let mut slots = serde_json::Map::new();
        for spec in &fixture {
            slots.insert(
                spec.slot.clone(),
                json!(spec.options[i % spec.options.len()]),
            );
        }
        val_lines.push_str(&format!(
            "{}\n",
            json!({"uniform_sample": true, "readers": [{"tier": "sonnet", "source": "teacher_store", "slots": slots}]})
        ));
        val_index.push(("val.jsonl".to_owned(), i + 1, i));
        // One shared feature per val line: use the role_fit class signal.
        val_vecs.push(feature(
            i % fixture[0].options.len(),
            fixture[0].options.len(),
            900 + i,
        ));
    }
    let vl = build.join("pairs/val.jsonl");
    write(&vl, val_lines.as_bytes());
    let pairs_report = build.join("pairs/report.json");
    write(
        &pairs_report,
        format!(
            "{}\n",
            json!({"format": "qd-job-pairs.v2", "files": {"val.jsonl": {"sha256": sha(&vl)}}})
        )
        .as_bytes(),
    );
    let pairs_report_sha = sha(&pairs_report);

    let feats = build.join("features/0.8b");
    let (tl, trp) = cache(
        &feats.join("train"),
        &train_vecs,
        &train_index,
        json!({"split": "train", "source": "real", "report_sha256": pool_report_sha,
               "inputs": pool_shas, "counts": counts()}),
    );
    let (vlay, vrp) = cache(
        &feats.join("val"),
        &val_vecs,
        &val_index,
        json!({"split": "val", "source": "real", "report_sha256": pairs_report_sha,
               "inputs": {}, "counts": counts()}),
    );
    let (fl, frp) = cache(
        &feats.join("floor"),
        &floor_vecs,
        &floor_index,
        json!({"split": "train", "source": "synthetic", "report_sha256": floor_report_sha,
               "inputs": {"rows.jsonl": floor_rows_sha}, "counts": counts()}),
    );
    let feat_row =
        |kind: &str, split: &str, source: &str, role: &str, l: &str, r: &str, bin: &str| {
            json!({"kind": kind, "split": split, "identity": {"source": source},
               "report_path": format!("build/b/features/0.8b/{role}/report.json"),
               "report_sha256": r, "layout_sha256": l, "build": {"binary_sha256": bin}})
        };
    let rows = [
        json!({"kind": "job-model-j4-heldout-redaction", "report_sha256": format!("c43f92aa{}", "0".repeat(56))}),
        feat_row(
            "job-model-j4-features-0.8b",
            "train",
            "real",
            "train",
            &tl,
            &trp,
            BIN1,
        ),
        feat_row(
            "job-model-j4-features-0.8b",
            "val",
            "real",
            "val",
            &vlay,
            &vrp,
            BIN1,
        ),
        feat_row(
            "job-model-j4-features-floor-0.8b",
            "train",
            "synthetic",
            "floor",
            &fl,
            &frp,
            BIN2,
        ),
        json!({"kind": "job-model-j4-synthetic-floor", "report_sha256": floor_report_sha,
               "rows_jsonl_sha256": floor_rows_sha, "rows": floor_vecs.len(),
               "build": {"qd_span_extract_sha256": BIN2},
               "decontamination_note": "floor not scanned against val/test", "header_share_per_slot": {}}),
        json!({"kind": "job-model-j4-binary-bridge-0.8b", "verdict": "equal", "compared_files": 11,
               "equal_files": 11, "binaries": {"b2": BIN2, "cb35302e": BIN1}}),
        json!({"kind": "job-model-j4-ready-supplement-0.8b", "verdict": {"verdict": "pass"},
               "build": {"binary_sha256": BIN1},
               "ours": {"supplement_draw": {"longest_selected": 100, "at_4096_selected": 0}}}),
    ];
    let ledger = repo.join("ledger/job-model-j4-2026-11-13.jsonl");
    write(
        &ledger,
        rows.iter()
            .map(|r| format!("{r}\n"))
            .collect::<String>()
            .as_bytes(),
    );
    write(
        &repo.join("ledger/job-model-j2-2026-11-11.jsonl"),
        format!(
            "{}\n",
            json!({"kind": "job-model-j2-pairs", "report_sha256": pairs_report_sha})
        )
        .as_bytes(),
    );
    let prereg = repo.join("campaign/prereg.json");
    write(
        &prereg,
        format!(
            "{}\n",
            json!({
                "amendment_2026_11_14_j4_cap_parity": {"rows": {"pins": {"report_json_sha256": "c".repeat(64)}}},
                "amendment_2026_11_13_j4_answers_and_pins": {"pins": {"pool_report_sha256": pool_report_sha,
                    "agreed_rows_sha256": pool_shas["agreed/rows.jsonl"],
                    "sonnet_single_rows_sha256": pool_shas["sonnet_single/rows.jsonl"],
                    "d1_single_rows_sha256": pool_shas["d1_single/rows.jsonl"]}}
            })
        )
        .as_bytes(),
    );
    World {
        root,
        build,
        ledger,
        prereg,
    }
}

fn synth_career_floor_format() -> &'static str {
    qd_prep::job_floor::FORMAT
}

fn admitted(w: &World, arm: Arm) -> qd_heads::gate::Admitted {
    admit(&Inputs {
        build_root: &w.build,
        ledger: &w.ledger,
        prereg: &w.prereg,
        base: "0.8b",
        arm,
    })
    .unwrap_or_else(|r| panic!("{r}"))
}

#[test]
fn an_arm_fits_every_slot_and_writes_read_only_heads_and_rows() {
    let w = world("fit", false);
    let adm = admitted(&w, Arm::C);
    let loaded = load(&adm).unwrap();
    assert_eq!(loaded.slots.len(), 4);
    let out = w.root.join("heads");
    let ctx = Ctx {
        adm: &adm,
        ledger: &w.ledger,
        out: &out,
        trainer_sha256: "f".repeat(64),
        code_commit: "test".into(),
        threads: 2,
    };
    let slot = &loaded.slots[0];
    assert_eq!(
        slot.n_real,
        slot.n_options * 3,
        "three agreed rows per option"
    );
    assert_eq!(slot.n_floor, slot.n_options * 2);
    assert_eq!(slot.val_refs.len(), 30);
    let rows = run_slot(&ctx, slot, loaded.hidden, &Value::Null).unwrap();
    let kinds: Vec<&str> = rows.iter().filter_map(|r| r["kind"].as_str()).collect();
    assert_eq!(kinds.first(), Some(&"job-model-j4-head-fits-0.8b"));
    assert_eq!(kinds.last(), Some(&"job-model-j4-head-selection-0.8b"));
    let dir = out.join("0.8b/c").join(&slot.slot);
    assert!(dir.is_dir() && !PathBuf::from(format!("{}.partial", dir.display())).exists());
    let report = dir.join("report.json");
    assert_eq!(rows.last().unwrap()["report_sha256"], sha(&report).as_str());
    let fits = rows[0]["fits"].as_array().unwrap();
    assert!(fits.len() >= 24, "the registered grid of 24 configurations");
    for f in fits {
        for s in f["seeds"].as_array().unwrap() {
            if let Some(h) = s["head_sha256"].as_str().filter(|h| !h.is_empty()) {
                let file = std::fs::read_dir(&dir)
                    .unwrap()
                    .map(|e| e.unwrap().path())
                    .find(|p| p.extension().is_some_and(|e| e == "safetensors") && sha(p) == h);
                let file = file.expect("each head sha names a file in the slot directory");
                assert_eq!(
                    std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
                    0o444
                );
            }
        }
    }
    // Linear fits are seed-independent: the three seeds' objectives agree exactly.
    let lin = fits
        .iter()
        .find(|f| f["config"]["family"] == "linear")
        .unwrap();
    let objs: Vec<&Value> = lin["seeds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| &s["objective"])
        .collect();
    assert!(objs.windows(2).all(|p| p[0] == p[1]));
    // A rerun into a finished slot refuses at the partial path only if one exists; the finished
    // directory itself is left to the CLI's skip check.
    std::fs::create_dir_all(format!("{}.partial", dir.display())).unwrap();
    assert!(run_slot(&ctx, slot, loaded.hidden, &Value::Null).is_err());
}

#[test]
fn matched_rows_control_keeps_only_keys_with_a_d1_row() {
    let w = world("matched", false);
    let adm = admitted(&w, Arm::MatchedRowsControl);
    let loaded = load(&adm).unwrap();
    for s in &loaded.slots {
        let (kept, left) = s.matched.unwrap();
        assert_eq!(
            (kept, left),
            (s.n_real, 0),
            "every synthetic sonnet key has a d1 row"
        );
    }
    let synth = admitted(&w, Arm::CSynth);
    let l = load(&synth).unwrap();
    assert!(l.slots.iter().all(|s| s.n_real == 0 && s.n_floor > 0));
}

#[test]
fn a_label_outside_the_fixture_refuses_without_naming_it() {
    let w = world("badlabel", true);
    let adm = admitted(&w, Arm::C);
    let err = load(&adm).err().expect("refused");
    assert!(err.contains("agreed/rows.jsonl line 1"), "{err}");
    assert!(
        !err.contains("NOT_AN_OPTION_XYZ"),
        "the error must not echo the label"
    );
}

#[test]
fn the_binn_export_is_c_or_c_synth_read_only_written_once_and_the_heads_standardisation() {
    use qd_train::posting_head::data::{Outputs, Standardizer, Weighting, class_weights};
    let w = world("binn", false);
    let out = w.root.join("binn");
    // c_synth: floor rows only and no val file.
    let synth = admitted(&w, Arm::CSynth);
    let ls = load(&synth).unwrap();
    for s in &ls.slots {
        let dir = qd_heads::run::binn_export(&synth, s, ls.hidden, &out).unwrap();
        assert_eq!(dir, out.join("0.8b/c_synth").join(&s.slot));
        for name in ["val.f32", "val.raw.f32", "val.refs.u32"] {
            assert!(!dir.join(name).exists(), "{name}");
        }
        let meta: Value =
            serde_json::from_slice(&std::fs::read(dir.join("meta.json")).unwrap()).unwrap();
        assert_eq!(meta["n_val"], 0);
        assert_eq!(meta["rows_real"], 0);
        assert_eq!(meta["n_train"], s.n_floor);
        assert!(qd_heads::run::binn_export(&synth, s, ls.hidden, &out).is_err());
    }
    // c: train and val, bytes equal to the heads' standardiser and class weights.
    let adm = admitted(&w, Arm::C);
    let loaded = load(&adm).unwrap();
    let slot = &loaded.slots[0];
    let dir = qd_heads::run::binn_export(&adm, slot, loaded.hidden, &out).unwrap();
    let meta: Value =
        serde_json::from_slice(&std::fs::read(dir.join("meta.json")).unwrap()).unwrap();
    assert_eq!(meta["format"], "qd-j4-binn-export.v1");
    let mut names: Vec<&String> = meta["files"].as_object().unwrap().keys().collect();
    names.sort();
    assert_eq!(
        names,
        [
            "class_weights_inverse.f64",
            "mean.f64",
            "std.f64",
            "train.f32",
            "train.y.u32",
            "val.f32",
            "val.raw.f32",
            "val.refs.u32"
        ]
    );
    for (name, want) in meta["files"].as_object().unwrap() {
        assert_eq!(sha(&dir.join(name)), want.as_str().unwrap(), "{name}");
        let mode = std::fs::metadata(dir.join(name))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o444, "{name}");
    }
    let st = Standardizer::fit(&slot.x, loaded.hidden).unwrap();
    let le32 =
        |v: Vec<f64>| -> Vec<u8> { v.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect() };
    assert_eq!(
        std::fs::read(dir.join("train.f32")).unwrap(),
        le32(st.apply(&slot.x).unwrap())
    );
    assert_eq!(
        std::fs::read(dir.join("val.f32")).unwrap(),
        le32(st.apply(&slot.val_x).unwrap())
    );
    let raw: Vec<u8> = slot.val_x.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(std::fs::read(dir.join("val.raw.f32")).unwrap(), raw);
    let (outputs, y) = Outputs::from_labels(&slot.labels, slot.n_options).unwrap();
    let cw = class_weights(&y, outputs.options.len(), Weighting::InverseFrequency).unwrap();
    let cw_bytes: Vec<u8> = cw.iter().flat_map(|x| x.to_le_bytes()).collect();
    assert_eq!(
        std::fs::read(dir.join("class_weights_inverse.f64")).unwrap(),
        cw_bytes
    );
    let refs: Vec<u8> = slot
        .val_refs
        .iter()
        .flat_map(|&r| (r as u32).to_le_bytes())
        .collect();
    assert_eq!(std::fs::read(dir.join("val.refs.u32")).unwrap(), refs);
    assert_eq!(meta["n_train"], slot.n_real + slot.n_floor);
    assert_eq!(meta["n_val"], slot.val_refs.len());
    assert!(qd_heads::run::binn_export(&adm, slot, loaded.hidden, &out).is_err());
    // Any other arm refuses.
    let cprime = admitted(&w, Arm::CPrime);
    let l2 = load(&cprime).unwrap();
    let err = qd_heads::run::binn_export(&cprime, &l2.slots[0], l2.hidden, &w.root.join("b2"))
        .expect_err("refused");
    assert!(err.contains("c_prime"), "{err}");
    assert!(!w.root.join("b2").exists());
}

#[test]
fn the_crosscheck_export_is_arm_c_role_fit_only_written_once_and_read_only() {
    let w = world("xcheck", false);
    let adm = admitted(&w, Arm::C);
    let loaded = load(&adm).unwrap();
    let out = w.root.join("heads");
    let role = loaded.slots.iter().find(|s| s.slot == "role_fit").unwrap();
    let other = loaded.slots.iter().find(|s| s.slot != "role_fit").unwrap();
    assert!(qd_heads::run::crosscheck_export(&adm, other, loaded.hidden, &out, 2).is_err());
    let dir = qd_heads::run::crosscheck_export(&adm, role, loaded.hidden, &out, 2).unwrap();
    let meta: Value =
        serde_json::from_slice(&std::fs::read(dir.join("meta.json")).unwrap()).unwrap();
    for (name, want) in meta["files"].as_object().unwrap() {
        assert_eq!(sha(&dir.join(name)), want.as_str().unwrap(), "{name}");
        let mode = std::fs::metadata(dir.join(name))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o444);
    }
    assert_eq!(meta["n"], role.n_real + role.n_floor);
    assert!(qd_heads::run::crosscheck_export(&adm, role, loaded.hidden, &out, 2).is_err());
    let cprime = admitted(&w, Arm::CPrime);
    let l2 = load(&cprime).unwrap();
    let r2 = l2.slots.iter().find(|s| s.slot == "role_fit").unwrap();
    assert!(
        qd_heads::run::crosscheck_export(&cprime, r2, l2.hidden, &w.root.join("h2"), 2).is_err()
    );
}
