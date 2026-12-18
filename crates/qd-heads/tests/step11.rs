//! Step 11 (`amendment_2026_11_15_j4_step_11`; Fable's rulings of 2026-11-15) on synthetic
//! worlds: head files read back and applied as trained, the head-file label, the head freeze's val
//! proof (bit-equal or refused), the manifest, held-out features, and every read-once scoring pass
//! with its refusals. No Qwen file and no real row is read.
#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use qd_heads::floors;
use qd_heads::gate::Arm;
use qd_heads::head_apply::Head;
use qd_heads::heldout::{
    self, FeatureInputs, LedgerLine, MANIFEST_KIND, ValSlot, bridge_kind, clean_checkout,
    features_kind, head_frozen_kind, label_of, ledger_lines, manifest_row, prove_slot,
};
use qd_heads::run::{Family, grid};
use qd_heads::score::{self, COMPARATORS_KIND, SCORES_KIND, ScoreInputs, Target};
use qd_heads::zero_shot;
use qd_prep::sha256::sha256_hex;
use qd_prep::synth_career::{self, Spec};
use qd_train::posting_head::data::Standardizer;
use qd_train::posting_head::head_file::{self, HeadTensors};
use qd_train::posting_head::linear;
use qd_train::posting_head::metrics::{argmax, macro_f1};
use qd_train::posting_head::mlp::{self, Params};
use serde_json::{Value, json};

const EXE: &str = "abababababababababababababababababababababababababababababababab";
const PREFIX: &str = "model.language_model.";
const HIDDEN: usize = 4;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("qd-heads-step11-{}-{name}", std::process::id()));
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

fn mode(path: &Path) -> u32 {
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

fn specs() -> Vec<Spec> {
    synth_career::fixture().unwrap()
}

fn meta(options: &[usize]) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    m.insert(
        "options".to_owned(),
        serde_json::to_string(options).unwrap(),
    );
    m
}

fn identity_st(d: usize) -> Standardizer {
    Standardizer {
        mean: vec![0.0; d],
        std: vec![1.0; d],
    }
}

/// A linear head over `d` features: logit c = (c + 1) * x[c % d] + 0.1 c.
fn linear_head(path: &Path, d: usize, options: &[usize], st: &Standardizer) -> String {
    let k = options.len();
    let mut w = vec![0.0; k * d];
    for c in 0..k {
        w[c * d + c % d] = (c + 1) as f64;
    }
    let b: Vec<f64> = (0..k).map(|c| 0.1 * c as f64).collect();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    head_file::write(
        path,
        &HeadTensors::Linear { w: &w, b: &b, k },
        st,
        &meta(options),
    )
    .unwrap()
}

#[test]
fn head_files_read_back_and_apply_exactly_as_the_trainer_does() {
    let d = scratch("heads");
    let x: Vec<f32> = (0..15).map(|i| (i as f32 * 0.37).sin()).collect();
    let st = Standardizer::fit(&x, 3).unwrap();
    let options = [0usize, 2];
    let lp = d.join("linear.safetensors");
    let lsha = linear_head(&lp, 3, &options, &st);
    let (h, got) = Head::read(&lp, 3).unwrap();
    assert_eq!(got, lsha);
    assert_eq!(h.options, options);
    let mut w = vec![0.0; 6];
    w[0] = 1.0;
    w[3 + 1] = 2.0;
    let want = linear::logits(&st.apply(&x).unwrap(), 3, &w, &[0.0, 0.1]);
    assert_eq!(h.logits(&x).unwrap(), want);

    let p = Params {
        d: 3,
        h: 2,
        k: 2,
        w1: vec![0.5, -0.25, 1.0, 0.75, 0.1, -0.3],
        b1: vec![0.01, -0.02],
        w2: vec![1.5, -0.5, 0.25, 2.0],
        b2: vec![0.0, 0.3],
    };
    let mp = d.join("mlp.safetensors");
    head_file::write(&mp, &HeadTensors::Mlp(&p), &st, &meta(&options)).unwrap();
    let (m, _) = Head::read(&mp, 3).unwrap();
    let x32: Vec<f32> = st.apply(&x).unwrap().iter().map(|&v| v as f32).collect();
    let want: Vec<Vec<f64>> = x32
        .as_chunks::<3>()
        .0
        .iter()
        .map(|r| mlp::forward(&p, r).iter().map(|&v| f64::from(v)).collect())
        .collect();
    assert_eq!(m.logits(&x).unwrap(), want);

    // Options metadata that is not ascending, or names an option outside the slot, refuses.
    for bad in [vec![2usize, 0], vec![0, 3]] {
        let bp = d.join(format!("bad-{}.safetensors", bad[1]));
        linear_head(&bp, 3, &bad, &st);
        let Err(e) = Head::read(&bp, 3) else {
            panic!("bad options metadata was read");
        };
        assert!(e.contains("options"), "{e}");
    }
}

#[test]
fn the_head_file_label_is_the_trainers() {
    let mut configs = grid();
    for c in grid() {
        configs.push(qd_heads::run::Config { l2: 10.0, ..c });
        configs.push(qd_heads::run::Config { l2: 1e-6, ..c });
    }
    for c in configs {
        let mut v = json!({"l2": c.l2, "weighting": c.weighting.name()});
        match c.family {
            Family::Linear => v["family"] = json!("linear"),
            Family::Mlp { lr } => {
                v["family"] = json!("mlp");
                v["lr"] = json!(lr);
            }
        }
        assert_eq!(label_of(&v).unwrap(), c.label());
    }
    assert!(label_of(&json!({"family": "tree", "l2": 1.0, "weighting": "none"})).is_err());
}

struct ProofWorld {
    selection: LedgerLine,
    fits: Value,
    x: Vec<f32>,
    refs: Vec<usize>,
}

fn proof_world(d: &Path) -> ProofWorld {
    let x: Vec<f32> = (0..24).map(|i| ((i * 7 % 11) as f32) - 5.0).collect();
    let refs = vec![0, 1, 2, 1, 0, 2];
    let options = [0usize, 1, 2];
    let st = identity_st(4);
    let selected = json!({"family": "linear", "l2": 0.01, "weighting": "none"});
    let label = label_of(&selected).unwrap();
    let dir = d.join("heads").join("2b").join("c").join("role_fit");
    let mut per_seed = Vec::new();
    let mut fit_seeds = Vec::new();
    for s in 0..3u64 {
        let p = dir.join(format!("{label}_seed{s}.safetensors"));
        let h = linear_head(&p, 4, &options, &st);
        let (head, _) = Head::read(&p, 3).unwrap();
        let z = head.logits(&x).unwrap();
        let preds: Vec<usize> = z.iter().map(|r| options[argmax(r)]).collect();
        let f1 = macro_f1(&preds, &refs, 3).value;
        per_seed.push(
            json!({"seed": s, "head_sha256": h, "temperature": 1.5, "beta": 1.0 / 1.5,
                             "temperature_at_bound": false}),
        );
        fit_seeds.push(json!({"seed": s, "head_sha256": h, "val_macro_f1": f1}));
    }
    let report = dir.join("report.json");
    write(&report, b"{\"format\": \"qd-j4-head-report.v1\"}\n");
    let row = json!({"kind": "job-model-j4-head-selection-2b", "arm": "c", "base": "2b",
        "slot": "role_fit", "selected": selected, "per_seed": per_seed,
        "report_path": report, "report_sha256": sha(&report), "trainer_sha256": "t"});
    let line = row.to_string();
    ProofWorld {
        selection: LedgerLine {
            sha256: sha256_hex(line.as_bytes()),
            row,
        },
        fits: json!({"fits": [{"config": {"family": "mlp", "lr": 1e-3, "l2": 0.01, "weighting": "none"}, "seeds": []},
                              {"config": selected, "seeds": fit_seeds}]}),
        x,
        refs,
    }
}

#[test]
fn the_val_proof_is_bit_equal_or_refused() {
    let d = scratch("proof");
    let w = proof_world(&d);
    let val = ValSlot {
        slot: "role_fit",
        n_options: 3,
        x: &w.x,
        refs: &w.refs,
    };
    let e = prove_slot(&w.selection, &w.fits, &val).unwrap();
    assert_eq!(e["seeds"].as_array().unwrap().len(), 3);
    assert_eq!(e["selection_line_sha256"], w.selection.sha256);
    assert_eq!(e["seeds"][0]["beta"], 1.0 / 1.5);

    // One ulp off in a recorded F1 refuses.
    let mut fits = w.fits.clone();
    let f = fits["fits"][1]["seeds"][1]["val_macro_f1"]
        .as_f64()
        .unwrap();
    fits["fits"][1]["seeds"][1]["val_macro_f1"] = json!(f64::from_bits(f.to_bits() + 1));
    let err = prove_slot(&w.selection, &fits, &val).unwrap_err();
    assert!(
        err.contains("seed 1") && err.contains("not the fits row"),
        "{err}"
    );

    // A head file that differs from its row refuses.
    let mut sel = LedgerLine {
        sha256: w.selection.sha256.clone(),
        row: w.selection.row.clone(),
    };
    sel.row["per_seed"][2]["head_sha256"] = json!("0".repeat(64));
    assert!(prove_slot(&sel, &w.fits, &val).is_err());

    // Different val rows give a different F1 and refuse.
    let refs2 = vec![2, 2, 2, 2, 2, 2];
    let val2 = ValSlot {
        refs: &refs2,
        ..val
    };
    assert!(prove_slot(&w.selection, &w.fits, &val2).is_err());
}

fn ledger_file(path: &Path, rows: &[Value]) -> Vec<String> {
    let lines: Vec<String> = rows.iter().map(Value::to_string).collect();
    let body: String = lines.iter().map(|l| format!("{l}\n")).collect();
    write(path, body.as_bytes());
    lines.iter().map(|l| sha256_hex(l.as_bytes())).collect()
}

fn append(path: &Path, row: &Value) -> String {
    let line = row.to_string();
    let mut body = std::fs::read_to_string(path).unwrap();
    body.push_str(&line);
    body.push('\n');
    std::fs::write(path, body).unwrap();
    sha256_hex(line.as_bytes())
}

#[test]
fn the_manifest_lists_every_frozen_row_once() {
    let d = scratch("manifest");
    let ledger = d.join("ledger.jsonl");
    let mut rows = Vec::new();
    for base in heldout::BASES {
        for arm in heldout::HEAD_ARMS {
            rows.push(json!({"kind": head_frozen_kind(base), "arm": arm.name(), "base": base}));
        }
    }
    rows.push(json!({"kind": floors::FROZEN_KIND, "regex_floor": "not_run"}));
    rows.push(
        json!({"kind": heldout::ARM_B_NOT_RUN, "arm_b": "not_run", "encoder_signal": "not_run"}),
    );
    let shas = ledger_file(&ledger, &rows);
    // Arm d's frozen row is missing: refused.
    let lines = ledger_lines(&ledger).unwrap();
    assert!(
        manifest_row(&lines, EXE)
            .unwrap_err()
            .contains(zero_shot::FROZEN_KIND)
    );
    let d_sha = append(&ledger, &json!({"kind": zero_shot::FROZEN_KIND}));
    let lines = ledger_lines(&ledger).unwrap();
    assert_eq!(lines[0].sha256, shas[0]);
    let m = manifest_row(&lines, EXE).unwrap();
    assert_eq!(m["frozen"].as_array().unwrap().len(), 12);
    assert_eq!(m["not_run"].as_array().unwrap().len(), 3);
    append(&ledger, &m);
    let lines = ledger_lines(&ledger).unwrap();
    let man = &heldout::manifest(&lines).unwrap().row;
    let l = heldout::frozen_line(&lines, man, zero_shot::FROZEN_KIND, None).unwrap();
    assert_eq!(l.sha256, d_sha);
    assert!(heldout::frozen_line(&lines, man, &head_frozen_kind("2b"), Some("c")).is_ok());
    assert!(heldout::frozen_line(&lines, man, &head_frozen_kind("2b"), Some("b")).is_err());
    // Written once.
    assert!(manifest_row(&lines, EXE).is_err());
    // A second head-frozen row for one arm refuses a manifest.
    let d2 = scratch("manifest-dup");
    let l2 = d2.join("ledger.jsonl");
    let mut dup = rows.clone();
    dup.push(json!({"kind": head_frozen_kind("0.8b"), "arm": "c"}));
    dup.push(json!({"kind": zero_shot::FROZEN_KIND}));
    ledger_file(&l2, &dup);
    assert!(manifest_row(&ledger_lines(&l2).unwrap(), EXE).is_err());
}

// ---------------------------------------------------------------------------------------------
// The integrated world: held-out features and every scoring pass.

fn tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    vocab.insert("[UNK]".into(), json!(0));
    for (i, w) in ["Title", "Remote", "posting", "A", "B", "C"]
        .iter()
        .enumerate()
    {
        vocab.insert((*w).to_owned(), json!(i + 1));
    }
    json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
           "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
           "decoder": null,
           "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}})
    .to_string()
}

fn git_repo(dir: &Path) -> String {
    std::fs::create_dir_all(dir).unwrap();
    write(&dir.join("README"), b"pin\n");
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .current_dir(dir)
            .args([
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.invalid",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}");
    };
    git(&["init", "-q"]);
    git(&["add", "README"]);
    git(&["commit", "-q", "-m", "pin"]);
    clean_checkout(dir).unwrap()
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

/// A held-out line. Every slot has a Sonnet reading unless `no_reading`; line 2 of each set has
/// two d1 readers (ambiguous); Haiku covers role_fit only.
fn held_line(set: &str, i: usize, uniform: bool) -> String {
    let specs = specs();
    let slots: serde_json::Map<String, Value> = specs
        .iter()
        .map(|s| (s.slot.clone(), json!(s.options[i % s.options.len()])))
        .collect();
    let d1_slots: serde_json::Map<String, Value> = specs
        .iter()
        .map(|s| (s.slot.clone(), json!(s.options[(i + 1) % s.options.len()])))
        .collect();
    let mut readers = vec![
        json!({"model": "s", "tier": "sonnet", "source": "teacher_store", "batch": format!("b{}", i % 2),
               "seed": 7, "uniform_batch": uniform, "slots": slots, "lines": 1}),
        json!({"model": "d", "tier": "d1", "source": "ledger", "batch": null, "seed": null,
               "uniform_batch": false, "slots": d1_slots, "lines": 1}),
        json!({"model": "h", "tier": "haiku", "source": "teacher_store", "batch": "h", "seed": 1,
               "uniform_batch": false, "slots": {"role_fit": specs[0].options[0]}, "lines": 1}),
    ];
    if i == 2 {
        readers.push(
            json!({"model": "d", "tier": "d1", "source": "retriage_store",
            "batch": null, "seed": null, "uniform_batch": false, "slots": {}, "lines": 1}),
        );
    }
    let stratum = if set == "test_time" {
        if i.is_multiple_of(2) {
            "known_employer"
        } else {
            "new_employer"
        }
    } else {
        "test_employer"
    };
    format!(
        "{}\n",
        json!({"posting_key": format!("{set}-k{i}"), "task": "career.jd_triage", "split": set,
               "stratum": stratum, "row_version_sha256": "v",
               "title": format!("Title {i}"), "location": "Remote",
               "description": format!("posting {i} A B C"), "readers": readers,
               "uniform_sample": uniform, "in_b1": i.is_multiple_of(3)})
    )
}

struct World {
    build: PathBuf,
    ledger: PathBuf,
    j2: PathBuf,
    prereg: PathBuf,
    snap: qd_heads::arm_d::Snapshot,
    ojas: PathBuf,
    tessl: PathBuf,
}

const N_LINES: usize = 8;

fn val_line(i: usize) -> String {
    let specs = specs();
    let slots: serde_json::Map<String, Value> = specs
        .iter()
        .map(|s| (s.slot.clone(), json!(s.options[(i * 3) % s.options.len()])))
        .collect();
    format!(
        "{}\n",
        json!({"posting_key": format!("v{i}"), "task": "career.jd_triage", "split": "val",
               "title": "Title", "location": "Remote", "description": "posting",
               "readers": [{"tier": "sonnet", "source": "teacher_store", "batch": "b",
                            "seed": 1, "uniform_batch": true, "slots": slots}],
               "uniform_sample": i != 3, "stratum": "s"})
    )
}

fn agreed_rows() -> String {
    let specs = specs();
    let mut out = String::new();
    for s in &specs {
        for j in 0..5 {
            let label = &s.options[if j < 3 { 1 % s.options.len() } else { 0 }];
            out.push_str(&format!(
                "{}\n",
                json!({"slot": s.slot, "label": label, "weight": 1.0, "posting_key": format!("a{j}")})
            ));
        }
    }
    out
}

fn world(name: &str) -> World {
    let root = scratch(name);
    let build = root.join("build");
    // Not a LEGACY_UNCHAINED_LEDGERS name: the code under test appends here, and the writers refuse
    // every name in that closed table. The pinned J2 file keeps its name; src reads it by that name.
    let ledger = root.join("ledger").join("job-model-j4-fixture.jsonl");
    let j2 = ledger.with_file_name("job-model-j2-2026-11-11.jsonl");
    let specs = specs();

    // Held-out pairs: lines 1..=N per set; line 4 is not uniform-sample (not an eval line).
    let held = build.join("heldout").join("pairs");
    let mut clusters = String::new();
    for set in ["test_time", "test_employer"] {
        let body: String = (0..N_LINES).map(|i| held_line(set, i, i != 4)).collect();
        write(&held.join(format!("{set}.jsonl")), body.as_bytes());
        for i in 0..N_LINES {
            // Keys 0 and 1 share a cluster.
            let c = sha256_hex(format!("{set}-k{}", if i == 1 { 0 } else { i }).as_bytes());
            clusters.push_str(
                &json!({"posting_key": format!("{set}-k{i}"), "split": set, "cluster_id": c})
                    .to_string(),
            );
            clusters.push('\n');
        }
    }
    write(&held.join("heldout_owner.jsonl"), b"never read\n");
    write(&held.join("report.json"), b"{\"format\": \"held\"}\n");
    let cdir = build.join("heldout").join("clusters");
    write(&cdir.join("clusters.jsonl"), clusters.as_bytes());
    write(
        &cdir.join("report.json"),
        json!({"format": "qd-job-clusters.v1", "reproduced": {"placements_sha256": "p"},
               "clusters_jsonl_sha256": sha256_hex(clusters.as_bytes())})
        .to_string()
        .as_bytes(),
    );

    // Val pairs and the pool (arm a's val proof and majority).
    let val: String = (0..10).map(val_line).collect();
    write(&build.join("pairs").join("val.jsonl"), val.as_bytes());
    write(
        &build.join("pairs").join("report.json"),
        json!({"format": "qd-job-pairs.v2",
               "files": {"val.jsonl": {"sha256": sha(&build.join("pairs").join("val.jsonl"))}}})
        .to_string()
        .as_bytes(),
    );
    let pool = build.join("pool-v2");
    let agreed = agreed_rows();
    let mut pools = serde_json::Map::new();
    for p in ["agreed", "sonnet_single", "d1_single"] {
        let body = if p == "agreed" {
            agreed.clone()
        } else {
            String::new()
        };
        write(&pool.join(p).join("rows.jsonl"), body.as_bytes());
        pools.insert(
            p.to_owned(),
            json!({"files": {"rows.jsonl": {"sha256": sha256_hex(body.as_bytes())}}}),
        );
    }
    write(
        &pool.join("report.json"),
        json!({"format": "qd-job-pool.v2", "pools": pools})
            .to_string()
            .as_bytes(),
    );
    let prereg = root.join("campaign").join("job-model-preregistered.json");
    write(
        &prereg,
        json!({"amendment_2026_11_13_j4_answers_and_pins": {"pins": {
            "pool_report_sha256": sha(&pool.join("report.json")),
            "agreed_rows_sha256": sha256_hex(agreed.as_bytes())}}})
        .to_string()
        .as_bytes(),
    );
    write(
        &j2,
        format!(
            "{}\n",
            json!({"kind": "job-model-j2-pairs",
                "report_sha256": sha(&build.join("pairs").join("report.json")),
                "held_report_sha256": sha(&held.join("report.json")),
                "files_heldout": {
                    "test_time.jsonl": {"sha256": sha(&held.join("test_time.jsonl"))},
                    "test_employer.jsonl": {"sha256": sha(&held.join("test_employer.jsonl"))}}})
        )
        .as_bytes(),
    );

    // Snapshot, checkouts.
    let sdir = root.join("snapshot");
    write(&sdir.join("config.json"), b"{}");
    write(&sdir.join("tokenizer.json"), tokenizer_json().as_bytes());
    write(
        &sdir.join("model.safetensors-00001-of-00001.safetensors"),
        b"weights",
    );
    let snap = qd_heads::arm_d::Snapshot::in_dir(&sdir);
    let ojas = root.join("ojas");
    let tessl = root.join("tessl");
    let oh = git_repo(&ojas);
    let th = git_repo(&tessl);

    // Arm a: val report and rows (from the registered majority) and its frozen row.
    let val_eval = zero_shot::eval_lines("val.jsonl", val.as_bytes(), &specs).unwrap();
    let agreed_v: Vec<Value> = agreed
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let mut a_slots = serde_json::Map::new();
    let mut a_rows = Vec::new();
    let mut temps = serde_json::Map::new();
    for s in &specs {
        let m = floors::majority(&agreed_v, s).unwrap();
        a_slots.insert(
            s.slot.clone(),
            json!({"majority_option": m.index, "outputs": m.outputs, "agreed_counts": m.counts}),
        );
        let refs: Vec<usize> = val_eval
            .iter()
            .filter_map(|l| l.refs.get(&s.slot).copied())
            .collect();
        let f1 = macro_f1(&vec![m.index; refs.len()], &refs, s.options.len()).value;
        a_rows.push(
            json!({"kind": floors::VAL_KIND, "slot": s.slot, "val_macro_f1": f1,
                           "val_rows": refs.len(), "binary_sha256": "4cbb"}),
        );
        temps.insert(s.slot.clone(), json!({"t": 2.0, "beta": 0.5}));
    }
    let a_report = build.join("arm-a").join("val").join("report.json");
    write(&a_report, json!({"slots": a_slots}).to_string().as_bytes());

    // Arm c heads at 2B: linear, identity standardisation, every slot, three seeds, with the
    // selection and fits rows the trainer writes; frozen below by `freeze_heads` itself.
    let val_x: Vec<f32> = (0..24).map(|i| ((i * 5 % 9) as f32) - 4.0).collect();
    let selected = json!({"family": "linear", "l2": 0.01, "weighting": "none"});
    let mut trainer_rows = Vec::new();
    for s in &specs {
        let options: Vec<usize> = (0..s.options.len()).collect();
        let refs: Vec<usize> = (0..6).map(|i| i % s.options.len()).collect();
        let dir = build.join("heads").join("2b").join("c").join(&s.slot);
        let mut per_seed = Vec::new();
        let mut fit_seeds = Vec::new();
        for seed in 0..3u64 {
            let p = dir.join(format!(
                "{}_seed{seed}.safetensors",
                label_of(&selected).unwrap()
            ));
            let h = linear_head(&p, HIDDEN, &options, &identity_st(HIDDEN));
            let (head, _) = Head::read(&p, s.options.len()).unwrap();
            let preds: Vec<usize> = head
                .logits(&val_x)
                .unwrap()
                .iter()
                .map(|z| options[argmax(z)])
                .collect();
            let f1 = macro_f1(&preds, &refs, s.options.len()).value;
            per_seed.push(json!({"seed": seed, "head_sha256": h, "temperature": 1.25,
                                 "beta": 0.8, "temperature_at_bound": false}));
            fit_seeds.push(json!({"seed": seed, "head_sha256": h, "val_macro_f1": f1}));
        }
        let report = dir.join("report.json");
        write(
            &report,
            b"{\"format\": \"qd-j4-head-report.v1\", \"per_seed\": []}\n",
        );
        trainer_rows.push(
            json!({"kind": "job-model-j4-head-fits-2b", "arm": "c", "base": "2b",
            "slot": s.slot, "fits": [{"config": selected, "seeds": fit_seeds}]}),
        );
        trainer_rows.push(json!({"kind": "job-model-j4-head-selection-2b", "arm": "c",
            "base": "2b", "slot": s.slot, "selected": selected, "per_seed": per_seed,
            "report_path": report, "report_sha256": sha(&report), "trainer_sha256": "trainer"}));
    }

    // Arm d: test logits for every eval line of both sets.
    let mut d_slots = serde_json::Map::new();
    for s in &specs {
        let k = s.options.len();
        let mut rows = Vec::new();
        for set in ["test_time", "test_employer"] {
            for i in 0..N_LINES {
                if i == 4 {
                    continue;
                }
                let z: Vec<f64> = (0..k).map(|c| ((c + i) % k) as f64 * 0.5).collect();
                rows.push(json!({"source": format!("{set}.jsonl"), "line": i + 1, "logits": z}));
            }
        }
        d_slots.insert(s.slot.clone(), json!({"rows": rows}));
    }
    let d_logits = build
        .join("arm-d")
        .join("2b")
        .join("test")
        .join("logits.json");
    write(
        &d_logits,
        json!({"context_branch": "bare_unverified", "slots": d_slots})
            .to_string()
            .as_bytes(),
    );
    let d_temps: serde_json::Map<String, Value> = specs
        .iter()
        .map(|s| (s.slot.clone(), json!({"t": 1.25, "beta": 0.8})))
        .collect();

    let mut rows = vec![
        json!({"kind": "job-model-j4-ready-supplement-2b", "verdict": {"verdict": "pass"}}),
        json!({"kind": "job-model-j4-cap-parity-2b", "cap_parity": "pass"}),
        json!({"kind": "job-model-j4-features-2b", "split": "val",
               "identity": {"weights_sha256": sha(&snap.weights), "config_sha256": sha(&snap.config),
                            "tokenizer_sha256": sha(&snap.tokenizer), "tower_prefix": PREFIX,
                            "ojas_head": oh, "tessl_head": th},
               "build": {"binary_sha256": "b2"}}),
        json!({"kind": bridge_kind("2b"), "verdict": "equal", "binary_sha256": EXE}),
    ];
    rows.extend(a_rows);
    rows.extend(specs.iter().map(|_| {
        json!({"kind": zero_shot::TEST_KIND, "binary_sha256": EXE,
               "logits_sha256": sha(&d_logits)})
    }));
    rows.extend(trainer_rows);
    let frozen_a = json!({"kind": floors::FROZEN_KIND, "temperatures": temps,
                          "report_sha256": sha(&a_report), "regex_floor": "not_run"});
    let frozen_d = json!({"kind": zero_shot::FROZEN_KIND, "binary_sha256": EXE,
                          "context_branch": "bare_unverified", "temperatures": d_temps});
    rows.extend([frozen_a, frozen_d]);
    ledger_file(&ledger, &rows);
    // The head freeze proves every seed on val through the scorer's path, then writes its row.
    let refs: Vec<Vec<usize>> = specs
        .iter()
        .map(|s| (0..6).map(|i| i % s.options.len()).collect())
        .collect();
    let slots: Vec<ValSlot<'_>> = specs
        .iter()
        .zip(&refs)
        .map(|(s, r)| ValSlot {
            slot: &s.slot,
            n_options: s.options.len(),
            x: &val_x,
            refs: r,
        })
        .collect();
    // `--prove-only` runs the same function and leaves the ledger bytes unchanged (Fable's
    // ruling); then the freeze itself proves again and appends exactly one row.
    let before = std::fs::read(&ledger).unwrap();
    let proved = heldout::head_freeze(&ledger, "2b", Arm::C, &slots, EXE, true).unwrap();
    assert!(proved.is_none());
    assert_eq!(std::fs::read(&ledger).unwrap(), before);
    let frozen_c = heldout::head_freeze(&ledger, "2b", Arm::C, &slots, EXE, false)
        .unwrap()
        .unwrap();
    let after = std::fs::read(&ledger).unwrap();
    assert_eq!(&after[..before.len()], &before[..]);
    assert_eq!(&after[before.len()..], format!("{frozen_c}\n").as_bytes());
    assert_eq!(frozen_c["proving_binary_sha256"], EXE);
    World {
        build,
        ledger,
        j2,
        prereg,
        snap,
        ojas,
        tessl,
    }
}

/// A manifest over the world's frozen rows (the full manifest's rules are tested above).
fn add_manifest(w: &World) {
    let lines = ledger_lines(&w.ledger).unwrap();
    let entry = |kind: &str, arm: &str| {
        let l = lines.iter().find(|l| l.row["kind"] == kind).unwrap();
        json!({"kind": kind, "arm": arm, "line_sha256": l.sha256})
    };
    append(
        &w.ledger,
        &json!({"kind": MANIFEST_KIND, "frozen": [
            entry(&head_frozen_kind("2b"), "c"), entry(floors::FROZEN_KIND, "a"),
            entry(zero_shot::FROZEN_KIND, "d")]}),
    );
}

fn extract(w: &World, set: &str) -> Result<Value, String> {
    heldout::extract(
        &FeatureInputs {
            build_root: &w.build,
            ledger: &w.ledger,
            j2_ledger: &w.j2,
            base: "2b",
            set,
            snapshot: &w.snap,
            ojas_checkout: &w.ojas,
            tessl_checkout: &w.tessl,
        },
        &fake_forward,
        EXE,
        "c0ffee",
    )
}

fn score_pass(w: &World, target: Target, base: Option<&str>, set: &str) -> Result<Value, String> {
    score::score(
        &ScoreInputs {
            build_root: &w.build,
            ledger: &w.ledger,
            j2_ledger: &w.j2,
            prereg: &w.prereg,
            target,
            base,
            set,
        },
        EXE,
        "c0ffee",
    )
}

fn records(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn heldout_features_then_every_scoring_pass_reads_once() {
    let w = world("e2e");
    // No manifest: every held-out command refuses.
    assert!(extract(&w, "test_time").unwrap_err().contains("manifest"));
    assert!(
        score_pass(&w, Target::Comparators, None, "test_time")
            .unwrap_err()
            .contains("manifest")
    );
    add_manifest(&w);
    // heldout_owner is never a set.
    assert!(extract(&w, "heldout_owner").is_err());
    // Another binary than the bridge's refuses.
    let other = heldout::extract(
        &FeatureInputs {
            build_root: &w.build,
            ledger: &w.ledger,
            j2_ledger: &w.j2,
            base: "2b",
            set: "test_time",
            snapshot: &w.snap,
            ojas_checkout: &w.ojas,
            tessl_checkout: &w.tessl,
        },
        &fake_forward,
        &"cd".repeat(32),
        "c0ffee",
    );
    assert!(other.unwrap_err().contains("bridge"));

    let row = extract(&w, "test_time").unwrap();
    assert_eq!(row["kind"], features_kind("2b"));
    assert_eq!(row["counts"]["rows"], N_LINES - 1);
    let fdir = w
        .build
        .join("heldout")
        .join("features")
        .join("2b")
        .join("test_time");
    for f in [
        "vec.f32",
        "rows.jsonl",
        "layout.json",
        "index.jsonl",
        "report.json",
    ] {
        assert_eq!(mode(&fdir.join(f)), 0o444, "{f}");
    }
    let leak = format!(
        "{}{}",
        std::fs::read_to_string(fdir.join("index.jsonl")).unwrap(),
        std::fs::read_to_string(fdir.join("rows.jsonl")).unwrap()
    );
    assert!(!leak.contains("test_time-k") && !leak.contains("Title"));
    assert!(extract(&w, "test_time").unwrap_err().contains("once"));

    // The comparators, then each arm, on test_time.
    let comp = score_pass(&w, Target::Comparators, None, "test_time").unwrap();
    assert_eq!(comp["kind"], COMPARATORS_KIND);
    let head = score_pass(&w, Target::Head(Arm::C), Some("2b"), "test_time").unwrap();
    let a = score_pass(&w, Target::A, None, "test_time").unwrap();
    let d = score_pass(&w, Target::D, Some("2b"), "test_time").unwrap();
    for r in [&head, &a, &d] {
        assert_eq!(r["kind"], SCORES_KIND);
        assert_eq!(r["row_index_sha256"], comp["row_index_sha256"]);
        assert_eq!(r["records"], comp["records"]);
    }
    // 7 eval lines x 4 slots; keys 0 and 1 share a cluster.
    assert_eq!(comp["records"], (N_LINES - 1) * 4);
    assert_eq!(comp["clusters"], N_LINES - 2);
    assert_eq!(a["meta"]["val_proof"], "equal");
    // Every pass is read once.
    assert!(score_pass(&w, Target::Head(Arm::C), Some("2b"), "test_time").is_err());
    assert!(score_pass(&w, Target::Comparators, None, "test_time").is_err());
    // An arm the manifest does not list refuses.
    assert!(
        score_pass(&w, Target::Head(Arm::CPrime), Some("2b"), "test_time")
            .unwrap_err()
            .contains("does not list")
    );

    let hp = PathBuf::from(head["records_path"].as_str().unwrap());
    assert_eq!(mode(&hp), 0o400);
    let hr = records(&hp);
    let cr = records(&PathBuf::from(comp["records_path"].as_str().unwrap()));
    let ar = records(&PathBuf::from(a["records_path"].as_str().unwrap()));
    let text = std::fs::read_to_string(&hp).unwrap();
    assert!(!text.contains("test_time-k") && !text.contains("Title") && !text.contains("posting"));
    for ((h, c), r) in hr.iter().zip(&cr).zip(&ar) {
        for f in [
            "row",
            "line",
            "slot",
            "cluster_id",
            "stratum",
            "in_b1",
            "reference",
            "batch",
            "seed",
        ] {
            assert_eq!(h[f], c[f], "{f}");
            assert_eq!(h[f], r[f], "{f}");
        }
        assert_eq!(h["seeds"].as_array().unwrap().len(), 3);
        assert_eq!(r["seeds"].as_array().unwrap().len(), 1);
        let s = &h["seeds"][0];
        assert!(s["p_cal"].as_f64().unwrap() > 0.0 && s["p_raw"].as_f64().unwrap() <= 1.0);
        // Line 3 (row 2) has two d1 readers: ambiguous; Haiku covers role_fit only.
        if h["line"] == 3 {
            assert_eq!(c["d1"], "ambiguous");
        } else {
            assert!(c["d1"].is_u64());
        }
        assert_eq!(c["haiku"].is_u64(), c["slot"] == "role_fit");
    }
    // The head records are the head applied to the extracted vectors.
    let specs = specs();
    let first = &hr[0];
    let spec = specs
        .iter()
        .find(|s| s.slot == first["slot"].as_str().unwrap())
        .unwrap();
    let (h0, _) = Head::read(
        &w.build
            .join("heads")
            .join("2b")
            .join("c")
            .join(&spec.slot)
            .join("linear_l2-1e-2_none_seed0.safetensors"),
        spec.options.len(),
    )
    .unwrap();
    let cache = qd_span_extract::posting::PostingCache::open(&fdir).unwrap();
    let z = h0.logits(&cache.vector(0).unwrap()).unwrap();
    assert_eq!(first["seeds"][0]["top1"], h0.options[argmax(&z[0])]);
}

#[test]
fn an_interrupted_pass_left_nothing_and_reruns() {
    let w = world("partial");
    add_manifest(&w);
    let dir = score::scores_dir(&w.build, Target::Comparators, None, "test_employer");
    write(&dir.join("records.jsonl.partial"), b"half");
    let r = score_pass(&w, Target::Comparators, None, "test_employer").unwrap();
    assert_eq!(r["interrupted_pass_removed"], true);
    assert!(!dir.join("records.jsonl.partial").exists());
    assert_eq!(mode(&dir.join("records.jsonl")), 0o400);
}

#[test]
fn arm_a_refuses_when_its_val_proof_is_unequal() {
    let w = world("arm-a-proof");
    // Rewrite one val row's F1 one ulp away, then add the manifest over the frozen rows.
    let text = std::fs::read_to_string(&w.ledger).unwrap();
    let mut out = String::new();
    let mut done = false;
    for l in text.lines() {
        let mut v: Value = serde_json::from_str(l).unwrap();
        if !done && v["kind"] == floors::VAL_KIND {
            let f = v["val_macro_f1"].as_f64().unwrap();
            v["val_macro_f1"] = json!(f64::from_bits(f.to_bits() + 1));
            done = true;
        }
        out.push_str(&v.to_string());
        out.push('\n');
    }
    std::fs::write(&w.ledger, out).unwrap();
    add_manifest(&w);
    assert!(
        score_pass(&w, Target::A, None, "test_time")
            .unwrap_err()
            .contains("val proof")
    );
    assert!(
        !score::scores_dir(&w.build, Target::A, None, "test_time")
            .join("records.jsonl")
            .exists()
    );
}

#[test]
fn a_head_proved_by_another_binary_than_the_scorer_refuses() {
    let w = world("other-prover");
    // The frozen head row names another proving binary; the manifest is built over it.
    let kind = head_frozen_kind("2b");
    let text = std::fs::read_to_string(&w.ledger).unwrap();
    let mut out = String::new();
    for l in text.lines() {
        let mut v: Value = serde_json::from_str(l).unwrap();
        if v["kind"] == kind.as_str() {
            assert_eq!(v["proving_binary_sha256"], EXE);
            v["proving_binary_sha256"] = json!("cd".repeat(32));
        }
        out.push_str(&v.to_string());
        out.push('\n');
    }
    std::fs::write(&w.ledger, out).unwrap();
    add_manifest(&w);
    extract(&w, "test_time").unwrap();
    assert!(
        score_pass(&w, Target::Head(Arm::C), Some("2b"), "test_time")
            .unwrap_err()
            .contains("another binary")
    );
    assert!(
        !score::scores_dir(&w.build, Target::Head(Arm::C), Some("2b"), "test_time")
            .join("records.jsonl")
            .exists()
    );
}

#[test]
fn freeze_heads_refuses_a_second_row_and_any_after_the_manifest() {
    let w = world("freeze-twice");
    let lines = ledger_lines(&w.ledger).unwrap();
    let specs = specs();
    let x = vec![0.0f32; 6 * HIDDEN];
    let refs: Vec<Vec<usize>> = specs.iter().map(|_| vec![0; 6]).collect();
    let slots: Vec<ValSlot<'_>> = specs
        .iter()
        .zip(&refs)
        .map(|(s, r)| ValSlot {
            slot: &s.slot,
            n_options: s.options.len(),
            x: &x,
            refs: r,
        })
        .collect();
    assert!(
        heldout::freeze_heads(&lines, "2b", Arm::C, &slots, EXE)
            .unwrap_err()
            .contains("exists")
    );
    add_manifest(&w);
    let lines = ledger_lines(&w.ledger).unwrap();
    assert!(
        heldout::freeze_heads(&lines, "2b", Arm::CPrime, &slots, EXE)
            .unwrap_err()
            .contains("manifest")
    );
}

#[test]
fn targets_take_the_registered_bases_only() {
    assert!(Target::parse("c", Some("2b")).is_ok());
    assert!(Target::parse("c", None).is_err());
    assert!(Target::parse("d", Some("0.8b")).is_err());
    assert!(Target::parse("a", Some("2b")).is_err());
    assert!(Target::parse("comparators", None).is_ok());
    assert!(Target::parse("b", Some("2b")).is_err());
}
