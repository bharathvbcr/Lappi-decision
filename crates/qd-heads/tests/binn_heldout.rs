//! The J4 BINN arm's held-out path (`qd_heads::binn_heldout`) against a fake BINN scorer: the
//! wrapper's refusals (no supplement row, no matching all-equal proof row, a cache the step-3
//! build did not extract, a vector file of the wrong size or hash, a cell that differs from the
//! frozen row), one read per sub-arm, base and set, the join's arithmetic and its refusals, the
//! proof row, and the one-way reading. The head path's own foreign-binary refusal is
//! `step11.rs::a_head_proved_by_another_binary_than_the_scorer_refuses`, unchanged.
#![cfg(target_os = "macos")]

use std::cell::RefCell;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_heads::binn::{
    BinnConfig, BinnCtx, CellRunner, EXCEPTION, Encoding, ExportMeta, LABEL, SLOTS,
    binn_frozen_row, binn_repro, binn_supplement_row, read_export, run_binn_slot,
};
use qd_heads::binn_heldout::{
    LOGITS_KIND, RECORDS_KIND, Scorer, file_sha256, heldout_pass, logits_dir, one_way, proof_row,
    records_dir, records_pass,
};
use qd_heads::heldout::{MANIFEST_KIND, features_kind, ledger_lines};
use qd_heads::run::append_row;
use qd_heads::score::SCORES_KIND;
use qd_prep::sha256::sha256_hex;
use qd_train::posting_head::metrics::macro_f1;
use serde_json::{Value, json};

const N_VAL: usize = 20;
const D: usize = 4;
const STEP3: &str = "3320bdaaa58a9da5a74bf8c56e021dd1790c4a358954018c9aa6843e3e844481";
const TRAINER: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
const SCORER: &str = "5555555555555555555555555555555555555555555555555555555555555555";
const WRAPPER: &str = "7777777777777777777777777777777777777777777777777777777777777777";
/// Held-out feature rows in the fake cache, and the eval lines that map onto them.
const VECTORS: usize = 3;

fn scratch(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("qd-binnh-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn refs() -> Vec<usize> {
    (0..N_VAL).map(|i| i % 2).collect()
}

fn export(root: &Path, slot: &str) -> PathBuf {
    let dir = root.join("export/2b/c").join(slot);
    std::fs::create_dir_all(&dir).unwrap();
    let files: Vec<(&str, Vec<u8>)> = vec![
        ("train.f32", vec![0u8; 10 * D * 4]),
        ("train.y.u32", vec![0u8; 10 * 4]),
        ("class_weights_inverse.f64", vec![0u8; 2 * 8]),
        ("mean.f64", vec![1u8; D * 8]),
        ("std.f64", vec![2u8; D * 8]),
        ("val.f32", vec![0u8; N_VAL * D * 4]),
        ("val.raw.f32", vec![0u8; N_VAL * D * 4]),
        (
            "val.refs.u32",
            refs()
                .iter()
                .flat_map(|&r| (r as u32).to_le_bytes())
                .collect(),
        ),
    ];
    let mut shas = serde_json::Map::new();
    for (name, bytes) in &files {
        std::fs::write(dir.join(name), bytes).unwrap();
        shas.insert((*name).to_owned(), json!(sha256_hex(bytes)));
    }
    let meta = json!({"format": "qd-j4-binn-export.v1", "arm": "c", "base": "2b", "slot": slot,
        "d": D, "n_train": 10, "n_val": N_VAL, "k": 2, "n_options": 2, "options": [0, 1],
        "files": shas});
    std::fs::write(dir.join("meta.json"), format!("{meta}\n")).unwrap();
    dir
}

/// A BINN trainer that gets fifteen of twenty val rows right, with firing statistics.
struct Trainer;

impl CellRunner for Trainer {
    fn run(
        &self,
        ex: &ExportMeta,
        enc: Encoding,
        c: BinnConfig,
        seed: u64,
        out: &Path,
    ) -> Result<(), String> {
        std::fs::create_dir_all(out).unwrap();
        let r = refs();
        let mut bytes = Vec::new();
        let mut preds = Vec::new();
        for (i, &want) in r.iter().enumerate() {
            let p = if i < 15 { want } else { 1 - want };
            preds.push(p);
            let z: [f32; 2] = if p == 0 { [1.0, 0.0] } else { [0.0, 1.0] };
            bytes.extend(z.iter().flat_map(|v| v.to_le_bytes()));
        }
        let f1 = macro_f1(&preds, &r, 2).value;
        let cell = json!({"schema": "binn-dense-cell.v1", "label": LABEL, "exception": EXCEPTION,
            "encoding": enc.name(), "hidden": c.hidden, "weighting": c.weighting.name(),
            "seed": seed, "epochs": 150, "t_steps": 16, "n_train": ex.n_train, "n_val": ex.n_val,
            "d": ex.d, "k": ex.k, "n_options": ex.n_options, "options": ex.options,
            "diverged": false, "kept_epoch": 40, "kept_epoch_is_last": false, "val_macro_f1": f1,
            "spikes": {"mean_firing_rate": 0.05, "silent_fraction": 0.1, "saturated_fraction": 0.0}});
        std::fs::write(out.join("cell.json"), format!("{cell}\n")).unwrap();
        std::fs::write(out.join("val_logits.f32"), &bytes).unwrap();
        std::fs::write(out.join("readout.shdwgt"), format!("{}-{seed}", c.label())).unwrap();
        for name in ["mean.f64", "std.f64"] {
            std::fs::copy(ex.dir.join(name), out.join(name)).unwrap();
        }
        Ok(())
    }
}

/// A fake scorer: `prove` answers `equal`; `score` writes, per read-out, the first two input
/// dimensions of each row as its logits (plus the read-out index), and a score.json.
struct FakeScorer {
    equal: bool,
    scored: RefCell<Vec<String>>,
}

impl FakeScorer {
    fn new(equal: bool) -> Self {
        FakeScorer {
            equal,
            scored: RefCell::new(Vec::new()),
        }
    }
}

impl Scorer for FakeScorer {
    fn prove(&self, _: &Path, _: &Path, _: &ExportMeta, _: Encoding) -> Result<bool, String> {
        Ok(self.equal)
    }

    fn score(
        &self,
        cells: &[PathBuf],
        input: &Path,
        ex: &ExportMeta,
        _: Encoding,
        out: &Path,
        supplement_line_sha256: &str,
    ) -> Result<(), String> {
        assert_eq!(supplement_line_sha256.len(), 64);
        self.scored.borrow_mut().push(ex.slot.clone());
        let x: Vec<f32> = std::fs::read(input)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        std::fs::create_dir_all(out).unwrap();
        for i in 0..cells.len() {
            let mut b = Vec::new();
            for row in x.chunks_exact(ex.d) {
                for v in [row[0] + i as f32, row[1]] {
                    b.extend(v.to_le_bytes());
                }
            }
            std::fs::write(out.join(format!("cell{i}.logits.f32")), b).unwrap();
        }
        std::fs::write(out.join("score.json"), "{}\n").unwrap();
        Ok(())
    }
}

struct World {
    root: PathBuf,
    ledger: PathBuf,
    build: PathBuf,
    export_root: PathBuf,
}

fn append(w: &World, row: &Value) {
    append_row(&w.ledger, row).unwrap();
}

/// A 2B BINN world: both sub-arms selected and frozen at 2B (0.8B's frozen row stands in), the
/// supplement row, the step-3 manifest, the held-out cache and arm c's scored records.
fn world(tag: &str, with_supplement: bool) -> World {
    let root = scratch(tag);
    let ledger = root.join("ledger.jsonl");
    std::fs::write(&ledger, "").unwrap();
    let w = World {
        build: root.join("build"),
        export_root: root.join("export"),
        ledger,
        root,
    };
    append(
        &w,
        &json!({"kind": MANIFEST_KIND, "frozen": [], "binary_sha256": STEP3}),
    );
    let cells = w.root.join("cells");
    let ctx = BinnCtx {
        base: "2b",
        out_root: &cells,
        code_commit: "test".into(),
        trainer_sha256: "e".repeat(64),
        dense_readout_sha256: TRAINER.into(),
        runner: &Trainer,
    };
    for slot in SLOTS {
        let ex = read_export(&export(&w.root, slot)).unwrap();
        for enc in Encoding::ALL {
            for r in run_binn_slot(&ctx, enc, &ex).unwrap() {
                append(&w, &r);
            }
        }
    }
    let ex = read_export(&w.export_root.join("2b/c/role_fit")).unwrap();
    append(&w, &binn_repro(&ctx, &ex).unwrap());
    let lines = ledger_lines(&w.ledger).unwrap();
    append(
        &w,
        &binn_frozen_row(&lines, "2b", TRAINER, "ea9e698").unwrap(),
    );
    append(&w, &json!({"kind": "job-model-j4-binn-frozen-0.8b"}));
    if with_supplement {
        let lines = ledger_lines(&w.ledger).unwrap();
        append(&w, &binn_supplement_row(&lines).unwrap());
    }
    // The held-out cache, extracted by the step-3 build.
    let fd = w.build.join("heldout/features/2b/test_time");
    std::fs::create_dir_all(&fd).unwrap();
    let report = format!(
        "{}\n",
        json!({"format": "qd-j4-heldout-features.v1", "split": "test_time", "hidden": D,
               "counts": {"distinct_texts": VECTORS}, "binary_sha256": STEP3})
    );
    std::fs::write(fd.join("report.json"), &report).unwrap();
    let vecs: Vec<f32> = (0..VECTORS * D).map(|i| i as f32 * 0.5 - 2.0).collect();
    let vb: Vec<u8> = vecs.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(fd.join("vec.f32"), &vb).unwrap();
    let mut index = String::new();
    for f in 0..VECTORS {
        // Eval line 10 + i maps to feature row (VECTORS - 1 - i): not the identity.
        index.push_str(
            &json!({"source": "test_time.jsonl", "line": 10 + f, "feature": VECTORS - 1 - f})
                .to_string(),
        );
        index.push('\n');
    }
    std::fs::write(fd.join("index.jsonl"), index).unwrap();
    append(
        &w,
        &json!({"kind": features_kind("2b"), "base": "Qwen3.5-2B-Base", "set": "test_time",
        "report_sha256": sha256_hex(report.as_bytes()), "vec_sha256": sha256_hex(&vb),
        "counts": {"rows": VECTORS, "distinct_texts": VECTORS}, "binary_sha256": STEP3}),
    );
    // Arm c's records: every eval line, slots role_fit and sponsorship.
    let mut body = String::new();
    let mut index_text = String::new();
    for i in 0..VECTORS {
        for slot in ["role_fit", "sponsorship"] {
            body.push_str(
                &json!({"row": i, "line": 10 + i, "slot": slot, "cluster_id": format!("c{i}"),
                    "stratum": null, "in_b1": false, "reference": 0, "batch": null, "seed": null,
                    "reference_uniform_batch": true,
                    "seeds": [{"seed": 0, "top1": 0, "p_raw": 0.5, "p_cal": 0.5, "tie": false}]})
                .to_string(),
            );
            body.push('\n');
            index_text.push_str(&format!("{i}\t{slot}\n"));
        }
    }
    let cdir = w.build.join("heldout/scores/2b-c/test_time");
    std::fs::create_dir_all(&cdir).unwrap();
    std::fs::write(cdir.join("records.jsonl"), &body).unwrap();
    append(
        &w,
        &json!({"kind": SCORES_KIND, "arm": "c", "base": "2b", "set": "test_time",
        "records_path": cdir.join("records.jsonl"), "records_sha256": sha256_hex(body.as_bytes()),
        "row_index_sha256": sha256_hex(index_text.as_bytes()), "eval_lines": VECTORS}),
    );
    w
}

fn prove(w: &World, scorer: &FakeScorer, scorer_sha: &str) -> Value {
    let lines = ledger_lines(&w.ledger).unwrap();
    let row = proof_row(
        &lines,
        "2b",
        &w.export_root,
        scorer,
        scorer_sha,
        "binn",
        WRAPPER,
        "test",
    )
    .unwrap();
    append(w, &row);
    row
}

fn read(w: &World, scorer: &FakeScorer, sub_arm: &str) -> Result<Value, String> {
    heldout_pass(
        &w.ledger,
        &w.build,
        &w.export_root,
        "2b",
        "test_time",
        sub_arm,
        scorer,
        SCORER,
        WRAPPER,
        READ_COMMIT,
    )
}

const READ_COMMIT: &str = "ab12cd34ab12cd34ab12cd34ab12cd34ab12cd34";

#[test]
fn a_read_without_the_supplement_row_is_refused() {
    let w = world("nosupp", false);
    let s = FakeScorer::new(true);
    prove(&w, &s, SCORER);
    let err = read(&w, &s, "binn_latency").unwrap_err();
    assert!(err.contains("supplementary manifest row"), "{err}");
    assert!(s.scored.borrow().is_empty(), "nothing scored");
    assert!(!logits_dir(&w.build, "2b", "test_time", "binn_latency").exists());
}

#[test]
fn a_read_needs_a_proof_row_naming_this_scorer_and_wrapper_that_reads_equal() {
    let w = world("proof", true);
    let s = FakeScorer::new(true);
    assert!(
        read(&w, &s, "binn_latency")
            .unwrap_err()
            .contains("scorer-proof"),
        "no proof row"
    );
    // An unequal proof is recorded, and does not admit a read.
    let bad = prove(&w, &FakeScorer::new(false), SCORER);
    assert_eq!(bad["all_equal"], false);
    assert_eq!(bad["seeds_proved"], 24, "8 selections x 3 seeds");
    assert!(read(&w, &s, "binn_latency").is_err());
    // A proof of another scorer build does not admit this one.
    prove(&w, &s, &"6".repeat(64));
    assert!(read(&w, &s, "binn_latency").is_err());
    assert!(s.scored.borrow().is_empty());
    prove(&w, &s, SCORER);
    read(&w, &s, "binn_latency").unwrap();
}

#[test]
fn one_read_per_sub_arm_then_the_join_maps_lines_through_the_index() {
    let w = world("read", true);
    let s = FakeScorer::new(true);
    prove(&w, &s, SCORER);
    let row = read(&w, &s, "binn_latency").unwrap();
    assert_eq!(row["kind"], LOGITS_KIND);
    assert_eq!(row["rows"], VECTORS);
    assert_eq!(
        row["code_commit"], READ_COMMIT,
        "a logits row names its code"
    );
    assert_eq!(
        *s.scored.borrow(),
        SLOTS.to_vec(),
        "all four slots in one invocation"
    );
    let dir = logits_dir(&w.build, "2b", "test_time", "binn_latency");
    assert!(dir.join("seniority/cell2.logits.f32").exists());
    assert!(!PathBuf::from(format!("{}.partial", dir.display())).exists());
    assert!(
        read(&w, &s, "binn_latency")
            .unwrap_err()
            .contains("read once")
    );
    // The other sub-arm reads separately.
    read(&w, &s, "binn_constant").unwrap();

    let rec = records_pass(
        &w.ledger,
        &w.build,
        &w.export_root,
        "2b",
        "test_time",
        "binn_latency",
        WRAPPER,
        "test",
    )
    .unwrap();
    assert_eq!(rec["kind"], RECORDS_KIND);
    assert_eq!(rec["records"], VECTORS * 2);
    let path = records_dir(&w.build, "2b", "test_time", "binn_latency").join("records.jsonl");
    let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o400);
    let lines = ledger_lines(&w.ledger).unwrap();
    let c = lines.iter().find(|l| l.row["kind"] == SCORES_KIND).unwrap();
    assert_eq!(
        rec["row_index_sha256"], c.row["row_index_sha256"],
        "arm c's rows exactly"
    );
    let vecs: Vec<f32> = (0..VECTORS * D).map(|i| i as f32 * 0.5 - 2.0).collect();
    for l in std::fs::read_to_string(&path).unwrap().lines() {
        let v: Value = serde_json::from_str(l).unwrap();
        let i = v["row"].as_u64().unwrap() as usize;
        let f = VECTORS - 1 - i;
        let seeds = v["seeds"].as_array().unwrap();
        assert_eq!(seeds.len(), 3);
        assert_eq!(
            v["cluster_id"],
            format!("c{i}"),
            "arm c's row fields carried"
        );
        for (k, sd) in seeds.iter().enumerate() {
            // Read-out k's logits for feature row f: [x0 + k, x1].
            let z0 = vecs[f * D] + k as f32;
            let z1 = vecs[f * D + 1];
            let want = if z1 > z0 { 1 } else { 0 };
            assert_eq!(sd["top1"], want, "row {i} seed {k}");
        }
    }
    assert!(
        records_pass(
            &w.ledger,
            &w.build,
            &w.export_root,
            "2b",
            "test_time",
            "binn_latency",
            WRAPPER,
            "test"
        )
        .unwrap_err()
        .contains("joined once")
    );
}

/// Fable (2026-11-17): index.jsonl has no sha256 in the features row, so the join binds it by its
/// line count against counts.rows, unique eval lines, and exactly arm c's record lines.
#[test]
fn the_join_refuses_an_index_that_does_not_map_exactly_arm_cs_lines() {
    let w = world("index", true);
    let s = FakeScorer::new(true);
    prove(&w, &s, SCORER);
    read(&w, &s, "binn_latency").unwrap();
    let ip = w.build.join("heldout/features/2b/test_time/index.jsonl");
    let good = std::fs::read_to_string(&ip).unwrap();
    let entries: Vec<Value> = good
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let write = |es: &[Value]| {
        let t: String = es.iter().map(|e| format!("{e}\n")).collect();
        std::fs::write(&ip, t).unwrap();
    };
    let join = || {
        records_pass(
            &w.ledger,
            &w.build,
            &w.export_root,
            "2b",
            "test_time",
            "binn_latency",
            WRAPPER,
            "test",
        )
    };
    // One line fewer than the features row's counts.rows.
    write(&entries[..entries.len() - 1]);
    assert!(join().unwrap_err().contains("not the features row's"));
    // An eval line that repeats.
    let mut dup = entries.clone();
    dup[1]["line"] = dup[0]["line"].clone();
    write(&dup);
    assert!(join().unwrap_err().contains("repeats"));
    // An eval line arm c has no record for (count and uniqueness still hold).
    let mut other = entries.clone();
    other[0]["line"] = json!(999);
    write(&other);
    assert!(join().unwrap_err().contains("exactly the eval lines"));
    // Restored, the join runs.
    std::fs::write(&ip, &good).unwrap();
    join().unwrap();
}

#[test]
fn the_wrapper_refuses_a_cache_the_step3_build_did_not_extract_or_that_changed() {
    let w = world("cache", true);
    let s = FakeScorer::new(true);
    prove(&w, &s, SCORER);
    let text = std::fs::read_to_string(&w.ledger).unwrap();
    let foreign: String = text
        .lines()
        .map(|l| {
            let mut v: Value = serde_json::from_str(l).unwrap();
            if v["kind"] == features_kind("2b").as_str() {
                v["binary_sha256"] = json!("ab".repeat(32));
            }
            format!("{v}\n")
        })
        .collect();
    std::fs::write(&w.ledger, &foreign).unwrap();
    assert!(read(&w, &s, "binn_latency").unwrap_err().contains("step-3"));
    std::fs::write(&w.ledger, &text).unwrap();
    // A vector file that differs from its row.
    let vp = w.build.join("heldout/features/2b/test_time/vec.f32");
    let mut b = std::fs::read(&vp).unwrap();
    b[0] ^= 1;
    std::fs::write(&vp, &b).unwrap();
    assert!(
        read(&w, &s, "binn_latency")
            .unwrap_err()
            .contains("vectors differ")
    );
    assert!(s.scored.borrow().is_empty());
}

#[test]
fn a_cell_that_differs_from_the_frozen_row_is_refused() {
    let w = world("cell", true);
    let s = FakeScorer::new(true);
    prove(&w, &s, SCORER);
    let lines = ledger_lines(&w.ledger).unwrap();
    let sel = lines
        .iter()
        .find(|l| l.row["kind"] == "job-model-j4-binn-selection-2b")
        .unwrap();
    let dir = PathBuf::from(sel.row["per_seed"][1]["cell_dir"].as_str().unwrap());
    let p = dir.join("val_logits.f32");
    let mut b = std::fs::read(&p).unwrap();
    b[0] ^= 1;
    std::fs::write(&p, &b).unwrap();
    assert_ne!(
        file_sha256(&p).unwrap(),
        sel.row["per_seed"][1]["val_logits_sha256"]
    );
    assert!(
        read(&w, &s, "binn_latency")
            .unwrap_err()
            .contains("differs from the frozen row")
    );
}

#[test]
fn the_join_refuses_arm_c_records_that_differ_from_their_row() {
    let w = world("crec", true);
    let s = FakeScorer::new(true);
    prove(&w, &s, SCORER);
    read(&w, &s, "binn_latency").unwrap();
    let p = w.build.join("heldout/scores/2b-c/test_time/records.jsonl");
    let t = std::fs::read_to_string(&p)
        .unwrap()
        .replace("\"c0\"", "\"cX\"");
    std::fs::write(&p, t).unwrap();
    assert!(
        records_pass(
            &w.ledger,
            &w.build,
            &w.export_root,
            "2b",
            "test_time",
            "binn_latency",
            WRAPPER,
            "test"
        )
        .unwrap_err()
        .contains("arm c's records differ")
    );
    // No join before the read.
    assert!(
        records_pass(
            &w.ledger,
            &w.build,
            &w.export_root,
            "2b",
            "test_time",
            "binn_constant",
            WRAPPER,
            "test"
        )
        .unwrap_err()
        .contains(LOGITS_KIND)
    );
}

#[test]
fn the_reading_is_one_way() {
    let base = json!({"status": "evaluated", "a_better_beyond_floor": true,
                      "a_worse_beyond_floor": false});
    assert_eq!(one_way(&base), "above");
    let worse = json!({"status": "evaluated", "a_better_beyond_floor": false,
                       "a_worse_beyond_floor": true});
    assert_eq!(one_way(&worse), "not shown", "never worse");
    let within = json!({"status": "evaluated", "a_better_beyond_floor": false,
                        "a_worse_beyond_floor": false});
    assert_eq!(one_way(&within), "not shown");
    assert_eq!(one_way(&json!({"status": "undefined"})), "not shown");
}
