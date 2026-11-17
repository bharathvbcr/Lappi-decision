//! The J4 BINN arm's Lappi side (`qd_heads::binn`) against a fake BINN: grid order, selection
//! and its ties, hidden-only edge extensions in both directions (and the second step only when
//! the first became the best), divergence, the val macro-F1 recomputation, the refusals, the
//! frozen and supplementary manifest rows, the reproducibility rerun and resuming.
#![cfg(target_os = "macos")]

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use qd_heads::binn::{
    BinnConfig, BinnCtx, BinnWeighting, CellRunner, EXCEPTION, Encoding, ExportMeta, LABEL, SLOTS,
    binn_frozen_row, binn_repro, binn_select, binn_supplement_row, read_cell, read_export,
    run_binn_slot,
};
use qd_heads::heldout::{LedgerLine, MANIFEST_KIND};
use qd_prep::sha256::sha256_hex;
use qd_train::posting_head::metrics::macro_f1;
use serde_json::{Value, json};

const N_VAL: usize = 20;

fn scratch(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("qd-binn-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn refs() -> Vec<usize> {
    (0..N_VAL).map(|i| i % 2).collect()
}

/// An arm c export with two options and twenty val rows, its meta hashing every file.
fn export(root: &Path, slot: &str) -> PathBuf {
    let dir = root.join("export/2b/c").join(slot);
    std::fs::create_dir_all(&dir).unwrap();
    let d = 4;
    let files: Vec<(&str, Vec<u8>)> = vec![
        ("train.f32", vec![0u8; 10 * d * 4]),
        ("train.y.u32", vec![0u8; 10 * 4]),
        ("class_weights_inverse.f64", vec![0u8; 2 * 8]),
        ("mean.f64", vec![1u8; d * 8]),
        ("std.f64", vec![2u8; d * 8]),
        ("val.f32", vec![0u8; N_VAL * d * 4]),
        ("val.raw.f32", vec![0u8; N_VAL * d * 4]),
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
        "d": d, "n_train": 10, "n_val": N_VAL, "k": 2, "n_options": 2, "options": [0, 1],
        "files": shas});
    std::fs::write(dir.join("meta.json"), format!("{meta}\n")).unwrap();
    dir
}

/// A fake BINN. `correct(enc, config, seed)` is how many of the twenty val rows the cell gets
/// right (`None`: the seed diverges); `lie` writes a val macro-F1 that differs from the logits.
struct Fake {
    correct: Box<dyn Fn(Encoding, BinnConfig, u64) -> Option<usize>>,
    lie: bool,
    calls: RefCell<Vec<(Encoding, BinnConfig, u64)>>,
}

impl Fake {
    fn new(correct: impl Fn(Encoding, BinnConfig, u64) -> Option<usize> + 'static) -> Self {
        Fake {
            correct: Box::new(correct),
            lie: false,
            calls: RefCell::new(Vec::new()),
        }
    }
}

impl CellRunner for Fake {
    fn run(
        &self,
        ex: &ExportMeta,
        enc: Encoding,
        c: BinnConfig,
        seed: u64,
        out: &Path,
    ) -> Result<(), String> {
        self.calls.borrow_mut().push((enc, c, seed));
        std::fs::create_dir_all(out).unwrap();
        let q = (self.correct)(enc, c, seed);
        let (diverged, f1, logits) = match q {
            None => (true, Value::Null, Vec::new()),
            Some(q) => {
                let r = refs();
                let mut bytes = Vec::new();
                let mut preds = Vec::new();
                for (i, &want) in r.iter().enumerate() {
                    let p = if i < q { want } else { 1 - want };
                    preds.push(p);
                    let z: [f32; 2] = if p == 0 { [1.0, 0.0] } else { [0.0, 1.0] };
                    bytes.extend(z.iter().flat_map(|v| v.to_le_bytes()));
                }
                let mut f1 = macro_f1(&preds, &r, 2).value;
                if self.lie {
                    f1 += 0.01;
                }
                (false, json!(f1), bytes)
            }
        };
        let cell = json!({"schema": "binn-dense-cell.v1", "label": LABEL, "exception": EXCEPTION,
            "encoding": enc.name(), "hidden": c.hidden, "weighting": c.weighting.name(),
            "seed": seed, "epochs": 150, "t_steps": 16, "n_train": ex.n_train, "n_val": ex.n_val,
            "d": ex.d, "k": ex.k, "n_options": ex.n_options, "options": ex.options,
            "diverged": diverged, "kept_epoch": if diverged { Value::Null } else { json!(40) },
            "kept_epoch_is_last": false, "val_macro_f1": f1});
        std::fs::write(out.join("cell.json"), format!("{cell}\n")).unwrap();
        if !diverged {
            std::fs::write(out.join("val_logits.f32"), &logits).unwrap();
            std::fs::write(
                out.join("readout.shdwgt"),
                format!("{}-{}", c.label(), seed),
            )
            .unwrap();
            for name in ["mean.f64", "std.f64"] {
                std::fs::copy(ex.dir.join(name), out.join(name)).unwrap();
            }
        }
        Ok(())
    }
}

fn ctx<'a>(out: &'a Path, runner: &'a dyn CellRunner) -> BinnCtx<'a> {
    BinnCtx {
        base: "2b",
        out_root: out,
        code_commit: "test".into(),
        trainer_sha256: "e".repeat(64),
        dense_readout_sha256: "d".repeat(64),
        runner,
    }
}

fn kinds(rows: &[Value]) -> Vec<String> {
    rows.iter()
        .map(|r| r["kind"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn the_grid_runs_in_order_and_a_better_narrow_width_extends_twice() {
    let root = scratch("below");
    let ex = read_export(&export(&root, "role_fit")).unwrap();
    // h64 beats h128; h32 beats h64 (new best, so a second step); h16 is worse.
    let fake = Fake::new(|_, c, _| {
        Some(match (c.hidden, c.weighting) {
            (64, BinnWeighting::None) => 16,
            (32, _) => 18,
            (16, _) => 12,
            _ => 12,
        })
    });
    let out = root.join("cells");
    let rows = run_binn_slot(&ctx(&out, &fake), Encoding::Latency, &ex).unwrap();
    assert_eq!(
        kinds(&rows),
        [
            "job-model-j4-binn-fits-2b",
            "job-model-j4-binn-extension-2b",
            "job-model-j4-binn-extension-2b",
            "job-model-j4-binn-selection-2b"
        ]
    );
    let calls = fake.calls.borrow();
    let order: Vec<(usize, &str, u64)> = calls
        .iter()
        .map(|(_, c, s)| (c.hidden, c.weighting.name(), *s))
        .collect();
    assert_eq!(
        &order[..3],
        &[(64, "none", 0), (64, "none", 1), (64, "none", 2)]
    );
    assert_eq!(
        &order[3..6],
        &[
            (64, "inverse_frequency", 0),
            (64, "inverse_frequency", 1),
            (64, "inverse_frequency", 2)
        ]
    );
    assert_eq!(
        calls.len(),
        12 + 3 + 3,
        "the grid, then two steps at three seeds each"
    );
    // The extensions keep the selected configuration's weighting.
    assert!(
        calls[12..]
            .iter()
            .all(|(_, c, _)| c.weighting == BinnWeighting::None)
    );
    assert_eq!(rows[1]["axis"], "hidden_below");
    assert_eq!(rows[1]["fit"]["config"]["hidden"], 32);
    assert_eq!(rows[2]["step"], 2);
    assert_eq!(rows[2]["fit"]["config"]["hidden"], 16);
    let sel = rows.last().unwrap();
    assert_eq!(sel["selected"], json!({"hidden": 32, "weighting": "none"}));
    assert_eq!(sel["edge_best"], json!([]));
    assert_eq!(sel["label"], LABEL);
    assert_eq!(sel["arm"], "binn_latency");
    assert_eq!(sel["per_seed"].as_array().unwrap().len(), 3);
    assert!(sel["per_seed"][0]["temperature"].is_number());
    // Per-class numbers stay in the 0444 report the row cites.
    let report = PathBuf::from(sel["report_path"].as_str().unwrap());
    assert_eq!(
        sha256_hex(&std::fs::read(&report).unwrap()),
        sel["report_sha256"].as_str().unwrap()
    );
    assert!(!sel.to_string().contains("per_option_f1"));
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(
        std::fs::metadata(&report).unwrap().permissions().mode() & 0o777,
        0o444
    );
    // A slot is selected once.
    assert!(run_binn_slot(&ctx(&out, &fake), Encoding::Latency, &ex).is_err());
}

#[test]
fn a_wide_best_extends_once_when_the_step_is_worse_and_reports_edge_best_after_two() {
    let root = scratch("above");
    let ex = read_export(&export(&root, "role_fit")).unwrap();
    let fake = Fake::new(|_, c, _| {
        Some(if c.hidden == 128 {
            16
        } else if c.hidden == 256 {
            14
        } else {
            12
        })
    });
    let rows = run_binn_slot(&ctx(&root.join("a"), &fake), Encoding::Constant, &ex).unwrap();
    assert_eq!(kinds(&rows).len(), 3, "fits, one extension, selection");
    assert_eq!(rows[1]["axis"], "hidden_above");
    assert_eq!(rows.last().unwrap()["selected"]["hidden"], 128);
    assert_eq!(rows.last().unwrap()["arm"], "binn_constant");
    let fake = Fake::new(|_, c, _| {
        Some(match c.hidden {
            512 => 19,
            256 => 17,
            128 => 15,
            _ => 12,
        })
    });
    let rows = run_binn_slot(&ctx(&root.join("b"), &fake), Encoding::Latency, &ex).unwrap();
    let sel = rows.last().unwrap();
    assert_eq!(sel["selected"]["hidden"], 512);
    assert_eq!(
        sel["edge_best"],
        json!(["hidden_above"]),
        "still at the edge after two steps"
    );
    assert_eq!(kinds(&rows).len(), 4);
}

#[test]
fn ties_go_to_the_smaller_width_then_no_weights_and_a_diverged_seed_is_not_selectable() {
    let root = scratch("ties");
    let ex = read_export(&export(&root, "role_fit")).unwrap();
    // Every grid configuration equal (the extensions worse): h64 none wins on the tie keys.
    let fake = Fake::new(|_, c, _| {
        Some(if c.hidden == 64 || c.hidden == 128 {
            15
        } else {
            10
        })
    });
    let rows = run_binn_slot(&ctx(&root.join("a"), &fake), Encoding::Latency, &ex).unwrap();
    assert_eq!(
        rows.last().unwrap()["selected"],
        json!({"hidden": 64, "weighting": "none"})
    );
    // The best configuration on val has one diverged seed: it is not selectable.
    let fake = Fake::new(|_, c, s| {
        if c.hidden == 128 && c.weighting == BinnWeighting::None {
            if s == 1 { None } else { Some(20) }
        } else {
            Some(14)
        }
    });
    let rows = run_binn_slot(&ctx(&root.join("b"), &fake), Encoding::Latency, &ex).unwrap();
    let fits = rows[0]["fits"].as_array().unwrap();
    let h128 = fits
        .iter()
        .find(|f| f["config"] == json!({"hidden": 128, "weighting": "none"}))
        .unwrap();
    assert_eq!(h128["diverged"], true);
    assert_ne!(
        rows.last().unwrap()["selected"],
        json!({"hidden": 128, "weighting": "none"})
    );
    assert!(binn_select(&[]).is_err());
}

#[test]
fn a_cell_whose_recorded_f1_disagrees_with_its_logits_or_claims_another_label_is_refused() {
    let root = scratch("refuse");
    let ex = read_export(&export(&root, "role_fit")).unwrap();
    let mut fake = Fake::new(|_, _, _| Some(15));
    fake.lie = true;
    let err =
        run_binn_slot(&ctx(&root.join("a"), &fake), Encoding::Latency, &ex).expect_err("refused");
    assert!(err.contains("recomputed"), "{err}");
    // A cell recorded for another encoding, or without the exception's label, is refused.
    let fake = Fake::new(|_, _, _| Some(15));
    let c = BinnConfig {
        hidden: 64,
        weighting: BinnWeighting::None,
    };
    let dir = root.join("one");
    fake.run(&ex, Encoding::Latency, c, 0, &dir).unwrap();
    assert!(read_cell(&dir, &ex, Encoding::Latency, c, 0).is_ok());
    assert!(read_cell(&dir, &ex, Encoding::Constant, c, 0).is_err());
    assert!(read_cell(&dir, &ex, Encoding::Latency, c, 1).is_err());
    let text = std::fs::read_to_string(dir.join("cell.json"))
        .unwrap()
        .replace("UNCALIBRATED", "calibrated");
    std::fs::write(dir.join("cell.json"), text).unwrap();
    assert!(read_cell(&dir, &ex, Encoding::Latency, c, 0).is_err());
    // A cell whose mean is not the export's is refused.
    let dir2 = root.join("two");
    fake.run(&ex, Encoding::Latency, c, 0, &dir2).unwrap();
    std::fs::write(dir2.join("mean.f64"), b"other").unwrap();
    assert!(read_cell(&dir2, &ex, Encoding::Latency, c, 0).is_err());
}

#[test]
fn an_export_whose_file_differs_from_its_meta_is_refused() {
    let root = scratch("export");
    let dir = export(&root, "role_fit");
    assert!(read_export(&dir).is_ok());
    std::fs::write(dir.join("val.raw.f32"), b"tampered").unwrap();
    assert!(
        read_export(&dir)
            .expect_err("refused")
            .contains("val.raw.f32")
    );
}

#[test]
fn completed_cells_are_read_on_resume_not_rerun() {
    let root = scratch("resume");
    let ex = read_export(&export(&root, "role_fit")).unwrap();
    let out = root.join("cells");
    let q = |_: Encoding, c: BinnConfig, _: u64| {
        Some(if c.hidden == 64 || c.hidden == 128 {
            15
        } else {
            10
        })
    };
    let fake = Fake::new(q);
    run_binn_slot(&ctx(&out, &fake), Encoding::Latency, &ex).unwrap();
    assert_eq!(
        fake.calls.borrow().len(),
        15,
        "the grid and one worse step below"
    );
    // The selection report is removed to simulate a run interrupted after the cells.
    let report = out.join("2b/binn_latency/role_fit/report.json");
    std::fs::remove_file(&report).unwrap();
    let again = Fake::new(q);
    run_binn_slot(&ctx(&out, &again), Encoding::Latency, &ex).unwrap();
    assert!(
        again.calls.borrow().is_empty(),
        "every cell was read, none re-run"
    );
}

fn line(row: Value) -> LedgerLine {
    LedgerLine {
        sha256: sha256_hex(row.to_string().as_bytes()),
        row,
    }
}

#[test]
fn freezing_needs_every_selection_and_the_rerun_and_the_supplement_needs_both_bases() {
    let root = scratch("freeze");
    let fake = Fake::new(|_, _, _| Some(15));
    let out = root.join("cells");
    let c = ctx(&out, &fake);
    let mut lines: Vec<LedgerLine> = vec![line(json!({"kind": MANIFEST_KIND, "frozen": []}))];
    for slot in SLOTS {
        let ex = read_export(&export(&root, slot)).unwrap();
        for enc in Encoding::ALL {
            for r in run_binn_slot(&c, enc, &ex).unwrap() {
                lines.push(line(r));
            }
            let partial = binn_frozen_row(&lines, "2b", &"d".repeat(64), "bcc27f6");
            if slot != "seniority" || enc == Encoding::Latency {
                assert!(partial.is_err(), "refused before every selection exists");
            }
        }
    }
    // 2B needs the reproducibility row first.
    assert!(
        binn_frozen_row(&lines, "2b", &"d".repeat(64), "bcc27f6")
            .expect_err("refused")
            .contains("repro")
    );
    let ex = read_export(&export(&root, "role_fit")).unwrap();
    let repro = binn_repro(&c, &ex).unwrap();
    assert_eq!(repro["val_logits_equal"], true);
    assert_eq!(repro["readout_equal"], true);
    assert!(binn_repro(&c, &ex).is_err(), "the rerun is made once");
    lines.push(line(repro));
    // Another dense-readout binary is refused.
    assert!(binn_frozen_row(&lines, "2b", &"f".repeat(64), "bcc27f6").is_err());
    let frozen = binn_frozen_row(&lines, "2b", &"d".repeat(64), "bcc27f6").unwrap();
    assert_eq!(frozen["entries"].as_array().unwrap().len(), 8);
    assert_eq!(frozen["repro_equal"], true);
    assert_eq!(frozen["after_step_8"], false);
    assert_eq!(frozen["label"], LABEL);
    lines.push(line(frozen));
    assert!(
        binn_frozen_row(&lines, "2b", &"d".repeat(64), "bcc27f6").is_err(),
        "written once"
    );
    // The supplement needs both bases' frozen rows.
    assert!(binn_supplement_row(&lines).is_err());
    lines.push(line(json!({"kind": "job-model-j4-binn-frozen-0.8b"})));
    let sup = binn_supplement_row(&lines).unwrap();
    assert_eq!(sup["admits"], json!(["binn_latency", "binn_constant"]));
    assert_eq!(sup["frozen"].as_array().unwrap().len(), 4);
    lines.push(line(sup));
    assert!(binn_supplement_row(&lines).is_err(), "written once");
}
