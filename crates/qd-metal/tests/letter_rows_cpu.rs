//! [qd_metal::letter_rows]: the rows the letter-logits harness reads and the files it writes. CPU
//! only; no snapshot, no GPU.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use qd_metal::letter_rows::{
    self, LOGITS_FORMAT, LetterRow, MAX_OPTIONS, MAX_ROW_TOKENS, READOUT_LETTERS,
    TORCH_LOGITS_FORMAT, arm_meta, check_out_dir, check_window, compare_arms, latency_summary,
    parse_rows, read_arm, read_rows, write_arm,
};
use serde_json::json;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "qd-metal-letter-rows-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn eval_line(i: usize) -> String {
    json!({"i": i, "slot": "career.jd_role_fit", "ids": [5, 6, 7], "k": 3, "letters": [32, 33, 34]})
        .to_string()
}

fn sha_hex(bytes: &[u8]) -> String {
    qd_runtime::hex(&qd_runtime::sha256(bytes))
}

#[test]
fn eval_rows_and_gate_rows_parse_and_no_label_is_kept() {
    let gate = json!({"i": 1, "slot": "career.jd_work_mode", "source": "synthetic", "label": 2,
        "ids": [9], "k": 2, "letters": [40, 41]});
    let text = format!("{}\n{}\n", eval_line(0), gate);
    let rows = parse_rows(text.as_bytes()).unwrap();
    assert_eq!(
        rows,
        vec![
            LetterRow {
                i: 0,
                slot: "career.jd_role_fit".into(),
                ids: vec![5, 6, 7],
                k: 3,
                letters: vec![32, 33, 34],
            },
            LetterRow {
                i: 1,
                slot: "career.jd_work_mode".into(),
                ids: vec![9],
                k: 2,
                letters: vec![40, 41],
            },
        ]
    );
}

#[test]
fn bad_rows_are_refused() {
    let base = json!({"i": 0, "slot": "career.jd_role_fit", "ids": [5], "k": 2, "letters": [1, 2]});
    let with = |key: &str, v: serde_json::Value| {
        let mut o = base.clone();
        o[key] = v;
        o.to_string()
    };
    let too_long: Vec<u32> = vec![1; MAX_ROW_TOKENS + 1];
    let many: Vec<u32> = (0..=MAX_OPTIONS as u32).collect();
    let cases = [
        ("unknown key", with("extra", json!(1))),
        ("ordinal", with("i", json!(1))),
        ("slot", with("slot", json!("career.jd_other"))),
        ("empty ids", with("ids", json!([]))),
        ("long ids", with("ids", json!(too_long))),
        ("negative id", with("ids", json!([-1]))),
        ("float id", with("ids", json!([1.5]))),
        ("wide id", with("ids", json!([4_294_967_296u64]))),
        ("k below 2", {
            let mut o = base.clone();
            o["k"] = json!(1);
            o["letters"] = json!([1]);
            o.to_string()
        }),
        ("k above max", {
            let mut o = base.clone();
            o["k"] = json!(many.len());
            o["letters"] = json!(many);
            o.to_string()
        }),
        ("k vs letters", with("k", json!(3))),
        ("repeated letter", with("letters", json!([1, 1]))),
        ("missing key", {
            let mut o = base.clone();
            o.as_object_mut().unwrap().remove("letters");
            o.to_string()
        }),
        ("not an object", "[1, 2]".to_string()),
        ("label without source", with("label", json!(0))),
    ];
    for (what, line) in cases {
        assert!(
            parse_rows(format!("{line}\n").as_bytes()).is_err(),
            "{what} was admitted: {line}"
        );
    }
    assert!(parse_rows(b"").is_err(), "an empty file was admitted");
    let blank = format!("{}\n\n{}\n", eval_line(0), eval_line(1));
    assert!(
        parse_rows(blank.as_bytes()).is_err(),
        "a blank line was admitted"
    );
    assert!(
        parse_rows(b"{\"i\": 0").is_err(),
        "broken JSON was admitted"
    );
}

#[test]
fn the_rows_file_must_hash_to_its_pin() {
    let dir = scratch("pin");
    let path = dir.join("rows.jsonl");
    let text = format!("{}\n", eval_line(0));
    std::fs::write(&path, &text).unwrap();
    assert_eq!(
        read_rows(&path, &sha_hex(text.as_bytes())).unwrap().len(),
        1
    );
    let err = read_rows(&path, &"0".repeat(64)).unwrap_err();
    assert!(err.contains("sha256"), "{err}");
    assert!(read_rows(&path, "not-a-sha").is_err());
}

#[test]
fn rows_under_a_held_out_segment_need_an_output_under_one() {
    let rows = Path::new("/x/build/heldout/quick2/val/rows/rows.jsonl");
    check_out_dir(rows, Path::new("/x/build/heldout/probe/val")).unwrap();
    assert!(check_out_dir(rows, Path::new("/x/build/probe/val")).is_err());
    assert!(check_out_dir(rows, Path::new("/x/build/heldout/../probe")).is_err());
    let gate = Path::new("/x/build/lora-quick2/gate-rows/rows.jsonl");
    check_out_dir(gate, Path::new("/x/build/probe/gate")).unwrap();
}

#[test]
fn the_arm_file_is_n_by_kmax_with_minus_inf_past_k_and_is_never_overwritten() {
    let dir = scratch("write");
    let rows = parse_rows(
        format!(
            "{}\n{}\n",
            eval_line(0),
            json!({"i": 1, "slot": "career.jd_seniority", "ids": [1], "k": 2, "letters": [3, 4]})
        )
        .as_bytes(),
    )
    .unwrap();
    let logits = vec![vec![0.5f32, -1.0, 2.0], vec![3.0f32, 4.0]];
    let sha = write_arm(&dir, "Q", "val", &rows, &logits, &json!({"probe": "t"})).unwrap();
    let bytes = std::fs::read(dir.join("Q.logits.f32")).unwrap();
    assert_eq!(sha, sha_hex(&bytes));
    let vals: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(&vals[..5], &[0.5, -1.0, 2.0, 3.0, 4.0]);
    assert_eq!(vals[5], f32::NEG_INFINITY);
    assert_eq!(vals.len(), 6);
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("Q.index.json")).unwrap()).unwrap();
    assert_eq!(index["format"], LOGITS_FORMAT);
    assert_eq!(index["n"], 2);
    assert_eq!(index["kmax"], 3);
    assert_eq!(index["k"], json!([3, 2]));
    assert_eq!(
        index["slots"],
        json!(["career.jd_role_fit", "career.jd_seniority"])
    );
    assert_eq!(index["ordinals"], json!([0, 1]));
    assert_eq!(index["set"], "val");
    assert_eq!(index["arm"], "Q");
    assert_eq!(index["logits_sha256"], sha);
    assert_eq!(index["probe"], "t");
    let again = write_arm(&dir, "Q", "val", &rows, &logits, &json!({})).unwrap_err();
    assert!(again.contains("exists"), "{again}");
}

#[test]
fn the_writer_refuses_what_it_cannot_lay_out() {
    let dir = scratch("refuse");
    let rows = parse_rows(format!("{}\n", eval_line(0)).as_bytes()).unwrap();
    let short = write_arm(&dir, "A", "val", &rows, &[vec![1.0, 2.0]], &json!({}));
    assert!(short.is_err(), "a row with fewer than k logits was written");
    let nan = write_arm(
        &dir,
        "B",
        "val",
        &rows,
        &[vec![1.0, f32::NAN, 2.0]],
        &json!({}),
    );
    assert!(nan.is_err(), "a non-finite logit was written");
    let count = write_arm(&dir, "C", "val", &rows, &[], &json!({}));
    assert!(count.is_err(), "a row without logits was written");
    let name = write_arm(
        &dir,
        "../D",
        "val",
        &rows,
        &[vec![1.0, 2.0, 3.0]],
        &json!({}),
    );
    assert!(name.is_err(), "an arm name with a path in it was accepted");
    let clash = write_arm(
        &dir,
        "E",
        "val",
        &rows,
        &[vec![1.0, 2.0, 3.0]],
        &json!({"n": 9}),
    );
    assert!(clash.is_err(), "extra metadata overrode a layout key");
}

#[test]
fn the_bf16_state_readout_is_the_torch_dot_in_f32() {
    // Two letters over a 3-wide hidden state; bf16 1.0 = 0x3f80, 2.0 = 0x4000, -0.5 = 0xbf00.
    let hidden = [1.0f32, 2.0, -0.5];
    let emb = [0x3f80u16, 0x3f80, 0x3f80, 0x4000, 0xbf00, 0x0000];
    let got = letter_rows::bf16_state_logits(&hidden, &emb, 2).unwrap();
    assert_eq!(got, vec![2.5, 1.0]);
    assert!(letter_rows::bf16_state_logits(&hidden, &emb[..5], 2).is_err());
}

// ---- 2026-12-04 (Lappi v2 wave 1, lane B): arms read back and compared.

fn row(i: usize, slot: &str, k: usize) -> LetterRow {
    LetterRow {
        i,
        slot: slot.into(),
        ids: vec![1, 2, 3],
        k,
        letters: (0..k as u32).map(|x| 30 + x).collect(),
    }
}

/// Two arms over the same two rows: role_fit (k 2) and work_mode (k 3).
fn two_arms(dir: &Path, a: &[Vec<f32>], b: &[Vec<f32>]) -> (letter_rows::Arm, letter_rows::Arm) {
    let rows = vec![
        row(4, "career.jd_role_fit", 2),
        row(9, "career.jd_work_mode", 3),
    ];
    write_arm(dir, "A", "val", &rows, a, &json!({})).unwrap();
    write_arm(dir, "B", "val", &rows, b, &json!({})).unwrap();
    let ra = read_arm(&dir.join("A.index.json"), &dir.join("A.logits.f32"), None).unwrap();
    let rb = read_arm(&dir.join("B.index.json"), &dir.join("B.logits.f32"), None).unwrap();
    (ra, rb)
}

#[test]
fn an_arm_reads_back_what_write_arm_wrote_and_a_pin_binds_it() {
    let dir = scratch("read-arm");
    let rows = vec![
        row(4, "career.jd_role_fit", 2),
        row(9, "career.jd_work_mode", 3),
    ];
    let logits = vec![vec![1.0, 2.0], vec![3.0, 1.0, 0.0]];
    let sha = write_arm(&dir, "A", "val", &rows, &logits, &json!({})).unwrap();
    let arm = read_arm(
        &dir.join("A.index.json"),
        &dir.join("A.logits.f32"),
        Some(&sha),
    )
    .unwrap();
    assert_eq!(arm.logits, logits, "the -inf padding past k is not read");
    assert_eq!(arm.k, vec![2, 3]);
    assert_eq!(arm.ordinals, vec![4, 9]);
    assert_eq!(arm.logits_sha256, sha);
    let e = read_arm(
        &dir.join("A.index.json"),
        &dir.join("A.logits.f32"),
        Some(&"0".repeat(64)),
    )
    .unwrap_err();
    assert!(e.contains("pinned"), "{e}");
}

#[test]
fn the_torch_scorers_index_is_read_and_a_bad_layout_is_refused() {
    let dir = scratch("read-arm-torch");
    let vals: Vec<u8> = [0.5f32, 1.5, f32::NEG_INFINITY, 2.0, 1.0, 3.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(dir.join("t.f32"), &vals).unwrap();
    let index = json!({"format": TORCH_LOGITS_FORMAT, "n": 2, "kmax": 3, "k": [2, 3],
        "ordinals": [0, 1], "slots": ["career.jd_role_fit", "career.jd_seniority"]});
    std::fs::write(dir.join("t.json"), index.to_string()).unwrap();
    let arm = read_arm(&dir.join("t.json"), &dir.join("t.f32"), None).unwrap();
    assert_eq!(arm.logits, vec![vec![0.5, 1.5], vec![2.0, 1.0, 3.0]]);

    let refused = |index: serde_json::Value, bytes: &[u8], needle: &str| {
        std::fs::write(dir.join("bad.json"), index.to_string()).unwrap();
        std::fs::write(dir.join("bad.f32"), bytes).unwrap();
        let e = read_arm(&dir.join("bad.json"), &dir.join("bad.f32"), None).unwrap_err();
        assert!(e.contains(needle), "{needle:?} not in {e}");
    };
    let mut other = index.clone();
    other["format"] = json!("qd-something-else.v1");
    refused(other, &vals, "format");
    refused(index.clone(), &vals[..20], "bytes");
    let mut wide = index.clone();
    wide["k"] = json!([2, 4]);
    refused(wide, &vals, "k of 4");
    let mut nan = vals.clone();
    nan[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    refused(index, &nan, "non-finite");
}

#[test]
fn the_comparison_follows_its_stated_definitions() {
    let dir = scratch("compare");
    let a = vec![vec![1.0, 2.0], vec![3.0, 1.0, 0.0]];
    let b = vec![vec![1.0, 2.5], vec![1.0, 3.0, 0.0]];
    let (ra, rb) = two_arms(&dir, &a, &b);
    let r = compare_arms(&ra, &rb).unwrap();
    let rel0 = 0.5f64 / 7.25f64.sqrt();
    let rel1 = 8.0f64.sqrt() / 10.0f64.sqrt();
    let close = |x: f64, y: f64| (x - y).abs() < 1e-12;
    assert_eq!(r.overall.n, 2);
    assert_eq!(r.overall.argmax_agree, 1);
    assert_eq!(r.disagreements, vec![9]);
    assert!(
        close(r.overall.max_rel_l2, rel1),
        "{}",
        r.overall.max_rel_l2
    );
    assert_eq!(r.overall.max_rel_l2_ordinal, 9);
    assert!(close(r.overall.mean_rel_l2, (rel0 + rel1) / 2.0));
    assert!(close(
        r.overall.pooled_rel_l2,
        8.25f64.sqrt() / 17.25f64.sqrt()
    ));
    let rf = &r.per_slot["career.jd_role_fit"];
    assert_eq!((rf.n, rf.argmax_agree), (1, 1));
    assert!(close(rf.max_rel_l2, rel0));
    // log_softmax([1, 2]) - log_softmax([1, 2.5]) = ln(e + e^2.5) - ln(e + e^2) - [0, 0.5]
    let z = (1f64.exp() + 2.5f64.exp()).ln() - (1f64.exp() + 2f64.exp()).ln();
    let d0 = [z.abs(), (z - 0.5).abs()];
    assert!(close(rf.max_abs_dlogp, d0[0].max(d0[1])));
    assert!(close(rf.mean_abs_dlogp, (d0[0] + d0[1]) / 2.0));
}

#[test]
fn a_shift_shared_by_every_option_moves_rel_l2_but_no_log_probability() {
    let dir = scratch("compare-shift");
    let b = vec![vec![1.0, 2.0], vec![3.0, 1.0, 0.0]];
    let a: Vec<Vec<f32>> = b
        .iter()
        .map(|r| r.iter().map(|x| x + 4.0).collect())
        .collect();
    let (ra, rb) = two_arms(&dir, &a, &b);
    let r = compare_arms(&ra, &rb).unwrap();
    assert_eq!(r.overall.argmax_agree, 2);
    assert!(r.overall.max_rel_l2 > 1.0);
    assert!(
        r.overall.max_abs_dlogp < 1e-6,
        "{}",
        r.overall.max_abs_dlogp
    );
    assert!(r.overall.max_logprob_rel_l2 < 1e-6);
}

#[test]
fn arms_over_different_rows_are_not_compared() {
    let dir = scratch("compare-rows");
    let a = vec![vec![1.0, 2.0], vec![3.0, 1.0, 0.0]];
    let (ra, rb) = two_arms(&dir, &a, &a);
    let mut moved = ra.clone();
    moved.ordinals[1] = 10;
    assert!(compare_arms(&moved, &rb).unwrap_err().contains("ordinals"));
    let mut slot = ra.clone();
    slot.slots[0] = "career.jd_seniority".into();
    assert!(compare_arms(&slot, &rb).unwrap_err().contains("slots"));
    let mut k = ra;
    k.k[1] = 2;
    assert!(compare_arms(&k, &rb).unwrap_err().contains("k"));
}

/// Two arms with the same layout (ordinals, slots, k) but scored on different rows files: the
/// index's `rows_sha256` is the only thing that tells them apart, and it must be read and compared.
#[test]
fn arms_scored_on_different_rows_files_are_not_compared() {
    let dir = scratch("compare-rows-sha");
    let rows = vec![
        row(4, "career.jd_role_fit", 2),
        row(9, "career.jd_work_mode", 3),
    ];
    let l = vec![vec![1.0, 2.0], vec![3.0, 1.0, 0.0]];
    let pin_a = "a".repeat(64);
    let pin_b = "b".repeat(64);
    write_arm(&dir, "A", "val", &rows, &l, &json!({"rows_sha256": pin_a})).unwrap();
    write_arm(&dir, "B", "val", &rows, &l, &json!({"rows_sha256": pin_b})).unwrap();
    write_arm(&dir, "C", "val", &rows, &l, &json!({"rows_sha256": pin_a})).unwrap();
    let read = |n: &str| {
        read_arm(
            &dir.join(format!("{n}.index.json")),
            &dir.join(format!("{n}.logits.f32")),
            None,
        )
        .unwrap()
    };
    let (a, b, c) = (read("A"), read("B"), read("C"));
    let err = compare_arms(&a, &b).expect_err("arms over different rows files were compared");
    assert!(err.contains("rows"), "{err}");
    assert!(compare_arms(&a, &c).is_ok());
}

/// Ruling R8 (2026-12-05): eval and serve score at a registered window; two arms scored at
/// different windows are not compared (an index without one is the pre-R8 layout and is not checked).
#[test]
fn arms_scored_at_different_windows_are_not_compared() {
    let dir = scratch("compare-window");
    let rows = vec![
        row(4, "career.jd_role_fit", 2),
        row(9, "career.jd_work_mode", 3),
    ];
    let l = vec![vec![1.0, 2.0], vec![3.0, 1.0, 0.0]];
    write_arm(&dir, "A", "val", &rows, &l, &json!({"window": 4096})).unwrap();
    write_arm(&dir, "B", "val", &rows, &l, &json!({"window": 2048})).unwrap();
    write_arm(&dir, "C", "val", &rows, &l, &json!({"window": 4096})).unwrap();
    write_arm(&dir, "D", "val", &rows, &l, &json!({"window": "4096"})).unwrap();
    let read = |n: &str| {
        read_arm(
            &dir.join(format!("{n}.index.json")),
            &dir.join(format!("{n}.logits.f32")),
            None,
        )
    };
    let (a, b, c) = (read("A").unwrap(), read("B").unwrap(), read("C").unwrap());
    let err = compare_arms(&a, &b).expect_err("arms at different windows were compared");
    assert!(err.contains("window"), "{err}");
    assert!(compare_arms(&a, &c).is_ok());
    assert!(read("D").is_err(), "a window that is not a count was read");
}

/// Different row counts are refused by name, before any per-row field is compared.
#[test]
fn arms_with_different_row_counts_are_refused_by_count() {
    let dir = scratch("compare-n");
    let long = vec![
        row(4, "career.jd_role_fit", 2),
        row(9, "career.jd_work_mode", 3),
    ];
    write_arm(
        &dir,
        "A",
        "val",
        &long,
        &[vec![1.0, 2.0], vec![3.0, 1.0, 0.0]],
        &json!({}),
    )
    .unwrap();
    write_arm(&dir, "B", "val", &long[..1], &[vec![1.0, 2.0]], &json!({})).unwrap();
    let a = read_arm(&dir.join("A.index.json"), &dir.join("A.logits.f32"), None).unwrap();
    let b = read_arm(&dir.join("B.index.json"), &dir.join("B.logits.f32"), None).unwrap();
    let err = compare_arms(&a, &b).unwrap_err();
    assert!(err.contains("2 rows") && err.contains("1 rows"), "{err}");
}

#[test]
fn latency_percentiles_are_nearest_rank() {
    let s = latency_summary(&[5.0, 1.0, 3.0, 2.0, 4.0]);
    assert_eq!(s["n"], json!(5));
    assert_eq!(s["p50_ms"], json!(3.0));
    assert_eq!(s["p90_ms"], json!(5.0));
    assert_eq!(s["max_ms"], json!(5.0));
    assert_eq!(s["mean_ms"], json!(3.0));
    assert_eq!(latency_summary(&[]), json!(null));
}

/// The index contract between the harness and the gate: the metadata the harness writes
/// (`arm_meta` over its common block) reads back through `read_arm` as the arm's rows pin, model
/// pin, readout and window, and a block missing one of them is refused before anything is written.
#[test]
fn the_harness_index_metadata_reads_back_as_the_arms_pins() {
    let dir = scratch("arm-meta");
    let rows = vec![row(4, "career.jd_role_fit", 2)];
    let common = json!({"model_sha256": "m".repeat(64), "rows_sha256": "r".repeat(64),
                        "window": 4096, "probe": "p"});
    let meta = arm_meta(&common, "served: Model::score", READOUT_LETTERS).unwrap();
    let sha = write_arm(&dir, "A", "val", &rows, &[vec![1.0, 2.0]], &meta).unwrap();
    let a = read_arm(
        &dir.join("A.index.json"),
        &dir.join("A.logits.f32"),
        Some(&sha),
    )
    .unwrap();
    assert_eq!(a.readout_id.as_deref(), Some("letters"));
    assert_eq!(a.window, Some(4096));
    assert_eq!(a.model_sha256, Some("m".repeat(64)));
    assert_eq!(a.rows_sha256, Some("r".repeat(64)));
    for (key, bad) in [
        ("window", json!(null)),
        ("window", json!(0)),
        ("window", json!(MAX_ROW_TOKENS + 1)),
        ("model_sha256", json!(null)),
        ("rows_sha256", json!("")),
        ("readout_id", json!("letters")),
    ] {
        let mut c = common.clone();
        c[key] = bad.clone();
        assert!(
            arm_meta(&c, "served", READOUT_LETTERS).is_err(),
            "{key} = {bad} was written"
        );
    }
}

/// The registration's eval window, as `qd_metal::window::scoring_window` reads it.
fn eval_window(tokens: u64) -> qd_runtime::window::Window {
    qd_metal::window::scoring_window(
        &json!({"window": {"eval": {"tokens": tokens}, "serve": {"tokens": tokens}}}),
    )
    .unwrap()
}

/// A row the registered cut could not have produced is refused by ordinal, never cut. Lane T's
/// cut keeps at most the window less the answer token (`Window::prompt_budget`,
/// qd-runtime window.rs), so at a window of 11 a 10-id row is scored and at a window of 10 the
/// same row is refused: the boundary on both sides. (Until lane INT3 this test admitted a row of
/// exactly `window` ids, which no row fitted by the registered cut can hold.)
#[test]
fn a_row_over_the_window_is_refused_not_cut() {
    let mut rows = vec![
        row(4, "career.jd_role_fit", 2),
        row(9, "career.jd_work_mode", 3),
    ];
    rows[1].ids = vec![7; 10];
    assert!(check_window(&rows, &eval_window(11)).is_ok());
    let err = check_window(&rows, &eval_window(10)).expect_err("a row at the window was scored");
    assert!(err.contains("row 9") && err.contains("10 ids"), "{err}");
    assert!(err.contains("9 prompt tokens"), "{err}");
    let err = check_window(&rows, &eval_window(9)).expect_err("a row over the window was scored");
    assert!(err.contains("row 9"), "{err}");
    assert!(check_window(&rows, &eval_window(MAX_ROW_TOKENS as u64 + 1)).is_err());
    // A train window is not a scoring window.
    let train = qd_runtime::window::Window::from_registration(
        &json!({"window": {"train": {"tokens": 64}}}),
        qd_runtime::window::WindowPath::Train,
    )
    .unwrap();
    assert!(check_window(&rows, &train).is_err());
}
