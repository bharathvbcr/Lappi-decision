//! [qd_metal::letter_rows]: the rows the letter-logits harness reads and the files it writes. CPU
//! only; no snapshot, no GPU.

use std::path::{Path, PathBuf};

use qd_metal::letter_rows::{
    self, LOGITS_FORMAT, LetterRow, MAX_OPTIONS, MAX_ROW_TOKENS, check_out_dir, parse_rows,
    read_rows, write_arm,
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
