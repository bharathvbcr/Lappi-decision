//! The letter-logits format in its own crate (`qd_train::letter_logits`), which builds on Linux:
//! what `write_arm` and `write_d17_arm` write, `read_arm` reads back, and the window bound a scored
//! row is held to. No Metal, no snapshot.

use std::path::PathBuf;

use qd_runtime::window::{Window, WindowPath};
use qd_train::letter_logits::{
    D17_LOGITS_FORMAT, D17_WIDTH, LOGITS_FORMAT, LetterRow, arm_meta, check_prompt_tokens,
    check_window, read_arm, write_arm, write_d17_arm,
};
use serde_json::json;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "qd-train-letter-logits-{}-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn row(i: usize, slot: &str, k: usize) -> LetterRow {
    LetterRow {
        i,
        slot: slot.to_owned(),
        ids: vec![1, 2, 3],
        k,
        letters: (10..10 + k as u32).collect(),
    }
}

fn eval_window(tokens: u64) -> Window {
    Window::from_registration(
        &json!({"window": {"eval": {"tokens": tokens}, "serve": {"tokens": tokens}}}),
        WindowPath::Eval,
    )
    .unwrap()
}

#[test]
fn write_arm_then_read_arm_round_trips_the_logits_and_the_pins() {
    let dir = scratch("letters");
    let rows = vec![
        row(0, "career.jd_role_fit", 3),
        row(1, "career.jd_seniority", 2),
    ];
    let logits = vec![vec![0.5f32, -1.0, 2.0], vec![3.0f32, 4.0]];
    let common = json!({"model_sha256": "m".repeat(64), "rows_sha256": "r".repeat(64),
                        "window": 4096});
    let meta = arm_meta(&common, "served letters", "letters").unwrap();
    let sha = write_arm(&dir, "A", "gate", &rows, &logits, &meta).unwrap();
    let arm = read_arm(
        &dir.join("A.index.json"),
        &dir.join("A.logits.f32"),
        Some(&sha),
    )
    .unwrap();
    assert_eq!(arm.format, LOGITS_FORMAT);
    assert_eq!(arm.logits, logits);
    assert_eq!(arm.k, vec![3, 2]);
    assert_eq!(arm.ordinals, vec![0, 1]);
    assert_eq!(arm.logits_sha256, sha);
    assert_eq!(arm.window, Some(4096));
    assert_eq!(arm.readout_id.as_deref(), Some("letters"));
    assert_eq!(arm.model_sha256, Some("m".repeat(64)));
    // The bytes are the torch layout: [n, kmax] little-endian f32, -inf past a row's k.
    let bytes = std::fs::read(dir.join("A.logits.f32")).unwrap();
    assert_eq!(bytes.len(), 2 * 3 * 4);
    assert_eq!(
        f32::from_le_bytes(bytes[20..24].try_into().unwrap()),
        f32::NEG_INFINITY
    );
    // A pin the file does not hash to is refused; an existing arm is never overwritten.
    assert!(
        read_arm(
            &dir.join("A.index.json"),
            &dir.join("A.logits.f32"),
            Some(&"0".repeat(64))
        )
        .is_err()
    );
    assert!(write_arm(&dir, "A", "gate", &rows, &logits, &meta).is_err());
}

#[test]
fn a_d17_arm_round_trips_all_seventeen_rows() {
    let dir = scratch("d17");
    let rows = vec![row(4, "career.jd_work_mode", 3)];
    let logits = vec![
        (0..D17_WIDTH)
            .map(|j| j as f32 * 0.25)
            .collect::<Vec<f32>>(),
    ];
    let sha = write_d17_arm(&dir, "D", "gate", &rows, &logits, &json!({})).unwrap();
    let arm = read_arm(
        &dir.join("D.index.json"),
        &dir.join("D.logits.f32"),
        Some(&sha),
    )
    .unwrap();
    assert_eq!(arm.format, D17_LOGITS_FORMAT);
    assert_eq!(arm.k, vec![D17_WIDTH]);
    assert_eq!(arm.logits, logits);
}

#[cfg(unix)]
#[test]
fn a_symlinked_index_or_logits_file_is_refused_by_the_reader() {
    let dir = scratch("link");
    let rows = vec![row(0, "career.jd_role_fit", 2)];
    write_arm(&dir, "L", "gate", &rows, &[vec![1.0, 2.0]], &json!({})).unwrap();
    let (index, logits) = (dir.join("L.index.json"), dir.join("L.logits.f32"));
    assert!(read_arm(&index, &logits, None).is_ok());
    std::os::unix::fs::symlink(&index, dir.join("link.json")).unwrap();
    let e = read_arm(&dir.join("link.json"), &logits, None).unwrap_err();
    assert!(e.contains("the index"), "{e}");
    std::os::unix::fs::symlink(&logits, dir.join("link.f32")).unwrap();
    let e = read_arm(&index, &dir.join("link.f32"), None).unwrap_err();
    assert!(e.contains("the logits file"), "{e}");
}

#[test]
fn the_window_bound_is_the_prompt_budget_on_both_sides() {
    let mut rows = vec![row(9, "career.jd_role_fit", 2)];
    rows[0].ids = vec![7; 10];
    assert!(check_window(&rows, &eval_window(11)).is_ok());
    let e = check_window(&rows, &eval_window(10)).unwrap_err();
    assert!(e.contains("row 9") && e.contains("9 prompt tokens"), "{e}");
    assert!(check_prompt_tokens(&"x", 9, &eval_window(10)).is_ok());
    assert!(check_prompt_tokens(&"x", 10, &eval_window(10)).is_err());
}
