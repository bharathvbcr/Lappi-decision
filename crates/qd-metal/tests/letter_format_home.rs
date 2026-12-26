//! The letter-logits format moved to `qd_train::letter_logits`; `qd_metal::letter_rows` re-exports
//! it. These are the same types and functions, not copies: a value made through one path is the
//! other path's type, and an arm written through qd-metal's path reads back through qd-train's.
#![cfg(target_os = "macos")]

use std::any::TypeId;

use serde_json::json;

#[test]
fn qd_metal_re_exports_the_one_format_owner() {
    assert_eq!(
        TypeId::of::<qd_metal::letter_rows::Arm>(),
        TypeId::of::<qd_train::letter_logits::Arm>()
    );
    assert_eq!(
        TypeId::of::<qd_metal::letter_rows::LetterRow>(),
        TypeId::of::<qd_train::letter_logits::LetterRow>()
    );
    assert_eq!(
        qd_metal::letter_rows::LOGITS_FORMAT,
        qd_train::letter_logits::LOGITS_FORMAT
    );
    assert_eq!(
        qd_metal::window::ROWS_FORMAT,
        qd_train::score_door::PREPASS_FORMAT
    );
    let dir = std::env::temp_dir().join(format!("qd-metal-format-home-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let row: qd_train::letter_logits::LetterRow = qd_metal::letter_rows::LetterRow {
        i: 0,
        slot: "career.jd_role_fit".into(),
        ids: vec![1],
        k: 2,
        letters: vec![3, 4],
    };
    let sha =
        qd_metal::letter_rows::write_arm(&dir, "M", "gate", &[row], &[vec![1.0, 2.0]], &json!({}))
            .unwrap();
    let arm: qd_metal::letter_rows::Arm = qd_train::letter_logits::read_arm(
        &dir.join("M.index.json"),
        &dir.join("M.logits.f32"),
        Some(&sha),
    )
    .unwrap();
    assert_eq!(arm.logits, vec![vec![1.0, 2.0]]);
}
