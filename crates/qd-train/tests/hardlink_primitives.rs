//! The per-member primitives of rule 3's hardlink and swap checks (card ft-c5ea3e71, item 8).
//!
//! `MemberIdentity` is the Rust form of Python's `MemberIdentities` + `open_shard_member`
//! (`python/qd_train/shards.py`): the sweep records `(st_dev, st_ino)` of each member, and the
//! opener proves the descriptor it holds is that file, with one name. The check runs on the
//! OPENED handle, not the path, so a name added or a file swapped after the sweep is seen.

use std::fs::File;
use std::path::PathBuf;

use qd_train::held_out::{
    DoorError, HeldOutLayer, HeldOutViolation, MemberIdentity, refuse_multiply_linked,
};

fn held(e: DoorError) -> HeldOutViolation {
    match e {
        DoorError::HeldOut(v) => v,
        other => panic!("expected a rule-3 refusal, got {other}"),
    }
}

fn scratch(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("qd-hl-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_single_link_regular_file_passes_and_a_directory_is_skipped() {
    let dir = scratch("single");
    let f = dir.join("f");
    std::fs::write(&f, b"x").unwrap();
    refuse_multiply_linked(&std::fs::metadata(&f).unwrap(), &f).unwrap();
    std::fs::create_dir_all(dir.join("d/inner")).unwrap();
    let d = dir.join("d");
    let meta = std::fs::metadata(&d).unwrap();
    refuse_multiply_linked(&meta, &d).expect("a directory's link count is above one by design");
}

#[test]
fn a_second_name_is_refused_naming_the_count_and_the_path() {
    let dir = scratch("second");
    let f = dir.join("f");
    std::fs::write(&f, b"x").unwrap();
    std::fs::hard_link(&f, dir.join("g")).unwrap();
    let v = refuse_multiply_linked(&std::fs::metadata(&f).unwrap(), &f).unwrap_err();
    assert_eq!(v.layer, HeldOutLayer::MultiplyLinked);
    assert!(
        v.actual.contains("st_nlink = 2") && v.actual.contains("/f"),
        "{v}"
    );
}

#[test]
fn a_link_made_after_the_sweep_is_seen_on_the_opened_handle() {
    let dir = scratch("toctou");
    let f = dir.join("f");
    std::fs::write(&f, b"x").unwrap();
    let swept = MemberIdentity::swept(&f).expect("one name at the sweep");
    std::fs::hard_link(&f, dir.join("later")).unwrap();
    let handle = File::open(&f).unwrap();
    // Same (dev, ino): the identity alone passes it, only the link count on the handle shows it.
    let v = swept
        .assert_opened(&handle.metadata().unwrap(), &f)
        .unwrap_err();
    assert!(v.actual.contains("st_nlink = 2"), "{v}");
}

#[test]
fn a_regular_file_swapped_for_another_between_the_sweep_and_the_open_is_refused() {
    let dir = scratch("swap");
    let f = dir.join("f");
    std::fs::write(&f, b"checked").unwrap();
    let swept = MemberIdentity::swept(&f).unwrap();
    let decoy = dir.join("decoy");
    std::fs::write(&decoy, b"swapped").unwrap();
    std::fs::rename(&decoy, &f).unwrap();
    let handle = File::open(&f).unwrap();
    let v = swept
        .assert_opened(&handle.metadata().unwrap(), &f)
        .unwrap_err();
    assert!(
        v.detail.contains("replaced between the check and the open"),
        "{v}"
    );
}

#[test]
fn the_untouched_file_matches_its_own_sweep_identity() {
    let dir = scratch("same");
    let f = dir.join("f");
    std::fs::write(&f, b"x").unwrap();
    let swept = MemberIdentity::swept(&f).unwrap();
    let handle = File::open(&f).unwrap();
    swept
        .assert_opened(&handle.metadata().unwrap(), &f)
        .unwrap();
}

#[test]
fn a_sweep_of_a_file_that_already_has_two_names_is_refused() {
    let dir = scratch("sweep2");
    let f = dir.join("f");
    std::fs::write(&f, b"x").unwrap();
    std::fs::hard_link(&f, dir.join("g")).unwrap();
    let v = held(MemberIdentity::swept(&f).unwrap_err());
    assert_eq!(v.layer, HeldOutLayer::MultiplyLinked);
}
