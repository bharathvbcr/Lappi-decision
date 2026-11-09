//! Rule 3 and hardlinks at the Rust door (card ft-c5ea3e71, item 8; Fable's ruling, option c).
//! Mirror of `python/tests/test_hardlink_refusal.py`.
//!
//! A hardlink into held-out data is a second name no path layer sees, but it is the same inode.
//! The door builds the `(st_dev, st_ino)` set of every file under the configured held-out roots
//! and refuses a training member in it; it refuses outright a held-out file that itself has
//! `st_nlink > 1`. A training member with `st_nlink > 1` that shares no inode with held-out data
//! (a pool twin pair) is ADMITTED and its count returned. Nothing is relinked.

mod common;

use std::path::{Path, PathBuf};

use common::scratch;
use qd_train::held_out::{
    DEFAULT_HELD_OUT_FAMILIES, DEFAULT_HELD_OUT_PATH_MARKERS, DEFAULT_SEED, DataConfig, DoorError,
    HeldOutLayer, HeldOutScan, assert_path_not_held_out, check_held_out_links, check_training_path,
    check_training_path_scanned,
};

fn config_with_root(root: &Path) -> DataConfig {
    DataConfig::new(
        DEFAULT_HELD_OUT_FAMILIES
            .iter()
            .map(|s| (*s).to_owned())
            .collect(),
        vec![root.to_path_buf()],
        DEFAULT_HELD_OUT_PATH_MARKERS
            .iter()
            .map(|s| (*s).to_owned())
            .collect(),
        DEFAULT_SEED,
    )
    .expect("a valid config")
}

/// A scratch tree with `heldout/` (the configured root) and `train/` side by side.
fn tree(tag: &str) -> (PathBuf, PathBuf, DataConfig) {
    let tmp = scratch(tag);
    let held = tmp.join("heldout");
    std::fs::create_dir_all(&held).unwrap();
    std::fs::create_dir_all(tmp.join("train")).unwrap();
    let config = config_with_root(&held);
    (tmp, held, config)
}

fn violation(e: DoorError) -> qd_train::held_out::HeldOutViolation {
    match e {
        DoorError::HeldOut(v) => v,
        other => panic!("expected a rule-3 refusal, got {other}"),
    }
}

#[test]
fn control_a_single_name_file_is_admitted_and_counts_one() {
    let (tmp, _held, config) = tree("hl-control");
    let f = tmp.join("train").join("rows.jsonl");
    std::fs::write(&f, b"{}\n").unwrap();
    assert_eq!(check_training_path(&f, &config, &tmp).unwrap().count, 1);
}

#[test]
fn a_training_side_twin_pair_is_admitted_and_its_count_returned() {
    let (tmp, _held, config) = tree("hl-twins");
    let a = tmp.join("train").join("a.jsonl");
    let b = tmp.join("train").join("b.jsonl");
    std::fs::write(&a, b"{}\n").unwrap();
    std::fs::hard_link(&a, &b).unwrap();
    let found = check_training_path(&a, &config, &tmp).unwrap();
    assert_eq!(found.count, 2);
    assert_path_not_held_out(&b, &config, &tmp).expect("a twin pair shares no inode with held-out");
}

#[test]
fn a_held_out_file_with_two_names_is_refused_whenever_a_linked_member_is_checked() {
    let (tmp, held, config) = tree("hl-held2");
    let secret = held.join("secret.jsonl");
    std::fs::write(&secret, b"x").unwrap();
    std::fs::hard_link(&secret, held.join("second-name.jsonl")).unwrap();
    let a = tmp.join("train").join("a.jsonl");
    std::fs::write(&a, b"{}\n").unwrap();
    std::fs::hard_link(&a, tmp.join("train").join("b.jsonl")).unwrap();
    let v = violation(assert_path_not_held_out(&a, &config, &tmp).unwrap_err());
    assert_eq!(v.layer, HeldOutLayer::HardlinkedHeldOut);
    assert!(v.actual.contains("st_nlink = 2"), "{v}");
    assert!(check_held_out_links(&config, &tmp).is_err());
}

#[test]
fn an_absent_held_out_root_is_admitted_and_reported() {
    let tmp = scratch("hl-noroot");
    let config = config_with_root(&tmp.join("never-created"));
    let absent = check_held_out_links(&config, &tmp).unwrap();
    assert_eq!(absent.len(), 1, "the absent root is reported, never silent");
}

#[test]
fn a_directory_member_is_not_a_hardlink_question() {
    let (tmp, _held, config) = tree("hl-dir");
    let d = tmp.join("train").join("sub");
    std::fs::create_dir_all(d.join("inner")).unwrap();
    assert_eq!(check_training_path(&d, &config, &tmp).unwrap().count, 1);
}

/// The adversary's case [9]: a held-out root that cannot be examined (its parent has mode 000, so
/// the stat fails with EACCES) is NOT an absent root. The walk used `is_dir()` (false on EACCES)
/// and admitted a hardlinked member.
#[test]
fn a_held_out_root_that_cannot_be_examined_is_refused_not_read_as_absent() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = scratch("hl-eacces");
    let locked = tmp.join("locked");
    let held = locked.join("heldout");
    std::fs::create_dir_all(&held).unwrap();
    let secret = held.join("secret.jsonl");
    std::fs::write(&secret, b"x").unwrap();
    let stolen = tmp.join("stolen.jsonl");
    std::fs::hard_link(&secret, &stolen).unwrap();
    let config = config_with_root(&held);
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
    // a process that can still read the directory (root) cannot show the failure
    let skip = std::fs::metadata(&held).is_ok();
    let got = assert_path_not_held_out(&stolen, &config, &tmp);
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    if !skip {
        let err = got.expect_err("an unexaminable held-out root is refused");
        assert!(err.to_string().contains("cannot be examined"), "{err}");
    }
}

/// The adversary's cost finding: every multiply-linked member re-walked the held-out tree. One
/// scan per sweep runs the walk once.
#[test]
fn n_twins_in_one_sweep_trigger_one_held_out_walk() {
    let (tmp, held, config) = tree("hl-onewalk");
    std::fs::write(held.join("one.jsonl"), b"x").unwrap();
    let mut scan = HeldOutScan::new(&config, &tmp);
    for i in 0..5 {
        let a = tmp.join("train").join(format!("t{i}-a.jsonl"));
        std::fs::write(&a, b"{}\n").unwrap();
        std::fs::hard_link(&a, tmp.join("train").join(format!("t{i}-b.jsonl"))).unwrap();
        assert_eq!(
            check_training_path_scanned(&a, &config, &tmp, &mut scan)
                .unwrap()
                .count,
            2
        );
    }
    assert_eq!(scan.walks(), 1);
    // a single-name member never walks
    let solo = tmp.join("train").join("solo.jsonl");
    std::fs::write(&solo, b"{}\n").unwrap();
    let mut fresh = HeldOutScan::new(&config, &tmp);
    check_training_path_scanned(&solo, &config, &tmp, &mut fresh).unwrap();
    assert_eq!(fresh.walks(), 0);
}
