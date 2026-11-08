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
    HeldOutLayer, assert_path_not_held_out, check_training_path, held_out_identities,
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
    assert_eq!(check_training_path(&f, &config, &tmp).unwrap(), 1);
}

#[test]
fn a_training_side_twin_pair_is_admitted_and_its_count_returned() {
    let (tmp, _held, config) = tree("hl-twins");
    let a = tmp.join("train").join("a.jsonl");
    let b = tmp.join("train").join("b.jsonl");
    std::fs::write(&a, b"{}\n").unwrap();
    std::fs::hard_link(&a, &b).unwrap();
    assert_eq!(check_training_path(&a, &config, &tmp).unwrap(), 2);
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
    assert!(held_out_identities(&config, &tmp).is_err());
}

#[test]
fn no_held_out_root_on_disk_means_an_empty_set() {
    let tmp = scratch("hl-noroot");
    let config = config_with_root(&tmp.join("never-created"));
    assert!(held_out_identities(&config, &tmp).unwrap().is_empty());
}

#[test]
fn a_directory_member_is_not_a_hardlink_question() {
    let (tmp, _held, config) = tree("hl-dir");
    let d = tmp.join("train").join("sub");
    std::fs::create_dir_all(d.join("inner")).unwrap();
    assert_eq!(check_training_path(&d, &config, &tmp).unwrap(), 1);
}
