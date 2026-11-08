//! Rule 3 and hardlinks at the Rust reader: a training member with `st_nlink > 1` is refused
//! (card ft-c5ea3e71, item 8; Fable's ruling: refuse, measure the on-disk count first, never
//! relink). Mirror of `python/tests/test_hardlink_refusal.py`.
//!
//! A hardlink into held-out data is an ordinary second name in a training directory, so no
//! path-based layer sees it. These tests drive the public door: the per-entry sweep
//! (`ShardReader::open`) and the manifest open (`open_training_manifest`).

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{copy_dir, fixture, fixture_open, scratch};
use qd_train::files::OsFiles;
use qd_train::held_out::{DataConfig, open_training_manifest};
use qd_train::shards::{ShardReader, TOKENS_NAME};

fn train_shards() -> PathBuf {
    fixture().join("shards").join("train")
}

fn train_manifest() -> PathBuf {
    fixture().join("data").join("pool").join("train.json")
}

fn open(shards: &Path) -> Result<ShardReader, qd_train::shards::ShardError> {
    ShardReader::open(shards, &train_manifest(), &fixture_open(Arc::new(OsFiles)))
}

#[test]
fn control_a_single_link_shard_set_is_admitted() {
    let dir = scratch("hl-control").join("train");
    copy_dir(&train_shards(), &dir);
    open(&dir).expect("a shard set whose members each have one name opens");
}

#[test]
fn a_member_hardlinked_to_another_file_is_refused_by_the_sweep() {
    let tmp = scratch("hl-member");
    let dir = tmp.join("train");
    copy_dir(&train_shards(), &dir);
    // The member's other name is elsewhere (held-out data would be): st_nlink becomes 2.
    std::fs::hard_link(dir.join(TOKENS_NAME), tmp.join("other-name")).expect("hard_link");
    let err = open(&dir)
        .err()
        .expect("a member with two names is refused");
    let v = err.held_out().expect("a rule-3 refusal, not an io error");
    assert!(v.actual.contains("st_nlink = 2"), "{v}");
    assert!(v.actual.contains(TOKENS_NAME), "names the member: {v}");
}

#[test]
fn a_symlink_member_to_a_hardlinked_file_is_refused() {
    let tmp = scratch("hl-symlink");
    let dir = tmp.join("train");
    copy_dir(&train_shards(), &dir);
    let real = tmp.join("real");
    std::fs::rename(dir.join(TOKENS_NAME), &real).expect("rename");
    std::fs::hard_link(&real, tmp.join("twin")).expect("hard_link");
    std::os::unix::fs::symlink(&real, dir.join(TOKENS_NAME)).expect("symlink");
    let err = open(&dir).err().expect("refused");
    let text = err.to_string();
    assert!(text.contains("st_nlink = 2"), "{text}");
}

#[test]
fn a_directory_member_is_not_refused_for_its_link_count() {
    let dir = scratch("hl-dir").join("train");
    copy_dir(&train_shards(), &dir);
    std::fs::create_dir_all(dir.join("sub").join("inner")).expect("mkdir");
    // A directory holding a directory has a link count above one by construction.
    if let Err(e) = open(&dir) {
        assert!(!e.to_string().contains("st_nlink"), "{e}");
    }
}

#[test]
fn a_manifest_with_a_second_name_is_refused_before_it_is_read() {
    let tmp = scratch("hl-manifest");
    let manifest = tmp.join("train.json");
    std::fs::copy(train_manifest(), &manifest).expect("copy");
    let config = DataConfig::default();
    open_training_manifest(&manifest, &config, &tmp, false, &OsFiles)
        .expect("control: one name, opens");
    std::fs::hard_link(&manifest, tmp.join("second-name.json")).expect("hard_link");
    let err = open_training_manifest(&manifest, &config, &tmp, false, &OsFiles)
        .expect_err("a manifest with two names is refused");
    assert!(err.to_string().contains("st_nlink = 2"), "{err}");
}
