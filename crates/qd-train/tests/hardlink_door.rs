//! The behaviour half of the hardlink ruling, through the PRE-EXISTING public door only
//! (`assert_path_not_held_out`, `ShardReader::open`), so it also runs against the pre-fix source,
//! where a training path that is another name for a held-out file was admitted. The refusal is the
//! held-out file's link count: a training path aliasing it raises that count to two.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::{copy_dir, fixture, fixture_open, scratch};
use qd_train::files::OsFiles;
use qd_train::held_out::{
    DEFAULT_HELD_OUT_FAMILIES, DEFAULT_HELD_OUT_PATH_MARKERS, DEFAULT_SEED, DataConfig,
    assert_path_not_held_out,
};
use qd_train::shards::{ShardReader, TOKENS_NAME};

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

#[test]
fn a_training_path_hardlinked_to_a_held_out_file_is_refused() {
    let (tmp, held, config) = tree("hl-held");
    let secret = held.join("secret.jsonl");
    std::fs::write(&secret, b"{\"held\":\"out\"}\n").unwrap();
    let stolen = tmp.join("train").join("stolen.jsonl");
    std::fs::hard_link(&secret, &stolen).unwrap();
    let err = assert_path_not_held_out(&stolen, &config, &tmp)
        .expect_err("a hard link to a held-out file is refused");
    assert!(err.to_string().contains("st_nlink = 2"), "{err}");
}

#[test]
fn a_symlink_to_a_file_hardlinked_to_held_out_data_is_refused() {
    let (tmp, held, config) = tree("hl-symlink");
    let secret = held.join("secret.jsonl");
    std::fs::write(&secret, b"x").unwrap();
    let twin = tmp.join("twin.jsonl");
    std::fs::hard_link(&secret, &twin).unwrap();
    let link = tmp.join("train").join("rows.jsonl");
    std::os::unix::fs::symlink(&twin, &link).unwrap();
    assert_path_not_held_out(&link, &config, &tmp).expect_err("refused through the symlink");
}

#[test]
fn a_shard_member_hardlinked_to_held_out_data_is_refused_by_the_sweep() {
    let (tmp, held, config) = tree("hl-shard");
    let dir = tmp.join("train").join("set");
    copy_dir(&fixture().join("shards").join("train"), &dir);
    let secret = held.join("tokens-copy");
    std::fs::copy(dir.join(TOKENS_NAME), &secret).unwrap();
    std::fs::remove_file(dir.join(TOKENS_NAME)).unwrap();
    std::fs::hard_link(&secret, dir.join(TOKENS_NAME)).unwrap();
    let mut opts = fixture_open(Arc::new(OsFiles));
    opts.config = config;
    let manifest = fixture().join("data").join("pool").join("train.json");
    let err = ShardReader::open(&dir, &manifest, &opts)
        .err()
        .expect("a member that is a held-out file's other name is refused");
    let v = err.held_out().expect("a rule-3 refusal");
    assert!(v.actual.contains("st_nlink = 2"), "{v}");
}
