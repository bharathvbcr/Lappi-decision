//! The base file is hashed once on the host (`provider::hashed_base`) and opened by path later,
//! so a file changed in between must be refused before any device opens: the identity the run
//! checked against its arm would otherwise not be the weights it trains over.
//!
//! Synthetic: a copy of the tiny published fixture in a scratch directory.

#![cfg(target_os = "macos")]

mod tiny_published;

use std::io::Write;
use std::path::PathBuf;

use ojas_qwen35::Snapshot;
use qd_train_metal::args::{Operands, Preflight};
use qd_train_metal::provider;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("qd-base-recheck-{tag}-{}", std::process::id()));
    let _ignored = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    for f in ["config.json", "init.safetensors"] {
        std::fs::copy(tiny_published::dir().join(f), d.join(f)).unwrap();
    }
    d
}

fn snapshot(d: &std::path::Path) -> Snapshot {
    Snapshot::from_files(&d.join("config.json"), &d.join("init.safetensors")).unwrap()
}

/// A nominal pre-flight (not a measurement): the refusal comes before it is read.
fn plan() -> Preflight {
    Preflight {
        label: "tiny-published nominal upper bound (not measured)".to_owned(),
        resident_bytes: 64 << 20,
        points: vec![(16, 128 << 20), (4096, 256 << 20)],
        device_budget_bytes: 4 << 30,
    }
}

/// The snapshot is the one the run took before the change: a grown file no longer parses as one.
fn refused(snap: &Snapshot, base: provider::HashedBase) -> String {
    match provider::open_full(snap, base, Operands::ExactF32, 16, &[16], &plan()) {
        Ok(_) => panic!("a base changed after its hash opened"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_base_grown_after_its_hash_is_refused_before_the_device_opens() {
    let d = scratch("grown");
    let snap = snapshot(&d);
    let base = provider::hashed_base(&snap).unwrap();
    std::fs::OpenOptions::new()
        .append(true)
        .open(d.join("init.safetensors"))
        .unwrap()
        .write_all(b" ")
        .unwrap();
    let e = refused(&snap, base);
    assert!(e.contains("changed since it was hashed"), "{e}");
}

/// A same-size replacement whose modification time is set back to the original's is told by
/// its inode.
#[test]
fn a_base_swapped_for_a_same_size_file_with_the_old_mtime_is_refused() {
    let d = scratch("swapped");
    let path = d.join("init.safetensors");
    let snap = snapshot(&d);
    let base = provider::hashed_base(&snap).unwrap();
    let old_mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    let tmp = d.join("init.safetensors.new");
    std::fs::write(&tmp, &bytes).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&tmp)
        .unwrap()
        .set_modified(old_mtime)
        .unwrap();
    std::fs::rename(&tmp, &path).unwrap();
    let e = refused(&snap, base);
    assert!(e.contains("changed since it was hashed"), "{e}");
}

/// A sharded base: the identity checked against the arm is the composite over the index and every
/// shard, and a shard (not only the index) rewritten after the hash is refused.
#[test]
fn a_sharded_base_is_rechecked_shard_by_shard() {
    let d = scratch("sharded");
    let mut snap = snapshot(&d);
    let shard = d.join("shard-1.safetensors");
    std::fs::copy(d.join("init.safetensors"), &shard).unwrap();
    std::fs::copy(d.join("init.safetensors"), d.join("shard-2.safetensors")).unwrap();
    let index = d.join("model.safetensors.index.json");
    std::fs::write(
        &index,
        r#"{"weight_map":{"x":"shard-1.safetensors","y":"shard-2.safetensors"}}"#,
    )
    .unwrap();
    snap.weights_path.clone_from(&index);
    let base = provider::hashed_base(&snap).unwrap();
    let resolved = qd_train_metal::shards::resolve_base_weights(&index).unwrap();
    assert_eq!(base.sha256(), resolved.composite_sha256);
    base.recheck().unwrap();
    std::fs::OpenOptions::new()
        .append(true)
        .open(&shard)
        .unwrap()
        .write_all(b" ")
        .unwrap();
    let e = base.recheck().unwrap_err().to_string();
    assert!(
        e.contains("shard-1.safetensors changed since it was hashed"),
        "{e}"
    );
}

/// An index beside one shard, as the published 2B base ships, is identified by that shard's own
/// sha256: that is what the arm registers.
#[test]
fn an_index_naming_one_shard_is_that_shard() {
    let d = scratch("one-shard");
    let mut snap = snapshot(&d);
    let shard = d.join("shard-1.safetensors");
    std::fs::copy(d.join("init.safetensors"), &shard).unwrap();
    let index = d.join("model.safetensors.index.json");
    std::fs::write(&index, r#"{"weight_map":{"x":"shard-1.safetensors"}}"#).unwrap();
    let alone = provider::hashed_base(&{
        let mut s = snapshot(&d);
        s.weights_path.clone_from(&shard);
        s
    })
    .unwrap();
    snap.weights_path = index;
    let base = provider::hashed_base(&snap).unwrap();
    assert_eq!(base.path(), shard);
    assert_eq!(base.sha256(), alone.sha256());
}
