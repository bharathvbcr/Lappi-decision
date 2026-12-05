//! Registration 1's `career.jd_*` families through the Rust reader (lane S's jd question).
//!
//! `crates/qd-prep/tests/fixtures/window-shards/jd/shards-plain` is a choice set the Python writer
//! (`write_shards`) wrote for synthetic rows whose family ids are the four `career.jd_*`
//! families, bound to a manifest (`data/pool/train-jd.json`) carrying the same families, with no
//! `window` record. This test uses nothing lane S added, so it runs on the tree before it: if
//! it opens and trains-reads there, nothing in the reader's door, header or sequence checks
//! refuses a jd family. The refusal that exists is the pool allocation's (Python
//! `qd_data` v6-allocation), not the shard format's.

use std::path::PathBuf;

use qd_train::held_out::DataConfig;
use qd_train::shards::{ShardOpen, ShardReader};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../qd-prep/tests/fixtures/window-shards")
}

#[test]
fn a_python_written_jd_family_choice_set_opens_and_reads() {
    let root = root();
    let mut opts = ShardOpen::new(
        DataConfig::default(),
        root.clone(),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_data"),
        qd_train::pool_rule::RunTarget::this_host(),
    );
    opts.expect_rev = Some("oracle-rev-0000000000000000000000000000000000".to_owned());
    opts.allow_stale_code = true;
    let reader = ShardReader::open(
        &root.join("jd/shards-plain"),
        &root.join("data/pool/train-jd.json"),
        &opts,
    )
    .expect("a career.jd_* choice set opens through the door");
    assert_eq!(reader.len(), 62);
    let mut read = 0;
    for batch in reader.batches(1 << 20, 0, 0).expect("batches") {
        read += batch.expect("a batch").sequences.len();
    }
    assert_eq!(read, 62, "every sequence is batched");
}
