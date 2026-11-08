//! An over-long line is refused by qd-prep's caller-record guard at the PRODUCTION bound, never
//! skipped (GAP-POOL-GUARD-OVERLONG-LINE-UNSCANNED-PYTHON-AND-RUST-2026-10-17; Fable's ruling 2:
//! 8 MiB is one shared bound, the readers' own per-line bound). Public API only, so these run
//! against the pre-fix source too, where a line over the old bound was skipped and the file passed.

use std::path::PathBuf;

use qd_prep::heldout::{MAX_GUARD_LINE_BYTES, refuse_caller_record_bytes, refuse_caller_records};

fn line_of(content_bytes: usize) -> Vec<u8> {
    let mut line = b"{\"pad\":\"".to_vec();
    line.extend(std::iter::repeat_n(b'x', content_bytes - 10));
    line.extend_from_slice(b"\"}\n");
    line
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qd-prep-overlong-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn the_production_bound_is_the_readers_own_8_mib() {
    assert_eq!(MAX_GUARD_LINE_BYTES, 8 << 20);
}

#[test]
fn a_line_one_byte_over_the_bound_is_refused_naming_the_file_and_the_line() {
    let mut data = b"{\"a\":1}\n".to_vec();
    data.extend(line_of(MAX_GUARD_LINE_BYTES + 1));
    let err = refuse_caller_record_bytes(&data, "pool.jsonl").unwrap_err();
    assert!(
        err.starts_with("pool.jsonl: ")
            && err.contains(&format!(
                "line 2 is longer than the {MAX_GUARD_LINE_BYTES}-byte line bound"
            )),
        "{err}"
    );
}

#[test]
fn a_line_of_exactly_the_bound_is_scanned_and_clean() {
    let data = line_of(MAX_GUARD_LINE_BYTES);
    refuse_caller_record_bytes(&data, "pool.jsonl").unwrap();
}

#[test]
fn a_file_with_an_overlong_line_is_refused_on_disk_too() {
    let path = scratch("file").join("rows.jsonl");
    std::fs::write(&path, line_of(MAX_GUARD_LINE_BYTES + 1)).unwrap();
    let err = refuse_caller_records(&path, "source").unwrap_err();
    assert!(
        err.contains(&path.display().to_string()) && err.contains("line 1 is longer than"),
        "{err}"
    );
}
