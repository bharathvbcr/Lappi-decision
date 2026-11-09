//! An over-long line is refused by the layer-5 content guard, never skipped
//! (GAP-POOL-GUARD-OVERLONG-LINE-UNSCANNED-PYTHON-AND-RUST-2026-10-17).
//!
//! Runs the cases of `fixtures/caller/guard-cases.json` that carry `expect_reason: "overlong"`,
//! the same ones `python/tests/test_caller_records_overlong.py` and `crates/qd-prep/src/heldout.rs`
//! run, and requires the same line number and the same bound in the refusal.

use std::path::Path;

use qd_train::held_out::{GuardLimits, HeldOutLayer, assert_no_caller_records};

fn oracle() -> Vec<serde_json::Value> {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let doc: serde_json::Value = serde_json::from_slice(
        &std::fs::read(repo_root.join("fixtures/caller/guard-cases.json")).unwrap(),
    )
    .unwrap();
    doc["cases"].as_array().unwrap().clone()
}

fn case_bytes(case: &serde_json::Value) -> Vec<u8> {
    if let Some(t) = case["text"].as_str() {
        return t.as_bytes().to_vec();
    }
    let g = &case["gen"];
    let eol = g["eol"].as_str().unwrap_or("\n");
    if let Some(n) = g["record_padded_to"].as_u64() {
        let head = r#"{"record":"lappi.caller_record","pad":""#;
        let pad = "x".repeat(n as usize - head.len() - 2);
        return format!("{head}{pad}\"}}{eol}").into_bytes();
    }
    let n = g["filler_line"].as_u64().unwrap() as usize;
    format!(
        "{}{{\"pad\":\"{}\"}}{eol}{}",
        g["first"].as_str().unwrap_or(""),
        "x".repeat(n - 10),
        g["then"].as_str().unwrap_or("")
    )
    .into_bytes()
}

#[test]
fn every_overlong_oracle_case_is_refused_naming_the_line_and_the_bound() {
    let cases: Vec<_> = oracle()
        .into_iter()
        .filter(|c| matches!(c["expect_reason"].as_str(), Some("overlong" | "bare_cr")))
        .collect();
    assert!(
        cases.len() >= 8,
        "the overlong cases shrank to {}",
        cases.len()
    );
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let line_bytes = case["line_bytes"].as_u64().unwrap();
        let limits = GuardLimits {
            line_bytes: line_bytes as usize,
            total_bytes: 8 << 30,
        };
        let err =
            assert_no_caller_records(&case_bytes(case), "pool.jsonl", limits).expect_err(name);
        assert_eq!(err.layer, HeldOutLayer::GuardIncomplete, "{name}");
        let line = case["expect_line"].as_u64().unwrap();
        let want = if case["expect_reason"].as_str() == Some("bare_cr") {
            format!("line {line} holds a bare carriage return")
        } else {
            format!("line {line} is longer than the {line_bytes}-byte line bound")
        };
        assert!(err.actual.contains(&want), "{name}: {}", err.actual);
        assert!(
            err.actual.starts_with("pool.jsonl: "),
            "{name}: {}",
            err.actual
        );
    }
}

#[test]
fn the_bound_is_in_bytes_and_a_line_of_exactly_the_bound_is_clean() {
    let limits = GuardLimits {
        line_bytes: 100,
        total_bytes: 8 << 30,
    };
    let at = format!("{}\u{e9}\n", "x".repeat(98));
    let over = format!("{}\u{e9}\n", "x".repeat(99));
    assert!(assert_no_caller_records(at.as_bytes(), "x", limits).is_ok());
    assert!(assert_no_caller_records(over.as_bytes(), "x", limits).is_err());
}

#[test]
fn a_record_behind_an_overlong_line_is_refused_as_unscannable_not_skipped() {
    let limits = GuardLimits {
        line_bytes: 100,
        total_bytes: 8 << 30,
    };
    let data = format!(
        "{}\n{{\"record\":\"lappi.caller_record\",\"record_version\":1,\"kind\":\"decision\"}}\n",
        "x".repeat(300)
    );
    let err = assert_no_caller_records(data.as_bytes(), "x", limits).unwrap_err();
    assert_eq!(err.layer, HeldOutLayer::GuardIncomplete);
}

/// Fable's ruling 2: 8 MiB is one bound; a line over it at the PRODUCTION limits is refused (the
/// pre-fix guard skipped any line over 1 MiB and passed the file), and one at it is scanned.
#[test]
fn a_line_over_the_production_bound_is_refused_and_one_at_it_is_scanned() {
    use qd_train::held_out::MAX_GUARD_LINE_BYTES;
    assert_eq!(MAX_GUARD_LINE_BYTES, 8 << 20);
    let line = |content: usize| {
        let mut v = b"{\"pad\":\"".to_vec();
        v.extend(std::iter::repeat_n(b'x', content - 10));
        v.extend_from_slice(b"\"}\n");
        v
    };
    let limits = GuardLimits::default();
    assert_eq!(limits.line_bytes, MAX_GUARD_LINE_BYTES);
    assert_no_caller_records(&line(MAX_GUARD_LINE_BYTES), "x", limits).expect("at the bound");
    let err = assert_no_caller_records(&line(MAX_GUARD_LINE_BYTES + 1), "pool.jsonl", limits)
        .expect_err("one byte over the bound");
    assert_eq!(err.layer, HeldOutLayer::GuardIncomplete);
    assert!(
        err.actual
            .contains("line 1 is longer than the 8388608-byte"),
        "{}",
        err.actual
    );
}
