//! `qd-prep shingle` pinned to PR #35's Python reference, without Python.
//!
//! `tests/fixtures/shingle-parity.json` is written by
//! `python/tests/test_qd_prep_shingle_parity.py::build_fixture` from PR #35's tokeniser, and that
//! module's `test_the_committed_fixture_is_the_references_answer` fails if the file and the
//! reference ever disagree. So every expectation here is the oracle's, not a transcription.

use qd_prep::shingle;
use serde_json::Value;

const FIXTURE: &str = include_str!("fixtures/shingle-parity.json");

#[test]
fn every_fixture_case_is_the_references_answer() {
    let fixture: Value = serde_json::from_str(FIXTURE).expect("the fixture parses");
    assert_eq!(fixture["mode"], "code-v1");
    let cases = fixture["cases"].as_array().expect("cases");
    assert!(cases.len() >= 20, "{} cases", cases.len());
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let text = case["text"].as_str().expect("text");
        let k = case["k"].as_u64().expect("k") as usize;
        let bound = case["max_doc_bytes"].as_u64().expect("max_doc_bytes") as usize;
        let got = shingle::shingle(text, k, bound).unwrap_or_else(|e| panic!("{name}: {e}"));
        let want = &case["expect"];
        let want_shingles: Vec<&str> = want["shingles"]
            .as_array()
            .expect("shingles")
            .iter()
            .map(|s| s.as_str().expect("a shingle"))
            .collect();
        let got_shingles: Vec<&str> = got.shingles.iter().map(String::as_str).collect();
        assert_eq!(got_shingles, want_shingles, "{name}");
        assert_eq!(
            got.truncated,
            want["truncated"].as_bool().expect("flag"),
            "{name}"
        );
        assert_eq!(
            got.n_tokens as u64,
            want["n_tokens"].as_u64().expect("n_tokens"),
            "{name}"
        );
    }
}

#[test]
fn is_py_space_is_str_isspace_over_every_code_point() {
    let fixture: Value = serde_json::from_str(FIXTURE).expect("the fixture parses");
    let ranges: Vec<(u32, u32)> = fixture["isspace_ranges"]
        .as_array()
        .expect("ranges")
        .iter()
        .map(|r| {
            (
                r[0].as_u64().expect("lo") as u32,
                r[1].as_u64().expect("hi") as u32,
            )
        })
        .collect();
    assert!(!ranges.is_empty());
    for cp in 0..=0x10FFFFu32 {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let want = ranges.iter().any(|&(lo, hi)| (lo..=hi).contains(&cp));
        assert_eq!(shingle::is_py_space(c), want, "U+{cp:04X}");
    }
}
