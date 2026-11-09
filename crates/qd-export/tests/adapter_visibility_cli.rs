//! The `qd-export` binary's `--adapter-visibility` flag, run end to end over the fixture release.
//!
//! The flag is the only way a caller states `private`; leaving it off records `public`. An
//! unknown value is a usage error before anything is read, and a private release over a train
//! manifest that does not say private is refused (exit 2, "refused:"), which clap's own usage
//! error (also exit 2) never says.

mod common;

use std::process::{Command, Output};

use serde_json::{Value, json};

fn run(fx: &common::Fixture, extra: &[&str]) -> Output {
    let req = fx.request();
    Command::new(env!("CARGO_BIN_EXE_qd-export"))
        .args(["--source", req.source.to_str().unwrap()])
        .args(["--base-snapshot", req.base_snapshot.to_str().unwrap()])
        .args(["--tokenizer-sha256", &req.tokenizer_sha256])
        .args(["--expect-vocab-size", &req.expect_vocab_size.to_string()])
        .args(["--train-manifest", req.train_manifest.to_str().unwrap()])
        .args([
            "--uncalibrated-reason",
            "test fixture: this export is not served",
        ])
        .args(["--out", req.out.to_str().unwrap()])
        .args(extra)
        .output()
        .unwrap()
}

fn recorded(fx: &common::Fixture) -> Value {
    serde_json::from_slice(&std::fs::read(fx.out.join("release_manifest.json")).unwrap()).unwrap()
}

fn make_train_private(fx: &common::Fixture) {
    let mut doc: Value =
        serde_json::from_slice(&std::fs::read(&fx.train_manifest).unwrap()).unwrap();
    doc["adapter_visibility"] = json!("private");
    std::fs::write(
        &fx.train_manifest,
        serde_json::to_string_pretty(&doc).unwrap(),
    )
    .unwrap();
}

#[test]
fn leaving_the_flag_off_records_public_never_private() {
    let fx = common::standard();
    make_train_private(&fx); // a private train manifest does not make the release private
    let done = run(&fx, &[]);
    assert!(
        done.status.success(),
        "{}",
        String::from_utf8_lossy(&done.stderr)
    );
    assert_eq!(recorded(&fx)["adapter_visibility"], json!("public"));
}

#[test]
fn the_flag_states_private_and_the_release_records_it() {
    let fx = common::standard();
    make_train_private(&fx);
    let done = run(&fx, &["--adapter-visibility", "private"]);
    assert!(
        done.status.success(),
        "{}",
        String::from_utf8_lossy(&done.stderr)
    );
    assert_eq!(recorded(&fx)["adapter_visibility"], json!("private"));
}

#[test]
fn an_unknown_value_is_a_usage_error_and_writes_nothing() {
    for bad in ["secret", "Private", "", "true"] {
        let fx = common::standard();
        let done = run(&fx, &["--adapter-visibility", bad]);
        assert_eq!(done.status.code(), Some(2), "{bad:?}");
        let stderr = String::from_utf8_lossy(&done.stderr);
        assert!(stderr.contains("invalid value"), "{bad:?}: {stderr}");
        assert!(!fx.out.exists(), "{bad:?}: nothing may be written");
    }
}

#[test]
fn private_over_a_train_manifest_that_does_not_say_private_is_refused_by_the_binary() {
    let fx = common::standard();
    let done = run(&fx, &["--adapter-visibility", "private"]);
    assert_eq!(done.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&done.stderr);
    assert!(
        stderr.contains("refused:") && stderr.contains("adapter_visibility"),
        "{stderr}"
    );
    assert!(!fx.out.exists());
}
