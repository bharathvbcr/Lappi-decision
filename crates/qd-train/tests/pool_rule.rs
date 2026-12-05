//! `qd_train::pool_rule` (INT1 item f): the one owner of the Mac-only rule. The shared case table
//! `tests/fixtures/pool_rule_cases.json` pins the Python twin to these functions; this file reads
//! the same table. Synthetic strings only.

use std::path::{Path, PathBuf};

use qd_train::pool_rule::{
    RunTarget, Visibility, check_mac_only, entry_is_vani_agreed, is_vani_agreed, parse_visibility,
};
use serde_json::{Value, json};

fn cases() -> Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pool_rule_cases.json");
    serde_json::from_str(&std::fs::read_to_string(p).expect("table")).expect("table parses")
}

#[test]
fn is_vani_agreed_matches_the_shared_table() {
    for c in cases()["is_vani_agreed"].as_array().expect("cases") {
        let s = c[0].as_str().expect("input");
        assert_eq!(is_vani_agreed(s), c[1].as_bool().expect("want"), "{s:?}");
    }
}

#[test]
fn entry_is_vani_agreed_matches_the_shared_table() {
    for c in cases()["entry_is_vani_agreed"].as_array().expect("cases") {
        let f = &c[0];
        let got = entry_is_vani_agreed(
            f[0].as_str().expect("source_id"),
            f[1].as_str().expect("licence_id"),
            f[2].as_str(),
        );
        assert_eq!(got, c[1].as_bool().expect("want"), "{f}");
    }
}

#[test]
fn parse_visibility_matches_the_shared_table() {
    let read = |v: Option<&Value>| match parse_visibility(v) {
        Ok(Visibility::Public) => "public",
        Ok(Visibility::Private) => "private",
        Err(_) => "error",
    };
    for c in cases()["parse_visibility"].as_array().expect("cases") {
        assert_eq!(read(Some(&c[0])), c[1].as_str().expect("want"), "{}", c[0]);
    }
    assert_eq!(
        read(None),
        cases()["parse_visibility_absent"].as_str().expect("absent")
    );
}

#[test]
fn this_host_is_the_build_os_and_matches_the_shared_table() {
    let want = if cfg!(target_os = "macos") {
        RunTarget::Mac
    } else {
        RunTarget::Cloud
    };
    assert_eq!(RunTarget::this_host(), want);
    let table = cases();
    let row = table["this_host"]["rust_os"]
        .as_array()
        .expect("rows")
        .iter()
        .find(|r| r[0] == std::env::consts::OS)
        .map(|r| r[1].as_str().expect("target").to_owned());
    if let Some(t) = row {
        assert_eq!(RunTarget::this_host().render(), t);
    }
}

#[test]
fn run_target_text_round_trips_unchanged() {
    for raw in ["mac", "cloud", "cloud-train-rows:EXC-X"] {
        assert_eq!(RunTarget::parse(raw).expect("parses").render(), raw);
    }
    assert!(RunTarget::parse("cloud-train-rows:").is_err());
    assert!(RunTarget::parse("gpu-host-a").is_err());
}

#[test]
fn the_rule_refuses_every_non_mac_target_and_a_public_adapter_for_vani_rows() {
    let vani = [("vani-agreed", "vani-agreed", None)];
    let private = json!("private");
    let public = json!("public");
    for t in [
        RunTarget::Cloud,
        RunTarget::CloudTrainRows {
            exception: "EXC-2026-11-19-LORA-QUICK2-COLAB-TRAIN-ROWS".into(),
        },
    ] {
        let err = check_mac_only(vani, Some(&private), &t).expect_err("refused off the Mac");
        assert!(err.contains("only on the Mac"), "{err}");
    }
    check_mac_only(vani, Some(&private), &RunTarget::Mac).expect("Mac and private");
    assert!(
        check_mac_only(vani, None, &RunTarget::Mac).is_err(),
        "absent reads as public"
    );
    assert!(check_mac_only(vani, Some(&public), &RunTarget::Mac).is_err());
    let synth = [("lappi/synth-career", "synthetic-by-rule", None)];
    for t in [RunTarget::Mac, RunTarget::Cloud] {
        check_mac_only(synth, None, &t).expect("synthetic rows open anywhere");
    }
}

/// No production source that reaches the door states the Mac by hand: each passes
/// `RunTarget::this_host()`, so no flag or literal can claim the Mac on another host.
#[test]
fn no_production_door_caller_passes_a_literal_mac() {
    let crates: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut stack: Vec<PathBuf> = std::fs::read_dir(&crates)
        .expect("crates")
        .map(|e| e.expect("entry").path().join("src"))
        .filter(|p| p.is_dir())
        .collect();
    let mut scanned = 0;
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir).expect("read_dir") {
            let p = e.expect("entry").path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if p.extension().is_none_or(|x| x != "rs") || p.ends_with("pool_rule.rs") {
                continue;
            }
            let text = std::fs::read_to_string(&p).expect("source");
            let reaches_door = [
                "ShardOpen::new(",
                "open_training_manifest(",
                "WriteRequest {",
                "TrainDoor {",
            ]
            .iter()
            .any(|k| text.contains(k));
            if !reaches_door {
                continue;
            }
            scanned += 1;
            assert!(
                !text.contains("RunTarget::Mac"),
                "{} reaches the door and names RunTarget::Mac; pass RunTarget::this_host()",
                p.display()
            );
        }
    }
    assert!(
        scanned >= 6,
        "only {scanned} door-reaching sources were scanned"
    );
}
