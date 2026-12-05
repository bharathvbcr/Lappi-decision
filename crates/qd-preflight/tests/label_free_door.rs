//! The label-free flip set (`qd-prep label-free-set`, lane QB) is Mac-local: the cloud-train-rows
//! door refuses its manifest under every bound exception, stopped or not, naming the format. The
//! rows are invented here; no real row is read.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use qd_preflight::pool_policy::{
    J5_EXCEPTION_ID, QUICK2_EXCEPTION_ID, STOPPED_EXCEPTIONS, check_cloud_train_rows,
};
use qd_prep::label_free::{FORMAT, Inputs, Pinned, RUN_TARGET, run};
use qd_prep::sha256::sha256_hex;
use serde_json::{Value, json};

fn pinned(dir: &Path, name: &str, keys: &[(&str, &str)]) -> Pinned {
    let body: String = keys
        .iter()
        .map(|(k, s)| {
            format!(
                "{}\n",
                json!({"posting_key": k, "slot": s, "split": "train", "context": format!("invented {k}"), "label": "x"})
            )
        })
        .collect();
    let path = dir.join(name);
    std::fs::write(&path, &body).unwrap();
    Pinned {
        path,
        sha256: sha256_hex(body.as_bytes()),
    }
}

fn scratch() -> PathBuf {
    let d = std::env::temp_dir().join(format!("qd-label-free-door-{}", std::process::id()));
    let _ignored = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn the_cloud_train_rows_door_refuses_a_label_free_manifest() {
    let d = scratch();
    let trained = pinned(&d, "agreed.jsonl", &[("k1", "career.jd_role_fit")]);
    let pool = pinned(
        &d,
        "d1.jsonl",
        &[("k2", "career.jd_role_fit"), ("k3", "career.jd_seniority")],
    );
    run(&Inputs {
        trained: vec![trained.clone()],
        pools: vec![pool],
        out_dir: d.join("set"),
    })
    .unwrap();
    let m: Value =
        serde_json::from_str(&std::fs::read_to_string(d.join("set/manifest.json")).unwrap())
            .unwrap();
    assert_eq!(m["format"], FORMAT);
    assert_eq!(m["run_target"], RUN_TARGET);
    assert!(m.get("exception").is_none());
    for exception in [QUICK2_EXCEPTION_ID, J5_EXCEPTION_ID] {
        for stopped in [&[][..], STOPPED_EXCEPTIONS] {
            let e = check_cloud_train_rows(exception, &[], Some(&m), &trained.sha256, stopped)
                .expect_err("the door admitted a label-free manifest");
            assert!(
                e.contains("format") && e.contains(FORMAT),
                "{exception}: {e}"
            );
        }
    }
    std::fs::remove_dir_all(&d).ok();
}
