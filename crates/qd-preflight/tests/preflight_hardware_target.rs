//! `qd-preflight --hardware-target`: which checks bind is the launcher's choice
//! (`launcher::select_hardware_checks`), and the binary reports the ones that do not apply by
//! name instead of counting them as passes.
//!
//! These run the real binary. The CUDA arm is not exercised for a pass: no CUDA driver is on the
//! machines these tests run on, which is exactly what the no-flag test pins (today's NOT RUN).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use qd_preflight::artifacts::sha256_file;

fn preflight() -> &'static str {
    env!("CARGO_BIN_EXE_qd-preflight")
}

fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("qd-preflight-hw-{tag}-{}", std::process::id()));
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// A real artifact and the manifest that pins it, plus a dense `config.json`.
fn inputs(root: &Path) -> (PathBuf, PathBuf) {
    let weights = root.join("model.safetensors");
    fs::write(&weights, b"pinned artifact bytes").unwrap();
    let manifest = root.join("artifacts.json");
    let body = serde_json::json!({
        "schema_version": 1,
        "artifacts": [{
            "name": "weights",
            "path": weights.to_str().unwrap(),
            "sha256": sha256_file(&weights).unwrap(),
        }]
    });
    fs::write(&manifest, serde_json::to_vec_pretty(&body).unwrap()).unwrap();
    let config = root.join("config.json");
    fs::write(
        &config,
        r#"{"model_type":"qwen3_5_text","hidden_size":64,"num_hidden_layers":2}"#,
    )
    .unwrap();
    (manifest, config)
}

fn run(args: &[&str]) -> Output {
    Command::new(preflight())
        .args(args)
        .output()
        .expect("run qd-preflight")
}

fn json_of(out: &Output) -> serde_json::Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "qd-preflight --json printed no JSON ({e}):\n{}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn check_names(report: &serde_json::Value) -> Vec<String> {
    report["checks"]
        .as_array()
        .expect("checks is an array")
        .iter()
        .map(|pair| pair[0].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn an_unknown_hardware_target_is_refused_by_name() {
    let out = run(&["--hardware-target", "tpu", "--require-all"]);
    assert_eq!(out.status.code(), Some(2), "a usage error exits 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("unknown --hardware-target \"tpu\" (expected cuda, mac, or cpu)"),
        "the refusal names the target and the three it accepts:\n{stderr}"
    );
}

#[test]
fn mac_runs_no_cuda_check_names_them_not_applicable_and_passes_on_its_own_checks() {
    let root = scratch("mac-pass");
    let (manifest, config) = inputs(&root);
    let out = run(&[
        "--hardware-target",
        "mac",
        "--artifacts",
        manifest.to_str().unwrap(),
        "--model-config",
        config.to_str().unwrap(),
        "--require-all",
        "--json",
    ]);
    let report = json_of(&out);
    assert_eq!(
        out.status.code(),
        Some(0),
        "every check that applies on mac ran and passed:\n{report:#}"
    );
    assert_eq!(check_names(&report), ["artifacts", "model_config"]);
    assert_eq!(report["hardware_target"], "mac");
    let na: Vec<(String, String)> = report["not_applicable"]
        .as_array()
        .expect("the checks that do not apply are listed")
        .iter()
        .map(|pair| {
            (
                pair[0].as_str().unwrap().to_owned(),
                pair[1].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    let names: Vec<&str> = na.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["cuda_driver", "device_count", "device_memory"]);
    for (name, why) in &na {
        assert!(
            why.starts_with("not applicable on mac"),
            "{name} says why it did not bind: {why}"
        );
    }
    assert_eq!(report["overall"]["state"], "ran");
    assert_eq!(report["overall"]["passed"], true);
    assert_eq!(
        (
            report["overall"]["n"].as_u64(),
            report["overall"]["n_total"].as_u64()
        ),
        (Some(2), Some(2)),
        "the pass counts the two checks that ran, never the three that do not apply"
    );

    let text = run(&[
        "--hardware-target",
        "mac",
        "--artifacts",
        manifest.to_str().unwrap(),
        "--model-config",
        config.to_str().unwrap(),
        "--require-all",
    ]);
    assert_eq!(text.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&text.stdout);
    for name in ["cuda_driver", "device_count", "device_memory"] {
        let line = stdout
            .lines()
            .find(|l| l.contains(name))
            .unwrap_or_else(|| panic!("{name} is reported:\n{stdout}"));
        assert!(
            line.starts_with("N/A") && line.contains("not applicable on mac"),
            "{name} is not counted as a pass: {line}"
        );
        assert!(!line.starts_with("PASS"), "{line}");
    }
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn mac_still_needs_the_artifacts_manifest_under_require_all() {
    let root = scratch("mac-no-artifacts");
    let (_, config) = inputs(&root);
    let out = run(&[
        "--hardware-target",
        "mac",
        "--model-config",
        config.to_str().unwrap(),
        "--require-all",
        "--json",
    ]);
    let report = json_of(&out);
    assert_eq!(
        out.status.code(),
        Some(2),
        "artifacts did not run, so the state is unknown:\n{report:#}"
    );
    assert_eq!(report["overall"]["state"], "not_run");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_memory_budget_on_a_target_without_cuda_devices_is_refused() {
    let root = scratch("mac-memory");
    let (manifest, config) = inputs(&root);
    let out = run(&[
        "--hardware-target",
        "mac",
        "--artifacts",
        manifest.to_str().unwrap(),
        "--model-config",
        config.to_str().unwrap(),
        "--min-memory-gib",
        "40",
        "--require-all",
    ]);
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--min-memory-gib applies only to --hardware-target cuda"),
        "a stated budget is refused, not silently ignored:\n{stderr}"
    );
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn no_flag_reports_exactly_what_it_did_before() {
    let root = scratch("no-flag");
    let (manifest, config) = inputs(&root);
    let out = run(&[
        "--artifacts",
        manifest.to_str().unwrap(),
        "--model-config",
        config.to_str().unwrap(),
        "--require-all",
        "--json",
    ]);
    let report = json_of(&out);
    let keys: Vec<&str> = report
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        ["checks", "overall", "schema_version"],
        "no new field appears without the flag"
    );
    assert_eq!(
        check_names(&report),
        [
            "cuda_driver",
            "device_count",
            "device_memory",
            "artifacts",
            "model_config"
        ]
    );
    // Off a CUDA box the driver check does not run, so --require-all exits 2, as it always has.
    if report["checks"][0][1]["state"] == "not_run" {
        assert_eq!(out.status.code(), Some(2), "{report:#}");
    }
    let text = run(&[
        "--artifacts",
        manifest.to_str().unwrap(),
        "--model-config",
        config.to_str().unwrap(),
    ]);
    let stdout = String::from_utf8_lossy(&text.stdout);
    assert!(
        !stdout.lines().any(|l| l.starts_with("N/A")),
        "nothing is marked not applicable without the flag:\n{stdout}"
    );
    fs::remove_dir_all(&root).unwrap();
}
