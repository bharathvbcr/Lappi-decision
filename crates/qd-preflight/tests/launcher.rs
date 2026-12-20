//! End-to-end integration tests for `qd-train-launch`.
//!
//! Verifies:
//! 1. Happy path (`PASS`, exit 0): runs policy, preflight, train_data, byte-level prereg_bind,
//!    emits a valid preflight attestation JSON, and spawns the child trainer with both
//!    `--preflight-attestation` and `QD_PREFLIGHT_ATTESTATION`.
//! 2. Disallowed default-profile flags (`--allow-not-run-snapshot`, `--unpinned-ojas`) fail
//!    closed with exit 1 and NEVER spawn the child trainer.
//! 3. Tampered shard payload bytes fail closed with exit 1 (byte-level re-derivation catches
//!    payload tampering even when `header.json` is unchanged) and NEVER spawn the child trainer.
//! 4. Missing required gate inputs preserve tri-state `NOT_RUN` (exit 3) and NEVER spawn the
//!    child trainer.

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use qd_preflight::attestation::verify_attestation_file;
use qd_train::shards::ShardHeader;
use sha2::{Digest, Sha256};

struct Scratch(PathBuf);
impl Scratch {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qd-launcher-it-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sha256_bytes(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn npy_int64(values: &[i64]) -> Vec<u8> {
    let shape = format!("({},)", values.len());
    let mut dict = format!("{{'descr': '<i8', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + dict.len() + 1) % 64 != 0 {
        dict.push(' ');
    }
    dict.push('\n');
    let mut out = Vec::with_capacity(10 + dict.len() + values.len() * 8);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn git_ok(repo: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .expect("git failed");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

struct Fixture {
    _scratch: Scratch,
    repo: PathBuf,
    shard_dir: PathBuf,
    manifest: PathBuf,
    prereg: PathBuf,
    model_config: PathBuf,
    target: PathBuf,
    examples: PathBuf,
    artifacts: PathBuf,
    child_bin: PathBuf,
    child_marker: PathBuf,
    attestation: PathBuf,
}

fn build_fixture(tag: &str) -> Fixture {
    let scratch = Scratch::new(tag);
    let root = scratch.path();
    let repo = root.join("repo");
    fs::create_dir_all(&repo).unwrap();
    git_ok(&repo, &["init", "-q", "-b", "main"]);
    fs::write(repo.join("README.md"), "launcher integration fixture\n").unwrap();
    git_ok(&repo, &["add", "."]);
    git_ok(
        &repo,
        &[
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-q",
            "-m",
            "init",
        ],
    );
    let head = git_ok(&repo, &["rev-parse", "HEAD"]);

    let shard_dir = root.join("shards").join("train");
    fs::create_dir_all(&shard_dir).unwrap();
    let seq_index = br#"{"format":"qd-sequence-index/1","rows_in":1,"role":"gold","sequences":[{"row_id":"r0","slot_name":"s0","slot_kind":1}],"excluded":[]}"#;
    fs::write(shard_dir.join("sequence_index.json"), seq_index).unwrap();
    let seq_hash = sha256_bytes(seq_index);
    let tokens: Vec<u8> = [1u32, 2, 3, 4]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    fs::write(shard_dir.join("tokens.u32"), &tokens).unwrap();
    fs::write(shard_dir.join("offsets.npy"), npy_int64(&[0, 4])).unwrap();
    let mut zip = vec![0u8; 22];
    zip[..4].copy_from_slice(b"PK\x05\x06");
    fs::write(shard_dir.join("supervision.npz"), &zip).unwrap();

    let header = ShardHeader {
        split: "train".to_owned(),
        data_snapshot_hash: "a".repeat(64),
        tokenizer_hash: "b".repeat(64),
        remap_hash: "c".repeat(64),
        vocab_size: 16,
        n_sequences: 1,
        total_tokens: 4,
        max_seq_len: 4,
        buckets: vec![8],
        code_fingerprint: BTreeMap::new(),
        corpus_rev: head.clone(),
        sequence_index_hash: seq_hash,
        span_collapse_policy: String::new(),
        report_only: false,
        exclusions_sha256: String::new(),
        contrast_rows: None,
        prompt_format: 1,
        code_fingerprint_version: 1,
        purpose: String::new(),
        loss_weight_sha256: String::new(),
        window: None,
        model_architecture: "hybrid_gdn".to_owned(),
        packed: false,
    };
    let shard_hash = header.shard_hash().unwrap();
    let header_json = header.to_json("2026-12-18T00:00:00Z").unwrap();
    fs::write(
        shard_dir.join("header.json"),
        serde_json::to_string_pretty(&header_json).unwrap(),
    )
    .unwrap();

    let manifest = root.join("train_manifest.json");
    let manifest_json = serde_json::json!({
        "format": "qd-manifest-v1",
        "split": "train",
        "status": {"state": "ran", "passed": true},
        "data_snapshot_hash": "a".repeat(64),
        "n_rows": 1,
        "entries": [
            {
                "row_id": "r0",
                "source_id": "synthetic-fixture",
                "licence_id": "MIT",
                "content_sha256": "d".repeat(64),
                "family_id": "decision",
                // #47's domain/provenance tier refuses an entry that states neither.
                "domain": "code_audit",
                "provenance": "owner_authored"
            }
        ]
    });
    fs::write(
        &manifest,
        serde_json::to_string_pretty(&manifest_json).unwrap(),
    )
    .unwrap();

    let examples_body = "{\"id\":\"r0\",\"source_id\":\"synthetic-fixture\",\"family_id\":\"decision\",\"context\":\"synthetic training example text about sorting integers in rust safely\",\"options\":[\"alpha\",\"beta\"]}\n";
    let examples = shard_dir.join("examples.jsonl");
    fs::write(&examples, examples_body).unwrap();
    let examples_sha = sha256_bytes(examples_body.as_bytes());
    let sidecar_json = serde_json::json!({
        "version": 1,
        "data_snapshot_hash": "a".repeat(64),
        "exclusions_sha256": "0".repeat(64),
        "attestation_sha256": "1".repeat(64),
        "attestation_version": qd_prep::containment::ATTESTATION_VERSION,
        "exact_short_rule": "exact-short-v2: code-aware normalised whole + embedded line + code k-gram match",
        "clean": true,
        "examples_file": "examples.jsonl",
        "examples_sha256": examples_sha,
        "n_examples": 1,
        "task_holdout_content_disjoint": {
            "state": "ran",
            "passed": true,
            "overlaps": 0,
        }
    });
    fs::write(
        shard_dir.join("decontam_sidecar.json"),
        serde_json::to_string_pretty(&sidecar_json).unwrap(),
    )
    .unwrap();

    let model_config = root.join("config.json");
    fs::write(
        &model_config,
        r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"hidden_size":4096,"num_hidden_layers":36,"tie_word_embeddings":false}"#,
    )
    .unwrap();

    let artifacts = root.join("artifacts.json");
    let header_sha = sha256_bytes(&fs::read(shard_dir.join("header.json")).unwrap());
    let artifacts_json = serde_json::json!({
        "schema_version": 1,
        "artifacts": [
            {
                "name": "shard_header",
                "path": shard_dir.join("header.json").to_str().unwrap(),
                "sha256": header_sha
            }
        ]
    });
    fs::write(
        &artifacts,
        serde_json::to_string_pretty(&artifacts_json).unwrap(),
    )
    .unwrap();

    let prereg = repo.join("campaign").join("prereg.json");
    fs::create_dir_all(prereg.parent().unwrap()).unwrap();
    let prereg_json = serde_json::json!({
        "data": {
            "train_shard": {
                "shard_hash": shard_hash,
            }
        }
    });
    fs::write(&prereg, serde_json::to_string_pretty(&prereg_json).unwrap()).unwrap();
    git_ok(&repo, &["add", "."]);
    git_ok(
        &repo,
        &[
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-q",
            "-m",
            "add prereg",
        ],
    );
    let head_after_prereg = git_ok(&repo, &["rev-parse", "HEAD"]);
    // Update prereg to point to the committed head (or keep ancestor — prereg_bind checks ancestor).
    let _ = head_after_prereg;

    let target = root.join("bench_target.jsonl");
    fs::write(
        &target,
        "{\"id\":\"b0\",\"text\":\"totally unrelated benchmark prompt text for hygiene check\"}\n",
    )
    .unwrap();

    let child_marker = root.join("child_invoked.txt");
    let child_bin = root.join("fake_trainer.sh");
    let script = format!(
        "#!/bin/sh\nprintf 'ENV=%s\\nARGS=%s\\n' \"$QD_PREFLIGHT_ATTESTATION\" \"$*\" > \"{}\"\nexit 0\n",
        child_marker.display()
    );
    fs::write(&child_bin, script).unwrap();
    let mut perms = fs::metadata(&child_bin).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&child_bin, perms).unwrap();

    let attestation = root.join("attestation.json");

    Fixture {
        _scratch: scratch,
        repo,
        shard_dir,
        manifest,
        prereg,
        model_config,
        target,
        examples,
        artifacts,
        child_bin,
        child_marker,
        attestation,
    }
}

fn launcher_bin() -> &'static str {
    env!("CARGO_BIN_EXE_qd-train-launch")
}

#[test]
fn train_launch_pass_emits_valid_attestation_and_spawns_child() {
    let fx = build_fixture("pass");
    let out = Command::new(launcher_bin())
        .args([
            "train",
            "--trainer",
            "real_ft_run",
            "--repo",
            fx.repo.to_str().unwrap(),
            "--manifest",
            fx.manifest.to_str().unwrap(),
            "--shard-dir",
            fx.shard_dir.to_str().unwrap(),
            "--prereg",
            fx.prereg.to_str().unwrap(),
            "--model-config",
            fx.model_config.to_str().unwrap(),
            "--target",
            &format!("bench={}", fx.target.display()),
            "--examples",
            fx.examples.to_str().unwrap(),
            "--artifacts",
            fx.artifacts.to_str().unwrap(),
            "--run-target",
            "cloud",
            "--hardware-target",
            "cpu",
            "--attestation-out",
            fx.attestation.to_str().unwrap(),
            "--trainer-bin",
            fx.child_bin.to_str().unwrap(),
            "--",
            "--seed",
            "0",
        ])
        .output()
        .expect("run qd-train-launch");

    assert_eq!(
        out.status.code(),
        Some(0),
        "expected PASS (0), got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(fx.attestation.is_file(), "attestation JSON must be written");
    assert!(
        fx.child_marker.is_file(),
        "child trainer must be spawned on PASS"
    );

    let marker = fs::read_to_string(&fx.child_marker).unwrap();
    assert!(marker.contains(&format!("ENV={}", fx.attestation.display())));
    assert!(marker.contains("--preflight-attestation"));

    let verified =
        verify_attestation_file(&fx.attestation, "real_ft_run", &fx.manifest, &fx.shard_dir)
            .expect("emitted attestation must pass Rust verifier");
    assert_eq!(verified.trainer, "real_ft_run");
}

#[test]
fn train_launch_blocks_disallowed_flags_and_never_spawns_child() {
    for flag in ["--allow-not-run-snapshot", "--unpinned-ojas"] {
        let fx = build_fixture("blocked");
        let out = Command::new(launcher_bin())
            .args([
                "train",
                "--trainer",
                "real_ft_run",
                "--repo",
                fx.repo.to_str().unwrap(),
                "--manifest",
                fx.manifest.to_str().unwrap(),
                "--shard-dir",
                fx.shard_dir.to_str().unwrap(),
                "--prereg",
                fx.prereg.to_str().unwrap(),
                "--target",
                &format!("bench={}", fx.target.display()),
                "--run-target",
                "cloud",
                "--hardware-target",
                "cpu",
                "--attestation-out",
                fx.attestation.to_str().unwrap(),
                "--trainer-bin",
                fx.child_bin.to_str().unwrap(),
                "--",
                flag,
            ])
            .output()
            .expect("run qd-train-launch");

        assert_eq!(
            out.status.code(),
            Some(1),
            "flag {flag} must fail with exit 1, got {:?}",
            out.status.code()
        );
        assert!(
            !fx.child_marker.is_file(),
            "child must NEVER be spawned when {flag} is blocked"
        );
    }
}

#[test]
fn train_launch_fails_on_tampered_shard_payload_bytes() {
    let fx = build_fixture("tampered");
    // Corrupt tokens.u32 while leaving header.json untouched.
    fs::write(fx.shard_dir.join("tokens.u32"), b"corrupted").unwrap();

    let out = Command::new(launcher_bin())
        .args([
            "train",
            "--trainer",
            "real_ft_run",
            "--repo",
            fx.repo.to_str().unwrap(),
            "--manifest",
            fx.manifest.to_str().unwrap(),
            "--shard-dir",
            fx.shard_dir.to_str().unwrap(),
            "--prereg",
            fx.prereg.to_str().unwrap(),
            "--target",
            &format!("bench={}", fx.target.display()),
            "--run-target",
            "cloud",
            "--hardware-target",
            "cpu",
            "--attestation-out",
            fx.attestation.to_str().unwrap(),
            "--trainer-bin",
            fx.child_bin.to_str().unwrap(),
            "--",
            "--seed",
            "0",
        ])
        .output()
        .expect("run qd-train-launch");

    assert_eq!(
        out.status.code(),
        Some(1),
        "tampered shard payload must fail with exit 1, got {:?}\nstdout:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        !fx.child_marker.is_file(),
        "child must NEVER be spawned when shard payload is tampered"
    );
}

#[test]
fn train_launch_preserves_not_run_exit_3_when_targets_missing() {
    let fx = build_fixture("notrun");
    // Omit --target so qd-train-data cannot run benchmark hygiene -> NOT_RUN (exit 3).
    let out = Command::new(launcher_bin())
        .args([
            "train",
            "--trainer",
            "real_ft_run",
            "--repo",
            fx.repo.to_str().unwrap(),
            "--manifest",
            fx.manifest.to_str().unwrap(),
            "--shard-dir",
            fx.shard_dir.to_str().unwrap(),
            "--prereg",
            fx.prereg.to_str().unwrap(),
            "--model-config",
            fx.model_config.to_str().unwrap(),
            "--run-target",
            "cloud",
            "--hardware-target",
            "cpu",
            "--attestation-out",
            fx.attestation.to_str().unwrap(),
            "--trainer-bin",
            fx.child_bin.to_str().unwrap(),
            "--",
            "--seed",
            "0",
        ])
        .output()
        .expect("run qd-train-launch");

    assert_eq!(
        out.status.code(),
        Some(3),
        "missing benchmark targets must exit 3 (NOT_RUN), got {:?}\nstdout:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        !fx.child_marker.is_file(),
        "child must NEVER be spawned on NOT_RUN"
    );
}
