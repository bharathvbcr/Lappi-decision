//! What a `run()` of `qd-train-metal` needs at the tiny tower's vocabulary, shared by
//! `tests/run_door.rs` (CPU: every refusal that comes before the GPU) and `tests/gpu_tiny.rs`
//! (`run()` end to end on Metal).
//!
//! * the snapshot: tessl's `tests/fixtures/qwen35_train` (2 layers, hidden 64, vocabulary 64);
//! * the shard set: `crates/qd-train/tests/fixtures/shards-tiny-v64`, written by
//!   `tools/qd_train_oracle_shards.py --vocab 64`, whose remap is the identity over 64 ids and
//!   which carries a frozen copy of `qd_data` (`run()` has no `allow_stale_code`, and the live
//!   package drifts from the header's fingerprint);
//! * the span head init at hidden 64, with the digests its tracked manifest records.
//!
//! The door is opened exactly as the binary opens it: no escape hatch, the fixture's own root
//! anchoring the held-out roots, the revision it was written at.

#![allow(dead_code)]
#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use qd_preflight::artifacts::sha256_file;
use qd_preflight::attestation::{PreflightAttestation, REQUIRED_GATES};
use qd_preflight::prereg_bind::{compute_dir_payload_sha256, verify_shard_dir_bytes};
use qd_preflight::tristate::TriState;
use qd_train::ft_data::HeadInitPin;
use qd_train_metal::args::{Operands, Preflight, TrainArgs};
use qd_train_metal::provider::TESSL_DIR;

/// `crates/qd-train-metal/tests/../..`: the repository root.
pub fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn fixture() -> PathBuf {
    repo().join("crates/qd-train/tests/fixtures/shards-tiny-v64")
}

/// tessl's tiny snapshot, which `run()` cannot read as it stands: its `config.json` omits
/// `attn_output_gate`, and qd-export's `Layout` requires the key to be `true` (the loader's
/// `q_proj` carries the output gate; the fixture's `q_proj` is 1024 x 64 = 2 heads x 256 x 2, so
/// the weights do have it). This copies the snapshot's two files into `<root>/qwen35_train/` and
/// adds that one key. tessl's tree is read, never written.
pub fn snapshot(root: &Path) -> PathBuf {
    let from = Path::new(TESSL_DIR).join("tests/fixtures/qwen35_train");
    let to = root.join("qwen35_train");
    std::fs::create_dir_all(&to).unwrap();
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(from.join("config.json")).unwrap()).unwrap();
    assert!(
        config.get("attn_output_gate").is_none(),
        "tessl's fixture now carries the key; drop this patch"
    );
    config["attn_output_gate"] = serde_json::Value::Bool(true);
    std::fs::write(
        to.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();
    std::fs::copy(from.join("model.safetensors"), to.join("model.safetensors")).unwrap();
    to
}

pub fn head_init() -> PathBuf {
    repo().join("crates/qd-train/tests/fixtures/span-head-init-seed0-h64.safetensors")
}

/// The pins in `span-head-init-seed0-h64.manifest.json` (`file.sha256`, `content_digest.value`);
/// `qd-train`'s `fixture_pins` test holds the file to the first.
pub fn head_pin() -> HeadInitPin {
    HeadInitPin {
        sha256: "3c1cdbb7e181386605fa4756f676351a5682a59ddc4fc4dcbfbbffb5689555b0".to_owned(),
        content_digest: "81bd953e1f27e8e2b703264df663f15f239327c9523d3e85973687009db471d6"
            .to_owned(),
    }
}

/// The widest bucket of the v64 train set (`shards/train/header.json`): one row of it fits a
/// batch, and the rest pack by length.
pub const BATCH_TOKENS: u64 = 1618;

/// A fresh scratch directory under the workspace's `target`, not the system temp dir: on macOS
/// that is under `/var`, a symbolic link, and ojas-io's state writer refuses symbolic links on
/// the way to the state directory.
pub fn scratch(tag: &str) -> PathBuf {
    let dir = repo()
        .join("target")
        .join(format!("qd-run-v64-{tag}-{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A run over the v64 fixture writing `<root>/out` and `<root>/ledger/mac-ojas-w32.jsonl`, with
/// a checkpoint every step. `out` must not exist yet: `run()` refuses a non-empty one.
pub fn args(root: &Path, steps: u64) -> TrainArgs {
    let fixture = fixture();
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture.join("oracle/meta.json")).unwrap())
            .unwrap();
    TrainArgs {
        snapshot: snapshot(root),
        data_root: fixture.clone(),
        shards: fixture.join("shards/train"),
        manifest: fixture.join("data/pool/train.json"),
        qd_data: fixture.join("qd_data"),
        expect_rev: Some(meta["corpus_rev"].as_str().unwrap().to_owned()),
        head_init: head_init(),
        head_init_pin: head_pin(),
        out: root.join("out"),
        ledger: root.join("ledger").join("mac-ojas-w32.jsonl"),
        repo: repo(),
        seed: 0,
        lr: 1e-3,
        steps,
        epochs: 1,
        batch_tokens: BATCH_TOKENS,
        span_weight: 1.0,
        cap_s: 3600.0,
        eta: None,
        operands: Operands::ExactF32,
        checkpoint_every: Some(1),
        min_lr: None,
        resume: None,
        lower_layers: None,
        unpinned_ojas: false,
        promotable: false,
        preflight_targets: Vec::new(),
        preflight_artifacts: None,
        prereg: None,
        train_data_bin: None,
        preflight_bin: None,
        prereg_bind_bin: None,
        lora: None,
        // A nominal calibration: these tests stop at the door, before the provider opens.
        preflight: Some(Preflight {
            label: "run_v64 nominal".into(),
            resident_bytes: 1 << 20,
            points: vec![(8, 2 << 20), (64, 4 << 20)],
            device_budget_bytes: 1 << 30,
        }),
        purpose: None,
        preflight_attestation: None,
    }
}

/// Write an executable shell script at `path`.
fn write_executable(path: &Path, body: &str) -> PathBuf {
    std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
    let mut perms = std::fs::metadata(path).unwrap().permissions();
    perms.set_mode(perms.mode() | 0o111);
    std::fs::set_permissions(path, perms).unwrap();
    path.to_path_buf()
}

/// Populate `a` with real passing preflight inputs under `<root>/preflight/`:
/// a benchmark target file, a pinned artifact manifest for the snapshot weights, a valid
/// `qd-train-metal` preflight attestation bound to `a.manifest` and `a.shards`, and strict test
/// `qd-train-data` / `qd-preflight` binaries that still refuse missing targets or manifests.
pub fn with_passing_preflight(root: &Path, mut a: TrainArgs) -> TrainArgs {
    let dir = root.join("preflight");
    std::fs::create_dir_all(&dir).unwrap();

    let target_file = dir.join("val-target.jsonl");
    std::fs::write(
        &target_file,
        "{\"id\":\"target-0\",\"text\":\"Which option does the evidence support?\"}\n",
    )
    .unwrap();
    a.preflight_targets = vec![format!("val={}", target_file.display())];

    let weights = a.snapshot.join("model.safetensors");
    let artifacts_manifest = dir.join("artifacts.json");
    let manifest_body = serde_json::json!({
        "schema_version": 1,
        "artifacts": [{
            "name": "weights",
            "path": weights.to_str().unwrap(),
            "sha256": sha256_file(&weights).unwrap(),
        }]
    });
    std::fs::write(
        &artifacts_manifest,
        serde_json::to_vec_pretty(&manifest_body).unwrap(),
    )
    .unwrap();
    a.preflight_artifacts = Some(artifacts_manifest);

    let manifest_sha = sha256_file(&a.manifest).unwrap();
    let canon_shard = std::fs::canonicalize(&a.shards).unwrap();
    let verified = verify_shard_dir_bytes(&canon_shard).unwrap();
    let payload_sha = compute_dir_payload_sha256(&canon_shard).unwrap();
    let mut gates = BTreeMap::new();
    for gate in REQUIRED_GATES {
        gates.insert(
            (*gate).to_owned(),
            TriState::pass("run_v64 test preflight fixture"),
        );
    }
    let att = PreflightAttestation::build(
        "qd-train-metal",
        manifest_sha,
        verified.shard_hash,
        payload_sha,
        canon_shard.to_string_lossy().into_owned(),
        "0000000000000000000000000000000000000000",
        gates,
        TriState::pass("run_v64 test preflight fixture"),
    )
    .unwrap();
    let att_path = dir.join("attestation.json");
    att.write_to(&att_path).unwrap();
    a.preflight_attestation = Some(att_path);

    let train_data_bin = write_executable(
        &dir.join("qd-train-data"),
        r#"prev=""
seen_target=0
for arg in "$@"; do
  if [ "$prev" = "--target" ]; then
    seen_target=1
    file="${arg#*=}"
    if [ ! -s "$file" ]; then
      echo "RESULT: NOT_RUN"
      exit 3
    fi
  fi
  prev="$arg"
done
if [ "$seen_target" -eq 0 ]; then
  echo "RESULT: NOT_RUN"
  exit 3
fi
echo "RESULT: PASS"
exit 0"#,
    );

    let preflight_bin = write_executable(
        &dir.join("qd-preflight"),
        r#"prev=""
hw=""
artifacts=""
model_cfg=""
require_all=0
for arg in "$@"; do
  if [ "$arg" = "--require-all" ]; then
    require_all=1
  elif [ "$prev" = "--hardware-target" ]; then
    hw="$arg"
  elif [ "$prev" = "--artifacts" ]; then
    artifacts="$arg"
  elif [ "$prev" = "--model-config" ]; then
    model_cfg="$arg"
  fi
  prev="$arg"
done
if [ "$require_all" -ne 1 ]; then
  echo "missing --require-all" >&2
  exit 2
fi
if [ "$hw" != "mac" ]; then
  echo "expected --hardware-target mac, got '$hw'" >&2
  exit 2
fi
if [ -z "$artifacts" ] || [ ! -f "$artifacts" ]; then
  echo "NOT_RUN: missing --artifacts manifest" >&2
  exit 2
fi
if [ -z "$model_cfg" ] || [ ! -e "$model_cfg" ]; then
  echo "NOT_RUN: missing --model-config path" >&2
  exit 2
fi
echo "preflight ok"
exit 0"#,
    );

    a.train_data_bin = Some(train_data_bin);
    a.preflight_bin = Some(preflight_bin);
    a
}

/// `args(root, steps)` with passing preflight targets, pinned artifact manifest, valid
/// `qd-train-metal` attestation, and strict test preflight binaries so `run()` clears the
/// preflight gate and exercises downstream checks.
pub fn args_with_passing_preflight(root: &Path, steps: u64) -> TrainArgs {
    let a = args(root, steps);
    with_passing_preflight(root, a)
}

/// The ledger's lines, parsed; empty when the file does not exist.
pub fn rows(ledger: &Path) -> Vec<serde_json::Value> {
    match std::fs::read_to_string(ledger) {
        Ok(text) => text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => panic!("{}: {e}", ledger.display()),
    }
}
