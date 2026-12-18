//! Host-neutral contract check between `qd-train-metal::provider` and the pinned `ojas`
//! (`ojas-qwen35` + `ojas-model`). Runs on any OS (no Metal GPU required) so Linux CI catches
//! API drift in `BaseIdentity`, `OpenConfig`, or `Qwen35TextConfig`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use ojas_core::DType;
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_qwen35::{HeaderReport, Qwen35TextConfig, Snapshot};
use qd_train_metal::args::Operands;
use qd_train_metal::provider::{base_identity, open_config, storage};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../qd-export/tests/fixtures")
}

#[test]
fn provider_base_identity_and_open_config_build_via_non_exhaustive_builders() {
    let dir = std::env::temp_dir().join(format!(
        "qd-train-metal-provider-contract-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let weights = dir.join("model.safetensors");
    std::fs::write(&weights, b"stub-weights").unwrap();

    let id = base_identity(&weights).unwrap();
    assert_eq!(id.file_name, "model.safetensors");
    assert_eq!(id.sha256.len(), 64);
    assert!(id.shards.is_empty());
    assert!(id.quantizer.is_none());

    let cfg_path = fixtures().join("qwen35_2b_base_config.json");
    let config = Qwen35TextConfig::from_file(&cfg_path).unwrap();
    let snapshot = Snapshot {
        config,
        config_path: cfg_path,
        weights_path: weights.clone(),
        header: HeaderReport {
            tower_tensors: 320,
            not_loaded: BTreeMap::new(),
        },
    };

    let open = open_config(
        &snapshot,
        weights.clone(),
        id.clone(),
        storage(Operands::Bf16),
        2048,
    );
    assert_eq!(open.prefix, "model.language_model.");
    assert_eq!(open.base_path, weights);
    assert!(open.base_file.is_none());
    assert_eq!(open.base_id, id);
    assert_eq!(open.linears, DType::Bf16);
    assert_eq!(open.table, DType::Bf16);
    assert_eq!(open.widest, 2048);
    assert_eq!(open.chunk, DEFAULT_CE_CHUNK);
    assert_eq!(open.activations, ActivationCheckpoint::Blocks);

    let _ = std::fs::remove_dir_all(&dir);
}
