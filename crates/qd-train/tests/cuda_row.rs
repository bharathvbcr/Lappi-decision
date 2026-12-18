//! A CUDA trainer's ft row (Lappi v2 ruling D4, lane G): the row `qd-train-cuda` writes has the
//! Metal row's shape, but names its own tool, trainer and device. Before this lane every
//! `FtRecipe` claimed `tool: crates/qd-train-metal` and the only Rust environment was Metal's.

use qd_train::export::{CUDA_DEVICE, CUDA_TRAINER, METAL_DEVICE, METAL_TRAINER};
use qd_train::ledger::{Environment, FtRecipe};

fn recipe(trainer: &str, device: &str) -> FtRecipe {
    FtRecipe {
        trainer: trainer.into(),
        tag: "epoch".into(),
        device: device.into(),
        lr: 1e-3,
        passes: 1,
        batches: 1,
        width: 64,
        span_weight: 1.0,
        shard_hash: "s".repeat(64),
        backbone_snapshot: "qwen35_train".into(),
        backbone_vocab: 64,
        backbone_params: 1,
        attn_implementation: "sdpa".into(),
        optimizer_recipe: "lora".into(),
        wall_clock_cap_s: None,
        batch_tokens: None,
        no_memorise: true,
        beta2: None,
        lower_layers: None,
        provider: "test".into(),
        operands: "bf16".into(),
        optimizer_groups: "lora".into(),
        train_attention_mask: "padding".into(),
        deterministic: false,
        extra: Default::default(),
    }
}

#[test]
fn a_cuda_row_names_its_own_tool_trainer_and_device() {
    assert_eq!((CUDA_TRAINER, CUDA_DEVICE), ("qd-train-cuda", "cuda"));
    let v = recipe(CUDA_TRAINER, CUDA_DEVICE).to_json().unwrap();
    assert_eq!(v["tool"], "qd-train-cuda");
    assert_eq!(v["trainer"], "qd-train-cuda");
    assert_eq!(v["device"], "cuda");
}

#[test]
fn a_metal_row_is_unchanged() {
    let v = recipe(METAL_TRAINER, METAL_DEVICE).to_json().unwrap();
    assert_eq!(v["tool"], "crates/qd-train-metal");
    assert_eq!(v["trainer"], "qd-train-metal");
}

#[test]
fn a_trainer_this_writer_does_not_know_is_refused_rather_than_filed_as_metal() {
    let err = recipe("qd-train-wgpu", "wgpu").to_json().unwrap_err();
    assert!(err.to_string().contains("qd-train-wgpu"), "{err}");
}

#[test]
fn the_cuda_environment_says_cuda_and_probes_nothing() {
    let env = Environment::rust_cuda("gpu-host-a".to_owned());
    assert_eq!(env.device, "cuda");
    let v = env.to_json().unwrap();
    assert_eq!(v["device"], "cuda");
    assert_eq!(v["host"], "gpu-host-a");
    assert!(v["torch"].as_str().unwrap().starts_with("n/a"));
    assert_eq!(v["fla_present"]["state"], "not_run");
}
