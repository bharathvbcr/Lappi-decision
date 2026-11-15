//! The LoRA-A digest names: the ojas leg names each adapted linear as the torch reference arm
//! does (`Qwen3_5TextModel`'s `layers.<n>.<suffix>`), so the two legs' `lora.a_init_digest`
//! agree when they drew the same A (`GAP-LORA-A-DIGEST-NAMES-DIFFER-OJAS-VS-TORCH-2026-11-09`).

#![cfg(target_os = "macos")]

use qd_train::lora_init::lora_a_digest;
use qd_train_metal::provider::torch_text_module_name;

const PREFIX: &str = "model.language_model.";

#[test]
fn the_tower_prefix_is_stripped_to_the_text_models_own_name() {
    assert_eq!(
        torch_text_module_name("model.language_model.layers.3.mlp.up_proj", PREFIX).unwrap(),
        "layers.3.mlp.up_proj"
    );
    assert_eq!(
        torch_text_module_name("model.layers.0.self_attn.q_proj", "model.").unwrap(),
        "layers.0.self_attn.q_proj"
    );
}

#[test]
fn a_module_outside_the_prefix_or_the_layers_is_refused() {
    for bad in [
        "layers.3.mlp.up_proj",
        "model.visual.blocks.0.attn.qkv",
        "model.language_model.embed_tokens",
    ] {
        assert!(torch_text_module_name(bad, PREFIX).is_err(), "{bad}");
    }
}

/// The digest hashes the names: the same values under the prefixed and the stripped names give
/// two digests, and only the stripped one is the torch arm's naming.
#[test]
fn the_digest_depends_on_the_names_so_the_naming_is_load_bearing() {
    let values = vec![0.25f32; 16 * 4];
    let prefixed = vec![(
        "model.language_model.layers.0.mlp.up_proj".to_owned(),
        values.clone(),
    )];
    let stripped = vec![(
        torch_text_module_name(&prefixed[0].0, PREFIX).unwrap(),
        values,
    )];
    assert_ne!(
        lora_a_digest(16, &prefixed).unwrap(),
        lora_a_digest(16, &stripped).unwrap()
    );
}
