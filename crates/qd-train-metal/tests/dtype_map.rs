//! `dtype_map_sha256` against Python's formula (`lora.stored_dtypes`): the expected digest is
//! `hashlib.sha256("a\tF32\nb.weight\tBF16".encode()).hexdigest()`, computed by Python, not by the
//! code under test. Tensors outside `model.language_model.` are not in the map. CPU only.

use std::path::PathBuf;

use qd_train_metal::dtype_map::dtype_map_sha256;

/// A minimal safetensors file: the header JSON (padded to 8 bytes) then the data.
fn write_safetensors(name: &str, header: &str, data: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qd-train-metal-dtype-map-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let mut h = header.as_bytes().to_vec();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&h);
    bytes.extend_from_slice(data);
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn the_digest_is_pythons_over_the_text_tensors_in_sorted_order() {
    // Header order is b, visual, a: the map sorts by stripped name and drops the visual tensor.
    let header = r#"{"model.language_model.b.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"model.visual.x":{"dtype":"F32","shape":[1],"data_offsets":[2,6]},"model.language_model.a":{"dtype":"F32","shape":[1],"data_offsets":[6,10]}}"#;
    let path = write_safetensors("mixed.safetensors", header, &[0u8; 10]);
    assert_eq!(
        dtype_map_sha256(&path).unwrap(),
        "4ff5daa192be9e8da4c0ac6dc9e2406754bd50ff5af346dd9c6cc27dba42efff"
    );
}

#[test]
fn a_file_with_no_text_tensor_is_refused() {
    let header = r#"{"model.visual.x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let path = write_safetensors("visual.safetensors", header, &[0u8; 4]);
    let e = dtype_map_sha256(&path).unwrap_err();
    assert!(e.contains("model.language_model."), "{e}");
}
