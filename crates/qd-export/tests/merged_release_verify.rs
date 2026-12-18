//! Lane W (Lappi v2, 2026-12-04): a merged release is verified before it is scored or served.
//! [`verify_merged_release`] re-hashes every file the release manifest lists, binds the manifest's
//! LoRA pins to the ones the merged tower's own header carries and to the caller's expected pins,
//! and binds the `d17` block to its file, its content and the tower. Each edit below is refused.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use qd_export::RefusalKind;
use qd_export::lora_merge::{AdapterPins, MergeRequest, merge_lora, verify_merged_release};
use qd_export::safetensors::{Dtype, PlannedTensor, Writer, sha256_file};
use serde_json::{Value, json};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "qd-merged-release-{tag}-{}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        // A leftover temp dir only costs disk; the test already has its answer.
        let _ignored = std::fs::remove_dir_all(&self.0);
    }
}

const R: usize = 2;
const HIDDEN: usize = 4;

fn ramp(n: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.37 + offset).sin() * scale)
        .collect()
}

fn write_st(path: &Path, tensors: &[(&str, Dtype, Vec<usize>, Vec<u8>)]) {
    let plan = tensors
        .iter()
        .map(|(n, d, s, _)| PlannedTensor {
            name: (*n).to_string(),
            dtype: *d,
            shape: s.clone(),
        })
        .collect();
    let mut w = Writer::create(path, plan).unwrap();
    for p in w.order() {
        let (_, _, _, b) = tensors.iter().find(|(n, ..)| *n == p.name).unwrap();
        w.begin(&p.name).unwrap();
        w.write(b).unwrap();
        w.end().unwrap();
    }
    w.finish().unwrap();
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bf16s(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| qd_export::bf16::f32_to_bf16_rne(*x).unwrap().to_le_bytes())
        .collect()
}

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// A base (one gate_proj target, an embedding of width 4, a norm), an adapter over it with or
/// without D17, and the release merged from them at `alpha`.
struct Built {
    _root: TempDir,
    root: PathBuf,
    release: PathBuf,
    pins: AdapterPins,
}

fn build(tag: &str, d17: bool, alpha: u32) -> Built {
    let root = TempDir::new(tag);
    let base = root.0.join("base");
    std::fs::create_dir_all(&base).unwrap();
    write_st(
        &base.join("model.safetensors"),
        &[
            (
                "model.language_model.layers.0.mlp.gate_proj.weight",
                Dtype::Bf16,
                vec![8, 4],
                bf16s(&ramp(32, 0.05, 0.1)),
            ),
            (
                "model.language_model.embed_tokens.weight",
                Dtype::Bf16,
                vec![10, HIDDEN],
                bf16s(&ramp(40, 0.02, 0.3)),
            ),
            (
                "model.language_model.norm.weight",
                Dtype::Bf16,
                vec![HIDDEN],
                bf16s(&[1.0, 0.5, 0.25, 2.0]),
            ),
        ],
    );
    std::fs::write(base.join("config.json"), br#"{"model_type":"qwen3_5"}"#).unwrap();
    std::fs::write(base.join("tokenizer.json"), br#"{"version":"1.0"}"#).unwrap();
    let mut adapter: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = vec![
        (
            "layers.0.mlp.gate_proj.lora_A.weight",
            Dtype::F32,
            vec![R, 4],
            f32s(&ramp(R * 4, 0.5, 0.2)),
        ),
        (
            "layers.0.mlp.gate_proj.lora_B.weight",
            Dtype::F32,
            vec![8, R],
            f32s(&ramp(8 * R, 0.02, 1.5)),
        ),
    ];
    if d17 {
        adapter.push((
            "d17.delta",
            Dtype::F32,
            vec![17, HIDDEN],
            f32s(&ramp(17 * HIDDEN, 0.25, 0.7)),
        ));
    }
    let a = root.0.join("adapter.safetensors");
    write_st(&a, &adapter);
    let pins = AdapterPins {
        base_sha256: hex(sha256_file(&base.join("model.safetensors")).unwrap()),
        adapter_sha256: hex(sha256_file(&a).unwrap()),
        rank: R,
        alpha,
    };
    let release = root.0.join("release");
    merge_lora(&MergeRequest {
        base_snapshot: base,
        base_sha256: pins.base_sha256.clone(),
        adapter: a,
        adapter_sha256: pins.adapter_sha256.clone(),
        rank: R,
        alpha,
        pins_from: None,
        arm: None,
        out: release.clone(),
    })
    .expect("merge");
    Built {
        root: root.0.clone(),
        _root: root,
        release,
        pins,
    }
}

fn manifest(release: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(release.join("release_manifest.json")).unwrap()).unwrap()
}

fn edit_manifest(release: &Path, f: impl FnOnce(&mut Value)) {
    let mut m = manifest(release);
    f(&mut m);
    std::fs::write(
        release.join("release_manifest.json"),
        serde_json::to_vec_pretty(&m).unwrap(),
    )
    .unwrap();
}

#[test]
fn a_release_verifies_against_its_pins_and_binds_its_d17() {
    let b = build("ok", true, 2);
    let v = verify_merged_release(&b.release, Some(&b.pins)).expect("verifies");
    assert_eq!(v.pins, b.pins);
    assert_eq!(
        v.model_sha256,
        hex(sha256_file(&b.release.join("model.safetensors")).unwrap())
    );
    let d17 = v.d17.expect("a D17 binding");
    assert_eq!(d17.hidden, HIDDEN);
    assert_eq!(
        d17.file_sha256,
        hex(sha256_file(&b.release.join("d17.safetensors")).unwrap())
    );
    assert_eq!(
        manifest(&b.release)["d17"]["content_sha256"],
        json!(d17.content_sha256)
    );
    // With no expected pins the release is checked against itself only.
    assert!(verify_merged_release(&b.release, None).is_ok());

    let plain = build("ok-plain", false, 2);
    let v = verify_merged_release(&plain.release, Some(&plain.pins)).expect("verifies");
    assert!(v.d17.is_none());
}

#[test]
fn an_expected_pin_the_release_does_not_carry_is_refused() {
    let b = build("pins", true, 2);
    let cases: Vec<(&str, AdapterPins)> = vec![
        (
            "base",
            AdapterPins {
                base_sha256: "0".repeat(64),
                ..b.pins.clone()
            },
        ),
        (
            "adapter",
            AdapterPins {
                adapter_sha256: "1".repeat(64),
                ..b.pins.clone()
            },
        ),
        (
            "rank",
            AdapterPins {
                rank: R + 1,
                ..b.pins.clone()
            },
        ),
        (
            "alpha",
            AdapterPins {
                alpha: 4,
                ..b.pins.clone()
            },
        ),
    ];
    for (needle, expected) in cases {
        let e = verify_merged_release(&b.release, Some(&expected)).expect_err(needle);
        assert_eq!(e.kind, RefusalKind::Release, "{e}");
        assert!(
            e.detail.contains(needle),
            "{needle:?} not in {:?}",
            e.detail
        );
    }
}

/// An edit to a built release (its directory, and the root it was built in).
type Edit = Box<dyn Fn(&Path, &Path)>;

fn flip_last_byte(path: &Path) {
    let mut bytes = std::fs::read(path).unwrap();
    let n = bytes.len() - 1;
    bytes[n] ^= 0x01;
    std::fs::write(path, bytes).unwrap();
}

/// Replace the release's tower with another merge's, and record its hash, so only what the tower's
/// header carries can tell them apart.
fn swap_tower(release: &Path, other: &Path) {
    std::fs::copy(
        other.join("model.safetensors"),
        release.join("model.safetensors"),
    )
    .unwrap();
    let tower = release.join("model.safetensors");
    let sha = hex(sha256_file(&tower).unwrap());
    let bytes = std::fs::metadata(&tower).unwrap().len();
    edit_manifest(release, |m| {
        m["files"]["model.safetensors"] = json!({"sha256": sha, "bytes": bytes})
    });
}

#[test]
fn a_release_that_was_edited_is_refused() {
    let cases: Vec<(&str, Edit)> = vec![
        (
            "d17.safetensors",
            Box::new(|r, _| flip_last_byte(&r.join("d17.safetensors"))),
        ),
        (
            "d17.safetensors",
            Box::new(|r, _| std::fs::remove_file(r.join("d17.safetensors")).unwrap()),
        ),
        (
            "d17.sha256",
            Box::new(|r, _| edit_manifest(r, |m| m["d17"]["sha256"] = json!("0".repeat(64)))),
        ),
        (
            "content_sha256",
            Box::new(|r, _| {
                edit_manifest(r, |m| m["d17"]["content_sha256"] = json!("1".repeat(64)))
            }),
        ),
        (
            "row_letters",
            Box::new(|r, _| {
                edit_manifest(r, |m| m["d17"]["row_letters"] = json!("ABCDEFGHIJKLMNOZP"))
            }),
        ),
        (
            "hidden_size",
            Box::new(|r, _| edit_manifest(r, |m| m["d17"]["hidden_size"] = json!(HIDDEN + 1))),
        ),
        (
            "d17",
            Box::new(|r, _| edit_manifest(r, |m| m["d17"] = Value::Null)),
        ),
        (
            "alpha",
            Box::new(|r, _| edit_manifest(r, |m| m["lora"]["alpha"] = json!(4))),
        ),
        (
            "rank",
            Box::new(|r, _| edit_manifest(r, |m| m["lora"]["rank"] = json!(R + 1))),
        ),
        (
            "model.safetensors",
            Box::new(|r, _| flip_last_byte(&r.join("model.safetensors"))),
        ),
        (
            "format",
            Box::new(|r, _| edit_manifest(r, |m| m["format"] = json!("qd-lora-merge.v1"))),
        ),
        (
            "not listed",
            Box::new(|r, _| std::fs::write(r.join("extra.safetensors"), b"x").unwrap()),
        ),
        (
            "config.json",
            Box::new(|r, _| std::fs::write(r.join("config.json"), b"{}").unwrap()),
        ),
        // A tower merged at another alpha, its hash recorded: its header names alpha 4.
        (
            "lora_merge_alpha",
            Box::new(|r, root| swap_tower(r, &root.join("alpha4"))),
        ),
        // The same tower merged without D17, its hash recorded: its header names no D17.
        (
            "lora_merge_d17_sha256",
            Box::new(|r, root| swap_tower(r, &root.join("plain"))),
        ),
    ];
    for (n, (needle, edit)) in cases.into_iter().enumerate() {
        let b = build(&format!("edit{n}"), true, 2);
        let alpha4 = build(&format!("edit{n}-a4"), true, 4);
        std::fs::rename(&alpha4.release, b.root.join("alpha4")).unwrap();
        let plain = build(&format!("edit{n}-plain"), false, 2);
        std::fs::rename(&plain.release, b.root.join("plain")).unwrap();
        edit(&b.release, &b.root);
        let e = verify_merged_release(&b.release, Some(&b.pins)).expect_err(needle);
        assert_eq!(e.kind, RefusalKind::Release, "{needle}: {e}");
        assert!(
            e.detail.contains(needle),
            "{needle:?} not in {:?}",
            e.detail
        );
    }
}

#[test]
fn a_release_without_d17_that_gains_a_d17_file_is_refused() {
    let b = build("plain-gains", false, 2);
    let with = build("plain-gains-d17", true, 2);
    std::fs::copy(
        with.release.join("d17.safetensors"),
        b.release.join("d17.safetensors"),
    )
    .unwrap();
    let e = verify_merged_release(&b.release, Some(&b.pins)).expect_err("an unbound D17");
    assert_eq!(e.kind, RefusalKind::Release, "{e}");
    assert!(e.detail.contains("d17.safetensors"), "{}", e.detail);
}
