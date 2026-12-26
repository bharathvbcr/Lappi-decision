//! qd-merge-lora: a base snapshot plus one LoRA adapter -> a snapshot whose target linears hold
//! `W + (alpha / r) * B @ A`. Tiny synthetic snapshots; the oracle is computed here, independently
//! of the module (f64 sum, rounded to f32, then bf16 round to nearest, ties to even).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use qd_export::RefusalKind;
use qd_export::bf16::{bf16_bits_to_f32, f32_to_bf16_rne};
use qd_export::lora_merge::{
    AdapterPins, GivenPins, LORA_TARGET_SUFFIXES, MANIFEST_FILE, MODEL_FILE, MergeRequest,
    PinSource, TrainRowRef, merge_lora, pins_from_train_row, read_train_row,
};
use qd_export::safetensors::{Dtype, PlannedTensor, SafeTensorsFile, Writer, sha256_file};
use serde_json::{Value, json};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("qd-merge-lora-{tag}-{}-{n}", std::process::id()));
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

const SHARD: &str = "model.safetensors-00001-of-00001.safetensors";
const GATE: &str = "model.language_model.layers.0.mlp.gate_proj.weight";
const Q: &str = "model.language_model.layers.0.self_attn.q_proj.weight";
const EMBED: &str = "model.language_model.embed_tokens.weight";
const NORM: &str = "model.language_model.norm.weight";
const VIS: &str = "model.visual.blocks.0.attn.qkv.weight";
const UNADAPTED: &str = "model.language_model.layers.0.linear_attn.in_proj_a.weight";

struct T {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn t(name: &str, dtype: Dtype, shape: &[usize], bytes: Vec<u8>) -> T {
    T {
        name: name.into(),
        dtype,
        shape: shape.to_vec(),
        bytes,
    }
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| f32_to_bf16_rne(*v).unwrap().to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_st(path: &Path, tensors: &[T]) {
    let plan = tensors
        .iter()
        .map(|x| PlannedTensor {
            name: x.name.clone(),
            dtype: x.dtype,
            shape: x.shape.clone(),
        })
        .collect();
    let mut w = Writer::create(path, plan).unwrap();
    let by: BTreeMap<&str, &T> = tensors.iter().map(|x| (x.name.as_str(), x)).collect();
    for p in w.order() {
        w.begin(&p.name).unwrap();
        w.write(&by[p.name.as_str()].bytes).unwrap();
        w.end().unwrap();
    }
    w.finish().unwrap();
}

fn ramp(n: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.37 + offset).sin() * scale)
        .collect()
}

/// Base: gate_proj [8, 4] and q_proj [6, 4] (the targets), embed, norm (bf16), a visual F32
/// tensor and an unadapted GDN linear that is never merged.
fn base_tensors() -> Vec<T> {
    vec![
        t(GATE, Dtype::Bf16, &[8, 4], bf16_bytes(&ramp(32, 0.05, 0.1))),
        t(Q, Dtype::Bf16, &[6, 4], bf16_bytes(&ramp(24, 0.04, 0.7))),
        t(
            EMBED,
            Dtype::Bf16,
            &[10, 4],
            bf16_bytes(&ramp(40, 0.02, 0.3)),
        ),
        t(NORM, Dtype::Bf16, &[4], bf16_bytes(&[1.0, 0.5, 0.25, 2.0])),
        t(VIS, Dtype::F32, &[3], f32_bytes(&[0.1, 0.2, 0.3])),
        t(
            UNADAPTED,
            Dtype::Bf16,
            &[2, 4],
            bf16_bytes(&ramp(8, 0.03, 0.9)),
        ),
    ]
}

fn write_base(dir: &Path, tensors: &[T]) {
    write_st(&dir.join(SHARD), tensors);
    let map: serde_json::Map<String, Value> = tensors
        .iter()
        .map(|x| (x.name.clone(), json!(SHARD)))
        .collect();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"metadata": {}, "weight_map": map})).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.join("config.json"), br#"{"model_type":"qwen3_5"}"#).unwrap();
    std::fs::write(dir.join("tokenizer.json"), br#"{"version":"1.0"}"#).unwrap();
    std::fs::write(dir.join(".gitattributes"), b"*.safetensors filter=lfs\n").unwrap();
}

const R: usize = 2;

/// A pair for a module: A [R, in], B [out, R], F32.
fn pair(module: &str, out: usize, inp: usize, seed: f32) -> Vec<T> {
    vec![
        t(
            &format!("{module}.lora_A.weight"),
            Dtype::F32,
            &[R, inp],
            f32_bytes(&ramp(R * inp, 0.5, seed)),
        ),
        t(
            &format!("{module}.lora_B.weight"),
            Dtype::F32,
            &[out, R],
            f32_bytes(&ramp(out * R, 0.02, seed + 1.3)),
        ),
    ]
}

fn adapter_tensors() -> Vec<T> {
    let mut v = pair("layers.0.mlp.gate_proj", 8, 4, 0.2);
    v.extend(pair("layers.0.self_attn.q_proj", 6, 4, 0.9));
    v
}

struct Case {
    _root: TempDir,
    base: PathBuf,
    adapter: PathBuf,
    out: PathBuf,
}

fn case(tag: &str, base: Vec<T>, adapter: Vec<T>) -> Case {
    let root = TempDir::new(tag);
    let b = root.0.join("base");
    std::fs::create_dir_all(&b).unwrap();
    write_base(&b, &base);
    let a = root.0.join("adapter-epoch3.safetensors");
    write_st(&a, &adapter);
    let out = root.0.join("merged");
    Case {
        base: b,
        adapter: a,
        out,
        _root: root,
    }
}

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn req(c: &Case, alpha: u32) -> MergeRequest {
    MergeRequest {
        base_snapshot: c.base.clone(),
        base_sha256: hex(sha256_file(&c.base.join(SHARD)).unwrap()),
        adapter: c.adapter.clone(),
        adapter_sha256: hex(sha256_file(&c.adapter).unwrap()),
        rank: R,
        alpha,
        pins_from: None,
        arm: None,
        out: c.out.clone(),
    }
}

fn read_all(f: &SafeTensorsFile, name: &str) -> Vec<u8> {
    let info = &f.tensors()[name];
    let mut buf = vec![0u8; usize::try_from(info.nbytes()).unwrap()];
    f.read_tensor_range(info, 0, &mut buf).unwrap();
    buf
}

fn as_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn bf16_to_f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

/// The oracle: bf16 bits of round_f32(W + s * sum_k B[o,k] A[k,i]) with the sum in f64.
fn oracle(w: &[f32], a: &[f32], b: &[f32], out: usize, inp: usize, s: f64) -> Vec<u8> {
    let mut v = Vec::with_capacity(out * inp * 2);
    for o in 0..out {
        for i in 0..inp {
            let mut acc = 0f64;
            for k in 0..R {
                acc += f64::from(b[o * R + k]) * f64::from(a[k * inp + i]);
            }
            let x = (f64::from(w[o * inp + i]) + s * acc) as f32;
            v.extend_from_slice(&f32_to_bf16_rne(x).unwrap().to_le_bytes());
        }
    }
    v
}

fn check_merge(alpha: u32) {
    let c = case(&format!("ok{alpha}"), base_tensors(), adapter_tensors());
    let s = merge_lora(&req(&c, alpha)).expect("merge");
    let scaling = f64::from(alpha) / R as f64;
    assert_eq!(s.rank, R);
    assert_eq!(s.alpha, alpha);
    assert!((s.scaling - scaling).abs() < 1e-12);
    assert_eq!(s.merged.len(), 2);
    assert_eq!(s.copied, 4);

    let base = SafeTensorsFile::open(&c.base.join(SHARD)).unwrap();
    let ad = SafeTensorsFile::open(&c.adapter).unwrap();
    let merged = SafeTensorsFile::open(&c.out.join(MODEL_FILE)).unwrap();
    assert_eq!(
        merged.tensors().keys().collect::<Vec<_>>(),
        base.tensors().keys().collect::<Vec<_>>(),
        "the merged file holds exactly the base's tensors"
    );
    for (name, module, out, inp) in [
        (GATE, "layers.0.mlp.gate_proj", 8, 4),
        (Q, "layers.0.self_attn.q_proj", 6, 4),
    ] {
        let w = bf16_to_f32s(&read_all(&base, name));
        let a = as_f32(&read_all(&ad, &format!("{module}.lora_A.weight")));
        let b = as_f32(&read_all(&ad, &format!("{module}.lora_B.weight")));
        assert_eq!(merged.tensors()[name].dtype, Dtype::Bf16);
        assert_eq!(
            read_all(&merged, name),
            oracle(&w, &a, &b, out, inp, scaling),
            "{name}"
        );
        assert_ne!(
            read_all(&merged, name),
            read_all(&base, name),
            "{name}: the delta moved bits"
        );
    }
    for name in [EMBED, NORM, VIS, UNADAPTED] {
        assert_eq!(
            read_all(&merged, name),
            read_all(&base, name),
            "{name} is copied as is"
        );
        assert_eq!(merged.tensors()[name].dtype, base.tensors()[name].dtype);
    }
    for m in &s.merged {
        assert!(m.delta_l2 > 0.0, "{}", m.name);
        assert!(
            (0.0..=1.0).contains(&m.delta_rel_l2_error),
            "{}: {}",
            m.name,
            m.delta_rel_l2_error
        );
    }
    // Side files are copied byte for byte; the shard index, the shard name and .gitattributes are not.
    for f in ["config.json", "tokenizer.json"] {
        assert_eq!(
            std::fs::read(c.out.join(f)).unwrap(),
            std::fs::read(c.base.join(f)).unwrap()
        );
    }
    for f in ["model.safetensors.index.json", SHARD, ".gitattributes"] {
        assert!(
            !c.out.join(f).exists(),
            "{f} must not be in the merged snapshot"
        );
    }
    let m: Value =
        serde_json::from_slice(&std::fs::read(c.out.join(MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(m["format"], "qd-lora-merge.v1");
    assert_eq!(
        m["adapter"]["sha256"],
        hex(sha256_file(&c.adapter).unwrap())
    );
    assert_eq!(
        m["base"]["safetensors_sha256"],
        hex(sha256_file(&c.base.join(SHARD)).unwrap())
    );
    assert_eq!(
        m["output"]["model_sha256"],
        hex(sha256_file(&c.out.join(MODEL_FILE)).unwrap())
    );
    assert_eq!(m["rank"], R);
    assert_eq!(m["alpha"], alpha);
    assert_eq!(m["merged"].as_array().unwrap().len(), 2);
    assert_eq!(
        s.model_sha256,
        hex(sha256_file(&c.out.join(MODEL_FILE)).unwrap())
    );
}

#[test]
fn merged_targets_equal_the_oracle_and_everything_else_is_copied() {
    check_merge(2);
}

#[test]
fn the_scaling_is_alpha_over_rank() {
    check_merge(4);
}

#[test]
fn a_rerun_gives_the_same_bytes() {
    let c = case("rerun", base_tensors(), adapter_tensors());
    let a = merge_lora(&req(&c, 2)).unwrap();
    let mut r = req(&c, 2);
    r.out = c.out.with_file_name("merged-again");
    let b = merge_lora(&r).unwrap();
    assert_eq!(a.model_sha256, b.model_sha256);
}

fn refused(c: &Case, r: &MergeRequest, kind: RefusalKind, needle: &str) {
    let e = merge_lora(r).expect_err("must refuse");
    assert_eq!(e.kind, kind, "{e}");
    assert!(
        e.detail.contains(needle),
        "detail {:?} lacks {needle:?}",
        e.detail
    );
    assert!(!c.out.exists(), "a refusal leaves no output");
    let leftovers: Vec<_> = std::fs::read_dir(c.out.parent().unwrap())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains("merged"))
        .collect();
    assert!(leftovers.is_empty(), "staging left behind: {leftovers:?}");
}

#[test]
fn an_existing_output_is_refused() {
    let c = case("exists", base_tensors(), adapter_tensors());
    std::fs::create_dir_all(&c.out).unwrap();
    let e = merge_lora(&req(&c, 2)).expect_err("must refuse");
    assert_eq!(e.kind, RefusalKind::OutputExists, "{e}");
}

#[test]
fn an_adapter_that_is_not_the_pinned_file_is_refused() {
    let c = case("pin", base_tensors(), adapter_tensors());
    let mut r = req(&c, 2);
    r.adapter_sha256 = "0".repeat(64);
    refused(&c, &r, RefusalKind::Adapter, "sha256");
    let mut r = req(&c, 2);
    r.adapter_sha256 = "not-hex".into();
    refused(&c, &r, RefusalKind::Adapter, "64 hex");
}

#[test]
fn alpha_zero_is_refused() {
    let c = case("alpha0", base_tensors(), adapter_tensors());
    refused(&c, &req(&c, 0), RefusalKind::Adapter, "alpha");
}

#[test]
fn an_unpaired_factor_is_refused() {
    let mut a = adapter_tensors();
    a.retain(|x| x.name != "layers.0.self_attn.q_proj.lora_B.weight");
    let c = case("orphan", base_tensors(), a);
    refused(&c, &req(&c, 2), RefusalKind::Adapter, "lora_B");
}

#[test]
fn a_key_that_is_not_a_lora_factor_is_refused() {
    let mut a = adapter_tensors();
    a.push(t(
        "layers.0.mlp.gate_proj.magnitude",
        Dtype::F32,
        &[8],
        f32_bytes(&[0.0; 8]),
    ));
    let c = case("stray", base_tensors(), a);
    refused(&c, &req(&c, 2), RefusalKind::Adapter, "not a LoRA factor");
}

#[test]
fn a_module_outside_the_target_table_is_refused() {
    let mut a = adapter_tensors();
    a.extend(pair("layers.0.linear_attn.in_proj_a", 2, 4, 0.4));
    let c = case("untargeted", base_tensors(), a);
    refused(&c, &req(&c, 2), RefusalKind::Adapter, "target table");
}

#[test]
fn an_adapter_that_misses_a_base_target_is_refused() {
    let mut a = adapter_tensors();
    a.retain(|x| !x.name.starts_with("layers.0.self_attn.q_proj"));
    let c = case("partial", base_tensors(), a);
    refused(&c, &req(&c, 2), RefusalKind::Adapter, Q);
}

#[test]
fn an_adapter_module_the_base_lacks_is_refused() {
    let mut a = adapter_tensors();
    a.extend(pair("layers.1.mlp.up_proj", 8, 4, 0.6));
    let c = case("phantom", base_tensors(), a);
    refused(
        &c,
        &req(&c, 2),
        RefusalKind::Adapter,
        "layers.1.mlp.up_proj",
    );
}

#[test]
fn a_factor_shape_that_does_not_fit_the_base_is_refused() {
    let mut a = adapter_tensors();
    a.retain(|x| !x.name.starts_with("layers.0.mlp.gate_proj"));
    a.extend(pair("layers.0.mlp.gate_proj", 7, 4, 0.2));
    let c = case("shape", base_tensors(), a);
    refused(&c, &req(&c, 2), RefusalKind::ShapeMismatch, GATE);
}

#[test]
fn ranks_that_disagree_are_refused() {
    let mut a = adapter_tensors();
    a.retain(|x| !x.name.starts_with("layers.0.mlp.gate_proj"));
    a.push(t(
        "layers.0.mlp.gate_proj.lora_A.weight",
        Dtype::F32,
        &[3, 4],
        f32_bytes(&ramp(12, 0.5, 0.2)),
    ));
    a.push(t(
        "layers.0.mlp.gate_proj.lora_B.weight",
        Dtype::F32,
        &[8, 3],
        f32_bytes(&ramp(24, 0.02, 1.5)),
    ));
    let c = case("rank", base_tensors(), a);
    refused(&c, &req(&c, 2), RefusalKind::Adapter, "rank");
}

#[test]
fn a_factor_that_is_not_f32_is_refused() {
    let mut a = adapter_tensors();
    a.retain(|x| x.name != "layers.0.mlp.gate_proj.lora_A.weight");
    a.push(t(
        "layers.0.mlp.gate_proj.lora_A.weight",
        Dtype::Bf16,
        &[R, 4],
        bf16_bytes(&ramp(8, 0.5, 0.2)),
    ));
    let c = case("dtype", base_tensors(), a);
    refused(&c, &req(&c, 2), RefusalKind::Dtype, "lora_A");
}

#[test]
fn a_non_finite_factor_is_refused() {
    let mut a = adapter_tensors();
    a.retain(|x| x.name != "layers.0.mlp.gate_proj.lora_A.weight");
    let mut v = ramp(8, 0.5, 0.2);
    v[3] = f32::NAN;
    a.push(t(
        "layers.0.mlp.gate_proj.lora_A.weight",
        Dtype::F32,
        &[R, 4],
        f32_bytes(&v),
    ));
    let c = case("nan", base_tensors(), a);
    refused(&c, &req(&c, 2), RefusalKind::NonFinite, "lora_A");
}

#[test]
fn a_merge_that_overflows_bf16_is_refused() {
    let mut a = adapter_tensors();
    a.retain(|x| x.name != "layers.0.mlp.gate_proj.lora_B.weight");
    a.push(t(
        "layers.0.mlp.gate_proj.lora_B.weight",
        Dtype::F32,
        &[8, R],
        f32_bytes(&[3.0e38; 16]),
    ));
    let c = case("overflow", base_tensors(), a);
    // alpha 64 over rank 2 scales 3e38-sized products by 32, past f32 and bf16's ~3.4e38.
    refused(&c, &req(&c, 64), RefusalKind::NonFinite, GATE);
}

#[test]
fn a_base_split_over_two_shards_is_refused() {
    let c = case("shards", base_tensors(), adapter_tensors());
    let mut idx: Value = serde_json::from_slice(
        &std::fs::read(c.base.join("model.safetensors.index.json")).unwrap(),
    )
    .unwrap();
    idx["weight_map"][VIS] = json!("model.safetensors-00002-of-00002.safetensors");
    std::fs::write(
        c.base.join("model.safetensors.index.json"),
        serde_json::to_vec(&idx).unwrap(),
    )
    .unwrap();
    refused(&c, &req(&c, 2), RefusalKind::SourceFormat, "one shard");
}

#[test]
fn a_base_index_that_disagrees_with_its_shard_is_refused() {
    let c = case("indexdrift", base_tensors(), adapter_tensors());
    let mut idx: Value = serde_json::from_slice(
        &std::fs::read(c.base.join("model.safetensors.index.json")).unwrap(),
    )
    .unwrap();
    idx["weight_map"]["model.language_model.extra.weight"] = json!(SHARD);
    std::fs::write(
        c.base.join("model.safetensors.index.json"),
        serde_json::to_vec(&idx).unwrap(),
    )
    .unwrap();
    refused(&c, &req(&c, 2), RefusalKind::SourceFormat, "index");
}

/// The target table is `qd_train.lora.LORA_TARGET_SUFFIXES`, the trainer's canonical copy.
#[test]
fn the_target_table_equals_the_trainers() {
    let src = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/qd_train/lora.py"),
    )
    .unwrap();
    let start = src
        .find("LORA_TARGET_SUFFIXES: Final[tuple[str, ...]] = (")
        .expect("the tuple");
    let body = &src[start..];
    let body = &body[body.find('(').unwrap() + 1..body.find("\n)").unwrap()];
    let py: Vec<String> = body
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with('"'))
        .map(|l| l.trim_end_matches(',').trim_matches('"').to_string())
        .collect();
    assert_eq!(
        py,
        LORA_TARGET_SUFFIXES
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
    );
}

// ---- 2026-12-04 (Lappi v2 wave 1, lane B): pins bound before anything is written, and a tiny
// tower whose merged bits are worked out by hand.

/// A tower with one target, `gate_proj` `[5, 1]`, rank 1, alpha 2 (scaling 2), A = [[1.0]], so the
/// update of row `o` is exactly `2 * B[o]`. The expected bits are worked out by hand, not by a
/// second implementation:
///
/// | o | W (bits) | 2 * B[o] | exact W' | bf16 W' | why |
/// |---|---|---|---|---|---|
/// | 0 | 1.0 (3F80) | 2^-8 | 1.00390625 | 3F80 | a tie at half an ulp; the even neighbour is below |
/// | 1 | 1.0078125 (3F81) | 2^-8 | 1.01171875 | 3F82 | a tie; the even neighbour is above |
/// | 2 | 1.0 (3F80) | 0.001 | 1.001 | 3F80 | under half an ulp: the update is lost |
/// | 3 | 1.9921875 (3FFF) | 0.004 | 1.9961875 | 4000 | over half an ulp: rounds up, carrying into the exponent |
/// | 4 | -1.0 (BF80) | -0.005 | -1.005 | BF81 | over half an ulp below: the magnitude grows |
///
/// Characterization: this rule is the one the module had before the pins (it passes on e191ef6d's
/// arithmetic); it pins the rounding with constants, which the in-test `oracle` cannot.
#[test]
fn a_hand_computed_tiny_tower_merges_to_known_bf16_bits() {
    let w_bits: [u16; 5] = [0x3F80, 0x3F81, 0x3F80, 0x3FFF, 0xBF80];
    let w: Vec<u8> = w_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let base = vec![
        t(GATE, Dtype::Bf16, &[5, 1], w),
        t(
            EMBED,
            Dtype::Bf16,
            &[10, 4],
            bf16_bytes(&ramp(40, 0.02, 0.3)),
        ),
        t(NORM, Dtype::Bf16, &[4], bf16_bytes(&[1.0, 0.5, 0.25, 2.0])),
    ];
    let adapter = vec![
        t(
            "layers.0.mlp.gate_proj.lora_A.weight",
            Dtype::F32,
            &[1, 1],
            f32_bytes(&[1.0]),
        ),
        t(
            "layers.0.mlp.gate_proj.lora_B.weight",
            Dtype::F32,
            &[5, 1],
            f32_bytes(&[0.001_953_125, 0.001_953_125, 0.0005, 0.002, -0.0025]),
        ),
    ];
    let c = case("hand", base, adapter);
    let mut r = req(&c, 2);
    r.rank = 1;
    let s = merge_lora(&r).expect("merge");
    assert_eq!((s.rank, s.alpha, s.scaling), (1, 2, 2.0));
    let f = SafeTensorsFile::open(&c.out.join(MODEL_FILE)).unwrap();
    let got: Vec<u16> = read_all(&f, GATE)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    assert_eq!(got, vec![0x3F80, 0x3F82, 0x3F80, 0x4000, 0xBF81]);
}

#[test]
fn a_base_that_is_not_the_pinned_file_is_refused() {
    let c = case("basepin", base_tensors(), adapter_tensors());
    let mut r = req(&c, 2);
    r.base_sha256 = "0".repeat(64);
    refused(&c, &r, RefusalKind::Base, "sha256");
    let mut r = req(&c, 2);
    r.base_sha256 = "ABC".into();
    refused(&c, &r, RefusalKind::Base, "64 hex");
}

#[test]
fn an_adapter_whose_rank_is_not_the_pinned_rank_is_refused() {
    let c = case("rankpin", base_tensors(), adapter_tensors());
    let mut r = req(&c, 2);
    r.rank = R + 1;
    refused(&c, &r, RefusalKind::Adapter, "rank");
}

#[test]
fn the_manifest_records_both_hashes_the_pins_and_the_train_row() {
    let c = case("manifest-pins", base_tensors(), adapter_tensors());
    let mut r = req(&c, 2);
    let row = TrainRowRef {
        ledger: PathBuf::from("ledger/job-model-lora-quick2-2026-11-19.jsonl"),
        run_id: "run-1".into(),
        epoch: 3,
    };
    r.pins_from = Some(PinSource::TrainRow(row));
    merge_lora(&r).expect("merge");
    let m: Value =
        serde_json::from_slice(&std::fs::read(c.out.join(MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(m["base"]["safetensors_sha256"], json!(r.base_sha256));
    assert_eq!(m["adapter"]["sha256"], json!(r.adapter_sha256));
    assert_eq!(m["rank"], json!(R));
    assert_eq!(m["alpha"], json!(2));
    assert_eq!(
        m["train_row"],
        json!({"ledger": "ledger/job-model-lora-quick2-2026-11-19.jsonl", "run_id": "run-1", "epoch": 3})
    );
}

const BASE_HEX: &str = "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d";
const E3_HEX: &str = "9ba9950ca58fd5dc425ac4cb8bffe50eb0f82bb400a4b6a2abaede562aff6c7f";

/// The shape of a `tools/job_lora_run.py` train row (the quick2 seed-0 row's pins; nothing else).
fn train_row() -> Value {
    json!({
        "kind": "job-model-lora-quick2-train",
        "run_id": "7114358a-0716-42c8-ac7b-572ed172418f",
        "status": "completed",
        "seed": 0,
        "base_safetensors_sha256": BASE_HEX,
        "lora": {"adapted_linears": 150, "alpha": 16, "r": 16},
        "adapters": [
            {"epoch": 1, "file": "adapter-epoch1.safetensors", "sha256": "1".repeat(64)},
            {"epoch": 3, "file": "adapter-epoch3.safetensors", "sha256": E3_HEX},
        ],
    })
}

#[test]
fn a_train_row_gives_the_pins_of_one_epoch() {
    let p = pins_from_train_row(&train_row(), 3).expect("pins");
    assert_eq!(
        p,
        AdapterPins {
            base_sha256: BASE_HEX.into(),
            adapter_sha256: E3_HEX.into(),
            rank: 16,
            alpha: 16,
        }
    );
}

/// An edit to a train row.
type Mutate = Box<dyn Fn(&mut Value)>;

#[test]
fn a_train_row_that_cannot_pin_is_refused() {
    let cases: Vec<(&str, Mutate, u32)> = vec![
        ("completed", Box::new(|r| r["status"] = json!("running")), 3),
        (
            "-train",
            Box::new(|r| r["kind"] = json!("job-model-lora-quick2-export")),
            3,
        ),
        ("epoch 2", Box::new(|_| {}), 2),
        (
            "epoch 3",
            Box::new(|r| {
                r["adapters"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"epoch": 3, "sha256": "2".repeat(64)}));
            }),
            3,
        ),
        ("lora.r", Box::new(|r| r["lora"]["r"] = json!(0)), 3),
        ("lora.r", Box::new(|r| r["lora"]["r"] = json!(16.5)), 3),
        (
            "lora.alpha",
            Box::new(|r| r["lora"]["alpha"] = Value::Null),
            3,
        ),
        (
            "base_safetensors_sha256",
            Box::new(|r| r["base_safetensors_sha256"] = json!("x")),
            3,
        ),
        (
            "sha256",
            Box::new(|r| r["adapters"][1]["sha256"] = json!(7)),
            3,
        ),
    ];
    for (needle, mutate, epoch) in cases {
        let mut row = train_row();
        mutate(&mut row);
        let e = pins_from_train_row(&row, epoch).expect_err(needle);
        assert_eq!(e.kind, RefusalKind::Adapter, "{e}");
        assert!(
            e.detail.contains(needle),
            "{needle:?} not in {:?}",
            e.detail
        );
    }
}

/// A value given by hand must equal the train row's; with no row, every pin must be given.
#[test]
fn given_pins_must_agree_with_the_train_row() {
    let row = pins_from_train_row(&train_row(), 3).unwrap();
    let none = GivenPins::default();
    assert_eq!(none.clone().resolve(Some(&row)).unwrap(), row);
    let same = GivenPins {
        base_sha256: Some(BASE_HEX.into()),
        adapter_sha256: Some(E3_HEX.into()),
        rank: Some(16),
        alpha: Some(16),
    };
    assert_eq!(same.clone().resolve(Some(&row)).unwrap(), row);
    assert_eq!(same.resolve(None).unwrap(), row);
    for (needle, given) in [
        (
            "alpha",
            GivenPins {
                alpha: Some(32),
                ..GivenPins::default()
            },
        ),
        (
            "rank",
            GivenPins {
                rank: Some(8),
                ..GivenPins::default()
            },
        ),
        (
            "base",
            GivenPins {
                base_sha256: Some("0".repeat(64)),
                ..GivenPins::default()
            },
        ),
        (
            "adapter",
            GivenPins {
                adapter_sha256: Some("0".repeat(64)),
                ..GivenPins::default()
            },
        ),
    ] {
        let e = given.resolve(Some(&row)).expect_err(needle);
        assert_eq!(e.kind, RefusalKind::Adapter, "{e}");
        assert!(
            e.detail.contains(needle),
            "{needle:?} not in {:?}",
            e.detail
        );
    }
    let e = GivenPins {
        alpha: Some(16),
        ..GivenPins::default()
    }
    .resolve(None)
    .expect_err("no row and missing pins");
    assert!(e.detail.contains("train row"), "{}", e.detail);
}

#[test]
fn the_train_row_is_found_once_by_its_run_id() {
    let root = TempDir::new("ledger");
    let path = root.0.join("train.jsonl");
    let other = json!({"kind": "job-model-lora-quick2-mac-environment", "run_id": "env-1"});
    let text = format!("{other}\n{}\n", train_row());
    std::fs::write(&path, text).unwrap();
    let row = read_train_row(&path, "7114358a-0716-42c8-ac7b-572ed172418f").expect("row");
    assert_eq!(row["seed"], json!(0));
    let e = read_train_row(&path, "missing").expect_err("absent");
    assert!(e.detail.contains("no row"), "{}", e.detail);
    let twice = format!("{}\n{}\n", train_row(), train_row());
    std::fs::write(&path, twice).unwrap();
    let e = read_train_row(&path, "7114358a-0716-42c8-ac7b-572ed172418f").expect_err("twice");
    assert!(e.detail.contains("2 rows"), "{}", e.detail);
    std::fs::write(&path, "{not json\n").unwrap();
    let e = read_train_row(&path, "x").expect_err("bad line");
    assert!(e.detail.contains("line 1"), "{}", e.detail);
}

// ---- 2026-12-04 (Lappi v2, lane W): D17 carried through the merge as its own block, and the
// merged snapshot written as a release qd-metal loads (release_manifest.json).

const D17_KEY: &str = "d17.delta";
/// base_tensors' embedding is [10, 4].
const HIDDEN: usize = 4;

fn d17_values() -> Vec<f32> {
    (0..17 * HIDDEN).map(|i| (i as f32 - 30.0) / 64.0).collect()
}

fn sha_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

/// The `__metadata__` object of a safetensors file's header, read by hand.
fn header_metadata(path: &Path) -> serde_json::Map<String, Value> {
    let bytes = std::fs::read(path).unwrap();
    let n = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
    let header: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    header["__metadata__"]
        .as_object()
        .cloned()
        .unwrap_or_default()
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn an_adapter_with_d17_merges_and_the_release_carries_d17_as_its_own_block() {
    let d = d17_values();
    let mut a = adapter_tensors();
    a.push(t(D17_KEY, Dtype::F32, &[17, HIDDEN], f32_bytes(&d)));
    let c = case("d17", base_tensors(), a);
    let r = req(&c, 2);
    merge_lora(&r).expect("an adapter with d17.delta merges");

    // The tower is the one the same adapter without D17 gives, tensor for tensor.
    let c0 = case("d17-none", base_tensors(), adapter_tensors());
    merge_lora(&req(&c0, 2)).expect("merge");
    let (m1, m0) = (
        SafeTensorsFile::open(&c.out.join(MODEL_FILE)).unwrap(),
        SafeTensorsFile::open(&c0.out.join(MODEL_FILE)).unwrap(),
    );
    assert_eq!(
        m1.tensors().keys().collect::<Vec<_>>(),
        m0.tensors().keys().collect::<Vec<_>>()
    );
    for name in m0.tensors().keys() {
        assert_eq!(read_all(&m1, name), read_all(&m0, name), "{name}");
    }

    // D17 is its own file, bit for bit.
    let f = SafeTensorsFile::open(&c.out.join("d17.safetensors")).unwrap();
    assert_eq!(f.tensors().keys().collect::<Vec<_>>(), vec!["delta"]);
    assert_eq!(f.tensors()["delta"].dtype, Dtype::F32);
    assert_eq!(f.tensors()["delta"].shape, vec![17, HIDDEN]);
    assert_eq!(read_all(&f, "delta"), f32_bytes(&d));
    let content = sha_hex(&f32_bytes(&d));

    // The release manifest: the pins, every file's hash, and the d17 block qd-metal's loader reads.
    let m = read_json(&c.out.join("release_manifest.json"));
    assert_eq!(m["format"], "qd-lora-merged-release.v1");
    assert_eq!(m["lora"]["base_safetensors_sha256"], json!(r.base_sha256));
    assert_eq!(m["lora"]["adapter_sha256"], json!(r.adapter_sha256));
    assert_eq!(m["lora"]["rank"], json!(R));
    assert_eq!(m["lora"]["alpha"], json!(2));
    let d17_sha = hex(sha256_file(&c.out.join("d17.safetensors")).unwrap());
    assert_eq!(m["d17"]["sha256"], json!(d17_sha));
    assert_eq!(m["files"]["d17.safetensors"]["sha256"], json!(d17_sha));
    assert_eq!(m["d17"]["content_sha256"], json!(content));
    assert_eq!(m["d17"]["hidden_size"], json!(HIDDEN));
    assert_eq!(m["d17"]["rows"], json!(17));
    assert_eq!(
        m["d17"]["row_letters"],
        json!(qd_export::export::d17_row_letters())
    );
    assert_eq!(
        m["files"][MODEL_FILE]["sha256"],
        json!(hex(sha256_file(&c.out.join(MODEL_FILE)).unwrap()))
    );
    // The tower's own header names the D17 it was released with.
    assert_eq!(
        header_metadata(&c.out.join(MODEL_FILE))["lora_merge_d17_sha256"],
        json!(content)
    );
    // The merge record says the same.
    let rec = read_json(&c.out.join(MANIFEST_FILE));
    assert_eq!(rec["d17"]["content_sha256"], json!(content));
}

/// Lane B's merged file is unchanged by this lane when there is no D17: the header carries exactly
/// the keys it carried, the writer's `format` and lane B's five (so c7a3c4f5 re-merges to the same
/// bytes), there is no D17 file, and the
/// release's d17 block is null.
#[test]
fn a_merge_without_d17_keeps_lane_bs_header_and_writes_a_null_d17_block() {
    let c = case("nod17", base_tensors(), adapter_tensors());
    merge_lora(&req(&c, 2)).expect("merge");
    let keys: Vec<String> = header_metadata(&c.out.join(MODEL_FILE))
        .keys()
        .cloned()
        .collect();
    assert_eq!(
        keys,
        vec![
            "format",
            "lora_merge_adapter_sha256",
            "lora_merge_alpha",
            "lora_merge_base_sha256",
            "lora_merge_format",
            "lora_merge_rank"
        ]
    );
    assert!(!c.out.join("d17.safetensors").exists());
    let m = read_json(&c.out.join("release_manifest.json"));
    assert_eq!(m["format"], "qd-lora-merged-release.v1");
    assert_eq!(m["d17"], Value::Null);
    assert!(m["files"]["d17.safetensors"].is_null());
}

#[test]
fn a_d17_that_does_not_fit_the_tower_is_refused() {
    let nan = {
        let mut v = d17_values();
        v[5] = f32::NAN;
        v
    };
    let cases: Vec<(RefusalKind, T)> = vec![
        (
            RefusalKind::ShapeMismatch,
            t(
                D17_KEY,
                Dtype::F32,
                &[16, HIDDEN],
                f32_bytes(&d17_values()[..16 * HIDDEN]),
            ),
        ),
        (
            RefusalKind::ShapeMismatch,
            t(
                D17_KEY,
                Dtype::F32,
                &[17, HIDDEN + 1],
                f32_bytes(&ramp(17 * (HIDDEN + 1), 0.1, 0.0)),
            ),
        ),
        (
            RefusalKind::ShapeMismatch,
            t(
                D17_KEY,
                Dtype::F32,
                &[17 * HIDDEN],
                f32_bytes(&d17_values()),
            ),
        ),
        (
            RefusalKind::Dtype,
            t(
                D17_KEY,
                Dtype::Bf16,
                &[17, HIDDEN],
                bf16_bytes(&d17_values()),
            ),
        ),
        (
            RefusalKind::NonFinite,
            t(D17_KEY, Dtype::F32, &[17, HIDDEN], f32_bytes(&nan)),
        ),
    ];
    for (n, (kind, d17)) in cases.into_iter().enumerate() {
        let mut a = adapter_tensors();
        a.push(d17);
        let c = case(&format!("d17bad{n}"), base_tensors(), a);
        refused(&c, &req(&c, 2), kind, D17_KEY);
    }
    // Another non-LoRA key next to D17 is still refused.
    let mut a = adapter_tensors();
    a.push(t(
        D17_KEY,
        Dtype::F32,
        &[17, HIDDEN],
        f32_bytes(&d17_values()),
    ));
    a.push(t("d17.other", Dtype::F32, &[2], f32_bytes(&[0.0, 1.0])));
    let c = case("d17stray", base_tensors(), a);
    refused(&c, &req(&c, 2), RefusalKind::Adapter, "not a LoRA factor");
}

#[test]
fn a_base_that_is_itself_a_release_is_refused() {
    let c = case("base-release", base_tensors(), adapter_tensors());
    std::fs::write(c.base.join("release_manifest.json"), b"{}").unwrap();
    refused(
        &c,
        &req(&c, 2),
        RefusalKind::SourceFormat,
        "release_manifest.json",
    );
}

// ---- 2026-12-05 (Lappi v2, registration 1): the optional `export_manifest` key is additive.

/// sha256 of a merge's file with the case's temp root replaced by a fixed token: `lora-merge.json`
/// names the base, adapter and output paths the caller chose, which differ per run, and
/// `release_manifest.json` lists that record's sha256 and length.
fn normalized_sha(c: &Case, name: &str) -> String {
    let root = c._root.0.display().to_string();
    let text = std::fs::read_to_string(c.out.join(name))
        .unwrap()
        .replace(&root, "<ROOT>");
    if name == MANIFEST_FILE {
        return sha_hex(text.as_bytes());
    }
    // The release lists the record's own sha256 and length, which carry the root too: both are
    // replaced by tokens, exactly where the release names the record, and nowhere else.
    let record = std::fs::read(c.out.join(MANIFEST_FILE)).unwrap();
    let sha = sha_hex(&record);
    assert_eq!(
        text.matches(sha.as_str()).count(),
        1,
        "{name} lists the record's sha256 once"
    );
    let entry = format!(
        "\"{MANIFEST_FILE}\": {{\n      \"bytes\": {},\n      \"sha256\": \"{sha}\"",
        record.len()
    );
    assert_eq!(
        text.matches(entry.as_str()).count(),
        1,
        "{name} lists the record as {entry:?}"
    );
    let token = format!(
        "\"{MANIFEST_FILE}\": {{\n      \"bytes\": <RECORD_BYTES>,\n      \"sha256\": \"<RECORD_SHA256>\""
    );
    sha_hex(text.replace(entry.as_str(), &token).as_bytes())
}

/// A merge whose pins are given by hand or come from a train row writes `lora-merge.json` and
/// `release_manifest.json` byte for byte as the writer did before the `export_manifest` key
/// existed (pinned from eff57689, the parent of the commit that added it), with and without D17:
/// the key is written only for an export-manifest merge, and nowhere else does a byte move.
#[test]
fn a_merge_without_an_export_manifest_writes_the_bytes_it_wrote_before_the_key_existed() {
    let cases: [(&str, bool, bool, &str, &str); 4] = [
        (
            "pin-hand",
            false,
            false,
            "77051d97b78813e6502282372b16e4656f5af2d2d71d61cbe12f3f150e390bf9",
            "5a0ce8ea9b19b1ed45b9dad822494e402adce0e1205755ff1ea3406a50e08c12",
        ),
        (
            "pin-row",
            true,
            false,
            "9b3485fc287934315c31d0d8e60ee04d6c2c817b8dd5f07a3ae9ab07c7e2e641",
            "7760bab7ce31391aa6c762f504aeded25f7fb0f783e5f1df3f1c1983867ba558",
        ),
        (
            "pin-hand-d17",
            false,
            true,
            "20af229c40822fbcb1dcf45ba2626be7a62d470eea6381b7c645c6ce7c8e8563",
            "42d7418308ae67c5732cf23b8c97014a4845874c54289f2de045c899753088c1",
        ),
        (
            "pin-row-d17",
            true,
            true,
            "f08ae9fe02590ac7e85fa3e860cf6017e3f4558a9bebf7407cda15d98b40b1ff",
            "57838d59ab4e0d4be9173b2ff8b291fb7755ed3a8ab06ed4d6f2605647ef8a87",
        ),
    ];
    let mut got = Vec::new();
    let mut want = Vec::new();
    for (tag, with_row, with_d17, want_record, want_release) in cases {
        let mut a = adapter_tensors();
        if with_d17 {
            a.push(t(
                D17_KEY,
                Dtype::F32,
                &[17, HIDDEN],
                f32_bytes(&d17_values()),
            ));
        }
        let c = case(tag, base_tensors(), a);
        let mut r = req(&c, 2);
        if with_row {
            r.pins_from = Some(PinSource::TrainRow(TrainRowRef {
                ledger: PathBuf::from("ledger/job-model-lora-quick2-2026-11-19.jsonl"),
                run_id: "run-1".into(),
                epoch: 3,
            }));
        }
        merge_lora(&r).expect("merge");
        let root = c._root.0.display().to_string();
        assert!(
            std::fs::read_to_string(c.out.join(MANIFEST_FILE))
                .unwrap()
                .contains(&root),
            "{tag}: the record names no path under the case root, so its normalisation is vacuous"
        );
        let (record, release) = (
            normalized_sha(&c, MANIFEST_FILE),
            normalized_sha(&c, "release_manifest.json"),
        );
        eprintln!("PIN {tag} {record} {release}");
        for name in [MANIFEST_FILE, "release_manifest.json"] {
            assert!(
                read_json(&c.out.join(name))
                    .get("export_manifest")
                    .is_none(),
                "{tag} {name}"
            );
        }
        got.push((tag, record, release));
        want.push((tag, want_record.to_string(), want_release.to_string()));
    }
    assert_eq!(got, want);
}

// ---- 2026-12-05: an exported adapter's scale is the checkpoint's, so only its manifest pins it.

/// An adapter as `qd-export-checkpoint` writes it: the same factors, with the export's layout key
/// in the header (its only metadata; no rank or alpha of its own).
fn exported_like_adapter(c: &Case) -> PathBuf {
    let path = c.adapter.with_file_name("adapter.safetensors");
    let tensors = adapter_tensors();
    let plan = tensors
        .iter()
        .map(|x| PlannedTensor {
            name: x.name.clone(),
            dtype: x.dtype,
            shape: x.shape.clone(),
        })
        .collect();
    let meta: BTreeMap<String, String> = [(
        qd_export::checkpoint_export::META_LAYOUT.to_owned(),
        "nested".to_owned(),
    )]
    .into();
    let mut w = Writer::create_with_metadata(&path, plan, &meta).unwrap();
    let by: BTreeMap<&str, &T> = tensors.iter().map(|x| (x.name.as_str(), x)).collect();
    for p in w.order() {
        w.begin(&p.name).unwrap();
        w.write(&by[p.name.as_str()].bytes).unwrap();
        w.end().unwrap();
    }
    w.finish().unwrap();
    path
}

/// The adapter file carries no alpha, so a merge of an exported adapter whose pins are given by
/// hand (`--rank`/`--alpha`) or read from a train row (which states none for these runs) would
/// fold it in at a scale nothing checks. Only the export manifest, which read rank and alpha from
/// the checkpoint, may pin it; the same factors without the export's header still merge by hand.
#[test]
fn an_exported_adapter_merges_only_with_its_export_manifest() {
    let c = case("exported-hand", base_tensors(), adapter_tensors());
    let exported = exported_like_adapter(&c);
    let mut r = req(&c, 2);
    r.adapter = exported.clone();
    r.adapter_sha256 = hex(sha256_file(&exported).unwrap());
    refused(&c, &r, RefusalKind::Adapter, "export manifest");
    r.pins_from = Some(PinSource::TrainRow(TrainRowRef {
        ledger: PathBuf::from("ledger/x.jsonl"),
        run_id: "run-1".into(),
        epoch: 1,
    }));
    refused(&c, &r, RefusalKind::Adapter, "export manifest");
    // Control: the plain adapter of the same case merges by hand.
    merge_lora(&req(&c, 2)).expect("a plain adapter merges with hand pins");
}
