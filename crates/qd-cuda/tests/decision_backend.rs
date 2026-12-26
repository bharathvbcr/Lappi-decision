use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ojas_core::{
    BackendCore, BackendId, Budget, CapacityCause, CapacityDetail, DType, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_io::{CheckpointView, StDtype, TensorOut, encode_f32_as, write_safetensors};
use ojas_model::qwen35::{Qwen35Tables, forward_hidden, hf_tensors, place_hf};
use ojas_model::{ActivationCheckpoint, Eval, Graph};
use qd_cuda::{
    CudaBackend, CudaConfig, CudaDecisionEngine, CudaServeError, CudaTokenizer,
    LocalDecisionBackend, ModelConfig, map_ojas_error,
};
use qd_runtime::BackendError;
use qd_runtime::answer::{AnswerContext, answer};
use qd_runtime::backend::{DecisionBackend, DecodeMode, QueryKind, SlotQuery};
use qd_runtime::calibration::{CalibrationEntry, CalibrationTable, FeatureOodDetector};
use qd_runtime::context::Context;
use qd_runtime::registry::HeadRegistry;
use qd_runtime::render::RenderCaps;
use qd_runtime::schema::{
    DecisionRequest, HashExpectation, Route, SUPPORTED_SCHEMA_VERSIONS, SlotKind, SlotSpec,
    SlotValue,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "qd_cuda_test_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Write a minimal WordLevel `tokenizer.json` where every option letter `A`..`P`, `Z`,
/// and a few test words map to distinct single token ids in `[0, vocab_size)`.
fn write_test_tokenizer(dir: &Path) -> usize {
    let mut vocab = BTreeMap::<String, u32>::new();
    let mut next = 0u32;
    for ch in b'A'..=b'P' {
        vocab.insert((ch as char).to_string(), next);
        next += 1;
    }
    vocab.insert("Z".to_string(), next);
    next += 1;
    for word in [
        "context", "question", "slot", "one", "two", "yes", "no", "[UNK]",
    ] {
        vocab.insert(word.to_string(), next);
        next += 1;
    }
    let vocab_size = next as usize;
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "[UNK]"
        }
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string_pretty(&tok_json).unwrap(),
    )
    .expect("write tokenizer.json");
    vocab_size
}

fn filled_bytes(len: usize, seed: f32) -> Vec<u8> {
    let vals: Vec<f32> = (0..len)
        .map(|i| seed + ((i % 13) as f32 - 6.0) * 0.03)
        .collect();
    encode_f32_as(StDtype::F32, &vals).expect("encode f32")
}

/// Build a small multi-shard Qwen 3 dense checkpoint (`model.safetensors.index.json`,
/// untied `lm_head`, per-head `q_norm`/`k_norm`).
fn write_sharded_qwen3_snapshot(dir: &Path) {
    let vocab_size = write_test_tokenizer(dir);
    let hidden = 16usize;
    let inter = 32usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 4usize;

    let cfg = serde_json::json!({
        "model_type": "qwen3",
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "hidden_act": "silu",
        "attention_bias": false,
        "tie_word_embeddings": false
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .expect("write config.json");

    let embed = filled_bytes(vocab_size * hidden, 0.1);
    let in_ln = filled_bytes(hidden, 1.0);
    let q_proj = filled_bytes(heads * head_dim * hidden, 0.05);
    let k_proj = filled_bytes(kv_heads * head_dim * hidden, 0.04);
    let v_proj = filled_bytes(kv_heads * head_dim * hidden, 0.03);
    let o_proj = filled_bytes(hidden * heads * head_dim, 0.02);
    let q_norm = filled_bytes(head_dim, 1.0);
    let k_norm = filled_bytes(head_dim, 1.0);
    let post_ln = filled_bytes(hidden, 1.0);
    let gate_proj = filled_bytes(inter * hidden, 0.02);
    let up_proj = filled_bytes(inter * hidden, 0.02);
    let down_proj = filled_bytes(hidden * inter, 0.02);
    let final_norm = filled_bytes(hidden, 1.0);
    let lm_head = filled_bytes(vocab_size * hidden, 0.07);

    let shard1 = "model-00001-of-00002.safetensors";
    let shard2 = "model-00002-of-00002.safetensors";

    write_safetensors(
        &dir.join(shard1),
        &[
            TensorOut {
                name: "model.embed_tokens.weight",
                dtype: StDtype::F32,
                shape: &[vocab_size as u64, hidden as u64],
                data: &embed,
            },
            TensorOut {
                name: "model.layers.0.input_layernorm.weight",
                dtype: StDtype::F32,
                shape: &[hidden as u64],
                data: &in_ln,
            },
            TensorOut {
                name: "model.layers.0.self_attn.q_proj.weight",
                dtype: StDtype::F32,
                shape: &[(heads * head_dim) as u64, hidden as u64],
                data: &q_proj,
            },
            TensorOut {
                name: "model.layers.0.self_attn.k_proj.weight",
                dtype: StDtype::F32,
                shape: &[(kv_heads * head_dim) as u64, hidden as u64],
                data: &k_proj,
            },
            TensorOut {
                name: "model.layers.0.self_attn.v_proj.weight",
                dtype: StDtype::F32,
                shape: &[(kv_heads * head_dim) as u64, hidden as u64],
                data: &v_proj,
            },
            TensorOut {
                name: "model.layers.0.self_attn.o_proj.weight",
                dtype: StDtype::F32,
                shape: &[hidden as u64, (heads * head_dim) as u64],
                data: &o_proj,
            },
            TensorOut {
                name: "model.layers.0.self_attn.q_norm.weight",
                dtype: StDtype::F32,
                shape: &[head_dim as u64],
                data: &q_norm,
            },
            TensorOut {
                name: "model.layers.0.self_attn.k_norm.weight",
                dtype: StDtype::F32,
                shape: &[head_dim as u64],
                data: &k_norm,
            },
        ],
        &[],
    )
    .expect("write shard1");

    write_safetensors(
        &dir.join(shard2),
        &[
            TensorOut {
                name: "model.layers.0.post_attention_layernorm.weight",
                dtype: StDtype::F32,
                shape: &[hidden as u64],
                data: &post_ln,
            },
            TensorOut {
                name: "model.layers.0.mlp.gate_proj.weight",
                dtype: StDtype::F32,
                shape: &[inter as u64, hidden as u64],
                data: &gate_proj,
            },
            TensorOut {
                name: "model.layers.0.mlp.up_proj.weight",
                dtype: StDtype::F32,
                shape: &[inter as u64, hidden as u64],
                data: &up_proj,
            },
            TensorOut {
                name: "model.layers.0.mlp.down_proj.weight",
                dtype: StDtype::F32,
                shape: &[hidden as u64, inter as u64],
                data: &down_proj,
            },
            TensorOut {
                name: "model.norm.weight",
                dtype: StDtype::F32,
                shape: &[hidden as u64],
                data: &final_norm,
            },
            TensorOut {
                name: "lm_head.weight",
                dtype: StDtype::F32,
                shape: &[vocab_size as u64, hidden as u64],
                data: &lm_head,
            },
        ],
        &[],
    )
    .expect("write shard2");

    let index = serde_json::json!({
        "metadata": {},
        "weight_map": {
            "model.embed_tokens.weight": shard1,
            "model.layers.0.input_layernorm.weight": shard1,
            "model.layers.0.self_attn.q_proj.weight": shard1,
            "model.layers.0.self_attn.k_proj.weight": shard1,
            "model.layers.0.self_attn.v_proj.weight": shard1,
            "model.layers.0.self_attn.o_proj.weight": shard1,
            "model.layers.0.self_attn.q_norm.weight": shard1,
            "model.layers.0.self_attn.k_norm.weight": shard1,
            "model.layers.0.post_attention_layernorm.weight": shard2,
            "model.layers.0.mlp.gate_proj.weight": shard2,
            "model.layers.0.mlp.up_proj.weight": shard2,
            "model.layers.0.mlp.down_proj.weight": shard2,
            "model.norm.weight": shard2,
            "lm_head.weight": shard2
        }
    });
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&index).unwrap(),
    )
    .expect("write index.json");
}

fn write_qwen35_snapshot_with_gdn_scale(dir: &Path, layer0_gdn_scale: f32) {
    let vocab_size = write_test_tokenizer(dir);
    let hidden = 16usize;

    let cfg = serde_json::json!({
        "tie_word_embeddings": true,
        "text_config": {
            "hidden_size": hidden,
            "intermediate_size": 32,
            "vocab_size": vocab_size,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "hidden_act": "silu",
            "attn_output_gate": true,
            "attention_bias": false,
            "rms_norm_eps": 1e-6,
            "linear_key_head_dim": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.5
            }
        }
    });
    let cfg_text = serde_json::to_string_pretty(&cfg).unwrap();
    std::fs::write(dir.join("config.json"), &cfg_text).expect("write config.json");

    let parsed = ModelConfig::from_json(&cfg_text).expect("parse qwen35 test config");
    let specs = hf_tensors(parsed.spec(), parsed.tower_prefix());

    let mut owned_data: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(specs.len());
    for (idx, t) in specs.iter().enumerate() {
        let numel: usize = t.shape.iter().product();
        let seed = if t.name.ends_with("A_log") {
            -0.5
        } else if t.name.ends_with("dt_bias") {
            0.05
        } else if t.name.ends_with("norm.weight") {
            0.02
        } else {
            0.04 + ((idx % 7) as f32) * 0.01
        };
        let scale = if t
            .name
            .starts_with("model.language_model.layers.0.linear_attn.")
            && (t.name.ends_with("in_proj_qkv.weight") || t.name.ends_with("out_proj.weight"))
        {
            layer0_gdn_scale
        } else {
            1.0
        };
        let vals: Vec<f32> = (0..numel)
            .map(|i| (seed + ((i % 13) as f32 - 6.0) * 0.02) * scale)
            .collect();
        let bytes = encode_f32_as(StDtype::F32, &vals).expect("encode f32");
        let shape_u64: Vec<u64> = t.shape.iter().map(|&d| d as u64).collect();
        owned_data.push((t.name.clone(), shape_u64, bytes));
    }

    let tensor_outs: Vec<TensorOut<'_>> = owned_data
        .iter()
        .map(|(name, shape, data)| TensorOut {
            name: name.as_str(),
            dtype: StDtype::F32,
            shape: shape.as_slice(),
            data: data.as_slice(),
        })
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &tensor_outs, &[])
        .expect("write model.safetensors");
}

fn write_qwen35_snapshot(dir: &Path) {
    write_qwen35_snapshot_with_gdn_scale(dir, 1.0);
}

fn test_config(snapshot: PathBuf) -> CudaConfig {
    CudaConfig {
        snapshot,
        calibration_hash: "cal-hash-v1".to_string(),
        queue_capacity: 4,
        max_entries: 8,
        max_tokens: 64,
        budget_bytes: 64 * 1024 * 1024,
        device_ordinal: 0,
        job_timeout: Duration::from_secs(5),
    }
}

#[test]
fn qwen3_sharded_untied_decision_backend_contract() {
    let dir = TempDir::new("qwen3_sharded");
    write_sharded_qwen3_snapshot(dir.path());

    let cfg = test_config(dir.path().to_path_buf());
    let budget = Budget::new(cfg.budget_bytes);
    let backend =
        LocalDecisionBackend::open(CpuBackend::new(budget.clone()), budget, &cfg).expect("open");

    assert!(backend.identity().is_model);
    assert!(backend.identity().state_host_visible);
    assert!(backend.identity().name.contains("qwen3"));
    assert!(backend.prompt_encoder().is_some());

    let handle = backend.prefill("context question").expect("prefill");
    assert_eq!(handle.token_count, 2);

    let mut snap = backend.snapshot(&handle).expect("snapshot");
    let before = snap.state_digest();

    let query = SlotQuery {
        slot_name: "decision",
        suffix: "slot one",
        rows: 3,
        kind: QueryKind::Letters,
    };
    let logits_ro = backend
        .decode_slot(&mut snap, &query, DecodeMode::ReadOnly)
        .expect("readonly decode");
    assert_eq!(logits_ro.kind, QueryKind::Letters);
    assert_eq!(logits_ro.values.len(), 3);
    assert!(logits_ro.values.iter().all(|v| v.is_finite()));
    assert_eq!(
        snap.state_digest(),
        before,
        "ReadOnly decode must leave snapshot state byte-identical"
    );

    let logits_wb = backend
        .decode_slot(&mut snap, &query, DecodeMode::WriteBack)
        .expect("writeback decode");
    assert_eq!(logits_wb.values, logits_ro.values);
    assert_ne!(
        snap.state_digest(),
        before,
        "WriteBack decode must advance snapshot state digest"
    );
    assert_eq!(snap.token_count, 4);
}

#[test]
fn qwen35_decision_backend_contract() {
    let dir = TempDir::new("qwen35");
    write_qwen35_snapshot(dir.path());

    let cfg = test_config(dir.path().to_path_buf());
    let budget = Budget::new(cfg.budget_bytes);
    let backend =
        LocalDecisionBackend::open(CpuBackend::new(budget.clone()), budget, &cfg).expect("open");

    assert!(backend.identity().name.contains("qwen3.5"));
    let handle = backend.prefill("context").expect("prefill");
    let mut snap = backend.snapshot(&handle).expect("snapshot");
    let before = snap.state_digest();

    let query = SlotQuery {
        slot_name: "yn",
        suffix: "yes",
        rows: 2,
        kind: QueryKind::Letters,
    };
    let logits = backend
        .decode_slot(&mut snap, &query, DecodeMode::ReadOnly)
        .expect("readonly decode");
    assert_eq!(logits.values.len(), 2);
    assert_eq!(snap.state_digest(), before);
}

#[test]
fn cuda_backend_open_fails_closed_without_cpu_fallback() {
    let dir = TempDir::new("no_cuda");
    write_sharded_qwen3_snapshot(dir.path());
    let cfg = test_config(dir.path().to_path_buf());

    // Without `feature = "cuda"` (or without a CUDA GPU), CudaBackend::open MUST fail closed
    // with CudaServeError::Device and never silently fall back to CPU.
    let err = CudaBackend::open(cfg)
        .err()
        .expect("CudaBackend::open must fail closed when CUDA is unavailable");
    assert!(
        matches!(err, CudaServeError::Device(_)),
        "expected CudaServeError::Device, got {err:?}"
    );
    assert!(err.to_string().contains("no CPU fallback"));
}

#[test]
fn refuses_quantized_config_and_packed_tensors() {
    let quant_json = serde_json::json!({
        "model_type": "qwen3",
        "vocab_size": 151936,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 40960,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": false,
        "quantization_config": { "bits": 4 }
    })
    .to_string();
    let err = ModelConfig::from_json(&quant_json).unwrap_err();
    assert!(
        matches!(err, CudaServeError::Config(_)) && err.to_string().contains("quantized"),
        "expected quantized refusal, got {err:?}"
    );

    // Packed .scales tensor in checkpoint must be refused fail-closed.
    let dir = TempDir::new("packed_scales");
    write_qwen35_snapshot(dir.path());
    let scales = filled_bytes(4, 1.0);
    let embed = filled_bytes(25 * 16, 0.1);
    let norm = filled_bytes(16, 1.0);
    write_safetensors(
        &dir.path().join("model.safetensors"),
        &[
            TensorOut {
                name: "model.language_model.embed_tokens.weight",
                dtype: StDtype::F32,
                shape: &[25, 16],
                data: &embed,
            },
            TensorOut {
                name: "model.language_model.norm.weight",
                dtype: StDtype::F32,
                shape: &[16],
                data: &norm,
            },
            TensorOut {
                name: "model.language_model.layers.0.self_attn.q_proj.scales",
                dtype: StDtype::F32,
                shape: &[4],
                data: &scales,
            },
        ],
        &[],
    )
    .expect("write packed safetensors");

    let cfg = test_config(dir.path().to_path_buf());
    let budget = Budget::new(cfg.budget_bytes);
    let err = LocalDecisionBackend::open(CpuBackend::new(budget.clone()), budget, &cfg)
        .err()
        .expect("packed .scales tensor must be refused");
    assert!(
        matches!(err, CudaServeError::Weights(_)) && err.to_string().contains(".scales"),
        "expected packed tensor refusal, got {err:?}"
    );
}

#[test]
fn maps_device_lost_and_capacity_exceeded_with_structured_detail() {
    let lost = map_ojas_error(
        "decode",
        OjasError::DeviceLost {
            backend: BackendId::Cuda,
            detail: "CUDA_ERROR_ECC_UNCORRECTABLE".to_string(),
        },
    );
    assert!(
        matches!(&lost, BackendError::Poisoned { reason } if reason.contains("device lost") && reason.contains("CUDA_ERROR_ECC_UNCORRECTABLE")),
        "unexpected DeviceLost mapping: {lost:?}"
    );

    let detail = CapacityDetail::new(CapacityCause::DeviceMemory)
        .with_op("CudaBackend::linear_forward")
        .with_device(0, "NVIDIA H100 80GB", Some(80 * 1024 * 1024 * 1024))
        .with_detail("cuMemAlloc returned CUDA_ERROR_OUT_OF_MEMORY");
    let cap_err = map_ojas_error(
        "prefill",
        OjasError::CapacityExceeded {
            requested: 4096,
            cap: 2048,
            live: 1024,
            detail: Some(Box::new(detail)),
        },
    );
    match cap_err {
        BackendError::PrefillFailed { detail } => {
            assert!(detail.contains("DeviceMemory"), "missing cause: {detail}");
            assert!(
                detail.contains("CudaBackend::linear_forward"),
                "missing op: {detail}"
            );
            assert!(
                detail.contains("requested=4096"),
                "missing requested: {detail}"
            );
            assert!(detail.contains("cap=2048"), "missing cap: {detail}");
            assert!(detail.contains("live=1024"), "missing live: {detail}");
            assert!(
                detail.contains("NVIDIA H100 80GB"),
                "missing device name: {detail}"
            );
            assert!(
                detail.contains("CUDA_ERROR_OUT_OF_MEMORY"),
                "missing detail: {detail}"
            );
        }
        other => panic!("expected BackendError::PrefillFailed, got {other:?}"),
    }
}

/// Run an uncached full-sequence forward pass through `ojas_model::qwen35::forward_hidden`
/// and project the final token's hidden row through `lm_head` (or tied `embed`) to compute
/// `(letter_logits, last_hidden_row)` for parity testing against cached prefix+suffix decoding.
fn uncached_full_forward(snapshot: &Path, full_text: &str, rows: usize) -> (Vec<f32>, Vec<f32>) {
    let model_cfg = ModelConfig::load(snapshot).expect("load config");
    let tokenizer = CudaTokenizer::load(&snapshot.join("tokenizer.json")).expect("load tokenizer");
    let tokens = tokenizer.encode(full_text).expect("encode full text");
    let answer_ids = tokenizer.answer_ids(rows).expect("answer ids");

    let budget = Budget::new(64 * 1024 * 1024);
    let backend = CpuBackend::new(budget.clone());
    let view = Arc::new(CheckpointView::open(snapshot).expect("open view"));
    let spec = model_cfg.spec();
    let params = place_hf(
        &backend,
        spec,
        &view,
        model_cfg.tower_prefix(),
        DType::F32,
        DType::F32,
    )
    .expect("place_hf");
    let tables = Qwen35Tables::new_on(spec, tokens.len().max(16), &backend).expect("tables");
    let ids = Tensor::from_u32(&tokens, &[1, tokens.len()], &budget).expect("ids");
    let mut eval = Eval::new(backend.clone());
    let hidden_3d = forward_hidden(
        &mut eval,
        spec,
        &params,
        &ids,
        &tables,
        ActivationCheckpoint::Off,
    )
    .expect("forward_hidden");
    let d = spec.hidden;
    let row_bytes = d * hidden_3d.dtype().size();
    let last_row = hidden_3d
        .narrow((tokens.len() - 1) * row_bytes, &[1, d], &[d, 1])
        .expect("narrow last row");
    let head = params.lm_head.as_ref().unwrap_or(&params.embed);
    let logits_2d = eval.linear(&last_row, head).expect("linear head");
    backend.sync().expect("sync");

    let hidden_host = backend.download(&last_row).expect("download hidden");
    let last_hidden = hidden_host.f32_slice().expect("hidden slice").to_vec();
    let logits_host = backend.download(&logits_2d).expect("download logits");
    let logits_slice = logits_host.f32_slice().expect("logits slice");
    let letter_logits = answer_ids
        .iter()
        .map(|&id| logits_slice[id as usize])
        .collect();
    (letter_logits, last_hidden)
}

fn assert_slice_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

#[test]
fn cached_prefix_suffix_matches_uncached_full_forward_qwen3_and_qwen35() {
    for (label, is_qwen35) in [("qwen3", false), ("qwen35", true)] {
        let dir = TempDir::new(&format!("parity_{label}"));
        if is_qwen35 {
            write_qwen35_snapshot(dir.path());
        } else {
            write_sharded_qwen3_snapshot(dir.path());
        }

        let cfg = test_config(dir.path().to_path_buf());
        let budget = Budget::new(cfg.budget_bytes);
        let backend = LocalDecisionBackend::open(CpuBackend::new(budget.clone()), budget, &cfg)
            .expect("open");

        let handle = backend.prefill("context question").expect("prefill");
        let mut snap = backend.snapshot(&handle).expect("snapshot");
        let before = snap.state_digest();

        let query1 = SlotQuery {
            slot_name: "decision",
            suffix: "slot one",
            rows: 3,
            kind: QueryKind::Letters,
        };

        // 1. ReadOnly decode matches uncached full-sequence forward and preserves snapshot bytes.
        let logits_ro = backend
            .decode_slot(&mut snap, &query1, DecodeMode::ReadOnly)
            .expect("readonly decode");
        assert_eq!(
            snap.state_digest(),
            before,
            "{label}: ReadOnly decode must not mutate snapshot"
        );
        let hidden_ro = logits_ro
            .final_hidden_row
            .as_deref()
            .expect("decode_slot must populate final_hidden_row");

        let (uncached_logits_1, uncached_hidden_1) =
            uncached_full_forward(dir.path(), "context question slot one", 3);
        assert_slice_close(
            &logits_ro.values,
            &uncached_logits_1,
            1e-4,
            &format!("{label} cached vs uncached logits (step 1)"),
        );
        assert_slice_close(
            hidden_ro,
            &uncached_hidden_1,
            1e-4,
            &format!("{label} cached vs uncached hidden (step 1)"),
        );

        // 2. WriteBack decode produces identical logits and advances snapshot state.
        let logits_wb = backend
            .decode_slot(&mut snap, &query1, DecodeMode::WriteBack)
            .expect("writeback decode");
        assert_slice_close(
            &logits_wb.values,
            &logits_ro.values,
            1e-6,
            &format!("{label} writeback vs readonly logits"),
        );
        assert_ne!(
            snap.state_digest(),
            before,
            "{label}: WriteBack decode must advance snapshot digest"
        );
        assert_eq!(snap.token_count, 4);

        // 3. A subsequent ReadOnly decode on top of the advanced WriteBack snapshot matches
        //    the uncached full 5-token forward pass.
        let query2 = SlotQuery {
            slot_name: "followup",
            suffix: "two",
            rows: 3,
            kind: QueryKind::Letters,
        };
        let after_wb = snap.state_digest();
        let logits_step2 = backend
            .decode_slot(&mut snap, &query2, DecodeMode::ReadOnly)
            .expect("step 2 readonly decode");
        assert_eq!(
            snap.state_digest(),
            after_wb,
            "{label}: second ReadOnly decode must preserve advanced snapshot"
        );
        let hidden_step2 = logits_step2
            .final_hidden_row
            .as_deref()
            .expect("step 2 must populate final_hidden_row");

        let (uncached_logits_2, uncached_hidden_2) =
            uncached_full_forward(dir.path(), "context question slot one two", 3);
        assert_slice_close(
            &logits_step2.values,
            &uncached_logits_2,
            1e-4,
            &format!("{label} cached vs uncached logits (step 2 after WriteBack)"),
        );
        assert_slice_close(
            hidden_step2,
            &uncached_hidden_2,
            1e-4,
            &format!("{label} cached vs uncached hidden (step 2 after WriteBack)"),
        );
    }
}

#[test]
fn qwen35_layer0_gdn_weight_perturbation_changes_logits_and_hidden() {
    let dir_a = TempDir::new("qwen35_gdn_a");
    let dir_b = TempDir::new("qwen35_gdn_b");
    write_qwen35_snapshot_with_gdn_scale(dir_a.path(), 1.0);
    write_qwen35_snapshot_with_gdn_scale(dir_b.path(), 5.0);

    let run = |dir: &Path| {
        let cfg = test_config(dir.to_path_buf());
        let budget = Budget::new(cfg.budget_bytes);
        let backend = LocalDecisionBackend::open(CpuBackend::new(budget.clone()), budget, &cfg)
            .expect("open");
        let handle = backend.prefill("context question").expect("prefill");
        let mut snap = backend.snapshot(&handle).expect("snapshot");
        let query = SlotQuery {
            slot_name: "decision",
            suffix: "slot one",
            rows: 3,
            kind: QueryKind::Letters,
        };
        backend
            .decode_slot(&mut snap, &query, DecodeMode::ReadOnly)
            .expect("decode")
    };

    let out_a = run(dir_a.path());
    let out_b = run(dir_b.path());
    let max_logit_diff = out_a
        .values
        .iter()
        .zip(&out_b.values)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_logit_diff > 1e-4,
        "perturbing layer-0 GDN weights must change decode_slot logits (max_diff={max_logit_diff})"
    );

    let hidden_a = out_a
        .final_hidden_row
        .as_deref()
        .expect("final_hidden_row must be Some");
    let hidden_b = out_b
        .final_hidden_row
        .as_deref()
        .expect("final_hidden_row must be Some");
    let max_hidden_diff = hidden_a
        .iter()
        .zip(hidden_b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_hidden_diff > 1e-4,
        "perturbing layer-0 GDN weights must change final_hidden_row (max_diff={max_hidden_diff})"
    );
}

#[test]
fn feature_ood_in_distribution_answers_and_ood_abstains() {
    // Build a Qwen3 checkpoint whose `lm_head` strongly favors letter `A` over `B`, `C`, `Z`
    // so calibrated scoring yields a high-margin non-noul answer unless `feature_ood` abstains.
    let dir = TempDir::new("feature_ood");
    write_sharded_qwen3_snapshot(dir.path());

    // Overwrite shard2's lm_head so row 0 ('A') has positive weights and row 16 ('Z') has negative
    // weights, ensuring a clean non-noul margin for the Score slot.
    {
        let view = CheckpointView::open(dir.path()).expect("open view");
        let vocab_size = 25usize;
        let hidden = 16usize;
        let mut lm_head = vec![0.0f32; vocab_size * hidden];
        for h in 0..hidden {
            lm_head[h] = 2.0; // 'A'
            lm_head[hidden + h] = -0.5; // 'B'
            lm_head[2 * hidden + h] = -0.5; // 'C'
            lm_head[16 * hidden + h] = -2.0; // 'Z' (noul)
        }
        let lm_head_bytes = encode_f32_as(StDtype::F32, &lm_head).expect("encode lm_head");
        let shard2_names = [
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.norm.weight",
        ];
        let mut kept: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        for name in shard2_names {
            let (shape, vals) = view
                .shard(name)
                .and_then(|s| s.read_f32_widened(name))
                .expect("read tensor");
            kept.push((
                name.to_string(),
                shape,
                encode_f32_as(StDtype::F32, &vals).expect("encode"),
            ));
        }
        kept.push((
            "lm_head.weight".to_string(),
            vec![vocab_size as u64, hidden as u64],
            lm_head_bytes,
        ));
        let outs: Vec<TensorOut<'_>> = kept
            .iter()
            .map(|(n, s, d)| TensorOut {
                name: n.as_str(),
                dtype: StDtype::F32,
                shape: s.as_slice(),
                data: d.as_slice(),
            })
            .collect();
        write_safetensors(
            &dir.path().join("model-00002-of-00002.safetensors"),
            &outs,
            &[],
        )
        .expect("rewrite shard2");
    }

    let req = DecisionRequest {
        schema_version: SUPPORTED_SCHEMA_VERSIONS[0],
        task: "pr.review".to_string(),
        route: Route::Generic,
        context: Context::from_bytes(b"context question".to_vec()),
        question: "slot one".to_string(),
        slots: vec![SlotSpec::Score {
            name: "severity".to_string(),
            bins: 3,
        }],
        expect: HashExpectation::default(),
    };

    // Probe the actual post-final-norm hidden row produced by the backend on this request's slot.
    let probe_cfg = test_config(dir.path().to_path_buf());
    let probe_budget = Budget::new(probe_cfg.budget_bytes);
    let probe_backend = LocalDecisionBackend::open(
        CpuBackend::new(probe_budget.clone()),
        probe_budget,
        &probe_cfg,
    )
    .expect("open probe");
    let rendered = qd_runtime::render::render(&req, &RenderCaps::default()).expect("render");
    let handle = probe_backend.prefill(&rendered.prefix).expect("prefill");
    let mut snap = probe_backend.snapshot(&handle).expect("snapshot");

    // Verify DecisionBackend::final_hidden_row returns Some(pooled) for registered routes.
    let pooled = probe_backend
        .pooled_features(&snap)
        .expect("pooled_features");
    let reg_hidden = probe_backend
        .final_hidden_row(&snap)
        .expect("final_hidden_row")
        .expect("final_hidden_row must be Some");
    assert_eq!(reg_hidden, pooled);

    let slot_suffix = &rendered.slots[0].suffix;
    let probe_logits = probe_backend
        .decode_slot(
            &mut snap,
            &SlotQuery {
                slot_name: "severity",
                suffix: slot_suffix,
                rows: 4,
                kind: QueryKind::Letters,
            },
            DecodeMode::ReadOnly,
        )
        .expect("probe decode");
    let observed_hidden = probe_logits
        .final_hidden_row
        .expect("decode_slot must return final_hidden_row");
    let dim = observed_hidden.len();

    let cal_entry = CalibrationEntry {
        temperature: 1.0,
        noul_margin: 0.0,
        ..Default::default()
    };

    // 1. In-distribution detector: prototypes match the observed hidden vector -> answers.
    let id_detector = FeatureOodDetector::KnnCosine {
        dim,
        k: 1,
        prototypes: vec![observed_hidden.clone()],
        conformal_threshold: 0.25,
        conformal_alpha: 0.05,
        calibration_n: 100,
    };
    let id_table = CalibrationTable::new("qd-cuda-id-ood")
        .with_letters(SlotKind::Score, 4, cal_entry.clone())
        .with_feature_ood(id_detector);
    id_table.validate().expect("validate id table");

    let mut id_cfg = test_config(dir.path().to_path_buf());
    id_cfg.calibration_hash = id_table.hash();
    let id_budget = Budget::new(id_cfg.budget_bytes);
    let id_backend =
        LocalDecisionBackend::open(CpuBackend::new(id_budget.clone()), id_budget, &id_cfg)
            .expect("open id backend");
    let registry = HeadRegistry::default();
    let caps = RenderCaps::default();
    let id_env = answer(
        &AnswerContext {
            backend: &id_backend,
            calibration: &id_table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .expect("in-distribution request with feature_ood must succeed without DecodeFailed");
    assert!(!id_env.degraded, "slot isolation check must have run");
    let id_slot = &id_env.slots["severity"];
    assert!(!id_slot.noul, "in-distribution prompt must not abstain");
    assert_eq!(id_slot.value, Some(SlotValue::Score(1)));

    // 2. OOD detector: prototype is negated (cosine distance = 2.0 > 0.25) -> abstains cleanly.
    let negated: Vec<f32> = observed_hidden.iter().map(|&v| -v).collect();
    let ood_detector = FeatureOodDetector::KnnCosine {
        dim,
        k: 1,
        prototypes: vec![negated],
        conformal_threshold: 0.25,
        conformal_alpha: 0.05,
        calibration_n: 100,
    };
    let ood_table = CalibrationTable::new("qd-cuda-ood-abstain")
        .with_letters(SlotKind::Score, 4, cal_entry)
        .with_feature_ood(ood_detector);
    ood_table.validate().expect("validate ood table");

    let mut ood_cfg = test_config(dir.path().to_path_buf());
    ood_cfg.calibration_hash = ood_table.hash();
    let ood_budget = Budget::new(ood_cfg.budget_bytes);
    let ood_backend =
        LocalDecisionBackend::open(CpuBackend::new(ood_budget.clone()), ood_budget, &ood_cfg)
            .expect("open ood backend");
    let ood_env = answer(
        &AnswerContext {
            backend: &ood_backend,
            calibration: &ood_table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &req,
    )
    .expect("OOD request with feature_ood must abstain cleanly without DecodeFailed");
    assert!(!ood_env.degraded, "slot isolation check must have run");
    let ood_slot = &ood_env.slots["severity"];
    assert!(ood_slot.noul, "OOD prompt must abstain");
    assert!(ood_slot.value.is_none());
}

#[test]
fn cache_snapshot_budget_and_lru_eviction() {
    let dir = TempDir::new("lru_budget");
    write_qwen35_snapshot(dir.path());

    let mut cfg = test_config(dir.path().to_path_buf());
    cfg.max_entries = 2;
    let budget = Budget::new(cfg.budget_bytes);
    let backend = LocalDecisionBackend::open(CpuBackend::new(budget.clone()), budget.clone(), &cfg)
        .expect("open");

    let baseline_live = budget.live_bytes().expect("live_bytes");
    let h1 = backend.prefill("context").expect("prefill 1");
    let after_one = budget.live_bytes().expect("live_bytes");
    assert!(
        after_one > baseline_live,
        "prefill snapshot must be charged to Budget (baseline={baseline_live}, after_one={after_one})"
    );

    let _h2 = backend.prefill("question").expect("prefill 2");
    let after_two = budget.live_bytes().expect("live_bytes");
    assert!(
        after_two > after_one,
        "second distinct prefill snapshot must increase live Budget (after_one={after_one}, after_two={after_two})"
    );

    // Third distinct prefill evicts the oldest entry (h1) under max_entries = 2.
    let _h3 = backend.prefill("slot").expect("prefill 3");
    let after_three = budget.live_bytes().expect("live_bytes");
    assert!(
        after_three <= after_two,
        "LRU eviction must release evicted snapshot budget (after_two={after_two}, after_three={after_three})"
    );

    let err = backend
        .snapshot(&h1)
        .expect_err("evicted prefill handle must fail closed");
    assert!(
        matches!(&err, BackendError::DecodeFailed { detail } if detail.contains("evicted")),
        "expected evicted DecodeFailed, got {err:?}"
    );
}

#[test]
fn score_token_ids_matches_uncached_forward_and_refuses_bad_ids() {
    for (label, is_qwen35) in [("qwen3", false), ("qwen35", true)] {
        let dir = TempDir::new(&format!("score_ids_{label}"));
        if is_qwen35 {
            write_qwen35_snapshot(dir.path());
        } else {
            write_sharded_qwen3_snapshot(dir.path());
        }
        let cfg = test_config(dir.path().to_path_buf());
        let budget = Budget::new(cfg.budget_bytes);
        let mut engine =
            CudaDecisionEngine::open(CpuBackend::new(budget.clone()), budget, &cfg).expect("open");

        let text = "context question slot one";
        let tokens = engine.tokenizer().encode(text).expect("encode");
        let answers = engine.tokenizer().answer_ids(3).expect("answer ids");
        let first = engine.score_token_ids(&tokens, &answers).expect("score");
        let (expected, _) = uncached_full_forward(dir.path(), text, 3);
        assert_slice_close(&first, &expected, 1e-4, &format!("{label} raw-id logits"));

        // Neither an earlier score nor a cached prefill leaks into the next score.
        engine.prefill("two yes no").expect("prefill");
        let again = engine.score_token_ids(&tokens, &answers).expect("rescore");
        assert_eq!(
            again, first,
            "{label}: each score starts from an empty cache"
        );

        let vocab = u32::try_from(ModelConfig::load(dir.path()).unwrap().vocab_size()).unwrap();
        let too_long = vec![0u32; cfg.max_tokens + 1];
        for (ids, letters, needle) in [
            (&[][..], &answers[..], "non-empty"),
            (&tokens[..], &[][..], "non-empty"),
            (&tokens[..], &[vocab][..], "answer token id"),
            (&[vocab][..], &answers[..], "prompt token id"),
            (&too_long[..], &answers[..], "max_tokens"),
        ] {
            let err = engine.score_token_ids(ids, letters).unwrap_err();
            assert!(
                matches!(&err, BackendError::DecodeFailed { detail } if detail.contains(needle)),
                "{label}: expected {needle:?}, got {err:?}"
            );
        }
    }
}
