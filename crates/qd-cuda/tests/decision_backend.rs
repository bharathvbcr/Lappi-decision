use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ojas_core::{BackendId, Budget, CapacityCause, CapacityDetail, OjasError};
use ojas_cpu::CpuBackend;
use ojas_io::{StDtype, TensorOut, encode_f32_as, write_safetensors};
use qd_cuda::{
    CudaBackend, CudaConfig, CudaServeError, LocalDecisionBackend, ModelConfig, map_ojas_error,
};
use qd_runtime::BackendError;
use qd_runtime::backend::{DecisionBackend, DecodeMode, QueryKind, SlotQuery};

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

fn write_qwen35_snapshot(dir: &Path) {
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
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25
            }
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .expect("write config.json");

    let embed = filled_bytes(vocab_size * hidden, 0.12);
    let norm = filled_bytes(hidden, 1.0);
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            TensorOut {
                name: "model.language_model.embed_tokens.weight",
                dtype: StDtype::F32,
                shape: &[vocab_size as u64, hidden as u64],
                data: &embed,
            },
            TensorOut {
                name: "model.language_model.norm.weight",
                dtype: StDtype::F32,
                shape: &[hidden as u64],
                data: &norm,
            },
        ],
        &[],
    )
    .expect("write model.safetensors");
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

#[test]
fn local_decision_backend_propagates_final_hidden_row_for_generic_and_registered_feature_ood() {
    use qd_runtime::answer::{AnswerContext, answer};
    use qd_runtime::calibration::{
        CalibrationEntry, CalibrationTable, FeatureOodDetector, PrecisionMatrix,
    };
    use qd_runtime::context::Context;
    use qd_runtime::registry::{HeadMatrix, HeadRegistry, RegisteredHead};
    use qd_runtime::render::RenderCaps;
    use qd_runtime::schema::{
        DecisionRequest, HashExpectation, Route, SlotKind, SlotSpec, SlotValue,
    };

    let dir = TempDir::new("qwen3_feature_ood");
    write_sharded_qwen3_snapshot(dir.path());

    let cfg = test_config(dir.path().to_path_buf());
    let budget = Budget::new(cfg.budget_bytes);
    let backend =
        LocalDecisionBackend::open(CpuBackend::new(budget.clone()), budget, &cfg).expect("open");

    // 1. Direct backend contract: decode_slot returns Some(hidden) for ReadOnly and WriteBack,
    //    and final_hidden_row returns Some(pooled).
    let handle = backend.prefill("context question").expect("prefill");
    let mut snap = backend.snapshot(&handle).expect("snapshot");
    let pooled = backend.pooled_features(&snap).expect("pooled_features");
    assert_eq!(pooled.len(), 16);
    assert!(pooled.iter().all(|v| v.is_finite()));
    let reg_hidden = backend
        .final_hidden_row(&snap)
        .expect("final_hidden_row")
        .expect("LocalDecisionBackend must return Some(hidden)");
    assert_eq!(reg_hidden, pooled);

    let query = SlotQuery {
        slot_name: "verdict",
        suffix: "slot one",
        rows: 3,
        kind: QueryKind::Letters,
    };
    let logits_ro = backend
        .decode_slot(&mut snap, &query, DecodeMode::ReadOnly)
        .expect("readonly decode");
    let hidden_ro = logits_ro
        .final_hidden_row
        .clone()
        .expect("ReadOnly decode_slot must return Some(final_hidden_row)");
    assert_eq!(hidden_ro.len(), 16);
    assert!(hidden_ro.iter().all(|v| v.is_finite()));

    let logits_wb = backend
        .decode_slot(&mut snap, &query, DecodeMode::WriteBack)
        .expect("writeback decode");
    let hidden_wb = logits_wb
        .final_hidden_row
        .clone()
        .expect("WriteBack decode_slot must return Some(final_hidden_row)");
    assert_eq!(hidden_wb, hidden_ro);
    assert_eq!(
        backend.final_hidden_row(&snap).expect("updated hidden"),
        Some(hidden_wb)
    );

    // 2. End-to-end Route::Generic with feature_ood enabled: zero DecodeFailed errors,
    //    and OOD detector abstains when mean is far from the hidden vector.
    let generic_req = DecisionRequest {
        schema_version: 1,
        task: "test.generic".to_string(),
        route: Route::Generic,
        context: Context::from_bytes(b"context question".to_vec()),
        question: "question".to_string(),
        slots: vec![SlotSpec::Choice {
            name: "verdict".to_string(),
            options: vec!["yes".to_string(), "no".to_string()],
        }],
        expect: HashExpectation::default(),
    };
    let caps = RenderCaps::default();
    let registry = HeadRegistry::new();

    let id_detector = FeatureOodDetector::RelativeMahalanobis {
        dim: 16,
        mean: vec![0.0; 16],
        precision: PrecisionMatrix::Diagonal {
            diag: vec![1.0; 16],
        },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 1e6,
        conformal_alpha: 0.05,
        calibration_n: 100,
    };
    let id_table = CalibrationTable::new("cuda-generic-id")
        .with_letters(SlotKind::Choice, 3, CalibrationEntry::new(1.0, 0.0, 0.0))
        .with_feature_ood(id_detector);
    let generic_id_env = answer(
        &AnswerContext {
            backend: &backend,
            calibration: &id_table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &generic_req,
    )
    .expect("Route::Generic with feature_ood must not fail with DecodeFailed");
    assert!(generic_id_env.slots.contains_key("verdict"));

    let ood_detector = FeatureOodDetector::RelativeMahalanobis {
        dim: 16,
        mean: vec![100.0; 16],
        precision: PrecisionMatrix::Diagonal {
            diag: vec![1.0; 16],
        },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 1.0,
        conformal_alpha: 0.05,
        calibration_n: 100,
    };
    let ood_table = CalibrationTable::new("cuda-generic-ood")
        .with_letters(SlotKind::Choice, 3, CalibrationEntry::new(1.0, 0.0, 0.0))
        .with_feature_ood(ood_detector.clone());
    let generic_ood_env = answer(
        &AnswerContext {
            backend: &backend,
            calibration: &ood_table,
            registry: &registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &generic_req,
    )
    .expect("Route::Generic OOD must abstain cleanly rather than DecodeFailed");
    assert!(
        generic_ood_env.slots["verdict"].noul,
        "OOD generic query must abstain"
    );

    // 3. End-to-end Route::Registered with feature_ood enabled: ID answers "yes", OOD abstains.
    let reg_req = DecisionRequest {
        schema_version: 1,
        task: "test.registered".to_string(),
        route: Route::Registered,
        context: Context::from_bytes(b"context question".to_vec()),
        question: "question".to_string(),
        slots: vec![SlotSpec::Choice {
            name: "verdict".to_string(),
            options: vec!["yes".to_string(), "no".to_string()],
        }],
        expect: HashExpectation::default(),
    };
    let rendered = qd_runtime::render::render(&reg_req, &caps).expect("render");
    let reg_handle = backend.prefill(&rendered.prefix).expect("reg prefill");
    let reg_snap = backend.snapshot(&reg_handle).expect("reg snapshot");
    let reg_vec = backend
        .final_hidden_row(&reg_snap)
        .expect("reg final_hidden_row")
        .expect("Some(reg_vec)");
    let norm_sq: f32 = reg_vec.iter().map(|v| v * v).sum();
    assert!(norm_sq > 0.0);
    let pos_row: Vec<f32> = reg_vec.iter().map(|v| v * (10.0 / norm_sq)).collect();
    let neg_row: Vec<f32> = reg_vec.iter().map(|v| -v * (10.0 / norm_sq)).collect();

    let mut head_slots = BTreeMap::new();
    head_slots.insert(
        "verdict".to_string(),
        HeadMatrix {
            rows: vec![pos_row, neg_row.clone(), neg_row],
        },
    );
    let head = RegisteredHead {
        task: "test.registered".to_string(),
        head_hash: "headdeadbeef".to_string(),
        backbone_hash: backend.identity().weight_hash.clone(),
        feature_dim: 16,
        slots: head_slots,
    };
    let mut reg_registry = HeadRegistry::new();
    reg_registry.insert(head);

    let reg_id_detector = FeatureOodDetector::RelativeMahalanobis {
        dim: 16,
        mean: reg_vec.iter().map(|&v| f64::from(v)).collect(),
        precision: PrecisionMatrix::Diagonal {
            diag: vec![1.0; 16],
        },
        background_mean: None,
        background_precision: None,
        conformal_threshold: 1.0,
        conformal_alpha: 0.05,
        calibration_n: 100,
    };
    let reg_id_table = CalibrationTable::new("cuda-reg-id")
        .with_letters(SlotKind::Choice, 3, CalibrationEntry::new(1.0, 0.1, 0.05))
        .with_feature_ood(reg_id_detector);
    let reg_id_env = answer(
        &AnswerContext {
            backend: &backend,
            calibration: &reg_id_table,
            registry: &reg_registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &reg_req,
    )
    .expect("Route::Registered ID query must succeed");
    assert!(
        !reg_id_env.slots["verdict"].noul,
        "in-distribution registered query must answer: {:?}",
        reg_id_env.slots["verdict"]
    );
    assert_eq!(
        reg_id_env.slots["verdict"].value,
        Some(SlotValue::Choice("yes".to_string()))
    );

    let reg_ood_table = CalibrationTable::new("cuda-reg-ood")
        .with_letters(SlotKind::Choice, 3, CalibrationEntry::new(1.0, 0.1, 0.05))
        .with_feature_ood(ood_detector);
    let reg_ood_env = answer(
        &AnswerContext {
            backend: &backend,
            calibration: &reg_ood_table,
            registry: &reg_registry,
            caps: &caps,
            deadline: None,
            degraded: false,
            window: None,
        },
        &reg_req,
    )
    .expect("Route::Registered OOD query must abstain cleanly");
    assert!(
        reg_ood_env.slots["verdict"].noul,
        "OOD registered query must abstain"
    );
}
