//! Integration and parity tests for `qd-cuda` (`DecisionBackend` on dense Qwen 3).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_core::{Budget, Tensor};
use ojas_cpu::CpuBackend;
use ojas_io::{Dtype as StDtype, TensorOut, write_safetensors};
use ojas_nn::{DenseCausalLm, Eval};
use qd_cuda::{CudaBackendOptions, CudaDecisionBackend, CudaError, LocalDecisionBackend};
use qd_runtime::backend::{DecisionBackend, DecodeMode, QueryKind, SlotQuery, validate_logits};
use qd_runtime::render::{NOUL_LETTER, OPTION_LETTERS};
use serde_json::json;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qd-cuda-test-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();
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

fn write_wordlevel_tokenizer(dir: &Path) -> usize {
    let mut vocab = BTreeMap::new();
    let mut id = 0u32;
    let mut add = |tok: &str| {
        vocab.insert(tok.to_owned(), id);
        id += 1;
    };
    add("<unk>");
    for ch in OPTION_LETTERS {
        add(&ch.to_string());
    }
    add(&NOUL_LETTER.to_string());
    for w in ["hello", "world", "slot", "verdict", "yes", "no", "ctx"] {
        add(w);
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).unwrap();
    id as usize
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn fill(n: usize, seed: f32) -> Vec<u8> {
    let v: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.017 + seed).sin()) * 0.05)
        .collect();
    f32_bytes(&v)
}

fn ones(n: usize) -> Vec<u8> {
    f32_bytes(&vec![1.0f32; n])
}

/// Build a tiny dense Qwen3 checkpoint (single-file or 2-shard).
fn write_tiny_qwen3_snapshot(dir: &Path, sharded: bool) {
    let vocab = write_wordlevel_tokenizer(dir);
    let hidden = 16usize;
    let inter = 32usize;
    let n_heads = 2usize;
    let kv_heads = 1usize;
    let head_dim = 8usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let cfg = json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": n_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "hidden_act": "silu",
        "attention_bias": false,
        "attention_dropout": 0.0,
        "tie_word_embeddings": false
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

    let tensors: Vec<(String, Vec<u64>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![vocab as u64, hidden as u64],
            fill(vocab * hidden, 0.1),
        ),
        (
            "lm_head.weight".into(),
            vec![vocab as u64, hidden as u64],
            fill(vocab * hidden, 0.2),
        ),
        (
            "model.norm.weight".into(),
            vec![hidden as u64],
            ones(hidden),
        ),
        (
            "model.layers.0.input_layernorm.weight".into(),
            vec![hidden as u64],
            ones(hidden),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            vec![hidden as u64],
            ones(hidden),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            vec![q_dim as u64, hidden as u64],
            fill(q_dim * hidden, 0.3),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            vec![kv_dim as u64, hidden as u64],
            fill(kv_dim * hidden, 0.4),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            vec![kv_dim as u64, hidden as u64],
            fill(kv_dim * hidden, 0.5),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            vec![hidden as u64, q_dim as u64],
            fill(hidden * q_dim, 0.6),
        ),
        (
            "model.layers.0.self_attn.q_norm.weight".into(),
            vec![head_dim as u64],
            ones(head_dim),
        ),
        (
            "model.layers.0.self_attn.k_norm.weight".into(),
            vec![head_dim as u64],
            ones(head_dim),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".into(),
            vec![inter as u64, hidden as u64],
            fill(inter * hidden, 0.7),
        ),
        (
            "model.layers.0.mlp.up_proj.weight".into(),
            vec![inter as u64, hidden as u64],
            fill(inter * hidden, 0.8),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".into(),
            vec![hidden as u64, inter as u64],
            fill(hidden * inter, 0.9),
        ),
    ];

    fn to_out(slice: &[(String, Vec<u64>, Vec<u8>)]) -> Vec<TensorOut<'_>> {
        slice
            .iter()
            .map(|(name, shape, data)| TensorOut {
                name: name.as_str(),
                dtype: StDtype::F32,
                shape: shape.as_slice(),
                data: data.as_slice(),
            })
            .collect()
    }

    if !sharded {
        write_safetensors(&dir.join("model.safetensors"), &to_out(&tensors), &[]).unwrap();
    } else {
        let mid = tensors.len() / 2;
        let shard1 = "model-00001-of-00002.safetensors";
        let shard2 = "model-00002-of-00002.safetensors";
        write_safetensors(&dir.join(shard1), &to_out(&tensors[..mid]), &[]).unwrap();
        write_safetensors(&dir.join(shard2), &to_out(&tensors[mid..]), &[]).unwrap();
        let mut weight_map = serde_json::Map::new();
        for (name, _, _) in &tensors[..mid] {
            weight_map.insert(name.clone(), json!(shard1));
        }
        for (name, _, _) in &tensors[mid..] {
            weight_map.insert(name.clone(), json!(shard2));
        }
        let index = json!({ "metadata": {}, "weight_map": weight_map });
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    }
}

#[test]
fn dense_qwen3_single_and_sharded_decision_backend_with_forward_parity() {
    for sharded in [false, true] {
        let dir = TempDir::new(if sharded { "sharded" } else { "single" });
        write_tiny_qwen3_snapshot(dir.path(), sharded);

        let budget = Budget::new(128 << 20);
        let cpu = CpuBackend::new(budget.clone());
        let backend = LocalDecisionBackend::open_with_backend(
            cpu.clone(),
            budget.clone(),
            dir.path(),
            CudaBackendOptions::default(),
            "qd-cuda-test",
        )
        .expect("dense Qwen3 snapshot must open");

        assert!(backend.identity().is_model);
        assert!(backend.identity().state_host_visible);
        assert!(backend.config().is_qwen3_dense());

        let prefill = backend.prefill("hello world ctx").expect("prefill");
        let mut snap = backend.snapshot(&prefill).expect("snapshot");
        let digest_before = snap.state_digest();

        let query = SlotQuery {
            slot_name: "verdict",
            suffix: "slot verdict",
            rows: 3,
            kind: QueryKind::Letters,
        };
        let logits = backend
            .decode_slot(&mut snap, &query, DecodeMode::ReadOnly)
            .expect("readonly decode");
        validate_logits(&logits, &query).expect("logits valid");
        assert_eq!(
            snap.state_digest(),
            digest_before,
            "ReadOnly decode must preserve snapshot state digest"
        );
        assert_eq!(logits.final_hidden_row.as_ref().unwrap().len(), 16);

        // Parity check against direct ojas_nn::DenseCausalLm forward pass.
        let (direct_lm, _store) =
            DenseCausalLm::from_hf_dir(dir.path(), &cpu, &budget).expect("direct load");
        let mut ids = backend.tokenizer().encode("hello world ctx").unwrap();
        ids.extend(backend.tokenizer().encode("slot verdict").unwrap());
        let input_ids = Tensor::from_u32(&ids, &[1, ids.len()], &budget).unwrap();
        let mut eval = Eval::new(cpu);
        let direct_logits = direct_lm
            .forward_logits(&mut eval, &input_ids)
            .expect("direct forward");
        let direct_slice = direct_logits.f32_slice().unwrap();
        let vocab = backend.config().vocab;
        let last_row = &direct_slice[(ids.len() - 1) * vocab..ids.len() * vocab];
        let answer_ids = backend.tokenizer().answer_ids(3).unwrap();
        for (i, &aid) in answer_ids.iter().enumerate() {
            let diff = (logits.values[i] - last_row[aid as usize]).abs();
            assert!(
                diff < 1e-5,
                "logit[{i}] parity mismatch: backend={} vs direct={}",
                logits.values[i],
                last_row[aid as usize]
            );
        }

        // Pooled features match hidden width.
        let features = backend.pooled_features(&snap).expect("pooled_features");
        assert_eq!(features.len(), 16);

        // WriteBack must move the state digest (falsifiability check).
        let _ = backend
            .decode_slot(&mut snap, &query, DecodeMode::WriteBack)
            .expect("writeback decode");
        assert_ne!(
            snap.state_digest(),
            digest_before,
            "WriteBack decode must advance snapshot state digest"
        );

        // Pointer head queries fail closed.
        let ptr_query = SlotQuery {
            slot_name: "span",
            suffix: "slot verdict",
            rows: 2,
            kind: QueryKind::PointerStart,
        };
        assert!(
            backend
                .decode_slot(&mut snap, &ptr_query, DecodeMode::ReadOnly)
                .is_err()
        );
    }
}

#[test]
fn refuses_quantization_config_and_packed_scales_and_missing_cuda_device() {
    // 1. quantization_config refused fail-closed.
    let q_dir = TempDir::new("quant-cfg");
    write_tiny_qwen3_snapshot(q_dir.path(), false);
    let mut cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(q_dir.path().join("config.json")).unwrap())
            .unwrap();
    cfg["quantization_config"] = json!({"bits": 4});
    std::fs::write(q_dir.path().join("config.json"), cfg.to_string()).unwrap();
    let err = CudaDecisionBackend::open(q_dir.path(), CudaBackendOptions::default())
        .err()
        .expect("quantization_config must be refused");
    assert!(matches!(err, CudaError::Config(_)), "got {err:?}");

    // 2. Packed .scales tensor refused fail-closed.
    let s_dir = TempDir::new("packed-scales");
    write_tiny_qwen3_snapshot(s_dir.path(), false);
    let scale_bytes = ones(4);
    let outs = [TensorOut {
        name: "model.layers.0.self_attn.q_proj.scales",
        dtype: StDtype::F32,
        shape: &[4],
        data: &scale_bytes,
    }];
    write_safetensors(&s_dir.path().join("model.safetensors"), &outs, &[]).unwrap();
    let err = CudaDecisionBackend::open(s_dir.path(), CudaBackendOptions::default())
        .err()
        .expect("packed .scales tensor must be refused");
    assert!(matches!(err, CudaError::Weights(_)), "got {err:?}");

    // 3. Valid dense Qwen3 snapshot on a host without NVIDIA CUDA returns NoDevice (no CPU fallback).
    let ok_dir = TempDir::new("no-cuda");
    write_tiny_qwen3_snapshot(ok_dir.path(), false);
    if !Path::new("/dev/nvidiactl").exists() {
        let err = CudaDecisionBackend::open(ok_dir.path(), CudaBackendOptions::default())
            .err()
            .expect("must fail closed with NoDevice on non-CUDA host");
        assert!(
            matches!(err, CudaError::NoDevice(_)),
            "expected NoDevice, got {err:?}"
        );
    }
}

#[test]
fn enforces_max_tokens_and_max_snapshots_capacity_bounds() {
    let dir = TempDir::new("capacity");
    write_tiny_qwen3_snapshot(dir.path(), false);
    let budget = Budget::new(128 << 20);
    let cpu = CpuBackend::new(budget.clone());
    let opts = CudaBackendOptions {
        max_tokens: 2,
        max_snapshots: 1,
        ..CudaBackendOptions::default()
    };
    let backend =
        LocalDecisionBackend::open_with_backend(cpu, budget, dir.path(), opts, "qd-cuda-cap")
            .unwrap();

    // 3 tokens exceeds max_tokens=2.
    assert!(backend.prefill("hello world ctx").is_err());

    // 1st prefill fits (2 tokens), filling max_snapshots=1; 2nd prefill is refused.
    let _h1 = backend.prefill("hello world").expect("first prefill fits");
    assert!(
        backend.prefill("hello world").is_err(),
        "second prefill must fail with CapacityExceeded"
    );
}
