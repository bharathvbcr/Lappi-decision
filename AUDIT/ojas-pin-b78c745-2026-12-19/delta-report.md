# Delta report: ojas pin 4c361c1 -> b78c745 (2026-12-19)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`b78c74534d89e39b309b1757ea38a50b7e2dbe1e` [V `git rev-parse`], on `ojas` `main`
(`Merge pull request #330 from bharathvbcr/train/1218-o2a`) [V `git log -1`].

## 2. The delta

Three first-parent merges on ojas main since `4c361c1e` [V `git log --first-parent`]:

* `e6d6a9b4` (#328 = ojas #319 #312 #308): `ojas-core` exports `CORE_EXACT_OPS` and `tanh_f64`;
  `ojas-metal` gains `MetalNumericsMetadata` / `METAL_EXACT_OPS`; Metal `dequant_affine_bf16`
  (group_size != 64) and `dequant_fp8_bf16` now refuse with `Unsupported` instead of a host
  download; the oneDNN bridge refuses `KlDivLoss` under `Numerics::Exact`.
* `acd1a28b` (#329 = ojas #293 #324 #327 #284): `Backend` gains swiglu / softplus /
  sequence_log_probs forward+backward (defaults refuse); `ojas_core::rope`; `ojas-nn`
  `DenseArchitecture::Qwen3` and `DenseCausalLmConfig::qk_norm`; `ojas-model` qwen35
  `QwenDecoderSpec`, `parse_hf_qwen_config`, `qwen3_8b_spec`; `spec_from_hf_config` and
  `ojas-qwen35` `Qwen35TextConfig::from_json` accept Qwen 3 dense.
* `b78c7453` (#330 = ojas #306 #307 #314 #309 #317): `ojas-calibrate` metrics under `Budget`,
  `ojas-train::metrics` delegates to it (`ojas-train` now depends on `ojas-calibrate` and
  `ojas-autograd`, the only `Cargo.lock` change here); checkpoint v3 `shard_digest` (resume
  verifies the digest and fails closed on a mismatch).

**Lappi-decision updates.** None of the three changes a type Lappi constructs [V: Linux
`cargo check --workspace --all-targets` and the macOS cross `cargo clippy --workspace
--all-targets --target aarch64-apple-darwin -- -D warnings` both clean against `b78c7453`].
`Cargo.lock` gains `ojas-autograd` and `ojas-calibrate` under `ojas-train` (in-house path crates;
no third-party crate).

## 3. How it was checked

On a Linux VM against a clean sibling `ojas` checkout at `b78c7453` [V]: `cargo fmt`, `cargo clippy
-D warnings` (workspace minus qd-metal / qd-heads / qd-export, which need macOS, plus qd-heads and
qd-export `--lib --bins`), `cargo test --workspace` and the Python `uv sync` + ruff + pytest
gate; results are in the landing PR. The macOS check is a type-check only: nothing was linked
or run on macOS, and no Metal or CUDA test ran (no GPU) [V].
