# Delta report: ojas pin b78c745 -> a3a78e7 (2026-12-19)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`a3a78e724bbe7e54a3456549b735c52feeded303` [V `git rev-parse origin/main`], on `ojas` `main`
(`Merge pull request #334 from bharathvbcr/train/1219-o2h3`) [V `git log -1`]. It is the rev
ojas-cuda's `OJAS_PIN` is set to in the same campaign, so the two pins agree [I: agreed with
the ojas-cuda lane; checked at landing].

## 2. The delta

Four first-parent merges on ojas main since `b78c7453` [V `git log --first-parent`]:

* `d1ea24ae` (#331): `ojas-io` `safetensors.rs` documents that a same-length rewrite inside one
  filesystem timestamp tick keeps the mtime on Linux, and its test stamps the rewrite a second
  later. Docs and test only.
* `ca04e378` (#332): a gusset FFI test (`ffi/gusset/tests/rust/rust_runtime.rs`) holds on 64 KiB
  page kernels. Not a crate Lappi builds.
* `40663668` (#333 = ojas #226 #229): `BackendCapabilities.supported_dtypes`, strided shapes,
  `CustomFunction`, `KvPageDType` / `QuantScheme`, `paged_kv` and `linear_quant_forward` on the
  `Backend` trait (defaults refuse).
* `a3a78e72` (#334 = ojas #320 #322 #81): `ojas-core::step` gains `BatchStepProvider` and
  `SequenceProviderAdapter` (re-exported by `ojas_train::lappi::step`); `ojas-train` gains
  `TapeModelAdapter` and `optim`; `ojas-model` `image_mlp` drops `ImageMlpProvider`,
  `ImageSampler`, `ImageItem`, `ImageBatch` and `ClassificationObjective` for `ImageMlpModel` +
  `TapeModelAdapter`; `ojas-nn` `DenseLmStepProvider`, `DenseCausalLm` LoRA, HF `rope_scaling`
  and a fused `SwiGluMlp`; a DPO zero-per-pair-sync hook.

**Lappi-decision updates.** None. Lappi uses none of the removed `image_mlp` names [V: `rg`
over `crates python tools` finds no `ImageMlp`, `ImageSampler`, `ImageBatch`,
`ClassificationObjective` or `image_mlp`], and no type Lappi constructs changed [V: Linux
`cargo check --workspace --all-targets` (minus qd-metal / qd-heads / qd-export) and the macOS
cross `cargo clippy --workspace --all-targets --target aarch64-apple-darwin -- -D warnings` are
both clean against `a3a78e72`]. `Cargo.lock` is unchanged [V `git diff --stat Cargo.lock`].

## 3. How it was checked

On a Linux VM against a clean sibling `ojas` checkout at `a3a78e72` [V]: `cargo fmt`, `cargo clippy
-D warnings`, `cargo test --workspace` and the Python `uv sync` + ruff + pytest gate; results are
in the landing PR. The macOS check is a type-check only: nothing was linked or run on macOS, and
no Metal or CUDA test ran (no GPU) [V].
