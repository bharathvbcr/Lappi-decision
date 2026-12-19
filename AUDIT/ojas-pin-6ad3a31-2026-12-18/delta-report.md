# Delta report: ojas pin 4c361c1 -> 6ad3a31 (2026-12-18)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

ojas `6ad3a31cb30a73d64f2113981992a8cfb244b745`, `ojas-nn: support Qwen 3 dense configs and per-head QK-Norm before RoPE` (merged into `bharathvbcr/ojas` `main` via PR #324) [V `git rev-parse HEAD` in sibling `ojas`].

## 2. The delta that reaches Lappi

* **`ojas-nn` Qwen 3 dense support.** Adds `DenseArchitecture::Qwen3`, `DenseCausalLmConfig::qk_norm`, `DenseCausalLmConfig::qwen3(...)`, optional per-head `q_norm` / `k_norm` applied before RoPE in `GroupedQueryAttention`, and Hugging Face `config.json` parsing for `model_type = "qwen3"` with untied embeddings (`tie_word_embeddings = false`) and fail-closed quantization refusal [V `ojas-nn` tests].
* **In-tree `tessl` preserved.** `qd-metal` and `qd-export` (`[dev-dependencies]` only) continue to reference `../../../ojas/extensions/tessl`, with zero `links = "tessl"` collision on `aarch64-apple-darwin` [V `cargo metadata`].
* **`qd-cuda` serving backend.** `crates/qd-cuda` uses `ojas-nn::DenseCausalLm` alongside `ojas-core`, `ojas-io`, and `ojas-cuda` to serve both Qwen3.5-2B-Base and multi-shard untied Qwen 3 dense checkpoints under `qd_runtime::DecisionBackend` [V `cargo test -p qd-cuda`].

## 3. How it was checked (Linux x86_64)

Against a clean `ojas` checkout at `6ad3a31cb30a73d64f2113981992a8cfb244b745`:

* `cargo test -p qd-cuda`: 5 passed, 0 failed [V].
* `cargo clippy -p qd-cuda --all-targets -- -D warnings`: exit 0 [V].
* `cargo check --workspace --exclude qd-metal`: exit 0 [V].
* `cargo metadata --format-version=1 --filter-platform aarch64-apple-darwin`: exit 0 [V].
* `qd-gate-run --profile ci --ledger ledger/runs.jsonl`: all 6 gates (`lint`, `fmt`, `clippy`, `cargo-test`, `pytest`, `ledger-verify`) PASS [V].
