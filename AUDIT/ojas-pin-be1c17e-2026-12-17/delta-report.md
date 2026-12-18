# Delta report: ojas pin 83c1b00 -> be1c17e (2026-12-17)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`be1c17e0829f5705b89bc0dfa267879ea5433e09` [V `git rev-parse`].

* On `ojas` `main` (`Merge PR #258: kernelgen: port f64 exact pow, tanh, erf, and gelu_tanh_bwd helpers to CUDA and Rust mirrors`) [V `git log -n 1`].
* Replaces the unreachable pin `83c1b003a19121703cdadda41a2ae6b6d6b6d400`, which was committed on an unpushed local branch (`lappi/train-lora-table-1109`) and is absent from `ojas` git history.

## 2. The delta

Between the prior local pin and `ojas` `main` `be1c17e0`, two public structs in `ojas-model::qwen35` gained required fields:

* `ojas-model/src/qwen35/adapters.rs`: `BaseIdentity` gained `pub shards: Vec<ShardDigest>` and the `BaseIdentity::single(file_name, sha256, quantizer)` constructor [V].
* `ojas-model/src/qwen35/step_provider.rs`: `OpenConfig` gained `pub base_file: Option<Arc<HashedFile>>` [V].

**Lappi-decision updates.** `crates/qd-train-metal/src/provider.rs` is updated in the same commit:

* `base_identity()` now constructs `BaseIdentity` via `BaseIdentity::single(file_name, sha256, None)`.
* `open_config()` now sets `base_file: None` on `OpenConfig`.

## 3. How it was checked

Against a clean sibling `ojas` checkout at `be1c17e0829f5705b89bc0dfa267879ea5433e09` [V]:

* `make pin`: exit 0 (`pin PASS: ojas is at the locked commit be1c17e0829f5705b89bc0dfa267879ea5433e09, tracked files clean`).
* `rustfmt --edition 2024 --check crates/qd-train-metal/src/provider.rs`: exit 0.
* `cargo clippy -p qd-train-metal --no-deps --all-targets -- -D warnings`: exit 0.
* `cargo test -p qd-train-metal -p qd-preflight`: exit 0 (all tests passed).
