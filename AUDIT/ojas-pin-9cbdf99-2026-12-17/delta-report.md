# Delta report: ojas pin 83c1b00 -> 9cbdf99 (2026-12-17)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`9cbdf9984101fb6ab817cd40ed4f762bfa844914` [V `git rev-parse`].

* Replaces the unreachable previous pin `83c1b003a19121703cdadda41a2ae6b6d6b6d400` (which did not exist in `bharathvbcr/ojas` history) with a commit reachable on `bharathvbcr/ojas` branch `stitch/ojas-model-builders-and-cross-repo-ci-jm1-b1b7c61d-0003-40b6-af0a-3046875ddc37` (based on `main` `be1c17e0829f5705b89bc0dfa267879ea5433e09`).

## 2. The delta

Changes between `ojas` `main` (`be1c17e0`) and `9cbdf998`:

* **`ojas-model` non-exhaustive builders**:
  * Marked `ojas_model::qwen35::adapters::BaseIdentity` and `ojas_model::qwen35::OpenConfig` with `#[non_exhaustive]`.
  * Added `BaseIdentity::sharded`, `BaseIdentity::with_shards`, `BaseIdentity::with_quantizer` alongside `BaseIdentity::single` and `BaseIdentity::from_path`.
  * Added `OpenConfig::new(...)`, `.with_base_file(...)`, `.with_linears(...)`, `.with_table(...)`, `.with_chunk(...)`, `.with_activations(...)`.
  * Migrated all internal `ojas` call sites, tests, and handbook snippets from struct literals to the builder APIs.
* **`ojas-qwen35` Linux un-gating and config validation**:
  * Removed `#![cfg(target_os = "macos")]` from `ojas-qwen35/src/lib.rs` and host-neutral CPU tests while preserving macOS-only `tessl` cross-checking in `ojas-qwen35/src/config.rs`.
  * Bounded `num_hidden_layers` (`MAX_HIDDEN_LAYERS = 1024`) before allocating `layers`.
  * Rejected `rms_norm_eps` values that underflow to `0.0_f32` or overflow to `inf_f32` when cast to `f32` in `tape_spec()`.

Corresponding `Lappi-decision` changes in this bump:

* Migrated `crates/qd-train-metal/src/provider.rs` from `BaseIdentity` / `OpenConfig` struct literals to `BaseIdentity::single` and `OpenConfig::new(...).with_*`.
* Un-gated host-neutral `qd-train-metal` dependencies (`ojas-qwen35`, `ojas-core`, `ojas-model`) and CPU tests (`names_2b`, `torch_names`, `provider_contract`) so Linux CI validates the contract without Apple silicon.
* Added `.github/workflows/cross-repo-ci.yml` to enforce pin reachability, `make pin`, and cross-repo contract compatibility.

## 3. How it was checked

Verified in this session on Linux (`x86_64`) against `ojas` at `9cbdf9984101fb6ab817cd40ed4f762bfa844914` [V]:

* `ojas`: `cargo clippy -p ojas-model -p ojas-qwen35 --all-targets -- -D warnings`, `cargo test -p ojas-qwen35`, `cargo test -p ojas-model --test doc_snippets --test qwen35_adapters --test qwen35_adapters_adversarial --test qwen35_load_pinned`, `RUSTDOCFLAGS="-D warnings" cargo doc -p ojas-model -p ojas-qwen35 --no-deps`, `./scripts/fmt_check.sh`, `./scripts/check_tracked_targets.sh`, `go run scripts/sitegen/main.go -check`, `cargo run -p xtask -- doc-parity --check`.
* `Lappi-decision`: `make pin`, `make fmt`, `cargo clippy -p qd-train-metal -p qd-preflight --all-targets -- -D warnings`, `cargo test -p qd-train-metal -p qd-preflight`.
