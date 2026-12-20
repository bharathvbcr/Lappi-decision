# Delta report: ojas pin a3a78e7 -> 9372d7a (2026-12-20)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`9372d7a2eaae9bc4f6a740187d9f6ab083d6e5cc` [V `git -C ../ojas rev-parse HEAD`], on `ojas` branch
`stitch/consolidate-tessl-and-sync-pins-jm0-921604fb-2606-4ee5-95a3-36614907e647`
(`consolidate(tessl): reconcile standalone tessl kernels/bindings and bump to 0.4.0`) [V `git log -1`].
`ojas-cuda`'s `OJAS_PIN` and `qd-train-cuda/OJAS_PIN` are set to the same commit in the same
campaign, verified by `tools/check_ojas_pin_parity.py` [V].

## 2. The delta

Six first-parent commits on `ojas` since `a3a78e72` [V `git -C ../ojas log --first-parent --oneline a3a78e72..9372d7a2`]:

* `b1f49245` (#336), `fe628920` (#346), `314679b9` (#348), `5e3b2b61` (#349), `9175ea96` (#350):
  upstream `ojas` main merges including unified `StepProvider`-driven `Trainer<P>` / `TrainConfig`
  (`on_nonfinite`, `tokenizer_hash`, `git_sha`) and `OptimizerRecipe` (`matrix_lr`) per
  `ojas/MIGRATION.md`, crate publication prep, gusset standardization, and reusable CI audits.
* `9372d7a2`: consolidates standalone `bharathvbcr/tessl` into `ojas/extensions/tessl` (ports
  `linear_q_affine.metal` and Rust bindings, reconciles the 10 shared Metal shader files and
  paired Rust modules while preserving `ojas`'s `dequant_fp8_bf16`, `exact_ops.metal`,
  `kv_cache.metal`, `log_sigmoid.metal`, and `ojas-metal` ops), merges safe-by-default Metal
  math mode in `extensions/tessl/build.rs`, and bumps `tessl` and `ojas-metal` to `0.4.0`.

**Lappi-decision updates.** Applied `ojas/MIGRATION.md` struct literal updates (`on_nonfinite`,
`tokenizer_hash`, `git_sha` on `TrainConfig` and `matrix_lr` on `OptimizerRecipe`) across
`crates/qd-train/tests/{shard_digest_resume,lora_plan,optimizer_table,ft_data,trainer_loop}.rs`,
`crates/qd-train-metal/tests/gpu_rung_b.rs`, and `crates/qd-train-metal/src/run.rs`. Refreshed
`Cargo.lock` for `tessl 0.4.0` / `ojas-metal 0.4.0` and added the cross-repo pin parity check
(`tools/check_ojas_pin_parity.py`, `python/tests/test_ojas_pin_parity.py`, wired into
`.github/workflows/quality-gates.yml`) [V].

## 3. How it was checked

On Linux x86_64 against a clean sibling `../ojas` checkout at `9372d7a2` [V]: `make pin`
(`pin PASS`), `ruff check` (`lint PASS`), `cargo fmt --check` (`fmt PASS`),
`cargo clippy --all-targets -D warnings` (`clippy PASS`), `cargo test` on portable crates and
`qd-train` / `qd-preflight` / `qd-metal` / `qd-train-metal` (`PASS`),
`pytest python/tests/test_pin_gate.py python/tests/test_ojas_pin_parity.py` (`PASS`), and
`python3 tools/check_ojas_pin_parity.py --ojas-dir ../ojas --ojas-cuda-dir ../ojas-cuda --require-ojas-cuda`
(`PASS`). Apple Silicon Metal execution is gated on macOS CI runners [V].
