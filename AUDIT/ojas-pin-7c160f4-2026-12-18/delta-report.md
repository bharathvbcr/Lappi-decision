# Delta report: ojas pin be1c17e -> 7c160f4 (2026-12-18)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`7c160f4c49ce63b14c64ab7f9ee4eeaf49ef09b9` [V `git rev-parse`].

* On `ojas` `main` (`Merge pull request #301 from bharathvbcr/fix/capacity-detail-1218: core: build CapacityExceeded through capacity_exceeded() (main does not compile)`) [V `git log -n 1`].
* Advances the pin by 91 commits from `be1c17e0829f5705b89bc0dfa267879ea5433e09` (`git rev-list --count be1c17e0..7c160f4c` = 91) [V].

## 2. The delta

Key upstream changes between `be1c17e0` and `7c160f4c` affecting `Lappi-decision`:

* **Monorepo consolidation (PR #56):** `tessl` moved into `ojas` at `extensions/tessl` (`ojas/Cargo.toml`), eliminating the separate sibling `../tessl` checkout [V].
* **Shared calibration crate (PR #292):** `ojas-calibrate` added as a host-neutral workspace crate (`ojas/ojas-calibrate`) exporting `TemperatureScaler`, `PlattScaler`, `IsotonicCalibrator`, `CalibrationReport`, `DualThresholdPolicy`, `DualThresholdSolver`, and versioned JSON serialization via `Calibrator` [V].
* **Structured capacity diagnostics & host-neutral Qwen3.5 (PRs #214, #296, #301):** `ojas-core` capacity diagnostics and host-neutral `ojas-qwen35` config validation [V].
* **Backend/trainer API renames (PR #64, `da646a40`):** `ojas-train` renamed `TrainConfig` -> `LappiTrainConfig` and `AdamWHyper` -> `AdamWConfig` (adding `weight_decay: f64`). `qd-train` re-exports compatibility aliases in `qd_train::trainer` and `qd_train::step` [V].

**Lappi-decision updates:**

* Updated `tessl` path references from `../../../tessl` to `../../../ojas/extensions/tessl` in `crates/qd-metal/Cargo.toml`, `crates/qd-export/Cargo.toml`, `crates/qd-train-metal/src/provider.rs`, `crates/qd-metal/src/ledger.rs`, and `crates/qd-span-extract/src/extract.rs`.
* Gated macOS-only `qd-metal` / `tessl` targets with `cfg(target_os = "macos")` so Linux `cargo check --workspace` succeeds cleanly against host-neutral `ojas/extensions/tessl`.
* Added `ojas-calibrate` (and `ojas-core`) path dependencies to `crates/qd-train/Cargo.toml`, `crates/qd-heads/Cargo.toml`, and `crates/qd-runtime/Cargo.toml`, replacing local temperature scaling, ECE, and threshold logic with `ojas-calibrate`.
* Updated `python/tests/test_calib_fit_parity.py` and `crates/qd-runtime/tests/fixtures/gate_report_exclude/no_flag.report.json` (1-2 ULP ECE delta from replacing NumPy pairwise summation with `ojas-calibrate::CalibrationReport::binary`).
* Added `qd-heads` and `qd-span-extract` to `FMT_MEMBERS` in `Makefile`.
* Enabled CUDA determinism (`torch.use_deterministic_algorithms(True)`), `CUBLAS_WORKSPACE_CONFIG` validation, and TF32 enforcement/logging across all CUDA modes in `tools/job_lora_run.py`, and recorded matching determinism and numeric precision metadata in `tools/job_lora_score.py`.

## 3. How it was checked

* `cargo check --workspace`: PASS (exit 0, all 11 workspace crates, with no sibling `../tessl` directory) [V].
* `cargo test -p qd-train --lib`: PASS (38 passed, 0 failed — including new `posting_head::metrics::tests::ojas_calibrate_helpers_round_trip`) [V].
* `cargo test -p qd-runtime --lib calibration_fit`: PASS (16 passed, 0 failed — including new `ojas_calibrate_platt_isotonic_and_dual_threshold_work`) [V].
* `cargo test -p qd-runtime --test gate_report_exclude`: PASS (12 passed, 0 failed) [V].
* `cargo test -p qd-heads`: PASS (exit 0) [V].
* `cargo tree -p qd-runtime -p qd-train | rg -i "tessl|metal"`: CLEAN (no `tessl` or Metal dependencies) [V].
* `make pin`: PASS (`pin PASS: ojas is at the locked commit 7c160f4c49ce63b14c64ab7f9ee4eeaf49ef09b9, tracked files clean`) [V].
* `make fmt`: PASS (exit 0 across all 11 `FMT_MEMBERS` without `--all`) [V].
* `pytest -o addopts= python/tests/test_fmt_gate.py python/tests/test_pin_gate.py python/tests/test_cargo_workspace_exclude.py python/tests/test_job_lora_determinism.py`: PASS (22 passed, 0 failed) [V].
* `ruff check --config pyproject.toml tools/job_lora_run.py tools/job_lora_score.py python/tests/test_calib_fit_parity.py python/tests/test_job_lora_determinism.py`: PASS (`All checks passed!`) [V].
