#!/bin/bash
# Lane wC: the whole remaining verification set as ONE heavy job. No `set -e`: every step logs
# its own output and exit code under build/wc-batch/, so one failing step hides none of the others.
M=/Users/bharath/Code/research/Lappi-decision
W=$M/.claude/worktrees/wC-writers
S=/private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision/0d684737-8a32-483d-a2e2-b8a531c6bef2/scratchpad
P=$S/pristine
PY=$M/.venv/bin/python
L=$W/build/wc-batch
mkdir -p "$L"

step() { # <name> <command...>
  local name=$1; shift
  { echo "### $name :: $*"; date -u +%FT%TZ; } > "$L/$name.log"
  "$@" >> "$L/$name.log" 2>&1
  local rc=$?
  { date -u +%FT%TZ; echo "exit $rc"; } >> "$L/$name.log"
  echo "$name exit $rc" >> "$L/summary.txt"
}

: > "$L/summary.txt"

# 0. binaries from the lane tree (qd-preflight is unmodified by this lane)
step 00-build-preflight cargo build --offline --manifest-path "$W/Cargo.toml" -p qd-preflight --bins
export QD_RELEASE_CHECK_BIN=$W/target/debug/qd-release-check
export QD_TRAIN_DATA_BIN=$W/target/debug/qd-train-data

# 1. characterization of the UNMODIFIED tree (pristine git archive of main 09bab9f)
T=$P/python/tests
step 10-base-py "$PY" -m pytest -o addopts= -q -p no:cacheprovider --rootdir="$P" -c "$P/pyproject.toml" \
  $T/test_manifest.py $T/test_manifest_slot_shapes.py $T/test_mac_heavy_lock.py \
  $T/test_qd_serve_launchd.py $T/test_licence_visibility.py $T/test_release_replay_flow.py \
  $T/test_span_refit_b_launcher.py $T/test_gaps_ledger.py $T/test_lint_gate.py \
  $T/test_operator_holdout_launcher.py $T/test_launch_driver_guard.py
for f in test_adapter_visibility_writer.py test_preflight_run_target.py test_training_launchers_marker.py; do
  cp "$W/python/tests/$f" "$T/$f"
done
# 2. fails-before: the new tests against the unmodified tree
step 11-red-py "$PY" -m pytest -o addopts= -q -p no:cacheprovider --rootdir="$P" -c "$P/pyproject.toml" \
  $T/test_adapter_visibility_writer.py $T/test_preflight_run_target.py $T/test_training_launchers_marker.py
# fails-before for the release-check flag wiring: the updated flow-test helpers plus the new test,
# against the unmodified Makefile and release_replay.sh
cp "$W/python/tests/test_release_replay_flow.py" "$W/python/tests/test_release_check_flags_wiring.py" "$T/"
step 15-red-wiring-py "$PY" -m pytest -o addopts= -q -p no:cacheprovider --rootdir="$P" -c "$P/pyproject.toml" \
  $T/test_release_check_flags_wiring.py
# fails-before for the whitespace-only `need` fix: the tree at 1d72b62 (everything but that fix)
rm -rf "$S/prefix"; mkdir -p "$S/prefix"
git -C "$W" archive 1d72b62 | tar -x -C "$S/prefix"
cp "$W/python/tests/test_release_replay_flow.py" "$W/python/tests/test_release_check_flags_wiring.py" "$S/prefix/python/tests/"
step 16-red-whitespace-need-py "$PY" -m pytest -o addopts= -q -p no:cacheprovider --rootdir="$S/prefix" -c "$S/prefix/pyproject.toml" \
  "$S/prefix/python/tests/test_release_check_flags_wiring.py" -k "whitespace"
cp "$W/crates/qd-export/tests/adapter_visibility.rs" "$W/crates/qd-export/tests/adapter_visibility_cli.rs" "$P/crates/qd-export/tests/"
step 12-base-rust-qd-export env CARGO_TARGET_DIR=$S/pristine-target cargo test --offline --manifest-path "$P/Cargo.toml" -p qd-export --test refusals --test train_manifest_binding --test train_manifest_shapes --test release_binding --test roundtrip --test span_head_provenance --test trained_families
step 13-red-rust-cli env CARGO_TARGET_DIR=$S/pristine-target cargo test --offline --manifest-path "$P/Cargo.toml" -p qd-export --test adapter_visibility_cli
step 14-red-rust-lib env CARGO_TARGET_DIR=$S/pristine-target cargo test --offline --manifest-path "$P/Cargo.toml" -p qd-export --test adapter_visibility

# 3. green: the lane tree
step 20-green-rust-qd-export cargo test --offline --manifest-path "$W/Cargo.toml" -p qd-export
step 21-green-qd-metal-tests-compile cargo test --offline --manifest-path "$W/Cargo.toml" -p qd-metal --no-run
step 22-fmt-qd-export cargo fmt --manifest-path "$W/Cargo.toml" -p qd-export -- --check
step 23-clippy-qd-export cargo clippy --offline --manifest-path "$W/Cargo.toml" -p qd-export --all-targets -- -D warnings
step 30-green-py "$PY" -m pytest -o addopts= -q -p no:cacheprovider --rootdir="$W" -c "$W/pyproject.toml" \
  $W/python/tests/test_adapter_visibility_writer.py $W/python/tests/test_preflight_run_target.py \
  $W/python/tests/test_training_launchers_marker.py \
  $W/python/tests/test_release_check_flags_wiring.py \
  $W/python/tests/test_manifest.py $W/python/tests/test_manifest_slot_shapes.py $W/python/tests/test_mac_heavy_lock.py \
  $W/python/tests/test_qd_serve_launchd.py $W/python/tests/test_licence_visibility.py $W/python/tests/test_release_replay_flow.py \
  $W/python/tests/test_span_refit_b_launcher.py $W/python/tests/test_gaps_ledger.py $W/python/tests/test_lint_gate.py \
  $W/python/tests/test_operator_holdout_launcher.py $W/python/tests/test_launch_driver_guard.py \
  $W/python/tests/test_v6_data_rules.py $W/python/tests/test_length_pool_hardening.py \
  $W/python/tests/test_real_ft_manifest_binding.py $W/python/tests/test_runrecorder_manifest_fields.py \
  $W/python/tests/test_examples_manifest_check.py $W/python/tests/test_conftest_binaries.py \
  $W/python/tests/test_declared_dependencies.py $W/python/tests/test_fmt_gate.py
step 31-ruff "$M/.venv/bin/ruff" check "$W/python/qd_data/manifest.py" "$W/tools/real_tokenizer_pipeline.py" \
  "$W/python/tests/test_adapter_visibility_writer.py" "$W/python/tests/test_preflight_run_target.py" \
  "$W/python/tests/test_training_launchers_marker.py"

# 4. AC2: qd-release-check against the v0.1 preview, read-only (an empty replay-results file: no
# daemon was asked anything, so the replay-dependent checks are expected to be NOT_RUN/FAIL).
REL=/Users/bharath/qd-campaign/preview-2026-10-05/release-lappi-v0.1-preview
: > "$L/empty-results.jsonl"
step 40-release-check-v01-preview "$W/target/debug/qd-release-check" check --release "$REL" \
  --results "$L/empty-results.jsonl" --min-answered 1 --repo "$W"
step 41-release-check-v01-preview-hashes shasum -a 256 "$REL/release_manifest.json"

# 5. dev verify, report-only
step 90-dev-verify dev verify ft-2257e0429f061f0700e6c4528324eb90 --json --mode advisory --project-root "$W"
echo batch-done >> "$L/summary.txt"
