#!/bin/bash
# Lane wC follow-up batch (NOT submitted: batch 1 used the lane's one ticket). Covers what batch 1
# could not: the Rust fails-before (the pristine tree could not load its path dependencies from the
# scratchpad; symlinks for ../../../tessl and ../../../ojas fix that), and a re-run of the steps whose
# inputs changed afterwards (clippy, fmt, the three edited Python test files, ruff).
M=/Users/bharath/Code/research/Lappi-decision
W=$M/.claude/worktrees/wC-writers
S=/private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision/0d684737-8a32-483d-a2e2-b8a531c6bef2/scratchpad
P=$S/pristine
PY=$M/.venv/bin/python
L=$W/build/wc-batch2
mkdir -p "$L"
step() { local n=$1; shift; { echo "### $n :: $*"; date -u +%FT%TZ; } > "$L/$n.log"; "$@" >> "$L/$n.log" 2>&1; local rc=$?; { date -u +%FT%TZ; echo "exit $rc"; } >> "$L/$n.log"; echo "$n exit $rc" >> "$L/summary.txt"; }
: > "$L/summary.txt"

# the pristine tree's path dependencies resolve from the scratch directory, not from the repo
ln -sfn /Users/bharath/Code/research/tessl "$S/tessl"
ln -sfn /Users/bharath/Code/research/ojas "$S/ojas"
export CARGO_TARGET_DIR=$S/pristine-target
step 12-base-rust cargo test --offline --manifest-path "$P/Cargo.toml" -p qd-export --test refusals --test train_manifest_binding --test train_manifest_shapes --test release_binding --test roundtrip --test span_head_provenance --test trained_families
cp "$W/crates/qd-export/tests/adapter_visibility.rs" "$W/crates/qd-export/tests/adapter_visibility_cli.rs" "$P/crates/qd-export/tests/"
step 13-red-rust-cli cargo test --offline --manifest-path "$P/Cargo.toml" -p qd-export --test adapter_visibility_cli
step 14-red-rust-lib cargo test --offline --manifest-path "$P/Cargo.toml" -p qd-export --test adapter_visibility
unset CARGO_TARGET_DIR

step 20-green-rust cargo test --offline --manifest-path "$W/Cargo.toml" -p qd-export
step 22-fmt rustfmt --edition 2024 --check "$W/crates/qd-export/src/main.rs" "$W/crates/qd-export/src/export.rs" "$W/crates/qd-export/src/lib.rs" "$W/crates/qd-export/tests/adapter_visibility.rs" "$W/crates/qd-export/tests/adapter_visibility_cli.rs" "$W/crates/qd-export/tests/common/mod.rs" "$W/crates/qd-export/tests/roundtrip.rs"
step 23-clippy cargo clippy --offline --manifest-path "$W/Cargo.toml" -p qd-export --all-targets -- -D warnings
export QD_RELEASE_CHECK_BIN=$W/target/debug/qd-release-check QD_TRAIN_DATA_BIN=$W/target/debug/qd-train-data
step 30-green-py "$PY" -m pytest -o addopts= -q -p no:cacheprovider --rootdir="$W" -c "$W/pyproject.toml" \
  $W/python/tests/test_release_check_flags_wiring.py $W/python/tests/test_preflight_run_target.py \
  $W/python/tests/test_training_launchers_marker.py $W/python/tests/test_adapter_visibility_writer.py \
  $W/python/tests/test_release_replay_flow.py $W/python/tests/test_gaps_ledger.py
step 31-ruff "$M/.venv/bin/ruff" check --config "$W/pyproject.toml" \
  "$W/python/qd_data/manifest.py" "$W/tools/real_tokenizer_pipeline.py" \
  "$W/python/tests/test_adapter_visibility_writer.py" "$W/python/tests/test_preflight_run_target.py" \
  "$W/python/tests/test_training_launchers_marker.py" "$W/python/tests/test_release_check_flags_wiring.py" \
  "$W/python/tests/test_release_replay_flow.py"
echo batch-done >> "$L/summary.txt"
