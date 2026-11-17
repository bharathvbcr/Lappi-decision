#!/bin/bash
# Rerun of the registered v6 rebuild at the owner-approved fix (2026-11-10: "Approve fix + rerun").
# Adapted from AUDIT/ojas-train-readiness-2026-11-09/rebuild/rebuild_chain.sh. Differences, all path or
# reporting only; the pipeline command and its inputs are the chain's:
#   - the tree is a fresh DETACHED worktree at a6ce5f95 (c172ab7e + the qd-prep crossing seam + the fix);
#   - the output dir and ledger file are new (the original refuses to run into an existing out dir);
#   - the sibling symlinks are build/ojas and build/tessl (the tree is under build/);
#   - stage 5 (compare with the pinned set) is replaced by a check of the new snapshot hashes against the
#     registered headers, because the pinned shard directory no longer exists on disk.
# Run under mac_heavy (one heavy job machine-wide).
set -euo pipefail
L=/Users/bharath/Code/research/Lappi-decision
R=$L/build/wt-v6-rerun
OUT=$L/build/v6-rebuild-rerun-2026-11-17
LOG=$OUT/logs
PY=/Users/bharath/.venvs/ml/bin/python
POOL=$L/build/pools/pool-v6-decisions-v1
REC=/Users/bharath/.cache/qd-decision/general/fetch-record-2026-09-29.json
EXCL=$L/AUDIT/l3-containment-scan-2026-10-21/scan-outputs/exclusions.txt
REV=8e6a00952a09e31a09cc3f5270229a935b7235cc
MAXPAIRS=268435456
export CARGO_BUILD_JOBS=2
export CARGO_TARGET_DIR=$R/target
export QD_PREP_BIN=$R/target/release/qd-prep
export QD_PYTHON=$L/.venv/bin/python
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

[ ! -e "$OUT/out" ] || { echo "OUTPUT EXISTS $OUT/out"; exit 92; }
mkdir -p "$LOG"
cd "$R"
echo "# start $(date -u +%FT%TZ) HEAD $(git rev-parse HEAD) tracked-dirty $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')" | tee "$LOG/chain.log"

echo "== stage 0: inputs" | tee -a "$LOG/chain.log"
lvl=$(sysctl -n kern.memorystatus_vm_pressure_level)
echo "kern.memorystatus_vm_pressure_level=$lvl" | tee -a "$LOG/chain.log"
[ "$lvl" = "1" ] || { echo "PRESSURE NOT NORMAL, aborting before any work" | tee -a "$LOG/chain.log"; exit 91; }
"$PY" -I "$L/AUDIT/l3-containment-scan-2026-10-21/link_data.py" "$R" 2>&1 | tee -a "$LOG/chain.log"
check() {
    got=$(shasum -a 256 "$1" | cut -d' ' -f1)
    echo "$got $1" | tee -a "$LOG/chain.log"
    [ "$got" = "$2" ] || { echo "SHA MISMATCH $1, want $2" | tee -a "$LOG/chain.log"; exit 90; }
}
check "$REC" a0841f0d9990bbc0fa8c46ad559e0c33d2f1bedbd2b5e9e30454d4c1d6ba5555
check "$EXCL" 37b84644f5718869ea57372681a21a6ad6b8105a398ee45f1cffa143688a3ff7
check "$POOL/examples.jsonl" 25a88f6e46af92e82e7edb26c0745552badc9b7ea2f009e10e0f4197948d6e0e
check data/pool/commitpackft-composed-v2/examples.jsonl 6cad5948640f8b11ada2e4d3c73fbc01c2808cc596e44ddcbda32358939c67cf

echo "== stage 1: cargo build and the crossing parity" | tee -a "$LOG/chain.log"
cp Cargo.lock "$LOG/Cargo.lock.before"
set +e
cargo build --release --offline -p qd-prep --bin qd-prep > "$LOG/cargo-build.log" 2>&1
brc=$?
cargo test --offline -p qd-prep --lib lsh -- --test-threads=1 > "$LOG/cargo-test-lsh.log" 2>&1
trc=$?
set -e
tail -2 "$LOG/cargo-build.log" | tee -a "$LOG/chain.log"
tail -3 "$LOG/cargo-test-lsh.log" | tee -a "$LOG/chain.log"
if ! cmp -s Cargo.lock "$LOG/Cargo.lock.before"; then
    diff "$LOG/Cargo.lock.before" Cargo.lock > "$LOG/cargo-lock.diff" || true
    cp "$LOG/Cargo.lock.before" Cargo.lock
    echo "Cargo.lock was rewritten by the build (diff in cargo-lock.diff); restored" | tee -a "$LOG/chain.log"
fi
[ "$brc" = 0 ] && [ "$trc" = 0 ] || { echo "qd-prep build $brc / lsh test $trc: not running the pipeline" | tee -a "$LOG/chain.log"; exit 89; }
echo "tracked-dirty after the build: $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')" | tee -a "$LOG/chain.log"
/Users/bharath/.local/bin/uv run --no-project --python "$PY" --with pytest --with hypothesis \
    --with datasketch python -m pytest python/tests/test_qd_prep_lsh_parity.py -o addopts= -q \
    -p no:cacheprovider > "$LOG/py-lsh-parity.log" 2>&1 || true
tail -2 "$LOG/py-lsh-parity.log" | tee -a "$LOG/chain.log"

echo "== stage 4: pipeline (v6 default), the crossing searches native" | tee -a "$LOG/chain.log"
CORPUS=(--no-repo-history
  --defect-class data/pool/commitpackft-composed-v2
  --defect-download data/pool/commitpackft
  --defect-noul data/pool/defect-noul-v3c
  --general-record "$REC" --general-max-rows 200000
  --decisions-pool "$POOL")
rc=0
/usr/bin/time -l "$PY" -u tools/real_tokenizer_pipeline.py --out "$OUT/out" --rev $REV --max-seq-len 10240 \
  "${CORPUS[@]}" --vocab full --val-shards --span-collapse-policy refuse-gold --memo-limit 0 \
  --exclude-identity-keys "$EXCL" --max-candidate-pairs $MAXPAIRS \
  --ledger "$R/ledger/mac-v6-rebuild-rerun-2026-11-17.jsonl" > "$LOG/pipeline.log" 2>&1 || rc=$?
echo "pipeline exit $rc" | tee -a "$LOG/chain.log"
tail -3 "$LOG/pipeline.log" | tee -a "$LOG/chain.log"

echo "== stage 5: the new snapshots against the registered headers" | tee -a "$LOG/chain.log"
"$PY" -I - "$OUT/out" <<'EOF' | tee -a "$LOG/chain.log"
import json, sys
out = sys.argv[1]
want = {"train": "1d33e7da", "val": "3743996d"}
ok = True
for split, prefix in want.items():
    try:
        m = json.load(open(f"{out}/data/pool/{split}.json"))
    except FileNotFoundError:
        print(f"{split}: NO MANIFEST"); ok = False; continue
    snap = m.get("snapshot") or {}
    h = m.get("data_snapshot_hash") or snap.get("data_snapshot_hash") or ""
    st = m.get("status") or snap.get("status") or snap
    print(f"{split}: hash {str(h)[:12]} (registered {prefix}) | status {json.dumps(st)[:160]}")
    ok &= str(h).startswith(prefix)
print("HASHES EQUAL REGISTERED" if ok else "HASHES DIFFER OR MISSING")
EOF
echo "# end $(date -u +%FT%TZ)" | tee -a "$LOG/chain.log"
[ "$rc" = 0 ]
