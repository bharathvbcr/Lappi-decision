#!/bin/bash
# Fable's ruling 2 (2026-11-09): rebuild the registered v6 set (row 6bf4abfc, code c172ab7e) from
# identical inputs, with split's cross-split searches run by qd-prep lsh QDPLSIN3, so the
# composed-file near-duplicate search can complete. Run under mac_heavy (one job machine-wide).
# W2-d's chain.sh stage 4 verbatim, except: this tree (c172ab7e + the seam), the scan stage
# skipped (its output, exclusions sha256 37b84644, is AUDIT/l3-containment-scan-2026-10-21's),
# --max-candidate-pairs, and a new out dir and ledger file.
set -euo pipefail
SC=/private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision--claude-worktrees-exciting-mccarthy-46bdc5/981eb376-9b28-4401-8c38-50f63fbfb5b9/scratchpad
R=$SC/rebuild-c172
L=/Users/bharath/Code/research/Lappi-decision
LANE=$L/.claude/worktrees/exciting-mccarthy-46bdc5
OUT=$L/build/v6-rebuild-ran-2026-11-09
LOG=$OUT/logs
PY=/Users/bharath/.venvs/ml/bin/python
POOL=$L/build/pools/pool-v6-decisions-v1
REC=/Users/bharath/.cache/qd-decision/general/fetch-record-2026-09-29.json
EXCL=$L/AUDIT/l3-containment-scan-2026-10-21/scan-outputs/exclusions.txt
REV=8e6a00952a09e31a09cc3f5270229a935b7235cc
PINNED=$L/build/shards-v6-lora2b-6bf4abfc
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
# The workspace's members reach ojas and tessl as ../../../{ojas,tessl}, which from this tree is
# $SC. qd-prep depends on neither; cargo only has to load their manifests. Cargo.lock is put back
# afterwards so the tree the pipeline records is c172ab7e + the seam, nothing else.
for sib in ojas tessl; do
    [ -e "$SC/$sib" ] || ln -s "/Users/bharath/Code/research/$sib" "$SC/$sib"
done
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
    -p no:cacheprovider > "$LOG/py-lsh-parity.log" 2>&1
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
  --ledger "$LANE/ledger/mac-v6-rebuild-ran-2026-11-09.jsonl" > "$LOG/pipeline.log" 2>&1 || rc=$?
echo "pipeline exit $rc" | tee -a "$LOG/chain.log"
tail -3 "$LOG/pipeline.log" | tee -a "$LOG/chain.log"

# A failing pipeline (offenders found: ran, passed=false) is the case a verdict matters most for,
# so the compare runs whenever the manifests were written.
echo "== stage 5: compare with the pinned set" | tee -a "$LOG/chain.log"
crc=0
if [ -f "$OUT/out/data/pool/train.json" ] && [ -f "$OUT/out/data/pool/val.json" ]; then
    "$PY" -I "$SC/rebuild_compare.py" "$OUT/out" "$PINNED" > "$LOG/compare.txt" 2>&1 || crc=$?
    tee -a "$LOG/chain.log" < "$LOG/compare.txt"
else
    crc=2
    echo "no manifests written; nothing to compare" | tee -a "$LOG/chain.log"
fi
echo "compare exit $crc" | tee -a "$LOG/chain.log"
echo "# end $(date -u +%FT%TZ)" | tee -a "$LOG/chain.log"
[ "$rc" = 0 ] && [ "$crc" = 0 ]
