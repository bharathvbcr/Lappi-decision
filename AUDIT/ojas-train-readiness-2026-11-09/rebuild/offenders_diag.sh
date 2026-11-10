#!/bin/bash
# The rebuild's stage 4 again, no ledger, a new out dir, stopped right after split by
# offenders_diag.py, which writes every composed-file offender. Run under tools/mac_heavy.sh.
set -euo pipefail
SC=/private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision--claude-worktrees-exciting-mccarthy-46bdc5/981eb376-9b28-4401-8c38-50f63fbfb5b9/scratchpad
R=$SC/rebuild-c172
L=/Users/bharath/Code/research/Lappi-decision
OUT=$L/build/v6-rebuild-ran-2026-11-09/diag-offenders
POOL=$L/build/pools/pool-v6-decisions-v1
REC=/Users/bharath/.cache/qd-decision/general/fetch-record-2026-09-29.json
EXCL=$L/AUDIT/l3-containment-scan-2026-10-21/scan-outputs/exclusions.txt
REV=8e6a00952a09e31a09cc3f5270229a935b7235cc
export QD_PREP_BIN=$R/target/release/qd-prep
export QD_PYTHON=$L/.venv/bin/python
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
[ ! -e "$OUT" ] || { echo "OUTPUT EXISTS $OUT"; exit 92; }
cd "$R"
echo "HEAD $(git rev-parse HEAD) tracked-dirty $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')"
/usr/bin/time -l /Users/bharath/.venvs/ml/bin/python -u "$SC/offenders_diag.py" "$R" "$SC/offenders.json" "$EXCL" -- \
  --out "$OUT" --rev $REV --max-seq-len 10240 --no-repo-history \
  --defect-class data/pool/commitpackft-composed-v2 --defect-download data/pool/commitpackft \
  --defect-noul data/pool/defect-noul-v3c --general-record "$REC" --general-max-rows 200000 \
  --decisions-pool "$POOL" --vocab full --val-shards --span-collapse-policy refuse-gold \
  --memo-limit 0 --exclude-identity-keys "$EXCL" --max-candidate-pairs 268435456
