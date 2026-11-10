#!/bin/bash
# The lane's three heavy jobs, one after another, each through tools/mac_heavy.sh (one job machine-wide).
# They do not depend on each other's results, so each runs whatever the previous one's exit was.
# Each wrapper's exit is logged on a "queue:" line; 76 = stayed busy for the whole wait, 75 = lock wait ran out.
set -u
SC=/private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision--claude-worktrees-exciting-mccarthy-46bdc5/981eb376-9b28-4401-8c38-50f63fbfb5b9/scratchpad
WT=/Users/bharath/Code/research/Lappi-decision/.claude/worktrees/exciting-mccarthy-46bdc5
WAIT=${QUEUE_WAIT_S:-72000}

run() {
    local label=$1 out=$2
    shift 2
    echo "queue: $label queued $(date -u +%FT%TZ)"
    MAC_HEAVY_MAX_WAIT_S=$WAIT bash "$WT/tools/mac_heavy.sh" "$label" "$@" > "$out" 2>&1
    local rc=$?
    echo "queue: $label wrapper exit $rc $(date -u +%FT%TZ)"
}

LAPPI_SHA=$(tr -d '[:space:]' < "$SC/lappi_sha.txt") run ojas-train-readiness-batch1b "$SC/batch1b.out" bash "$SC/batch1.sh"
run ojas-train-readiness-parity-build "$SC/parity_build.out" bash "$SC/parity_build.sh"
run v6-rebuild-ran-1109 "$SC/rebuild.out" bash "$SC/rebuild_chain.sh"
echo "queue: done $(date -u +%FT%TZ)"
