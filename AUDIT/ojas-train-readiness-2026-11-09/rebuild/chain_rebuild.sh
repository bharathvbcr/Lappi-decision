#!/bin/bash
# Start the registered-set rebuild under mac_heavy only after the parity build's wrapper has finished.
set -u
SC=/private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision--claude-worktrees-exciting-mccarthy-46bdc5/981eb376-9b28-4401-8c38-50f63fbfb5b9/scratchpad
WT=/Users/bharath/Code/research/Lappi-decision/.claude/worktrees/exciting-mccarthy-46bdc5
deadline=$(( $(date +%s) + 72000 ))
until grep -q "chain: build wrapper exit\|chain: batch1 did not finish" "$SC/parity_build.out" 2>/dev/null; do
    if [ "$(date +%s)" -gt "$deadline" ]; then
        echo "chain: the parity build did not finish within 20 h; the rebuild was not started"
        exit 3
    fi
    sleep 60
done
echo "chain: parity build done ($(grep -m1 "chain: build wrapper exit\|did not finish" "$SC/parity_build.out")); starting the rebuild $(date -u +%H:%M:%SZ)"
MAC_HEAVY_MAX_WAIT_S=36000 bash "$WT/tools/mac_heavy.sh" v6-rebuild-ran-1109 bash "$SC/rebuild_chain.sh"
echo "chain: rebuild wrapper exit $?"
