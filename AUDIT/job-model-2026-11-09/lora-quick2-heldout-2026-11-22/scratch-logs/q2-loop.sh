#!/bin/bash
# requeue q2-all while mac_heavy reports busy (76) or lock wait expired (75); at most 6 tries
for i in 1 2 3 4 5 6; do
  echo "=== try $i $(date -u +%FT%TZ)"
  bash /Users/bharath/Code/research/Lappi-decision/build/wt-j5/tools/mac_heavy.sh q2-all bash /private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision/a613d58d-226d-4122-860f-ca8d21e2465e/scratchpad/q2-all.sh
  rc=$?
  echo "=== try $i rc=$rc $(date -u +%FT%TZ)"
  if [ $rc != 76 ] && [ $rc != 75 ]; then exit $rc; fi
done
exit $rc
