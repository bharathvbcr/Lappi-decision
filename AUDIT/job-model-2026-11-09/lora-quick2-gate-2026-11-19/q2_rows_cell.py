%%bash
set -e
rm -rf /content/rows && mkdir -p /content/rows && tar -xf /content/q2-rows.tar -C /content/rows
[ "$(ls -A /content/rows | tr '\n' ' ')" = "gate-rows synthetic-only " ] || { echo "ROWS_BAD top: $(ls -A /content/rows)"; exit 1; }
for d in gate-rows synthetic-only; do [ "$(ls -A /content/rows/$d | tr '\n' ' ')" = "manifest.json rows.jsonl " ] || { echo "ROWS_BAD $d: $(ls -A /content/rows/$d)"; exit 1; }; done
sha256sum /content/rows/*/*; echo ROWS_OK
