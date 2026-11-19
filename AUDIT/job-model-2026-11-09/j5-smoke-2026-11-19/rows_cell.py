%%bash
set -e
rm -rf /content/rows && mkdir -p /content/rows && tar -xf /content/j5-smoke-rows.tar -C /content/rows
for d in parity-floor synthetic-only; do [ "$(ls -A /content/rows/$d | tr '\n' ' ')" = "manifest.json rows.jsonl " ] || { echo "ROWS_BAD $d: $(ls -A /content/rows/$d)"; exit 1; }; done
sha256sum /content/rows/*/*; echo ROWS_OK
