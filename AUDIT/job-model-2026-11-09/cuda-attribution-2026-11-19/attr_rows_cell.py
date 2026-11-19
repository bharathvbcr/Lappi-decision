%%bash
set -e
rm -rf /content/rows && mkdir -p /content/rows && tar -xf /content/attr-rows.tar -C /content/rows
[ "$(ls -A /content/rows | tr '\n' ' ')" = "parity-floor " ] || { echo "ROWS_BAD top: $(ls -A /content/rows)"; exit 1; }
[ "$(ls -A /content/rows/parity-floor | tr '\n' ' ')" = "rows.jsonl " ] || { echo "ROWS_BAD: $(ls -A /content/rows/parity-floor)"; exit 1; }
sha256sum /content/rows/parity-floor/rows.jsonl; echo ROWS_OK
