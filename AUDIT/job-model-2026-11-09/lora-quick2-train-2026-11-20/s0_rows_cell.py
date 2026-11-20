%%bash
set -e
rm -rf /content/rows && mkdir -p /content/rows && tar -xf /content/q2-train.tar -C /content/rows
[ "$(ls -A /content/rows | tr '\n' ' ')" = "train " ] || { echo "ROWS_BAD top: $(ls -A /content/rows)"; exit 1; }
[ "$(ls -A /content/rows/train | tr '\n' ' ')" = "manifest.json rows.jsonl " ] || { echo "ROWS_BAD: $(ls -A /content/rows/train)"; exit 1; }
sha256sum /content/rows/train/*; echo ROWS_OK
