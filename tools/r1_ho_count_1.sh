#!/usr/bin/env bash
# R1-HO-COUNT-1: the count-only pass over the uncapped test_time held-out set for Lappi-D
# registration 1 (campaign/lappi-d-r1-preregistered.draft.json, window.truncation_bound.eval_serve
# and its pending_pins entry).
#
# One question: how many test_time rows are cut at the eval window of 4,096 tokens, out of how
# many. It runs 'qd-heads r1-eval-export --split test_time', then 'qd-window-rows --path eval', and
# prints one JSON object on stdout with exactly split, window_tokens, rows, truncated_rows,
# full_tokens_over_window, registration_sha256, code_commit and summary_sha256. rows and
# truncated_rows are the pre-pass summary's own (a row is cut when full_tokens >= window);
# full_tokens_over_window counts full_tokens > window, read as numbers from window.jsonl. No other
# value is printed, and each tool's stdout and stderr go to files under the output directory.
#
# Runs once. It refuses off macOS, on a tree with any change (tracked or untracked), with any
# argument, and when its output directory or its RAN sentinel exists. A rerun is the
# registration lead's decision. Every refusal comes before the output directory is made.
#
# Inputs are fixed by this checkout: the draft and the j2 ledger here (its job-model-j2-pairs row
# pins heldout/pairs/test_time.jsonl and report.json; r1-eval-export holds both to those sha256),
# the job-model build root, and the snapshot tokenizer the draft names, held here to the draft's
# base.tokenizer_json_sha256 (r1-eval-export does not compare it). The build root and the output sit
# under the main checkout's build/ (git-ignored), found through git's common directory, so a linked
# worktree writes where the main checkout does. The output path carries a heldout segment.
# The binaries are read from $CARGO_TARGET_DIR/debug, built at this commit by the caller; their
# sha256 go to the log.
#
# After printing, it deletes the row files it wrote (the export's rows.jsonl, the pre-pass's
# rows.jsonl and window.jsonl) and keeps the export's manifest.json (counts and sha256 only), the
# pre-pass's summary.json and its own logs, then writes the RAN sentinel. On a failure it deletes
# the row files, leaves the output directory (so a rerun is refused) and writes no sentinel; its
# own message names the step and the exit code only.
set -euo pipefail

WINDOW=4096
SPLIT=test_time

die() {
    echo "r1-ho-count-1: $*" >&2
    exit 2
}

[ "$(uname -s)" = Darwin ] || die "refusing: macOS only"
[ "$#" -eq 0 ] || die "refusing: takes no argument"

REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
COMMON=$(git -C "$REPO" rev-parse --path-format=absolute --git-common-dir)
[ "$(basename "$COMMON")" = .git ] || die "refusing: git common directory is not <checkout>/.git"
MAIN=$(dirname "$COMMON")
[ -z "$(git -C "$REPO" status --porcelain)" ] || die "refusing: the tree has changes"
HEAD=$(git -C "$REPO" rev-parse HEAD)

REG=$REPO/campaign/lappi-d-r1-preregistered.draft.json
LEDGER=$REPO/ledger/job-model-j2-2026-11-11.jsonl
BUILD_ROOT=$MAIN/build/job-model-2026-11-09
HELDOUT=$MAIN/build/lappi-d-r1/heldout
OUT=$HELDOUT/r1-ho-count-1
RAN=$HELDOUT/r1-ho-count-1.RAN

[ ! -e "$OUT" ] || die "refusing: the output directory exists (run once)"
[ ! -e "$RAN" ] || die "refusing: the RAN sentinel exists (run once)"
git -C "$MAIN" check-ignore -q "$OUT" || die "refusing: the output directory is not git-ignored"
for f in "$REG" "$LEDGER"; do
    [ -f "$f" ] || die "refusing: missing $f"
done
[ -d "$BUILD_ROOT" ] || die "refusing: missing the build root"

BIN=${CARGO_TARGET_DIR:?set CARGO_TARGET_DIR to the target dir built at this commit}/debug
for b in qd-heads qd-window-rows; do
    [ -x "$BIN/$b" ] || die "refusing: no executable $b in the target dir"
done

[ "$(jq -e '.window.eval.tokens' "$REG")" = "$WINDOW" ] || die "refusing: the draft's eval window is not $WINDOW"
SNAPSHOT=$(jq -er '.base.snapshot | select(test("^[0-9a-f]{40}$"))' "$REG") || die "refusing: no base.snapshot in the draft"
TOK_PIN=$(jq -er '.base.tokenizer_json_sha256 | select(test("^[0-9a-f]{64}$"))' "$REG") || die "refusing: no base.tokenizer_json_sha256 in the draft"
TOK=${HOME:?}/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B-Base/snapshots/$SNAPSHOT/tokenizer.json
[ -f "$TOK" ] || die "refusing: no tokenizer.json for the draft's snapshot"
TOK_SHA=$(shasum -a 256 "$TOK" | awk '{print $1}')
[ "$TOK_SHA" = "$TOK_PIN" ] || die "refusing: the tokenizer's sha256 is not the draft's pin"
REG_SHA=$(shasum -a 256 "$REG" | awk '{print $1}')

mkdir -p "$HELDOUT"
mkdir "$OUT"
LOGS=$OUT/logs
mkdir "$LOGS"
TEXT=$OUT/text
EVAL=$OUT/eval
ROW_FILES=("$TEXT/rows.jsonl" "$EVAL/rows.jsonl" "$EVAL/window.jsonl")

STEP=start
on_exit() {
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        rm -f "${ROW_FILES[@]}"
        echo "r1-ho-count-1: failed at step $STEP, rc $rc; row files removed, no sentinel written; logs under $LOGS" >&2
    fi
}
trap on_exit EXIT

{
    echo "head $HEAD"
    echo "date_utc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "registration_sha256 $REG_SHA"
    echo "tokenizer_json_sha256 $TOK_SHA"
    echo "ledger_sha256 $(shasum -a 256 "$LEDGER" | awk '{print $1}')"
    for b in qd-heads qd-window-rows; do
        echo "bin_sha256 $b $(shasum -a 256 "$BIN/$b" | awk '{print $1}')"
    done
} >"$LOGS/run.txt"

STEP=r1-eval-export
"$BIN/qd-heads" r1-eval-export --registration "$REG" --tokenizer "$TOK" \
    --build-root "$BUILD_ROOT" --j2-ledger "$LEDGER" --split "$SPLIT" --out "$TEXT" \
    >"$LOGS/export.stdout" 2>"$LOGS/export.stderr"

STEP=qd-window-rows
"$BIN/qd-window-rows" --registration "$REG" --path eval --tokenizer "$TOK" \
    --rows "$TEXT/rows.jsonl" --out "$EVAL" \
    >"$LOGS/window.stdout" 2>"$LOGS/window.stderr"

STEP=check-files
S=$EVAL/summary.json
M=$TEXT/manifest.json
[ "$(cd "$OUT" && find . -mindepth 1 -not -path ./logs -not -path './logs/*' | LC_ALL=C sort | tr '\n' ' ')" = \
    "./eval ./eval/rows.jsonl ./eval/summary.json ./eval/window.jsonl ./text ./text/manifest.json ./text/rows.jsonl " ]

STEP=check-summary
ROWS_SHA=$(shasum -a 256 "$TEXT/rows.jsonl" | awk '{print $1}')
jq -e --arg reg "$REG_SHA" --arg rows "$ROWS_SHA" --arg tok "$TOK_SHA" --argjson w "$WINDOW" '
    .format == "qd-window-rows.v1" and .window_path == "eval" and .window_tokens == $w
    and .registration_sha256 == $reg and .rows_in_sha256 == $rows and .tokenizer_sha256 == $tok
    and (.rows | type) == "number" and (.truncated_rows | type) == "number"
    and .rows > 0 and .truncated_rows >= 0 and .truncated_rows <= .rows' "$S" >/dev/null

STEP=check-manifest
jq -e --arg reg "$REG_SHA" --arg rows "$ROWS_SHA" --arg tok "$TOK_SHA" --arg head "$HEAD" \
    --arg split "$SPLIT" --argjson n "$(jq -e '.rows' "$S")" '
    .split == $split and .registration_sha256 == $reg and .code_commit == $head
    and .pins.tokenizer_json_sha256 == $tok and .counts.rows == $n
    and (.files | length) == 1 and .files[0].name == "rows.jsonl" and .files[0].sha256 == $rows' \
    "$M" >/dev/null

STEP=count-full-tokens
jq -n -c --argjson w "$WINDOW" '
    reduce (inputs | .full_tokens) as $f ({records: 0, over: 0, at_or_over: 0};
        if ($f | type) != "number" then error("a window.jsonl record has no numeric full_tokens")
        else .records += 1
            | .over += (if $f > $w then 1 else 0 end)
            | .at_or_over += (if $f >= $w then 1 else 0 end)
        end)' "$EVAL/window.jsonl" >"$LOGS/full_tokens_counts.json"
jq -e --slurpfile s "$S" '
    .records == $s[0].rows and .at_or_over == $s[0].truncated_rows' \
    "$LOGS/full_tokens_counts.json" >/dev/null

STEP=print
SUMMARY_SHA=$(shasum -a 256 "$S" | awk '{print $1}')
jq -n -c --slurpfile s "$S" --slurpfile c "$LOGS/full_tokens_counts.json" \
    --arg split "$SPLIT" --arg reg "$REG_SHA" --arg head "$HEAD" --arg sum "$SUMMARY_SHA" '
    {split: $split, window_tokens: $s[0].window_tokens, rows: $s[0].rows,
     truncated_rows: $s[0].truncated_rows, full_tokens_over_window: $c[0].over,
     registration_sha256: $reg, code_commit: $head, summary_sha256: $sum}' |
    tee "$LOGS/result.json"

STEP=delete-row-files
rm -f "${ROW_FILES[@]}"
for f in "${ROW_FILES[@]}"; do
    [ ! -e "$f" ]
done
(cd "$OUT" && find . -type f | LC_ALL=C sort | xargs ls -l) >"$LOGS/kept.txt"

STEP=sentinel
{
    echo "R1-HO-COUNT-1 ran"
    echo "head $HEAD"
    echo "summary_sha256 $SUMMARY_SHA"
    echo "date_utc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >"$RAN"
