#!/bin/bash
# quick2 held-out chain (ruling 2026-11-22, B). Exit 0 = finished; 3 = stopped by a check (never 75/76, which q2-loop.sh requeues).
# one fresh target dir per checkout: cargo 1.100 hashes path packages relative to the workspace, so a shared dir reuses another checkout's build when this one's sources have older mtimes (run 2, 2026-11-24)
TFF=/Users/bharath/Code/research/Lappi-decision/.gitpulse/scratch/target-q2ff-1124d; TFX=/Users/bharath/Code/research/Lappi-decision/.gitpulse/scratch/target-q2fx-1124d
export CARGO_TARGET_DIR=$TFX
unset PYTORCH_ENABLE_MPS_FALLBACK
LOG=/private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision/a613d58d-226d-4122-860f-ca8d21e2465e/scratchpad/q2-all.txt
WT=/Users/bharath/Code/research/Lappi-decision/build/wt-j5; FX=/Users/bharath/Code/research/Lappi-decision/build/wt-q2-capfix; FF=/Users/bharath/Code/research/Lappi-decision/build/wt-q2-failfirst; QH=$TFX/release/qd-heads
FXSHA=a9198a53ea2c3b243db1bf022b3126e911355943; ENV_PIN=349795bb215f76581a2cc9c53f27c156f7f1b4bc14580637f1608ea940f4e49a
BAD=0
step() { local n=$1; shift; echo "=== $n: $*"; "$@" 2>&1; local r=$?; eval "RC_${n//-/_}=$r"; echo "=== $n RC=$r"; }
rc() { eval "echo \"\$RC_${1//-/_}\""; }
# xstep WANT NAME CMD...: skip once any earlier step did not give its expected code
xstep() { local want=$1 n=$2; if [ $BAD = 1 ]; then echo "=== SKIPPED $n (an earlier step did not pass)"; eval "RC_${n//-/_}=skipped"; return; fi; shift; step "$@"; [ "$(rc $n)" = "$want" ] || BAD=1; }
sect_has() { awk -v s="=== $1: " -v e="=== $1 RC=" 'index($0,s)==1{on=1;next} index($0,e)==1{on=0} on' "$LOG" | grep -qF -- "$2"; }
fails_of() { awk -v s="=== $1: " -v e="=== $1 RC=" 'index($0,s)==1{on=1;next} index($0,e)==1{on=0} on' "$LOG" | sed -n 's/^test \(.*\) \.\.\. FAILED$/\1/p' | sort | tr '\n' ' ' | sed 's/ *$//'; }
stop() { echo "=== STOP: $*"; echo "=== done $(date -u +%FT%TZ) (stopped)"; exit 3; }
commit_alone() { local msg=$1; shift; git -C "$WT" add -- "$@" && git -C "$WT" commit -q -m "$msg" && echo "=== committed $(git -C "$WT" rev-parse --short HEAD): $msg"; }
clean_at() { [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] && [ -z "$(git -C "$1" status --porcelain)" ]; }
PYG="/Users/bharath/.local/bin/uv run --no-project --python /Users/bharath/.venvs/ml/bin/python --with pytest --with hypothesis -- python -m pytest -q -o addopts="
{
echo "=== started $(date -u +%FT%TZ)"
[ ! -e "$TFF" ] && [ ! -e "$TFX" ] || stop "a target dir already exists ($TFF or $TFX): it must be fresh"
echo "=== target dirs: A/B $TFF, C/E $TFX"
clean_at "$FF" ba02e8dec95491cc738a6a2533fa8ff19aeabf5b || stop "$FF is not clean at ba02e8de"
clean_at "$FX" "$FXSHA" || stop "$FX is not clean at $FXSHA"
clean_at "$WT" 0cc734cc2e2dc2d0e984fc30f5456ca975247c95 || stop "$WT is not clean at 0cc734cc"
echo "### A. fail-first for ba02e8de's tests against pre-fix src ($FF at $(git -C "$FF" rev-parse HEAD))"
xstep 101 A-quick2_score env CARGO_TARGET_DIR="$TFF" cargo test --manifest-path "$FF/Cargo.toml" -p qd-heads --test quick2_score
xstep 101 A-quick2_not_run env CARGO_TARGET_DIR="$TFF" cargo test --manifest-path "$FF/Cargo.toml" -p qd-heads --test quick2_not_run
if [ $BAD = 0 ]; then git -C "$FF" checkout -q --detach 18cd2946 2>&1; clean_at "$FF" 18cd29467e912d3f11ada345b20af883b27d5c12 || BAD=1; fi
echo "### B. fail-first for 18cd2946's tests against 0cc734cc's src ($FF at $(git -C "$FF" rev-parse HEAD))"
xstep 101 B-quick2_score env CARGO_TARGET_DIR="$TFF" cargo test --manifest-path "$FF/Cargo.toml" -p qd-heads --test quick2_score
xstep 101 B-quick2_not_run env CARGO_TARGET_DIR="$TFF" cargo test --manifest-path "$FF/Cargo.toml" -p qd-heads --test quick2_not_run
echo "### C. gates at $FXSHA ($FX at $(git -C "$FX" rev-parse HEAD))"
cd "$FX" || stop "cd $FX"
xstep 0 C-heads-all env CARGO_TARGET_DIR="$TFX" cargo test --manifest-path "$FX/Cargo.toml" -p qd-heads
echo "=== C-clippy is scoped to qd-heads with --no-deps: qd-prep's needless_range_loop at crates/qd-prep/src/job_dedupe_audit.rs:376 predates this change (scorer-gates-0bbcc924.txt:604) and is outside it"
xstep 0 C-clippy env CARGO_TARGET_DIR="$TFX" cargo clippy --manifest-path "$FX/Cargo.toml" -p qd-heads --no-deps --all-targets -- -D warnings
xstep 0 C-release env CARGO_TARGET_DIR="$TFX" cargo build --release --manifest-path "$FX/Cargo.toml" -p qd-heads
clean_at "$FX" "$FXSHA" || { echo "=== $FX moved or became dirty during C"; BAD=1; }
xstep 0 C-pytest-score $PYG --rootdir "$FX" "$FX/python/tests/test_job_lora_score.py" -rs
xstep 0 C-pytest-driver $PYG --rootdir "$FX" "$FX/python/tests/test_job_lora_run.py" -rs
echo "=== the committed-ledger chain test is deselected: it fails on main at dc4d7781 for the six J-track ledgers (KeyError 'protocol'); C-ledger-baseline requires exactly that set"
xstep 0 C-pytest-ledger-schema $PYG --rootdir "$FX" "$FX/python/tests/test_ledger_row_schema.py" -rs --deselect python/tests/test_ledger_row_schema.py::test_every_committed_ledger_parses_unchanged_and_its_chain_verifies
xstep 0 C-ledger-baseline /Users/bharath/.venvs/ml/bin/python -I /private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision/a613d58d-226d-4122-860f-ca8d21e2465e/scratchpad/ledger_baseline.py "$FX"
UNTOUCHED=$(git -C "$FX" diff --stat cbb58237 -- tools/job_lora_score.py tools/job_lora_run.py)
echo "=== C-untouched: [$UNTOUCHED]"
xstep 0 C-pins shasum -a 256 tools/job_lora_score.py tools/job_lora_run.py "$QH"
BIN_SHA=$(shasum -a 256 "$QH" | cut -d' ' -f1)
echo "### D. checks before any held-out work"
for k in A-quick2_score A-quick2_not_run B-quick2_score B-quick2_not_run C-heads-all C-clippy C-release C-pytest-score C-pytest-driver C-pytest-ledger-schema C-ledger-baseline C-pins; do
  case "$(rc $k)" in 75) echo "=== NOT RUN: $k (RC 75, the build gate or lock refused it)";; skipped) echo "=== NOT RUN: $k (skipped)";; esac
done
FA=$(fails_of A-quick2_score); FB=$(fails_of B-quick2_score); FBN=$(fails_of B-quick2_not_run)
echo "=== A-quick2_score failing: [$FA]"; echo "=== B-quick2_score failing: [$FB]"; echo "=== B-quick2_not_run failing: [$FBN]"
WANT_A="held_out_and_death_rows_record_the_cap_and_the_departure the_door_refuses_a_set_declared_not_run_before_any_forward the_process_scorer_passes_the_four_hour_cap_for_test_employer_only the_report_reads_the_sets_that_were_read_and_lists_a_declared_set_as_not_run the_report_refuses_no_read_set_a_set_both_read_and_declared_and_a_declaration_without_a_death"
WANT_B="a_test_employer_death_at_the_departures_cap_is_not_retried_and_says_so the_report_names_a_set_with_two_not_run_rows"
WANT_BN="a_declaration_is_refused_without_a_death_after_a_read_without_the_frozen_row_or_for_another_set a_set_with_a_death_and_no_read_is_declared_once_with_the_ruling_pinned"
SC=$(shasum -a 256 "$FX/tools/job_lora_score.py" | cut -d' ' -f1); DR=$(shasum -a 256 "$FX/tools/job_lora_run.py" | cut -d' ' -f1)
OK=1
[ $BAD = 0 ] || { echo "=== CHECK FAIL: a step did not give its expected code (see above)"; OK=0; }
[ "$(rc A-quick2_score)" = 101 ] && [ "$FA" = "$WANT_A" ] || { echo "=== CHECK FAIL: A-quick2_score"; OK=0; }
[ "$(rc A-quick2_not_run)" = 101 ] && [ -z "$(fails_of A-quick2_not_run)" ] && sect_has A-quick2_not_run 'unresolved import `qd_heads::quick2_score::NOT_RUN_KIND`' && sect_has A-quick2_not_run 'cannot find function `not_run_row` in module `q2`' || { echo "=== CHECK FAIL: A-quick2_not_run (expected the missing NOT_RUN_KIND / not_run_row compile errors)"; OK=0; }
[ "$(rc B-quick2_score)" = 101 ] && [ "$FB" = "$WANT_B" ] || { echo "=== CHECK FAIL: B-quick2_score"; OK=0; }
[ "$(rc B-quick2_not_run)" = 101 ] && [ "$FBN" = "$WANT_BN" ] || { echo "=== CHECK FAIL: B-quick2_not_run"; OK=0; }
for k in C-heads-all C-clippy C-release C-pytest-score C-pytest-driver C-pytest-ledger-schema C-ledger-baseline C-pins; do [ "$(rc $k)" = 0 ] || { echo "=== CHECK FAIL: $k"; OK=0; }; done
[ -z "$UNTOUCHED" ] || { echo "=== CHECK FAIL: scorer or driver changed"; OK=0; }
[ "$SC" = 1d2a825a7c3b166fd167bd4392110f4236db8d6811d9d9a9caada791107e4686 ] && [ "$DR" = c1552242c846497f71d78ab2ca53cf51edc5b3b01131c9b56e6614f28e4979cb ] || { echo "=== CHECK FAIL: pins"; OK=0; }
clean_at "$FX" "$FXSHA" || { echo "=== CHECK FAIL: $FX not clean at $FXSHA"; OK=0; }
clean_at "$WT" 0cc734cc2e2dc2d0e984fc30f5456ca975247c95 || { echo "=== CHECK FAIL: $WT not clean at 0cc734cc"; OK=0; }
[ -n "$BIN_SHA" ] || { echo "=== CHECK FAIL: no release binary hash"; OK=0; }
echo "=== env pre-check (ruling section 3 step 4)"
ENVH=$(env -u PYTORCH_ENABLE_MPS_FALLBACK /Users/bharath/.venvs/ml/bin/python -I -c 'import sys, json, hashlib
sys.path.insert(0, sys.argv[1] + "/tools"); sys.path.insert(0, sys.argv[1] + "/python")
import job_lora_score as s
e = s.environment("mps", "bf16")
print(hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest())
print("env:", e["python"], e["torch"], e["platform"], file=sys.stderr)' "$FX")
FROZEN_ENV=$(jq -r 'select(.kind=="job-model-lora-quick2-frozen") | .env_sha256' "$WT/ledger/job-model-lora-quick2-2026-11-19.jsonl")
echo "=== env sha256 now [$ENVH] frozen [$FROZEN_ENV] pin [$ENV_PIN]"
[ -n "$ENVH" ] && [ "$ENVH" = "$FROZEN_ENV" ] && [ "$ENVH" = "$ENV_PIN" ] || { echo "=== CHECK FAIL: env pre-check"; OK=0; }
[ $OK = 1 ] || stop "a check failed; nothing held-out was touched"
echo "=== all checks passed (binary $BIN_SHA)"
echo "### E. merge, logs, not-run, read, records, report (under the same lock)"
git -C "$WT" merge -q --ff-only "$FXSHA" || stop "ff to $FXSHA failed"
[ "$(git -C "$WT" rev-parse HEAD)" = "$FXSHA" ] || stop "$WT HEAD is not $FXSHA after the merge"
echo "=== wave3/quick2-gate fast-forwarded to $FXSHA"
AUD=AUDIT/job-model-2026-11-09/lora-quick2-heldout-2026-11-22
mkdir -p "$WT/$AUD"
cp "$LOG" "$WT/$AUD/failfirst-and-gates-a9198a53.txt"
commit_alone "AUDIT: fail-first (ba02e8de, 18cd2946) and gates at a9198a53 under mac_heavy: expected failures exactly, qd-heads tests, clippy, release build, three pytest files, scorer and driver untouched and at their pins, env pre-check 349795bb" "$AUD/failfirst-and-gates-a9198a53.txt" || stop "the gates log commit failed"
cd "$WT" || stop "cd $WT"
COMMON="--build-root /Users/bharath/Code/research/Lappi-decision/build/job-model-2026-11-09 --j4-ledger $WT/ledger/job-model-j4-2026-11-13.jsonl --j2-ledger $WT/ledger/job-model-j2-2026-11-11.jsonl --ledger $WT/ledger/job-model-lora-quick2-2026-11-19.jsonl --registration $WT/campaign/job-model-lora-quick2-preregistered.json"
[ "$(shasum -a 256 "$QH" | cut -d' ' -f1)" = "$BIN_SHA" ] || stop "the release binary changed before not-run"
step E-not-run "$QH" quick2 not-run $COMMON --set test_time --ruling "$WT/AUDIT/job-model-2026-11-09/owner-ruling-2026-11-22-quick2-heldout.md"
[ "$(rc E-not-run)" = 0 ] || stop "not-run failed"
step E-ledger-schema $PYG --rootdir "$WT" "$WT/python/tests/test_ledger_row_schema.py" -rs --deselect python/tests/test_ledger_row_schema.py::test_every_committed_ledger_parses_unchanged_and_its_chain_verifies
step E-ledger-baseline /Users/bharath/.venvs/ml/bin/python -I /private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision/a613d58d-226d-4122-860f-ca8d21e2465e/scratchpad/ledger_baseline.py "$WT"
[ "$(rc E-ledger-schema)" = 0 ] && [ "$(rc E-ledger-baseline)" = 0 ] || stop "the ledger schema test failed on the appended not-run row (left uncommitted)"
commit_alone "quick2 ledger: test_time declared not run (death 1 of 2 at the scorer's unregistered 7,200 s default, ebcad9cc; retry not taken by the 2026-11-22 ruling)" ledger/job-model-lora-quick2-2026-11-19.jsonl || stop "the not-run commit failed"
[ "$(shasum -a 256 "$QH" | cut -d' ' -f1)" = "$BIN_SHA" ] || stop "the release binary changed before the read"
echo "=== heldout test_employer start $(date -u +%FT%TZ) head=$(git -C "$WT" rev-parse HEAD) bin=$BIN_SHA"
step E-heldout "$QH" quick2 heldout $COMMON --set test_employer --j1 "$WT/campaign/job-model-preregistered.json" --adapters-dir /Users/bharath/Code/research/Lappi-decision/build/job-model-2026-11-09/lora-quick2/adapters --snapshot /Users/bharath/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B-Base/snapshots/b1485b2fa6dfa1287294f269f5fb618e03d52d7c --scorer "$WT/tools/job_lora_score.py" --python /Users/bharath/.venvs/ml/bin/python
echo "=== heldout test_employer end $(date -u +%FT%TZ)"
if [ -n "$(git -C "$WT" status --porcelain -- ledger/job-model-lora-quick2-2026-11-19.jsonl)" ]; then
  if [ "$(rc E-heldout)" = 0 ]; then M="quick2 ledger: test_employer held-out logits (three frozen adapters, MPS bf16, door cap 14,400 s per the 2026-11-22 ruling)"; else M="quick2 ledger: death row for the test_employer held-out forward (log in the scratchpad q2-all.txt, to be committed to $AUD)"; fi
  commit_alone "$M" ledger/job-model-lora-quick2-2026-11-19.jsonl || stop "the held-out ledger commit failed"
fi
[ "$(rc E-heldout)" = 0 ] || stop "the read did not complete"
step E-records "$QH" quick2 records $COMMON --set test_employer
[ "$(rc E-records)" = 0 ] || stop "records failed"
commit_alone "quick2 ledger: test_employer records joined to arm c's rows" ledger/job-model-lora-quick2-2026-11-19.jsonl || stop "the records commit failed"
step E-report "$QH" quick2 report $COMMON
[ "$(rc E-report)" = 0 ] || stop "report failed"
commit_alone "quick2 ledger: the report row (test_employer read beside arm c and arm d, one way; test_time not run)" ledger/job-model-lora-quick2-2026-11-19.jsonl || stop "the report commit failed"
step E-ledger-schema-2 $PYG --rootdir "$WT" "$WT/python/tests/test_ledger_row_schema.py" -rs --deselect python/tests/test_ledger_row_schema.py::test_every_committed_ledger_parses_unchanged_and_its_chain_verifies
step E-ledger-baseline-2 /Users/bharath/.venvs/ml/bin/python -I /private/tmp/claude-501/-Users-bharath-Code-research-Lappi-decision/a613d58d-226d-4122-860f-ca8d21e2465e/scratchpad/ledger_baseline.py "$WT"
[ "$(rc E-ledger-schema-2)" = 0 ] && [ "$(rc E-ledger-baseline-2)" = 0 ] || stop "the ledger schema test failed after the report row"
echo "=== done $(date -u +%FT%TZ)"
cp "$LOG" "$WT/$AUD/heldout-chain-a9198a53.txt"
commit_alone "AUDIT: the quick2 held-out chain log (not-run row, test_employer read, records, report) under mac_heavy" "$AUD/heldout-chain-a9198a53.txt" || { echo "=== the final log commit failed"; exit 3; }
} > "$LOG" 2>&1
exit 0
