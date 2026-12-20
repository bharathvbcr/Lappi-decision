# The one entry point for every gate in this repo.
#
# Why this file exists
# --------------------
# There is no git remote, no .github, no CI. Every gate here has always been run by
# hand, which is why they stopped being run. The repo has produced the same defect
# three times: the ledger went its whole history without a single row; `ruff>=0.6` sat
# declared in pyproject's `dev` extra and had never been installed, let alone run; and
# ruff's own isort was resolving `qd_data`/`qd_train`/`qd_wire`/`qd_label` as
# third-party, so I001 silently accepted 26 mis-grouped import blocks (3 findings
# before `[tool.ruff].src` was set, 29 after). A gate that exists only in
# configuration is not a gate.
#
# The three outcomes
# ------------------
# Matching `python/qd_train/tristate.py` and `docs/ledger-schema.md`, every gate here
# distinguishes three results, never two:
#
#   0  PASS    the gate ran and passed
#   1  FAILED  the gate ran and failed
#   3  NotRun  the gate could not run; the reason is printed
#
# A gate that cannot run NEVER reports the same result as one that ran and passed.
#
# One caveat, stated because it would otherwise be a silent lie: **GNU make collapses
# every failed recipe to its own exit status 2** (measured: a recipe ending `exit 3`
# yields `make: *** [lint] Error 3` and `$?` == 2). So `make <target>` exits 0 or 2,
# never 1 or 3. The three-way distinction survives in:
#   * each gate's printed `NotRun: <reason>` / `FAILED` line,
#   * the `RESULT:` line `make gates` prints last,
#   * the real exit status of the underlying commands, which `gates` captures itself
#     -- that is why `gates` runs the gate commands inline rather than recursing into
#     make, which would hand it 2 for both FAILED and NotRun and erase the distinction.
# `qd_train.ledger record` already returns 0/1/3 natively; call it directly if you need
# the code rather than the text.
#
# Two traps this file is written to avoid, both of which bit during its construction:
#
#  1. **Never pipe a gate's output.** `cargo test --workspace | tail -30` exits with
#     *tail's* status, so a workspace that does not compile reports success. That is
#     how this repo's currently-broken Rust build was first mis-read as green.
#  2. **Never narrow `ruff --select`.** RUF100 ("unused noqa") is evaluated against the
#     *enabled* rule set, so `--select F401,RUF100` declares every `# noqa: E402`
#     unused -- including load-bearing ones. Running that with `--fix` during this
#     lane stripped 12 live directives and took the tree from 0 E402 findings to 27.
#     The lint gate passes no `--select`. `python/tests/test_lint_gate.py` pins it.
#
# Usage:  make            # every gate, with a summary
#         make lint       # one gate
#         make help

REPO      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
VENV      ?= $(REPO)/.venv
PY        := $(VENV)/bin/python
RUFF      := $(VENV)/bin/ruff
LEDGER    := $(REPO)/ledger/runs.jsonl
# `ledger-verify` sweeps every *.jsonl here (the lead's ruling of 2026-12-04), not only $(LEDGER):
# it prints three counts (verified, legacy-unchained, broken) and names each legacy file.
LEDGER_DIR := $(REPO)/ledger
# Exit status of `qd_train.ledger verify-all` when nothing is broken or unrun but a pinned legacy
# ledger (LEGACY_UNCHAINED_LEDGERS) is present: not a pass, not a failure.
LEGACY    := 4

# The torch environment, and the launcher that borrows it without modifying it.
#
# `$(PY)` deliberately has no torch: the core gate stays fast and torch-free. The cost
# of that, measured 2026-09-20, is that **five whole modules never ran in this gate** --
# test_heads.py, test_fused_ce.py, test_byte_train.py, test_byte_decider.py and
# test_remap_torch.py, plus part of test_byte_batch.py. They are exactly the model-path
# modules, and test_heads.py is what pins the abstain-row-last layout against
# `crates/qd-runtime/src/answer.rs`.
#
# **The coverage pair could not see it.** A module-level skip collapses N tests into ONE
# skipped item, so the row read `1316/1323` -- 99.5% -- while the true denominator was
# 1407 and real coverage was 93.5%. The denominator was computed in the same environment
# that caused the shortfall, which is why it looked almost complete.
#
# `uv run --no-project` borrows the ml venv and layers pytest on top for the duration of
# the run: nothing is installed into either venv and no project dependency is added.
# Overridable so this is not pinned to one machine.
ML_VENV   ?= $(or $(QD_ML_VENV),$(HOME)/.venvs/ml)
ML_PY     := $(ML_VENV)/bin/python
UV        ?= $(or $(shell command -v uv 2>/dev/null),uv)

# The version uv.lock already resolved `ruff>=0.6` to. The standalone ruff on this host
# is a different release (0.15.20) and is NOT the gate: the gate is the locked version
# inside the project venv, so what runs is what the lockfile describes.
RUFF_PIN  := 0.16.8

NOT_RUN   := 3

TOOLCHAIN := cargo $(shell cargo --version 2>/dev/null | awk '{print $$2}' || echo absent) / CPython $(shell $(PY) -c 'import platform;print(platform.python_version())' 2>/dev/null || echo absent) (.venv) / ruff $(shell $(RUFF) --version 2>/dev/null | awk '{print $$2}' || echo absent)

# .pyc caching has produced three false mutation survivors in this repo.
export PYTHONDONTWRITEBYTECODE := 1

# --------------------------------------------------------------------------------
# Gate commands.
#
# `LINT_CMD` and the two `LEDGER_*` commands are single-line shell commands defined
# once and used twice: by their own target, and by `gates`, which needs the true
# 0/1/3 status that recursive make would destroy.
#
# The three *counted* suites are different, and the difference matters. `gates` does
# not invoke `cargo-test`, `pytest` or `torch-pytest` at all -- it runs them through
# `ledger-record`, which re-runs each one itself in order to parse its counts. So each
# counted suite has two entry points that both really execute it:
#
#   `make torch-pytest`   -> $(TORCH_PYTEST_CMD), for a person at a terminal
#   `make gates`          -> $(LEDGER_RECORD_CMD)'s --suite argument, which writes the row
#
# They were written out separately, and on 2026-09-21 they drifted: `--with datasketch`
# was added to the first and not the second, so `make torch-pytest` ran 1886 tests while
# the row from `make gates` reported 1858 under a `detail` field naming a command nobody
# had run. Neither count was wrong about its own run. The row was wrong about which run
# it was, which is worse, because the row is the only durable account.
#
# So the command is now spelled once, in a `*_RUN` variable, and both entry points are
# built from it. `python/tests/test_lint_gate.py` asserts that -- comparing argv, via
# make's own `-n` expansion -- because the comment above this one asserted the same
# property while it was false.
#
# The `*_RUN` payloads carry no quotes. `qd_train.ledger.parse_command` splits the
# recorded string with shlex and runs it as argv with no shell, so a path containing a
# space could not survive the recorder's side however the target were written; leaving
# both sides unquoted means they fail together rather than one silently differing.
# --------------------------------------------------------------------------------

# Whole repo, not just python/: stack/ and tools/ are Python too, and a gate scoped so
# it cannot fail is the defect this file closes. ruff honours .gitignore, so .venv/ and
# the sibling agent worktrees under .claude/worktrees/ are not scanned.
LINT_CMD = if [ ! -x "$(RUFF)" ]; then printf 'NotRun: lint - ruff is not installed in %s.\n' "$(VENV)"; printf "  'ruff>=0.6' IS declared in pyproject [project.optional-dependencies].dev, and\n"; printf '  uv.lock already resolves it to %s. Declared is not installed.\n' "$(RUFF_PIN)"; printf "  Install the gate:  uv pip install --python %s 'ruff==%s'\n" "$(PY)" "$(RUFF_PIN)"; printf '  This is NOT a pass: nothing was linted.\n'; exit $(NOT_RUN); fi; "$(RUFF)" check --config "$(REPO)/pyproject.toml" "$(REPO)"

# -D warnings: clippy exits 0 with any number of warnings otherwise, which is a gate
# that cannot fail.
CLIPPY_CMD = if ! command -v cargo > /dev/null 2>&1; then printf 'NotRun: clippy - cargo is not on PATH, so no Rust was examined.\n'; exit $(NOT_RUN); fi; if ! cargo clippy --version > /dev/null 2>&1; then printf 'NotRun: clippy - cargo is present but the clippy component is not installed.\n  Install it:  rustup component add clippy\n'; exit $(NOT_RUN); fi; cargo clippy --manifest-path "$(REPO)/Cargo.toml" --all-targets -- -D warnings

# One `cargo fmt --check -p` per workspace member, never `--all`: --all follows path
# dependencies into the ojas and tessl checkouts, which this repo does not format (rule 6).
# test_fmt_gate.py asserts this list equals Cargo.toml's members, so it cannot drift.
FMT_MEMBERS = qd-ast-norm qd-export qd-heads qd-lang qd-metal qd-mutate qd-preflight qd-prep qd-runtime qd-span-extract qd-train qd-train-metal
FMT_CMD = if ! command -v cargo > /dev/null 2>&1; then printf 'NotRun: fmt - cargo is not on PATH, so no Rust was examined.\n'; exit $(NOT_RUN); fi; if ! cargo fmt --version > /dev/null 2>&1; then printf 'NotRun: fmt - cargo is present but the rustfmt component is not installed.\n  Install it:  rustup component add rustfmt\n'; exit $(NOT_RUN); fi; rc=0; $(foreach m,$(FMT_MEMBERS),cargo fmt --manifest-path "$(REPO)/Cargo.toml" --check -p $(m) || rc=1;) exit $$rc

# The sibling pin: does the ojas checkout sit at the commit `upstream.lock.json` names? The
# check is `qd-pin` (crates/qd-preflight/src/pin.rs), which reads the sibling's .git with plain
# file reads and exits 0 match / 1 mismatch (both shas printed) / 3 sibling or lock unreadable.
# `../ojas` from the root is the same directory qd-train-metal's `../../../ojas` path dependency
# reaches, including from a worktree under .claude/worktrees/ (where `ojas` is a local symlink).
# Override OJAS_DIR to point it elsewhere (test_pin_gate.py points it at an empty directory).
OJAS_DIR  ?= $(REPO)/../ojas
PIN_LOCK  ?= $(REPO)/upstream.lock.json
# It also fails a sibling whose tracked files differ from HEAD (HEAD then does not pin what builds)
# and a pin with no AUDIT/ojas-pin-<sha7>-<date>/delta-report.md (a closed allowance in pin.rs lists
# the two pins that predate the convention). PIN_AUDIT is where the reports are looked up.
PIN_AUDIT ?= $(REPO)/AUDIT
PIN_CMD = if ! command -v cargo > /dev/null 2>&1; then printf 'NotRun: pin - cargo is not on PATH, so the sibling commit was not compared.\n'; exit $(NOT_RUN); fi; cargo run --quiet --manifest-path "$(REPO)/Cargo.toml" -p qd-preflight --bin qd-pin -- --lock "$(PIN_LOCK)" --sibling "$(OJAS_DIR)" --audit-dir "$(PIN_AUDIT)" --key ojas

CARGO_TEST_RUN = cargo test --manifest-path $(REPO)/Cargo.toml --workspace
CARGO_TEST_CMD = if ! command -v cargo > /dev/null 2>&1; then printf 'NotRun: cargo-test - cargo is not on PATH, so no Rust test was executed.\n'; exit $(NOT_RUN); fi; $(CARGO_TEST_RUN)

# The spec gate: every specs/NNN-* directory must pass DevCouncil's strict validator. It runs
# from the repo root because `devcouncil spec validate --all` reads specs/ relative to the cwd.
# Without the devcouncil binary it is NotRun, never PASS: no spec was examined.
SPECS_CMD = if ! command -v devcouncil > /dev/null 2>&1; then printf 'NotRun: check-specs - devcouncil is not on PATH, so no spec was validated.\n'; exit $(NOT_RUN); fi; cd "$(REPO)" && devcouncil spec validate --all --strict

# `-o addopts=` clears the `-q --strict-markers --strict-config` in pyproject. Passing
# another -q would make it -qq, which prints NO summary line -- and a green run with no
# counts is recorded by the ledger as NotRun, correctly, because a pass with no counts
# cannot be told from a suite that collected nothing.
PYTEST_RUN = $(PY) -m pytest $(REPO)/python/tests -o addopts=
PYTEST_CMD = if [ ! -x "$(PY)" ]; then printf 'NotRun: pytest - no interpreter at %s; the project venv is missing.\n' "$(PY)"; exit $(NOT_RUN); fi; if ! "$(PY)" -m pytest --version > /dev/null 2>&1; then printf 'NotRun: pytest - pytest is not installed in %s.\n' "$(VENV)"; exit $(NOT_RUN); fi; $(PYTEST_RUN)

# The same suite again, in an environment that has torch. NOT a substitute for the run
# above: that one answers "does the torch-free core still work without torch", this one
# answers "does the model path work at all". Both are real questions and the row carries
# both.
#
# A missing uv or ml venv makes this NotRun, never a pass -- the five modules would go
# back to being invisible, and invisible is what this suite exists to end.
#
# `--with datasketch` is there for a reason worth stating, because it looks like a stray
# dependency and is not. `datasketch` is declared in `[project.dependencies]` and is absent
# from the ml venv, so `test_minhash.py`'s module-level `importorskip` fired and the whole
# module -- 29 tests -- did not run here. Pytest counts a module-level skip as ONE, so this
# suite reported `1850 passed, 2 skipped` while 29 tests sat behind one of those two. The
# coverage pair in the ledger row said 1850/1852 and understated the un-run tests by 28:
# this repository's own "never present a capped sample as complete coverage", in the
# instrument built to prevent it.
#
# The tests themselves lose nothing by it -- they run in the torch-free suite, which has
# datasketch -- so this is a reporting fix rather than a coverage one. It is provisioned
# the same ephemeral way pytest and hypothesis already are; no virtualenv is modified.
# `python/tests/test_declared_dependencies.py` names the next one rather than letting it
# become another silent "1 skipped" -- and it is what caught the drift described above,
# by failing in the recorder's un-provisioned run while passing in the target's.
TORCH_PYTEST_RUN = $(UV) run --no-project --python $(ML_PY) --with pytest --with hypothesis --with datasketch python -m pytest $(REPO)/python/tests -o addopts=
TORCH_PYTEST_CMD = if ! command -v "$(UV)" > /dev/null 2>&1; then printf 'NotRun: torch-pytest - no uv at %s, so the torch suite could not be launched.\n  Override with: make UV=/path/to/uv\n  This is NOT a pass: the model-path modules were not run.\n' "$(UV)"; exit $(NOT_RUN); fi; if [ ! -x "$(ML_PY)" ]; then printf 'NotRun: torch-pytest - no interpreter at %s; the torch environment is missing.\n  Override with: make ML_VENV=/path/to/venv\n  This is NOT a pass: the model-path modules were not run.\n' "$(ML_PY)"; exit $(NOT_RUN); fi; PYTHONDONTWRITEBYTECODE=1 $(TORCH_PYTEST_RUN)

# The documented one-command path from docs/ledger-schema.md: runs each suite, writes
# one `build` row, prints the row id alone on stdout. Its own exit codes are already
# 0 / 1 / 3 with these same meanings.
#
# Only the two suites with parsers (cargo, pytest) are passed as --suite. ruff and
# clippy deliberately are not: neither prints a test summary, so run_suite would read a
# CLEAN ruff run as `not_run` (exit 0, no counts -- indistinguishable from having
# checked nothing) and a dirty one as `ran/failed`. Rather than teach the ledger a
# third parser, the lint gate is asserted inside the pytest suite itself
# (python/tests/test_lint_gate.py), where it is counted and reaches the row like any
# other test.
LEDGER_RECORD_CMD = if [ ! -x "$(PY)" ]; then printf 'NotRun: ledger-record - no interpreter at %s; no row was written.\n' "$(PY)"; exit $(NOT_RUN); fi; PYTHONPATH="$(REPO)/python" "$(PY)" -m qd_train.ledger record --ledger "$(LEDGER)" --repo "$(REPO)" --toolchain "$(TOOLCHAIN)" --suite "cargo_test_workspace=$(CARGO_TEST_RUN)" --suite "pytest_python_tests=$(PYTEST_RUN)" --suite "pytest_torch_python_tests=$(TORCH_PYTEST_RUN)"

LEDGER_VERIFY_CMD = if [ ! -x "$(PY)" ]; then printf 'NotRun: ledger-verify - no interpreter at %s; the chain was not checked.\n' "$(PY)"; exit $(NOT_RUN); fi; if [ ! -f "$(LEDGER)" ]; then printf 'NotRun: ledger-verify - no ledger at %s; there is no chain to check.\n  An absent ledger is not a verified one.\n' "$(LEDGER)"; exit $(NOT_RUN); fi; if [ ! -d "$(LEDGER_DIR)" ]; then printf 'NotRun: ledger-verify - no ledger directory at %s; there is no chain to check.\n  An absent ledger is not a verified one.\n' "$(LEDGER_DIR)"; exit $(NOT_RUN); fi; PYTHONPATH="$(REPO)/python" "$(PY)" -m qd_train.ledger verify-all --dir "$(LEDGER_DIR)"

# Unified gate runner (`qd-gate-run`) returning native tri-state exit codes (0/1/3) and
# structured JSON when `--json` is passed. `ci` runs portable checks only; `local` adds
# host-dependent checks (`pin`, `check-specs`, `torch-pytest`).
GATES_CI_CMD    = $(call qdrun,qd-gate-run) --profile ci --repo "$(REPO)" --venv "$(VENV)" --ledger "$(LEDGER)"
GATES_LOCAL_CMD = $(call qdrun,qd-gate-run) --profile local --repo "$(REPO)" --venv "$(VENV)" --ledger "$(LEDGER)" --ml-venv "$(ML_VENV)" --uv "$(UV)" --ojas-dir "$(OJAS_DIR)" --pin-lock "$(PIN_LOCK)" --pin-audit "$(PIN_AUDIT)"

# --------------------------------------------------------------------------------
# Preflight entry points: `make preflight-train` and `make preflight-release`.
#
# Each runs every check the launch needs as a subshell with its true 0/1/3 status (as `gates`
# does), tallies them and prints a summary and a `RESULT:` line. One FAILED fails the target; with
# none, one NotRun makes it NotRun (exit 3 from the recipe, 2 from GNU make). A check whose required
# argument is missing is NotRun, never PASS: the checks that take a path or a count have no default.
# `gates` is one of the checks, run through make so its own summary prints; its status is read back
# from its `RESULT:` line (make collapses 1 and 3 to 2), and a run with neither FAILED nor NotRun
# nor an explicit `RESULT: PASS` counts as FAILED. `gates` already covers orphaned `started` ledger
# rows (`qd_train.ledger verify` fails a gone one and NotRuns an unverifiable one), so there is no
# separate orphan check here.
# --------------------------------------------------------------------------------

# Branch the checkout must contain (qd-base-fresh).
BASE_INTO        ?= main

# qd-train-data automatically resolves decontam_sidecar.json and examples.jsonl from TRAIN_SHARDS
# and fails closed if either is missing; TRAIN_EXAMPLES is an optional override only.
# preflight-train arguments. TRAIN_EXAMPLES is optional. TARGET_MANIFEST defaults to the versioned
# benchmark target manifest (general, code, PR review, defect, security); TARGET_DIR optionally
# overrides where relative target JSONL files are resolved. BENCHMARK_TARGETS is optional extra
# space-separated NAME=FILE items (qd-train-data --target).
TRAIN_SHARDS      ?=
TRAIN_EXAMPLES    ?=
TARGET_MANIFEST   ?= $(REPO)/data/targets/benchmark-targets-v1.json
TARGET_DIR        ?=
BENCHMARK_TARGETS ?=
PREREG            ?=
SHARD_DIR         ?=
# Where the run trains: `mac` or `cloud`. NO default, on purpose: qd-train-data refuses
# `vani-agreed` rows (owner ruling 12, real Vani rows never leave the Mac) unless the run STATES
# `--run-target mac`, so an unstated target is passed as unstated (the flag is left off) and the
# binary refuses. Defaulting it to mac here would make this Makefile claim where a run trains.
# Any other value is passed through and is a usage error in the binary.
RUN_TARGET       ?=
# The train manifest of the TRAIN_SHARDS set, passed as `qd-train-data --manifest` only when set.
# Unset, the binary looks for <set>/../../data/pool/train.json; a set whose manifest lives elsewhere
# (a produced window manifest) then leaves the manifest tiers, mac_only among them, NotRun. Optional
# and with no default: unset is passed as unset, and NOT_RUN keeps its meaning.
TRAIN_DATA_MANIFEST ?=

# preflight-train hardware and artifact probe (`qd-preflight --require-all`).
# PREFLIGHT_ARTIFACTS and PREFLIGHT_MIN_MEMORY_GIB have no defaults: an unstated artifact
# manifest or memory budget is NotRun, never PASS. `qd-preflight` exits 2 for NotRun; we
# map 2 -> 3 (`NOT_RUN`) so the preflight tally preserves the tri-state distinction.
PREFLIGHT_ARTIFACTS      ?=
PREFLIGHT_ROOT           ?= $(REPO)
PREFLIGHT_MIN_DEVICES    ?= 1
PREFLIGHT_MIN_MEMORY_GIB ?=

# preflight-release arguments. All three are required; none has a default. The release-check step
# runs `qd-release-check check`, whose `ledger_binding` line FAILS a release whose manifest has no
# train_manifest.ledger_binding block or one that is not verified (exported without --ft-ledger),
# so an unbound release cannot pass this target
# (GAP-W7A-LEDGER-BINDING-CHECK-NOT-WIRED-INTO-PREFLIGHT-RELEASE-2026-10-18).
RELEASE_DIR      ?=
REPLAY_RESULTS   ?=
MIN_ANSWERED     ?=
# qd-release-check's `train_manifest_file` check re-hashes the release's train manifest file against
# the hash-chained ft ledger rows (`qd_export::verify_release_train_manifest`). FT_LEDGER is required
# and has no default: unset is NotRun here, never a flag silently left off. It is the ledger the release
# was exported with (`qd-export --ft-ledger`). TRAIN_MANIFEST is an optional override, passed as
# `--train-manifest` only when set: the file to check in place of the path the release records (its
# bytes must still hash to the recorded sha256).
FT_LEDGER        ?=
TRAIN_MANIFEST   ?=

# release-replay arguments (tools/release_replay.sh): RELEASE_DIR, REPLAY_RESULTS and MIN_ANSWERED
# above, plus the two below. None has a default except VAL_ROWS, which follows FT_OUT (the
# --out of the real_ft_run.py that rebuilt the split) to the file its --write-val-rows wrote:
# <FT_OUT>/data/pool/val_rows.jsonl, bound by its sidecar to that shard set. With neither set
# it stays empty (NotRun). MIN_ANSWERED is the owner's number
# (GAP-QD-RELEASE-CHECK-MIN-ANSWERED-HAS-NO-RECORD-2026-10-17). VERDICTS, CALIB_ROWS,
# CALIBRATION_REPORT and QD are optional.
FT_OUT           ?=
VAL_ROWS         ?= $(if $(FT_OUT),$(FT_OUT)/data/pool/val_rows.jsonl)
SOCKET           ?=
VERDICTS         ?=
CALIB_ROWS       ?=
CALIBRATION_REPORT ?=
QD               ?= qd
RELEASE_REPLAY_CMD = FT_LEDGER="$(FT_LEDGER)" TRAIN_MANIFEST="$(TRAIN_MANIFEST)" RELEASE_DIR="$(RELEASE_DIR)" VAL_ROWS="$(VAL_ROWS)" MIN_ANSWERED="$(MIN_ANSWERED)" REPLAY_RESULTS="$(REPLAY_RESULTS)" SOCKET="$(SOCKET)" VERDICTS="$(VERDICTS)" CALIB_ROWS="$(CALIB_ROWS)" CALIBRATION_REPORT="$(CALIBRATION_REPORT)" QD="$(QD)" QD_PYTHON="$${QD_PYTHON:-$(PY)}" bash "$(REPO)/tools/release_replay.sh"

# `$(call qdrun,<bin>)` runs one qd-preflight binary; `$(call need,<check>,<value>,<what>)` is
# NotRun when <value> is empty.
qdrun = if ! command -v cargo > /dev/null 2>&1; then printf 'NotRun: $(1) - cargo is not on PATH.\n'; exit $(NOT_RUN); fi; cargo run --quiet --manifest-path "$(REPO)/Cargo.toml" -p qd-preflight --bin $(1) --
need  = if [ -z "$(strip $(2))" ]; then printf 'NotRun: $(1) - $(3) is not set; this check has no default and did not run.\n'; exit $(NOT_RUN); fi;

TRAIN_LAUNCH_CMD   = $(call need,qd-train-launch,$(TRAINER),TRAINER) $(call need,qd-train-launch,$(TRAIN_DATA_MANIFEST),TRAIN_DATA_MANIFEST) $(call need,qd-train-launch,$(BENCHMARK_TARGETS),BENCHMARK_TARGETS) $(call need,qd-train-launch,$(PREREG),PREREG) $(call need,qd-train-launch,$(SHARD_DIR),SHARD_DIR) $(call qdrun,qd-train-launch) train --repo "$(REPO)" --trainer "$(TRAINER)" --manifest "$(strip $(TRAIN_DATA_MANIFEST))" --shard-dir "$(SHARD_DIR)" $(if $(strip $(TRAIN_EXAMPLES)),--examples "$(TRAIN_EXAMPLES)") $(if $(strip $(RUN_TARGET)),--run-target "$(strip $(RUN_TARGET))") $(foreach t,$(BENCHMARK_TARGETS),--target "$(t)") --prereg "$(PREREG)" $(if $(strip $(ATTESTATION_OUT)),--attestation-out "$(strip $(ATTESTATION_OUT))") -- $(TRAINER_CMD)

BASE_FRESH_CMD     = $(call qdrun,qd-base-fresh) --repo "$(REPO)" --into "$(BASE_INTO)"
PREFLIGHT_HW_CMD   = $(call need,qd-preflight,$(PREFLIGHT_ARTIFACTS),PREFLIGHT_ARTIFACTS) $(call need,qd-preflight,$(PREFLIGHT_MIN_MEMORY_GIB),PREFLIGHT_MIN_MEMORY_GIB) $(call qdrun,qd-preflight) --require-all --artifacts "$(PREFLIGHT_ARTIFACTS)" --root "$(PREFLIGHT_ROOT)" --min-devices "$(PREFLIGHT_MIN_DEVICES)" --min-memory-gib "$(PREFLIGHT_MIN_MEMORY_GIB)"; rc=$$?; if [ $$rc -eq 2 ]; then exit $(NOT_RUN); fi; exit $$rc
TRAIN_DATA_CMD     = $(call need,qd-train-data,$(TRAIN_SHARDS),TRAIN_SHARDS) $(call need,qd-train-data,$(TARGET_MANIFEST)$(BENCHMARK_TARGETS),TARGET_MANIFEST or BENCHMARK_TARGETS) $(call qdrun,qd-train-data) --train "$(TRAIN_SHARDS)" $(if $(strip $(TARGET_MANIFEST)),--target-manifest "$(strip $(TARGET_MANIFEST))") $(if $(strip $(TARGET_DIR)),--target-dir "$(strip $(TARGET_DIR))") $(if $(strip $(TRAIN_EXAMPLES)),--examples "$(TRAIN_EXAMPLES)") $(if $(strip $(RUN_TARGET)),--run-target "$(strip $(RUN_TARGET))") $(if $(strip $(TRAIN_DATA_MANIFEST)),--manifest "$(strip $(TRAIN_DATA_MANIFEST))") $(foreach t,$(BENCHMARK_TARGETS),--target "$(t)")
PREREG_BIND_CMD    = $(call need,qd-prereg-bind,$(PREREG),PREREG) $(call need,qd-prereg-bind,$(SHARD_DIR),SHARD_DIR) $(call qdrun,qd-prereg-bind) --prereg "$(PREREG)" --shard-dir "$(SHARD_DIR)" --repo "$(REPO)"
RELEASE_CHECK_CMD  = $(call need,qd-release-check,$(RELEASE_DIR),RELEASE_DIR) $(call need,qd-release-check,$(REPLAY_RESULTS),REPLAY_RESULTS) $(call need,qd-release-check,$(MIN_ANSWERED),MIN_ANSWERED) $(call need,qd-release-check,$(FT_LEDGER),FT_LEDGER) $(call qdrun,qd-release-check) check --release "$(RELEASE_DIR)" --results "$(REPLAY_RESULTS)" --min-answered "$(MIN_ANSWERED)" --repo "$(REPO)" --ft-ledger "$(FT_LEDGER)" $(if $(strip $(TRAIN_MANIFEST)),--train-manifest "$(TRAIN_MANIFEST)")
CITE_CMD           = $(call qdrun,qd-cite) --root "$(REPO)"

# `gates` through make: prints its summary, and its 0/1/3 is rebuilt from the RESULT: line.
GATES_VIA_MAKE_CMD = out=`mktemp`; $(MAKE) --no-print-directory -f "$(REPO)/Makefile" gates > "$$out" 2>&1; rc=$$?; cat "$$out"; if [ $$rc -eq 0 ] && grep -q '^RESULT: PASS' "$$out"; then rc=0; elif grep -q '^RESULT: NotRun' "$$out"; then rc=$(NOT_RUN); else rc=1; fi; rm -f "$$out"; exit $$rc

# The GPU digest pins. They are `#[ignore]`d GPU tests and `make gates` never runs them, which is how
# gpu_prefix_state_digest_v1_is_pinned failed on an uncommitted tree unseen
# (GAP-MAIN-UNCOMMITTED-BATCHED-DECODE-FAILS-ITS-DIGEST-PIN-2026-10-06). The tests say "run only in an
# agreed GPU window", so this is NotRun unless GPU_WINDOW=1 says one is open, and NotRun when this is
# not an Apple-silicon Mac with Metal or the Qwen3.5-2B-Base snapshot is absent. `0 passed` is
# FAILED: a filter that matches nothing must not read as a pass. Run it under tools/mac_heavy.sh.
GPU_WINDOW       ?=
GPU_SNAPSHOTS    ?= $(HOME)/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B-Base/snapshots
GPU_UNAME_S      ?= $(shell uname -s)
GPU_UNAME_M      ?= $(shell uname -m)
GPU_METAL_PROBE  ?= system_profiler SPDisplaysDataType 2> /dev/null | grep -qi metal
GPU_PIN_TESTS    := gpu_prefix_state_digest_v1_is_pinned
GPU_PINS_CMD = if [ "$(GPU_WINDOW)" != 1 ]; then printf 'NotRun: gpu-pins - no GPU window declared (set GPU_WINDOW=1 in an agreed window); the digest pins were not run.\n'; exit $(NOT_RUN); fi; if [ "$(GPU_UNAME_S)" != Darwin ] || [ "$(GPU_UNAME_M)" != arm64 ]; then printf 'NotRun: gpu-pins - this host is %s/%s, not Apple-silicon macOS, so no Metal GPU is usable.\n' "$(GPU_UNAME_S)" "$(GPU_UNAME_M)"; exit $(NOT_RUN); fi; if ! ( $(GPU_METAL_PROBE) ); then printf 'NotRun: gpu-pins - no Metal GPU was found on this host.\n'; exit $(NOT_RUN); fi; if ! ls "$(GPU_SNAPSHOTS)"/*/config.json > /dev/null 2>&1; then printf 'NotRun: gpu-pins - no Qwen3.5-2B-Base snapshot under %s.\n' "$(GPU_SNAPSHOTS)"; exit $(NOT_RUN); fi; if ! command -v cargo > /dev/null 2>&1; then printf 'NotRun: gpu-pins - cargo is not on PATH.\n'; exit $(NOT_RUN); fi; out=`mktemp`; cargo test --release --manifest-path "$(REPO)/Cargo.toml" -p qd-metal --test gpu $(GPU_PIN_TESTS) -- --ignored --exact --test-threads=1 > "$$out" 2>&1; rc=$$?; cat "$$out"; if [ $$rc -eq 0 ] && ! grep -q 'test result: ok. 1 passed' "$$out"; then printf 'FAILED: gpu-pins - cargo exited 0 but the digest pin test did not report 1 passed.\n'; rc=1; fi; rm -f "$$out"; exit $$rc

# Shared tally: `rec <name> <rc>` appends one summary row and sets fail/notrun.
PREFLIGHT_REC = rec() { if [ $$2 -eq 0 ]; then printf '  %-18s PASS\n' "$$1" >> "$$tally"; elif [ $$2 -eq $(NOT_RUN) ]; then notrun=1; printf '  %-18s NotRun\n' "$$1" >> "$$tally"; else fail=1; printf '  %-18s FAILED (exit %s)\n' "$$1" "$$2" >> "$$tally"; fi; };
# `$(call preflight_summary,<label>)`: the summary, the RESULT: line and the exit status.
preflight_summary = printf '\n======== $(1) summary ========\n'; cat "$$tally"; rm -f "$$tally"; if [ $$fail -ne 0 ]; then printf '\nRESULT: FAILED - at least one check ran and failed.\n'; exit 1; elif [ $$notrun -ne 0 ]; then printf '\nRESULT: NotRun - nothing failed, but a check could not run.\n'; printf 'This is not a pass. An unexamined check is not a clean one.\n'; exit $(NOT_RUN); fi; printf '\nRESULT: PASS - every check ran and passed.\n'

gpu-pins:
	@$(GPU_PINS_CMD)

preflight-hw:
	@$(PREFLIGHT_HW_CMD)

preflight-train:
	@tally=`mktemp`; fail=0; notrun=0; $(PREFLIGHT_REC) \
	for t in gates base-fresh preflight-hw train-data prereg-bind; do \
	  printf '\n======== %s ========\n' "$$t"; \
	  case "$$t" in \
	    gates)        ( $(GATES_VIA_MAKE_CMD) ); rc=$$? ;; \
	    base-fresh)   ( $(BASE_FRESH_CMD) );     rc=$$? ;; \
	    preflight-hw) ( $(PREFLIGHT_HW_CMD) );   rc=$$? ;; \
	    train-data)   ( $(TRAIN_DATA_CMD) );     rc=$$? ;; \
	    prereg-bind)  ( $(PREREG_BIND_CMD) );    rc=$$? ;; \
	  esac; \
	  rec "$$t" "$$rc"; \
	done; \
	$(call preflight_summary,preflight-train)

# Run before preflight-release: writes REPLAY_RESULTS, which preflight-release's release-check reads.
release-replay:
	@$(RELEASE_REPLAY_CMD)

preflight-release:
	@tally=`mktemp`; fail=0; notrun=0; $(PREFLIGHT_REC) \
	for t in gates base-fresh release-check cite gpu-pins; do \
	  printf '\n======== %s ========\n' "$$t"; \
	  case "$$t" in \
	    gates)         ( $(GATES_VIA_MAKE_CMD) ); rc=$$? ;; \
	    base-fresh)    ( $(BASE_FRESH_CMD) );     rc=$$? ;; \
	    release-check) ( $(RELEASE_CHECK_CMD) );  rc=$$? ;; \
	    cite)          ( $(CITE_CMD) );           rc=$$? ;; \
	    gpu-pins)      ( $(GPU_PINS_CMD) );       rc=$$? ;; \
	  esac; \
	  rec "$$t" "$$rc"; \
	done; \
	$(call preflight_summary,preflight-release)

train-launch:
	@$(TRAIN_LAUNCH_CMD)

.PHONY: all gates gates-ci gates-local train-launch help lint clippy fmt pin check-specs cargo-test pytest torch-pytest ledger-record ledger-verify gpu-pins preflight-hw preflight-train preflight-release release-replay

all: gates

help:
	@echo 'Gate exit codes: 0 PASS, 1 FAILED, 3 NotRun.'
	@echo 'GNU make collapses any failure to 2, so `make X` gives 0 or 2; read the'
	@echo 'printed NotRun:/FAILED lines, or the RESULT: line from `make gates`, or'
	@echo 'invoke `qd-gate-run` directly for native 0/1/3 exit codes and JSON output.'
	@echo ''
	@echo '  gates          every gate below, with a summary; the default'
	@echo '  gates-ci       portable CI profile via qd-gate-run --profile ci'
	@echo '  gates-local    full local profile via qd-gate-run --profile local (adds pin, check-specs, torch-pytest)'
	@echo '  lint           ruff over the whole repo, full configured rule set'
	@echo '  clippy         cargo clippy --all-targets, warnings denied'
	@echo '  fmt            cargo fmt --check, each workspace member (never --all)'
	@echo '  pin            ojas checkout is at the commit upstream.lock.json pins (exit 0/1/3)'
	@echo '  check-specs    devcouncil spec validate --all --strict over specs/NNN-*'
	@echo '  cargo-test     cargo test --workspace'
	@echo '  pytest         pytest with counts (torch-free venv)'
	@echo '  torch-pytest   the same suite where torch exists; +89 model-path tests'
	@echo '  ledger-record  run the counted suites, append one `build` row, print its id'
	@echo '  ledger-verify  recompute the ledger hash chain'
	@echo '  gpu-pins       the #[ignore]d GPU digest-pin tests; NotRun without GPU_WINDOW=1, Metal and the snapshot'
	@echo '  preflight-hw       hardware and artifact probe via qd-preflight --require-all'
	@echo '                     needs PREFLIGHT_ARTIFACTS PREFLIGHT_MIN_MEMORY_GIB (PREFLIGHT_ROOT, PREFLIGHT_MIN_DEVICES optional)'
	@echo '  preflight-train    before a training run: gates, qd-base-fresh, qd-preflight, qd-train-data, qd-prereg-bind'
	@echo '                     needs PREFLIGHT_ARTIFACTS PREFLIGHT_MIN_MEMORY_GIB TRAIN_SHARDS PREREG SHARD_DIR (TARGET_MANIFEST defaults to data/targets/benchmark-targets-v1.json; TARGET_DIR, BENCHMARK_TARGETS, TRAIN_EXAMPLES, BASE_INTO optional); RUN_TARGET=mac|cloud has no default and vani-agreed rows need mac'
	@echo '  train-launch       unified fail-closed launcher (qd-train-launch): runs qd-preflight, qd-train-data, byte-level qd-prereg-bind, emits attestation, and spawns TRAINER_CMD'
	@echo '                     needs TRAINER TRAIN_SHARDS BENCHMARK_TARGETS PREREG SHARD_DIR TRAINER_CMD (TRAIN_DATA_MANIFEST, RUN_TARGET, ATTESTATION_OUT optional)'
	@echo '  preflight-release  before a release: gates, qd-base-fresh, qd-release-check, qd-cite, gpu-pins'
	@echo '                     needs RELEASE_DIR REPLAY_RESULTS MIN_ANSWERED (no defaults; BASE_INTO optional)'
	@echo '  release-replay     build requests from the release + val rows, replay through the socket, check; writes REPLAY_RESULTS'
	@echo '                     needs RELEASE_DIR VAL_ROWS (or FT_OUT: <FT_OUT>/data/pool/val_rows.jsonl) MIN_ANSWERED REPLAY_RESULTS SOCKET; run it before preflight-release'
	@echo '  A preflight target with a missing argument is NotRun, never PASS. FAILED outranks NotRun.'

lint:
	@$(LINT_CMD)

clippy:
	@$(CLIPPY_CMD)

pin:
	@$(PIN_CMD)

check-specs:
	@$(SPECS_CMD)

fmt:
	@$(FMT_CMD)

cargo-test:
	@$(CARGO_TEST_CMD)

pytest:
	@$(PYTEST_CMD)

torch-pytest:
	@$(TORCH_PYTEST_CMD)

ledger-record:
	@$(LEDGER_RECORD_CMD)

ledger-verify:
	@$(LEDGER_VERIFY_CMD)

gates-ci:
	@$(GATES_CI_CMD)

gates-local:
	@$(GATES_LOCAL_CMD)

# --------------------------------------------------------------------------------
# The aggregate.
#
# Runs every gate even after one fails -- a run that stops at the first red tells you
# about one gate, and this file exists because nobody knew the state of any of them.
# Each gate runs in its own subshell so its true 0/1/3 status is observable here.
# --------------------------------------------------------------------------------
gates:
	@tally=`mktemp`; fail=0; notrun=0; \
	for t in lint clippy fmt pin check-specs ledger-record ledger-verify; do \
	  printf '\n======== %s ========\n' "$$t"; \
	  case "$$t" in \
	    lint)          ( $(LINT_CMD) );          rc=$$? ;; \
	    clippy)        ( $(CLIPPY_CMD) );        rc=$$? ;; \
	    fmt)           ( $(FMT_CMD) );           rc=$$? ;; \
	    pin)           ( $(PIN_CMD) );           rc=$$? ;; \
	    check-specs)   ( $(SPECS_CMD) );         rc=$$? ;; \
	    ledger-record) ( $(LEDGER_RECORD_CMD) ); rc=$$? ;; \
	    ledger-verify) ( $(LEDGER_VERIFY_CMD) ); rc=$$? ;; \
	  esac; \
	  if [ $$rc -eq 0 ]; then \
	    printf '  %-15s PASS\n' "$$t" >> "$$tally"; \
	  elif [ "$$t" = ledger-verify ] && [ $$rc -eq $(LEGACY) ]; then \
	    notrun=1; printf '  %-15s LEGACY-UNCHAINED (listed above; not chain-verified, not a pass)\n' "$$t" >> "$$tally"; \
	  elif [ $$rc -eq $(NOT_RUN) ]; then \
	    notrun=1; printf '  %-15s NotRun\n' "$$t" >> "$$tally"; \
	  else \
	    fail=1; printf '  %-15s FAILED (exit %s)\n' "$$t" "$$rc" >> "$$tally"; \
	  fi; \
	done; \
	printf '\n======== gate summary ========\n'; cat "$$tally"; rm -f "$$tally"; \
	if [ $$fail -ne 0 ]; then \
	  printf '\nRESULT: FAILED - at least one gate ran and failed.\n'; exit 1; \
	elif [ $$notrun -ne 0 ]; then \
	  printf '\nRESULT: NotRun - nothing failed, but a gate could not run or a ledger is legacy (not chain-verified).\n'; \
	  printf 'This is not a pass. An unexamined gate is not a clean one.\n'; \
	  exit $(NOT_RUN); \
	fi; \
	printf '\nRESULT: PASS - every gate ran and passed.\n'
