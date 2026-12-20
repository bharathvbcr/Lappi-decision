#!/bin/bash
# Run ON the Colab VM (not on the Mac): build the J5 quick arm's pinned training environment.
#
#   bash tools/j5_colab_setup.sh [VENV_DIR]        (VENV_DIR defaults to /content/j5-venv)
#
# The environment is stack/train.lock, installed the way stack/Containerfile installs it (that file
# is the documented recipe): a Python 3.12 uv venv, every pin except causal-conv1d first, then
# causal-conv1d with --no-build-isolation so its setup.py sees the torch that is actually installed
# and downloads the matching prebuilt wheel instead of invoking nvcc (stack/README.md section 4a).
# The lock was compiled by:
#   uv pip compile stack/train.in --override stack/train.override.in --python-platform x86_64-manylinux_2_28 --python-version 3.12 --emit-index-url
# so it carries its own --index-url / --extra-index-url (torch comes from the cu128 index).
#
# There is NO fallback: a pin that does not install, or a torch that is not the lock's, stops the
# script (set -e plus the checks below). Colab's own torch is never used. The venv is not "system
# site packages"; the version check asserts that torch is imported from inside the venv.
#
# Expected pins (read from the lock, not typed here): torch, transformers, flash-linear-attention,
# fla-core, causal-conv1d, triton, safetensors, numpy.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
LOCK="$REPO/stack/train.lock"
VENV="${1:-/content/j5-venv}"
UV_VERSION="0.11.28"   # stack/Containerfile's pin

fail() { echo "j5_colab_setup: FAIL: $*" >&2; exit 1; }

[ -f "$LOCK" ] || fail "$LOCK is missing: upload stack/ with the code"
[ "$(uname -m)" = "x86_64" ] || fail "uname -m is $(uname -m): train.lock is resolved for x86_64-manylinux_2_28"
command -v nvidia-smi >/dev/null 2>&1 || fail "no nvidia-smi: this must run on a GPU runtime"

# uv itself is the only thing taken from outside the lock, at the version the Containerfile uses.
if ! command -v uv >/dev/null 2>&1 || [ "$(uv --version | awk '{print $2}')" != "$UV_VERSION" ]; then
  python3 -m pip install --quiet "uv==$UV_VERSION" || fail "could not install uv==$UV_VERSION"
fi
[ "$(uv --version | awk '{print $2}')" = "$UV_VERSION" ] || fail "uv is not $UV_VERSION"

rm -rf "$VENV"
uv venv --python 3.12 "$VENV" || fail "uv could not create a Python 3.12 venv"
PY="$VENV/bin/python"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' || fail "venv python is not 3.12"

# Every pin except causal-conv1d (an sdist that introspects the installed torch).
NOCC="$(mktemp)"
grep -v '^causal-conv1d==' "$LOCK" > "$NOCC"
export MAX_JOBS=4   # bounds a source build's parallel nvcc jobs, as the Containerfile does
# The lock was compiled with --override stack/train.override.in (triton 3.7.1 over torch's declared
# ==3.6.0; the file records the measured reason), so installing it needs the same override, or uv
# reports torch's triton equality and the lock's triton pin as unsatisfiable (measured 2026-11-19
# on a Colab A100: "torch==2.10.0+cu128 depends on triton==3.6.0 ... you require triton==3.7.1").
OVR="$REPO/stack/train.override.in"
[ -f "$OVR" ] || fail "$OVR is missing: upload stack/ with the code"
uv pip install --python "$PY" --override "$OVR" -r "$NOCC" || fail "the lock's pins did not install (no fallback to Colab's torch)"
uv pip install --python "$PY" --override "$OVR" --no-build-isolation "causal-conv1d==$(sed -n 's/^causal-conv1d==\([^ ]*\).*/\1/p' "$LOCK")" \
  || fail "causal-conv1d did not install (a prebuilt wheel was expected for this torch; see stack/README.md 4a)"
rm -f "$NOCC"

# Assert every pin the run depends on, torch's location, and the GPU, then print them.
"$PY" - "$LOCK" <<'PYEOF'
import importlib.metadata as md
import re
import sys

lock = open(sys.argv[1], encoding="utf-8").read()
want = dict(re.findall(r"^([A-Za-z0-9_.\-]+)==([^\s]+)", lock, flags=re.M))
bad = []
for pkg in ("torch", "transformers", "flash-linear-attention", "fla-core", "causal-conv1d", "triton",
            "safetensors", "numpy"):
    if pkg not in want:
        bad.append(f"{pkg}: not pinned in the lock")
        continue
    try:
        have = md.version(pkg)
    except md.PackageNotFoundError:
        bad.append(f"{pkg}: not installed (lock {want[pkg]})")
        continue
    print(f"{pkg}=={have}  (lock {want[pkg]})")
    if have != want[pkg]:
        bad.append(f"{pkg}: installed {have}, lock {want[pkg]}")
import torch

print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| available", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no gpu")
print("torch from", torch.__file__)
if not torch.__file__.startswith(sys.prefix):
    bad.append(f"torch is imported from {torch.__file__}, outside the venv {sys.prefix}")
if not torch.cuda.is_available():
    bad.append("torch.cuda.is_available() is False")
import fla  # noqa: F401  (the GDN fast path's package must import)
import causal_conv1d  # noqa: F401
if bad:
    print("PIN CHECK FAILED:\n  " + "\n  ".join(bad), file=sys.stderr)
    sys.exit(1)
print("PIN CHECK OK")
PYEOF

echo "j5_colab_setup: OK. venv $VENV. Next: qd-train-launch train --trainer job_lora_run ... -- $PY tools/job_lora_run.py --mode smoke-parity ..."
