# J5 Colab environment and dispatch probe, 2026-11-19

**A probe, not a ledger row; it promotes nothing and reads no row.** No Vani row, export, val or held-out
line left the Mac. Uploaded: a `git archive` of `j5/integrate` at 10ff29eb (tools/, python/, stack/,
pyproject.toml, the J5 and v1 registrations) plus `j5_env_probe.py` (tar sha256 9dce4060...).

- Runtime: Colab A100-SXM4-40GB (`gpu-a100-s-usw4b0`), colab CLI 0.7.5, one session, stopped after.
- Environment: `tools/j5_colab_setup.sh` (stack/train.lock in a Python 3.12.3 uv venv, installed with
  `--override stack/train.override.in`). PIN CHECK OK: torch 2.10.0+cu128 (CUDA 12.8), transformers
  5.17.0, flash-linear-attention 0.5.2, fla-core 0.5.2, causal-conv1d 1.7.0, triton 3.7.1,
  safetensors 0.8.0, numpy 2.5.2; torch imported from inside the venv. `setup.log` here.
- Base: Qwen/Qwen3.5-2B-Base at b1485b2f, downloaded anonymously (no HF token on the VM);
  safetensors sha256 928acbf1... equals the registration's pin.
- Kernels, read by `job_lora_run.load_base` (which refuses the torch reference on CUDA) and by
  `backbone.linear_attention_kernels`: chunk_gated_delta_rule -> fla.ops.gated_delta_rule.chunk;
  recurrent -> fla fused_recurrent; causal_conv1d_fn/update -> causal_conv1d_interface. This is the
  binding transformers dispatches through; the probe did not profile the kernel launch itself.
- One no-grad forward of 2,048 random ids: finite; 46.8 s including first-call Triton compile and
  autotune, so it is not a throughput figure.

Failures on the way, all recorded:
1. TLS `WRONG_VERSION_NUMBER` from the runtime proxy of an `euw4a0` A100 (upload and exec); a
   `usc1b0` and a `usw4b0` A100 worked. Regional, not the CLI version.
2. `uv pip install -r train.lock` without the override is unsatisfiable (torch 2.10.0+cu128 declares
   triton==3.6.0; the lock pins 3.7.1 by stack/train.override.in). Fixed in 10ff29eb.
3. `colab exec` fails after 30 s without output unless `--timeout` is raised.
4. The registration's parenthetical said torch 2.11.0; the lock pins 2.10.0
   (amendment_2026_11_19_env_pin_and_parity_input, 188f9a33).

Driver tests after the parity-floor scope (1ece6394, 4b0533f6; tar a65e45ef...): a fresh A100
(`j5-pt3-0`), the same setup (PIN CHECK OK), `pytest python/tests/test_job_lora_run.py`: 47 passed,
2 skipped (`pytest-pinned-env-parity-scope.txt`); session stopped after the log was downloaded.
That the new parity test fails on the code before 1ece6394 is read from the code (it asserts a
refusal the old `check_config` did not have), not run.

Mac verification under tools/mac_heavy.sh (the lock granted 11:36Z after 8,260 s of load wait):
- at e3618c81 (`mac-verify-e3618c81.txt`): the door tests fail 9 of 26 on the pre-door code
  (wt-j5-before at baf730a9, RC 101) and pass on j5/integrate; qd-preflight all pass; the release
  build of qd-heads and qd-preflight passes; the driver pytest in the Mac ml venv passes (49);
  qd-heads j5_export failed 1 of 22: the new parity-floor case reused another case's scratch dir
  name and the two clobbered each other in parallel.
- at 2edfec4b (`mac-verify-2edfec4b.txt`), after renaming it: qd-heads all pass (j5_export 22 of
  22) and the release build passes. Cargo.lock gains only qd-heads -> qd-preflight (a workspace
  crate; no package added).

Cost: the Colab meter is shared with another agent's three G4 sessions (30.15 units/h while this ran),
so this probe's own units are not separable from the balance (2,397.01 -> 2,391.85 over the probe).
