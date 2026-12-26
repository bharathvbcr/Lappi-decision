# Delta report: ojas pin 8850840 -> 16e229f (2026-12-11)

**Approval.** The owner ordered this pin move on 2026-12-09 ("Move the Lappi pin with the patch, after building it on the Mac"). The move takes effect when the branch that carries this report is merged.

Labels: **[V]** read or run for this report, **[I]** inferred, **[U]** not checked.

## 1. The commit

`16e229fb6c12fe7fb97e198977b8b55df4500386`, the tip of branch `opt/final` in the public ojas repository at the URL in `upstream.lock.json` [V `git ls-remote`, 2026-12-11]. It is **not** that repository's `main`, which is still `8850840`: the pin names a branch tip, and it should be redone when the branch is merged if the merge makes a new commit.

* 15 commits on `8850840`; 40 files, +4091/-228 [V `git rev-list --count`, `git diff --shortstat`].
* tessl does not move (sibling checkout at `b947d31`) [V].

## 2. The delta

| crate | commits | diff |
|---|---|---|
| ojas-autograd | 3 | 2 files +618/-31 |
| ojas-core | 3 | 6 files +520/-39 |
| ojas-cpu | 1 | 1 file +1 |
| ojas-io | 5 | 3 files +541/-15 |
| ojas-model | 8 | 16 files +1534/-112 |
| ojas-qwen35 | 1 | 2 files +3 |
| ojas-simd | 1 | 2 files +322 |
| ojas-train | 1 | 3 files +537/-25 |
| ojas-data, ojas-device, ojas-kernels, ojas-metal | 0 | none |

Behaviour this repository touches:

| # | delta | effect here |
|---|---|---|
| 1 | `OpenConfig` gains a public field `base_file` (a base the caller already opened and hashed, parsed from that same handle). | Two struct literals need `base_file: None,`: `qd-train-metal/src/provider.rs` and `qd-train-metal/tests/merged_release_d17_cpu.rs`. `None` keeps the path-based open [V: both compile and their tests pass]. |
| 2 | `ojas-io` depends on `ojas-simd`: SHA-256 compresses whole blocks on the CPU's SHA instructions when they are present and agree with the portable compression on a self-check; a disagreement is reported, not silently used. | One new edge in `Cargo.lock`; no registry package added, removed or re-versioned [V `git diff Cargo.lock`]. Digests are unchanged by construction [I]; the export and merged-release tests that compare digests pass [V]. |
| 3 | A pinned base is read once into memory as it is hashed and parsed from that buffer, so the digest vouches for the parsed bytes. | Opening a base costs resident memory about the size of the file (about 4.5 GB for the 2B base) [I: from the ojas change; not measured here]. |
| 4 | Every LoRA up-projection accumulates into its base output through one tape node (`Tape::linear_acc`, `Backend::linear_accumulate`); the default backend method is the old pair of operations. | ojas pins the loss and gradient bits of a LoRA step on its tiny fixture before and after [V: the test file `ojas-model/tests/qwen35_lora_bits.rs` is in the diff; U: not run for this report]. ojas-metal is unchanged, so it takes the default [V: 0 commits]. |
| 5 | `StepProvider` gains `batch_rows` and `accumulate_batch` with defaults (one row per pass); `ojas-train`'s loop asks the provider how many rows a pass may hold; `RowBatch` is off by default. | Not set or implemented here [V: rg for `RowBatch`, `row_batch`, `batch_rows` over `crates/` finds nothing]. With the default the loop drives the provider row by row in plan order [I: ojas-train's `row_passes` test of that name; this repository's `qd-train` and `qd-train-metal` suites pass]. |
| 6 | A source sink writes each run of values in one pass. | Internal to ojas-core [I]. |
| 7 | Everything else in the 15 commits. | **Not reviewed item by item [U].** Covered by compiling and by the test run in section 3. |

## 3. How it was checked

On this branch's tree, on an Apple-silicon Mac, against a sibling ojas checkout at `16e229f` with a clean tree, cargo 1.100.0, 2026-12-11:

* `cargo check --workspace --all-targets`, then again with `--locked` after the lock edge: pass [V].
* `cargo test --locked -p qd-train-metal -p qd-train -p qd-export`: 639 passed, 0 failed, 12 ignored, across 86 test binaries [V].
* `cargo clippy --locked -p qd-train-metal --all-targets --no-deps -- -D warnings`: pass [V].
* `make pin` (`qd-pin`) against that sibling: `pin PASS: ojas is at the locked commit 16e229fb6c12fe7fb97e198977b8b55df4500386, tracked files clean`, with this report as the delta report [V].

Red on this tree and not caused by the pin (the files are untouched by this branch):

* `cargo clippy ... -D warnings` stops in `qd-prep/src/job_dedupe_audit.rs:376` (`needless_range_loop`) [V].
* `cargo fmt --check -p qd-train-metal` reports `tests/adv_lora_args.rs` [V].

Not checked:

* The same suites at the old pin on this branch (no per-test comparison was made) [U].
* The whole workspace's tests; the Python gates [U].
* Anything on a GPU from this repository: no Metal training step was run [U].
* ojas's own test suite at `16e229f` on this Mac [U].
