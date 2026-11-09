# Handoff: ojas-span-extract, 2026-11-08

## What was asked

The owner wants ojas, not PyTorch, for Lappi's model work ("use ojas for everything"), then said "Build all that's needed" for the first step: the span-feature extraction that `AUDIT/wsp-span-head-2026-11-08/extract.py` ran as a PyTorch MPS fp32 forward. The scope is that extraction path. It does not include porting `qd-train-metal` to `TapeStepProvider`: that is lane wA's separate card (`HANDOFF/wa-ojas-switch-2026-11-08.md`).

## What was built (uncommitted at the time of writing)

* **`crates/qd-span-extract`** (new workspace member, Rust). The bin is `qd-span-extract`:
  * `extract` reads the rows of a torch reference cache through qd-train's shard door, so rule 3 applies. It runs the v0.1 averaged tower on ojas-model's `forward_hidden` over ojas-metal: F32 linears and table, widened exactly from the file's bf16, the same dtype extract.py used. It then gathers the final-norm rows at each row's query and distinct line starts, and decodes A0 (the shipped head) and A1 (seed 1's head, each tensor digest checked against its checkpoint JSON). The output is extract.py's cache layout (`layout.json`, `hq.f32`, `cand.f32`, `rows.jsonl`), so `score.py` reads it unchanged. A pass is resumable.
  * `compare` judges an ojas cache against a torch cache under the thresholds of `AUDIT/ojas-span-extract-2026-11-08/parity-preregistered.json`. That file was written before the tool had compiled. The thresholds are read from it, never from the command line.
  * The modules are `plan` (a port of span_refit_extract's 256-step width planner), `cache`, `heads`, `compare`, `tower` and `extract`. The last two are macOS only.
* **qd-train:**
  * `ft_data::read_span_head`: the span head read by name from a file that holds other tensors. `load_span_head` is now that function behind its exactly-four-tensors check.
  * `remap`: moved from qd-train-metal, which re-exports it, so a crate that cannot build that trainer can make the identity-remap check. Its test moved with it to `crates/qd-train/tests/remap.rs`.
* **From the earlier MPS-creep task, in the same uncommitted tree:**
  * `tools/span_refit_extract.py` now pads batch widths to steps of 256.
  * New test: `python/tests/test_span_refit_extract_batches.py`.
  * New probe script: `AUDIT/wsp-span-head-2026-11-08/mps_footprint_probe.py`.
  * `gaps.jsonl` gains 4 lines this session.

## Verification status

No ledger row was written. Every figure below is **diagnostic**: it comes from the files named, which are copied into `AUDIT/ojas-span-extract-2026-11-08/`. The run is forward-only and quick, and it promotes nothing.

**Build and tests (CPU), all exit 0:**

* `cargo test -p qd-train -p qd-span-extract` (log `build/ojas-span-extract-verify.log`): every test target passed, with 0 failures. That log's job exited 101, but the failure was the clippy step after the tests, at `lora_init.rs:146` (below).
  * New: `head_init::the_head_reads_by_name_from_a_file_that_holds_more`. It does not compile on HEAD, where `read_span_head` does not exist, and on HEAD `load_span_head` refuses a file that also holds a tower tensor.
  * Moved: `remap` (3 tests).
  * The crate's 12 unit tests: planner, cache round-trip and resume, head decode, compare tri-state.
* `cargo clippy -p qd-span-extract --all-targets --no-deps -- -D warnings`: clean.
  * Clippy over qd-train fails on a pre-existing `collapsible_if` at `crates/qd-train/src/lora_init.rs:146`, a file this lane did not touch. It was left alone.
* rustfmt is clean on every file this lane wrote.
* `Cargo.lock` gains only the path crates `ojas-metal` and `qd-span-extract`. No registry crate is added.

**GPU parity against the torch MPS cache.** Pre-registration: `AUDIT/ojas-span-extract-2026-11-08/parity-preregistered.json`, sha256 `075e2165…`, written before the tool compiled. Built at ojas `dd41efd` and tessl `e5b4f4b`, both clean, from Lappi `61549f6` with this lane's uncommitted edits. Every pre-registered check passed on both runs:

| run | rows | identity | decode port, A0 / A1 | per-row relative L2: median / p99 / max | max abs element diff | top agreement, A0 / A1 | report |
|---|---|---|---|---|---|---|---|
| val, `--limit 150` (strided) | 150 | pass | 1.0 / 1.0 (7,243 rows) | 1.46e-6 / 1.77e-6 / 2.49e-6 | 1.9e-5 | 1.0 / 1.0 | `val-l150-compare.json` (sha256 `e7200fc2…`) |
| **val, full** | **7,243** | pass | 1.0 / 1.0 | 1.46e-6 / 1.85e-6 / 2.58e-6 | 2.3e-5 | 1.0 / 1.0 | `val-compare.json` (sha256 `8e00157e…`) |

The feature bound was 1e-3, so the worst row sits about 400 times under it.

How to read these numbers:

* **The tightness is measured, but its cause was not investigated.** A per-row relative L2 near 1.5e-6 through 24 layers is closer than two independent fp32 stacks usually land. Two things are established:
  * The two caches are separate files, written by separate programs. The ojas cache was written by `target/release/qd-span-extract` through `MetalBackend::new`, which refuses with no device.
  * A control comparison of the torch cache against itself gives exactly 0 (`torch-self-compare.json`; its verdict is `not_run` because no heads were passed). So `compare` is not reading one file twice.

  No dispatch count or device-side marker was recorded, and why the two Metal stacks agree this closely was not looked into.
* **The decode-port check covers less than the pre-registration says.** Its wording says it "isolates the head and decode port from the tower". What it actually checks is the scoring arithmetic and the argmax on cached vectors: `compare::cached_plan` always gives the query its own slot. The real plan layout, in which a query that is itself a line start shares that row, is covered by `tower_decisions`, because those tops come from the extraction's real `SpanRowPlan`s. The pre-registration was not edited after the results.

**Memory on the full val pass** (`/usr/bin/time -l` and a once-a-minute `footprint` sample in `val-full-footprint.log`):

* Peak phys_footprint was 15.2 GB, reached at the load: the host F32 staging copy plus the device copy.
* Through the 434 batches it sat at 10–11 GB in all 43 samples, with no growth.
* Wall time: 2,560 s for 7,243 rows. Tower load: 8 s.
* `time -l`'s maximum resident set was 8.96 GB on the 150-row run and 5.78 GB on the full run, while peak footprint was 15.2 GB on both. RSS leaves out pages that macOS has compressed or that live as Metal memory, so the two RSS figures are not a memory result. Why they differ was not investigated.
* For contrast, the PyTorch MPS pass needed 6 resumed passes to finish this set (GAP-WSP-MPS-FOOTPRINT-CREEP-UNDER-MAC-HEAVY-2026-11-08). A like-for-like wall-clock comparison was not measured.

**Not run, and why:**

* **Widths above 1,024 were not exercised on ojas.** The longest val span row is 1,015 tokens, so the widest padded batch was 1,024. Rows up to 2,084 tokens (padded 2,304) exist only in the train dose set. The door refuses the train shards: the manifest beside them (`build/w2d-out-chain11-eaac82e0/data/pool/train.json`) is snapshot `7f85d898…`, while the v6 train shards were written from `1d33e7da…`. No manifest for `1d33e7da…` was found under `build/`, `AUDIT/`, `ledger/` or `campaign/`. Finding it, or rebuilding it, is the next step for train-split parity.
* `qd-train-metal` was not built. It is red at live ojas, which is wA's port card.
* `score.py` was not run on the ojas cache. It reads the same layout, but no campaign question asked for it.

**Door admission.** Both v6 data-snapshot manifests are `not_run`: a near-duplicate search hit its bound. The parity runs admitted them deliberately with `--allow-not-run-snapshot`. The admission and the door's recorded `NotRun` are in each cache's `layout.json` identity (`snapshot_admission`). extract.py never made this check: GAP-V6-SNAPSHOT-NOT-RUN-READ-WITHOUT-THE-DOOR-2026-11-08.

## First command for the next lane

```bash
MAC_HEAVY_MAX_WAIT_S=28800 bash tools/mac_heavy.sh ojas-span-val target/release/qd-span-extract extract --prereg campaign/wsp-span-head-preregistered.json --split val --reference build/wsp-span-head-2026-11-08/val --out build/ojas-span-extract-2026-11-08/val --manifest build/w2d-out-chain11-eaac82e0/data/pool/val.json --qd-data build/wsp-span-head-2026-11-08/qd_data-pin/python/qd_data --config /Users/bharath/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B-Base/snapshots/b1485b2fa6dfa1287294f269f5fb618e03d52d7c/config.json --allow-not-run-snapshot
```

This resumes, or no-ops when the cache is complete. Then run `qd-span-extract compare --ours … --theirs build/wsp-span-head-2026-11-08/val --parity-prereg AUDIT/ojas-span-extract-2026-11-08/parity-preregistered.json --heads-prereg campaign/wsp-span-head-preregistered.json --out <report>`.

## Open

* `GAP-OJAS-SPAN-EXTRACT-BUILDS-AT-LIVE-OJAS-NOT-THE-PIN-2026-11-08`: the crate builds against the live ojas `dd41efd` and the live tessl. `upstream.lock.json` still says `4123dfbe`, and the crate does not build there. The pin bump is the owner's call.
* `GAP-DEVMAP-OJAS-INDEX-MALFORMED-2026-11-08`: ojas's DevMap index is corrupt, so no ojas symbol in this lane is graph-confirmed.
* `GAP-V6-SNAPSHOT-NOT-RUN-READ-WITHOUT-THE-DOOR-2026-11-08`: both v6 manifests are `not_run`. The wsp caches and ledger rows were extracted without the door ever checking. Whether the v6 sets may decide anything is the owner's call.
* The manifest for the v6 train snapshot `1d33e7da…` is missing, which blocks ojas parity at widths 1,025–2,304.
* The `git mv` of `remap.rs` and its test is staged in the shared index. Nothing else is staged, and nothing is committed.
