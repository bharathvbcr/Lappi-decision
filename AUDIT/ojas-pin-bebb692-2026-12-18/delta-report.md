# Delta report: ojas pin be1c17e -> bebb692 (2026-12-18), and the first ojas-cuda lock entry

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commits

* ojas `bebb692cece2f36fadf0b883d6c084c8e5142425`, `Merge pull request #304 from bharathvbcr/train/1218-b2`: origin/main of bharathvbcr/ojas when this lock was written [V `git log -1 origin/main`]. 142 commits after `be1c17e0` [V].
* ojas-cuda `858b3871ee107257363f675753f51145f4e53ece` (private repository), whose `OJAS_PIN` file names the same ojas commit, `bebb692c` [V `gh api .../contents/OJAS_PIN?ref=858b3871`]. `qd-pin` checks only the `ojas` key; the `ojas-cuda` entry records which ojas-cuda build pairs with this ojas.

## 2. The delta that reaches Lappi

* **tessl moved into ojas.** ojas now carries tessl in-tree at `extensions/tessl` (version 0.2.0), and `ojas-metal`, `ojas-cluster` and `ojas-qwen35` depend on that path [V their manifests at bebb692c]. tessl declares `links = "tessl"`, so a build may hold one tessl. `qd-export` and `qd-metal` named the standalone sibling `../../../tessl` (0.3.0), which cargo refuses beside the in-tree copy [V `cargo test` resolution error]. Both now name `../../../ojas/extensions/tessl`, and Cargo.lock moves tessl 0.3.0 -> 0.2.0.
* **API renames in `ojas-train::lappi`** (ojas da646a40, "break-rename API types"): `TrainConfig` -> `LappiTrainConfig`, `AdamWHyper` -> `AdamWConfig` (`ojas-core`), which gains `weight_decay`. Lappi's uses are renamed; the test-side `AdamWConfig` literals set `weight_decay: 0.0`, the value ojas's own trainer passes (`ojas-train/src/lappi/trainer.rs`, the `let hyper = AdamWConfig {` in the step) [V].

## 3. How it was checked (Linux x86_64 VM; no Metal, no CUDA)

Against a clean ojas checkout at `bebb692c`:

* `cargo metadata`: resolves with one tessl [V].
* `cargo clippy -p qd-train -p qd-train-metal -p qd-preflight -p qd-span-extract -p qd-runtime --all-targets -- -D warnings`: exit 0 [V].
* `cargo test -p qd-train -p qd-train-metal -p qd-preflight -p qd-span-extract`: every target passes except three `qd-train` targets (`trainer_loop` 6, `ft_data` 1, `shard_digest_resume` 1). The same eight tests fail at the previous pin `be1c17e0` on main [V]: ojas's loop now reports an O(1) cursor digest (shard digest, seed, epoch, cursor) where these tests expect the fold over the batches trained on. Not caused by this bump; an owner decision (see the landing PR).
* **Not run:** `qd-metal`, `qd-export` and `qd-heads` tests and the macOS halves of `qd-train-metal`/`qd-span-extract`: tessl builds only on macOS. That the in-tree tessl 0.2.0 carries every symbol `qd-metal` and `qd-export` call (`GpuRuntime::new_inference`, `infer_trace`, `tensor::gpu_copy`, `gemm::cast_f32_to_bf16_into`, `npy::read_npy`, `qwen35` layouts) is checked by grep only [I]; compile them on the Mac before relying on this pin there.
