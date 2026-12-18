# Delta report: ojas pin be1c17e -> 4c361c1 (2026-12-18)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

ojas `4c361c1ee5205f0e4af3504c32ec6cdfa2ce646e`, `Merge pull request #311 from bharathvbcr/train/1218-d`: origin/main of bharathvbcr/ojas when this lock was written [V `git log -1 origin/main`], and the commit ojas-cuda's next `OJAS_PIN` names (lane C). The lock does not name ojas-cuda: ojas-cuda pins Lappi (`LAPPI_PIN`), and a Lappi lock on ojas-cuda would make the two pins a cycle.

## 2. The delta that reaches Lappi

* **tessl moved into ojas.** ojas carries tessl in-tree at `extensions/tessl` (0.2.0); `ojas-metal`, `ojas-cluster` and `ojas-qwen35` depend on that path [V their manifests]. tessl declares `links = "tessl"`, so a build may hold one tessl, and cargo refused the standalone `../../../tessl` (0.3.0) that `qd-export` and `qd-metal` named beside it [V]. Both now name `../../../ojas/extensions/tessl`; Cargo.lock moves tessl 0.3.0 -> 0.2.0.
* **Renames in `ojas-train::lappi`** (ojas da646a40): `TrainConfig` -> `LappiTrainConfig`, `AdamWHyper` -> `AdamWConfig` (`ojas-core`), which gains `weight_decay`. Lappi's uses are renamed; the test-side literals set `weight_decay: 0.0`, the value ojas's own trainer passes [V].
* **shard_digest is mandatory** for checkpointed or resumed runs (ojas 26f027f9: `Refused("checkpointed or resumed runs require a non-empty objective shard_digest")` [V]). `trainer_loop`'s toy objective binds a fixed digest; `shard_digest_resume` (Lappi PR #16) now passes [V].

## 3. How it was checked (Linux x86_64 VM; no Metal, no CUDA)

Against a clean ojas checkout at `4c361c1e`:

* `make pin`: PASS [V].
* `cargo clippy` (-D warnings) of qd-train, qd-train-metal, qd-preflight, qd-span-extract, qd-runtime `--all-targets` and qd-export `--lib --bins` (with the ported `checkpoint_export` / `lora_merge`): exit 0 [V].
* `cargo test -p qd-train`: every target passes except `trainer_loop` (6) and `ft_data` (1). The same seven fail at the previous pin on main [V]: ojas's loop reports an O(1) cursor digest where these tests expect the fold over the batches trained on. Not caused by this bump; an owner decision.
* **Not run:** `qd-metal`, `qd-export` and `qd-heads` tests and the macOS halves of `qd-train-metal`/`qd-span-extract` (tessl builds only on macOS). That in-tree tessl 0.2.0 carries every symbol `qd-metal`/`qd-export` call is checked by grep only [I]; compile them on the Mac before relying on this pin there.
