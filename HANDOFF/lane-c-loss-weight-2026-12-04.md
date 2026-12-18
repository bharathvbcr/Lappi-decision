# Lane C: per-row loss_weight and the noul row (2026-12-04, ruling D4)

Branch `lane-c/loss-weight` (worktree `build/wt-laneC-loss-weight`), not pushed, not merged.

**What changed (qd-train only).**
- `objective.rs`: `FtBatch::loss_weight(row)` (default 1.0). A row's weight multiplies its D17 / span loss and
  gradient; batch means still divide by the row count, so 0.5 gives exactly half and 1.0 is bit-identical.
  Refused: weight outside (0, 64], and a non-unit weight on a letter row without D17 (the provider has one
  `row_scale` per micro-batch).
- `shards.rs`: optional `loss_weight.npy` (int32 milli-units per sequence) pinned by header `loss_weight_sha256`
  (hashed into shard_hash only when set; train splits only). `SHARD_FORMAT` stays `qd-shard-v1`: old sets open and
  read at 1.0. `Batch.loss_weight_milli` is folded into the consumed digest only when present.
  `encode_loss_weights` is the writer's half (pool f64 -> file bytes + sha256; refuses what would round).
- `ft_data.rs`: `RealBatch` forwards the weight.
- noul: no change needed. `with_d17` already covers a choice-only row whose gold is the 17th answer id.

**Open (not in this lane).** No shard writer emits the file yet: the writer is Python (`python/qd_train/shards.py`),
and the job pool's `weight` (`qd-prep/src/job_pool.rs`, 1.0) reaches a shard only through a builder that calls
`encode_loss_weights` and pins the digest in the header. Tests: `crates/qd-train/tests/loss_weight.rs`,
`loss_weight_shard.rs`.

**First command for the next lane.** `bash tools/mac_heavy.sh <label> cargo test -p qd-train --test loss_weight --test loss_weight_shard`
(worktree needs `build/ojas` and `build/tessl` pin links, present).
