# Delta report: ojas pin a3a78e7 -> be33cce (2026-12-20)

Labels: **[V]** read or run this session, **[I]** inferred.

## 1. The commit

`be33cce73e97d93d8592ef301357ca0d667aee50` on `ojas` `main` (`Merge pull request #363 from
bharathvbcr/train/1219-ojas-b`, 2026-12-20) [V `git log -1`]. The owner approved this re-pin
together with tessl `a4e09a0` [I: relayed by the merge-train coordinator for Lappi PR #92].

## 2. The delta

`a3a78e72` is an ancestor of `be33cce7`: GitHub's compare reports `ahead`, 180 commits ahead and
0 behind [V `gh api repos/bharathvbcr/ojas/compare/a3a78e72...be33cce7`]. Six first-parent merges
[V: first-parent walk over that compare's commit list]:

* `b1f49245` (#336), `fe628920` (#346), `314679b9` (#348), `5e3b2b61` (#349), `9175ea96` (#350),
  `be33cce7` (#363).

What changed for Lappi:

* **tessl and ojas-metal left ojas.** At `be33cce` there is no `extensions/tessl` and no
  `ojas-metal` [V `ls`]. Both now live in the standalone tessl repository: tessl `a4e09a0` is a
  workspace holding `ojas-metal`, `ojas-cluster-metal`, `ojas-qwen35-metal`, `ojas-test-support`
  and `numcheck` [V: tessl `Cargo.toml` `[workspace]`].
* **tessl takes its ojas crates from git.** tessl's `[workspace.dependencies]` names 11 ojas
  crates by git rev `c37f43f636cc87b70b00e5f6361ac0bb799196f4` [V: tessl `Cargo.toml`].
* **The standalone tessl declares `objc2` unconditionally.** The copy that lived in ojas put
  `objc2` under `[target.'cfg(target_os = "macos")'.dependencies]`; tessl `a4e09a0` has it in plain
  `[dependencies]` [V: `extensions/tessl/Cargo.toml` at `a3a78e7` line 81; tessl `Cargo.toml`
  line 121].
* **`TrainConfig` (`LappiTrainConfig`) and `OptimizerRecipe` are `#[non_exhaustive]`** and gained
  fields: `matrix_lr` on the recipe, `on_nonfinite`, `tokenizer_hash` and `git_sha` on the config
  [V: `ojas-train/src/trainer.rs` 658-690, `ojas-train/src/recipe.rs` 46-60]. `TrainConfig::new`
  sets `on_nonfinite = Abort`, which stops the run on a non-finite loss or gradient norm, the
  behaviour the `a3a78e7` trainer had unconditionally [V: `trainer.rs` 68-78 at `be33cce`;
  `ojas-train/src/lappi/trainer.rs` 16-22 and 2025-2034 at `a3a78e7`]. `OptimizerRecipe::adamw`
  sets `matrix_lr = None`, pure AdamW, the only optimizer the old recipe described [V `recipe.rs`
  62-71]. The two digests default to zero, which the trainer documents as unset [V `trainer.rs`
  685-690].

## 3. Lappi-decision updates

* `upstream.lock.json`: the ojas revision.
* Paths: `tessl` from `../../../ojas/extensions/tessl` to `../../../tessl` (qd-metal, qd-export);
  `ojas-metal` from `../../../ojas/ojas-metal` to `../../../tessl/ojas-metal` (qd-span-extract,
  qd-train-metal); the matching runtime paths in `qd-metal/src/ledger.rs`,
  `qd-span-extract/src/extract.rs` and `qd-train-metal/src/provider.rs`, and one docstring in
  `python/qd_train/bench_parity.py`.
* Root `Cargo.toml`: a `[patch."https://github.com/bharathvbcr/ojas.git"]` table mapping each of
  tessl's 11 git ojas crates to its `../ojas` path copy, so the graph holds one ojas, the one this
  lock pins. Without it `cargo tree -d` showed two copies of `ojas-core`, `ojas-device`,
  `ojas-io` and `ojas-simd` [V, before the patch]; with it, every ojas crate resolves once, from
  `../ojas`, and `Cargo.lock` holds no git source [V `cargo tree --workspace -d -e
  normal,build,dev --target all`; `rg` over `Cargo.lock`]. `ojas-cluster` and `ojas-oracle` are
  recorded as unused patches: nothing this graph reaches uses them today.
* `qd-export`: the `tessl` dev-dependency moved under a macOS target table, because of the
  unconditional `objc2` above.
* `LappiTrainConfig` and `OptimizerRecipe` are built through `new`/`adamw` and the `with_*`
  setters in `qd-train-metal/src/run.rs` and six test files, every value unchanged.
* `.github/workflows/quality-gates.yml`: each job also checks out tessl `main` beside ojas, as
  `ci.yml` does; tessl is not pinned (owner).

## 4. How it was checked

On macOS (aarch64) against a sibling `ojas` at `be33cce` and a copy of tessl `a4e09a0` [V]:
`cargo fmt --all --check`; `cargo clippy --locked --workspace --all-targets -- -D warnings`;
`cargo test --locked --workspace`; `cargo-deny --offline check` (0.20.2); a Linux type-check,
`cargo +1.100.0 check --locked --workspace --all-targets --target x86_64-unknown-linux-gnu`;
`make gates-ci`; the Python suite. Results are in the landing PR (#92). tessl `main` was
`a4e09a0` when this was written [V `gh api repos/bharathvbcr/tessl/commits/main`]; CI fetches
`main`, so a later tessl can differ from what was checked here.
