# Delta report: ojas pin 83c1b00 -> 8850840 (2026-12-05)

**Approval.** Not given yet. This report is the delta the owner reviews before the pin moves. The move happens only when the branch that carries this report is merged.

Labels: **[V]** read or run for this report, **[I]** inferred, **[U]** not checked.

## 1. The commit

`885084094f9ce4d0c513d783d3639c72569b7c06`, the main of the public ojas repository at the URL in `upstream.lock.json` [V `git rev-parse` in the sibling checkout].

* Two commits: the root `a9c807b` and one docs-only commit on it. That commit touches only Markdown, `docs/data/test-runs.json` and `site/` HTML; no Rust source, manifest or lock file [V `git diff --name-only a9c807b 8850840`].
* The public history starts from one root commit. The old pin `83c1b00` and the commits between the two pins are not in it, so the delta below was read in ojas's earlier history, then the public root was compared with that history's tip [V].
* tessl moves with it in the sibling checkout, `31f8144 -> b947d31` (270 commits). tessl has no key in `upstream.lock.json`.

## 2. The delta

311 ojas commits lie between the pins; 147 of them touch the 12 ojas crates this repository builds (autograd, core, cpu, data, device, io, kernels, metal, model, qwen35, simd, train) [V `git rev-list --count`]. The cut that made the public root changes comments and doc text in those crates, and one `ojas-model` test that reads a copied fixture; no behaviour [V: read of that diff, per crate].

| crate | commits between the pins | diff, old pin -> pre-public tip |
|---|---|---|
| ojas-autograd | 21 | 29 files +2712/-254 |
| ojas-core | 38 | 33 files +7013/-211 |
| ojas-cpu | 31 | 55 files +4661/-779 |
| ojas-data | 9 | 11 files +479/-165 |
| ojas-device | 1 | 1 file +3/-2 |
| ojas-io | 22 | 24 files +2459/-211 |
| ojas-kernels | 9 | 8 files +902/-52 |
| ojas-metal | 65 | 67 files +14380/-568 |
| ojas-model | 40 | 65 files +8287/-587 |
| ojas-qwen35 | 12 | 7 files +664/-68 |
| ojas-simd | 8 | 7 files +151/-64 |
| ojas-train | 11 | 12 files +1608/-126 |

Behaviour this repository touches:

| # | delta | effect here |
|---|---|---|
| 1 | Checkpoint provider files move from `ckpt-N/provider/provider/` to `ckpt-N/provider/`; the `provider_files` keys in `trainer.json` lose the `provider/` prefix. No version field marks it: `qd-train-checkpoint-v2` and the adapter layout version 1 are unchanged [V]. | `qd-export-checkpoint` detects both layouts by which files are present and refuses any other shape; checkpoints written under the old pin still export [V: read]. A LoRA checkpoint written under the old pin will not resume under the new one [I]. |
| 2 | A resumed run removes the checkpoint it resumed from once its own newer checkpoint is renamed and synced (`ojas-train` `trainer.rs` `previous_resume_point`, `write_checkpoint`). A resume from a directory outside the policy directory is never removed; a refused resume removes nothing [V: read; one removal site]. | A reader that expects an older `ckpt-N` to survive a resume will not find it. Three `qd-train` `trainer_loop` tests assumed that; they are rewritten and one test is added that watches the policy directory at every step. A search of crates, tools, python, Makefile and campaign found no other reader [V]. |
| 3 | `ResumeState::read` is stricter: `provider/` must hold exactly the listed files (no symbolic links, depth and count caps), `host.f32` must have the exact byte length, provider files are hashed with a cap and without following links. | A stray file in `provider/` (a Finder `.DS_Store`, say) now refuses a resume or an export [V: read]. |
| 4 | `d17.delta` lives in `host.f32` and `trainer.json` `host_entries` on both trees. | Unchanged here [V]. |
| 5 | Optional adapter header keys for a packed quantised base (`ojas.adapter.quant.storage`, `.bits`); new public fields and error variants beside them. | Not constructed or matched here [V: rg]. |
| 6 | `Decay::from_json` refuses an explicit `{"kind":"cosine"}` and names a non-object `decay`. | Re-exported only. |
| 7 | Additive API: `train_with_after_step`, a `lappi::lm` module. `Hooks` is unchanged. | Unused here. |
| 8 | `ojas-model` depends on `ojas-kernels`. | One new edge in `Cargo.lock`; no registry package added, removed or re-versioned [V]. |
| 9 | Everything else in the 147 commits (ojas-core quantisation and storage, ojas-metal device and backend, ojas-model parameters, forward and gradient bank, ojas-io readers). | **Not reviewed item by item [U].** It is covered only by compiling and by the test comparison in section 3. |

## 3. How it was checked

* The training-path crates were run at both pins and compared **per test name**, not by count: `qd-train`, `qd-train-metal`, `qd-prep`, `qd-preflight`, `qd-export`, `qd-runtime`, `qd-metal`, `qd-heads`, `qd-span-extract`. The only differences were the three `trainer_loop` tests of delta 2 (red on the new tree before the edit) and the one added test. The two failures present on both sides are known and not caused by the pin. That comparison ran on an earlier base of this repository and on the pre-public tip, whose code equals the public root's [V].
* On this branch's tree: `qd-train` 370 passed / 0 failed / 7 ignored; `cargo check --locked` and `cargo metadata --locked` pass; clippy on `qd-export`, `qd-train` and `qd-train-metal` passes [V].
* `qd-export` 202 / 0 / 2 and `qd-train-metal` 67 / 0 / 3 ran one step earlier, on a tree that differs from this one by one `qd-train` test line and the revision string. They were not re-run on the final tip [V for the runs; I for the final tip].
* `make pin` (`qd-pin`) against a local clone of the public tree at `8850840` (a local mirror at the same commit, not a fresh clone from the hosting site): refused before this report existed (`NoDeltaReport`), and passes with it [V, see the commit that adds this file].

Not checked:

* The whole workspace on this branch [U].
* Anything on a GPU [U].
* Row 9 of the table, item by item [U].
