# Lane QB hold summary (replaces green-qb.txt and gate2-qb.txt)

Counts are read from the hold logs (the two replaced logs remain in this branch's history at the commit that added them; red-qb.txt and gate3-qb.txt are kept beside this file). Commits are as each hold ran. The branch history was rewritten afterwards to remove unresolvable citations: a00e64e8 is now afa564bc, f1858fc2 is now 115a6ea8, 410b1563 is now a12b5839. In crates/, each rewrite differs from its original only in two comment lines (the identity.rs module doc's interface path and one test comment). e1add21c is a pre-rebase commit (inputs plumbed, unchecked).

## qb-green (2026-12-05)

| step | commit | passed | failed | ignored | exit |
|---|---|---|---|---|---|
| R1b-trainer (qd-train-metal identity_refusal) | e1add21c | 1 | 6 | 0 | 101 (RED, expected) |
| R1b-merged (qd-train-metal merged_release_d17_cpu) | e1add21c | 8 | 7 | 0 | 101 (RED, expected) |
| R1b-identity-unit (qd-export lib identity) | e1add21c | 7 | 0 | 0 | 0 |
| fmt | f1858fc2 | - | - | - | 1 (fixed by a00e64e8) |
| check --workspace --all-targets | f1858fc2 | - | - | - | 0 |
| test | f1858fc2 | VOID | | | 101: a target dir shared with another worktree linked a stale rlib; no test ran; rerun as qb-gate2 |
| test qd-prep lib label_free | f1858fc2 | 3 | 0 | 0 | 0 |
| clippy | f1858fc2 | - | - | - | 101 (superseded by qb-gate2 and qb-gate3) |
| doc -D warnings (branch) | f1858fc2 | 47 errors | | | 101 |
| doc -D warnings (base 02b99ec4) | 02b99ec4 | 47 errors | | | 101; the same 47 (message and location), none added |
| qd-prep label-free-set (real rows, counts only) | f1858fc2 | - | - | - | 0 |

## qb-gate2 (2026-12-05), commit a00e64e8

fmt exit 0; check exit 0; test exit 101; clippy exit 101.

| crate (test) | passed | failed | ignored |
|---|---|---|---|
| qd-export | 210 | 0 | 2 |
| qd-metal | 158 | 0 | 22 |
| qd-preflight | 171 | 0 | 0 |
| qd-prep | 556 | 2 | 6 |
| qd-train | 369 | 0 | 7 |
| qd-train-metal | 85 | 0 | 3 |
| total | 1,549 | 2 | 40 |

The two failures, both outside this lane's change:
- qd-prep lib `job_split::tests::vani_export_loads_through_the_posting_door`: it reaches the Vani export by a path relative to the checkout, which does not exist from a linked worktree's depth.
- qd-prep `stress_v6` `s8_synth_email_is_byte_identical_at_one_and_eight_threads`: the synth run passed its 1,800 s limit and was killed; a known slow test on this host.

Clippy: crates/qd-preflight/tests/pool_policy_gates.rs:569 (type_complexity, not this lane's file) and crates/qd-prep/src/main.rs:999 (needless borrow, this lane's line, fixed in 410b1563).

## qb-gate3 (2026-12-05), commit 410b1563

See gate3-qb.txt: clippy on qd-prep and qd-preflight exit 101, only pool_policy_gates.rs:569 left; qd-prep bin tests exit 0.

## qb-r9e (2026-12-05), duplicate train-base refusal (ruling R9e)

| step | commit | passed | failed | ignored | exit |
|---|---|---|---|---|---|
| RED: qd-export lib identity | 13585207 (test and fixtures, owner unchecked) | 8 | 1 | 0 | 101: `two_arms_over_one_train_base_are_refused_naming_both` fails (the table is read Ok) |
| fmt (identity.rs, merged_release_d17_cpu.rs) | 3fdd43b5 | - | - | - | 0 |
| test qd-export | 3fdd43b5 | 211 | 0 | 2 | 0 (combined step) |
| test qd-train-metal | 3fdd43b5 | 85 | 0 | 3 | 0 (combined step) |
| clippy -p qd-export -p qd-train-metal | 3fdd43b5 | - | - | - | 101: stopped compiling the dependency qd-prep at crates/qd-prep/src/job_dedupe_audit.rs:376 (needless_range_loop; the file is unchanged from 02b99ec4). The earlier holds passed `-A clippy::needless_range_loop` for that lint; this hold's script omitted the flag, so qd-export and qd-train-metal were NOT linted in this hold. |
