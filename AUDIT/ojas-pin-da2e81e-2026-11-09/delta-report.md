# Delta report: ojas pin 4123dfb -> da2e81e (2026-11-09)

Lappi's lock moves from `4123dfbe570794d9b498c2bb0614990dee285ec0` to
`da2e81e43fa2160330bcbf3ab8db12ec4ed873d0`. Both are ancestors of ojas `main`.
The chosen pin's subject is `integration: wgpu sync doc no longer links a private item`.
The delta from `da2e81e43fa2160330bcbf3ab8db12ec4ed873d0` to itself is empty: the lock names that commit.

`git rev-list --count 4123dfbe570794d9b498c2bb0614990dee285ec0..da2e81e43fa2160330bcbf3ab8db12ec4ed873d0`
is 644. `git diff --name-only` between those commits lists 6332 paths.
`dd41efd` (the span-extract revision) is an ancestor of `da2e81e43fa2160330bcbf3ab8db12ec4ed873d0`.

`2c1436a` is not this pin. It is not an ancestor of ojas `main`. It is the trainer optimizer-table
commit and stays off the inference lock.

The gate that requires this file is `crates/qd-preflight/src/pin.rs` (`find_delta_report`): a directory
`AUDIT/ojas-pin-<prefix>-<date>/` holding `delta-report.md`, where `<prefix>` is at least 7 hex
characters and a prefix of the locked commit.
