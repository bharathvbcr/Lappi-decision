# Delta report: ojas pin 4123dfb -> dd41efd (2026-11-09)

This file is what `crates/qd-preflight/src/pin.rs` (`find_delta_report`) requires for the
locked commit. The full delta, 136 commits across `ojas-train/ ojas-core/ ojas-io/ ojas-qwen35/`,
is lane wA's report: `AUDIT/wa-ojas-switch-2026-11-08/ojas-pin-delta.md`. It is not repeated
here.

Labels: **[V]** read or run in this session, **[I]** inferred, **[P]** pending.

## Authority

- **Owner, 2026-11-09:** "Gracefully wind down all running agents after their current tasks
  complete. Fix any critical bugs found, review/verify all branch changes with Opus, merge
  everything cleanly into main, and prune stale branches, including removing any regressed
  branches."
- **Owner, standing instruction for the 2026-11-08 backlog run:** "Follow Fable instead of
  asking me".
- **Fable, 2026-11-09, ruling 1.** Merging wA without the pin would create exactly the drift
  ft-cbef49e8 exists to catch. Fable therefore takes the pin decision under those two
  instructions and records it as Fable's.
  - Conditions: the pin commits only after the integration ticket is green at the pair, and
    one `git revert` of the bump commit restores 4123dfb.

## The pair

| Sibling | Commit | Recorded where |
|---|---|---|
| ojas | `dd41efd72436892d45a82ac90249dfd3a436dd50` | `upstream.lock.json` `ojas.revision` (this commit) |
| tessl | `bdbfd34dfb55984c9dd539c59e1ecb7dfb0b2d12` | this report and BUILD_REPORT only |

**tessl is not in `upstream.lock.json`.**
- That field lands with ft-cbef49e8's drift check: a schema bump, plus readers that refuse
  unknown keys. Extending the schema by hand during a wind-down is ruled out by Fable.
- **[V] The live tessl checkout moved to `e5b4f4b` after the pair was verified.** The verified
  pair is the one above, and builds were made against `git archive` copies of both commits,
  never the live symlinks.
- **[V] The live ojas checkout is at `dd41efd` but has uncommitted tracked changes** from
  another session, for example `ojas-core/src/step.rs` and
  `ojas-model/src/qwen35/step_provider.rs`. So `make pin` against the live sibling reports a
  dirty tree whatever the pin says.

## Verified at this pair

- **[V] Lane wA, run 4, at Lappi 82357456:**
  - qd-train: 270 passed, 0 failed, 5 ignored.
  - All 29 moved tests pass in ojas-train.
  - qd-metal is unchanged: 44 unit tests pass.
  - (`HANDOFF/wa-ojas-switch-2026-11-08.md`)
- **[V] wA adversary, run 3:**
  - pyjson is byte-identical to the old writer.
  - ojas `sha256` equals `sha2`.
  - ojas `draw_position` equals main's.
  - (`crates/qd-train/tests/adv_switch_*.rs`, brought onto main with this merge)
- **[P] The integration ticket** for the merged tree (lanes wB, wC, wD and wA plus the attack
  tests) runs at this pair. Its log is cited in BUILD_REPORT.md.

## What the pair breaks or carries (known, owned)

- **`crates/qd-train-metal` does not build.** ojas f678ba7 retired `Qwen35Step`. Port card:
  ft-e59e424b.
  - This was already red on main against the live ojas before this bump. **[V]** It failed
    against 4123dfb with the live tessl: 16 errors in wA's run 1.
- **Checkpoint read limit, 100,000,000 bytes.** The limit is `ojas-io/src/json.rs:38`,
  reached through `ResumeState::read`. The old serde reader had no such cap.
  - It binds at about 300–400k steps. **[I]** This is estimated by reading at 250–330 B per
    step. The pre-registered recipe is 12,176 steps per seed.
  - No run above the bound until ft-d59c0934 lands and the pin moves past it.
- **ojas's own ojas-train test target does not compile at dd41efd** (`tests/step_contract_home.rs:7`).
  This is an ojas-side gap.
