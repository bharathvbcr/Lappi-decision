# Quickstart: 001 - Typed Decision Runtime and Release Binding

## Verification Commands

Validate this specification:

```bash
devcouncil spec validate 001-typed-decision-runtime-and-release --strict --json --project-root /Users/bharath/Code/research/Lappi-decision
```

Build and serve, as `README.md` gives it (Apple silicon, with a sibling tessl checkout):

```bash
cargo build --release -p qd-metal -p qd-runtime
target/release/qd-metal-serve --release <release-dir> --socket /tmp/lappi.sock
target/release/qd oneshot --socket /tmp/lappi.sock < request.json
```

Tests for the runtime crate alone (not run during authoring; heavy builds go through `tools/mac_heavy.sh`):

```bash
cargo test -p qd-runtime
```

Read first: `docs/schema-api.md`, then `HANDOFF/lappi-v0.1-preview-release-notes-2026-10-06.md`, then `crates/qd-runtime/src/refusal.rs`.
