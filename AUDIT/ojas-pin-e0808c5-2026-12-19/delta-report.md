# ojas Pin Bump Delta Report (`e0808c5f`)

- **Previous `ojas` revision**: `a3a78e724bbe7e54a3456549b735c52feeded303`
- **New `ojas` revision**: `e0808c5f83cc523a79c9539a986d737e2eba95a8`
- **Synchronized `tessl` revision**: `e7922428fca09e44e24277f42197d23e831df9d1` (`v0.4.0`, `OJAS_PIN=e0808c5f83cc523a79c9539a986d737e2eba95a8`)

## Summary of Changes

1. Restored standalone `bharathvbcr/tessl` as the canonical Metal 4 runtime and `ojas-metal` host with a strict one-way external dependency DAG (`gusset <- ojas <- tessl`).
2. Switched `crates/qd-metal/Cargo.toml`, `crates/qd-export/Cargo.toml`, `crates/qd-span-extract/Cargo.toml`, and `crates/qd-train-metal/Cargo.toml` from monorepo `../../../ojas/extensions/tessl` and `../../../ojas/ojas-metal` to sibling standalone `../../../tessl` and `../../../tessl/ojas-metal`.
3. Added `"tessl"` pin entry to `upstream.lock.json` and cross-repo `OJAS_PIN` verification to `.github/workflows/quality-gates.yml`.
