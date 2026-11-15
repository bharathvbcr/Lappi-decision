# Fable ruling 2026-11-15: arm d zero-shot design (J4)

Asked by the J4 lane before any arm d code was written, under
`amendment_2026_11_14_j4_arm_d_context` (ad9abcfb). No head number had been read; step 7 (0.8B
heads) was running and step 8 (2B on B2) was queued. Fable read `qd-export`'s safetensors and bf16
API, `qd-metal/src/tokenizer.rs:36-62` and `:148-165`, and `gate.rs:515-530`; nothing was run.
None of the rulings needs an amendment.

## Facts put to Fable (verified by reading code)

- `posting_forward::forward_last` returns only the post-final-norm state at each row's last token;
  `Tower` exposes no embedding or logits, and the amendment keeps
  `git diff 1cf80684 -- crates/qd-span-extract` empty.
- qd-runtime's render escapes every `<|`, so no Qwen `<|...|>` special token can occur in the
  escaped context; added tokens without that shape (`<think>`, `<tool_call>`) still match under a
  plain `encode(part, false)`. qd-metal splits added tags in untrusted text; B2's features use a
  plain encode.
- The request is built through `qd_runtime::wire::validate`, the callers' path.

## Rulings

**Q1, context-region encode.** Plain `encode(part, false)` as registered (it is also what B2 used
for the heads' features, so an added-tag string tokenizes the same way in every arm). qd-metal's
split differs only on rows that contain an added tag. No refusal on the context: a refusal would
bite at step 11 on test lines after the freeze. Count per split the prompts whose context part
holds any added-token id and print beside every arm d number: "n rows carry an added-token id in
the context; serving would split it". Any added-token id in the prefix or the rest part (markers
and fixture text) refuses.

**Q2, split-parametric now.** Val and test in one binary, so the frozen row names the binary that
produced the val logits and step 11 needs no second pin build or bridge.
- `--split test` refuses unless `job-model-j4-arm-d-frozen-2b` exists and names this binary's
  sha256, the val logits' sha256 and the temperatures.
- Outputs are written new, never overwritten; a second test run refuses if the output or a test
  row exists.
- Test reads uniform-sample lines with a Sonnet reading for the slot; never `heldout_owner`.
- "Every arm's configuration frozen first" is the step-11 procedure's check, ruled at step 11.
- The test path needs a synthetic end-to-end test and a refusal test in this commit.

**Q3, bridge kind and outputs.** `job-model-j4-arm-d-bridge-2b` (a `binary-bridge-2b` row would
trip refusal (v) for every 2B head fit). No `job-model-j4-features-2b` row for
`features/2b/arm-d-bridge/`, so no fit can admit those caches. Verdict on `vec.f32` sha256 for both
caches; the other files' hashes reported beside it. The binary that bridges is the binary that runs
`zero-shot`; a rebuild needs a new bridge. 2B heads are fit with qd-heads 78f6d8e1 without waiting
on arm d.

**Q4, design.**
- Reader: reuse `qd-export`'s `SafeTensorsFile` and `bf16::bf16_bits_to_f32` (path dependency);
  no own parser, not ojas-io.
- Refusals: not BF16, wrong shape, `lm_head.weight` present; also an id out of range, a non-finite
  value, and a config that states untied embeddings.
- The f64 dot is fine; the ledger row records "host f64 over exact bf16-to-f32 rows".
- Letter ids: bare letters, one token each, as `qd-metal/src/tokenizer.rs:41-60`; no
  space-prefixed variant. qd-metal's `QwenTokenizer` is not reachable without linking tessl's
  Metal runtime, so the rule is copied with that citation.
- One added check: on the real 2B weights (not private), the letter rows qd-heads reads equal
  torch's `embed_tokens.weight[ids]` exactly (`tools/arm_d_letter_rows_oracle.py`, no forward).
- Cargo.lock: "no package added, no version changed", not "no diff".

**Notes.** Confirm `RenderCaps::default()` admits a 24,576-byte context plus its header; a render
refusal refuses the run and is reported, no row is dropped. *Checked by the lane:*
`RenderCaps::DEFAULT` has `max_context_bytes` 131,072 and `max_rendered_bytes` 802,816
(`crates/qd-runtime/src/render.rs:148-156`), so a 24,576-byte context with its header is admitted. Arm d waits on the summary branch; the
bridge and the letter-row check need no summary and can go ahead.
