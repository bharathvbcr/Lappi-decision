# Wiring smoke, stated before it ran (2026-11-29)

Not a gate and not registered: Fable's ruling asks that the harness's wiring be shown on other rows before the registered run.

- Rows: 64 rows of the quick2 synthetic-only train export (build/job-model-2026-11-09/lora-quick2/synthetic-only/rows.jsonl), the first 16 per slot in file order, renumbered 0..63; written to the session scratchpad, sha256 97c53abcf630249c570362b440bc6f396a4bc53e0c6c68063a14ba42dc668285. Synthetic, not held-out, not a registered set. Labels are not read.
- Weights: the base snapshot (Qwen3.5-2B-Base b1485b2f, model.safetensors sha256 928acbf1...), no adapter, on both sides.
- Torch: tools/job_lora_run.py load_base + tools/job_lora_score.py score_rows, MPS bf16 (the scorer's path).
- qd-metal: qd-metal-letter-logits (release build of the working tree, uncommitted), served readout and the bf16-state readout.
- Reading: wired when argmax agreement is at least 0.9 overall and the mean |dlogp| is under 0.1. A wiring fault (a wrong position, letters or readout) shows as near-chance agreement (about 0.2-0.25 at k 4-5) and a mean |dlogp| well over 0.1. Anything between is investigated before the registration is committed; it is not a parity result.
