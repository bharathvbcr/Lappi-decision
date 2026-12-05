# HANDOFF: Lappi v2 wave 1, lane B (merge in qd-export, merged tower on qd-metal), 2026-12-04

- Branch `v2w1/lane-b-merge-serve` (from `v2/lora-merge` e191ef6d; not pushed, not merged). Worktree `build/wt-v2w1-laneb`.
- Measured: ledger/qd-metal-merge-serve-2026-12-04.jsonl rows 1-3 (quick); AUDIT/lappi-v2-2026-12-04/lane-b/RESULT.md.
- Changed: qd-export lora_merge pins (base sha, rank, train-row alpha) + RefusalKind::Base; qd-metal letter_rows read_arm/compare_arms/
  latency_summary, bin qd-metal-letter-parity, per-row latency in qd-metal-letter-logits; tools/qd_metal_serve_gate.py passes the pins.
- Not delivered: "plus D17 when present" (merge refuses non-LoRA keys; open_answer_delta needs a release_manifest d17 block); owed with the release step.
- Open: GAP-V2W1-LANE-B-NAV-DEVMAP-WORKTREE-SCHEMA-LISTAGENTS-2026-12-04; max rel-L2 vs the MPS oracle 0.0170 (D7 bar 1e-3 not met; kernel
  gap alone 0.0126); release step (calibration.json, release_manifest.json) for a merged snapshot; D17/noul parity once a v2 adapter has D17.
- First command for the next lane (merge a v2 adapter from its train row):
  `build/lane-b-merge-serve-2026-12-04/bin/qd-merge-lora --base-snapshot <Qwen3.5-2B-Base snapshot> --adapter <adapter-epochN.safetensors> --train-ledger ledger/<train>.jsonl --train-run-id <run_id> --epoch N --out <new dir>`
