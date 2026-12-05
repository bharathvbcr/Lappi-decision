# Lane I (Lappi v2, 2026-12-04/05): the D3 quantisation gate tool

Branch `lappi-v2/lane-i-quant-gate` (worktree build/wt-lane-i), cut from v2w1/lane-b-merge-serve d6748c0b. Not merged, not pushed, no pin bumped.

## Measured
Nothing on real data. No ledger row: every result is a test on synthetic fixtures (CPU). No model loaded, no val or held-out row read.

## Changed
- `crates/qd-metal/src/quant_gate.rs` (new) and bin `qd-metal-quant-gate` (`src/bin/quant_gate.rs`): ruling D3's gate. Flips per slot and pooled (from `compare_arms`), ECE (J1 equal-mass, 15 bins), the 3-seed noise floor (J1 term i), the bound read from a registration block `qd-d3-quant-gate.v1`, measured peak and latency rows required for an admission verdict. Exit 0 within_bound, 1 outside_bound, 3 not_run, 2 refused.
- `letter_rows`: `Arm` reads `rows_sha256`, `readout_id`, `model_sha256` and `window` from the index; `arm_meta` builds the harness's index metadata and refuses a block missing one of them; `check_window` refuses a row over the window; `EVAL_SERVE_WINDOW` (4,096), `READOUT_LETTERS` ("letters"). `compare_arms` refuses different row counts, rows files and windows. `read_gold`/`GoldRow` read labels for the gate only (LetterRow stays label-free).
- `qd-metal-letter-logits`: writes `readout_id` and `window` through `arm_meta`; `--window` defaults to `EVAL_SERVE_WINDOW` (a longer row is refused, never cut here; the cut is lane T's). Names match lane W's uncommitted harness (`--window`, index `window`, readout `letters`); W's D17 index carries no `readout_id` yet (lead item).
- `qd-runtime::calibration_fit::ece_equal_mass`: the one owner of J1's ECE; `qd-heads::metrics::ece` delegates.
- Ruling R8 (lead, 2026-12-05): the scoring window is a registration input (`window`, 4,096 for eval and serve); an arm at another window, or none, is refused.
- The gate also refuses: a model pin repeated among the nine towers, a temperature on some seeds only, a run summary whose `arms` map does not name the arm's logits pin, and a measured row with only one of run_summary/time_l.

## Open (gaps.jsonl)
- GAP-LAPPI-V2-LANE-I-QD-METAL-QUANTISED-TOWER-UNLOADABLE-2026-12-04
- GAP-LAPPI-V2-LANE-I-D3-GATE-BLOCK-UNREGISTERED-2026-12-04
- GAP-LAPPI-V2-LANE-I-NOISE-FLOOR-BOOTSTRAP-TERM-NOT-COMPUTED-2026-12-04
- GAP-LAPPI-V2-LANE-I-NAV-DEVMAP-WAYLODE-2026-12-04

## First command for the next lane
    MAC_HEAVY_MAX_WAIT_S=28800 MAC_HEAVY_MAX_LOAD=24 CARGO_INCREMENTAL=0 CARGO_TARGET_DIR=<own dir> bash tools/mac_heavy.sh lane-i-next cargo test -p qd-metal --test quant_gate_cpu --test letter_rows_cpu --bin qd-metal-quant-gate
