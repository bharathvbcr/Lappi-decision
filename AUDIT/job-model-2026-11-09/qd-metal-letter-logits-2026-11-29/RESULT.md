# qd-metal kernel-parity probe: gap_below (2026-11-29)

Registration: campaign/qd-metal-kernel-parity-2026-11-29-preregistered.json (a75791c6, committed alone before any qd-metal forward on its rows), per Fable's ruling (fable-ruling-2026-11-29-parity-bounds.md). Code: 43eb9e68 (qd-metal-letter-logits, binary sha256 6768b268...; tools/qd_metal_parity_probe.py). Ledger: ledger/qd-metal-kernel-parity-2026-11-29.jsonl (two set rows and the verdict row). Run log: run.txt (under tools/mac_heavy.sh, metal (Apple M5 Pro)).

## Outcome: gap_below (as registered; rule 2, not re-read)
- C1, qd-metal on the merged snapshot (Q) vs torch MPS bf16 on the same snapshot (T), gate, bound per slot floor(0.005 n): role_fit 0/5, seniority 0/5, sponsorship 0/4, work_mode 0/3 flips. Holds.
- Gap rule: the gate's pooled mean |dlogp| of Q vs T is **0.0160**, below the merge's own 0.020462 (U vs M). Meaning, as registered: runtime LoRA in qd-metal (plan pieces 1-4) may proceed, and its own parity (6b) takes this registration's bound.

## All comparisons (flips / n, pooled mean |dlogp|, max |dlogp|)
| set | Q vs T (C1) | Q vs U (C2, descriptive) | Qb vs T | Qb vs Q |
| --- | --- | --- | --- | --- |
| val (unbounded) | 0/364, 0.0213, 0.369 | 1/364, 0.0238, 0.477 | 0/364, 0.0215, 0.371 | 0/364, 0.0017, 0.009 |
| gate | 0/3844, 0.016, 0.18 | 0/3844, 0.0174, 0.258 | 0/3844, 0.0161, 0.177 | 0/3844, 0.0017, 0.01 |

Wall: val 97 s (forward 92 s, load 2.6 s), gate 204 s (forward 199 s, load 2.3 s).

## Descriptive, beyond the outcome
- The margin is not wide: 0.0160 is 78% of the merge's 0.0205. A runtime-LoRA serve form would carry this kernel gap on top of whatever its own f32 LoRA terms add, so it is not expected to be flip-free against the scorer either; 6b's bound (gate floor(0.005 n), val reported) is what it will be held to.
- The readout's bf16 rounding is a small part of the gap (Qb vs Q 0.0017 pooled on both sets); the rest is the tower's kernels and batching.
- C2 (the merged form served by qd-metal against the scorer's adapter decisions): val 1 flip in role_fit (n 91), gate 0. Descriptive only: it does not change the merge verdict (fail), which stands.
- Val C1 had 0 flips on 364 rows with pooled 0.0213; val is reported, unbounded.

## Not shown
- Anything about a runtime LoRA path (not built). One adapter's merged weights (seed 0, epoch 3). No label read; no held-out test set read. Latency was not measured here.
