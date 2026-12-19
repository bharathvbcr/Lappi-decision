# Follow-Up Roadmap: Non-Parametric / Shift-Conformal Calibration & Learned Security-Triage Choice Family

This document records the capabilities explicitly deferred out of the phased runtime-thresholds and
shift-evaluation-hygiene milestone so that the runtime stays lean, deterministic, and evidence-gated.

## 1. Non-Parametric & Shift-Conformal Calibration

The runtime serves scalar temperature scaling (`CalibrationEntry::temperature`), split-conformal
probability cutoffs (`conformal_quantile`), margin abstention (`noul_margin`), optional
dual-threshold abstention bands (`t_low`, `t_high`: every `p_cal` under `t_high` abstains), and
per-class calibrated probability operating points (`class_thresholds`).

Landed with PR #49 (merged after this milestone), opt-in per entry and omitted from a table's bytes
when unused, so existing table hashes are unchanged:

1. **Platt scaling** on the top-1 log-odds (`calibrator: platt`), fitted and applied through
   `ojas-calibrate`'s `PlattScaler`. Per-class vector scaling `(a_c * z_c + b_c)` is still not
   implemented.
2. **Isotonic regression (PAVA)** on top-1 confidence (`calibrator: isotonic_pava`), fitted and
   applied through `ojas-calibrate`'s `IsotonicCalibrator`.
3. **Covariate-shift-weighted split conformal** (Tibshirani et al.; `conformal_mode: weighted`)
   and **adaptive prediction sets** (APS; `conformal_mode: adaptive`), fitted by
   `qd_runtime::calibration_fit::fit_entry_with_options` on `fit_entry`'s disjoint splits.
   `qd-calib-fit` exposes `--calibrator` and `--conformal-mode split|adaptive`; weighted conformal
   needs importance weights and has no CLI input yet.

Still **deferred** until held-out evaluations show a gap the above cannot close:

4. **Adaptive conformal inference (ACI)**: online quantile updates under distribution drift for
   long-running caller streams, gated on a strict audit trail so calibration hashes remain
   reproducible.

## 2. Learned Security-Triage Choice Family

PR #49 registered the `security.triage` family in `python/qd_data/sources.py`, a pre-registered
synthetic held-out shift benchmark (`campaign/security-triage-heldout-preregistered.json`,
`python/qd_data/security_triage.py`), and no trained head. Serving it remains **deferred**
pending:

1. A pre-registered security-triage taxonomy, licence-cleared corpus, and held-out split under a
   `heldout` path segment (enforced by `crates/qd-train/src/held_out.rs`).
2. Verified baseline comparison against deterministic static/rule-based security checks so the
   learned choice family only ships if it improves recall/precision at a registered operating point.
3. Exact slot-shape registration in `docs/caller-contract.md` and `trained_slot_shapes` in
   `release_manifest.json`.