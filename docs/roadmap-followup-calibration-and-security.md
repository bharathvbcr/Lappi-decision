# Follow-Up Roadmap: Non-Parametric / Shift-Conformal Calibration & Learned Security-Triage Choice Family

This document records the capabilities explicitly deferred out of the phased runtime-thresholds and
shift-evaluation-hygiene milestone so that the runtime stays lean, deterministic, and evidence-gated.

## 1. Non-Parametric & Shift-Conformal Calibration (Deferred)

The runtime currently serves scalar temperature scaling (`CalibrationEntry::temperature`),
split-conformal probability cutoffs (`conformal_quantile`), margin abstention (`noul_margin`),
optional dual-threshold abstention bands (`t_low`, `t_high`), and per-class calibrated probability
operating points (`class_thresholds`).

The following upgrades are **deferred** until post-hygiene held-out evaluations demonstrate
statistically significant calibration or coverage gaps that scalar temperature scaling + per-class
operating points cannot close:

1. **Platt scaling / vector scaling**: per-class affine logit calibration `(a_c * z_c + b_c)` when
   multiclass reliability diagrams show class-conditional bias that a single scalar temperature
   cannot correct.
2. **Isotonic regression (PAVA)**: monotone non-parametric recalibration on validation `p_cal`
   scores when post-temperature ECE remains above the 0.05 gate on >= 1,000 validation rows.
3. **Covariate-shift-weighted conformal prediction**: importance-weighted nonconformity quantiles
   (Tibshirani et al.) for employer/temporal shift cells (`test_employer`, `test_time`) once
   unconfounded redaction + prompt-aligned shift measurements are collected.
4. **Adaptive conformal inference (ACI)**: online quantile updates under distribution drift for
   long-running caller streams, gated on a strict audit trail so calibration hashes remain
   reproducible.

## 2. Learned Security-Triage Choice Family (Deferred)

Adding a learned security-triage choice family in `python/qd_data/sources.py` is **deferred**
pending:

1. A pre-registered security-triage taxonomy, licence-cleared corpus, and held-out split under a
   `heldout` path segment (enforced by `crates/qd-train/src/held_out.rs`).
2. Verified baseline comparison against deterministic static/rule-based security checks so the
   learned choice family only ships if it improves recall/precision at a registered operating point.
3. Exact slot-shape registration in `docs/caller-contract.md` and `trained_slot_shapes` in
   `release_manifest.json`.
