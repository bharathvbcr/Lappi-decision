"""Dedicated ``security.triage`` choice family and held-out shift benchmark.

This family is explicitly distinct from the regex secret/PII screen oracle in
``fixtures/caller/code-screen-cases.json`` (whose verdicts are ``clean``,
``secret_like``, ``pii_email``, ``pii_phone``). ``security.triage`` classifies
code and runtime security findings into actionable triage severities and evaluates
post-hoc calibration under domain shift (``web_api`` calibration split vs
``cli_infra_cloud`` held-out shift split).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from .rows import GoldAnswer
from .schema import ChoiceSlot, Request

__all__ = [
    "CODE_SCREEN_ORACLE_VERDICTS",
    "HELD_OUT_PATH_MARKERS",
    "SECURITY_TRIAGE_FAMILY_ID",
    "SECURITY_TRIAGE_OPTIONS",
    "SECURITY_TRIAGE_SLOT",
    "SECURITY_TRIAGE_SOURCE_ID",
    "SecurityTriageRow",
    "build_security_triage_rows",
    "check_heldout_path",
    "evaluate_shift_calibration",
    "write_heldout_shift_benchmark",
]

SECURITY_TRIAGE_FAMILY_ID: Final[str] = "security.triage"
SECURITY_TRIAGE_SOURCE_ID: Final[str] = "lappi/synth-tools"
SECURITY_TRIAGE_SLOT: Final[str] = "triage_class"

#: Actionable security triage classes, intentionally disjoint from the regex oracle
#: in ``fixtures/caller/code-screen-cases.json``.
SECURITY_TRIAGE_OPTIONS: Final[tuple[str, ...]] = (
    "critical_exploit",
    "high_auth_bypass",
    "medium_input_validation",
    "low_hardening",
    "benign_expected",
)

#: Verdicts owned by ``fixtures/caller/code-screen-cases.json`` (regex screen).
CODE_SCREEN_ORACLE_VERDICTS: Final[frozenset[str]] = frozenset(
    {"clean", "secret_like", "pii_email", "pii_phone"}
)

HELD_OUT_PATH_MARKERS: Final[tuple[str, ...]] = ("heldout", "held_out", "held-out")


@dataclass(frozen=True, slots=True)
class SecurityTriageRow:
    """One security-triage example with explicit domain metadata."""

    row_id: str
    domain: str
    split: str
    context: str
    label: str
    request: Request
    gold: GoldAnswer

    def to_json_dict(self) -> dict[str, object]:
        return {
            "row_id": self.row_id,
            "family_id": SECURITY_TRIAGE_FAMILY_ID,
            "source_id": SECURITY_TRIAGE_SOURCE_ID,
            "domain": self.domain,
            "split": self.split,
            "context": self.context,
            "slot": SECURITY_TRIAGE_SLOT,
            "options": list(SECURITY_TRIAGE_OPTIONS),
            "label": self.label,
        }


_IN_DOMAIN_TEMPLATES: Final[tuple[tuple[str, str], ...]] = (
    (
        "critical_exploit",
        "HTTP handler passes raw query param `cmd` directly into "
        "`subprocess.Popen(cmd, shell=True)` without allowlist or escaping on an "
        "unauthenticated endpoint.",
    ),
    (
        "critical_exploit",
        "REST API deserializes untrusted base64 request body via `pickle.loads(payload)` inside "
        "a public webhook receiver.",
    ),
    (
        "high_auth_bypass",
        "JWT middleware verifies token signature only when `alg != 'none'`, accepting unsigned "
        "tokens with `alg: none` as admin.",
    ),
    (
        "high_auth_bypass",
        "Session lookup compares `req.headers['X-Tenant-Id']` without checking that the "
        "authenticated user belongs to that tenant.",
    ),
    (
        "medium_input_validation",
        "Search endpoint interpolates user-supplied `sort_dir` into an `ORDER BY` clause; "
        "parameterized values are used for `WHERE` but not for the column identifier.",
    ),
    (
        "medium_input_validation",
        "File download route joins `BASE_DIR + '/' + filename` without normalizing `..` "
        "segments before checking prefix.",
    ),
    (
        "low_hardening",
        "Internal health endpoint omits `X-Content-Type-Options: nosniff` and "
        "`Cache-Control: no-store` response headers on static JSON status payload.",
    ),
    (
        "low_hardening",
        "TLS client allows TLS 1.2 ciphers including CBC suites on an internal metrics exporter.",
    ),
    (
        "benign_expected",
        "Parameterized SQL query uses bound placeholders `WHERE id = $1` with strict integer "
        "parsing and role check middleware before execution.",
    ),
    (
        "benign_expected",
        "Password verifier compares Argon2id hash with constant-time `hmac.compare_digest` and "
        "rate-limits failed attempts per account.",
    ),
)

_SHIFT_DOMAIN_TEMPLATES: Final[tuple[tuple[str, str], ...]] = (
    (
        "critical_exploit",
        "Kubernetes admission webhook renders Helm values via `sh -c` template interpolation "
        "with cluster-admin ServiceAccount mounted into the pod.",
    ),
    (
        "critical_exploit",
        "CI runner executes `eval \"$PR_BRANCH_NAME\"` inside a workflow with write access to "
        "release signing artifacts.",
    ),
    (
        "high_auth_bypass",
        "gRPC interceptor skips mTLS client certificate CN validation whenever `x-forwarded-for` "
        "header is present on an ingress hop.",
    ),
    (
        "high_auth_bypass",
        "IAM policy grants `sts:AssumeRole` with wildcard `Principal: *` and no external ID "
        "condition on a production deployment role.",
    ),
    (
        "medium_input_validation",
        "CLI archive extractor unpacks tar entries without rejecting symlinks pointing outside "
        "the target extraction directory.",
    ),
    (
        "medium_input_validation",
        "Build plugin fetches remote schema URL from manifest without restricting private RFC1918 "
        "metadata IP ranges (SSRF risk).",
    ),
    (
        "low_hardening",
        "Container image runs as non-root UID 1000 but omits `readOnlyRootFilesystem: true` in "
        "the deployment manifest.",
    ),
    (
        "low_hardening",
        "CLI logs include verbose stack traces with local build paths when `--debug` is unset.",
    ),
    (
        "benign_expected",
        "Rust CLI spawns `git` with explicit "
        "`Command::new(\"git\").args([\"status\", \"--porcelain\"])` without shell "
        "interpolation and validates canonical paths.",
    ),
    (
        "benign_expected",
        "Terraform module enforces KMS encryption at rest, blocks public S3 ACLs, and pins "
        "provider checksums in `.terraform.lock.hcl`.",
    ),
)


def check_heldout_path(path: Path) -> None:
    """Enforce rule 3: held-out benchmark output must carry a ``heldout`` path segment."""
    if ".." in path.parts:
        raise ValueError(f"{path} contains '..'; held-out marker cannot be verified")
    if not any(part.lower() in HELD_OUT_PATH_MARKERS for part in path.parts):
        raise ValueError(
            f"{path} has no path segment in {HELD_OUT_PATH_MARKERS}; "
            "held-out security-triage data must live under a heldout path marker"
        )


def build_security_triage_rows(*, split: str = "heldout_shift") -> list[SecurityTriageRow]:
    """Build deterministic ``security.triage`` rows for ``calibration`` or ``heldout_shift``."""
    assert SECURITY_TRIAGE_OPTIONS and set(SECURITY_TRIAGE_OPTIONS).isdisjoint(
        CODE_SCREEN_ORACLE_VERDICTS
    )
    if split == "calibration":
        domain = "web_api"
        templates = _IN_DOMAIN_TEMPLATES
    elif split == "heldout_shift":
        domain = "cli_infra_cloud"
        templates = _SHIFT_DOMAIN_TEMPLATES
    else:
        raise ValueError(f"unsupported split {split!r}; expected 'calibration' or 'heldout_shift'")

    rows: list[SecurityTriageRow] = []
    for idx, (label, ctx) in enumerate(templates):
        row_id = f"sec-triage:{split}:{idx:03d}"
        req = Request(
            task=SECURITY_TRIAGE_FAMILY_ID,
            context=ctx.encode("utf-8"),
            question=(
                "Which security triage severity and action applies to this code or runtime event?"
            ),
            slots=(ChoiceSlot(name=SECURITY_TRIAGE_SLOT, options=SECURITY_TRIAGE_OPTIONS),),
        )
        gold = GoldAnswer(slot_name=SECURITY_TRIAGE_SLOT, value=label)
        rows.append(
            SecurityTriageRow(
                row_id=row_id,
                domain=domain,
                split=split,
                context=ctx,
                label=label,
                request=req,
                gold=gold,
            )
        )
    return rows


def write_heldout_shift_benchmark(out_dir: Path) -> dict[str, object]:
    """Write the held-out shift benchmark JSONL and manifest, enforcing a ``heldout`` path."""
    check_heldout_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_security_triage_rows(split="heldout_shift")
    jsonl_lines = [json.dumps(r.to_json_dict(), sort_keys=True) for r in rows]
    rows_bytes = ("\n".join(jsonl_lines) + "\n").encode("utf-8")
    rows_path = out_dir / "security-triage-shift-v1.jsonl"
    rows_path.write_bytes(rows_bytes)
    rows_sha = hashlib.sha256(rows_bytes).hexdigest()
    manifest: dict[str, object] = {
        "schema": "qd-security-triage-heldout/v1",
        "family_id": SECURITY_TRIAGE_FAMILY_ID,
        "source_id": SECURITY_TRIAGE_SOURCE_ID,
        "options": list(SECURITY_TRIAGE_OPTIONS),
        "disjoint_from_code_screen_oracle": sorted(CODE_SCREEN_ORACLE_VERDICTS),
        "domain": "cli_infra_cloud",
        "rows_file": rows_path.name,
        "rows_sha256": rows_sha,
        "count": len(rows),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def evaluate_shift_calibration(
    probs: Sequence[Sequence[float]],
    golds: Sequence[int],
    *,
    weights: Sequence[float] | None = None,
    alpha: float = 0.10,
    t_low: float | None = None,
    t_high: float | None = None,
) -> dict[str, float]:
    """Evaluate accuracy, ECE, conformal coverage, and dual-threshold abstention under shift."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(golds, dtype=np.int64)
    if p.ndim != 2 or len(p) != len(y) or len(p) == 0:
        raise ValueError("probs must be non-empty 2D array matching golds length")
    n = len(y)
    preds = np.argmax(p, axis=1)
    confs = p[np.arange(n), preds]
    correct = (preds == y).astype(np.float64)
    accuracy = float(np.mean(correct))

    # 15-bin ECE
    edges = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b in range(15):
        lo, hi = edges[b], edges[b + 1]
        mask = (confs >= lo) & (confs <= hi if b == 14 else confs < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(
                float(np.mean(correct[mask])) - float(np.mean(confs[mask]))
            )

    # Split or covariate-shift-weighted conformal coverage
    scores = 1.0 - p[np.arange(n), y]
    if weights is None:
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        q_hat = float(np.quantile(scores, q_level, method="higher"))
    else:
        # The Rust fit's rule (calibration_fit.rs::weighted_split_conformal_nonconformity): each
        # weight over `sum(w) + max(w)`, the test point's mass, so a cutoff no calibration row
        # reaches is q_hat = 1.0 rather than the largest score.
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != n or not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("weights must be finite, positive and match probs length")
        order = np.argsort(scores, kind="stable")
        cum = np.cumsum(w[order]) / (float(np.sum(w)) + float(np.max(w)))
        idx = int(np.searchsorted(cum, 1.0 - alpha, side="left"))
        q_hat = float(scores[order[idx]]) if idx < n else 1.0
    cutoff = max(0.0, 1.0 - q_hat)
    coverage = float(np.mean(p[np.arange(n), y] >= cutoff))

    abstain_rate = 0.0
    selective_acc = accuracy
    if t_high is not None:
        # The runtime's rule (calibration.rs::CalibrationEntry::should_abstain): every p_cal under
        # t_high abstains, the band under t_low included; t_low only names the band.
        if t_low is not None and t_low > t_high:
            raise ValueError(f"t_low ({t_low}) must be <= t_high ({t_high})")
        abstain = confs < t_high
        abstain_rate = float(np.mean(abstain))
        kept = ~abstain
        selective_acc = float(np.mean(correct[kept])) if np.any(kept) else 0.0

    return {
        "n": float(n),
        "accuracy": accuracy,
        "ece": float(ece),
        "conformal_cutoff": cutoff,
        "conformal_coverage": coverage,
        "abstain_rate": abstain_rate,
        "selective_accuracy": selective_acc,
    }