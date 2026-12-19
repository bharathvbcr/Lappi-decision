"""Failing-before-change tests for unified pinned target manifest & PR/SWE/Security AST containment.

Covers:
1. ``pr.*``, ``swe.*``, and ``security.*`` rows with modified comments/literals match benchmark
   targets in pure-Rust ``qd-prep containment`` via ``is_code_family``.
2. ``pr.*``, ``swe.*``, and ``security.*`` rows with renamed variables match benchmark targets
   when routed through ``qd-ast-norm`` (``ID_0``, ``ID_1``, ... + ``lexical_fallback_v1``) into
   ``qd-prep containment``.
3. Canonical manifest parity between ``data/targets/benchmark-targets-v1.json``,
   ``python/qd_data/sources.py``, ``python/qd_data/target_manifest.py``, and Rust
   ``crates/qd-preflight/src/train_data.rs`` (exact 15 target names, exact 14 suites, zero
   all-zero SHA-256 entries).
4. Fail-closed rejection of missing, empty, or all-zero ``sha256`` in both Python and Rust.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import cargo_binary  # noqa: E402
from containment_scan import (  # noqa: E402
    ScanSet,
    ScanSpec,
    ast_normalization_block,
    run_containment,
    write_request,
)

from qd_data.sources import (  # noqa: E402
    BENCHMARK_TARGET_PREFIX,
    BENCHMARK_TARGET_SHA256_PINS,
    BENCHMARK_TARGET_SPLITS,
)
from qd_data.target_manifest import (  # noqa: E402
    DEFAULT_TARGET_MANIFEST,
    REQUIRED_BENCHMARK_SUITES,
    load_target_manifest,
)
from qd_train.exclusions import (  # noqa: E402
    REQUIRED_ENFORCED_BENCHMARKS,
    required_benchmark_target_names,
)

ALL_ZERO_SHA256 = "0" * 64

EXPECTED_CANONICAL_TARGETS = (
    "mmlu-dev",
    "mmlu-test",
    "clinc-test",
    "swe-bench",
    "swe-bench-lite",
    "loc-bench-v1",
    "humaneval",
    "mbpp",
    "bigcodebench",
    "livecodebench",
    "cyberseceval",
    "seccodeplt",
    "cve-bench",
    "codereviewer",
    "tssb-3m",
)


@pytest.fixture(scope="module")
def qd_ast_norm_bin() -> Path:
    return cargo_binary("QD_AST_NORM_BIN", "qd-ast-norm", "qd-ast-norm", release=False)


@pytest.fixture(scope="module")
def train_data_bin() -> Path:
    return cargo_binary("QD_TRAIN_DATA_BIN", "qd-preflight", "qd-train-data", release=False)


def test_pr_swe_security_families_are_scanned_by_lex_norm_in_qd_prep(
    qd_prep_bin: Path, tmp_path: Path,
) -> None:
    """``is_code_family`` in ``qd-prep`` must cover ``pr.*``, ``swe.*``, and ``security.*``."""
    target_code = (
        "def verify_token(secret, payload):\n"
        "    # verify hmac digest\n"
        "    if not secret or not payload:\n"
        "        return 'missing_input'\n"
        "    expected = compute_mac(secret, payload, 32)\n"
        "    return expected == payload\n"
    )
    # Heavily commented / literal-swapped variant that evades raw 8-grams but matches lex-norm-v1.
    commented_variant = (
        "def verify_token(secret, payload):\n"
        "    # rewritten comment line one\n"
        "    if not secret or not payload:\n"
        "        # rewritten comment line two\n"
        "        return 'totally_different_error_message_here'\n"
        "    # rewritten comment line three\n"
        "    expected = compute_mac(secret, payload, 9999)\n"
        "    # rewritten comment line four\n"
        "    return expected == payload\n"
    )
    clean_code = (
        "def parse_csv_headers(raw_lines):\n"
        "    return [col.strip().lower() for col in raw_lines[0].split(',')]\n"
    )

    sets = [
        ScanSet(
            name="train",
            unrenderable={},
            rows=(
                ("pr-1#slot", "id-pr-1", "pr.review", commented_variant),
                ("swe-1#slot", "id-swe-1", "swe.patch", commented_variant),
                ("sec-1#slot", "id-sec-1", "security.vuln", commented_variant),
                ("pr-clean#slot", "id-pr-clean", "pr.review", clean_code),
            ),
        ),
        ScanSet(
            name="target:cyberseceval",
            unrenderable={},
            rows=(("cse-0", "cse-0", "target:cyberseceval", target_code),),
        ),
    ]
    req = tmp_path / "req.bin"
    with req.open("wb") as fh:
        write_request(
            fh,
            sets,
            [ScanSpec(source="train", target="target:cyberseceval", enforced=True)],
            corpus={"fixture": "pr-swe-security-lex-norm"},
            export={"ast_normalization": ast_normalization_block()},
            checks=[
                ("identity_disjoint", 2, "fixture"),
                ("near_duplicate_disjoint", 2, "fixture"),
                ("repo_disjoint", 2, "fixture"),
            ],
        )
    out = tmp_path / "out"
    run_containment(qd_prep_bin, req, out, threads=2, timeout_s=120.0)
    keys = set((out / "exclusions.txt").read_text(encoding="utf-8").splitlines())
    assert {"id-pr-1", "id-swe-1", "id-sec-1"} <= keys
    assert "id-pr-clean" not in keys


def test_pr_swe_security_renamed_variable_clones_caught_by_ast_norm(
    qd_ast_norm_bin: Path, qd_prep_bin: Path, tmp_path: Path,
) -> None:
    """Variable-renamed clones in ``pr.*``, ``swe.*``, and ``security.*`` rows are caught."""
    from containment_scan import ast_canonicalize_sets

    bench_code = (
        "def sanitize_path(base_dir, user_path):\n"
        "    resolved = os.path.realpath(os.path.join(base_dir, user_path))\n"
        "    if not resolved.startswith(os.path.realpath(base_dir)):\n"
        "        raise ValueError('path traversal')\n"
        "    return resolved\n"
    )
    renamed_clone = (
        "# Renamed variables for PR / SWE / Security clone test\n"
        "def check_safe_target(root_folder, rel_input):\n"
        "    abs_candidate = os.path.realpath(os.path.join(root_folder, rel_input))\n"
        "    if not abs_candidate.startswith(os.path.realpath(root_folder)):\n"
        "        raise ValueError('escape detected')\n"
        "    return abs_candidate\n"
    )
    broken_target = "def broken_sec(buf, limit: return buf[:limit] + 'x' + 'y' + 'z'"
    broken_clone = (
        "# edited comment\ndef broken_sec(buf, limit: return buf[:limit] + 'x' + 'y' + 'z'"
    )
    clean_code = "def greet(who):\n    return 'hello ' + who.strip()\n"

    raw_sets = [
        ScanSet(
            name="train",
            unrenderable={},
            rows=(
                ("pr-ast#slot", "id-pr-ast", "pr.review", renamed_clone),
                ("swe-ast#slot", "id-swe-ast", "swe.patch", renamed_clone),
                ("sec-ast#slot", "id-sec-ast", "security.audit", renamed_clone),
                ("sec-broken#slot", "id-sec-broken", "security.audit", broken_clone),
                ("clean#slot", "id-clean", "pr.review", clean_code),
            ),
        ),
        ScanSet(
            name="target:seccodeplt",
            unrenderable={},
            rows=(
                ("scp-0", "scp-0", "target:seccodeplt", bench_code),
                ("scp-1", "scp-1", "target:seccodeplt", broken_target),
            ),
        ),
    ]
    canon_sets = ast_canonicalize_sets(
        raw_sets,
        ast_norm_bin=qd_ast_norm_bin,
        default_lang="python",
    )
    req = tmp_path / "ast-req.bin"
    with req.open("wb") as fh:
        write_request(
            fh,
            canon_sets,
            [ScanSpec(source="train", target="target:seccodeplt", enforced=True)],
            corpus={"fixture": "pr-swe-security-ast"},
            export={"ast_normalization": ast_normalization_block()},
            checks=[
                ("identity_disjoint", 2, "fixture"),
                ("near_duplicate_disjoint", 2, "fixture"),
                ("repo_disjoint", 2, "fixture"),
            ],
        )
    out = tmp_path / "ast-out"
    run_containment(qd_prep_bin, req, out, threads=2, timeout_s=120.0)
    keys = set((out / "exclusions.txt").read_text(encoding="utf-8").splitlines())
    assert {"id-pr-ast", "id-swe-ast", "id-sec-ast", "id-sec-broken"} <= keys
    assert "id-clean" not in keys


def test_manifest_and_sources_parity_and_non_zero_sha256() -> None:
    """``benchmark-targets-v1.json``, ``sources.py``, ``exclusions.py``, and Rust ``train_data.rs``
    must expose the exact same canonical suites/names and zero all-zero SHA-256 entries."""
    manifest = load_target_manifest(DEFAULT_TARGET_MANIFEST, require_all_suites=True)
    manifest_names = tuple(e.name for e in manifest.targets)
    assert manifest_names == EXPECTED_CANONICAL_TARGETS

    # Zero all-zero SHA-256 entries in manifest and sources.py pins.
    for entry in manifest.targets:
        assert entry.sha256 != ALL_ZERO_SHA256, f"{entry.name} still has all-zero sha256"
        assert re.fullmatch(r"[0-9a-f]{64}", entry.sha256)

    assert sorted(BENCHMARK_TARGET_SHA256_PINS) == sorted(EXPECTED_CANONICAL_TARGETS)
    for name, digest in BENCHMARK_TARGET_SHA256_PINS.items():
        assert digest != ALL_ZERO_SHA256, f"{name} pin is all-zero"
        assert digest == manifest.by_name()[name].sha256

    # sources.py splits/prefixes cover every source_id in the manifest.
    manifest_source_ids = {e.source_id for e in manifest.targets}
    assert set(BENCHMARK_TARGET_SPLITS) == manifest_source_ids
    assert set(BENCHMARK_TARGET_PREFIX) == manifest_source_ids

    # exclusions.py required benchmark names match manifest names identically.
    assert tuple(sorted(EXPECTED_CANONICAL_TARGETS)) == REQUIRED_ENFORCED_BENCHMARKS
    assert required_benchmark_target_names() == tuple(
        f"target:{name}" for name in sorted(EXPECTED_CANONICAL_TARGETS)
    )

    # Rust REQUIRED_MANIFEST_SUITES matches Python REQUIRED_BENCHMARK_SUITES identically.
    rust_src = (REPO / "crates" / "qd-preflight" / "src" / "train_data.rs").read_text(
        encoding="utf-8"
    )
    match = re.search(
        r"pub const REQUIRED_MANIFEST_SUITES:\s*\[&str;\s*\d+\]\s*=\s*\[(.*?)\];",
        rust_src,
        re.DOTALL,
    )
    assert match is not None, "could not find REQUIRED_MANIFEST_SUITES in train_data.rs"
    rust_suites = tuple(re.findall(r'"([^"]+)"', match.group(1)))
    assert rust_suites == REQUIRED_BENCHMARK_SUITES


def test_fail_closed_rejects_missing_empty_or_all_zero_sha256_in_python_and_rust(
    train_data_bin: Path, tmp_path: Path,
) -> None:
    """Both Python ``load_target_manifest`` and Rust ``qd-train-data`` reject missing, empty, or
    all-zero ``sha256`` entries fail-closed."""
    base = json.loads(DEFAULT_TARGET_MANIFEST.read_text(encoding="utf-8"))
    clean_ex = tmp_path / "clean.jsonl"
    clean_ex.write_text(
        json.dumps({
            "id": "r1",
            "source_id": "bigcode/commitpackft",
            "family_id": "code.defect_class",
            "context": "unrelated clean training example about marine biology and coral reefs",
            "options": ["yes", "no"],
        }) + "\n",
        encoding="utf-8",
    )

    for label, bad_val in (
        ("all_zero", ALL_ZERO_SHA256),
        ("empty", ""),
        ("missing", None),
    ):
        mutated = json.loads(json.dumps(base))
        if bad_val is None:
            mutated["targets"][0].pop("sha256", None)
        else:
            mutated["targets"][0]["sha256"] = bad_val
        bad_manifest = tmp_path / f"bad-{label}.json"
        bad_manifest.write_text(json.dumps(mutated, indent=2), encoding="utf-8")

        with pytest.raises(ValueError, match="sha256"):
            load_target_manifest(bad_manifest, require_all_suites=False)

        proc = subprocess.run(
            [
                str(train_data_bin),
                "--train", str(clean_ex),
                "--target-manifest", str(bad_manifest),
                "--target-dir", str(tmp_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 3, f"{label}: {proc.stdout}\n{proc.stderr}"
        assert "RESULT: NotRun" in proc.stdout
