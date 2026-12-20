"""End-to-end tests for tree-sitter AST normalization and fail-closed decontamination.

Covers:
1. Fail-closed ``apply_exclusions`` when ``path is None`` (bypass allowed only for
   explicit ``purpose="parity"`` builds).
2. Required ``ast_normalization`` metadata in ``attestation.json`` (grammar versions,
   normalization mode, and enforced benchmark sets) verified by ``read_exclusions``.
3. Registration and SHA-256 verification of all seven code/security benchmark target
   suites (HumanEval, MBPP, BigCodeBench, LiveCodeBench, CyberSecEval, SecCodePLT,
   CVEBench) alongside MMLU and CLINC.
4. End-to-end ``qd-ast-norm`` CLI (``metadata``, ``normalize``, ``scan``) canonicalizing
   renamed/commented/reformatted Python and Rust solutions, falling back to lexical
   normalization on syntax-error snippets and unsupported languages, and feeding
   canonicalized code into ``qd-prep containment`` whose attestation passes
   ``read_exclusions``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from containment_scan import (  # noqa: E402
    ast_normalization_block,
    benchmark_target_sets,
    run_containment,
    runnable_scans,
    write_request,
)
from data_fixtures import small_corpus  # noqa: E402

from qd_data.config import DataConfig  # noqa: E402
from qd_data.dedupe import dedupe  # noqa: E402
from qd_data.mixture import build_mixture  # noqa: E402
from qd_data.sources import (  # noqa: E402
    BENCHMARK_TARGET_PREFIX,
    BENCHMARK_TARGET_SPLITS,
    CODE_SEC_BENCHMARK_TARGET_SPLITS,
)
from qd_data.split import SplitReport, split  # noqa: E402
from qd_train.containment_strip import STRIP_RULE, STRIP_VERSION  # noqa: E402
from qd_train.exclusions import (  # noqa: E402
    AST_GRAMMAR_VERSIONS,
    AST_NORMALIZATION_MODE,
    ATTESTATION_NAME,
    ATTESTATION_VERSION,
    EXCLUSIONS_NAME,
    NORMALIZATION_VERSION,
    REQUIRED_ENFORCED_BENCHMARKS,
    ExclusionRefusal,
    apply_exclusions,
    read_exclusions,
)
from qd_train.replay import DEFAULT_N, DEFAULT_THRESHOLD  # noqa: E402


@pytest.fixture(scope="module")
def qd_ast_norm_bin() -> Path:
    """Build and return the ``qd-ast-norm`` binary."""
    proc = subprocess.run(
        ["cargo", "build", "-p", "qd-ast-norm", "--bin", "qd-ast-norm"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.fail(f"cargo build -p qd-ast-norm failed:\n{proc.stderr}")
    binary = REPO / "target" / "debug" / "qd-ast-norm"
    assert binary.is_file(), f"missing binary at {binary}"
    return binary


def _small_report() -> SplitReport:
    config = DataConfig.legacy_v5()
    mixture = build_mixture(small_corpus(18), config=config)
    return split(dedupe(list(mixture.rows), config=config), config=config)


def _write_valid_exclusions(tmp: Path, keys: list[str], corpus: dict[str, Any]) -> Path:
    raw = "".join(f"{k}\n" for k in sorted(keys, key=str.encode)).encode("utf-8")
    (tmp / EXCLUSIONS_NAME).write_bytes(raw)
    att = {
        "version": ATTESTATION_VERSION,
        "tool": "qd-prep containment",
        "n": DEFAULT_N,
        "threshold": DEFAULT_THRESHOLD,
        "export": {
            "template_strip": {
                "applied": True,
                "rule": STRIP_RULE,
                "version": STRIP_VERSION,
            },
            "ast_normalization": ast_normalization_block(),
        },
        "exact_short": {"rule": "exact-short-v2: fixture"},
        "ast_normalization": ast_normalization_block(),
        "normalization": {"version": NORMALIZATION_VERSION, "rule": "fixture"},
        "enforced_targets": ["val", "heldout"],
        "exclusions_sha256": hashlib.sha256(raw).hexdigest(),
        "n_exclusions": len(keys),
        "clean": True,
        "remaining_hits": {"val": 0, "heldout": 0},
        "excluded_from": "train",
        "corpus": corpus,
    }
    (tmp / ATTESTATION_NAME).write_text(json.dumps(att), encoding="utf-8")
    return tmp / EXCLUSIONS_NAME


# --- 1. Fail-closed apply_exclusions ---------------------------------------------------------


def test_apply_exclusions_fails_closed_for_train_and_allows_parity() -> None:
    report = _small_report()
    corpus: dict[str, object] = {"fixture": "fail-closed"}

    with pytest.raises(ExclusionRefusal, match="fail-closed"):
        apply_exclusions(report, None, corpus=corpus)

    with pytest.raises(ExclusionRefusal, match="fail-closed"):
        apply_exclusions(report, None, corpus=corpus, purpose="train")

    with pytest.raises(ExclusionRefusal, match="fail-closed"):
        apply_exclusions(report, None, corpus=corpus, purpose="eval")

    got, exclusions, excluded = apply_exclusions(
        report, None, corpus=corpus, purpose="parity",
    )
    assert got is report
    assert exclusions is None
    assert excluded == ()


def test_pipeline_exclusions_then_contrast_fails_closed_for_train() -> None:
    import real_tokenizer_pipeline as pipeline

    report = _small_report()
    corpus: dict[str, object] = {"fixture": "pipeline-fail-closed"}

    with pytest.raises(ExclusionRefusal, match="fail-closed"):
        pipeline.exclusions_then_contrast(
            report,
            exclude_identity_keys=None,
            corpus=corpus,
            defect_noul=None,
            config=DataConfig.legacy_v5(),
        )

    post = pipeline.exclusions_then_contrast(
        report,
        exclude_identity_keys=None,
        corpus=corpus,
        defect_noul=None,
        config=DataConfig.legacy_v5(),
        purpose="parity",
    )
    assert post.exclusions is None
    assert post.report is report


# --- 2. Attestation AST normalization verification -------------------------------------------


def test_read_exclusions_requires_valid_ast_normalization_metadata(tmp_path: Path) -> None:
    corpus: dict[str, Any] = {"fixture": "ast-meta"}
    listed = _write_valid_exclusions(tmp_path, ["k1", "k2"], corpus)
    assert read_exclusions(listed, corpus=corpus).keys == frozenset({"k1", "k2"})

    def mutate(fn) -> Path:
        sub = tmp_path / f"case_{mutate.counter}"
        mutate.counter += 1
        sub.mkdir()
        path = _write_valid_exclusions(sub, ["k1", "k2"], corpus)
        att_path = sub / ATTESTATION_NAME
        att = json.loads(att_path.read_text(encoding="utf-8"))
        fn(att)
        att_path.write_text(json.dumps(att), encoding="utf-8")
        return path

    mutate.counter = 0

    # Missing ast_normalization altogether
    def drop_ast(att: dict[str, Any]) -> None:
        att.pop("ast_normalization", None)
        att["export"].pop("ast_normalization", None)

    with pytest.raises(ExclusionRefusal, match="missing ast_normalization"):
        read_exclusions(mutate(drop_ast), corpus=corpus)

    # Wrong normalization mode
    def bad_mode(att: dict[str, Any]) -> None:
        att["ast_normalization"]["mode"] = "raw-only"

    with pytest.raises(ExclusionRefusal, match=r"ast_normalization\.mode"):
        read_exclusions(mutate(bad_mode), corpus=corpus)

    # Mismatched grammar version
    def bad_grammar(att: dict[str, Any]) -> None:
        att["ast_normalization"]["grammar_versions"]["tree-sitter-rust"] = "0.21.0"

    with pytest.raises(ExclusionRefusal, match="grammar_versions is"):
        read_exclusions(mutate(bad_grammar), corpus=corpus)

    # Missing an enforced benchmark suite
    def missing_bench(att: dict[str, Any]) -> None:
        att["ast_normalization"]["enforced_benchmarks"] = [
            b for b in REQUIRED_ENFORCED_BENCHMARKS if b != "cve-bench"
        ]

    with pytest.raises(ExclusionRefusal, match="missing required benchmark"):
        read_exclusions(mutate(missing_bench), corpus=corpus)


# --- 3. Hash-pinned benchmark target registration --------------------------------------------


def test_all_seven_code_and_security_suites_registered_and_sha_checked(tmp_path: Path) -> None:
    expected_code_sec = {
        "princeton-nlp/SWE-bench": "swe-bench",
        "princeton-nlp/SWE-bench_Lite": "swe-bench-lite",
        "czlll/Loc-Bench_V1": "loc-bench-v1",
        "openai/openai_humaneval": "humaneval",
        "google-research-datasets/mbpp": "mbpp",
        "bigcode/bigcodebench": "bigcodebench",
        "livecodebench/code_generation_lite": "livecodebench",
        "meta-llama/PurpleLlama-CyberSecEval": "cyberseceval",
        "Virtue-AI-HUB/SecCodePLT": "seccodeplt",
        "uiuc-kang-lab/cve-bench": "cve-bench",
        "microsoft/CodeReviewer": "codereviewer",
        "zenodo/TSSB-3M": "tssb-3m",
    }
    for dataset, prefix in expected_code_sec.items():
        assert dataset in CODE_SEC_BENCHMARK_TARGET_SPLITS
        assert dataset in BENCHMARK_TARGET_SPLITS
        assert BENCHMARK_TARGET_PREFIX[dataset] == prefix

    root = tmp_path / "bench_cache"
    entries: list[dict[str, Any]] = []

    def add_suite(dataset: str, split_name: str, rows: list[dict[str, Any]]) -> Path:
        d = root / dataset.replace("/", "__") / "pinned"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{split_name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        entries.append({
            "dataset": dataset,
            "jsonl": str(path),
            "rows": len(rows),
            "jsonl_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "n_intent_names": None,
        })
        return path

    add_suite("cais/mmlu", "test", [
        {"question": "Q1?", "subject": "cs", "choices": ["a", "b", "c", "d"], "answer": 0},
    ])
    add_suite("cais/mmlu", "dev", [
        {"question": "Q2?", "subject": "cs", "choices": ["a", "b", "c", "d"], "answer": 1},
    ])
    add_suite("clinc/clinc_oos", "test", [{"text": "check my balance", "intent": "balance"}])

    cve_path: Path | None = None
    for dataset, splits in CODE_SEC_BENCHMARK_TARGET_SPLITS.items():
        for split_name in sorted(splits):
            fn_slug = BENCHMARK_TARGET_PREFIX[dataset].replace("-", "_")
            p = add_suite(dataset, split_name, [
                {
                    "task_id": f"{dataset}:0",
                    "prompt": f"def solve_{fn_slug}(x):\n    return x\n",
                },
            ])
            if dataset == "uiuc-kang-lab/cve-bench":
                cve_path = p

    record = root / "fetch-record.json"
    record.write_text(json.dumps(entries), encoding="utf-8")

    targets = {t.name: t for t in benchmark_target_sets(record)}
    for name in expected_code_sec.values():
        assert name in targets
        assert len(targets[name].rows) >= 1

    # Tampering with a code/security suite cache is refused via SHA-256 check.
    assert cve_path is not None
    cve_path.write_text(cve_path.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="sha256"):
        benchmark_target_sets(record)


# --- 4. End-to-end qd-ast-norm CLI & qd-prep integration -------------------------------------


def test_qd_ast_norm_metadata_matches_python_contract(qd_ast_norm_bin: Path) -> None:
    proc = subprocess.run(
        [str(qd_ast_norm_bin), "metadata"],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    assert meta["mode"] == AST_NORMALIZATION_MODE
    assert meta["grammar_versions"] == AST_GRAMMAR_VERSIONS


def test_qd_ast_norm_scan_catches_renamed_and_unparseable_solutions(
    qd_ast_norm_bin: Path, tmp_path: Path,
) -> None:
    py_target = (
        "def has_close_elements(numbers, threshold):\n"
        "    for idx, elem in enumerate(numbers):\n"
        "        for idx2, elem2 in enumerate(numbers):\n"
        "            if idx != idx2:\n"
        "                distance = abs(elem - elem2)\n"
        "                if distance < threshold:\n"
        "                    return True\n"
        "    return False\n"
    )
    py_renamed = (
        "# Rewritten HumanEval/0 solution\n"
        "def check_near(vals, limit):\n"
        "    '''Docstring added to evade raw n-gram matching.'''\n"
        "    for i, a in enumerate(vals):\n"
        "        for j, b in enumerate(vals):\n"
        "            if i != j:\n"
        "                gap = abs(a - b)\n"
        "                if gap < limit:\n"
        "                    return True\n"
        "    return False\n"
    )
    rs_target = (
        "pub fn sum_even(values: &[i64]) -> i64 {\n"
        "    let mut total: i64 = 0;\n"
        "    for item in values {\n"
        "        if item % 2 == 0 {\n"
        "            total += *item;\n"
        "        }\n"
        "    }\n"
        "    total\n"
        "}\n"
    )
    rs_renamed = (
        "// Renamed + reformatted Rust solution\n"
        "pub fn add_evens(\n"
        "    xs: &[i64],\n"
        ") -> i64 {\n"
        "    let mut acc: i64 = 0;\n"
        "    for n in xs {\n"
        "        if n % 2 == 0 {\n"
        "            acc += *n;\n"
        "        }\n"
        "    }\n"
        "    acc\n"
        "}\n"
    )
    broken_target = "def broken(a, b: return a + b + 1 + 2 + 3 + 4 + 5"
    broken_cand = "# comment\ndef broken(a, b: return a + b + 1 + 2 + 3 + 4 + 5"
    clean_cand = (
        "def factorial(n):\n"
        "    out = 1\n"
        "    while n > 1:\n"
        "        out *= n\n"
        "        n -= 1\n"
        "    return out\n"
    )

    targets_path = tmp_path / "targets.jsonl"
    targets_path.write_text(
        "\n".join([
            json.dumps({"id": "humaneval/0", "text": py_target, "lang": "python"}),
            json.dumps({"id": "rust/0", "text": rs_target, "lang": "rust"}),
            json.dumps({"id": "broken/0", "text": broken_target, "lang": "python"}),
        ]) + "\n",
        encoding="utf-8",
    )
    cands_path = tmp_path / "candidates.jsonl"
    cands_path.write_text(
        "\n".join([
            json.dumps({"id": "train:py_renamed", "text": py_renamed, "lang": "python"}),
            json.dumps({"id": "train:rs_renamed", "text": rs_renamed, "lang": "rust"}),
            json.dumps({"id": "train:broken", "text": broken_cand, "lang": "python"}),
            json.dumps({"id": "train:clean", "text": clean_cand, "lang": "python"}),
        ]) + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            str(qd_ast_norm_bin),
            "scan",
            "--targets", str(targets_path),
            "--candidates", str(cands_path),
            "--n", "8",
            "--threshold", "0.5",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    hits_by_cand = {h["candidate_id"]: h for h in report["hits"]}
    assert set(hits_by_cand) == {"train:py_renamed", "train:rs_renamed", "train:broken"}
    assert "train:clean" not in hits_by_cand
    assert hits_by_cand["train:py_renamed"]["score"] == 1.0
    assert hits_by_cand["train:py_renamed"]["candidate_mode"] == "ast_canonical_v1"
    assert hits_by_cand["train:rs_renamed"]["score"] == 1.0
    assert hits_by_cand["train:rs_renamed"]["candidate_mode"] == "ast_canonical_v1"
    assert hits_by_cand["train:broken"]["score"] == 1.0
    assert hits_by_cand["train:broken"]["candidate_mode"] == "lexical_fallback_v1"


def test_canonicalized_code_flows_into_qd_prep_and_passes_read_exclusions(
    qd_ast_norm_bin: Path, qd_prep_bin: Path, tmp_path: Path,
) -> None:
    """End-to-end: canonicalize code via qd-ast-norm, scan via pure-Rust qd-prep containment,
    and verify the resulting exclusions.txt + attestation.json with read_exclusions."""
    from containment_scan import ScanSet

    def canon(text: str, lang: str) -> str:
        payload = json.dumps({"id": "row", "text": text, "lang": lang}) + "\n"
        proc = subprocess.run(
            [str(qd_ast_norm_bin), "normalize", "--lang", lang],
            input=payload,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip())["text"]

    bench_py = (
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    )
    train_renamed_py = (
        "# Copied benchmark with renamed vars\n"
        "def find_idx(xs, needle):\n"
        "    left, right = 0, len(xs) - 1\n"
        "    while left <= right:\n"
        "        center = (left + right) // 2\n"
        "        if xs[center] == needle:\n"
        "            return center\n"
        "        if xs[center] < needle:\n"
        "            left = center + 1\n"
        "        else:\n"
        "            right = center - 1\n"
        "    return -1\n"
    )
    train_clean_py = (
        "def greet_user(name):\n"
        "    greeting = f'hello {name}'\n"
        "    return greeting.upper()\n"
    )

    sets = [
        ScanSet("train", [
            ("train:renamed", "train:renamed", "code", canon(train_renamed_py, "python")),
            ("train:clean", "train:clean", "code", canon(train_clean_py, "python")),
        ], 0),
        ScanSet("val", [
            ("val:unrelated", "val:unrelated", "general",
             "alpha beta gamma delta epsilon zeta eta theta iota kappa"),
        ], 0),
        ScanSet("heldout", [
            ("heldout:unrelated", "heldout:unrelated", "general",
             "one two three four five six seven eight nine ten eleven"),
        ], 0),
        ScanSet("target:humaneval-test", [
            ("humaneval:0", "humaneval:0", "humaneval", canon(bench_py, "python")),
        ], 0),
    ]
    corpus: dict[str, object] = {"fixture": "ast-to-qd-prep"}
    req_path = tmp_path / "req.bin"
    with req_path.open("wb") as fh:
        write_request(
            fh,
            sets,
            runnable_scans(sets),
            corpus=corpus,
            export={
                "template_strip": {
                    "applied": True,
                    "version": STRIP_VERSION,
                    "rule": STRIP_RULE,
                },
                "ast_normalization": ast_normalization_block(),
            },
            checks=[("fixture_check", 2, "ok")],
        )
    out = tmp_path / "out"
    run_containment(qd_prep_bin, req_path, out, threads=2, timeout_s=120.0)
    exclusions = read_exclusions(out / EXCLUSIONS_NAME, corpus=corpus)
    assert exclusions.keys == frozenset({"train:renamed"})
