"""Shared parity oracle and Python ingestion tests for unified Rust ``qd-prep screen``.

The oracle is ``fixtures/caller/code-screen-cases.json``. Rust's
``crates/qd-prep/src/code_screen.rs`` runs the exact same cases in-process, and Python's
``python/qd_data/code_screen.py`` delegates every call to ``qd-prep screen`` with zero
duplicated prefix lists or detector parsers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

import build_commitpackft_pool as cp_builder  # noqa: E402

import qd_data.code_screen as code_screen_mod  # noqa: E402
from qd_data.code_screen import (  # noqa: E402
    PREP_BIN_ENV,
    CodeScreenUnavailable,
    screen_batch,
    screen_code,
    screen_code_fields,
    secret_like_prefix,
)
from qd_data.config import DataConfig  # noqa: E402
from qd_data.dedupe import dedupe  # noqa: E402
from qd_data.general import MMLU_FAMILY, rewrite_mmlu  # noqa: E402
from qd_data.loaders import MmluRow, read_jsonl  # noqa: E402
from qd_data.manifest import build_manifests  # noqa: E402
from qd_data.mixture import MixtureResult, RowRefused, _request, build_mixture  # noqa: E402
from qd_data.pool_builder import build_pool  # noqa: E402
from qd_data.rows import DataRow, GoldAnswer  # noqa: E402
from qd_data.schema import ChoiceSlot, Request  # noqa: E402
from qd_data.split import HELD_OUT, split  # noqa: E402
from qd_train.artifacts import ShardContractViolation  # noqa: E402
from qd_train.remap import RemapTable  # noqa: E402
from qd_train.shards import write_shards  # noqa: E402
from qd_train.tristate import Ran  # noqa: E402

ORACLE = json.loads((REPO / "fixtures/caller/code-screen-cases.json").read_text(encoding="utf-8"))


def _case_text(case: dict[str, object]) -> str:
    if "text" in case:
        return str(case["text"])
    parts = case["parts"]
    assert isinstance(parts, list)
    return "".join(str(p) for p in parts)


@pytest.mark.usefixtures("qd_prep")
def test_every_oracle_case_matches_its_verdict_in_batch() -> None:
    cases = ORACLE["cases"]
    texts = [_case_text(c) for c in cases]
    verdicts = screen_batch([(t,) for t in texts])
    for case, text, verdict in zip(cases, texts, verdicts, strict=True):
        got = verdict or "clean"
        assert got == case["expect"], f"case={case['name']!r} text={text!r}"


@pytest.mark.usefixtures("qd_prep")
def test_no_duplicate_prefix_list_and_all_six_missed_classes_caught() -> None:
    assert not hasattr(code_screen_mod, "SECRET_PREFIXES")
    source_text = (REPO / "python/qd_data/code_screen.py").read_text(encoding="utf-8")
    for forbidden_literal in ("sk-ant-", "ghp_", "AKIA", "sk_live_", "eyJ"):
        assert forbidden_literal not in source_text

    previously_missed = [
        ("stripe_live", "key = '" + "sk_li" + "ve_0123456789abcdef'"),
        ("huggingface", "token = '" + "hf_" + "0123456789abcdef'"),
        (
            "jwt",
            "eyJ"
            + "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            + "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
            + "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
        ),
        ("bearer", "Authorization: Bear" + "er a1b2c3d4e5f6g7h8i9j0"),
        ("db_url_cred", "postg" + "res://admin:s3cr3tP4ss!@db.prod.internal:5432/app"),
        ("kv_secret", "api_key = '" + "super_secr" + "et_prod_value_99'"),
        ("high_entropy", "val = '" + "k9P3mX7qL2vN8wR4" + "tY6zB1cD5fG0hJ8kM2nQ'"),
    ]
    for label, text in previously_missed:
        assert screen_code(text) == "secret_like", f"missed {label}"
        assert secret_like_prefix(text) is not None, f"missing detail for {label}"


def test_wrapper_fails_closed_when_qd_prep_is_missing_or_outdated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "does-not-exist-qd-prep"
    monkeypatch.setenv(PREP_BIN_ENV, str(missing))
    with pytest.raises(CodeScreenUnavailable):
        screen_code("fn clean() {}")

    # Simulate an outdated binary that exits non-zero on `screen`.
    outdated = tmp_path / "outdated-qd-prep"
    outdated.write_text("#!/bin/sh\necho 'error: unrecognized subcommand screen' >&2\nexit 2\n")
    outdated.chmod(0o755)
    monkeypatch.setenv(PREP_BIN_ENV, str(outdated))
    with pytest.raises(CodeScreenUnavailable, match="exited 2"):
        screen_batch([("fn clean() {}",)])


@pytest.mark.usefixtures("qd_prep")
def test_mixture_and_general_funnel_refuse_and_count_secrets_and_pii() -> None:
    from qd_data.config import DataConfig
    from qd_data.general import CSQA_FAMILY, MMLU_FAMILY, rewrite_csqa, rewrite_mmlu
    from qd_data.loaders import CsqaRow, MmluRow
    from qd_data.mixture import RowRefused, _request
    from qd_data.schema import ChoiceSlot

    cfg = DataConfig(benchmark_eval_splits_are_targets=False)

    # Direct _request funnel: context and option screening
    with pytest.raises(RowRefused) as exc_info:
        _request(
            family_id=MMLU_FAMILY,
            context="Use " + "sk_" + "live_0123456789abcdef0123 to authenticate",
            slots=(ChoiceSlot(name="answer", options=("yes", "no")),),
            example_id="ex-1",
        )
    assert exc_info.value.reason_code == "secret_like"

    with pytest.raises(RowRefused) as exc_info:
        _request(
            family_id=MMLU_FAMILY,
            context="Which contact is correct?",
            slots=(ChoiceSlot(name="answer", options=("alice@example.com", "none")),),
            example_id="ex-2",
        )
    assert exc_info.value.reason_code == "pii_email"

    with pytest.raises(RowRefused) as exc_info:
        _request(
            family_id=MMLU_FAMILY,
            context="Token literal: " + "k9M3pQ7vR2xL8nW4" + "bY6cZ1fT5jH0dA3e",
            slots=(ChoiceSlot(name="answer", options=("A", "B")),),
            example_id="ex-3",
        )
    assert exc_info.value.reason_code == "secret_like"

    # general.py rewrite_mmlu rejects secret in question
    bad_mmlu = MmluRow(
        subject="computer_security",
        question="What does Authorization: Bea" + "rer a1b2c3d4e5f6g7h8i9j0 grant?",
        choices=("read", "write", "admin", "none"),
        answer_index=0,
        upstream_split="dev",
    )
    with pytest.raises(RowRefused) as exc_info:
        rewrite_mmlu(bad_mmlu, family_id=MMLU_FAMILY, index=0, config=cfg)
    assert exc_info.value.reason_code == "secret_like"

    # general.py rewrite_csqa rejects phone in choice text
    bad_csqa = CsqaRow(
        qid="q1",
        question="Where do you call for help?",
        concept="support",
        labels=("A", "B"),
        texts=("Call +1 (415) 555-1234", "Look online"),
        answer_key="A",
        upstream_split="train",
    )
    with pytest.raises(RowRefused) as exc_info:
        rewrite_csqa(bad_csqa, family_id=CSQA_FAMILY, index=0, config=cfg)
    assert exc_info.value.reason_code == "pii_phone"


@pytest.mark.usefixtures("qd_prep")
def test_loaders_read_jsonl_screens_and_counts_refusals(tmp_path: Path) -> None:
    from qd_data.loaders import read_jsonl

    jsonl = tmp_path / "raw.jsonl"
    rows = [
        {"id": "1", "text": "clean row with uuid 550e8400-e29b-41d4-a716-446655440000"},
        {"id": "2", "text": "secret " + "hf_" + "AbCdEfGhIjKlMnOpQrSt"},
        {"id": "3", "text": "entropy " + "k9M3pQ7vR2xL8nW4" + "bY6cZ1fT5jH0dA3e"},
        {"id": "4", "nested": {"author": "alice@example.com"}},
        {"id": "5", "choices": ["(415) 555-1234", "other"]},
    ]
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    refused: dict[str, int] = {}
    kept, capped = read_jsonl(jsonl, limit=100, max_row_bytes=4096, refused=refused)
    assert not capped
    assert [r["id"] for r in kept] == ["1"]
    assert refused == {
        "secret_like": 2,
        "pii_email": 1,
        "pii_phone": 1,
    }


@pytest.mark.usefixtures("qd_prep")
def test_pool_builder_drops_secrets_and_pii_and_keeps_clean_code_byte_identical(
    tmp_path: Path,
) -> None:
    clean_swift = "@MainActor\nfinal class AppState {\n    func tick() -> Int { 1 }\n}\n"
    clean_py = "@dataclass\nclass Point:\n    x: int\n"
    (tmp_path / "clean.swift").write_text(clean_swift, encoding="utf-8")
    (tmp_path / "clean.py").write_text(clean_py, encoding="utf-8")
    (tmp_path / "secret.py").write_text(
        'TOKEN = "' + "ghp_" + '0123456789abcdef"\n', encoding="utf-8"
    )
    (tmp_path / "email.py").write_text("# owner: alice@example.com\nx = 1\n", encoding="utf-8")
    (tmp_path / "phone.py").write_text('SUPPORT = "(415) 555-1234"\n', encoding="utf-8")

    report = build_pool(tmp_path, repo="demo/repo", licence="MIT")
    by_path = {r.path: r.source for r in report.records}
    assert by_path == {"clean.swift": clean_swift, "clean.py": clean_py}
    assert report.skipped["secret_like"] == 1
    assert report.skipped["pii_email"] == 1
    assert report.skipped["pii_phone"] == 1


def test_pool_builder_fails_closed_without_qd_prep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "clean.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv(PREP_BIN_ENV, str(tmp_path / "missing-qd-prep"))
    with pytest.raises(CodeScreenUnavailable):
        build_pool(tmp_path, repo="demo/repo", licence="MIT")


def _cp_row(commit: str, old_contents: str, new_contents: str) -> dict[str, str]:
    return {
        "commit": commit,
        "repos": "example/demo",
        "old_file": "src/a.py",
        "new_file": "src/a.py",
        "old_contents": old_contents,
        "new_contents": new_contents,
        "subject": "update",
        "message": "update\n",
        "lang": "Python",
        "license": "mit",
    }


@pytest.mark.usefixtures("qd_prep")
def test_build_commitpackft_pool_screens_both_old_and_new_contents(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    clean_old = "@dataclass\nclass A:\n    x: int = 1\n"
    clean_new = "@dataclass\nclass A:\n    x: int = 2\n"
    rows = [
        _cp_row("c1", clean_old, clean_new),
        # Secret hidden only in old_contents (removed in new_contents)
        _cp_row("c2", 'KEY = "' + "AK" + 'IA0123456789ab"\n', "KEY = os.environ['KEY']\n"),
        # Email in new_contents
        _cp_row("c3", "x = 1\n", "# contact bob@company.org\nx = 2\n"),
        # Phone in old_contents
        _cp_row("c4", "TEL = '+44 20 7946 0958'\n", "TEL = ''\n"),
    ]
    (src_dir / "python.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    out_path = tmp_path / "pool.jsonl"
    report = cp_builder.build(src_dir, out_path, max_records=None)

    assert report["records"] == 1
    dropped = report["dropped_by_reason"]
    assert isinstance(dropped, dict)
    assert dropped["secret_like"] == 1
    assert dropped["pii_email"] == 1
    assert dropped["pii_phone"] == 1

    emitted = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(emitted) == 1
    assert emitted[0]["source"] == clean_new
    assert emitted[0]["prior_source"] == clean_old
    assert emitted[0]["hunks"] == [{"start_line": 3, "end_line": 3}]


def test_build_commitpackft_pool_fails_closed_without_qd_prep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "python.jsonl").write_text(
        json.dumps(_cp_row("c1", "x = 1\n", "x = 2\n")) + "\n", encoding="utf-8"
    )
    monkeypatch.setenv(PREP_BIN_ENV, str(tmp_path / "missing-qd-prep"))
    with pytest.raises(CodeScreenUnavailable):
        cp_builder.build(src_dir, tmp_path / "pool.jsonl", max_records=None)


@pytest.mark.usefixtures("qd_prep")
def test_screen_code_fields_checks_all_arguments() -> None:
    assert screen_code_fields("clean", "alice@example.com") == "pii_email"
    assert screen_code_fields("clean", "@MainActor\nfunc a() {}") is None


@pytest.mark.usefixtures("qd_prep")
def test_loaders_read_jsonl_rejects_tainted_rows_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "rows.jsonl"
    rows = [
        {"id": "1", "text": "clean question about physics"},
        {"id": "2", "text": "leak " + "sk_li" + "ve_0123456789abcdef"},
        {"id": "3", "nested": {"contact": "alice@example.com"}},
        {"id": "4", "list": ["ok", "call 415-555-1234"]},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    loaded, capped = read_jsonl(path, limit=100, max_row_bytes=4096)
    assert not capped
    assert [r["id"] for r in loaded] == ["1"]

    monkeypatch.setenv(PREP_BIN_ENV, str(tmp_path / "missing-qd-prep"))
    with pytest.raises(CodeScreenUnavailable):
        read_jsonl(path, limit=100, max_row_bytes=4096)


@pytest.mark.usefixtures("qd_prep")
def test_mixture_and_general_reject_tainted_rows_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = DataConfig.legacy_v5()
    clean_row = MmluRow(
        question="What is 2 + 2?",
        subject="elementary_mathematics",
        choices=("3", "4", "5", "6"),
        answer_index=1,
        upstream_split="dev",
    )
    secret_row = MmluRow(
        question="Use token " + "ghp_" + "0123456789abcdef to authenticate",
        subject="computer_security",
        choices=("yes", "no", "maybe", "skip"),
        answer_index=0,
        upstream_split="dev",
    )
    email_row = MmluRow(
        question="Who is alice@example.com?",
        subject="computer_security",
        choices=("a", "b", "c", "d"),
        answer_index=0,
        upstream_split="dev",
    )
    phone_row = MmluRow(
        question="Which number is formatted?",
        subject="computer_security",
        choices=("(415) 555-1234", "none", "other", "unknown"),
        answer_index=0,
        upstream_split="dev",
    )

    # Direct general.rewrite_mmlu -> mixture._request refuses tainted rows.
    with pytest.raises(RowRefused) as exc_info:
        rewrite_mmlu(secret_row, index=0, config=cfg, family_id=MMLU_FAMILY)
    assert exc_info.value.reason_code == "secret_like"

    with pytest.raises(RowRefused) as exc_info:
        _request(
            family_id=MMLU_FAMILY,
            context="Contact bob@company.org",
            slots=(ChoiceSlot(name="answer", options=("a", "b")),),
            example_id="ex1",
        )
    assert exc_info.value.reason_code == "pii_email"

    # Batched build_mixture drops tainted rows and counts exact refusals.
    result = build_mixture(
        {"cais/mmlu": [clean_row, secret_row, email_row, phone_row]},
        config=cfg,
        families=(MMLU_FAMILY,),
    )
    assert len(result.rows) == 1
    assert result.refusals["cais/mmlu"]["secret_like"] == 1
    assert result.refusals["cais/mmlu"]["pii_email"] == 1
    assert result.refusals["cais/mmlu"]["pii_phone"] == 1

    # Missing qd-prep fails closed in both direct _request and build_mixture.
    monkeypatch.setenv(PREP_BIN_ENV, str(tmp_path / "missing-qd-prep"))
    with pytest.raises(CodeScreenUnavailable):
        rewrite_mmlu(clean_row, index=0, config=cfg, family_id=MMLU_FAMILY)
    with pytest.raises(CodeScreenUnavailable):
        build_mixture(
            {"cais/mmlu": [clean_row]},
            config=cfg,
            families=(MMLU_FAMILY,),
        )


@pytest.mark.usefixtures("qd_prep")
def test_write_shards_blocks_tainted_rows_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    cfg = DataConfig.legacy_v5()
    # Construct a tainted DataRow directly (bypassing mixture._request) to verify the final
    # write_shards fail-closed guard.
    tainted_row = DataRow(
        row_id="tainted-1",
        source_id="cais/mmlu",
        host="huggingface",
        family_id=MMLU_FAMILY,
        repo_key="subj/security",
        identity_key="id-1",
        licence_id="mit",
        obligations=(),
        request=Request(
            task=MMLU_FAMILY,
            context=("Secret: " + "sk_li" + "ve_0123456789abcdef").encode("utf-8"),
            question="Choose the right answer.",
            slots=(ChoiceSlot(name="answer", options=("a", "b")),),
            route="generic",
            example_id="tainted-1",
        ),
        gold=(GoldAnswer(slot_name="answer", value="a"),),
        dedupe_text="secret row",
        metadata={},
    )
    clean_row = DataRow(
        row_id="clean-1",
        source_id="cais/mmlu",
        host="huggingface",
        family_id=MMLU_FAMILY,
        repo_key="subj/math",
        identity_key="id-2",
        licence_id="mit",
        obligations=(),
        request=Request(
            task=MMLU_FAMILY,
            context=b"What is 2 + 2?",
            question="Choose the right answer.",
            slots=(ChoiceSlot(name="answer", options=("3", "4")),),
            route="generic",
            example_id="clean-1",
        ),
        gold=(GoldAnswer(slot_name="answer", value="4"),),
        dedupe_text="clean row",
        metadata={},
    )

    all_rows = (tainted_row, clean_row)
    fake_mixture = MixtureResult(
        rows=all_rows,
        n_input={"cais/mmlu": 2},
        refusals={"cais/mmlu": {}},
        refused_sources={},
        licence_histogram={"mit": 2},
        obligations={"mit": ()},
        host_histogram={"huggingface": 2},
        family_coverage={
            MMLU_FAMILY: Ran(passed=True, value=2, n=2, n_total=2, detail="synthetic")
        },
        prompt_consistency=Ran(passed=True, value=0, n=2, n_total=2, detail="ok"),
        contradictions=(),
        abstention={},
        status=Ran(passed=True, value=2, n=2, n_total=2, detail="synthetic"),
    )
    dedupe_report = dedupe(list(all_rows), config=cfg)
    split_report = split(dedupe_report, config=cfg)
    manifests = build_manifests(
        config=cfg,
        mixture=fake_mixture,
        dedupe_report=dedupe_report,
        split_report=split_report,
    )
    paths: dict[str, Path] = {}
    for name, manifest in manifests.items():
        directory = tmp_path / "data" / (HELD_OUT if name == HELD_OUT else "pool")
        path = directory / f"{name}.json"
        manifest.write(path, allow_not_run=True)
        paths[name] = path

    tainted_split = next(
        name
        for name, srows in split_report.rows_by_split.items()
        if any(r.row_id == "tainted-1" for r in srows)
    )
    manifest_path = paths[tainted_split]
    split_rows = list(split_report.rows_by_split[tainted_split])

    def _tokenize(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    old_to_new = np.arange(256, dtype=np.int32)
    remap = RemapTable(
        old_to_new=old_to_new,
        new_to_old=old_to_new.copy(),
        tokenizer_hash="test-tok-hash",
        special_ids=(),
    )

    with pytest.raises(ShardContractViolation, match="secret/PII screen refused"):
        write_shards(
            manifest_path,
            split_rows,
            out_dir=tmp_path / "shards-tainted",
            remap=remap,
            tokenize=_tokenize,
            config=cfg,
            repo_root=tmp_path,
            allow_not_run_snapshot=True,
            model_architecture="hybrid_gdn",
        )

    monkeypatch.setenv(PREP_BIN_ENV, str(tmp_path / "missing-qd-prep"))
    with pytest.raises(CodeScreenUnavailable):
        write_shards(
            manifest_path,
            split_rows,
            out_dir=tmp_path / "shards-missing-bin",
            remap=remap,
            tokenize=_tokenize,
            config=cfg,
            repo_root=tmp_path,
            allow_not_run_snapshot=True,
            model_architecture="hybrid_gdn",
        )
