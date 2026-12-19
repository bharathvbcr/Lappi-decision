"""``tools/real_tokenizer_pipeline.py --purpose parity`` (Fable's ruling 3, 2026-11-10).

A parity set is a tool-parity set: one ``--decisions-pool`` under v6's data rules, R1 (the v6
training mixture's defect-share bound) recorded ``not_run`` instead of enforced, and
``purpose: parity`` in every header. What is pinned here is that the flag cannot become "R1 off"
for a training mixture: every other source, the v5 rules, and a run with no decisions pool are
refused before anything is read, and a training build is refused at R1 exactly as before.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))

import real_tokenizer_pipeline as pipeline  # noqa: E402

from qd_train.artifacts import SHARD_PURPOSES  # noqa: E402
from qd_train.tristate import NotRun, Ran  # noqa: E402


def _base(tmp_path: Path) -> dict[str, Any]:
    return {
        "out": tmp_path / "out", "max_pairs": 1, "blank_line_runs": False, "rev": "HEAD",
        "repo_history": False, "purpose": "parity", "decisions_pool": tmp_path / "pool",
    }


@pytest.mark.parametrize(
    ("kwargs", "named"),
    [
        ({"defect_class": Path("defect")}, "--defect-class"),
        ({"defect_class": Path("defect"), "defect_noul": Path("noul")}, "--defect-noul"),
        ({"general_record": Path("record.json")}, "--general-record"),
        ({"commitpackft": Path("cpft")}, "--commitpackft"),
        ({"v6_data_rules": False}, "--legacy-v5-data-rules"),
        ({"repo_history": True}, "repository history"),
    ],
)
def test_a_parity_build_refuses_every_source_but_one_decisions_pool(
    tmp_path: Path, kwargs: dict[str, Any], named: str
) -> None:
    with pytest.raises(SystemExit, match="--purpose parity reads one --decisions-pool") as exc:
        pipeline.run(**{**_base(tmp_path), **kwargs})
    assert named in str(exc.value)
    assert not (tmp_path / "out").exists(), "refused before anything was written"


def test_a_parity_build_refuses_a_report_only_slice(tmp_path: Path) -> None:
    """The slice's own door refuses it first (a slice reads no decisions pool); the purpose
    check names it too, so neither order of the two checks admits it."""
    with pytest.raises(SystemExit, match="--report-only-slice reads no other source"):
        pipeline.run(**{
            **_base(tmp_path), "report_only_slice": tmp_path / "slice", "gate_set": tmp_path,
        })


def test_a_parity_build_needs_a_decisions_pool_and_an_unknown_purpose_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit, match="and no --decisions-pool"):
        pipeline.run(**{**_base(tmp_path), "decisions_pool": None})
    with pytest.raises(SystemExit, match="--purpose must be one of"):
        pipeline.run(**{**_base(tmp_path), "purpose": "eval"})


def test_the_pipeline_purposes_are_the_headers_plus_train() -> None:
    """``train`` writes the empty header purpose; every other pipeline purpose is a header one."""
    assert pipeline.PIPELINE_PURPOSES[0] == "train"
    assert set(pipeline.PIPELINE_PURPOSES[1:]) == set(SHARD_PURPOSES[1:])


_TOKENS = Ran(passed=True, value=10, n=10, n_total=10, detail="{}")
_NO_DEFECT = NotRun(reason="this build read no --defect-class")


def test_r1_still_refuses_a_training_build_whose_share_is_not_run_or_failed() -> None:
    """R1 for training builds is unchanged by the flag (the pre-flag behaviour)."""
    for share in (_NO_DEFECT, Ran(passed=False, value=0.4, detail="under the floor")):
        with pytest.raises(SystemExit, match=r"Refusing to write a shard set \(Fable R1\)"):
            pipeline.r1_defect_share(share, _TOKENS, v6_data_rules=True, purpose="train")
    ok = Ran(passed=True, value=0.6, detail="at the floor")
    assert pipeline.r1_defect_share(ok, _TOKENS, v6_data_rules=True, purpose="train") is ok
    # Under the v5 rules R1 is not applied, as before.
    assert (
        pipeline.r1_defect_share(_NO_DEFECT, _TOKENS, v6_data_rules=False, purpose="train")
        is _NO_DEFECT
    )


def test_a_parity_build_records_r1_not_run_and_never_passed() -> None:
    for share in (_NO_DEFECT, Ran(passed=True, value=0.9, detail="measured anyway")):
        got = pipeline.r1_defect_share(share, _TOKENS, v6_data_rules=True, purpose="parity")
        assert isinstance(got, NotRun), got
        assert "purpose parity (Fable's ruling 3)" in got.reason
        assert json.dumps(share.to_json()) in got.reason, "what was measured stays recorded"


def test_exclusions_then_contrast_fails_closed_for_train_and_allows_parity() -> None:
    from qd_data.config import DataConfig
    from qd_data.dedupe import dedupe
    from qd_data.manifest import build_manifests
    from qd_data.mixture import build_mixture
    from qd_data.split import split
    from qd_train.exclusions import ExclusionRefusal

    cfg = DataConfig()
    mixture = build_mixture({}, config=cfg)
    dedupe_report = dedupe([], config=cfg)
    empty = split(dedupe_report, config=cfg)
    with pytest.raises(ExclusionRefusal, match="--exclude-identity-keys"):
        pipeline.exclusions_then_contrast(
            empty,
            exclude_identity_keys=None,
            corpus={},
            defect_noul=None,
            config=cfg,
        )
    post = pipeline.exclusions_then_contrast(
        empty,
        exclude_identity_keys=None,
        corpus={},
        defect_noul=None,
        config=cfg,
        purpose="parity",
    )
    assert post.report is empty and post.exclusions is None and post.excluded_rows == ()
    # Bypassing exclusions for parity stamps the output manifest provenance as uncertified.
    manifests = build_manifests(
        config=cfg,
        mixture=mixture,
        dedupe_report=dedupe_report,
        split_report=post.report,
        provenance={
            "certification": "uncertified",
            "uncertified_reason": "exclusions bypassed for non-training purpose 'parity'",
        },
    )
    assert manifests["train"].provenance["certification"] == "uncertified"
