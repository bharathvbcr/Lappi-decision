"""Driving the training gates in tests, rather than around them. Not a test module.

Two gates stand in front of every trainer since PR #55 and PR #59, and both fail closed:

* the shared preflight (``qd_train.data_access.run_training_preflight``: ``qd-train-data``,
  ``qd-preflight``, ``qd-prereg-bind``), which refuses a run with no benchmark target set;
* the exclusion list (``qd_train.exclusions.apply_exclusions``), which refuses a training
  build or rebuild with no ``--exclude-identity-keys``.

A test of what a trainer does after the gates passes the gates: :func:`write_passing_preflight`
makes stand-in binaries the gate finds through its own environment variables (so
``run_training_preflight`` still runs, with the arguments the trainer gave it), and
:func:`clean_exclusions` writes the list a containment scan that found nothing would write,
attested for exactly the corpus the build names. Nothing here adds a bypass to production code.
"""

from __future__ import annotations

import hashlib
import json
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pytest

    from qd_data.config import DataConfig

#: One benchmark target set in qd-train-data's ``{"id", "text"}`` JSONL shape
#: (``crates/qd-preflight/src/train_data.rs``).
TARGET_ROWS: tuple[dict[str, str], ...] = (
    {"id": "target-0", "text": "Which option does the evidence support?"},
    {"id": "target-1", "text": "def add(a, b):\n    return a + b\n"},
)


@dataclass(frozen=True)
class PassingPreflight:
    """Passing stand-ins for the three preflight binaries, and one benchmark target set.

    ``bins`` maps each binary's environment variable (``qd_train.data_access``'s
    ``*_BIN_ENV``) to its stand-in. The ``qd-train-data`` stand-in refuses (exit 3, NOT_RUN)
    a ``--target`` whose file is missing or empty, and appends every argv it is run with to
    ``log``, so a test can see that the gate ran and what it was given."""

    bins: dict[str, Path]
    target: str
    log: Path

    @property
    def argv(self) -> tuple[str, ...]:
        """The trainer flag that hands the gate this target set."""
        return ("--preflight-target", self.target)

    def calls(self) -> list[str]:
        """Each ``qd-train-data`` argv the gate ran, one line per run."""
        if not self.log.is_file():
            return []
        return self.log.read_text(encoding="utf-8").splitlines()


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def write_passing_preflight(directory: Path) -> PassingPreflight:
    """Write the stand-ins and the target set under ``directory`` (created; must be new)."""
    from qd_train.data_access import PREFLIGHT_BIN_ENV, PREREG_BIND_BIN_ENV, TRAIN_DATA_BIN_ENV

    directory.mkdir(parents=True, exist_ok=False)
    target_file = directory / "val-target.jsonl"
    target_file.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in TARGET_ROWS), encoding="utf-8"
    )
    log = directory / "qd-train-data.calls"
    train_data = _script(
        directory / "qd-train-data",
        f'echo "$*" >> "{log}"\n'
        'prev=""\n'
        'for a in "$@"; do\n'
        '  if [ "$prev" = "--target" ]; then\n'
        '    f="${a#*=}"\n'
        '    if [ ! -s "$f" ]; then echo "RESULT: NOT_RUN"; exit 3; fi\n'
        "  fi\n"
        '  prev="$a"\n'
        "done\n"
        "echo 'RESULT: PASS'",
    )
    preflight = _script(directory / "qd-preflight", "echo 'preflight ok'")
    prereg_bind = _script(directory / "qd-prereg-bind", "echo 'RESULT: PASS'")
    return PassingPreflight(
        bins={
            TRAIN_DATA_BIN_ENV: train_data,
            PREFLIGHT_BIN_ENV: preflight,
            PREREG_BIND_BIN_ENV: prereg_bind,
        },
        target=f"val={target_file}",
        log=log,
    )


def use_passing_preflight(directory: Path, monkeypatch: pytest.MonkeyPatch) -> PassingPreflight:
    """:func:`write_passing_preflight`, set for one test in the environment variables
    ``run_training_preflight`` reads (a subprocess the test starts inherits them)."""
    gate = write_passing_preflight(directory)
    for env, path in gate.bins.items():
        monkeypatch.setenv(env, str(path))
    return gate


def attested_exclusions(directory: Path, keys: list[str], corpus: dict[str, Any]) -> Path:
    """An ``exclusions.txt`` naming ``keys`` and the attestation ``read_exclusions`` checks
    beside it, made for ``corpus``, in ``directory`` (created; must be new).

    Test-only: it states a scan's finding, it is not one. It attests what a CLEAN qd-prep
    containment scan of this build writes: v5's template strip, the exact-short tier, the
    lexical normalization version, every enforced target at zero remaining hits -- including,
    for a corpus whose benchmark evaluation splits are targets (v6), every registered benchmark
    target set (``required_benchmark_target_names``, PR #59) -- and, for a corpus that names
    a same-family scope, that scope applied."""
    from qd_train.containment_strip import STRIP_RULE, STRIP_VERSION
    from qd_train.exclusions import (
        AST_GRAMMAR_VERSIONS,
        AST_NORMALIZATION_MODE,
        ATTESTATION_NAME,
        ATTESTATION_VERSION,
        DEFAULT_N,
        DEFAULT_THRESHOLD,
        EXACT_SHORT_RULE_NAME,
        EXCLUSIONS_NAME,
        NORMALIZATION_VERSION,
        REQUIRED_ENFORCED_BENCHMARKS,
        SAME_FAMILY_SCOPE_KEY,
        required_benchmark_target_names,
    )

    directory.mkdir(parents=True, exist_ok=False)
    body = "".join(f"{k}\n" for k in sorted(keys, key=str.encode)).encode()
    (directory / EXCLUSIONS_NAME).write_bytes(body)
    targets = ["val"]
    if corpus.get("benchmark_eval_splits_are_targets") is True:
        targets += list(required_benchmark_target_names())
    attestation: dict[str, Any] = {
        "version": ATTESTATION_VERSION,
        "tool": "qd-prep containment",
        "n": DEFAULT_N,
        "threshold": DEFAULT_THRESHOLD,
        "exclusions_sha256": hashlib.sha256(body).hexdigest(),
        "n_exclusions": len(keys),
        "clean": True,
        "remaining_hits": {t: 0 for t in targets},
        "enforced_targets": targets,
        "excluded_from": "train",
        "corpus": corpus,
        "export": {
            "template_strip": {"applied": True, "version": STRIP_VERSION, "rule": STRIP_RULE}
        },
        "exact_short": {"rule": f"{EXACT_SHORT_RULE_NAME}: fixture"},
        "ast_normalization": {
            "mode": AST_NORMALIZATION_MODE,
            "grammar_versions": dict(AST_GRAMMAR_VERSIONS),
            "enforced_benchmarks": list(REQUIRED_ENFORCED_BENCHMARKS),
        },
        "normalization": {"version": NORMALIZATION_VERSION, "rule": "fixture"},
    }
    scope = corpus.get(SAME_FAMILY_SCOPE_KEY)
    if scope is not None:
        attestation["same_family_not_enforced"] = {"families": list(scope)}
    (directory / ATTESTATION_NAME).write_text(json.dumps(attestation), encoding="utf-8")
    return directory / EXCLUSIONS_NAME


def clean_exclusions(
    directory: Path,
    *,
    config: DataConfig,
    rev: str,
    max_pairs: int,
    commitpackft: Path | None = None,
    defect_class: Path | None = None,
    defect_max_rows: int | None = None,
    repo_history: bool = True,
    general_record: Path | None = None,
    general_max_rows: int | None = None,
    defect_noul: Path | None = None,
    decisions_pool: Path | None = None,
    pre_dedupe_drops: Path | None = None,
) -> Path:
    """A clean scan's empty list for the corpus ``real_ft_run.ft_splits`` (and the pipeline's
    ``run``) names for these inputs: the keyword arguments are ``ft_splits``' own, and the
    corpus is named by the one function both name it with (``real_tokenizer_pipeline
    .name_corpus`` over ``corpus_identity``). A list for any other corpus is refused, so a
    test that hands this to the wrong build fails rather than passes."""
    import real_tokenizer_pipeline as pipeline

    corpus = pipeline.name_corpus(
        pipeline.corpus_identity(
            rev=rev, max_pairs=max_pairs, commitpackft=commitpackft, defect_class=defect_class,
            defect_max_rows=defect_max_rows, repo_history=repo_history,
            general_record=general_record, general_max_rows=general_max_rows,
            defect_noul=defect_noul, decisions_pool=decisions_pool,
            drop_before_dedupe=pre_dedupe_drops,
        ),
        config=config,
    )
    return attested_exclusions(directory, [], corpus)
