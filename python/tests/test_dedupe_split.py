"""Dedupe and the repo-level split: ``docs/hardening.md`` section 2 end to end.

*"Leakage is the failure that makes every other number meaningless."* So the tests
here are built around corpora that are **designed to leak**, not around random text:
a vendored copy of one file in a second repository, a reformatted copy of one
function, and a family holdout that a repo hash could otherwise undo. A dedupe test
over unrelated strings proves only that unrelated strings are not duplicates.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from data_fixtures import (
    clinc_row,
    code_body,
    commitpackft_row,
    small_corpus,
    squad_row,
    vendored_pair,
)

from qd_data.config import DataConfig
from qd_data.dedupe import content_unit_key, dedupe
from qd_data.mixture import build_mixture
from qd_data.rows import DataRow, GoldAnswer
from qd_data.schema import ChoiceSlot, Request
from qd_data.split import HELD_OUT, TRAINING_SPLITS, assign_repo, split
from qd_train.tristate import NotRun, Ran


def _row(
    row_id: str,
    *,
    repo: str,
    text: str,
    family: str = "code.commit_intent",
    path: str = "a.py",
) -> DataRow:
    return DataRow(
        row_id=row_id,
        source_id="bigcode/commitpackft",
        host="huggingface",
        family_id=family,
        repo_key=repo,
        identity_key=f"{repo}::{path}",
        licence_id="mit",
        obligations=("attribution",),
        request=Request(
            task=family,
            context=text.encode("utf-8"),
            question="q?",
            slots=(ChoiceSlot(name="implements_claim", options=("yes", "no")),),
            example_id=row_id,
        ),
        gold=(GoldAnswer(slot_name="implements_claim", value="yes"),),
        dedupe_text=text,
    )


def _pipeline(corpus: dict[str, list[object]], config: DataConfig | None = None):
    config = config or DataConfig.legacy_v5()
    mixture = build_mixture(corpus, config=config)
    report = dedupe(list(mixture.rows), config=config)
    return mixture, report, split(report, config=config)


# -- dedupe operates on content units, not on examples -----------------------


def test_the_three_families_of_one_source_row_are_one_content_unit() -> None:
    """The bug this catches deleted two thirds of the mixture while reporting clean.

    One commitpackft row becomes a commit-intent, a language-id and a change-scope
    example from the same file. Comparing *examples* makes those exact duplicates.
    """
    config = DataConfig.legacy_v5()
    mixture = build_mixture(
        {"bigcode/commitpackft": [commitpackft_row(i) for i in range(6)]}, config=config
    )
    assert len(mixture.rows) == 18, "6 rows x 3 families"
    assert len({content_unit_key(r) for r in mixture.rows}) == 6

    report = dedupe(list(mixture.rows), config=config)
    assert report.n_input_rows == 18
    assert report.n_input_units == 6
    assert len(report.kept) == 18, "no family may be deduped away against its siblings"


def test_many_squad_questions_on_one_passage_all_survive() -> None:
    """Several SQuAD questions share a passage and sit near 0.85 Jaccard by
    construction. Comparing passages alone would keep one question in six."""
    config = DataConfig.legacy_v5()
    rows = [squad_row(i, force_impossible=False) for i in range(6)]
    same_passage = [
        type(rows[0])(
            qid=f"shared{i}",
            title="Article0",
            context=rows[0].context,
            question=f"Which distinct question number {i} is asked here?",
            answers=rows[0].answers,
            answer_starts=rows[0].answer_starts,
            is_impossible=False,
        )
        for i in range(6)
    ]
    mixture = build_mixture({"rajpurkar/squad_v2": same_passage}, config=config)
    report = dedupe(list(mixture.rows), config=config)
    assert len(report.kept) == len(mixture.rows)


# -- the vendored-copy corpus ------------------------------------------------


def test_a_vendored_copy_in_a_second_repo_is_removed_before_splitting() -> None:
    """``docs/hardening.md``: *vendored trees, forks and copied files put the same
    code in two repos*. Repo-level splitting alone cannot separate them."""
    config = DataConfig.legacy_v5()
    a, b = vendored_pair()
    mixture = build_mixture(
        {"bigcode/commitpackft": [a, b, commitpackft_row(50), commitpackft_row(51)]},
        config=config,
    )
    report = dedupe(list(mixture.rows), config=config)

    assert report.n_cross_repo_pairs >= 1, "the vendored pair must be confirmed"
    # Under legacy_v5, build_mixture assigns opposite code.commit_intent gold labels
    # ('no' vs 'yes') to the two vendored copies, so conflict-aware dedupe drops both.
    assert report.n_conflicting_gold_clusters == 1
    assert report.n_dropped_units == 2
    assert report.n_dropped_rows == 6, "two conflicting units, three families each"
    surviving_repos = {r.repo_key for r in report.kept if "parser.py" in r.identity_key}
    assert not surviving_repos, f"conflicting copies must not survive: {surviving_repos}"
    assert isinstance(report.status, Ran) and report.status.passed


def test_within_repo_near_duplicates_are_counted_and_kept() -> None:
    """Under legacy_v5 (dedupe_within_repo=False), within-repo near-duplicates are counted
    and kept to preserve historical v5 manifest behavior."""
    config = DataConfig.legacy_v5()
    shared = code_body("dup", lines=30)
    rows = [
        commitpackft_row(1, repo="org/one", body=shared, path="x.py"),
        commitpackft_row(2, repo="org/one", body=shared, path="y.py"),
    ]
    mixture = build_mixture({"bigcode/commitpackft": rows}, config=config)
    report = dedupe(list(mixture.rows), config=config)
    assert report.n_within_repo_pairs >= 1
    assert report.n_dropped_rows == 0
    assert "dedupe_within_repo" not in report.to_json()
    assert "within one repo and were kept" in report.status.detail  # type: ignore[union-attr]


def test_within_repo_near_duplicates_are_merged_under_v6_deterministically() -> None:
    """Under v6 (dedupe_within_repo=True), confirmed within-repo pairs are merged into clusters
    independent of input order while still recording n_within_repo_pairs."""
    config = _v6()
    shared = code_body("dup-v6", lines=30)
    rows = [
        _row("r1", repo="org/one", text=shared, path="x.py"),
        _row("r2", repo="org/one", text=shared + "\n    extra = 1", path="y.py"),
    ]
    first = dedupe(rows, config=config)
    second = dedupe(list(reversed(rows)), config=config)
    assert first.n_within_repo_pairs == second.n_within_repo_pairs == 1
    assert first.n_cross_repo_pairs == second.n_cross_repo_pairs == 0
    assert [r.row_id for r in first.kept] == [r.row_id for r in second.kept] == ["r1"]
    assert first.to_json()["dedupe_within_repo"] is True
    assert "within one repo and were merged" in first.status.detail  # type: ignore[union-attr]


def test_dedupe_of_an_empty_corpus_is_not_run_not_a_clean_pass() -> None:
    report = dedupe([], config=DataConfig.legacy_v5())
    assert isinstance(report.status, NotRun)
    assert "zero rows" in report.status.reason


def test_duplicate_row_ids_are_refused() -> None:
    row = _row("dup", repo="org/a", text=code_body("a"))
    with pytest.raises(ValueError, match="duplicate row_id"):
        dedupe([row, row], config=DataConfig.legacy_v5())


def test_a_truncated_candidate_search_is_not_run_not_a_clean_dedupe() -> None:
    """*"No near-duplicates" and "we stopped looking" must not read the same.*"""
    text = code_body("identical", lines=40)
    rows = [
        _row(f"r{i:03d}", repo=f"org/repo{i}", text=text, path=f"f{i}.py") for i in range(30)
    ]
    report = dedupe(rows, config=DataConfig.legacy_v5(), max_candidate_pairs=5)
    assert isinstance(report.status, NotRun)
    assert "hit its bound" in report.status.reason


def _v6() -> DataConfig:
    """The v6 dedupe rules (split-aware keep, LSH agreement prefilter) on the default config."""
    return DataConfig()


def _repos_by_split(config: DataConfig, prefix: str) -> dict[str, list[str]]:
    """Repo keys ``{prefix}{i:03d}`` grouped by the split ``assign_repo`` gives them, each list
    in key order -- so a test can pick a train repo whose key sorts before a val one."""
    out: dict[str, list[str]] = {"train": [], "val": [], HELD_OUT: []}
    for i in range(600):
        repo = f"{prefix}{i:03d}"
        out[assign_repo(repo, seed=config.seed, train_fraction=config.train_fraction,
                        val_fraction=config.val_fraction)].append(repo)
    assert all(out.values()), "the search must reach every split"
    return out


def test_dedupe_keeps_the_eval_member_whatever_the_input_order() -> None:
    """GAP-QD-DATA-DEDUPE-KEEP-RULE-LEXICAL-SPLIT-BLIND-2026-10-03, under the v6 rule.

    The v5 rule kept the lexicographically smallest unit of a component whatever its split, so
    a train copy whose key sorted first removed its val twin. Under the v6 rule the survivor is
    the member the split protects most -- held-out, then val, then train -- and only then the
    smallest key. The fixture puts the train key first, which is the case the v5 rule got wrong.
    """
    config = _v6()
    text = code_body("same", lines=40)
    by_split = _repos_by_split(config, "org/k")
    train, val = by_split["train"][0], by_split["val"][-1]
    assert train < val, "the fixture must sort the train key first"
    rows = [_row("t", repo=train, text=text, path="p.py"),
            _row("v", repo=val, text=text, path="p.py")]
    for order in (rows, list(reversed(rows))):
        report = dedupe(order, config=config)
        assert [r.row_id for r in report.kept] == ["v"], "the val member must survive"
        [cluster] = report.clusters
        assert cluster.kept_unit_key.startswith(f"{val}::")
        assert report.to_json()["dedupe_keep_rule"] == "split_priority"


def test_dedupe_keeps_a_held_out_member_over_val_and_train() -> None:
    config = _v6()
    text = code_body("trio", lines=40)
    by_split = _repos_by_split(config, "org/h")
    train, val, held = by_split["train"][0], by_split["val"][0], by_split[HELD_OUT][-1]
    assert max(train, val) < held, "the held-out key must sort last"
    rows = [_row("t", repo=train, text=text), _row("v", repo=val, text=text),
            _row("h", repo=held, text=text)]
    assert [r.row_id for r in dedupe(rows, config=config).kept] == ["h"]


def test_a_unit_holding_a_held_out_family_row_outranks_a_val_twin() -> None:
    """The unit is not the row: one file can carry a held-out-family example, and then the unit
    is held-out evidence whatever its repo hashes to."""
    config = _v6()
    text = code_body("family", lines=40)
    by_split = _repos_by_split(config, "org/f")
    train, val = by_split["train"][0], by_split["val"][-1]
    rows = [
        _row("t-intent", repo=train, text=text),
        _row("t-lang", repo=train, text=text, family="code.language_id"),
        _row("v-intent", repo=val, text=text),
    ]
    assert config.is_held_out_family("code.language_id")
    kept = {r.row_id for r in dedupe(rows, config=config).kept}
    assert kept == {"t-intent", "t-lang"}


def test_the_v5_rule_keeps_the_lexicographically_smallest_unit_whatever_the_input_order() -> None:
    """v5's recorded rule, which the default config still applies so a v5 rebuild re-derives v5's
    rows: the smallest key survives, train or not (test_pre_dedupe_drops pins its knock-out)."""
    config = DataConfig.legacy_v5()
    text = code_body("same", lines=40)
    by_split = _repos_by_split(config, "org/k")
    train, val = by_split["train"][0], by_split["val"][-1]
    assert train < val, "the fixture must sort the train key first"
    rows = [_row("v", repo=val, text=text), _row("t", repo=train, text=text),
            _row("z", repo="org/zzz", text=text)]
    first = dedupe(rows, config=config)
    second = dedupe(list(reversed(rows)), config=config)
    assert [r.row_id for r in first.kept] == [r.row_id for r in second.kept] == ["t"]
    assert "dedupe_keep_rule" not in first.to_json()


def test_a_unit_whose_rows_disagree_on_their_repo_split_is_refused_under_the_v6_rule() -> None:
    """One text in one repo sits on one side of the split; rows of one unit pinned to two splits
    are a rewriter's error, and ranking them would pick a side silently."""
    from qd_data.sources import PINNED_SPLIT_KEY

    text = code_body("pinned", lines=40)
    rows = [
        dataclasses.replace(_row(rid, repo="org/p", text=text), metadata={PINNED_SPLIT_KEY: s})
        for rid, s in (("a", "train"), ("b", "val"))
    ]
    with pytest.raises(ValueError, match="holds rows in repo splits"):
        dedupe(rows, config=_v6())
    assert len(dedupe(rows, config=DataConfig.legacy_v5()).kept) == 2, "v5's rule never asked"


def test_the_v6_rules_reach_the_fingerprint_and_v5_fingerprints_as_it_did() -> None:
    """``data_snapshot_hash`` covers ``DataConfig.fingerprint()``. A v5 config must hash byte for
    byte as before the rules existed (test_decisions_pool pins v5-era snapshot hashes); a v6
    config must not hash like a v5 one."""
    v5_keys = {"seed", "held_out_families", "dedupe_threshold", "shingle_size", "num_perm",
               "train_fraction", "val_fraction", "admitted_by_human"}
    assert set(DataConfig.legacy_v5().fingerprint()) == v5_keys
    v6 = _v6().fingerprint()
    assert set(v6) - v5_keys == {"dedupe_keep_rule", "dedupe_within_repo",
                                 "lsh_min_agreement_permille",
                                 "benchmark_eval_splits_are_targets",
                                 "commitpackft_repo_partition", "pairwise_length_band"}
    assert (v6["dedupe_keep_rule"], v6["dedupe_within_repo"],
            v6["lsh_min_agreement_permille"]) == ("split_priority", True, 650)
    for bad in ({"dedupe_keep_rule": "newest"}, {"lsh_min_agreement_permille": 1001},
                {"lsh_min_agreement_permille": True}):
        with pytest.raises(ValueError):
            DataConfig(**bad)  # type: ignore[arg-type]


def test_a_vendored_copy_is_still_removed_under_the_v6_prefilter() -> None:
    """The prefilter thins the candidate set below the threshold; the population dedupe exists
    for -- vendored copies far above it -- still pairs, and the report says what ran."""
    config = _v6()
    a, b = vendored_pair()
    corpus = {"bigcode/commitpackft": [a, b, commitpackft_row(50), commitpackft_row(51)]}
    mixture = build_mixture(corpus, config=config)
    report = dedupe(list(mixture.rows), config=config)
    assert report.n_dropped_units == 1 and report.n_cross_repo_pairs >= 1
    blob = report.to_json()
    assert blob["lsh_min_agreement_permille"] == 650
    v5 = dedupe(list(mixture.rows), config=DataConfig.legacy_v5())
    assert 0.0 < v5.lsh_recall_at_threshold - report.lsh_recall_at_threshold < 1e-4
    assert isinstance(report.status, Ran) and "LSH prefilter" in report.status.detail
    split_report = split(report, config=config)
    assert isinstance(split_report.near_duplicate_disjoint, Ran)
    assert "LSH prefilter" in split_report.near_duplicate_disjoint.detail


# -- the split ---------------------------------------------------------------


def test_repo_assignment_is_a_pure_function_of_repo_and_seed() -> None:
    for repo in ("org/a", "org/b", "some/other"):
        first = assign_repo(repo, seed=1, train_fraction=0.9, val_fraction=0.05)
        second = assign_repo(repo, seed=1, train_fraction=0.9, val_fraction=0.05)
        assert first == second
        assert first in {"train", "val", HELD_OUT}


def test_repo_assignment_does_not_move_when_the_corpus_grows() -> None:
    """A shuffle-and-slice would reshuffle every repo when one is added, silently
    invalidating every earlier comparison."""
    before = {
        r: assign_repo(r, seed=9, train_fraction=0.9, val_fraction=0.05)
        for r in (f"org/repo{i}" for i in range(20))
    }
    after = {
        r: assign_repo(r, seed=9, train_fraction=0.9, val_fraction=0.05)
        for r in (f"org/repo{i}" for i in range(40))
    }
    assert all(after[r] == v for r, v in before.items())


def test_empty_repo_key_is_refused_not_defaulted() -> None:
    with pytest.raises(ValueError, match="empty repo_key"):
        assign_repo("   ", seed=1, train_fraction=0.9, val_fraction=0.05)


def test_no_repo_appears_in_two_repo_splits() -> None:
    _, _, report = _pipeline(small_corpus(24))
    assert isinstance(report.repo_disjoint, Ran) and report.repo_disjoint.passed
    where: dict[str, set[str]] = {}
    for a in report.assignments:
        where.setdefault(a.repo_key, set()).add(a.repo_split)
    assert all(len(v) == 1 for v in where.values())


def test_no_function_identity_appears_in_two_repo_splits() -> None:
    """``docs/hardening.md`` section 1: enforced by function-level identity, not by
    diff hash -- the same function reformatted has a different diff hash."""
    _, _, report = _pipeline(small_corpus(24))
    assert isinstance(report.identity_disjoint, Ran) and report.identity_disjoint.passed


def test_held_out_families_appear_in_no_training_shard() -> None:
    config = DataConfig.legacy_v5()
    _, _, report = _pipeline(small_corpus(24), config)
    training = [a for a in report.assignments if a.split in TRAINING_SPLITS]
    assert training, "the fixture must produce training rows or the test is vacuous"
    assert not [a for a in training if config.is_held_out_family(a.family_id)]
    check = report.held_out_families_absent_from_training
    assert isinstance(check, Ran) and check.passed


def test_a_held_out_family_cannot_be_rescued_by_a_train_repo_hash() -> None:
    """The family holdout and the repo holdout are different mechanisms. A row whose
    repo hashes to ``train`` still goes to the held-out shard if its family is out."""
    config = DataConfig.legacy_v5()
    _, _, report = _pipeline(small_corpus(24), config)
    overridden = [
        a
        for a in report.assignments
        if a.reason == "family_holdout" and a.repo_split in TRAINING_SPLITS
    ]
    assert overridden, "the fixture must contain a held-out family in a training repo"
    assert all(a.split == HELD_OUT for a in overridden)


def test_the_holdout_shard_reports_its_two_populations_apart() -> None:
    _, _, report = _pipeline(small_corpus(24))
    breakdown = report.holdout_breakdown()
    assert breakdown["family_holdout"] > 0
    assert sum(breakdown.values()) == report.counts()[HELD_OUT]


def test_no_near_duplicate_pair_spans_a_repo_split() -> None:
    _, _, report = _pipeline(small_corpus(24))
    check = report.near_duplicate_disjoint
    assert isinstance(check, Ran) and check.passed
    assert check.n == check.n_total, "coverage must be complete, not sampled"


def test_a_not_run_dedupe_makes_the_split_not_run() -> None:
    """``aggregate`` refuses to be more confident than its least-informed input."""
    config = DataConfig.legacy_v5()
    text = code_body("same", lines=40)
    rows = [
        _row(f"r{i:03d}", repo=f"org/repo{i}", text=text, path=f"f{i}.py") for i in range(30)
    ]
    report = dedupe(rows, config=config, max_candidate_pairs=5)
    assert isinstance(report.status, NotRun)
    split_report = split(report, config=config)
    assert isinstance(split_report.status, NotRun)
    assert "dedupe" in split_report.status.reason


def test_a_single_row_corpus_reports_the_leak_check_as_not_run() -> None:
    """With one row there is no pair to cross a boundary; that is not evidence."""
    config = DataConfig.legacy_v5()
    report = dedupe([_row("only", repo="org/a", text=code_body("a"))], config=config)
    split_report = split(report, config=config)
    assert isinstance(split_report.near_duplicate_disjoint, NotRun)
    assert isinstance(split_report.status, NotRun)


def test_a_cross_split_near_duplicate_is_caught_if_dedupe_is_bypassed() -> None:
    """The split's own leak check is an independent second derivation.

    Constructed by handing the splitter a report whose ``kept`` still contains a
    cross-repo duplicate -- i.e. simulating a dedupe that missed one. The check must
    fail, not pass, or a bug in dedupe would report itself as a clean split.
    """
    config = DataConfig.legacy_v5()
    text = code_body("leaky", lines=40)
    # Find two repo keys that land in different repo splits.
    pairs = [
        (f"org/leak{i}", assign_repo(f"org/leak{i}", seed=config.seed,
                                     train_fraction=config.train_fraction,
                                     val_fraction=config.val_fraction))
        for i in range(400)
    ]
    train_repo = next(r for r, s in pairs if s == "train")
    other_repo = next(r for r, s in pairs if s != "train")

    rows = [
        _row("a", repo=train_repo, text=text, path="p.py"),
        _row("b", repo=other_repo, text=text, path="p.py"),
    ]
    clean = dedupe(rows, config=config)
    assert clean.n_dropped_rows == 1, "dedupe itself must catch this"

    # Now bypass dedupe's removal and hand the splitter both rows.
    bypassed = type(clean)(
        kept=tuple(rows), clusters=(), n_input_rows=2, n_input_units=2,
        n_dropped_rows=0, n_dropped_units=0, n_cross_repo_pairs=0,
        n_within_repo_pairs=0, n_truncated_for_shingling=0,
        band_config=clean.band_config, threshold=clean.threshold,
        n_candidate_pairs=0, status=Ran(passed=True, n=2, n_total=2),
    )
    report = split(bypassed, config=config)
    check = report.near_duplicate_disjoint
    assert isinstance(check, Ran) and not check.passed
    assert "span a repo split boundary" in check.detail
    assert isinstance(report.status, Ran) and not report.status.passed


def test_clinc_utterances_of_one_intent_never_straddle_a_split() -> None:
    """CLINC has no repository, so the intent label is the split unit -- otherwise
    ~100 near-paraphrases per intent would sit on both sides."""
    config = DataConfig.legacy_v5()
    _, _, report = _pipeline(
        {"clinc/clinc_oos": [clinc_row(i) for i in range(40)]}, config
    )
    where: dict[str, set[str]] = {}
    for a in report.assignments:
        if a.repo_key.startswith("clinc-intent:"):
            where.setdefault(a.repo_key, set()).add(a.repo_split)
    assert where, "fixture produced no clinc rows"
    assert all(len(v) == 1 for v in where.values())


# -- the recall bound reaches the report: GAP-DATA-LSH-RECALL-BOUND ----------


def test_the_dedupe_report_states_its_recall_bound_rather_than_implying_completeness(
) -> None:
    """A clean dedupe must not read as "there are no near-duplicates".

    The report carried ``bands`` and ``rows_per_band`` -- the *cause* of the recall
    loss -- and then a ``Ran`` whose coverage pair was ``n units of n units``, which
    is complete coverage in the only dimension a machine reads. Every unit was indeed
    signed and banded; what was not exhaustive is the pair search, and that is the
    dimension the claim is about. Both numbers now live in the pair dimension, and
    the bound itself is in the JSON that reaches the manifest.
    """
    config = DataConfig.legacy_v5()
    mixture = build_mixture(small_corpus(24), config=config)
    report = dedupe(list(mixture.rows), config=config)

    blob = report.to_json()
    assert blob["lsh_per_pair_recall_at_threshold"] == pytest.approx(0.947049, abs=1e-6)
    assert blob["lsh_per_pair_recall_at_threshold"] < 1.0
    assert blob["n_possible_unit_pairs"] == report.n_input_units * (
        report.n_input_units - 1
    ) // 2
    assert blob["n_candidate_pairs"] < blob["n_possible_unit_pairs"], (
        "the fixture must exercise a filtered pair search or the test is vacuous"
    )

    status = report.status
    assert isinstance(status, Ran) and status.passed
    assert not status.is_complete_coverage, (
        "a probabilistic pair search must never report complete coverage"
    )
    assert (status.n, status.n_total) == (
        report.n_candidate_pairs,
        report.n_possible_unit_pairs,
    )
    assert "probabilistic candidate generator" in status.detail
    assert "lower bound" in status.detail
    assert f"{report.lsh_recall_at_threshold:.4f}" in status.detail


def test_the_reported_bound_is_the_one_the_banding_actually_used() -> None:
    """Derived from ``band_config``, so it cannot drift from the configuration that
    produced the candidate list -- a stored copy could."""
    config = DataConfig.legacy_v5()
    mixture = build_mixture(small_corpus(12), config=config)
    report = dedupe(list(mixture.rows), config=config)
    assert report.lsh_recall_at_threshold == report.band_config.recall_at_threshold
    assert report.band_config.threshold == config.dedupe_threshold


def test_a_truncated_pair_search_is_still_not_run_not_a_thinner_bound() -> None:
    """The bound describes a *completed* probabilistic search. A search that hit its
    bound did not complete, and those are different facts: one is ``Ran`` with a
    stated recall, the other is ``NotRun``."""
    text = code_body("identical", lines=40)
    rows = [
        _row(f"r{i:03d}", repo=f"org/repo{i}", text=text, path=f"f{i}.py") for i in range(30)
    ]
    report = dedupe(rows, config=DataConfig.legacy_v5(), max_candidate_pairs=5)
    assert isinstance(report.status, NotRun)
    assert "hit its bound" in report.status.reason
    # The bound is still reportable -- it is a property of the banding, not of the
    # run -- but it must not be mistaken for a completed measurement.
    assert report.to_json()["lsh_per_pair_recall_at_threshold"] < 1.0
    assert report.to_json()["status"]["state"] == "not_run"


# -- gold-label conflict checks ----------------------------------------------


def _row_with_gold(
    row_id: str,
    *,
    repo: str,
    text: str,
    gold_value: str,
    family: str = "code.commit_intent",
    slot_name: str = "implements_claim",
    path: str = "a.py",
    metadata: dict[str, object] | None = None,
) -> DataRow:
    return DataRow(
        row_id=row_id,
        source_id="bigcode/commitpackft",
        host="huggingface",
        family_id=family,
        repo_key=repo,
        identity_key=f"{repo}::{path}",
        licence_id="mit",
        obligations=("attribution",),
        request=Request(
            task=family,
            context=text.encode("utf-8"),
            question="q?",
            slots=(ChoiceSlot(name=slot_name, options=("yes", "no")),),
            example_id=row_id,
        ),
        gold=(GoldAnswer(slot_name=slot_name, value=gold_value),),
        dedupe_text=text,
        metadata=dict(metadata or {}),
    )


def test_minhash_conflicting_gold_drops_whole_cluster_and_reports_counts() -> None:
    """When two cross-repo duplicates disagree on gold for a shared (family_id, slot_name),
    the entire component is dropped with no survivor."""
    config = _v6()
    text = code_body("conflict", lines=40)
    rows = [
        _row_with_gold("r1", repo="org/a", text=text, gold_value="yes"),
        _row_with_gold("r2", repo="org/b", text=text, gold_value="no"),
        _row_with_gold("r3", repo="org/c", text=code_body("clean", lines=40), gold_value="yes"),
    ]
    report = dedupe(rows, config=config)
    assert [r.row_id for r in report.kept] == ["r3"]
    assert len(report.clusters) == 1
    cluster = report.clusters[0]
    assert cluster.kept_unit_key is None
    assert len(cluster.dropped_unit_keys) == 2
    assert report.n_conflicting_gold_clusters == 1
    assert report.n_conflicting_gold_dropped_units == 2
    assert report.n_conflicting_gold_dropped_rows == 2
    blob = report.to_json()
    assert blob["n_conflicting_gold_clusters"] == 1
    assert blob["n_conflicting_gold_dropped_units"] == 2
    assert blob["n_conflicting_gold_dropped_rows"] == 2
    assert blob["clusters"][0]["kept_unit_key"] is None


def test_minhash_disjoint_tasks_on_duplicate_text_do_not_conflict() -> None:
    """Labels are compared only within matching (family_id, slot_name) pairs so distinct
    tasks sharing one source file remain valid and keep the deterministic winner."""
    config = _v6()
    text = code_body("shared_file", lines=40)
    by_split = _repos_by_split(config, "org/d")
    train, val = by_split["train"][0], by_split["val"][-1]
    rows = [
        _row_with_gold(
            "t1",
            repo=train,
            text=text,
            family="code.commit_intent",
            slot_name="implements_claim",
            gold_value="yes",
        ),
        _row_with_gold(
            "v1",
            repo=val,
            text=text,
            family="code.change_scope",
            slot_name="scope",
            gold_value="no",
        ),
    ]
    report = dedupe(rows, config=config)
    assert [r.row_id for r in report.kept] == ["v1"]
    assert report.n_conflicting_gold_clusters == 0
    assert report.n_conflicting_gold_dropped_units == 0
    assert report.n_conflicting_gold_dropped_rows == 0
    assert report.clusters[0].kept_unit_key is not None


def test_exact_content_conflicting_gold_drops_all_members() -> None:
    """Exact-content path applies the same conflict rule as MinHash, both between
    EXACT_CONTENT units and when colliding with a searched MinHash unit."""
    from qd_data.dedupe import EXACT_CONTENT, NEAR_DUPLICATE_POLICY_KEY

    config = _v6()
    text_a = code_body("exact_only", lines=30)
    text_b = code_body("exact_vs_minhash", lines=30)
    rows = [
        # Two EXACT_CONTENT units with conflicting gold
        _row_with_gold(
            "e1",
            repo="org/e1",
            text=text_a,
            gold_value="yes",
            metadata={NEAR_DUPLICATE_POLICY_KEY: EXACT_CONTENT},
        ),
        _row_with_gold(
            "e2",
            repo="org/e2",
            text=text_a,
            gold_value="no",
            metadata={NEAR_DUPLICATE_POLICY_KEY: EXACT_CONTENT},
        ),
        # One EXACT_CONTENT unit colliding with a searched MinHash unit with conflicting gold
        _row_with_gold(
            "m1",
            repo="org/m1",
            text=text_b,
            gold_value="yes",
        ),
        _row_with_gold(
            "e3",
            repo="org/e3",
            text=text_b,
            gold_value="no",
            metadata={NEAR_DUPLICATE_POLICY_KEY: EXACT_CONTENT},
        ),
        # Unrelated survivor
        _row_with_gold(
            "ok", repo="org/ok", text=code_body("unrelated", lines=30), gold_value="yes"
        ),
    ]
    report = dedupe(rows, config=config)
    assert [r.row_id for r in report.kept] == ["ok"]
    assert len(report.exact_content_clusters) == 2
    assert all(c.kept_unit_key is None for c in report.exact_content_clusters)
    assert all(c.minhash_unit_key is None for c in report.exact_content_clusters)
    assert report.n_conflicting_gold_clusters == 2
    assert report.n_conflicting_gold_dropped_units == 4
    assert report.n_conflicting_gold_dropped_rows == 4


def test_within_repo_minhash_dedupe_merges_and_drops_conflicts_in_v6_only() -> None:
    """Under v6 (``dedupe_within_repo=True``), near-duplicates inside one repo are clustered
    (agreeing keeps one; conflicting drops both). Under v5 (``dedupe_within_repo=False``),
    within-repo pairs are counted and left unmerged."""
    agree_text = code_body("within_agree", lines=40)
    conflict_text = code_body("within_conflict", lines=40)
    rows = [
        dataclasses.replace(
            _row_with_gold("a1", repo="org/same", text=agree_text, gold_value="yes"),
            identity_key="org/same::a1.py",
        ),
        dataclasses.replace(
            _row_with_gold("a2", repo="org/same", text=agree_text, gold_value="yes"),
            identity_key="org/same::a2.py",
        ),
        dataclasses.replace(
            _row_with_gold("c1", repo="org/same", text=conflict_text, gold_value="yes"),
            identity_key="org/same::c1.py",
        ),
        dataclasses.replace(
            _row_with_gold("c2", repo="org/same", text=conflict_text, gold_value="no"),
            identity_key="org/same::c2.py",
        ),
    ]

    v6 = dedupe(rows, config=_v6())
    assert v6.dedupe_within_repo is True
    assert v6.to_json()["dedupe_within_repo"] is True
    assert v6.n_within_repo_pairs == 2
    assert v6.n_cross_repo_pairs == 0
    assert [r.row_id for r in v6.kept] == ["a1"]
    assert v6.n_conflicting_gold_clusters == 1
    assert v6.n_conflicting_gold_dropped_units == 2
    assert v6.n_conflicting_gold_dropped_rows == 2

    v5 = dedupe(rows, config=DataConfig.legacy_v5())
    assert v5.dedupe_within_repo is False
    assert "dedupe_within_repo" not in v5.to_json()
    assert v5.n_within_repo_pairs == 2
    assert len(v5.kept) == 4
    assert v5.n_dropped_units == 0


def test_exact_content_conflict_checks_all_searched_units_sharing_digest() -> None:
    """When multiple searched units share a text digest with an EXACT_CONTENT unit and a
    non-owner searched unit has a conflicting gold label, every unit sharing that digest
    (all searched units and all exact-content units) must be dropped."""
    from qd_data.dedupe import EXACT_CONTENT, NEAR_DUPLICATE_POLICY_KEY

    # Disable within-repo MinHash merging so the two searched units in org/same are NOT merged
    # by MinHash, isolating the multi-unit exact-digest conflict check in qd-prep.
    config = dataclasses.replace(_v6(), dedupe_within_repo=False)
    shared = code_body("multi_searched_owner_conflict", lines=30)
    rows = [
        dataclasses.replace(
            _row_with_gold("s1", repo="org/same", text=shared, gold_value="yes"),
            identity_key="org/same::a_owner.py",
        ),
        dataclasses.replace(
            _row_with_gold("s2", repo="org/same", text=shared, gold_value="no"),
            identity_key="org/same::z_non_owner.py",
        ),
        dataclasses.replace(
            _row_with_gold(
                "e1",
                repo="org/exact",
                text=shared,
                gold_value="yes",
                metadata={NEAR_DUPLICATE_POLICY_KEY: EXACT_CONTENT},
            ),
            identity_key="org/exact::m_exact.py",
        ),
        _row_with_gold("ok", repo="org/ok", text=code_body("clean", lines=30), gold_value="yes"),
    ]
    report = dedupe(rows, config=config)
    assert [r.row_id for r in report.kept] == ["ok"]
    assert len(report.exact_content_clusters) == 1
    ec = report.exact_content_clusters[0]
    assert ec.kept_unit_key is None
    assert ec.minhash_unit_key is None
    assert len(ec.dropped_unit_keys) == 3
    assert report.n_conflicting_gold_clusters == 1
    assert report.n_conflicting_gold_dropped_units == 3
    assert report.n_conflicting_gold_dropped_rows == 3


def test_dedupe_fails_closed_when_qd_prep_is_missing_or_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python dedupe never falls back to a local clustering loop: missing or failing qd-prep
    must raise DedupeEngineUnavailable."""
    from qd_data.dedupe import PREP_BIN_ENV, DedupeEngineUnavailable

    rows = [
        _row_with_gold("r1", repo="org/a", text=code_body("fc1", lines=20), gold_value="yes"),
        _row_with_gold("r2", repo="org/b", text=code_body("fc2", lines=20), gold_value="yes"),
    ]
    missing = tmp_path / "does-not-exist-qd-prep"
    with pytest.raises(DedupeEngineUnavailable, match="does not exist"):
        dedupe(rows, config=_v6(), binary=missing)

    monkeypatch.setenv(PREP_BIN_ENV, str(missing))
    with pytest.raises(DedupeEngineUnavailable, match=PREP_BIN_ENV):
        dedupe(rows, config=_v6())

    failing = tmp_path / "fake-qd-prep"
    failing.write_text("#!/bin/sh\necho 'boom' >&2\nexit 17\n", encoding="utf-8")
    failing.chmod(0o755)
    with pytest.raises(DedupeEngineUnavailable, match="exited with code 17"):
        dedupe(rows, config=_v6(), binary=failing)


def test_dedupe_quarantine_jsonl_and_split_dir_refusal(tmp_path: Path) -> None:
    """Conflicting MinHash and exact-content groups are emitted to a separate quarantine JSONL
    strictly outside training/evaluation split directories; split paths are refused."""
    import json

    from qd_data.dedupe import (
        EXACT_CONTENT,
        NEAR_DUPLICATE_POLICY_KEY,
        QUARANTINE_SCHEMA,
    )

    t_mh = code_body("quarantine_mh", lines=30)
    t_ex = code_body("quarantine_ex", lines=30)
    rows = [
        _row_with_gold("m1", repo="org/m1", text=t_mh, gold_value="yes"),
        _row_with_gold("m2", repo="org/m2", text=t_mh, gold_value="no"),
        _row_with_gold(
            "e1",
            repo="org/e1",
            text=t_ex,
            gold_value="yes",
            metadata={NEAR_DUPLICATE_POLICY_KEY: EXACT_CONTENT},
        ),
        _row_with_gold(
            "e2",
            repo="org/e2",
            text=t_ex,
            gold_value="no",
            metadata={NEAR_DUPLICATE_POLICY_KEY: EXACT_CONTENT},
        ),
        _row_with_gold("ok", repo="org/ok", text=code_body("survive", lines=30), gold_value="yes"),
    ]

    for bad_seg in ("train", "val", "heldout", "eval", "splits"):
        bad_path = tmp_path / bad_seg / "conflicts.jsonl"
        with pytest.raises(ValueError, match="forbidden training/eval split directory"):
            dedupe(rows, config=_v6(), quarantine_path=bad_path)
        assert not bad_path.exists()

    quarantine_file = tmp_path / "quarantine" / "conflicts.jsonl"
    report = dedupe(rows, config=_v6(), quarantine_path=quarantine_file)
    assert [r.row_id for r in report.kept] == ["ok"]
    assert quarantine_file.is_file()
    records = [
        json.loads(line)
        for line in quarantine_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 2
    assert all(rec["schema"] == QUARANTINE_SCHEMA for rec in records)
    assert all(rec["reason"] == "conflicting_gold_label" for rec in records)
    stages = {rec["stage"] for rec in records}
    assert stages == {"qd-prep.dedupe.minhash", "qd-prep.dedupe.exact_content"}
    assert all(len(rec["members"]) == 2 for rec in records)


