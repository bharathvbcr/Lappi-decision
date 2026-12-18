"""``--val-shards``: a val split written under the remap a trained model is scored with.

Nothing scored a fine-tuned 2B on rows it did not train on
(``GAP-RUNG3-NOTHING-SCORES-A-TRAINED-MODEL-ON-ROWS-IT-DID-NOT-TRAIN-ON``), and the reason
was not only the missing scorer: the pipeline wrote train shards alone, under a remap built
from the train rows alone, which encodes 5 of 184 val rows (row d9b461ca). ``--val-shards``
builds the remap over train AND val -- the written corpus, which is the remap policy's own
rule -- and writes the val split through the same door and writer as train.

End to end, because the claim is about the artifacts: a val shard set exists, holds every
val row, and shares the train set's remap. Needs the live tokenizer and the local
commitpackft download, and skips where either is absent. 60 pairs take seconds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "python"))

import real_tokenizer_pipeline as pipeline  # noqa: E402

from qd_data.config import DataConfig  # noqa: E402
from qd_train.shards import HEADER_NAME, ShardReader  # noqa: E402
from qd_train.tristate import NotRun, Ran  # noqa: E402

DOWNLOAD = REPO / "data" / "pool" / "commitpackft"

DEFECT_CORPUS = REPO / "data" / "pool" / "commitpackft-corpus-v2"

#: The first test runs under the default v6 rules (a defect corpus and 4 pairs). The other two
#: characterize the full-vocabulary remap and the refuse-gold byte identity at 60 pairs of the
#: plain commitpackft download with no ``--defect-class``, which v6's R1 refuses correctly
#: ("defect_token_share ... not_run ... Refusing to write a shard set"); a v6-valid build is a
#: different, smaller corpus than the one those two claims were made on, so they run under the
#: v5 rule set (``v6_data_rules=False``, ``--legacy-v5-data-rules``) with readers on
#: ``DataConfig.legacy_v5()``, which the shard header pins.
LEGACY_V5_RULES = {"v6_data_rules": False}
V5_RULES = DataConfig.legacy_v5()


@pytest.mark.usefixtures("qd_prep")
def test_the_val_split_is_written_under_the_remap_the_train_split_uses(tmp_path) -> None:
    pytest.importorskip("transformers")
    if not pipeline.MODEL_REF.exists():
        pytest.skip(f"{pipeline.MODEL} is not in this host's HF cache")
    if not any((DOWNLOAD / f"{lang}.jsonl").exists() for lang in ("go", "python")):
        pytest.skip("the commitpackft download is not on this host; only its manifest is")

    if not (DEFECT_CORPUS / "examples.jsonl").is_file():
        pytest.skip("the qd-mutate defect corpus is not on this host")

    # Under the default v6 rules: a defect corpus and 4 pairs keep code.defect_class above R1's
    # share floor, so the build is v6-valid and the remap claim is made on it.
    measured = pipeline.run(
        out=tmp_path, max_pairs=4, blank_line_runs=False, rev="HEAD",
        commitpackft=DOWNLOAD, defect_class=DEFECT_CORPUS, defect_max_rows=40,
        val_shards=True, vocab=pipeline.VOCAB_CORPUS,
    )

    coverage = measured.metrics["val_shard_coverage"]
    assert isinstance(coverage, Ran), coverage
    assert coverage.passed and coverage.n == coverage.n_total and coverage.n_total > 0
    # Built over val, so a count of val's coverage would measure nothing -- and says so.
    assert isinstance(measured.metrics["remap_covers_val_rows"], NotRun)
    # And the vocabulary says what it was counted over. Row 74dfe7b1 read "counted over
    # 3364 tokenized sequence(s)" -- the train count -- for a remap counted over 3548.
    vocabulary = measured.metrics["remap_vocabulary"]
    assert isinstance(vocabulary, Ran) and vocabulary.detail.endswith("train and val")
    held_out = measured.metrics["remap_covers_heldout_rows"]
    assert isinstance(held_out, Ran) and "train and val remap kept" in held_out.detail

    config = DataConfig()
    train = ShardReader(
        tmp_path / "shards" / "train",
        manifest=tmp_path / "data" / "pool" / "train.json",
        config=config,
        repo_root=tmp_path,
    )
    val = ShardReader(
        tmp_path / "shards" / "val",
        manifest=tmp_path / "data" / "pool" / "val.json",
        config=config,
        repo_root=tmp_path,
    )
    assert val.header.split == "val"
    assert val.header.vocab_size == train.header.vocab_size
    assert val.header.remap_hash == train.header.remap_hash, "scored under another remap"


@pytest.mark.usefixtures("qd_prep")
def test_the_default_full_vocabulary_writes_every_id_and_counts_nothing(tmp_path) -> None:
    pytest.importorskip("transformers")
    if not pipeline.MODEL_REF.exists():
        pytest.skip(f"{pipeline.MODEL} is not in this host's HF cache")
    if not any((DOWNLOAD / f"{lang}.jsonl").exists() for lang in ("go", "python")):
        pytest.skip("the commitpackft download is not on this host; only its manifest is")

    measured = pipeline.run(
        out=tmp_path, max_pairs=60, blank_line_runs=False, rev="HEAD",
        commitpackft=DOWNLOAD, val_shards=True, **LEGACY_V5_RULES,
    )

    vocabulary = measured.metrics["remap_vocabulary"]
    assert isinstance(vocabulary, Ran) and vocabulary.value == vocabulary.n_total
    # Every row encodes by construction, so a coverage count would measure nothing.
    for name in ("remap_covers_val_rows", "remap_covers_heldout_rows",
                 "remap_byte_fallback_heldout_tokens"):
        got = measured.metrics[name]
        assert isinstance(got, NotRun) and "--vocab full" in got.reason, (name, got)
    train = ShardReader(
        tmp_path / "shards" / "train",
        manifest=tmp_path / "data" / "pool" / "train.json",
        config=V5_RULES,
        repo_root=tmp_path,
    )
    assert train.header.vocab_size == vocabulary.n_total
    # Every embedding row of the checkpoint, including the padding past the tokenizer, so the
    # trained tower keeps the shape its config.json states.
    rows = pipeline.checkpoint_vocab_rows(tokenizer_len=0)
    assert train.header.vocab_size == rows
    assert rows > len(pipeline.RealTokenizer.load(memo_limit=0).tok)


@pytest.mark.usefixtures("qd_prep")
def test_refuse_gold_leaves_the_val_set_byte_identical(tmp_path) -> None:
    """Fable round K: the narrowed collapse rule is train-side only.

    The same build with and without ``span_collapse_policy=refuse-gold`` writes a val
    shard set identical in every file but the header's timestamp, so no gate's span
    population moves (rule 2).
    """
    pytest.importorskip("transformers")
    if not pipeline.MODEL_REF.exists():
        pytest.skip(f"{pipeline.MODEL} is not in this host's HF cache")
    if not any((DOWNLOAD / f"{lang}.jsonl").exists() for lang in ("go", "python")):
        pytest.skip("the commitpackft download is not on this host; only its manifest is")

    outs = {}
    for policy in ("refuse-any", "refuse-gold"):
        out = tmp_path / policy
        pipeline.run(
            out=out, max_pairs=60, blank_line_runs=False, rev="HEAD",
            commitpackft=DOWNLOAD, val_shards=True, span_collapse_policy=policy, **LEGACY_V5_RULES,
        )
        outs[policy] = out / "shards" / "val"
    names = sorted(p.name for p in outs["refuse-any"].iterdir())
    assert names == sorted(p.name for p in outs["refuse-gold"].iterdir())
    for name in names:
        a = (outs["refuse-any"] / name).read_bytes()
        b = (outs["refuse-gold"] / name).read_bytes()
        if name == HEADER_NAME:
            ja, jb = json.loads(a), json.loads(b)
            ja.pop("created_at", None)
            jb.pop("created_at", None)
            assert ja == jb
        else:
            assert a == b, name


def test_without_the_flag_no_val_set_is_claimed() -> None:
    """The default path's new metric states that nothing was written, rather than being
    absent -- a check that did not run must not read like one that passed."""
    source = (REPO / "tools" / "real_tokenizer_pipeline.py").read_text(encoding="utf-8")
    assert "--val-shards was not passed, so no val shard set was written" in source
