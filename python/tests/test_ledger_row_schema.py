"""W2-1: the ledger row learns ``val_without_train`` and ``train_manifest_sha256``, and the
Python writer's ``started`` row is what the Rust mirror reads (``crates/qd-train/tests/
ledger_schema.rs``).

Both new fields are optional, omitted from the line when ``None`` and read back as ``None`` when
absent, so every row written before them parses as it did and every chain still verifies. The
committed ``ledger/`` files are the evidence for that, read here and never written.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qd_train.ledger import (
    Environment,
    Ledger,
    LedgerRow,
    Protocol,
    _population_paired_margin,
)
from qd_train.tristate import NotRun, Ran

REPO = Path(__file__).resolve().parents[2]
FAMILY = "synth.general/access_route"
SHA = hashlib.sha256(b"a train manifest file").hexdigest()


def _row(row_id: str = "r1", **extra: object) -> LedgerRow:
    env = Environment(
        torch="2.12.1", transformers_sha="abc", device="mps", host="test",
        fla_present=NotRun(reason="no CUDA"), causal_conv1d_present=NotRun(reason="no CUDA"),
    )
    return LedgerRow(
        row_id=row_id, written_at="2026-10-18T00:00:00+00:00", prev_row_hash=None,
        protocol=Protocol(data_snapshot_hash="d" * 64, tokenizer_hash="t" * 64,
                          backbone_commit="b" * 40, recipe_hash="r" * 64, seed=0),
        run_kind="ft", status="completed", quick=True, quick_reason="test",
        code_commit="c" * 40, env=env, metrics={}, noul_rate=NotRun(reason="x"),
        controls={}, gates={}, wall_clock_s=1.0, cost_usd=0.0,
        wall_clock_source="recorder", **extra,  # type: ignore[arg-type]
    )


# -- val_without_train --------------------------------------------------------


def test_val_without_train_round_trips_through_the_line() -> None:
    block = {"count": 1, "families": {FAMILY: 3}}
    raw = json.loads(json.dumps(_row(val_without_train=block).to_json()))
    assert raw["val_without_train"] == block
    back = LedgerRow.from_json(raw)
    assert back.val_without_train == block
    assert back.families_without_train() == {FAMILY}


def test_a_row_recording_nothing_writes_neither_key_and_reads_back_none() -> None:
    raw = _row().to_json()
    assert "val_without_train" not in raw and "train_manifest_sha256" not in raw
    back = LedgerRow.from_json(raw)
    assert back.val_without_train is None and back.train_manifest_sha256 is None
    # null is the same claim as absent
    back = LedgerRow.from_json({**raw, "val_without_train": None, "train_manifest_sha256": None})
    assert back.val_without_train is None and back.train_manifest_sha256 is None


def test_an_empty_block_is_recorded_not_absent() -> None:
    row = _row(val_without_train={"count": 0, "families": {}})
    assert row.to_json()["val_without_train"] == {"count": 0, "families": {}}
    assert row.families_without_train() == frozenset()


def test_a_malformed_block_is_refused() -> None:
    with pytest.raises(ValueError, match="not a mapping"):
        _row(val_without_train=["a"])
    with pytest.raises(ValueError, match="families"):
        _row(val_without_train={"count": 1, "families": [FAMILY]})
    with pytest.raises(ValueError, match="keys must be strings"):
        _row(val_without_train={1: 2})


def _unit_state(*, recorded: bool) -> list[LedgerRow]:
    return [_row("ctl", **({"val_without_train": {"count": 1, "families": {FAMILY: 3}}}
                           if recorded else {}))]


def test_the_population_reading_names_val_without_train_as_the_cause() -> None:
    unit = _unit_state(recorded=True)
    absent = _population_paired_margin(unit, (FAMILY,))
    assert isinstance(absent, NotRun)
    assert "val rows and no train rows" in absent.reason and "ctl" in absent.reason
    unit[0].metrics["paired_margin_vs_linear.choice." + FAMILY] = NotRun(reason="no train rows")
    did_not_run = _population_paired_margin(unit, (FAMILY,))
    assert isinstance(did_not_run, NotRun) and "val rows and no train rows" in did_not_run.reason


def test_a_row_not_recording_the_block_gets_the_old_reading() -> None:
    reading = _population_paired_margin(_unit_state(recorded=False), (FAMILY,))
    assert isinstance(reading, NotRun)
    assert "cause:" not in reading.reason and "is absent from rows ctl" in reading.reason


def test_a_family_that_ran_is_not_blamed() -> None:
    unit = _unit_state(recorded=True)
    unit[0].metrics["paired_margin_vs_linear.choice." + FAMILY] = Ran(
        passed=True, value=0.3, n=10, n_total=10)
    assert isinstance(_population_paired_margin(unit, (FAMILY,)), Ran)


# -- train_manifest_sha256 ----------------------------------------------------


def test_train_manifest_sha256_round_trips_and_is_not_in_the_protocol() -> None:
    row = _row(train_manifest_sha256=SHA)
    raw = json.loads(json.dumps(row.to_json()))
    assert raw["train_manifest_sha256"] == SHA
    assert "train_manifest_sha256" not in raw["protocol"]
    assert LedgerRow.from_json(raw).train_manifest_sha256 == SHA
    assert row.protocol_hash == _row().protocol_hash


@pytest.mark.parametrize("bad", ["", "abc", "A" * 64, "g" * 64, SHA + "0", 5])
def test_a_train_manifest_sha256_that_is_not_lowercase_hex_is_refused(bad: object) -> None:
    with pytest.raises(ValueError, match="train_manifest_sha256"):
        _row(train_manifest_sha256=bad)


# -- the Rust oracle's fixture is a ledger Python reads ------------------------

FIXTURE = REPO / "crates" / "qd-train" / "tests" / "fixtures" / "ledger-schema"


def test_the_rust_oracle_fixture_is_what_python_reads_from_it() -> None:
    led = Ledger(FIXTURE / "ledger.jsonl")
    led.verify_chain()
    want = json.loads((FIXTURE / "expected.json").read_text(encoding="utf-8"))
    assert [[r.row_id, r.status] for r in led.rows()] == want["rows"]
    assert [[r.row_id, r.status] for r in led.rows(include_started=True)] == (
        want["rows_include_started"])
    assert [hashlib.sha256(b).hexdigest() for b in led.raw_lines()] == want["raw_line_sha256"]
    killed = [r for r in led.rows() if r.status == "killed"]
    assert len(killed) == 1, "the reconciled killed row"
    both, neither = led.rows()[2], led.rows()[3]
    assert both.val_without_train == want["val_without_train"]
    assert both.train_manifest_sha256 == want["train_manifest_sha256"]
    assert neither.val_without_train is None and neither.train_manifest_sha256 is None


# -- every committed row still parses, and every chain still verifies -----------

# Closed allowlist of the six historical J-track ledgers committed before protocol-chained
# enforcement (GAP-J-TRACK-LEDGERS-FAIL-QD-TRAIN-VERIFY-CHAIN-ON-MAIN-2026-11-24). They stay
# unmodified on disk to preserve append-only history (docs/ledger-schema.md); any new file in
# ledger/ must pass full Ledger.verify_chain() + LedgerRow.from_json().
LEGACY_J_TRACK_LEDGERS: frozenset[str] = frozenset({
    "cuda-fla-attribution-quick-2026-11-19.jsonl",
    "job-model-j2-2026-11-11.jsonl",
    "job-model-j3-2026-11-12.jsonl",
    "job-model-j4-2026-11-13.jsonl",
    "job-model-j5-quick-2026-11-19.jsonl",
    "job-model-lora-quick2-2026-11-19.jsonl",
})

# Four of the six legacy J-track ledgers emit ts_utc on every row; job-model-j4 and
# job-model-lora-quick2 also contain historical Rust qd-heads rows that carry `kind` without
# `ts_utc` (while their Python/export rows carry non-empty `ts_utc`).
LEGACY_J_TRACK_ALL_ROWS_TS_UTC: frozenset[str] = frozenset({
    "cuda-fla-attribution-quick-2026-11-19.jsonl",
    "job-model-j2-2026-11-11.jsonl",
    "job-model-j3-2026-11-12.jsonl",
    "job-model-j5-quick-2026-11-19.jsonl",
})


def _validate_legacy_j_track_ledger(path: Path) -> int:
    raw_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert raw_lines, f"{path.name}: legacy J-track ledger is empty"
    ts_utc_rows = 0
    require_ts_every_row = path.name in LEGACY_J_TRACK_ALL_ROWS_TS_UTC
    for lineno, line in enumerate(raw_lines, 1):
        obj = json.loads(line)
        assert isinstance(obj, dict), f"{path.name}:{lineno}: row is not a JSON object"
        kind = obj.get("kind")
        assert isinstance(kind, str) and kind.strip(), (
            f"{path.name}:{lineno}: missing or empty 'kind'"
        )
        if require_ts_every_row or "ts_utc" in obj:
            ts_utc = obj.get("ts_utc")
            assert isinstance(ts_utc, str) and ts_utc.strip(), (
                f"{path.name}:{lineno}: missing or empty 'ts_utc'"
            )
            ts_utc_rows += 1
    assert ts_utc_rows > 0, f"{path.name}: expected at least one row with non-empty 'ts_utc'"
    return len(raw_lines)


def test_every_committed_ledger_parses_unchanged_and_its_chain_verifies() -> None:
    files = sorted((REPO / "ledger").glob("*.jsonl"))
    assert files, "no committed ledgers found"
    lines = 0
    seen_legacy: set[str] = set()
    legacy_lines = 0
    for path in files:
        if path.name in LEGACY_J_TRACK_LEDGERS:
            seen_legacy.add(path.name)
            legacy_lines += _validate_legacy_j_track_ledger(path)
            continue
        led = Ledger(path)
        led.verify_chain()
        for line in led.raw_lines():
            raw = json.loads(line)
            row = LedgerRow.from_json(raw)
            out = row.to_json()
            for opt_key in ("val_without_train", "train_manifest_sha256"):
                expected = raw.get(opt_key)
                assert getattr(row, opt_key) == expected, path
                if expected is None:
                    assert opt_key not in out, path
                else:
                    assert out[opt_key] == expected, path
            lines += 1
    assert seen_legacy == LEGACY_J_TRACK_LEDGERS, (
        f"legacy J-track allowlist drift: missing {sorted(LEGACY_J_TRACK_LEDGERS - seen_legacy)}"
    )
    assert legacy_lines == 361
    assert lines > 100


def test_new_unchained_j_track_ledger_is_rejected_by_verify_chain(tmp_path: Path) -> None:
    new_ledger = tmp_path / "job-model-new-unchained.jsonl"
    assert new_ledger.name not in LEGACY_J_TRACK_LEDGERS
    new_ledger.write_text(
        json.dumps({"kind": "job-model-new-row", "ts_utc": "2026-11-26T00:00:00Z"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match="protocol"):
        Ledger(new_ledger).verify_chain()


def test_job_lora_append_row_requires_protocol_and_prev_row_hash_for_new_ledger_files(
    tmp_path: Path,
) -> None:
    sys.path.insert(0, str(REPO / "tools"))
    import job_lora_run as drv

    ledger_dir = tmp_path / "ledger"
    new_ledger = ledger_dir / "job-model-future-2026-12-01.jsonl"
    with pytest.raises(drv.JobLoraRefusal, match="protocol"):
        drv.append_row(
            new_ledger,
            {"kind": "job-model-future-row", "ts_utc": "2026-12-01T00:00:00Z"},
        )
    assert not new_ledger.exists()

    chained_row = {
        "protocol": {"data_snapshot_hash": "d" * 64},
        "prev_row_hash": None,
        "kind": "job-model-future-row",
        "ts_utc": "2026-12-01T00:00:00Z",
    }
    drv.append_row(new_ledger, chained_row)
    assert json.loads(new_ledger.read_text(encoding="utf-8").strip()) == chained_row
