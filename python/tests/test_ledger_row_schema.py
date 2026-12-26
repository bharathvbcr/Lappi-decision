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
import tempfile
import unittest
from pathlib import Path
from typing import Any

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - system python3 -m unittest without pytest

    class _PytestStub:
        class _Mark:
            @staticmethod
            def parametrize(*_args: Any, **_kwargs: Any) -> Any:
                return lambda fn: fn

        mark = _Mark()

        @staticmethod
        def raises(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("pytest is required for pytest-only tests")

    pytest = _PytestStub()  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qd_train.ledger import (
    LEGACY_UNCHAINED_LEDGERS,
    Environment,
    Ledger,
    LedgerChainError,
    LedgerRow,
    LedgerState,
    Protocol,
    _population_paired_margin,
    classify_ledger,
    is_flat_job_row,
)
from qd_train.ledger import main as ledger_main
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


# The lead's ruling of 2026-12-04 (lane X): six J-track ledgers were written as flat, unchained
# logs and can never verify as a chain. They are named here by file and pinned by the sha256 of
# their bytes at main 4476168c and their line count, the same pins the verifier holds. They are
# reported as legacy, never as verified; any other file must verify as a chain.
LEGACY_PINS = {
    "cuda-fla-attribution-quick-2026-11-19.jsonl": (
        "ef14f66c3f7bbb6e50257b31d1a0a7183d19b9fb0a38cb462333ecb6471132f6",
        10,
    ),
    "job-model-j2-2026-11-11.jsonl": (
        "e055f7d20c144805a36f80815976aedd8ad7c653a1d54a9a4b81f10260a409b7",
        2,
    ),
    "job-model-j3-2026-11-12.jsonl": (
        "71ad3220bbf834ceb76710ad6eb0e984488042f85c41b597cf7f2b9cca46876f",
        3,
    ),
    "job-model-j4-2026-11-13.jsonl": (
        "d1240e009bbc6dd998f96288e53f3eb1ca3c4120d3752ca4f2890089916c9f05",
        312,
    ),
    "job-model-j5-quick-2026-11-19.jsonl": (
        "146015493d070479cff908816849f7e9ecb4f3d6fbd67b3088562feaba1eab29",
        9,
    ),
    "job-model-lora-quick2-2026-11-19.jsonl": (
        "a8c7c99d12d3ce47209305841081e1a83e16f69eb15918bf6afbdc9c4c73983e",
        25,
    ),
}


def test_the_legacy_table_is_exactly_the_six_pinned_files() -> None:
    assert dict(LEGACY_UNCHAINED_LEDGERS) == LEGACY_PINS


def _check_ledger_dir(ledger_dir: Path) -> tuple[int, int, dict[str, int]]:
    """Check every ledger in ``ledger_dir``; return (LedgerRow lines, flat lines, legacy files).

    A pinned legacy file is checked against its pin and counted apart. Every other file must
    verify as a chain, and each of its lines is checked here as well, by its shape:

    - a :class:`LedgerRow` line must parse and read back unchanged;
    - a flat J-track line (``is_flat_job_row``) is not a LedgerRow, so it is not parsed as
      one. It is checked by its chain: it must state ``prev_row_hash`` and that link must be
      the sha256 of the line before it. It is counted as a flat line, never as a LedgerRow line,
      so a flat line is a checked line, not a skipped one.
    """
    files = sorted(ledger_dir.glob("*.jsonl"))
    assert files, f"no ledgers found in {ledger_dir}"
    lines = 0
    flat = 0
    legacy: dict[str, int] = {}
    for path in files:
        state = classify_ledger(path)
        if state.kind == "legacy":
            # Not chain-verified, and never counted as a verified ledger or toward `lines`.
            want_sha, want_lines = LEGACY_PINS[path.name]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == want_sha, path
            assert state.rows == want_lines == len(Ledger(path).raw_lines()), path
            legacy[path.name] = state.rows
            continue
        assert state.kind == "verified", (path, state.detail)
        led = Ledger(path)
        led.verify_chain()
        prev: str | None = None
        for n, line in enumerate(led.raw_lines(), start=1):
            raw = json.loads(line)
            assert raw.get("prev_row_hash") == prev, (path, n, "prev_row_hash")
            prev = hashlib.sha256(line).hexdigest()
            if is_flat_job_row(raw):
                assert "prev_row_hash" in raw, (path, n, "a flat row states no prev_row_hash")
                flat += 1
                continue
            row = LedgerRow.from_json(raw)
            out = row.to_json()
            # Rows written after W2-1 may state the two fields (ojas-train-readiness-parity-legs
            # 2026-11-10 states train_manifest_sha256 on 2 rows); they read back unchanged. A
            # row that states neither still reads back None and writes neither, as before.
            stated = {"val_without_train", "train_manifest_sha256"} & raw.keys()
            for key in stated:
                assert out[key] == raw[key], (path, key)
            if not stated:
                assert row.val_without_train is None and row.train_manifest_sha256 is None, path
                assert "val_without_train" not in out and "train_manifest_sha256" not in out
            lines += 1
    return lines, flat, legacy


def test_every_committed_ledger_parses_unchanged_and_its_chain_verifies() -> None:
    lines, _flat, legacy = _check_ledger_dir(REPO / "ledger")
    assert lines > 100
    assert set(legacy) == set(LEGACY_PINS), "a pinned legacy ledger is missing or no longer legacy"


def _chained_flat_ledger(path: Path) -> Path:
    led = Ledger(path)
    led.append_flat({"kind": "probe-start", "family": "synth.probe", "n": 1})
    led.append_flat({"kind": "probe-arm", "label": "U"})
    led.append_flat({"kind": "probe-verdict", "family": "synth.probe", "verdict": "pass"})
    return path


def test_a_chained_flat_ledger_is_chain_checked_and_counted_not_parsed_as_a_row(
    tmp_path: Path,
) -> None:
    d = tmp_path / "ledger"
    _chained_flat_ledger(d / "probe-2026-12-05.jsonl")
    assert _check_ledger_dir(d) == (0, 3, {})


def test_a_flat_ledger_with_an_edited_line_fails_the_committed_ledger_check(
    tmp_path: Path,
) -> None:
    path = _chained_flat_ledger(tmp_path / "ledger" / "probe-2026-12-05.jsonl")
    data = path.read_bytes()
    path.write_bytes(data.replace(b'"n":1', b'"n":2', 1))
    with pytest.raises(AssertionError):
        _check_ledger_dir(path.parent)


def test_an_unchained_flat_ledger_fails_the_committed_ledger_check(tmp_path: Path) -> None:
    path = tmp_path / "ledger" / "probe-2026-12-05.jsonl"
    path.parent.mkdir(parents=True)
    rows = [{"kind": "probe-start", "family": "synth.probe"}, {"kind": "probe-verdict"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(AssertionError):
        _check_ledger_dir(path.parent)


# -- the legacy table is closed and content-pinned --------------------------------


def _legacy_copy(tmp_path: Path, name: str = "job-model-j3-2026-11-12.jsonl") -> Path:
    out = tmp_path / "ledger" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((REPO / "ledger" / "job-model-j3-2026-11-12.jsonl").read_bytes())
    return out


def test_a_pristine_copy_of_a_listed_file_is_legacy_not_verified(tmp_path: Path) -> None:
    state = classify_ledger(_legacy_copy(tmp_path))
    assert state.kind == "legacy" and state.rows == LEGACY_PINS["job-model-j3-2026-11-12.jsonl"][1]
    assert "not chain-verified" in state.detail


def test_a_seventh_unchained_file_is_broken(tmp_path: Path) -> None:
    # The same bytes under a name the table does not list: no shape or date rule admits it.
    state = classify_ledger(_legacy_copy(tmp_path, "job-model-j6-2026-12-04.jsonl"))
    assert state.kind == "broken", state


def test_an_edited_legacy_file_is_broken(tmp_path: Path) -> None:
    path = _legacy_copy(tmp_path)
    assert classify_ledger(path).kind == "legacy"
    data = bytearray(path.read_bytes())
    i = data.index(b'"kind"')
    data[i + 1] = ord("K")
    path.write_bytes(bytes(data))
    assert classify_ledger(path).kind == "broken"


def test_a_legacy_file_with_an_appended_row_is_broken(tmp_path: Path) -> None:
    path = _legacy_copy(tmp_path)
    assert classify_ledger(path).kind == "legacy"
    # The writers refuse a listed name (test below), so the appended row is written by hand: the
    # chained line a writer would have produced, onto the pinned bytes.
    data = path.read_bytes()
    last = [ln for ln in data.split(b"\n") if ln.strip()][-1]
    row = {"kind": "job-model-appended", "family": "career.jd_role_fit",
           "prev_row_hash": hashlib.sha256(last).hexdigest()}
    path.write_bytes(data + json.dumps(row, sort_keys=True).encode("utf-8") + b"\n")
    assert classify_ledger(path).kind == "broken"


@pytest.mark.parametrize("name", sorted(LEGACY_PINS))
def test_both_writers_refuse_a_legacy_name_and_write_nothing(tmp_path: Path, name: str) -> None:
    absent = tmp_path / "absent" / name
    with pytest.raises(LedgerChainError, match="LEGACY_UNCHAINED_LEDGERS"):
        Ledger(absent).append_flat({"kind": "job-model-x"})
    with pytest.raises(LedgerChainError, match="LEGACY_UNCHAINED_LEDGERS"):
        Ledger(absent).append(_row())
    assert not absent.exists()
    pinned = _legacy_copy(tmp_path)
    before = pinned.read_bytes()
    with pytest.raises(LedgerChainError, match="LEGACY_UNCHAINED_LEDGERS"):
        Ledger(pinned).append_flat({"kind": "job-model-x", "family": "career.jd_role_fit"})
    with pytest.raises(LedgerChainError, match="LEGACY_UNCHAINED_LEDGERS"):
        Ledger(pinned).append(_row())
    assert pinned.read_bytes() == before and classify_ledger(pinned).kind == "legacy"


def test_a_copy_under_another_name_is_an_ordinary_ledger_the_writer_extends(tmp_path: Path) -> None:
    path = tmp_path / "fresh.jsonl"
    Ledger(path).append_flat({"kind": "job-model-x"})
    assert classify_ledger(path).kind == "verified"


def test_a_one_line_flat_file_that_states_no_prev_row_hash_is_broken(tmp_path: Path) -> None:
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps({"kind": "job-model-x"}) + "\n", encoding="utf-8")
    with pytest.raises(LedgerChainError, match="prev_row_hash"):
        Ledger(path).verify_chain()
    assert classify_ledger(path).kind == "broken"


def test_a_ledger_whose_rows_are_not_rows_is_broken_not_a_crash(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"prev_row_hash": None, "row_id": "x"}) + "\n", encoding="utf-8")
    state = classify_ledger(path)
    assert state.kind == "broken" and "line 1" in state.detail


# -- the CLI: exit codes and the three counts -------------------------------------


def _verified_ledger(path: Path) -> None:
    led = Ledger(path)
    led.append_flat({"kind": "job-model-a"})
    led.append_flat({"kind": "job-model-b"})


def test_verify_exits_4_on_a_pinned_legacy_file_and_0_on_a_chain(tmp_path: Path) -> None:
    assert ledger_main(["verify", "--ledger", str(_legacy_copy(tmp_path))]) == 4
    _verified_ledger(tmp_path / "ok.jsonl")
    assert ledger_main(["verify", "--ledger", str(tmp_path / "ok.jsonl")]) == 0


def test_verify_all_counts_three_ways_and_never_passes_legacy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = tmp_path / "ledger"
    _verified_ledger(d / "a.jsonl")
    assert ledger_main(["verify-all", "--dir", str(d)]) == 0
    assert "verified 1, legacy-unchained 0, broken 0" in capsys.readouterr().out

    _legacy_copy(tmp_path)  # writes ledger/job-model-j3-2026-11-12.jsonl
    assert ledger_main(["verify-all", "--dir", str(d)]) == 4
    out = capsys.readouterr().out
    assert "verified 1, legacy-unchained 1, broken 0" in out
    assert "legacy, unchained, not chain-verified: job-model-j3-2026-11-12.jsonl" in out

    (d / "z.jsonl").write_text(json.dumps({"kind": "job-model-x"}) + "\n", encoding="utf-8")
    assert ledger_main(["verify-all", "--dir", str(d)]) == 1
    out = capsys.readouterr().out
    assert "verified 1, legacy-unchained 1, broken 1" in out and "BROKEN: z.jsonl" in out


def test_verify_all_on_an_empty_directory_is_not_run(tmp_path: Path) -> None:
    assert ledger_main(["verify-all", "--dir", str(tmp_path)]) == 3


# -- the chained flat writer --------------------------------------------------------


def test_flat_rows_with_and_without_a_family_chain_and_verify(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "flat.jsonl")
    led.append_flat({"kind": "job-model-a", "family": "career.jd_role_fit", "n": 1})
    led.append_flat({"kind": "job-model-b", "slot": "seniority"})
    led.verify_chain()
    assert classify_ledger(led.path).kind == "verified"
    assert led.rows() == []  # flat rows are not LedgerRows


@pytest.mark.parametrize("bad", [
    {"family": "f"},
    {"kind": 3},
    {"kind": "k", "family": 3},
    {"kind": "k", "protocol": {}},
    {"kind": "k", "prev_row_hash": None},
    {"kind": "k", "x": float("nan")},
])
def test_append_flat_refuses_a_row_it_cannot_chain(tmp_path: Path, bad: dict[str, object]) -> None:
    led = Ledger(tmp_path / "flat.jsonl")
    with pytest.raises(ValueError):
        led.append_flat(bad)
    assert led.raw_lines() == []


def test_the_flat_predicate() -> None:
    assert is_flat_job_row({"kind": "k"}) and is_flat_job_row({"kind": "k", "family": "f"})
    assert not is_flat_job_row({"kind": "k", "family": None})
    assert not is_flat_job_row({"kind": "k", "protocol": {}})
    assert LedgerState  # the classification type is exported


class TestLedgerRowSchemaUnittest(unittest.TestCase):
    """Unittest entry point so ``python3 -m unittest python/tests/test_ledger_row_schema.py``
    verifies every committed ledger, the 6 pinned legacy ledgers, and chain-verified flat v2 rows.
    """

    def test_legacy_table_pins_unchanged(self) -> None:
        test_the_legacy_table_is_exactly_the_six_pinned_files()

    def test_committed_ledgers_verify(self) -> None:
        test_every_committed_ledger_parses_unchanged_and_its_chain_verifies()

    def test_roundtrip_and_oracle_fixture(self) -> None:
        test_val_without_train_round_trips_through_the_line()
        test_a_row_recording_nothing_writes_neither_key_and_reads_back_none()
        test_train_manifest_sha256_round_trips_and_is_not_in_the_protocol()
        test_the_rust_oracle_fixture_is_what_python_reads_from_it()
        test_the_flat_predicate()

    def test_new_v2_flat_ledger_verifies_and_legacy_refuses_append(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v2_ledger = root / "job-model-lora-v2-2026-12-19.jsonl"
            led = Ledger(v2_ledger)
            led.append_flat(
                {"kind": "job-model-lora-v2-train", "family": "job-model-lora-v2", "seed": 0}
            )
            led.append_flat(
                {
                    "kind": "job-model-v2-d1-ultra-comparator-metrics",
                    "family": "career.jd_sponsorship",
                    "paid_api_calls": 0,
                }
            )
            self.assertEqual(classify_ledger(v2_ledger).kind, "verified")
            for legacy_name in sorted(LEGACY_PINS):
                with self.assertRaises(LedgerChainError):
                    Ledger(root / legacy_name).append_flat({"kind": "job-model-v2-train"})
